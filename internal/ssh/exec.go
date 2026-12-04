package ssh

import (
	"errors"
	"fmt"
	"io"
	"net"
	"net/netip"
	"os"
	osuser "os/user"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"golang.org/x/crypto/ssh"
	"golang.org/x/crypto/ssh/agent"
	"golang.org/x/crypto/ssh/knownhosts"
	"golang.org/x/term"
)

// Run executes one ssh invocation with args and returns the remote
// command's exit code. It is the SDK-backed replacement for the former
// exec "ssh" child: no child process is spawned, so the mutation-lock
// descriptor can never leak into a long-lived child (the SDK holds no
// subprocess file descriptors at all). The network connection is a
// normal Go connection owned by this process.
//
// Args: args is the ssh argument list excluding ssh itself (build it
// with BaseArgs and append host plus remote command); stdin is the
// remote command's input (nil means empty input, the /dev/null-close
// semantics of a nil Session.Stdin, which the remote reads as
// immediate EOF); stdout and stderr receive the remote output (nil
// means inherit via os.Stdout/os.Stderr, because a nil Session
// Stdout/Stderr discards instead of inheriting).
//
// Returns: the exit code with a nil error when the remote command ran
// (including non-zero remote exits, including an escaped signal's
// 128+signo status), or -1 with an error when the invocation could not
// be established (invalid args, dial, host-key or authentication
// failure). Non-zero remote exits are data, not Go errors.
func Run(args []string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	if len(args) == 0 {
		return -1, fmt.Errorf("ssh: run: empty arguments")
	}
	for _, arg := range args {
		if strings.ContainsRune(arg, '\x00') {
			return -1, fmt.Errorf("ssh: run: argument contains NUL byte")
		}
	}
	cfg, err := ConfigFromArgs(args)
	if err != nil {
		// Keep the historical "ssh: run: " prefix for every Run
		// error; ConfigFromArgs uses "ssh: parse args: ".
		msg := strings.TrimPrefix(err.Error(), "ssh: parse args: ")
		return -1, fmt.Errorf("ssh: run: %s", msg)
	}
	return RunWithConfig(cfg, stdin, stdout, stderr)
}

// RunWithConfig executes the remote command in cfg over a cached or
// fresh SDK client and returns the remote command's exit code.
//
// The exec string joins cfg.RemoteCommand with spaces, as OpenSSH does.
// Callers quote literal arguments before sending a remote command.
// Stdin/stdout/stderr semantics match Run. A cfg with no remote
// command is establish-only when multiplexing or background flags are
// set (dial and return 0, caching the client when ControlMaster or
// ControlPersist is set) and an interactive Shell session otherwise.
//
// Multiplexing (ControlMaster/ControlPersist) uses one cached
// *ssh.Client per user+target+port in a process-global cache that
// lives for the binary's lifetime, like ControlPersist=yes keeping a
// control socket around. The cache is never evicted except by expiry
// (finite ControlPersist), a dead-client retry, or a keepalive
// failure, so each distinct target holds one TCP connection plus one
// keepalive goroutine until process exit. That leak is intentional:
// it is the ControlPersist trade-off, and callers that probe many
// distinct targets pay one connection each.
func RunWithConfig(cfg Config, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	if err := validateConfig(cfg); err != nil {
		return -1, err
	}
	effUser, dialHost, port, identityFiles, policy := resolveConnection(cfg)
	if effUser == "" {
		return -1, fmt.Errorf("ssh: run: empty user")
	}
	auth, err := authMethodsFor(cfg, effUser, dialHost, identityFiles)
	if err != nil {
		return -1, fmt.Errorf("ssh: run: %w", err)
	}
	hostCB, err := hostKeyCallbackFor(policy)
	if err != nil {
		return -1, err
	}
	effStdout := stdout
	if effStdout == nil {
		effStdout = os.Stdout
	}
	effStderr := stderr
	if effStderr == nil {
		effStderr = os.Stderr
	}
	// Establish-only invocations (control master with no command,
	// -N, or -f) dial and return without a session.
	if len(cfg.RemoteCommand) == 0 && (cfg.NoCommand || cfg.Background || cfg.ControlMaster || cfg.ControlPersist) {
		client, cached, stop, err := getOrDialClient(cfg, effUser, dialHost, port, auth, hostCB)
		if err != nil {
			return -1, err
		}
		if !cached {
			stop()
			if err := client.Close(); err != nil {
				return -1, fmt.Errorf("ssh: run: close: %w", err)
			}
		}
		return 0, nil
	}
	client, cached, stop, err := getOrDialClient(cfg, effUser, dialHost, port, auth, hostCB)
	if err != nil {
		return -1, err
	}
	if !cached {
		defer func() {
			// Fresh clients are owned by this call. A Close error
			// after a successful command is not the command's
			// result; still log-nothing (the result is already
			// determined by the session).
			stop()
			_ = client.Close()
		}()
	}
	session, err := client.NewSession()
	if err != nil && cached {
		// A cached client that will not open a session is dead
		// (peer restarted, network went, keepalive missed it).
		// Evict it and retry once on a fresh dial, as an OpenSSH
		// control master would reconnect.
		evictCachedClient(cfg, effUser, dialHost, port)
		_ = client.Close()
		fresh, freshCached, freshStop, dialErr := getOrDialClient(cfg, effUser, dialHost, port, auth, hostCB)
		if dialErr != nil {
			return -1, dialErr
		}
		if !freshCached {
			defer func() {
				freshStop()
				_ = fresh.Close()
			}()
		}
		session, err = fresh.NewSession()
		if err != nil {
			return -1, fmt.Errorf("ssh: run: session: %w", err)
		}
		// Retry succeeded on the fresh client; from here the
		// retry's cache disposition owns the close, so the outer
		// fresh-client defer stands only when !freshCached. The
		// original cached client is already closed above.
		return runSession(session, cfg, stdin, effStdout, effStderr)
	}
	if err != nil {
		return -1, fmt.Errorf("ssh: run: session: %w", err)
	}
	return runSession(session, cfg, stdin, effStdout, effStderr)
}

// runSession attaches the streams and runs the remote command (or a
// shell when the invocation carried no remote command) on one
// session. Remote non-zero exits map to (status, nil); anything else
// maps to (-1, error), like the old exec failure path.
func runSession(session *ssh.Session, cfg Config, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	defer func() {
		_ = session.Close()
	}()
	// Nil Stdin is the empty buffer: the remote reads immediate EOF,
	// the SDK's /dev/null-close equivalent. A PTY session with no
	// explicit stdin inherits the local terminal so interactive sudo
	// prompts reach the user instead of seeing EOF.
	if stdin == nil && cfg.RequestPTY && term.IsTerminal(int(os.Stdin.Fd())) {
		session.Stdin = os.Stdin
	} else {
		session.Stdin = stdin
	}
	session.Stdout = stdout
	session.Stderr = stderr
	if cfg.RequestPTY {
		modes := ssh.TerminalModes{}
		if err := session.RequestPty("xterm-256color", 80, 24, modes); err != nil {
			return -1, fmt.Errorf("ssh: run: pty: %w", err)
		}
	}
	var runErr error
	if len(cfg.RemoteCommand) == 0 {
		runErr = session.Shell()
		if runErr == nil {
			runErr = session.Wait()
		}
	} else {
		runErr = session.Run(strings.Join(cfg.RemoteCommand, " "))
	}
	if runErr == nil {
		return 0, nil
	}
	var exitErr *ssh.ExitError
	if errors.As(runErr, &exitErr) {
		return exitErr.ExitStatus(), nil
	}
	return -1, fmt.Errorf("ssh: run: %w", runErr)
}

// validateConfig rejects cfg values that could never be passed to
// the SDK or the network (NUL bytes mirror the old exec validation).
// Port 0 is the zero-value only; RunWithConfig treats it as 22.
func validateConfig(cfg Config) error {
	if cfg.Host == "" {
		return fmt.Errorf("ssh: run: empty host")
	}
	if cfg.Port < 0 || cfg.Port > 65535 {
		return fmt.Errorf("ssh: run: port %d is out of range", cfg.Port)
	}
	if cfg.LocalAddress != "" {
		ip, err := netip.ParseAddr(cfg.LocalAddress)
		if err != nil || !ip.Is4() || ip.IsUnspecified() {
			return fmt.Errorf("ssh: run: invalid local IPv4 address")
		}
	}
	if strings.ContainsAny(cfg.HostKeyAlias, "\x00 \t\n\r,[]*?!\\/") {
		return fmt.Errorf("ssh: run: invalid host key alias")
	}
	for _, s := range []string{cfg.User, cfg.Host, cfg.StrictHostKeyChecking, cfg.ControlSocketPath} {
		if strings.ContainsRune(s, '\x00') {
			return fmt.Errorf("ssh: run: argument contains NUL byte")
		}
	}
	for _, p := range cfg.IdentityFiles {
		if strings.ContainsRune(p, '\x00') {
			return fmt.Errorf("ssh: run: argument contains NUL byte")
		}
	}
	for _, w := range cfg.RemoteCommand {
		if strings.ContainsRune(w, '\x00') {
			return fmt.Errorf("ssh: run: argument contains NUL byte")
		}
	}
	return nil
}

// resolveConnection fills the effective dial parameters for cfg:
// the dial user, host, port, identity files and host-key policy,
// layering ssh_config under the explicit cfg values (first set wins
// for scalars, IdentityFile appends). Nothing here dials.
func resolveConnection(cfg Config) (user, dialHost string, port int, identityFiles []string, policy string) {
	port = cfg.Port
	if port == 0 {
		port = 22
	}
	user = cfg.User
	dialHost = cfg.Host
	policy = cfg.StrictHostKeyChecking
	identityFiles = append([]string(nil), cfg.IdentityFiles...)
	var fileCfg fileConfig
	if !cfg.IgnoreConfig {
		fileCfg = resolveSSHConfig(cfg.Host)
	}
	// ssh_config HostName is the dial host when the caller passed an
	// alias (for example sync-spark-1 -> spark-1.local).
	if fileCfg.HostName != "" {
		dialHost = fileCfg.HostName
	}
	if user == "" {
		user = fileCfg.User
	}
	if user == "" {
		user = os.Getenv("USER")
	}
	if user == "" {
		if current, err := osuser.Current(); err == nil && current != nil {
			user = current.Username
		}
	}
	// ssh_config Port applies unless the caller set it explicitly (X9).
	if !cfg.PortExplicit && fileCfg.Port != 0 {
		port = fileCfg.Port
	}
	identityFiles = append(identityFiles, fileCfg.IdentityFiles...)
	if policy == "" {
		policy = fileCfg.StrictHostKeyChecking
	}
	return user, dialHost, port, identityFiles, policy
}

// authMethodsFor builds the auth methods: publickey first (explicit files,
// then ssh_config identity files, then the default ~/.ssh/id_* files,
// matching the binary) and agent keys, then keyboard-interactive and
// password authentication on /dev/tty. BatchMode never prompts.
func authMethodsFor(cfg Config, user, host string, identityFiles []string) ([]ssh.AuthMethod, error) {
	files := append([]string(nil), identityFiles...)
	if !cfg.IdentitiesOnly {
		for _, p := range defaultIdentityFiles() {
			found := false
			for _, f := range files {
				if f == p {
					found = true
					break
				}
			}
			if !found {
				files = append(files, p)
			}
		}
	}
	var methods []ssh.AuthMethod
	var lastErr error
	for _, path := range files {
		signer, err := loadSigner(path)
		if err != nil {
			lastErr = err
			continue
		}
		methods = append(methods, ssh.PublicKeys(signer))
	}
	if !cfg.IdentitiesOnly {
		if agentConn := agentDialer(); agentConn != nil {
			ac := agent.NewClient(agentConn)
			if signers, err := ac.Signers(); err == nil && len(signers) > 0 {
				methods = append(methods, ssh.PublicKeysCallback(ac.Signers))
			}
		}
	}
	if !cfg.BatchMode {
		methods = append(methods, ssh.KeyboardInteractive(func(userName, instructions string, questions []string, echos []bool) (answers []string, err error) {
			password, err := ttyPassword(user, host)
			if err != nil {
				return nil, err
			}
			answers = make([]string, len(questions))
			for i := range answers {
				answers[i] = password
			}
			return answers, nil
		}))
		methods = append(methods, ssh.RetryableAuthMethod(ssh.PasswordCallback(func() (string, error) {
			return ttyPassword(user, host)
		}), 3))
	}
	if len(methods) == 0 {
		if lastErr != nil {
			return nil, fmt.Errorf("no usable identity (%v)", lastErr)
		}
		return nil, fmt.Errorf("no usable identity")
	}
	return methods, nil
}

// openTTY opens /dev/tty read/write (the interactive prompt channel).
// readPassword reads one password with echo disabled.
var openTTY = func() (*os.File, error) { return os.OpenFile("/dev/tty", os.O_RDWR, 0) }

func readPassword(fd int) ([]byte, error) { return term.ReadPassword(fd) }

// ttyPassword reads one password line from /dev/tty with echo disabled,
// printing "<user>@<host>'s password: " first (the ssh binary's prompt).
// It is a seam so tests can substitute a canned reader. Without a tty it
// fails closed: BatchMode callers never reach here, and interactive
// callers without a terminal get an error instead of a hang.
var ttyPassword = func(user, host string) (string, error) {
	tty, err := openTTY()
	if err != nil {
		return "", fmt.Errorf("no usable identity (password prompt unavailable: %v)", err)
	}
	defer func() { _ = tty.Close() }()
	if _, err := fmt.Fprintf(tty, "%s@%s's password: ", user, host); err != nil {
		return "", err
	}
	password, err := readPassword(int(tty.Fd()))
	if err != nil {
		return "", err
	}
	if _, err := fmt.Fprint(tty, "\n"); err != nil {
		return "", err
	}
	return string(password), nil
}

// defaultIdentityFiles lists the ssh default private keys under
// ~/.ssh (OpenSSH order: rsa, ecdsa, ed25519). Missing files are
// skipped by authMethodsFor, exactly as the binary skips them.
func defaultIdentityFiles() []string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return nil
	}
	dir := filepath.Join(home, ".ssh")
	return []string{
		filepath.Join(dir, "id_rsa"),
		filepath.Join(dir, "id_ecdsa"),
		filepath.Join(dir, "id_ed25519"),
	}
}

// agentDialer dials the ssh-agent socket when SSH_AUTH_SOCK names one.
// The returned conn is kept alive by the agent client; nil means no agent.
func agentDialer() net.Conn {
	sock := os.Getenv("SSH_AUTH_SOCK")
	if sock == "" {
		return nil
	}
	conn, err := net.Dial("unix", sock)
	if err != nil {
		return nil
	}
	return conn
}

// loadSigner reads and parses one private key file. A missing file and an
// unreadable file fail the single file; a passphrase-protected key
// reports its real error (the caller then tries the next). Only a
// successful parse yields a signer.
func loadSigner(path string) (ssh.Signer, error) {
	expanded := expandHome(path)
	data, err := os.ReadFile(expanded)
	if err != nil {
		return nil, err
	}
	signer, err := ssh.ParsePrivateKey(data)
	if err != nil {
		// X9: present the real error for passphrase keys, don't hook.
		var passErr *ssh.PassphraseMissingError
		if errors.As(err, &passErr) {
			return nil, fmt.Errorf("ssh: key %s: passphrase required", path)
		}
		return nil, err
	}
	return signer, nil
}

// expandHome expands a leading "~/" (and a bare "~") with the user's
// home directory. Everything else is returned unchanged. Quotes are
// stripped by the ssh_config parser before this runs; CLI paths are
// never quoted.
func expandHome(path string) string {
	if path == "~" {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			return home
		}
		return path
	}
	if strings.HasPrefix(path, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			return filepath.Join(home, path[2:])
		}
	}
	return path
}

// hostKeyCallbackFor builds the host-key check for one dial.
// "yes" (and "" / "ask", since BatchMode never prompts) verifies
// against ~/.ssh/known_hosts(.2) plus /etc/ssh/ssh_known_hosts and
// fails when the key is unknown or mismatched, exactly like
// StrictHostKeyChecking=yes. "accept-new" verifies existing entries
// and appends unknown hosts (failing on mismatch or revocation).
// "no"/"off" accept anything (insecure, only when explicitly
// requested). UserKnownHostsFile in ssh_config is not honored: the
// standard locations above always apply.
func hostKeyCallbackFor(policy string) (ssh.HostKeyCallback, error) {
	switch strings.ToLower(strings.TrimSpace(policy)) {
	case "", "yes", "ask", "on":
		paths := knownHostsPaths()
		if len(paths) == 0 {
			return func(hostname string, remote net.Addr, key ssh.PublicKey) error {
				return errors.New("knownhosts: key is unknown (no known_hosts file)")
			}, nil
		}
		cb, err := knownhosts.New(paths...)
		if err != nil {
			return nil, fmt.Errorf("known_hosts: %w", err)
		}
		return cb, nil
	case "accept-new":
		paths := knownHostsPaths()
		primary := primaryKnownHostsPath()
		var base ssh.HostKeyCallback
		if len(paths) == 0 {
			base = func(hostname string, remote net.Addr, key ssh.PublicKey) error {
				return &knownhosts.KeyError{}
			}
		} else {
			cb, err := knownhosts.New(paths...)
			if err != nil {
				return nil, fmt.Errorf("known_hosts: %w", err)
			}
			base = cb
		}
		return func(hostname string, remote net.Addr, key ssh.PublicKey) error {
			err := base(hostname, remote, key)
			if err == nil {
				return nil
			}
			var keyErr *knownhosts.KeyError
			if errors.As(err, &keyErr) {
				if len(keyErr.Want) == 0 {
					return appendKnownHost(primary, hostname, key)
				}
				return err
			}
			return err
		}, nil
	case "no", "off":
		return ssh.InsecureIgnoreHostKey(), nil
	default:
		return nil, fmt.Errorf("unsupported StrictHostKeyChecking value %q", policy)
	}
}

// knownHostsPaths lists the existing known_hosts files the strict
// policy verifies against (user files first, then the system file),
// skipping missing ones as the binary skips them.
func knownHostsPaths() []string {
	var paths []string
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		for _, name := range []string{"known_hosts", "known_hosts2"} {
			p := filepath.Join(home, ".ssh", name)
			if _, err := os.Stat(p); err == nil {
				paths = append(paths, p)
			}
		}
	}
	if _, err := os.Stat("/etc/ssh/ssh_known_hosts"); err == nil {
		paths = append(paths, "/etc/ssh/ssh_known_hosts")
	}
	return paths
}

// primaryKnownHostsPath is the file accept-new appends to
// (~/.ssh/known_hosts, created with 0600 when missing).
func primaryKnownHostsPath() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".ssh", "known_hosts")
}

// appendKnownHost appends one accepted host key as a known_hosts line
// ("<host> <type> <base64>"). The parent directory must already exist
// (~/.ssh); the append is a single O_APPEND write so concurrent
// appends to different hosts cannot interleave mid-line, though two
// simultaneous first-contacts to the same host can duplicate the
// line (harmless: verification still requires the same key).
func appendKnownHost(path, address string, key ssh.PublicKey) error {
	line := knownhosts.Line([]string{address}, key)
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.WriteString(line + "\n"); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return nil
}

// dialClient opens one TCP connection and completes the ssh handshake
// (host-key verification plus publickey authentication). The address
// handed to the handshake is the dial host so known_hosts checks the
// resolved HostName (for example spark-1.local), not the alias.
func dialClient(cfg Config, user, dialHost string, port int, auth []ssh.AuthMethod, hostCB ssh.HostKeyCallback) (*ssh.Client, error) {
	addr := net.JoinHostPort(dialHost, strconv.Itoa(port))
	var dialer net.Dialer
	if cfg.LocalAddress != "" {
		dialer.LocalAddr = &net.TCPAddr{IP: net.ParseIP(cfg.LocalAddress).To4()}
	}
	if cfg.ConnectTimeout > 0 {
		dialer.Deadline = time.Now().Add(cfg.ConnectTimeout)
	}
	nConn, err := dialTCP(dialer, dialHost, port)
	if err != nil {
		return nil, fmt.Errorf("ssh: run: dial %s: %w", addr, err)
	}
	if !dialer.Deadline.IsZero() {
		if err := nConn.SetDeadline(dialer.Deadline); err != nil {
			_ = nConn.Close()
			return nil, fmt.Errorf("ssh: run: set handshake deadline %s: %w", addr, err)
		}
	}
	clientConfig := &ssh.ClientConfig{
		User: user,
		Auth: auth,
		HostKeyCallback: func(hostname string, remote net.Addr, key ssh.PublicKey) error {
			if hostCB == nil {
				return errors.New("missing host key verification")
			}
			if cfg.HostKeyAlias != "" {
				// OpenSSH looks up the alias without the dial port.
				hostname = net.JoinHostPort(cfg.HostKeyAlias, "22")
			}
			if err := hostCB(hostname, remote, key); err != nil {
				return err
			}
			// ConnectTimeout covers the initial key exchange, not a user
			// entering a password or a running command.
			return nConn.SetDeadline(time.Time{})
		},
		ClientVersion: "SSH-2.0-dgx",
		// OpenSSH prefers ed25519 first; the SDK defaults to ecdsa
		// first, which would negotiate a different host key than the
		// binary and strictly mismatch (for example a host known
		// only by its ed25519 entry). Match the binary's order for
		// the algorithms the SDK supports.
		HostKeyAlgorithms: []string{
			ssh.CertAlgoED25519v01,
			ssh.CertAlgoECDSA256v01,
			ssh.CertAlgoECDSA384v01,
			ssh.CertAlgoECDSA521v01,
			ssh.CertAlgoRSASHA512v01,
			ssh.CertAlgoRSASHA256v01,
			ssh.KeyAlgoED25519,
			ssh.KeyAlgoECDSA256,
			ssh.KeyAlgoECDSA384,
			ssh.KeyAlgoECDSA521,
			ssh.KeyAlgoRSASHA512,
			ssh.KeyAlgoRSASHA256,
			ssh.KeyAlgoRSA,
		},
	}
	conn, chans, reqs, err := ssh.NewClientConn(nConn, addr, clientConfig)
	if err != nil {
		_ = nConn.Close()
		return nil, fmt.Errorf("ssh: run: handshake %s: %w", addr, err)
	}
	return ssh.NewClient(conn, chans, reqs), nil
}

// dialTCP dials host:port trying IPv4 first and IPv6 second for
// hostnames, because a single "tcp" dial's dual-stack (.local) lookup
// stalls for seconds (an AAAA query that falls back to A) where the
// binary connects immediately. IP literals use their family directly.
// This keeps the fabric's IPv4 .local names fast while still
// reaching IPv6-only hosts via the fallback.
func dialTCP(dialer net.Dialer, host string, port int) (net.Conn, error) {
	addr := net.JoinHostPort(host, strconv.Itoa(port))
	if ip := net.ParseIP(host); ip != nil {
		network := "tcp4"
		if ip.To4() == nil {
			network = "tcp6"
		}
		return dialer.Dial(network, addr)
	}
	conn, err4 := dialer.Dial("tcp4", addr)
	if err4 == nil {
		return conn, nil
	}
	if conn6, err6 := dialer.Dial("tcp6", addr); err6 == nil {
		return conn6, nil
	}
	return nil, err4
}

// cachedClient is one multiplexed connection: the shared client, its
// keepalive stopper and its persistence expiry (zero means the
// binary's lifetime, as ControlPersist=yes).
type cachedClient struct {
	client  *ssh.Client
	stop    func()
	expires time.Time
}

// clientCache is the process-local ControlPersist equivalent.
var clientCache sync.Map // clientCacheKey -> *cachedClient

type clientCacheKey struct {
	user, destination, localAddress, hostKeyAlias string
	identitiesOnly, ignoreConfig                  bool
}

func cacheKey(cfg Config, user, dialHost string, port int) clientCacheKey {
	return clientCacheKey{
		user: user, destination: net.JoinHostPort(dialHost, strconv.Itoa(port)),
		localAddress: cfg.LocalAddress, hostKeyAlias: cfg.HostKeyAlias,
		identitiesOnly: cfg.IdentitiesOnly, ignoreConfig: cfg.IgnoreConfig,
	}
}

// getOrDialClient returns the cached client for the target when
// multiplexing is on (ControlMaster or ControlPersist), dialing and
// caching on a miss. cached=true means the caller must not close the
// client; cached=false means the caller owns it and must close it and
// call stop to end the keepalive goroutine.
func getOrDialClient(cfg Config, user, dialHost string, port int, auth []ssh.AuthMethod, hostCB ssh.HostKeyCallback) (*ssh.Client, bool, func(), error) {
	noop := func() {}
	if !cfg.ControlMaster && !cfg.ControlPersist {
		client, err := dialClient(cfg, user, dialHost, port, auth, hostCB)
		if err != nil {
			return nil, false, noop, err
		}
		if cfg.ServerAliveInterval > 0 {
			return client, false, startKeepAlive(client, cfg.ServerAliveInterval, cfg.ServerAliveCountMax), nil
		}
		return client, false, noop, nil
	}
	key := cacheKey(cfg, user, dialHost, port)
	if value, ok := clientCache.Load(key); ok {
		entry := value.(*cachedClient)
		if entry.expires.IsZero() || time.Now().Before(entry.expires) {
			return entry.client, true, noop, nil
		}
		clientCache.Delete(key)
		entry.stop()
		_ = entry.client.Close()
	}
	client, err := dialClient(cfg, user, dialHost, port, auth, hostCB)
	if err != nil {
		return nil, false, noop, err
	}
	entry := &cachedClient{
		client: client,
		stop:   startKeepAlive(client, cfg.ServerAliveInterval, cfg.ServerAliveCountMax),
	}
	if cfg.ControlPersistDuration > 0 {
		entry.expires = time.Now().Add(cfg.ControlPersistDuration)
	}
	if actual, loaded := clientCache.LoadOrStore(key, entry); loaded && actual != entry {
		// Lost a concurrent-dial race; keep the winner.
		entry.stop()
		_ = client.Close()
		existing := actual.(*cachedClient)
		if !existing.expires.IsZero() && !time.Now().Before(existing.expires) {
			clientCache.Delete(key)
			existing.stop()
			_ = existing.client.Close()
			fresh, freshErr := dialClient(cfg, user, dialHost, port, auth, hostCB)
			if freshErr != nil {
				return nil, false, noop, freshErr
			}
			replacement := &cachedClient{
				client: fresh,
				stop:   startKeepAlive(fresh, cfg.ServerAliveInterval, cfg.ServerAliveCountMax),
			}
			if cfg.ControlPersistDuration > 0 {
				replacement.expires = time.Now().Add(cfg.ControlPersistDuration)
			}
			clientCache.Store(key, replacement)
			return fresh, true, noop, nil
		}
		return existing.client, true, noop, nil
	}
	return client, true, noop, nil
}

// evictCachedClient removes one entry and stops its keepalive and
// connection. It backs the dead-cached-client retry.
func evictCachedClient(cfg Config, user, dialHost string, port int) {
	key := cacheKey(cfg, user, dialHost, port)
	if value, ok := clientCache.LoadAndDelete(key); ok {
		entry := value.(*cachedClient)
		entry.stop()
		_ = entry.client.Close()
	}
}

// keepAliveFailed reports whether one keepalive probe counts as missed.
// Only a transport error counts: a "no" reply means the server answered
// without claiming keepalive support, which sshd does for this request,
// and treating it as dead closes healthy peers after countMax intervals.
func keepAliveFailed(err error) bool { return err != nil }

// startKeepAlive probes a multiplexed client every interval and
// closes it after countMax consecutive unanswered probes (0 means
// never close on probes, only on eviction or process exit). The
// returned stopper ends the goroutine; it must be called when the
// cache entry is evicted or when a fresh client is closed.
func startKeepAlive(client *ssh.Client, interval time.Duration, countMax int) func() {
	if interval <= 0 {
		return func() {}
	}
	stopCh := make(chan struct{})
	var once sync.Once
	go func() {
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		failures := 0
		for {
			select {
			case <-stopCh:
				return
			case <-ticker.C:
				// Bound each probe so a blackholed peer still counts as
				// missed instead of blocking the goroutine forever.
				done := make(chan error, 1)
				go func() {
					_, _, err := client.SendRequest("keepalive@openssh.com", true, nil)
					done <- err
				}()
				var err error
				select {
				case err = <-done:
				case <-time.After(interval):
					err = fmt.Errorf("keepalive timeout")
				}
				if keepAliveFailed(err) {
					failures++
					if countMax > 0 && failures >= countMax {
						_ = client.Close()
						return
					}
				} else {
					failures = 0
				}
			}
		}
	}()
	return func() {
		once.Do(func() { close(stopCh) })
	}
}

// fileConfig is the ssh_config layer for one host: the first
// HostName/User/Port/StrictHostKeyChecking set by a matching Host
// block (first wins, as OpenSSH does) plus every IdentityFile from
// matching blocks (appended).
type fileConfig struct {
	HostName              string
	User                  string
	Port                  int
	IdentityFiles         []string
	StrictHostKeyChecking string
}

// configBlock is one parsed Host (or Match) block in file order.
type configBlock struct {
	patterns              []string
	isMatch               bool
	hostName              string
	user                  string
	port                  int
	identityFiles         []string
	strictHostKeyChecking string
}

// resolveSSHConfig merges the config blocks matching host (the
// pre-resolution alias, case-insensitively) in OpenSSH order: the user file
// first, then the system file (first wins for scalars). A missing or
// unreadable file yields the zero value: the transport then dials host
// directly with the default user and identities, which is also what the
// binary does for hosts with no config entry. Match blocks never match.
func resolveSSHConfig(host string) fileConfig {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return fileConfig{}
	}
	var blocks []configBlock
	path := filepath.Join(home, ".ssh", "config")
	blocks = append(blocks, parseConfigFile(path, home, 0)...)
	if sysBlocks := parseConfigFile("/etc/ssh/ssh_config", home, 0); len(sysBlocks) > 0 {
		blocks = append(blocks, sysBlocks...)
	}
	var merged fileConfig
	for _, block := range blocks {
		if block.isMatch {
			continue
		}
		if !hostMatchesBlock(block.patterns, host) {
			continue
		}
		if merged.HostName == "" {
			merged.HostName = block.hostName
		}
		if merged.User == "" {
			merged.User = block.user
		}
		if merged.Port == 0 {
			merged.Port = block.port
		}
		if merged.StrictHostKeyChecking == "" {
			merged.StrictHostKeyChecking = block.strictHostKeyChecking
		}
		merged.IdentityFiles = append(merged.IdentityFiles, block.identityFiles...)
	}
	return merged
}

// hostMatchesBlock reports whether host matches any pattern in a Host
// block (wildcards, case-insensitive). A negated (!...) match anywhere
// disqualifies the block, as OpenSSH does.
func hostMatchesBlock(patterns []string, host string) bool {
	matched := false
	for _, pattern := range patterns {
		negated := false
		p := pattern
		if strings.HasPrefix(p, "!") {
			negated = true
			p = p[1:]
		}
		if !wildcardHostMatch(p, host) {
			continue
		}
		if negated {
			return false
		}
		matched = true
	}
	return matched
}

// wildcardHostMatch matches one Host pattern (with * and ?,
// case-insensitive) against host.
func wildcardHostMatch(pattern, host string) bool {
	pat := []rune(strings.ToLower(pattern))
	s := []rune(strings.ToLower(host))
	return wildcardMatchRunes(pat, s)
}

// wildcardMatchRunes is the knownhosts-style wildcard match over
// runes (* crosses separators, unlike filepath.Match).
func wildcardMatchRunes(pat, s []rune) bool {
	for {
		if len(pat) == 0 {
			return len(s) == 0
		}
		if len(s) == 0 {
			return false
		}
		if pat[0] == '*' {
			if len(pat) == 1 {
				return true
			}
			for j := range s {
				if wildcardMatchRunes(pat[1:], s[j:]) {
					return true
				}
			}
			return false
		}
		if pat[0] == '?' || pat[0] == s[0] {
			pat = pat[1:]
			s = s[1:]
		} else {
			return false
		}
	}
}

// parseConfigFile parses one ssh_config file into blocks in file
// order, recursively inlining Include files at their position (up to
// depth 5). A missing file yields no blocks. Options before the first
// Host form a global block matching every host.
func parseConfigFile(path, home string, depth int) []configBlock {
	if depth > 5 {
		return nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	blocks := []configBlock{{patterns: []string{"*"}}}
	cur := 0
	for _, raw := range strings.Split(string(data), "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		keyword, rest := splitConfigLine(line)
		lower := strings.ToLower(keyword)
		switch lower {
		case "host":
			patterns := strings.Fields(rest)
			for i := range patterns {
				patterns[i] = stripQuotes(patterns[i])
			}
			blocks = append(blocks, configBlock{patterns: patterns})
			cur = len(blocks) - 1
		case "match":
			blocks = append(blocks, configBlock{isMatch: true})
			cur = len(blocks) - 1
		case "include":
			for _, pattern := range strings.Fields(rest) {
				expanded := expandIncludePattern(stripQuotes(pattern), home)
				matches, _ := filepath.Glob(expanded)
				if len(matches) == 0 {
					if _, err := os.Stat(expanded); err == nil {
						matches = []string{expanded}
					}
				}
				for _, included := range matches {
					blocks = append(blocks, parseConfigFile(included, home, depth+1)...)
				}
			}
			cur = len(blocks) - 1
		default:
			applyConfigOption(&blocks[cur], lower, rest)
		}
	}
	return blocks
}

// applyConfigOption stores one option inside its block with
// first-set-wins for scalars (matching OpenSSH) and appending for
// IdentityFile. Match blocks collect nothing (they never match).
// Unknown options and unparsable values are ignored.
func applyConfigOption(block *configBlock, keyword, rest string) {
	if block.isMatch {
		return
	}
	// The rest of the line after the keyword is the value. Values
	// with internal spaces are only quoted paths (IdentityFile);
	// take the first field except for those, then strip quotes.
	value := rest
	if keyword != "identityfile" {
		if fields := strings.Fields(rest); len(fields) > 0 {
			value = fields[0]
		}
	}
	value = stripQuotes(strings.TrimSpace(value))
	if value == "" {
		return
	}
	switch keyword {
	case "hostname":
		if block.hostName == "" {
			block.hostName = value
		}
	case "user":
		if block.user == "" {
			block.user = value
		}
	case "port":
		if block.port == 0 {
			if n, err := strconv.Atoi(value); err == nil && n >= 1 && n <= 65535 {
				block.port = n
			}
		}
	case "identityfile":
		// IdentityFile may appear several times in one block; each
		// directive names one file. A quoted value with spaces is
		// kept whole by stripQuotes.
		block.identityFiles = append(block.identityFiles, value)
	case "stricthostkeychecking":
		if block.strictHostKeyChecking == "" {
			block.strictHostKeyChecking = strings.ToLower(value)
		}
	}
}

// splitConfigLine splits "Keyword rest", "Keyword=rest" and
// "Keyword = rest" into the keyword and the trimmed rest.
func splitConfigLine(line string) (string, string) {
	// Keyword ends at the first space, tab or '='.
	end := len(line)
	for i, r := range line {
		if r == ' ' || r == '\t' || r == '=' {
			end = i
			break
		}
	}
	keyword := line[:end]
	rest := strings.TrimSpace(line[end:])
	// When the separator was '=', rest may still start with '='.
	rest = strings.TrimSpace(strings.TrimPrefix(rest, "="))
	return keyword, rest
}

// stripQuotes removes one pair of surrounding double quotes from a
// config value (for example IdentityFile "/path with spaces").
func stripQuotes(value string) string {
	if len(value) >= 2 && value[0] == '"' && value[len(value)-1] == '"' {
		return value[1 : len(value)-1]
	}
	return value
}

// expandIncludePattern expands %d (the ~/.ssh directory), "~/" and
// "~/", as an Include value. Unknown % tokens are left as-is and the
// resulting glob simply matches nothing.
func expandIncludePattern(pattern, home string) string {
	pattern = strings.ReplaceAll(pattern, "%d", filepath.Join(home, ".ssh"))
	pattern = strings.ReplaceAll(pattern, "%h", home)
	return expandHome(pattern)
}
