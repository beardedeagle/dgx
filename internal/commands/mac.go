// mac <command>: the Mac client dispatch (tunnel, close, stop, launch, tune)
// folded from the spark-mac Python companion.
//
// Argument parsing and validation ride on serving.ParseMacArgs; this file
// carries the external process shapes around it: the ssh() argv the
// companion hands to the binary, the tunnel control sockets and daemon
// invocation, the `_client-serve` deployment argv and remote string, the
// endpoint URL/verify/infer predicates, the workload and candidate file
// validators, and the state-profile publish. The deployment daemon's
// readiness handshake (SPARK-READY / SPARK-RESTORED + accept/restore) and
// the per-head operation lock mirror spark-mac's deployment() and main().
//
// The companion dispatches five commands (tunnel, close, stop, launch,
// tune); the dispatch case string is "mac" with the subcommand as the
// first argument, mirroring the oracle's `if [[ ${1:-} == mac ]]` intercept
// that execs spark-mac with the remaining words.
//
// Divergences, deliberate and documented:
//   - Spark-mac runs under argparse (usage + exit 2 on bad input). This
//     port answers through requireFail (one "Error: ..." line + exit 1),
//     the dgx die contract every sibling command uses. The validation
//     texts themselves come from the serving validators, unchanged.
//   - The tunnel daemon (`<python> -I spark-mac _forward ...`) and the
//     deployment Popen need asynchronous process handles the runner seam
//     cannot express (runner.localRun is synchronous Run). Both sit behind
//     macDaemon / macDeploy seam variables (the newCapturer pattern), so
//     tests drive them with fakes and production uses real exec.
//   - Endpoint HTTP uses the Go stdlib against the loopback tunnel; the
//     spark-mac verify/infer predicates (model id, finish reason, token
//     bounds) are ported as pure validators with the same messages.
package commands

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	osexec "os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/beardedeagle/dgx/internal/serving"
)

// macWorkspace resolves the runtime/state roots the companion uses:
// /tmp/spark-mac-<uid> for control sockets and the operation lock, and
// $XDG_STATE_HOME/spark-mac (or ~/.local/state/spark-mac) for launch
// profiles. Tests point the whole workspace at a temp dir.
type macWorkspace struct {
	runtimeDir string
	stateDir   string
	env        map[string]string
}

// resolveMacWorkspace reads the real environment into a workspace.
func resolveMacWorkspace() macWorkspace {
	home := os.Getenv("HOME")
	stateHome := os.Getenv("XDG_STATE_HOME")
	if stateHome == "" {
		stateHome = filepath.Join(home, ".local", "state")
	}
	return macWorkspace{
		runtimeDir: filepath.Join("/tmp", fmt.Sprintf("spark-mac-%d", os.Getuid())),
		stateDir:   filepath.Join(stateHome, "spark-mac"),
		env:        map[string]string{},
	}
}

// pyJSONList renders parts like Python json.dumps with default spaced
// separators so digests match spark-mac's key() byte-for-byte.
func pyJSONList(parts []any) string {
	elems := make([]string, len(parts))
	for i, p := range parts {
		switch v := p.(type) {
		case nil:
			elems[i] = "null"
		case string:
			raw, _ := json.Marshal(v)
			elems[i] = string(raw)
		case int:
			elems[i] = strconv.Itoa(v)
		case int64:
			elems[i] = strconv.FormatInt(v, 10)
		case bool:
			if v {
				elems[i] = "true"
			} else {
				elems[i] = "false"
			}
		default:
			raw, _ := json.Marshal(v)
			elems[i] = string(raw)
		}
	}
	return "[" + strings.Join(elems, ", ") + "]"
}

// tunnelKey mirrors spark-mac key(): the first 24 hex chars of the SHA-256
// of the spaced-JSON list of key parts.
func tunnelKey(parts ...any) string {
	sum := sha256.Sum256([]byte(pyJSONList(parts)))
	return hex.EncodeToString(sum[:])[:24]
}

// tunnelPaths resolves the control/master paths for one (head, port) pair:
// <runtime>/<key>.ctl and <key>.ssh.
func tunnelPaths(ws macWorkspace, head string, remotePort int) (control, master string) {
	prefix := filepath.Join(ws.runtimeDir, tunnelKey(head, remotePort))
	return prefix + ".ctl", prefix + ".ssh"
}

// operationLockPath is the per-head operation lock: <runtime>/<key(head)>.operation.
func operationLockPath(ws macWorkspace, head string) string {
	return filepath.Join(ws.runtimeDir, tunnelKey(head)+".operation")
}

// profilePath is the saved-winner profile for one launch identity:
// <state>/<key(head,engine,model,server_config)>.json. An absent server
// config hashes as null like spark-mac's None.
func profilePath(ws macWorkspace, head, engine, model, serverConfig string) string {
	var cfg any
	if serverConfig == "" {
		cfg = nil
	} else {
		cfg = serverConfig
	}
	return filepath.Join(ws.stateDir, tunnelKey(head, engine, model, cfg)+".json")
}

// macSSHArgs mirrors spark-mac ssh(): the fixed BatchMode/strict-host-key /
// no-forwarding / keepalive options plus the caller's extra words, with the
// host last. These options differ from the peer transport's (UpdateHostKeys,
// ClearAllForwardings, ForwardAgent, -T), so they are pinned here, not
// shared with the ssh package.
func macSSHArgs(head string, extra ...string) []string {
	args := []string{
		"-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
		"-o", "UpdateHostKeys=no", "-o", "ClearAllForwardings=yes", "-o", "ForwardAgent=no",
		"-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
	}
	args = append(args, extra...)
	return append(args, head)
}

// macSSHEnv mirrors ssh_env(): the process environment minus every
// SPARK_MAC_* variable, so the companion's own knobs never leak into ssh.
func macSSHEnv() map[string]string {
	env := map[string]string{}
	for _, kv := range os.Environ() {
		k, v, _ := strings.Cut(kv, "=")
		if strings.HasPrefix(k, "SPARK_MAC_") {
			continue
		}
		env[k] = v
	}
	return env
}

func macSSHProcessEnv() []string {
	env := []string{}
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		if !strings.HasPrefix(k, "SPARK_MAC_") {
			env = append(env, kv)
		}
	}
	return env
}

// headBinary reports the head-side entry point. The head runs dgx from a
// stable location so Mac launches work without PATH guessing; the remote
// shell expands $HOME on the head.
func headBinary() string {
	return "$HOME/.local/bin/dgx"
}

// stopRemote mirrors spark-mac's stop command string: run the same
// dgx binary (from the stable head location) with <engine>-down.
func stopRemote(engine string) string {
	return `exec ` + headBinary() + ` ` + engine + "-down"
}

// deployArgv assembles the _client-serve argv from the parsed launch
// arguments and settings flags: token, engine, model, then the server flags
// (config first, then served name, root path, host/port).
func deployArgv(token, engine, model string, settings []string, args serving.MacArgs) []string {
	flags := append([]string(nil), settings...)
	if args.ServerConfig != "" && !hasSetting(settings, "config") {
		flags = append([]string{"--config", args.ServerConfig}, flags...)
	}
	if args.APIName != "" {
		flags = append(flags, "--served-model-name", args.APIName)
	}
	if args.APIRoot != "" {
		flags = append(flags, "--root-path", args.APIRoot)
	}
	flags = append(flags, "--host", "127.0.0.1", "--port", strconv.Itoa(args.RemotePort))
	return append([]string{"_client-serve", token, engine, model}, flags...)
}

// hasSetting reports whether the translated settings already carry a key's
// flag prefix (used by deployArgv's config dedupe the way spark-mac does).
func hasSetting(settings []string, key string) bool {
	if key != "config" {
		return false
	}
	for i := 0; i+1 < len(settings); i++ {
		if settings[i] == "--config" {
			return true
		}
	}
	return false
}

// deployRemote wraps the _client-serve argv in spark-mac's remote string:
// `exec $HOME/.local/bin/dgx <argv...>` with an optional
// `exec env SPARK_API_CLIENT_CERT=... SPARK_API_CLIENT_KEY=...` head-certs
// prefix.
func deployRemote(argv []string, headCert, headKey string) string {
	prefix := "exec "
	if headCert != "" && headKey != "" {
		prefix = "exec " + shellJoinWords([]string{"env", "SPARK_API_CLIENT_CERT=" + headCert, "SPARK_API_CLIENT_KEY=" + headKey}) + " "
	}
	return prefix + headBinary() + " " + shellJoinWords(argv)
}

// controlRequest returns an empty reply only if no daemon is listening.
func controlRequest(path, request string) (string, error) {
	deadline := time.Now().Add(20 * time.Second)
	conn, err := net.DialTimeout("unix", path, time.Until(deadline))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) || errors.Is(err, syscall.ECONNREFUSED) {
			return "", nil
		}
		return "", fmt.Errorf("connect to tunnel control %s: %w", path, err)
	}
	defer func() { _ = conn.Close() }()
	if err := conn.SetDeadline(deadline); err != nil {
		return "", err
	}
	if _, err := conn.Write([]byte(request)); err != nil {
		return "", fmt.Errorf("send tunnel control request: %w", err)
	}
	reply, err := io.ReadAll(io.LimitReader(conn, 33))
	if err != nil {
		return "", fmt.Errorf("read tunnel control reply: %w", err)
	}
	if len(reply) == 0 || len(reply) > 32 {
		return "", fmt.Errorf("invalid tunnel control reply")
	}
	return string(reply), nil
}

// macDaemon launches the tunnel forwarder. The real implementation execs
// the same-binary `_forward` equivalent (the Go port's forward package
// owns that daemon); the seam exists because the runner only expresses
// synchronous Run. The launcher receives the bound listeners (the real one
// forks them into the child; a test fake accepts on them directly).
var macDaemon = func(tcp, ctl net.Listener, daemonArgs []string) error {
	cmd := osexec.Command(daemonArgs[0], daemonArgs[1:]...)
	cmd.Env = macSSHProcessEnv()
	cmd.Stdin = nil
	cmd.Stdout = nil
	cmd.Stderr = nil
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	tcpFD, ctlFD := tcpFile(tcp), ctlFile(ctl)
	for _, file := range []*os.File{tcpFD, ctlFD} {
		if file != nil {
			defer func() { _ = file.Close() }()
		}
	}
	if tcpFD == nil || ctlFD == nil {
		return fmt.Errorf("duplicate tunnel listeners")
	}
	cmd.ExtraFiles = []*os.File{tcpFD, ctlFD}
	if err := cmd.Start(); err != nil {
		return err
	}
	go func() { _ = cmd.Wait() }()
	return nil
}

// macSSHRun runs one ssh argv with SPARK_MAC_* variables stripped so Mac
// secrets never reach the peer. A real runner executes directly with a
// filtered environment; fakes receive the filtered map for assertion.
func macSSHRun(r runner, args []string, stdin []byte) (string, string, int, error) {
	if _, ok := r.(realRunner); ok {
		cmd := osexec.Command("ssh", args...)
		cmd.Env = macSSHProcessEnv()
		if stdin != nil {
			cmd.Stdin = bytes.NewReader(stdin)
		}
		var outBuf, errBuf bytes.Buffer
		cmd.Stdout = &outBuf
		cmd.Stderr = &errBuf
		if err := cmd.Run(); err != nil {
			if exitErr, ok := err.(*osexec.ExitError); ok {
				return outBuf.String(), errBuf.String(), exitErr.ExitCode(), nil
			}
			return "", "", -1, err
		}
		return outBuf.String(), errBuf.String(), 0, nil
	}
	return r.localRun("ssh", args, macSSHEnv(), stdin)
}

// tcpFile / ctlFile expose the *os.File behind one listener for forking.
func tcpFile(l net.Listener) *os.File {
	if tl, ok := l.(*net.TCPListener); ok {
		if f, err := tl.File(); err == nil {
			return f
		}
	}
	return nil
}
func ctlFile(l net.Listener) *os.File {
	if ul, ok := l.(*net.UnixListener); ok {
		if f, err := ul.File(); err == nil {
			return f
		}
	}
	return nil
}

// tunnelDaemonArgs builds the forwarder argv the companion Popen's:
// `<python> -I spark-mac _forward <head> <remote> <master> <tcpfd> <ctlfdc>`.
// With os/exec ExtraFiles the child sees them at fds 3 and 4 (the parent's
// numbers do not survive exec), so those are the pinned child numbers.
func tunnelDaemonArgs(head string, remotePort int, master string) []string {
	return []string{os.Args[0], "_forward", head, strconv.Itoa(remotePort), master, "3", "4"}
}

// tunnelMasterArgs is the ControlMaster establish argv (ControlPersist=60,
// no command): `ssh(...) -S <master> -o ControlPersist=60 -MNf`.
func tunnelMasterArgs(head, master string) []string {
	return macSSHArgs(head, "-S", master, "-o", "ControlPersist=60", "-MNf")
}

// masterExitArgs is spark-mac's master_exit argv: `-S <master> -O exit`.
func masterExitArgs(head, master string) []string {
	return macSSHArgs(head, "-S", master, "-O", "exit")
}

// masterExit runs one master exit (debugged: discarded output, best effort).
func masterExit(r runner, head, master string) {
	_, _, _, _ = macSSHRun(r, masterExitArgs(head, master), nil)
}

// tunnelOpen opens (or reuses) the tunnel for head/remote. It mirrors
// spark-mac tunnel(): reuse answers the open port or fails when the caller
// pins a different local port; a fresh tunnel binds the requested loopback
// port (or a free one when none is pinned and the default is taken),
// establishes the SSH master, then starts the forwarder. created reports
// whether this call started the tunnel (callers close it on failure).
func tunnelOpen(r runner, ws macWorkspace, args serving.MacArgs) (int, bool, error) {
	control, master := tunnelPaths(ws, args.Head, args.RemotePort)
	found, err := controlRequest(control, "?")
	if err != nil {
		return 0, false, err
	}
	if found != "" {
		port, err := strconv.Atoi(found)
		if err != nil {
			return 0, false, fmt.Errorf("serving: tunnel control reply %q is not a port", found)
		}
		if args.HasLocalPort && args.LocalPort != 0 && args.LocalPort != port {
			return 0, false, fmt.Errorf("tunnel already open on port %d; close it before changing ports", port)
		}
		return port, false, nil
	}
	_ = os.Remove(control)
	tcp, err := bindTunnelPort(args)
	if err != nil {
		return 0, false, err
	}
	ctl, err := net.ListenUnix("unix", &net.UnixAddr{Name: control, Net: "unix"})
	if err != nil {
		_ = tcp.Close()
		return 0, false, fmt.Errorf("serving: tunnel control bind %s: %w", control, err)
	}
	ctl.SetUnlinkOnClose(false)
	cleanup := func() {
		_ = tcp.Close()
		_ = ctl.Close()
		_ = os.Remove(control)
	}
	if _, serr, code, err := macSSHRun(r, tunnelMasterArgs(args.Head, master), nil); err != nil || code != 0 {
		masterExit(r, args.Head, master)
		cleanup()
		msg := strings.TrimSpace(serr)
		if msg == "" {
			msg = "SSH authentication failed"
		}
		return 0, false, fmt.Errorf("%s", msg)
	}
	daemonArgs := tunnelDaemonArgs(args.Head, args.RemotePort, master)
	if err := macDaemon(tcp, ctl, daemonArgs); err != nil {
		masterExit(r, args.Head, master)
		cleanup()
		return 0, false, fmt.Errorf("tunnel failed to start: %w", err)
	}
	port := tcp.Addr().(*net.TCPAddr).Port
	_ = tcp.Close()
	_ = ctl.Close()
	if found, err := controlRequest(control, "?"); err != nil || found != strconv.Itoa(port) {
		_, _ = controlRequest(control, "X")
		masterExit(r, args.Head, master)
		cleanup()
		return 0, false, fmt.Errorf("tunnel failed to start")
	}
	return port, true, nil
}

// bindTunnelPort binds the loopback listener the forwarder inherits. A
// pinned local port binds exactly; an unpinned tunnel falls back to a free
// port when the remote-port default is taken (the companion's EADDRINUSE
// fallback).
func bindTunnelPort(args serving.MacArgs) (net.Listener, error) {
	hostPort := net.JoinHostPort("127.0.0.1", strconv.Itoa(args.RemotePort))
	if args.HasLocalPort {
		hostPort = net.JoinHostPort("127.0.0.1", strconv.Itoa(args.LocalPort))
	}
	tcp, err := net.Listen("tcp", hostPort)
	if err != nil {
		if args.HasLocalPort {
			return nil, fmt.Errorf("cannot bind requested loopback port: %v", err)
		}
		return net.Listen("tcp", "127.0.0.1:0")
	}
	return tcp, nil
}

// tunnelClose stops the tunnel for head/remote, requiring the daemon's
// acknowledgment the way spark-mac does.
func tunnelClose(r runner, ws macWorkspace, args serving.MacArgs) error {
	control, _ := tunnelPaths(ws, args.Head, args.RemotePort)
	reply, err := controlRequest(control, "X")
	if err != nil {
		return err
	}
	if reply != "" && reply != "closed" {
		return fmt.Errorf("tunnel shutdown was not acknowledged")
	}
	return nil
}

// Forward runs the tunnel daemon using the head, remote port, master path
// and inherited TCP and control descriptors in args. It returns 0 after a
// clean shutdown and writes failures to stderr before returning 1.
func Forward(args []string, stdout, stderr io.Writer) int {
	if len(args) != 5 {
		_, _ = fmt.Fprintf(stderr, "serving: forward: want head, remote-port, master, tcp-fd, control-fd\n")
		return 1
	}
	head := args[0]
	remotePort, err := strconv.Atoi(args[1])
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "serving: forward: invalid remote port %q\n", args[1])
		return 1
	}
	if err := serving.ValidateHead(head); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	master := args[2]
	tcpFD, err := strconv.Atoi(args[3])
	if err != nil || tcpFD <= 0 {
		_, _ = fmt.Fprintf(stderr, "serving: forward: invalid tcp fd %q\n", args[3])
		return 1
	}
	ctlFD, err := strconv.Atoi(args[4])
	if err != nil || ctlFD <= 0 {
		_, _ = fmt.Fprintf(stderr, "serving: forward: invalid control fd %q\n", args[4])
		return 1
	}
	if err := serveTunnel(head, remotePort, master, uintptr(tcpFD), uintptr(ctlFD)); err != nil {
		_, _ = fmt.Fprintf(stderr, "serving: forward: %v\n", err)
		return 1
	}
	return 0
}

func serveTunnel(head string, remotePort int, master string, tcpFD, ctlFD uintptr) error {
	tcpFile := os.NewFile(tcpFD, "tcp")
	ctlFile := os.NewFile(ctlFD, "control")
	if tcpFile == nil || ctlFile == nil {
		return fmt.Errorf("invalid inherited fds")
	}
	tcpListener, err := net.FileListener(tcpFile)
	_ = tcpFile.Close()
	if err != nil {
		_ = ctlFile.Close()
		return fmt.Errorf("tcp listener: %w", err)
	}
	ctlListener, err := net.FileListener(ctlFile)
	_ = ctlFile.Close()
	if err != nil {
		_ = tcpListener.Close()
		return fmt.Errorf("control listener: %w", err)
	}
	return runTunnel(commandContext(), head, remotePort, master, tcpListener, ctlListener)
}

func runTunnel(ctx context.Context, head string, remotePort int, master string, tcpListener, ctlListener net.Listener) error {
	controlPath := ctlListener.Addr().String()
	stopAccepting := context.AfterFunc(ctx, func() {
		_ = tcpListener.Close()
		_ = ctlListener.Close()
	})
	defer stopAccepting()

	children, stopChildren := context.WithCancel(ctx)
	defer stopChildren()
	forwardsDone := make(chan struct{})
	go func() {
		defer close(forwardsDone)
		var pending sync.WaitGroup
		defer pending.Wait()
		for {
			conn, err := tcpListener.Accept()
			if err != nil {
				return
			}
			pending.Go(func() {
				forwardTCP(children, conn, head, master, remotePort)
			})
		}
	}()

	var stopReply net.Conn
	var controlErr error
	for stopReply == nil {
		conn, err := ctlListener.Accept()
		if err != nil {
			if ctx.Err() == nil {
				controlErr = fmt.Errorf("accept tunnel control request: %w", err)
			}
			break
		}
		if err := conn.SetDeadline(time.Now().Add(2 * time.Second)); err != nil {
			_ = conn.Close()
			continue
		}
		var request [1]byte
		if _, err := io.ReadFull(conn, request[:]); err == nil {
			switch request[0] {
			case '?':
				_, _ = fmt.Fprint(conn, tcpListener.Addr().(*net.TCPAddr).Port)
			case 'X':
				stopReply = conn
				continue
			}
		}
		_ = conn.Close()
	}
	if stopReply != nil {
		defer func() { _ = stopReply.Close() }()
	}

	_ = tcpListener.Close()
	_ = ctlListener.Close()
	stopChildren()
	<-forwardsDone
	exitCtx, cancel := context.WithTimeout(context.Background(), 12*time.Second)
	defer cancel()
	cmd := osexec.CommandContext(exitCtx, "ssh", masterExitArgs(head, master)...)
	cmd.Env = macSSHProcessEnv()
	err := cmd.Run()
	var exitErr *osexec.ExitError
	if exitCtx.Err() != nil || err != nil && !errors.As(err, &exitErr) {
		return fmt.Errorf("close SSH master: %w", err)
	}
	if err := os.Remove(controlPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("remove tunnel control socket: %w", err)
	}
	if controlErr != nil {
		return controlErr
	}
	if stopReply != nil {
		if err := stopReply.SetWriteDeadline(time.Now().Add(2 * time.Second)); err != nil {
			return err
		}
		if _, err := io.WriteString(stopReply, "closed"); err != nil {
			return fmt.Errorf("acknowledge tunnel shutdown: %w", err)
		}
	}
	return nil
}

func forwardTCP(ctx context.Context, conn net.Conn, head, master string, remotePort int) {
	defer func() { _ = conn.Close() }()
	args := macSSHArgs(head, "-S", master, "-o", "ControlMaster=auto", "-o", "ControlPersist=60", "-W", fmt.Sprintf("127.0.0.1:%d", remotePort))
	cmd := osexec.CommandContext(ctx, "ssh", args...)
	cmd.Env = macSSHProcessEnv()
	cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
	cmd.WaitDelay = 2 * time.Second
	tcp := conn.(*net.TCPConn)
	fd, err := tcp.File()
	if err != nil {
		return
	}
	defer func() { _ = fd.Close() }()
	cmd.Stdin, cmd.Stdout = fd, fd
	_ = cmd.Run()
}

// endpointURL mirrors spark-mac's Endpoint.url: scheme (TLS only when the
// client runs --https with certs) + loopback port + root + /v1.
func endpointURL(port int, root string, tls bool) string {
	scheme := "http"
	if tls {
		scheme = "https"
	}
	return fmt.Sprintf("%s://127.0.0.1:%d%s/v1", scheme, port, root)
}

// endpointClient builds the HTTP client for the tunneled endpoint, with
// the companion's --https/TLS gate: client certs and a CA require --https,
// and --https with certs loads the client identity. A mismatch fails with
// the companion's message before any request.
func endpointClient(useTLS bool, caCert, clientCert, clientKey string) (*http.Client, error) {
	if (clientCert != "") != (clientKey != "") || ((clientCert != "" || caCert != "") && !useTLS) {
		return nil, fmt.Errorf("use --https for TLS settings and supply both client certificate and key")
	}
	client := &http.Client{Timeout: 180 * time.Second}
	if !useTLS {
		return client, nil
	}
	cfg := &tls.Config{}
	if caCert != "" {
		certPEM, err := os.ReadFile(caCert)
		if err != nil {
			return nil, err
		}
		ca := x509.NewCertPool()
		ca.AppendCertsFromPEM(certPEM)
		cfg.RootCAs = ca
	}
	if clientCert != "" {
		cert, err := tls.LoadX509KeyPair(clientCert, clientKey)
		if err != nil {
			return nil, err
		}
		cfg.Certificates = []tls.Certificate{cert}
	}
	client.Transport = &http.Transport{TLSClientConfig: cfg}
	return client, nil
}

// endpointRequest performs one tunneled API call: POST with a JSON body
// (GET without), a Bearer token when set, an 8 MiB+1 response cap, and the
// companion's status/non-object/size errors.
func endpointRequest(client *http.Client, useTLS bool, port int, root, resource string, body map[string]any, token string) (map[string]any, error) {
	url := endpointURL(port, root, useTLS) + "/" + resource
	var reader io.Reader
	if body != nil {
		raw, _ := json.Marshal(body)
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequest(http.MethodGet, url, reader)
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Method = http.MethodPost
		req.Header.Set("Content-Type", "application/json")
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 8*1024*1024+1))
	if err != nil {
		return nil, err
	}
	if len(data) > 8*1024*1024 {
		return nil, fmt.Errorf("model response too large")
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s returned HTTP %d", resource, resp.StatusCode)
	}
	var payload map[string]any
	if err := json.Unmarshal(data, &payload); err != nil || payload == nil {
		return nil, fmt.Errorf("%s returned a non-object JSON response", resource)
	}
	return payload, nil
}

// verifyModel mirrors Endpoint.verify: the model list must be a list of
// objects containing the served name.
func verifyModel(client *http.Client, useTLS bool, port int, root, name, token string) error {
	payload, err := endpointRequest(client, useTLS, port, root, "models", nil, token)
	if err != nil {
		return err
	}
	rows, _ := payload["data"].([]any)
	if rows == nil {
		return fmt.Errorf("models returned an invalid model list")
	}
	for _, row := range rows {
		obj, ok := row.(map[string]any)
		if !ok {
			return fmt.Errorf("models returned an invalid model list")
		}
		if id, _ := obj["id"].(string); id == name {
			return nil
		}
	}
	return fmt.Errorf("model %q is missing from the tunneled endpoint", name)
}

// inferResult is one validated inference: completion tokens + latency.
type inferResult struct {
	tokens  int
	elapsed time.Duration
}

// validateInfer mirrors Endpoint.infer's response predicates: same model,
// exactly one choice, a normal finish, string text, bounded token usage.
func validateInfer(name string, sample map[string]any, response map[string]any, elapsed time.Duration) (inferResult, error) {
	if model, _ := response["model"].(string); model != name {
		return inferResult{}, fmt.Errorf("inference returned a different model")
	}
	choices, _ := response["choices"].([]any)
	if len(choices) != 1 {
		return inferResult{}, fmt.Errorf("inference returned an invalid choice")
	}
	choice, _ := choices[0].(map[string]any)
	if choice == nil {
		return inferResult{}, fmt.Errorf("inference returned an invalid choice")
	}
	finish, _ := choice["finish_reason"].(string)
	if finish != "stop" && finish != "length" {
		return inferResult{}, fmt.Errorf("inference did not finish normally")
	}
	_, chat := sample["messages"]
	var text any
	if chat {
		msg, _ := choice["message"].(map[string]any)
		if msg == nil {
			return inferResult{}, fmt.Errorf("inference returned no text")
		}
		text = msg["content"]
	} else {
		text = choice["text"]
	}
	if _, ok := text.(string); !ok {
		return inferResult{}, fmt.Errorf("inference returned no text")
	}
	usage, _ := response["usage"].(map[string]any)
	tokensF, tokensOK := asFloat(usage["completion_tokens"])
	tokens := int(tokensF)
	maxTokens, _ := asFloat(sample["max_tokens"])
	if !tokensOK || tokensF != float64(tokens) || tokens <= 0 || tokens > int(maxTokens) {
		return inferResult{}, fmt.Errorf("inference returned invalid completion token usage")
	}
	return inferResult{tokens: tokens, elapsed: elapsed}, nil
}

// asFloat converts one JSON number (float64 from decoding, int from hand
// built samples) without losing the integral check validateInfer needs.
func asFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	}
	return 0, false
}

// measure runs the workload sampling the companion takes: one warmup, then
// repeatsx candidates requests bounded by concurrency, reduced to the
// tokens-per-second / median / p95 summary.
func measure(infer func(sample map[string]any) (inferResult, error), samples []map[string]any, repeats, concurrency int) (map[string]any, error) {
	if _, err := infer(samples[0]); err != nil {
		return nil, err
	}
	jobs := make(chan map[string]any)
	results := make(chan inferResult, repeats*len(samples))
	errs := make(chan error, repeats*len(samples))
	sem := make(chan struct{}, concurrency)
	var wg sync.WaitGroup
	start := time.Now()
	wg.Add(1)
	go func() {
		defer wg.Done()
		for sample := range jobs {
			s := sample
			sem <- struct{}{}
			wg.Add(1)
			go func() {
				defer wg.Done()
				defer func() { <-sem }()
				res, err := infer(s)
				if err != nil {
					errs <- err
					return
				}
				results <- res
			}()
		}
	}()
	for i := 0; i < repeats; i++ {
		for _, sample := range samples {
			jobs <- sample
		}
	}
	close(jobs)
	wg.Wait()
	elapsed := time.Since(start)
	close(results)
	close(errs)
	for err := range errs {
		return nil, err
	}
	tokens := 0
	times := []float64{}
	for res := range results {
		tokens += res.tokens
		times = append(times, res.elapsed.Seconds())
	}
	if len(times) == 0 {
		return nil, fmt.Errorf("serving: measure: no samples")
	}
	sort.Float64s(times)
	median := times[len(times)/2]
	if len(times)%2 == 0 {
		median = (times[len(times)/2-1] + times[len(times)/2]) / 2
	}
	p95 := times[int(math.Ceil(0.95*float64(len(times))))-1]
	return map[string]any{
		"tokens_per_second": float64(tokens) / elapsed.Seconds(),
		"output_tokens":     tokens,
		"requests":          len(times),
		"wall_seconds":      elapsed.Seconds(),
		"median_seconds":    median,
		"p95_seconds":       p95,
	}, nil
}

// parseWorkload reads one JSONL workload file: every non-blank line is a
// {prompt|messages, max_tokens} object with the companion's validation
// messages and line numbers.
func parseWorkload(text string) ([]map[string]any, error) {
	var samples []map[string]any
	for i, line := range strings.Split(text, "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var item map[string]any
		if err := json.Unmarshal([]byte(line), &item); err != nil || item == nil {
			return nil, fmt.Errorf("workload line %d needs prompt or messages, and max_tokens", i+1)
		}
		if !sameKeySet(item, []string{"prompt", "max_tokens"}) && !sameKeySet(item, []string{"messages", "max_tokens"}) {
			return nil, fmt.Errorf("workload line %d needs prompt or messages, and max_tokens", i+1)
		}
		tokens, ok := item["max_tokens"].(float64)
		if !ok || tokens != float64(int(tokens)) || tokens < 1 {
			return nil, fmt.Errorf("invalid max_tokens on workload line %d", i+1)
		}
		if prompt, hasPrompt := item["prompt"]; hasPrompt {
			s, ok := prompt.(string)
			if !ok || s == "" {
				return nil, fmt.Errorf("invalid input on workload line %d", i+1)
			}
		} else {
			messages, ok := item["messages"].([]any)
			if !ok || len(messages) == 0 {
				return nil, fmt.Errorf("invalid input on workload line %d", i+1)
			}
			for _, m := range messages {
				msg, ok := m.(map[string]any)
				if !ok {
					return nil, fmt.Errorf("invalid input on workload line %d", i+1)
				}
				role, _ := msg["role"].(string)
				_, hasContent := msg["content"].(string)
				if role != "system" && role != "user" && role != "assistant" || !hasContent {
					return nil, fmt.Errorf("invalid input on workload line %d", i+1)
				}
			}
		}
		samples = append(samples, item)
	}
	if len(samples) == 0 {
		return nil, fmt.Errorf("workload is empty")
	}
	return samples, nil
}

// sameKeySet reports whether item carries exactly the wanted keys.
func sameKeySet(item map[string]any, want []string) bool {
	if len(item) != len(want) {
		return false
	}
	for _, k := range want {
		if _, ok := item[k]; !ok {
			return false
		}
	}
	return true
}

// decodeSettingsObject decodes one settings object with json.Number so
// integer settings distinguish `2` from `2.0` like Python's type check.
func decodeSettingsObject(raw []byte) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var m map[string]any
	if err := dec.Decode(&m); err != nil || m == nil {
		return nil, fmt.Errorf("a configuration must be an object")
	}
	return m, nil
}

// parseCandidates reads and validates one tune candidates file: an object
// of at least two named configurations, each a valid serving settings
// object with a companion-legal label. It preserves file order for the tune
// loop (spark-mac iterates candidates in file order, not sorted).
func parseCandidates(engine, text string) ([]string, map[string]map[string]any, error) {
	var order []string
	var configs map[string]json.RawMessage
	if err := json.Unmarshal([]byte(text), &configs); err != nil || len(configs) < 2 {
		return nil, nil, fmt.Errorf("supply at least two named candidate configurations")
	}
	if err := func() error {
		d := json.NewDecoder(strings.NewReader(text))
		t, err := d.Token()
		if err != nil {
			return err
		}
		if delim, ok := t.(json.Delim); !ok || delim != '{' {
			return fmt.Errorf("supply at least two named candidate configurations")
		}
		seen := map[string]bool{}
		for d.More() {
			tok, err := d.Token()
			if err != nil {
				return err
			}
			label, ok := tok.(string)
			if !ok {
				return fmt.Errorf("supply at least two named candidate configurations")
			}
			if !seen[label] {
				seen[label] = true
				order = append(order, label)
			}
			var raw json.RawMessage
			if err := d.Decode(&raw); err != nil {
				return err
			}
		}
		return nil
	}(); err != nil {
		return nil, nil, fmt.Errorf("supply at least two named candidate configurations")
	}
	out := map[string]map[string]any{}
	for _, label := range order {
		raw, ok := configs[label]
		if !ok {
			continue
		}
		if err := serving.ValidateCandidateLabel(label); err != nil {
			return nil, nil, err
		}
		settings, err := decodeSettingsObject(raw)
		if err != nil {
			return nil, nil, err
		}
		if _, err := serving.SettingsFlags(engine, settings); err != nil {
			return nil, nil, err
		}
		out[label] = settings
	}
	if len(order) != len(configs) {
		for label := range configs {
			if _, ok := out[label]; !ok {
				if err := serving.ValidateCandidateLabel(label); err != nil {
					return nil, nil, err
				}
				settings, err := decodeSettingsObject(configs[label])
				if err != nil {
					return nil, nil, err
				}
				if _, err := serving.SettingsFlags(engine, settings); err != nil {
					return nil, nil, err
				}
				out[label] = settings
			}
		}
	}
	return order, out, nil
}

// parseSettingsObject validates one serving settings JSON object (the
// shared "must be an object" gate before SettingsFlags).
func parseSettingsObject(engine, text string) (map[string]any, error) {
	settings, err := decodeSettingsObject([]byte(text))
	if err != nil {
		return nil, err
	}
	if _, err := serving.SettingsFlags(engine, settings); err != nil {
		return nil, err
	}
	return settings, nil
}

// settingsFlagsFor translates one settings object into server flags (the
// SettingsFlags error is the companion's message).
func settingsFlagsFor(engine string, settings map[string]any) ([]string, error) {
	return serving.SettingsFlags(engine, settings)
}

// privateDir mirrors spark-mac private_dir(): create 0700 when missing,
// then require an owned, group/world-free directory.
func privateDir(path string) error {
	if err := os.MkdirAll(path, 0o700); err != nil {
		return fmt.Errorf("serving: private dir %s: %w", path, err)
	}
	info, err := os.Lstat(path)
	if err != nil {
		return fmt.Errorf("serving: private dir %s: %w", path, err)
	}
	if !info.IsDir() || info.Sys().(*syscall.Stat_t).Uid != uint32(os.Getuid()) || info.Mode().Perm()&0o077 != 0 {
		return fmt.Errorf("expected a private directory owned by you: %s", path)
	}
	return nil
}

// canonicalJSON renders value with sorted keys and the companion's ", " /
// ": " separators, so profile digests match spark-mac's sort_keys form.
func canonicalJSON(value any) string {
	switch v := value.(type) {
	case nil:
		return "null"
	case bool:
		if v {
			return "true"
		}
		return "false"
	case float64:
		if v == float64(int64(v)) {
			return strconv.FormatInt(int64(v), 10)
		}
		return strconv.FormatFloat(v, 'g', -1, 64)
	case int:
		return strconv.Itoa(v)
	case string:
		raw, _ := json.Marshal(v)
		return string(raw)
	case []any:
		parts := make([]string, len(v))
		for i, e := range v {
			parts[i] = canonicalJSON(e)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case map[string]any:
		keys := make([]string, 0, len(v))
		for k := range v {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			raw, _ := json.Marshal(k)
			parts = append(parts, string(raw)+": "+canonicalJSON(v[k]))
		}
		return "{" + strings.Join(parts, ", ") + "}"
	default:
		raw, _ := json.Marshal(v)
		return string(raw)
	}
}

// workloadDigest is the tune profile's workload_sha256: SHA-256 of the
// canonical-JSON samples list.
func workloadDigest(samples []map[string]any) string {
	anySamples := make([]any, len(samples))
	for i, s := range samples {
		anySamples[i] = s
	}
	sum := sha256.Sum256([]byte(canonicalJSON(anySamples)))
	return hex.EncodeToString(sum[:])
}

// rejectedTrial mirrors spark-mac RejectedTrial: the candidate failed and
// the head confirmed restoration.
type rejectedTrial struct{ msg string }

func (e *rejectedTrial) Error() string { return e.msg }

// deployProc is one interactive deployment process (the head's _client-serve
// under ssh). Tests fake it with scripted lines; production Popen's ssh.
type deployProc interface {
	readLine() (string, bool)
	writeDecision(string)
	closeStdin()
	wait() int
}

// macDeployStart launches one deployment process. The real implementation
// Popen's ssh with stdio pipes; tests substitute a scripted fake.
var macDeployStart = func(head, remote string, stderr io.Writer) (deployProc, error) {
	cmd := osexec.Command("ssh", macSSHArgs(head, "-S", "none")...)
	cmd.Args = append(cmd.Args, remote)
	env := []string{}
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		if strings.HasPrefix(k, "SPARK_MAC_") {
			continue
		}
		env = append(env, kv)
	}
	cmd.Env = env
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	cmd.Stderr = stderr
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	return &realDeployProc{cmd: cmd, stdin: stdin, reader: bufio.NewReader(stdout)}, nil
}

// realDeployProc adapts an os/exec Popen to deployProc.
type realDeployProc struct {
	cmd    *osexec.Cmd
	stdin  io.WriteCloser
	reader *bufio.Reader
}

func (p *realDeployProc) readLine() (string, bool) {
	line, err := p.reader.ReadString('\n')
	if err != nil && line == "" {
		return "", false
	}
	return line, true
}
func (p *realDeployProc) writeDecision(s string) {
	_, _ = fmt.Fprintln(p.stdin, s)
}
func (p *realDeployProc) closeStdin() { _ = p.stdin.Close() }
func (p *realDeployProc) wait() int {
	err := p.cmd.Wait()
	if err == nil {
		return 0
	}
	var exitErr *osexec.ExitError
	if errors.As(err, &exitErr) {
		return exitErr.ExitCode()
	}
	return 1
}

// runDeployment mirrors spark-mac deployment(): wait for SPARK-READY,
// verify (and optionally benchmark), then accept or restore, drain, and
// require the head's confirmation. issue/restored map to the companion's
// RejectedTrial / unconfirmed errors.
func runDeployment(p deployProc, token string, accept bool, verify func() error, benchmark func() (map[string]any, error), stderr io.Writer) (map[string]any, error) {
	ready := false
	restored := false
	decision := "restore"
	var issue error
	var metrics map[string]any
	for {
		line, ok := p.readLine()
		if !ok {
			issue = fmt.Errorf("head did not report a provisional deployment; check launcher output above")
			break
		}
		if strings.TrimRight(line, "\r\n") == "SPARK-READY "+token {
			ready = true
			break
		}
		_, _ = fmt.Fprint(stderr, line)
		if !strings.HasSuffix(line, "\n") {
			_, _ = fmt.Fprint(stderr, "\n")
		}
	}
	if ready {
		if err := verify(); err != nil {
			issue = err
		} else if benchmark != nil {
			m, err := benchmark()
			if err != nil {
				issue = err
			} else {
				metrics = m
			}
		}
		if issue == nil && accept {
			decision = "accept"
		}
	}
	if ready {
		p.writeDecision(decision + " " + token)
	}
	p.closeStdin()
	for {
		line, ok := p.readLine()
		if !ok {
			break
		}
		if strings.TrimRight(line, "\r\n") == "SPARK-RESTORED "+token {
			restored = true
			continue
		}
		_, _ = fmt.Fprint(stderr, line)
		if !strings.HasSuffix(line, "\n") {
			_, _ = fmt.Fprint(stderr, "\n")
		}
	}
	rc := p.wait()
	if issue != nil && restored {
		return nil, &rejectedTrial{msg: issue.Error()}
	}
	if rc != 0 || issue != nil || (decision == "restore" && !restored) {
		return nil, fmt.Errorf("deployment unconfirmed (SSH status %d); check the head's transaction log", rc)
	}
	return metrics, nil
}

// Mac implements `mac <command>` dispatch: tunnel, close, stop, launch and
// tune, with spark-mac's operation lock and argument validation.
//
// Args: args are the subcommand plus its arguments; stdout and stderr
// receive the command's output.
//
// Returns: 0 on success, 2 on a usage or validation error (argparse), 1 on
// an operational error.
func Mac(args []string, stdout, stderr io.Writer) int {
	return mac(realRunner{}, resolveMacWorkspace(), args, stdout, stderr)
}

// macHelp prints the Mac subcommand reference (argparse -h).
func macHelp(stdout io.Writer) {
	_, _ = fmt.Fprint(stdout, "usage: dgx mac <command> [options]\n"+
		"  tunnel <head> <remote-port> [--local-port N]\n"+
		"  close <head> <remote-port>\n"+
		"  stop <head> [--engine vllm|sglang] [--remote-port N]\n"+
		"  launch <head> <model> [--engine vllm|sglang] [--remote-port N] [--local-port N] [--server-config PATH] [--api-name NAME] [--api-root PATH] [--https] [--settings FILE]\n"+
		"  tune <head> <model> --candidates FILE --workload FILE [--engine vllm|sglang] [--remote-port N] [--local-port N] [--server-config PATH] [--api-name NAME] [--api-root PATH] [--https] [--repeats N] [--concurrency N]\n"+
		"  -h, --help  show this help\n")
}

// mac is Mac with injectable runner/workspace for tests.
func mac(r runner, ws macWorkspace, args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		_, _ = fmt.Fprintf(stderr, "usage: dgx mac <command> [options]\nserving: mac: missing command\n")
		return 2
	}
	if args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
		macHelp(stdout)
		return 0
	}
	for _, a := range args {
		if a == "-h" || a == "--help" {
			if len(args) == 1 {
				macHelp(stdout)
				return 0
			}
			break
		}
	}
	parsed, err := serving.ParseMacArgs(args)
	if err != nil {
		if parsed.Command == "" {
			_, _ = fmt.Fprintf(stderr, "usage: dgx mac <command> [options]\nserving: mac: %s\n", err.Error())
			return 2
		}
		_, _ = fmt.Fprintf(stderr, "usage: dgx mac %s [options]\nserving: mac: %s\n", parsed.Command, err.Error())
		return 2
	}
	if err := privateDir(ws.runtimeDir); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	lock, err := os.OpenFile(operationLockPath(ws, parsed.Head), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "serving: operation lock: %v\n", err)
		return 1
	}
	defer func() { _ = lock.Close() }()
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_, _ = fmt.Fprintf(stderr, "another client operation is active for %s\n", parsed.Head)
		return 1
	}
	switch parsed.Command {
	case "stop":
		out, serr, code, err := macSSHRun(r, append(macSSHArgs(parsed.Head, "-S", "none"), stopRemote(parsed.Engine)), nil)
		if out != "" {
			_, _ = fmt.Fprint(stdout, out)
		}
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		if err != nil || code != 0 {
			_, _ = fmt.Fprintf(stderr, "Command 'ssh %s' returned non-zero exit status %d.\n", stopRemote(parsed.Engine), code)
			return 1
		}
		if err := tunnelClose(r, ws, parsed); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	case "close":
		if err := tunnelClose(r, ws, parsed); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	case "tunnel":
		port, _, err := tunnelOpen(r, ws, parsed)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		_, _ = fmt.Fprintf(stdout, "127.0.0.1:%d\n", port)
	case "launch", "tune":
		if err := macModel(r, ws, parsed, stdout, stderr); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	return 0
}

// macModel implements launch and tune: resolve settings (or candidates),
// open the tunnel, deploy with the readiness handshake, and on tune
// measure every candidate and publish the winner.
func macModel(r runner, ws macWorkspace, args serving.MacArgs, stdout, stderr io.Writer) (err error) {
	if err := privateDir(ws.stateDir); err != nil {
		return err
	}
	profile := profilePath(ws, args.Head, args.Engine, args.Model, args.ServerConfig)
	var configs map[string]map[string]any
	var configOrder []string
	var samples []map[string]any
	var settings map[string]any
	if args.Command == "tune" {
		raw, err := os.ReadFile(args.Candidates)
		if err != nil {
			return fmt.Errorf("serving: candidates %s: %w", args.Candidates, err)
		}
		configOrder, configs, err = parseCandidates(args.Engine, string(raw))
		if err != nil {
			return err
		}
		raw, err = os.ReadFile(args.Workload)
		if err != nil {
			return fmt.Errorf("serving: workload %s: %w", args.Workload, err)
		}
		samples, err = parseWorkload(string(raw))
		if err != nil {
			return err
		}
	} else {
		if args.Settings != "" {
			raw, err := os.ReadFile(args.Settings)
			if err != nil {
				return fmt.Errorf("serving: settings %s: %w", args.Settings, err)
			}
			settings, err = parseSettingsObject(args.Engine, string(raw))
			if err != nil {
				return err
			}
		} else if raw, err := os.ReadFile(profile); err == nil {
			var saved struct {
				Settings map[string]any `json:"settings"`
			}
			dec := json.NewDecoder(bytes.NewReader(raw))
			dec.UseNumber()
			if err := dec.Decode(&saved); err != nil || saved.Settings == nil {
				return fmt.Errorf("serving: saved profile %s is invalid", profile)
			}
			if _, err := serving.SettingsFlags(args.Engine, saved.Settings); err != nil {
				return err
			}
			settings = saved.Settings
		} else {
			settings = map[string]any{}
		}
	}
	if settings == nil {
		settings = map[string]any{}
	}
	port, created, err := tunnelOpen(r, ws, args)
	if err != nil {
		return err
	}
	name := args.APIName
	if name == "" {
		name = args.Model
	}
	client, err := endpointClient(args.HTTPS, os.Getenv("SPARK_MAC_CA"), os.Getenv("SPARK_MAC_CLIENT_CERT"), os.Getenv("SPARK_MAC_CLIENT_KEY"))
	if err != nil {
		if created {
			_ = tunnelClose(r, ws, args)
		}
		return err
	}
	token := os.Getenv("SPARK_MAC_API_KEY")
	accepted := false
	defer func() {
		if err != nil {
			if accepted {
				_, _ = fmt.Fprintf(stderr, "Deployment accepted; the endpoint is running at %s\n", endpointURL(port, args.APIRoot, args.HTTPS))
			} else if created {
				_ = tunnelClose(r, ws, args)
			}
		}
	}()
	headCert := os.Getenv("SPARK_MAC_HEAD_CERT")
	headKey := os.Getenv("SPARK_MAC_HEAD_KEY")
	if (headCert != "") != (headKey != "") {
		return fmt.Errorf("supply both head-side client certificate and key paths")
	}
	if args.Command == "tune" {
		scores := map[string]map[string]any{}
		var rejected []string
		labels := configOrder
		for _, label := range labels {
			_, _ = fmt.Fprintf(stderr, "Measuring %s\n", label)
			serverFlags, err := settingsFlagsFor(args.Engine, configs[label])
			if err != nil {
				return err
			}
			tokenHex, err := newServingTX()
			if err != nil {
				return err
			}
			remote := deployRemote(deployArgv(tokenHex, args.Engine, args.Model, serverFlags, args), headCert, headKey)
			proc, err := macDeployStart(args.Head, remote, stderr)
			if err != nil {
				return err
			}
			infer := makeInfer(client, args.HTTPS, port, args.APIRoot, name, token)
			metrics, err := runDeployment(proc, tokenHex, false, func() error {
				return verifyModel(client, args.HTTPS, port, args.APIRoot, name, token)
			}, func() (map[string]any, error) {
				return measure(infer, samples, args.Repeats, args.Concurrency)
			}, stderr)
			if err != nil {
				var rejectedErr *rejectedTrial
				if errors.As(err, &rejectedErr) {
					_, _ = fmt.Fprintf(stderr, "%s rejected: %s\n", label, rejectedErr.msg)
					rejected = append(rejected, label)
					continue
				}
				return err
			}
			scores[label] = metrics
			_, _ = fmt.Fprintf(stderr, "%s: %.2f output tok/s, median %.3fs, p95 %.3fs\n",
				label, metrics["tokens_per_second"], metrics["median_seconds"], metrics["p95_seconds"])
		}
		if len(scores) == 0 {
			return fmt.Errorf("no configuration completed the workload")
		}
		winner := ""
		best := -1.0
		for _, label := range labels {
			if tps, _ := scores[label]["tokens_per_second"].(float64); tps > best {
				best = tps
				winner = label
			}
		}
		settings = configs[winner]
		serverFlags, err := settingsFlagsFor(args.Engine, settings)
		if err != nil {
			return err
		}
		tokenHex, err := newServingTX()
		if err != nil {
			return err
		}
		remote := deployRemote(deployArgv(tokenHex, args.Engine, args.Model, serverFlags, args), headCert, headKey)
		proc, err := macDeployStart(args.Head, remote, stderr)
		if err != nil {
			return err
		}
		_, err = runDeployment(proc, tokenHex, true, func() error {
			return verifyModel(client, args.HTTPS, port, args.APIRoot, name, token)
		}, nil, stderr)
		if err != nil {
			return err
		}
		accepted = true
		digest := workloadDigest(samples)
		rejectedAny := make([]any, len(rejected))
		for i, label := range rejected {
			rejectedAny[i] = label
		}
		results := map[string]any{}
		for label, metrics := range scores {
			results[label] = metrics
		}
		candidatesAny := map[string]any{}
		for label, conf := range configs {
			candidatesAny[label] = conf
		}
		settingsAny := map[string]any{}
		for k, v := range settings {
			settingsAny[k] = v
		}
		if err := publishProfile(profile, map[string]any{
			"head": args.Head, "engine": args.Engine, "model": args.Model,
			"winner": winner, "settings": settingsAny, "candidates": candidatesAny,
			"results": results, "rejected": rejectedAny,
			"workload_sha256": digest, "concurrency": args.Concurrency, "repeats": args.Repeats,
		}); err != nil {
			return err
		}
		_, _ = fmt.Fprintf(stderr, "Saved %s to %s\n", winner, profile)
	} else {
		serverFlags, err := settingsFlagsFor(args.Engine, settings)
		if err != nil {
			return err
		}
		tokenHex, err := newServingTX()
		if err != nil {
			return err
		}
		remote := deployRemote(deployArgv(tokenHex, args.Engine, args.Model, serverFlags, args), headCert, headKey)
		proc, err := macDeployStart(args.Head, remote, stderr)
		if err != nil {
			return err
		}
		_, err = runDeployment(proc, tokenHex, true, func() error {
			return verifyModel(client, args.HTTPS, port, args.APIRoot, name, token)
		}, nil, stderr)
		if err != nil {
			return err
		}
		accepted = true
	}
	_, _ = fmt.Fprintln(stdout, endpointURL(port, args.APIRoot, args.HTTPS))
	return nil
}

// makeInfer binds one inference call to the tunneled endpoint: POST the
// sample with the served model, temperature 0, stream false, timed.
func makeInfer(client *http.Client, useTLS bool, port int, root, name, token string) func(map[string]any) (inferResult, error) {
	return func(sample map[string]any) (inferResult, error) {
		body := map[string]any{}
		for k, v := range sample {
			body[k] = v
		}
		body["model"] = name
		body["temperature"] = 0
		body["stream"] = false
		resource := "completions"
		if _, chat := sample["messages"]; chat {
			resource = "chat/completions"
		}
		start := time.Now()
		response, err := endpointRequest(client, useTLS, port, root, resource, body, token)
		if err != nil {
			return inferResult{}, err
		}
		return validateInfer(name, sample, response, time.Since(start))
	}
}

// publishProfile mirrors spark-mac publish(): indented JSON + newline,
// fsynced, atomically replaced into place.
func publishProfile(path string, data map[string]any) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("serving: publish profile %s: %w", path, err)
	}
	tmp, err := os.CreateTemp(dir, ".spark-mac-*")
	if err != nil {
		return fmt.Errorf("serving: publish profile %s: %w", path, err)
	}
	name := tmp.Name()
	defer func() { _ = os.Remove(name) }()
	enc := json.NewEncoder(tmp)
	enc.SetIndent("", "  ")
	if err := enc.Encode(data); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("serving: publish profile %s: %w", path, err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("serving: publish profile %s: %w", path, err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("serving: publish profile %s: %w", path, err)
	}
	if err := os.Rename(name, path); err != nil {
		return fmt.Errorf("serving: publish profile %s: %w", path, err)
	}
	return nil
}
