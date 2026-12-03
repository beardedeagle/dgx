// Package ssh implements the pure command-construction surface of the peer
// SSH transport: argv builders for the control-master and reconnect paths
// and string builders for the remote command payloads. Every function is a
// pure function of its arguments (no execution, no filesystem probes, no
// locks) so the exact bytes the original implementation hands to ssh can be tested.
// Execution and lifecycle (connecting, staging, cleanup) stay in the
// command layer; this package only builds, never runs.
package ssh

import (
	"fmt"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// BaseArgs builds the ssh invocation arguments for peer_ssh: the fixed
// BatchMode/timeout/alive options in original implementation order, plus -i when an identity
// is requested. The caller checks that the key exists and passes the path.
//
// Args: identityPath is the shared key path; useIdentity selects -i.
//
// Returns: the arguments after ssh (excluding ssh itself), or an error when
// an identity is requested but the path is empty or a forbidden byte is
// present. NUL cannot be passed to exec and newlines make a path unreadable,
// so both fail closed here.
func BaseArgs(identityPath string, useIdentity bool) ([]string, error) {
	args := []string{
		"-o", "BatchMode=yes",
		"-o", "StrictHostKeyChecking=yes",
		"-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5",
		"-o", "ServerAliveCountMax=3",
	}
	if useIdentity {
		if identityPath == "" {
			return nil, fmt.Errorf("ssh: base args: identity path is empty when an identity is requested")
		}
		if strings.ContainsAny(identityPath, "\x00\n") {
			return nil, fmt.Errorf("ssh: base args: identity path contains a forbidden byte")
		}
		args = append(args, "-i", identityPath)
	}
	return args, nil
}

// ConnectArgs builds the ssh invocation arguments for peer_connect: the
// control-master options in original implementation order, with the caller's trust value and
// control-socket path.
//
// Args: trust is the StrictHostKeyChecking value (yes or accept-new);
// controlPath is the -S socket path.
//
// Returns: the arguments after ssh (excluding ssh itself), or an error when
// either value is empty or a forbidden byte is present. NUL cannot be passed
// to exec and a newline in an ssh option is never meaningful.
func ConnectArgs(trust, controlPath string) ([]string, error) {
	if trust == "" {
		return nil, fmt.Errorf("ssh: connect args: trust is empty")
	}
	if controlPath == "" {
		return nil, fmt.Errorf("ssh: connect args: control path is empty")
	}
	if strings.ContainsAny(trust, "\x00\n") {
		return nil, fmt.Errorf("ssh: connect args: trust contains a forbidden byte")
	}
	if strings.ContainsAny(controlPath, "\x00\n") {
		return nil, fmt.Errorf("ssh: connect args: control path contains a forbidden byte")
	}
	return []string{
		"-MNf",
		"-o", "StrictHostKeyChecking=" + trust,
		"-o", "ControlMaster=yes",
		"-o", "ControlPersist=yes",
		"-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5",
		"-o", "ServerAliveCountMax=3",
		"-S", controlPath,
	}, nil
}

// RunCommand builds the remote command for peer_run: the SPARK_RUN_ID and
// SPARK_BASE assignments plus bash and the peer script, followed by each
// argument (%q-quoted, trailing space after each, as the original implementation's printf).
//
// Args: runID is the run identifier; base is the fabric base; scriptPath is
// the peer script; args are the peer command arguments.
//
// Returns: the command string for ssh (ends with a space), or an error when
// runID/base/scriptPath is empty. NUL never reaches the quoter because bash
// variables truncate at NUL.
func RunCommand(runID, base, scriptPath string, args ...string) (string, error) {
	if runID == "" {
		return "", fmt.Errorf("ssh: run command: run id is empty")
	}
	if base == "" {
		return "", fmt.Errorf("ssh: run command: base is empty")
	}
	if scriptPath == "" {
		return "", fmt.Errorf("ssh: run command: script path is empty")
	}
	qRunID, err := shellQuote(runID)
	if err != nil {
		return "", fmt.Errorf("ssh: run command: run id: %w", err)
	}
	qBase, err := shellQuote(base)
	if err != nil {
		return "", fmt.Errorf("ssh: run command: base: %w", err)
	}
	qScript, err := shellQuote(scriptPath)
	if err != nil {
		return "", fmt.Errorf("ssh: run command: script path: %w", err)
	}
	var b strings.Builder
	b.WriteString("SPARK_RUN_ID=")
	b.WriteString(qRunID)
	b.WriteString(" SPARK_BASE=")
	b.WriteString(qBase)
	b.WriteString(" bash ")
	b.WriteString(qScript)
	b.WriteString(" ")
	for _, arg := range args {
		q, err := shellQuote(arg)
		if err != nil {
			return "", fmt.Errorf("ssh: run command: argument: %w", err)
		}
		b.WriteString(q)
		b.WriteString(" ")
	}
	return b.String(), nil
}

// RsyncPath builds the rsync-path payload for peer_rsync_path: the run
// assignment plus bash and the peer script invoking _run-command.
//
// Args: runID is the run identifier; scriptPath is the peer script.
//
// Returns: the command string, or an error when either value is empty.
func RsyncPath(runID, scriptPath string) (string, error) {
	if runID == "" {
		return "", fmt.Errorf("ssh: rsync path: run id is empty")
	}
	if scriptPath == "" {
		return "", fmt.Errorf("ssh: rsync path: script path is empty")
	}
	qRunID, err := shellQuote(runID)
	if err != nil {
		return "", fmt.Errorf("ssh: rsync path: run id: %w", err)
	}
	qScript, err := shellQuote(scriptPath)
	if err != nil {
		return "", fmt.Errorf("ssh: rsync path: script path: %w", err)
	}
	return "SPARK_RUN_ID=" + qRunID + " bash " + qScript + " _run-command provisional rsync", nil
}

// RollbackPeerCommand builds the remote command for rollback_peer: bash and
// the peer script invoking _rollback-local for one run as coordinator.
//
// Args: scriptPath is the peer script; runID is the run identifier.
//
// Returns: the command string, or an error when either value is empty.
func RollbackPeerCommand(scriptPath, runID string) (string, error) {
	if scriptPath == "" {
		return "", fmt.Errorf("ssh: rollback peer command: script path is empty")
	}
	if runID == "" {
		return "", fmt.Errorf("ssh: rollback peer command: run id is empty")
	}
	qScript, err := shellQuote(scriptPath)
	if err != nil {
		return "", fmt.Errorf("ssh: rollback peer command: script path: %w", err)
	}
	qRunID, err := shellQuote(runID)
	if err != nil {
		return "", fmt.Errorf("ssh: rollback peer command: run id: %w", err)
	}
	return "bash " + qScript + " _rollback-local " + qRunID + " --coordinator", nil
}

// StageSetupCommand builds the remote staging command for peer_stage: write
// the original implementation payload to <dir>/setup.sh and make it executable.
//
// Args: dir is the peer log directory (absolute, e.g. the mktemp result).
//
// Returns: the command string, or an error when dir is empty, relative, or
// contains a forbidden byte. The original implementation rejects newline directories before
// staging, so the builder fails closed on the same bytes.
func StageSetupCommand(dir string) (string, error) {
	if dir == "" {
		return "", fmt.Errorf("ssh: stage setup command: directory is empty")
	}
	if !strings.HasPrefix(dir, "/") {
		return "", fmt.Errorf("ssh: stage setup command: directory is not absolute")
	}
	if strings.ContainsAny(dir, "\x00\n") {
		return "", fmt.Errorf("ssh: stage setup command: directory contains a forbidden byte")
	}
	path := dir + "/setup.sh"
	q, err := shellQuote(path)
	if err != nil {
		return "", fmt.Errorf("ssh: stage setup command: %w", err)
	}
	return "cat > " + q + "; chmod 700 " + q, nil
}

// StageBinaryCommand builds the remote staging command for the Go port's
// peer_stage: write the dgx binary payload to <dir>/dgx and make it
// executable. It mirrors StageSetupCommand with the binary name; the port
// stages the running binary itself where the oracle stages the script.
//
// Args: dir is the peer log directory (absolute, e.g. the mktemp result).
//
// Returns: the command string, or an error when dir is empty, relative, or
// contains a forbidden byte.
func StageBinaryCommand(dir string) (string, error) {
	if dir == "" {
		return "", fmt.Errorf("ssh: stage binary command: directory is empty")
	}
	if !strings.HasPrefix(dir, "/") {
		return "", fmt.Errorf("ssh: stage binary command: directory is not absolute")
	}
	if strings.ContainsAny(dir, "\x00\n") {
		return "", fmt.Errorf("ssh: stage binary command: directory contains a forbidden byte")
	}
	path := dir + "/dgx"
	q, err := shellQuote(path)
	if err != nil {
		return "", fmt.Errorf("ssh: stage binary command: %w", err)
	}
	return "cat > " + q + "; chmod 700 " + q, nil
}

// ExecutorCommand builds the remote command for peer_run against a staged
// binary: the SPARK_RUN_ID and SPARK_BASE assignments plus the binary path,
// followed by each argument (%q-quoted, trailing space after each, like
// RunCommand). Unlike RunCommand it invokes the binary directly, never
// through bash.
//
// Args: runID is the run identifier; base is the fabric base; binaryPath is
// the staged dgx path on the peer; args are the command arguments.
//
// Returns: the command string for ssh (ends with a space), or an error when
// runID/base/binaryPath is empty.
func ExecutorCommand(runID, base, binaryPath string, args ...string) (string, error) {
	if runID == "" {
		return "", fmt.Errorf("ssh: executor command: run id is empty")
	}
	if base == "" {
		return "", fmt.Errorf("ssh: executor command: base is empty")
	}
	if binaryPath == "" {
		return "", fmt.Errorf("ssh: executor command: binary path is empty")
	}
	qRunID, err := shellQuote(runID)
	if err != nil {
		return "", fmt.Errorf("ssh: executor command: run id: %w", err)
	}
	qBase, err := shellQuote(base)
	if err != nil {
		return "", fmt.Errorf("ssh: executor command: base: %w", err)
	}
	qBinary, err := shellQuote(binaryPath)
	if err != nil {
		return "", fmt.Errorf("ssh: executor command: binary path: %w", err)
	}
	var b strings.Builder
	b.WriteString("SPARK_RUN_ID=")
	b.WriteString(qRunID)
	b.WriteString(" SPARK_BASE=")
	b.WriteString(qBase)
	b.WriteString(" ")
	b.WriteString(qBinary)
	b.WriteString(" ")
	for _, arg := range args {
		q, err := shellQuote(arg)
		if err != nil {
			return "", fmt.Errorf("ssh: executor command: argument: %w", err)
		}
		b.WriteString(q)
		b.WriteString(" ")
	}
	return b.String(), nil
}

// shellQuote is the bash printf %q equivalent under a UTF-8 locale: the
// empty string is quoted as two single quotes, printable safe strings are
// verbatim, other printable strings use backslash escaping, and anything
// containing control bytes or
// non-printable runs uses $'...' ANSI-C quoting. Quoting is byte-exact with
// the original implementation's printf for the value classes the original implementation quotes.
func shellQuote(s string) (string, error) {
	if strings.ContainsRune(s, '\x00') {
		return "", fmt.Errorf("contains NUL byte, which bash cannot hold")
	}
	if s == "" {
		return "''", nil
	}
	if needsANSI(s) {
		return ansiQuote(s), nil
	}
	return backslashQuote(s), nil
}

// needsANSI reports whether s requires $'...' quoting: any ASCII control
// byte, any invalid UTF-8 byte, or any non-printable rune (C1 controls,
// format chars, unassigned code points). Bash truncates variables at NUL,
// so NUL never reaches here (shellQuote rejects it first).
func needsANSI(s string) bool {
	for len(s) > 0 {
		c := s[0]
		if c < 0x20 || c == 0x7f {
			return true
		}
		if c < 0x80 {
			s = s[1:]
			continue
		}
		r, size := utf8.DecodeRuneInString(s)
		if r == utf8.RuneError && size == 1 {
			return true
		}
		if !isPrintableRune(r) {
			return true
		}
		s = s[size:]
	}
	return false
}

// isPrintableRune mirrors bash's printable check for multibyte runes: C1
// controls, format characters and unassigned code points are not printable
// (bash escapes them per byte); everything else, including Cf-free symbols,
// private use and all spacing marks, passes through. This matches the original implementation
// under a UTF-8 locale.
func isPrintableRune(r rune) bool {
	if unicode.Is(unicode.Cc, r) || unicode.Is(unicode.Cf, r) || unicode.Is(unicode.Cn, r) {
		return false
	}
	return true
}

// ansiQuote renders s in $'...' form: named escapes for the controls bash
// names (\a \b \t \n \v \f \r \E), octal for the rest, \\ for backslash and
// \' for single quote; every other byte is literal. Multibyte printable
// runes stay literal; non-printable runs and invalid bytes escape per byte.
func ansiQuote(s string) string {
	var b strings.Builder
	b.WriteString("$'")
	for len(s) > 0 {
		c := s[0]
		if c < 0x80 {
			switch c {
			case 0x07:
				b.WriteString(`\a`)
			case 0x08:
				b.WriteString(`\b`)
			case 0x09:
				b.WriteString(`\t`)
			case 0x0a:
				b.WriteString(`\n`)
			case 0x0b:
				b.WriteString(`\v`)
			case 0x0c:
				b.WriteString(`\f`)
			case 0x0d:
				b.WriteString(`\r`)
			case 0x1b:
				b.WriteString(`\E`)
			case '\\':
				b.WriteString(`\\`)
			case '\'':
				b.WriteString(`\'`)
			default:
				if c < 0x20 || c == 0x7f {
					fmt.Fprintf(&b, `\%03o`, c)
				} else {
					b.WriteByte(c)
				}
			}
			s = s[1:]
			continue
		}
		r, size := utf8.DecodeRuneInString(s)
		if r == utf8.RuneError && size == 1 {
			fmt.Fprintf(&b, `\%03o`, s[0])
			s = s[1:]
			continue
		}
		if !isPrintableRune(r) {
			for i := 0; i < size; i++ {
				fmt.Fprintf(&b, `\%03o`, s[i])
			}
			s = s[size:]
			continue
		}
		b.WriteString(s[:size])
		s = s[size:]
	}
	b.WriteString("'")
	return b.String()
}

// backslashQuote renders a printable, control-free s: verbatim when every
// rune is shell-safe, else with a backslash before each unsafe rune. # and ~
// are safe except as the first character (the only position-sensitive pair).
func backslashQuote(s string) string {
	safe := true
	first := true
	for _, r := range s {
		if r >= 0x80 {
			first = false
			continue
		}
		if !isSafeByte(byte(r), first) {
			safe = false
			break
		}
		first = false
	}
	if safe {
		return s
	}
	var b strings.Builder
	first = true
	for _, r := range s {
		if r >= 0x80 {
			b.WriteRune(r)
			first = false
			continue
		}
		if !isSafeByte(byte(r), first) {
			b.WriteByte('\\')
		}
		b.WriteRune(r)
		first = false
	}
	return b.String()
}

// isSafeByte reports whether c needs no backslash in the given position.
// Alphanumerics and @%+=-:./_ are always safe; # and ~ are safe except
// first; every other printable ASCII takes a backslash.
func isSafeByte(c byte, first bool) bool {
	if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') {
		return true
	}
	switch c {
	case '@', '%', '+', '=', '-', ':', '.', '/', '_':
		return true
	case '#', '~':
		return !first
	default:
		return false
	}
}

// Config is the parsed form of a single ssh invocation: the destination
// plus the connection options the builders emit, in the shape the SDK
// transport (exec.go) consumes. ConfigFromArgs is the only constructor
// from argv; builders such as BaseArgs and ConnectArgs keep producing
// argv and callers translate that argv through ConfigFromArgs, so the
// argv stays the single source of truth.
//
// Port defaults to 22 when the invocation does not set it. An empty
// StrictHostKeyChecking means the caller did not set it and the
// transport applies the strict (yes) policy. A zero ConnectTimeout or
// ServerAliveInterval means the caller did not set it (no dial timeout
// or no keepalive, matching ssh's "none" default).
type Config struct {
	// User is the login name from user@host, -l or -o User= ("" when
	// the destination carries no user; the transport then falls back
	// to the ssh_config User for the host, then the local OS user).
	User string
	// Host is the destination host without brackets and without the
	// user@ prefix. It is the ssh_config alias when the caller passes
	// one (for example sync-spark-1); the transport resolves the dial
	// host through ssh_config at connect time.
	Host string
	// Port is the remote port (22 unless -p or -o Port= overrides it).
	Port int
	// IdentityFiles are the -i / -o IdentityFile= values in
	// invocation order. Empty means no -i was given; the transport
	// then unions any ssh_config IdentityFiles and, when that is
	// still empty, falls back to the default ~/.ssh/id_* files.
	IdentityFiles []string
	// StrictHostKeyChecking is the raw -o policy, lower-cased: "yes",
	// "accept-new", "no", "off" or "ask" ("" when unset). The
	// transport maps "" and "ask" to the strict yes policy (BatchMode
	// already forbids prompting) and rejects anything else.
	StrictHostKeyChecking string
	// BatchMode records -o BatchMode=yes. The SDK transport never
	// prompts regardless of its value (publickey or fail), so false
	// (for example ConnectArgs, which sets no BatchMode) still never
	// prompts; the field only mirrors the argv.
	BatchMode bool
	// ConnectTimeout is the -o ConnectTimeout value as a dial
	// timeout (0 means no timeout, as ssh's default).
	ConnectTimeout time.Duration
	// ServerAliveInterval is the -o ServerAliveInterval keepalive
	// interval (0 means the caller did not set it).
	ServerAliveInterval time.Duration
	// ServerAliveCountMax is the -o ServerAliveCountMax keepalive
	// failure budget (0 when unset). The transport closes a
	// multiplexed client after that many unanswered keepalives.
	ServerAliveCountMax int
	// ControlMaster records -M or -o ControlMaster=yes (any value
	// other than no). It selects the cached-client transport.
	ControlMaster bool
	// ControlPersist records -o ControlPersist with a value other
	// than no/never. Like ControlMaster it selects the cached
	// client; the socket path itself is kept only for parity.
	ControlPersist bool
	// ControlPersistDuration is the finite persistence from
	// -o ControlPersist=<seconds-or-duration>. Zero means the
	// cached client lives for the binary's lifetime, as with
	// ControlPersist=yes.
	ControlPersistDuration time.Duration
	// ControlSocketPath is the -S / -o ControlPath= value. The SDK
	// has no control sockets; multiplexing uses an in-process client
	// cache keyed by user and target instead, so this is kept only
	// so the argv round-trips losslessly.
	ControlSocketPath string
	// Background records -f (run in the background). With no remote
	// command it means establish-only (dial and return 0).
	Background bool
	// NoCommand records -N (do not execute a remote command). With
	// it the transport dials (and caches when multiplexing is on)
	// and returns 0 without running anything.
	NoCommand bool
	// RemoteCommand holds the argv words after the destination, in
	// order. The transport joins them with single spaces into the
	// exec string, exactly as the ssh binary joins them before the
	// remote shell runs them. A single RunCommand string passed as
	// one element is therefore preserved verbatim. A "bash -s" probe
	// is ["bash", "-s"] joined to "bash -s" with stdin as the script.
	RemoteCommand []string
}

// ConfigFromArgs parses the final ssh argv (excluding ssh itself, for
// example BaseArgs plus destination plus remote command) into one
// Config. It is a pure function of argv: no files, no network.
//
// Options may appear in any order before the destination and support
// both separate (-o VALUE, -i PATH) and attached (-oVALUE, -iPATH)
// forms for values, plus the bundled -MNf form the control-master
// builder emits. After the destination every remaining word is a
// RemoteCommand word, even when it starts with "-". A "--" before the
// destination ends option parsing.
//
// Every option the builders produce is translated; anything else is
// an error so callers never silently downgrade (unknown -o name,
// unknown flag, malformed value, missing value, bad port, missing
// destination). The one exception is placement: ControlSocketPath
// parses but the SDK transport ignores it for multiplexing (see
// ControlSocketPath).
//
// Returns: the parsed config with Port defaulted to 22, or an error
// prefixed "ssh: parse args: ".
func ConfigFromArgs(args []string) (Config, error) {
	if len(args) == 0 {
		return Config{}, fmt.Errorf("ssh: parse args: empty arguments")
	}
	cfg := Config{Port: 22}
	foundDest := false
	for i := 0; i < len(args); {
		arg := args[i]
		if strings.ContainsRune(arg, '\x00') {
			return Config{}, fmt.Errorf("ssh: parse args: argument contains NUL byte")
		}
		if foundDest {
			cfg.RemoteCommand = append(cfg.RemoteCommand, arg)
			i++
			continue
		}
		if arg == "--" {
			i++
			if i >= len(args) {
				return Config{}, fmt.Errorf("ssh: parse args: missing destination")
			}
			if strings.ContainsRune(args[i], '\x00') {
				return Config{}, fmt.Errorf("ssh: parse args: argument contains NUL byte")
			}
			if err := parseDest(args[i], &cfg); err != nil {
				return Config{}, err
			}
			foundDest = true
			i++
			continue
		}
		if len(arg) >= 2 && arg[0] == '-' && arg != "-" {
			next, err := parseOptionArg(args, i, &cfg)
			if err != nil {
				return Config{}, err
			}
			i = next
			continue
		}
		if err := parseDest(arg, &cfg); err != nil {
			return Config{}, err
		}
		foundDest = true
		i++
	}
	if !foundDest {
		return Config{}, fmt.Errorf("ssh: parse args: missing destination")
	}
	return cfg, nil
}

// parseDest splits one destination word (user@host or host) into cfg.
// The destination user wins over any earlier -l / -o User= value, in
// parse order.
func parseDest(dest string, cfg *Config) error {
	if dest == "" {
		return fmt.Errorf("ssh: parse args: empty destination")
	}
	host := dest
	if idx := strings.LastIndex(dest, "@"); idx >= 0 {
		user, h := dest[:idx], dest[idx+1:]
		if user == "" {
			return fmt.Errorf("ssh: parse args: destination %q has an empty user", dest)
		}
		if h == "" {
			return fmt.Errorf("ssh: parse args: destination %q has an empty host", dest)
		}
		cfg.User = user
		host = h
	}
	host = stripBrackets(host)
	if host == "" {
		return fmt.Errorf("ssh: parse args: destination %q has an empty host", dest)
	}
	cfg.Host = host
	return nil
}

// stripBrackets removes one pair of surrounding [ ] from a bracketed
// IPv6 host ("[::1]" -> "::1"). Anything else is returned unchanged.
func stripBrackets(host string) string {
	if len(host) >= 2 && host[0] == '[' && host[len(host)-1] == ']' {
		return host[1 : len(host)-1]
	}
	return host
}

// parseOptionArg consumes the option at args[i] (which starts with
// "-") and returns the index of the next unconsumed word.
func parseOptionArg(args []string, i int, cfg *Config) (int, error) {
	arg := args[i]
	// Value flags first so attached forms (-oKEY=..., -iPATH, ...) win
	// over the -MNf bundle check.
	switch {
	case arg == "-o":
		if i+1 >= len(args) {
			return 0, fmt.Errorf("ssh: parse args: -o requires a value")
		}
		if strings.ContainsRune(args[i+1], '\x00') {
			return 0, fmt.Errorf("ssh: parse args: argument contains NUL byte")
		}
		if err := applyOption(cfg, args[i+1]); err != nil {
			return 0, err
		}
		return i + 2, nil
	case strings.HasPrefix(arg, "-o"):
		if err := applyOption(cfg, arg[2:]); err != nil {
			return 0, err
		}
		return i + 1, nil
	case arg == "-i":
		if i+1 >= len(args) {
			return 0, fmt.Errorf("ssh: parse args: -i requires a value")
		}
		if strings.ContainsRune(args[i+1], '\x00') {
			return 0, fmt.Errorf("ssh: parse args: argument contains NUL byte")
		}
		if err := addIdentity(cfg, args[i+1]); err != nil {
			return 0, err
		}
		return i + 2, nil
	case strings.HasPrefix(arg, "-i"):
		if err := addIdentity(cfg, arg[2:]); err != nil {
			return 0, err
		}
		return i + 1, nil
	case arg == "-p":
		if i+1 >= len(args) {
			return 0, fmt.Errorf("ssh: parse args: -p requires a value")
		}
		if err := setPort(cfg, args[i+1]); err != nil {
			return 0, err
		}
		return i + 2, nil
	case strings.HasPrefix(arg, "-p"):
		if err := setPort(cfg, arg[2:]); err != nil {
			return 0, err
		}
		return i + 1, nil
	case arg == "-l":
		if i+1 >= len(args) {
			return 0, fmt.Errorf("ssh: parse args: -l requires a value")
		}
		if strings.ContainsRune(args[i+1], '\x00') {
			return 0, fmt.Errorf("ssh: parse args: argument contains NUL byte")
		}
		if args[i+1] == "" {
			return 0, fmt.Errorf("ssh: parse args: -l user is empty")
		}
		cfg.User = args[i+1]
		return i + 2, nil
	case strings.HasPrefix(arg, "-l"):
		user := arg[2:]
		if user == "" {
			return 0, fmt.Errorf("ssh: parse args: -l user is empty")
		}
		cfg.User = user
		return i + 1, nil
	case arg == "-S":
		if i+1 >= len(args) {
			return 0, fmt.Errorf("ssh: parse args: -S requires a value")
		}
		if strings.ContainsRune(args[i+1], '\x00') {
			return 0, fmt.Errorf("ssh: parse args: argument contains NUL byte")
		}
		if err := setControlPath(cfg, args[i+1]); err != nil {
			return 0, err
		}
		return i + 2, nil
	case strings.HasPrefix(arg, "-S"):
		if err := setControlPath(cfg, arg[2:]); err != nil {
			return 0, err
		}
		return i + 1, nil
	}
	// Only -M, -N and -f (alone or bundled, as -MNf) remain. Anything
	// with another letter is an untranslatable flag.
	for _, r := range arg[1:] {
		switch r {
		case 'M':
			cfg.ControlMaster = true
		case 'N':
			cfg.NoCommand = true
		case 'f':
			cfg.Background = true
		default:
			return 0, fmt.Errorf("ssh: parse args: unknown option %q", arg)
		}
	}
	return i + 1, nil
}

// applyOption applies one -o value ("KEY=VALUE", KEY matched
// case-insensitively) to cfg. Unknown names and untranslatable values
// are errors so a caller never silently downgrades.
func applyOption(cfg *Config, opt string) error {
	eq := strings.Index(opt, "=")
	if eq < 0 {
		return fmt.Errorf("ssh: parse args: malformed option %q (want KEY=VALUE)", opt)
	}
	key := strings.ToLower(opt[:eq])
	value := opt[eq+1:]
	switch key {
	case "batchmode":
		v, err := parseYesNo(value)
		if err != nil {
			return fmt.Errorf("ssh: parse args: BatchMode %q: %w", value, err)
		}
		cfg.BatchMode = v
	case "stricthostkeychecking":
		lower := strings.ToLower(value)
		switch lower {
		case "yes", "no", "ask", "accept-new", "off", "on":
		default:
			return fmt.Errorf("ssh: parse args: unsupported StrictHostKeyChecking value %q", value)
		}
		cfg.StrictHostKeyChecking = lower
	case "connecttimeout":
		d, err := parseSeconds(value)
		if err != nil {
			return fmt.Errorf("ssh: parse args: ConnectTimeout %q: %w", value, err)
		}
		cfg.ConnectTimeout = d
	case "serveraliveinterval":
		d, err := parseSeconds(value)
		if err != nil {
			return fmt.Errorf("ssh: parse args: ServerAliveInterval %q: %w", value, err)
		}
		cfg.ServerAliveInterval = d
	case "serveralivecountmax":
		n, err := strconv.Atoi(strings.TrimSpace(value))
		if err != nil {
			return fmt.Errorf("ssh: parse args: ServerAliveCountMax %q is not a number", value)
		}
		if n < 0 {
			return fmt.Errorf("ssh: parse args: ServerAliveCountMax %q is negative", value)
		}
		cfg.ServerAliveCountMax = n
	case "controlmaster":
		lower := strings.ToLower(value)
		switch lower {
		case "yes", "auto", "autoask", "always", "ask":
			cfg.ControlMaster = true
		case "no":
			cfg.ControlMaster = false
		default:
			return fmt.Errorf("ssh: parse args: unsupported ControlMaster value %q", value)
		}
	case "controlpersist":
		if err := setControlPersist(cfg, value); err != nil {
			return err
		}
	case "port":
		return setPort(cfg, value)
	case "user":
		if value == "" {
			return fmt.Errorf("ssh: parse args: User is empty")
		}
		cfg.User = value
	case "controlpath":
		return setControlPath(cfg, value)
	case "identityfile":
		return addIdentity(cfg, value)
	default:
		return fmt.Errorf("ssh: parse args: unknown option %q", opt)
	}
	return nil
}

// addIdentity appends one identity path. Newlines are rejected like
// the builders reject them: they are never meaningful in a path and
// the SDK would only fail later with a confusing error.
func addIdentity(cfg *Config, path string) error {
	if path == "" {
		return fmt.Errorf("ssh: parse args: identity path is empty")
	}
	if strings.ContainsAny(path, "\x00\n") {
		return fmt.Errorf("ssh: parse args: identity path contains a forbidden byte")
	}
	cfg.IdentityFiles = append(cfg.IdentityFiles, path)
	return nil
}

// setPort parses and stores a TCP port (1-65535).
func setPort(cfg *Config, value string) error {
	n, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil {
		return fmt.Errorf("ssh: parse args: port %q is not a number", value)
	}
	if n < 1 || n > 65535 {
		return fmt.Errorf("ssh: parse args: port %d is out of range", n)
	}
	cfg.Port = n
	return nil
}

// setControlPath stores a -S / -o ControlPath= value.
func setControlPath(cfg *Config, path string) error {
	if path == "" {
		return fmt.Errorf("ssh: parse args: control path is empty")
	}
	if strings.ContainsAny(path, "\x00\n") {
		return fmt.Errorf("ssh: parse args: control path contains a forbidden byte")
	}
	cfg.ControlSocketPath = path
	return nil
}

// setControlPersist applies -o ControlPersist=<value>. yes/always mean
// cache for the binary's lifetime; a seconds integer or a Go duration
// (for example 10m) means cache for that long; no/never disable it.
func setControlPersist(cfg *Config, value string) error {
	raw := strings.TrimSpace(value)
	lower := strings.ToLower(raw)
	switch lower {
	case "yes", "always":
		cfg.ControlPersist = true
		cfg.ControlPersistDuration = 0
		return nil
	case "no", "never":
		cfg.ControlPersist = false
		cfg.ControlPersistDuration = 0
		return nil
	}
	if n, err := strconv.Atoi(raw); err == nil {
		if n < 0 {
			return fmt.Errorf("ssh: parse args: ControlPersist %q is negative", value)
		}
		cfg.ControlPersist = true
		cfg.ControlPersistDuration = time.Duration(n) * time.Second
		return nil
	}
	if d, err := time.ParseDuration(raw); err == nil {
		if d < 0 {
			return fmt.Errorf("ssh: parse args: ControlPersist %q is negative", value)
		}
		cfg.ControlPersist = true
		cfg.ControlPersistDuration = d
		return nil
	}
	return fmt.Errorf("ssh: parse args: unsupported ControlPersist value %q", value)
}

// parseYesNo parses the ssh boolean spelling (yes/no, plus the
// on/off/true/false aliases) used by BatchMode.
func parseYesNo(value string) (bool, error) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "yes", "on", "true", "1":
		return true, nil
	case "no", "off", "false", "0":
		return false, nil
	default:
		return false, fmt.Errorf("want yes/no")
	}
}

// parseSeconds parses an ssh timeout/interval value: a whole number of
// seconds (ssh's canonical form, including 0 for "none") or a Go
// duration such as "8s". Negative values are rejected.
func parseSeconds(value string) (time.Duration, error) {
	raw := strings.TrimSpace(value)
	if raw == "" {
		return 0, fmt.Errorf("want seconds")
	}
	if n, err := strconv.Atoi(raw); err == nil {
		if n < 0 {
			return 0, fmt.Errorf("want non-negative seconds")
		}
		return time.Duration(n) * time.Second, nil
	}
	if d, err := time.ParseDuration(raw); err == nil {
		if d < 0 {
			return 0, fmt.Errorf("want non-negative duration")
		}
		return d, nil
	}
	return 0, fmt.Errorf("want seconds")
}
