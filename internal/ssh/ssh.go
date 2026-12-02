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
	"strings"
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
