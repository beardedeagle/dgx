package tx

import (
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strings"
)

// journalLine matches one journal entry line: RB_STACK+=( <quoted inverse> ).
var journalLinePattern = regexp.MustCompile(`^RB_STACK\+=\( (.*) \)$`)

// loadJournal reads the journal file. A missing file yields an empty slice;
// a malformed line is a hard error. The format is the original implementation's: one
// `RB_STACK+=( <quoted> )` per line, where <quoted> is bash %q-quoted.
func loadJournal(path string) ([]string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("tx: read journal: %w", err)
	}
	var inverses []string
	for i, line := range strings.Split(string(raw), "\n") {
		if line == "" {
			continue
		}
		m := journalLinePattern.FindStringSubmatch(line)
		if m == nil {
			return nil, fmt.Errorf("tx: malformed journal line %d: %q", i+1, line)
		}
		inverse, err := unquoteBashLine(m[1])
		if err != nil {
			return nil, fmt.Errorf("tx: malformed journal line %d: %w", i+1, err)
		}
		inverses = append(inverses, inverse)
	}
	return inverses, nil
}

// unquoteBashLine parses one bash %q-quoted string. It understands the
// shapes bash %q produces: an unquoted simple string, a single-quoted
// string with the '\” escape, a backslash-quoted string (every unsafe
// character backslash-escaped, the double-quoted form journal_cmd
// produces), and a best-effort double-quoted form.
func unquoteBashLine(s string) (string, error) {
	if s == "" {
		return "", nil
	}
	if strings.HasPrefix(s, "'") && strings.HasSuffix(s, "'") && len(s) >= 2 {
		inner := s[1 : len(s)-1]
		return strings.ReplaceAll(inner, `'\''`, `'`), nil
	}
	if strings.HasPrefix(s, "$'") && strings.HasSuffix(s, "'") && len(s) >= 3 {
		return strings.ReplaceAll(s[2:len(s)-1], `\'`, `'`), nil
	}
	if strings.Contains(s, "\\") {
		// Backslash-quoted form: decode each escape to the bare character
		// (bash never leaves a backslash before a shell-safe character).
		var b strings.Builder
		for i := 0; i < len(s); i++ {
			if s[i] != '\\' || i+1 >= len(s) {
				b.WriteByte(s[i])
				continue
			}
			i++
			b.WriteByte(s[i])
		}
		return b.String(), nil
	}
	if strings.HasPrefix(s, `"`) && strings.HasSuffix(s, `"`) && len(s) >= 2 {
		inner := s[1 : len(s)-1]
		var b strings.Builder
		for i := 0; i < len(inner); i++ {
			if inner[i] != '\\' || i+1 >= len(inner) {
				b.WriteByte(inner[i])
				continue
			}
			i++
			switch inner[i] {
			case '$', '"', '\\', '`', '!', '_', '/', ' ', '\n', '\r', '\t', '*', '?', '[', ']', '{', '}', '(', ')', ';', '&', '|', '<', '>', '~', '#', '%', '^', ':', ',', '+', '=', '@':
				b.WriteByte(inner[i])
			case '0': // \0
				b.WriteByte(0)
			default:
				b.WriteByte('\\')
				b.WriteByte(inner[i])
			}
		}
		return b.String(), nil
	}
	return s, nil
}

// undoSteps are the recorded function names Rollback knows how to execute
// through the binary's own _undo dispatcher (their Go implementations live
// in the commands package; this package only rewrites the command words).
var undoSteps = map[string]bool{
	"restore_service":          true,
	"restore_governor":         true,
	"remove_docker_membership": true,
	"state_set":                true,
	"nccl_clean_move":          true,
	"serving_restore":          true,
	"nccl_discard_stage":       true,
	"roce_ipv4_set":            true,
	"policy_state":             true,
	"mtu_rollback":             true,
	"rollback_peer":            true,
}

// translateInverse rewrites a journaled inverse for replay in a fresh bash
// process. Shell-function inverses become "<self> _undo <fn> <args>"; the
// oracle's file_snapshot restore becomes a bash shim that execs the current
// binary's _restore-snapshot; stale snapshot self-executions get the current
// binary path; anything else is replayed verbatim.
func translateInverse(inverse string) string {
	name, rest, _ := strings.Cut(inverse, " ")
	if name == "file_snapshot" {
		if shim, ok := fileSnapshotShim(); ok {
			return shim + inverse
		}
	}
	if undoSteps[name] {
		self, err := os.Executable()
		if err != nil || self == "" {
			return inverse
		}
		if rest == "" {
			return bashQuote(self) + " _undo " + bashQuote(name)
		}
		return bashQuote(self) + " _undo " + bashQuote(name) + " " + rest
	}
	if self, err := os.Executable(); err == nil && self != "" {
		if rewritten, ok := rewriteSnapshotSelf(inverse, self); ok {
			return rewritten
		}
	}
	return inverse
}

// fileSnapshotShim defines a file_snapshot shell function that restores one
// oracle snapshot via the current binary. The original inverse runs verbatim
// after it, so bash performs the word splitting (spaces and quoting stay
// handled by the shell, never by parsing here).
func fileSnapshotShim() (string, bool) {
	self, err := os.Executable()
	if err != nil || self == "" {
		return "", false
	}
	q := bashQuote(self)
	shim := "file_snapshot() { if [ \"${1:-}\" = \"restore\" ]; then " +
		"__fs_dir=\"${2:-}\"; __fs_path=\"${3:-}\"; __fs_priv=\"${4:-}\"; " +
		"__fs_run=\"$(dirname -- \"$__fs_dir\")\"; " +
		"if [ \"$__fs_priv\" = \"root\" ]; then sudo " + q + " _restore-snapshot \"$__fs_run\" \"$__fs_path\"; " +
		"else " + q + " _restore-snapshot \"$__fs_run\" \"$__fs_path\"; fi; " +
		"else echo \"file_snapshot $1 not supported\" >&2; return 1; fi; }\n"
	return shim, true
}

// splitFirstWord returns the first shell word of s (raw, with any quoting)
// and the remainder after it (leading separators stripped).
func splitFirstWord(s string) (word, rest string, ok bool) {
	i := 0
	for i < len(s) && (s[i] == ' ' || s[i] == '\t') {
		i++
	}
	if i >= len(s) {
		return "", "", false
	}
	start := i
	for i < len(s) {
		c := s[i]
		if c == ' ' || c == '\t' {
			break
		}
		if c == '\\' {
			i += 2
			if i > len(s) {
				i = len(s)
			}
			continue
		}
		if c == '\'' {
			i++
			for i < len(s) && s[i] != '\'' {
				i++
			}
			if i < len(s) {
				i++
			}
			continue
		}
		if c == '"' {
			i++
			for i < len(s) {
				if s[i] == '\\' {
					i += 2
					continue
				}
				if s[i] == '"' {
					i++
					break
				}
				i++
			}
			continue
		}
		if c == '$' && i+1 < len(s) && s[i+1] == '\'' {
			i += 2
			for i < len(s) {
				if s[i] == '\\' {
					i += 2
					continue
				}
				if s[i] == '\'' {
					i++
					break
				}
				i++
			}
			continue
		}
		i++
	}
	word = s[start:i]
	j := i
	for j < len(s) && (s[j] == ' ' || s[j] == '\t') {
		j++
	}
	return word, s[j:], true
}

// rewriteSnapshotSelf replaces the recorded binary path of a
// _restore-snapshot inverse (optionally behind sudo) with the current self,
// so moving or upgrading the binary does not break replay.
func rewriteSnapshotSelf(inverse, self string) (string, bool) {
	w1, r1, ok := splitFirstWord(inverse)
	if !ok {
		return "", false
	}
	d1, err := unquoteBashLine(w1)
	if err != nil {
		return "", false
	}
	if d1 == "sudo" {
		_, r2, ok2 := splitFirstWord(r1)
		if !ok2 {
			return "", false
		}
		w3, r3, ok3 := splitFirstWord(r2)
		if !ok3 {
			return "", false
		}
		d3, err := unquoteBashLine(w3)
		if err != nil || d3 != "_restore-snapshot" {
			return "", false
		}
		out := "sudo " + bashQuote(self) + " " + w3
		if r3 != "" {
			out += " " + r3
		}
		return out, true
	}
	w2, r2, ok2 := splitFirstWord(r1)
	if !ok2 {
		return "", false
	}
	d2, err := unquoteBashLine(w2)
	if err != nil || d2 != "_restore-snapshot" {
		return "", false
	}
	out := bashQuote(self) + " " + w2
	if r2 != "" {
		out += " " + r2
	}
	return out, true
}

// runInverse replays one inverse in a fresh bash process, mirroring the
// original implementation's run_inverse: declare the context, then run the snippet with
// -euo pipefail and BASH_ENV disabled. Output is appended to the recovery log.
func (t *Tx) runInverse(inverse, logPath string) error {
	if t == nil {
		return fmt.Errorf("tx: no transaction")
	}
	var ctx []byte
	// The original implementation declares the context before replaying; the port records the
	// same declarations (RUN_ID/RUN_DIR) through the same RunDir.
	if ctx = t.SourceContext(); ctx == nil {
		ctx = []byte{}
	}
	var script strings.Builder
	script.WriteString("set -euo pipefail\n")
	if len(ctx) > 0 {
		script.Write(ctx)
		if !strings.HasSuffix(string(ctx), "\n") {
			script.WriteByte('\n')
		}
	}
	// Recorded shell-function inverses (restore_service, serving_restore,
	// ...) are translated to the binary's own _undo dispatcher so the
	// replay process can execute them without the oracle's functions.
	script.WriteString(translateInverse(inverse))
	script.WriteByte('\n')

	cmd := exec.Command("bash", "-c", script.String())
	// Self-exec undo steps (_undo dispatch) read their run context from
	// the environment; the shell context above only declares shell vars.
	cmd.Env = append(os.Environ(), "BASH_ENV=/dev/null",
		"SPARK_RUN_ID="+t.RunID, "RUN_ID="+t.RunID, "RUN_DIR="+t.RunDir, "LOG_DIR="+t.LogDir)
	cmd.Stdin = nil
	// The original implementation appends inverse output to the recovery log.
	logFile, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return fmt.Errorf("tx: open recovery log %s: %w", logPath, err)
	}
	defer func() { _ = logFile.Close() }()
	cmd.Stdout = logFile
	cmd.Stderr = logFile

	if err := cmd.Run(); err != nil {
		return fmt.Errorf("tx: undo %q: %w", inverse, err)
	}
	return nil
}
