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
}

// translateInverse rewrites a journaled shell-function inverse to a
// "<self> _undo <fn> <args>" self-execution; anything else is replayed
// verbatim (snapshot restores, raw commands, and oracle inline scripts).
func translateInverse(inverse string) string {
	name, rest, _ := strings.Cut(inverse, " ")
	if !undoSteps[name] {
		return inverse
	}
	self, err := os.Executable()
	if err != nil || self == "" {
		return inverse
	}
	if rest == "" {
		return bashQuote(self) + " _undo " + bashQuote(name)
	}
	return bashQuote(self) + " _undo " + bashQuote(name) + " " + rest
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
