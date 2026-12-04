// Package commands implements the read-only original implementation commands whose output is
// the deliverable: doctor (host and peer diagnostics) and check (preflight
// verdicts). Every probe executes the same external command with explicit
// arguments and parses its output in Go; no shell pipelines are invoked.
//
// All functions take writers and return the exit code, mirroring the
// dispatch table's stream contract. Failures that the original implementation reports via
// die (require_not_root, detect_ifaces absence) print "Error: <detail>" to
// stderr and return 1, exactly as the original implementation does; failed probes elsewhere
// degrade to the same fallbacks the original implementation's || true and :- spellings use.
package commands

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/state"
)

// original implementation file paths mirrored verbatim (the original implementation reads these constants).
const (
	netplanFile   = "/etc/netplan/40-cx7.yaml"
	directNetplan = "/etc/netplan/40-spark-direct.yaml"
)

// requireNotRoot mirrors require_not_root: not root and not under sudo.
func requireNotRoot() bool {
	return os.Geteuid() != 0 && os.Getenv("SUDO_USER") == ""
}

// dieError builds a die-style error; the message is printed verbatim
// after the "Error: " prefix by the caller.
//
//nolint:staticcheck // verbatim die text from the original tool
func dieError(msg string) error { return errors.New(msg) }

// requireFail dies the original implementation way: "Error: <msg>" on stderr, exit 1.
func requireFail(stderr io.Writer, msg string) int {
	_, _ = fmt.Fprintf(stderr, "Error: %s\n", msg)
	return 1
}

// statePath mirrors STATE="$HOME/.spark-pair-state".
func statePath() string { return filepath.Join(os.Getenv("HOME"), ".spark-pair-state") }

// stateGet reads one key from the state ledger; a missing file or key
// reads as "" exactly as state_get does.
func stateGet(key string) string {
	ledger, err := state.Load(statePath())
	if err != nil {
		return ""
	}
	value, err := ledger.Get(key)
	if err != nil {
		return ""
	}
	return value
}

// fabricLayout reads the fabric_layout state (existing | direct | "").
func fabricLayout() string { return stateGet("fabric_layout") }

// hostsFile mirrors /etc/hosts reads the original implementation performs for peer discovery.
func hostsFile() string {
	raw, err := os.ReadFile("/etc/hosts")
	if err != nil {
		return ""
	}
	return string(raw)
}

// managerDecomposes reads a command probe's stdout into lines without a
// trailing empty entry: command substitution drops trailing newlines, so a
// single trailing newline does not add an empty final line.
func outputLines(stdout string) []string {
	if stdout == "" {
		return nil
	}
	return strings.Split(strings.TrimSuffix(stdout, "\n"), "\n")
}

// runLocal executes name with args, capturing stdout; stderr is discarded
// (the original implementation probes redirect stderr). It returns the exit code: the
// process exit code when the process ran, -1 when it could not start.
func runLocal(name string, args ...string) (string, int) {
	out, code, _ := runLocalErr(name, args...)
	return out, code
}

// runLocalErr is runLocal with the start error surfaced for callers that
// must distinguish "missing binary" from "binary ran and failed".
func runLocalErr(name string, args ...string) (stdout string, code int, err error) {
	if finish := traceExternal(name); finish != nil {
		defer func() { finish(code) }()
	}
	var buf bytes.Buffer
	cmd := exec.Command(name, args...)
	cmd.Stdout = &buf
	if err := cmd.Run(); err != nil {
		if exitErr, ok := err.(*exec.ExitError); ok {
			return buf.String(), exitErr.ExitCode(), nil
		}
		return "", -1, err
	}
	return buf.String(), 0, nil
}
