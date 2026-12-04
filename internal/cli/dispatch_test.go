package cli

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/tx"
)

// run invokes Run with captured streams and returns the exit code, stdout and
// stderr.
func run(argv ...string) (int, string, string) {
	var stdout, stderr bytes.Buffer
	code := Run(argv, &stdout, &stderr)
	return code, stdout.String(), stderr.String()
}

func TestVersionOutput(t *testing.T) {
	for _, spellings := range [][]string{{"--version"}, {"version"}, {"-v"}} {
		code, stdout, stderr := run(spellings...)
		if code != 0 {
			t.Errorf("%v: exit code = %d, want 0", spellings, code)
		}
		if stdout != "dgx "+Version+"\n" {
			t.Errorf("%v: stdout = %q, want %q", spellings, stdout, "dgx "+Version+"\n")
		}
		if stderr != "" {
			t.Errorf("%v: stderr = %q, want empty", spellings, stderr)
		}
	}
}

func TestHelpOutput(t *testing.T) {
	for _, spellings := range [][]string{{"--help"}, {"help"}, {"-h"}} {
		code, stdout, stderr := run(spellings...)
		if code != 0 {
			t.Errorf("%v: exit code = %d, want 0", spellings, code)
		}
		if stdout != Usage() {
			t.Errorf("%v: stdout does not match Usage()", spellings)
		}
		if stderr != "" {
			t.Errorf("%v: stderr = %q, want empty", spellings, stderr)
		}
	}
}

func TestUnknownCommandMirrorsCatchAll(t *testing.T) {
	code, stdout, _ := run("--not-a-command")
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if stdout != Usage() {
		t.Error("stdout does not match Usage()")
	}
}

func TestNoArgumentsMirrorsCatchAll(t *testing.T) {
	code, stdout, _ := run()
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if stdout != Usage() {
		t.Error("stdout does not match Usage()")
	}
}

// TestFinishTailAcceptsAndClears: a successful handler's run is finished
// (accepted done, artifacts dropped) and the active pointer cleared, so
// the next mutating command proceeds.
func TestFinishTailAcceptsAndClears(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	logDir := tx.LogDirFor(home)
	tr, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	runID := tr.RunID
	if code := finishTail(0, &bytes.Buffer{}); code != 0 {
		t.Fatalf("finishTail(0) = %d, want 0", code)
	}
	decision, _, err := tx.DecisionRecord(logDir, runID)
	if err != nil || decision != tx.DecisionAccepted {
		t.Errorf("decision = %q, %v, want accepted", decision, err)
	}
	record, err := os.ReadFile(filepath.Join(logDir, "decision-"+runID))
	if err != nil {
		t.Fatalf("read decision: %v", err)
	}
	if string(record) != runID+" accepted done\n" {
		t.Errorf("decision record = %q, want accepted done", record)
	}
	if _, err := os.Stat(filepath.Join(logDir, "accepted-"+runID)); !os.IsNotExist(err) {
		t.Errorf("accepted dir retained: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(logDir, "active"))
	if err == nil && strings.TrimSpace(string(raw)) != "" {
		t.Errorf("active = %q, want cleared", raw)
	}
	tr2, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("second Arm: %v", err)
	}
	tr2.Release()
}

// TestFinishTailFailureRollsBack: a failed handler's run is rolled back
// (abort decision, journal undone) instead of left pending.
func TestFinishTailFailureRollsBack(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	logDir := tx.LogDirFor(home)
	fixture := filepath.Join(home, "fixture-file")
	if err := os.WriteFile(fixture, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	tr, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	runID := tr.RunID
	if err := tr.Journal("rm -f -- " + fixture); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	var serr bytes.Buffer
	if code := finishTail(1, &serr); code != 1 {
		t.Fatalf("finishTail(1) = %d, want 1", code)
	}
	decision, _, err := tx.DecisionRecord(logDir, runID)
	if err != nil || decision != tx.DecisionAbort {
		t.Errorf("decision = %q, want abort", decision)
	}
	if _, err := os.Stat(fixture); !os.IsNotExist(err) {
		t.Error("fixture survived the failed run's rollback")
	}
}

// TestNoStubbedCommands pins that every command in the dispatch table has
// a real implementation: running one with no arguments must never report
// the not-implemented diagnostic. Commands that validate before acting die
// with usage/validation output; the point here is the diagnostic itself.
func TestNoStubbedCommands(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	for _, cmd := range []string{
		"sync-models", "_client-serve", "_prepare-commit", "_commit-local",
		"_check-pair-network"} {
		_, _, stderr := run(cmd)
		if strings.Contains(stderr, "not yet implemented") {
			t.Errorf("%s: stderr = %q, want a real implementation (no stub diagnostic)", cmd, stderr)
		}
	}
}

func TestMacDispatchStripsCommand(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	code, _, stderr := run("mac")
	if code != 2 || !strings.Contains(stderr, "missing command") {
		t.Errorf("code = %d stderr = %q, want missing-command usage", code, stderr)
	}
}

func TestForwardDispatch(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	code, _, stderr := run("_forward")
	if code != 1 || !strings.Contains(stderr, "want head") {
		t.Errorf("code = %d stderr = %q, want forward usage", code, stderr)
	}
}

// TestHelpMatchesReferenceUsage re-derives the usage text straight from the
// reference script with the same awk invocation the original usage() uses,
// and fails if the embedded help text drifts from it. The reference script
// lives outside this repository; when it is absent (standalone build) the
// test skips instead of failing. dgx differs from the reference only in
// the invocation line (Usage + quickstart lines) and the stale companion
// sentence, which the expected transform accounts for.
func TestHelpMatchesReferenceUsage(t *testing.T) {
	referencePath := filepath.Join("..", "..", "..", "spark-pair-setup.sh")
	if _, err := os.Stat(referencePath); err != nil {
		t.Skipf("reference script absent (%v), standalone build", err)
	}
	// The original implementation's usage() is:
	//   awk 'NR==1 && /^#!/ {next} /^#/ {sub(/^# ?/,""); print; next} {exit}' "$0"
	// where $0 is this script. Invoke the same awk program against it.
	cmd := exec.Command("awk", `NR==1 && /^#!/ {next} /^#/ {sub(/^# ?/,""); print; next} {exit}`, referencePath)
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("awk usage() failed: %v", err)
	}
	want := strings.NewReplacer(
		"bash spark-pair-setup.sh ", "dgx ",
		"Run with the spark-mac companion next to this file.", "(Integrated here.)",
		"_rollback-local <run-id>", "recover <run-id>",
	).Replace(string(out))
	if want != Usage() {
		t.Error("embedded help text drifted from the reference usage output")
	}
}

// TestDoctorWithoutFabric asserts doctor's failure contract on a host
// without the fabric tools: die-style message, exit 1.
func TestDoctorWithoutFabric(t *testing.T) {
	code, stdout, stderr := run("doctor")
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if stdout != "" {
		t.Errorf("doctor stdout = %q, want empty on failure (die precedes output)", stdout)
	}
	if !strings.Contains(stderr, "Error: no interfaces Up per ibdev2netdev") {
		t.Errorf("stderr = %q, want the detect_ifaces die message", stderr)
	}
}

// TestCheckWithoutFabric asserts check's verdict contract when the fabric is
// absent: FAIL lines, a no-peers note, the blocker summary, exit 1.
func TestCheckWithoutFabric(t *testing.T) {
	code, stdout, _ := run("check")
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	for _, want := range []string{
		"  FAIL  ibdev2netdev missing",
		"  FAIL  no QSFP interfaces Up",
		"no peers given, no roster yet",
		"Preflight found blockers (see FAIL lines).",
	} {
		if !strings.Contains(stdout, want) {
			t.Errorf("check stdout = %q, want it to contain %q", stdout, want)
		}
	}
}

func TestRecoverInvalidID(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	code, _, stderr := run("recover", "not-a-run-id")
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if !strings.Contains(stderr, "Recovery requires the original run identifier.") {
		t.Errorf("stderr = %q, want it to mention the run identifier", stderr)
	}
}

func TestRollbackLocalNoRunID(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	code, _, stderr := run("recover")
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if !strings.Contains(stderr, "Recovery requires the original run identifier.") {
		t.Errorf("stderr = %q, want it to mention the run identifier", stderr)
	}
}

func TestRollbackLocalMissingRun(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	code, _, stderr := run("recover", "0123456789abcdef0123456789abcdef")
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if stderr == "" {
		t.Error("stderr should explain the failure")
	}
}

// TestRollbackLocalEndToEnd exercises the real recovery path: arm a fixture
// run (journaling a file delete), then dispatch `recover <id>`
// through Run, exactly as the binary does.
func TestRollbackLocalEndToEnd(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	home := os.Getenv("HOME")
	logDir := filepath.Join(home, ".spark-pair-logs")

	fixture := filepath.Join(home, "fixture-file")
	if err := os.WriteFile(fixture, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}

	txFixture, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm fixture run: %v", err)
	}
	if err := txFixture.Journal("rm -f -- " + fixture); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	runID := txFixture.RunID
	txFixture.Release()

	code, _, stderr := run("recover", runID)
	if code != 0 {
		t.Errorf("exit code = %d, want 0", code)
	}
	if !strings.Contains(stderr, "Failure; rolling back this run's changes (newest first):") {
		t.Errorf("stderr = %q, want the original implementation rollback header", stderr)
	}
	if !strings.Contains(stderr, "Recorded restoration steps succeeded") {
		t.Errorf("stderr = %q, want the original implementation rollback completion line", stderr)
	}
	if _, err := os.Stat(fixture); !os.IsNotExist(err) {
		t.Errorf("fixture file should be deleted by the rolled-back inverse")
	}
	decision, _, err := tx.DecisionRecord(logDir, runID)
	if err != nil {
		t.Fatalf("DecisionRecord: %v", err)
	}
	if decision != tx.DecisionAbort {
		t.Errorf("decision = %q, want abort", decision)
	}
}

// TestRollbackLocalFailureReportsError checks exit code and snapshot
// retention when an inverse fails.
func TestRollbackLocalFailureReportsError(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	home := os.Getenv("HOME")
	logDir := filepath.Join(home, ".spark-pair-logs")

	txFixture, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm fixture run: %v", err)
	}
	if err := txFixture.Journal("exit 7"); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	runID := txFixture.RunID
	txFixture.Release()

	code, _, _ := run("recover", runID)
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	// The run directory retains its journal but no rolled-back marker.
	if _, err := os.Stat(filepath.Join(logDir, "run-"+runID, "rolled-back")); err == nil {
		t.Error("rolled-back marker must not exist after a failed rollback")
	}
}
