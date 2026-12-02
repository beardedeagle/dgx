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

func TestCommandsReportNotImplemented(t *testing.T) {
	for _, cmd := range []string{"install-deps", "pair", "self", "grant", "bench",
		"autotune", "build-nccl", "test-nccl", "tune-nccl", "clean-nccl",
		"tune-inference", "purge", "setup-vllm", "vllm-up", "vllm-down",
		"sglang-up", "sglang-down", "tune-sysctl", "tune-limits", "tune-gpu",
		"tune-oom", "tune-swap", "tune-cpu", "tune-fstab", "tune-docker",
		"harden-sudo", "harden-sshd", "roce-ipv4-only", "sync-models",
		"mac", "_run-command", "_client-serve", "_refresh-env",
		"_register-existing", "_verify-existing", "_prepare-peer", "_prepare-commit",
		"_commit-local", "_state-publish", "_grant-local", "_trust-local",
		"_check-pair-network", "_purge-local", "_docker-group"} {
		code, stdout, stderr := run(cmd)
		if code != 1 {
			t.Errorf("%s: exit code = %d, want 1", cmd, code)
		}
		if !strings.Contains(stderr, "not yet implemented") {
			t.Errorf("%s: stderr = %q, want it to contain 'not yet implemented'", cmd, stderr)
		}
		if stdout != "" {
			t.Errorf("%s: stdout = %q, want empty", cmd, stdout)
		}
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
		"Run with the spark-mac companion next to this file.", "(Integrated here; not yet implemented.)",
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
	if !strings.Contains(stderr, "Error: ibdev2netdev missing") {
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

func TestRollbackLocalInvalidID(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	code, _, stderr := run("_rollback-local", "not-a-run-id")
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if !strings.Contains(stderr, "Recovery requires the original run identifier.") {
		t.Errorf("stderr = %q, want it to mention the run identifier", stderr)
	}
}

func TestRollbackLocalNoRunID(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	code, _, stderr := run("_rollback-local")
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if !strings.Contains(stderr, "Recovery requires the original run identifier.") {
		t.Errorf("stderr = %q, want it to mention the run identifier", stderr)
	}
}

func TestRollbackLocalMissingRun(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	code, _, stderr := run("_rollback-local", "0123456789abcdef0123456789abcdef")
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	if stderr == "" {
		t.Error("stderr should explain the failure")
	}
}

// TestRollbackLocalEndToEnd exercises the real recovery path: arm a fixture
// run (journaling a file delete), then dispatch `_rollback-local <id>`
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

	code, _, stderr := run("_rollback-local", runID)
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

	code, _, _ := run("_rollback-local", runID)
	if code != 1 {
		t.Errorf("exit code = %d, want 1", code)
	}
	// The run directory retains its journal but no rolled-back marker.
	if _, err := os.Stat(filepath.Join(logDir, "run-"+runID, "rolled-back")); err == nil {
		t.Error("rolled-back marker must not exist after a failed rollback")
	}
}
