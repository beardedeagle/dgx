package cli

import (
	"bytes"
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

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

func TestDebugTrace(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	bin := t.TempDir()
	t.Setenv("PATH", bin)
	if err := os.WriteFile(filepath.Join(bin, "nvidia-smi"), []byte("#!/bin/sh\nprintf '%s\\n' 'GPU visible'\n"), 0o700); err != nil {
		t.Fatal(err)
	}

	// The explicit empty peer keeps check from consulting the host roster.
	t.Setenv("DGX_DEBUG", "")
	wantCode, wantOut, wantErr := run("check", "")
	for _, value := range []string{"0", "true", "1"} {
		t.Setenv("DGX_DEBUG", value)
		code, out, stderr := run("check", "")
		if code != wantCode || out != wantOut {
			t.Fatalf("debug %s changed check results: exit %d, stdout %q", value, code, out)
		}
		if value != "1" {
			if stderr != wantErr {
				t.Errorf("debug %s changed stderr: %q", value, stderr)
			}
			continue
		}
		for _, line := range []string{"+ dgx check\n", "+ exec nvidia-smi\n", "+ exec nvidia-smi: exit 0\n", "+ dgx check: exit "} {
			if !strings.Contains(stderr, line) {
				t.Errorf("debug trace missing %q in %q", line, stderr)
			}
		}
	}

	const private = "argument-must-stay-private"
	code, _, stderr := run(private)
	if code != 1 || !strings.Contains(stderr, "+ dgx unknown command: exit 1") || strings.Contains(stderr, private) {
		t.Errorf("unknown command trace: exit %d, stderr %q", code, stderr)
	}
}

// TestFinishTailAcceptsAndClears: a successful handler's run is finished
// (accepted done, artifacts dropped) and the active pointer cleared, so
// the next mutating command proceeds.
func TestFinishTailAcceptsAndClears(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("DGX_RUN_ID", "")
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
	t.Setenv("DGX_RUN_ID", "")
	logDir := tx.LogDirFor(home)
	fixture := filepath.Join(home, "fixture-file")

	tr, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	runID := tr.RunID
	if err := tr.Capture(fixture, false); err != nil {
		t.Fatal(err)
	}
	if err := tr.JournalRestore(fixture); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	if err := os.WriteFile(fixture, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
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

func TestRecoverClearsCompletedLocalRollback(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SUDO_USER", "")
	logDir := tx.LogDirFor(home)
	tr, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Release()
	if err := tr.Rollback(tr.LogFile, &bytes.Buffer{}); err != nil {
		t.Fatal(err)
	}
	// An interrupted rollback can leave its ownership pointer behind
	// after finishing every inverse.
	if err := os.WriteFile(filepath.Join(logDir, "active"), []byte(tr.RunID+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	tr.Release()
	if code, _, stderr := run("recover", tr.RunID); code != 0 {
		t.Fatalf("recover exited %d: %s", code, stderr)
	}
	if _, err := os.Stat(filepath.Join(logDir, "active")); !os.IsNotExist(err) {
		t.Fatalf("completed rollback retained the active pointer: %v", err)
	}
}

func TestInterruptRetainsAcceptedCleanup(t *testing.T) {
	const childRun = "DGX_TEST_ACCEPTED_CLEANUP"
	if id := os.Getenv(childRun); id != "" {
		os.Exit(Run([]string{"recover", id}, os.Stdout, os.Stderr))
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SUDO_USER", "")
	tr, err := tx.Arm(tx.LogDirFor(home), "")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tr.RunDir, "serving-retained.json"), []byte(`{"service":"vllm","txid":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","hosts":["local"],"old":{"local":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},"running":{"local":"true"}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := tr.Accept(); err != nil {
		t.Fatal(err)
	}
	tr.Release()
	bin := t.TempDir()
	for name, body := range map[string]string{
		"id":     "printf '%s\\n' docker\n",
		"docker": "touch \"$HOME/started\"\nwhile [ ! -e \"$HOME/release\" ]; do sleep .01; done\nexit 1\n",
	} {
		if err := os.WriteFile(filepath.Join(bin, name), []byte("#!/bin/sh\n"+body), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	child := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestInterruptRetainsAcceptedCleanup$")
	child.Env = append(os.Environ(), childRun+"="+tr.RunID)
	var probeLog bytes.Buffer
	child.Stdout, child.Stderr = &probeLog, &probeLog
	if err := child.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- child.Wait() }()
	defer func() { _ = os.WriteFile(filepath.Join(home, "release"), nil, 0o600) }()
	for {
		if _, err := os.Stat(filepath.Join(home, "started")); err == nil {
			break
		}
		select {
		case err := <-done:
			t.Fatalf("recovery exited before reaching cleanup: %v\n%s", err, &probeLog)
		case <-time.After(10 * time.Millisecond):
		}
	}
	if err := child.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		t.Fatalf("recovery exited while cleanup still owned its operation: %v\n%s", err, &probeLog)
	case <-time.After(150 * time.Millisecond):
	}
	if err := os.WriteFile(filepath.Join(home, "release"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	exit, ok := (<-done).(*exec.ExitError)
	if !ok || exit.ExitCode() != 130 {
		t.Fatalf("interrupted recovery result = %v\n%s", exit, &probeLog)
	}
	decision, err := os.ReadFile(filepath.Join(tr.LogDir, "decision-"+tr.RunID))
	if err != nil || string(decision) != tr.RunID+" accepted\n" {
		t.Fatalf("decision = %q, %v", decision, err)
	}
	if _, err := os.Stat(filepath.Join(tr.RunDir, "serving-retained.json")); err != nil {
		t.Fatalf("cleanup metadata lost: %v", err)
	}
}

// TestNoStubbedCommands pins that every command in the dispatch table has
// a real implementation: running one with no arguments must never report
// the not-implemented diagnostic. Commands that validate before acting die
// with usage/validation output; the point here is the diagnostic itself.
func TestNoStubbedCommands(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	// The network preflight must see a missing mesh store without
	// consulting the host or asking for elevated access.
	bin := t.TempDir()
	sudo := "#!/bin/sh\n[ \"$1\" = stat ] || exit 125\nprintf '%s\\n' 'No such file or directory' >&2\nexit 1\n"
	if err := os.WriteFile(filepath.Join(bin, "sudo"), []byte(sudo), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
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
// test skips instead of failing. The expected text accounts for DGX's
// invocation, integrated Mac client, recovery command, scoped sudo,
// redacted trace, and configuration names.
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
		"harden-sudo                Install scoped passwordless sudo helpers.", "harden-sudo                Install DGX with scoped passwordless sudo access.",
		"--harden-sudo              Install net-reset and apply-mtu sudo helpers.", "--harden-sudo              Enable scoped sudo for DGX network reset and MTU.",
		"--autotune                 Compare MTUs with iperf3; requires sudo helpers.", "--autotune                 Compare MTUs with iperf3; requires scoped sudo.",
		"SPARK_DEBUG=1              Enable shell tracing.", "DGX_DEBUG=1              Enable redacted execution tracing.",
		"SPARK_", "DGX_",
		".spark-pair-logs", ".dgx-logs",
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
	logDir := filepath.Join(home, ".dgx-logs")

	fixture := filepath.Join(home, "fixture-file")

	txFixture, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm fixture run: %v", err)
	}
	if err := txFixture.Capture(fixture, false); err != nil {
		t.Fatal(err)
	}
	if err := txFixture.JournalRestore(fixture); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	if err := os.WriteFile(fixture, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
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
	logDir := filepath.Join(home, ".dgx-logs")

	txFixture, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm fixture run: %v", err)
	}
	if err := txFixture.JournalRestore(tx.SnapshotName("/missing")); err != nil {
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
