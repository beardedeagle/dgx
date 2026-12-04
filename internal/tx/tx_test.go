package tx

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
)

// testLogDir creates a temp log directory for a test.
func testLogDir(t *testing.T) string {
	t.Helper()
	return filepath.Join(t.TempDir(), ".spark-pair-logs")
}

func TestArmCreatesRunAndRecords(t *testing.T) {
	logDir := testLogDir(t)

	tr, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tr.Release()

	if !ValidRunID(tr.RunID) {
		t.Errorf("RunID = %q, want 32 hex chars", tr.RunID)
	}
	info, err := os.Stat(tr.RunDir)
	if err != nil {
		t.Fatalf("stat run dir: %v", err)
	}
	if !info.IsDir() {
		t.Error("run dir is not a directory")
	}
	if info.Mode().Perm() != 0o700 {
		t.Errorf("run dir perm = %o, want 700", info.Mode().Perm())
	}
	// Active-run pointer and pending decision record exist.
	active, err := activeRun(logDir)
	if err != nil {
		t.Fatalf("activeRun: %v", err)
	}
	if active != tr.RunID {
		t.Errorf("active pointer = %q, want %q", active, tr.RunID)
	}
	decision, found, err := DecisionRecord(logDir, tr.RunID)
	if err != nil {
		t.Fatalf("DecisionRecord: %v", err)
	}
	if found && decision != DecisionPending {
		t.Errorf("decision = %q, want pending", decision)
	}
	// Arm is idempotent in-process.
	held, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("second Arm: %v", err)
	}
	if held != tr {
		t.Error("second Arm returned a different Tx")
	}
}

func TestArmRejectsInvalidRunID(t *testing.T) {
	defer releaseAll()
	if _, err := Arm(testLogDir(t), "not-a-run-id"); err == nil {
		t.Error("expected error for invalid run id")
	}
}

func TestConflictingLockRejected(t *testing.T) {
	logDir := testLogDir(t)
	// Simulate another mutating process holding the lock.
	if err := os.MkdirAll(logDir, 0o700); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(filepath.Join(logDir, "mutation.lock"), os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN) }()

	_, err = Arm(logDir, "")
	if err == nil {
		t.Fatal("expected locked-process error")
	}
	if !strings.Contains(err.Error(), "another mutating") {
		t.Errorf("error = %v, want it to mention the lock", err)
	}
}

func releaseAll() {
	if held != nil {
		_ = held.releaseLock()
		held = nil
	}
}

// TestLoadJournalReadsOracleDoubleQuoted pins C5: a journal line written
// with the shell's journal_cmd (each arg %q-quoted, then the whole string
// %q-quoted again into backslash form) must decode back to the command.
func TestLoadJournalReadsOracleDoubleQuoted(t *testing.T) {
	path := filepath.Join(t.TempDir(), "journal")
	line := `RB_STACK+=( rm\ -f\ --\ /tmp/x/victim\\\ file\  )`
	if err := os.WriteFile(path, []byte(line+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := loadJournal(path)
	if err != nil {
		t.Fatalf("loadJournal: %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("inverses = %v, want 1", got)
	}
	if !strings.Contains(got[0], "/tmp/x/victim\\ file") {
		t.Errorf("decoded = %q, want backslash-decoded rm command", got[0])
	}
}

func TestTranslateInverse(t *testing.T) {
	// Bare function names rewrite to "<self> _undo <fn> <args>"; commands
	// keep their verbatim form.
	plain := translateInverse("sudo systemctl daemon-reload")
	if plain != "sudo systemctl daemon-reload" {
		t.Errorf("plain = %q, want verbatim", plain)
	}
	got := translateInverse("restore_service 'ollama.service' 'enabled' 'active'")
	if !strings.HasPrefix(got, "'"+"\x00") && !strings.Contains(got, " _undo ") {
		t.Errorf("translated = %q, want _undo rewrite", got)
	}
	if !strings.Contains(got, "restore_service") || !strings.Contains(got, "'ollama.service'") {
		t.Errorf("translated = %q, want name + args carried", got)
	}
	bare := translateInverse("serving_restore")
	if !strings.Contains(bare, " _undo ") || !strings.Contains(bare, "serving_restore") {
		t.Errorf("bare = %q, want rewrite", bare)
	}
}

func TestTranslateInverseFileSnapshotShim(t *testing.T) {
	oracle := "file_snapshot restore '/tmp/run/file-abc' '/etc/foo' root"
	got := translateInverse(oracle)
	if !strings.Contains(got, "file_snapshot()") || !strings.Contains(got, "_restore-snapshot") || !strings.Contains(got, "dirname") {
		t.Errorf("translated = %q, want shim + restore", got)
	}
	if !strings.Contains(got, oracle) {
		t.Errorf("translated = %q, want original inverse preserved", got)
	}
}

func TestTranslateInverseSnapshotSelfRewrite(t *testing.T) {
	self, err := os.Executable()
	if err != nil {
		t.Skip("no executable")
	}
	plain := "/home/u/old/dgx _restore-snapshot '/tmp/run' '/etc/foo'"
	got := translateInverse(plain)
	if strings.Contains(got, "/home/u/old/dgx") || !strings.Contains(got, self) || !strings.Contains(got, "_restore-snapshot") {
		t.Errorf("rewritten = %q, want current self", got)
	}
	sudoInv := "sudo /home/u/old/dgx _restore-snapshot '/tmp/run' '/etc/foo'"
	gotSudo := translateInverse(sudoInv)
	if !strings.HasPrefix(gotSudo, "sudo ") || strings.Contains(gotSudo, "/home/u/old/dgx") || !strings.Contains(gotSudo, self) {
		t.Errorf("rewritten sudo = %q, want current self behind sudo", gotSudo)
	}
	// Non-snapshot commands stay verbatim even behind sudo.
	other := "sudo systemctl daemon-reload"
	if got := translateInverse(other); got != other {
		t.Errorf("other = %q, want verbatim", got)
	}
}

func TestJournalAppendsAndReplays(t *testing.T) {
	logDir := testLogDir(t)
	tx, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tx.Release()

	target := filepath.Join(t.TempDir(), "delete-me")
	if err := os.MkdirAll(target, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(target, "file"), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	inverse := "rm -rf -- " + target
	if err := tx.Journal(inverse); err != nil {
		t.Fatalf("Journal: %v", err)
	}

	// The journal file must contain the original implementation-format line.
	raw, err := os.ReadFile(filepath.Join(tx.RunDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	if !strings.Contains(string(raw), "rm -rf --") {
		t.Errorf("journal content = %q, want it to contain the inverse", raw)
	}
	if !strings.HasSuffix(string(raw), "\n") {
		t.Errorf("journal must end with a newline")
	}

	// The context file must exist (journal_cmd saves it first).
	if _, err := os.Stat(filepath.Join(tx.RunDir, "context")); err != nil {
		t.Errorf("context file missing: %v", err)
	}
}

func TestRollbackReplaysInversesInReverseOrder(t *testing.T) {
	logDir := testLogDir(t)
	tmp := t.TempDir()
	tx, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tx.Release()

	f1 := filepath.Join(tmp, "f1")
	f2 := filepath.Join(tmp, "f2")
	for _, f := range []string{f1, f2} {
		if err := os.WriteFile(f, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := tx.Journal("rm -f -- " + f1); err != nil {
		t.Fatalf("Journal f1: %v", err)
	}
	if err := tx.Journal("rm -f -- " + f2); err != nil {
		t.Fatalf("Journal f2: %v", err)
	}

	logPath := filepath.Join(logDir, "recovery.log")
	if err := tx.Rollback(logPath, nil); err != nil {
		t.Fatalf("Rollback: %v", err)
	}

	for _, f := range []string{f1, f2} {
		if _, err := os.Stat(f); !os.IsNotExist(err) {
			t.Errorf("%s still exists after rollback", f)
		}
	}
	// rolled-back marker and undone markers exist.
	if _, err := os.Stat(filepath.Join(tx.RunDir, "rolled-back")); err != nil {
		t.Errorf("rolled-back marker missing: %v", err)
	}
	decision, _, err := DecisionRecord(logDir, tx.RunID)
	if err != nil {
		t.Fatalf("DecisionRecord: %v", err)
	}
	if decision != DecisionAbort {
		t.Errorf("decision = %q, want abort", decision)
	}
}

func TestRollbackFailureRetainsSnapshots(t *testing.T) {
	logDir := testLogDir(t)
	tx, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tx.Release()

	if err := tx.Journal("exit 5"); err != nil {
		t.Fatalf("Journal: %v", err)
	}

	var stderr bytes.Buffer
	err = tx.Rollback(filepath.Join(logDir, "recovery.log"), &stderr)
	if err == nil {
		t.Fatal("expected rollback error for failing inverse")
	}
	for _, want := range []string{
		"  Undo failed; see",
		"Rollback incomplete. Snapshots retained at",
	} {
		if !strings.Contains(stderr.String(), want) {
			t.Errorf("rollback diagnostics = %q, want it to contain %q", stderr.String(), want)
		}
	}
	if _, err := os.Stat(filepath.Join(tx.RunDir, "rolled-back")); err == nil {
		t.Error("rolled-back marker must not exist on failed rollback")
	}
}

func TestAcceptPublishesAndRecords(t *testing.T) {
	logDir := testLogDir(t)
	tx, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tx.Release()

	if err := tx.Journal("true"); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	originalDir := tx.RunDir

	if err := tx.Accept(); err != nil {
		t.Fatalf("Accept: %v", err)
	}

	// Run moved to accepted-<id>.
	if _, err := os.Stat(filepath.Join(logDir, "accepted-"+tx.RunID)); err != nil {
		t.Errorf("accepted run dir missing: %v", err)
	}
	if _, err := os.Stat(originalDir); !os.IsNotExist(err) {
		t.Error("run-<id> directory should be gone after acceptance")
	}
	decision, _, err := DecisionRecord(logDir, tx.RunID)
	if err != nil {
		t.Fatalf("DecisionRecord: %v", err)
	}
	if decision != DecisionAccepted {
		t.Errorf("decision = %q, want accepted", decision)
	}
	// Active pointer is gone.
	active, err := activeRun(logDir)
	if err != nil {
		t.Fatalf("activeRun: %v", err)
	}
	if active != "" {
		t.Errorf("active pointer = %q, want empty", active)
	}
}

func TestLoadRoundTrip(t *testing.T) {
	logDir := testLogDir(t)
	tr, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	jid := tr.RunID
	if err := tr.Journal("true"); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	tr.Release()

	loaded, err := Load(logDir, jid)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer loaded.Release()
	if loaded.RunID != jid {
		t.Errorf("RunID = %q, want %q", loaded.RunID, jid)
	}
	if len(loaded.undoList()) != 1 {
		t.Errorf("inverses = %v, want 1", loaded.undoList())
	}
}

func TestRollbackFreshShellContextDeclared(t *testing.T) {
	logDir := testLogDir(t)
	tx, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tx.Release()

	// Journal inverses that read the declared RUN_DIR and LOG_DIR context.
	if err := tx.Journal(`test -n "$RUN_DIR"`); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	if err := tx.Journal(`test -n "$LOG_DIR"`); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	if err := tx.Rollback(filepath.Join(logDir, "recovery.log"), nil); err != nil {
		t.Fatalf("Rollback: %v", err)
	}
}

func writeDecisionFile(t *testing.T, logDir, runID, record string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(logDir, "decision-"+runID), []byte(record+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestDecisionRecordAcceptedDirForcesAccepted(t *testing.T) {
	logDir := testLogDir(t)
	runID := "0123456789abcdef0123456789abcdef"
	if err := os.MkdirAll(logDir, 0o700); err != nil {
		t.Fatal(err)
	}
	writeDecisionFile(t, logDir, runID, runID+" pending")
	if err := os.MkdirAll(filepath.Join(logDir, "accepted-"+runID), 0o700); err != nil {
		t.Fatal(err)
	}
	decision, found, err := DecisionRecord(logDir, runID)
	if err != nil {
		t.Fatalf("DecisionRecord: %v", err)
	}
	if decision != DecisionAccepted || !found {
		t.Errorf("DecisionRecord = %q, found=%v, want accepted,true", decision, found)
	}
}

func TestDecisionRecordCommittedFileForcesAccepted(t *testing.T) {
	logDir := testLogDir(t)
	runID := "fedcba9876543210fedcba9876543210"
	if err := os.MkdirAll(filepath.Join(logDir, "run-"+runID), 0o700); err != nil {
		t.Fatal(err)
	}
	writeDecisionFile(t, logDir, runID, runID+" pending")
	if err := os.WriteFile(filepath.Join(logDir, "run-"+runID, "committed"), []byte("committed\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	decision, _, err := DecisionRecord(logDir, runID)
	if err != nil {
		t.Fatalf("DecisionRecord: %v", err)
	}
	if decision != DecisionAccepted {
		t.Errorf("DecisionRecord = %q, want accepted", decision)
	}
}

func TestDecisionRecordContradictoryAbortRejected(t *testing.T) {
	logDir := testLogDir(t)
	runID := "00112233445566770011223344556677"
	if err := os.MkdirAll(logDir, 0o700); err != nil {
		t.Fatal(err)
	}
	writeDecisionFile(t, logDir, runID, runID+" abort")
	if err := os.MkdirAll(filepath.Join(logDir, "accepted-"+runID), 0o700); err != nil {
		t.Fatal(err)
	}
	if _, _, err := DecisionRecord(logDir, runID); err == nil {
		t.Error("DecisionRecord(abort + accepted dir) = nil error, want contradictory-decision rejection")
	}
}

func TestLoadRejectsNonActiveRun(t *testing.T) {
	logDir := testLogDir(t)
	tr, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	active := tr.RunID
	tr.Release()
	// Fabricate a second pending run whose id does not own the active pointer.
	other := "abcdef0123456789abcdef0123456789"
	if err := os.MkdirAll(filepath.Join(logDir, "run-"+other), 0o700); err != nil {
		t.Fatal(err)
	}
	writeDecisionFile(t, logDir, other, other+" pending")
	if _, err := Load(logDir, other); err == nil {
		t.Errorf("Load(%s) = nil error, want requires-recovery rejection (active is %s)", other, active)
	}
	// The active run itself loads.
	loaded, err := Load(logDir, active)
	if err != nil {
		t.Fatalf("Load(active): %v", err)
	}
	loaded.Release()
}

func TestRollbackReportsOriginalMessages(t *testing.T) {
	logDir := testLogDir(t)
	tx, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tx.Release()

	if err := tx.Journal("true"); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	var stderr bytes.Buffer
	if err := tx.Rollback(filepath.Join(logDir, "recovery.log"), &stderr); err != nil {
		t.Fatalf("Rollback: %v", err)
	}
	for _, want := range []string{
		"Failure; rolling back this run's changes (newest first):",
		"  undo: true",
		"Rollback complete. Recorded restoration steps succeeded.",
	} {
		if !strings.Contains(stderr.String(), want) {
			t.Errorf("rollback diagnostics = %q, want it to contain %q", stderr.String(), want)
		}
	}
}

func TestRollbackAcceptedRunIsNoOp(t *testing.T) {
	logDir := testLogDir(t)
	tx, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tx.Release()

	if err := tx.Journal("true"); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	if err := tx.Accept(); err != nil {
		t.Fatalf("Accept: %v", err)
	}
	var stderr bytes.Buffer
	if err := tx.Rollback(filepath.Join(logDir, "recovery.log"), &stderr); err != nil {
		t.Fatalf("Rollback(accepted): %v", err)
	}
	// No inverses replay, no abort record, no rolled-back marker: the
	// accepted run finishes its cleanup instead (accepted done, artifacts
	// dropped, active cleared, decision file kept).
	decision, _, err := DecisionRecord(logDir, tx.RunID)
	if err != nil {
		t.Fatalf("DecisionRecord: %v", err)
	}
	if decision != DecisionAccepted {
		t.Errorf("decision = %q, want accepted", decision)
	}
	if _, err := os.Stat(filepath.Join(logDir, "accepted-"+tx.RunID)); !os.IsNotExist(err) {
		t.Errorf("accepted run dir retained after Rollback: %v", err)
	}
}
