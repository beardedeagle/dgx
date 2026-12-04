// Tests for the recorded-undo dispatcher (undo.go): arg validation,
// state_set publication, and the serving-restore file handoff.
package commands

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/tx"
)

func TestUndoStateSet(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	var out, serr bytes.Buffer
	if code := Undo([]string{"state_set", "base", "10.5", "roster", "a=1"}, &out, &serr); code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr.String())
	}
	raw, err := os.ReadFile(filepath.Join(home, ".spark-pair-state"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), "base=10.5") || !strings.Contains(string(raw), "roster=a=1") {
		t.Errorf("state = %q, want updates", raw)
	}
}

func TestUndoStateSetOdd(t *testing.T) {
	var out, serr bytes.Buffer
	if code := Undo([]string{"state_set", "lonely"}, &out, &serr); code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
}

func TestUndoUnknownStep(t *testing.T) {
	var out, serr bytes.Buffer
	if code := Undo([]string{"bogus_step"}, &out, &serr); code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
}

func TestUndoServingRestoreRoundTrip(t *testing.T) {
	// servingRetain persists retainedState; _undo serving_restore replays
	// it. Use the smallest fixture: one local host whose container already
	// carries the previous name (no docker calls).
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	logDir := tx.LogDirFor(home)
	tr, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tr.Release()
	t.Setenv("SPARK_RUN_ID", tr.RunID)
	saved := map[string]any{
		"service": "vllm",
		"txid":    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
		"hosts":   []string{},
		"old":     map[string]string{},
		"running": map[string]string{},
	}
	raw, _ := json.Marshal(saved)
	if err := os.WriteFile(filepath.Join(tr.RunDir, "serving-retained.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	var out, serr bytes.Buffer
	if code := Undo([]string{"serving_restore"}, &out, &serr); code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr.String())
	}
}

func TestUndoRestoreGovernorRejectsNonGovernorPath(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	target := filepath.Join(home, "victim")
	if err := os.WriteFile(target, []byte("orig\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, serr bytes.Buffer
	if code := Undo([]string{"restore_governor", target, "powersave"}, &out, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 on non-governor path", code)
	}
	raw, err := os.ReadFile(target)
	if err != nil {
		t.Fatal(err)
	}
	if string(raw) != "orig\n" {
		t.Errorf("target = %q, want untouched", raw)
	}
}

func TestUndoNCCLDiscardStageRejectsMismatch(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
	var out, serr bytes.Buffer
	if code := Undo([]string{"nccl_discard_stage", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}, &out, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 on run mismatch", code)
	}
}

func TestUndoNCCLDiscardStageEmptyDir(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	id := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	t.Setenv("SPARK_RUN_ID", id)
	dir := filepath.Join(home, ".local", "share", "spark-pair-nccl", "builds", id)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	var out, serr bytes.Buffer
	if code := Undo([]string{"nccl_discard_stage", id}, &out, &serr); code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr.String())
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Errorf("dir retained: %v", err)
	}
}

func TestUndoRoCEIPv4SetRejectsBadName(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	var out, serr bytes.Buffer
	if code := Undo([]string{"roce_ipv4_set", "../escape", "00:11:22:33:44:55", "0"}, &out, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 on traversal name", code)
	}
}

func TestUndoPolicyStateBad(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	var out, serr bytes.Buffer
	if code := Undo([]string{"policy_state", "restore", "bogus", "/tmp/x"}, &out, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 on bad policy", code)
	}
	if code := Undo([]string{"policy_state", "badop", "oom", "/tmp/x"}, &out, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 on bad op", code)
	}
}

func TestUndoMTURollbackBadID(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "bad")
	var out, serr bytes.Buffer
	if code := Undo([]string{"mtu_rollback"}, &out, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 on bad run id", code)
	}
}

func TestUndoRollbackPeerBad(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	var out, serr bytes.Buffer
	if code := Undo([]string{"rollback_peer", "host", "a", "b", "badid"}, &out, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 on bad run id", code)
	}
}

func TestUndoServingRestoreKeepsParentLock(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	logDir := tx.LogDirFor(home)
	tr, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	t.Setenv("SPARK_RUN_ID", tr.RunID)
	saved := map[string]any{
		"service": "vllm",
		"txid":    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
		"hosts":   []string{},
		"old":     map[string]string{},
		"running": map[string]string{},
	}
	raw, _ := json.Marshal(saved)
	if err := os.WriteFile(filepath.Join(tr.RunDir, "serving-retained.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	var out, serr bytes.Buffer
	if code := Undo([]string{"serving_restore"}, &out, &serr); code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr.String())
	}
	if tx.HeldTx() != tr {
		t.Error("parent lock released by undo child, want held")
	}
	tr.Release()
}
