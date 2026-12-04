// Tests for the recorded-undo dispatcher (undo.go): arg validation,
// state_set publication, and the serving-restore file handoff.
package commands

import (
	"bytes"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/tx"
)

func TestLoadRetainedServingRecords(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "serving-retained.json")
	raw := []byte(`{"service":"vllm","txid":"0123456789abcdef0123456789abcdef","hosts":["local","worker-2","local/ray-gateway"],"old":{"local":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","worker-2":"","local/ray-gateway":""},"running":{"local":"true"}}`)
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	ret, err := loadRetainedServingState(dir)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(ret.hosts, ","); got != "local,worker-2,local/ray-gateway" {
		t.Fatalf("recovered hosts = %s", got)
	}
	if ret.running["local"] != "true" || ret.old["local"] != strings.Repeat("b", 64) {
		t.Fatalf("original = %s, was running = %s", ret.old["local"], ret.running["local"])
	}
	bad := bytes.ReplaceAll(raw, []byte("worker-2"), []byte("line with whitespace"))
	if err := os.WriteFile(path, bad, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadRetainedServingState(dir); err == nil {
		t.Fatal("invalid recorded destination was accepted")
	}
}

func TestRestoreServingLeavesOriginalsOnIdentityMismatch(t *testing.T) {
	const txID = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	const old = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
	const replacement = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
	for _, changed := range []string{"replacement", "original name", "original owner"} {
		t.Run(changed, func(t *testing.T) {
			ret := &retainedState{
				service: "vllm",
				txID:    txID,
				hosts:   []string{"local"},
				old:     map[string]string{"local": old},
				running: map[string]string{"local": "true"},
			}
			f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
				if name == "id" {
					return "docker\n", "", 0, nil
				}
				if name != "docker" {
					return "", "", 1, nil
				}
				switch args[0] {
				case "ps":
					if changed == "replacement" {
						return replacement + "\n", "", 0, nil
					}
					return "", "", 0, nil
				case "inspect":
					if args[2] == "{{.Name}}" {
						return "/operator-renamed\n", "", 0, nil
					}
					if changed == "original name" {
						return "dgx vllm " + txID + "\n", "", 0, nil
					}
					return "", "", 1, nil
				default:
					t.Errorf("unexpected container mutation %q", args)
					return "", "", 1, nil
				}
			}}
			var stderr bytes.Buffer
			if err := replayServingRestore(f, serveHost{}, serveEnv{}, ret, &stderr); err == nil {
				t.Fatal("recovery reported success on identity mismatch")
			}
		})
	}
}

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
	if code := Undo([]string{"rollback_peer", "host", "a", "badid"}, &out, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 on bad run id", code)
	}
}

func TestUndoRollbackPeerReusesStagedExecutable(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USER", "spark-test")
	const runID = "0123456789abcdef0123456789abcdef"
	const path = "/home/spark/.spark-pair-logs/peer.dgx0123456789abcdef0123456789abcdef/dgx"
	original := sshRun
	t.Cleanup(func() { sshRun = original })
	var calls int
	sshRun = func(args []string, _ io.Reader, _, _ io.Writer) (int, error) {
		calls++
		command := args[len(args)-1]
		if !strings.Contains(command, path) || !strings.HasSuffix(command, "recover "+runID+" --coordinator") {
			t.Fatalf("unexpected peer command: %q", command)
		}
		if calls == 1 {
			return 1, nil
		}
		return 0, nil
	}
	args := []string{"rollback_peer", "worker", path, runID}
	var stderr bytes.Buffer
	if code := Undo(args, io.Discard, &stderr); code != 1 {
		t.Fatalf("failed peer recovery exit = %d", code)
	}
	if code := Undo(args, io.Discard, &stderr); code != 0 {
		t.Fatalf("retry exit = %d, stderr = %s", code, stderr.String())
	}
	if calls != 2 {
		t.Fatalf("peer calls = %d, want one per recovery attempt", calls)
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

func TestServiceRollbackRestoresRuntimeMaskAfterRestart(t *testing.T) {
	f := &fakeRunner{}
	if err := systemdRestore(f, "earlyoom.service", "masked-runtime", "active"); err != nil {
		t.Fatal(err)
	}
	assertServiceArgv(t, f, 0, "daemon-reload")
	assertServiceArgv(t, f, 1, "disable", "earlyoom.service")
	assertServiceArgv(t, f, 2, "unmask", "--runtime", "earlyoom.service")
	assertServiceArgv(t, f, 3, "restart", "earlyoom.service")
	assertServiceArgv(t, f, 4, "mask", "--runtime", "earlyoom.service")
}

func TestServiceRollbackClearsBothEnablementScopesForAbsentUnit(t *testing.T) {
	const unit = "earlyoom.service"
	for _, tc := range []struct {
		name        string
		failRuntime bool
	}{
		{name: "persistent and runtime"},
		{name: "retry after runtime disable fails", failRuntime: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			persistent, runtime, running := true, true, true
			failRuntime := tc.failRuntime
			f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
				if name == "systemctl" && len(args) == 2 && args[1] == unit {
					switch args[0] {
					case "is-enabled":
						switch {
						case persistent:
							return "enabled", "", 0, nil
						case runtime:
							return "enabled-runtime", "", 0, nil
						default:
							return "disabled", "", 1, nil
						}
					case "is-active":
						if running {
							return "active", "", 0, nil
						}
						return "inactive", "", 3, nil
					}
				}
				if name == "sudo" && len(args) >= 3 && args[1] == "_service-control" {
					switch args[2] {
					case "stop":
						running = false
					case "disable":
						if len(args) == 5 && args[3] == "--runtime" {
							if failRuntime {
								failRuntime = false
								return "", "runtime disable failed", 1, nil
							}
							runtime = false
						} else {
							persistent = false
						}
					case "daemon-reload":
					default:
						t.Fatalf("unexpected service action %v", args)
					}
					return "", "", 0, nil
				}
				t.Fatalf("unexpected command %s %v", name, args)
				return "", "", 1, nil
			}}
			err := systemdRestore(f, unit, "not-found", "inactive")
			if tc.failRuntime {
				if err == nil || !strings.Contains(err.Error(), "runtime disable failed") || persistent || !runtime || running {
					t.Fatalf("partial recovery left persistent=%t runtime=%t running=%t, error %v", persistent, runtime, running, err)
				}
				err = systemdRestore(f, unit, "not-found", "inactive")
			}
			if err != nil || persistent || runtime || running {
				t.Fatalf("recovery left persistent=%t runtime=%t running=%t, error %v", persistent, runtime, running, err)
			}
		})
	}
}

func TestServiceRollbackFailsOnUnmaskError(t *testing.T) {
	f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 3 && args[1] == "_service-control" && args[2] == "unmask" {
			return "", "permission denied", 1, nil
		}
		return "", "", 0, nil
	}}
	err := systemdRestore(f, "earlyoom.service", "masked-runtime", "active")
	if err == nil || !strings.Contains(err.Error(), "permission denied") {
		t.Fatalf("rollback error = %v", err)
	}
	for _, call := range f.callsTo("sudo") {
		if len(call.Args) >= 3 && call.Args[2] == "restart" {
			t.Fatal("rollback attempted a restart after failing to unmask")
		}
	}
}

func TestServiceRollbackReappliesMaskWhenRestartFails(t *testing.T) {
	f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 3 && args[1] == "_service-control" && args[2] == "restart" {
			return "", "failed job", 1, nil
		}
		return "", "", 0, nil
	}}
	err := systemdRestore(f, "earlyoom.service", "masked-runtime", "active")
	if err == nil || !strings.Contains(err.Error(), "failed job") {
		t.Fatalf("rollback error = %v", err)
	}
	assertServiceArgv(t, f, 4, "mask", "--runtime", "earlyoom.service")
}

func TestOOMPolicyRestorePreparesSocketBeforeStartingServices(t *testing.T) {
	state := filepath.Join(t.TempDir(), "oom-state")
	record := "earlyoom.service disabled inactive\nsystemd-oomd.service enabled active\nsystemd-oomd.socket masked-runtime active\n"
	if err := os.WriteFile(state, []byte(record), 0o600); err != nil {
		t.Fatal(err)
	}
	socketUnmasked, socketStarted, socketMasked := false, false, false
	f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "systemctl" {
			out := map[string]map[string]string{
				"is-enabled": {"earlyoom.service": "disabled", "systemd-oomd.service": "enabled", "systemd-oomd.socket": "masked-runtime"},
				"is-active":  {"earlyoom.service": "inactive", "systemd-oomd.service": "active", "systemd-oomd.socket": "active"},
			}
			return out[args[0]][args[1]], "", 0, nil
		}
		if name == "sudo" && len(args) >= 4 && args[1] == "_service-control" {
			switch args[2] {
			case "unmask":
				if args[len(args)-1] == "systemd-oomd.socket" {
					socketUnmasked = true
				}
			case "restart":
				if args[3] != "systemd-oomd.service" || !socketUnmasked || socketMasked {
					return "", "service dependency unavailable", 1, nil
				}
			case "start":
				socketStarted = args[3] == "systemd-oomd.socket" && socketUnmasked && !socketMasked
			case "mask":
				socketMasked = socketStarted && args[3] == "--runtime"
			}
		}
		return "", "", 0, nil
	}}
	if err := policyStateRestore(f, "oom", state, io.Discard, io.Discard); err != nil {
		t.Fatal(err)
	}
	if !socketStarted || !socketMasked {
		t.Fatal("socket activity was not restored before reapplying its mask")
	}
}
