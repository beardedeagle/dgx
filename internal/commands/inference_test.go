// Tests for sync-models and tune-inference against fakeRunner (no live
// hosts, no real rsync/systemctl/ssh). The sync peer-prepare seam and the
// runner record every call so the exact argv vectors and output bytes can be
// asserted.
package commands

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/tx"
)

func runInference(t *testing.T, f *fakeRunner, fn func(r runner, out, serr *bytes.Buffer) int) (code int, out, serr, runDir string) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SPARK_RUN_ID", "")
	t.Setenv("USER", "spark-test")
	t.Setenv("SSH_CONNECTION", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code = fn(f, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		runDir = held.RunDir
	}
	return code, oBuf.String(), eBuf.String(), runDir
}

const switchedHosts = "127.0.0.1 localhost\n" +
	"# spark-pair-begin\n" +
	"10.0.0.1 spark-1-cx0\n" +
	"10.0.0.2 spark-2-cx0\n" +
	"10.0.0.3 spark-3-cx0\n" +
	"# spark-pair-end\n"

const directHosts = "127.0.0.1 localhost\n" +
	"# spark-pair-begin\n" +
	"192.168.10.1 spark-1-mgmt\n" +
	"192.168.10.2 spark-2-mgmt\n" +
	"# spark-pair-end\n"

// swapSyncPeerPrepare replaces syncPeerPrepare for one test and returns the
// recorded targets.
func swapSyncPeerPrepare(t *testing.T, fn func(target string) error) *[]string {
	t.Helper()
	var got []string
	old := syncPeerPrepare
	syncPeerPrepare = func(target string) error {
		got = append(got, target)
		if fn != nil {
			return fn(target)
		}
		return nil
	}
	t.Cleanup(func() { syncPeerPrepare = old })
	return &got
}

// syncModelDir creates a models directory under a temp root and returns the
// untrimmed source and its parent (the rsync destination prefix dirname).
func syncModelDir(t *testing.T) (src, parent string) {
	t.Helper()
	parent = t.TempDir()
	src = filepath.Join(parent, "models")
	if err := os.Mkdir(src, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	return src, parent
}

func TestSyncModelsUsage(t *testing.T) {
	f := &fakeRunner{look: map[string]bool{"rsync": true}}
	code, _, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return syncModels(r, nil, switchedHosts, "spark-1", false, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if want := "Error: usage: sync-models <local-model-dir>\n"; serr != want {
		t.Errorf("stderr = %q, want %q", serr, want)
	}
}

func TestSyncModelsEmptyArg(t *testing.T) {
	f := &fakeRunner{look: map[string]bool{"rsync": true}}
	code, _, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return syncModels(r, []string{""}, switchedHosts, "spark-1", false, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if want := "Error: usage: sync-models <local-model-dir>\n"; serr != want {
		t.Errorf("stderr = %q, want %q", serr, want)
	}
}

func TestSyncModelsNotADirectory(t *testing.T) {
	f := &fakeRunner{look: map[string]bool{"rsync": true}}
	file := filepath.Join(t.TempDir(), "afile")
	if err := os.WriteFile(file, []byte("x\n"), 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	code, _, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return syncModels(r, []string{file}, switchedHosts, "spark-1", false, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if want := "Error: not a directory: " + file + "\n"; serr != want {
		t.Errorf("stderr = %q, want %q", serr, want)
	}
}

func TestSyncModelsMissingPath(t *testing.T) {
	f := &fakeRunner{look: map[string]bool{"rsync": true}}
	missing := filepath.Join(t.TempDir(), "nope")
	code, _, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return syncModels(r, []string{missing}, switchedHosts, "spark-1", false, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if want := "Error: not a directory: " + missing + "\n"; serr != want {
		t.Errorf("stderr = %q, want %q", serr, want)
	}
}

func TestSyncModelsRoot(t *testing.T) {
	src, _ := syncModelDir(t)
	f := &fakeRunner{isRootVal: true, look: map[string]bool{"rsync": true}}
	code, _, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return syncModels(r, []string{src}, switchedHosts, "spark-1", false, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if want := "Error: run as your regular user, not root/sudo (sudo is used internally).\n"; serr != want {
		t.Errorf("stderr = %q, want %q", serr, want)
	}
}

func TestSyncModelsMissingRsync(t *testing.T) {
	src, _ := syncModelDir(t)
	f := &fakeRunner{look: map[string]bool{}}
	code, _, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return syncModels(r, []string{src}, switchedHosts, "spark-1", false, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if want := "Error: rsync missing; run 'install-deps' on each Spark.\n"; serr != want {
		t.Errorf("stderr = %q, want %q", serr, want)
	}
}

func TestSyncModelsNoPeers(t *testing.T) {
	src, _ := syncModelDir(t)
	f := &fakeRunner{look: map[string]bool{"rsync": true}}
	code, _, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return syncModels(r, []string{src}, "127.0.0.1 localhost\n", "spark-1", false, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if want := "Error: no pair peers found in /etc/hosts; run 'pair' first.\n"; serr != want {
		t.Errorf("stderr = %q, want %q", serr, want)
	}
}

func TestSyncModelsPeerPrepareFailure(t *testing.T) {
	src, parent := syncModelDir(t)
	f := &fakeRunner{look: map[string]bool{"rsync": true}}
	swapSyncPeerPrepare(t, func(target string) error {
		return fmt.Errorf("commands: peer prepare %s: not yet implemented", target)
	})
	code, out, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return syncModels(r, []string{src}, switchedHosts, "spark-1", false, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	wantOut := src + "  ->  spark-2-cx0:" + parent + "/\n"
	if out != wantOut {
		t.Errorf("stdout = %q, want echo line before prepare failure %q", out, wantOut)
	}
	if want := "commands: peer prepare spark-2-cx0: not yet implemented\n"; serr != want {
		t.Errorf("stderr = %q, want %q", serr, want)
	}
	if len(f.callsTo("rsync")) != 0 {
		t.Errorf("rsync calls = %d, want none after prepare failure", len(f.callsTo("rsync")))
	}
}

func TestSyncModelsHappy(t *testing.T) {
	src, parent := syncModelDir(t)
	f := &fakeRunner{look: map[string]bool{"rsync": true}}
	prepared := swapSyncPeerPrepare(t, nil)
	code, out, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		// Trailing slash: trimmed before the rsync argv and the echo lines.
		return syncModels(r, []string{src + "/"}, switchedHosts, "spark-1", false, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, want 0 (stderr %q)", code, serr)
	}
	wantOut := src + "  ->  spark-2-cx0:" + parent + "/\n" +
		src + "  ->  spark-3-cx0:" + parent + "/\n" +
		"Model directory copied to all peers.\n"
	if out != wantOut {
		t.Errorf("stdout = %q, want %q", out, wantOut)
	}
	if len(*prepared) != 2 || (*prepared)[0] != "spark-2-cx0" || (*prepared)[1] != "spark-3-cx0" {
		t.Errorf("prepared targets = %q, want [spark-2-cx0 spark-3-cx0]", *prepared)
	}
	assertArgv(t, f, "rsync", 0, "-aH", "--partial", "--inplace", "--info=progress2",
		"--rsync-path=rsync", "-e", "ssh -o BatchMode=yes -o ControlPersist=no",
		src, "spark-test@spark-2-cx0:"+parent+"/")
	assertArgv(t, f, "rsync", 1, "-aH", "--partial", "--inplace", "--info=progress2",
		"--rsync-path=rsync", "-e", "ssh -o BatchMode=yes -o ControlPersist=no",
		src, "spark-test@spark-3-cx0:"+parent+"/")
}

func TestSyncModelsDirect(t *testing.T) {
	src, parent := syncModelDir(t)
	f := &fakeRunner{look: map[string]bool{"rsync": true}}
	prepared := swapSyncPeerPrepare(t, nil)
	code, out, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return syncModels(r, []string{src}, directHosts, "spark-1", true, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, want 0 (stderr %q)", code, serr)
	}
	// Direct fabric without a per-link -cx0 entry: the mgmt address wins.
	wantOut := src + "  ->  spark-2-mgmt:" + parent + "/\n" +
		"Model directory copied to all peers.\n"
	if out != wantOut {
		t.Errorf("stdout = %q, want %q", out, wantOut)
	}
	if len(*prepared) != 1 || (*prepared)[0] != "spark-2-mgmt" {
		t.Errorf("prepared targets = %q, want [spark-2-mgmt]", *prepared)
	}
	assertArgv(t, f, "rsync", 0, "-aH", "--partial", "--inplace", "--info=progress2",
		"--rsync-path=rsync", "-e", "ssh -o BatchMode=yes -o ControlPersist=no",
		src, "spark-test@spark-2-mgmt:"+parent+"/")
}

func TestSyncModelsRsyncFailure(t *testing.T) {
	src, _ := syncModelDir(t)
	f := &fakeRunner{look: map[string]bool{"rsync": true}}
	f.runFn = func(name string, _ []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "rsync" {
			return "", "rsync: link_stat failed\n", 23, nil
		}
		return "", "", 0, nil
	}
	swapSyncPeerPrepare(t, nil)
	code, _, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return syncModels(r, []string{src}, switchedHosts, "spark-1", false, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr, "rsync: link_stat failed") {
		t.Errorf("stderr = %q, want forwarded rsync stderr", serr)
	}
	if !strings.Contains(serr, "commands: rsync "+src+" to spark-2-cx0: exit 23") {
		t.Errorf("stderr = %q, want operation + target context", serr)
	}
}

// The oracle's llama.cpp block, transcribed independently of the
// implementation constant so the comparison checks real bytes.
const expectedLlamaBlock = "\n" +
	"llama.cpp example\n" +
	"Load the fabric environment and set flash attention, quantized KV cache,\n" +
	"loopback binding, and GPU layer offload:\n" +
	"\n" +
	"  source ~/.spark-fabric.env\n" +
	"  llama-server \\\n" +
	"      -fa \\\n" +
	"      --cache-type-k q8_0 --cache-type-v q8_0 \\\n" +
	"      --host 127.0.0.1 \\\n" +
	"      -ngl 99\n" +
	"\n" +
	"Use --host 0.0.0.0 for LAN access. Other servers and llama.cpp versions may\n" +
	"use different flags; check the installed server's help.\n"

func wantDropIn(host string) []byte {
	return []byte("# Installed by spark-pair-setup tune-inference. Remove file + daemon-reload + restart to undo.\n" +
		"[Service]\n" +
		"Environment=\"OLLAMA_FLASH_ATTENTION=1\"\n" +
		"Environment=\"OLLAMA_KV_CACHE_TYPE=q8_0\"\n" +
		"Environment=\"OLLAMA_HOST=" + host + "\"\n" +
		"EnvironmentFile=-$HOME/.spark-fabric.systemd.env\n" +
		"LimitMEMLOCK=infinity\n" +
		"LimitNOFILE=1048576\n")
}

// ollamaFake is the present-ollama host: the drop-in dir exists as a
// directory, the drop-in itself is absent, and the unit queries answer
// enabled/active.
func ollamaFake(t *testing.T, withBinary bool) *fakeRunner {
	t.Helper()
	f := &fakeRunner{
		look:  map[string]bool{},
		stats: map[string]statInfo{ollamaDropInDir: {kind: "directory"}},
	}
	f.look["ollama"] = withBinary
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		switch {
		case name == "systemctl" && len(args) == 2 && args[0] == "cat":
			if withBinary {
				return "", "unit absent\n", 1, nil
			}
			return "[Unit]\n", "", 0, nil
		case name == "systemctl" && len(args) == 2 && args[0] == "is-enabled":
			return "enabled\n", "", 0, nil
		case name == "systemctl" && len(args) == 2 && args[0] == "is-active":
			return "active\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	return f
}

func TestTuneInferenceOllamaAbsent(t *testing.T) {
	f := &fakeRunner{look: map[string]bool{}}
	f.runFn = func(name string, _ []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "systemctl" {
			return "", "Unit ollama.service could not be found.\n", 1, nil
		}
		return "", "", 0, nil
	}
	code, out, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneInference(r, nil, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, want 0 (stderr %q)", code, serr)
	}
	wantOut := "ollama not installed; skipping its drop-in (install it, then re-run 'tune-inference')\n" + expectedLlamaBlock
	if out != wantOut {
		t.Errorf("stdout = %q, want %q", out, wantOut)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none when ollama is absent", len(f.writes))
	}
	if len(f.callsTo("sudo")) != 0 {
		t.Errorf("sudo calls = %d, want none when ollama is absent", len(f.callsTo("sudo")))
	}
}

func TestTuneInferenceOllamaPresentLoopback(t *testing.T) {
	f := ollamaFake(t, true)
	code, out, serr, runDir := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneInference(r, nil, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, want 0 (stderr %q)", code, serr)
	}
	wantOut := "ollama detected; installing systemd drop-in\n" +
		"  Ollama restarted with:\n" +
		"    OLLAMA_FLASH_ATTENTION=1      (flash attention on)\n" +
		"    OLLAMA_KV_CACHE_TYPE=q8_0     (quantized KV cache)\n" +
		"    OLLAMA_HOST=127.0.0.1:11434   (loopback)\n" +
		"    Use 'tune-inference --lan' to allow unauthenticated LAN access.\n" +
		"    Fabric environment, unlimited memlock, and nofile=1048576 set in the unit.\n" +
		expectedLlamaBlock
	if out != wantOut {
		t.Errorf("stdout = %q, want %q", out, wantOut)
	}
	if len(f.writes) != 1 {
		t.Fatalf("writes = %d, want 1", len(f.writes))
	}
	write := f.writes[0]
	if write.Path != ollamaDropInPath {
		t.Errorf("write path = %q, want %q", write.Path, ollamaDropInPath)
	}
	if string(write.Content) != string(wantDropIn("127.0.0.1:11434")) {
		t.Errorf("drop-in = %q, want loopback bytes", write.Content)
	}
	if write.Mode != 0o644 || !write.Elevated {
		t.Errorf("write mode/elevated = %o/%v, want 0644/true", write.Mode, write.Elevated)
	}
	// The binary short-circuits the oracle's systemctl cat probe.
	for _, call := range f.callsTo("systemctl") {
		if len(call.Args) > 0 && call.Args[0] == "cat" {
			t.Error("systemctl cat ran despite the ollama binary being present")
		}
	}
	assertArgv(t, f, "systemctl", 0, "is-enabled", "ollama.service")
	assertArgv(t, f, "systemctl", 1, "is-active", "ollama.service")
	assertArgv(t, f, "sudo", 0, "mkdir", "-p", ollamaDropInDir)
	assertArgv(t, f, "sudo", 1, "systemctl", "daemon-reload")
	assertArgv(t, f, "sudo", 2, "systemctl", "restart", "ollama")
	raw, err := os.ReadFile(filepath.Join(runDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	// tx.Journal bash-quotes the inverse again, so the verdicts appear
	// escaped; check the recorded components.
	for _, part := range []string{"restore_service", "ollama.service", "enabled", "active"} {
		if !strings.Contains(string(raw), part) {
			t.Errorf("journal = %q, want restore_service inverse containing %q", raw, part)
		}
	}
}

func TestTuneInferenceOllamaPresentLAN(t *testing.T) {
	// No binary, but the unit exists: the systemctl cat probe decides.
	f := ollamaFake(t, false)
	code, out, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneInference(r, []string{"--lan"}, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, want 0 (stderr %q)", code, serr)
	}
	wantOut := "ollama detected; installing systemd drop-in\n" +
		"  Ollama restarted with:\n" +
		"    OLLAMA_FLASH_ATTENTION=1      (flash attention on)\n" +
		"    OLLAMA_KV_CACHE_TYPE=q8_0     (quantized KV cache)\n" +
		"    OLLAMA_HOST=0.0.0.0:11434     (LAN access without authentication)\n" +
		"    Fabric environment, unlimited memlock, and nofile=1048576 set in the unit.\n" +
		expectedLlamaBlock
	if out != wantOut {
		t.Errorf("stdout = %q, want %q", out, wantOut)
	}
	if len(f.writes) != 1 {
		t.Fatalf("writes = %d, want 1", len(f.writes))
	}
	if string(f.writes[0].Content) != string(wantDropIn("0.0.0.0:11434")) {
		t.Errorf("drop-in = %q, want LAN bytes", f.writes[0].Content)
	}
	assertArgv(t, f, "systemctl", 0, "cat", "ollama.service")
	assertArgv(t, f, "systemctl", 1, "is-enabled", "ollama.service")
	assertArgv(t, f, "sudo", 1, "systemctl", "daemon-reload")
	assertArgv(t, f, "sudo", 2, "systemctl", "restart", "ollama")
}

func TestTuneInferenceRoot(t *testing.T) {
	f := ollamaFake(t, true)
	f.isRootVal = true
	code, _, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneInference(r, nil, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if want := "Error: run as your regular user, not root/sudo (sudo is used internally).\n"; serr != want {
		t.Errorf("stderr = %q, want %q", serr, want)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none after root die", len(f.writes))
	}
}

func TestTuneInferenceSudoFailure(t *testing.T) {
	f := ollamaFake(t, true)
	f.sudoValidateFn = func() (string, int, error) {
		return "sudo: a password is required\n", 1, nil
	}
	code, _, serr, _ := runInference(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return tuneInference(r, nil, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "sudo: a password is required\n" {
		t.Errorf("stderr = %q, want forwarded sudo stderr", serr)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none after sudo failure", len(f.writes))
	}
}
