package commands

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/sysctl"
	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// Unit tests for tune-gpu, tune-oom and tune-cpu against fakeRunner (plus a
// governor-reading wrapper for CPU) and a fresh HOME. No test executes a
// real binary or touches a real config path.

func runTuneGPU(t *testing.T, f *fakeRunner) (code int, out, serr, runDir string) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SPARK_RUN_ID", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code = tuneGPU(f, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		runDir = held.RunDir
	}
	return code, oBuf.String(), eBuf.String(), runDir
}

func runTuneOOM(t *testing.T, f *fakeRunner) (code int, out, serr, runDir string) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SPARK_RUN_ID", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code = tuneOOM(f, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		runDir = held.RunDir
	}
	return code, oBuf.String(), eBuf.String(), runDir
}

// cpuFake wraps fakeRunner with per-read governor values: the capture read
// and the post-restart verify read of the same file must differ.
type cpuFake struct {
	*fakeRunner
	govReads map[string][]string
}

func (c *cpuFake) readPath(path string, elevated bool) ([]byte, error) {
	if q, ok := c.govReads[path]; ok && len(q) > 0 {
		v := q[0]
		c.govReads[path] = q[1:]
		return []byte(v), nil
	}
	return c.fakeRunner.readPath(path, elevated)
}

func runTuneCPU(t *testing.T, f *cpuFake, paths []string) (code int, out, serr, runDir string) {
	t.Helper()
	prev := cpuGovernorPaths
	cpuGovernorPaths = func() []string { return append([]string(nil), paths...) }
	t.Cleanup(func() { cpuGovernorPaths = prev })
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SPARK_RUN_ID", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code = tuneCPU(f, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		runDir = held.RunDir
	}
	return code, oBuf.String(), eBuf.String(), runDir
}

func readJournalFile(t *testing.T, runDir string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(runDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	return string(raw)
}

// gpuFake is the happy-path tune-gpu fake: nvidia-smi present, one enabled
// device before and after, unit enabled+active.
func gpuFake() *fakeRunner {
	f := &fakeRunner{look: map[string]bool{"nvidia-smi": true}}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "nvidia-smi" {
			return "0, Enabled\n", "", 0, nil
		}
		if name == "systemctl" && len(args) == 2 {
			switch args[0] {
			case "is-enabled":
				return "enabled\n", "", 0, nil
			case "is-active":
				return "active\n", "", 0, nil
			}
		}
		return "", "", 0, nil
	}
	return f
}

// oomFake is the happy-path tune-oom fake with earlyoom present and the
// drop-in directory already existing.
func oomFake() *fakeRunner {
	f := &fakeRunner{
		look: map[string]bool{"earlyoom": true},
		stats: map[string]statInfo{
			tune.EarlyoomDropInDir: {kind: "directory", mode: 0o755},
		},
	}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "systemctl" && len(args) == 2 {
			switch args[0] {
			case "is-enabled":
				return "enabled\n", "", 0, nil
			case "is-active":
				return "active\n", "", 0, nil
			}
		}
		if name == "systemctl" && len(args) == 3 && args[0] == "is-active" && args[1] == "--quiet" {
			return "", "", 0, nil
		}
		return "", "", 0, nil
	}
	return f
}

const (
	cpuGov0 = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
	cpuGov1 = "/sys/devices/system/cpu/cpu1/cpufreq/scaling_governor"
)

func newCPUFake(paths ...string) *cpuFake {
	f := &fakeRunner{
		files:   map[string]bool{},
		resolve: map[string]string{},
	}
	for _, p := range paths {
		f.files[p] = true
		f.resolve[p] = p
	}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "systemctl" && len(args) == 2 {
			switch args[0] {
			case "is-enabled":
				return "enabled\n", "", 0, nil
			case "is-active":
				return "active\n", "", 0, nil
			}
		}
		return "", "", 0, nil
	}
	return &cpuFake{fakeRunner: f, govReads: map[string][]string{}}
}

func TestTuneGPUHappy(t *testing.T) {
	f := gpuFake()
	code, out, serr, runDir := runTuneGPU(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	wantOut := "Enabling GPU persistence mode (systemd unit)...\n" +
		"  persistence mode on, and re-applied at every boot.\n"
	if out != wantOut {
		t.Errorf("stdout = %q, want %q", out, wantOut)
	}
	if serr != "" {
		t.Errorf("stderr = %q, want empty", serr)
	}
	if len(f.writes) != 1 {
		t.Fatalf("writes = %d, want 1", len(f.writes))
	}
	w := f.writes[0]
	if w.Path != sysctl.GPUPersistenceUnitPath || !bytes.Equal(w.Content, sysctl.GPUPersistenceUnit()) {
		t.Errorf("write = %q %v, want unit path and bytes", w.Path, w.Content[:40])
	}
	if w.Mode != 0o644 || !w.Elevated {
		t.Errorf("write mode = %o elevated = %v, want 644 true (absent file)", w.Mode, w.Elevated)
	}
	// Call order: pre-query, service capture, sudo execs, post-query.
	calls := f.calls
	if len(calls) != 7 {
		t.Fatalf("calls = %d (%v), want 7", len(calls), calls)
	}
	if calls[0].Name != "nvidia-smi" {
		t.Errorf("call 0 = %s, want pre-query nvidia-smi", calls[0].Name)
	}
	assertArgv(t, f, "systemctl", 0, "is-enabled", "spark-gpu-persistence.service")
	assertArgv(t, f, "systemctl", 1, "is-active", "spark-gpu-persistence.service")
	assertArgv(t, f, "sudo", 0, "systemctl", "daemon-reload")
	assertArgv(t, f, "sudo", 1, "systemctl", "enable", "spark-gpu-persistence.service")
	assertArgv(t, f, "sudo", 2, "systemctl", "restart", "spark-gpu-persistence.service")
	if calls[6].Name != "nvidia-smi" {
		t.Errorf("call 6 = %s, want post-query nvidia-smi", calls[6].Name)
	}
	// Journal order: device inverse, service inverse, file inverse.
	journal := readJournalFile(t, runDir)
	iDev := strings.Index(journal, "sudo nvidia-smi -i 0 -pm 1")
	iSvc := strings.Index(journal, "restore_service")
	iFile := strings.Index(journal, "_restore-snapshot")
	if iDev < 0 || iSvc < 0 || iFile < 0 || iDev >= iSvc || iSvc >= iFile {
		t.Errorf("journal order wrong:\n%s", journal)
	}
	if n := strings.Count(journal, "restore_service"); n != 1 {
		t.Errorf("restore_service lines = %d, want 1", n)
	}
}

func TestTuneGPURoot(t *testing.T) {
	f := gpuFake()
	f.isRootVal = true
	code, out, serr, _ := runTuneGPU(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("stderr = %q", serr)
	}
	if out != "" || len(f.writes) != 0 || len(f.calls) != 0 {
		t.Errorf("out = %q writes = %d calls = %d, want nothing after root die", out, len(f.writes), len(f.calls))
	}
}

func TestTuneGPUMissingTool(t *testing.T) {
	f := &fakeRunner{look: map[string]bool{}}
	code, out, serr, _ := runTuneGPU(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: nvidia-smi not found.\n" {
		t.Errorf("stderr = %q", serr)
	}
	if out != "" || len(f.writes) != 0 || len(f.calls) != 0 {
		t.Errorf("out = %q writes = %d calls = %d, want die before echo and query", out, len(f.writes), len(f.calls))
	}
}

func TestTuneGPUPreQueryFailure(t *testing.T) {
	f := gpuFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "nvidia-smi" {
			return "", "query failed\n", 1, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runTuneGPU(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "query failed\n" {
		t.Errorf("stderr = %q, want tool voice forwarded", serr)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none on query failure", len(f.writes))
	}
}

func TestTuneGPUPreQueryParseFailure(t *testing.T) {
	f := gpuFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "nvidia-smi" {
			return "0, Bogus\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runTuneGPU(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: Cannot read GPU persistence state.\n" {
		t.Errorf("stderr = %q", serr)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none on parse failure", len(f.writes))
	}
}

func TestTuneGPUVerifyDisabled(t *testing.T) {
	f := gpuFake()
	queries := 0
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		switch name {
		case "nvidia-smi":
			queries++
			if queries == 1 {
				return "0, Enabled\n", "", 0, nil
			}
			return "0, Disabled\n", "", 0, nil
		case "systemctl":
			if len(args) == 2 && args[0] == "is-enabled" {
				return "enabled\n", "", 0, nil
			}
			if len(args) == 2 && args[0] == "is-active" {
				return "active\n", "", 0, nil
			}
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runTuneGPU(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: GPU persistence verification failed.\n" {
		t.Errorf("stderr = %q", serr)
	}
	if len(f.writes) != 1 {
		t.Errorf("writes = %d, want 1 (write precedes verify failure)", len(f.writes))
	}
}

func TestTuneGPUOmittedDevice(t *testing.T) {
	f := gpuFake()
	queries := 0
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		switch name {
		case "nvidia-smi":
			queries++
			if queries == 1 {
				return "0, Enabled\n1, Disabled\n", "", 0, nil
			}
			return "0, Enabled\n", "", 0, nil
		case "systemctl":
			if len(args) == 2 && args[0] == "is-enabled" {
				return "enabled\n", "", 0, nil
			}
			if len(args) == 2 && args[0] == "is-active" {
				return "active\n", "", 0, nil
			}
		}
		return "", "", 0, nil
	}
	code, _, serr, runDir := runTuneGPU(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: GPU persistence verification omitted a device.\n" {
		t.Errorf("stderr = %q", serr)
	}
	journal := readJournalFile(t, runDir)
	for _, want := range []string{"sudo nvidia-smi -i 0 -pm 1", "sudo nvidia-smi -i 1 -pm 0"} {
		if !strings.Contains(journal, want) {
			t.Errorf("journal missing %q:\n%s", want, journal)
		}
	}
}

func TestTuneGPUServiceNotFound(t *testing.T) {
	f := gpuFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "nvidia-smi" {
			return "0, Enabled\n", "", 0, nil
		}
		if name == "systemctl" && len(args) == 2 {
			switch args[0] {
			case "is-enabled":
				return "not-found\n", "", 1, nil
			case "is-active":
				return "inactive\n", "", 3, nil
			}
		}
		return "", "", 0, nil
	}
	code, _, serr, runDir := runTuneGPU(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q, want not-found tolerance", code, serr)
	}
	journal := readJournalFile(t, runDir)
	if !strings.Contains(journal, "restore_service") || !strings.Contains(journal, "not-found") {
		t.Errorf("journal = %q, want restore_service with not-found", journal)
	}
}

func TestTuneOOMHappy(t *testing.T) {
	f := oomFake()
	code, out, serr, runDir := runTuneOOM(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	wantOut := "Installing earlyoom (unified-memory OOM protection)...\n" +
		"  earlyoom active: SIGTERM <512 MiB free, SIGKILL <100 MiB; prefer inference processes and avoid sshd/systemd/ollama.\n"
	if out != wantOut {
		t.Errorf("stdout = %q, want %q", out, wantOut)
	}
	if len(f.writes) != 2 {
		t.Fatalf("writes = %d, want 2", len(f.writes))
	}
	if f.writes[0].Path != sysctl.EarlyoomDefaultPath || !bytes.Equal(f.writes[0].Content, sysctl.EarlyoomDefault()) {
		t.Errorf("write 0 = %q, want defaults path and bytes", f.writes[0].Path)
	}
	if f.writes[1].Path != sysctl.EarlyoomOverridePath || !bytes.Equal(f.writes[1].Content, sysctl.EarlyoomOverride()) {
		t.Errorf("write 1 = %q, want override path and bytes", f.writes[1].Path)
	}
	for _, w := range f.writes {
		if w.Mode != 0o644 || !w.Elevated {
			t.Errorf("write %s mode = %o elevated = %v, want 644 true", w.Path, w.Mode, w.Elevated)
		}
	}
	// earlyoom present: no apt calls at all.
	for _, c := range f.calls {
		if c.Name == "sudo" && len(c.Args) > 0 && c.Args[0] == "apt-get" {
			t.Errorf("unexpected apt call with earlyoom present: %v", c.Args)
		}
	}
	assertArgv(t, f, "systemctl", 0, "is-enabled", "earlyoom.service")
	assertArgv(t, f, "systemctl", 1, "is-active", "earlyoom.service")
	assertArgv(t, f, "systemctl", 2, "is-enabled", "systemd-oomd.service")
	assertArgv(t, f, "systemctl", 3, "is-active", "systemd-oomd.service")
	assertArgv(t, f, "systemctl", 4, "is-enabled", "systemd-oomd.socket")
	assertArgv(t, f, "systemctl", 5, "is-active", "systemd-oomd.socket")
	assertArgv(t, f, "sudo", 0, "mkdir", "-p", tune.EarlyoomDropInDir)
	assertArgv(t, f, "sudo", 1, "systemctl", "daemon-reload")
	assertArgv(t, f, "sudo", 2, "systemctl", "enable", "earlyoom")
	assertArgv(t, f, "sudo", 3, "systemctl", "restart", "earlyoom")
	assertArgv(t, f, "systemctl", 6, "is-active", "--quiet", "earlyoom")
	// Journal: three service inverses then three file inverses in plan order.
	journal := readJournalFile(t, runDir)
	if n := strings.Count(journal, "restore_service"); n != 3 {
		t.Errorf("restore_service lines = %d, want 3", n)
	}
	iSvc := strings.Index(journal, "restore_service")
	iDef := strings.Index(journal, sysctl.EarlyoomDefaultPath)
	iDir := strings.Index(journal, tune.EarlyoomDropInDir)
	iOvr := strings.Index(journal, sysctl.EarlyoomOverridePath)
	if iSvc < 0 || iDef < 0 || iDir < 0 || iOvr < 0 {
		t.Fatalf("journal missing lines:\n%s", journal)
	}
	if iSvc >= iDef || iDef >= iDir || iDir >= iOvr {
		t.Errorf("journal order wrong (want services then default, dir, override):\n%s", journal)
	}
	// The drop-in directory snapshot is metadata-only kind=directory.
	meta, err := os.ReadFile(filepath.Join(runDir, "file-"+tx.SnapshotName(tune.EarlyoomDropInDir), "metadata.json"))
	if err != nil {
		t.Fatalf("read dir snapshot metadata: %v", err)
	}
	if !strings.Contains(string(meta), `"kind": "directory"`) {
		t.Errorf("dir metadata = %s, want directory kind", meta)
	}
}

func TestTuneOOMInstallViaApt(t *testing.T) {
	f := oomFake()
	f.look = map[string]bool{} // earlyoom absent
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "systemctl" && len(args) == 2 {
			switch args[0] {
			case "is-enabled":
				return "enabled\n", "", 0, nil
			case "is-active":
				return "active\n", "", 0, nil
			}
		}
		if name == "systemctl" && len(args) == 3 && args[1] == "--quiet" {
			return "", "", 0, nil
		}
		if name == "sudo" && len(args) >= 2 && args[0] == "apt-get" && args[1] == "update" {
			return "", "update noise\n", 1, nil // Optional: tolerated
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runTuneOOM(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q, want Optional update tolerated", code, serr)
	}
	assertArgv(t, f, "sudo", 1, "apt-get", "update", "-qq")
	assertArgv(t, f, "sudo", 2, "apt-get", "install", "-y", "-qq", "earlyoom")
	found := false
	for _, c := range f.calls {
		if c.Name == "sudo" && len(c.Args) >= 2 && c.Args[0] == "apt-get" && c.Args[1] == "install" {
			found = true
			if c.Env["DEBIAN_FRONTEND"] != "noninteractive" {
				t.Errorf("install env = %v, want DEBIAN_FRONTEND=noninteractive", c.Env)
			}
		}
	}
	if !found {
		t.Error("apt install not called")
	}
}

func TestTuneOOMAptInstallFailure(t *testing.T) {
	f := oomFake()
	f.look = map[string]bool{}
	prev := f.runFn
	f.runFn = func(name string, args []string, env map[string]string, in []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 2 && args[0] == "apt-get" && args[1] == "install" {
			return "", "install failed\n", 1, nil
		}
		return prev(name, args, env, in)
	}
	code, _, serr, _ := runTuneOOM(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "install failed\n" {
		t.Errorf("stderr = %q", serr)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none when apt install fails", len(f.writes))
	}
}

func TestTuneOOMVerifyFailure(t *testing.T) {
	f := oomFake()
	prev := f.runFn
	f.runFn = func(name string, args []string, env map[string]string, in []byte) (string, string, int, error) {
		if name == "systemctl" && len(args) == 3 && args[1] == "--quiet" {
			return "", "", 1, nil
		}
		return prev(name, args, env, in)
	}
	code, _, serr, _ := runTuneOOM(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: earlyoom failed to start.\n" {
		t.Errorf("stderr = %q", serr)
	}
	if len(f.writes) != 2 {
		t.Errorf("writes = %d, want 2 (writes precede verify failure)", len(f.writes))
	}
}

func TestTuneOOMServiceNotFound(t *testing.T) {
	f := oomFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "systemctl" && len(args) == 2 {
			switch args[0] {
			case "is-enabled":
				return "not-found\n", "", 1, nil
			case "is-active":
				return "inactive\n", "", 3, nil
			}
		}
		if name == "systemctl" && len(args) == 3 && args[1] == "--quiet" {
			return "", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, runDir := runTuneOOM(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	journal := readJournalFile(t, runDir)
	if n := strings.Count(journal, "restore_service"); n != 3 {
		t.Errorf("restore_service lines = %d, want 3", n)
	}
	if !strings.Contains(journal, "not-found") {
		t.Errorf("journal = %q, want not-found inverses", journal)
	}
}

func TestTuneOOMRoot(t *testing.T) {
	f := oomFake()
	f.isRootVal = true
	code, _, serr, _ := runTuneOOM(t, f)
	if code != 1 || serr != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("code = %d stderr = %q", code, serr)
	}
	if len(f.writes) != 0 || len(f.calls) != 0 {
		t.Errorf("writes = %d calls = %d, want none after root die", len(f.writes), len(f.calls))
	}
}

func TestTuneCPUHappy(t *testing.T) {
	f := newCPUFake(cpuGov0, cpuGov1)
	f.govReads[cpuGov0] = []string{"powersave\n", "performance\n"}
	f.govReads[cpuGov1] = []string{"schedutil\n", "performance\n"}
	code, out, serr, runDir := runTuneCPU(t, f, []string{cpuGov0, cpuGov1})
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	wantOut := "Setting CPU governors to performance (persisted via systemd unit)...\n" +
		"  governor: performance, applied at boot.\n"
	if out != wantOut {
		t.Errorf("stdout = %q, want %q", out, wantOut)
	}
	if len(f.writes) != 1 {
		t.Fatalf("writes = %d, want 1", len(f.writes))
	}
	if f.writes[0].Path != sysctl.CPUPerformanceUnitPath ||
		!bytes.Equal(f.writes[0].Content, sysctl.CPUPerformanceUnit()) {
		t.Errorf("write = %q, want unit path and bytes", f.writes[0].Path)
	}
	if f.writes[0].Mode != 0o644 || !f.writes[0].Elevated {
		t.Errorf("write mode = %o elevated = %v, want 644 true", f.writes[0].Mode, f.writes[0].Elevated)
	}
	assertArgv(t, f.fakeRunner, "systemctl", 0, "is-enabled", "spark-cpu-performance.service")
	assertArgv(t, f.fakeRunner, "systemctl", 1, "is-active", "spark-cpu-performance.service")
	assertArgv(t, f.fakeRunner, "sudo", 0, "systemctl", "daemon-reload")
	assertArgv(t, f.fakeRunner, "sudo", 1, "systemctl", "enable", "spark-cpu-performance.service")
	assertArgv(t, f.fakeRunner, "sudo", 2, "systemctl", "restart", "spark-cpu-performance.service")
	// Journal order: governor inverses, service inverse, file inverse.
	journal := readJournalFile(t, runDir)
	iGov0 := strings.Index(journal, "restore_governor")
	iGov1 := strings.Index(journal[strings.Index(journal, "restore_governor")+1:], "restore_governor")
	iSvc := strings.Index(journal, "restore_service")
	iFile := strings.Index(journal, "_restore-snapshot")
	if iGov0 < 0 || iSvc < 0 || iFile < 0 || iGov0 >= iSvc || iSvc >= iFile {
		t.Errorf("journal order wrong:\n%s", journal)
	}
	if iGov1 < 0 {
		t.Errorf("want two governor inverses:\n%s", journal)
	}
	if n := strings.Count(journal, "restore_service"); n != 1 {
		t.Errorf("restore_service lines = %d, want 1", n)
	}
}

func TestTuneCPUNoCpufreq(t *testing.T) {
	f := newCPUFake()
	code, out, serr, runDir := runTuneCPU(t, f, nil)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if out != "  (no cpufreq on this platform; skipping)\n" {
		t.Errorf("stdout = %q, want only skipping line", out)
	}
	if len(f.writes) != 0 || len(f.calls) != 0 {
		t.Errorf("writes = %d calls = %d, want none on skip", len(f.writes), len(f.calls))
	}
	if _, err := os.Stat(filepath.Join(runDir, "journal")); !os.IsNotExist(err) {
		t.Errorf("journal exists on skip, want none")
	}
}

func TestTuneCPUVerifyFailure(t *testing.T) {
	f := newCPUFake(cpuGov0)
	f.govReads[cpuGov0] = []string{"powersave\n", "powersave\n"}
	code, _, serr, _ := runTuneCPU(t, f, []string{cpuGov0})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	want := "Error: CPU governor verification failed: " + cpuGov0 + "\n"
	if serr != want {
		t.Errorf("stderr = %q, want %q", serr, want)
	}
	if len(f.writes) != 1 {
		t.Errorf("writes = %d, want 1 (write precedes verify failure)", len(f.writes))
	}
}

func TestTuneCPUInvalidGovernor(t *testing.T) {
	f := newCPUFake(cpuGov0)
	f.govReads[cpuGov0] = []string{"bad governor!\n"}
	code, _, serr, _ := runTuneCPU(t, f, []string{cpuGov0})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr, "governor restore: invalid governor") {
		t.Errorf("stderr = %q, want allowlist failure", serr)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none on journal failure", len(f.writes))
	}
}

func TestTuneCPUGlobDedup(t *testing.T) {
	f := newCPUFake(cpuGov0)
	f.govReads[cpuGov0] = []string{"powersave\n", "performance\n"}
	code, _, serr, runDir := runTuneCPU(t, f, []string{cpuGov0, cpuGov0})
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	journal := readJournalFile(t, runDir)
	if n := strings.Count(journal, "restore_governor"); n != 1 {
		t.Errorf("restore_governor lines = %d, want 1 (dedup by resolved path)", n)
	}
}

func TestTuneCPURoot(t *testing.T) {
	f := newCPUFake(cpuGov0)
	f.isRootVal = true
	code, _, serr, _ := runTuneCPU(t, f, []string{cpuGov0})
	if code != 1 || serr != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("code = %d stderr = %q", code, serr)
	}
	if len(f.writes) != 0 || len(f.calls) != 0 {
		t.Errorf("writes = %d calls = %d, want none after root die", len(f.writes), len(f.calls))
	}
}

func TestCaptureServiceVersions(t *testing.T) {
	// not-found tolerance through the shared helper directly.
	newTx := func(t *testing.T) *tx.Tx {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
		return armTempTx(t)
	}
	tr := newTx(t)
	f := &fakeRunner{
		runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
			if name != "systemctl" || len(args) != 2 {
				return "", "", 0, nil
			}
			switch args[0] {
			case "is-enabled":
				return "not-found\n", "", 1, nil
			case "is-active":
				return "inactive\n", "", 3, nil
			}
			return "", "", 0, nil
		},
	}
	enabled, active, err := captureService(f, tr, "systemd-oomd.service")
	if err != nil || enabled != "not-found" || active != "inactive" {
		t.Fatalf("capture = %q %q err %v", enabled, active, err)
	}
	if j := journalText(t, tr); !strings.Contains(j, "restore_service") || !strings.Contains(j, "not-found") {
		t.Errorf("journal = %q, want not-found inverse", j)
	}

	// Empty output on failure: error, nothing journaled.
	tr2 := newTx(t)
	f2 := &fakeRunner{
		runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
			return "", "", 1, nil
		},
	}
	if _, _, err := captureService(f2, tr2, "earlyoom.service"); err == nil {
		t.Fatal("empty-output capture succeeded, want error")
	}
	if _, err := os.Stat(filepath.Join(tr2.RunDir, "journal")); !os.IsNotExist(err) {
		t.Error("journal written despite empty-output capture, want none")
	}

	// Unparseable verdict: allowlist error, nothing journaled.
	tr3 := newTx(t)
	f3 := &fakeRunner{
		runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
			if len(args) == 2 && args[0] == "is-enabled" {
				return "garbage\n", "", 0, nil
			}
			return "active\n", "", 0, nil
		},
	}
	if _, _, err := captureService(f3, tr3, "earlyoom.service"); err == nil {
		t.Fatal("garbage verdict capture succeeded, want error")
	}
	if _, err := os.Stat(filepath.Join(tr3.RunDir, "journal")); !os.IsNotExist(err) {
		t.Error("journal written despite invalid verdict, want none")
	}
}
