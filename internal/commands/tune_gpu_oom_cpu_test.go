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
// governor-reading wrapper for CPU) and a fresh HOME. Service capture runs
// through the newCapturer seam with a fake client that returns the same
// verdicts the old fake runner's systemctl mocks served (not-found /
// inactive). No test executes a real binary or touches a real config path.

func init() {
	newCapturer = func() (capturer, error) {
		return fakeCapturer{capture: func(unit string) (string, string, error) {
			return "not-found", "inactive", nil
		}}, nil
	}
}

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
// drop-in directory already existing. The systemctl state is mutable: stop
// flips active to inactive and disable flips enabled to disabled, like a
// real host.
func oomFake() *fakeRunner {
	f := &fakeRunner{
		look: map[string]bool{"earlyoom": true},
		stats: map[string]statInfo{
			tune.EarlyoomDropInDir: {kind: "directory", mode: 0o755},
		},
	}
	enabled := map[string]string{"earlyoom.service": "enabled", "systemd-oomd.service": "enabled", "systemd-oomd.socket": "enabled"}
	active := map[string]string{"earlyoom.service": "active", "systemd-oomd.service": "active", "systemd-oomd.socket": "active"}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "systemctl" && len(args) == 2 {
			switch args[0] {
			case "is-enabled":
				return enabled[args[1]] + "\n", "", 0, nil
			case "is-active":
				return active[args[1]] + "\n", "", 0, nil
			}
		}
		if name == "systemctl" && len(args) == 3 && args[0] == "is-active" && args[1] == "--quiet" {
			return "", "", 0, nil
		}
		if name == "sudo" && len(args) >= 3 && args[0] == "systemctl" {
			unit := args[len(args)-1]
			switch args[1] {
			case "stop":
				if _, ok := active[unit]; ok {
					active[unit] = "inactive"
				}
			case "disable":
				if _, ok := enabled[unit]; ok {
					enabled[unit] = "disabled"
				}
			}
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
	// Call order: pre-query, sudo execs, post-query. Service capture
	// runs via D-Bus (newCapturer fake in TestCaptureServiceVersions).
	calls := f.calls
	if len(calls) != 5 {
		t.Fatalf("calls = %d (%v), want 5", len(calls), calls)
	}
	if calls[0].Name != "nvidia-smi" {
		t.Errorf("call 0 = %s, want pre-query nvidia-smi", calls[0].Name)
	}
	assertArgv(t, f, "sudo", 0, "systemctl", "daemon-reload")
	assertArgv(t, f, "sudo", 1, "systemctl", "enable", "spark-gpu-persistence.service")
	assertArgv(t, f, "sudo", 2, "systemctl", "restart", "spark-gpu-persistence.service")
	if calls[4].Name != "nvidia-smi" {
		t.Errorf("call 4 = %s, want post-query nvidia-smi", calls[4].Name)
	}
	// Journal order: device inverse, service inverse, file inverse, then the
	// oracle's disable --now undo.
	journal := readJournalFile(t, runDir)
	iDev := strings.Index(journal, "sudo nvidia-smi -i 0 -pm 1")
	iSvc := strings.Index(journal, "restore_service")
	iFile := strings.Index(journal, "_restore-snapshot")
	iUndo := strings.Index(journal, "disable --now spark-gpu-persistence.service")
	if iDev < 0 || iSvc < 0 || iFile < 0 || iUndo < 0 || iDev >= iSvc || iSvc >= iFile || iFile >= iUndo {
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
	// systemd-oomd stop/disable runs before the install (oracle order:
	// socket then service), then mkdir + earlyoom execs.
	assertArgv(t, f, "sudo", 0, "systemctl", "stop", "systemd-oomd.socket")
	assertArgv(t, f, "sudo", 1, "systemctl", "disable", "systemd-oomd.socket")
	assertArgv(t, f, "sudo", 2, "systemctl", "disable", "--runtime", "systemd-oomd.socket")
	assertArgv(t, f, "sudo", 3, "systemctl", "stop", "systemd-oomd.service")
	assertArgv(t, f, "sudo", 4, "systemctl", "disable", "systemd-oomd.service")
	assertArgv(t, f, "sudo", 5, "systemctl", "disable", "--runtime", "systemd-oomd.service")
	assertArgv(t, f, "sudo", 6, "mkdir", "-p", tune.EarlyoomDropInDir)
	assertArgv(t, f, "sudo", 7, "systemctl", "daemon-reload")
	assertArgv(t, f, "sudo", 8, "systemctl", "enable", "earlyoom")
	assertArgv(t, f, "sudo", 9, "systemctl", "restart", "earlyoom")
	// The earlyoom verify ran (index shifts with the policy/oomd queries).
	foundVerify := false
	for _, c := range f.callsTo("systemctl") {
		if len(c.Args) == 3 && c.Args[0] == "is-active" && c.Args[1] == "--quiet" {
			foundVerify = true
		}
	}
	if !foundVerify {
		t.Error("earlyoom is-active --quiet verify did not run")
	}
	// Journal: the baseline capture snapshots the three files first (oracle
	// policy_baseline order), then the three service inverses.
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
	if iDef >= iSvc || iDef >= iDir || iDir >= iOvr {
		t.Errorf("journal order wrong (want default, dir, override before services):\n%s", journal)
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
	prev := f.runFn
	f.runFn = func(name string, args []string, env map[string]string, in []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 2 && args[0] == "apt-get" && args[1] == "update" {
			return "", "update noise\n", 1, nil // Optional: tolerated
		}
		return prev(name, args, env, in)
	}
	code, _, serr, _ := runTuneOOM(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q, want Optional update tolerated", code, serr)
	}
	assertArgv(t, f, "sudo", 6, "mkdir", "-p", tune.EarlyoomDropInDir)
	assertArgv(t, f, "sudo", 7, "apt-get", "update", "-qq")
	assertArgv(t, f, "sudo", 8, "apt-get", "install", "-y", "-qq", "earlyoom")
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
	assertArgv(t, f.fakeRunner, "sudo", 0, "systemctl", "daemon-reload")
	assertArgv(t, f.fakeRunner, "sudo", 1, "systemctl", "enable", "spark-cpu-performance.service")
	assertArgv(t, f.fakeRunner, "sudo", 2, "systemctl", "restart", "spark-cpu-performance.service")
	// Journal order: governor inverses, service inverse, file inverse, then
	// the oracle's disable --now undo.
	journal := readJournalFile(t, runDir)
	iGov0 := strings.Index(journal, "restore_governor")
	iGov1 := strings.Index(journal[strings.Index(journal, "restore_governor")+1:], "restore_governor")
	iSvc := strings.Index(journal, "restore_service")
	iFile := strings.Index(journal, "_restore-snapshot")
	iUndo := strings.Index(journal, "disable --now spark-cpu-performance.service")
	if iGov0 < 0 || iSvc < 0 || iFile < 0 || iUndo < 0 || iGov0 >= iSvc || iSvc >= iFile || iFile >= iUndo {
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

func TestTuneOOMBaselineCaptured(t *testing.T) {
	f := oomFake()
	code, _, serr, _ := runTuneOOM(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	logDir := filepath.Join(os.Getenv("HOME"), ".spark-pair-logs")
	raw, err := os.ReadFile(filepath.Join(logDir, "baseline-oom", "state"))
	if err != nil {
		t.Fatalf("read baseline state: %v", err)
	}
	if err := tune.ParsePolicyState(raw, tune.PolicyOOM); err != nil {
		t.Errorf("baseline state invalid: %v (raw %q)", err, raw)
	}
	for i := 0; i < 3; i++ {
		if _, err := os.Stat(filepath.Join(logDir, "baseline-oom", string(rune('0'+i)), "metadata.json")); err != nil {
			t.Errorf("baseline slot %d missing: %v", i, err)
		}
	}
}

func TestTuneOOMDPostCheckFails(t *testing.T) {
	f := oomFake()
	// systemd-oomd stays active despite the stop/disable (host ignores it).
	prev := f.runFn
	f.runFn = func(name string, args []string, env map[string]string, in []byte) (string, string, int, error) {
		if name == "systemctl" && len(args) == 2 {
			switch args[0] {
			case "is-enabled":
				return "enabled\n", "", 0, nil
			case "is-active":
				return "active\n", "", 0, nil
			}
		}
		return prev(name, args, env, in)
	}
	code, _, serr, _ := runTuneOOM(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want post-check failure", code)
	}
	if !strings.Contains(serr, "systemd-oomd.service remains active or enabled.") {
		t.Errorf("stderr = %q, want oomd post-check die", serr)
	}
}

func TestTuneCPUPolicyNSymlink(t *testing.T) {
	// The glob finds .../cpu0/cpufreq/scaling_governor, which resolves to
	// .../cpu0/cpufreq/policy0/scaling_governor on the normal layout.
	resolved := "/sys/devices/system/cpu/cpu0/cpufreq/policy0/scaling_governor"
	f := newCPUFake(cpuGov0)
	f.resolve[cpuGov0] = resolved
	f.govReads[resolved] = []string{"powersave\n", "performance\n"}
	code, _, serr, runDir := runTuneCPU(t, f, []string{cpuGov0})
	if code != 0 {
		t.Fatalf("code = %d stderr %q, want policyN layout accepted", code, serr)
	}
	journal := readJournalFile(t, runDir)
	if !strings.Contains(journal, resolved) {
		t.Errorf("journal = %q, want resolved policy path", journal)
	}
}

// swapNewCapturer overrides newCapturer with a fake client for one test.
func swapNewCapturer(t *testing.T, capture func(unit string) (string, string, error)) {
	t.Helper()
	old := newCapturer
	newCapturer = func() (capturer, error) {
		return fakeCapturer{capture: capture}, nil
	}
	t.Cleanup(func() { newCapturer = old })
}

// fakeCapturer is the test double for captureService.
type fakeCapturer struct {
	capture func(unit string) (string, string, error)
}

func (f fakeCapturer) Capture(unit string) (string, string, error) { return f.capture(unit) }
func (f fakeCapturer) Release() error                              { return nil }

func TestCaptureServiceVersions(t *testing.T) {
	// not-found tolerance through the shared helper directly.
	newTx := func(t *testing.T) *tx.Tx {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
		return armTempTx(t)
	}
	swapNewCapturer(t, func(unit string) (string, string, error) {
		return "not-found", "inactive", nil
	})
	tr := newTx(t)
	enabled, active, err := captureService(tr, "systemd-oomd.service")
	if err != nil || enabled != "not-found" || active != "inactive" {
		t.Fatalf("capture = %q %q err %v", enabled, active, err)
	}
	if j := journalText(t, tr); !strings.Contains(j, "restore_service") || !strings.Contains(j, "not-found") {
		t.Errorf("journal = %q, want not-found inverse", j)
	}

	// Empty output on failure: error, nothing journaled.
	swapNewCapturer(t, func(unit string) (string, string, error) {
		return "", "", nil
	})
	tr2 := newTx(t)
	if _, _, err := captureService(tr2, "earlyoom.service"); err == nil {
		t.Fatal("empty-output capture succeeded, want error")
	}
	if _, err := os.Stat(filepath.Join(tr2.RunDir, "journal")); !os.IsNotExist(err) {
		t.Error("journal written despite empty-output capture, want none")
	}

	// Unparseable verdict: allowlist error, nothing journaled.
	swapNewCapturer(t, func(unit string) (string, string, error) {
		return "garbage", "active", nil
	})
	tr3 := newTx(t)
	if _, _, err := captureService(tr3, "earlyoom.service"); err == nil {
		t.Fatal("garbage verdict capture succeeded, want error")
	}
	if _, err := os.Stat(filepath.Join(tr3.RunDir, "journal")); !os.IsNotExist(err) {
		t.Error("journal written despite invalid verdict, want none")
	}
}
