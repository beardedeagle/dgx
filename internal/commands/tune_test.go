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

const sysctlConfPath = "/etc/sysctl.d/90-spark-pair.conf"

// runTuneSysctl runs tuneSysctl against a fresh HOME, releasing the held
// transaction after (dispatch owns it in production).
func runTuneSysctl(t *testing.T, f *fakeRunner) (code int, out, serr, runDir string) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SPARK_RUN_ID", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code = tuneSysctl(f, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		runDir = held.RunDir
	}
	return code, oBuf.String(), eBuf.String(), runDir
}

// tuneFake builds the happy-path tune fake: every live key present with a
// canned value, fragment absent, sudo validation ok, apply ok.
func tuneFake() *fakeRunner {
	f := &fakeRunner{files: map[string]bool{}, reads: map[string][]byte{}}
	for _, key := range []string{
		"net.core.rmem_max", "net.core.wmem_max",
		"net.ipv4.tcp_rmem", "net.ipv4.tcp_wmem",
		"net.core.netdev_max_backlog", "net.core.default_qdisc",
		"vm.swappiness", "vm.vfs_cache_pressure",
	} {
		proc := "/proc/sys/" + strings.ReplaceAll(key, ".", "/")
		f.files[proc] = true
		f.reads[proc] = []byte("1\n")
	}
	// sysctl reads come from /proc (pure Go reads), not a sysctl subprocess;
	// everything else stays unprivileged-ok.
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		return "", "", 0, nil
	}
	return f
}

func TestTuneSysctlRoot(t *testing.T) {
	f := tuneFake()
	f.isRootVal = true
	code, _, serr, _ := runTuneSysctl(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("stderr = %q", serr)
	}
	if len(f.writes) != 0 || len(f.calls) != 0 {
		t.Errorf("writes = %d calls = %d, want none after root die", len(f.writes), len(f.calls))
	}
}

func TestTuneSysctlSudoValidation(t *testing.T) {
	f := tuneFake()
	f.sudoValidateFn = func() (string, int, error) {
		return "sudo: a password is required\n", 1, nil
	}
	code, _, serr, _ := runTuneSysctl(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "sudo: a password is required\n" {
		t.Errorf("stderr = %q, want sudo voice forwarded, no die text", serr)
	}
	if len(f.writes) != 0 || len(f.calls) != 0 {
		t.Errorf("writes = %d calls = %d, want none after sudo failure", len(f.writes), len(f.calls))
	}
}

func TestTuneSysctlHappyAbsentFile(t *testing.T) {
	f := tuneFake()
	code, out, serr, runDir := runTuneSysctl(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	wantOut := "Applying network sysctls (" + sysctlConfPath + ")...\n" +
		"  socket buffers raised to 512 MiB, backlog 250k, qdisc fq\n"
	if out != wantOut {
		t.Errorf("stdout = %q, want %q", out, wantOut)
	}
	if len(f.writes) != 1 {
		t.Fatalf("writes = %d, want 1", len(f.writes))
	}
	w := f.writes[0]
	if w.Path != sysctlConfPath {
		t.Errorf("write path = %q, want %q", w.Path, sysctlConfPath)
	}
	if !bytes.Equal(w.Content, sysctl.Conf()) {
		t.Errorf("write content differs from sysctl.Conf()")
	}
	if w.Mode != 0o644 {
		t.Errorf("write mode = %o, want 644 (absent file)", w.Mode)
	}
	if !w.Elevated {
		t.Error("write not elevated, want true")
	}
	assertArgv(t, f, "sudo", 0, "tee", "/proc/sys/net/core/rmem_max")
	// Live keys captured in plan order via /proc reads (unprivileged).
	// (counts asserted by journal content below.)
	// Journal: live inverse before the file inverse.
	raw, err := os.ReadFile(filepath.Join(runDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	journal := string(raw)
	iLive := strings.Index(journal, "sudo sysctl -w net.core.rmem_max=")
	iFile := strings.Index(journal, "_restore-snapshot")
	if iLive < 0 || iFile < 0 || iLive > iFile {
		t.Errorf("journal order = %q, want live inverse then file inverse", journal)
	}
	if !strings.Contains(journal, runDir) {
		t.Errorf("journal missing run dir: %q", journal)
	}
}

func TestTuneSysctlExistingModePreserved(t *testing.T) {
	f := tuneFake()
	f.stats = map[string]statInfo{sysctlConfPath: {kind: "file", mode: 0o600}}
	f.reads = map[string][]byte{sysctlConfPath: []byte("old\n")}
	code, _, serr, _ := runTuneSysctl(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if len(f.writes) != 1 || f.writes[0].Mode != 0o600 {
		t.Errorf("writes = %+v, want mode 600 preserved", f.writes)
	}
}

func TestTuneSysctlLiveKeyAbsent(t *testing.T) {
	f := tuneFake()
	delete(f.files, "/proc/sys/vm/swappiness")
	delete(f.reads, "/proc/sys/vm/swappiness")
	code, _, serr, runDir := runTuneSysctl(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	raw, err := os.ReadFile(filepath.Join(runDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	if strings.Contains(string(raw), "vm.swappiness") {
		t.Errorf("journal contains absent key: %q", raw)
	}
}

func TestTuneSysctlApplyFailure(t *testing.T) {
	f := tuneFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sysctl" {
			return "1\n", "", 0, nil
		}
		if name == "sudo" {
			return "", "sysctl: cannot stat /proc/sys/net/core/rmem_max\n", 1, nil
		}
		return "", "", 0, nil
	}
	code, out, serr, _ := runTuneSysctl(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.HasPrefix(out, "Applying network sysctls") {
		t.Errorf("stdout = %q, want Applying line even on apply failure", out)
	}
	if strings.Contains(out, "socket buffers raised") {
		t.Errorf("stdout = %q, want no success line on failure", out)
	}
	if !strings.Contains(serr, "sysctl: cannot stat /proc/sys/net/core/rmem_max") {
		t.Errorf("stderr = %q", serr)
	}
	if len(f.writes) != 1 {
		t.Errorf("writes = %d, want the write happened before apply failure", len(f.writes))
	}
}

func TestTuneSysctlArmFailure(t *testing.T) {
	f := tuneFake()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SPARK_RUN_ID", "not-a-run-id")
	var out, serr bytes.Buffer
	code := tuneSysctl(f, &out, &serr)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr.String(), "invalid run id") {
		t.Errorf("stderr = %q, want arm error", serr.String())
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none when arm fails", len(f.writes))
	}
}

func TestTuneSysctlWiringShape(t *testing.T) {
	// The plan decode used by tuneSysctl, pinned here so the other tune
	// commands copy a known shape (single write, single verify exec).
	plan := tune.PlanSysctl()
	if err := plan.Validate(); err != nil {
		t.Fatalf("PlanSysctl invalid: %v", err)
	}
	if len(plan.Writes) != 1 || len(plan.Execs) != 1 || !plan.Execs[0].Verify {
		t.Errorf("plan shape = %+v, want 1 write + 1 verify exec", plan)
	}
	if !bytes.Equal(plan.Writes[0].Content, sysctl.Conf()) {
		t.Error("plan content differs from sysctl.Conf()")
	}
}

func TestTuneSysctlTabsJournaled(t *testing.T) {
	f := tuneFake()
	f.reads["/proc/sys/net/ipv4/tcp_rmem"] = []byte("4096\t87380\t536870912\n")
	f.reads["/proc/sys/net/ipv4/tcp_wmem"] = []byte("4096\t65536\t536870912\n")
	code, _, serr, runDir := runTuneSysctl(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q, want tab live values accepted", code, serr)
	}
	raw, err := os.ReadFile(filepath.Join(runDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	if !strings.Contains(string(raw), "4096\t87380\t536870912") {
		t.Errorf("journal = %q, want tab-separated value", raw)
	}
}

func runTuneSwap(t *testing.T, f *fakeRunner) (code int, out, serr, runDir string) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SPARK_RUN_ID", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code = tuneSwap(f, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		runDir = held.RunDir
	}
	return code, oBuf.String(), eBuf.String(), runDir
}

func TestTuneSwapBaselineCaptured(t *testing.T) {
	f := tuneFake()
	code, _, serr, _ := runTuneSwap(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	logDir := filepath.Join(os.Getenv("HOME"), ".spark-pair-logs")
	raw, err := os.ReadFile(filepath.Join(logDir, "baseline-swap", "state"))
	if err != nil {
		t.Fatalf("read baseline state: %v", err)
	}
	if err := tune.ParsePolicyState(raw, tune.PolicySwap); err != nil {
		t.Errorf("baseline state invalid: %v (raw %q)", err, raw)
	}
	if _, err := os.Stat(filepath.Join(logDir, "baseline-swap", "0", "metadata.json")); err != nil {
		t.Errorf("baseline slot missing: %v", err)
	}
}
