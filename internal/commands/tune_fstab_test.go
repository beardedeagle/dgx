package commands

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/tx"
)

const fstabPath = "/etc/fstab"
const fstabBackupPath = "/etc/fstab.spark-bak"

// runTuneFstab runs tuneFstab against a fresh HOME, releasing the held
// transaction after (dispatch owns it in production).
func runTuneFstab(t *testing.T, f *fakeRunner) (code int, out, serr, runDir string) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	t.Setenv("SPARK_RUN_ID", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code = tuneFstab(f, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		runDir = held.RunDir
	}
	return code, oBuf.String(), eBuf.String(), runDir
}

const fstabNeedsRewrite = "UUID=1111-2222 / ext4 defaults 0 1\n"
const fstabAlreadyNoatime = "UUID=1111-2222 / ext4 defaults,noatime 0 1\n"

// fstabFake builds the happy-path fake for rewrite + remount: live options
// without noatime, fstab without noatime, findmnt verify ok, remount ok
// (the second live read reports noatime).
func fstabFake() *fakeRunner {
	f := &fakeRunner{
		stats:   map[string]statInfo{fstabPath: {kind: "file", mode: 0o644, uid: 0, gid: 0, atimeNs: 1, mtimeNs: 2}},
		reads:   map[string][]byte{fstabPath: []byte(fstabNeedsRewrite)},
		resolve: map[string]string{fstabPath: fstabPath},
	}
	liveReads := 0
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 1 && args[0] == "findmnt" && len(args) > 1 && args[1] == "-no" {
			liveReads++
			if liveReads == 1 {
				return "rw,relatime\n", "", 0, nil
			}
			return "rw,relatime,noatime\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	return f
}

func TestTuneFstabRoot(t *testing.T) {
	f := fstabFake()
	f.isRootVal = true
	code, _, serr, _ := runTuneFstab(t, f)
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

func TestTuneFstabHappyRewriteRemount(t *testing.T) {
	f := fstabFake()
	code, out, serr, runDir := runTuneFstab(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	wantOut := "Updated fstab; backup at " + fstabBackupPath + ".\n" +
		"noatime set on / in fstab and the live mount.\n" +
		"Access-time updates are disabled. Existing discard and fstrim settings are unchanged.\n"
	if out != wantOut {
		t.Errorf("stdout = %q, want %q", out, wantOut)
	}
	if len(f.writes) != 3 {
		t.Fatalf("writes = %d, want 3 (backup, staged, fstab)", len(f.writes))
	}
	if f.writes[0].Path != fstabBackupPath {
		t.Errorf("write[0].Path = %q, want backup first (oracle order)", f.writes[0].Path)
	}
	if f.writes[1].Path == fstabBackupPath || f.writes[1].Path == fstabPath {
		t.Errorf("write[1].Path = %q, want self-provisioned staged temp", f.writes[1].Path)
	}
	if f.writes[2].Path != fstabPath || string(f.writes[2].Content) != "UUID=1111-2222 / ext4 defaults,noatime 0 1\n" {
		t.Errorf("write[2] = %q %q, want rewritten fstab last", f.writes[2].Path, f.writes[2].Content)
	}
	// Remount with live options + noatime, once.
	mounts := 0
	for _, c := range f.calls {
		if c.Name == "sudo" && len(c.Args) >= 1 && c.Args[0] == "mount" {
			mounts++
			if len(c.Args) != 4 || c.Args[1] != "-o" || c.Args[2] != "remount,rw,relatime,noatime" || c.Args[3] != "/" {
				t.Errorf("mount argv = %q, want [-o remount,rw,relatime,noatime /]", c.Args)
			}
		}
	}
	if mounts != 1 {
		t.Errorf("mount calls = %d, want 1", mounts)
	}
	// Journal: remount inverse before the fstab restore inverse.
	raw, err := os.ReadFile(filepath.Join(runDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	journal := string(raw)
	iRemount := strings.Index(journal, "remount,rw,relatime")
	iFstab := strings.Index(journal, "_restore-snapshot")
	iBackup := strings.Index(journal, fstabBackupPath)
	if iRemount < 0 || iFstab < 0 || iRemount > iFstab {
		t.Errorf("journal order = %q, want remount inverse then fstab restore", journal)
	}
	if iBackup < iFstab {
		t.Errorf("journal = %q, want fstab restore before backup restore", journal)
	}
}

func TestTuneFstabNoOp(t *testing.T) {
	f := fstabFake()
	f.reads[fstabPath] = []byte(fstabAlreadyNoatime)
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 1 && args[0] == "findmnt" {
			return "rw,noatime\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, out, serr, runDir := runTuneFstab(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if out != "noatime already set on / in fstab and the live mount; nothing to do.\n" {
		t.Errorf("stdout = %q, want NoOp line only", out)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want 0 on NoOp", len(f.writes))
	}
	for _, c := range f.calls {
		if c.Name == "sudo" && len(c.Args) >= 1 && c.Args[0] == "mount" {
			t.Error("mount ran on NoOp, want none")
		}
	}
	// The oracle snapshots fstab before the NoOp return, so the journal
	// still carries the fstab restore inverse.
	raw, err := os.ReadFile(filepath.Join(runDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	if !strings.Contains(string(raw), "_restore-snapshot") || !strings.Contains(string(raw), fstabPath) {
		t.Errorf("journal = %q, want fstab restore inverse on NoOp", raw)
	}
	if strings.Contains(string(raw), "mount -o") {
		t.Errorf("journal = %q, want no remount inverse when live already has noatime", raw)
	}
}

func TestTuneFstabPersistentOnlyRemounts(t *testing.T) {
	f := fstabFake()
	f.reads[fstabPath] = []byte(fstabAlreadyNoatime)
	code, out, serr, _ := runTuneFstab(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if strings.Contains(out, "Updated fstab") {
		t.Errorf("stdout = %q, want no Updated line when only remounting", out)
	}
	var fstabWrites int
	for _, w := range f.writes {
		if w.Path == fstabPath {
			fstabWrites++
		}
	}
	if fstabWrites != 0 {
		t.Errorf("fstab writes = %d, want 0 (persistent already)", fstabWrites)
	}
	mounts := 0
	for _, c := range f.calls {
		if c.Name == "sudo" && len(c.Args) >= 1 && c.Args[0] == "mount" {
			mounts++
		}
	}
	if mounts != 1 {
		t.Errorf("mount calls = %d, want 1 (live lacks noatime)", mounts)
	}
}

func TestTuneFstabRewriteOnly(t *testing.T) {
	f := fstabFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 1 && args[0] == "findmnt" {
			return "rw,noatime\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, out, serr, _ := runTuneFstab(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if !strings.Contains(out, "Updated fstab") {
		t.Errorf("stdout = %q, want Updated line", out)
	}
	for _, c := range f.calls {
		if c.Name == "sudo" && len(c.Args) >= 1 && c.Args[0] == "mount" {
			t.Error("mount ran when live already has noatime, want none")
		}
	}
}

func TestTuneFstabMalformedNoRoot(t *testing.T) {
	f := fstabFake()
	f.reads[fstabPath] = []byte("UUID=1111-2222 /nonext ext4 defaults 0 1\n")
	code, _, serr, _ := runTuneFstab(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr, "no root filesystem entry") {
		t.Errorf("stderr = %q, want root-entry die text", serr)
	}
	var fstabWrites int
	for _, w := range f.writes {
		if w.Path == fstabPath {
			fstabWrites++
		}
	}
	if fstabWrites != 0 {
		t.Errorf("fstab writes = %d, want 0 when no root entry", fstabWrites)
	}
}

func TestTuneFstabStagedVerifyFailure(t *testing.T) {
	f := fstabFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 1 && args[0] == "findmnt" && len(args) > 1 && args[1] == "--verify" {
			return "", "findmnt: /etc/fstab: no UUID\n", 1, nil
		}
		if name == "sudo" && len(args) >= 1 && args[0] == "findmnt" {
			return "rw,relatime\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runTuneFstab(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr, "edited fstab failed 'findmnt --verify'; configuration not applied.") {
		t.Errorf("stderr = %q, want staged-verify die text", serr)
	}
	// The backup was already written (oracle order), the fstab itself was
	// never published (the staged temp write is not the fstab).
	if len(f.writes) == 0 || f.writes[0].Path != fstabBackupPath {
		t.Errorf("writes = %+v, want backup first", f.writes)
	}
	for _, w := range f.writes {
		if w.Path == fstabPath {
			t.Errorf("fstab published despite staged failure: %+v", w)
		}
	}
	for _, c := range f.calls {
		if c.Name == "sudo" && len(c.Args) >= 1 && c.Args[0] == "mount" {
			t.Error("mount ran after staged failure, want none")
		}
	}
}

func TestTuneFstabResolveFailure(t *testing.T) {
	f := fstabFake()
	f.resolve = map[string]string{}
	code, _, serr, _ := runTuneFstab(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: could not resolve /etc/fstab.\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestTuneFstabSymlink(t *testing.T) {
	f := fstabFake()
	const real = "/etc/fstab.real"
	f.stats = map[string]statInfo{
		fstabPath: {kind: "link", mode: 0o777, link: "fstab.real"},
		real:      {kind: "file", mode: 0o644, uid: 0, gid: 0},
	}
	f.links = map[string]string{fstabPath: "fstab.real"}
	f.resolve = map[string]string{fstabPath: real}
	f.reads = map[string][]byte{real: []byte(fstabNeedsRewrite)}
	code, _, serr, runDir := runTuneFstab(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q, want symlinked fstab supported", code, serr)
	}
	raw, err := os.ReadFile(filepath.Join(runDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	journal := string(raw)
	if !strings.Contains(journal, fstabPath) || !strings.Contains(journal, real) {
		t.Errorf("journal = %q, want link and referent restore inverses", journal)
	}
	logDir := filepath.Join(os.Getenv("HOME"), ".spark-pair-logs")
	if _, err := os.Stat(filepath.Join(logDir, "baseline-fstab", "metadata.json")); err != nil {
		t.Errorf("baseline-fstab missing: %v", err)
	}
}

func TestTuneFstabLiveOptsFailure(t *testing.T) {
	f := fstabFake()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 1 && args[0] == "findmnt" && len(args) > 1 && args[1] == "-no" {
			return "", "", 1, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _ := runTuneFstab(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: could not read the live root mount options.\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestValidateStagedDockerdUnsupportedSkips(t *testing.T) {
	f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" && len(args) >= 1 && args[0] == "dockerd" {
			return "", "dockerd: command not found\n", 1, nil
		}
		return "", "", 0, nil
	}}
	if err := validateStaged(f, "dockerd-validate", []byte("{}")); err != nil {
		t.Fatalf("validateStaged unsupported = %v, want nil (skip)", err)
	}
}

func TestValidateStagedDockerdPassFail(t *testing.T) {
	mk := func(validateCode int) *fakeRunner {
		return &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
			if name == "sudo" && len(args) >= 2 && args[0] == "dockerd" && args[1] == "--help" {
				return "Usage of dockerd:\n  --validate\n", "", 0, nil
			}
			if name == "sudo" && len(args) >= 2 && args[0] == "dockerd" && args[1] == "--validate" {
				return "", "", validateCode, nil
			}
			return "", "", 0, nil
		}}
	}
	if err := validateStaged(mk(0), "dockerd-validate", []byte("{}")); err != nil {
		t.Fatalf("validateStaged pass = %v, want nil", err)
	}
	if err := validateStaged(mk(1), "dockerd-validate", []byte("{}")); err == nil ||
		!strings.Contains(err.Error(), "merged daemon.json failed 'dockerd --validate'; not applied.") {
		t.Errorf("validateStaged fail = %v, want dockerd die text", err)
	}
}

func TestValidateStagedUnknown(t *testing.T) {
	if err := validateStaged(&fakeRunner{}, "bogus", []byte("x")); err == nil {
		t.Error("unknown check accepted, want error")
	}
}
