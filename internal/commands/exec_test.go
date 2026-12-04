// Test seam for the mutating commands: fakeRunner implements the runner
// interface with canned host state and records every call. No fake ever
// executes a real binary — in particular sudoValidate is always faked, so
// no test can trigger a real sudo prompt. Real-exec coverage is limited to
// realRunner.localRun with inert system binaries (/usr/bin/env, /bin/false,
// /bin/cat) and a nonexistent binary.
package commands

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/tx"
)

// fakeCall records one localRun invocation.
type fakeCall struct {
	Name  string
	Args  []string
	Env   map[string]string
	Stdin []byte
}

// writeRecord records one writeTarget invocation.
type writeRecord struct {
	Path     string
	Content  []byte
	Mode     os.FileMode
	Elevated bool
}

// fakeRunner is the test runner seam: canned host state, recorded calls.
type fakeRunner struct {
	calls []fakeCall

	isRootVal bool
	look      map[string]bool
	files     map[string]bool

	runFn          func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error)
	sudoValidateFn func() (string, int, error)

	stats   map[string]statInfo
	statErr map[string]error
	reads   map[string][]byte
	links   map[string]string
	resolve map[string]string

	writes   []writeRecord
	writeErr error

	statCalls int

	linksFound []netlink.Link
	addresses  []netlink.Addr
	routes     map[bool][]netlink.Route
	routeErr   error
	rdmaPorts  []fabric.IfaceLink
	gids       map[string]map[string]bool
}

// IsFake marks test fakes so production code with test-only fallbacks
// never references the test type directly.
func (f *fakeRunner) IsFake() bool { return true }

func (f *fakeRunner) serviceState(unit string) (string, string, error) {
	enabled, _, _, err := f.localRun("systemctl", []string{"is-enabled", unit}, nil, nil)
	if err != nil {
		return "", "", err
	}
	active, _, _, err := f.localRun("systemctl", []string{"is-active", unit}, nil, nil)
	return strings.TrimSpace(enabled), strings.TrimSpace(active), err
}

func (f *fakeRunner) unitFileExists(unit string) (bool, error) {
	_, _, code, err := f.localRun("systemctl", []string{"cat", unit}, nil, nil)
	return code == 0, err
}

func (f *fakeRunner) serviceActive(unit string) (bool, error) {
	_, _, code, err := f.localRun("systemctl", []string{"is-active", "--quiet", unit}, nil, nil)
	return code == 0, err
}

func (f *fakeRunner) networkLinks() ([]netlink.Link, error) { return f.linksFound, nil }

func (f *fakeRunner) networkAddresses(bool) ([]netlink.Addr, error) { return f.addresses, nil }

func (f *fakeRunner) networkRoutes(ipv6 bool) ([]netlink.Route, error) {
	return f.routes[ipv6], f.routeErr
}

func (f *fakeRunner) roceV4GIDs(_, iface string) (map[string]bool, error) {
	return f.gids[iface], nil
}

func (f *fakeRunner) rocePorts() ([]fabric.IfaceLink, error) { return f.rdmaPorts, nil }

func (f *fakeRunner) isRoot() bool { return f.isRootVal }

func (f *fakeRunner) lookPath(name string) bool { return f.look[name] }

func (f *fakeRunner) fileExists(path string) bool { return f.files[path] }

func (f *fakeRunner) localRun(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
	f.calls = append(f.calls, fakeCall{Name: name, Args: args, Env: env, Stdin: stdin})
	if f.runFn != nil {
		return f.runFn(name, args, env, stdin)
	}
	return "", "", 0, nil
}

func (f *fakeRunner) sudoValidate() (string, int, error) {
	if f.sudoValidateFn != nil {
		return f.sudoValidateFn()
	}
	return "", 0, nil
}

func (f *fakeRunner) statPath(path string, _ bool) (statInfo, error) {
	f.statCalls++
	if err := f.statErr[path]; err != nil {
		return statInfo{}, err
	}
	if info, ok := f.stats[path]; ok {
		return info, nil
	}
	return statInfo{kind: "absent"}, nil
}

func (f *fakeRunner) readPath(path string, _ bool) ([]byte, error) {
	if raw, ok := f.reads[path]; ok {
		return raw, nil
	}
	return nil, errors.New("no such file")
}

func (f *fakeRunner) readLink(path string, _ bool) (string, error) {
	if target, ok := f.links[path]; ok {
		return target, nil
	}
	return "", errors.New("not a symlink")
}

func (f *fakeRunner) resolveLink(path string, _ bool) (string, error) {
	if resolved, ok := f.resolve[path]; ok {
		return resolved, nil
	}
	if target, ok := f.links[path]; ok {
		if filepath.IsAbs(target) {
			return target, nil
		}
		return filepath.Join(filepath.Dir(path), target), nil
	}
	return "", errors.New("cannot resolve")
}

func (f *fakeRunner) writeTarget(path string, content []byte, mode os.FileMode, elevated bool) error {
	f.writes = append(f.writes, writeRecord{Path: path, Content: content, Mode: mode, Elevated: elevated})
	return f.writeErr
}

// callsTo returns the recorded calls with the given binary name.
func (f *fakeRunner) callsTo(name string) []fakeCall {
	var out []fakeCall
	for _, c := range f.calls {
		if c.Name == name {
			out = append(out, c)
		}
	}
	return out
}

// assertArgv checks the nth call to name against want args.
func assertArgv(t *testing.T, f *fakeRunner, name string, nth int, want ...string) {
	t.Helper()
	calls := f.callsTo(name)
	if nth >= len(calls) {
		t.Fatalf("%s call %d missing (have %d)", name, nth, len(calls))
	}
	got := calls[nth].Args
	if len(got) != len(want) {
		t.Fatalf("%s argv = %q, want %q", name, got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s argv[%d] = %q, want %q (all %q)", name, i, got[i], want[i], got)
		}
	}
}

// TestRealRunnerLocalRun exercises the real runner with inert binaries
// only (no sudo, no mutation).
func TestRealRunnerLocalRun(t *testing.T) {
	r := realRunner{}
	out, _, code, err := r.localRun("/usr/bin/env", nil, map[string]string{"FOO": "bar"}, nil)
	if err != nil || code != 0 {
		t.Fatalf("env: code %d err %v", code, err)
	}
	if !strings.Contains(out, "FOO=bar\n") {
		t.Errorf("env output missing FOO=bar:\n%s", out)
	}
	if !strings.Contains(out, "PATH=") {
		t.Errorf("env output lost PATH (merge must extend os.Environ())")
	}
	out, _, code, err = r.localRun("/bin/cat", nil, nil, []byte("stdin bytes"))
	if err != nil || code != 0 || out != "stdin bytes" {
		t.Errorf("cat: out %q code %d err %v", out, code, err)
	}
	_, _, code, err = r.localRun("/usr/bin/false", nil, nil, nil)
	if err != nil || code != 1 {
		t.Errorf("false: code %d err %v", code, err)
	}
	_, _, code, err = r.localRun("no-such-binary-dgx-test", nil, nil, nil)
	if err == nil || code != -1 {
		t.Errorf("missing binary: code %d err %v, want -1 + error", code, err)
	}
	if _, _, _, err := r.localRun("cat", []string{"bad\narg"}, nil, nil); err == nil {
		t.Error("newline arg accepted, want error")
	}
	if _, _, _, err := r.localRun("", nil, nil, nil); err == nil {
		t.Error("empty command accepted, want error")
	}
}

func TestRealRunnerTraceOmitsProcessData(t *testing.T) {
	var trace bytes.Buffer
	defer SetCommandContext(context.Background(), &trace)()
	const (
		argument    = "private-argument"
		environment = "private-environment"
		input       = "private-stdin"
		diagnostic  = "private-child-stderr"
	)
	out, stderr, code, err := (realRunner{}).localRun("/bin/sh", []string{
		"-c", `printf '%s|%s|' "$1" "$DGX_SECRET"; /bin/cat; printf '%s' "$2" >&2; exit 7`, "fixture", argument, diagnostic,
	}, map[string]string{"DGX_SECRET": environment}, []byte(input))
	if err != nil || code != 7 || out != argument+"|"+environment+"|"+input || stderr != diagnostic {
		t.Fatal("diagnostic mode changed process input, output, or status")
	}
	if _, _, _, err := (realRunner{}).localRun(filepath.Join(t.TempDir(), "private-executable"), nil, nil, nil); err == nil {
		t.Fatal("missing executable succeeded")
	}
	want := "+ exec external command\n+ exec external command: exit 7\n+ exec external command\n+ exec external command: exit -1\n"
	if trace.String() != want {
		t.Error("process trace did not contain only the expected executable labels and exit codes")
	}
}

// TestRealRunnerWriteTarget exercises the unprivileged write path against
// a real temporary directory.
func TestRealRunnerWriteTarget(t *testing.T) {
	r := realRunner{}
	dir := t.TempDir()
	path := filepath.Join(dir, "out.conf")
	if err := r.writeTarget(path, []byte("hello\n"), 0o644, false); err != nil {
		t.Fatalf("writeTarget: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil || string(raw) != "hello\n" {
		t.Errorf("content = %q err %v", raw, err)
	}
	info, err := os.Stat(path)
	if err != nil || info.Mode().Perm() != 0o644 {
		t.Errorf("mode = %o err %v, want 644", info.Mode().Perm(), err)
	}
	if err := r.writeTarget("relative", []byte("x"), 0o644, false); err == nil ||
		!strings.Contains(err.Error(), "commands: write") {
		t.Errorf("relative path error = %v, want commands: write prefix", err)
	}
	if err := r.writeTarget(path, []byte("x"), os.FileMode(0o10000), false); err == nil {
		t.Error("oversized mode accepted, want error")
	}
}

// emuRootFS emulates the elevated coreutils steps (sudo mktemp/tee/chmod/sync/mv/cat/rm)
// over in-memory files, so elevated writeTarget tests never touch real paths.
type emuRootFS struct {
	files map[string][]byte
	modes map[string]string
	order []string // "mktemp", "tee", "chmod", "sync", "mv", "cat", "rm"
	fail  string   // step that fails with exit 1
	tmp   string
}

func (e *emuRootFS) run(_ string, args []string, _ map[string]string, stdin []byte) (string, string, int, error) {
	if len(args) == 0 {
		return "", "empty", 1, nil
	}
	step := args[0]
	e.order = append(e.order, step)
	if step == e.fail {
		return "", step + ": simulated failure", 1, nil
	}
	switch step {
	case "mktemp":
		e.tmp = filepath.Join(filepath.Dir(args[1]), ".dgx-tmp-emu")
		if e.files == nil {
			e.files = map[string][]byte{}
		}
		return e.tmp + "\n", "", 0, nil
	case "tee":
		e.files[args[1]] = append([]byte(nil), stdin...)
		return string(stdin), "", 0, nil
	case "chmod":
		if e.modes == nil {
			e.modes = map[string]string{}
		}
		e.modes[args[2]] = args[1]
		return "", "", 0, nil
	case "sync":
		return "", "", 0, nil
	case "mv":
		e.files[args[2]] = e.files[args[1]]
		delete(e.files, args[1])
		return "", "", 0, nil
	case "cat":
		if raw, ok := e.files[args[1]]; ok {
			return string(raw), "", 0, nil
		}
		return "", "cat: no such file", 1, nil
	case "rm":
		delete(e.files, args[2])
		return "", "", 0, nil
	}
	return "", "unknown step " + step, 1, nil
}

func TestWriteTargetElevated(t *testing.T) {
	emu := &emuRootFS{}
	f := &fakeRunner{runFn: emu.run}
	content := []byte("# conf\nx = 1\n")
	// Drive the elevated writer against the emulated coreutils.
	if err := writeElevated(f, "/etc/sysctl.d/90-spark-pair.conf", "/etc/sysctl.d/90-spark-pair.conf", content, 0o644); err != nil {
		t.Fatalf("writeElevated: %v", err)
	}
	if !bytes.Equal(emu.files["/etc/sysctl.d/90-spark-pair.conf"], content) {
		t.Errorf("dest content = %q, want %q", emu.files["/etc/sysctl.d/90-spark-pair.conf"], content)
	}
	if emu.modes["/etc/sysctl.d/.dgx-tmp-emu"] != "0644" {
		t.Errorf("chmod mode = %q, want 0644", emu.modes["/etc/sysctl.d/.dgx-tmp-emu"])
	}
	if got := strings.Join(emu.order, ","); got != "mktemp,tee,chmod,sync,mv,sync,cat" {
		t.Errorf("step order = %s, want mktemp,tee,chmod,sync,mv,sync,cat", got)
	}
}

func TestWriteTargetElevatedFailureCleansTemp(t *testing.T) {
	emu := &emuRootFS{fail: "mv"}
	f := &fakeRunner{runFn: emu.run}
	err := writeElevated(f, "/etc/x.conf", "/etc/x.conf", []byte("x"), 0o644)
	if err == nil || !strings.Contains(err.Error(), "commands: write /etc/x.conf: mv") {
		t.Fatalf("error = %v, want commands: write ... mv", err)
	}
	if _, ok := emu.files["/etc/.dgx-tmp-emu"]; ok {
		t.Error("temp not cleaned on failure")
	}
	if _, ok := emu.files["/etc/x.conf"]; ok {
		t.Error("dest written despite mv failure")
	}
	if emu.order[len(emu.order)-1] != "rm" {
		t.Errorf("last step = %v, want rm cleanup", emu.order)
	}
}

// TestWriteTargetSymlinkSeam asserts the symlink contract at the seam
// level: writeTarget resolves a link to its referent and the rename lands
// on the referent (tee follows links). The elevated writer takes the
// resolved path; these are the same two seam calls writeTarget makes.
func TestWriteTargetSymlinkSeam(t *testing.T) {
	emu := &emuRootFS{}
	f := &fakeRunner{
		resolve: map[string]string{"/etc/link.conf": "/etc/real.conf"},
		runFn:   emu.run,
	}
	resolved, err := f.resolveLink("/etc/link.conf", true)
	if err != nil || resolved != "/etc/real.conf" {
		t.Fatalf("resolveLink = %q err %v", resolved, err)
	}
	if err := writeElevated(f, "/etc/link.conf", resolved, []byte("v"), 0o600); err != nil {
		t.Fatalf("writeElevated: %v", err)
	}
	if string(emu.files["/etc/real.conf"]) != "v" {
		t.Errorf("referent content = %q, want v", emu.files["/etc/real.conf"])
	}
	if emu.modes["/etc/.dgx-tmp-emu"] != "0600" {
		t.Errorf("mode = %q, want 0600", emu.modes["/etc/.dgx-tmp-emu"])
	}
}

func armTempTx(t *testing.T) *tx.Tx {
	t.Helper()
	logDir := t.TempDir()
	tr, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	t.Cleanup(func() { tr.Release() })
	return tr
}

func journalText(t *testing.T, tr *tx.Tx) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(tr.RunDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	return string(raw)
}

func TestSnapshotAbsent(t *testing.T) {
	tr := armTempTx(t)
	mode, err := snapshotAndJournal(&fakeRunner{}, tr, "/etc/sysctl.d/90-spark-pair.conf", true)
	if err != nil {
		t.Fatalf("snapshotAndJournal: %v", err)
	}
	if mode != 0o644 {
		t.Errorf("mode = %o, want 644", mode)
	}
	journal := journalText(t, tr)
	if !strings.Contains(journal, "restore_snapshot") || !strings.Contains(journal, tx.SnapshotName("/etc/sysctl.d/90-spark-pair.conf")) {
		t.Errorf("journal = %q, want _restore-snapshot inverse", journal)
	}
}

func TestSnapshotFileKeepsMode(t *testing.T) {
	tr := armTempTx(t)
	const path = "/etc/sysctl.d/90-spark-pair.conf"
	f := &fakeRunner{
		stats: map[string]statInfo{path: {kind: "file", mode: 0o600, uid: 0, gid: 0, atimeNs: 111, mtimeNs: 222}},
		reads: map[string][]byte{path: []byte("old = 1\n")},
	}
	mode, err := snapshotAndJournal(f, tr, path, true)
	if err != nil {
		t.Fatalf("snapshotAndJournal: %v", err)
	}
	if mode != 0o600 {
		t.Errorf("mode = %o, want 600 (tee preserves)", mode)
	}
}

func TestSnapshotSymlinkReferentOutsideAllowlist(t *testing.T) {
	// A symlinked tune destination cannot be rolled back fully: the
	// link restores but its referent is not covered, so snapshot fails
	// closed before any write.
	tr := armTempTx(t)
	const link, real = "/etc/sysctl.d/90-spark-pair.conf", "/etc/sysctl.d/real.conf"
	f := &fakeRunner{
		stats: map[string]statInfo{
			link: {kind: "link", link: "real.conf"},
			real: {kind: "file", mode: 0o640, atimeNs: 1, mtimeNs: 2},
		},
		links:   map[string]string{link: "real.conf"},
		resolve: map[string]string{link: real},
		reads:   map[string][]byte{real: []byte("real bytes")},
	}
	if _, err := snapshotAndJournal(f, tr, link, true); err == nil ||
		!strings.Contains(err.Error(), "symlink destination") {
		t.Errorf("error = %v, want symlink-destination rejection", err)
	}
	if _, err := os.Stat(filepath.Join(tr.RunDir, "journal")); !os.IsNotExist(err) {
		t.Error("journal written despite fail-closed snapshot, want none")
	}
}

func TestSnapshotSkipsSecondCapture(t *testing.T) {
	tr := armTempTx(t)
	const path = "/etc/sysctl.d/90-spark-pair.conf"
	f := &fakeRunner{}
	if _, err := snapshotAndJournal(f, tr, path, true); err != nil {
		t.Fatalf("first: %v", err)
	}
	if _, err := snapshotAndJournal(f, tr, path, true); err != nil {
		t.Fatalf("second: %v", err)
	}
	if n := strings.Count(journalText(t, tr), "restore_snapshot"); n != 1 {
		t.Errorf("journal inverses = %d, want 1", n)
	}
}

func TestSnapshotRejectsOther(t *testing.T) {
	tr := armTempTx(t)
	const path = "/etc/sysctl.d/90-spark-pair.conf"
	f := &fakeRunner{stats: map[string]statInfo{path: {kind: "other"}}}
	if _, err := snapshotAndJournal(f, tr, path, true); err == nil ||
		!strings.Contains(err.Error(), "cannot snapshot non-file configuration") {
		t.Errorf("error = %v, want non-file rejection", err)
	}
	if _, err := os.Stat(filepath.Join(tr.RunDir, "journal")); !os.IsNotExist(err) {
		t.Error("journal written for rejected snapshot, want none")
	}
}

func TestSnapshotDirectory(t *testing.T) {
	tr := armTempTx(t)
	const path = "/home/user/.ssh"
	f := &fakeRunner{stats: map[string]statInfo{path: {kind: "directory", mode: 0o700, uid: 1000, gid: 1000, atimeNs: 1, mtimeNs: 2}}}
	mode, err := snapshotAndJournal(f, tr, path, false)
	if err != nil {
		t.Fatalf("snapshotAndJournal directory: %v", err)
	}
	if mode != 0o700 {
		t.Errorf("mode = %o, want 700", mode)
	}
	journal := journalText(t, tr)
	if !strings.Contains(journal, "restore_snapshot") || !strings.Contains(journal, tx.SnapshotName(path)) {
		t.Errorf("journal = %q, want _restore-snapshot inverse", journal)
	}
}

func TestInstallMutex(t *testing.T) {
	defer func() {
		if installHeld != nil {
			unlockInstallDeps(installHeld)
		}
	}()
	logDir := t.TempDir()
	held, ok := lockInstallDeps(&textWriter{}, logDir)
	if !ok {
		t.Fatal("first lock failed")
	}
	if installHeld != held {
		t.Error("installHeld not set by lock")
	}
	again, ok := lockInstallDeps(&textWriter{}, logDir)
	if !ok || again != held {
		t.Error("reentrant lock not a no-op success")
	}
	unlockInstallDeps(held)
	if installHeld != nil {
		t.Error("installHeld not cleared by unlock")
	}
	if _, ok := lockInstallDeps(&textWriter{}, logDir); !ok {
		t.Fatal("lock after unlock failed")
	}
	unlockInstallDeps(installHeld)
}

func TestInstallMutexBusy(t *testing.T) {
	defer func() {
		if installHeld != nil {
			unlockInstallDeps(installHeld)
		}
	}()
	logDir := t.TempDir()
	other, err := os.OpenFile(filepath.Join(logDir, "mutation.lock"), os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = other.Close() }()
	if err := syscall.Flock(int(other.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatal(err)
	}
	var errBuf textWriter
	if _, ok := lockInstallDeps(&errBuf, logDir); ok {
		t.Fatal("lock succeeded under external holder, want refusal")
	}
	if !strings.HasPrefix(errBuf.s, "Another mutating invocation is running; pending run: .") {
		t.Errorf("busy message = %q", errBuf.s)
	}
	if installHeld != nil {
		t.Error("installHeld set after failed lock")
	}
}

func TestInstallMutexActiveRequiresRecovery(t *testing.T) {
	defer func() {
		if installHeld != nil {
			unlockInstallDeps(installHeld)
		}
	}()
	logDir := t.TempDir()
	active := "abcdef0123456789abcdef0123456789"
	if err := os.WriteFile(filepath.Join(logDir, "active"), []byte(active+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	var errBuf textWriter
	if _, ok := lockInstallDeps(&errBuf, logDir); ok {
		t.Fatal("lock succeeded with active run, want refusal")
	}
	if !strings.Contains(errBuf.s, "Run "+active+" requires recovery: ") {
		t.Errorf("recovery message = %q", errBuf.s)
	}
	// The failed lock must have released its fd (not held).
	probe, err := os.OpenFile(filepath.Join(logDir, "mutation.lock"), os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = probe.Close() }()
	if err := syscall.Flock(int(probe.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Errorf("lock still held after refusal: %v", err)
	}
}

// textWriter is a tiny io.Writer capturing into a string for lock tests.
type textWriter struct{ s string }

func (w *textWriter) Write(p []byte) (int, error) {
	w.s += string(p)
	return len(p), nil
}

func assertServiceArgv(t *testing.T, f *fakeRunner, invocation int, args ...string) {
	t.Helper()
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	assertArgv(t, f, "sudo", invocation, append([]string{executable, "_service-control"}, args...)...)
}
