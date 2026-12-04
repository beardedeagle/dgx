package tx

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestMain lets Rollback replay JournalRestore inverses in tests: the inverse
// is "{self} _restore-snapshot <runDir> <name>", where self is this test
// binary. The parent wires the real _restore-snapshot dispatch; here the test
// binary acts as that dispatch so the Rollback interplay test is executable.
func TestMain(m *testing.M) {
	if len(os.Args) >= 4 && os.Args[1] == "_restore-snapshot" {
		tr := &Tx{RunDir: os.Args[2]}
		if err := tr.Restore(os.Args[3]); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// armTx arms a fresh transaction for a test.
func armTx(t *testing.T) (*Tx, string) {
	t.Helper()
	logDir := testLogDir(t)
	tx, err := Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	t.Cleanup(tx.Release)
	return tx, logDir
}

// snapDir returns the snapshot directory for path.
func snapDir(tx *Tx, path string) string {
	return filepath.Join(tx.RunDir, "file-"+SnapshotName(path))
}

func readMeta(t *testing.T, tx *Tx, path string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(snapDir(tx, path), "metadata.json"))
	if err != nil {
		t.Fatalf("read metadata: %v", err)
	}
	return string(raw)
}

func atimeMtime(t *testing.T, path string) (int64, int64) {
	t.Helper()
	info, err := os.Lstat(path)
	if err != nil {
		t.Fatalf("lstat %s: %v", path, err)
	}
	_, _, _, atime, mtime, err := statFields(info)
	if err != nil {
		t.Fatalf("statFields %s: %v", path, err)
	}
	return atime, mtime
}

func TestSnapshotName(t *testing.T) {
	path := filepath.Join(t.TempDir(), "cfg.yaml")
	sum := sha256.Sum256([]byte(path))
	want := hex.EncodeToString(sum[:])
	if got := SnapshotName(path); got != want {
		t.Errorf("SnapshotName = %q, want %q", got, want)
	}
	if len(want) != 64 {
		t.Errorf("key length = %d, want 64", len(want))
	}
}

func TestCaptureAbsent(t *testing.T) {
	tx, _ := armTx(t)
	path := filepath.Join(t.TempDir(), "missing")
	if err := tx.Capture(path, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if got := readMeta(t, tx, path); got != `{"kind": "absent"}` {
		t.Errorf("metadata = %q, want %q", got, `{"kind": "absent"}`)
	}
	if _, err := os.Stat(filepath.Join(snapDir(tx, path), "before")); !os.IsNotExist(err) {
		t.Errorf("absent snapshot must not have before, stat err = %v", err)
	}
}

func TestCaptureFile(t *testing.T) {
	tx, _ := armTx(t)
	path := filepath.Join(t.TempDir(), "cfg")
	content := []byte("original-bytes\n")
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatal(err)
	}
	atime := time.Unix(1300000000, 111111111)
	mtime := time.Unix(1200000000, 222222222)
	if err := os.Chtimes(path, atime, mtime); err != nil {
		t.Fatal(err)
	}
	if err := tx.Capture(path, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	gotAtime, gotMtime := atimeMtime(t, path)
	want := fmt.Sprintf(`{"mode": 420, "uid": %d, "gid": %d, "atime": %d, "mtime": %d, "kind": "file"}`,
		os.Getuid(), os.Getgid(), gotAtime, gotMtime)
	if got := readMeta(t, tx, path); got != want {
		t.Errorf("metadata = %q, want %q", got, want)
	}
	before, err := os.ReadFile(filepath.Join(snapDir(tx, path), "before"))
	if err != nil {
		t.Fatalf("read before: %v", err)
	}
	if string(before) != string(content) {
		t.Errorf("before = %q, want %q", before, content)
	}
	// The snapshot directory itself must be 0700 (mkdir -m 700).
	info, err := os.Stat(snapDir(tx, path))
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o700 {
		t.Errorf("snapshot dir perm = %o, want 700", info.Mode().Perm())
	}
}

func TestCaptureLink(t *testing.T) {
	tx, _ := armTx(t)
	target := filepath.Join(t.TempDir(), "target")
	if err := os.WriteFile(target, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	if err := tx.Capture(link, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	meta := readMeta(t, tx, link)
	if !strings.Contains(meta, `"kind": "link"`) {
		t.Errorf("metadata = %q, want link kind", meta)
	}
	if !strings.Contains(meta, `"link": `+pyJSONString(target)) {
		t.Errorf("metadata = %q, want link target %q", meta, target)
	}
}

func TestCaptureDirectory(t *testing.T) {
	tx, _ := armTx(t)
	dir := filepath.Join(t.TempDir(), "cfgdir")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := tx.Capture(dir, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	meta := readMeta(t, tx, dir)
	if !strings.Contains(meta, `"kind": "directory"`) {
		t.Errorf("metadata = %q, want directory kind", meta)
	}
	if _, err := os.Stat(filepath.Join(snapDir(tx, dir), "before")); !os.IsNotExist(err) {
		t.Errorf("directory snapshot must not have before, stat err = %v", err)
	}
}

func TestCaptureDedup(t *testing.T) {
	tx, _ := armTx(t)
	path := filepath.Join(t.TempDir(), "dedup")
	if err := os.WriteFile(path, []byte("first"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := tx.Capture(path, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if err := os.WriteFile(path, []byte("second"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := tx.Capture(path, false); err != nil {
		t.Fatalf("second Capture: %v", err)
	}
	before, err := os.ReadFile(filepath.Join(snapDir(tx, path), "before"))
	if err != nil {
		t.Fatal(err)
	}
	if string(before) != "first" {
		t.Errorf("before = %q, want %q (dedup must not recapture)", before, "first")
	}
}

func TestCaptureSpecialKind(t *testing.T) {
	tx, _ := armTx(t)
	path := filepath.Join(t.TempDir(), "fifo")
	if err := syscall.Mkfifo(path, 0o600); err != nil {
		t.Fatalf("Mkfifo: %v", err)
	}
	err := tx.Capture(path, false)
	if err == nil {
		t.Fatal("Capture of fifo succeeded, want error")
	}
	want := "Cannot snapshot non-file configuration: " + path
	if !strings.Contains(err.Error(), want) {
		t.Errorf("error = %q, want it to contain %q", err, want)
	}
}

func TestRestoreFile(t *testing.T) {
	tx, _ := armTx(t)
	path := filepath.Join(t.TempDir(), "cfg")
	original := []byte("original-bytes\n")
	if err := os.WriteFile(path, original, 0o644); err != nil {
		t.Fatal(err)
	}
	atime := time.Unix(1300000000, 111111111)
	mtime := time.Unix(1200000000, 222222222)
	if err := os.Chtimes(path, atime, mtime); err != nil {
		t.Fatal(err)
	}
	wantAtime, wantMtime := atimeMtime(t, path)
	if err := tx.Capture(path, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	// Mutate content, mode and times.
	if err := os.WriteFile(path, []byte("mutated"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, time.Now(), time.Now()); err != nil {
		t.Fatal(err)
	}
	if err := tx.Restore(SnapshotName(path)); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	// Times first (a read could bump atime under relatime; atime>mtime avoids it).
	gotAtime, gotMtime := atimeMtime(t, path)
	if gotAtime != wantAtime {
		t.Errorf("atime = %d, want %d", gotAtime, wantAtime)
	}
	if gotMtime != wantMtime {
		t.Errorf("mtime = %d, want %d", gotMtime, wantMtime)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != string(original) {
		t.Errorf("content = %q, want %q", data, original)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o644 {
		t.Errorf("mode = %o, want 644", info.Mode().Perm())
	}
	// No staged temp must remain beside the restored file.
	entries, err := os.ReadDir(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".spark-restore-") {
			t.Errorf("staged temp left behind: %s", e.Name())
		}
	}
}

func TestRestoreAbsent(t *testing.T) {
	tx, _ := armTx(t)
	path := filepath.Join(t.TempDir(), "was-absent")
	if err := tx.Capture(path, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if err := os.WriteFile(path, []byte("created"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := tx.Restore(SnapshotName(path)); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	if _, err := os.Lstat(path); !os.IsNotExist(err) {
		t.Errorf("path still exists after absent restore, err = %v", err)
	}
	// Restoring absent again is a no-op (missing_ok).
	if err := tx.Restore(SnapshotName(path)); err != nil {
		t.Fatalf("second Restore: %v", err)
	}
	// The path alias resolves to the same snapshot.
	if err := os.WriteFile(path, []byte("again"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := tx.Restore(path); err != nil {
		t.Fatalf("Restore via path alias: %v", err)
	}
	if _, err := os.Lstat(path); !os.IsNotExist(err) {
		t.Errorf("path still exists after alias restore, err = %v", err)
	}
}

func TestRestoreLink(t *testing.T) {
	tx, _ := armTx(t)
	target := filepath.Join(t.TempDir(), "target")
	if err := os.WriteFile(target, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	if err := tx.Capture(link, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	// Replace the link with a dangling link, then restore.
	if err := os.Remove(link); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(t.TempDir(), "other"), link); err != nil {
		t.Fatal(err)
	}
	if err := tx.Restore(SnapshotName(link)); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	got, err := os.Readlink(link)
	if err != nil {
		t.Fatal(err)
	}
	if got != target {
		t.Errorf("link = %q, want %q", got, target)
	}
}

func TestRestoreDirectory(t *testing.T) {
	tx, _ := armTx(t)
	dir := filepath.Join(t.TempDir(), "cfgdir")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	atime := time.Unix(1300000000, 111111111)
	mtime := time.Unix(1200000000, 222222222)
	if err := os.Chtimes(dir, atime, mtime); err != nil {
		t.Fatal(err)
	}
	wantAtime, wantMtime := atimeMtime(t, dir)
	if err := tx.Capture(dir, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if err := os.Remove(dir); err != nil {
		t.Fatal(err)
	}
	if err := tx.Restore(SnapshotName(dir)); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	info, err := os.Stat(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !info.IsDir() {
		t.Errorf("restored path is not a directory")
	}
	if info.Mode().Perm() != 0o755 {
		t.Errorf("mode = %o, want 755", info.Mode().Perm())
	}
	gotAtime, gotMtime := atimeMtime(t, dir)
	if gotAtime != wantAtime {
		t.Errorf("atime = %d, want %d", gotAtime, wantAtime)
	}
	if gotMtime != wantMtime {
		t.Errorf("mtime = %d, want %d", gotMtime, wantMtime)
	}
}

func TestElevatedArgv(t *testing.T) {
	path := filepath.Join(t.TempDir(), "a b") // space exercises quoting-free argv
	statArgv, readlinkArgv, catArgv := elevatedCaptureArgv(path)
	wantStat := []string{"sudo", "stat", "-c", elevatedStatFormat, "--", path}
	wantReadlink := []string{"sudo", "readlink", "-z", "--", path}
	wantCat := []string{"sudo", "cat", "--", path}
	assertArgv := func(name string, got, want []string) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s argv = %q, want %q", name, got, want)
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s argv[%d] = %q, want %q (full %q)", name, i, got[i], want[i], got)
			}
		}
		joined := strings.Join(got, " ")
		if strings.Contains(joined, ";") || strings.Contains(joined, "|") ||
			strings.Contains(joined, "$(") || strings.Contains(joined, "`") {
			t.Errorf("%s argv looks shell-built: %q", name, joined)
		}
	}
	assertArgv("stat", statArgv, wantStat)
	assertArgv("readlink", readlinkArgv, wantReadlink)
	assertArgv("cat", catArgv, wantCat)
	if elevatedStatFormat != "%f\n%u\n%g\n%x\n%y\n" {
		t.Errorf("stat format = %q, want GNU newline format", elevatedStatFormat)
	}
}

func TestParseElevatedStat(t *testing.T) {
	// Synthetic GNU stat -c output for a regular 0644 root file (times are
	// epoch seconds per stat -c %x/%y).
	out := "81a4\n0\n0\n1735783845\n1717733350\n"
	raw, uid, gid, atime, mtime, err := parseElevatedStat(out)
	if err != nil {
		t.Fatalf("parseElevatedStat: %v", err)
	}
	if raw != 0x81a4 {
		t.Errorf("raw = %#x, want 0x81a4", raw)
	}
	if raw&0o7777 != 0o644 {
		t.Errorf("mode = %#o, want 0644", raw&0o7777)
	}
	if uid != 0 || gid != 0 {
		t.Errorf("uid/gid = %d/%d, want 0/0", uid, gid)
	}
	if kind, ok := kindFromRaw(raw); !ok || kind != "file" {
		t.Errorf("kindFromRaw = %q,%v, want file,true", kind, ok)
	}
	if atime != 1735783845*1000000000 {
		t.Errorf("atime = %d, want %d", atime, 1735783845*1000000000)
	}
	if mtime != 1717733350*1000000000 {
		t.Errorf("mtime = %d, want %d", mtime, 1717733350*1000000000)
	}
	// Link and special mapping.
	if kind, ok := kindFromRaw(0o120777); !ok || kind != "link" {
		t.Errorf("link kind = %q,%v, want link,true", kind, ok)
	}
	if _, ok := kindFromRaw(0o010644); ok {
		t.Error("fifo kind mapped as known, want special")
	}
}

func TestJournalRestoreBytes(t *testing.T) {
	tx, _ := armTx(t)
	path := filepath.Join(t.TempDir(), "cfg")
	if err := os.WriteFile(path, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := tx.Capture(path, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	key := SnapshotName(path)
	if err := tx.JournalRestore(key); err != nil {
		t.Fatalf("JournalRestore: %v", err)
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	wantInv := bashQuote(self) + " _restore-snapshot " + bashQuote(tx.RunDir) + " " + bashQuote(key)
	raw, err := os.ReadFile(filepath.Join(tx.RunDir, "journal"))
	if err != nil {
		t.Fatal(err)
	}
	want := "RB_STACK+=( " + bashQuote(wantInv) + " )\n"
	if string(raw) != want {
		t.Errorf("journal = %q, want %q", raw, want)
	}
	if strings.Contains(string(raw), "sudo ") {
		t.Errorf("non-elevated journal must not contain sudo: %q", raw)
	}
}

func TestJournalRestoreElevatedBytes(t *testing.T) {
	tx, _ := armTx(t)
	// Craft an elevated snapshot by hand (no sudo in tests): the marker is
	// what JournalRestore checks.
	path := filepath.Join(t.TempDir(), "root-cfg")
	key := SnapshotName(path)
	dir := snapDir(tx, path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	meta := `{"mode": 420, "uid": 0, "gid": 0, "atime": 1300000000111111111, "mtime": 1200000000222222222, "kind": "file"}`
	if err := os.WriteFile(filepath.Join(dir, "metadata.json"), []byte(meta), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "before"), []byte("root-bytes"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "path"), []byte(path), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "elevated"), []byte("1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := tx.JournalRestore(key); err != nil {
		t.Fatalf("JournalRestore: %v", err)
	}
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	wantInv := "sudo " + bashQuote(self) + " _restore-snapshot " + bashQuote(tx.RunDir) + " " + bashQuote(key)
	raw, err := os.ReadFile(filepath.Join(tx.RunDir, "journal"))
	if err != nil {
		t.Fatal(err)
	}
	want := "RB_STACK+=( " + bashQuote(wantInv) + " )\n"
	if string(raw) != want {
		t.Errorf("journal = %q, want %q", raw, want)
	}
}

func TestRestoreInvalidMetadata(t *testing.T) {
	tx, _ := armTx(t)
	path := filepath.Join(t.TempDir(), "cfg")
	if err := os.WriteFile(path, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := tx.Capture(path, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if err := os.WriteFile(filepath.Join(snapDir(tx, path), "metadata.json"),
		[]byte(`{"kind": "bogus"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	err := tx.Restore(SnapshotName(path))
	if err == nil || !strings.Contains(err.Error(), "Invalid snapshot kind") {
		t.Errorf("Restore(bad kind) = %v, want Invalid snapshot kind", err)
	}
	if err := os.WriteFile(filepath.Join(snapDir(tx, path), "metadata.json"),
		[]byte(fmt.Sprintf(`{"mode": 420, "uid": %d, "gid": %d, "atime": 1300000000111111111, "mtime": 1200000000222222222, "kind": "file"}`,
			os.Getuid(), os.Getgid())), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(snapDir(tx, path), "before")); err != nil {
		t.Fatal(err)
	}
	err = tx.Restore(SnapshotName(path))
	if err == nil || !strings.Contains(err.Error(), "Missing snapshot file") {
		t.Errorf("Restore(missing before) = %v, want Missing snapshot file", err)
	}
}

func TestRollbackRestoresSnapshot(t *testing.T) {
	tx, logDir := armTx(t)
	path := filepath.Join(t.TempDir(), "cfg")
	original := []byte("original\n")
	if err := os.WriteFile(path, original, 0o644); err != nil {
		t.Fatal(err)
	}
	atime := time.Unix(1300000000, 111111111)
	mtime := time.Unix(1200000000, 222222222)
	if err := os.Chtimes(path, atime, mtime); err != nil {
		t.Fatal(err)
	}
	wantAtime, wantMtime := atimeMtime(t, path)
	if err := tx.Capture(path, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if err := tx.JournalRestore(SnapshotName(path)); err != nil {
		t.Fatalf("JournalRestore: %v", err)
	}
	// Mutate, then roll back: the journaled inverse re-executes the test
	// binary as _restore-snapshot (TestMain) and restores the file.
	if err := os.WriteFile(path, []byte("mutated\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	logPath := filepath.Join(logDir, "recovery.log")
	if err := tx.Rollback(logPath, nil); err != nil {
		t.Fatalf("Rollback: %v", err)
	}
	gotAtime, gotMtime := atimeMtime(t, path)
	if gotAtime != wantAtime {
		t.Errorf("atime = %d, want %d", gotAtime, wantAtime)
	}
	if gotMtime != wantMtime {
		t.Errorf("mtime = %d, want %d", gotMtime, wantMtime)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != string(original) {
		t.Errorf("content = %q, want %q", data, original)
	}
	if _, err := os.Stat(filepath.Join(tx.RunDir, "rolled-back")); err != nil {
		t.Errorf("rolled-back marker missing: %v", err)
	}
}

func TestRollbackRestoresOracleFileSnapshot(t *testing.T) {
	tx, logDir := armTx(t)
	path := filepath.Join(t.TempDir(), "oracle-cfg")
	if err := os.WriteFile(path, []byte("old\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := tx.Capture(path, false); err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if err := os.WriteFile(path, []byte("new\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	snapDir := filepath.Join(tx.RunDir, "file-"+SnapshotName(path))
	oracle := "file_snapshot restore " + bashQuote(snapDir) + " " + bashQuote(path)
	if err := tx.Journal(oracle); err != nil {
		t.Fatalf("Journal: %v", err)
	}
	logPath := filepath.Join(logDir, "recovery.log")
	if err := tx.Rollback(logPath, nil); err != nil {
		t.Fatalf("Rollback: %v", err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "old\n" {
		t.Errorf("content = %q, want old", got)
	}
}
