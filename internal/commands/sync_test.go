// Tests for the pure-Go sync stream (sync.go): a walked tree round-trips
// through walkSync into syncReceive with byte fidelity (contents, modes,
// symlink targets, hard links), and truncated streams fail closed.
package commands

import (
	"bufio"
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/beardedeagle/dgx/internal/tx"
)

func syncFixture(t *testing.T) (src, dest string) {
	t.Helper()
	src = filepath.Join(t.TempDir(), "models")
	dest = filepath.Join(t.TempDir(), "peer", "models")
	if err := os.MkdirAll(filepath.Join(src, "weights", "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(src, "weights", "a.bin"), []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(src, "weights", "sub", "b.bin"), []byte("world!!"), 0o640); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("weights/a.bin", filepath.Join(src, "alias")); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(filepath.Join(src, "weights", "a.bin"), filepath.Join(src, "weights", "alink.bin")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(src, "top.txt"), []byte("t"), 0o600); err != nil {
		t.Fatal(err)
	}
	return src, dest
}

func streamTree(t *testing.T, src string) []byte {
	t.Helper()
	var buf bytes.Buffer
	w := bufio.NewWriter(&buf)
	if _, err := walkSync(src, w); err != nil {
		t.Fatalf("walkSync: %v", err)
	}
	return buf.Bytes()
}

func TestSyncRoundTrip(t *testing.T) {
	releaseHeldTx(t)
	src, dest := syncFixture(t)
	payload := streamTree(t, src)
	t.Setenv("HOME", t.TempDir())
	var out, serr bytes.Buffer
	if code := syncReceive(dest, bytes.NewReader(payload), &out, &serr); code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr.String())
	}
	for rel, want := range map[string]string{
		"weights/a.bin":     "hello\n",
		"weights/sub/b.bin": "world!!",
		"top.txt":           "t",
		"weights/alink.bin": "hello\n",
	} {
		raw, err := os.ReadFile(filepath.Join(dest, rel))
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		if string(raw) != want {
			t.Errorf("%s = %q, want %q", rel, raw, want)
		}
	}
	target, err := os.Readlink(filepath.Join(dest, "alias"))
	if err != nil || target != "weights/a.bin" {
		t.Errorf("symlink = %q, %v, want weights/a.bin", target, err)
	}
	aInfo, _ := os.Stat(filepath.Join(dest, "weights", "a.bin"))
	alinkInfo, _ := os.Stat(filepath.Join(dest, "weights", "alink.bin"))
	if aInfo.Sys() == nil || alinkInfo.Sys() == nil {
		t.Skip("no inode info on this platform")
	}
	// Hard links share the inode.
	if aIno, ok := inodeKey(aInfo); ok {
		blIno, _ := inodeKey(alinkInfo)
		if aIno != blIno {
			t.Errorf("hardlink inodes differ: %d vs %d", aIno, blIno)
		}
	}
	topInfo, _ := os.Stat(filepath.Join(dest, "top.txt"))
	if topInfo.Mode().Perm() != 0o600 {
		t.Errorf("top.txt mode = %o, want 600", topInfo.Mode().Perm())
	}
	bInfo, _ := os.Stat(filepath.Join(dest, "weights", "sub", "b.bin"))
	if bInfo.Mode().Perm() != 0o640 {
		t.Errorf("b.bin mode = %o, want 640", bInfo.Mode().Perm())
	}
	// No .partial leftovers.
	entries, _ := filepath.Glob(filepath.Join(dest, "**/*.partial"))
	if len(entries) != 0 {
		t.Errorf("partial files left behind: %v", entries)
	}
	if serr.Len() != 0 {
		t.Errorf("stderr = %q, want empty", serr.String())
	}
}

func TestSyncPreservesExactNamesInReadOnlyDirectory(t *testing.T) {
	releaseHeldTx(t)
	src, dest := syncFixture(t)
	t.Setenv("HOME", t.TempDir())
	dir := filepath.Join(src, "read  only")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	name := "two  spaces\nand a line break"
	if err := os.WriteFile(filepath.Join(dir, name), []byte("model"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(filepath.Join(dir, name), filepath.Join(dir, "linked  copy")); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dir, 0o500); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = os.Chmod(dir, 0o700)
		_ = os.Chmod(filepath.Join(dest, "read  only"), 0o700)
	})
	var stderr bytes.Buffer
	if code := syncReceive(dest, bytes.NewReader(streamTree(t, src)), io.Discard, &stderr); code != 0 {
		t.Fatalf("sync exited %d: %s", code, &stderr)
	}
	first, err := os.Stat(filepath.Join(dest, "read  only", name))
	if err != nil {
		t.Fatal(err)
	}
	second, err := os.Stat(filepath.Join(dest, "read  only", "linked  copy"))
	if err != nil || !os.SameFile(first, second) {
		t.Fatalf("hard link not preserved: %v", err)
	}
	info, err := os.Stat(filepath.Join(dest, "read  only"))
	if err != nil || info.Mode().Perm() != 0o500 {
		t.Fatalf("read-only mode not preserved: %v, %v", info, err)
	}
}

func releaseHeldTx(t *testing.T) {
	t.Helper()
	t.Cleanup(func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	})
}

func TestSyncMtimePreserved(t *testing.T) {
	releaseHeldTx(t)
	src, dest := syncFixture(t)
	want := time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC)
	path := filepath.Join(src, "top.txt")
	if err := os.Chtimes(path, want, want); err != nil {
		t.Fatal(err)
	}
	payload := streamTree(t, src)
	t.Setenv("HOME", t.TempDir())
	if code := syncReceive(dest, bytes.NewReader(payload), io.Discard, io.Discard); code != 0 {
		t.Fatalf("code != 0 (mtime test)")
	}
	info, err := os.Stat(filepath.Join(dest, "top.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if !info.ModTime().Equal(want) {
		t.Errorf("mtime = %v, want %v", info.ModTime(), want)
	}
}

func TestSyncTruncatedStream(t *testing.T) {
	releaseHeldTx(t)
	src, dest := syncFixture(t)
	full := streamTree(t, src)
	t.Setenv("HOME", t.TempDir())
	var serr bytes.Buffer
	if code := syncReceive(dest, bytes.NewReader(full[:len(full)/2]), io.Discard, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 (truncated stream)", code)
	}
	if !strings.Contains(serr.String(), "sync-receive") {
		t.Errorf("stderr = %q, want sync-receive context", serr.String())
	}
	_ = src
}

func TestSyncReceiveBadFrame(t *testing.T) {
	releaseHeldTx(t)
	dest := filepath.Join(t.TempDir(), "models")
	t.Setenv("HOME", t.TempDir())
	var serr bytes.Buffer
	if code := syncReceive(dest, bytes.NewReader([]byte("Z garbage\n")), io.Discard, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 (bad frame)", code)
	}
	if !strings.Contains(serr.String(), "bad frame") {
		t.Errorf("stderr = %q, want bad frame", serr.String())
	}
}

func TestSyncReceiveFileDest(t *testing.T) {
	releaseHeldTx(t)
	dest := filepath.Join(t.TempDir(), "afile")
	if err := os.WriteFile(dest, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", t.TempDir())
	var serr bytes.Buffer
	if code := syncReceive(dest, bytes.NewReader([]byte("E\n")), io.Discard, &serr); code != 1 {
		t.Fatalf("code = %d, want 1 (file dest)", code)
	}
	if !strings.Contains(serr.String(), "not a directory") {
		t.Errorf("stderr = %q, want not-a-directory", serr.String())
	}
}
