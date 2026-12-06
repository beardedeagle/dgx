package commands

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPublishBaselineRefusesUnexpectedNestedEntry(t *testing.T) {
	dir := t.TempDir()
	staged := filepath.Join(dir, ".baseline-staging")
	baseline := filepath.Join(dir, "baseline-fstab")
	referent := filepath.Join(staged, "referent")
	if err := os.MkdirAll(referent, 0o700); err != nil {
		t.Fatal(err)
	}
	const original = "LABEL=data /data ext4 defaults 0 2\n"
	before := filepath.Join(referent, "before")
	outside := filepath.Join(dir, "outside")
	if err := os.WriteFile(outside, []byte(original), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, before); err != nil {
		t.Fatal(err)
	}
	if err := publishBaseline(staged, baseline); err == nil || !strings.Contains(err.Error(), before) {
		t.Fatalf("publish with an unexpected snapshot entry: %v", err)
	}
	if _, err := os.Lstat(baseline); !os.IsNotExist(err) {
		t.Fatalf("failed publish exposed a baseline: %v", err)
	}
	if err := os.Remove(before); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(before, []byte(original), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(before, 0o640); err != nil {
		t.Fatal(err)
	}
	if err := publishBaseline(staged, baseline); err != nil {
		t.Fatal(err)
	}
	published := filepath.Join(baseline, "referent", "before")
	if got, err := os.ReadFile(published); err != nil || string(got) != original {
		t.Fatalf("published snapshot = %q, %v", got, err)
	}
	beforeInfo, err := os.Stat(published)
	if err != nil {
		t.Fatal(err)
	}
	if beforeInfo.Mode().Perm() != 0o640 {
		t.Fatalf("published snapshot mode = %#o, want 0640", beforeInfo.Mode().Perm())
	}
}
