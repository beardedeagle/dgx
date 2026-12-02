package atomic

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPublishWritesAndReReads(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "state")
	payload := []byte("a=1\nb=2\n")
	if err := Publish(path, payload, ""); err != nil {
		t.Fatalf("Publish: %v", err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if string(got) != string(payload) {
		t.Errorf("published content = %q, want %q", got, payload)
	}
}

func TestPublishReplaySafe(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "state")
	payload := []byte("k=v\n")
	for i := 0; i < 3; i++ {
		if err := Publish(path, payload, ""); err != nil {
			t.Fatalf("publish %d: %v", i, err)
		}
	}
	got, _ := os.ReadFile(path)
	if string(got) != string(payload) {
		t.Errorf("content after replays = %q, want %q", got, payload)
	}
}

func TestPublishChecksumMismatchLeavesDestinationUntouched(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "state")
	if err := os.WriteFile(path, []byte("old=1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	err := Publish(path, []byte("new=1\n"), "0000000000000000000000000000000000000000000000000000000000000000")
	if err == nil {
		t.Fatal("expected checksum mismatch error")
	}
	if !errors.Is(err, ErrChecksumMismatch) {
		t.Errorf("error = %v, want it to wrap ErrChecksumMismatch", err)
	}
	got, _ := os.ReadFile(path)
	if string(got) != "old=1\n" {
		t.Errorf("destination = %q, want untouched %q", got, "old=1\n")
	}
	// No temp file leaks.
	entries, _ := os.ReadDir(dir)
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".spark-state-") {
			t.Errorf("temp file leaked: %s", e.Name())
		}
	}
}

func TestPublishChecksumMatch(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "state")
	payload := []byte("a=1\n")
	sum := sha256.Sum256(payload)
	digest := hex.EncodeToString(sum[:])
	if err := Publish(path, payload, digest); err != nil {
		t.Fatalf("Publish with correct checksum: %v", err)
	}
}

func TestPublishBadDestinationPath(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "missing", "nested", "state")
	err := Publish(path, []byte("a=1\n"), "")
	if err == nil {
		t.Fatal("expected error for missing parent directory")
	}
}
