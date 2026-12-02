package state

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func digestOf(payload []byte) string {
	sum := sha256.Sum256(payload)
	return hex.EncodeToString(sum[:])
}

func TestRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), ".spark-pair-state")

	ledger, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if err := ledger.Set("fabric_layout", "direct"); err != nil {
		t.Fatalf("Set: %v", err)
	}
	if err := ledger.Set("node1_ip", "10.0.0.9"); err != nil {
		t.Fatalf("Set: %v", err)
	}
	if err := ledger.Publish(""); err != nil {
		t.Fatalf("Publish: %v", err)
	}

	// File must be canonical: insertion order, one per line, trailing newline.
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if string(raw) != "fabric_layout=direct\nnode1_ip=10.0.0.9\n" {
		t.Errorf("file = %q", raw)
	}

	loaded, err := Load(path)
	if err != nil {
		t.Fatalf("Load after publish: %v", err)
	}
	for key, want := range map[string]string{"fabric_layout": "direct", "node1_ip": "10.0.0.9"} {
		got, err := loaded.Get(key)
		if err != nil {
			t.Errorf("Get(%s): %v", key, err)
			continue
		}
		if got != want {
			t.Errorf("Get(%s) = %q, want %q", key, got, want)
		}
	}
}

func TestPublishReplaySafe(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state")
	ledger, _ := Load(path)
	if err := ledger.Set("a", "1"); err != nil {
		t.Fatalf("Set: %v", err)
	}
	if err := ledger.Publish(""); err != nil {
		t.Fatalf("first publish: %v", err)
	}
	if err := ledger.Publish(""); err != nil {
		t.Fatalf("replayed publish: %v", err)
	}
	got, _ := os.ReadFile(path)
	if string(got) != "a=1\n" {
		t.Errorf("content = %q", got)
	}
}

func TestPublishChecksumMismatch(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "state")
	if err := os.WriteFile(path, []byte("old=1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	err := PublishPayload(path, []byte("new=1\n"), "0000000000000000000000000000000000000000000000000000000000000000")
	if err == nil || err.Error() != "State checksum mismatch" {
		t.Fatalf("err = %v, want exactly 'State checksum mismatch'", err)
	}
	got, _ := os.ReadFile(path)
	if string(got) != "old=1\n" {
		t.Errorf("destination = %q, want untouched %q", got, "old=1\n")
	}
}

func TestPublishChecksumMatch(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state")
	payload := []byte("a=1\n")
	if err := PublishPayload(path, payload, digestOf(payload)); err != nil {
		t.Fatalf("PublishPayload with correct checksum: %v", err)
	}
	got, _ := os.ReadFile(path)
	if string(got) != string(payload) {
		t.Errorf("content = %q", got)
	}
}

func TestParseRejectsMalformedPayloads(t *testing.T) {
	cases := []struct{ name, payload string }{
		{"missing separator", "not a key line"},
		{"duplicate key", "a=1\na=2\n"},
		{"invalid key", "1bad=1\n"},
		{"null byte value", "a=1\x001\n"},
		{"unterminated newline", "a=1"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse([]byte(tc.payload))
			if err == nil {
				t.Fatalf("Parse(%q) = nil error, want rejection", tc.payload)
			}
		})
	}
}

func TestParseAllowsEmptyPayload(t *testing.T) {
	_, err := Parse(nil)
	if err != nil {
		t.Fatalf("Parse(nil) = %v, want nil", err)
	}
}

func TestParsePreservesInsertionOrderAndKeyTypes(t *testing.T) {
	ledger, err := Parse([]byte("zeta=1\nalpha.b-c=2\ndup=ok\n"))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	keys := ledger.Keys()
	if strings.Join(keys, ",") != "zeta,alpha.b-c,dup" {
		t.Errorf("Keys() = %v", keys)
	}
	// Values are preserved verbatim, including embedded '=' signs.
	v, _ := ledger.Get("alpha.b-c")
	if v != "2" {
		t.Errorf("Get(alpha.b-c) = %q", v)
	}
	z, _ := ledger.Get("zeta")
	if z != "1" {
		t.Errorf("Get(zeta) = %q, want 1", z)
	}
}

func TestPublishValidationErrors(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "state")

	err := PublishPayload(path, []byte("a=1\nb=no separator"), "")
	if err == nil || err.Error() != "Truncated state payload" {
		t.Errorf("unterminated payload: err = %v, want 'Truncated state payload'", err)
	}

	err = PublishPayload(path, []byte("good=1\ngood=2\n"), "")
	if err == nil || err.Error() != "Invalid state payload" {
		t.Errorf("duplicate payload: err = %v, want 'Invalid state payload'", err)
	}
}

func TestGetInvalidKey(t *testing.T) {
	ledger := &Ledger{values: map[string]string{}}
	if _, err := ledger.Get("not-valid!"); err == nil {
		t.Error("Get with invalid key: want error, got nil")
	}
}

func TestGetMissingFileIsEmpty(t *testing.T) {
	path := filepath.Join(t.TempDir(), "absent-state")
	ledger, err := Load(path)
	if err != nil {
		t.Fatalf("Load missing file: %v", err)
	}
	v, err := ledger.Get("anything")
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if v != "" {
		t.Errorf("Get = %q, want empty", v)
	}
}

func TestSetRejectsInvalidKeysAndValues(t *testing.T) {
	ledger := &Ledger{path: "unused", values: map[string]string{}}
	if err := ledger.Set("1bad", "1"); err == nil {
		t.Error("Set with invalid key: want error")
	}
	if err := ledger.Set("ok", "bad\nvalue"); err == nil {
		t.Error("Set with newline value: want error")
	}
	if err := ledger.Set("ok", "bad\x00value"); err == nil {
		t.Error("Set with NUL value: want error")
	}
	if err := ledger.Set("ok", "fine\x01value"); err != nil {
		t.Errorf("Set with control byte (other than CR/LF/NUL): %v, want nil", err)
	}
}

func TestSetPreservesInsertionOrderOnReplace(t *testing.T) {
	ledger := &Ledger{path: "unused", values: map[string]string{}}
	if err := ledger.Set("first", "1"); err != nil {
		t.Fatalf("Set first: %v", err)
	}
	if err := ledger.Set("second", "2"); err != nil {
		t.Fatalf("Set second: %v", err)
	}
	if err := ledger.Set("first", "updated"); err != nil {
		t.Fatalf("Set first updated: %v", err)
	}
	if strings.Join(ledger.Keys(), ",") != "first,second" {
		t.Errorf("Keys() = %v, want insertion order with no duplicates", ledger.Keys())
	}
	v, _ := ledger.Get("first")
	if v != "updated" {
		t.Errorf("Get(first) = %q, want updated", v)
	}
}

func TestPublishEndToEnd(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state")
	ledger, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if err := ledger.Set("fabric_layout", "existing"); err != nil {
		t.Fatalf("Set fabric_layout: %v", err)
	}
	if err := ledger.Set("management_subnet", "192.168.100"); err != nil {
		t.Fatalf("Set management_subnet: %v", err)
	}
	if err := ledger.Publish(""); err != nil {
		t.Fatalf("Publish: %v", err)
	}
	reloaded, err := Load(path)
	if err != nil {
		t.Fatalf("Load after publish: %v", err)
	}
	v, _ := reloaded.Get("management_subnet")
	if v != "192.168.100" {
		t.Errorf("Get(management_subnet) = %q", v)
	}
}

// TestParseErrorPrecedence mirrors original implementation state_publish: per-line validity is
// checked before the truncated-payload check, so a payload that is both
// malformed and unterminated reports the invalid payload, not the truncation.
func TestParseErrorPrecedence(t *testing.T) {
	if _, err := Parse([]byte("bad line without sep")); err == nil || err.Error() != "Invalid state payload" {
		t.Errorf("Parse(malformed+unterminated) error = %v, want 'Invalid state payload'", err)
	}
	if _, err := Parse([]byte("a=1")); err == nil || err.Error() != "Truncated state payload" {
		t.Errorf("Parse(valid+unterminated) error = %v, want 'Truncated state payload'", err)
	}
}
