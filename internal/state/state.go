// Package state implements the ~/.spark-pair-state ledger: validation,
// atomic publication and single-key reads.
//
// The ledger is a key=value file with insertion-order preservation. Writes
// are atomic: a staged temp file, fsync, rename, parent-directory fsync, and
// a re-read-and-compare. Payload validation, checksum verification and error
// strings mirror the original implementation's state_set/state_publish/state_get exactly.
package state

import (
	"errors"
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/beardedeagle/dgx/internal/atomic"
)

// keyPattern is the original implementation's key regex. Keys must match it; values may not
// contain carriage returns, newlines or NUL bytes.
var keyPattern = regexp.MustCompile(`^[a-zA-Z_][a-zA-Z_0-9.-]*$`)

// verbatimError builds a verbatim original implementation validator message. The original implementation's
// error strings (e.g. "State checksum mismatch") are part of the behavioral
// contract and must be kept byte-identical, so they are intentional.
//
//nolint:staticcheck // intentional verbatim original implementation strings
func verbatimError(msg string) error {
	return errors.New(msg)
}

// Ledger is an in-memory, insertion-ordered parsed copy of the state file.
type Ledger struct {
	path   string
	keys   []string
	values map[string]string
}

// Load parses the state file at path. A missing file yields an empty ledger.
//
// Args: path is the ledger file.
//
// Returns: the parsed ledger, or an error naming the malformed line.
func Load(path string) (*Ledger, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return &Ledger{path: path, values: map[string]string{}}, nil
		}
		return nil, fmt.Errorf("state: read %s: %w", path, err)
	}
	ledger, err := Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("state: %s: %w", path, err)
	}
	ledger.path = path
	return ledger, nil
}

// Parse reads the ledger payload produced by state_set (key=value lines, each
// ending with a newline). It mirrors the original implementation's own validator
// (state_publish): per-line validity (separator present, valid key, no
// duplicate, no NUL in values) is checked before the truncated-payload check,
// so a payload that is both malformed and unterminated reports the invalid
// payload. An empty payload is valid and yields an empty ledger.
//
// Args: payload is the raw file content.
//
// Returns: the parsed ledger, or an error describing the first bad line.
func Parse(payload []byte) (*Ledger, error) {
	ledger := &Ledger{values: map[string]string{}}
	if len(payload) == 0 {
		return ledger, nil
	}
	text := string(payload)
	seen := map[string]bool{}
	for _, line := range strings.Split(strings.TrimSuffix(text, "\n"), "\n") {
		key, value, found := strings.Cut(line, "=")
		if !found || !keyPattern.MatchString(key) {
			return nil, verbatimError("Invalid state payload")
		}
		if seen[key] {
			return nil, verbatimError("Invalid state payload")
		}
		if strings.ContainsRune(value, 0) {
			return nil, verbatimError("Invalid state payload")
		}
		seen[key] = true
		ledger.keys = append(ledger.keys, key)
		ledger.values[key] = value
	}
	if !strings.HasSuffix(text, "\n") {
		return nil, verbatimError("Truncated state payload")
	}
	return ledger, nil
}

// Serialize renders the ledger exactly as the original implementation writes it: one
// key=value line per key in insertion order, terminated by a newline.
func (l *Ledger) Serialize() []byte {
	var b strings.Builder
	for _, key := range l.keys {
		b.WriteString(key)
		b.WriteByte('=')
		b.WriteString(l.values[key])
		b.WriteByte('\n')
	}
	return []byte(b.String())
}

// Get returns the value for key, or "" when absent. key must match the
// ledger's key pattern; anything else is an error.
func (l *Ledger) Get(key string) (string, error) {
	if !keyPattern.MatchString(key) {
		return "", errors.New("state: invalid state key " + key)
	}
	return l.values[key], nil
}

// Set records key=value in the ledger. Same contract as the original implementation's
// state_set per update: a valid key (pattern) and a value without carriage
// returns, newlines or NUL bytes.
func (l *Ledger) Set(key, value string) error {
	if !keyPattern.MatchString(key) {
		return errors.New("state: Invalid state update: invalid key " + key)
	}
	if strings.ContainsAny(value, "\r\n\x00") {
		return errors.New("state: Invalid state update: value for key " + key + " contains a forbidden byte")
	}
	if _, exists := l.values[key]; !exists {
		l.keys = append(l.keys, key)
	}
	l.values[key] = value
	return nil
}

// Keys returns the key order of the ledger.
func (l *Ledger) Keys() []string {
	return append([]string(nil), l.keys...)
}

// Path returns the ledger's file path (empty for a payload-created ledger).
func (l *Ledger) Path() string { return l.path }

// SetPath sets the destination path for Publish.
func (l *Ledger) SetPath(path string) { l.path = path }

// Publish validates the ledger, then atomically publishes it to its path.
//
// Args: checksum is an optional SHA-256 hex digest of the serialized payload;
// empty means unchecked.
//
// Returns: nil on success; otherwise the original implementation's exact error strings.
func (l *Ledger) Publish(checksum string) error {
	payload := l.Serialize()
	if err := validatePayload(payload); err != nil {
		return err
	}
	return PublishPayload(l.path, payload, checksum)
}

// PublishPayload validates payload and atomically publishes it to path,
// mirroring the original implementation's state_publish (which validates the staged payload
// itself). Called by the transaction `_state-publish` path with the staged
// payload piped over stdin.
//
// Args: path is the destination; payload is the exact bytes; checksum is an
// optional SHA-256 hex digest (empty means unchecked).
//
// Returns: nil on success; otherwise the original implementation's exact error strings
// ("State checksum mismatch", "Invalid state payload", "Truncated state
// payload", "Installed state verification failed").
func PublishPayload(path string, payload []byte, checksum string) error {
	if err := validatePayload(payload); err != nil {
		return err
	}
	err := atomic.Publish(path, payload, checksum)
	if err == nil {
		return nil
	}
	if errors.Is(err, atomic.ErrChecksumMismatch) {
		return verbatimError("State checksum mismatch")
	}
	if strings.Contains(err.Error(), "does not match") {
		return verbatimError("Installed state verification failed")
	}
	return err
}

// validatePayload checks the payload shape exactly as the original implementation does.
func validatePayload(payload []byte) error {
	_, err := Parse(payload)
	return err
}
