// Package atomic implements crash-safe, atomic file publication.
//
// Every published file is written to a staged temp file in the destination's
// directory, fsynced, renamed over the target (os.replace semantics), the
// parent directory is fsynced, and the destination is re-read and compared
// byte-for-byte before the publish is reported as accepted. A checksum, when
// supplied, is verified before any bytes are written.
package atomic

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// PublishDir publishes the directory src at dst, atomically: fsync the
// source directory, rename it over dst (replace semantics — dst must not
// exist or be absent per the original implementation's accept flow), then fsync the parent
// directory. Used by the transaction layer for run-directory publication
// (run-<id> -> accepted-<id>).
//
// Args: src is the staged source directory; dst is the destination path.
//
// Returns: nil on success; otherwise an error naming the operation.
func PublishDir(src, dst string) error {
	f, err := os.Open(src)
	if err != nil {
		return fmt.Errorf("atomic: open source directory %s: %w", src, err)
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return fmt.Errorf("atomic: fsync source directory %s: %w", src, err)
	}
	_ = f.Close()
	if err := os.Rename(src, dst); err != nil {
		return fmt.Errorf("atomic: rename %s to %s: %w", src, dst, err)
	}
	return syncDir(filepath.Dir(dst))
}

// ErrChecksumMismatch is returned by Publish when the supplied SHA-256 hex
// digest does not match the payload. No bytes are written in this case.
var ErrChecksumMismatch = errors.New("checksum mismatch")

// syncDir fsyncs a directory so the rename into it is durable.
func syncDir(dir string) error {
	f, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("atomic: open directory %s: %w", dir, err)
	}
	defer func() { _ = f.Close() }()
	if err := f.Sync(); err != nil {
		return fmt.Errorf("atomic: fsync directory %s: %w", dir, err)
	}
	return nil
}

// Publish writes payload to path atomically and re-reads it back to verify.
//
// Args: path is the destination file (it must be in a directory that exists);
// payload is the exact byte content; checksum is an optional SHA-256 hex
// digest — empty means unchecked.
//
// Returns: nil on success; otherwise an error naming the operation and the
// affected path. A checksum mismatch returns an error wrapping
// ErrChecksumMismatch; any other failure leaves the destination untouched
// and removes the staged temp file.
func Publish(path string, payload []byte, checksum string) error {
	if checksum != "" {
		sum := sha256.Sum256(payload)
		got := hex.EncodeToString(sum[:])
		if got != checksum {
			return fmt.Errorf("%w (want %s, got %s)", ErrChecksumMismatch, checksum, got)
		}
	}

	dir := filepath.Dir(path)
	tmpFile, err := os.CreateTemp(dir, ".spark-state-*")
	if err != nil {
		return fmt.Errorf("atomic: stage temp file in %s: %w", dir, err)
	}
	tmpName := tmpFile.Name()
	defer func() { _ = os.Remove(tmpName) }() // no-op once renamed

	if _, err := tmpFile.Write(payload); err != nil {
		_ = tmpFile.Close()
		return fmt.Errorf("atomic: write temp file: %w", err)
	}
	if err := tmpFile.Sync(); err != nil {
		_ = tmpFile.Close()
		return fmt.Errorf("atomic: fsync temp file: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		return fmt.Errorf("atomic: close temp file: %w", err)
	}

	if err := os.Rename(tmpName, path); err != nil {
		return fmt.Errorf("atomic: rename %s into %s: %w", tmpName, path, err)
	}
	if err := syncDir(dir); err != nil {
		return err
	}

	got, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("atomic: re-read published %s: %w", path, err)
	}
	if !bytes.Equal(got, payload) {
		return fmt.Errorf("atomic: published %s does not match the staged payload", path)
	}
	return nil
}
