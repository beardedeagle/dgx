// Snapshot capture/restore for file_snapshot semantics.
//
// Capture records pre-mutation state under $RUN_DIR/file-<sha256hex(path)>
// (metadata.json plus before for files). Restore re-applies that state with
// the original's staged-temp, chown, atomic-rename, chmod and no-follow
// utime steps. JournalRestore records the _restore-snapshot inverse.
//
// Two port additions are additive only (the oracle ignores unknown files in a
// snapshot directory): a "path" sidecar naming the snapshotted path so a
// key-only restore can find its target, and an "elevated" marker so a later
// JournalRestore can prefix sudo for root-owned snapshots. metadata.json and
// the journal line format are byte-compatible with the original.
package tx

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unsafe"

	"github.com/beardedeagle/dgx/internal/atomic"
)

const (
	snapshotDirPrefix = "file-"
	metadataName      = "metadata.json"
	beforeName        = "before"
	pathSidecarName   = "path"
	elevatedSidecar   = "elevated"
)

// File-type bits for elevated stat (S_IFMT mask).
const (
	sIFMT  = 0o170000
	sIFLNK = 0o120000
	sIFDIR = 0o040000
	sIFREG = 0o100000
)

// elevatedStatFormat is the GNU stat -c format for elevated capture: raw mode
// (hex), uid, gid, atime and mtime (human %x/%y with nanoseconds), one per
// line. Linux-only (the DGX target); BSD stat has no -c.
var elevatedStatFormat = "%f\n%u\n%g\n%x\n%y\n"

// SnapshotName returns the snapshot key for path: sha256hex(path),
// computed exactly like the original: printf '%s' "$path" | sha256sum
// (full 64 hex, no truncation).
//
// Args: path is the configuration file path.
//
// Returns: 64 lowercase hex characters.
func SnapshotName(path string) string {
	sum := sha256.Sum256([]byte(path))
	return hex.EncodeToString(sum[:])
}

// isSnapshotKey reports whether s is a 64-hex snapshot key.
func isSnapshotKey(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, r := range s {
		switch {
		case r >= '0' && r <= '9', r >= 'a' && r <= 'f':
		default:
			return false
		}
	}
	return true
}

// snapshotDirPath returns the snapshot directory for key.
func snapshotDirPath(runDir, key string) string {
	return filepath.Join(runDir, snapshotDirPrefix+key)
}

// resolveSnapshot maps name to its snapshot directory, key and target path.
// name may be the snapshot key, "file-<key>", or the original path (alias).
// In key form the returned path is empty and Restore reads the path sidecar;
// in path form path is name and no sidecar is needed.
func resolveSnapshot(runDir, name string) (dir, key, path string, isKey bool) {
	if strings.HasPrefix(name, snapshotDirPrefix) {
		rest := strings.TrimPrefix(name, snapshotDirPrefix)
		if isSnapshotKey(rest) {
			return snapshotDirPath(runDir, rest), rest, "", true
		}
	}
	if isSnapshotKey(name) {
		return snapshotDirPath(runDir, name), name, "", true
	}
	k := SnapshotName(name)
	return snapshotDirPath(runDir, k), k, name, false
}

// snapshotMeta is one file_snapshot metadata record. Atime and Mtime are
// nanoseconds since the epoch (st_atime_ns / st_mtime_ns).
type snapshotMeta struct {
	Kind  string
	Mode  int64
	UID   int64
	GID   int64
	Atime int64
	Mtime int64
	Link  string
}

// marshalMeta renders meta like the original's json.dumps(meta): key order
// mode, uid, gid, atime, mtime, kind (, link), separators ", " and ": ",
// ASCII-only string escaping, no trailing newline. Absent is {"kind": "absent"}.
func marshalMeta(m snapshotMeta) string {
	if m.Kind == "absent" {
		return `{"kind": "absent"}`
	}
	var b strings.Builder
	b.WriteString(`{"mode": `)
	b.WriteString(strconv.FormatInt(m.Mode, 10))
	b.WriteString(`, "uid": `)
	b.WriteString(strconv.FormatInt(m.UID, 10))
	b.WriteString(`, "gid": `)
	b.WriteString(strconv.FormatInt(m.GID, 10))
	b.WriteString(`, "atime": `)
	b.WriteString(strconv.FormatInt(m.Atime, 10))
	b.WriteString(`, "mtime": `)
	b.WriteString(strconv.FormatInt(m.Mtime, 10))
	b.WriteString(`, "kind": `)
	b.WriteString(pyJSONString(m.Kind))
	if m.Kind == "link" {
		b.WriteString(`, "link": `)
		b.WriteString(pyJSONString(m.Link))
	}
	b.WriteString(`}`)
	return b.String()
}

// pyJSONString quotes s as one JSON string with the original's
// json.dumps(..., ensure_ascii=True) escaping.
func pyJSONString(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			if r >= 0x20 && r <= 0x7e {
				b.WriteRune(r)
			} else if r <= 0xffff {
				fmt.Fprintf(&b, `\u%04x`, r)
			} else {
				r -= 0x10000
				fmt.Fprintf(&b, `\u%04x\u%04x`, 0xd800+(r>>10), 0xdc00+(r&0x3ff))
			}
		}
	}
	b.WriteByte('"')
	return b.String()
}

// snapshotInvalid wraps an invalid snapshot value with the original tool's
// verbatim restore-guard text (the restore errors must read the same).
//
//nolint:staticcheck // verbatim restore-guard strings from the original tool
func snapshotInvalid(msg string) error {
	return errors.New(msg)
}

// parseMeta validates metadata.json bytes exactly like the original's restore
// path: kind set, integer fields 0..07777 for mode and non-negative ids,
// non-empty NUL-free link, before present as a regular file for kind file.
// Errors reuse the original's sys.exit strings verbatim.
func parseMeta(data []byte, snapDir string) (snapshotMeta, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return snapshotMeta{}, snapshotInvalid("Invalid snapshot metadata")
	}
	kindRaw, ok := raw["kind"]
	if !ok {
		return snapshotMeta{}, snapshotInvalid("Invalid snapshot kind")
	}
	var kind string
	if err := json.Unmarshal(kindRaw, &kind); err != nil {
		return snapshotMeta{}, snapshotInvalid("Invalid snapshot kind")
	}
	switch kind {
	case "absent", "directory", "link", "file":
	default:
		return snapshotMeta{}, snapshotInvalid("Invalid snapshot kind")
	}
	m := snapshotMeta{Kind: kind}
	if kind == "absent" {
		return m, nil
	}
	var err error
	if m.Mode, err = intField(raw, "mode"); err != nil {
		return snapshotMeta{}, err
	}
	if m.UID, err = intField(raw, "uid"); err != nil {
		return snapshotMeta{}, err
	}
	if m.GID, err = intField(raw, "gid"); err != nil {
		return snapshotMeta{}, err
	}
	if m.Atime, err = intField(raw, "atime"); err != nil {
		return snapshotMeta{}, err
	}
	if m.Mtime, err = intField(raw, "mtime"); err != nil {
		return snapshotMeta{}, err
	}
	if m.Mode < 0 || m.Mode > 0o7777 || m.UID < 0 || m.GID < 0 {
		return snapshotMeta{}, snapshotInvalid("Invalid snapshot permissions")
	}
	if kind == "link" {
		linkRaw, ok := raw["link"]
		if !ok {
			return snapshotMeta{}, snapshotInvalid("Invalid snapshot link")
		}
		var link string
		if err := json.Unmarshal(linkRaw, &link); err != nil {
			return snapshotMeta{}, snapshotInvalid("Invalid snapshot link")
		}
		if link == "" || strings.IndexByte(link, 0) != -1 {
			return snapshotMeta{}, snapshotInvalid("Invalid snapshot link")
		}
		m.Link = link
	}
	if kind == "file" {
		info, err := os.Lstat(filepath.Join(snapDir, beforeName))
		if err != nil {
			return snapshotMeta{}, snapshotInvalid("Missing snapshot file")
		}
		if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
			return snapshotMeta{}, snapshotInvalid("Missing snapshot file")
		}
	}
	return m, nil
}

// intField reads an integer metadata field, rejecting booleans, floats,
// non-numbers and missing fields (the original requires
// type(meta[k]) is int).
func intField(raw map[string]json.RawMessage, name string) (int64, error) {
	tok, ok := raw[name]
	if !ok {
		return 0, snapshotInvalid("Invalid snapshot metadata")
	}
	s := strings.TrimSpace(string(tok))
	if s == "" {
		return 0, snapshotInvalid("Invalid snapshot metadata")
	}
	for i, c := range s {
		switch {
		case c >= '0' && c <= '9':
		case c == '-' && i == 0:
		default:
			return 0, snapshotInvalid("Invalid snapshot metadata")
		}
	}
	v, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return 0, snapshotInvalid("Invalid snapshot metadata")
	}
	return v, nil
}

// statFields extracts S_IMODE, uid, gid and atime/mtime (ns) from lstat info.
// Times come from the platform Stat_t via reflection because the field names
// differ (linux Atim/Mtim, darwin Atimespec/Mtimespec).
func statFields(info os.FileInfo) (mode, uid, gid, atime, mtime int64, err error) {
	systat, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return 0, 0, 0, 0, 0, errors.New("tx: snapshot: unsupported file info")
	}
	mode = int64(systat.Mode & 0o7777)
	uid = int64(systat.Uid)
	gid = int64(systat.Gid)
	atime, err = statTimeNs(systat, "Atim", "Atimespec")
	if err != nil {
		return 0, 0, 0, 0, 0, err
	}
	mtime, err = statTimeNs(systat, "Mtim", "Mtimespec")
	if err != nil {
		return 0, 0, 0, 0, 0, err
	}
	return mode, uid, gid, atime, mtime, nil
}

// statTimeNs reads one timespec field from Stat_t as nanoseconds.
func statTimeNs(systat *syscall.Stat_t, linuxName, bsdName string) (int64, error) {
	v := reflect.ValueOf(systat).Elem().FieldByName(linuxName)
	if !v.IsValid() {
		v = reflect.ValueOf(systat).Elem().FieldByName(bsdName)
	}
	if !v.IsValid() {
		return 0, errors.New("tx: snapshot: unsupported stat times")
	}
	sec := v.FieldByName("Sec").Int()
	nsec := v.FieldByName("Nsec").Int()
	return sec*1000000000 + nsec, nil
}

// timespecFromNs converts ns since the epoch to a Timespec.
func timespecFromNs(ns int64) syscall.Timespec {
	sec := ns / 1000000000
	nsec := ns % 1000000000
	if nsec < 0 {
		sec--
		nsec += 1000000000
	}
	return syscall.Timespec{Sec: sec, Nsec: nsec}
}

// linuxUtimensatTrap returns the utimensat trap number for linux arches and
// whether this arch is known.
func linuxUtimensatTrap() (uintptr, bool) {
	switch runtime.GOARCH {
	case "amd64":
		return 280, true
	case "arm64", "loong64", "riscv64":
		return 88, true
	case "386":
		return 320, true
	case "arm":
		return 348, true
	case "mips", "mipsle":
		return 4316, true
	case "mips64", "mips64le":
		return 5275, true
	case "ppc64", "ppc64le":
		return 304, true
	case "s390x":
		return 315, true
	}
	return 0, false
}

// lutimes sets atime and mtime without following symlinks
// (os.utime(..., follow_symlinks=False)).
//
// Linux uses the raw utimensat trap for exact ns precision on links, files
// and directories. Other GOOS builds use syscall.UtimesNano (follow); links
// are skipped there (the referent is never touched) and the limitation is
// documented: the DGX target is Linux. Non-links are exact everywhere.
func lutimes(path string, atime, mtime int64) error {
	if runtime.GOOS == "linux" {
		trap, ok := linuxUtimensatTrap()
		if !ok {
			return fmt.Errorf("tx: restore %s: lutime unsupported on linux/%s", path, runtime.GOARCH)
		}
		ts := [2]syscall.Timespec{timespecFromNs(atime), timespecFromNs(mtime)}
		p, err := syscall.BytePtrFromString(path)
		if err != nil {
			return fmt.Errorf("tx: restore %s: lutime path: %w", path, err)
		}
		atFDCWD := -100
		_, _, errno := syscall.Syscall6(trap, uintptr(atFDCWD),
			uintptr(unsafe.Pointer(p)), uintptr(unsafe.Pointer(&ts)),
			uintptr(0x100), 0, 0)
		if errno != 0 {
			return fmt.Errorf("tx: restore %s: lutime: %w", path, errno)
		}
		return nil
	}
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		return nil
	}
	if err := syscall.UtimesNano(path, []syscall.Timespec{timespecFromNs(atime), timespecFromNs(mtime)}); err != nil {
		return fmt.Errorf("tx: restore %s: lutime: %w", path, err)
	}
	return nil
}

// elevatedCaptureArgv returns the explicit argv for elevated capture (no
// shell): GNU stat for metadata, readlink for link targets, cat for content.
// Each argv starts with "sudo" and uses "--" before the path.
func elevatedCaptureArgv(path string) (statArgv, readlinkArgv, catArgv []string) {
	statArgv = []string{"sudo", "stat", "-c", elevatedStatFormat, "--", path}
	readlinkArgv = []string{"sudo", "readlink", "-z", "--", path}
	catArgv = []string{"sudo", "cat", "--", path}
	return statArgv, readlinkArgv, catArgv
}

// parseGNUStatTime parses one GNU stat -c %x/%y line (human time with
// nanoseconds) to ns since the epoch. A bare integer is accepted as seconds.
func parseGNUStatTime(s string) (int64, error) {
	s = strings.TrimSpace(s)
	for _, layout := range []string{"2006-01-02 15:04:05.999999999 -0700", "2006-01-02 15:04:05 -0700"} {
		if t, err := time.Parse(layout, s); err == nil {
			return t.UnixNano(), nil
		}
	}
	sec, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("tx: capture: parse stat time %q: %w", s, err)
	}
	return sec * 1000000000, nil
}

// parseElevatedStat parses sudo stat -c output (raw hex mode, uid, gid,
// atime human, mtime human, one per line).
func parseElevatedStat(out string) (raw, uid, gid, atime, mtime int64, err error) {
	lines := strings.Split(strings.TrimSuffix(out, "\n"), "\n")
	if len(lines) != 5 {
		return 0, 0, 0, 0, 0, fmt.Errorf("tx: capture: unexpected stat output %q", out)
	}
	rawVal, err := strconv.ParseUint(strings.TrimSpace(lines[0]), 16, 64)
	if err != nil {
		return 0, 0, 0, 0, 0, fmt.Errorf("tx: capture: parse stat mode %q: %w", lines[0], err)
	}
	raw = int64(rawVal)
	if uid, err = strconv.ParseInt(strings.TrimSpace(lines[1]), 10, 64); err != nil {
		return 0, 0, 0, 0, 0, fmt.Errorf("tx: capture: parse stat uid %q: %w", lines[1], err)
	}
	if gid, err = strconv.ParseInt(strings.TrimSpace(lines[2]), 10, 64); err != nil {
		return 0, 0, 0, 0, 0, fmt.Errorf("tx: capture: parse stat gid %q: %w", lines[2], err)
	}
	if atime, err = parseGNUStatTime(lines[3]); err != nil {
		return 0, 0, 0, 0, 0, err
	}
	if mtime, err = parseGNUStatTime(lines[4]); err != nil {
		return 0, 0, 0, 0, 0, err
	}
	return raw, uid, gid, atime, mtime, nil
}

// kindFromRaw maps a raw stat mode to a snapshot kind. The boolean is false
// for special kinds (device, fifo, socket) mirroring the original's error.
func kindFromRaw(raw int64) (string, bool) {
	switch raw & sIFMT {
	case sIFLNK:
		return "link", true
	case sIFDIR:
		return "directory", true
	case sIFREG:
		return "file", true
	}
	return "", false
}

// ensureSnapshotDir creates the snapshot directory with mode 0700,
// mirroring mkdir -m 700.
func ensureSnapshotDir(dir string) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("tx: create snapshot directory %s: %w", dir, err)
	}
	if err := os.Chmod(dir, 0o700); err != nil {
		return fmt.Errorf("tx: chmod snapshot directory %s: %w", dir, err)
	}
	return nil
}

// writeFileSync writes data to path, fsyncs and chmods to perm.
func writeFileSync(path string, data []byte, perm os.FileMode) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, perm)
	if err != nil {
		return fmt.Errorf("tx: write %s: %w", path, err)
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return fmt.Errorf("tx: write %s: %w", path, err)
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return fmt.Errorf("tx: fsync %s: %w", path, err)
	}
	if err := f.Close(); err != nil {
		return fmt.Errorf("tx: close %s: %w", path, err)
	}
	if err := os.Chmod(path, perm); err != nil {
		return fmt.Errorf("tx: chmod %s: %w", path, err)
	}
	return nil
}

// writeSidecars records the port-additive path and elevated markers.
// Sidecars are written before metadata.json so a failure leaves no
// metadata behind and a retry is possible.
func writeSidecars(dir, path string, elevated bool) error {
	if err := writeFileSync(filepath.Join(dir, pathSidecarName), []byte(path), 0o600); err != nil {
		return err
	}
	if elevated {
		if err := writeFileSync(filepath.Join(dir, elevatedSidecar), []byte("1\n"), 0o600); err != nil {
			return err
		}
	} else {
		_ = os.Remove(filepath.Join(dir, elevatedSidecar))
	}
	return nil
}

// writeMeta writes metadata.json atomically (temp, fsync, rename, sync,
// re-read) via the atomic helper, leaving no partial record.
func writeMeta(dir string, m snapshotMeta) error {
	if err := atomic.Publish(filepath.Join(dir, metadataName), []byte(marshalMeta(m)), ""); err != nil {
		return err
	}
	return syncDirForPublish(dir)
}

// WriteSnapshot records a caller-measured snapshot into
// $RUN_DIR/file-<sha256hex(path)>: metadata.json always (from the supplied
// fields), before when before is non-nil. It is the injectable half of
// Capture: command layers that capture through their own stat/read seam (so
// tests can fake the metadata) call WriteSnapshot, while Capture handles
// full real-filesystem captures. An existing metadata record makes the call
// a no-op (returns created=false).
//
// Args: path is the configuration file path; kind is one of
// absent|directory|link|file with matching metadata fields;
// before holds the file content for kind=file (must be non-nil and may be
// empty); elevated records the sudo marker for JournalRestore.
//
// Returns: created=true when a fresh record was written, false when the
// snapshot already existed.
func (t *Tx) WriteSnapshot(path, kind string, mode, uid, gid, atime, mtime int64, link string, before []byte, elevated bool) (bool, error) {
	if t == nil {
		return false, fmt.Errorf("tx: no transaction")
	}
	if t.RunDir == "" {
		return false, fmt.Errorf("tx: capture %s: no run directory", path)
	}
	m := snapshotMeta{Kind: kind, Mode: mode, UID: uid, GID: gid, Atime: atime, Mtime: mtime, Link: link}
	if err := m.validate(); err != nil {
		return false, fmt.Errorf("tx: capture %s: %w", path, err)
	}
	if kind == "file" && before == nil {
		return false, fmt.Errorf("tx: capture %s: missing file content", path)
	}
	dir := snapshotDirPath(t.RunDir, SnapshotName(path))
	if _, err := os.Stat(filepath.Join(dir, metadataName)); err == nil {
		return false, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return false, fmt.Errorf("tx: capture %s: check snapshot %s: %w", path, dir, err)
	}
	if err := ensureSnapshotDir(dir); err != nil {
		return false, err
	}
	if before != nil {
		if err := writeFileSync(filepath.Join(dir, beforeName), before, os.FileMode(mode)); err != nil {
			return false, fmt.Errorf("tx: capture %s: write before: %w", path, err)
		}
	}
	if err := writeSidecars(dir, path, elevated); err != nil {
		return false, err
	}
	if err := writeMeta(dir, m); err != nil {
		return false, fmt.Errorf("tx: capture %s: write metadata: %w", path, err)
	}
	return true, nil
}

// validate checks meta before it is persisted (the restore reader rejects
// the same values).
func (m *snapshotMeta) validate() error {
	switch m.Kind {
	case "absent", "directory", "link", "file":
	default:
		return snapshotInvalid("Invalid snapshot kind")
	}
	if m.Kind == "absent" {
		return nil
	}
	if m.Mode < 0 || m.Mode > 0o7777 || m.UID < 0 || m.GID < 0 {
		return snapshotInvalid("Invalid snapshot permissions")
	}
	if m.Kind == "link" && (m.Link == "" || strings.IndexByte(m.Link, 0) != -1) {
		return snapshotInvalid("Invalid snapshot link")
	}
	return nil
}

// Capture snapshots path into $RUN_DIR/file-<sha256hex(path)>: metadata.json
// always, before for files. It mirrors snapshot_file: one capture per path
// (an existing metadata.json makes it a no-op) and directories record
// metadata only. Absent paths record {"kind": "absent"} only. Special kinds
// (device, fifo, socket) fail with the original's error text.
//
// When elevated is true the metadata and content are read through sudo with
// explicit argv (sudo stat/-c, sudo readlink -z, sudo cat --), mirroring the
// original's sudo python read+stat. The caller must hold a sudo ticket
// (sudo -v). No shell is used.
//
// Referent note: the original also snapshots a symlink's resolved referent
// (for writers that follow links). Capture keeps that caller-visible: call
// Capture on the resolved path and JournalRestore for each, exactly like two
// snapshot_file calls. The metadata and journal formats are unchanged.
func (t *Tx) Capture(path string, elevated bool) error {
	if t == nil {
		return fmt.Errorf("tx: no transaction")
	}
	if t.RunDir == "" {
		return fmt.Errorf("tx: capture %s: no run directory", path)
	}
	key := SnapshotName(path)
	dir := snapshotDirPath(t.RunDir, key)
	if _, err := os.Stat(filepath.Join(dir, metadataName)); err == nil {
		return nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("tx: capture %s: check snapshot %s: %w", path, dir, err)
	}
	if err := ensureSnapshotDir(dir); err != nil {
		return err
	}
	if elevated {
		return t.captureElevated(path, dir)
	}
	return t.captureLocal(path, dir)
}

// captureLocal is the non-elevated capture: os.Lstat plus os.ReadFile.
func (t *Tx) captureLocal(path, dir string) error {
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		m := snapshotMeta{Kind: "absent"}
		if err := writeSidecars(dir, path, false); err != nil {
			return err
		}
		return writeMeta(dir, m)
	}
	if err != nil {
		return fmt.Errorf("tx: capture %s: lstat: %w", path, err)
	}
	mode, uid, gid, atime, mtime, err := statFields(info)
	if err != nil {
		return fmt.Errorf("tx: capture %s: %w", path, err)
	}
	m := snapshotMeta{Mode: mode, UID: uid, GID: gid, Atime: atime, Mtime: mtime}
	switch {
	case info.Mode()&os.ModeSymlink != 0:
		link, err := os.Readlink(path)
		if err != nil {
			return fmt.Errorf("tx: capture %s: readlink: %w", path, err)
		}
		m.Kind = "link"
		m.Link = link
	case info.IsDir():
		m.Kind = "directory"
	case info.Mode().IsRegular():
		m.Kind = "file"
		data, err := os.ReadFile(path)
		if err != nil {
			return fmt.Errorf("tx: capture %s: read: %w", path, err)
		}
		if err := writeFileSync(filepath.Join(dir, beforeName), data, os.FileMode(mode)); err != nil {
			return fmt.Errorf("tx: capture %s: write before: %w", path, err)
		}
	default:
		return snapshotInvalid("Cannot snapshot non-file configuration: " + path)
	}
	if err := writeSidecars(dir, path, false); err != nil {
		return err
	}
	return writeMeta(dir, m)
}

// captureElevated is the sudo capture: sudo stat, sudo readlink -z and
// sudo cat with explicit argv (see elevatedCaptureArgv). It mirrors the
// original's sudo python capture: absent paths record {"kind": "absent"};
// GNU stat (no -L) stats the link itself.
func (t *Tx) captureElevated(path, dir string) error {
	raw, uid, gid, atime, mtime, exists, err := runElevatedStat(path)
	if err != nil {
		return err
	}
	if !exists {
		m := snapshotMeta{Kind: "absent"}
		if err := writeSidecars(dir, path, true); err != nil {
			return err
		}
		return writeMeta(dir, m)
	}
	kind, ok := kindFromRaw(raw)
	if !ok {
		return snapshotInvalid("Cannot snapshot non-file configuration: " + path)
	}
	m := snapshotMeta{
		Kind:  kind,
		Mode:  raw & 0o7777,
		UID:   uid,
		GID:   gid,
		Atime: atime,
		Mtime: mtime,
	}
	switch kind {
	case "link":
		link, err := runSudoReadlink(path)
		if err != nil {
			return err
		}
		m.Link = link
	case "file":
		data, err := runSudoCat(path)
		if err != nil {
			return err
		}
		if err := writeFileSync(filepath.Join(dir, beforeName), data, os.FileMode(m.Mode)); err != nil {
			return fmt.Errorf("tx: capture %s: write before: %w", path, err)
		}
	}
	if err := writeSidecars(dir, path, true); err != nil {
		return err
	}
	return writeMeta(dir, m)
}

// runElevatedStat runs sudo stat -c and parses it. exists is false when stat
// reports the path as missing (the capture is absent).
func runElevatedStat(path string) (raw, uid, gid, atime, mtime int64, exists bool, err error) {
	statArgv, _, _ := elevatedCaptureArgv(path)
	cmd := exec.Command(statArgv[0], statArgv[1:]...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if strings.Contains(stderr.String(), "No such file") {
			return 0, 0, 0, 0, 0, false, nil
		}
		return 0, 0, 0, 0, 0, false,
			fmt.Errorf("tx: capture %s: stat: %w: %s", path, err, strings.TrimSpace(stderr.String()))
	}
	raw, uid, gid, atime, mtime, err = parseElevatedStat(stdout.String())
	if err != nil {
		return 0, 0, 0, 0, 0, false, fmt.Errorf("tx: capture %s: %w", path, err)
	}
	return raw, uid, gid, atime, mtime, true, nil
}

// runSudoCat reads file content through sudo cat.
func runSudoCat(path string) ([]byte, error) {
	_, _, catArgv := elevatedCaptureArgv(path)
	cmd := exec.Command(catArgv[0], catArgv[1:]...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("tx: capture %s: read: %w: %s", path, err, strings.TrimSpace(stderr.String()))
	}
	return stdout.Bytes(), nil
}

// runSudoReadlink reads the link target through sudo readlink -z.
func runSudoReadlink(path string) (string, error) {
	_, readlinkArgv, _ := elevatedCaptureArgv(path)
	cmd := exec.Command(readlinkArgv[0], readlinkArgv[1:]...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("tx: capture %s: readlink: %w: %s", path, err, strings.TrimSpace(stderr.String()))
	}
	return strings.TrimSuffix(stdout.String(), "\x00"), nil
}

// Restore re-applies snapshot name (or its path alias) to its original path.
// name is the snapshot key (sha256hex, or "file-<key>") resolved through the
// path sidecar, or the original path itself. A future _restore-snapshot
// dispatch can therefore call Restore(key) from journal bytes, or
// Restore(path) when the path is already known; both share runDir from Tx.
//
// Restore mirrors file_snapshot restore byte-for-byte, including the staged
// temp in the parent, the pre-rename chown, atomic replace, then chown (no
// follow), chmod (skipped for links) and no-follow utime. Metadata is
// validated first; absent unlinks (or rmdirs) the path and does nothing else.
func (t *Tx) Restore(name string) error {
	if t == nil {
		return fmt.Errorf("tx: no transaction")
	}
	if t.RunDir == "" {
		return fmt.Errorf("tx: restore %s: no run directory", name)
	}
	dir, _, path, isKey := resolveSnapshot(t.RunDir, name)
	if isKey {
		raw, err := os.ReadFile(filepath.Join(dir, pathSidecarName))
		if err != nil {
			return fmt.Errorf("tx: restore %s: read path sidecar: %w", name, err)
		}
		path = string(raw)
		if path == "" {
			return fmt.Errorf("tx: restore %s: empty path sidecar", name)
		}
	}
	return restoreSnapshot(dir, path)
}

// restoreSnapshot restores dir/metadata.json onto path.
func restoreSnapshot(dir, path string) error {
	data, err := os.ReadFile(filepath.Join(dir, metadataName))
	if err != nil {
		return fmt.Errorf("tx: restore %s: read metadata: %w", path, err)
	}
	m, err := parseMeta(data, dir)
	if err != nil {
		return err
	}
	switch m.Kind {
	case "absent":
		if _, err := os.Lstat(path); errors.Is(err, os.ErrNotExist) {
			return nil
		} else if err != nil {
			return fmt.Errorf("tx: restore %s: lstat: %w", path, err)
		}
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("tx: restore %s: remove absent path: %w", path, err)
		}
		return nil
	case "directory":
		if err := mkdirExistOK(path); err != nil {
			return fmt.Errorf("tx: restore %s: mkdir: %w", path, err)
		}
	case "link":
		if info, err := os.Lstat(path); err == nil {
			if info.IsDir() && info.Mode()&os.ModeSymlink == 0 {
				return fmt.Errorf("tx: restore %s: unlink existing directory", path)
			}
			if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("tx: restore %s: unlink for link: %w", path, err)
			}
		} else if !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("tx: restore %s: lstat: %w", path, err)
		}
		if err := os.Symlink(m.Link, path); err != nil {
			return fmt.Errorf("tx: restore %s: symlink: %w", path, err)
		}
	case "file":
		if err := restoreFile(dir, path, m); err != nil {
			return err
		}
	}
	return applyPost(path, m)
}

// mkdirExistOK mirrors Path.mkdir(exist_ok=True).
func mkdirExistOK(path string) error {
	err := os.Mkdir(path, 0o777)
	if err == nil {
		return nil
	}
	if !errors.Is(err, os.ErrExist) {
		return err
	}
	if info, err := os.Stat(path); err != nil {
		return err
	} else if !info.IsDir() {
		return fmt.Errorf("tx: restore %s: mkdir exists but is not a directory", path)
	}
	return nil
}

// restoreFile replaces path with the before bytes via a staged temp in the
// parent (mkstemp .spark-restore-), a pre-rename chown when the staged uid/gid
// differ, and atomic rename.
func restoreFile(dir, path string, m snapshotMeta) error {
	before := filepath.Join(dir, beforeName)
	parent := filepath.Dir(path)
	tmpFile, err := os.CreateTemp(parent, ".spark-restore-*")
	if err != nil {
		return fmt.Errorf("tx: restore %s: stage temp file in %s: %w", path, parent, err)
	}
	tmpName := tmpFile.Name()
	defer func() { _ = os.Remove(tmpName) }()
	data, err := os.ReadFile(before)
	if err != nil {
		_ = tmpFile.Close()
		return fmt.Errorf("tx: restore %s: read before: %w", path, err)
	}
	if _, err := tmpFile.Write(data); err != nil {
		_ = tmpFile.Close()
		return fmt.Errorf("tx: restore %s: write staged file: %w", path, err)
	}
	if err := tmpFile.Sync(); err != nil {
		_ = tmpFile.Close()
		return fmt.Errorf("tx: restore %s: fsync staged file: %w", path, err)
	}
	if err := tmpFile.Close(); err != nil {
		return fmt.Errorf("tx: restore %s: close staged file: %w", path, err)
	}
	if info, err := os.Stat(tmpName); err == nil {
		st := info.Sys().(*syscall.Stat_t)
		if int64(st.Uid) != m.UID || int64(st.Gid) != m.GID {
			if err := os.Chown(tmpName, int(m.UID), int(m.GID)); err != nil {
				return fmt.Errorf("tx: restore %s: chown staged file: %w", path, err)
			}
		}
	}
	if err := os.Rename(tmpName, path); err != nil {
		return fmt.Errorf("tx: restore %s: rename staged file: %w", path, err)
	}
	if err := syncDirForPublish(parent); err != nil {
		return fmt.Errorf("tx: restore %s: sync parent %s: %w", path, parent, err)
	}
	return nil
}

// applyPost applies the original's post steps: chown (no follow) when the
// uid/gid differ, chmod for non-links, then no-follow utime.
func applyPost(path string, m snapshotMeta) error {
	info, err := os.Lstat(path)
	if err != nil {
		return fmt.Errorf("tx: restore %s: lstat after restore: %w", path, err)
	}
	st := info.Sys().(*syscall.Stat_t)
	if int64(st.Uid) != m.UID || int64(st.Gid) != m.GID {
		if err := os.Lchown(path, int(m.UID), int(m.GID)); err != nil {
			return fmt.Errorf("tx: restore %s: chown: %w", path, err)
		}
	}
	if m.Kind != "link" {
		if err := os.Chmod(path, os.FileMode(m.Mode)); err != nil {
			return fmt.Errorf("tx: restore %s: chmod: %w", path, err)
		}
	}
	if err := lutimes(path, m.Atime, m.Mtime); err != nil {
		return err
	}
	return nil
}

// isElevatedSnapshot reports whether the snapshot was captured elevated
// (presence of the elevated marker).
func isElevatedSnapshot(dir string) bool {
	_, err := os.Lstat(filepath.Join(dir, elevatedSidecar))
	return err == nil
}

// buildRestoreInverse formats the journal inverse:
// "<self> _restore-snapshot <runDir> <name>" (each shell-quoted), or with a
// leading "sudo " when the snapshot was captured elevated.
func buildRestoreInverse(self, runDir, name string, elevated bool) string {
	inv := bashQuote(self) + " _restore-snapshot " + bashQuote(runDir) + " " + bashQuote(name)
	if elevated {
		return "sudo " + inv
	}
	return inv
}

// JournalRestore journals the restore inverse for snapshot name (key or path
// alias) via Journal, so Rollback replays it as "{self} _restore-snapshot
// <runDir> <name>" in a fresh shell. Elevated snapshots are journaled as
// "sudo {self} _restore-snapshot <runDir> <name>" because restoring root files
// needs the ticket that follows sudo -v.
func (t *Tx) JournalRestore(name string) error {
	if t == nil {
		return fmt.Errorf("tx: no transaction")
	}
	if t.RunDir == "" {
		return fmt.Errorf("tx: restore %s: no run directory", name)
	}
	self, err := os.Executable()
	if err != nil {
		return fmt.Errorf("tx: restore %s: find self: %w", name, err)
	}
	dir, _, _, _ := resolveSnapshot(t.RunDir, name)
	inv := buildRestoreInverse(self, t.RunDir, name, isElevatedSnapshot(dir))
	return t.Journal(inv)
}
