// Elevated execution plumbing shared by the mutating commands. Read-only
// probes (doctor, check) keep using runLocal from commands.go; every
// host-mutating command reaches the host through the runner seam below so
// tests can substitute fakes without executing real binaries.
//
// The seam is an unexported interface with one real implementation and
// test fakes in the same package. Interface members, never a shell:
//
//   - isRoot and lookPath probe the host (require_not_root, command -v).
//   - fileExists answers [[ -f path ]] (regular file, following symlinks).
//   - localRun executes one argv vector, capturing stdout and stderr
//     separately and returning the process exit code.
//   - sudoValidate runs the `sudo -v` cache-validation guard.
//   - statPath and resolveLink serve the elevated write path (privileged
//     stat/readlink when elevated); readPath serves Get/lstat-free local
//     reads only.
//   - writeTarget is the only file-mutation path for mutating commands.
//
// writeTarget keeps the internal/atomic publish discipline (staging temp in
// the destination directory, fsync, atomic rename, parent-directory sync,
// read-back verify) for unprivileged paths. Elevated paths express the same
// discipline through coreutils: a sudo mktemp in the destination directory,
// tee the bytes, chmod the exact mode, sync, sudo mv (rename), sync, then
// read back via sudo cat and compare byte-for-byte. Per-file fsync is not
// available through coreutils, so the explicit sync calls are the portable
// subset; rename atomicity plus the read-back check completes it. A symlink destination is written
// through to its referent (tee follows links), never replaced, so the link
// itself survives exactly as the oracle's `sudo tee` behaves.
//
// Snapshot capture (snapshotAndJournal) mirrors the oracle's snapshot_file
// capture: one capture per run under $RUN_DIR/file-<sha256-of-path>/ (owned
// by package tx) plus a journaled dgx self-exec restore inverse.
// Symlinked destinations fail closed (the link restores but its referent
// would not roll back); tuned destinations are regular files on every
// real host, so this only fires on a hand-symlinked config.
//
// Divergences from the oracle, deliberate and documented:
//   - Mode of an absent target is fixed 0644 ("tee creates with
//     0666 & ~umask" under a default 022 umask); a non-022 umask host sees
//     the same final byte content at 0644 instead.
//   - A symlink whose referent cannot be resolved by readlink -f
//     (dangling) falls back to the link target joined with the link's
//     directory, approximating pathlib's non-strict resolve.
//   - Symlink times come from GNU stat %x/%y nanoseconds; FileMode(0o4755)
//     style conversions keep only the low bits for os.Chmod on
//     unprivileged paths (setuid bits are preserved in metadata.json and in
//     the privileged chmod argument, never lost).
//   - Snapshot metadata is always written, even for kind=absent (the oracle
//     writes `{"kind": "absent"}` with no other fields); the oracle's
//     restore reader ignores extra/absent fields for absent safely.
package commands

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	syncatomic "sync/atomic"
	"time"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/tx"
)

type commandInvocation struct {
	ctx   context.Context
	trace io.Writer
}

var invocation syncatomic.Pointer[commandInvocation]

// SetCommandContext scopes cancellation and optional diagnostic tracing to
// the current dispatch. A nil trace disables tracing. The returned function
// restores the previous invocation before rollback.
func SetCommandContext(ctx context.Context, trace io.Writer) func() {
	previous := invocation.Swap(&commandInvocation{ctx: ctx, trace: trace})
	return func() { invocation.Store(previous) }
}

func commandContext() context.Context {
	if current := invocation.Load(); current != nil {
		return current.ctx
	}
	return context.Background()
}

func traceExternal(name string) func(int) {
	current := invocation.Load()
	if current == nil || current.trace == nil {
		return nil
	}
	program := filepath.Base(name)
	// Even the executable can be user-supplied. Only known program names
	// are safe to copy into a trace.
	switch program {
	case "apt-get", "cat", "chmod", "docker", "ethtool", "findmnt", "fio", "getent", "git", "hostname",
		"ibdev2netdev", "id", "ip", "iperf3", "make", "mkdir", "mktemp", "mpirun", "mv", "netplan", "nvcc",
		"nvidia-smi", "rdma", "readlink", "rm", "rsync", "ssh", "stat", "sudo", "sync", "sysctl",
		"tar", "tee", "timeout":
	default:
		program = "external command"
	}
	_, _ = fmt.Fprintf(current.trace, "+ exec %s\n", program)
	return func(code int) {
		_, _ = fmt.Fprintf(current.trace, "+ exec %s: exit %d\n", program, code)
	}
}

// statInfo is one lstat capture: kind is absent, file, link, directory,
// or other, with the raw octal mode and nanosecond atime/mtime.
type statInfo struct {
	kind             string
	mode             int
	uid, gid         int
	atimeNs, mtimeNs int64
	link             string
}

// runner is the host seam for mutating commands; see the file comment.
type runner interface {
	serviceState(unit string) (enabled, active string, err error)
	unitFileExists(unit string) (bool, error)
	serviceActive(unit string) (bool, error)
	networkLinks() ([]netlink.Link, error)
	networkAddresses(ipv6 bool) ([]netlink.Addr, error)
	networkRoutes(ipv6 bool) ([]netlink.Route, error)
	rocePorts() ([]fabric.IfaceLink, error)
	roceV4GIDs(hca, iface string) (map[string]bool, error)
	isRoot() bool
	lookPath(name string) bool
	fileExists(path string) bool
	localRun(name string, args []string, env map[string]string, stdin []byte) (stdout, stderr string, exitCode int, err error)
	sudoValidate() (stderr string, exitCode int, err error)
	statPath(path string, elevated bool) (statInfo, error)
	readPath(path string, elevated bool) ([]byte, error)
	readLink(path string, elevated bool) (string, error)
	resolveLink(path string, elevated bool) (string, error)
	writeTarget(path string, content []byte, mode os.FileMode, elevated bool) error
}

// realRunner executes the seam with os/exec argv vectors (never a shell).
type realRunner struct {
	probeContext context.Context
}

func (realRunner) networkLinks() ([]netlink.Link, error) { return netlink.Links() }

func (realRunner) networkAddresses(ipv6 bool) ([]netlink.Addr, error) {
	if ipv6 {
		return netlink.AllAddresses()
	}
	return netlink.Addresses()
}

func (realRunner) networkRoutes(ipv6 bool) ([]netlink.Route, error) { return netlink.Routes(ipv6) }

func (realRunner) roceV4GIDs(hca, iface string) (map[string]bool, error) {
	return netlink.RoCEv2IPv4("/sys", hca, iface)
}

func (realRunner) rocePorts() ([]fabric.IfaceLink, error) { return netlink.RoCEPorts(false) }

func (realRunner) isRoot() bool { return !requireNotRoot() }

func (realRunner) lookPath(name string) bool {
	_, err := exec.LookPath(name)
	return err == nil
}

func (realRunner) fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

// validateExec rejects argv that could smuggle commands or break protocol:
// empty command names, NUL or newline bytes in arguments or environment.
// Argv vectors are inherently injection-safe; this is defence in depth.
func validateExec(name string, args []string, env map[string]string) error {
	if name == "" {
		return fmt.Errorf("commands: exec: empty command name")
	}
	for _, a := range args {
		if strings.ContainsAny(a, "\n\r\x00") {
			return fmt.Errorf("commands: exec %s: invalid argument", name)
		}
	}
	for k, v := range env {
		if k == "" || strings.ContainsAny(k, "\n\r\x00=") || strings.ContainsAny(v, "\n\r\x00") {
			return fmt.Errorf("commands: exec %s: invalid environment", name)
		}
	}
	return nil
}

func (r realRunner) localRun(name string, args []string, env map[string]string, stdin []byte) (stdout, stderr string, code int, err error) {
	if err := commandContext().Err(); err != nil {
		return "", "", -1, err
	}
	if tx.HeldTx().IsAborted() {
		return "", "", -1, fmt.Errorf("commands: %s: run is already aborted", name)
	}
	if err := validateExec(name, args, env); err != nil {
		return "", "", -1, err
	}
	if finish := traceExternal(name); finish != nil {
		defer func() { finish(code) }()
	}
	cmd := exec.Command(name, args...)
	if r.probeContext != nil {
		cmd = exec.CommandContext(r.probeContext, name, args...)
		cmd.WaitDelay = 100 * time.Millisecond
	}
	if env != nil {
		full := os.Environ()
		for k, v := range env {
			full = append(full, k+"="+v)
		}
		cmd.Env = full
	}
	if stdin != nil {
		cmd.Stdin = bytes.NewReader(stdin)
	}
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf
	if err := cmd.Run(); err != nil {
		if exitErr, ok := err.(*exec.ExitError); ok {
			return outBuf.String(), errBuf.String(), exitErr.ExitCode(), nil
		}
		return "", "", -1, err
	}
	return outBuf.String(), errBuf.String(), 0, nil
}

func (r realRunner) sudoValidate() (string, int, error) {
	_, stderr, code, err := r.localRun("sudo", []string{"-v"}, nil, nil)
	return stderr, code, err
}

// statFormat is the GNU stat format statPath parses: type, octal mode,
// uid, gid, access and modification times (human-readable %x/%y with
// nanoseconds), pipe-separated so multi-word types ("regular empty file")
// stay intact.
const statFormat = "%F|%a|%u|%g|%x|%y"

func (r realRunner) statPath(path string, elevated bool) (statInfo, error) {
	name := "stat"
	args := []string{"-c", statFormat, path}
	if elevated {
		name = "sudo"
		args = []string{"stat", "-c", statFormat, path}
	}
	stdout, stderr, code, err := r.localRun(name, args, nil, nil)
	if err != nil {
		return statInfo{}, fmt.Errorf("commands: stat %s: %w", path, err)
	}
	return parseStat(r, stdout, stderr, code, path, elevated)
}

// parseStat turns one stat call's output into a statInfo: malformed
// output is an error, a missing path is absent, and any other tool
// failure is an error (never "absent").
func parseStat(r runner, stdout, stderr string, code int, path string, elevated bool) (statInfo, error) {
	if code != 0 {
		if strings.Contains(stderr, "No such file or directory") {
			return statInfo{kind: "absent"}, nil
		}
		return statInfo{}, fmt.Errorf("commands: stat %s: exit %d: %s", path, code, strings.TrimRight(stderr, "\n"))
	}
	fields := strings.SplitN(strings.TrimSuffix(stdout, "\n"), "|", 6)
	if len(fields) != 6 {
		return statInfo{}, fmt.Errorf("commands: stat %s: malformed stat output", path)
	}
	info := statInfo{}
	switch fields[0] {
	case "symbolic link":
		info.kind = "link"
	case "directory":
		info.kind = "directory"
	case "regular file", "regular empty file":
		info.kind = "file"
	default:
		info.kind = "other"
	}
	mode, err := parseOctal(fields[1])
	if err != nil {
		return statInfo{}, fmt.Errorf("commands: stat %s: malformed mode %q", path, fields[1])
	}
	info.mode = int(mode)
	uid, err := parseInt(fields[2])
	if err != nil {
		return statInfo{}, fmt.Errorf("commands: stat %s: malformed uid %q", path, fields[2])
	}
	info.uid = uid
	gid, err := parseInt(fields[3])
	if err != nil {
		return statInfo{}, fmt.Errorf("commands: stat %s: malformed gid %q", path, fields[3])
	}
	info.gid = gid
	if info.atimeNs, err = parseStatTimeNs(fields[4]); err != nil {
		return statInfo{}, fmt.Errorf("commands: stat %s: malformed atime %q", path, fields[4])
	}
	if info.mtimeNs, err = parseStatTimeNs(fields[5]); err != nil {
		return statInfo{}, fmt.Errorf("commands: stat %s: malformed mtime %q", path, fields[5])
	}
	if info.kind == "link" {
		target, err := r.readLink(path, elevated)
		if err != nil {
			return statInfo{}, err
		}
		info.link = target
	}
	return info, nil
}

func (r realRunner) readPath(path string, elevated bool) ([]byte, error) {
	if !elevated {
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("commands: read %s: %w", path, err)
		}
		return raw, nil
	}
	stdout, stderr, code, err := r.localRun("sudo", []string{"cat", path}, nil, nil)
	if err != nil {
		return nil, fmt.Errorf("commands: read %s: cat: %w", path, err)
	}
	if code != 0 {
		return nil, fmt.Errorf("commands: read %s: cat: exit %d: %s", path, code, trimmedErr(stderr))
	}
	return []byte(stdout), nil
}

// readLinkInt returns the symlink target verbatim (plus one newline from
// readlink, stripped), or an error naming the step.
func (r realRunner) readLink(path string, elevated bool) (string, error) {
	name := "readlink"
	if elevated {
		name = "sudo"
	}
	args := []string{path}
	if elevated {
		args = []string{"readlink", path}
	}
	stdout, stderr, code, err := r.localRun(name, args, nil, nil)
	if err != nil {
		return "", fmt.Errorf("commands: readlink %s: %w", path, err)
	}
	if code != 0 {
		return "", fmt.Errorf("commands: readlink %s: exit %d: %s", path, code, trimmedErr(stderr))
	}
	return strings.TrimSuffix(stdout, "\n"), nil
}

func (r realRunner) resolveLink(path string, elevated bool) (string, error) {
	name := "readlink"
	args := []string{"-f", path}
	if elevated {
		name = "sudo"
		args = []string{"readlink", "-f", path}
	}
	stdout, _, code, err := r.localRun(name, args, nil, nil)
	if err == nil && code == 0 {
		if resolved := strings.TrimSuffix(stdout, "\n"); resolved != "" {
			return resolved, nil
		}
	}
	// Dangling link (or readlink -f unavailable): fall back to the verbatim
	// target, absolutized against the link's directory, as pathlib's
	// non-strict resolve does.
	target, readErr := r.readLink(path, elevated)
	if readErr != nil {
		return "", readErr
	}
	if filepath.IsAbs(target) {
		return target, nil
	}
	return filepath.Join(filepath.Dir(path), target), nil
}

// trimmedErr renders captured tool stderr for an error detail: trailing
// newlines stripped, empty when the tool was silent.
func trimmedErr(stderr string) string {
	return strings.TrimRight(stderr, "\n")
}

// writeTarget publishes content at path with mode, elevated through sudo
// when requested. It errors as `commands: write <path>: <detail>`. The
// held run's abort wins: no publish may start after rollback began.
func (r realRunner) writeTarget(path string, content []byte, mode os.FileMode, elevated bool) error {
	if err := commandContext().Err(); err != nil {
		return err
	}
	if tx.HeldTx().IsAborted() {
		return fmt.Errorf("commands: write %s: run is already aborted", path)
	}
	if !filepath.IsAbs(path) || strings.ContainsAny(path, "\n\r\x00") {
		return fmt.Errorf("commands: write %q: invalid path", path)
	}
	if mode > 0o7777 {
		return fmt.Errorf("commands: write %s: invalid mode %o", path, mode)
	}
	if !elevated {
		if err := atomic.Publish(path, content, ""); err != nil {
			return fmt.Errorf("commands: write %s: publish: %w", path, err)
		}
		if err := os.Chmod(path, mode); err != nil {
			return fmt.Errorf("commands: write %s: chmod: %w", path, err)
		}
		return nil
	}
	effective := path
	si, err := r.statPath(path, true)
	if err != nil {
		return fmt.Errorf("commands: write %s: %w", path, err)
	}
	if si.kind == "link" {
		resolved, err := r.resolveLink(path, true)
		if err != nil {
			return fmt.Errorf("commands: write %s: %w", path, err)
		}
		if resolved == "" || resolved == path {
			return fmt.Errorf("commands: write %s: cannot resolve symlink", path)
		}
		effective = resolved
	}
	return writeElevated(r, path, effective, content, mode)
}

// writeElevated stages content through a sudo mktemp in the destination
// directory, tees, chmods, syncs, renames onto the effective path, and
// verifies by reading back. The best-effort remove cleans the temp on
// failure. It runs off the runner seam (localRun) so tests drive it with
// a fake.
func writeElevated(r runner, path, effective string, content []byte, mode os.FileMode) error {
	dir := filepath.Dir(effective)
	stdout, stderr, code, err := r.localRun("sudo", []string{"mktemp", filepath.Join(dir, ".dgx-tmp-XXXXXX")}, nil, nil)
	if err != nil {
		return fmt.Errorf("commands: write %s: mktemp: %w", path, err)
	}
	if code != 0 {
		return fmt.Errorf("commands: write %s: mktemp: exit %d: %s", path, code, trimmedErr(stderr))
	}
	tmp := strings.TrimSuffix(stdout, "\n")
	if tmp == "" {
		return fmt.Errorf("commands: write %s: mktemp: empty path", path)
	}
	remove := func() {
		_, _, _, _ = r.localRun("sudo", []string{"rm", "-f", tmp}, nil, nil)
	}
	if _, stderr, code, err := r.localRun("sudo", []string{"tee", tmp}, nil, content); err != nil {
		remove()
		return fmt.Errorf("commands: write %s: tee %s: %w", path, tmp, err)
	} else if code != 0 {
		remove()
		return fmt.Errorf("commands: write %s: tee %s: exit %d: %s", path, tmp, code, trimmedErr(stderr))
	}
	if _, stderr, code, err := r.localRun("sudo", []string{"chmod", fmt.Sprintf("%04o", mode), tmp}, nil, nil); err != nil {
		remove()
		return fmt.Errorf("commands: write %s: chmod %s: %w", path, tmp, err)
	} else if code != 0 {
		remove()
		return fmt.Errorf("commands: write %s: chmod %s: exit %d: %s", path, tmp, code, trimmedErr(stderr))
	}
	// Sync the staged bytes before the rename so a crash cannot publish
	// a zero-length policy; rename atomicity plus this sync is the
	// privilege-portable subset of the unprivileged discipline.
	if _, stderr, code, err := r.localRun("sudo", []string{"sync"}, nil, nil); err != nil {
		remove()
		return fmt.Errorf("commands: write %s: sync: %w", path, err)
	} else if code != 0 {
		remove()
		return fmt.Errorf("commands: write %s: sync: exit %d: %s", path, code, trimmedErr(stderr))
	}
	if _, stderr, code, err := r.localRun("sudo", []string{"mv", tmp, effective}, nil, nil); err != nil {
		remove()
		return fmt.Errorf("commands: write %s: mv: %w", path, err)
	} else if code != 0 {
		remove()
		return fmt.Errorf("commands: write %s: mv %s %s: exit %d: %s", path, tmp, effective, code, trimmedErr(stderr))
	}
	// Sync again after the rename for parent-directory durability.
	if _, stderr, code, err := r.localRun("sudo", []string{"sync"}, nil, nil); err != nil {
		return fmt.Errorf("commands: write %s: sync: %w", path, err)
	} else if code != 0 {
		return fmt.Errorf("commands: write %s: sync: exit %d: %s", path, code, trimmedErr(stderr))
	}
	got, stderr, code, err := r.localRun("sudo", []string{"cat", effective}, nil, nil)
	if err != nil {
		return fmt.Errorf("commands: write %s: verify: %w", path, err)
	}
	if code != 0 {
		return fmt.Errorf("commands: write %s: verify: exit %d: %s", path, code, trimmedErr(stderr))
	}
	if !bytes.Equal([]byte(got), content) {
		return fmt.Errorf("commands: write %s: verify: published content mismatch", path)
	}
	return nil
}

// applySysctlWrites applies every assignment in content by writing the value
// at its /proc node through sudo (the binary `sysctl -p` equivalent).
// Blank lines and #-comments are skipped; malformed lines fail before any
// write commits.
func applySysctlWrites(r runner, content []byte) error {
	for _, line := range strings.Split(string(content), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		key, value, ok := strings.Cut(trimmed, "=")
		if !ok {
			return fmt.Errorf("commands: apply sysctl: malformed line %q", line)
		}
		if err := writeSysctlValue(r, strings.TrimSpace(key), strings.TrimSpace(value)); err != nil {
			return err
		}
	}
	return nil
}

// parseOctal parses a stat %a octal string.
func parseOctal(s string) (int64, error) {
	v, err := parseIntBase(s, 8)
	if err != nil {
		return 0, err
	}
	return v, nil
}

func parseInt(s string) (int, error) {
	v, err := parseIntBase(s, 10)
	if err != nil {
		return 0, err
	}
	return int(v), nil
}

// parseStatTimeNs parses one GNU stat human time (2024-01-01 12:00:00.123456789 +0000)
// to nanoseconds since the epoch. A bare integer is accepted as seconds for
// robustness (older coreutils spelling).
func parseStatTimeNs(s string) (int64, error) {
	s = strings.TrimSpace(s)
	for _, layout := range []string{"2006-01-02 15:04:05.999999999 -0700", "2006-01-02 15:04:05 -0700"} {
		if t, err := time.Parse(layout, s); err == nil {
			return t.UnixNano(), nil
		}
	}
	v, err := parseIntBase(s, 10)
	if err != nil {
		return 0, err
	}
	return v * 1000000000, nil
}

func parseIntBase(s string, base int) (int64, error) {
	if s == "" {
		return 0, fmt.Errorf("empty integer")
	}
	for _, c := range s {
		switch {
		case c >= '0' && c <= '9':
		default:
			return 0, fmt.Errorf("invalid integer %q", s)
		}
	}
	var v int64
	for _, c := range s {
		v = v*int64(base) + int64(c-'0')
	}
	return v, nil
}

// snapshotAndJournal captures path once per run via tx (matching the
// original's snapshot_file capture, byte-compatible) and journals its
// restore inverse BEFORE the caller writes; it returns the pre-write mode
// for the following writeTarget (existing file keeps its mode — the `sudo
// tee` aftermath — an absent file becomes 0644). Directories are captured
// metadata-only, as snapshot_file does, for the ssh trust paths under
// ~/.ssh; every real peer has that directory.
// Symlinked tune destinations fail closed: writing through a link would
// roll back the link but not its referent, so operands that are links are
// rejected rather than partially protected.
func snapshotAndJournal(r runner, tr *tx.Tx, path string, elevated bool) (os.FileMode, error) {
	if tr.IsAborted() {
		return 0, fmt.Errorf("commands: snapshot %s: run is already aborted", path)
	}
	// Journal the restore before the caller writes; Journal refuses
	// post-abort entries, so re-check after the snapshot capture.
	si, err := r.statPath(path, elevated)
	if err != nil {
		return 0, fmt.Errorf("commands: snapshot %s: %w", path, err)
	}
	switch si.kind {
	case "file", "directory":
	case "absent":
	case "link":
		return 0, fmt.Errorf("commands: snapshot %s: symlink destination is not supported by tune", path)
	default:
		return 0, fmt.Errorf("commands: snapshot %s: cannot snapshot non-file configuration", path)
	}
	var before []byte
	if si.kind == "file" {
		before, err = r.readPath(path, elevated)
		if err != nil {
			return 0, fmt.Errorf("commands: snapshot %s: %w", path, err)
		}
	}
	mode := os.FileMode(0o644)
	if si.kind != "absent" {
		mode = os.FileMode(si.mode)
	}
	created, err := tr.WriteSnapshot(path, si.kind, int64(si.mode), int64(si.uid), int64(si.gid),
		si.atimeNs, si.mtimeNs, si.link, before, elevated)
	if err != nil {
		return 0, fmt.Errorf("commands: snapshot %s: %w", path, err)
	}
	if created {
		if err := tr.JournalRestore(path); err != nil {
			return 0, fmt.Errorf("commands: snapshot %s: journal: %w", path, err)
		}
	}
	return mode, nil
}
