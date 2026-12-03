package commands

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/beardedeagle/dgx/internal/tx"
)

// Pure-Go model directory sync (replaces the oracle's rsync-over-ssh):
// the coordinator streams the tree over the ssh SDK session to the staged
// binary's _sync-receive on the peer. No rsync binary, no ssh binary.
//
// Stream protocol (coordinator -> peer, over the session stdin), one frame
// per line with exact byte counts:
//
//	D <relpath> <mode-octal>\n
//	L <relpath> <target-octet-count>\n<target bytes>
//	F <relpath> <size> <mode-octal> <mtime-nanos>\n<size raw bytes>
//	H <relpath> <first-relpath>\n          (hard link to an earlier file)
//	E\n                                    (end of stream)
//
// Paths are slash-separated, relative to the source root; NUL never
// appears. The receiver materializes dest (archive modes, symlink targets,
// hard links, file mtimes) and fails on any malformed frame.

// streamWriter frames the sync stream onto w.
type streamWriter struct {
	w        *bufio.Writer
	files    int
	bytes    int64
	inodes   map[uint64]string
	skipped  int
	skippedM map[os.FileMode]int
}

func (s *streamWriter) writeLine(format string, args ...any) error {
	if _, err := fmt.Fprintf(s.w, format, args...); err != nil {
		return err
	}
	return s.w.Flush()
}

func (s *streamWriter) sendDir(rel string, mode os.FileMode) error {
	return s.writeLine("D %s %o\n", rel, mode.Perm())
}

func (s *streamWriter) sendSymlink(rel, target string) error {
	if err := s.writeLine("L %s %d\n", rel, len(target)); err != nil {
		return err
	}
	if _, err := s.w.WriteString(target); err != nil {
		return err
	}
	return s.w.Flush()
}

func (s *streamWriter) sendHardlink(rel, first string) error {
	return s.writeLine("H %s %s\n", rel, first)
}

func (s *streamWriter) sendFile(rel, abs string, info os.FileInfo) error {
	size := info.Size()
	if err := s.writeLine("F %s %d %o %d\n", rel, size, info.Mode().Perm(), info.ModTime().UnixNano()); err != nil {
		return err
	}
	f, err := os.Open(abs)
	if err != nil {
		return err
	}
	n, err := io.Copy(s.w, f)
	_ = f.Close()
	if err != nil {
		return err
	}
	if n != size {
		return fmt.Errorf("commands: sync: %s: short read (%d of %d)", rel, n, size)
	}
	if err := s.w.Flush(); err != nil {
		return err
	}
	s.files++
	s.bytes += size
	return nil
}

// walkSync streams the tree at root (a file or directory) onto w.
func walkSync(root string, w *bufio.Writer) (*streamWriter, error) {
	s := &streamWriter{w: w, inodes: map[uint64]string{}, skippedM: map[os.FileMode]int{}}
	info, err := os.Stat(root)
	if err != nil {
		return nil, err
	}
	emit := func(rel, abs string, info os.FileInfo) error {
		if rel == "." {
			rel = ""
		}
		mode := info.Mode()
		switch {
		case mode.IsDir():
			if rel == "" {
				return nil
			}
			return s.sendDir(rel, mode)
		case mode&os.ModeSymlink != 0:
			target, err := os.Readlink(abs)
			if err != nil {
				return err
			}
			return s.sendSymlink(rel, target)
		case mode.IsRegular():
			// Hard-link dedupe by allocated inode (dev+ino) like -H.
			if ino, ok := inodeKey(info); ok {
				if first, seen := s.inodes[ino]; seen {
					return s.sendHardlink(rel, first)
				}
				s.inodes[ino] = rel
			}
			return s.sendFile(rel, abs, info)
		default:
			s.skipped++
			s.skippedM[mode&fs.ModeType]++
			return nil
		}
	}
	if info.IsDir() {
		err = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			rel, err := filepath.Rel(root, path)
			if err != nil {
				return err
			}
			info, err := d.Info()
			if err != nil {
				return err
			}
			return emit(rel, path, info)
		})
		if err != nil {
			return nil, err
		}
	} else {
		rel := filepath.Base(root)
		if err := emit(rel, root, info); err != nil {
			return nil, err
		}
	}
	if _, err := w.WriteString("E\n"); err != nil {
		return nil, err
	}
	if err := w.Flush(); err != nil {
		return nil, err
	}
	return s, nil
}

// SyncReceive implements _sync-receive: materialize the streamed tree at
// dest on this box under the armed transaction's context.
func SyncReceive(dest string, stdin io.Reader, stdout, stderr io.Writer) int {
	return syncReceive(dest, stdin, stdout, stderr)
}

func syncReceive(dest string, stdin io.Reader, stdout, stderr io.Writer) int {
	if dest == "" {
		return requireFail(stderr, "usage: sync-models <local-model-dir>")
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	_ = tr
	if dest == "" || strings.ContainsAny(dest, "\x00\n") {
		_, _ = fmt.Fprintf(stderr, "commands: sync-receive: invalid destination %q\n", dest)
		return 1
	}
	info, err := os.Lstat(dest)
	if err == nil && !info.IsDir() {
		_, _ = fmt.Fprintf(stderr, "commands: sync-receive: not a directory: %s\n", dest)
		return 1
	}
	if err := os.MkdirAll(dest, 0o755); err != nil {
		_, _ = fmt.Fprintf(stderr, "commands: sync-receive: mkdir %s: %v\n", dest, err)
		return 1
	}
	reader := bufio.NewReader(stdin)
	for {
		line, err := reader.ReadString('\n')
		line = strings.TrimSuffix(line, "\n")
		if err != nil && line == "" {
			_, _ = fmt.Fprintf(stderr, "commands: sync-receive: truncated stream\n")
			return 1
		}
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		switch fields[0] {
		case "E":
			_ = stdout
			return 0
		case "D":
			if len(fields) != 3 {
				return badFrame(stderr, line)
			}
			path := filepath.Join(dest, filepath.FromSlash(fields[1]))
			mode, _ := strconv.ParseUint(fields[2], 8, 32)
			if err := os.MkdirAll(path, 0o755); err != nil {
				_, _ = fmt.Fprintf(stderr, "commands: sync-receive: mkdir %s: %v\n", path, err)
				return 1
			}
			if err := os.Chmod(path, os.FileMode(mode)); err != nil {
				_, _ = fmt.Fprintf(stderr, "commands: sync-receive: chmod %s: %v\n", path, err)
				return 1
			}
		case "L":
			if len(fields) != 3 {
				return badFrame(stderr, line)
			}
			size, err := strconv.Atoi(fields[2])
			if err != nil {
				return badFrame(stderr, line)
			}
			target := make([]byte, size)
			if _, err := io.ReadFull(reader, target); err != nil {
				_, _ = fmt.Fprintf(stderr, "commands: sync-receive: truncated link %s\n", fields[1])
				return 1
			}
			path := filepath.Join(dest, filepath.FromSlash(fields[1]))
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				_, _ = fmt.Fprintf(stderr, "commands: sync-receive: parents %s: %v\n", path, err)
				return 1
			}
			_ = os.Remove(path)
			if err := os.Symlink(string(target), path); err != nil {
				_, _ = fmt.Fprintf(stderr, "commands: sync-receive: symlink %s: %v\n", path, err)
				return 1
			}
		case "H":
			if len(fields) != 3 {
				return badFrame(stderr, line)
			}
			path := filepath.Join(dest, filepath.FromSlash(fields[1]))
			first := filepath.Join(dest, filepath.FromSlash(fields[2]))
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				_, _ = fmt.Fprintf(stderr, "commands: sync-receive: parents %s: %v\n", path, err)
				return 1
			}
			_ = os.Remove(path)
			if err := os.Link(first, path); err != nil {
				_, _ = fmt.Fprintf(stderr, "commands: sync-receive: hardlink %s: %v\n", path, err)
				return 1
			}
		case "F":
			if len(fields) != 5 {
				return badFrame(stderr, line)
			}
			size, err := strconv.ParseInt(fields[2], 10, 64)
			if err != nil || size < 0 {
				return badFrame(stderr, line)
			}
			mode, _ := strconv.ParseUint(fields[3], 8, 32)
			mtime, _ := strconv.ParseInt(fields[4], 10, 64)
			path := filepath.Join(dest, filepath.FromSlash(fields[1]))
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				_, _ = fmt.Fprintf(stderr, "commands: sync-receive: parents %s: %v\n", path, err)
				return 1
			}
			n, err := writeFileBytes(path, reader, size, os.FileMode(mode), mtime)
			if err != nil {
				_, _ = fmt.Fprintf(stderr, "commands: sync-receive: write %s: %v\n", path, err)
				return 1
			}
			_ = n
		default:
			return badFrame(stderr, line)
		}
	}
}

func badFrame(stderr io.Writer, line string) int {
	_, _ = fmt.Fprintf(stderr, "commands: sync-receive: bad frame %q\n", line)
	return 1
}

// writeFileBytes writes exactly n bytes from src to path with mode and
// mtime (in-place update, mirroring rsync's --inplace).
func writeFileBytes(path string, src io.Reader, n int64, mode os.FileMode, mtime int64) (int64, error) {
	tmp := path + ".partial"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return 0, err
	}
	written, copyErr := io.CopyN(f, src, n)
	if copyErr != nil {
		_ = f.Close()
		return written, copyErr
	}
	if written != n {
		_ = f.Close()
		return written, errors.New("short write")
	}
	if err := f.Close(); err != nil {
		return written, err
	}
	if err := os.Chmod(tmp, mode); err != nil {
		return written, err
	}
	if err := os.Chtimes(tmp, timeFromNano(mtime), timeFromNano(mtime)); err != nil {
		return written, err
	}
	// Promote the partial file (rsync --inplace keeps a stable path;
	// rename is the atomic equivalent).
	if err := os.Rename(tmp, path); err != nil {
		return written, err
	}
	return written, nil
}

// syncCopyPeer streams src to target's _sync-receive under the staged
// binary (a seam so tests substitute a fake; the default is syncCopy).
var syncCopyPeer = func(target, src, destParent string, tr *tx.Tx, stderr io.Writer) error {
	return syncCopy(target, src, destParent, tr, stderr)
}

// syncCopy streams src to target's _sync-receive under the staged binary,
// reporting byte progress on stderr.
func syncCopy(target, src, destParent string, tr *tx.Tx, stderr io.Writer) error {
	dgxPath := peerStaged[target]
	if dgxPath == "" {
		return fmt.Errorf("commands: sync-models: peer %s not prepared", target)
	}
	dest := filepath.Join(destParent, filepath.Base(src))
	pr, pw := io.Pipe()
	writeErr := &pipeErr{}
	go func() {
		w := bufio.NewWriter(pw)
		s, err := walkSync(src, w)
		if err != nil {
			writeErr.err = err
			_ = pw.CloseWithError(err)
			return
		}
		writeErr.summary = s
		_ = pw.Close()
	}()
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	code, err := peerRunBinary(target, tr.RunID, base, pr, io.Discard, nil, dgxPath, "_sync-receive", dest)
	if err != nil {
		_ = pr.CloseWithError(err)
		return fmt.Errorf("commands: sync-models: peer %s: %w", target, err)
	}
	if code != 0 {
		return fmt.Errorf("commands: sync-models: peer %s: _sync-receive exit %d", target, code)
	}
	if writeErr.err != nil {
		return fmt.Errorf("commands: sync-models: stream %s: %w", src, writeErr.err)
	}
	s := writeErr.summary
	_, _ = fmt.Fprintf(stderr, "  %d files, %d bytes\n", s.files, s.bytes)
	return nil
}

type pipeErr struct {
	err     error
	summary *streamWriter
}

// inodeKey returns the allocated-inode identity for hard-link dedupe
// (dev+ino, the -H key). Platforms without Sys() inodes skip dedupe.
func inodeKey(info os.FileInfo) (uint64, bool) {
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok || st.Nlink < 2 || st.Ino == 0 {
		return 0, false
	}
	return uint64(st.Ino) + (uint64(st.Dev) << 32), true
}

func timeFromNano(n int64) time.Time { return time.Unix(0, n) }
