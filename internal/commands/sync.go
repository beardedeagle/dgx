package commands

import (
	"bufio"
	"crypto/rand"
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
// In QD, QL, QF and QH, paths are Go-quoted strings. This preserves names
// with whitespace and line breaks. The receiver also reads the original
// frames and confines every filesystem operation to the destination root.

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

func checkSyncRel(rel string) error {
	if !filepath.IsLocal(rel) || rel == "." || strings.ContainsRune(rel, '\x00') {
		return fmt.Errorf("commands: sync: invalid path %q", rel)
	}
	for _, part := range strings.Split(rel, "/") {
		if part == ".." {
			return fmt.Errorf("commands: sync: invalid path %q", rel)
		}
	}
	return nil
}

func (s *streamWriter) sendDir(rel string, info os.FileInfo) error {
	if err := checkSyncRel(rel); err != nil {
		return err
	}
	return s.writeLine("QD %q %o %d\n", rel, info.Mode().Perm(), info.ModTime().UnixNano())
}

func (s *streamWriter) sendSymlink(rel, target string) error {
	if err := checkSyncRel(rel); err != nil {
		return err
	}
	if err := s.writeLine("QL %q %d\n", rel, len(target)); err != nil {
		return err
	}
	if _, err := s.w.WriteString(target); err != nil {
		return err
	}
	return s.w.Flush()
}

func (s *streamWriter) sendHardlink(rel, first string) error {
	if err := checkSyncRel(rel); err != nil {
		return err
	}
	if err := checkSyncRel(first); err != nil {
		return err
	}
	return s.writeLine("QH %q %q\n", rel, first)
}

func (s *streamWriter) sendFile(rel, abs string, info os.FileInfo) error {
	if err := checkSyncRel(rel); err != nil {
		return err
	}
	size := info.Size()
	if err := s.writeLine("QF %q %d %o %d\n", rel, size, info.Mode().Perm(), info.ModTime().UnixNano()); err != nil {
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
			return s.sendDir(rel, info)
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
	root, err := os.OpenRoot(dest)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "commands: sync-receive: open %s: %v\n", dest, err)
		return 1
	}
	defer func() { _ = root.Close() }()
	if err := receiveSyncTree(root, stdin); err != nil {
		_, _ = fmt.Fprintf(stderr, "commands: sync-receive: %v\n", err)
		return 1
	}
	return 0
}

func syncQuotedPath(text string) (string, string, error) {
	quoted, err := strconv.QuotedPrefix(text)
	if err != nil || !strings.HasPrefix(quoted, `"`) {
		return "", "", fmt.Errorf("malformed quoted path")
	}
	path, err := strconv.Unquote(quoted)
	return path, text[len(quoted):], err
}

func receiveSyncTree(root *os.Root, stdin io.Reader) error {
	type directory struct {
		path string
		mode os.FileMode
		time time.Time
	}
	var directories []directory
	reader := bufio.NewReaderSize(stdin, 64<<10)
	for {
		line, err := reader.ReadSlice('\n')
		if err != nil {
			return fmt.Errorf("read stream header: %w", err)
		}
		header := string(line[:len(line)-1])
		if header == "E" {
			for i := len(directories) - 1; i >= 0; i-- {
				dir := directories[i]
				if err := root.Chmod(dir.path, dir.mode); err != nil {
					return err
				}
				if !dir.time.IsZero() {
					if err := root.Chtimes(dir.path, dir.time, dir.time); err != nil {
						return err
					}
				}
			}
			return nil
		}
		op, rest, _ := strings.Cut(header, " ")
		path, fields, err := syncFramePath(op, rest)
		if err != nil {
			return fmt.Errorf("bad frame %q: %w", header, err)
		}
		if err := checkSyncRel(path); err != nil {
			return err
		}
		if err := root.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			return err
		}
		switch strings.TrimPrefix(op, "Q") {
		case "D":
			mode, err := strconv.ParseUint(fields[0], 8, 9)
			if err != nil {
				return fmt.Errorf("bad frame %q: %w", header, err)
			}
			dir := directory{path: path, mode: os.FileMode(mode)}
			if len(fields) == 2 {
				stamp, err := strconv.ParseInt(fields[1], 10, 64)
				if err != nil {
					return fmt.Errorf("bad frame %q: %w", header, err)
				}
				dir.time = timeFromNano(stamp)
			}
			if err := root.MkdirAll(path, 0o755); err != nil {
				return err
			}
			directories = append(directories, dir)
		case "L", "H":
			target := fields[0]
			if op == "L" || op == "QL" {
				size, err := strconv.Atoi(target)
				if err != nil || size < 1 || size > 65536 {
					return fmt.Errorf("bad frame %q: invalid link size", header)
				}
				raw := make([]byte, size)
				if _, err := io.ReadFull(reader, raw); err != nil {
					return fmt.Errorf("read link %q: %w", path, err)
				}
				target = string(raw)
				if err := replaceSyncLink(root, path, target, false); err != nil {
					return err
				}
			} else if err := replaceSyncLink(root, path, target, true); err != nil {
				return err
			}
		case "F":
			size, sizeErr := strconv.ParseInt(fields[0], 10, 64)
			mode, modeErr := strconv.ParseUint(fields[1], 8, 9)
			mtime, timeErr := strconv.ParseInt(fields[2], 10, 64)
			if sizeErr != nil || size < 0 || modeErr != nil || timeErr != nil {
				return fmt.Errorf("bad frame %q: invalid file metadata", header)
			}
			if err := writeFileBytes(root, path, reader, size, os.FileMode(mode), mtime); err != nil {
				return fmt.Errorf("write %q: %w", path, err)
			}
		}
	}
}

func syncFramePath(op, text string) (string, []string, error) {
	var count int
	switch op {
	case "D", "L", "QL", "H", "QH":
		count = 1
	case "QD":
		count = 2
	case "F", "QF":
		count = 3
	default:
		return "", nil, fmt.Errorf("unknown operation")
	}
	if strings.HasPrefix(op, "Q") {
		path, rest, err := syncQuotedPath(text)
		if err != nil || !strings.HasPrefix(rest, " ") {
			return "", nil, fmt.Errorf("missing path or metadata")
		}
		if op == "QH" {
			target, tail, err := syncQuotedPath(rest[1:])
			if err != nil || tail != "" {
				return "", nil, fmt.Errorf("invalid hard link target")
			}
			return path, []string{target}, nil
		}
		fields := strings.Fields(rest)
		if len(fields) != count {
			return "", nil, fmt.Errorf("invalid metadata")
		}
		return path, fields, nil
	}
	fields := make([]string, count)
	for i := count - 1; i >= 0; i-- {
		sep := strings.LastIndexByte(text, ' ')
		if sep < 1 {
			return "", nil, fmt.Errorf("missing path or metadata")
		}
		text, fields[i] = text[:sep], text[sep+1:]
	}
	return text, fields, nil
}

func replaceSyncLink(root *os.Root, path, target string, hard bool) error {
	tmp := filepath.Join(filepath.Dir(path), ".dgx-sync-"+rand.Text())
	if hard {
		if err := checkSyncRel(target); err != nil {
			return err
		}
		if err := root.Link(target, tmp); err != nil {
			return err
		}
	} else if err := root.Symlink(target, tmp); err != nil {
		return err
	}
	defer func() { _ = root.Remove(tmp) }()
	return root.Rename(tmp, path)
}

// writeFileBytes promotes a complete transfer from an exclusively created
// file so a partial transfer cannot truncate the existing destination.
func writeFileBytes(root *os.Root, path string, src io.Reader, n int64, mode os.FileMode, mtime int64) error {
	tmp := filepath.Join(filepath.Dir(path), ".dgx-sync-"+rand.Text())
	f, err := root.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	defer func() { _ = root.Remove(tmp) }()
	if _, err := io.CopyN(f, src, n); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Chmod(mode); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := root.Chtimes(tmp, timeFromNano(mtime), timeFromNano(mtime)); err != nil {
		return err
	}
	return root.Rename(tmp, path)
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
	defer func() { _ = pr.Close() }()
	result := make(chan pipeErr, 1)
	go func() {
		w := bufio.NewWriter(pw)
		s, err := walkSync(src, w)
		_ = pw.CloseWithError(err)
		result <- pipeErr{err: err, summary: s}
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
	_ = pr.Close()
	writeErr := <-result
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
