// Package tx implements the original implementation's transaction model for the port.
//
// A transaction is a run: a 32-hex-character run id, a run directory
// ($LOG_DIR/run-$RUN_ID), a mutation lock ($LOG_DIR/mutation.lock) held as a
// file descriptor across the whole run, a decision record
// ($LOG_DIR/decision-$RUN_ID), an active-run pointer ($LOG_DIR/active) and a
// journal of inverse shell snippets that are replayed in reverse order on
// abort. Publication is atomic (see internal/atomic) and recovery is gated
// by the same marker files the original implementation uses: rolled-back, undone-N, prepared.
//
// The lock descriptor is never inherited by child processes: Go's os/exec
// closes unspecified file descriptors in the child, which is exactly the
// discipline the original implementation enforces by closing the FD before ssh.
package tx

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"

	"github.com/beardedeagle/dgx/internal/atomic"
)

// IDLen is the run id length in characters (the original implementation uses 32 hex chars).
const IDLen = 32

var runIDPattern = regexp.MustCompile(`^[a-f0-9]{32}$`)

// InvokeFile is the binary name used in user-facing messages.
const InvokeFile = "dgx"

// Decision is the decision record state for a run.
type Decision string

const (
	// DecisionPending is a fresh run; nothing has been accepted yet.
	DecisionPending Decision = "pending"
	// DecisionAccepted means the run was accepted (published).
	DecisionAccepted Decision = "accepted"
	// DecisionAbort means the run was aborted and (ideally) rolled back.
	DecisionAbort Decision = "abort"
)

// newID generates a fresh 32-hex-character run id.
func newID() (string, error) {
	buf := make([]byte, 16)
	if _, err := rand.Read(buf); err != nil {
		return "", fmt.Errorf("tx: generate run id: %w", err)
	}
	return hex.EncodeToString(buf), nil
}

// ValidRunID reports whether s is a syntactically valid run id.
func ValidRunID(s string) bool { return runIDPattern.MatchString(s) }

// LogDirFor returns the transaction log directory for a home directory.
func LogDirFor(home string) string { return filepath.Join(home, ".spark-pair-logs") }

// held is the process-level transaction holder (one lock per process).
// Not safe for concurrent use; the CLI is single-threaded.
var held *Tx

// Tx is the per-invocation transaction context. A single Tx may hold the
// mutation lock for a log directory; a second acquire in the same process
// returns the held Tx, mirroring RUN_LOCK_FD already being set.
type Tx struct {
	LogDir  string
	RunID   string
	RunDir  string
	LogFile string // recovery log the original implementation records in its error messages

	Decision  Decision
	Finalized bool

	// mu serializes Decision/inverses between the handler goroutine and the
	// signal goroutine (interrupt rollback races the command body).
	mu       sync.RWMutex
	lock     *os.File
	inverses []string
}

// IsAborted reports whether the run has been aborted (interrupt rollback
// wins over any later publication).
func (t *Tx) IsAborted() bool {
	if t == nil {
		return false
	}
	t.mu.RLock()
	defer t.mu.RUnlock()
	return t.Decision == DecisionAbort
}

// releaseLock releases the process-level lock and forgets the holder.
func (t *Tx) releaseLock() error {
	if t == nil || t.lock == nil {
		return nil
	}
	if err := syscall.Flock(int(t.lock.Fd()), syscall.LOCK_UN); err != nil {
		_ = t.lock.Close()
		t.lock = nil
		if held == t {
			held = nil
		}
		return fmt.Errorf("tx: release mutation lock: %w", err)
	}
	if err := t.lock.Close(); err != nil {
		t.lock = nil
		if held == t {
			held = nil
		}
		return fmt.Errorf("tx: close mutation lock: %w", err)
	}
	t.lock = nil
	if held == t {
		held = nil
	}
	return nil
}

// Release unlocks and forgets the Tx. Idempotent.
func (t *Tx) Release() {
	if t == nil {
		return
	}
	_ = t.releaseLock()
}

// ErrLocked is returned when another process holds the mutation lock.
var errLocked = errors.New("another mutating invocation is running")

// acquireLock opens $logDir/mutation.lock and applies flock -n.
func acquireLock(logDir string) (*os.File, error) {
	if err := os.MkdirAll(logDir, 0o700); err != nil {
		return nil, fmt.Errorf("tx: create log directory %s: %w", logDir, err)
	}
	f, err := os.OpenFile(filepath.Join(logDir, "mutation.lock"), os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return nil, fmt.Errorf("tx: open mutation lock: %w", err)
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		return nil, errLocked
	}
	return f, nil
}

// activeRun reads the active-run pointer, or "" when absent.
func activeRun(logDir string) (string, error) {
	raw, err := os.ReadFile(filepath.Join(logDir, "active"))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", nil
		}
		return "", fmt.Errorf("tx: read active run pointer: %w", err)
	}
	return strings.TrimSuffix(string(raw), "\n"), nil
}

// writeActive records the active-run pointer.
func writeActive(logDir, runID string) error {
	return recordFile(filepath.Join(logDir, "active"), runID)
}

// clearActive removes the active-run pointer when it points at runID.
func clearActive(logDir, runID string) error {
	active, err := activeRun(logDir)
	if err != nil {
		return err
	}
	if active != runID {
		return nil
	}
	if err := os.Remove(filepath.Join(logDir, "active")); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("tx: remove active run pointer: %w", err)
	}
	return nil
}

// DecisionRecord reads the decision record for runID from logDir. It reads
// DecisionPending when the record does not exist yet.
//
// As in the original implementation's run_decision, an accepted run directory (or a committed
// marker in the run directory) forces the decision to accepted; an abort
// record alongside either is contradictory and an error.
//
// Args: logDir is the transaction log directory; runID is the run id.
//
// Returns: the decision, whether a record was found, or an error.
func DecisionRecord(logDir, runID string) (Decision, bool, error) {
	decision := DecisionPending
	found := false
	raw, err := os.ReadFile(filepath.Join(logDir, "decision-"+runID))
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return "", false, fmt.Errorf("tx: read decision record for %s: %w", runID, err)
		}
	} else {
		found = true
		line := strings.TrimSuffix(string(raw), "\n")
		switch line {
		case runID + " pending":
			decision = DecisionPending
		case runID + " accepted":
			decision = DecisionAccepted
		case runID + " accepted done":
			decision = DecisionAccepted
		case runID + " abort":
			decision = DecisionAbort
		default:
			return "", false, fmt.Errorf("tx: invalid decision record for run %s", runID)
		}
	}
	if dir, err := os.Stat(filepath.Join(logDir, "accepted-"+runID)); err == nil && dir.IsDir() {
		return acceptedOverride(decision, runID)
	}
	if info, err := os.Stat(filepath.Join(logDir, "run-"+runID, "committed")); err == nil && info.Mode().IsRegular() {
		return acceptedOverride(decision, runID)
	}
	return decision, found, nil
}

// acceptedOverride applies the run_decision accepted-directory rule.
func acceptedOverride(decision Decision, runID string) (Decision, bool, error) {
	if decision == DecisionAbort {
		return "", false, fmt.Errorf("tx: contradictory decision for run %s", runID)
	}
	return DecisionAccepted, true, nil
}

// finalizedFor returns whether the record marks the run finalized.
func finalizedFor(logDir, runID string) bool {
	raw, err := os.ReadFile(filepath.Join(logDir, "decision-"+runID))
	if err != nil {
		return false
	}
	return strings.TrimSuffix(string(raw), "\n") == runID+" accepted done"
}

// recordFile writes record atomically into a path.
func recordFile(path, record string) error {
	return atomic.Publish(path, []byte(record+"\n"), "")
}

// recordDecision writes the decision record atomically (the original implementation's
// run_record). The record carries the run id prefix, exactly like the original implementation.
func recordDecision(logDir, runID, record string) error {
	return recordFile(filepath.Join(logDir, "decision-"+runID), record)
}

// Arm arms a fresh transaction for the given run id (empty selects a new one
// on disk). It mirrors arm_transaction: create the run directory, acquire the
// lock, validate the decision record, persist the pending decision. Only one
// transaction may be held per process; re-entering arms returns the held Tx.
//
// Args: logDir is the transaction log directory; runID is the run id (or
// empty to generate one).
//
// Returns: the armed Tx, or an error naming the failure.
func Arm(logDir, runID string) (*Tx, error) {
	if runID == "" {
		id, err := newID()
		if err != nil {
			return nil, err
		}
		runID = id
	}
	if !ValidRunID(runID) {
		return nil, fmt.Errorf("tx: invalid run id %q", runID)
	}
	if held != nil {
		if held.LogDir == logDir {
			return held, nil
		}
		return nil, fmt.Errorf("tx: a transaction is already held for %s", held.LogDir)
	}

	f, err := acquireLock(logDir)
	if err != nil {
		if errors.Is(err, errLocked) {
			active, _ := activeRun(logDir)
			return nil, fmt.Errorf("tx: %s; pending run: %s", err, active)
		}
		return nil, err
	}
	t := &Tx{LogDir: logDir, RunID: runID, LogFile: filepath.Join(logDir, "recovery-"+runID+".log"), lock: f}

	t.Finalized = finalizedFor(logDir, runID)
	t.Decision, _, err = DecisionRecord(logDir, runID)
	if err != nil {
		_ = t.releaseLock()
		return nil, err
	}

	active, err := activeRun(logDir)
	if err != nil {
		_ = t.releaseLock()
		return nil, err
	}
	if active != "" && active != runID {
		_ = t.releaseLock()
		return nil, fmt.Errorf(
			"tx: run %s requires recovery: %s recover %s (%s/run-%s)",
			active, InvokeFile, active, logDir, active)
	}
	if t.Decision == DecisionAbort {
		_ = t.releaseLock()
		return nil, fmt.Errorf("tx: run %s is already aborted", runID)
	}
	if t.Decision == DecisionAccepted {
		_ = t.releaseLock()
		return nil, fmt.Errorf("tx: run %s is already accepted", runID)
	}

	dir := filepath.Join(logDir, "run-"+runID)
	info, err := os.Lstat(dir)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			_ = t.releaseLock()
			return nil, fmt.Errorf("tx: stat run directory %s: %w", dir, err)
		}
		if err := os.Mkdir(dir, 0o700); err != nil {
			_ = t.releaseLock()
			return nil, fmt.Errorf("tx: create run directory %s: %w", dir, err)
		}
	} else {
		if info.Mode()&os.ModeSymlink != 0 {
			_ = t.releaseLock()
			return nil, fmt.Errorf("tx: snapshot directory %s is a symlink", dir)
		}
		if !info.IsDir() {
			_ = t.releaseLock()
			return nil, fmt.Errorf("tx: run path %s is not a directory", dir)
		}
	}
	t.RunDir = dir

	if _, err := os.Stat(filepath.Join(t.RunDir, "rolled-back")); err == nil {
		_ = t.releaseLock()
		return nil, fmt.Errorf("tx: run %s was already rolled back", runID)
	}
	if _, err := os.Stat(filepath.Join(t.RunDir, "prepared")); err == nil {
		_ = t.releaseLock()
		return nil, fmt.Errorf("tx: run %s is awaiting its final decision", runID)
	}
	loaded, err := loadJournal(filepath.Join(t.RunDir, "journal"))
	if err != nil {
		_ = t.releaseLock()
		return nil, err
	}
	t.inverses = loaded

	if err := writeActive(logDir, runID); err != nil {
		_ = t.releaseLock()
		return nil, err
	}
	if err := recordDecision(logDir, runID, runID+" pending"); err != nil {
		_ = t.releaseLock()
		return nil, err
	}

	held = t
	return t, nil
}

// Load replays a persisted transaction without arming a new one. It is used
// by the recovery path. The mutation lock is still acquired.
func Load(logDir, runID string) (*Tx, error) {
	if !ValidRunID(runID) {
		return nil, fmt.Errorf("tx: invalid run id %q", runID)
	}
	if held != nil {
		if held.LogDir == logDir {
			return held, nil
		}
		return nil, fmt.Errorf("tx: a transaction is already held for %s", held.LogDir)
	}
	f, err := acquireLock(logDir)
	if err != nil {
		if errors.Is(err, errLocked) {
			active, _ := activeRun(logDir)
			return nil, fmt.Errorf("tx: %s; pending run: %s", err, active)
		}
		return nil, err
	}
	t := &Tx{LogDir: logDir, RunID: runID, LogFile: filepath.Join(logDir, "recovery-"+runID+".log"), lock: f}

	t.Finalized = finalizedFor(logDir, runID)
	t.Decision, _, err = DecisionRecord(logDir, runID)
	if err != nil {
		_ = t.releaseLock()
		return nil, err
	}

	// Mirrors mutation_lock: a run other than the active one must be recovered
	// first (accepted runs are exempt, as in the original implementation).
	active, err := activeRun(logDir)
	if err != nil {
		_ = t.releaseLock()
		return nil, err
	}
	if active != "" && active != runID && t.Decision != DecisionAccepted {
		_ = t.releaseLock()
		return nil, fmt.Errorf(
			"tx: run %s requires recovery: %s recover %s (%s/run-%s)",
			active, InvokeFile, active, logDir, active)
	}

	dir := filepath.Join(logDir, "run-"+runID)
	if _, err := os.Stat(filepath.Join(logDir, "accepted-"+runID)); err == nil {
		dir = filepath.Join(logDir, "accepted-"+runID)
	}
	info, err := os.Lstat(dir)
	if err != nil {
		_ = t.releaseLock()
		return nil, fmt.Errorf("tx: run directory %s not found", dir)
	}
	if info.Mode()&os.ModeSymlink != 0 {
		_ = t.releaseLock()
		return nil, fmt.Errorf("tx: run directory %s is a symlink", dir)
	}
	t.RunDir = dir
	loaded, err := loadJournal(filepath.Join(dir, "journal"))
	if err != nil {
		_ = t.releaseLock()
		return nil, err
	}
	t.inverses = loaded
	t.LogFile = filepath.Join(logDir, "recovery-"+runID+".log")
	held = t
	return t, nil
}

// SourceContext returns the recorded context content.
func (t *Tx) SourceContext() []byte {
	if t == nil {
		return []byte{}
	}
	raw, err := os.ReadFile(filepath.Join(t.RunDir, "context"))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return []byte{}
		}
		return []byte{}
	}
	return raw
}

// saveContext persists the run's context before the journal is appended.
func (t *Tx) saveContext() error {
	content := t.contextLines()
	tmp, err := os.CreateTemp(t.RunDir, ".context.new.*")
	if err != nil {
		return fmt.Errorf("tx: create context temp file: %w", err)
	}
	name := tmp.Name()
	defer func() { _ = os.Remove(name) }()
	if err := os.Chmod(name, 0o600); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("tx: chmod context temp file: %w", err)
	}
	if _, err := tmp.WriteString(content); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("tx: write context: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("tx: fsync context: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("tx: close context: %w", err)
	}
	if err := os.Rename(name, filepath.Join(t.RunDir, "context")); err != nil {
		return fmt.Errorf("tx: rename context: %w", err)
	}
	return syncDirForPublish(t.RunDir)
}

// contextLines renders the recorded context in the original implementation's declare -p
// format, ready to be included in the replay script. Variables the original implementation's
// run_context carries beyond these (netplan paths, state paths, ...) are
// values only command implementations provide; Tx declares what it knows.
func (t *Tx) contextLines() string {
	var b strings.Builder
	b.WriteString("declare -g RUN_ID=" + bashQuote(t.RunID) + "\n")
	b.WriteString("declare -g RUN_DIR=" + bashQuote(t.RunDir) + "\n")
	b.WriteString("declare -g LOG_DIR=" + bashQuote(t.LogDir) + "\n")
	return b.String()
}

// syncDirForPublish fsyncs a directory so a rename into it is durable.
func syncDirForPublish(dir string) error {
	f, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("tx: open context parent directory: %w", err)
	}
	defer func() { _ = f.Close() }()
	if err := f.Sync(); err != nil {
		return fmt.Errorf("tx: fsync context parent directory: %w", err)
	}
	return nil
}

// Journal appends an inverse shell snippet to the journal. It mirrors the
// original implementation's journal_cmd: persist the context, append to the journal file, then
// record the inverse in memory. An aborted run refuses new inverses so a
// post-abort mutation cannot add work the rollback already passed.
func (t *Tx) Journal(inverse string) error {
	if t == nil {
		return fmt.Errorf("tx: no transaction")
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.Decision == DecisionAbort {
		return fmt.Errorf("tx: run %s is already aborted", t.RunID)
	}
	if err := t.saveContext(); err != nil {
		return err
	}
	f, err := os.OpenFile(filepath.Join(t.RunDir, "journal"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return fmt.Errorf("tx: append journal entry: %w", err)
	}
	defer func() { _ = f.Close() }()
	if _, err := fmt.Fprintf(f, "RB_STACK+=( %s )\n", bashQuote(inverse)); err != nil {
		return fmt.Errorf("tx: append journal entry: %w", err)
	}
	if err := f.Sync(); err != nil {
		return fmt.Errorf("tx: fsync journal: %w", err)
	}
	t.inverses = append(t.inverses, inverse)
	return nil
}

// Accept publishes the run (run-<id> -> accepted-<id>) and writes the
// decision record. It mirrors accept_run.
func (t *Tx) Accept() error {
	if t == nil {
		return fmt.Errorf("tx: no transaction")
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.Decision == DecisionAbort {
		return fmt.Errorf("tx: run %s is already aborted", t.RunID)
	}
	if err := t.saveContext(); err != nil {
		return err
	}
	dir := t.RunDir
	if t.Decision == DecisionPending || (filepath.Base(dir) == "run-"+t.RunID && dir != "") {
		if err := atomic.PublishDir(dir, filepath.Join(t.LogDir, "accepted-"+t.RunID)); err != nil {
			return err
		}
		dir = filepath.Join(t.LogDir, "accepted-"+t.RunID)
	}
	t.RunDir = dir
	t.Decision = DecisionAccepted
	if err := clearActive(t.LogDir, t.RunID); err != nil {
		return err
	}
	if !t.Finalized {
		if err := recordDecision(t.LogDir, t.RunID, t.RunID+" accepted"); err != nil {
			return err
		}
	}
	return nil
}

// CleanupAccepted finishes an accepted run the way transaction_cleanup
// does: record "accepted done", clear the active pointer, and drop the
// run artifacts. It never replays inverses, so it is safe to call on any
// accepted run, including one already finalized.
func (t *Tx) CleanupAccepted() error {
	if t == nil {
		return fmt.Errorf("tx: no transaction")
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.cleanupAcceptedLocked()
}

// cleanupAcceptedLocked is CleanupAccepted with the write lock held.
func (t *Tx) cleanupAcceptedLocked() error {
	if err := recordDecision(t.LogDir, t.RunID, t.RunID+" accepted done"); err != nil {
		return err
	}
	t.Finalized = true
	if err := clearActive(t.LogDir, t.RunID); err != nil {
		return err
	}
	if err := os.RemoveAll(t.RunDir); err != nil {
		return fmt.Errorf("tx: remove accepted run directory %s: %w", t.RunDir, err)
	}
	return nil
}

// Rollback replays the journal in reverse order (fresh bash per inverse),
// writing undone-N and rolled-back markers exactly like the original implementation. It is
// idempotent: a run whose journal is already rolled back returns nil.
//
// Args: logPath is the recovery log the original implementation names in its diagnostics;
// stderr is the diagnostics stream (nil selects os.Stderr).
//
// Returns: nil on success (or when the run was already accepted or rolled
// back); otherwise an error naming the failed undo.
func (t *Tx) Rollback(logPath string, stderr io.Writer) error {
	if stderr == nil {
		stderr = os.Stderr
	}
	if t == nil {
		return fmt.Errorf("tx: no transaction")
	}
	t.mu.RLock()
	accepted := t.Decision == DecisionAccepted
	t.mu.RUnlock()
	if accepted {
		// Accepted work never replays inverses; finishing an accepted
		// run's cleanup is the other half of recovery (transaction_cleanup).
		// Peer commit rounds run separately.
		return t.CleanupAccepted()
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.Decision == DecisionAccepted {
		return t.cleanupAcceptedLocked()
	}
	if err := recordDecision(t.LogDir, t.RunID, t.RunID+" abort"); err != nil {
		return err
	}
	t.Decision = DecisionAbort
	if _, err := os.Stat(filepath.Join(t.RunDir, "rolled-back")); err == nil {
		// Already rolled back.
		if err := clearActive(t.LogDir, t.RunID); err != nil {
			return err
		}
		return nil
	}

	_, _ = fmt.Fprintln(stderr, "")
	_, _ = fmt.Fprintln(stderr, "Failure; rolling back this run's changes (newest first):")
	inverses := t.undoList()
	for i := len(inverses) - 1; i >= 0; i-- {
		if _, err := os.Stat(filepath.Join(t.RunDir, "undone-"+strconv.Itoa(i))); err == nil {
			continue
		}
		_, _ = fmt.Fprintf(stderr, "  undo: %s\n", inverses[i])
		if err := t.runInverse(inverses[i], logPath); err != nil {
			_, _ = fmt.Fprintf(stderr, "  Undo failed; see %s for recovery instructions.\n", logPath)
			_, _ = fmt.Fprintf(stderr, "Rollback incomplete. Snapshots retained at %s. Log: %s\n", t.RunDir, logPath)
			return fmt.Errorf("tx: rollback of run %s failed: %w", t.RunID, err)
		}
		if err := touchMarker(filepath.Join(t.RunDir, "undone-"+strconv.Itoa(i))); err != nil {
			return err
		}
	}
	if err := touchMarker(filepath.Join(t.RunDir, "rolled-back")); err != nil {
		return err
	}
	if err := clearActive(t.LogDir, t.RunID); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stderr, "Rollback complete. Recorded restoration steps succeeded. Log: %s\n", logPath)
	return nil
}

// inverses returns the journal in memory (or loads it from the file).
func (t *Tx) undoList() []string {
	if t == nil {
		return nil
	}
	if t.inverses != nil {
		return t.inverses
	}
	loaded, _ := loadJournal(filepath.Join(t.RunDir, "journal"))
	return loaded
}

// touchMarker creates an empty marker file.
func touchMarker(path string) error {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return fmt.Errorf("tx: create marker %s: %w", path, err)
	}
	return f.Close()
}

// bashQuote quotes a string for inclusion in a bash script (mirrors %q).
func bashQuote(s string) string {
	if s == "" {
		return "''"
	}
	if isSimple(s) {
		return s
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// isSimple reports whether s can be used verbatim in a bash script.
func isSimple(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9',
			r == '_', r == '.', r == '/', r == '-', r == ':', r == '=', r == ',',
			r == '+', r == '%', r == '@':
		default:
			return false
		}
	}
	return true
}

// PublishDir publishes a run directory (accept flow) to the destination.
func PublishDir(src, dst string) error {
	return atomic.PublishDir(src, dst)
}

// HeldTx returns the transaction currently held in this process, or nil.
// It lets the CLI mirror the original implementation's transaction tail after each command
// (transaction_commit) without exposing the internal lock to callers.
func HeldTx() *Tx { return held }
