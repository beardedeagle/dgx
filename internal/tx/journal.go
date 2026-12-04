package tx

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/beardedeagle/dgx/internal/atomic"
)

type undoRecord []string

var undoOperation = regexp.MustCompile(`^[a-z][a-z0-9_]*$`)

func validUndo(record undoRecord) bool {
	if len(record) == 0 || !undoOperation.MatchString(record[0]) {
		return false
	}
	for _, arg := range record[1:] {
		if !utf8.ValidString(arg) || strings.ContainsRune(arg, 0) {
			return false
		}
	}
	return true
}

func loadJournal(path string) ([]undoRecord, error) {
	raw, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("tx: read journal %s: %w", path, err)
	}
	if !utf8.Valid(raw) {
		return nil, fmt.Errorf("tx: journal %s contains invalid UTF-8", path)
	}
	var records []undoRecord
	if err := json.Unmarshal(raw, &records); err != nil {
		return nil, fmt.Errorf("tx: decode journal %s: %w", path, err)
	}
	if len(records) == 0 {
		return nil, fmt.Errorf("tx: empty journal %s", path)
	}
	for i, record := range records {
		if !validUndo(record) {
			return nil, fmt.Errorf("tx: invalid journal record %d in %s", i+1, path)
		}
	}
	return records, nil
}

// Journal durably records an undo operation and its literal arguments before
// the corresponding mutation. Rollback replays records in reverse order.
func (t *Tx) Journal(operation string, args ...string) error {
	if t == nil {
		return errors.New("tx: no transaction")
	}
	record := append(undoRecord{operation}, args...)
	if !validUndo(record) {
		return fmt.Errorf("tx: invalid undo record for %q", operation)
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.Decision != DecisionPending {
		return fmt.Errorf("tx: run %s is %s", t.RunID, t.Decision)
	}
	path := filepath.Join(t.RunDir, "journal")
	records, err := loadJournal(path)
	if err != nil {
		return err
	}
	data, err := json.Marshal(append(records, record))
	if err != nil {
		return fmt.Errorf("tx: encode journal: %w", err)
	}
	// Atomic publication leaves the existing records readable if the process
	// stops while writing the next inverse.
	return atomic.Publish(path, append(data, '\n'), "")
}

func (t *Tx) runInverse(record undoRecord, logPath string) error {
	logFile, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return fmt.Errorf("tx: open recovery log %s: %w", logPath, err)
	}
	defer func() { _ = logFile.Close() }()
	operation := record[0]
	if operation == "restore_snapshot" {
		if len(record) != 3 || !isSnapshotKey(record[1]) || (record[2] != "user" && record[2] != "root") {
			return errors.New("tx: invalid snapshot restoration record")
		}
		if record[2] == "user" || os.Geteuid() == 0 {
			if err := t.Restore(record[1]); err != nil {
				_, logErr := fmt.Fprintln(logFile, err)
				return errors.Join(err, logErr)
			}
			return nil
		}
	}
	self, err := os.Executable()
	if err != nil {
		return fmt.Errorf("tx: find executable for %s: %w", operation, err)
	}
	var cmd *exec.Cmd
	switch operation {
	case "restore_snapshot":
		cmd = exec.Command("sudo", "--", self, "_restore-snapshot", t.RunDir, record[1])
	default:
		cmd = exec.Command(self, slices.Concat([]string{"_undo"}, record)...)
	}
	cmd.Env = append(os.Environ(), "SPARK_RUN_ID="+t.RunID,
		"RUN_ID="+t.RunID, "RUN_DIR="+t.RunDir, "LOG_DIR="+t.LogDir)
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("tx: undo %s: %w", operation, err)
	}
	return nil
}
