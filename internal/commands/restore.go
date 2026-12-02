package commands

import (
	"fmt"
	"io"

	"github.com/beardedeagle/dgx/internal/tx"
)

// RestoreSnapshot implements the internal `_restore-snapshot` command: the
// rollback inverse target that re-applies one snapshot without arming a
// transaction. Rollback replays journal entries through fresh shells, and
// the inverse is a self-exec of the binary (no shell helper), so the
// restore has no implicit transaction or lock semantics. It never arms,
// which is why dispatch also lists it among the tail opt-outs.
//
// Args: args are [runDir, name] (both required); stderr receives errors.
//
// Returns: 0 on success; 1 otherwise.
func RestoreSnapshot(args []string, stderr io.Writer) int {
	if len(args) != 2 {
		writefStderr(stderr, "dgx: _restore-snapshot: usage: _restore-snapshot <runDir> <name>\n")
		return 1
	}
	tr := &tx.Tx{RunDir: args[0]}
	if err := tr.Restore(args[1]); err != nil {
		writefStderr(stderr, "dgx: _restore-snapshot: %s\n", err.Error())
		return 1
	}
	return 0
}

func writefStderr(w io.Writer, format string, args ...any) {
	_, _ = fmt.Fprintf(w, format, args...)
}
