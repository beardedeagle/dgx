package commands

import (
	"fmt"
	"io"

	"github.com/beardedeagle/dgx/internal/tx"
)

// RestoreSnapshot implements _restore-snapshot for privileged rollback.
// The parent holds the transaction lock while applying the saved snapshot.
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
