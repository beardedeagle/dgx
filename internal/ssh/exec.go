package ssh

import (
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
)

// Run executes ssh with args and returns the process exit code.
// The lock-FD discipline is structural: Go's exec never inherits unnamed
// file descriptors (ExtraFiles is nil by default), which is exactly the
// lock-FD rule the original shell tool enforces around ssh(). Leaking the mutation-lock
// descriptor into a long-lived ssh child would pin the lock in the child
// and block recovery, so Run never passes ExtraFiles or any stray fd.
//
// Args: args is the ssh argument list excluding ssh itself (build it with
// BaseArgs and append host plus remote command); stdin is the child's
// input (nil means no input, so the child reads from /dev/null); stdout and
// stderr are the child's output (nil means inherit the process streams).
//
// Returns: the ssh exit code with a nil error when the process ran
// (including non-zero exits), or -1 with an error when the process could
// not be started or args are invalid. Non-zero shell exits are data, not
// Go errors.
func Run(args []string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	if len(args) == 0 {
		return -1, fmt.Errorf("ssh: run: empty arguments")
	}
	for _, arg := range args {
		if strings.ContainsRune(arg, '\x00') {
			return -1, fmt.Errorf("ssh: run: argument contains NUL byte")
		}
	}
	// Literal "ssh": only this file invokes the binary, so no shared const.
	cmd := exec.Command("ssh", args...)
	if stdin != nil {
		cmd.Stdin = stdin
	}
	// Nil stdout/stderr inherit so interactive output stays visible; the
	// child writes directly to the parent's streams with no copy.
	if stdout != nil {
		cmd.Stdout = stdout
	} else {
		cmd.Stdout = os.Stdout
	}
	if stderr != nil {
		cmd.Stderr = stderr
	} else {
		cmd.Stderr = os.Stderr
	}
	// ExtraFiles stays nil by default, so the child sees only fds 0-2.
	if err := cmd.Run(); err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			return exitErr.ExitCode(), nil
		}
		return -1, fmt.Errorf("ssh: run: exec ssh: %w", err)
	}
	return 0, nil
}
