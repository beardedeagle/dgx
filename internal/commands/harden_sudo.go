package commands

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/tx"
)

// Scope passwordless access to the actual caller and the privileged argument
// forms. The subcommands also validate the values before changing any state.
func sparkPairSudoers(uid int) []byte {
	const mtuArgs = `^` + mtuCommand + ` (version( direct)?|(begin|restore|commit) [a-f0-9-]+|apply [a-f0-9-]+ [0-9]+( persist)?)$`
	return fmt.Appendf(nil, "#%d ALL=(root) NOPASSWD: %s %s, %s %s --ownership, %s %s\n",
		uid, installedDGXPath, netResetCommand, installedDGXPath, netResetCommand, installedDGXPath, mtuArgs)
}

// validateSudo mirrors validate_sudo: `sudo -n true` with a `sudo -v`
// fallback, for hosts whose mixed PASSWD/NOPASSWD rules need a password
// for the cache alone. It reports the stderr to forward and the exit
// code like runner.sudoValidate.
func validateSudo(r runner) (stderr string, exitCode int, err error) {
	_, _, code, err := r.localRun("sudo", []string{"-n", "true"}, nil, nil)
	if err == nil && code == 0 {
		return "", 0, nil
	}
	return r.sudoValidate()
}

// HardenSudo installs DGX at its canonical path and enables passwordless sudo
// for its network reset and MTU subcommands. It returns the CLI exit status.
func HardenSudo(stdout, stderr io.Writer) int {
	return hardenSudo(realRunner{}, stdout, stderr)
}

func hardenSudo(r runner, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if serr, code, err := validateSudo(r); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	w := &printer{w: stdout}
	w.Printf("Installing scoped NOPASSWD rules...\n")
	uid := os.Getuid()
	self, err := os.Executable()
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	present, err := installedDGX(r)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if !present {
		if err := checkDGXInstallDirectory(r); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	info, err := r.statPath(sparkSudoersPath, true)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if info.kind != "absent" && info.kind != "file" {
		return requireFail(stderr, "unsafe sudoers path "+sparkSudoersPath)
	}
	policy := sparkPairSudoers(uid)
	stagedPolicy := filepath.Join(tr.RunDir, "sudoers-dgx")
	if err := atomic.Publish(stagedPolicy, policy, ""); err != nil {
		return requireFail(stderr, err.Error())
	}
	// Verify the policy before publishing it, since invalid sudoers could
	// prevent the same process from invoking sudo to recover.
	if _, serr, code, err := r.localRun("sudo", []string{"visudo", "-cf", stagedPolicy}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return requireFail(stderr, "sudoers validation failed")
	}
	install := !present || self != installedDGXPath
	var binary []byte
	if install {
		binary, err = os.ReadFile(self)
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		if present {
			current, err := r.readPath(installedDGXPath, true)
			if err != nil {
				return requireFail(stderr, err.Error())
			}
			install = !bytes.Equal(current, binary)
		}
	}
	if install {
		if _, err := snapshotAndJournal(r, tr, installedDGXPath, true); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	if _, err := snapshotAndJournal(r, tr, sparkSudoersPath, true); err != nil {
		return requireFail(stderr, err.Error())
	}
	if install {
		if err := r.writeTarget(installedDGXPath, binary, 0o755, true); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	if err := r.writeTarget(sparkSudoersPath, policy, 0o440, true); err != nil {
		return requireFail(stderr, err.Error())
	}
	w.Printf("  sudoers drop-in validated (%s)\n", sparkSudoersPath)
	w.Printf("  Passwordless network reset and MTU commands for UID %d via %s.\n", uid, installedDGXPath)
	return 0
}
