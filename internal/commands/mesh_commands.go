package commands

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/beardedeagle/dgx/internal/tx"
)

func meshGuardCall(r runner, input []byte, args ...string) error {
	executable, err := os.Executable()
	if err != nil {
		return err
	}
	out, stderr, code, err := r.localRun("sudo", append([]string{executable, "_mesh-guard"}, args...), nil, input)
	if err != nil || code != 0 {
		return fmt.Errorf("mesh Netplan %s (exit %d): %s %v", args[0], code, trimmedErr(stderr+out), err)
	}
	return nil
}

func meshGuardPending(tr *tx.Tx) (bool, error) {
	if tr == nil || tr.RunDir == "" {
		return false, nil
	}
	raw, err := os.ReadFile(filepath.Join(tr.RunDir, "mesh-netplan"))
	if os.IsNotExist(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if string(raw) != tr.RunID+"\n" {
		return false, fmt.Errorf("invalid mesh marker for run %s", tr.RunID)
	}
	return true, nil
}

func meshGuardPhase(r runner, tr *tx.Tx, phase string) error {
	pending, err := meshGuardPending(tr)
	if err != nil {
		return err
	}
	if !pending {
		if phase != "apply" {
			return nil
		}
		return fmt.Errorf("direct mesh Netplan has not been staged")
	}
	return meshGuardCall(r, nil, phase, tr.RunID)
}
