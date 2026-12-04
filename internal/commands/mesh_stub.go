//go:build !linux

package commands

import (
	"fmt"
	"io"

	"github.com/beardedeagle/dgx/internal/tx"
)

// MeshGuard requires Linux Netplan and systemd.
func MeshGuard(_ []string, _ io.Reader, stderr io.Writer) int {
	return requireFail(stderr, "mesh Netplan requires Linux")
}

// MeshProbe requires Linux packet sockets.
func MeshProbe(_ []string, stderr io.Writer) int {
	return requireFail(stderr, "mesh discovery requires Linux")
}

func meshNodeCommand(runner, *tx.Tx, []string, io.Reader, io.Writer) error {
	return fmt.Errorf("mesh discovery requires Linux")
}

func stopMeshUnit(runner, string) error {
	return fmt.Errorf("mesh discovery requires Linux")
}

func restoreMeshProbePort(runner, string, string) error {
	return fmt.Errorf("mesh discovery requires Linux")
}
