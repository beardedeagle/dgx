package equiv

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
)

// TestOraclePairingDiff runs the public pair command in a disposable Linux
// container with no external interfaces and two private virtual Sparks.
func TestOraclePairingDiff(t *testing.T) {
	if os.Getenv("DGX_EQUIV_PAIRING") != "1" {
		t.Skip("requires the private Linux pairing fixture")
	}
	entries := compileOraclePair(t)
	bus := filepath.Join(t.TempDir(), "pairing-bus")
	build := exec.CommandContext(t.Context(), "go", "build", "-o", bus, "./testdata/pairing-bus.go")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build pairing bus fixture: %v\n%s", err, out)
	}
	for _, layout := range []string{"existing-fabric", "direct", "switched"} {
		for _, vote := range []string{"accept", "reject", "commit-retry"} {
			t.Run(layout+"/"+vote, func(t *testing.T) {
				fixture := exec.CommandContext(t.Context(), "bash", filepath.Join("testdata", "pairing.sh"),
					entries[0].args[0], entries[1].executable, layout, vote, bus)
				fixture.WaitDelay = time.Second
				if output, err := fixture.CombinedOutput(); err != nil {
					t.Fatalf("pairing fixture: %v\n%s", err, output)
				}
			})
		}
	}
}

// TestExistingCyclePairing checks registration and rollback without changing
// the owner-managed network in the disposable virtual Spark fixture.
func TestExistingCyclePairing(t *testing.T) {
	if os.Getenv("DGX_EQUIV_PAIRING") != "1" {
		t.Skip("requires the private Linux pairing fixture")
	}
	entries := compileOraclePair(t)
	bus := filepath.Join(t.TempDir(), "pairing-bus")
	build := exec.CommandContext(t.Context(), "go", "build", "-o", bus, "./testdata/pairing-bus.go")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build pairing bus fixture: %v\n%s", err, out)
	}
	for _, vote := range []string{"accept", "reject"} {
		t.Run(vote, func(t *testing.T) {
			fixture := exec.CommandContext(t.Context(), "bash", filepath.Join("testdata", "pairing.sh"),
				entries[0].args[0], entries[1].executable, "existing-cycle", vote, bus)
			fixture.WaitDelay = time.Second
			if output, err := fixture.CombinedOutput(); err != nil {
				t.Fatalf("pairing fixture: %v\n%s", err, output)
			}
		})
	}
}
