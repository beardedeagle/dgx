package tune

import (
	"bytes"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/sysctl"
)

// First-tune baselines: the oracle keeps one baseline per policy so purge
// can restore the pre-tune files long after the tuning run is accepted.
// The planners here name the policies, paths and state-file layout; the
// command layer performs the capture/publish.

// Policy names for first-tune baselines.
const (
	// PolicyOOM is the earlyoom/systemd-oomd baseline.
	PolicyOOM = "oom"
	// PolicySwap is the vm sysctl baseline.
	PolicySwap = "swap"
	// PolicyFstab is the single-file fstab baseline.
	PolicyFstab = "fstab"
	// PolicyDocker is the single-file daemon.json baseline.
	PolicyDocker = "docker"
)

// PolicyStateRow is one "key enabled active" policy-state record line.
type PolicyStateRow struct {
	Key     string
	Enabled string
	Active  string
}

// BaselinePaths returns the policy's baseline-file paths in order.
// Args: policy is one of PolicyOOM or PolicySwap.
//
// Returns: the ordered paths, or an error naming the unknown policy.
func BaselinePaths(policy string) ([]string, error) {
	switch policy {
	case PolicyOOM:
		return []string{
			sysctl.EarlyoomDefaultPath,
			EarlyoomDropInDir,
			sysctl.EarlyoomOverridePath,
		}, nil
	case PolicySwap:
		return []string{sysctl.SwapConfPath}, nil
	}
	return nil, fmt.Errorf("tune: baseline: unknown policy %q", policy)
}

// FileBaselinePath returns the single configuration path a file baseline
// guards. Args: policy is PolicyFstab or PolicyDocker.
//
// Returns: the path, or an error naming the unknown policy.
func FileBaselinePath(policy string) (string, error) {
	switch policy {
	case PolicyFstab:
		return FstabPath, nil
	case PolicyDocker:
		return sysctl.DockerDaemonPath, nil
	}
	return "", fmt.Errorf("tune: baseline: unknown policy %q", policy)
}

// BaselineDir returns the baseline directory for a policy: logDir/baseline-<policy>.
func BaselineDir(logDir, policy string) string {
	return filepath.Join(logDir, "baseline-"+policy)
}

// BaselineDonePath returns the restore-done marker for a policy.
func BaselineDonePath(logDir, policy string) string {
	return filepath.Join(logDir, "baseline-"+policy+".done")
}

// FileBaselineDir returns the single-file baseline directory:
// logDir/baseline-<name> (for example baseline-fstab).
func FileBaselineDir(logDir, name string) string {
	return filepath.Join(logDir, name)
}

// PolicyStatePath returns the per-run policy-state file:
// runDir/<policy>-state.
func PolicyStatePath(runDir, policy string) string {
	return filepath.Join(runDir, policy+"-state")
}

// BaselineSlot returns the staged slot for the ith policy path.
func BaselineSlot(baseline string, i int) string {
	return filepath.Join(baseline, fmt.Sprintf("%d", i))
}

// OOMUnits returns the fixed OOM unit set in policy-state order.
func OOMUnits() []string {
	return []string{"earlyoom.service", "systemd-oomd.service", "systemd-oomd.socket"}
}

// SwapStateKeys returns the swap policy-state keys in order.
func SwapStateKeys() []string {
	return []string{"vm.swappiness", "vm.vfs_cache_pressure"}
}

// RenderPolicyState renders policy-state rows: one "key enabled active"
// line per row, newline-terminated. Args: rows are in key order.
//
// Returns: the bytes, or an error naming the invalid row set. Swap rows
// must carry an empty active field.
func RenderPolicyState(policy string, rows []PolicyStateRow) ([]byte, error) {
	want := policyStateKeys(policy)
	if len(rows) != len(want) {
		return nil, fmt.Errorf("tune: policy state %s: want %d rows, got %d", policy, len(want), len(rows))
	}
	var buf bytes.Buffer
	for i, row := range rows {
		if row.Key != want[i] {
			return nil, fmt.Errorf("tune: policy state %s: row %d key %q, want %q", policy, i, row.Key, want[i])
		}
		if policy == PolicySwap {
			if row.Active != "" || !isDecimal(row.Enabled) {
				return nil, fmt.Errorf("tune: policy state %s: invalid swap row %+v", policy, row)
			}
		} else if !isServiceEnabled(row.Enabled) || !isServiceActive(row.Active) {
			return nil, fmt.Errorf("tune: policy state %s: invalid row %+v", policy, row)
		}
		fmt.Fprintf(&buf, "%s %s %s\n", row.Key, row.Enabled, row.Active)
	}
	return buf.Bytes(), nil
}

// ParsePolicyState verifies policy-state bytes exactly like the oracle's
// policy_state verify: row count, key order, verdict shapes, no extra fields.
// Swap rows require a numeric enabled value and empty active.
func ParsePolicyState(data []byte, policy string) error {
	want := policyStateKeys(policy)
	text := string(data)
	text = strings.TrimSuffix(text, "\n")
	var lines []string
	if text != "" {
		lines = strings.Split(text, "\n")
	}
	if len(lines) != len(want) {
		return fmt.Errorf("tune: policy state %s: want %d rows, got %d", policy, len(want), len(lines))
	}
	for i, wantKey := range want {
		fields := strings.Fields(lines[i])
		if len(fields) < 1 || fields[0] != wantKey {
			return fmt.Errorf("tune: policy state %s: row %d key mismatch in %q", policy, i, lines[i])
		}
		if policy == PolicySwap {
			if len(fields) != 2 || !isDecimal(fields[1]) {
				return fmt.Errorf("tune: policy state %s: invalid swap row %q", policy, lines[i])
			}
		} else {
			if len(fields) != 3 || !isServiceEnabled(fields[1]) || !isServiceActive(fields[2]) {
				return fmt.Errorf("tune: policy state %s: invalid row %q", policy, lines[i])
			}
		}
	}
	return nil
}

func policyStateKeys(policy string) []string {
	if policy == PolicySwap {
		return SwapStateKeys()
	}
	return OOMUnits()
}

func isDecimal(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// BaselineMarker reports the grep marker the oracle checks before refusing
// a restore without a baseline.
func BaselineMarker(policy string) string {
	return "spark-pair-setup tune-" + policy
}
