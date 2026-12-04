package commands

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// First-tune baseline capture for tune-oom, tune-swap, tune-fstab and
// tune-docker. Mirrors the oracle's file_baseline/policy_baseline capture:
// when the $LOG_DIR baseline is absent, copy the per-run snapshots into a
// staged directory and atomically publish it, so purge can restore the
// pre-tune files after the tuning run is accepted. Per-run rollback still
// rides the journaled snapshot inverses; the baseline is the long-lived
// ownership record.

const (
	baselineStagedPrefix = ".baseline."
)

// baselineSnapshot ensures one path is snapped into the run and returns its
// snapshot directory. Unlike snapshotAndJournal it accepts links and
// directories, like the oracle's snapshot_file. The returned directory holds
// metadata.json plus before/path/elevated (the tx layout).
func baselineSnapshot(r runner, tr *tx.Tx, path string) (string, error) {
	dir := filepath.Join(tr.RunDir, "file-"+tx.SnapshotName(path))
	if _, err := os.Stat(filepath.Join(dir, "metadata.json")); err == nil {
		return dir, nil
	}
	if si, err := r.statPath(path, true); err != nil {
		return "", fmt.Errorf("commands: baseline snapshot %s: %w", path, err)
	} else {
		switch si.kind {
		case "file", "absent", "directory":
		case "link":
			resolved, rerr := r.resolveLink(path, true)
			if rerr != nil {
				return "", fmt.Errorf("commands: baseline snapshot %s: %w", path, rerr)
			}
			if _, serr := r.statPath(resolved, true); serr != nil {
				return "", fmt.Errorf("commands: baseline snapshot %s: %w", resolved, serr)
			}
			if _, rerr := r.readPath(resolved, true); rerr != nil {
				return "", fmt.Errorf("commands: baseline snapshot %s: %w", resolved, rerr)
			}
			// Snapshot the referent, then the link itself.
			rsi, serr := r.statPath(resolved, true)
			if serr != nil {
				return "", fmt.Errorf("commands: baseline snapshot %s: %w", resolved, serr)
			}
			var before []byte
			if rsi.kind == "file" {
				before, serr = r.readPath(resolved, true)
				if serr != nil {
					return "", fmt.Errorf("commands: baseline snapshot %s: %w", resolved, serr)
				}
			}
			rdir := filepath.Join(tr.RunDir, "file-"+tx.SnapshotName(resolved))
			if _, err := os.Stat(filepath.Join(rdir, "metadata.json")); err != nil {
				if _, err := tr.WriteSnapshot(resolved, rsi.kind, int64(rsi.mode), int64(rsi.uid), int64(rsi.gid),
					rsi.atimeNs, rsi.mtimeNs, rsi.link, before, true); err != nil {
					return "", fmt.Errorf("commands: baseline snapshot %s: %w", resolved, err)
				}
				if err := tr.JournalRestore(resolved); err != nil {
					return "", fmt.Errorf("commands: baseline snapshot %s: journal: %w", resolved, err)
				}
			}
		default:
			return "", fmt.Errorf("commands: baseline snapshot %s: cannot snapshot non-file configuration", path)
		}
	}
	si, err := r.statPath(path, true)
	if err != nil {
		return "", fmt.Errorf("commands: baseline snapshot %s: %w", path, err)
	}
	var before []byte
	if si.kind == "file" {
		before, err = r.readPath(path, true)
		if err != nil {
			return "", fmt.Errorf("commands: baseline snapshot %s: %w", path, err)
		}
	}
	created, err := tr.WriteSnapshot(path, si.kind, int64(si.mode), int64(si.uid), int64(si.gid),
		si.atimeNs, si.mtimeNs, si.link, before, true)
	if err != nil {
		return "", fmt.Errorf("commands: baseline snapshot %s: %w", path, err)
	}
	if created {
		if err := tr.JournalRestore(path); err != nil {
			return "", fmt.Errorf("commands: baseline snapshot %s: journal: %w", path, err)
		}
	}
	return dir, nil
}

func copySnapshotDir(src, dst string) error {
	if err := os.MkdirAll(dst, 0o700); err != nil {
		return fmt.Errorf("commands: baseline stage: %w", err)
	}
	entries, err := os.ReadDir(src)
	if err != nil {
		return fmt.Errorf("commands: baseline stage: %w", err)
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(src, e.Name()))
		if err != nil {
			return fmt.Errorf("commands: baseline stage: %w", err)
		}
		info, err := e.Info()
		if err != nil {
			return fmt.Errorf("commands: baseline stage: %w", err)
		}
		if err := os.WriteFile(filepath.Join(dst, e.Name()), raw, info.Mode().Perm()); err != nil {
			return fmt.Errorf("commands: baseline stage: %w", err)
		}
	}
	return nil
}

// fileBaselineCapture captures one path into baseline (file_baseline
// capture): no-op when the baseline already exists, otherwise staged and
// atomically published. It fails closed on an invalid existing baseline.
func fileBaselineCapture(r runner, tr *tx.Tx, logDir, name, path string) error {
	baseline := tune.FileBaselineDir(logDir, name)
	if info, err := os.Lstat(baseline); err == nil {
		if info.IsDir() && info.Mode()&os.ModeSymlink == 0 {
			if _, err := os.Stat(filepath.Join(baseline, "metadata.json")); err != nil {
				return fmt.Errorf("commands: invalid baseline %s", baseline)
			}
			return nil
		}
		return fmt.Errorf("commands: invalid baseline %s", baseline)
	}
	snapDir, err := baselineSnapshot(r, tr, path)
	if err != nil {
		return err
	}
	staged, err := os.MkdirTemp(logDir, baselineStagedPrefix)
	if err != nil {
		return fmt.Errorf("commands: baseline %s: mktemp: %w", baseline, err)
	}
	defer func() { _ = os.RemoveAll(staged) }()
	if err := tr.Journal(fmt.Sprintf("sudo rm -rf -- '%s' '%s'", staged, baseline)); err != nil {
		return fmt.Errorf("commands: baseline %s: journal: %w", baseline, err)
	}
	if err := copySnapshotDir(snapDir, staged); err != nil {
		return fmt.Errorf("commands: baseline %s: %w", baseline, err)
	}
	if si, err := r.statPath(path, true); err == nil && si.kind == "link" {
		resolved, rerr := r.resolveLink(path, true)
		if rerr != nil {
			return fmt.Errorf("commands: baseline %s: %w", baseline, rerr)
		}
		if err := os.WriteFile(filepath.Join(staged, "referent-path"), []byte(resolved+"\n"), 0o600); err != nil {
			return fmt.Errorf("commands: baseline %s: %w", baseline, err)
		}
		rdir := filepath.Join(tr.RunDir, "file-"+tx.SnapshotName(resolved))
		if err := copySnapshotDir(rdir, filepath.Join(staged, "referent")); err != nil {
			return fmt.Errorf("commands: baseline %s: %w", baseline, err)
		}
	}
	if err := atomic.PublishDir(staged, baseline); err != nil {
		return fmt.Errorf("commands: baseline %s: publish: %w", baseline, err)
	}
	return nil
}

// capturePolicyState records the per-run policy-state file once, using
// unprivileged systemctl queries for OOM and /proc reads for swap.
func capturePolicyState(r runner, tr *tx.Tx, policy string) ([]byte, error) {
	path := tune.PolicyStatePath(tr.RunDir, policy)
	if raw, err := os.ReadFile(path); err == nil {
		if err := tune.ParsePolicyState(raw, policy); err != nil {
			return nil, err
		}
		return raw, nil
	}
	var rows []tune.PolicyStateRow
	if policy == tune.PolicySwap {
		for _, key := range tune.SwapStateKeys() {
			value, ok := readLiveSysctl(r, key)
			if !ok {
				return nil, fmt.Errorf("commands: policy state %s: cannot read %s", policy, key)
			}
			rows = append(rows, tune.PolicyStateRow{Key: key, Enabled: value})
		}
	} else {
		for _, unit := range tune.OOMUnits() {
			enabled, active, err := queryUnitVerdicts(r, unit)
			if err != nil {
				return nil, err
			}
			rows = append(rows, tune.PolicyStateRow{Key: unit, Enabled: enabled, Active: active})
		}
	}
	rendered, err := tune.RenderPolicyState(policy, rows)
	if err != nil {
		return nil, fmt.Errorf("commands: policy state %s: %w", policy, err)
	}
	if err := atomic.Publish(path, rendered, ""); err != nil {
		return nil, fmt.Errorf("commands: policy state %s: publish: %w", policy, err)
	}
	return rendered, nil
}

func queryUnitVerdicts(r runner, unit string) (string, string, error) {
	enabledOut, _, _, err := r.localRun("systemctl", []string{"is-enabled", unit}, nil, nil)
	if err != nil {
		return "", "", fmt.Errorf("commands: policy state %s: is-enabled: %w", unit, err)
	}
	enabled := strings.TrimSpace(enabledOut)
	if enabled == "" {
		return "", "", fmt.Errorf("commands: policy state %s: no output", unit)
	}
	activeOut, _, _, err := r.localRun("systemctl", []string{"is-active", unit}, nil, nil)
	if err != nil {
		return "", "", fmt.Errorf("commands: policy state %s: is-active: %w", unit, err)
	}
	active := strings.TrimSpace(activeOut)
	if active == "" {
		return "", "", fmt.Errorf("commands: policy state %s: no output", unit)
	}
	return enabled, active, nil
}

// capturePolicyBaseline captures the first-tune baseline for oom or swap
// (policy_baseline capture). It is a no-op verify when the baseline already
// exists.
func capturePolicyBaseline(r runner, tr *tx.Tx, logDir, policy string) error {
	paths, err := tune.BaselinePaths(policy)
	if err != nil {
		return fmt.Errorf("commands: baseline %s: %w", policy, err)
	}
	baseline := tune.BaselineDir(logDir, policy)
	done := tune.BaselineDonePath(logDir, policy)
	_, doneErr := os.Stat(done)
	doneExists := doneErr == nil
	if _, serr := os.Lstat(baseline); serr == nil {
		if info, lerr := os.Lstat(baseline); lerr == nil && info.IsDir() && info.Mode()&os.ModeSymlink == 0 {
			raw, rerr := os.ReadFile(filepath.Join(baseline, "state"))
			if rerr != nil {
				return fmt.Errorf("commands: invalid %s baseline: %s", policy, baseline)
			}
			if verr := tune.ParsePolicyState(raw, policy); verr != nil {
				return fmt.Errorf("commands: invalid %s baseline: %s", policy, baseline)
			}
			return nil
		}
		return fmt.Errorf("commands: invalid %s baseline: %s", policy, baseline)
	}
	if !doneExists {
		marker := tune.BaselineMarker(policy)
		for _, idx := range []int{0, len(paths) - 1} {
			if raw, rerr := r.readPath(paths[idx], true); rerr == nil && bytesContains(raw, []byte(marker)) {
				//nolint:staticcheck // verbatim oracle diagnostic
				return fmt.Errorf("commands: cannot restore %s policy: missing %s; retaining managed files.", policy, baseline)
			}
		}
	} else {
		_ = os.Remove(done)
	}
	stateRaw, err := capturePolicyState(r, tr, policy)
	if err != nil {
		return err
	}
	for _, p := range paths {
		if _, err := baselineSnapshot(r, tr, p); err != nil {
			return err
		}
	}
	staged, err := os.MkdirTemp(logDir, baselineStagedPrefix)
	if err != nil {
		return fmt.Errorf("commands: baseline %s: mktemp: %w", baseline, err)
	}
	defer func() { _ = os.RemoveAll(staged) }()
	if err := tr.Journal(fmt.Sprintf("sudo rm -rf -- '%s' '%s'", staged, baseline)); err != nil {
		return fmt.Errorf("commands: baseline %s: journal: %w", baseline, err)
	}
	for i, p := range paths {
		slot := tune.BaselineSlot(staged, i)
		snapDir := filepath.Join(tr.RunDir, "file-"+tx.SnapshotName(p))
		if err := copySnapshotDir(snapDir, slot); err != nil {
			return fmt.Errorf("commands: baseline %s: %w", baseline, err)
		}
		if si, err := r.statPath(p, true); err == nil && si.kind == "link" {
			resolved, rerr := r.resolveLink(p, true)
			if rerr != nil {
				return fmt.Errorf("commands: baseline %s: %w", baseline, rerr)
			}
			if err := os.WriteFile(filepath.Join(slot, "referent-path"), []byte(resolved+"\n"), 0o600); err != nil {
				return fmt.Errorf("commands: baseline %s: %w", baseline, err)
			}
			rdir := filepath.Join(tr.RunDir, "file-"+tx.SnapshotName(resolved))
			if err := copySnapshotDir(rdir, filepath.Join(slot, "referent")); err != nil {
				return fmt.Errorf("commands: baseline %s: %w", baseline, err)
			}
		}
	}
	if err := atomic.Publish(filepath.Join(staged, "state"), stateRaw, ""); err != nil {
		return fmt.Errorf("commands: baseline %s: state: %w", baseline, err)
	}
	if err := atomic.PublishDir(staged, baseline); err != nil {
		return fmt.Errorf("commands: baseline %s: publish: %w", baseline, err)
	}
	return nil
}

func bytesContains(b, sub []byte) bool {
	if len(sub) == 0 {
		return true
	}
	for i := 0; i+len(sub) <= len(b); i++ {
		if string(b[i:i+len(sub)]) == string(sub) {
			return true
		}
	}
	return false
}
