package commands

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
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

func publishBaseline(staged, baseline string) error {
	if err := syncBaselineEntries(staged); err != nil {
		return fmt.Errorf("commands: baseline %s: sync staged snapshot: %w", baseline, err)
	}
	if err := atomic.PublishDir(staged, baseline); err != nil {
		return fmt.Errorf("commands: baseline %s: publish: %w", baseline, err)
	}
	return nil
}

// PublishDir syncs the staging directory itself. Its children must reach
// storage first because acceptance can retire the original run snapshot.
func syncBaselineEntries(dir string) error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	for _, entry := range entries {
		path := filepath.Join(dir, entry.Name())
		if entry.IsDir() {
			if err := syncBaselineEntries(path); err != nil {
				return err
			}
		} else if !entry.Type().IsRegular() {
			return fmt.Errorf("unexpected staged baseline entry %s", path)
		}
		file, err := os.Open(path)
		if err != nil {
			return err
		}
		if err := errors.Join(file.Sync(), file.Close()); err != nil {
			return err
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
	if err := tr.Journal("remove_baseline", filepath.Base(staged), filepath.Base(baseline)); err != nil {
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
	return publishBaseline(staged, baseline)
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
	enabled, active, err := r.serviceState(unit)
	if err != nil {
		return "", "", fmt.Errorf("commands: policy state %s: %w", unit, err)
	}
	if enabled == "" || active == "" {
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
		markers := []string{tune.BaselineMarker(policy), "dgx tune-" + policy}
		for _, idx := range []int{0, len(paths) - 1} {
			raw, rerr := r.readPath(paths[idx], true)
			if rerr != nil {
				continue
			}
			tuned := false
			for _, marker := range markers {
				if bytesContains(raw, []byte(marker)) {
					tuned = true
					break
				}
			}
			if tuned {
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
	if err := tr.Journal("remove_baseline", filepath.Base(staged), filepath.Base(baseline)); err != nil {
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
	return publishBaseline(staged, baseline)
}

// restoreSnapshotDir restores target from one tx snapshot directory
// (metadata.json, before, elevated, link/referent sidecars).
func restoreSnapshotDir(r runner, snapDir, target string) error {
	type snapMeta struct {
		Kind string `json:"kind"`
		Mode int64  `json:"mode"`
	}
	raw, err := os.ReadFile(filepath.Join(snapDir, "metadata.json"))
	if err != nil {
		return fmt.Errorf("commands: baseline restore %s: %w", target, err)
	}
	var meta snapMeta
	if err := json.Unmarshal(raw, &meta); err != nil {
		return fmt.Errorf("commands: baseline restore %s: %w", target, err)
	}
	elevatedRaw, _ := os.ReadFile(filepath.Join(snapDir, "elevated"))
	elevated := strings.TrimSpace(string(elevatedRaw)) == "1"
	mode := os.FileMode(0o644)
	if meta.Mode != 0 {
		mode = os.FileMode(meta.Mode)
	}
	switch meta.Kind {
	case "absent":
		_, stderr, code, err := r.localRun("sudo", []string{"rm", "-f", "--", target}, nil, nil)
		if err != nil {
			return fmt.Errorf("commands: baseline restore %s: remove: %w", target, err)
		}
		if code != 0 {
			return fmt.Errorf("commands: baseline restore %s: remove (exit %d): %s", target, code, trimmedErr(stderr))
		}
		return nil
	case "directory":
		if _, serr, code, err := r.localRun("sudo", []string{"mkdir", "-p", "--", target}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: baseline restore %s: mkdir (exit %d): %s", target, code, trimmedErr(serr))
		}
		if err := r.writeTarget(target, []byte{}, mode, elevated); err == nil {
			_ = err
		}
		// Mode fixup via chmod (writeTarget on a dir writes a file; use chmod).
		if _, serr, code, err := r.localRun("sudo", []string{"chmod", fmt.Sprintf("%04o", mode), "--", target}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: baseline restore %s: chmod (exit %d): %s", target, code, trimmedErr(serr))
		}
		return nil
	case "link":
		data, err := os.ReadFile(filepath.Join(snapDir, "link"))
		if err != nil {
			return fmt.Errorf("commands: baseline restore %s: %w", target, err)
		}
		args := []string{"ln", "-sfn", "--", string(data), target}
		if elevated {
			args = append([]string{"sudo"}, args...)
			_, serr, code, err := r.localRun(args[0], args[1:], nil, nil)
			if err != nil || code != 0 {
				return fmt.Errorf("commands: baseline restore %s: symlink (exit %d): %s", target, code, trimmedErr(serr))
			}
		} else {
			if _, serr, code, err := r.localRun(args[0], args[1:], nil, nil); err != nil || code != 0 {
				return fmt.Errorf("commands: baseline restore %s: symlink (exit %d): %s", target, code, trimmedErr(serr))
			}
		}
		if refPath, err := os.ReadFile(filepath.Join(snapDir, "referent-path")); err == nil {
			refDir := filepath.Join(snapDir, "referent")
			if _, err := os.Stat(refDir); err == nil {
				return restoreSnapshotDir(r, refDir, strings.TrimSpace(string(refPath)))
			}
		}
		return nil
	case "file":
		before, err := os.ReadFile(filepath.Join(snapDir, "before"))
		if err != nil {
			return fmt.Errorf("commands: baseline restore %s: %w", target, err)
		}
		return r.writeTarget(target, before, mode, elevated)
	default:
		return fmt.Errorf("commands: baseline restore %s: unsupported kind %q", target, meta.Kind)
	}
}

// restoreFileBaseline restores one single-file baseline (fstab/docker).
func restoreFileBaseline(r runner, logDir, name, target string) error {
	dir := tune.FileBaselineDir(logDir, name)
	info, err := os.Lstat(dir)
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return fmt.Errorf("invalid baseline %s", dir)
	}
	return restoreSnapshotDir(r, dir, target)
}

// restorePolicyBaseline restores one policy baseline (swap/oom): files in
// reverse, then policy state, recording .done and dropping the baseline.
// Missing baselines are a no-op.
func restorePolicyBaseline(r runner, logDir, policy string, stdout, stderr io.Writer) error {
	paths, err := tune.BaselinePaths(policy)
	if err != nil {
		return err
	}
	baseline := tune.BaselineDir(logDir, policy)
	if _, err := os.Lstat(baseline); err != nil {
		return nil
	}
	raw, err := os.ReadFile(filepath.Join(baseline, "state"))
	if err != nil {
		return fmt.Errorf("commands: invalid %s baseline: %s", policy, baseline)
	}
	if err := tune.ParsePolicyState(raw, policy); err != nil {
		return fmt.Errorf("commands: invalid %s baseline: %s", policy, baseline)
	}
	for i := len(paths) - 1; i >= 0; i-- {
		slot := tune.BaselineSlot(baseline, i)
		if _, err := os.Stat(filepath.Join(slot, "metadata.json")); err != nil {
			return fmt.Errorf("commands: invalid %s baseline: %s", policy, baseline)
		}
		// Directory slot that was absent and is now a dir: rmdir (oracle).
		if metaRaw, err := os.ReadFile(filepath.Join(slot, "metadata.json")); err == nil {
			var meta struct {
				Kind string `json:"kind"`
			}
			if _ = json.Unmarshal(metaRaw, &meta); meta.Kind == "absent" {
				if info, err := r.statPath(paths[i], true); err == nil && info.kind == "directory" {
					if _, _, _, err := r.localRun("sudo", []string{"rmdir", "--ignore-fail-on-non-empty", "--", paths[i]}, nil, nil); err != nil {
						return err
					}
					continue
				}
			}
		}
		if err := restoreSnapshotDir(r, slot, paths[i]); err != nil {
			return err
		}
	}
	if err := policyStateRestore(r, policy, filepath.Join(baseline, "state"), stdout, stderr); err != nil {
		return err
	}
	if policy == tune.PolicySwap {
		if _, serr, code, err := r.localRun("sudo", []string{"sysctl", "--system"}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: policy restore %s: sysctl --system (exit %d): %s", policy, code, trimmedErr(serr))
		}
	}
	if err := os.WriteFile(tune.BaselineDonePath(logDir, policy), []byte("restored\n"), 0o600); err != nil {
		return err
	}
	_, _, _, err = r.localRun("sudo", []string{"rm", "-rf", "--", baseline}, nil, nil)
	return err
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
