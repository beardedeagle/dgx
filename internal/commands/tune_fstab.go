// tune-fstab: noatime on the root filesystem (cmd_tune_fstab).
//
// Flow mirrors the oracle ordering exactly: arm the transaction, require a
// regular user, validate sudo (`sudo -v`), resolve /etc/fstab to its
// referent (sudo readlink -f) and require it to be a regular file, read the
// live root mount options (findmnt), journal the remount inverse when the
// live mount lacks noatime, snapshot /etc/fstab, check for a root entry,
// handle NoOp (already persistent and live), otherwise preserve the fstab
// backup, run the staged findmnt --verify gate on the rewritten bytes, then
// publish the fstab and remount the live root with its options plus
// noatime.
//
// The first-tune baseline at $LOG_DIR/baseline-fstab is captured with
// file_baseline semantics (snapshot copy plus any symlink referent), so
// purge can restore the pre-tune fstab long after acceptance.
// Divergences from the oracle, deliberate and documented:
//   - The backup is published with the atomic elevated publish (writeTarget)
//     instead of `sudo cp --remove-destination --preserve...`; the mode kept
//     is the fstab's own snapshot mode, matching cp's mode preservation.
//     Ownership/xattr/timestamps are not reapplied by the elevated publish
//     (it chmods the exact mode only); a symlinked backup is written through
//     its referent instead of replacing the link, where the oracle replaces
//     the backup with a link to the baseline referent copy.
//   - The staged verify runs against a self-provisioned temp directory
//     (validateStaged) instead of an mktemp file beside the target, since
//     writeTarget stages on its own. The verifier argv still matches the
//     oracle (`sudo findmnt --verify --tab-file <staged>`).
//   - The live mount-option read and remount-verify go through sudo
//     (findmnt needs no privilege; the oracle reads unprivileged). The argv
//     the oracle gates on is unchanged.
//
// Wiring note: the dispatch case "tune-fstab" is not yet bound to TuneFstab
// (dispatch.go is out of scope for this slice); when bound, dispatch accepts
// on 0 and rolls back on 1, so this function never calls tx.Release.
package commands

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// TuneFstab implements cmd_tune_fstab: set noatime on / in fstab and the
// live mount.
//
// Args: stdout and stderr receive the command's output.
//
// Returns: 0 on success (including NoOp); 1 after a die (root, resolve,
// snapshot, root-entry, staged-verify, remount) or an operational failure.
// The held transaction is left for the dispatch tail (accept on 0, rollback
// on 1).
func TuneFstab(stdout, stderr io.Writer) int {
	return tuneFstab(realRunner{}, stdout, stderr)
}

func tuneFstab(r runner, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if serr, code, err := r.sudoValidate(); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	target, err := r.resolveLink(tune.FstabPath, true)
	if err != nil {
		return requireFail(stderr, "could not resolve /etc/fstab.")
	}
	si, err := r.statPath(target, true)
	if err != nil || si.kind != "file" {
		return requireFail(stderr, "/etc/fstab must resolve to a regular file.")
	}
	liveOpts, serr, code, runErr := r.localRun("sudo", []string{"findmnt", "-no", "OPTIONS", "/"}, nil, nil)
	if runErr != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return requireFail(stderr, "could not read the live root mount options.")
	}
	liveOpts = strings.TrimSuffix(liveOpts, "\n")
	if liveOpts == "" {
		return requireFail(stderr, "could not read the live root mount options.")
	}
	hasLiveNoatime := strings.Contains(","+liveOpts+",", ",noatime,")
	// Journal the remount inverse BEFORE the fstab snapshot (oracle order).
	if !hasLiveNoatime {
		invOpts, invErr := tune.RemountInverseOptions(liveOpts)
		if invErr != nil {
			_, _ = fmt.Fprintln(stderr, invErr.Error())
			return 1
		}
		if err := tr.Journal(fmt.Sprintf("sudo mount -o 'remount,%s' /", invOpts)); err != nil {
			return requireFail(stderr, "could not record root mount recovery.")
		}
	}
	fstabMode, err := snapshotFstabAndJournal(r, tr)
	if err != nil {
		return requireFail(stderr, "could not snapshot /etc/fstab.")
	}
	existingRaw, err := r.readPath(target, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	plan, err := tune.FstabPlan(string(existingRaw), liveOpts)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := plan.Validate(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w := &printer{w: stdout}
	if plan.NoOp {
		w.Printf("noatime already set on / in fstab and the live mount; nothing to do.\n")
		return 0
	}
	if len(plan.Writes) == 1 {
		write := plan.Writes[0]
		// First-tune baseline (file_baseline capture) before the backup
		// copy, like the oracle.
		if err := fileBaselineCapture(r, tr, tx.LogDirFor(os.Getenv("HOME")), "baseline-fstab", tune.FstabPath); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		// Preserve the pre-tune backup before publishing (oracle order:
		// backup copy precedes the staged rebuild).
		if _, err := snapshotAndJournal(r, tr, tune.FstabBackupPath, true); err != nil {
			return requireFail(stderr, "could not snapshot the existing fstab backup.")
		}
		if err := r.writeTarget(tune.FstabBackupPath, existingRaw, fstabMode, true); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := validateStaged(r, write.PublishCheck, write.Content); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := r.writeTarget(write.Path, write.Content, fstabMode, true); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		w.Printf("Updated fstab; backup at %s.\n", tune.FstabBackupPath)
	}
	if len(plan.Execs) == 1 {
		exec := plan.Execs[0]
		if _, serr, code, err := r.localRun("sudo", append([]string{exec.Command}, exec.Args...), nil, nil); err != nil || code != 0 {
			if serr != "" {
				_, _ = fmt.Fprint(stderr, serr)
			}
			return requireFail(stderr, "root remount failed.")
		}
		current, _, code, err := r.localRun("sudo", []string{"findmnt", "-no", "OPTIONS", "/"}, nil, nil)
		if err != nil || code != 0 {
			return requireFail(stderr, "could not verify the root remount.")
		}
		if !strings.Contains(","+strings.TrimSuffix(current, "\n")+",", ",noatime,") {
			return requireFail(stderr, "root remount did not apply noatime.")
		}
	}
	w.Printf("noatime set on / in fstab and the live mount.\n")
	w.Printf("Access-time updates are disabled. Existing discard and fstrim settings are unchanged.\n")
	return 0
}

// snapshotFstabAndJournal snapshots /etc/fstab and journals its restore
// inverse, returning the pre-write mode for the following writeTarget. A
// symlinked fstab (the oracle supports it) snapshots the link itself and its
// resolved referent, so rollback restores both; the returned mode is the
// referent's. A regular or absent fstab rides the shared helper.
func snapshotFstabAndJournal(r runner, tr *tx.Tx) (os.FileMode, error) {
	si, err := r.statPath(tune.FstabPath, true)
	if err != nil {
		return 0, fmt.Errorf("commands: snapshot %s: %w", tune.FstabPath, err)
	}
	if si.kind != "link" {
		return snapshotAndJournal(r, tr, tune.FstabPath, true)
	}
	resolved, err := r.resolveLink(tune.FstabPath, true)
	if err != nil {
		return 0, fmt.Errorf("commands: snapshot %s: %w", tune.FstabPath, err)
	}
	rsi, err := r.statPath(resolved, true)
	if err != nil {
		return 0, fmt.Errorf("commands: snapshot %s: %w", resolved, err)
	}
	if rsi.kind != "file" {
		return 0, fmt.Errorf("commands: snapshot %s: cannot snapshot non-file configuration", resolved)
	}
	before, err := r.readPath(resolved, true)
	if err != nil {
		return 0, fmt.Errorf("commands: snapshot %s: %w", resolved, err)
	}
	// Capture the referent first, then the link, like the oracle's
	// snapshot_file order.
	rdir := filepath.Join(tr.RunDir, "file-"+tx.SnapshotName(resolved))
	if _, err := os.Stat(filepath.Join(rdir, "metadata.json")); err != nil {
		if _, err := tr.WriteSnapshot(resolved, rsi.kind, int64(rsi.mode), int64(rsi.uid), int64(rsi.gid),
			rsi.atimeNs, rsi.mtimeNs, rsi.link, before, true); err != nil {
			return 0, fmt.Errorf("commands: snapshot %s: %w", resolved, err)
		}
		if err := tr.JournalRestore(resolved); err != nil {
			return 0, fmt.Errorf("commands: snapshot %s: journal: %w", resolved, err)
		}
	}
	ldir := filepath.Join(tr.RunDir, "file-"+tx.SnapshotName(tune.FstabPath))
	if _, err := os.Stat(filepath.Join(ldir, "metadata.json")); err != nil {
		if _, err := tr.WriteSnapshot(tune.FstabPath, si.kind, int64(si.mode), int64(si.uid), int64(si.gid),
			si.atimeNs, si.mtimeNs, si.link, nil, true); err != nil {
			return 0, fmt.Errorf("commands: snapshot %s: %w", tune.FstabPath, err)
		}
		if err := tr.JournalRestore(tune.FstabPath); err != nil {
			return 0, fmt.Errorf("commands: snapshot %s: journal: %w", tune.FstabPath, err)
		}
	}
	return os.FileMode(rsi.mode), nil
}

// validateStaged runs a plan's named PublishCheck against staged bytes
// before the executor publishes them. Content is staged into a
// self-provisioned temporary directory (never the final target), the named
// verifier runs on the staged file, and the directory is removed.
//
// Name handling mirrors the plan notes:
//   - findmnt-verify: `sudo findmnt --verify --tab-file <staged>`; any
//     failure aborts the command before publishing. The plan's fstab write
//     carries this check, and the oracle actually gates fstab on it
//     (sudo findmnt --verify --tab-file "$staged"), so this branch is live.
//   - dockerd-validate: `sudo dockerd --help` is probed for the
//     `--validate` capability flag (the oracle greps `-- --validate`);
//     when dockerd lacks --validate the check is skipped and the caller
//     publishes anyway, exactly as the oracle does. When supported,
//     `sudo dockerd --validate --config-file=<staged>` must pass. No caller
//     uses this yet: tune-docker is out of this slice because it restarts
//     docker (an un-approvable interruption), so this branch is covered by
//     unit tests only.
//   - empty: no check runs.
//
// Args: r is the runner seam; check is a tune.PublishCheck* constant;
// content is the bytes the caller would publish.
//
// Returns: nil when the check passes or does not apply, otherwise the error
// to report (which names the failed verifier).
func validateStaged(r runner, check string, content []byte) error {
	switch check {
	case "":
		return nil
	case tune.PublishCheckFindmntVerify, tune.PublishCheckDockerdValidate:
	default:
		return fmt.Errorf("tune: validate staged: unknown publish check %q", check)
	}
	if check == tune.PublishCheckDockerdValidate {
		help, _, code, err := r.localRun("sudo", []string{"dockerd", "--help"}, nil, nil)
		if err != nil || code != 0 || !strings.Contains(help, "--validate") {
			return nil
		}
	}
	dir, err := os.MkdirTemp("", "dgx-stage-")
	if err != nil {
		return fmt.Errorf("tune: validate staged: mktemp: %w", err)
	}
	defer func() { _ = os.RemoveAll(dir) }()
	staged := filepath.Join(dir, "staged")
	if err := r.writeTarget(staged, content, 0o644, false); err != nil {
		return fmt.Errorf("tune: validate staged: %w", err)
	}
	switch check {
	case tune.PublishCheckFindmntVerify:
		if _, serr, code, err := r.localRun("sudo", []string{"findmnt", "--verify", "--tab-file", staged}, nil, nil); err != nil || code != 0 {
			if serr != "" {
				return fmt.Errorf("tune: tune-fstab: edited fstab failed 'findmnt --verify'; configuration not applied.: %s", strings.TrimRight(serr, "\n"))
			}
			//nolint:staticcheck // verbatim die text from the original tool
			return fmt.Errorf("tune: tune-fstab: edited fstab failed 'findmnt --verify'; configuration not applied.")
		}
	case tune.PublishCheckDockerdValidate:
		if _, serr, code, err := r.localRun("sudo", []string{"dockerd", "--validate", "--config-file", staged}, nil, nil); err != nil || code != 0 {
			if serr != "" {
				return fmt.Errorf("tune: tune-docker: merged daemon.json failed 'dockerd --validate'; not applied.: %s", strings.TrimRight(serr, "\n"))
			}
			//nolint:staticcheck // verbatim die text from the original tool
			return fmt.Errorf("tune: tune-docker: merged daemon.json failed 'dockerd --validate'; not applied.")
		}
	}
	return nil
}
