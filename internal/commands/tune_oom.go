// tune-oom: configure earlyoom and disable systemd-oomd
// (cmd_tune_oom -> install_tune_oom).
//
// Flow mirrors the oracle: arm the transaction, require a regular user,
// validate sudo (`sudo -v`), probe earlyoom presence with lookPath (driving
// tune.PlanOOM's package-install PreExecs), print the "Installing" line,
// capture all three units' service state (earlyoom.service,
// systemd-oomd.service, systemd-oomd.socket — NOT-found units tolerate via
// the shared captureService helper) and journal their restore inverses,
// snapshot the three plan paths (the earlyoom defaults file, the drop-in
// directory, the override drop-in — the directory as tx kind=directory,
// metadata only) and journal their restores, run the plan PreExecs under
// sudo (mkdir -p the drop-in dir, then the Optional apt update and the apt
// install when earlyoom was absent), publish both files through writeTarget,
// then daemon-reload/enable/restart under sudo and the unprivileged
// is-active verify that dies when earlyoom did not start. The armed
// transaction is left held: dispatch accepts on success and rolls back on
// failure, so this function never calls tx.Release and never reaches the
// commands-side mutex (tx owns the mutation lock here; taking both would
// self-deadlock on the same lock file).
//
// IMPORTANT gaps versus the oracle (policy_baseline is NOT reproduced):
//   - install_tune_oom first runs policy_baseline capture oom, which
//     captures the three units into $RUN_DIR/oom-state (journaled as
//     policy_state restore), snapshots the three paths as first-tune
//     baseline material, and records $LOG_DIR/baseline-oom plus its .done
//     marker. That baseline-ownership machinery is not ported here: the
//     port journals per-run restore_service inverses plus per-run file
//     snapshots, so rollback protection matches but first-tune ownership
//     (and the purge-restore semantics built on baseline-oom) does not.
//     policy_baseline needs its own executor design (baseline dir publish,
//     file_baseline capture/verify/restore, policy_state file) and stays a
//     documented follow-up; see tune.go's gap note.
//   - The oracle's direct systemd-oomd stop/disable/disable --runtime loop
//     before the install, and its post-check die "<unit> remains active or
//     enabled.", are not in PlanOOM (which declares only
//     enable/restart/verify for earlyoom) and are not run here. On hosts
//     where systemd-oomd is enabled, this executor therefore does not
//     disable it forward; rollback still restores the captured states.
//
// The directory snapshot rides snapshotDirAware below: exec.go's
// snapshotAndJournal rejects non-file kinds, while PlanOOM carries the
// drop-in directory. The helper mirrors its contract (same stat/read seam,
// same symlink fail-closed) and feeds tx.WriteSnapshot's kind=directory form
// plus JournalRestore, which is exactly the transaction support the oracle's
// "directories capture metadata only" snapshot_file uses.
package commands

import (
	"fmt"
	"io"
	"os"

	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// TuneOOM implements tune-oom: install earlyoom for unified-memory OOM
// protection.
//
// Args: stdout and stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die (root, earlyoom failed to start) or an
// operational failure (arm, sudo validation, capture, journal, PreExec,
// write, exec). The held transaction is left for the dispatch tail (accept
// on 0, rollback on 1).
func TuneOOM(stdout, stderr io.Writer) int {
	return tuneOOM(realRunner{}, stdout, stderr)
}

func tuneOOM(r runner, stdout, stderr io.Writer) int {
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
	plan := tune.PlanOOM(r.lookPath("earlyoom"))
	if err := plan.Validate(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if len(plan.Writes) != 2 || len(plan.Execs) != 4 || len(plan.Services) != 3 || len(plan.Snapshots) != 3 {
		_, _ = fmt.Fprintln(stderr, "tune-oom: unexpected plan shape")
		return 1
	}
	defaultWrite, overrideWrite := plan.Writes[0], plan.Writes[1]
	w := &printer{w: stdout}
	w.Printf("Installing earlyoom (unified-memory OOM protection)...\n")

	// Journal every service state and file snapshot BEFORE any PreExec
	// mutation (no mutation before journaling).
	for _, svc := range plan.Services {
		if _, _, err := captureService(r, tr, svc.Unit); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	defaultMode, err := snapshotDirAware(r, tr, plan.Snapshots[0].Path, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := snapshotDirAware(r, tr, plan.Snapshots[1].Path, true); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	overrideMode, err := snapshotDirAware(r, tr, plan.Snapshots[2].Path, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}

	// PreExecs (mkdir -p, then apt update/install when earlyoom was
	// absent) under sudo; Optional steps tolerate failure, as in the
	// oracle's `|| true`.
	for _, step := range plan.PreExecs {
		_, serr, code, err := r.localRun("sudo", append([]string{step.Command}, step.Args...), step.Env, nil)
		if step.Optional {
			continue
		}
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if code != 0 {
			if serr != "" {
				_, _ = fmt.Fprint(stderr, serr)
			}
			return 1
		}
	}

	if err := r.writeTarget(defaultWrite.Path, defaultWrite.Content, defaultMode, true); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := r.writeTarget(overrideWrite.Path, overrideWrite.Content, overrideMode, true); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// daemon-reload/enable/restart under sudo; stdout discarded.
	for _, step := range plan.Execs[:3] {
		_, serr, code, err := r.localRun("sudo", append([]string{step.Command}, step.Args...), step.Env, nil)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if code != 0 {
			if serr != "" {
				_, _ = fmt.Fprint(stderr, serr)
			}
			return 1
		}
	}
	// is-active verify (unprivileged, as in the oracle's systemctl check).
	verify := plan.Execs[3]
	if _, _, code, err := r.localRun(verify.Command, verify.Args, verify.Env, nil); err != nil || code != 0 {
		return requireFail(stderr, "earlyoom failed to start.")
	}
	w.Printf("  earlyoom active: SIGTERM <512 MiB free, SIGKILL <100 MiB; prefer inference processes and avoid sshd/systemd/ollama.\n")
	return 0
}

// snapshotDirAware captures one plan snapshot path (file, absent, or
// directory) and journals its restore inverse, returning the pre-write mode
// for the following writeTarget (existing file keeps its mode, an absent
// file becomes 0644, a directory needs no mode). It mirrors
// snapshotAndJournal in exec.go (same runner seam, same symlink fail-closed)
// and adds the directory case tune-oom needs, feeding tx.WriteSnapshot's
// kind=directory form: directories capture metadata only, exactly like the
// oracle's snapshot_file.
func snapshotDirAware(r runner, tr *tx.Tx, path string, elevated bool) (os.FileMode, error) {
	si, err := r.statPath(path, elevated)
	if err != nil {
		return 0, fmt.Errorf("commands: snapshot %s: %w", path, err)
	}
	switch si.kind {
	case "file", "absent", "directory":
	case "link":
		return 0, fmt.Errorf("commands: snapshot %s: symlink destination is not supported by tune", path)
	default:
		return 0, fmt.Errorf("commands: snapshot %s: cannot snapshot non-file configuration", path)
	}
	var before []byte
	if si.kind == "file" {
		before, err = r.readPath(path, elevated)
		if err != nil {
			return 0, fmt.Errorf("commands: snapshot %s: %w", path, err)
		}
	}
	mode := os.FileMode(0o644)
	if si.kind == "file" {
		mode = os.FileMode(si.mode)
	}
	created, err := tr.WriteSnapshot(path, si.kind, int64(si.mode), int64(si.uid), int64(si.gid),
		si.atimeNs, si.mtimeNs, si.link, before, elevated)
	if err != nil {
		return 0, fmt.Errorf("commands: snapshot %s: %w", path, err)
	}
	if created {
		if err := tr.JournalRestore(path); err != nil {
			return 0, fmt.Errorf("commands: snapshot %s: journal: %w", path, err)
		}
	}
	return mode, nil
}
