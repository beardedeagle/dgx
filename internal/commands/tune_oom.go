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
// Flow (oracle order): policy_baseline capture oom, systemd-oomd
// stop/disable loop, PreExecs, writes, daemon-reload/enable/restart, the
// earlyoom is-active verify and the two systemd-oomd post-checks. The
// per-run rollback inverses are the captured service states plus the file
// snapshots; the long-lived baseline lives at $LOG_DIR/baseline-oom.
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
	"strings"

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

	// First-tune baseline capture (policy_baseline capture oom) before any
	// mutation, like the oracle.
	if err := capturePolicyBaseline(r, tr, tx.LogDirFor(os.Getenv("HOME")), tune.PolicyOOM); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}

	// Journal every service state and file snapshot BEFORE any PreExec
	// mutation (no mutation before journaling).
	for _, svc := range plan.Services {
		if _, _, err := captureService(tr, svc.Unit); err != nil {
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

	// systemd-oomd stop/disable loop (oracle: socket then service; skip
	// not-found, always stop, disable unless masked). Runs after capture
	// and before the package install, like the oracle.
	if err := stopSystemdOOMD(r); err != nil {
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
	// Post-check: systemd-oomd must be disabled and inactive (oracle order:
	// service then socket).
	if code := verifySystemdOOMD(r, stderr); code != 0 {
		return code
	}
	w.Printf("  earlyoom active: SIGTERM <512 MiB free, SIGKILL <100 MiB; prefer inference processes and avoid sshd/systemd/ollama.\n")
	return 0
}

// syscallEnabled queries one unit's is-enabled verdict the oracle way
// (unprivileged systemctl, output kept on non-zero exit).
func syscallEnabled(r runner, unit string) (string, error) {
	out, _, _, err := r.localRun("systemctl", []string{"is-enabled", unit}, nil, nil)
	if err != nil {
		return "", fmt.Errorf("commands: tune-oom: is-enabled %s: %w", unit, err)
	}
	enabled := strings.TrimSpace(out)
	if enabled == "" {
		return "", fmt.Errorf("commands: tune-oom: is-enabled %s: no output", unit)
	}
	return enabled, nil
}

// stopSystemdOOMD runs the oracle's forward stop/disable loop: socket then
// service, skipping not-found units and always stopping; a non-masked unit
// is also disabled and disabled --runtime.
func stopSystemdOOMD(r runner) error {
	for _, unit := range []string{"systemd-oomd.socket", "systemd-oomd.service"} {
		enabled, err := syscallEnabled(r, unit)
		if err != nil {
			return err
		}
		if enabled == "not-found" {
			continue
		}
		if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "stop", unit}, nil, nil); err != nil || code != 0 {
			if serr != "" {
				return fmt.Errorf("commands: tune-oom: stop %s: %s", unit, strings.TrimRight(serr, "\n"))
			}
			return fmt.Errorf("commands: tune-oom: stop %s: exit %d", unit, code)
		}
		if strings.HasPrefix(enabled, "masked") {
			continue
		}
		for _, args := range [][]string{{"disable", unit}, {"disable", "--runtime", unit}} {
			if _, serr, code, err := r.localRun("sudo", append([]string{"systemctl"}, args...), nil, nil); err != nil || code != 0 {
				if serr != "" {
					return fmt.Errorf("commands: tune-oom: %s %s: %s", args[0], unit, strings.TrimRight(serr, "\n"))
				}
				return fmt.Errorf("commands: tune-oom: %s %s: exit %d", args[0], unit, code)
			}
		}
	}
	return nil
}

// verifySystemdOOMD enforces the oracle's post-check: neither unit may be
// enablement-active or activity-active when the command succeeds. It returns
// 0 on success and 1 after reporting the failure on stderr.
func verifySystemdOOMD(r runner, stderr io.Writer) int {
	for _, unit := range []string{"systemd-oomd.service", "systemd-oomd.socket"} {
		enabled, err := syscallEnabled(r, unit)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		out, _, _, err := r.localRun("systemctl", []string{"is-active", unit}, nil, nil)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, fmt.Errorf("commands: tune-oom: is-active %s: %w", unit, err).Error())
			return 1
		}
		active := strings.TrimSpace(out)
		if active == "" {
			_, _ = fmt.Fprintln(stderr, fmt.Errorf("commands: tune-oom: is-active %s: no output", unit).Error())
			return 1
		}
		if strings.HasPrefix(enabled, "enabled") || (active != "inactive" && active != "unknown") {
			return requireFail(stderr, unit+" remains active or enabled.")
		}
	}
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
	if tr.IsAborted() {
		return 0, fmt.Errorf("commands: snapshot %s: run is already aborted", path)
	}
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
