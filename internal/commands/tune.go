// tune-sysctl: network sysctl fragment (cmd_tune_sysctl -> install_tune_sysctl).
//
// Flow mirrors the oracle: arm the transaction, require a regular user,
// validate sudo (`sudo -v`), print the "Applying" line, capture live sysctl
// values and journal their restore inverse, snapshot the fragment and
// journal its restore, publish the fragment through writeTarget, apply it
// with `sudo sysctl -p`, then print the success line. The armed transaction
// is left held: dispatch accepts on success and rolls back on failure, so
// this function never calls tx.Release and never reaches the
// commands-side mutex (tx owns the mutation lock here; taking both would
// self-deadlock on the same lock file).
//
// Documented design decisions:
//   - File mode after the write mirrors `sudo tee` aftermath: an existing
//     file keeps its mode (from snapshot metadata), an absent file is
//     created 0644. plan.Writes Mode 0644 is therefore not used verbatim;
//     the snapshot-derived mode is. Validate still pins the plan's 0644.
//   - Live values are restored on rollback by replaying the journaled
//     `sysctl -w` inverses (faithful kernel restoration, no drift).
//   - The oracle's `Logging to $LOG_FILE` line (arm_transaction's tee
//     side-effect, with a timestamp and bash PID) is NOT reproduced: its
//     timestamp/PID bytes are volatile and unusable for byte parity, and
//     the port does not tee command output to a log file.
//   - The file-restore inverse is journaled via tx.JournalRestore as
//     `dgx _restore-snapshot`, which rollback replays through the same
//     binary (self-exec discipline), restoring the bytes tx.Capture took.
//   - Extra CLI arguments are ignored, mirroring cmd_tune_sysctl (the
//     oracle dispatch passes none and the function has no argc guard).
package commands

import (
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/beardedeagle/dgx/internal/sysctl"
	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// TuneSysctl implements cmd_tune_sysctl: raise the fabric socket-buffer
// and queue sysctls and install the sysctl fragment.
//
// Args: stdout and stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die (root) or an operational failure
// (arm, sudo validation, capture, journal, write, apply). The held
// transaction is left for the dispatch tail (accept on 0, rollback on 1).
func TuneSysctl(stdout, stderr io.Writer) int {
	return tuneSysctl(realRunner{}, stdout, stderr)
}

func tuneSysctl(r runner, stdout, stderr io.Writer) int {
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
	plan := tune.PlanSysctl()
	if err := plan.Validate(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if len(plan.Writes) != 1 || len(plan.Execs) != 1 {
		_, _ = fmt.Fprintln(stderr, "tune-sysctl: unexpected plan shape")
		return 1
	}
	write := plan.Writes[0]
	apply := plan.Execs[0]
	w := &printer{w: stdout}
	w.Printf("Applying network sysctls (%s)...\n", sysctl.SysctlConfPath)

	// Capture live values in plan order, journaling the restore inverse
	// BEFORE any write (snapshot_sysctls + journal, in that order).
	var values []tune.LiveValue
	for _, lk := range plan.LiveKeys {
		proc := "/proc/sys/" + strings.ReplaceAll(lk.Key, ".", "/")
		if !r.fileExists(proc) {
			continue
		}
		out, _, code, err := r.localRun("sysctl", []string{"-n", lk.Key}, nil, nil)
		if err != nil || code != 0 {
			continue
		}
		values = append(values, tune.LiveValue{Key: lk.Key, Value: strings.TrimRight(out, "\n")})
	}
	liveInverse, err := tune.LiveSysctlInverse(values)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := tr.Journal(liveInverse); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}

	// Snapshot the fragment and journal its restore inverse BEFORE writing.
	mode, err := snapshotAndJournal(r, tr, write.Path, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := r.writeTarget(write.Path, write.Content, mode, true); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// Apply with `sudo sysctl -p ...`; stdout is discarded (the oracle's
	// >/dev/null), stderr is forwarded.
	_, serr, code, err := r.localRun("sudo", append([]string{apply.Command}, apply.Args...), apply.Env, nil)
	if err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	w.Printf("  socket buffers raised to 512 MiB, backlog 250k, qdisc fq\n")
	return 0
}

// Wiring-remaining for the other tune commands (documented, NOT implemented;
// each step reuses this file's shape: Arm, require-not-root, sudo -v, plan,
// snapshot/journal before writes, writeTarget, runner execs, print):
//
//   - tune-limits (tune.PlanLimits): the next simplest. No live keys, no
//     apply step (limits apply on next login). Arm/require/sudo -v,
//     snapshot /etc/security/limits.d/90-spark-pair.conf (root), write with
//     the snapshot-effective mode, print the three oracle lines
//     ("Raising memlock/nofile limits...", "  memlock=unlimited...",
//     "  Set LimitMEMLOCK..."). Oracle has no command -v guard for it.
//   - tune-swap (tune.PlanSwap): a tune-sysctl twin with path
//     /etc/sysctl.d/91-spark-swap.conf and live keys
//     vm.swappiness/vm.vfs_cache_pressure, then `sudo sysctl -p`. Print
//     oracle's "Tuning swap/memory policy..." + success lines.
//   - tune-gpu (tune.PlanGPU): needs the nvidia-smi pre-query parsed
//     (index/mode allowlisted), one GPUDeviceRestoreArgs inverse journaled
//     per observed device BEFORE the write, a snapshot_service equivalent
//     (capture systemctl is-enabled/is-active per unit, journal
//     tune.ServiceInverse), snapshot of the unit file, write, then daemon-
//     reload/enable/restart and the post-restart verify query with the
//     oracle's per-device die texts ("GPU persistence verification...").
//     There is no file for the service-state capture helper yet — it
//     belongs in exec.go beside snapshotAndJournal when this lands.
//   - tune-oom (tune.PlanOOM): probe earlyoom presence (LookPath), run
//     PreExecs in order (mkdir -p the drop-in dir, then the apt update
//     Optional + install when absent), snapshot three service states plus
//     the two files and the drop-in directory, write both files, then
//     daemon-reload/enable/restart/verify. policy_baseline (first-tune
//     baseline capture/journal) has no executor yet — that is the gap to
//     close first, with the oracle's three-line post-check die texts.
//   - tune-cpu (tune.PlanCPU): glob tune.GovernorGlob (unprivileged), read
//     each governor, journal one tune.GovernorRestoreInverse per file
//     before the write, snapshot the unit + service state, write, then
//     daemon-reload/enable/restart.
//   - tune-docker (tune.DockerPlan): read the existing daemon.json bytes
//     (elevated), build the plan (merge is pure), then the staged
//     PublishCheck needs a helper that stages bytes, runs
//     `dockerd --validate` on them (or verifies via the daemon when it
//     lacks --validate, per the plan note), and only then publishes; then
//     `systemctl restart docker`.
//   - tune-fstab (tune.FstabPlan): read the existing fstab bytes plus live
//     root mount options (elevated findmnt), build the plan, and handle
//     NoOp (already-tuned prints, no writes) and the conditional
//     fstab.spark-bak snapshot (existing backup only when rewriting),
//     staged findmnt --verify before publishing, then `mount -o
//     remount,... /` with the journaled remount inverse first.
//   - roce-ipv4-only (tune.RoCEPlan): rows come from the fabric plan (the
//     selector over fabric devices, not this package) with MAC/original
//     per device; journal one live disable_ipv6 inverse per device BEFORE
//     the write, snapshot the policy file, write it, then run the
//     per-device `sysctl -q -w` + verify read-backs in row order.
