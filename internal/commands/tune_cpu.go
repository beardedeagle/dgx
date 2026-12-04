// tune-cpu: set the performance CPU governor through a systemd unit
// (cmd_tune_cpu -> install_tune_cpu).
//
// Flow mirrors the oracle: arm the transaction, require a regular user,
// validate sudo (`sudo -v`), glob the governor files unprivileged and
// journal one restore_governor inverse per file (in glob order, resolved to
// canonical paths, duplicates dropped), then — when at least one governor
// exists — print the "Setting" line, capture the unit's service state and
// journal its restore inverse, snapshot the unit file and journal its
// restore, publish the unit through writeTarget, daemon-reload/enable/
// restart under sudo, and verify every observed governor reads back
// performance or die. With no cpufreq governor on the platform the oracle
// prints only the skipping line and succeeds without touching anything else
// (the "Setting" line is never printed); the port short-circuits the same
// way. The armed transaction is left held: dispatch accepts on success and
// rolls back on failure, so this function never calls tx.Release and never
// reaches the commands-side mutex (tx owns the mutation lock here; taking
// both would self-deadlock on the same lock file).
//
// The `sudo systemctl disable --now <unit>` journal right after the write
// matches the oracle; the always-journaled restore_service inverse covers
// the pre-run enablement/activity (including the not-found branch).
//   - The governor inventory is read through the runner seam (glob remains a
//     direct unprivileged path enumeration, like the oracle's for-loop glob)
//     and previous values pass tune.GovernorRestoreInverse's allowlist, so a
//     governor file holding unparseable bytes fails closed before any write
//     instead of being journaled verbatim.
//   - Exec stdout is discarded and exec stderr forwarded only on failure,
//     like tune-swap's apply step. The post-restart verify loop iterates in
//     sorted path order (the oracle's map order is arbitrary).
package commands

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// cpuGovernorPaths enumerates the CPU governor files unprivileged, like the
// oracle's bash glob, covering both the per-cpu layout and the fleet
// cpufreq/policy layout. It is a variable so unit tests substitute fake
// paths without touching the filesystem.
var cpuGovernorPaths = func() []string {
	seen := map[string]bool{}
	var paths []string
	for _, pat := range []string{tune.GovernorGlob, "/sys/devices/system/cpu/cpufreq/policy*/scaling_governor", "/sys/devices/system/cpu/cpu*/cpufreq/policy*/scaling_governor"} {
		for _, p := range mustGlob(pat) {
			if !seen[p] {
				seen[p] = true
				paths = append(paths, p)
			}
		}
	}
	sort.Strings(paths)
	return paths
}

func mustGlob(pat string) []string {
	paths, err := filepath.Glob(pat)
	if err != nil {
		return nil
	}
	return paths
}

// TuneCPU implements tune-cpu: set the performance CPU governor.
//
// Args: stdout and stderr receive the command's output.
//
// Returns: 0 on success (including the no-cpufreq skip); 1 after a die
// (root, governor verification failure) or an operational failure (arm,
// sudo validation, capture, journal, write, exec). The held transaction is
// left for the dispatch tail (accept on 0, rollback on 1).
func TuneCPU(stdout, stderr io.Writer) int {
	return tuneCPU(realRunner{}, stdout, stderr)
}

func tuneCPU(r runner, stdout, stderr io.Writer) int {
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
	plan := tune.PlanCPU()
	if err := plan.Validate(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if len(plan.Writes) != 1 || len(plan.Execs) != 3 || len(plan.Services) != 1 {
		_, _ = fmt.Fprintln(stderr, "tune-cpu: unexpected plan shape")
		return 1
	}

	// Governor inventory first (read-only glob + journal), exactly as the
	// oracle's loop precedes its echo: one restore_governor inverse per
	// resolved path, in sorted glob order, duplicates dropped after resolve.
	paths := cpuGovernorPaths()
	sort.Strings(paths)
	seen := map[string]bool{}
	var resolved []string
	for _, p := range paths {
		if !r.fileExists(p) {
			continue
		}
		target, err := r.resolveLink(p, false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if seen[target] {
			continue
		}
		raw, err := r.readPath(target, false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		inverse, err := tune.GovernorRestoreInverse(target, strings.TrimSpace(string(raw)))
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := tr.Journal(inverse); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		seen[target] = true
		resolved = append(resolved, target)
	}

	w := &printer{w: stdout}
	if len(resolved) == 0 {
		w.Printf("  (no cpufreq on this platform; skipping)\n")
		return 0
	}
	w.Printf("Setting CPU governors to performance (persisted via systemd unit)...\n")

	if _, _, err := captureService(tr, plan.Services[0].Unit); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	write := plan.Writes[0]
	snapMode, err := snapshotAndJournal(r, tr, write.Path, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := r.writeTarget(write.Path, write.Content, snapMode, true); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := tr.Journal("sudo systemctl disable --now spark-cpu-performance.service"); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// daemon-reload/enable/restart under sudo; stdout discarded.
	for _, step := range plan.Execs {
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
	// Post-restart verify: every observed governor must read back
	// performance, in deterministic path order.
	sort.Strings(resolved)
	for _, target := range resolved {
		raw, err := r.readPath(target, false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if strings.TrimSpace(string(raw)) != "performance" {
			return requireFail(stderr, fmt.Sprintf("CPU governor verification failed: %s", target))
		}
	}
	w.Printf("  governor: performance, applied at boot.\n")
	return 0
}
