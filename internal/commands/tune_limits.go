package commands

import (
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// TuneLimits implements tune-limits: pinned-memory and file-descriptor
// headroom; applies on the next login, so the plan carries no apply step.
//
// Args: stdout and stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die (root) or an operational failure.
// The transaction is left held for the dispatch tail (accept on 0,
// rollback on 1).
func TuneLimits(stdout, stderr io.Writer) int {
	return tuneLimits(realRunner{}, stdout, stderr)
}

func tuneLimits(r runner, stdout, stderr io.Writer) int {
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
	plan := tune.PlanLimits()
	if err := plan.Validate(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if len(plan.Writes) != 1 || len(plan.Execs) != 0 {
		_, _ = fmt.Fprintln(stderr, "tune-limits: unexpected plan shape")
		return 1
	}
	write := plan.Writes[0]
	w := &printer{w: stdout}
	w.Printf("Raising memlock/nofile limits (%s)...\n", write.Path)
	mode, err := snapshotAndJournal(r, tr, write.Path, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := r.writeTarget(write.Path, write.Content, mode, true); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("  memlock=unlimited, nofile=1048576; applies on the next login.\n")
	w.Printf("  Set LimitMEMLOCK and LimitNOFILE separately in systemd units.\n")
	return 0
}

// TuneSwap implements tune-swap: reduced swapping and faster cache reclaim,
// loaded live with sysctl -p after the journaled restore inverse.
//
// Args: stdout and stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die (root) or an operational failure.
func TuneSwap(stdout, stderr io.Writer) int {
	return tuneSwap(realRunner{}, stdout, stderr)
}

func tuneSwap(r runner, stdout, stderr io.Writer) int {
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
	plan := tune.PlanSwap()
	if err := plan.Validate(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if len(plan.Writes) != 1 || len(plan.Execs) != 1 {
		_, _ = fmt.Fprintln(stderr, "tune-swap: unexpected plan shape")
		return 1
	}
	write := plan.Writes[0]
	apply := plan.Execs[0]
	w := &printer{w: stdout}
	w.Printf("Tuning swap/memory policy (%s)...\n", write.Path)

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

	mode, err := snapshotAndJournal(r, tr, write.Path, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := r.writeTarget(write.Path, write.Content, mode, true); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	_, serr, code, err := r.localRun("sudo", append([]string{apply.Command}, apply.Args...), apply.Env, nil)
	if err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	w.Printf("  swappiness=10, vfs_cache_pressure=150 (live + persistent)\n")
	return 0
}
