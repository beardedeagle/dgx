// tune-gpu: enable GPU persistence through a systemd unit
// (cmd_tune_gpu -> install_tune_gpu).
//
// Flow mirrors the oracle: arm the transaction, require a regular user,
// validate sudo (`sudo -v`), die when nvidia-smi is absent, print the
// "Enabling" line, run the unprivileged pre-query and journal one
// `sudo nvidia-smi -i <idx> -pm <0|1>` inverse per observed device (in query
// order), capture the unit's service state and journal its restore inverse,
// snapshot the unit file and journal its restore, publish the unit through
// writeTarget, then daemon-reload/enable/restart under sudo and re-run the
// unprivileged verify query: every observed device must read Enabled and
// every pre-query device must reappear, or the oracle's per-device die texts
// fire. The armed transaction is left held: dispatch accepts on success and
// rolls back on failure, so this function never calls tx.Release and never
// reaches the commands-side mutex (tx owns the mutation lock here; taking
// both would self-deadlock on the same lock file).
//
// Divergences from the oracle, deliberate and documented:
//   - The oracle journals `sudo systemctl disable --now <unit>` right after
//     the write; the port omits it. The always-journaled restore_service
//     inverse already covers a rolled-back fresh install (its not-found
//     branch stops the unit before the unit file is restored away), so the
//     line is redundant for rollback correctness.
//   - Exec stdout is discarded (the oracle's enable is >/dev/null; other
//     steps print nothing visible on success) and exec stderr is forwarded
//     only on failure, like tune-swap's apply step.
//   - The queries run unprivileged exactly as in the oracle (no sudo).
package commands

import (
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// TuneGPU implements tune-gpu: enable GPU persistence through a systemd unit.
//
// Args: stdout and stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die (root, missing nvidia-smi, unreadable
// or unverified persistence state) or an operational failure (arm, sudo
// validation, capture, journal, write, exec). The held transaction is left
// for the dispatch tail (accept on 0, rollback on 1).
func TuneGPU(stdout, stderr io.Writer) int {
	return tuneGPU(realRunner{}, stdout, stderr)
}

func tuneGPU(r runner, stdout, stderr io.Writer) int {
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
	plan := tune.PlanGPU()
	if err := plan.Validate(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if len(plan.Writes) != 1 || len(plan.PreExecs) != 1 || len(plan.Execs) != 4 || len(plan.Services) != 1 {
		_, _ = fmt.Fprintln(stderr, "tune-gpu: unexpected plan shape")
		return 1
	}
	write := plan.Writes[0]
	if !r.lookPath("nvidia-smi") {
		return requireFail(stderr, "nvidia-smi not found.")
	}
	w := &printer{w: stdout}
	w.Printf("Enabling GPU persistence mode (systemd unit)...\n")

	// Pre-query (unprivileged): one restore inverse per observed device,
	// journaled before the service capture and the write, in query order.
	preOut, ok := runGPUQuery(r, plan.PreExecs[0], stderr)
	if !ok {
		return 1
	}
	remaining := map[string]bool{}
	for _, line := range outputLines(preOut) {
		index, mode, ok := parseGPUQueryLine(line)
		if !ok {
			return requireFail(stderr, "Cannot read GPU persistence state.")
		}
		args, err := tune.GPUDeviceRestoreArgs(index, mode)
		if err != nil {
			return requireFail(stderr, "Cannot read GPU persistence state.")
		}
		remaining[index] = true
		inverse := "sudo nvidia-smi " + strings.Join(args, " ")
		if err := tr.Journal(inverse); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}

	if _, _, err := captureService(r, tr, plan.Services[0].Unit); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	snapMode, err := snapshotAndJournal(r, tr, write.Path, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := r.writeTarget(write.Path, write.Content, snapMode, true); err != nil {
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
	// Post-restart verify query (unprivileged): every observed device must
	// read Enabled and every pre-query device must reappear.
	postOut, ok := runGPUQuery(r, plan.Execs[3], stderr)
	if !ok {
		return 1
	}
	for _, line := range outputLines(postOut) {
		index, mode, ok := parseGPUQueryLine(line)
		if !ok || mode != "Enabled" || !remaining[index] {
			return requireFail(stderr, "GPU persistence verification failed.")
		}
		delete(remaining, index)
	}
	if len(remaining) != 0 {
		return requireFail(stderr, "GPU persistence verification omitted a device.")
	}
	w.Printf("  persistence mode on, and re-applied at every boot.\n")
	return 0
}

// runGPUQuery runs one nvidia-smi query step unprivileged (the oracle's
// query invocations carry no sudo) and reports whether it succeeded. On
// failure it forwards the tool's stderr (the oracle leaves query stderr
// visible) and returns ok=false, mirroring `modes=$(...) || return`.
func runGPUQuery(r runner, step tune.ExecReq, stderr io.Writer) (string, bool) {
	stdout, serr, code, err := r.localRun(step.Command, step.Args, step.Env, nil)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return "", false
	}
	if code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return "", false
	}
	return stdout, true
}

// parseGPUQueryLine splits one --query-gpu=index,persistence_mode CSV line
// and strips all spaces (the oracle's ${var// /} normalization). It reports
// whether the line carried a comma; index/mode allowlisting lives in
// tune.GPUDeviceRestoreArgs.
func parseGPUQueryLine(line string) (index, mode string, ok bool) {
	comma := strings.Index(line, ",")
	if comma < 0 {
		return "", "", false
	}
	return strings.ReplaceAll(line[:comma], " ", ""), strings.ReplaceAll(line[comma+1:], " ", ""), true
}
