package commands

import (
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/beardedeagle/dgx/internal/sysctl"
	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// TuneDocker implements tune-docker: merge Docker logging, ulimit and
// runtime defaults into the daemon config and restart Docker.
func TuneDocker(stdout, stderr io.Writer) int {
	return tuneDocker(realRunner{}, stdout, stderr)
}

func tuneDocker(r runner, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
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
	w := &printer{w: stdout}
	w.Printf("Tuning docker daemon (/etc/docker/daemon.json; merged, existing keys kept)...\n")
	if !r.lookPath("docker") {
		return requireFail(stderr, "docker not found.")
	}
	// Journal service state and the daemon config BEFORE reading and
	// writing (snapshot_service + snapshot_file order).
	if _, _, err := captureService(tr, "docker"); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	snapMode, err := snapshotAndJournal(r, tr, sysctl.DockerDaemonPath, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// Read the existing config elevated (sudo cat); an absent file stands
	// in as {} exactly as the oracle seeds it.
	si, err := r.statPath(sysctl.DockerDaemonPath, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	var existing []byte
	switch si.kind {
	case "file":
		existing, err = r.readPath(sysctl.DockerDaemonPath, true)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	case "absent":
		existing = nil
	default:
		_, _ = fmt.Fprintln(stderr, "tune: tune-docker: cannot read daemon.json")
		return 1
	}
	plan, err := tune.DockerPlan(existing)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := plan.Validate(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if len(plan.Writes) != 1 || len(plan.Execs) != 1 || len(plan.Services) != 1 {
		_, _ = fmt.Fprintln(stderr, "tune-docker: unexpected plan shape")
		return 1
	}
	write := plan.Writes[0]
	// Staged dockerd --validate gate before publishing (validateStaged
	// probes dockerd --help for --validate and skips when absent, the
	// oracle's fallback allowance).
	if err := validateStaged(r, write.PublishCheck, write.Content); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := fileBaselineCapture(r, tr, tr.LogDir, "baseline-docker", write.Path); err != nil {
		return requireFail(stderr, err.Error())
	}
	printDockerRotation(w, write.Content)
	if err := r.writeTarget(write.Path, write.Content, snapMode, true); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("  Nonlogging defaults merged; nofile=1048576 and memlock=unlimited.\n")
	w.Printf("  Restarting Docker to apply the merged configuration.\n")
	// Restart last, under sudo, as the plan's single Execs step.
	step := plan.Execs[0]
	if err := systemdChange(r, step.Args...); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return requireFail(stderr, "Docker restart failed after configuration installation; restoring this run's preimage.")
	}
	return 0
}

// printDockerRotation prints the merge's rotation line the oracle's
// python prints: the log driver plus its max-size/max-file when the
// driver is json-file or local, otherwise the preserved-driver line.
func printDockerRotation(w *printer, merged []byte) {
	var cur map[string]any
	if err := json.Unmarshal(merged, &cur); err != nil {
		return
	}
	driver, _ := cur["log-driver"].(string)
	if driver == "" {
		driver = "json-file"
	}
	if driver == "json-file" || driver == "local" {
		maxSize, maxFile := "50m", "3"
		if lo, ok := cur["log-opts"].(map[string]any); ok {
			if v, ok := lo["max-size"].(string); ok {
				maxSize = v
			}
			if v, ok := lo["max-file"].(string); ok {
				maxFile = v
			}
		}
		w.Printf("  %s: rotation max-size=%s, max-file=%s (new containers).\n", driver, maxSize, maxFile)
		return
	}
	w.Printf("  %s: rotation remains managed by this driver; logging options preserved.\n", driver)
}
