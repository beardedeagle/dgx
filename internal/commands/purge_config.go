package commands

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/sysctl"
	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// purgeNetplanTargets selects the fabric netplan removals for one layout.
// An existing (externally owned) fabric keeps every file; a direct layout
// removes only the direct file, switched only the switched file. An empty
// layout (unpaired) removes both managed candidates.
func purgeNetplanTargets(layout string) []string {
	switch layout {
	case "existing":
		return nil
	case "direct":
		return []string{"/etc/netplan/40-spark-direct.yaml", sysctl.RoCEIPv4ConfPath}
	case "switched":
		return []string{"/etc/netplan/40-cx7.yaml", sysctl.RoCEIPv4ConfPath}
	default:
		return []string{"/etc/netplan/40-cx7.yaml", "/etc/netplan/40-spark-direct.yaml", sysctl.RoCEIPv4ConfPath}
	}
}

// purgeDockerContainer stops and removes one serving container. An absent
// container is tolerated (idempotent purge); a present container is removed
// only when dgx owns it, and a stop/removal failure is reported.
func purgeDockerContainer(r runner, name string, stderr io.Writer) bool {
	out, _, code, err := r.localRun("docker", []string{"ps", "-a", "--no-trunc", "--filter", "name=^/" + name + "$", "--format", "{{.ID}}"}, nil, nil)
	id := strings.TrimSpace(out)
	if err != nil || code != 0 {
		_, _ = fmt.Fprintf(stderr, "commands: purge: cannot identify container %s (exit %d): %v\n", name, code, err)
		return false
	}
	if id == "" {
		return true
	}
	service := strings.TrimPrefix(name, "spark-")
	env := resolveServeEnv()
	if err := servingOwned(r, env, "local", "", id, service, ""); err != nil {
		_, _ = fmt.Fprintf(stderr, "Preserving unmanaged container %s (%s)\n", id, name)
		return true
	}
	if _, serr, code, err := r.localRun("docker", []string{"stop", "-t", "5", id}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprintf(stderr, "%s", serr)
		}
		_, _ = fmt.Fprintf(stderr, "commands: purge: stop container %s\n", name)
		return false
	}
	if service == "ray-gateway" {
		if err := removeServingContainer(r, env, "", "local", service, id, true); err != nil {
			_, _ = fmt.Fprintf(stderr, "commands: purge: remove container %s: %v\n", name, err)
			return false
		}
		return true
	}
	if _, serr, code, err := r.localRun("docker", []string{"rm", "-f", id}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprintf(stderr, "%s", serr)
		}
		_, _ = fmt.Fprintf(stderr, "commands: purge: remove container %s\n", name)
		return false
	}
	return true
}

// purgeConfig removes the local managed system config (the oracle's
// purge_local config phase). Policy baselines, serving containers and the
// sshd drop-in removal are omitted here; see RunCommand's gap list and the
// file header for what purgeLocal skips and why.
func purgeConfig(r runner, stdout, stderr io.Writer) int {
	// O1: serving containers, fabric netplan/hosts, RoCE undo, sshd
	// hardening and first-tune baselines must all go before the
	// "all removed" line is printed.
	if err := roceRestoreDirect(r, stdout, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if r.lookPath("docker") {
		for _, name := range []string{"spark-ray-gateway", "spark-vllm", "spark-sglang"} {
			if !purgeDockerContainer(r, name, stderr) {
				return 1
			}
		}
	}
	// Fabric netplan removal honors the recorded layout: an existing
	// (externally owned) fabric keeps its files and addresses.
	layout := stateGet("fabric_layout")
	netplans := purgeNetplanTargets(layout)
	if layout == "direct" {
		if err := meshNetplanRemoveDirect(r); err != nil {
			return requireFail(stderr, err.Error())
		}
		netplans = nil
	}
	for _, p := range netplans {
		if _, _, code, err := r.localRun("sudo", []string{"rm", "-f", p}, nil, nil); err != nil || code != 0 {
			_, _ = fmt.Fprintln(stderr, "commands: purge: remove fabric netplan")
			return 1
		}
	}
	_ = stdout
	// Undo the sshd hardening: strip marker Includes, remove drop-in/record
	// (oracle sshd_config_edit remove), then validate below.
	if err := removeSSHDHardening(r); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, _, code, err := r.localRun("sudo", []string{"sshd", "-t"}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: sshd -t")
		return 1
	}
	// sysctl_roce undo: remove the RoCE IPv4 conf and reload.
	_, _, _, _ = r.localRun("sudo", []string{"rm", "-f", sysctl.RoCEIPv4ConfPath}, nil, nil)
	remove := []string{sysctl.SysctlConfPath, sysctl.LimitsConfPath}
	args := append([]string{"rm", "-f"}, remove...)
	if _, _, code, err := r.localRun("sudo", args, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: remove tune files")
		return 1
	}
	// The unit may already be absent during a purge retry.
	_ = systemdChange(r, "disable", "--now", "spark-gpu-persistence.service")
	if _, _, code, err := r.localRun("sudo", []string{"rm", "-f", sysctl.GPUPersistenceUnitPath}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: remove gpu unit")
		return 1
	}
	if _, _, code, err := r.localRun("sudo", []string{"rm", "-f", "/etc/systemd/system/ollama.service.d/20-spark-pair.conf"}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: remove ollama drop-in")
		return 1
	}
	if err := systemdChange(r, "daemon-reload"); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if err := reloadSSHD(r); err != nil {
		_, _ = fmt.Fprintln(stderr, "commands: purge: reload sshd")
		return 1
	}
	if serviceRunning(r, "ollama") {
		if err := systemdChange(r, "restart", "ollama"); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
	}
	// Restore swap/oom policy baselines when present.
	for _, policy := range []string{tune.PolicySwap, tune.PolicyOOM} {
		if err := restorePolicyBaseline(r, tx.LogDirFor(os.Getenv("HOME")), policy, stdout, stderr); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	// Restore the saved fstab baseline before remounting.
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	fstabBase := filepath.Join(logDir, "baseline-fstab")
	if _, err := os.Lstat(fstabBase); err == nil {
		if err := restoreFileBaseline(r, logDir, "baseline-fstab", "/etc/fstab"); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if _, serr, code, err := r.localRun("sudo", []string{"mount", "-o", "remount,relatime", "/"}, nil, nil); err != nil || code != 0 {
			if serr != "" {
				_, _ = fmt.Fprint(stderr, serr)
			}
			return 1
		}
		if err := os.RemoveAll(fstabBase); err != nil {
			return requireFail(stderr, err.Error())
		}
	} else if !os.IsNotExist(err) {
		return requireFail(stderr, err.Error())
	}
	// CPU performance unit (when installed); the missing-unit disable
	// is tolerated like the original's grep guard.
	_ = systemdChange(r, "disable", "--now", "spark-cpu-performance.service")
	if _, _, code, err := r.localRun("sudo", []string{"rm", "-f", sysctl.CPUPerformanceUnitPath}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: remove cpu unit")
		return 1
	}
	// Restore the saved Docker configuration before restarting the daemon.
	dockerBase := filepath.Join(logDir, "baseline-docker")
	if _, err := os.Lstat(dockerBase); err == nil {
		if err := restoreFileBaseline(r, logDir, "baseline-docker", sysctl.DockerDaemonPath); err != nil {
			return requireFail(stderr, err.Error())
		}
		// dockerd --validate gate (skipped when --validate is absent,
		// exactly as validateStaged does for tune-docker).
		if _, _, code, err := r.localRun("sudo", []string{"dockerd", "--help"}, nil, nil); err == nil && code == 0 {
			cfgStat, _ := r.statPath(sysctl.DockerDaemonPath, true)
			if cfgStat.kind == "file" {
				// Validated via validateStaged against the restored bytes.
				restored, err := r.readPath(sysctl.DockerDaemonPath, true)
				if err != nil {
					_, _ = fmt.Fprintln(stderr, err.Error())
					return 1
				}
				if err := validateStaged(r, tune.PublishCheckDockerdValidate, restored); err != nil {
					_, _ = fmt.Fprintln(stderr, err.Error())
					return 1
				}
			}
		}
		if err := systemdChange(r, "restart", "docker"); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
		if err := os.RemoveAll(dockerBase); err != nil {
			return requireFail(stderr, err.Error())
		}
	} else if !os.IsNotExist(err) {
		return requireFail(stderr, err.Error())
	}
	// Shell init block and fabric env.
	bashrc := filepath.Join(os.Getenv("HOME"), ".bashrc")
	if r.fileExists(bashrc) {
		raw, err := r.readPath(bashrc, false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		filtered := removeManagedBlock(string(raw))
		if !bytes.Equal([]byte(filtered), raw) {
			if err := r.writeTarget(bashrc, []byte(filtered), 0o644, false); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
		}
	}
	for _, p := range []string{
		filepath.Join(os.Getenv("HOME"), ".spark-fabric.env"),
		filepath.Join(os.Getenv("HOME"), ".spark-fabric.systemd.env"),
	} {
		if _, _, code, err := r.localRun("rm", []string{"-f", p}, nil, nil); err != nil || code != 0 {
			_, _ = fmt.Fprintln(stderr, "commands: purge: remove env")
			return 1
		}
	}
	_ = stdout
	return 0
}

// removeManagedBlock strips spark-pair managed blocks, mirroring the
// oracle's `sed -i '/^# spark-pair-begin$/, /^# spark-pair-end$/d'`.
func removeManagedBlock(text string) string {
	var out []string
	managed := false
	for _, line := range strings.SplitAfter(text, "\n") {
		trim := strings.TrimSuffix(line, "\n")
		switch trim {
		case "# spark-pair-begin":
			managed = true
			continue
		case "# spark-pair-end":
			managed = false
			continue
		}
		if managed {
			continue
		}
		out = append(out, line)
	}
	return strings.Join(out, "")
}
