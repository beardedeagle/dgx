package commands

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// Undo dispatches a recorded operation and its literal arguments. The
// caller holds the transaction lock while the operation runs.
func Undo(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		return requireFail(stderr, "usage: undo <operation> [args...]")
	}
	operation := args[0]
	rest := args[1:]
	switch operation {
	case "mesh_guard_root":
		if len(rest) != 2 || rest[0] != "abort" || !tx.ValidRunID(rest[1]) {
			return requireFail(stderr, "invalid mesh Netplan recovery record")
		}
		if err := meshGuardCall(realRunner{}, nil, "abort", rest[1]); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "mesh_stop_unit":
		if len(rest) != 1 {
			return requireFail(stderr, "invalid mesh probe service record")
		}
		if err := stopMeshUnit(realRunner{}, rest[0]); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "mesh_restore_probe_port":
		if len(rest) != 2 || !tx.ValidRunID(rest[1]) {
			return requireFail(stderr, "invalid mesh probe port record")
		}
		if err := restoreMeshProbePort(realRunner{}, rest[0], rest[1]); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "restore_service":
		if len(rest) != 3 {
			return requireFail(stderr, "undo restore_service: want unit, enabled and active")
		}
		if err := systemdRestore(realRunner{}, rest[0], rest[1], rest[2]); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "restore_governor":
		if len(rest) != 2 {
			return requireFail(stderr, "undo restore_governor: want path and previous value")
		}
		if err := restoreGovernor(rest[0], rest[1]); err != nil {
			_, _ = fmt.Fprintf(stderr, "commands: restore governor %s: %v\n", rest[0], err)
			return 1
		}
		return 0
	case "remove_docker_membership":
		if len(rest) != 1 {
			return requireFail(stderr, "undo remove_docker_membership: want user")
		}
		if err := removeDockerMembership(rest[0], stderr); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "state_set":
		if len(rest) == 0 || len(rest)%2 != 0 {
			return requireFail(stderr, "undo state_set: want key/value pairs")
		}
		var updates [][2]string
		for i := 0; i < len(rest); i += 2 {
			updates = append(updates, [2]string{rest[i], rest[i+1]})
		}
		if err := PublishPairState(os.Getenv("HOME"), updates); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "nccl_clean_move":
		if len(rest) != 2 || rest[0] != "restore" {
			return requireFail(stderr, "undo nccl_clean_move: want restore <key>")
		}
		if err := ncclCleanRestore(rest[1]); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "serving_restore":
		if code := servingRestoreUndo(stdout, stderr); code != 0 {
			return code
		}
		return 0
	case "nccl_discard_stage":
		if len(rest) != 1 {
			return requireFail(stderr, "undo nccl_discard_stage: want id")
		}
		if err := ncclDiscardStage(rest[0]); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "roce_ipv4_set":
		if len(rest) != 3 {
			return requireFail(stderr, "undo roce_ipv4_set: want name, mac and value")
		}
		if err := roceIPv4Set(rest[0], rest[1], rest[2]); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "policy_state":
		if len(rest) != 3 || rest[0] != "restore" {
			return requireFail(stderr, "undo policy_state: want restore <policy> <file>")
		}
		if err := policyStateRestore(realRunner{}, rest[1], rest[2], stdout, stderr); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "restore_mtu":
		if len(rest) != 2 || (rest[0] != "local" && !isBenchPeer(rest[0])) || !sweepTokenPattern.MatchString(rest[1]) {
			return requireFail(stderr, "invalid MTU restoration record")
		}
		if err := mtuControlRestore(realRunner{}, nil, rest[0], rest[1]); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "rollback_peer":
		if len(rest) != 3 {
			return requireFail(stderr, "undo rollback_peer: want target, executable and run id")
		}
		if err := rollbackPeer(rest[0], rest[1], rest[2], stderr); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "cleanup_peer_stage":
		if len(rest) != 2 {
			return requireFail(stderr, "undo cleanup_peer_stage: want target and executable")
		}
		if err := cleanupRecordedPeerStage(os.Getenv("RUN_DIR"), rest[0], rest[1], stderr); err != nil {
			return requireFail(stderr, fmt.Sprintf("peer cleanup on %s: %v", rest[0], err))
		}
		return 0
	case "apply_netplan":
		if len(rest) != 0 {
			return requireFail(stderr, "invalid Netplan recovery record")
		}
		if err := applyNetplan(realRunner{}); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "reload_ssh":
		if len(rest) != 0 {
			return requireFail(stderr, "invalid SSH reload record")
		}
		if err := reloadSSHD(realRunner{}); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "remount_root":
		if len(rest) != 1 {
			return requireFail(stderr, "invalid root remount record")
		}
		if _, err := tune.RemountInverseOptions(rest[0]); err != nil {
			return requireFail(stderr, err.Error())
		}
		return undoSudo(stderr, "mount", "-o", "remount,"+rest[0], "/")
	case "restore_sysctls":
		values := make([]tune.LiveValue, 0, len(rest))
		for _, assignment := range rest {
			key, value, ok := strings.Cut(assignment, "=")
			if !ok {
				return requireFail(stderr, "invalid sysctl restoration record")
			}
			values = append(values, tune.LiveValue{Key: key, Value: value})
		}
		validated, err := tune.LiveSysctlArgs(values)
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		for _, assignment := range validated {
			if code := undoSudo(stderr, "sysctl", "-w", assignment); code != 0 {
				return code
			}
		}
		return 0
	case "restore_gpu":
		if len(rest) != 2 {
			return requireFail(stderr, "invalid GPU restoration record")
		}
		argv, err := tune.GPUDeviceRestoreArgs(rest[0], rest[1])
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		return undoSudo(stderr, append([]string{"nvidia-smi"}, argv...)...)
	case "disable_tune_unit":
		if len(rest) != 1 || (rest[0] != "spark-gpu-persistence.service" && rest[0] != "spark-cpu-performance.service") {
			return requireFail(stderr, "invalid managed unit disable record")
		}
		if err := systemdChange(realRunner{}, "disable", "--now", rest[0]); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "remove_baseline":
		if len(rest) != 2 || !validBaselineCleanup(rest[0], rest[1]) {
			return requireFail(stderr, "invalid baseline removal record")
		}
		logDir := tx.LogDirFor(os.Getenv("HOME"))
		for _, name := range rest {
			if err := os.RemoveAll(filepath.Join(logDir, name)); err != nil {
				return requireFail(stderr, err.Error())
			}
		}
		return 0
	default:
		return requireFail(stderr, fmt.Sprintf("undo %s: unknown undo step", operation))
	}
}

func undoSudo(stderr io.Writer, argv ...string) int {
	_, output, code, err := (realRunner{}).localRun("sudo", argv, nil, nil)
	if err != nil || code != 0 {
		return requireFail(stderr, fmt.Sprintf("undo %s: exit %d: %v %s", argv[0], code, err, trimmedErr(output)))
	}
	return 0
}

func validBaselineCleanup(staged, published string) bool {
	if filepath.Base(staged) != staged || !strings.HasPrefix(staged, baselineStagedPrefix) || len(staged) == len(baselineStagedPrefix) {
		return false
	}
	switch published {
	case "baseline-docker", "baseline-fstab", "baseline-oom", "baseline-swap":
		return true
	}
	return false
}

// restoreGovernor replays the oracle's restore_governor: validate the
// journaled path and value against the governor allowlist, then write
// the value in place with sudo tee. The oracle's tee truncates the sysfs
// node itself; a staged temp plus rename cannot create files under sysfs
// and runs without sudo, so it can never restore a governor.
func restoreGovernor(path, prev string) error {
	if err := tune.ValidateGovernorState(path, prev); err != nil {
		return err
	}
	r := realRunner{}
	_, serr, code, err := r.localRun("sudo", []string{"tee", path}, nil, []byte(prev+"\n"))
	if err != nil {
		return err
	}
	if code != 0 {
		return fmt.Errorf("tee exit %d: %s", code, trimmedErr(serr))
	}
	return nil
}

// ncclDiscardStage replays the oracle's nccl_discard_stage: delete the
// staged build directory for the current run only, after owner checks.
func ncclDiscardStage(id string) error {
	runID := os.Getenv("SPARK_RUN_ID")
	if runID == "" {
		runID = os.Getenv("RUN_ID")
	}
	if id != runID || !validNCCLHex32(id) {
		return fmt.Errorf("commands: nccl discard: id %q does not match run", id)
	}
	home := os.Getenv("HOME")
	dir := filepath.Join(home, ".local", "share", "spark-pair-nccl", "builds", id)
	info, err := os.Lstat(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return fmt.Errorf("commands: nccl discard %s: %w", dir, err)
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return fmt.Errorf("commands: nccl discard %s: not a directory", dir)
	}
	ownerPath := filepath.Join(dir, ".spark-owner")
	if _, err := os.Lstat(ownerPath); err != nil {
		if os.IsNotExist(err) {
			if err := os.Remove(dir); err != nil {
				return fmt.Errorf("commands: nccl discard %s: %w", dir, err)
			}
			return nil
		}
		return fmt.Errorf("commands: nccl discard %s: %w", ownerPath, err)
	}
	oinfo, err := os.Lstat(ownerPath)
	if err != nil || oinfo.Mode()&os.ModeSymlink != 0 || !oinfo.Mode().IsRegular() {
		return fmt.Errorf("commands: nccl discard %s: invalid owner record", dir)
	}
	raw, err := os.ReadFile(ownerPath)
	if err != nil {
		return fmt.Errorf("commands: nccl discard %s: %w", ownerPath, err)
	}
	owner := strings.TrimSuffix(string(raw), "\n")
	if owner != nccl.BuildOwnerPrefix+id {
		return fmt.Errorf("commands: nccl discard %s: owner mismatch", dir)
	}
	if err := os.RemoveAll(dir); err != nil {
		return fmt.Errorf("commands: nccl discard %s: %w", dir, err)
	}
	return nil
}

// roceIPv4Set replays the oracle's roce_ipv4_set: MAC re-check, then sudo
// sysctl set and verify. The name allowlist keeps the journaled name from
// escaping /sys/class/net.
var roceNamePattern = regexp.MustCompile(`^[A-Za-z0-9_.-]+$`)

func roceIPv4Set(name, mac, value string) error {
	if !roceNamePattern.MatchString(name) || strings.Contains(name, "..") {
		return fmt.Errorf("commands: roce restore: invalid interface %q", name)
	}
	if value != "0" && value != "1" {
		return fmt.Errorf("commands: roce restore: invalid value %q", value)
	}
	raw, err := os.ReadFile("/sys/class/net/" + name + "/address")
	if err != nil {
		return fmt.Errorf("commands: roce restore %s: %w", name, err)
	}
	if strings.TrimSpace(string(raw)) != mac {
		return fmt.Errorf("commands: roce restore: MAC mismatch on %s", name)
	}
	r := realRunner{}
	key := "net/ipv6/conf/" + name + "/disable_ipv6"
	_, serr, code, err := r.localRun("sudo", []string{"sysctl", "-q", "-w", key + "=" + value}, nil, nil)
	if err != nil {
		return err
	}
	if code != 0 {
		return fmt.Errorf("commands: roce restore %s: sysctl exit %d: %s", name, code, trimmedErr(serr))
	}
	out, _, code, err := r.localRun("sysctl", []string{"-n", key}, nil, nil)
	if err != nil {
		return err
	}
	if code != 0 || strings.TrimSpace(out) != value {
		return fmt.Errorf("commands: roce restore: verify failed on %s", name)
	}
	return nil
}

// policyStateRestore replays the oracle's policy_state restore: validate
// the state file, then set swap sysctls or restore each OOM unit.
func policyStateRestore(r runner, policy, file string, stdout, stderr io.Writer) error {
	if policy != tune.PolicyOOM && policy != tune.PolicySwap {
		return fmt.Errorf("commands: policy restore: unknown policy %q", policy)
	}
	if file == "" || strings.ContainsAny(file, "\n\r\x00") {
		return fmt.Errorf("commands: policy restore: invalid state path %q", file)
	}
	raw, err := os.ReadFile(file)
	if err != nil {
		return fmt.Errorf("commands: policy restore %s: %w", file, err)
	}
	if err := tune.ParsePolicyState(raw, policy); err != nil {
		return err
	}
	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	if policy == tune.PolicySwap {
		for _, line := range lines {
			fields := strings.Fields(line)
			if len(fields) != 2 {
				return fmt.Errorf("commands: policy restore: bad row %q", line)
			}
			if _, _, code, err := r.localRun("sudo", []string{"sysctl", "-q", "-w", fields[0] + "=" + fields[1]}, nil, nil); err != nil || code != 0 {
				return fmt.Errorf("commands: policy restore %s: sysctl %s failed", policy, fields[0])
			}
		}
		return nil
	}
	prior := make([]servicePreimage, 0, len(lines))
	for _, line := range lines {
		fields := strings.Fields(line)
		prior = append(prior, servicePreimage{fields[0], fields[1], fields[2]})
	}

	// The OOM service can depend on its socket. Restore the enablement
	// of every unit before starting either, then reapply the masks.
	var result error
	prepared := make([]bool, len(prior))
	for i, unit := range prior {
		err := unit.prepare(r, true)
		result = errors.Join(result, err)
		prepared[i] = err == nil
	}
	for i, unit := range prior {
		if prepared[i] {
			result = errors.Join(result, unit.restoreActivity(r))
		}
	}
	for _, unit := range prior {
		result = errors.Join(result, unit.restoreMask(r))
	}
	for _, unit := range prior {
		result = errors.Join(result, unit.verify(r))
	}
	return result
}

// rollbackPeer asks the staged peer executable to recover its own run.
func rollbackPeer(target, dgxPath, runID string, stderr io.Writer) error {
	if target == "" || !tx.ValidRunID(runID) || !validPeerBinaryPath(dgxPath) {
		return fmt.Errorf("commands: rollback peer: invalid target, executable or run id")
	}
	remote := shellJoinWords([]string{dgxPath, "recover", runID, "--coordinator"})
	code, err := sshPeerRecovery(target, true, remote, stderr)
	if err != nil || code != 0 {
		return fmt.Errorf("commands: rollback peer %s (exit %d): %v", target, code, err)
	}
	return nil
}

// systemdRestore restores recorded enablement and activity before removal
// of any unit file created by the transaction.
func systemdRestore(r runner, unit, enabled, active string) error {
	if err := tune.ValidateServiceState(unit, enabled, active); err != nil {
		return err
	}
	prior := servicePreimage{unit, enabled, active}
	if enabled == "not-found" {
		if err := prior.restoreActivity(r); err != nil {
			return err
		}
		return prior.prepare(r, false)
	}
	if err := prior.prepare(r, active == "active"); err != nil {
		return err
	}
	// A failed start must still leave the original mask in place.
	activityErr := prior.restoreActivity(r)
	return errors.Join(activityErr, prior.restoreMask(r))
}

type servicePreimage struct {
	unit, enabled, active string
}

func (s servicePreimage) unitFileArgs(action string, runtime bool) []string {
	if runtime {
		return []string{action, "--runtime", s.unit}
	}
	return []string{action, s.unit}
}

func (s servicePreimage) prepare(r runner, clearMask bool) error {
	var steps [][]string
	if s.enabled == "not-found" {
		// A persistent enablement link can hide runtime enablement.
		// Recheck before disabling the second scope in case the unit disappeared.
		for _, runtime := range []bool{false, true} {
			enabled, _, err := queryUnitVerdicts(r, s.unit)
			if err != nil {
				return err
			}
			if enabled == "not-found" {
				break
			}
			if err := systemdChange(r, s.unitFileArgs("disable", runtime)...); err != nil {
				return fmt.Errorf("commands: restore %s: %w", s.unit, err)
			}
		}
		steps = append(steps, []string{"daemon-reload"})
	} else {
		steps = append(steps, []string{"daemon-reload"})
		switch s.enabled {
		case "enabled", "enabled-runtime":
			steps = append(steps, []string{"unmask", s.unit})
			if s.enabled == "enabled-runtime" {
				steps = append(steps, []string{"disable", s.unit})
			}
			steps = append(steps, s.unitFileArgs("enable", s.enabled == "enabled-runtime"))
		case "disabled", "masked", "masked-runtime":
			steps = append(steps, []string{"disable", s.unit})
			if clearMask && strings.HasPrefix(s.enabled, "masked") {
				steps = append(steps, s.unitFileArgs("unmask", s.enabled == "masked-runtime"))
			}
		}
	}
	for _, step := range steps {
		if err := systemdChange(r, step...); err != nil {
			return fmt.Errorf("commands: restore %s: %w", s.unit, err)
		}
	}
	return nil
}

func (s servicePreimage) restoreActivity(r runner) error {
	if s.enabled == "not-found" {
		_, active, err := queryUnitVerdicts(r, s.unit)
		if err != nil || active == "inactive" || active == "unknown" {
			return err
		}
		return systemdChange(r, "stop", s.unit)
	}
	if s.active != "active" {
		return systemdChange(r, "stop", s.unit)
	}
	if strings.HasSuffix(s.unit, ".socket") {
		return systemdChange(r, "start", s.unit)
	}
	return systemdChange(r, "restart", s.unit)
}

func (s servicePreimage) restoreMask(r runner) error {
	if !strings.HasPrefix(s.enabled, "masked") {
		return nil
	}
	return systemdChange(r, s.unitFileArgs("mask", s.enabled == "masked-runtime")...)
}

func (s servicePreimage) verify(r runner) error {
	enabled, active, err := queryUnitVerdicts(r, s.unit)
	if err != nil {
		return err
	}
	enablementMatches := enabled == s.enabled || s.enabled == "not-found" && enabled == "disabled"
	activityMatches := active == s.active || s.active != "active" && active == "inactive"
	if !enablementMatches || !activityMatches {
		return fmt.Errorf("commands: restore %s: expected %s/%s, got %s/%s", s.unit, s.enabled, s.active, enabled, active)
	}
	return nil
}

// removeDockerMembership replays the oracle's remove_docker_membership.
func removeDockerMembership(user string, stderr io.Writer) error {
	r := realRunner{}
	out, _, code, err := r.localRun("id", []string{"-nG", user}, nil, nil)
	if err != nil || code != 0 {
		return fmt.Errorf("commands: remove docker membership %s: id (exit %d): %w", user, code, err)
	}
	for _, tok := range strings.Fields(out) {
		if tok == "docker" {
			if _, _, code, err := r.localRun("sudo", []string{"gpasswd", "-d", user, "docker"}, nil, nil); err != nil || code != 0 {
				return fmt.Errorf("commands: remove docker membership %s (exit %d): %w", user, code, err)
			}
			return nil
		}
	}
	_ = stderr
	return nil
}

// ncclCleanRestore replays nccl_clean_move restore for one trash key: the
// quarantined file or directory moves back from the run's nccl-trash.
func ncclCleanRestore(key string) error {
	home := os.Getenv("HOME")
	logDir := tx.LogDirFor(home)
	runID := os.Getenv("SPARK_RUN_ID")
	if runID == "" {
		runID = os.Getenv("RUN_ID")
	}
	if !tx.ValidRunID(runID) {
		return fmt.Errorf("commands: nccl clean restore: bad run id %q", runID)
	}
	runDir := filepath.Join(logDir, "run-"+runID)
	if _, err := os.Stat(filepath.Join(logDir, "accepted-"+runID)); err == nil {
		runDir = filepath.Join(logDir, "accepted-"+runID)
	}
	return ncclCleanMove("restore", key, home, logDir, &tx.Tx{RunDir: runDir})
}

func validNCCLHex32(s string) bool {
	if len(s) != 32 {
		return false
	}
	for _, c := range s {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

// Under the parent recovery lock, accepting or arming a second
// transaction would fail and would interfere with the recorded decision.
func servingRestoreUndo(stdout, stderr io.Writer) int {
	runID := os.Getenv("SPARK_RUN_ID")
	if runID == "" {
		runID = os.Getenv("RUN_ID")
	}
	if !tx.ValidRunID(runID) {
		_, _ = fmt.Fprintf(stderr, "commands: serving restore: invalid run id %q\n", runID)
		return 1
	}
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	decision, _, err := tx.DecisionRecord(logDir, runID)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if decision == tx.DecisionAccepted {
		return 0
	}
	ret, err := loadRetainedServingState(filepath.Join(logDir, "run-"+runID))
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "commands: serving restore: read retained state: %v\n", err)
		return 1
	}
	if ret == nil {
		_, _ = fmt.Fprintln(stderr, "commands: serving restore: missing retained state")
		return 1
	}
	if err := replayServingRestore(realRunner{}, resolveServeHost(), resolveServeEnv(), ret, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	_ = stdout
	return 0
}

// replayServingRestore mirrors serving_restore: stop replacements, put the
// retained originals back (name + run state), reading live state as it goes.
func replayServingRestore(r runner, h serveHost, env serveEnv, ret *retainedState, stderr io.Writer) error {
	if ret == nil {
		return nil
	}
	failed := false
	for _, entry := range ret.hosts {
		host, svc := parseRetainEntry(entry, ret.service)
		target := retainedServingTarget(h, host)
		id, err := servingID(r, env, host, target, svc)
		if err != nil {
			failed = true
			continue
		}
		if id == "" || id == ret.old[entry] {
			continue
		}
		if err := servingOwned(r, env, host, target, id, svc, ret.txID); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			failed = true
			continue
		}
		if err := removeServingContainer(r, env, target, host, svc, id, true); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			failed = true
		}
	}
	if failed {
		return fmt.Errorf("Container recovery pending: could not stop every replacement; originals retained.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	for _, entry := range ret.hosts {
		host, svc := parseRetainEntry(entry, ret.service)
		target := retainedServingTarget(h, host)
		old := ret.old[entry]
		if old == "" {
			continue
		}
		if err := servingOwned(r, env, host, target, old, svc, ""); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			failed = true
			continue
		}
		name, _, code, err := servingDocker(r, env, target, host, "inspect", "-f", "{{.Name}}", old)
		if err != nil || code != 0 {
			failed = true
			continue
		}
		switch strings.TrimSpace(name) {
		case "/spark-" + svc:
		case "/spark-" + svc + ".previous-" + ret.txID:
			if _, _, code, err := servingDocker(r, env, target, host, "rename", old, "spark-"+svc); err != nil || code != 0 {
				failed = true
			}
		default:
			_, _ = fmt.Fprintf(stderr, "Original identity/name changed on %s: %s (%s)\n", host, old, strings.TrimSpace(name))
			failed = true
		}
	}
	if failed {
		return fmt.Errorf("Container recovery pending: original names could not all be restored.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	for _, entry := range ret.hosts {
		host, _ := parseRetainEntry(entry, ret.service)
		target := retainedServingTarget(h, host)
		old := ret.old[entry]
		if old == "" {
			continue
		}
		action := "stop"
		if ret.running[entry] == "true" {
			action = "start"
		}
		if _, _, code, err := servingDocker(r, env, target, host, action, old); err != nil || code != 0 {
			failed = true
		}
	}
	if failed {
		return fmt.Errorf("Container recovery pending: check the logged original IDs and running states.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	return nil
}
