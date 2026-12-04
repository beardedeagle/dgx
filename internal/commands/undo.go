package commands

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// Recorded undo steps: bare shell-function inverses written by the journal
// (restore_service, restore_governor, remove_docker_membership, state_set,
// nccl_clean_move, serving_restore, nccl_discard_stage, roce_ipv4_set,
// policy_state, mtu_rollback, rollback_peer) are replayed by Rollback as
// self-executions of this _undo dispatcher, so every journal entry is
// runnable by the Go binary on its own. tx.runInverse performs that
// translation at replay time, which also makes oracle-written journals
// playable. Undo steps run under the parent's mutation lock; like
// _restore-snapshot they never arm or take the lock themselves.

// Undo implements _undo: the recorded-undo dispatcher Rollback replays.
// The first argument names the undo step; the rest are its saved inputs.
//
// Args: args start with the function name (restore_service,
// restore_governor, remove_docker_membership, state_set, nccl_clean_move,
// serving_restore, nccl_discard_stage, roce_ipv4_set, policy_state,
// mtu_rollback, rollback_peer); stdout/stderr receive output.
//
// Returns: 0 when the undo step completed; 1 otherwise.
func Undo(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		return requireFail(stderr, "usage: undo <function> [args...]")
	}
	fn := args[0]
	rest := args[1:]
	switch fn {
	case "restore_service":
		if len(rest) != 3 {
			return requireFail(stderr, "undo restore_service: want unit, enabled and active")
		}
		if err := restoreService(rest[0], rest[1], rest[2], stdout, stderr); err != nil {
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
	case "mtu_rollback":
		if len(rest) != 0 {
			return requireFail(stderr, "undo mtu_rollback: want no arguments")
		}
		if err := mtuRollback(realRunner{}, stderr); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "rollback_peer":
		if len(rest) != 4 {
			return requireFail(stderr, "undo rollback_peer: want target, script, control and run id")
		}
		if err := rollbackPeer(rest[0], rest[3], stderr); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	default:
		return requireFail(stderr, fmt.Sprintf("undo %s: unknown undo step", fn))
	}
}

// restoreService replays the oracle's restore_service via runner argv.
func restoreService(unit, enabled, active string, stdout, stderr io.Writer) error {
	r := realRunner{}
	return systemdRestore(r, unit, enabled, active, stdout, stderr)
}

// restoreGovernor replays the oracle's restore_governor: validate the
// journaled path and value against the governor allowlist, then write
// the value in place with sudo tee. The oracle's tee truncates the sysfs
// node itself; a staged temp plus rename cannot create files under sysfs
// and runs without sudo, so it can never restore a governor.
func restoreGovernor(path, prev string) error {
	if _, err := tune.GovernorRestoreInverse(path, prev); err != nil {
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
	if strings.TrimSuffix(string(raw), "\n") != "spark-pair-nccl-v1 "+id {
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
	for _, line := range lines {
		fields := strings.Fields(line)
		if len(fields) != 3 {
			return fmt.Errorf("commands: policy restore: bad row %q", line)
		}
		if err := systemdRestore(r, fields[0], fields[1], fields[2], stdout, stderr); err != nil {
			return err
		}
	}
	return nil
}

// mtuRollback replays the oracle's mtu_rollback: restore the helper on
// every MTU node recorded in the run context.
func mtuRollback(r runner, stderr io.Writer) error {
	runID := os.Getenv("SPARK_RUN_ID")
	if runID == "" {
		runID = os.Getenv("RUN_ID")
	}
	if !tx.ValidRunID(runID) {
		return fmt.Errorf("commands: mtu rollback: bad run id %q", runID)
	}
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	runDir := filepath.Join(logDir, "run-"+runID)
	raw, err := os.ReadFile(filepath.Join(runDir, "context"))
	if err != nil {
		return fmt.Errorf("commands: mtu rollback: read context: %w", err)
	}
	token := ""
	var nodes []string
	for _, line := range strings.Split(string(raw), "\n") {
		if idx := strings.Index(line, "MTU_TOKEN="); idx >= 0 {
			if v, err := unquoteContextValue(strings.TrimSpace(line[idx+len("MTU_TOKEN="):])); err == nil {
				token = v
			}
		}
		if idx := strings.Index(line, "MTU_NODES="); idx >= 0 {
			// Extract quoted values in order.
			rest := line[idx+len("MTU_NODES="):]
			nodes = append(nodes, extractQuoted(rest)...)
		}
	}
	if token == "" || len(nodes) == 0 {
		return fmt.Errorf("commands: mtu rollback: missing token or nodes")
	}
	failed := false
	for _, node := range nodes {
		if err := mtuControlRestore(r, nil, node, token); err != nil {
			_, _ = fmt.Fprintf(stderr, "MTU recovery pending on %s.\n", node)
			failed = true
		}
	}
	if failed {
		return fmt.Errorf("commands: mtu rollback: one or more nodes failed")
	}
	return nil
}

// extractQuoted returns every single/double-quoted token in order.
func extractQuoted(s string) []string {
	var out []string
	var b strings.Builder
	inSingle, inDouble := false, false
	esc := false
	for _, r := range s {
		switch {
		case esc:
			b.WriteRune(r)
			esc = false
		case r == '\\' && (inSingle || inDouble):
			esc = true
		case r == '\'' && !inDouble:
			if inSingle {
				out = append(out, b.String())
				b.Reset()
			}
			inSingle = !inSingle
		case r == '"' && !inSingle:
			if inDouble {
				out = append(out, b.String())
				b.Reset()
			}
			inDouble = !inDouble
		case inSingle || inDouble:
			b.WriteRune(r)
		}
	}
	return out
}

// rollbackPeer replays the oracle's rollback_peer for one peer: stage the
// current binary and run its coordinator recovery.
func rollbackPeer(target, runID string, stderr io.Writer) error {
	if target == "" || !tx.ValidRunID(runID) {
		return fmt.Errorf("commands: rollback peer: bad target or run id")
	}
	dgxPath, _, err := stagePeerBinary(target)
	if err != nil {
		return err
	}
	remote := shellJoinWords([]string{dgxPath, "recover", runID, "--coordinator"})
	code, err := sshPeerTTY(target, true, remote, nil, io.Discard, stderr)
	if err != nil || code != 0 {
		return fmt.Errorf("commands: rollback peer %s (exit %d): %v", target, code, err)
	}
	return nil
}

// systemdRestore mirrors restore_service's not-found and enablement arms.
func systemdRestore(r runner, unit, enabled, active string, stdout, stderr io.Writer) error {
	if enabled == "not-found" {
		current, _, code, err := r.localRun("systemctl", []string{"is-active", unit}, nil, nil)
		if err == nil && code == 0 && strings.TrimSpace(current) == "active" {
			if _, _, code, err := r.localRun("sudo", []string{"systemctl", "stop", unit}, nil, nil); err != nil || code != 0 {
				return fmt.Errorf("commands: restore %s: stop (exit %d): %w", unit, code, err)
			}
		}
		if _, _, code, err := r.localRun("sudo", []string{"systemctl", "disable", unit}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: disable (exit %d): %w", unit, code, err)
		}
		if _, _, code, err := r.localRun("sudo", []string{"systemctl", "daemon-reload"}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: daemon-reload (exit %d): %w", unit, code, err)
		}
		return nil
	}
	if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "daemon-reload"}, nil, nil); err != nil || code != 0 {
		return fmt.Errorf("commands: restore %s: daemon-reload (exit %d): %s", unit, code, strings.TrimRight(serr, "\n"))
	}
	switch enabled {
	case "enabled":
		if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "unmask", unit}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: unmask (exit %d): %s", unit, code, strings.TrimRight(serr, "\n"))
		}
		if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "enable", unit}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: enable (exit %d): %s", unit, code, strings.TrimRight(serr, "\n"))
		}
	case "enabled-runtime":
		if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "disable", unit}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: disable (exit %d): %s", unit, code, strings.TrimRight(serr, "\n"))
		}
		if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "enable", "--runtime", unit}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: enable (exit %d): %s", unit, code, strings.TrimRight(serr, "\n"))
		}
	case "disabled", "masked", "masked-runtime":
		if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "disable", unit}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: disable (exit %d): %s", unit, code, strings.TrimRight(serr, "\n"))
		}
	case "static", "indirect", "generated", "transient", "alias":
	default:
		return fmt.Errorf("commands: restore %s: Unknown previous enablement %s", unit, enabled)
	}
	// Activity arm (no phase arg: the full "all" restore).
	if active == "active" {
		if enabled == "masked" || enabled == "masked-runtime" {
			if _, _, _, err := r.localRun("sudo", []string{"systemctl", "unmask", unit}, nil, nil); err != nil {
				return fmt.Errorf("commands: restore %s: unmask: %w", unit, err)
			}
		}
		if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "restart", unit}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: restart (exit %d): %s", unit, code, strings.TrimRight(serr, "\n"))
		}
	} else {
		if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "stop", unit}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: stop (exit %d): %s", unit, code, strings.TrimRight(serr, "\n"))
		}
	}
	switch enabled {
	case "masked":
		if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "mask", unit}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: mask (exit %d): %s", unit, code, strings.TrimRight(serr, "\n"))
		}
	case "masked-runtime":
		if _, serr, code, err := r.localRun("sudo", []string{"systemctl", "mask", "--runtime", unit}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: restore %s: mask (exit %d): %s", unit, code, strings.TrimRight(serr, "\n"))
		}
	}
	_ = stdout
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
	var path string
	switch {
	case strings.HasPrefix(key, "build/"):
		id := strings.TrimPrefix(key, "build/")
		if !validNCCLHex32(id) {
			return fmt.Errorf("commands: nccl clean restore: bad build key %q", key)
		}
		path = filepath.Join(home, ".local", "share", "spark-pair-nccl", "builds", id)
	case strings.HasPrefix(key, "detail/"):
		name := strings.TrimPrefix(key, "detail/")
		if !strings.HasSuffix(name, ".log") {
			return fmt.Errorf("commands: nccl clean restore: bad detail key %q", key)
		}
		path = filepath.Join(home, ".local", "share", "spark-pair-nccl", "details", name)
	case strings.HasPrefix(key, "log/"):
		name := strings.TrimPrefix(key, "log/")
		if !MatchRunLogName(name) {
			return fmt.Errorf("commands: nccl clean restore: bad log key %q", key)
		}
		path = filepath.Join(logDir, name)
	default:
		return fmt.Errorf("commands: nccl clean restore: bad key %q", key)
	}
	saved := filepath.Join(runDir, "nccl-trash", strings.ReplaceAll(key, "/", "."))
	if _, err := os.Lstat(saved); err != nil {
		return nil
	}
	if _, err := os.Lstat(path); err == nil {
		return fmt.Errorf("commands: nccl clean restore: %s already present", path)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return fmt.Errorf("commands: nccl clean restore: %w", err)
	}
	return os.Rename(saved, path)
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

// servingRestoreUndo replays serving_restore from the run's persisted
// retained state (<RunDir>/serving-retained.json, written by
// servingRetain). The run is identified by SPARK_RUN_ID and its directory
// is resolved without taking the mutation lock: this child runs under the
// parent recover's lock, exactly like _restore-snapshot, so a second
// acquire would fail with "another mutating invocation".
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
	runDir := filepath.Join(logDir, "run-"+runID)
	if _, err := os.Stat(filepath.Join(logDir, "accepted-"+runID)); err == nil {
		runDir = filepath.Join(logDir, "accepted-"+runID)
	}
	raw, err := os.ReadFile(filepath.Join(runDir, "serving-retained.json"))
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "commands: serving restore: read retained state: %v\n", err)
		return 1
	}
	var saved struct {
		Service string            `json:"service"`
		TXID    string            `json:"txid"`
		Hosts   []string          `json:"hosts"`
		Old     map[string]string `json:"old"`
		Running map[string]string `json:"running"`
	}
	if err := json.Unmarshal(raw, &saved); err != nil {
		_, _ = fmt.Fprintf(stderr, "commands: serving restore: parse retained state: %v\n", err)
		return 1
	}
	ret := &retainedState{
		service: saved.Service,
		txID:    saved.TXID,
		hosts:   saved.Hosts,
		old:     saved.Old,
		running: saved.Running,
		fresh:   map[string]string{},
	}
	h := resolveServeHost()
	env := resolveServeEnv()
	if err := replayServingRestore(realRunner{}, h, env, ret, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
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
	for _, entry := range ret.hosts {
		host, svc := parseRetainEntry(entry, ret.service)
		target := ""
		if host != "local" {
			target = transferTarget(h, host)
		}
		id, err := servingID(r, env, host, target, svc)
		if err != nil {
			return fmt.Errorf("Container recovery pending: could not stop every replacement; originals retained.") //nolint:staticcheck // verbatim oracle diagnostic
		}
		if id == "" || id == ret.old[entry] {
			continue
		}
		if servingOwned(r, env, host, target, id, svc, ret.txID) == nil {
			if _, _, code, err := servingDocker(r, env, target, host, "rm", "-f", id); err != nil || code != 0 {
				return fmt.Errorf("Container recovery pending: could not stop every replacement; originals retained.") //nolint:staticcheck // verbatim oracle diagnostic
			}
		}
	}
	for _, entry := range ret.hosts {
		host, svc := parseRetainEntry(entry, ret.service)
		target := ""
		if host != "local" {
			target = transferTarget(h, host)
		}
		old := ret.old[entry]
		if old == "" {
			continue
		}
		name, _, code, err := servingDocker(r, env, target, host, "inspect", "-f", "{{.Name}}", old)
		if err != nil || code != 0 {
			return fmt.Errorf("Container recovery pending: original names could not all be restored.") //nolint:staticcheck // verbatim oracle diagnostic
		}
		switch strings.TrimSpace(name) {
		case "/spark-" + svc:
		case "/spark-" + svc + ".previous-" + ret.txID:
			if _, _, code, err := servingDocker(r, env, target, host, "rename", old, "spark-"+svc); err != nil || code != 0 {
				return fmt.Errorf("Container recovery pending: original names could not all be restored.") //nolint:staticcheck // verbatim oracle diagnostic
			}
		default:
			_, _ = fmt.Fprintf(stderr, "Original identity/name changed on %s: %s (%s)\n", host, old, strings.TrimSpace(name))
		}
	}
	for _, entry := range ret.hosts {
		host, svc := parseRetainEntry(entry, ret.service)
		target := ""
		if host != "local" {
			target = transferTarget(h, host)
		}
		old := ret.old[entry]
		if old == "" {
			continue
		}
		_ = svc
		if ret.running[entry] == "true" {
			if _, _, code, err := servingDocker(r, env, target, host, "start", old); err != nil || code != 0 {
				return fmt.Errorf("Container recovery pending: originals could not be restored.") //nolint:staticcheck // verbatim oracle diagnostic
			}
		} else {
			if _, _, code, err := servingDocker(r, env, target, host, "stop", old); err != nil || code != 0 {
				return fmt.Errorf("Container recovery pending: originals could not be restored.") //nolint:staticcheck // verbatim oracle diagnostic
			}
		}
	}
	return nil
}
