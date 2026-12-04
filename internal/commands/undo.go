package commands

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/tx"
)

// Recorded undo steps: bare shell-function inverses written by the journal
// (restore_service, remove_docker_membership, state_set, nccl_clean_move,
// serving_restore) are replayed by Rollback as self-executions of this
// _undo dispatcher, so every journal entry is runnable by the Go binary on
// its own. tx.runInverse performs that translation at replay time, which
// also makes oracle-written journals playable.

// Undo implements _undo: the recorded-undo dispatcher Rollback replays.
// The first argument names the undo step; the rest are its saved inputs.
//
// Args: args start with the function name (restore_service,
// remove_docker_membership, state_set, nccl_clean_move, serving_restore);
// stdout/stderr receive output.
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
		if err := atomic.Publish(rest[0], []byte(rest[1]+"\n"), ""); err != nil {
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
	default:
		return requireFail(stderr, fmt.Sprintf("undo %s: unknown undo step", fn))
	}
}

// restoreService replays the oracle's restore_service via runner argv.
func restoreService(unit, enabled, active string, stdout, stderr io.Writer) error {
	r := realRunner{}
	return systemdRestore(r, unit, enabled, active, stdout, stderr)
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

// ncclCleanRestore replays nccl_clean_move restore for one trash key.
func ncclCleanRestore(key string) error {
	home := os.Getenv("HOME")
	logDir := tx.LogDirFor(home)
	var path, saved string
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
	default:
		return fmt.Errorf("commands: nccl clean restore: bad key %q", key)
	}
	saved = filepath.Join(logDir, "nccl-trash", strings.ReplaceAll(key, "/", "."))
	if _, err := os.Lstat(saved); err != nil {
		return nil
	}
	if _, err := os.Lstat(path); err == nil {
		return fmt.Errorf("commands: nccl clean restore: %s already present", path)
	}
	data, err := os.ReadFile(saved)
	if err != nil {
		return fmt.Errorf("commands: nccl clean restore: read %s: %w", saved, err)
	}
	if err := atomic.Publish(path, data, ""); err != nil {
		_ = os.WriteFile(path+".residue", data, 0o644)
		return fmt.Errorf("commands: nccl clean restore: publish %s: %w", path, err)
	}
	return nil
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
// servingRetain). The transaction is loaded from SPARK_RUN_ID.
func servingRestoreUndo(stdout, stderr io.Writer) int {
	runID := os.Getenv("SPARK_RUN_ID")
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	tr, err := tx.Load(logDir, runID)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	defer tr.Release()
	raw, err := os.ReadFile(filepath.Join(tr.RunDir, "serving-retained.json"))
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
			_, _, _, _ = servingDocker(r, env, target, host, "rm", "-f", id)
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
			_, _, _, _ = servingDocker(r, env, target, host, "rename", old, "spark-"+svc)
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
			_, _, _, _ = servingDocker(r, env, target, host, "start", old)
		} else {
			_, _, _, _ = servingDocker(r, env, target, host, "stop", old)
		}
	}
	return nil
}
