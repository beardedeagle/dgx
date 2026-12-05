package commands

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/serving"
	"github.com/beardedeagle/dgx/internal/tx"
)

// ServingCommit removes the retained previous containers for the held
// run, mirroring serving_commit. It is transaction_cleanup's serving
// step: each retained original must still exist under its previous name,
// then it is deleted. No retained file means no serving work, success.
//
// Args: tr is the accepted coordinator transaction; stderr receives
// diagnostics.
//
// Returns: 0 when every retained container is gone (or none were
// retained); 1 otherwise, leaving the run at accepted for recovery.
func ServingCommit(tr *tx.Tx, stderr io.Writer) int {
	if tr == nil || tr.RunDir == "" {
		return 0
	}
	ret, err := loadRetainedServingState(tr.RunDir)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "commands: serving commit: read retained state: %v\n", err)
		return 1
	}
	if ret == nil {
		return 0
	}
	return servingCommitRun(realRunner{}, resolveServeHost(), resolveServeEnv(), ret, stderr)
}

func loadRetainedServingState(runDir string) (*retainedState, error) {
	raw, err := os.ReadFile(filepath.Join(runDir, "serving-retained.json"))
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var saved struct {
		Service string            `json:"service"`
		TXID    string            `json:"txid"`
		Hosts   []string          `json:"hosts"`
		Old     map[string]string `json:"old"`
		Running map[string]string `json:"running"`
	}
	if err := json.Unmarshal(raw, &saved); err != nil {
		return nil, err
	}
	return validateRetainedServingState(&retainedState{
		service: saved.Service,
		txID:    saved.TXID,
		hosts:   saved.Hosts,
		old:     saved.Old,
		running: saved.Running,
	})
}

func validateRetainedServingState(ret *retainedState) (*retainedState, error) {
	if !tx.ValidRunID(ret.txID) || serving.ValidateEngine(ret.service) != nil {
		return nil, fmt.Errorf("invalid retained serving transaction or service")
	}
	seen := make(map[string]bool, len(ret.hosts))
	for _, entry := range ret.hosts {
		host, _ := parseRetainEntry(entry, ret.service)
		id, exists := ret.old[entry]
		if seen[entry] || !exists || serving.ValidateHead(host) != nil || strings.Contains(host, "@") ||
			(host != entry && entry != "local/ray-gateway") {
			return nil, fmt.Errorf("invalid retained serving host record")
		}
		seen[entry] = true
		if id != "" {
			status := ret.running[entry]
			if len(id) != 64 || strings.Trim(id, "0123456789abcdef") != "" || (status != "true" && status != "false") {
				return nil, fmt.Errorf("invalid retained serving container record")
			}
		}
	}
	return ret, nil
}

func retainedServingTarget(h serveHost, host string) string {
	if host == "local" {
		return ""
	}
	return transferTarget(h, host)
}

// servingCommitRun is the testable half of ServingCommit: it verifies
// and deletes the retained previous containers through the runner seam.
func servingCommitRun(r runner, h serveHost, env serveEnv, ret *retainedState, stderr io.Writer) int {
	failed := false
	for _, entry := range ret.hosts {
		host, svc := parseRetainEntry(entry, ret.service)
		target := retainedServingTarget(h, host)
		old := ret.old[entry]
		if old == "" {
			continue
		}
		present, _, code, err := servingDocker(r, env, target, host, "ps", "-a", "--no-trunc", "--filter", "id="+old, "--format", "{{.ID}}")
		if err != nil || code != 0 {
			failed = true
			continue
		}
		if strings.TrimSpace(present) == "" {
			continue
		}
		if strings.TrimSpace(present) != old {
			failed = true
			continue
		}
		if err := servingOwned(r, env, host, target, old, svc, ""); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			failed = true
			continue
		}
		name, _, code, err := servingDocker(r, env, target, host, "inspect", "-f", "{{.Name}}", old)
		if err != nil || code != 0 {
			failed = true
			continue
		}
		if strings.TrimSpace(name) != "/spark-"+svc+".previous-"+ret.txID {
			_, _ = fmt.Fprintf(stderr, "Retained-container cleanup pending: %s/%s\n", host, old)
			failed = true
			continue
		}
		if err := removeServingContainer(r, env, target, host, svc, old, false); err != nil {
			_, _ = fmt.Fprintf(stderr, "Retained-container cleanup pending: %s/%s\n", host, old)
			failed = true
			continue
		}
	}
	if failed {
		return 1
	}
	return 0
}

// servingRemove removes every labeled container for one service on one
// host, mirroring serving_remove: ownership is verified per id before
// rm -f, and each removal prints `  <host>: removed <id>`.
func servingRemove(r runner, h serveHost, env serveEnv, host, service string, stdout io.Writer) bool {
	target := ""
	if host != "local" {
		target = transferTarget(h, host)
	}
	ids, failedList := listManagedIDs(r, env, target, host, service)
	if failedList {
		return true
	}
	failed := false
	for _, id := range ids {
		if id == "" {
			continue
		}
		if err := servingOwned(r, env, host, target, id, service, ""); err != nil {
			failed = true
			continue
		}
		if err := removeServingContainer(r, env, target, host, service, id, true); err != nil {
			failed = true
			continue
		}
		_, _ = fmt.Fprintf(stdout, "  %s: removed %s\n", host, id)
	}
	return failed
}

func removeServingContainer(r runner, env serveEnv, target, host, service, id string, force bool) error {
	args := []string{"rm"}
	if force {
		args = append(args, "-f")
	}
	if service == "ray-gateway" {
		removeVolume, err := gatewayConfigVolume(r, env, target, host, id)
		if err != nil {
			return err
		}
		if removeVolume {
			args = append(args, "--volumes")
		}
	}
	if _, _, code, err := servingDocker(r, env, target, host, append(args, id)...); err != nil || code != 0 {
		return fmt.Errorf("remove serving container on %s (exit %d)", host, code)
	}
	return nil
}

// servingDownExec tears one service down, mirroring serving_down: for vllm
// the local gateway goes first, then every host. Callers hold the manual
// lock before calling.
func servingDownExec(r runner, h serveHost, env serveEnv, service string, gateway bool, stdout, stderr io.Writer) int {
	if gateway {
		if servingRemove(r, h, env, "local", "ray-gateway", stdout) {
			return 1
		}
	}
	failed := false
	for _, host := range append([]string{"local"}, h.peers...) {
		if servingRemove(r, h, env, host, service, stdout) {
			_, _ = fmt.Fprintf(stderr, "Container removal failed on %s\n", host)
			failed = true
		}
	}
	if failed {
		return 1
	}
	_, _ = fmt.Fprintf(stdout, "%s cluster stopped.\n", service)
	return 0
}

// VLLMDown implements cmd_vllm_down: stop the managed vLLM containers on
// all nodes (manual mutation: lock only, no transaction).
//
// Args: stdout and stderr receive the command's output.
//
// Returns: 0 when every removal succeeded; 1 otherwise.
func VLLMDown(stdout, stderr io.Writer) int {
	return vllmDown(realRunner{}, resolveServeEnv(), resolveServeHost(), stdout, stderr)
}

// vllmDown is VLLMDown with injectable env/host for tests.
func vllmDown(r runner, env serveEnv, h serveHost, stdout, stderr io.Writer) int {
	held, ok := lockInstallDeps(stderr, tx.LogDirFor(h.home))
	if !ok {
		return 1
	}
	defer unlockInstallDeps(held)
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	return servingDownExec(r, h, env, "vllm", true, stdout, stderr)
}

// SGLangDown implements cmd_sglang_down: stop the managed SGLang
// containers on all nodes (manual mutation: lock only, no transaction).
//
// Args: stdout and stderr receive the command's output.
//
// Returns: 0 when every removal succeeded; 1 otherwise.
func SGLangDown(stdout, stderr io.Writer) int {
	return sglangDown(realRunner{}, resolveServeEnv(), resolveServeHost(), stdout, stderr)
}

// sglangDown is SGLangDown with injectable env/host for tests.
func sglangDown(r runner, env serveEnv, h serveHost, stdout, stderr io.Writer) int {
	held, ok := lockInstallDeps(stderr, tx.LogDirFor(h.home))
	if !ok {
		return 1
	}
	defer unlockInstallDeps(held)
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	return servingDownExec(r, h, env, "sglang", false, stdout, stderr)
}
