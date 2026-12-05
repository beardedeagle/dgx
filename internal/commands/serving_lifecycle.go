package commands

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/tx"
)

// newServingTX mints the serving transaction id the oracle mints with
// uuid4().hex: 32 lowercase hex characters (ValidateClientToken shape).
func newServingTX() (string, error) {
	buf := make([]byte, 16)
	if _, err := rand.Read(buf); err != nil {
		return "", fmt.Errorf("serving: generate transaction: %w", err)
	}
	return hex.EncodeToString(buf), nil
}

const (
	dgxOwnerLabel   = "io.dgx.owner"
	dgxServiceLabel = "io.dgx.service"
	dgxTXLabel      = "io.dgx.transaction"
)

// servingLabels is the SERVING_LABELS for one service/transaction:
// three --label flags pinning owner, service and transaction.
func servingLabels(service, transaction string) []string {
	return []string{
		"--label", dgxOwnerLabel + "=dgx",
		"--label", dgxServiceLabel + "=" + service,
		"--label", dgxTXLabel + "=" + transaction,
	}
}

func dgxOwnerFilters(service string) []string {
	return []string{
		"--filter", "label=" + dgxOwnerLabel + "=dgx",
		"--filter", "label=" + dgxServiceLabel + "=" + service,
	}
}

// listManagedIDs lists the DGX-owned containers for one service.
func listManagedIDs(r runner, env serveEnv, target, host, service string) ([]string, bool) {
	args := append([]string{"ps", "-a", "--no-trunc"}, dgxOwnerFilters(service)...)
	args = append(args, "--format", "{{.ID}}")
	out, _, code, err := servingDocker(r, env, target, host, args...)
	if err != nil || code != 0 {
		return nil, true
	}
	return strings.Fields(out), false
}

// requireProvisional is the local form of the oracle's _run-command
// provisional gate: under an armed run the decision must still be pending.
// Manual removals (no run) never take this path.
func requireProvisional(tr *tx.Tx) error {
	if tr == nil {
		return fmt.Errorf("serving: provisional requires a transaction")
	}
	if tr.Decision != tx.DecisionPending {
		return fmt.Errorf("serving: provisional requires a pending transaction")
	}
	return nil
}

// retainedState is the in-memory form of the oracle's SERVING_* globals:
// which containers were retained, whether they ran, and which replacements
// replaced them. The journal inverse (serving_restore) is the rollback
// record; this struct is its working state.
type retainedState struct {
	service string
	txID    string
	hosts   []string // local, peers..., [local/ray-gateway]
	old     map[string]string
	running map[string]string
	fresh   map[string]string
	labels  []string
}

// parseRetainEntry splits one SERVING_HOSTS entry into host and service,
// mirroring ${entry%%/*} / ${entry#*/}.
func parseRetainEntry(entry, service string) (string, string) {
	if i := strings.Index(entry, "/"); i >= 0 {
		return entry[:i], entry[i+1:]
	}
	return entry, service
}

// servingDocker runs one docker argv on one host (local via dkr, peers via
// ssh) and returns its output.
func servingDocker(r runner, env serveEnv, target, host string, args ...string) (string, string, int, error) {
	return servingDockerInput(r, env, target, host, nil, args...)
}

func servingDockerInput(r runner, env serveEnv, target, host string, input []byte, args ...string) (string, string, int, error) {
	if host == "local" {
		return dkrIO(r, input, args...)
	}
	return servePeerDockerInput(r, env, target, input, args...)
}

// servingID mirrors serving_id: the id of spark-<service>, "" when absent.
func servingID(r runner, env serveEnv, host, target, service string) (string, error) {
	out, _, code, err := servingDocker(r, env, target, host, "ps", "-a", "--no-trunc", "--filter", "name=^/spark-"+service+"$", "--format", "{{.ID}}")
	if err != nil || code != 0 {
		return "", fmt.Errorf("serving: container lookup %s: %w", service, err)
	}
	return strings.TrimSpace(out), nil
}

// servingOwned checks the DGX owner, service and transaction labels before
// modifying a container.
func servingOwned(r runner, env serveEnv, host, target, id, service, wantTX string) error {
	out, _, code, err := servingDocker(r, env, target, host, "inspect", "-f",
		`{{index .Config.Labels "`+dgxOwnerLabel+`"}} {{index .Config.Labels "`+dgxServiceLabel+`"}} {{index .Config.Labels "`+dgxTXLabel+`"}}`, id)
	fields := strings.Fields(out)
	if err == nil && code == 0 && len(fields) == 3 && fields[0] == "dgx" && fields[1] == service &&
		tx.ValidRunID(fields[2]) && (wantTX == "" || fields[2] == wantTX) {
		return nil
	}
	return fmt.Errorf("Refusing unowned or unexpected container: %s/%s", host, id) //nolint:staticcheck // verbatim oracle diagnostic
}

// servingRetain records and shelves every previous container for one
// service, mirroring serving_retain: pending previous-containers block,
// ownership and Running are verified before the stop/rename, the restore
// inverse is journaled, and retaining lines print on stdout.
func servingRetain(r runner, h serveHost, env serveEnv, tr *tx.Tx, service string, gateway bool, stdout io.Writer) (*retainedState, error) {
	if err := requireProvisional(tr); err != nil {
		return nil, err
	}
	txID, err := newServingTX()
	if err != nil {
		return nil, err
	}
	ret := &retainedState{
		service: service,
		txID:    txID,
		old:     map[string]string{},
		running: map[string]string{},
		fresh:   map[string]string{},
		labels:  servingLabels(service, txID),
	}
	ret.hosts = append([]string{"local"}, h.peers...)
	if gateway {
		ret.hosts = append(ret.hosts, "local/ray-gateway")
	}
	w := &printer{w: stdout}
	for _, entry := range ret.hosts {
		host, svc := parseRetainEntry(entry, service)
		target := ""
		if host != "local" {
			target = transferTarget(h, host)
		}
		pendingArgs := append([]string{"ps", "-a"}, dgxOwnerFilters(svc)...)
		pendingArgs = append(pendingArgs, "--filter", "name=^/spark-"+svc+`\.previous-`, "--format", "{{.Names}}")
		out, _, code, err := servingDocker(r, env, target, host, pendingArgs...)
		if err != nil || code != 0 {
			return nil, fmt.Errorf("serving: previous-container scan on %s failed", host)
		}
		if pending := strings.TrimSpace(out); pending != "" {
			return nil, fmt.Errorf("Retained containers need recovery/cleanup on %s: %s", host, pending) //nolint:staticcheck // verbatim oracle diagnostic
		}
		id, err := servingID(r, env, host, target, svc)
		if err != nil {
			return nil, err
		}
		ret.old[entry] = id
		if id == "" {
			continue
		}
		if err := servingOwned(r, env, host, target, id, svc, ""); err != nil {
			return nil, err
		}
		if svc == "ray-gateway" {
			if _, err := gatewayConfigVolume(r, env, target, host, id); err != nil {
				return nil, err
			}
		}
		status, _, code, err := servingDocker(r, env, target, host, "inspect", "-f", "{{.State.Running}}", id)
		if err != nil || code != 0 {
			return nil, fmt.Errorf("serving: running-state inspect %s failed", id)
		}
		status = strings.TrimSpace(status)
		if status != "true" && status != "false" {
			return nil, fmt.Errorf("serving: running-state %s: unexpected %q", id, status)
		}
		ret.running[entry] = status
		w.Printf("Retaining %s/%s as spark-%s.previous-%s (was running: %s)\n", host, id, svc, txID, status)
	}
	// Persist the retained state beside the run (the undo dispatcher
	// replays it in a later process; the journal inverse names it).
	saved := struct {
		Service string            `json:"service"`
		TXID    string            `json:"txid"`
		Hosts   []string          `json:"hosts"`
		Old     map[string]string `json:"old"`
		Running map[string]string `json:"running"`
	}{ret.service, ret.txID, ret.hosts, ret.old, ret.running}
	savedBytes, err := json.Marshal(saved)
	if err != nil {
		return nil, fmt.Errorf("serving: retain state: %w", err)
	}
	if err := writeRunFile(filepath.Join(tr.RunDir, "serving-retained.json"), savedBytes); err != nil {
		return nil, fmt.Errorf("serving: retain state: %w", err)
	}
	if err := tr.Journal("serving_restore"); err != nil {
		return nil, fmt.Errorf("serving: retain journal: %w", err)
	}
	for _, entry := range ret.hosts {
		host, svc := parseRetainEntry(entry, service)
		target := ""
		if host != "local" {
			target = transferTarget(h, host)
		}
		id := ret.old[entry]
		if id == "" {
			continue
		}
		if _, serr, code, err := servingDocker(r, env, target, host, "stop", id); err != nil || code != 0 {
			_ = serr
			return nil, fmt.Errorf("serving: stop retained %s on %s failed", id, host)
		}
		if _, serr, code, err := servingDocker(r, env, target, host, "rename", id, "spark-"+svc+".previous-"+txID); err != nil || code != 0 {
			_ = serr
			return nil, fmt.Errorf("serving: rename retained %s on %s failed", id, host)
		}
	}
	return ret, nil
}
