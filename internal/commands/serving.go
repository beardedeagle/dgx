// setup-vllm / vllm-up / vllm-down / sglang-up / sglang-down: serving
// orchestration (cmd_setup_vllm, cmd_vllm_up, cmd_vllm_down,
// cmd_sglang_up, cmd_sglang_down).
//
// Validation, env derivations, gates and every process argv stay faithful to
// the oracle banners and flag spellings. Pure payload logic (serve argv,
// port extraction, timeout, readiness predicates) is reused from the serving
// package, never rebuilt here. Peer traffic goes through the runner seam as
// `ssh` argv (see serveSSH); local container traffic is `docker` argv.
//
// The transaction-affecting flow mirrors the oracle dispatch: the up/setup
// commands arm (tx.Arm) and leave the run held for the dispatch tail to
// accept or roll back; the down commands take the manual-mutation lock
// only (lockInstallDeps on the same mutation.lock file). No dispatch wiring
// lives here; Run owns the case strings.
//
// Divergences, deliberate and documented:
//   - The serving package's ExtractPort fails closed on a bad --port value;
//     the oracle silently keeps the default. The up commands surface that
//     error before docker starts instead of launching an unexpected port.
//   - ~/.spark-fabric.env contributes only DGX_NODE_INDEX (the node-1
//     gate); the oracle sources the whole file, which also exports NCCL_*
//     knobs. Here those knobs arrive as explicit serveEnv fields, so a
//     missing env file and "unset" stay distinguishable.
//   - Peer docker operations run over plain ssh argv (docker run/load/rm on
//     the transfer host). The oracle wraps reservable verbs in a
//     _run-command envelope carrying the provisional/cleanup/recovery mode;
//     that envelope needs peer-side dispatch, so this port enforces the
//     same mode as a local decision check (provisional: run pending;
//     cleanup: run accepted; manual: no run) and documents the thinner
//     remote argv instead of silently implying the envelope.
//   - Startup probes run in the serving head container. The NCCL preflight
//     runs in a temporary container from the same image on each rank.
package commands

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/serving"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

// Container and image names pinned by the oracle serving bodies.
const (
	vllmContainer  = "spark-vllm"
	sglangCont     = "spark-sglang"
	gatewayCont    = "spark-ray-gateway"
	vllmRayImage   = "spark-vllm-ray"
	vllmCacheMount = "/root/.cache/huggingface"
	startupLog     = "/tmp/serve.log"
	rayPort        = 6379
	rayDashPort    = 8265
)

// serveEnv holds the DGX_* settings for one serving invocation.
type serveEnv struct {
	vllmImage      string // DGX_VLLM_IMAGE
	sglangImage    string // DGX_SGLANG_IMAGE
	modelsDir      string // DGX_VLLM_MODELS (serving cache mount source)
	vllmExtraRaw   string // DGX_VLLM_EXTRA_ENV
	sglangExtraRaw string // DGX_SGLANG_EXTRA_ENV
	startupRaw     string // DGX_STARTUP_TIMEOUT ("" means default)
	rayMTLS        string // DGX_RAY_MTLS ("", "0" or "1")
	rayMTLSDir     string // DGX_RAY_MTLS_DIR
	rayMTLSName    string // DGX_RAY_MTLS_NAME
	rayMTLSListen  string // DGX_RAY_MTLS_LISTEN ("" means default)
	rayClientCert  string // DGX_RAY_CLIENT_CERT
	rayClientKey   string // DGX_RAY_CLIENT_KEY
	rayCaddyImage  string // DGX_RAY_CADDY_IMAGE ("" means default)
	apiClientCert  string // DGX_API_CLIENT_CERT
	apiClientKey   string // DGX_API_CLIENT_KEY
	ncclSocket     string // NCCL_SOCKET_IFNAME
	ncclHCA        string // NCCL_IB_HCA
	ncclMerge      string // NCCL_IB_MERGE_NICS ("" means default 1)
	ncclGID        string // NCCL_IB_GID_INDEX
	ncclProto      string // NCCL_PROTO
	ncclAlgo       string // NCCL_ALGO
	runID          string // DGX_RUN_ID
	home           string // $HOME
	user           string // $USER
	peerDockerEnv  map[string][]string
}

// resolveServeEnv reads every serving override from the process environment.
func resolveServeEnv() serveEnv {
	loadFabricEnvForNCCL(os.Getenv("HOME"))
	return serveEnv{
		vllmImage:      os.Getenv("DGX_VLLM_IMAGE"),
		sglangImage:    os.Getenv("DGX_SGLANG_IMAGE"),
		modelsDir:      os.Getenv("DGX_VLLM_MODELS"),
		vllmExtraRaw:   os.Getenv("DGX_VLLM_EXTRA_ENV"),
		sglangExtraRaw: os.Getenv("DGX_SGLANG_EXTRA_ENV"),
		startupRaw:     os.Getenv("DGX_STARTUP_TIMEOUT"),
		rayMTLS:        os.Getenv("DGX_RAY_MTLS"),
		rayMTLSDir:     os.Getenv("DGX_RAY_MTLS_DIR"),
		rayMTLSName:    os.Getenv("DGX_RAY_MTLS_NAME"),
		rayMTLSListen:  os.Getenv("DGX_RAY_MTLS_LISTEN"),
		rayClientCert:  os.Getenv("DGX_RAY_CLIENT_CERT"),
		rayClientKey:   os.Getenv("DGX_RAY_CLIENT_KEY"),
		rayCaddyImage:  os.Getenv("DGX_RAY_CADDY_IMAGE"),
		apiClientCert:  os.Getenv("DGX_API_CLIENT_CERT"),
		apiClientKey:   os.Getenv("DGX_API_CLIENT_KEY"),
		ncclSocket:     os.Getenv("NCCL_SOCKET_IFNAME"),
		ncclHCA:        os.Getenv("NCCL_IB_HCA"),
		ncclMerge:      os.Getenv("NCCL_IB_MERGE_NICS"),
		ncclGID:        os.Getenv("NCCL_IB_GID_INDEX"),
		ncclProto:      os.Getenv("NCCL_PROTO"),
		ncclAlgo:       os.Getenv("NCCL_ALGO"),
		runID:          os.Getenv("DGX_RUN_ID"),
		home:           os.Getenv("HOME"),
		user:           os.Getenv("USER"),
		peerDockerEnv:  make(map[string][]string),
	}
}

// serveHost carries the locally observed fabric facts one serving run needs.
// The wrappers re-read this from /etc/hosts, state and sysfs (the oracle's
// peer_names / cluster_head_ip / detect_ifaces reads); tests build it by
// hand so no test touches /etc/hosts or sysfs.
type serveHost struct {
	home       string   // $HOME (state + fabric env + tx log dir)
	hostname   string   // this box's hostname
	hosts      string   // /etc/hosts content
	ifaces     []string // Up RDMA interfaces, oracle detection order
	peers      []string // peer_names, in hosts-file order
	nodeIndex  string   // DGX_NODE_INDEX from the fabric env ("" means absent -> "1")
	layout     string   // fabric_layout state (existing | direct | "")
	management bool     // existing or direct fabric
	direct     bool     // direct fabric
	cycle      *directCycle
	ringPrefix string
	standalone bool
}

// resolveServeHost reads the host facts from the real filesystem.
func resolveServeHost() serveHost {
	home := os.Getenv("HOME")
	hostname, _ := os.Hostname()
	hosts := hostsFile()
	layout := stateGet("fabric_layout")
	direct := fabric.DirectFabric(layout)
	h := serveHost{
		home:       home,
		hostname:   hostname,
		hosts:      hosts,
		layout:     layout,
		management: fabric.ManagementFabric(layout),
		direct:     direct,
	}
	h.peers = peerNames(hosts, hostname, direct || registeredExistingCycle(home, hostname))
	h.nodeIndex = fabricNodeIndex(home)
	if ifaces, err := detectIfaces(); err == nil {
		h.ifaces = ifaces
	}
	return h
}

// fabricNodeIndex reads DGX_NODE_INDEX from ~/.spark-fabric.env, defaulting
// to node 1. It accepts the same node 1 spellings as the RoCE check.
func fabricNodeIndex(home string) string {
	raw, err := os.ReadFile(home + "/.spark-fabric.env")
	if err != nil {
		return "1"
	}
	for _, line := range strings.Split(string(raw), "\n") {
		v, ok := strings.CutPrefix(line, "export DGX_NODE_INDEX=")
		if !ok {
			continue
		}
		if v == `"1"` || v == "1" {
			return "1"
		}
		return strings.Trim(v, `"`)
	}
	return "1"
}

// requireNodeHead is the node-1-only gate shared by the three up commands.
// It reads the DGX_NODE_INDEX the wrapper resolved from the fabric env.
func requireNodeHead(h serveHost, cmd string) error {
	if h.nodeIndex != "1" {
		return fmt.Errorf("run %s on node 1 (the box 'pair' ran from).", cmd) //nolint:staticcheck // verbatim oracle diagnostic
	}
	return nil
}

// requirePeers is the oracle's "no peers; run 'pair' first." gate.
func requirePeers(h serveHost) error {
	if len(h.peers) == 0 {
		return fmt.Errorf("no peers; run 'pair' first.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	return nil
}

// clusterControlName mirrors cluster_control_host: management fabrics
// address peers by -mgmt, others by -cx0.
func clusterControlName(peer string, management bool) string {
	if management {
		return peer + "-mgmt"
	}
	return peer + "-cx0"
}

// clusterControlIP mirrors cluster_control_ip: the first IPv4 in /etc/hosts
// for the peer's control name, or "" when absent.
func clusterControlIP(peer, hosts string, management bool) string {
	want := clusterControlName(peer, management)
	for _, line := range strings.Split(hosts, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[1] == want {
			return fields[0]
		}
	}
	return ""
}

// clusterHeadIP mirrors cluster_head_ip: on a management fabric the head's
// own control address; elsewhere the first managed -cx0 entry whose address
// ends .10 (the node-1 fabric address).
func clusterHeadIP(h serveHost) string {
	if h.management {
		return clusterControlIP(h.hostname, h.hosts, true)
	}
	managed := false
	for _, line := range strings.Split(h.hosts, "\n") {
		switch line {
		case "# spark-pair-begin":
			managed = true
		case "# spark-pair-end":
			managed = false
		default:
			if !managed {
				continue
			}
			fields := strings.Fields(line)
			if len(fields) >= 2 && strings.HasSuffix(fields[1], "-cx0") && strings.HasSuffix(fields[0], ".10") {
				return fields[0]
			}
		}
	}
	return ""
}

// clusterControlIface mirrors cluster_control_iface for one host. Direct
// fabrics read management_iface_<host> (falling back to this box's name),
// existing fabrics read management_iface, and other layouts report the
// first detected interface.
func clusterControlIface(h serveHost, host string) string {
	if h.direct {
		key := host
		if key == "" {
			key = h.hostname
		}
		if v := stateGet("management_iface_" + key); v != "" {
			return v
		}
	}
	if h.layout == "existing" {
		if v := stateGet("management_iface"); v != "" {
			return v
		}
	}
	if len(h.ifaces) > 0 {
		return h.ifaces[0]
	}
	return ""
}

// stateValue reads one key from the ledger under home. It is the explicit
// home form of the package stateGet helper so tests can point at a
// temporary home without mutating the environment.
func stateValue(home, key string) string {
	ledger, err := state.Load(StatePathFor(home))
	if err != nil {
		return ""
	}
	value, err := ledger.Get(key)
	if err != nil {
		return ""
	}
	return value
}

// publishDigest records an image digest like the oracle's state_set +
// state_sync_peers for the local ledger (peer sync is a pair-time step and
// is not replayed here). S11: journal the undo so rollback can restore the
// previous digest.
func publishDigest(home, key, digest string) error {
	if tr := tx.HeldTx(); tr != nil {
		// Journal a restore inverse for the prior digest value.
		prev := stateValue(home, key)
		if err := tr.Journal("state_set", key, prev); err != nil {
			return fmt.Errorf("serving: journal prior image digest: %w", err)
		}
	}
	return PublishPairState(home, [][2]string{{key, digest}})
}

// servingHealth checks container identity, transaction ownership and
// Running state on every rank, mirroring serving_health. It records each
// replacement id into ret.fresh so the wait loop can pin it, dumps the
// local tail on failure, and reports whether every rank is up. The gateway
// entry counts only when the gateway actually started (the oracle's
// RAY_GATEWAY gate on health_nodes).
func servingHealth(r runner, h serveHost, env serveEnv, ret *retainedState, cont, service string, gateway bool, stderr io.Writer) bool {
	hosts := []string{"local"}
	hosts = append(hosts, h.peers...)
	if ret != nil {
		for _, entry := range ret.hosts {
			if entry == "local/ray-gateway" && gateway {
				hosts = append(hosts, entry)
			}
		}
	}
	failed := false
	for _, entry := range hosts {
		host, svc := parseRetainEntry(entry, service)
		if svc == "" {
			svc = strings.TrimPrefix(cont, "spark-")
		}
		target := ""
		if host != "local" {
			target = transferTarget(h, host)
		}
		id, err := servingID(r, env, host, target, svc)
		if err != nil {
			failed = true
			continue
		}
		if id == "" || (ret != nil && ret.fresh[entry] != "" && id != ret.fresh[entry]) {
			_, _ = fmt.Fprintf(stderr, "Unexpected replacement identity: %s/%s\n", entry, cont)
			return false
		}
		txID := ""
		if ret != nil {
			txID = ret.txID
		}
		if err := servingOwned(r, env, host, target, id, svc, txID); err != nil {
			_ = err
			failed = true
			continue
		}
		if ret != nil {
			ret.fresh[entry] = id
		}
		status, _, code, err := servingDocker(r, env, target, host, "inspect", "-f", "{{.State.Running}}", id)
		if err != nil || code != 0 {
			status = ""
		}
		if !serving.ContainerRunning(strings.TrimSpace(status)) {
			_, _ = fmt.Fprintf(stderr, "Worker/server failed or unreachable: %s/%s\n", entry, cont)
			if host == "local" {
				logs, _, _, _ := servingDocker(r, env, target, host, "logs", "--tail", "20", id)
				_, _ = fmt.Fprint(stderr, logs)
			}
			failed = true
		}
	}
	return !failed
}

// servePollInterval is the wait loop's pause between health/probe rounds.
// Tests shrink it; production matches the oracle's ~1s pace.
var servePollInterval = time.Second

// waitForAPI waits for the serving container to report its model, mirroring
// wait_for_api's contract: 0 ready, 1 timeout/invalid args, 2 failed rank.
// It checks every rank's Running state, then requires the /v1/models
// payload to list the model (and, under mTLS, the gateway to answer).
func waitForAPI(r runner, h serveHost, env serveEnv, ret *retainedState, backend servingBackend, cont string, port int, model string, timeoutSec int, gateway bool, stdout, stderr io.Writer, flags ...string) int {
	if timeoutSec <= 0 {
		_, _ = fmt.Fprintln(stderr, "Invalid DGX_STARTUP_TIMEOUT (expected 1-2147483647 seconds)")
		return 1
	}
	ctx, cancel := context.WithTimeout(commandContext(), time.Duration(timeoutSec)*time.Second)
	defer cancel()
	r = boundedProbeRunner(r, ctx)
	reason := ""
	for ctx.Err() == nil {
		if !servingHealth(r, h, env, ret, cont, ret.service, gateway, stderr) {
			if ctx.Err() != nil {
				break
			}
			if h.cycle != nil {
				checkRingServingEvidence(r, h, env, ret, fmt.Errorf("a serving rank stopped or became unreachable"), stderr)
			}
			return 2
		}
		containerID := ret.fresh["local"]
		attempt, stop := context.WithTimeout(ctx, 3*time.Second)
		err := backend.probe(attempt, r, containerID, model, flags)
		stop()
		if err == nil && gateway {
			err = rayGatewayProbe(ctx)
		}
		if err == nil && ctx.Err() == nil {
			if h.cycle != nil && !checkRingServingEvidence(r, h, env, ret, nil, stderr) {
				return 1
			}
			_, _ = fmt.Fprintf(stdout, "  Expected model %s ready on :%d\n", model, port)
			return 0
		}
		if err != nil {
			reason = err.Error()
		}
		select {
		case <-ctx.Done():
		case <-time.After(servePollInterval):
		}
	}
	_, _ = fmt.Fprintf(stderr, "  Startup timed out after %ds; increase DGX_STARTUP_TIMEOUT for slow model loads.\n", timeoutSec)
	_, _ = fmt.Fprintf(stderr, "  Last probe: %s\n", reason)
	_, _ = fmt.Fprintf(stderr, "    docker exec %s tail -f %s\n", cont, startupLog)
	if h.cycle != nil {
		captureCtx, stop := context.WithTimeout(commandContext(), 15*time.Second)
		defer stop()
		checkRingServingEvidence(boundedProbeRunner(r, captureCtx), h, env, ret, fmt.Errorf("serving startup timed out"), stderr)
	}
	return 1
}
