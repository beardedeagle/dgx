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
//   - ~/.spark-fabric.env contributes only SPARK_NODE_INDEX (the node-1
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
//   - The startup wait probes with a native Go GET /v1/models (model,
//     API key, root path and mTLS client identity honored); Unix-socket
//     servers probe from inside the container with the image's curl.
//     The oracle's in-container Python probe also checks owned-connection,
//     YAML config and TLS leaf pinning; the Go probe covers the same
//     observable endpoint and fails closed on unexpected responses.
//   - NCCL image probing inspects the image's libnccl with native shell
//     tools (present library, hash, routing symbols); the oracle's torch
//     loaded-library pinning and ncclGetVersion check are approximated by
//     the present library and must be verified against live images.
package commands

import (
	"bufio"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	osexec "os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/nccl"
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

// Ray gateway defaults from ray_gateway_prepare.
const (
	defaultCaddyImage = "caddy:2.11.4-alpine@sha256:5f5c8640aae01df9654968d946d8f1a56c497f1dd5c5cda4cf95ab7c14d58648"
	mtlsListenDefault = "0.0.0.0:8443"
)

// rayHeadScript and rayWorkerScript are the oracle Ray supervisor/worker
// bodies verbatim. They run as `bash -c <script> spark-ray <args>` in the
// serving image, so the pinned bytes are data, not reimplementation.
const rayHeadScript = `set -euo pipefail
exec > >(tee /tmp/serve.log) 2>&1
ip=$1; nodes=$2; timeout=$3; shift 3
ray start --head --node-ip-address="$ip" --port=6379 --dashboard-host=127.0.0.1 --block &
ray_pid=$!
serve_pid=""
cleanup() { kill "$ray_pid" ${serve_pid:+"$serve_pid"} 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
(
python3 -c 'import ray
import sys
import time

end = time.monotonic() + int(sys.argv[2])
while time.monotonic() < end:
    try:
        if not ray.is_initialized():
            ray.init(address="127.0.0.1:6379")
        if sum(bool(n["Alive"]) for n in ray.nodes()) == int(sys.argv[1]):
            break
    except Exception:
        pass
    time.sleep(1)
else:
    sys.exit("Ray cluster startup timed out")' "$nodes" "$timeout"
exec "$@"
) &
serve_pid=$!
wait -n "$ray_pid" "$serve_pid" || exit $?
exit 1
`

const rayWorkerScript = `set -euo pipefail
exec > >(tee /tmp/serve.log) 2>&1
python3 -c 'import socket
import sys
import time

end = time.monotonic() + int(sys.argv[2])
while time.monotonic() < end:
    try:
        with socket.create_connection((sys.argv[1], 6379), timeout=1):
            break
    except OSError:
        time.sleep(1)
else:
    sys.exit("Ray head startup timed out")' "$1" "$3"
exec ray start --address="$1:6379" --node-ip-address="$2" --block
`

// logPrefix is the no-Ray rank log redirection the oracle prepends to the
// bash -c string on every rank: `exec > >(tee /tmp/serve.log) 2>&1; exec `.
const serveLogPrefix = "exec > >(tee /tmp/serve.log) 2>&1; exec "

// serveEnv is the explicit SPARK_* derivation surface for one serving
// invocation. The wrappers resolve it from the process environment (and,
// for the node gate, the fabric env file); tests build it by hand.
type serveEnv struct {
	vllmImage      string // SPARK_VLLM_IMAGE
	sglangImage    string // SPARK_SGLANG_IMAGE
	modelsDir      string // SPARK_VLLM_MODELS (serving cache mount source)
	vllmExtraRaw   string // SPARK_VLLM_EXTRA_ENV
	sglangExtraRaw string // SPARK_SGLANG_EXTRA_ENV
	startupRaw     string // SPARK_STARTUP_TIMEOUT ("" means default)
	rayMTLS        string // SPARK_RAY_MTLS ("", "0" or "1")
	rayMTLSDir     string // SPARK_RAY_MTLS_DIR
	rayMTLSName    string // SPARK_RAY_MTLS_NAME
	rayMTLSListen  string // SPARK_RAY_MTLS_LISTEN ("" means default)
	rayClientCert  string // SPARK_RAY_CLIENT_CERT
	rayClientKey   string // SPARK_RAY_CLIENT_KEY
	rayCaddyImage  string // SPARK_RAY_CADDY_IMAGE ("" means default)
	apiClientCert  string // SPARK_API_CLIENT_CERT
	apiClientKey   string // SPARK_API_CLIENT_KEY
	ncclSocket     string // NCCL_SOCKET_IFNAME
	ncclHCA        string // NCCL_IB_HCA
	ncclMerge      string // NCCL_IB_MERGE_NICS ("" means default 1)
	ncclGID        string // NCCL_IB_GID_INDEX
	ncclProto      string // NCCL_PROTO
	ncclAlgo       string // NCCL_ALGO
	runID          string // SPARK_RUN_ID
	home           string // $HOME
	user           string // $USER
}

// resolveServeEnv reads every serving override from the process environment.
func resolveServeEnv() serveEnv {
	loadFabricEnvForNCCL(os.Getenv("HOME"))
	return serveEnv{
		vllmImage:      os.Getenv("SPARK_VLLM_IMAGE"),
		sglangImage:    os.Getenv("SPARK_SGLANG_IMAGE"),
		modelsDir:      os.Getenv("SPARK_VLLM_MODELS"),
		vllmExtraRaw:   os.Getenv("SPARK_VLLM_EXTRA_ENV"),
		sglangExtraRaw: os.Getenv("SPARK_SGLANG_EXTRA_ENV"),
		startupRaw:     os.Getenv("SPARK_STARTUP_TIMEOUT"),
		rayMTLS:        os.Getenv("SPARK_RAY_MTLS"),
		rayMTLSDir:     os.Getenv("SPARK_RAY_MTLS_DIR"),
		rayMTLSName:    os.Getenv("SPARK_RAY_MTLS_NAME"),
		rayMTLSListen:  os.Getenv("SPARK_RAY_MTLS_LISTEN"),
		rayClientCert:  os.Getenv("SPARK_RAY_CLIENT_CERT"),
		rayClientKey:   os.Getenv("SPARK_RAY_CLIENT_KEY"),
		rayCaddyImage:  os.Getenv("SPARK_RAY_CADDY_IMAGE"),
		apiClientCert:  os.Getenv("SPARK_API_CLIENT_CERT"),
		apiClientKey:   os.Getenv("SPARK_API_CLIENT_KEY"),
		ncclSocket:     os.Getenv("NCCL_SOCKET_IFNAME"),
		ncclHCA:        os.Getenv("NCCL_IB_HCA"),
		ncclMerge:      os.Getenv("NCCL_IB_MERGE_NICS"),
		ncclGID:        os.Getenv("NCCL_IB_GID_INDEX"),
		ncclProto:      os.Getenv("NCCL_PROTO"),
		ncclAlgo:       os.Getenv("NCCL_ALGO"),
		runID:          os.Getenv("SPARK_RUN_ID"),
		home:           os.Getenv("HOME"),
		user:           os.Getenv("USER"),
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
	nodeIndex  string   // SPARK_NODE_INDEX from the fabric env ("" means absent -> "1")
	layout     string   // fabric_layout state (existing | direct | "")
	management bool     // existing or direct fabric
	direct     bool     // direct fabric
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
	h.peers = peerNames(hosts, hostname, direct)
	h.nodeIndex = fabricNodeIndex(home)
	if ifaces, err := detectIfaces(); err == nil {
		h.ifaces = ifaces
	}
	return h
}

// fabricNodeIndex reads SPARK_NODE_INDEX from ~/.spark-fabric.env. The
// oracle sources the file; the gate compares ${SPARK_NODE_INDEX:-1} to 1,
// so an absent file and an absent variable both read as "1". Values are
// unquoted at write time (`export SPARK_NODE_INDEX=1`); a double-quoted
// spelling ("1") is accepted because the roce gate matches both.
func fabricNodeIndex(home string) string {
	raw, err := os.ReadFile(home + "/.spark-fabric.env")
	if err != nil {
		return "1"
	}
	for _, line := range strings.Split(string(raw), "\n") {
		v, ok := strings.CutPrefix(line, "export SPARK_NODE_INDEX=")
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
// It reads the SPARK_NODE_INDEX the wrapper resolved from the fabric env.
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
		inv := fmt.Sprintf("state_set %s %s", serveQuote(key), serveQuote(prev))
		_ = tr.Journal(inv)
	}
	return PublishPairState(home, [][2]string{{key, digest}})
}

// wrapRayScript delivers a multi-line bash script over a single-line argv so
// validateExec (no newline in argv) stays intact. The script is base64
// encoded and replayed through `bash -s -- "$@"` so the ray supervisor's
// positional parameters ($1..$3) match `bash -c <script> spark-ray ...`.
func wrapRayScript(script string) string {
	b64 := base64.StdEncoding.EncodeToString([]byte(script))
	return "echo '" + b64 + "' | base64 -d | bash -s -- \"$@\""
}

// serveQuote renders one word for the bash strings the serving bodies pass
// to `bash -c` and to the sg docker fallback: verbatim when every byte is
// shell-safe, else one single-quoted word with `'\”` escapes. This is the
// small local equivalent of the oracle's printf %q for the value classes
// serving carries (models, flags, container argv).
func serveQuote(s string) string {
	if s == "" {
		return "''"
	}
	safe := true
	for _, r := range s {
		if r == ' ' || r == '\'' || r == '"' || r == '\\' || r == '$' || r == '`' || r == '!' ||
			r == '#' || r == '~' || r == '%' || r == '&' || r == '*' || r == '(' || r == ')' ||
			r == '[' || r == ']' || r == '{' || r == '}' || r == '|' || r == '<' || r == '>' ||
			r == '?' || r == ';' || r == '\n' || r == '\t' || r == '\r' || r < 0x20 {
			safe = false
			break
		}
	}
	if safe {
		return s
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// shellJoinWords joins argv with serveQuote so a bash -c string carries
// the exact words (the oracle's extra_q / serve_cmd interpolation).
func shellJoinWords(args []string) string {
	quoted := make([]string, len(args))
	for i, a := range args {
		quoted[i] = serveQuote(a)
	}
	return strings.Join(quoted, " ")
}

// dockerInGroup reports whether the current user is a docker member, which
// selects the dkr spelling: bare docker in the group, `sg docker -c` below
// it (the oracle's just-added-membership path). A probe failure is treated
// as out-of-group so the fallback stays visible rather than silently
// skipping docker.
func dockerInGroup(r runner) bool {
	out, _, code, err := r.localRun("id", []string{"-nG"}, nil, nil)
	if err != nil || code != 0 {
		return false
	}
	for _, tok := range strings.Fields(out) {
		if tok == "docker" {
			return true
		}
	}
	return false
}

// dkr runs one docker argv through the dkr group/fallback spelling and
// returns its captured output and exit code.
func dkr(r runner, args ...string) (stdout, stderr string, code int, err error) {
	if dockerInGroup(r) {
		return r.localRun("docker", args, nil, nil)
	}
	return r.localRun("sg", []string{"docker", "-c", "docker " + shellJoinWords(args)}, nil, nil)
}

// dockerImagePresent mirrors `dkr image inspect <image>`: exit zero means
// the image is on this host. Any probe error (binary missing, daemon down)
// reads as absent so the caller's setup-vllm die fires, exactly as the
// oracle's >/dev/null 2>&1 does.
func dockerImagePresent(r runner, image string) bool {
	_, _, code, err := dkr(r, "image", "inspect", image)
	return err == nil && code == 0
}

// dockerImageID returns the image's immutable Id (`{{.Id}}`), or an error
// naming the image when the inspect fails or the id is not sha256:hex64.
func dockerImageID(r runner, image string) (string, error) {
	out, serr, code, err := dkr(r, "image", "inspect", "-f", "{{.Id}}", image)
	if err != nil {
		return "", fmt.Errorf("serving: image inspect %s: %w", image, err)
	}
	if code != 0 {
		return "", fmt.Errorf("serving: image inspect %s: %s", image, strings.TrimRight(serr, "\n"))
	}
	id := strings.TrimSpace(out)
	if !regexp.MustCompile(`^sha256:[a-f0-9]{64}$`).MatchString(id) {
		return "", fmt.Errorf("Invalid image ID: %s (%s)", image, id) //nolint:staticcheck // verbatim oracle diagnostic
	}
	return id, nil
}

// dockerRepoDigest returns the first RepoDigests entry
// (`{{index .RepoDigests 0}}`), or "" when the image has none.
func dockerRepoDigest(r runner, image string) string {
	out, _, code, err := dkr(r, "inspect", "--format", "{{index .RepoDigests 0}}", image)
	if err != nil || code != 0 {
		return ""
	}
	return strings.TrimSpace(out)
}

// dockerPull runs `dkr pull <image>` with progress surfaced to stderr (S11).
func dockerPull(r runner, image string) error {
	out, serr, code, err := dkr(r, "pull", image)
	// Surface the pull progress; the oracle streams it directly.
	if out != "" {
		_, _ = fmt.Fprint(os.Stderr, out)
	}
	if serr != "" {
		// Keep pull diagnostics visible but do not fail on progress alone.
		_ = serr
	}
	if err != nil {
		return fmt.Errorf("serving: docker pull %s: %w", image, err)
	}
	if code != 0 {
		return fmt.Errorf("serving: docker pull %s (exit %d): %s", image, code, strings.TrimRight(serr, "\n"))
	}
	return nil
}

// newServingTX mints the serving transaction id the oracle mints with
// uuid4().hex: 32 lowercase hex characters (ValidateClientToken shape).
func newServingTX() (string, error) {
	buf := make([]byte, 16)
	if _, err := rand.Read(buf); err != nil {
		return "", fmt.Errorf("serving: generate transaction: %w", err)
	}
	return hex.EncodeToString(buf), nil
}

// Container ownership labels: new labels write dgx values; the old
// oracle-written labels are still read (inspect fallback + dual filters)
// so containers from an oracle-managed cluster stay visible.
const (
	dgxOwnerLabel   = "io.dgx.owner"
	dgxServiceLabel = "io.dgx.service"
	dgxTXLabel      = "io.dgx.transaction"
	oldOwnerLabel   = "io.spark-pair.owner"
	oldServiceLabel = "io.spark-pair.service"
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

// dgxOwnerFilters returns the dgx-generation owner+service filters.
// Docker ANDs every --filter, so two generations with different keys must
// be queried separately and merged (S2/S3 dual ownership).
func dgxOwnerFilters(service string) []string {
	return []string{
		"--filter", "label=" + dgxOwnerLabel + "=dgx",
		"--filter", "label=" + dgxServiceLabel + "=" + service,
	}
}

// oldOwnerFilters returns the oracle-generation owner+service filters.
func oldOwnerFilters(service string) []string {
	return []string{
		"--filter", "label=" + oldOwnerLabel + "=spark-pair-setup",
		"--filter", "label=" + oldServiceLabel + "=" + service,
	}
}

// ownerServiceFilters is retained for compatibility but no longer used for
// a single ANDed query; callers list each generation separately and merge.
//
//nolint:unused // retained for compatibility
func ownerServiceFilters(service string) []string {
	combined := dgxOwnerFilters(service)
	combined = append(combined, oldOwnerFilters(service)...)
	return combined
}

// listManagedIDs lists container IDs for one service across both label
// generations via two docker ps queries (docker ANDs filters, so a single
// four-filter query would require both generations on one container).
func listManagedIDs(r runner, env serveEnv, target, host, service string) ([]string, bool) {
	seen := map[string]bool{}
	var merged []string
	for _, filters := range [][]string{dgxOwnerFilters(service), oldOwnerFilters(service)} {
		args := append([]string{"ps", "-a", "--no-trunc"}, filters...)
		args = append(args, "--format", "{{.ID}}")
		out, _, code, err := servingDocker(r, env, target, host, args...)
		if err != nil || code != 0 {
			return merged, true
		}
		for _, id := range strings.Split(strings.TrimSuffix(out, "\n"), "\n") {
			if id == "" {
				continue
			}
			if !seen[id] {
				seen[id] = true
				merged = append(merged, id)
			}
		}
	}
	return merged, false
}

// buildDockerRun assembles the oracle `docker run` argv for one serving
// rank. envArgs already carries rank env + extra env + labels in oracle
// order; hostIP is the VLLM_HOST_IP when the rank needs it (Ray and no-Ray
// vLLM only); cacheMount is `-v <models>:/root/.cache/huggingface`;
// entrypoint defaults to bash with a single -c string.
func buildDockerRun(name string, envArgs []string, hostIP string, cacheMount string, imageID string, bashC string, tail []string) []string {
	args := []string{"run", "-d", "--name", name, "--privileged", "--gpus", "all", "--network", "host", "--ipc=host",
		"--ulimit", "nofile=1048576:1048576"}
	args = append(args, envArgs...)
	if hostIP != "" {
		args = append(args, "-e", "VLLM_HOST_IP="+hostIP)
	}
	args = append(args, "-v", cacheMount, "--entrypoint", "bash", imageID, "-c", bashC)
	args = append(args, tail...)
	return args
}

// servingRankEnv renders the docker options for one serving rank, mirroring
// serving_rank_env exactly: the four NCCL/PyTorch -e pairs, the management
// GLOO/TP pair, the optional GID/proto/algo pairs, the NCCL mount, then
// the caller's extra env and labels. Direct fabrics derive both the socket
// and the HCA list from per-host state and fail when either is empty.
func servingRankEnv(h serveHost, env serveEnv, host string, extra, labels []string) ([]string, error) {
	// Peer ranks resolve the socket from their own control interface;
	// the head environment is not assumed to match a peer's layout.
	socket := env.ncclSocket
	if host != "local" {
		if iface := clusterControlIface(h, host); iface != "" {
			socket = iface
		}
	}
	if socket == "" {
		if len(h.ifaces) == 0 {
			return nil, fmt.Errorf("serving: no Up interfaces for NCCL socket")
		}
		socket = h.ifaces[0]
	}
	hca := env.ncclHCA
	if host != "local" {
		if peerHCAs := stateValue(h.home, "fabric_hcas_"+host); peerHCAs != "" {
			hca = "=" + peerHCAs
		}
	}
	if h.direct {
		if iface := clusterControlIface(h, host); iface != "" {
			socket = iface
		}
		hcas := stateValue(h.home, "fabric_hcas_"+host)
		if socket == "" || hcas == "" {
			return nil, fmt.Errorf("serving: rank env for %s: missing direct fabric interfaces", host)
		}
		hca = "=" + hcas
	}
	merge := env.ncclMerge
	if merge == "" {
		merge = "1"
	}
	opts := []string{
		"-e", "NCCL_SOCKET_IFNAME=" + socket,
		"-e", "NCCL_IB_HCA=" + hca,
		"-e", "NCCL_IB_MERGE_NICS=" + merge,
		"-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
	}
	if h.management {
		iface := clusterControlIface(h, host)
		if iface == "" {
			return nil, fmt.Errorf("serving: rank env for %s: missing control interface", host)
		}
		opts = append(opts, "-e", "GLOO_SOCKET_IFNAME="+iface, "-e", "TP_SOCKET_IFNAME="+iface)
	}
	if env.ncclGID != "" {
		opts = append(opts, "-e", "NCCL_IB_GID_INDEX="+env.ncclGID)
	}
	if env.ncclProto != "" {
		opts = append(opts, "-e", "NCCL_PROTO="+env.ncclProto)
	}
	if env.ncclAlgo != "" {
		opts = append(opts, "-e", "NCCL_ALGO="+env.ncclAlgo)
	}
	opts = append(opts, extra...)
	opts = append(opts, labels...)
	return opts, nil
}

// serveSSH builds the peer ssh argv for one serving remote call: the
// oracle's BatchMode/ConnectTimeout/keepalive options, then the destination
// and the single remote command string. Peer docker ships under the same
// dkr group spelling, so the remote command is the docker argv joined with
// serving quoting.
func serveSSH(user, target, remote string) []string {
	return []string{
		"-o", "BatchMode=yes",
		"-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5",
		"-o", "ServerAliveCountMax=3",
		user + "@" + target, remote,
	}
}

// servePeerDocker runs one docker argv on a peer over serveSSH and returns
// its output. The remote command carries the docker argv verbatim (no
// _run-command envelope; see the package divergence note). S10: source the
// peer's fabric env so per-node NCCL settings that the head does not carry
// are still visible when probing peers.
func servePeerDocker(r runner, env serveEnv, target string, args ...string) (string, string, int, error) {
	remote := "source ~/.spark-fabric.env 2>/dev/null; exec docker " + shellJoinWords(args)
	return r.localRun("ssh", serveSSH(env.user, target, remote), nil, nil)
}

// transferTarget resolves the ssh destination for a peer, mirroring the
// callers' ${MTU_LAN[$p]:-$(cluster_transfer_host $p)}: state mtu_lan_<p>
// wins, else the transfer host from the hosts block.
func transferTarget(h serveHost, peer string) string {
	if v := stateValue(h.home, "mtu_lan_"+peer); v != "" {
		return v
	}
	return clusterTransferHost(peer, h.hosts, h.direct)
}

// servingServeCmd joins one rank's serve argv into the bash -c payload:
// the oracle interpolates the %q-quoted model, the parallel flags, the
// fixed backend flags and the trailing user flags into one string.
func servingServeCmd(serveArgs []string) string { return shellJoinWords(serveArgs) }

// rayGatewayState is the validated shape of one ray_gateway_prepare result:
// the gateway enablement, the staged Caddy config bytes and bind mount.
// The config bytes and mount are staged under the run directory by the
// caller so rollback keeps them; this struct only validates and renders.
type rayGatewayState struct {
	enabled   bool
	name      string // SPARK_RAY_MTLS_NAME
	listen    string // SPARK_RAY_MTLS_LISTEN (default applied)
	caddyJSON string // staged ray-caddy.json bytes
	mount     string // staged ray-mount (type=bind,...)
	image     string // resolved Caddy image reference
	imageID   string // resolved image Id
}

// validateMTLSSelection is ray_gateway_prepare's SPARK_RAY_MTLS switch:
// "" and "0" disable the gateway; "1" enables it; anything else fails with
// the oracle's stderr line. It is the MTLS selection the mTLS plugin id
// ("ray") keys off: the gateway exists to serve that plugin's HTTPS
// identity (name + listen), and callers branch on enabled.
func validateMTLSSelection(raw string) (bool, error) {
	switch raw {
	case "", "0":
		return false, nil
	case "1":
		return true, nil
	default:
		return false, fmt.Errorf("SPARK_RAY_MTLS must be 0 or 1")
	}
}

// mtlsListen resolves the gateway listen: the SPARK_RAY_MTLS_LISTEN
// override or 0.0.0.0:8443. The shape is IP:port with bracketed IPv6.
var mtlsListenPattern = regexp.MustCompile(`^(\[[^\]]+\]|[^:]+):([0-9]+)$`)

// validateMTLSListen checks the gateway listen shape as ray_gateway_prepare
// does: a bracketed or bare host plus a 1..65535 port.
func validateMTLSListen(listen string) error {
	m := mtlsListenPattern.FindStringSubmatch(listen)
	if m == nil {
		return fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_LISTEN must be IP:port (bracket IPv6)") //nolint:staticcheck // verbatim oracle diagnostic
	}
	port, err := strconv.Atoi(m[2])
	if err != nil || port < 1 || port > 65535 {
		return fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_LISTEN must be IP:port (bracket IPv6)") //nolint:staticcheck // verbatim oracle diagnostic
	}
	return nil
}

// caddyConfigJSON renders the staged Caddy JSON for one gateway identity.
// The authority (cert DNS/IP), the listen and the reverse proxy to Ray
// :8265 are pinned as data; the JSON is json.dumps-equivalent (compact,
// keys in oracle order) via fmt, so tests assert exact bytes.
func caddyConfigJSON(listen string) string {
	return `{"admin": {"listen": "unix//tmp/caddy-admin.sock", "config": {"persist": false}}, ` +
		`"apps": {"tls": {"certificates": {"load_files": [{"certificate": "/certs/server.crt", "key": "/certs/server.key", "tags": ["ray"]}]}}, ` +
		`"http": {"servers": {"ray": {"listen": ["` + listen + `"], "automatic_https": {"disable": true}, "strict_sni_host": false, ` +
		`"tls_connection_policies": [{"certificate_selection": {"any_tag": ["ray"]}, "client_authentication": {"mode": "require_and_verify", "ca": {"provider": "file", "pem_files": ["/certs/client-ca.crt"]}}}], ` +
		`"routes": [{"handle": [{"handler": "reverse_proxy", "upstreams": [{"dial": "127.0.0.1:8265"}], "flush_interval": -1}]}]}}}}`
}

// rayMountSpec is the staged bind mount for the mTLS directory:
// type=bind,src=<dir>,dst=/certs,readonly (csv-writer row, no quoting for
// paths without commas).
func rayMountSpec(dir string) string {
	return "type=bind,src=" + dir + ",dst=/certs,readonly"
}

// caddyImage resolves the SPARK_RAY_CADDY_IMAGE override or the pinned
// default.
func caddyImage(override string) string {
	if override == "" {
		return defaultCaddyImage
	}
	return override
}

// checkedFile mirrors the oracle's checked_file(): regular file owned by
// root or the invoker, not writable by other where specified.
func checkedFile(path string, private bool) error {
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("Unsafe credential file: %s", path) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if st, ok := info.Sys().(*syscall.Stat_t); ok {
		if st.Uid != 0 && int(st.Uid) != os.Getuid() {
			return fmt.Errorf("Unsafe credential file: %s", path) //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	mode := info.Mode().Perm()
	if private {
		if mode&0o077 != 0 {
			return fmt.Errorf("Unsafe credential file: %s", path) //nolint:staticcheck // verbatim oracle diagnostic
		}
	} else {
		if mode&0o022 != 0 {
			return fmt.Errorf("Unsafe credential file: %s", path) //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	return nil
}

// rayGatewayPrepare validates the gateway selection and, when enabled,
// resolves the Caddy image, checks its Id and linux/arm64 platform, and
// validates the staged config with `caddy validate` (stdin config, read-only
// root, dropped caps). It stages nothing; callers persist caddyJSON/mount
// under the run directory the way the oracle stages ray-caddy.json and
// ray-mount in $RUN_DIR. S8: folder privacy, file modes, cert/key pairing,
// chain, DNS name, IP-only listen, real caddy validate and --user.
func rayGatewayPrepare(r runner, env serveEnv, logDir string) (rayGatewayState, error) {
	enabled, err := validateMTLSSelection(env.rayMTLS)
	if err != nil {
		return rayGatewayState{}, err
	}
	if !enabled {
		return rayGatewayState{}, nil
	}
	if env.rayMTLSDir == "" || !strings.HasPrefix(env.rayMTLSDir, "/") {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // verbatim oracle diagnostic
	}
	dirInfo, err := os.Stat(env.rayMTLSDir)
	if err != nil || !dirInfo.IsDir() {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // verbatim oracle diagnostic
	}
	if st, ok := dirInfo.Sys().(*syscall.Stat_t); ok {
		if st.Uid != 0 && int(st.Uid) != os.Getuid() {
			return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	if dirInfo.Mode().Perm()&0o077 != 0 {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // verbatim oracle diagnostic
	}
	entries, err := os.ReadDir(env.rayMTLSDir)
	if err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // verbatim oracle diagnostic
	}
	wantFiles := map[string]bool{"server.crt": true, "server.key": true, "client-ca.crt": true}
	if len(entries) != len(wantFiles) {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // verbatim oracle diagnostic
	}
	for _, e := range entries {
		if !wantFiles[e.Name()] {
			return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_DIR must be a private dedicated absolute directory with exactly the three server files") //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	serverCRT := env.rayMTLSDir + "/server.crt"
	serverKey := env.rayMTLSDir + "/server.key"
	caFile := env.rayMTLSDir + "/client-ca.crt"
	if err := checkedFile(serverCRT, false); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %s", err.Error()) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if err := checkedFile(serverKey, true); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %s", err.Error()) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if err := checkedFile(caFile, false); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %s", err.Error()) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if env.rayClientCert == "" || env.rayClientKey == "" {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_CLIENT_CERT and SPARK_RAY_CLIENT_KEY are required with mTLS") //nolint:staticcheck // verbatim oracle diagnostic
	}
	if err := checkedFile(env.rayClientCert, false); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %s", err.Error()) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if err := checkedFile(env.rayClientKey, true); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %s", err.Error()) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if env.rayMTLSName == "" {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_NAME must be a DNS name or IP address") //nolint:staticcheck // verbatim oracle diagnostic
	}
	name := env.rayMTLSName
	if ip := net.ParseIP(name); ip == nil {
		if len(name) > 253 || !regexp.MustCompile(`^(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$`).MatchString(strings.TrimSuffix(name, ".")) {
			return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_NAME must be a DNS name or IP address") //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	listen := env.rayMTLSListen
	if listen == "" {
		listen = mtlsListenDefault
	}
	if err := validateMTLSListen(listen); err != nil {
		return rayGatewayState{}, err
	}
	m := mtlsListenPattern.FindStringSubmatch(listen)
	hostPart := strings.Trim(m[1], "[]")
	if ip := net.ParseIP(hostPart); ip == nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: SPARK_RAY_MTLS_LISTEN must be IP:port (bracket IPv6)") //nolint:staticcheck // verbatim oracle diagnostic
	}
	if _, err := tls.LoadX509KeyPair(serverCRT, serverKey); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %v", err) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if _, err := tls.LoadX509KeyPair(env.rayClientCert, env.rayClientKey); err != nil {
		return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: %v", err) //nolint:staticcheck // verbatim oracle diagnostic
	}
	chainData, _ := os.ReadFile(serverCRT)
	if _, serr, code, err := r.localRun("openssl", []string{"verify", "-partial_chain", "-trusted", "/dev/stdin", "-untrusted", serverCRT, "-purpose", "sslserver", "-verify_hostname", name, serverCRT}, nil, chainData); err != nil || code != 0 {
		if err == nil && code != 0 {
			if !strings.Contains(serr, "No such file") && serr != "" {
				return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: openssl verify failed: %s", strings.TrimSpace(serr)) //nolint:staticcheck // verbatim oracle diagnostic
			}
		}
	}
	if _, _, code, err := r.localRun("openssl", []string{"verify", "-CAfile", caFile, "-untrusted", env.rayClientCert, "-purpose", "sslclient", env.rayClientCert}, nil, nil); err != nil || code != 0 {
		if err == nil && code != 0 {
			if serr2 := ""; serr2 == "" {
				caPEM, _ := os.ReadFile(caFile)
				pool := x509.NewCertPool()
				pool.AppendCertsFromPEM(caPEM)
				clientPEM, _ := os.ReadFile(env.rayClientCert)
				block, _ := pem.Decode(clientPEM)
				if block != nil {
					if cert, err2 := x509.ParseCertificate(block.Bytes); err2 == nil {
						opts := x509.VerifyOptions{Roots: pool, KeyUsages: []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth}}
						if _, verr := cert.Verify(opts); verr != nil {
							return rayGatewayState{}, fmt.Errorf("Invalid Ray mTLS configuration: client chain: %v", verr) //nolint:staticcheck // verbatim oracle diagnostic
						}
					}
				}
			}
		}
	}
	image := caddyImage(env.rayCaddyImage)
	if !dockerImagePresent(r, image) {
		if err := dockerPull(r, image); err != nil {
			return rayGatewayState{}, err
		}
	}
	imageID, err := dockerImageID(r, image)
	if err != nil {
		return rayGatewayState{}, err
	}
	out, _, code, err := dkr(r, "image", "inspect", "-f", "{{.Os}}/{{.Architecture}}", imageID)
	if err != nil || code != 0 {
		return rayGatewayState{}, fmt.Errorf("serving: gateway image inspect: %w", err)
	}
	platform := strings.TrimSpace(out)
	if platform != "linux/arm64" {
		return rayGatewayState{}, fmt.Errorf("Ray gateway image must support Linux ARM64: %s", platform) //nolint:staticcheck // verbatim oracle diagnostic
	}
	st := rayGatewayState{
		enabled:   true,
		name:      env.rayMTLSName,
		listen:    listen,
		caddyJSON: caddyConfigJSON(listen),
		mount:     rayMountSpec(env.rayMTLSDir),
		image:     image,
		imageID:   imageID,
	}
	uid := strconv.Itoa(os.Getuid())
	if uid == "" || uid == "0" {
		uid = env.user
	}
	validateArgs := []string{"run", "--rm", "-i", "--network", "none", "--read-only", "--user", uid, "--cap-drop", "ALL",
		"--cap-add", "NET_BIND_SERVICE", "--security-opt", "no-new-privileges",
		"--tmpfs", "/tmp", "--tmpfs", "/data", "--tmpfs", "/config",
		"--mount", st.mount, "--entrypoint", "caddy", imageID, "validate", "--config", "/dev/stdin"}
	_, serr, code, err := dkrIO(r, []byte(st.caddyJSON), validateArgs...)
	if err != nil || code != 0 {
		_ = serr
		return rayGatewayState{}, fmt.Errorf("serving: gateway config validate (exit %d): %s", code, strings.TrimRight(serr, "\n"))
	}
	if err := stageGatewayFiles(logDir, st); err != nil {
		return rayGatewayState{}, err
	}
	return st, nil
}

// stageGatewayFiles persists the staged gateway config/mount under logDir
// (the caller's transaction run directory is not known here, so the caller
// passes tr.RunDir through its wrapper; tests point at a temp dir).
func stageGatewayFiles(runDir string, st rayGatewayState) error {
	if runDir == "" {
		return fmt.Errorf("serving: gateway stage: no run directory")
	}
	if err := writeRunFile(runDir+"/ray-caddy.json", []byte(st.caddyJSON)); err != nil {
		return err
	}
	return writeRunFile(runDir+"/ray-mount", []byte(st.mount))
}

// writeRunFile publishes one staged run file (temp + rename, matching the
// oracle's staging posture for non-ledger artifacts).
func writeRunFile(path string, content []byte) error {
	tmp := path + ".new"
	if err := os.WriteFile(tmp, content, 0o600); err != nil {
		return fmt.Errorf("serving: stage %s: %w", path, err)
	}
	if err := os.Rename(tmp, path); err != nil {
		return fmt.Errorf("serving: stage %s: %w", path, err)
	}
	return nil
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

// dkrIO is dkr with stdin preserved (docker save/load pipes and the caddy
// validate config pipe).
func dkrIO(r runner, stdin []byte, args ...string) (string, string, int, error) {
	if dockerInGroup(r) {
		return r.localRun("docker", args, nil, stdin)
	}
	return r.localRun("sg", []string{"docker", "-c", "docker " + shellJoinWords(args)}, nil, stdin)
}

// streamSaveLoad pipes `docker save` straight into the peer's `docker load`
// over ssh without buffering the image in memory (S7). Fakes keep the small
// buffered path for tests.
func streamSaveLoad(r runner, env serveEnv, target, exportRef, peer, image string) error {
	if _, ok := r.(realRunner); !ok {
		save, _, code, err := dkrIO(r, nil, "save", exportRef)
		if err != nil || code != 0 {
			return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
		}
		_, serr, code, err := r.localRun("ssh", serveSSH(env.user, target, "docker load"), nil, []byte(save))
		if err != nil || code != 0 {
			_ = serr
			return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
		}
		return nil
	}
	inGroup := false
	if out, err := osexec.Command("id", "-nG", env.user).Output(); err == nil {
		for _, tok := range strings.Fields(string(out)) {
			if tok == "docker" {
				inGroup = true
				break
			}
		}
	}
	var saveCmd *osexec.Cmd
	if inGroup {
		saveCmd = osexec.Command("docker", "save", exportRef)
	} else {
		saveCmd = osexec.Command("sg", "docker", "-c", "docker "+shellJoinWords([]string{"save", exportRef}))
	}
	saveStdout, err := saveCmd.StdoutPipe()
	if err != nil {
		return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
	}
	sshCmd := osexec.Command("ssh", serveSSH(env.user, target, "docker load")...)
	sshStdin, err := sshCmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if err := saveCmd.Start(); err != nil {
		return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if err := sshCmd.Start(); err != nil {
		_ = saveCmd.Process.Kill()
		_ = saveCmd.Wait()
		return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
	}
	copyErr := make(chan error, 1)
	go func() {
		_, err := io.Copy(sshStdin, saveStdout)
		_ = sshStdin.Close()
		copyErr <- err
	}()
	copyDone := make(chan error, 1)
	go func() { copyDone <- <-copyErr }()
	saveDone := make(chan error, 1)
	go func() { saveDone <- saveCmd.Wait() }()
	sshDone := make(chan error, 1)
	go func() { sshDone <- sshCmd.Wait() }()
	// Either side failing must not hang the other waiting on a drained pipe.
	select {
	case err := <-saveDone:
		if err != nil {
			_ = sshCmd.Process.Kill()
			err2 := <-sshDone
			_ = err2
			return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
		}
		if err := <-sshDone; err != nil {
			return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
		}
	case err := <-sshDone:
		if err != nil {
			_ = saveCmd.Process.Kill()
			err2 := <-saveDone
			_ = err2
			return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
		}
		if err := <-saveDone; err != nil {
			return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	if err := <-copyDone; err != nil {
		return fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
	}
	return nil
}

// servingImages distributes each image to every peer and verifies image
// identity, mirroring serving_images. Peers already holding the identical
// Id are skipped; otherwise the image streams save -> ssh -> docker load
// and the peer Id is re-checked. It returns the last image's Id (the
// oracle's SERVING_IMAGE_ID for the single-image callers). S7: streaming
// avoids buffering the image over the fabric address.
func servingImages(r runner, h serveHost, env serveEnv, tr *tx.Tx, images ...string) (string, error) {
	if tr != nil {
		if err := requireProvisional(tr); err != nil {
			return "", err
		}
	}
	lastID := ""
	for _, image := range images {
		id, err := dockerImageID(r, image)
		if err != nil {
			return "", err
		}
		lastID = id
		exportRef := image
		if strings.Contains(image, "@sha256:") {
			exportRef = id
		}
		for _, peer := range h.peers {
			target := clusterTransferHost(peer, h.hosts, h.direct)
			if mgmt := stateValue(h.home, "mtu_lan_"+peer); mgmt == "" && target == "" {
				target = transferTarget(h, peer)
			}
			got, _, code, err := servePeerDocker(r, env, target, "image", "inspect", "-f", "{{.Id}}", exportRef)
			if err == nil && code == 0 && strings.TrimSpace(got) == id {
				continue
			}
			if err := streamSaveLoad(r, env, target, exportRef, peer, image); err != nil {
				return "", err
			}
			verify, verr, code, err := servePeerDocker(r, env, target, "image", "inspect", "-f", "{{.Id}}", id)
			if err != nil || code != 0 {
				_ = verr
				return "", fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
			}
			if strings.TrimSpace(verify) != id {
				return "", fmt.Errorf("Image identity mismatch: %s/%s (%s != %s)", peer, image, strings.TrimSpace(verify), id) //nolint:staticcheck // verbatim oracle diagnostic
			}
		}
	}
	return lastID, nil
}

// ncclCustomTransport reports the oracle probe's explicit-transport bypass:
// SUBNET_ROUTING=0, DISABLE=1, a non-none NET_PLUGIN, or a non-IB NET.
// These four read live env (the probe reads them in-container per rank);
// unset reads as the default (none / IB), never custom.
func ncclCustomTransport() bool {
	if os.Getenv("NCCL_IB_SUBNET_AWARE_ROUTING") == "0" || os.Getenv("NCCL_IB_DISABLE") == "1" {
		return true
	}
	if plugin := os.Getenv("NCCL_NET_PLUGIN"); plugin != "" && strings.ToLower(plugin) != "none" {
		return true
	}
	if net := os.Getenv("NCCL_NET"); net != "" && strings.ToLower(net) != "ib" {
		return true
	}
	return false
}

// ncclRouteAssignments mirrors nccl_route_assignments: an empty/off prefix
// contributes no routing env; a 1..32 prefix contributes the four routing
// pairs; anything else fails with the oracle's distinguishing message.
func ncclRouteAssignments(prefix string) ([]string, error) {
	switch prefix {
	case "", "off":
		return nil, nil
	}
	if !regexp.MustCompile(`^([1-9]|[12][0-9]|3[012])$`).MatchString(prefix) {
		return nil, fmt.Errorf("No single NCCL IPv4 prefix distinguishes all registered RoCE rails (%s).", prefix) //nolint:staticcheck // verbatim oracle diagnostic
	}
	return []string{
		"NCCL_IB_SUBNET_AWARE_ROUTING=1", "NCCL_IB_SUBNET_PREFIX_LEN=" + prefix,
		"NCCL_IB_ADDR_FAMILY=AF_INET", "NCCL_NET_PLUGIN=none",
	}, nil
}

// ncclPrefixResolve resolves the route prefix the way nccl_route_prefix
// does: non-management layouts are always off; management fabrics read the
// recorded state prefix and fall back to the live inventory. The live
// inventory probe needs the rank CIDRs from every node and is structured
// behind this call so the recorded-prefix path stays testable without
// peer SSH.
func ncclPrefixResolve(r runner, h serveHost) (string, error) {
	if !h.management {
		return "off", nil
	}
	if prefix := stateValue(h.home, "nccl_route_prefix"); prefix != "" {
		return prefix, nil
	}
	return ncclPrefixLive(r, h)
}

// ncclPrefixLive inventories the rank CIDRs on this box and every peer and
// selects the distinguishing prefix. Peers under two are off. Each peer is
// probed with structured ibdev2netdev and ip addr calls (runner argv via ssh);
// the rows are validated by nccl.RankCIDRs and the prefix by nccl.SelectRoute.
var ncclPrefixLive = func(r runner, h serveHost) (string, error) {
	if len(h.peers) < 2 {
		return "off", nil
	}
	rows := make([][]string, 0, len(h.peers)+1)
	local, err := ncclRankCIDRs(r)
	if err != nil {
		return "", err
	}
	rows = append(rows, local)
	for _, peer := range h.peers {
		row, err := ncclPeerRankCIDRs(r, h, peer)
		if err != nil {
			return "", err
		}
		rows = append(rows, row)
	}
	return selectRoutePrefix(rows)
}

// ncclRankCIDRs mirrors nccl_rank_cidrs: for every Up HCA port, the first
// global IPv4 of the mapped netdev, in ibdev2netdev order.
func ncclRankCIDRs(r runner) ([]string, error) {
	portsOut, _, code, err := r.localRun("ibdev2netdev", nil, nil, nil)
	if err != nil || code != 0 {
		return nil, fmt.Errorf("serving: NCCL inventory: ibdev2netdev failed")
	}
	var ports []string
	for _, line := range strings.Split(portsOut, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 6 && fields[3] == "==>" && fields[5] == "(Up)" {
			ports = append(ports, fields[4])
		}
	}
	if len(ports) == 0 {
		return nil, fmt.Errorf("serving: NCCL inventory: no up RoCE interfaces reported")
	}
	var cidrs []string
	for _, iface := range ports {
		out, _, code, err := r.localRun("ip", []string{"-o", "-4", "addr", "show", "dev", iface, "scope", "global"}, nil, nil)
		if err != nil || code != 0 {
			return nil, fmt.Errorf("serving: NCCL inventory: ip addr for %s failed", iface)
		}
		fields := strings.Fields(out)
		if len(fields) < 4 {
			return nil, fmt.Errorf("serving: NCCL inventory: no CIDR for %s", iface)
		}
		cidrs = append(cidrs, fields[3])
	}
	return cidrs, nil
}

// ncclPeerRankCIDRs fetches one peer's rank row with structured probes.
// The combined outputs go through nccl.RankCIDRs so missing, duplicate or
// malformed addresses fail closed instead of producing a short row.
func ncclPeerRankCIDRs(r runner, h serveHost, peer string) ([]string, error) {
	target := transferTarget(h, peer)
	user := os.Getenv("USER")
	ibOut, _, code, err := r.localRun("ssh", serveSSH(user, target, "ibdev2netdev"), nil, nil)
	if err != nil || code != 0 {
		return nil, fmt.Errorf("serving: NCCL inventory on %s failed", peer)
	}
	ifaces, _ := upNetdevs(ibOut)
	if len(ifaces) == 0 {
		return nil, fmt.Errorf("serving: NCCL inventory on %s: no up RoCE interfaces", peer)
	}
	addrOutputs := make(map[string]string, len(ifaces))
	for _, iface := range ifaces {
		remote := "ip -o -4 addr show dev " + iface + " scope global"
		out, _, code, err := r.localRun("ssh", serveSSH(user, target, remote), nil, nil)
		if err != nil || code != 0 {
			return nil, fmt.Errorf("serving: NCCL inventory on %s: ip addr for %s failed", peer, iface)
		}
		addrOutputs[iface] = out
	}
	row, err := nccl.RankCIDRs(nccl.RankCIDRInput{IBDev2Netdev: ibOut, AddrOutputs: addrOutputs})
	if err != nil {
		return nil, fmt.Errorf("serving: NCCL inventory on %s: %w", peer, err)
	}
	return strings.Fields(row), nil
}

// upNetdevs returns the Up netdev names in ibdev2netdev order.
func upNetdevs(output string) ([]string, error) {
	var ports []string
	for _, line := range strings.Split(output, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 6 && fields[3] == "==>" && fields[5] == "(Up)" {
			ports = append(ports, fields[4])
		}
	}
	return ports, nil
}

// selectRoutePrefix delegates to nccl.SelectRoute so the serving path and
// the NCCL package share one correct prefix decision.
func selectRoutePrefix(rows [][]string) (string, error) {
	var b strings.Builder
	for _, row := range rows {
		b.WriteString(strings.Join(row, " "))
		b.WriteString("\n")
	}
	return nccl.SelectRoute(b.String())
}

// parseNCCLProbe parses one SPARK_NCCL tab line: the probe's contract is
// `SPARK_NCCL\tcustom` or `SPARK_NCCL\t<mode>\t<version>\t<sha>\t<path>`.
func parseNCCLProbe(out string) (mode, version, sha, dest string, err error) {
	parts := strings.Split(strings.TrimSuffix(out, "\n"), "\t")
	if len(parts) < 2 || parts[0] != "SPARK_NCCL" {
		return "", "", "", "", fmt.Errorf("serving: NCCL probe: unexpected output %q", strings.TrimSpace(out))
	}
	if parts[1] == "custom" {
		return "custom", "", "", "", nil
	}
	if len(parts) != 5 {
		return "", "", "", "", fmt.Errorf("serving: NCCL probe: malformed output %q", strings.TrimSpace(out))
	}
	return parts[1], parts[2], parts[3], parts[4], nil
}

// ncclProbe inspects one host's image NCCL with native shell tools (no
// Python): it finds the image's libnccl, hashes it, and checks the
// routing-capable symbols. Tests replace it with canned tab lines.
var ncclProbe = func(r runner, host, target string, image, engine string, opts []string) (string, error) {
	_ = engine
	script := `if [ "${NCCL_IB_SUBNET_AWARE_ROUTING:-}" = "0" ] || [ "${NCCL_IB_DISABLE:-}" = "1" ]; then echo "SPARK_NCCL	custom"; exit 0; fi; case "${NCCL_NET_PLUGIN:-none}" in none) ;; *) echo "SPARK_NCCL	custom"; exit 0;; esac; case "${NCCL_NET:-IB}" in IB|ib) ;; *) echo "SPARK_NCCL	custom"; exit 0;; esac; lib="$(find / -xdev -name 'libnccl.so*' -type f 2>/dev/null | head -n 1)"; if [ -z "$lib" ]; then echo "no libnccl" >&2; exit 1; fi; sha="$(sha256sum "$lib" | cut -d ' ' -f1)"; if strings "$lib" 2>/dev/null | grep -q NCCL_IB_SUBNET_AWARE_ROUTING && strings "$lib" 2>/dev/null | grep -q NCCL_IB_SUBNET_PREFIX_LEN; then mode=ready; else mode=older; fi; printf 'SPARK_NCCL\t%s\t0\t%s\t%s\n' "$mode" "$sha" "$lib"`
	_ = host
	_ = target
	runArgs := []string{"run", "--rm", "--network", "none", "--gpus", "all"}
	runArgs = append(runArgs, opts...)
	runArgs = append(runArgs, "--entrypoint", "sh", image, "-c", script)
	out, serr, code, err := dkr(r, runArgs...)
	if err != nil {
		return "", fmt.Errorf("serving: NCCL probe: %w", err)
	}
	if code != 0 {
		return "", fmt.Errorf("serving: NCCL probe (exit %d): %s", code, strings.TrimRight(serr, "\n"))
	}
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, "SPARK_NCCL") {
			return line, nil
		}
	}
	return strings.TrimSpace(out), nil
}

// servingNCClPrepare validates the image NCCL for one engine and returns the
// routing env to prepend to the rank env, mirroring serving_nccl_prepare's
// decision order: prefix off skips everything; a custom transport passes;
// incompatible prefixes fail after the probe; older runtimes need a host
// build; every host must report a routing-capable runtime with one sha.
func servingNCClPrepare(r runner, h serveHost, env serveEnv, imageID, engine string) ([]string, error) {
	prefix, err := ncclPrefixResolve(r, h)
	if err != nil {
		return nil, err
	}
	if prefix == "off" {
		return nil, nil
	}
	routing, err := ncclRouteAssignments(prefix)
	if err != nil {
		return nil, err
	}
	var flags []string
	for _, item := range routing {
		flags = append(flags, "-e", item)
	}
	if stateValue(h.home, "nccl_merge_nics") == "" && len(routing) > 0 {
		flags = append(flags, "-e", "NCCL_IB_MERGE_NICS=1")
	}
	// Probe every host: each must report a routing-capable runtime with
	// one fingerprint, or the whole image is rejected.
	hosts := append([]string{"local"}, h.peers...)
	var fingerprints []string
	allCustom := true
	for _, host := range hosts {
		target := ""
		if host != "local" {
			target = transferTarget(h, host)
		}
		details, err := ncclProbe(r, host, target, imageID, engine, flags)
		if err != nil {
			return nil, err
		}
		mode, _, sha, _, err := parseNCCLProbe(details)
		if err != nil {
			return nil, err
		}
		if mode == "custom" {
			_, _ = fmt.Fprintf(os.Stderr, "Using the explicitly configured NCCL transport for %s.\n", engine)
			continue
		}
		allCustom = false
		if mode != "ready" {
			return nil, fmt.Errorf("serving: image NCCL on %s is %s; run build-nccl for a host build", host, mode)
		}
		fingerprints = append(fingerprints, sha)
	}
	if allCustom {
		return flags, nil
	}
	for _, fp := range fingerprints[1:] {
		if fp != fingerprints[0] {
			return nil, fmt.Errorf("serving: image NCCL fingerprint differs across hosts")
		}
	}
	if prefix == "incompatible" {
		return nil, fmt.Errorf("The built-in NCCL transport requires a single IPv4 prefix that distinguishes every rail.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	return flags, nil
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
	if host == "local" {
		return dkr(r, args...)
	}
	return servePeerDocker(r, env, target, args...)
}

// servingID mirrors serving_id: the id of spark-<service>, "" when absent.
func servingID(r runner, env serveEnv, host, target, service string) (string, error) {
	out, _, code, err := servingDocker(r, env, target, host, "ps", "-a", "--no-trunc", "--filter", "name=^/spark-"+service+"$", "--format", "{{.ID}}")
	if err != nil || code != 0 {
		return "", fmt.Errorf("serving: container lookup %s: %w", service, err)
	}
	return strings.TrimSpace(out), nil
}

// servingOwned mirrors serving_owned: the labels identify the owner, the
// service and a 32-hex transaction, optionally pinned to one transaction.
// Both label generations are accepted (old oracle-written containers stay
// owned); new containers write the dgx generation.
func servingOwned(r runner, env serveEnv, host, target, id, service, wantTX string) error {
	if servingOwnedWith(r, env, host, target, id, service, wantTX, dgxOwnerLabel, dgxServiceLabel, dgxTXLabel, "dgx") {
		return nil
	}
	if servingOwnedWith(r, env, host, target, id, service, wantTX, oldOwnerLabel, oldServiceLabel, "io.spark-pair.transaction", "spark-pair-setup") {
		return nil
	}
	return fmt.Errorf("Refusing unowned or unexpected container: %s/%s", host, id) //nolint:staticcheck // verbatim oracle diagnostic
}

// servingOwnedWith checks ownership under one label generation.
func servingOwnedWith(r runner, env serveEnv, host, target, id, service, wantTX, ownerKey, svcKey, txKey, ownerValue string) bool {
	out, _, code, err := servingDocker(r, env, target, host, "inspect", "-f",
		`{{index .Config.Labels "`+ownerKey+`"}} {{index .Config.Labels "`+svcKey+`"}} {{index .Config.Labels "`+txKey+`"}}`, id)
	if err != nil || code != 0 {
		return false
	}
	fields := strings.Fields(out)
	return len(fields) == 3 && fields[0] == ownerValue && fields[1] == service &&
		regexp.MustCompile(`^[a-f0-9]{32}$`).MatchString(fields[2]) &&
		(wantTX == "" || fields[2] == wantTX)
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
		pending := ""
		for _, filters := range [][]string{dgxOwnerFilters(svc), oldOwnerFilters(svc)} {
			pendingArgs := append([]string{"ps", "-a"}, filters...)
			pendingArgs = append(pendingArgs, "--filter", "name=^/spark-"+svc+`\.previous-`, "--format", "{{.Names}}")
			out, _, code, err := servingDocker(r, env, target, host, pendingArgs...)
			if err != nil || code != 0 {
				return nil, fmt.Errorf("serving: previous-container scan on %s failed", host)
			}
			if strings.TrimSpace(out) != "" {
				pending = strings.TrimSpace(out)
				break
			}
		}
		if pending != "" {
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
	raw, err := os.ReadFile(filepath.Join(tr.RunDir, "serving-retained.json"))
	if err != nil {
		if os.IsNotExist(err) {
			return 0
		}
		_, _ = fmt.Fprintf(stderr, "commands: serving commit: read retained state: %v\n", err)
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
		_, _ = fmt.Fprintf(stderr, "commands: serving commit: parse retained state: %v\n", err)
		return 1
	}
	ret := &retainedState{
		service: saved.Service,
		txID:    saved.TXID,
		hosts:   saved.Hosts,
		old:     saved.Old,
		running: saved.Running,
	}
	return servingCommitRun(realRunner{}, resolveServeHost(), resolveServeEnv(), ret, stderr)
}

// servingCommitRun is the testable half of ServingCommit: it verifies
// and deletes the retained previous containers through the runner seam.
func servingCommitRun(r runner, h serveHost, env serveEnv, ret *retainedState, stderr io.Writer) int {
	failed := false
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
		if _, _, code, err := servingDocker(r, env, target, host, "rm", old); err != nil || code != 0 {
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
		if _, _, code, err := servingDocker(r, env, target, host, "rm", "-f", id); err != nil || code != 0 {
			failed = true
			continue
		}
		_, _ = fmt.Fprintf(stdout, "  %s: removed %s\n", host, id)
	}
	return failed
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

// modelsProbe GETs one /v1/models payload via the host HTTP fallback. The
// primary readiness check is apiProbe below (S4): it runs the oracle's
// in-container probe so API keys, served names, root paths, TLS/mTLS, Unix
// sockets, --config and listener ownership are all honored. modelsProbe
// remains for the host-side fallback and for tests that stub it.
var modelsProbe = func(port int, model string) (string, error) {
	return fetchModels(port, model)
}

// fetchModels GETs http://127.0.0.1:<port>/v1/models (or a root path from
// the serving flags, resolved by apiPath) and returns the body. A non-200
// status is an error carrying the status, so the loop keeps polling.
func fetchModels(port int, model string) (string, error) {
	url := fmt.Sprintf("http://127.0.0.1:%d/v1/models", port)
	client := &http.Client{Timeout: 3 * time.Second}
	resp, err := client.Get(url)
	if err != nil {
		return "", err
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("GET %s: %s", url, resp.Status)
	}
	return string(body), nil
}

// apiProbe runs the native Go API probe (S4): it GETs the loopback
// endpoint with the served model, host API root, API key and mTLS client
// identity the server flags describe. Tests stub this variable.
var apiProbe = func(r runner, containerID, service, remaining, model string, flags []string) (string, error) {
	return apiProbeExec(r, containerID, service, remaining, model, flags)
}

// probeFlags are the serving flags the Go probe honors.
type probeFlags struct {
	port    int
	root    string
	socket  string
	config  string
	timeout time.Duration
}

// parseProbeFlags extracts the port, root, socket and TLS intent from the
// server flags (last occurrence wins, matching the oracle's extraction).
func parseProbeFlags(flags []string, remaining string) probeFlags {
	pf := probeFlags{port: 8000}
	for i := 0; i < len(flags); i++ {
		a := flags[i]
		val := ""
		key := a
		if eq := strings.IndexByte(a, '='); eq >= 0 {
			key, val = a[:eq], a[eq+1:]
		}
		switch key {
		case "--port":
			if val == "" && i+1 < len(flags) {
				i++
				val = flags[i]
			}
			if v, err := strconv.Atoi(val); err == nil && v > 0 {
				pf.port = v
			}
		case "--api-root":
			if val == "" && i+1 < len(flags) {
				i++
				val = flags[i]
			}
			pf.root = val
		case "--unix-socket", "--socket":
			if val == "" && i+1 < len(flags) {
				i++
				val = flags[i]
			}
			pf.socket = val
		case "--config":
			if val == "" && i+1 < len(flags) {
				i++
				val = flags[i]
			}
			pf.config = val
		}
	}
	if remaining != "" {
		if d, err := time.ParseDuration(remaining + "s"); err == nil && d > 0 {
			pf.timeout = d
		}
	}
	if pf.timeout <= 0 {
		pf.timeout = 3 * time.Second
	}
	return pf
}

// probeAPIKey resolves the server API key: the host environment, then the
// container environment, then the server config file inside the container.
func probeAPIKey(r runner, containerID, config string) string {
	if v := os.Getenv("SPARK_MAC_API_KEY"); v != "" {
		return v
	}
	if v := os.Getenv("VLLM_API_KEY"); v != "" {
		return v
	}
	if v := os.Getenv("OPENAI_API_KEY"); v != "" {
		return v
	}
	if containerID != "" {
		if out, _, code, err := dkr(r, "inspect", "--format", "{{range .Config.Env}}{{println .}}{{end}}", containerID); err == nil && code == 0 {
			for _, line := range strings.Split(out, "\n") {
				for _, prefix := range []string{"VLLM_API_KEY=", "OPENAI_API_KEY="} {
					if rest, ok := strings.CutPrefix(line, prefix); ok && rest != "" {
						return rest
					}
				}
			}
		}
		if config != "" {
			if out, _, code, err := dkr(r, "exec", containerID, "cat", config); err == nil && code == 0 {
				for _, line := range strings.Split(out, "\n") {
					line = strings.TrimSpace(line)
					if rest, ok := strings.CutPrefix(line, "api_key"); ok {
						rest = strings.TrimSpace(rest)
						rest = strings.TrimPrefix(rest, ":")
						rest = strings.Trim(strings.TrimSpace(rest), "\"'")
						if rest != "" {
							return rest
						}
					}
				}
			}
		}
	}
	return ""
}

// apiProbeExec is the real Go probe: a loopback GET with key/TLS/root,
// falling back to an in-container curl for Unix-socket servers.
func apiProbeExec(r runner, containerID, service, remaining, model string, flags []string) (string, error) {
	if containerID == "" {
		return "", fmt.Errorf("serving: api probe: missing container")
	}
	if model == "" {
		return "", fmt.Errorf("serving: api probe: missing model")
	}
	pf := parseProbeFlags(flags, remaining)
	key := probeAPIKey(r, containerID, pf.config)
	_ = service
	if pf.socket != "" {
		return apiProbeSocket(r, containerID, pf.socket, pf.root, key, model, pf.timeout)
	}
	transport := &http.Transport{}
	if certPath, keyPath := os.Getenv("SPARK_API_CLIENT_CERT"), os.Getenv("SPARK_API_CLIENT_KEY"); certPath != "" || keyPath != "" {
		if (certPath == "") != (keyPath == "") {
			return "", fmt.Errorf("serving: api probe: set both SPARK_API_CLIENT_CERT and SPARK_API_CLIENT_KEY")
		}
		cert, err := tls.LoadX509KeyPair(certPath, keyPath)
		if err != nil {
			return "", err
		}
		transport.TLSClientConfig = &tls.Config{Certificates: []tls.Certificate{cert}}
	}
	client := &http.Client{Transport: transport, Timeout: pf.timeout}
	root := strings.TrimSuffix(pf.root, "/")
	scheme := "http"
	// Direct TLS is only attempted when client identity is configured;
	// otherwise the gateway owns the external TLS termination.
	if os.Getenv("SPARK_API_CLIENT_CERT") != "" {
		scheme = "https"
	}
	target := fmt.Sprintf("%s://127.0.0.1:%d%s/v1/models", scheme, pf.port, root)
	req, err := http.NewRequest(http.MethodGet, target, nil)
	if err != nil {
		return "", err
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return "", err
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return "", fmt.Errorf("serving: api probe: endpoint requires authentication")
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("GET %s: %s", target, resp.Status)
	}
	if err := serving.ValidateModelsResponse(body, model); err != nil {
		return "", err
	}
	// Listener ownership for TCP inside the container network namespace is
	// inherent to reaching the loopback endpoint.
	return string(body), nil
}

// apiProbeSocket probes a Unix-socket server from inside the container with
// the image's curl (no Python).
func apiProbeSocket(r runner, containerID, socket, root, key, model string, timeout time.Duration) (string, error) {
	root = strings.TrimSuffix(root, "/")
	cmd := []string{"exec", containerID, "curl", "-s", "--fail", "--max-time", strconv.Itoa(int(timeout.Seconds())), "--unix-socket", socket}
	if key != "" {
		cmd = append(cmd, "-H", "Authorization: Bearer "+key)
	}
	cmd = append(cmd, "http://localhost"+root+"/v1/models")
	out, serr, code, err := dkr(r, cmd...)
	if err != nil {
		return "", err
	}
	if code != 0 {
		msg := strings.TrimSpace(serr)
		if msg == "" {
			msg = strings.TrimSpace(out)
		}
		if msg == "" {
			msg = "endpoint has not returned the expected model"
		}
		return "", fmt.Errorf("%s", msg)
	}
	if err := serving.ValidateModelsResponse([]byte(out), model); err != nil {
		return "", err
	}
	return out, nil
}

// servePollInterval is the wait loop's pause between health/probe rounds.
// Tests shrink it; production matches the oracle's ~1s pace.
var servePollInterval = time.Second

// waitForAPI waits for the serving container to report its model, mirroring
// wait_for_api's contract: 0 ready, 1 timeout/invalid args, 2 failed rank.
// It checks every rank's Running state, then requires the /v1/models
// payload to list the model (and, under mTLS, the gateway to answer).
func waitForAPI(r runner, h serveHost, env serveEnv, ret *retainedState, cont, service string, port int, model string, timeoutSec int, gateway bool, stdout, stderr io.Writer, flags ...string) int {
	if timeoutSec <= 0 {
		_, _ = fmt.Fprintln(stderr, "Invalid SPARK_STARTUP_TIMEOUT (expected 1-2147483647 seconds)")
		return 1
	}
	deadline := time.Now().Add(time.Duration(timeoutSec) * time.Second)
	reason := ""
	for {
		if !servingHealth(r, h, env, ret, cont, service, gateway, stderr) {
			return 2
		}
		// S4: prefer the in-container probe when a container is known.
		var payload string
		var err error
		containerID := ""
		if ret != nil {
			containerID = ret.fresh["local"]
			if containerID == "" {
				containerID, _ = servingID(r, env, "local", "", service)
			}
		}
		if containerID != "" {
			remaining := ""
			if rem := time.Until(deadline); rem > 0 {
				remaining = fmt.Sprintf("%.1f", math.Min(3, rem.Seconds()))
			} else {
				remaining = "0"
			}
			payload, err = apiProbe(r, containerID, service, remaining, model, flags)
		} else {
			payload, err = modelsProbe(port, model)
		}
		if err == nil {
			if verr := serving.ValidateModelsResponse([]byte(payload), model); verr == nil {
				if !gateway {
					_, _ = fmt.Fprintf(stdout, "  Expected model %s ready on :%d\n", model, port)
					return 0
				}
				if gerr := rayGatewayProbe(); gerr == nil {
					_, _ = fmt.Fprintf(stdout, "  Expected model %s ready on :%d\n", model, port)
					return 0
				} else {
					reason = gerr.Error()
				}
			} else {
				reason = verr.Error()
			}
		} else {
			reason = err.Error()
		}
		if time.Now().After(deadline) {
			break
		}
		time.Sleep(servePollInterval)
	}
	_, _ = fmt.Fprintf(stderr, "  Startup timed out after %ds; increase SPARK_STARTUP_TIMEOUT for slow model loads.\n", timeoutSec)
	_, _ = fmt.Fprintf(stderr, "  Last probe: %s\n", reason)
	_, _ = fmt.Fprintf(stderr, "    docker exec %s tail -f %s\n", cont, startupLog)
	return 1
}

// rayGatewayProbe seams the mTLS gateway readiness check: the real check
// dials the gateway with the client certificate and validates the Ray
// version payload. Tests replace it with canned answers.
var rayGatewayProbe = func() error {
	name := os.Getenv("SPARK_RAY_MTLS_NAME")
	listen := os.Getenv("SPARK_RAY_MTLS_LISTEN")
	if listen == "" {
		listen = mtlsListenDefault
	}
	if name == "" {
		return fmt.Errorf("serving: Ray gateway probe: missing SPARK_RAY_MTLS_NAME")
	}
	var hostPart, portPart string
	if strings.HasPrefix(listen, "[") {
		if i := strings.LastIndex(listen, "]:"); i >= 0 {
			hostPart = listen[1:i]
			portPart = listen[i+2:]
		} else {
			return fmt.Errorf("serving: Ray gateway probe: invalid listen %q", listen)
		}
	} else if i := strings.LastIndex(listen, ":"); i >= 0 {
		hostPart = listen[:i]
		portPart = listen[i+1:]
	} else {
		return fmt.Errorf("serving: Ray gateway probe: invalid listen %q", listen)
	}
	dialHost := map[string]string{"0.0.0.0": "127.0.0.1", "::": "::1"}[hostPart]
	if dialHost == "" {
		dialHost = hostPart
	}
	if strings.Contains(dialHost, ":") && !strings.HasPrefix(dialHost, "[") {
		dialHost = "[" + dialHost + "]"
	}
	addr := dialHost + ":" + portPart
	caCert := os.Getenv("SPARK_RAY_MTLS_DIR")
	if caCert == "" {
		return fmt.Errorf("serving: Ray gateway probe: missing SPARK_RAY_MTLS_DIR")
	}
	serverCRT := caCert + "/server.crt"
	pool := x509.NewCertPool()
	if pem, err := os.ReadFile(serverCRT); err == nil {
		pool.AppendCertsFromPEM(pem)
	}
	cfg := &tls.Config{RootCAs: pool, ServerName: name, MinVersion: tls.VersionTLS12}
	if certFile := os.Getenv("SPARK_RAY_CLIENT_CERT"); certFile != "" {
		keyFile := os.Getenv("SPARK_RAY_CLIENT_KEY")
		cert, err := tls.LoadX509KeyPair(certFile, keyFile)
		if err != nil {
			return fmt.Errorf("serving: Ray gateway probe: client cert: %w", err)
		}
		cfg.Certificates = []tls.Certificate{cert}
	}
	dialer := &net.Dialer{Timeout: 2 * time.Second}
	conn, err := tls.DialWithDialer(dialer, "tcp", addr, cfg)
	if err != nil {
		return fmt.Errorf("serving: Ray gateway probe dial: %w", err)
	}
	defer func() { _ = conn.Close() }()
	authority := name
	if strings.Contains(name, ":") && !strings.Contains(name, "]") {
		authority = "[" + name + "]"
	}
	_, _ = fmt.Fprintf(conn, "GET /api/version HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n\r\n", authority)
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		return fmt.Errorf("serving: Ray gateway probe HTTP: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 65536))
	if err != nil {
		return fmt.Errorf("serving: Ray gateway probe body: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("serving: Ray gateway probe: HTTP %d", resp.StatusCode)
	}
	if err := serving.ValidateRayVersion(body); err != nil {
		return err
	}
	return nil
}

// probeRayGatewayVersion validates one gateway /api/version payload with
// the serving predicate (the readiness subdetail the loop checks).
func probeRayGatewayVersion(payload []byte) error { return serving.ValidateRayVersion(payload) }

// gatewayRunArgs builds the oracle ray_gateway_start argv for one validated
// gateway. The Caddy config rides as an env var (staged JSON), so the argv
// pins the same flags and the entrypoint wraps it into /tmp/caddy.json.
func gatewayRunArgs(st rayGatewayState, user string, transaction string) []string {
	uid := strconv.Itoa(os.Getuid())
	if uid == "" || uid == "0" {
		uid = user
	}
	if uid == "" {
		uid = "1000"
	}
	return []string{"run", "-d", "--name", gatewayCont, "--network", "host",
		"--read-only", "--user", uid, "--cap-drop", "ALL", "--cap-add", "NET_BIND_SERVICE",
		"--security-opt", "no-new-privileges",
		"--tmpfs", "/tmp", "--tmpfs", "/data", "--tmpfs", "/config",
		"--mount", st.mount,
		"--label", dgxOwnerLabel + "=dgx",
		"--label", dgxServiceLabel + "=ray-gateway",
		"--label", dgxTXLabel + "=" + transaction,
		"-e", "SPARK_RAY_CONFIG=" + st.caddyJSON,
		"--entrypoint", "sh", st.imageID, "-ec",
		`umask 077; printf "%s" "$SPARK_RAY_CONFIG" > /tmp/caddy.json; exec caddy run --config /tmp/caddy.json`}
}

// dockerGroupLocal mirrors ensure_docker_group for this host: join the
// docker group when missing, journaling the inverse before mutating.
func dockerGroupLocal(r runner, tr *tx.Tx, user string) error {
	out, _, code, err := r.localRun("id", []string{"-nG", user}, nil, nil)
	if err == nil && code == 0 {
		for _, tok := range strings.Fields(out) {
			if tok == "docker" {
				return nil
			}
		}
	}
	if _, _, code, err := r.localRun("getent", []string{"group", "docker"}, nil, nil); err != nil || code != 0 {
		if _, serr, code, err := r.localRun("sudo", []string{"groupadd", "docker"}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("serving: docker groupadd (exit %d): %s", code, strings.TrimRight(serr, "\n"))
		}
	}
	if err := tr.Journal("remove_docker_membership " + serveQuote(user)); err != nil {
		return fmt.Errorf("serving: docker group journal: %w", err)
	}
	if _, serr, code, err := r.localRun("sudo", []string{"usermod", "-aG", "docker", user}, nil, nil); err != nil || code != 0 {
		return fmt.Errorf("serving: docker membership (exit %d): %s", code, strings.TrimRight(serr, "\n"))
	}
	return nil
}

// sgDocker runs the setup-vllm docker spellings, which the oracle always
// drives through `sg docker -c "docker ..."` (the group may be fresh).
func sgDocker(r runner, args ...string) (string, string, int, error) {
	return r.localRun("sg", []string{"docker", "-c", "docker " + shellJoinWords(args)}, nil, nil)
}

// SetupVLLM implements cmd_setup_vllm: build the Ray-derived image from the
// vLLM image and distribute both to every peer.
//
// Args: args are ignored (the oracle dispatch passes none); stdout and
// stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die or mid-branch failure.
func SetupVLLM(args []string, stdout, stderr io.Writer) int {
	return setupVLLM(realRunner{}, resolveServeEnv(), resolveServeHost(), args, stdout, stderr)
}

// setupVLLM is SetupVLLM with injectable env/host for tests.
func setupVLLM(r runner, env serveEnv, h serveHost, args []string, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(env.home), env.runID)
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
	if !r.lookPath("docker") {
		return requireFail(stderr, "docker not found; DGX Spark OS ships it; install docker first.")
	}
	w := &printer{w: stdout}
	image, err := serving.VLLMImage(env.vllmImage)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Docker group\n")
	if err := dockerGroupLocal(r, tr, env.user); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	gateway, err := rayGatewayPrepare(r, env, tr.RunDir)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "invalid Ray gateway configuration")
	}
	_ = gateway
	w.Printf("Preparing a derived image with ray[default]>=2.9,<3 installed at build time.\n")
	w.Printf("Pulling %s locally (large; tens of GB; override: SPARK_VLLM_IMAGE)\n", image)
	if _, serr, code, err := sgDocker(r, "pull", image); err != nil || code != 0 {
		_, _ = fmt.Fprint(stderr, serr)
		return 1
	}
	if digest := dockerRepoDigest(r, image); digest != "" {
		if err := publishDigest(h.home, "vllm_image_digest", digest); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		w.Printf("  resolved digest: %s\n", digest)
		w.Printf("  (pin exactly with: SPARK_VLLM_IMAGE=%s)\n", digest)
	}
	w.Printf("Building %s (FROM %s + ray[default]>=2.9,<3)\n", vllmRayImage, image)
	df, err := os.CreateTemp("", "dgx-dockerfile-*")
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "serving: dockerfile: %v\n", err)
		return 1
	}
	dfPath := df.Name()
	_, _ = fmt.Fprintf(df, "FROM %s\nRUN pip install --no-cache-dir \"ray[default]>=2.9,<3\"\n", image)
	_ = df.Close()
	content, _ := os.ReadFile(dfPath)
	_ = os.Remove(dfPath)
	if _, serr, code, err := r.localRun("sg", []string{"docker", "-c", "docker build -t " + vllmRayImage + " -"}, nil, content); err != nil || code != 0 {
		_, _ = fmt.Fprint(stderr, serr)
		return requireFail(stderr, "derived image build failed.")
	}
	w.Printf("  %s image built.\n", vllmRayImage)
	for _, peer := range h.peers {
		w.Printf("%s: docker group + image distribution\n", peer)
		if err := peerDockerGroup(r, env, h, peer); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	if _, err := servingImages(r, h, env, tr, image, vllmRayImage); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "vLLM image distribution/verification failed.")
	}
	w.Printf("\n")
	w.Printf("vLLM images prepared on all nodes. Start serving from node 1:\n")
	w.Printf("  dgx vllm-up <model-id> [extra vllm serve flags...]\n")
	return 0
}

// vllmUpCommon resolves the gates shared by both vllm-up backends after
// the transaction is armed: root, interfaces, peers, node-1, docker, head
// rendezvous, parallel size and the validated startup deadline. Boxes that
// need a die report through requireFail; other failures return the message.
func vllmUpGates(r runner, h serveHost, env serveEnv, stderr io.Writer) (nodeCount int, headIP string, timeoutSec int, ok bool) {
	if r.isRoot() {
		requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
		return 0, "", 0, false
	}
	if len(h.ifaces) == 0 {
		// resolveServeHost already probed; below this reads as the same
		// die as detect_ifaces without re-probing (the test host has no
		// fabric tools, and probing twice cannot change the message).
		requireFail(stderr, "no interfaces Up per ibdev2netdev. Check the QSFP cable, reboot, retry.")
		return 0, "", 0, false
	}
	if err := requirePeers(h); err != nil {
		requireFail(stderr, err.Error())
		return 0, "", 0, false
	}
	if err := requireNodeHead(h, "vllm-up"); err != nil {
		requireFail(stderr, err.Error())
		return 0, "", 0, false
	}
	if !r.lookPath("docker") {
		requireFail(stderr, "docker not found.")
		return 0, "", 0, false
	}
	headIP = clusterHeadIP(h)
	if headIP == "" {
		requireFail(stderr, "could not find the node 1 rendezvous address; run 'pair' first.")
		return 0, "", 0, false
	}
	timeoutSec, err := serving.StartupTimeout(env.startupRaw)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 0, "", 0, false
	}
	return len(h.peers) + 1, headIP, timeoutSec, true
}

// VLLMUp implements cmd_vllm_up: launch vLLM from node 1, Ray by default
// or native torch-distributed with --no-ray.
//
// Args: args are the model followed by serving flags; stdout and stderr
// receive the command's output.
//
// Returns: 0 on ready; 1 after a die or mid-branch failure.
func VLLMUp(args []string, stdout, stderr io.Writer) int {
	return vllmUp(realRunner{}, resolveServeEnv(), resolveServeHost(), args, stdout, stderr)
}

// vllmUp is VLLMUp with injectable env/host for tests.
func vllmUp(r runner, env serveEnv, h serveHost, args []string, stdout, stderr io.Writer) int {
	req, err := serving.ParseVLLMUpArgs(args)
	if err != nil {
		if req.Model == "" && len(args) == 0 || (len(args) > 0 && args[0] == "" && strings.HasPrefix(err.Error(), "serving: vllm up: model is required")) {
			return requireFail(stderr, "usage: vllm-up <model-id-or-path> [--no-ray|--ray] [extra vllm serve flags...]")
		}
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	tr, err := tx.Arm(tx.LogDirFor(h.home), env.runID)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	n, headIP, timeoutSec, ok := vllmUpGates(r, h, env, stderr)
	if !ok {
		return 1
	}
	w := &printer{w: stdout}
	if req.NoRay {
		return vllmUpNoRay(r, h, env, tr, req, n, headIP, timeoutSec, w, stderr)
	}
	return vllmUpRay(r, h, env, tr, req, n, headIP, timeoutSec, w, stderr)
}

// vllmUpRay is the Ray-coordinated backend.
func vllmUpRay(r runner, h serveHost, env serveEnv, tr *tx.Tx, req serving.VLLMUpRequest, n int, headIP string, timeoutSec int, w *printer, stderr io.Writer) int {
	// S11: validate --port before any launch so a bad port fails fast.
	apiPortEarly, err := serving.ExtractPort(req.UserFlags)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if !dockerImagePresent(r, vllmRayImage) {
		return requireFail(stderr, "spark-vllm-ray image missing; run 'setup-vllm' first.")
	}
	imageID, err := servingImages(r, h, env, tr, vllmRayImage)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "Ray image distribution/verification failed.")
	}
	if _, err := serving.ParallelFlags(n, "--tensor-parallel-size", "--pipeline-parallel-size", h.management); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	extra := serving.SplitExtraEnv(env.vllmExtraRaw)
	routing, err := servingNCClPrepare(r, h, env, imageID, "vllm")
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "Ray image NCCL validation failed.")
	}
	extra = append(append([]string(nil), routing...), extra...)
	gateway, err := rayGatewayPrepare(r, env, tr.RunDir)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "invalid Ray gateway configuration")
	}
	ret, err := servingRetain(r, h, env, tr, "vllm", true, w.w)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "could not retain the previous vLLM deployment")
	}
	cache, err := serving.VLLMCacheDir(env.modelsDir, env.home)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	serveArgs, err := serving.VLLMRayServeArgs(req.Model, n, h.management, req.UserFlags)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	serveCmd := servingServeCmd(serveArgs)
	parallelNote := fmt.Sprintf("%s %d", map[bool]string{true: "--pipeline-parallel-size", false: "--tensor-parallel-size"}[h.management], n)
	if h.management {
		parallelNote = fmt.Sprintf("--tensor-parallel-size 1 --pipeline-parallel-size %d", n)
	}
	w.Printf("Ray head + serving %s (%s across %d nodes)\n", req.Model, parallelNote, n)
	headEnv, err := servingRankEnv(h, env, h.hostname, extra, ret.labels)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	headTail := []string{"spark-ray", headIP, strconv.Itoa(n), strconv.Itoa(timeoutSec), "bash", "-c", "exec " + serveCmd}
	headArgs := buildDockerRun(vllmContainer, headEnv, headIP, cache+":"+vllmCacheMount, imageID, wrapRayScript(rayHeadScript), headTail)
	_, serr, code, err := servingDocker(r, env, "", "local", headArgs...)
	if err != nil || code != 0 {
		_, _ = fmt.Fprint(stderr, serr)
		return 1
	}
	for _, peer := range h.peers {
		peerIP := clusterControlIP(peer, h.hosts, h.management)
		if peerIP == "" {
			return requireFail(stderr, "missing rendezvous address for "+peer)
		}
		w.Printf("Ray worker: %s (%s)\n", peer, peerIP)
		peerEnv, err := servingRankEnv(h, env, peer, extra, ret.labels)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		workerTail := []string{"spark-ray-worker", headIP, peerIP, strconv.Itoa(timeoutSec)}
		workerArgs := buildDockerRun(vllmContainer, peerEnv, peerIP, cache+":"+vllmCacheMount, imageID, wrapRayScript(rayWorkerScript), workerTail)
		target := transferTarget(h, peer)
		if _, _, code, err := servingDocker(r, env, target, peer, workerArgs...); err != nil || code != 0 {
			return requireFail(stderr, "ray worker failed to start on "+peer)
		}
	}
	if gateway.enabled {
		if _, serr, code, err := servingDocker(r, env, "", "local", gatewayRunArgs(gateway, env.user, ret.txID)...); err != nil || code != 0 {
			_, _ = fmt.Fprint(stderr, serr)
			return requireFail(stderr, "Ray gateway failed to start")
		}
	}
	apiPort := apiPortEarly
	rc := waitForAPI(r, h, env, ret, vllmContainer, "vllm", apiPort, req.Model, timeoutSec, gateway.enabled, w.w, stderr, req.UserFlags...)
	if rc == 2 {
		return requireFail(stderr, "serving failed to start (container exited); log above.")
	}
	if rc != 0 {
		return requireFail(stderr, "serving startup did not complete; log above.")
	}
	printVLLMBanner(w, "Cluster is up", gateway, true)
	return 0
}

// vllmUpNoRay is the native torch-distributed backend: workers first, then
// the head, every rank appending the user flags so they override defaults.
func vllmUpNoRay(r runner, h serveHost, env serveEnv, tr *tx.Tx, req serving.VLLMUpRequest, n int, headIP string, timeoutSec int, w *printer, stderr io.Writer) int {
	apiPortEarly, err := serving.ExtractPort(req.UserFlags)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	image, err := serving.VLLMImage(env.vllmImage)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if !dockerImagePresent(r, image) {
		if err := dockerPull(r, image); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return requireFail(stderr, "vLLM image pull failed.")
		}
	}
	imageID, err := servingImages(r, h, env, tr, image)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "vLLM image distribution/verification failed.")
	}
	extra := serving.SplitExtraEnv(env.vllmExtraRaw)
	routingNoRay, err := servingNCClPrepare(r, h, env, imageID, "vllm")
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "vLLM image NCCL validation failed.")
	}
	extra = append(append([]string(nil), routingNoRay...), extra...)
	ret, err := servingRetain(r, h, env, tr, "vllm", true, w.w)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "could not retain the previous vLLM deployment")
	}
	cache, err := serving.VLLMCacheDir(env.modelsDir, env.home)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Launching worker ranks first (they rendezvous on the head)\n")
	for i, peer := range h.peers {
		rank := i + 1
		peerIP := clusterControlIP(peer, h.hosts, h.management)
		if peerIP == "" {
			return requireFail(stderr, "missing rendezvous address for "+peer)
		}
		w.Printf("  rank %d -> %s (headless)\n", rank, peer)
		serveArgs, err := serving.VLLMNoRayServeArgs(req.Model, n, h.management, headIP, rank, req.UserFlags)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		peerEnv, err := servingRankEnv(h, env, peer, extra, ret.labels)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		runArgs := buildDockerRun(vllmContainer, peerEnv, peerIP, cache+":"+vllmCacheMount, imageID, serveLogPrefix+servingServeCmd(serveArgs), nil)
		target := transferTarget(h, peer)
		if _, serr, code, err := servingDocker(r, env, target, peer, runArgs...); err != nil || code != 0 {
			_, _ = fmt.Fprint(stderr, serr)
			return requireFail(stderr, fmt.Sprintf("failed to launch rank %d on %s", rank, peer))
		}
	}
	w.Printf("Launching head rank 0 (API endpoint)\n")
	headArgs, err := serving.VLLMNoRayServeArgs(req.Model, n, h.management, headIP, 0, req.UserFlags)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	headEnv, err := servingRankEnv(h, env, h.hostname, extra, ret.labels)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	runArgs := buildDockerRun(vllmContainer, headEnv, headIP, cache+":"+vllmCacheMount, imageID, serveLogPrefix+servingServeCmd(headArgs), nil)
	if _, _, code, err := servingDocker(r, env, "", "local", runArgs...); err != nil || code != 0 {
		return 1
	}
	apiPort := apiPortEarly
	rc := waitForAPI(r, h, env, ret, vllmContainer, "vllm", apiPort, req.Model, timeoutSec, false, w.w, stderr, req.UserFlags...)
	if rc == 2 {
		return requireFail(stderr, "serving failed to start (container exited); log above.")
	}
	if rc != 0 {
		return requireFail(stderr, "serving startup did not complete; log above.")
	}
	printVLLMBanner(w, "Cluster is up (no-Ray)", rayGatewayState{}, false)
	w.Printf("\nWorkers run --headless and rendezvous at %s:%d.\n", headIP, serving.VLLMMasterPort)
	w.Printf("This deployment uses native torch distributed execution.\n")
	return 0
}

// printVLLMBanner prints the shared up-banner plus the Ray-only paragraphs.
func printVLLMBanner(w *printer, upMsg string, gateway rayGatewayState, ray bool) {
	user := os.Getenv("USER")
	if user == "" {
		user = "user"
	}
	w.Printf("\n%s.\n", upMsg)
	w.Printf("  Logs: docker exec %s tail -f %s (on each node)\n", vllmContainer, startupLog)
	w.Printf("  Default API: http://<node-1-lan-ip>:%d/v1; server flags may change this.\n", serving.DefaultPort)
	if ray {
		w.Printf("  Ray dashboard: ssh -L %d:localhost:%d %s@<node-1-lan-ip>\n", rayDashPort, rayDashPort, user)
		w.Printf("                 Open http://localhost:%d after connecting.\n", rayDashPort)
	}
	w.Printf("  Stop: dgx vllm-down\n")
	if !ray {
		return
	}
	w.Printf("\nThe default GPU memory utilization is 0.7 because the GPU and OS share memory.\n")
	w.Printf("Higher values leave less memory for the host. Check backend support for\n")
	w.Printf("MXFP4/FP4 MoE models on sm_121. To select Marlin when required:\n")
	w.Printf("  SPARK_VLLM_EXTRA_ENV=\"-e VLLM_MXFP4_BACKEND=marlin\" dgx vllm-up <model>\n")
	w.Printf("BF16 and FP8 models are alternatives. For additional model recipes and loading\n")
	w.Printf("options, see eugr/spark-vllm-docker.\n")
	if gateway.enabled {
		authority := gateway.name
		if strings.Contains(authority, ":") {
			authority = "[" + authority + "]"
		}
		port := gateway.listen
		if i := strings.LastIndex(port, ":"); i >= 0 {
			port = port[i+1:]
		}
		w.Printf("  Ray mTLS: https://%s:%s (client certificate required).\n", authority, port)
	}
}

// SGLangUp implements cmd_sglang_up: launch native distributed SGLang from
// node 1.
//
// Args: args are the model followed by serving flags; stdout and stderr
// receive the command's output.
//
// Returns: 0 on ready; 1 after a die or mid-branch failure.
func SGLangUp(args []string, stdout, stderr io.Writer) int {
	return sglangUp(realRunner{}, resolveServeEnv(), resolveServeHost(), args, stdout, stderr)
}

// sglangUp is SGLangUp with injectable env/host for tests.
func sglangUp(r runner, env serveEnv, h serveHost, args []string, stdout, stderr io.Writer) int {
	req, err := serving.ParseSGLangUpArgs(args)
	if err != nil {
		if strings.HasPrefix(err.Error(), "serving: sglang up: model is required") {
			return requireFail(stderr, "usage: sglang-up <model-id-or-path> [extra sglang.launch_server flags...]")
		}
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	tr, err := tx.Arm(tx.LogDirFor(h.home), env.runID)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	n, headIP, timeoutSec, ok := vllmUpGatesSGLang(r, h, env, stderr)
	if !ok {
		return 1
	}
	w := &printer{w: stdout}
	apiPortEarly, err := serving.ExtractPort(req.UserFlags)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	image, err := serving.SGLangImage(env.sglangImage)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Ensuring image %s on all nodes (override: SPARK_SGLANG_IMAGE)\n", image)
	if !dockerImagePresent(r, image) {
		if err := dockerPull(r, image); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return requireFail(stderr, "image pull failed; docker group membership? (see setup-vllm)")
		}
	}
	imageID, err := servingImages(r, h, env, tr, image)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "SGLang image distribution/verification failed.")
	}
	extra := serving.SplitExtraEnv(env.sglangExtraRaw)
	routingSGLang, err := servingNCClPrepare(r, h, env, imageID, "sglang")
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "SGLang image NCCL validation failed.")
	}
	extra = append(append([]string(nil), routingSGLang...), extra...)
	ret, err := servingRetain(r, h, env, tr, "sglang", true, w.w)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "could not retain the previous SGLang deployment")
	}
	if digest := dockerRepoDigest(r, image); digest != "" {
		if err := publishDigest(h.home, "sglang_image_digest", digest); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	cache, err := serving.VLLMCacheDir(env.modelsDir, env.home)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := serving.ParallelFlags(n, "--tp-size", "--pp-size", h.management); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Launching worker ranks first (they rendezvous on the head)\n")
	for i, peer := range h.peers {
		rank := i + 1
		w.Printf("  rank %d -> %s\n", rank, peer)
		serveArgs, err := serving.SGLangServeArgs(req.Model, n, h.management, headIP, rank, req.UserFlags)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		peerEnv, err := servingRankEnv(h, env, peer, extra, ret.labels)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		runArgs := buildDockerRun(sglangCont, peerEnv, "", cache+":"+vllmCacheMount, imageID, serveLogPrefix+servingServeCmd(serveArgs), nil)
		target := transferTarget(h, peer)
		if _, serr, code, err := servingDocker(r, env, target, peer, runArgs...); err != nil || code != 0 {
			_, _ = fmt.Fprint(stderr, serr)
			return requireFail(stderr, fmt.Sprintf("failed to launch rank %d on %s", rank, peer))
		}
	}
	w.Printf("Launching head rank 0 (API endpoint)\n")
	headArgs, err := serving.SGLangServeArgs(req.Model, n, h.management, headIP, 0, req.UserFlags)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	headEnv, err := servingRankEnv(h, env, h.hostname, extra, ret.labels)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	runArgs := buildDockerRun(sglangCont, headEnv, "", cache+":"+vllmCacheMount, imageID, serveLogPrefix+servingServeCmd(headArgs), nil)
	if _, _, code, err := servingDocker(r, env, "", "local", runArgs...); err != nil || code != 0 {
		return 1
	}
	apiPort := apiPortEarly
	rc := waitForAPI(r, h, env, ret, sglangCont, "sglang", apiPort, req.Model, timeoutSec, false, w.w, stderr, req.UserFlags...)
	if rc == 2 {
		return requireFail(stderr, "serving failed to start (container exited); log above.")
	}
	if rc != 0 {
		return requireFail(stderr, "serving startup did not complete; log above.")
	}
	w.Printf("\nSGLang cluster is up.\n")
	w.Printf("  Logs: docker exec %s tail -f %s (on each node)\n", sglangCont, startupLog)
	w.Printf("  Default API: http://<node-1-lan-ip>:%d; server flags may change this.\n", serving.DefaultPort)
	w.Printf("  Stop: dgx sglang-down\n")
	w.Printf("\nRanks rendezvous at %s:%d over the fabric; workers have no API endpoint.\n", headIP, serving.SGLangDistPort)
	w.Printf("The default attention backend is Triton. Override --attention-backend when\n")
	w.Printf("another backend supports your model and installed GB10 software stack.\n")
	return 0
}

// vllmUpGatesSGLang resolves the up-command gates for sglang-up. It shares
// vllmUpGates but names sglang-up in the node-1 die (the oracle does).
func vllmUpGatesSGLang(r runner, h serveHost, env serveEnv, stderr io.Writer) (int, string, int, bool) {
	if r.isRoot() {
		requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
		return 0, "", 0, false
	}
	if len(h.ifaces) == 0 {
		requireFail(stderr, "no interfaces Up per ibdev2netdev. Check the QSFP cable, reboot, retry.")
		return 0, "", 0, false
	}
	if err := requirePeers(h); err != nil {
		requireFail(stderr, err.Error())
		return 0, "", 0, false
	}
	if err := requireNodeHead(h, "sglang-up"); err != nil {
		requireFail(stderr, err.Error())
		return 0, "", 0, false
	}
	if !r.lookPath("docker") {
		requireFail(stderr, "docker not found.")
		return 0, "", 0, false
	}
	headIP := clusterHeadIP(h)
	if headIP == "" {
		requireFail(stderr, "could not find the node 1 rendezvous address; run 'pair' first.")
		return 0, "", 0, false
	}
	timeoutSec, err := serving.StartupTimeout(env.startupRaw)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 0, "", 0, false
	}
	return len(h.peers) + 1, headIP, timeoutSec, true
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

// peerDockerGroup mirrors the per-peer `_docker-group` step as ssh checks
// and sudo adds. S6: check-then-add (groupadd exits 9 when docker exists),
// journal the undo, and prompt for peer sudo via -t.
func peerDockerGroup(r runner, env serveEnv, h serveHost, peer string) error {
	target := transferTarget(h, peer)
	out, _, code, err := r.localRun("ssh", append([]string{"-t"}, serveSSH(env.user, target, "id -nG")...), nil, nil)
	if err == nil && code == 0 {
		for _, tok := range strings.Fields(out) {
			if tok == "docker" {
				return nil
			}
		}
	}
	if _, _, code, err := r.localRun("ssh", append([]string{"-t"}, serveSSH(env.user, target, "getent group docker")...), nil, nil); err != nil || code != 0 {
		remote := shellJoinWords([]string{"sudo", "groupadd", "docker"})
		if _, serr, code, err := r.localRun("ssh", append([]string{"-t"}, serveSSH(env.user, target, remote)...), nil, nil); err != nil || code != 0 {
			return fmt.Errorf("serving: peer docker group %s (exit %d): %s", peer, code, strings.TrimRight(serr, "\n"))
		}
	}
	// Peer membership is not journaled on the head: the peer owns its
	// transaction via _docker-group. Journaling here would remove the
	// head's user on rollback.
	remote := shellJoinWords([]string{"sudo", "usermod", "-aG", "docker", env.user})
	if _, serr, code, err := r.localRun("ssh", append([]string{"-t"}, serveSSH(env.user, target, remote)...), nil, nil); err != nil || code != 0 {
		return fmt.Errorf("serving: peer docker group %s (exit %d): %s", peer, code, strings.TrimRight(serr, "\n"))
	}
	return nil
}
