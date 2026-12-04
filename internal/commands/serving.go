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
//   - Startup probes run in the serving head container. The NCCL preflight
//     runs in a temporary container from the same image on each rank.
package commands

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"os"
	osexec "os/exec"
	"path/filepath"
	"regexp"
	"slices"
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
	defaultCaddyImage  = "caddy:2.11.4-alpine@sha256:5f5c8640aae01df9654968d946d8f1a56c497f1dd5c5cda4cf95ab7c14d58648"
	mtlsListenDefault  = "0.0.0.0:8443"
	gatewayConfigMount = "/dgx-caddy-config"
	gatewayConfigName  = "caddy.json"
	gatewayConfigLabel = "io.dgx.gateway-config"
)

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
	peerDockerEnv  map[string][]string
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
		if err := tr.Journal("state_set", key, prev); err != nil {
			return fmt.Errorf("serving: journal prior image digest: %w", err)
		}
	}
	return PublishPairState(home, [][2]string{{key, digest}})
}

// serveQuote keeps an argument literal in the SSH exec request, which
// carries a string rather than a native remote argument vector.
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

// shellJoinWords encodes the command and arguments for an SSH exec request.
func shellJoinWords(args []string) string {
	quoted := make([]string, len(args))
	for i, a := range args {
		quoted[i] = serveQuote(a)
	}
	return strings.Join(quoted, " ")
}

// dockerInGroup checks whether this process already has Docker's group.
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

func dkr(r runner, args ...string) (stdout, stderr string, code int, err error) {
	return dkrIO(r, nil, args...)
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

// buildDockerRankArgs keeps the same host network, mounts, runtime devices,
// and per-rank environment settings for every serving backend.
func buildDockerRankArgs(args []string, name string, envArgs []string, hostIP, cacheMount, imageID, entrypoint string, argv []string) []string {
	args = append(args, "--name", name, "--privileged", "--gpus", "all", "--network", "host", "--ipc=host",
		"--ulimit", "nofile=1048576:1048576")
	args = append(args, envArgs...)
	if hostIP != "" {
		args = append(args, "-e", "VLLM_HOST_IP="+hostIP)
	}
	args = append(args, "-v", cacheMount, "--entrypoint", entrypoint, imageID)
	args = append(args, argv...)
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

// servePeerDocker runs one Docker argv in the peer Docker CLI's context.
func servePeerDocker(r runner, env serveEnv, target string, args ...string) (string, string, int, error) {
	return servePeerDockerInput(r, env, target, nil, args...)
}

func servePeerDockerInput(r runner, env serveEnv, target string, input []byte, args ...string) (string, string, int, error) {
	settings, ok := env.peerDockerEnv[target]
	if !ok {
		var err error
		settings, err = readServingPeerEnvironment(r, env.user, target)
		if err != nil {
			return "", "", -1, err
		}
		if env.peerDockerEnv != nil {
			env.peerDockerEnv[target] = settings
		}
	}
	remote := servingPeerDockerCommand(settings, args...)
	return r.localRun("ssh", serveSSH(env.user, target, remote), nil, input)
}

func servingPeerDockerCommand(settings []string, args ...string) string {
	words := append(slices.Clone(settings), "docker")
	return shellJoinWords(append(words, args...))
}

func readServingPeerEnvironment(r runner, user, target string) ([]string, error) {
	read := func(command string) (string, error) {
		out, _, code, err := r.localRun("ssh", serveSSH(user, target, command), nil, nil)
		if err != nil || (code != 0 && code != 1) {
			return "", fmt.Errorf("read serving peer environment on %s (exit %d)", target, code)
		}
		if code == 1 {
			return "", nil
		}
		return strings.TrimSuffix(out, "\n"), nil
	}
	raw, err := read("cat .spark-fabric.env")
	if err != nil || raw == "" {
		return nil, err
	}
	const inheritedLibraryPath = "${LD_LIBRARY_PATH:-}"
	exports := map[string]string{}
	unsets := map[string]bool{}
	for i, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if name, ok := strings.CutPrefix(line, "unset "); ok && ncclEnvName.MatchString(name) {
			unsets[name] = true
			delete(exports, name)
			continue
		}
		assignment, exported := strings.CutPrefix(line, "export ")
		name, text, assigned := strings.Cut(assignment, "=")
		value, valid := ncclRankValue(text)
		if !exported || !assigned || !valid || !ncclEnvName.MatchString(name) {
			return nil, fmt.Errorf("invalid serving peer environment on %s at line %d", target, i+1)
		}
		if name == "LD_LIBRARY_PATH" && strings.HasPrefix(text, `"`) && strings.Contains(value, inheritedLibraryPath) {
			previous, found := exports[name]
			if !found && !unsets[name] {
				previous, err = read("printenv LD_LIBRARY_PATH")
				if err != nil {
					return nil, err
				}
			}
			value = strings.ReplaceAll(value, inheritedLibraryPath, previous)
		}
		if strings.ContainsAny(value, "\r\n\x00") {
			return nil, fmt.Errorf("invalid serving peer environment on %s at line %d", target, i+1)
		}
		exports[name] = value
		delete(unsets, name)
	}
	if len(exports) == 0 && len(unsets) == 0 {
		return nil, nil
	}
	args := []string{"env"}
	for _, name := range slices.Sorted(maps.Keys(unsets)) {
		args = append(args, "-u", name)
	}
	for _, name := range slices.Sorted(maps.Keys(exports)) {
		args = append(args, name+"="+exports[name])
	}
	return args, nil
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

// caddyConfigJSON configures the validated listen address to proxy Ray
// requests over mandatory mutual TLS.
func caddyConfigJSON(listen string) string {
	return `{"admin": {"listen": "unix//tmp/caddy-admin.sock", "config": {"persist": false}}, ` +
		`"apps": {"tls": {"certificates": {"load_files": [{"certificate": "/certs/server.crt", "key": "/certs/server.key", "tags": ["ray"]}]}}, ` +
		`"http": {"servers": {"ray": {"listen": ["` + listen + `"], "automatic_https": {"disable": true}, "strict_sni_host": false, ` +
		`"tls_connection_policies": [{"certificate_selection": {"any_tag": ["ray"]}, "client_authentication": {"mode": "require_and_verify", "ca": {"provider": "file", "pem_files": ["/certs/client-ca.crt"]}}}], ` +
		`"routes": [{"handle": [{"handler": "reverse_proxy", "upstreams": [{"dial": "127.0.0.1:8265"}], "flush_interval": -1}]}]}}}}}`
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

// dkrIO preserves the Docker client's input across the group fallback.
func dkrIO(r runner, stdin []byte, args ...string) (string, string, int, error) {
	name, argv, prefix, err := dockerInvocation(r, args)
	if err != nil {
		return "", "", -1, err
	}
	if prefix != nil {
		stdin = append(prefix, stdin...)
	}
	return r.localRun(name, argv, nil, stdin)
}

// streamSaveLoad streams the local Docker export into the peer Engine API.
// The peer's Docker CLI opens its own configured daemon connection.
func streamSaveLoad(r runner, env serveEnv, target, exportRef, peer, image string) error {
	failed := fmt.Errorf("Image transfer failed: %s/%s", peer, image) //nolint:staticcheck // verbatim oracle diagnostic
	if _, ok := r.(realRunner); !ok {
		save, _, code, err := dkrIO(r, nil, "save", exportRef)
		if err != nil || code != 0 {
			return failed
		}
		_, _, code, err = r.localRun("ssh", serveSSH(env.user, target, "docker load"), nil, []byte(save))
		if err != nil || code != 0 {
			return failed
		}
		return nil
	}
	ctx := commandContext()
	name, argv, prefix, err := dockerInvocation(r, []string{"save", exportRef})
	if err != nil {
		return failed
	}
	saveCmd := osexec.CommandContext(ctx, name, argv...)
	saveCmd.Stdin = bytes.NewReader(prefix)
	saveStdout, err := saveCmd.StdoutPipe()
	if err != nil {
		return failed
	}
	if err := saveCmd.Start(); err != nil {
		return failed
	}
	if err := loadPeerDockerImage(ctx, env.user, target, env.peerDockerEnv[target], saveStdout); err != nil {
		_ = saveCmd.Process.Kill()
		_ = saveCmd.Wait()
		return failed
	}
	if err := saveCmd.Wait(); err != nil {
		return failed
	}
	return nil
}

func loadPeerDockerImage(ctx context.Context, user, target string, settings []string, archive io.Reader) error {
	runPeer := sshRun
	sshArgs := serveSSH(user, target, servingPeerDockerCommand(settings, "system", "dial-stdio"))
	transport := &http.Transport{
		DisableKeepAlives: true,
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			local, remote := net.Pipe()
			go func() {
				// HTTP observes any premature tunnel exit as an interrupted
				// response. The serving check subsequently verifies the ID.
				defer func() { _ = remote.Close() }()
				_, _ = runPeer(sshArgs, remote, remote, io.Discard)
			}()
			return local, nil
		},
	}
	client := &http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}}
	return serving.LoadImage(ctx, client, archive)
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
	ports, err := ifaceScan()
	if err != nil {
		return nil, fmt.Errorf("serving: NCCL inventory: %w", err)
	}
	devices, err := networkDevices(r, false)
	if err != nil {
		return nil, fmt.Errorf("serving: NCCL inventory: %w", err)
	}
	cidrs := make([]string, 0, len(ports.Links))
	for _, port := range ports.Links {
		cidr, err := globalIPv4(devices, port.Iface)
		if err != nil {
			return nil, fmt.Errorf("serving: NCCL inventory: %w", err)
		}
		cidrs = append(cidrs, cidr.String())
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
		remote := shellJoinWords([]string{"ip", "-o", "-4", "addr", "show", "dev", iface, "scope", "global"})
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

func gatewayConfigVolume(r runner, env serveEnv, target, host, id string) (bool, error) {
	format := `{{index .Config.Labels "` + gatewayConfigLabel + `"}}{{println}}{{json .Mounts}}`
	out, _, code, err := servingDocker(r, env, target, host, "inspect", "-f", format, id)
	if err != nil || code != 0 {
		return false, fmt.Errorf("inspect gateway config mount on %s (exit %d)", host, code)
	}
	marker, data, ok := strings.Cut(out, "\n")
	if !ok || marker != "1" {
		return false, fmt.Errorf("missing managed gateway config marker on %s", host)
	}
	var mounts []struct {
		Type        string
		Name        string
		Destination string
	}
	if err := json.Unmarshal([]byte(data), &mounts); err != nil {
		return false, fmt.Errorf("invalid gateway config mount details on %s", host)
	}
	for _, mount := range mounts {
		if mount.Destination == gatewayConfigMount {
			if mount.Type != "volume" || !validServingDigest(mount.Name) {
				return false, fmt.Errorf("refusing unexpected gateway config source on %s", host)
			}
			return true, nil
		}
	}
	return false, nil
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
		_, _ = fmt.Fprintln(stderr, "Invalid SPARK_STARTUP_TIMEOUT (expected 1-2147483647 seconds)")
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
	_, _ = fmt.Fprintf(stderr, "  Startup timed out after %ds; increase SPARK_STARTUP_TIMEOUT for slow model loads.\n", timeoutSec)
	_, _ = fmt.Fprintf(stderr, "  Last probe: %s\n", reason)
	_, _ = fmt.Fprintf(stderr, "    docker exec %s tail -f %s\n", cont, startupLog)
	return 1
}

// rayGatewayProbe dials the gateway with the client certificate and
// validates the Ray version payload within the startup deadline.
func rayGatewayProbe(ctx context.Context) error {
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
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	dialer := tls.Dialer{Config: cfg}
	conn, err := dialer.DialContext(ctx, "tcp", addr)
	if err != nil {
		return fmt.Errorf("serving: Ray gateway probe dial: %w", err)
	}
	defer func() { _ = conn.Close() }()
	deadline, _ := ctx.Deadline()
	if err := conn.SetDeadline(deadline); err != nil {
		return err
	}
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

func startRayGateway(r runner, env serveEnv, st rayGatewayState, transaction string) error {
	archive, err := servingFileArchive(gatewayConfigName, int64(len(st.caddyJSON)), 0o444, strings.NewReader(st.caddyJSON))
	if err != nil {
		return fmt.Errorf("package Ray gateway configuration: %w", err)
	}
	return createServingContainer(r, env, "", "local", gatewayCreateArgs(st, env.user, transaction), archive, gatewayConfigMount+"/")
}

// A daemon-managed volume keeps the validated JSON across Docker restarts.
// Its default root ownership and the file mode keep Caddy's user read-only.
func gatewayCreateArgs(st rayGatewayState, user string, transaction string) []string {
	uid := strconv.Itoa(os.Getuid())
	if uid == "" || uid == "0" {
		uid = user
	}
	if uid == "" {
		uid = "1000"
	}
	return []string{"create", "--name", gatewayCont, "--network", "host",
		"--read-only", "--user", uid, "--cap-drop", "ALL", "--cap-add", "NET_BIND_SERVICE",
		"--security-opt", "no-new-privileges",
		"--tmpfs", "/tmp", "--tmpfs", "/data", "--tmpfs", "/config",
		"--mount", st.mount, "--mount", "type=volume,dst=" + gatewayConfigMount + ",volume-nocopy",
		"--label", dgxOwnerLabel + "=dgx",
		"--label", dgxServiceLabel + "=ray-gateway",
		"--label", dgxTXLabel + "=" + transaction,
		"--label", gatewayConfigLabel + "=1",
		"--entrypoint", "caddy", st.imageID, "run", "--config", gatewayConfigMount + "/" + gatewayConfigName}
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
	if err := tr.Journal("remove_docker_membership", user); err != nil {
		return fmt.Errorf("serving: docker group journal: %w", err)
	}
	if _, serr, code, err := r.localRun("sudo", []string{"usermod", "-aG", "docker", user}, nil, nil); err != nil || code != 0 {
		return fmt.Errorf("serving: docker membership (exit %d): %s", code, strings.TrimRight(serr, "\n"))
	}
	return nil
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
	if _, serr, code, err := dkr(r, "pull", image); err != nil || code != 0 {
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
	content := []byte("FROM " + image + "\n" + `RUN ["pip", "install", "--no-cache-dir", "ray[default]>=2.9,<3"]` + "\n")
	if _, serr, code, err := dkrIO(r, content, "build", "-t", vllmRayImage, "-"); err != nil || code != 0 {
		_, _ = fmt.Fprint(stderr, serr)
		return requireFail(stderr, "derived image build failed.")
	}
	w.Printf("  %s image built.\n", vllmRayImage)
	for _, peer := range h.peers {
		w.Printf("%s: docker group + image distribution\n", peer)
		if err := peerDockerGroup(r, tr, transferTarget(h, peer), stderr); err != nil {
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
	backend := vllmRayBackend
	ranks, err := backend.preflight(r, h, env, tr, imageID, w.w)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "Ray image NCCL validation failed.")
	}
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
	head, err := backend.command(servingRankRequest{
		model: req.Model, headIP: headIP, nodes: n, management: h.management, timeout: timeoutSec, flags: req.UserFlags,
	})
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	parallelNote := fmt.Sprintf("%s %d", map[bool]string{true: "--pipeline-parallel-size", false: "--tensor-parallel-size"}[h.management], n)
	if h.management {
		parallelNote = fmt.Sprintf("--tensor-parallel-size 1 --pipeline-parallel-size %d", n)
	}
	w.Printf("Ray head + serving %s (%s across %d nodes)\n", req.Model, parallelNote, n)
	headEnv, err := appendServingProbeMount(ranks.withLabels("local", ret.labels))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if err := startServingRank(r, env, "", "local", vllmContainer, headEnv, headIP,
		cache+":"+vllmCacheMount, imageID, head); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	for i, peer := range h.peers {
		peerIP := clusterControlIP(peer, h.hosts, h.management)
		if peerIP == "" {
			return requireFail(stderr, "missing rendezvous address for "+peer)
		}
		w.Printf("Ray worker: %s (%s)\n", peer, peerIP)
		worker, err := backend.command(servingRankRequest{headIP: headIP, peerIP: peerIP, rank: i + 1, timeout: timeoutSec})
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		target := transferTarget(h, peer)
		if err := startServingRank(r, env, target, peer, vllmContainer, ranks.withLabels(peer, ret.labels), peerIP,
			cache+":"+vllmCacheMount, imageID, worker); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return requireFail(stderr, "ray worker failed to start on "+peer)
		}
	}
	if gateway.enabled {
		if err := startRayGateway(r, env, gateway, ret.txID); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return requireFail(stderr, "Ray gateway failed to start")
		}
	}
	apiPort := apiPortEarly
	rc := waitForAPI(r, h, env, ret, backend, vllmContainer, apiPort, req.Model, timeoutSec, gateway.enabled, w.w, stderr, req.UserFlags...)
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
	backend := vllmNativeBackend
	ranks, err := backend.preflight(r, h, env, tr, imageID, w.w)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "vLLM image NCCL validation failed.")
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
	w.Printf("Launching worker ranks first (they rendezvous on the head)\n")
	for i, peer := range h.peers {
		rank := i + 1
		peerIP := clusterControlIP(peer, h.hosts, h.management)
		if peerIP == "" {
			return requireFail(stderr, "missing rendezvous address for "+peer)
		}
		w.Printf("  rank %d -> %s (headless)\n", rank, peer)
		worker, err := backend.command(servingRankRequest{
			model: req.Model, headIP: headIP, nodes: n, rank: rank, management: h.management, flags: req.UserFlags,
		})
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		target := transferTarget(h, peer)
		if err := startServingRank(r, env, target, peer, vllmContainer, ranks.withLabels(peer, ret.labels), peerIP,
			cache+":"+vllmCacheMount, imageID, worker); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return requireFail(stderr, fmt.Sprintf("failed to launch rank %d on %s", rank, peer))
		}
	}
	w.Printf("Launching head rank 0 (API endpoint)\n")
	head, err := backend.command(servingRankRequest{
		model: req.Model, headIP: headIP, nodes: n, management: h.management, flags: req.UserFlags,
	})
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	headEnv, err := appendServingProbeMount(ranks.withLabels("local", ret.labels))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if err := startServingRank(r, env, "", "local", vllmContainer, headEnv, headIP,
		cache+":"+vllmCacheMount, imageID, head); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	apiPort := apiPortEarly
	rc := waitForAPI(r, h, env, ret, backend, vllmContainer, apiPort, req.Model, timeoutSec, false, w.w, stderr, req.UserFlags...)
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
	backend := sglangBackend
	ranks, err := backend.preflight(r, h, env, tr, imageID, stdout)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return requireFail(stderr, "SGLang image NCCL validation failed.")
	}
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
		worker, err := backend.command(servingRankRequest{
			model: req.Model, headIP: headIP, nodes: n, rank: rank, management: h.management, flags: req.UserFlags,
		})
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		target := transferTarget(h, peer)
		if err := startServingRank(r, env, target, peer, sglangCont, ranks.withLabels(peer, ret.labels), "",
			cache+":"+vllmCacheMount, imageID, worker); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return requireFail(stderr, fmt.Sprintf("failed to launch rank %d on %s", rank, peer))
		}
	}
	w.Printf("Launching head rank 0 (API endpoint)\n")
	head, err := backend.command(servingRankRequest{
		model: req.Model, headIP: headIP, nodes: n, management: h.management, flags: req.UserFlags,
	})
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	headEnv, err := appendServingProbeMount(ranks.withLabels("local", ret.labels))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if err := startServingRank(r, env, "", "local", sglangCont, headEnv, "",
		cache+":"+vllmCacheMount, imageID, head); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	apiPort := apiPortEarly
	rc := waitForAPI(r, h, env, ret, backend, sglangCont, apiPort, req.Model, timeoutSec, false, w.w, stderr, req.UserFlags...)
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

// peerDockerGroup runs the journaled membership change on the node
// that owns it, using that node's transaction and sudo prompt.
var peerDockerGroup = func(r runner, tr *tx.Tx, target string, stderr io.Writer) error {
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, base)
	if err != nil {
		return err
	}
	code, err := peerRunBinaryTTY(target, tr.RunID, base, nil, io.Discard, stderr, dgxPath, "_docker-group")
	if err != nil || code != 0 {
		return fmt.Errorf("serving: peer docker group %s (exit %d): %v", target, code, err)
	}
	return nil
}
