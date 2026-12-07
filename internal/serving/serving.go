// Package serving implements the pure payload logic for model serving
// and the Mac client argument surface: port extraction, server-flag
// construction, default resolution, readiness predicates and argument
// parsing. Every function here is a pure function of its arguments (no
// docker, no ssh, no filesystem, no clock) so the exact bytes the
// command layer hands to the serving containers and to the Mac dialer
// can be tested.
//
// Execution and orchestration stay in the command layer and are
// deferred here: docker pulls and container lifecycle, Ray start and
// the Ray gateway with mTLS, retained-container bookkeeping and
// ownership checks, the startup deadline loop and probe sockets, the
// tunnel forwarding daemon, the client-serve transaction dance
// (readiness and restore handshake), endpoint HTTP verification and
// benchmarking, and workload/profile file I/O. This package only
// builds predicates, defaults and argv, never runs.
package serving

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// DefaultPort is the serving API port the launchers fall back to when
// no --port flag is present. It is the value callers log as the API
// address and the value the probe falls back to.
const DefaultPort = 8000

// DefaultVLLMImage is the vLLM container image used when the override
// env is unset.
const DefaultVLLMImage = "nvcr.io/nvidia/vllm:26.11-py3"

// DefaultSGLangImage is the SGLang container image used when the
// override env is unset.
const DefaultSGLangImage = "lmsysorg/sglang:v0.5.23-cu130"

// DefaultStartupTimeout is the serving startup deadline in seconds
// when the override env is unset.
const DefaultStartupTimeout = 900

// VLLMMasterPort is the torch-distributed rendezvous port the no-Ray
// launchers pass for --master-port.
const VLLMMasterPort = 29501

// SGLangDistPort is the rendezvous port the SGLang launchers pass in
// --dist-init-addr.
const SGLangDistPort = 5000

var (
	portFlagPattern = regexp.MustCompile(`^[0-9]+$`)
	timeoutPattern  = regexp.MustCompile(`^[1-9][0-9]*$`)
	headPattern     = regexp.MustCompile(`^(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9_][A-Za-z0-9_.-]*$`)
	rootPattern     = regexp.MustCompile(`^(/[A-Za-z0-9._~-]+)+$`)
	tokenPattern    = regexp.MustCompile(`^[a-f0-9]{32}$`)
	labelPattern    = regexp.MustCompile(`^[A-Za-z0-9_.-]+$`)
)

// ValidatePort reports whether port is a routable TCP port. It exists
// so the extraction and argument paths share one range rule instead
// of each re-deciding the valid window.
//
// Args: port is the candidate port.
//
// Returns: nil when the port is in 1..65535, else an error.
func ValidatePort(port int) error {
	if port < 1 || port > 65535 {
		return fmt.Errorf("serving: port %d is out of range (want 1..65535)", port)
	}
	return nil
}

// ValidateLocalPort reports whether port is a valid Mac local port.
// Zero is allowed there because it means the dialer picks a free
// loopback port.
//
// Args: port is the candidate port.
//
// Returns: nil when the port is in 0..65535, else an error.
func ValidateLocalPort(port int) error {
	if port < 0 || port > 65535 {
		return fmt.Errorf("serving: local port %d is out of range (want 0..65535)", port)
	}
	return nil
}

// ExtractPort scans serving flags for the API port, mirroring the
// original shell tool's extract_port: the last --port wins and the
// default is 8000. Both "--port VALUE" and "--port=VALUE" are
// recognized; a trailing --port without a value fails closed instead
// of being ignored, so a typo cannot silently keep the default.
//
// Args: args are the serving flags after the model.
//
// Returns: the port, or an error when the value is missing, non-numeric
// or out of range.
func ExtractPort(args []string) (int, error) {
	port := DefaultPort
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--port" {
			if i+1 >= len(args) {
				return 0, fmt.Errorf("serving: extract port: missing value for --port")
			}
			p, err := parsePortValue(args[i+1])
			if err != nil {
				return 0, fmt.Errorf("serving: extract port: %w", err)
			}
			port = p
			i++
		} else if strings.HasPrefix(a, "--port=") {
			v := strings.TrimPrefix(a, "--port=")
			if v == "" {
				return 0, fmt.Errorf("serving: extract port: missing value for --port")
			}
			p, err := parsePortValue(v)
			if err != nil {
				return 0, fmt.Errorf("serving: extract port: %w", err)
			}
			port = p
		}
	}
	return port, nil
}

// VLLMImage resolves the vLLM container image from the DGX_VLLM_IMAGE
// override, defaulting to the bundled image. An explicit override wins so
// a digest pin reaches docker verbatim.
//
// Args: override is the DGX_VLLM_IMAGE value (empty means unset).
//
// Returns: the image reference, or an error when the value carries a
// byte that cannot be passed to exec.
func VLLMImage(override string) (string, error) {
	if override == "" {
		return DefaultVLLMImage, nil
	}
	if strings.ContainsAny(override, "\x00\n") {
		return "", fmt.Errorf("serving: vLLM image contains a forbidden byte")
	}
	return override, nil
}

// SGLangImage resolves the SGLang container image from the
// DGX_SGLANG_IMAGE override, defaulting to the bundled image. An
// explicit override wins so a digest pin reaches docker verbatim.
//
// Args: override is the DGX_SGLANG_IMAGE value (empty means unset).
//
// Returns: the image reference, or an error when the value carries a
// byte that cannot be passed to exec.
func SGLangImage(override string) (string, error) {
	if override == "" {
		return DefaultSGLangImage, nil
	}
	if strings.ContainsAny(override, "\x00\n") {
		return "", fmt.Errorf("serving: SGLang image contains a forbidden byte")
	}
	return override, nil
}

// VLLMCacheDir resolves the shared model cache directory from the
// DGX_VLLM_MODELS override, defaulting to the user's huggingface
// cache. The shared mount must exist on every node, so a missing home
// fails closed instead of producing a root-relative path.
//
// Args: override is the DGX_VLLM_MODELS value; home is the user home.
//
// Returns: the cache directory, or an error when neither is set.
func VLLMCacheDir(override, home string) (string, error) {
	if override != "" {
		if strings.ContainsAny(override, "\x00\n") {
			return "", fmt.Errorf("serving: models cache contains a forbidden byte")
		}
		return override, nil
	}
	if home == "" {
		return "", fmt.Errorf("serving: models cache: home is empty and DGX_VLLM_MODELS is unset")
	}
	if strings.ContainsAny(home, "\x00\n") {
		return "", fmt.Errorf("serving: models cache: home contains a forbidden byte")
	}
	return filepath.Join(home, ".cache", "huggingface"), nil
}

// SplitExtraEnv splits an extra-env override into docker -e fragments.
// The original shell tool splits on space/tab/newline word boundaries,
// which is exactly Go's whitespace split, so "-e KEY=VAL" fragments
// arrive as separate argv entries.
//
// Args: s is the DGX_VLLM_EXTRA_ENV or DGX_SGLANG_EXTRA_ENV value.
//
// Returns: the argv fragments (empty when s is blank).
func SplitExtraEnv(s string) []string {
	return strings.Fields(s)
}

// VLLMUpRequest is the parsed form of a vllm-up invocation: the model
// plus the backend selector and the remaining serving flags. The
// selector is consumed here so the serve-arg builders never see it.
type VLLMUpRequest struct {
	Model      string
	NoRay      bool
	Standalone bool
	UserFlags  []string
}

// SGLangUpRequest carries the model, standalone selector, and engine flags.
type SGLangUpRequest struct {
	Model      string
	Standalone bool
	UserFlags  []string
}

func parsePortValue(s string) (int, error) {
	if s == "" {
		return 0, fmt.Errorf("port value is empty")
	}
	if strings.ContainsRune(s, '\x00') {
		return 0, fmt.Errorf("port value contains a forbidden byte")
	}
	if !portFlagPattern.MatchString(s) {
		return 0, fmt.Errorf("invalid port %q (want 1..65535)", s)
	}
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0, fmt.Errorf("invalid port %q (want 1..65535)", s)
	}
	if err := ValidatePort(n); err != nil {
		return 0, err
	}
	return n, nil
}

// ParseVLLMUpArgs splits a vllm-up invocation into model, backend
// selector and user flags. The first argument is always the model,
// even when it spells a selector, so a missing model errors the same
// way; among the remaining flags the last --no-ray/--ray wins and
// --standalone selects local serving and rejects explicit Ray selection.
//
// Args: args are the arguments after vllm-up, starting with the model.
//
// Returns: the request, or an error when the model is missing or any
// value carries a byte exec cannot carry.
func ParseVLLMUpArgs(args []string) (VLLMUpRequest, error) {
	if len(args) == 0 || args[0] == "" {
		return VLLMUpRequest{}, fmt.Errorf("serving: vllm up: model is required")
	}
	if strings.ContainsRune(args[0], '\x00') {
		return VLLMUpRequest{}, fmt.Errorf("serving: vllm up: model contains a forbidden byte")
	}
	req := VLLMUpRequest{Model: args[0]}
	ray := false
	for _, a := range args[1:] {
		switch a {
		case "--no-ray":
			req.NoRay = true
			ray = false
		case "--ray":
			req.NoRay = false
			ray = true
		case "--standalone":
			req.Standalone = true
		default:
			if strings.ContainsRune(a, '\x00') {
				return VLLMUpRequest{}, fmt.Errorf("serving: vllm up: flag %q contains a forbidden byte", a)
			}
			req.UserFlags = append(req.UserFlags, a)
		}
	}
	if req.Standalone && ray {
		return VLLMUpRequest{}, fmt.Errorf("serving: --standalone cannot be combined with --ray")
	}
	return req, nil
}

// ParseSGLangUpArgs splits an invocation into its model, standalone
// selector, and engine flags.
//
// Args: args are the arguments after sglang-up, starting with the model.
//
// Returns: the request, or an error when the model is missing or any
// value carries a byte exec cannot carry.
func ParseSGLangUpArgs(args []string) (SGLangUpRequest, error) {
	if len(args) == 0 || args[0] == "" {
		return SGLangUpRequest{}, fmt.Errorf("serving: sglang up: model is required")
	}
	if strings.ContainsRune(args[0], '\x00') {
		return SGLangUpRequest{}, fmt.Errorf("serving: sglang up: model contains a forbidden byte")
	}
	req := SGLangUpRequest{Model: args[0]}
	for _, a := range args[1:] {
		if a == "--standalone" {
			req.Standalone = true
			continue
		}
		if strings.ContainsRune(a, '\x00') {
			return SGLangUpRequest{}, fmt.Errorf("serving: sglang up: flag %q contains a forbidden byte", a)
		}
		req.UserFlags = append(req.UserFlags, a)
	}
	return req, nil
}

// ParallelFlags builds the tensor/pipeline split for a cluster of
// count nodes. Managed fabrics pin tensor-wide parallelism to one and
// spread the pipeline over every node; other layouts spread tensor
// parallelism over every node. The split must match on every rank or
// the rendezvous deadlocks, so the caller derives count from the same
// roster on every launch.
//
// Args: count is the node count; tpFlag and ppFlag are the engine's
// flag names (for example --tensor-parallel-size and
// --pipeline-parallel-size); management reports a managed fabric.
//
// Returns: the flag/value pairs, or an error when count or a needed
// flag is missing.
func ParallelFlags(count int, tpFlag, ppFlag string, management bool) ([]string, error) {
	if count < 1 {
		return nil, fmt.Errorf("serving: parallel flags: node count %d is out of range (want at least 1)", count)
	}
	if tpFlag == "" {
		return nil, fmt.Errorf("serving: parallel flags: tensor flag is empty")
	}
	if strings.ContainsRune(tpFlag, '\x00') {
		return nil, fmt.Errorf("serving: parallel flags: tensor flag contains a forbidden byte")
	}
	if management {
		if ppFlag == "" {
			return nil, fmt.Errorf("serving: parallel flags: pipeline flag is empty")
		}
		if strings.ContainsRune(ppFlag, '\x00') {
			return nil, fmt.Errorf("serving: parallel flags: pipeline flag contains a forbidden byte")
		}
		return []string{tpFlag, "1", ppFlag, strconv.Itoa(count)}, nil
	}
	return []string{tpFlag, strconv.Itoa(count)}, nil
}

// VLLMRayServeArgs builds the vllm serve argv for a Ray-coordinated
// launch. In Ray mode a single head container runs the server and the
// workers join the Ray cluster out of band, so no per-rank rendezvous
// flags appear here. User flags append last so they override the
// defaults.
//
// Args: model is the model id or path; nodeCount is the cluster size;
// management reports a managed fabric; userFlags are the parsed vllm-up
// flags after selector stripping.
//
// Returns: the argv starting with vllm, or an error when inputs are
// invalid.
func VLLMRayServeArgs(model string, nodeCount int, management bool, userFlags []string) ([]string, error) {
	if model == "" {
		return nil, fmt.Errorf("serving: vLLM serve: model is empty")
	}
	if strings.ContainsRune(model, '\x00') {
		return nil, fmt.Errorf("serving: vLLM serve: model contains a forbidden byte")
	}
	if err := checkUserFlags("vLLM serve", userFlags); err != nil {
		return nil, err
	}
	parallel, err := ParallelFlags(nodeCount, "--tensor-parallel-size", "--pipeline-parallel-size", management)
	if err != nil {
		return nil, err
	}
	args := []string{"vllm", "serve", model}
	args = append(args, parallel...)
	args = append(args, "--distributed-executor-backend", "ray",
		"--gpu-memory-utilization", "0.7", "--enable-prefix-caching",
		"--host", "0.0.0.0", "--port", "8000")
	args = append(args, userFlags...)
	return args, nil
}

// VLLMNoRayServeArgs builds the vllm serve argv for one native
// torch-distributed rank. The head rank binds the API; workers pass
// --headless and rendezvous on the head address. User flags append
// last on every rank so they override the defaults.
//
// Args: model is the model id or path; nodeCount is the cluster size;
// management reports a managed fabric; headIP is the node-1 rendezvous
// address (empty for one local rank); rank is zero-based; userFlags are
// the parsed vllm-up flags after selector stripping.
//
// Returns: the argv starting with vllm, or an error when inputs are
// invalid.
func VLLMNoRayServeArgs(model string, nodeCount int, management bool, headIP string, rank int, userFlags []string) ([]string, error) {
	if model == "" {
		return nil, fmt.Errorf("serving: vLLM serve: model is empty")
	}
	if strings.ContainsRune(model, '\x00') {
		return nil, fmt.Errorf("serving: vLLM serve: model contains a forbidden byte")
	}
	if headIP == "" && nodeCount != 1 {
		return nil, fmt.Errorf("serving: vLLM serve: head address is empty")
	}
	if strings.ContainsRune(headIP, '\x00') {
		return nil, fmt.Errorf("serving: vLLM serve: head address contains a forbidden byte")
	}
	if rank < 0 || rank >= nodeCount {
		return nil, fmt.Errorf("serving: vLLM serve: rank %d is out of range for %d nodes", rank, nodeCount)
	}
	if err := checkUserFlags("vLLM serve", userFlags); err != nil {
		return nil, err
	}
	parallel, err := ParallelFlags(nodeCount, "--tensor-parallel-size", "--pipeline-parallel-size", management)
	if err != nil {
		return nil, err
	}
	args := []string{"vllm", "serve", model}
	args = append(args, parallel...)
	if headIP != "" {
		args = append(args, "--distributed-executor-backend", "mp",
			"--nnodes", strconv.Itoa(nodeCount),
			"--node-rank", strconv.Itoa(rank),
			"--master-addr", headIP,
			"--master-port", strconv.Itoa(VLLMMasterPort))
	}
	if rank != 0 {
		args = append(args, "--headless")
	}
	args = append(args, "--gpu-memory-utilization", "0.7", "--enable-prefix-caching")
	if rank == 0 {
		args = append(args, "--host", nativeServingHost(headIP), "--port", "8000")
	}
	args = append(args, userFlags...)
	return args, nil
}

// SGLangServeArgs builds the SGLang launch argv for one native
// distributed rank. The head rank binds the API; workers only join the
// rendezvous. User flags append last on every rank so they override
// the defaults.
//
// Args: model is the model id or path; nodeCount is the cluster size;
// management reports a managed fabric; headIP is the node-1 rendezvous
// address (empty for one local rank); rank is zero-based; userFlags are
// the parsed sglang-up flags.
//
// Returns: the argv starting with python3, or an error when inputs
// are invalid.
func SGLangServeArgs(model string, nodeCount int, management bool, headIP string, rank int, userFlags []string) ([]string, error) {
	if model == "" {
		return nil, fmt.Errorf("serving: SGLang serve: model is empty")
	}
	if strings.ContainsRune(model, '\x00') {
		return nil, fmt.Errorf("serving: SGLang serve: model contains a forbidden byte")
	}
	if headIP == "" && nodeCount != 1 {
		return nil, fmt.Errorf("serving: SGLang serve: head address is empty")
	}
	if strings.ContainsRune(headIP, '\x00') {
		return nil, fmt.Errorf("serving: SGLang serve: head address contains a forbidden byte")
	}
	if strings.ContainsRune(headIP, '\n') {
		return nil, fmt.Errorf("serving: SGLang serve: head address contains a forbidden byte")
	}
	if rank < 0 || rank >= nodeCount {
		return nil, fmt.Errorf("serving: SGLang serve: rank %d is out of range for %d nodes", rank, nodeCount)
	}
	if err := checkUserFlags("SGLang serve", userFlags); err != nil {
		return nil, err
	}
	parallel, err := ParallelFlags(nodeCount, "--tp-size", "--pp-size", management)
	if err != nil {
		return nil, err
	}
	args := []string{"python3", "-m", "sglang.launch_server", "--model-path", model}
	if headIP != "" {
		args = append(args, "--nnodes", strconv.Itoa(nodeCount),
			"--node-rank", strconv.Itoa(rank),
			"--dist-init-addr", headIP+":"+strconv.Itoa(SGLangDistPort))
	}
	args = append(args, parallel...)
	args = append(args, "--attention-backend", "triton",
		"--mem-fraction-static", "0.7", "--trust-remote-code")
	if rank == 0 {
		args = append(args, "--host", nativeServingHost(headIP), "--port", "8000")
	}
	args = append(args, userFlags...)
	return args, nil
}

func nativeServingHost(headIP string) string {
	if headIP == "" {
		return "127.0.0.1"
	}
	return "0.0.0.0"
}

func checkUserFlags(where string, flags []string) error {
	for _, f := range flags {
		if strings.ContainsRune(f, '\x00') {
			return fmt.Errorf("serving: %s: flag %q contains a forbidden byte", strings.ToLower(where), f)
		}
	}
	return nil
}

// ParseStartupTimeout validates a DGX_STARTUP_TIMEOUT value.
// Leading zeros, zero and overflow are rejected so a malformed
// deadline cannot silently become a different wait.
//
// Args: s is the raw override value.
//
// Returns: the deadline in seconds, or an error when the value is not
// a decimal in 1..2147483647.
func ParseStartupTimeout(s string) (int, error) {
	if s == "" {
		return 0, fmt.Errorf("serving: startup timeout is empty")
	}
	if !timeoutPattern.MatchString(s) || len(s) > 10 {
		return 0, fmt.Errorf("serving: startup timeout %q is invalid (want 1..2147483647 seconds)", s)
	}
	n, err := strconv.Atoi(s)
	if err != nil || n > 2147483647 {
		return 0, fmt.Errorf("serving: startup timeout %q is invalid (want 1..2147483647 seconds)", s)
	}
	return n, nil
}

// StartupTimeout resolves the serving startup deadline from the
// DGX_STARTUP_TIMEOUT override, defaulting to 900 seconds. An unset
// override means the generous default; a set override must validate
// or the launch fails before docker starts.
//
// Args: env is the DGX_STARTUP_TIMEOUT value (empty means unset).
//
// Returns: the deadline in seconds, or an error when set but invalid.
func StartupTimeout(env string) (int, error) {
	if env == "" {
		return DefaultStartupTimeout, nil
	}
	return ParseStartupTimeout(env)
}

// ValidateModelsResponse checks a /v1/models payload for the expected
// model id. The probe treats a missing or malformed list as
// not-ready because a half-loaded server can answer with an empty
// list; the caller decides the retry, this predicate only reports
// whether the payload proves readiness.
//
// Args: payload is the raw JSON body; model is the served id.
//
// Returns: nil when the payload lists model, else an error describing
// why the payload does not prove readiness.
func ValidateModelsResponse(payload []byte, model string) error {
	if model == "" {
		return fmt.Errorf("serving: models response: model is empty")
	}
	var top map[string]any
	if err := json.Unmarshal(payload, &top); err != nil {
		return fmt.Errorf("serving: models response: invalid JSON: %w", err)
	}
	raw, ok := top["data"]
	if !ok {
		return fmt.Errorf("serving: models response: missing data array")
	}
	data, ok := raw.([]any)
	if !ok {
		return fmt.Errorf("serving: models response: data is not a list")
	}
	for _, item := range data {
		row, ok := item.(map[string]any)
		if !ok {
			return fmt.Errorf("serving: models response: data contains a non-object entry")
		}
		if id, _ := row["id"].(string); id == model {
			return nil
		}
	}
	return fmt.Errorf("serving: models response: model %q not served", model)
}

// ValidateRayVersion checks a Ray /api/version payload for the fields
// the gateway probe requires. A version without a commit cannot be
// pinned to a build, so a partial payload is reported as not-ready
// rather than accepted.
//
// Args: payload is the raw JSON body.
//
// Returns: nil when ray_version is a non-empty string and ray_commit
// is present, else an error.
func ValidateRayVersion(payload []byte) error {
	var m map[string]any
	if err := json.Unmarshal(payload, &m); err != nil {
		return fmt.Errorf("serving: Ray version: invalid JSON: %w", err)
	}
	v, _ := m["ray_version"].(string)
	if v == "" {
		return fmt.Errorf("serving: Ray version: missing ray_version")
	}
	if _, ok := m["ray_commit"]; !ok {
		return fmt.Errorf("serving: Ray version: missing ray_commit")
	}
	return nil
}

// ContainerRunning reports whether a container-inspect State.Running
// value means the serving container is up. Health treats anything
// other than true as down, so this predicate is intentionally narrow.
//
// Args: status is the inspect output field.
//
// Returns: true only for the exact string true.
func ContainerRunning(status string) bool {
	return status == "true"
}

// ValidateHead reports whether a Mac-client host names a trusted SSH
// alias or user@host. The same rule guards every Mac subcommand, so
// it lives once instead of being repeated per command.
//
// Args: head is the host argument.
//
// Returns: nil when the host matches the alias shape, else an error.
func ValidateHead(head string) error {
	if head == "" {
		return fmt.Errorf("serving: mac head: host is empty")
	}
	if strings.ContainsAny(head, "\x00\n") {
		return fmt.Errorf("serving: mac head: host contains a forbidden byte")
	}
	if !headPattern.MatchString(head) {
		return fmt.Errorf("serving: mac head: invalid SSH host %q", head)
	}
	return nil
}

// ValidateEngine reports whether engine names a serving backend the
// Mac client and the client-serve path accept.
//
// Args: engine is the --engine value.
//
// Returns: nil for vllm and sglang, else an error.
func ValidateEngine(engine string) error {
	if engine == "vllm" || engine == "sglang" {
		return nil
	}
	return fmt.Errorf("serving: engine %q is invalid (want vllm or sglang)", engine)
}

// NormalizeAPIRoot strips trailing slashes from a Mac --api-root and
// validates the remainder. The effective prefix is what the dialer
// embeds in the endpoint URL, so the parser returns it instead of
// leaving the caller to re-derive it. SGLang rejects any prefix
// because it serves at /v1.
//
// Args: root is the raw --api-root value; engine is the serving
// engine.
//
// Returns: the effective prefix (empty when unset), or an error when
// the prefix shape is invalid or the engine forbids one.
func NormalizeAPIRoot(root, engine string) (string, error) {
	effective := strings.TrimRight(root, "/")
	if effective == "" {
		return "", nil
	}
	if !rootPattern.MatchString(effective) {
		return "", fmt.Errorf("serving: mac api root %q is invalid", root)
	}
	if engine == "sglang" {
		return "", fmt.Errorf("serving: mac api root: SGLang serves its model API at /v1")
	}
	return effective, nil
}

// ValidateClientToken reports whether token has the client-serve
// transaction shape. The token is the readiness handshake secret, so
// a malformed token must fail before any transaction is armed.
//
// Args: token is the first _client-serve argument.
//
// Returns: nil for 32 lowercase hex characters, else an error.
func ValidateClientToken(token string) error {
	if !tokenPattern.MatchString(token) {
		return fmt.Errorf("serving: client serve: invalid token (want 32 hex characters)")
	}
	return nil
}

// MacArgs is a parsed Mac client invocation. Fields that only apply
// to some commands stay zero for the others; the parser, not the
// caller, decides which are meaningful.
type MacArgs struct {
	Command      string
	Head         string
	RemotePort   int
	LocalPort    int
	HasLocalPort bool
	Engine       string
	Model        string
	ServerConfig string
	APIName      string
	APIRoot      string
	HTTPS        bool
	Settings     string
	Candidates   string
	Workload     string
	Repeats      int
	Concurrency  int
}

// ClientServeArgs is a parsed _client-serve invocation. The remaining
// serving flags ride along verbatim because the serve-arg builders
// append them last.
type ClientServeArgs struct {
	Token     string
	Engine    string
	Model     string
	UserFlags []string
}

// ParseClientServeArgs splits a _client-serve invocation into token,
// engine, model and user flags. The token and engine are validated
// here because a bad handshake must fail before the transaction is
// armed; the DGX_RUN_ID emptiness check is environment state and
// stays with the caller.
//
// Args: args are the arguments after _client-serve, starting with the
// token.
//
// Returns: the request, or an error when the shape is invalid.
func ParseClientServeArgs(args []string) (ClientServeArgs, error) {
	if len(args) < 3 {
		return ClientServeArgs{}, fmt.Errorf("serving: client serve: want token, engine and model")
	}
	if err := ValidateClientToken(args[0]); err != nil {
		return ClientServeArgs{}, err
	}
	if err := ValidateEngine(args[1]); err != nil {
		return ClientServeArgs{}, err
	}
	if args[2] == "" {
		return ClientServeArgs{}, fmt.Errorf("serving: client serve: model is required")
	}
	if strings.ContainsRune(args[2], '\x00') {
		return ClientServeArgs{}, fmt.Errorf("serving: client serve: model contains a forbidden byte")
	}
	req := ClientServeArgs{Token: args[0], Engine: args[1], Model: args[2]}
	for _, f := range args[3:] {
		if strings.ContainsRune(f, '\x00') {
			return ClientServeArgs{}, fmt.Errorf("serving: client serve: flag %q contains a forbidden byte", f)
		}
		req.UserFlags = append(req.UserFlags, f)
	}
	return req, nil
}

// ParseMacArgs parses a Mac client invocation, mirroring the companion
// program's table: tunnel and close take the remote port positionally
// while stop, launch and tune take it as --remote-port; launch and
// tune additionally take a model. Flags may appear before or after
// the positionals, in either --flag value or --flag=value form, with
// the last occurrence winning. The effective --api-root is stored
// stripped of trailing slashes.
//
// Args: argv is the argument vector after the program name, starting
// with the subcommand.
//
// Returns: the parsed arguments, or an error naming the first invalid
// command, flag, port or host.
func ParseMacArgs(argv []string) (MacArgs, error) {
	if len(argv) == 0 {
		return MacArgs{}, fmt.Errorf("serving: mac: missing command")
	}
	cmd := argv[0]
	switch cmd {
	case "tunnel", "close", "stop", "launch", "tune":
	default:
		return MacArgs{}, fmt.Errorf("serving: mac: unknown command %q", cmd)
	}
	out := MacArgs{Command: cmd}
	if cmd == "stop" || cmd == "launch" || cmd == "tune" {
		out.Engine = "vllm"
		out.RemotePort = DefaultPort
	}
	if cmd == "tune" {
		out.Repeats = 3
		out.Concurrency = 1
	}
	var positionals []string
	rest := argv[1:]
	for i := 0; i < len(rest); i++ {
		a := rest[i]
		if a == "--" {
			positionals = append(positionals, rest[i+1:]...)
			break
		}
		if !strings.HasPrefix(a, "--") {
			if strings.ContainsRune(a, '\x00') {
				return MacArgs{}, fmt.Errorf("serving: mac: argument %q contains a forbidden byte", a)
			}
			positionals = append(positionals, a)
			continue
		}
		name, value, hasValue := splitMacFlag(a)
		if err := checkMacFlag(cmd, name); err != nil {
			return MacArgs{}, err
		}
		if name == "--https" {
			if hasValue {
				return MacArgs{}, fmt.Errorf("serving: mac: --https takes no value")
			}
			out.HTTPS = true
			continue
		}
		if !hasValue {
			if i+1 >= len(rest) {
				return MacArgs{}, fmt.Errorf("serving: mac: missing value for %s", name)
			}
			value = rest[i+1]
			i++
		}
		if strings.ContainsRune(value, '\x00') {
			return MacArgs{}, fmt.Errorf("serving: mac: value for %s contains a forbidden byte", name)
		}
		if err := assignMacFlag(&out, name, value); err != nil {
			return MacArgs{}, err
		}
	}
	if err := assignMacPositionals(&out, positionals); err != nil {
		return MacArgs{}, err
	}
	return out, nil
}

func splitMacFlag(a string) (name, value string, hasValue bool) {
	if eq := strings.Index(a, "="); eq >= 0 {
		return a[:eq], a[eq+1:], true
	}
	return a, "", false
}

func checkMacFlag(cmd, name string) error {
	switch name {
	case "--engine", "--remote-port":
		if cmd == "tunnel" || cmd == "close" {
			return fmt.Errorf("serving: mac: %s does not take %s", cmd, name)
		}
	case "--local-port", "--server-config", "--api-name", "--api-root", "--https", "--settings", "--candidates", "--workload", "--repeats", "--concurrency":
	default:
		return fmt.Errorf("serving: mac: unknown flag %s for %s", name, cmd)
	}
	switch cmd {
	case "tunnel":
		if name != "--local-port" {
			return fmt.Errorf("serving: mac: unknown flag %s for %s", name, cmd)
		}
	case "close":
		return fmt.Errorf("serving: mac: unknown flag %s for %s", name, cmd)
	case "stop":
		if name != "--engine" && name != "--remote-port" {
			return fmt.Errorf("serving: mac: unknown flag %s for %s", name, cmd)
		}
	case "launch":
		if name == "--candidates" || name == "--workload" || name == "--repeats" || name == "--concurrency" {
			return fmt.Errorf("serving: mac: unknown flag %s for %s", name, cmd)
		}
	case "tune":
		if name == "--settings" {
			return fmt.Errorf("serving: mac: unknown flag %s for %s", name, cmd)
		}
	}
	return nil
}

func assignMacFlag(out *MacArgs, name, value string) error {
	switch name {
	case "--engine":
		if err := ValidateEngine(value); err != nil {
			return err
		}
		out.Engine = value
	case "--remote-port":
		n, err := parseMacPort(value, "--remote-port", 1, 65535)
		if err != nil {
			return err
		}
		out.RemotePort = n
	case "--local-port":
		n, err := parseMacPort(value, "--local-port", 0, 65535)
		if err != nil {
			return err
		}
		out.LocalPort = n
		out.HasLocalPort = true
	case "--server-config":
		out.ServerConfig = value
	case "--api-name":
		out.APIName = value
	case "--api-root":
		out.APIRoot = value
	case "--settings":
		out.Settings = value
	case "--candidates":
		out.Candidates = value
	case "--workload":
		out.Workload = value
	case "--repeats":
		n, err := parseMacPort(value, "--repeats", 1, 1000000)
		if err != nil {
			return err
		}
		out.Repeats = n
	case "--concurrency":
		n, err := parseMacPort(value, "--concurrency", 1, 65535)
		if err != nil {
			return err
		}
		out.Concurrency = n
	}
	return nil
}

func parseMacPort(s, flag string, low, high int) (int, error) {
	if s == "" {
		return 0, fmt.Errorf("serving: mac: %s is empty (expected %d through %d)", flag, low, high)
	}
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0, fmt.Errorf("serving: mac: %s %q is invalid (expected %d through %d)", flag, s, low, high)
	}
	if n < low || n > high {
		return 0, fmt.Errorf("serving: mac: %s %d is invalid (expected %d through %d)", flag, n, low, high)
	}
	return n, nil
}

func assignMacPositionals(out *MacArgs, positionals []string) error {
	switch out.Command {
	case "tunnel", "close":
		if len(positionals) != 2 {
			return fmt.Errorf("serving: mac: %s wants head and remote port", out.Command)
		}
		if err := ValidateHead(positionals[0]); err != nil {
			return err
		}
		n, err := parseMacPort(positionals[1], "remote port", 1, 65535)
		if err != nil {
			return err
		}
		out.Head = positionals[0]
		out.RemotePort = n
		// Normalize the api root only where it exists; other commands
		// carry no root and report no error.
		return nil
	case "stop":
		if len(positionals) != 1 {
			return fmt.Errorf("serving: mac: stop wants a head")
		}
		if err := ValidateHead(positionals[0]); err != nil {
			return err
		}
		out.Head = positionals[0]
		effective, err := NormalizeAPIRoot(out.APIRoot, out.Engine)
		if err != nil {
			return err
		}
		out.APIRoot = effective
		return nil
	case "launch", "tune":
		if len(positionals) != 2 {
			return fmt.Errorf("serving: mac: %s wants head and model", out.Command)
		}
		if err := ValidateHead(positionals[0]); err != nil {
			return err
		}
		if positionals[1] == "" {
			return fmt.Errorf("serving: mac: model is required")
		}
		if strings.ContainsRune(positionals[1], '\x00') {
			return fmt.Errorf("serving: mac: model contains a forbidden byte")
		}
		out.Head = positionals[0]
		out.Model = positionals[1]
		effective, err := NormalizeAPIRoot(out.APIRoot, out.Engine)
		if err != nil {
			return err
		}
		out.APIRoot = effective
		if out.Command == "tune" {
			if out.Candidates == "" {
				return fmt.Errorf("serving: mac: tune wants --candidates")
			}
			if out.Workload == "" {
				return fmt.Errorf("serving: mac: tune wants --workload")
			}
		}
		return nil
	}
	return fmt.Errorf("serving: mac: unknown command %q", out.Command)
}

// ValidateCandidateLabel reports whether a tune candidate label uses
// the companion client's allowed characters. Labels are keys in the
// candidates file, not paths, so the check is for the label charset.
//
// Args: label is the candidate name.
//
// Returns: nil when the label uses letters, digits, dots, dashes or
// underscores, else an error.
func ValidateCandidateLabel(label string) error {
	if !labelPattern.MatchString(label) {
		return fmt.Errorf("serving: mac: candidate label %q is invalid", label)
	}
	return nil
}

// SettingsFlags translates a Mac serving-settings object into server
// flags. The config entry always lands first because the servers
// resolve an explicit config before flags; every other setting maps
// to its engine flag. Keys are emitted in sorted order so the result
// is deterministic despite Go map iteration.
//
// Args: engine is vllm or sglang; settings is the decoded settings
// object (nil means no settings).
//
// Returns: the flags, or an error naming the first unsupported or
// mistyped setting.
func SettingsFlags(engine string, settings map[string]any) ([]string, error) {
	if err := ValidateEngine(engine); err != nil {
		return nil, err
	}
	options := sglangSettingsOptions()
	if engine == "vllm" {
		options = vllmSettingsOptions()
	}
	keys := make([]string, 0, len(settings))
	for k := range settings {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var flags []string
	for _, field := range keys {
		value := settings[field]
		if field == "config" {
			if s, ok := value.(string); ok && strings.HasPrefix(s, "/") {
				flags = append([]string{"--config", s}, flags...)
				continue
			}
			return nil, fmt.Errorf("serving: unsupported %s setting: %s", engine, field)
		}
		if engine == "vllm" && field == "backend" {
			if s, ok := value.(string); ok && (s == "native" || s == "ray") {
				if s == "native" {
					flags = append(flags, "--no-ray")
				} else {
					flags = append(flags, "--ray")
				}
				continue
			}
			return nil, fmt.Errorf("serving: unsupported %s setting: %s", engine, field)
		}
		opt, ok := options[field]
		if !ok {
			return nil, fmt.Errorf("serving: unsupported %s setting: %s", engine, field)
		}
		if field == "memory" {
			f, err := settingFraction(value)
			if err != nil {
				return nil, err
			}
			flags = append(flags, opt, f)
			continue
		}
		n, err := settingPositiveInt(value)
		if err != nil {
			return nil, fmt.Errorf("serving: %s %w", field, err)
		}
		flags = append(flags, opt, strconv.Itoa(n))
	}
	return flags, nil
}

func vllmSettingsOptions() map[string]string {
	return map[string]string{
		"tp":           "--tensor-parallel-size",
		"pp":           "--pipeline-parallel-size",
		"memory":       "--gpu-memory-utilization",
		"max_requests": "--max-num-seqs",
		"batch_tokens": "--max-num-batched-tokens",
	}
}

func sglangSettingsOptions() map[string]string {
	return map[string]string{
		"tp":              "--tp-size",
		"pp":              "--pp-size",
		"memory":          "--mem-fraction-static",
		"max_requests":    "--max-running-requests",
		"chunked_prefill": "--chunked-prefill-size",
	}
}

func settingFraction(value any) (string, error) {
	switch v := value.(type) {
	case int:
		if v != 1 {
			return "", fmt.Errorf("serving: memory must be a fraction greater than zero and at most one")
		}
		return "1", nil
	case int64:
		if v != 1 {
			return "", fmt.Errorf("serving: memory must be a fraction greater than zero and at most one")
		}
		return "1", nil
	case float64:
		if !(v > 0 && v <= 1) {
			return "", fmt.Errorf("serving: memory must be a fraction greater than zero and at most one")
		}
		return strconv.FormatFloat(v, 'g', -1, 64), nil
	case float32:
		f := float64(v)
		if !(f > 0 && f <= 1) {
			return "", fmt.Errorf("serving: memory must be a fraction greater than zero and at most one")
		}
		return strconv.FormatFloat(f, 'g', -1, 64), nil
	case json.Number:
		if n, err := v.Float64(); err == nil {
			if !(n > 0 && n <= 1) {
				return "", fmt.Errorf("serving: memory must be a fraction greater than zero and at most one")
			}
			if iv, err := v.Int64(); err == nil && n == float64(iv) {
				return strconv.FormatInt(iv, 10), nil
			}
			return strconv.FormatFloat(n, 'g', -1, 64), nil
		}
		return "", fmt.Errorf("serving: memory must be a fraction greater than zero and at most one")
	default:
		return "", fmt.Errorf("serving: memory must be a fraction greater than zero and at most one")
	}
}

func settingPositiveInt(value any) (int, error) {
	switch v := value.(type) {
	case int:
		if v < 1 {
			return 0, fmt.Errorf("must be a positive integer")
		}
		return v, nil
	case int64:
		if v < 1 {
			return 0, fmt.Errorf("must be a positive integer")
		}
		return int(v), nil
	case json.Number:
		s := v.String()
		if len(s) == 0 || strings.ContainsAny(s, ".eE") {
			return 0, fmt.Errorf("must be a positive integer")
		}
		if n, err := v.Int64(); err == nil {
			if n < 1 {
				return 0, fmt.Errorf("must be a positive integer")
			}
			return int(n), nil
		}
		return 0, fmt.Errorf("must be a positive integer")
	default:
		return 0, fmt.Errorf("must be a positive integer")
	}
}
