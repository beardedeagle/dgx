package commands

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/beardedeagle/dgx/internal/serving"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

// The caller owns container identity, launch order, and the transaction.
type servingBackend interface {
	preflight(runner, serveHost, serveEnv, *tx.Tx, string, io.Writer) (servingRankOptions, error)
	command(servingRankRequest) (servingCommand, error)
	probe(context.Context, runner, string, string, []string) error
}

type servingRankRequest struct {
	model, headIP, peerIP string
	nodes, rank, timeout  int
	management            bool
	ring                  bool
	flags                 []string
}

type servingCommand struct {
	argv []string
}

type servingRankOptions map[string][]string

func (options servingRankOptions) withLabels(host string, labels []string) []string {
	return append(slices.Clone(options[host]), labels...)
}

type ncclServingBackend struct {
	engine   string
	userOpts func(serveEnv) string
	launch   func(servingRankRequest) (servingCommand, error)
}

var (
	vllmRayBackend servingBackend = ncclServingBackend{
		engine: "vllm", userOpts: vllmEnvironment, launch: rayServingCommand,
	}
	vllmNativeBackend servingBackend = ncclServingBackend{
		engine: "vllm", userOpts: vllmEnvironment, launch: distributedServingCommand(serving.VLLMNoRayServeArgs),
	}
	sglangBackend servingBackend = ncclServingBackend{
		engine: "sglang", userOpts: func(env serveEnv) string { return env.sglangExtraRaw },
		launch: distributedServingCommand(serving.SGLangServeArgs),
	}
)

func vllmEnvironment(env serveEnv) string { return env.vllmExtraRaw }

func (b ncclServingBackend) command(req servingRankRequest) (servingCommand, error) {
	command, err := b.launch(req)
	if err == nil && req.ring && b.engine == "sglang" {
		command.argv[0] = "sglang-ring"
	}
	return command, err
}

func (b ncclServingBackend) probe(ctx context.Context, r runner, containerID, model string, flags []string) error {
	return apiProbe(ctx, r, containerID, b.engine, model, flags)
}

func rayServingCommand(req servingRankRequest) (servingCommand, error) {
	timeout := strconv.Itoa(req.timeout)
	if req.rank != 0 {
		return servingCommand{
			argv: []string{"ray-worker", req.headIP, timeout, req.peerIP},
		}, nil
	}
	argv, err := serving.VLLMRayServeArgs(req.model, req.nodes, req.management, req.flags)
	if err != nil {
		return servingCommand{}, err
	}
	return servingCommand{
		argv: append([]string{"ray-head", req.headIP, timeout, strconv.Itoa(req.nodes)}, argv...),
	}, nil
}

func distributedServingCommand(build func(string, int, bool, string, int, []string) ([]string, error)) func(servingRankRequest) (servingCommand, error) {
	return func(req servingRankRequest) (servingCommand, error) {
		argv, err := build(req.model, req.nodes, req.management, req.headIP, req.rank, req.flags)
		if err != nil {
			return servingCommand{}, err
		}
		return servingCommand{argv: append([]string{"native"}, argv...)}, nil
	}
}

func (b ncclServingBackend) preflight(r runner, h serveHost, env serveEnv, tr *tx.Tx, imageID string, out io.Writer) (servingRankOptions, error) {
	opts := serving.SplitExtraEnv(b.userOpts(env))
	if h.standalone {
		if err := validateServingProbeEnvironment(opts); err != nil {
			return nil, err
		}
		opts = append([]string{"-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"}, opts...)
		return servingRankOptions{"local": opts}, nil
	}
	prefix := h.ringPrefix
	if h.cycle == nil {
		var err error
		prefix, err = ncclPrefixResolve(r, h)
		if err != nil {
			return nil, err
		}
	} else {
		opts = append(opts, "-e", "NCCL_DEBUG=INFO", "-e", "NCCL_DEBUG_SUBSYS="+ringDebugSubsystems, "-e", "NCCL_DEBUG_FILE=/dev/stderr")
	}
	if prefix != "off" {
		if err := validateServingProbeEnvironment(opts); err != nil {
			return nil, err
		}
	}
	if prefix != "off" && prefix != "incompatible" {
		routing, err := ncclRouteAssignments(prefix)
		if err != nil {
			return nil, err
		}
		var defaults []string
		for _, item := range routing {
			defaults = append(defaults, "-e", item)
		}
		if stateValue(h.home, "nccl_merge_nics") == "" {
			defaults = append(defaults, "-e", "NCCL_IB_MERGE_NICS=1")
		}
		opts = append(defaults, opts...)
	}
	hosts := append([]string{"local"}, h.peers...)
	ranks := make(servingRankOptions, len(hosts))
	for _, host := range hosts {
		name := host
		if name == "local" {
			name = h.hostname
		}
		rank, err := servingRankEnv(h, env, name, opts, nil)
		if err != nil {
			return nil, err
		}
		ranks[host] = rank
	}
	if prefix == "off" {
		return ranks, nil
	}
	initial, err := probeServingNCCL(r, env, "local", "", imageID, b.engine, ranks["local"])
	if err != nil {
		return nil, err
	}
	if initial.Mode == "custom" {
		_, _ = fmt.Fprintf(out, "Using the explicitly configured NCCL transport for %s.\n", b.engine)
		return ranks, nil
	}
	if prefix == "incompatible" {
		return nil, fmt.Errorf("The built-in NCCL transport requires a single IPv4 prefix that distinguishes every rail.") //nolint:staticcheck // command diagnostic
	}
	reference, buildID := initial.SHA256, ""
	if initial.Mode == "older" {
		ledger, err := state.Load(filepath.Join(h.home, ".spark-pair-state"))
		if err != nil {
			return nil, err
		}
		digest, err := ledger.Get("nccl_active_digest")
		if err != nil {
			return nil, err
		}
		if !validServingDigest(digest) {
			return nil, fmt.Errorf("%s image NCCL %d lacks subnet-aware routing; validate a host build with test-nccl or choose a compatible image", b.engine, initial.Version)
		}
		buildID, err = ReadActiveBuildID(ledger)
		if err != nil {
			return nil, err
		}
	}
	version := initial.Version
	for _, host := range hosts {
		if host == "local" && buildID == "" {
			continue
		}
		target := ""
		if host != "local" {
			target = transferTarget(h, host)
		}
		if buildID != "" {
			path, err := loadServingHostLibrary(r, h, tr, host, target, buildID)
			if err != nil {
				return nil, fmt.Errorf("verify active NCCL build on %s: %w", host, err)
			}
			if !validServingMountPath(path) || !validServingMountPath(initial.Path) {
				return nil, fmt.Errorf("serving: cannot mount the verified NCCL library on %s", host)
			}
			if host == "local" {
				reference, err = servingLibrarySHA256(path)
				if err != nil {
					return nil, err
				}
			}
			ranks[host] = append(ranks[host], "--mount", "type=bind,src="+path+",dst="+initial.Path+",readonly")
		}
		got, err := probeServingNCCL(r, env, host, target, imageID, b.engine, ranks[host])
		if err != nil {
			return nil, err
		}
		if got.Mode != "ready" || got.SHA256 != reference || (buildID != "" && got.Path != initial.Path) ||
			(host != "local" && got.Version != version) {
			return nil, fmt.Errorf("Routing-capable NCCL runtime mismatch on %s; model launch stopped.", host) //nolint:staticcheck // command diagnostic
		}
		version = got.Version
	}
	source := buildID
	if source == "" {
		source = "bundled image"
	}
	_, _ = fmt.Fprintf(out, "Verified %s NCCL %d on all ranks (sha256 %s, %s).\n", b.engine, version, reference, source)
	return ranks, nil
}

func validServingDigest(digest string) bool {
	return len(digest) == 64 && strings.Trim(digest, "0123456789abcdef") == ""
}

func validServingMountPath(path string) bool {
	return filepath.IsAbs(path) && filepath.Clean(path) == path && !strings.ContainsAny(path, ",\r\n\x00")
}

func validateServingProbeEnvironment(opts []string) error {
	for i := 0; i < len(opts); i++ {
		flag, value, inline := strings.Cut(opts[i], "=")
		switch {
		case flag == "-e" || flag == "--env" || flag == "--env-file":
			if !inline {
				i++
				if i == len(opts) {
					return fmt.Errorf("serving: missing value for Docker environment option")
				}
				value = opts[i]
			}
		case strings.HasPrefix(opts[i], "-e") && !strings.HasPrefix(opts[i], "--"):
			value = opts[i][2:]
		default:
			return fmt.Errorf("serving: expected Docker environment options in the serving override")
		}
		if value == "" || strings.HasPrefix(value, "-") || strings.ContainsAny(value, "\r\n\x00") {
			return fmt.Errorf("serving: invalid value for Docker environment option")
		}
	}
	return nil
}

func probeServingNCCL(r runner, env serveEnv, host, target, imageID, engine string, opts []string) (servingNCCLEvidence, error) {
	ctx, cancel := context.WithTimeout(commandContext(), 75*time.Second)
	defer cancel()
	r = boundedProbeRunner(r, ctx)
	argv := append([]string{"run", "--rm", "-i", "--network", "none", "--gpus", "all"}, opts...)
	argv = append(argv, "--entrypoint", "python3", imageID, "-", engine)
	out, _, code, err := servingDockerInput(r, env, target, host, servingNCCLProbePayload, argv...)
	if ctx.Err() != nil {
		return servingNCCLEvidence{}, fmt.Errorf("serving: NCCL probe on %s: %w", host, ctx.Err())
	}
	if err != nil || code != 0 {
		return servingNCCLEvidence{}, fmt.Errorf("serving: NCCL probe on %s failed (exit %d)", host, code)
	}
	got, err := parseServingNCCLEvidence(out)
	if err != nil {
		return servingNCCLEvidence{}, fmt.Errorf("serving: NCCL preflight on %s: %w", host, err)
	}
	return got, nil
}

func servingLibrarySHA256(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("open verified NCCL library: %w", err)
	}
	defer func() { _ = file.Close() }()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return "", fmt.Errorf("hash verified NCCL library: %w", err)
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

var loadServingHostLibrary = func(r runner, h serveHost, tr *tx.Tx, host, target, id string) (string, error) {
	if host == "local" {
		ledger, err := state.Load(filepath.Join(h.home, ".spark-pair-state"))
		if err != nil {
			return "", err
		}
		result, err := verifyNCCLArtifacts(r, h.home, id, ledger, true)
		return result.Library, err
	}
	if tr == nil || tr.Decision != tx.DecisionPending {
		return "", fmt.Errorf("peer NCCL verification requires a provisional run")
	}
	base := ResolveBase(os.Getenv("DGX_BASE"), stateGet("base"))
	dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, base)
	if err != nil {
		return "", err
	}
	var output strings.Builder
	code, err := peerRunBinary(target, tr.RunID, base, nil, &output, io.Discard, dgxPath, "_run-command", "provisional", "nccl_artifact", "library", id)
	if err != nil || code != 0 {
		return "", fmt.Errorf("peer NCCL verifier failed (exit %d): %v", code, err)
	}
	return strings.TrimSuffix(output.String(), "\n"), nil
}
