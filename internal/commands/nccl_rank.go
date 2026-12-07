package commands

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

// PlanRouteEnv mirrors nccl_route_env for explicit inputs.
//
// Args: management reports the fabric kind (existing/direct); stored is
// nccl_route_prefix; live is the live inventory result; liveOK reports
// whether live probing produced live.
//
// Returns: the route assignments (nil when the fabric needs no routing),
// or an error from prefix resolution or assignment validation.
func PlanRouteEnv(management bool, stored, live string, liveOK bool) ([]nccl.EnvAssignment, error) {
	return nccl.RouteEnv(nccl.RouteEnvInput{
		ManagementFabric: management,
		StoredPrefix:     stored,
		LivePrefix:       live,
		LiveOK:           liveOK,
	})
}

// PlanRankCIDRs mirrors nccl_rank_cidrs for explicit probe outputs.
//
// Args: ibdevOutput is the ibdev2netdev stdout; addrOutputs maps an
// interface to its `ip -o -4 addr show` stdout.
//
// Returns: the space-separated CIDR row, or an error.
func PlanRankCIDRs(ibdevOutput string, addrOutputs map[string]string) (string, error) {
	return nccl.RankCIDRs(nccl.RankCIDRInput{IBDev2Netdev: ibdevOutput, AddrOutputs: addrOutputs})
}

// PlanSelectRoute mirrors nccl_route_select for one rank inventory.
//
// Args: rankText holds one whitespace-separated address row per line.
//
// Returns: "off", a decimal prefix, or "incompatible", or an error.
func PlanSelectRoute(rankText string) (string, error) {
	return nccl.SelectRoute(rankText)
}

// MPIBindings returns the subnet or interface for the MPI control plane
// and the default rank command. Direct trials install a Go rank command
// after the participating peers have been prepared.
//
// Args: direct reports the direct fabric; managementSubnet is
// management_subnet; controlIface is cluster_control_iface.
//
// Returns: the subnet-or-interface and the rank command prefix, or an
// error (empty subnet/base on a direct fabric).
func MPIBindings(direct bool, managementSubnet, controlIface string) (string, []string, error) {
	if direct {
		if managementSubnet == "" {
			return "", nil, fmt.Errorf("nccl: mpi bindings: missing management subnet")
		}
		return managementSubnet, []string{"env"}, nil
	}
	if controlIface == "" {
		return "", nil, fmt.Errorf("nccl: mpi bindings: missing control interface")
	}
	return controlIface, []string{"env"}, nil
}

// TrialEnv assembles the trial's per-rank assignments (data only): the
// library path, the optional protocol/algorithm pins, and the route
// assignments. NCCL_DEBUG is emitted once by TrialArgv before these.
//
// Args: libDir is the build lib dir ("" omits LD_LIBRARY_PATH); existingLD
// is the inherited LD_LIBRARY_PATH; proto and algo are "default" or a pin;
// loadFabricEnvForNCCL sources ~/.spark-fabric.env for the NCCL_* knobs
// the -x passthrough carries, like the oracle sourcing before mpirun.
// Already-set variables win.
func loadFabricEnvForNCCL(home string) {
	raw, err := os.ReadFile(filepath.Join(home, ".spark-fabric.env"))
	if err != nil {
		return
	}
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		line = strings.TrimPrefix(line, "export ")
		key, value, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		key = strings.TrimSpace(key)
		value = strings.TrimSpace(value)
		if key == "" || os.Getenv(key) != "" {
			continue
		}
		// Strip matching single/double quotes, like the shell.
		if len(value) >= 2 && ((value[0] == '"' && value[len(value)-1] == '"') || (value[0] == '\'' && value[len(value)-1] == '\'')) {
			value = value[1 : len(value)-1]
		}
		_ = os.Setenv(key, value)
	}
}

var ncclEnvName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

func ncclRankEnvironment(raw string, inherited []string) (map[string]string, error) {
	env := make(map[string]string, len(inherited))
	for _, entry := range inherited {
		if key, value, ok := strings.Cut(entry, "="); ok {
			env[key] = value
		}
	}
	merge := env["NCCL_IB_MERGE_NICS"]
	for n, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if name, ok := strings.CutPrefix(line, "unset "); ok && ncclEnvName.MatchString(name) {
			delete(env, name)
			continue
		}
		assignment, exported := strings.CutPrefix(line, "export ")
		name, text, defined := strings.Cut(assignment, "=")
		value, ok := ncclRankValue(text)
		if !exported || !defined || !ok || !ncclEnvName.MatchString(name) {
			return nil, fmt.Errorf("invalid fabric environment assignment on line %d", n+1)
		}
		// The generated library setting prepends its path to the
		// library search path inherited by this rank.
		if name == "LD_LIBRARY_PATH" && strings.HasPrefix(text, "\"") {
			value = strings.ReplaceAll(value, "${LD_LIBRARY_PATH:-}", env[name])
		}
		env[name] = value
	}
	env["NCCL_IB_MERGE_NICS"] = merge
	return env, nil
}

func ncclRankValue(text string) (string, bool) {
	var value, tail string
	if len(text) > 0 && (text[0] == '"' || text[0] == '\'') {
		var closed bool
		value, tail, closed = strings.Cut(text[1:], text[:1])
		if !closed {
			return "", false
		}
	} else if at := strings.IndexAny(text, " \t"); at >= 0 {
		value, tail = text[:at], text[at:]
	} else {
		value = text
	}
	tail = strings.TrimSpace(tail)
	return value, !strings.ContainsAny(value, "\r\x00") && (tail == "" || strings.HasPrefix(tail, "#"))
}

// NCCLRank loads this node's generated fabric environment and replaces
// the rank process with all_reduce_perf using the selected trial settings.
func NCCLRank(args []string, stderr io.Writer) int {
	if len(args) < 5 || args[0] != "-u" || args[1] != "NCCL_PROTO" || args[2] != "-u" || args[3] != "NCCL_ALGO" {
		return requireFail(stderr, "invalid NCCL rank invocation")
	}
	raw, err := os.ReadFile(filepath.Join(os.Getenv("HOME"), ".spark-fabric.env"))
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	env, err := ncclRankEnvironment(string(raw), os.Environ())
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	delete(env, "NCCL_PROTO")
	delete(env, "NCCL_ALGO")
	argv := args[4:]
	for len(argv) > 0 && !filepath.IsAbs(argv[0]) {
		name, value, ok := strings.Cut(argv[0], "=")
		if !ok {
			break
		}
		if !ncclEnvName.MatchString(name) || strings.ContainsRune(value, 0) {
			return requireFail(stderr, "invalid NCCL trial environment")
		}
		env[name] = value
		argv = argv[1:]
	}
	if len(argv) == 0 || !filepath.IsAbs(argv[0]) || filepath.Clean(argv[0]) != argv[0] ||
		filepath.Base(argv[0]) != "all_reduce_perf" {
		return requireFail(stderr, "NCCL rank requires an all_reduce_perf path")
	}
	environment := make([]string, 0, len(env))
	for name, value := range env {
		environment = append(environment, name+"="+value)
	}
	if err := syscall.Exec(argv[0], argv, environment); err != nil {
		return requireFail(stderr, err.Error())
	}
	return 0
}

// TrialEnv renders the trial environment from the lib dir, inherited path,
// proto/algo pins, and route assignments.
//
// Returns: the "NAME=value" entries.
func TrialEnv(libDir, existingLD, proto, algo string, route []nccl.EnvAssignment) []string {
	var env []string
	if libDir != "" {
		env = append(env, "LD_LIBRARY_PATH="+LibPathEnv(libDir, existingLD))
	}
	if proto != "" && proto != "default" {
		env = append(env, "NCCL_PROTO="+proto)
	}
	if algo != "" && algo != "default" {
		env = append(env, "NCCL_ALGO="+algo)
	}
	for _, a := range route {
		env = append(env, a.String())
	}
	return env
}

// LibPathEnv registers the build lib dir ahead of the inherited path,
// mirroring the oracle's LD_LIBRARY_PATH assembly.
func LibPathEnv(libDir, existingLD string) string {
	if existingLD == "" {
		return libDir
	}
	return libDir + ":" + existingLD
}

// TrialInput carries the explicit inputs behind one nccl_bench_trial.
type TrialInput struct {
	// Hosts is --host (comma-separated control hosts).
	Hosts string
	// RankCount is -np (one rank per host).
	RankCount int
	// Iface is the oob/btl interface include.
	Iface string
	// Merge is "1" or "0" (NCCL_IB_MERGE_NICS).
	Merge string
	// Proto and Algo are "default" or a pin.
	Proto string
	// Algo is the algorithm pin.
	Algo string
	// IncludeGID reports whether -x NCCL_IB_GID_INDEX is emitted.
	IncludeGID bool
	// RankCmd is the rank prefix from MPIBindings.
	RankCmd []string
	// Route is the route assignments.
	Route []nccl.EnvAssignment
	// Executable is the all_reduce_perf path.
	Executable string
	// LibDir is the build lib dir ("" omits LD_LIBRARY_PATH).
	LibDir string
	// ExistingLD is the inherited LD_LIBRARY_PATH.
	ExistingLD string
	// Debug is NCCL_DEBUG (defaults to WARN).
	Debug string
	// Config is the sweep bounds.
	Config   NCCLBenchFlags
	policy   ncclFabricPolicy
	evidence *directCycle
}

// TrialArgv renders nccl_bench_trial's timeout/mpirun invocation as
// data (no binary is executed here).
//
// Args: in carries hosts, ranks, interface, merge/proto/algo, rank
// command, route, executable, library dir, and sweep config.
//
// Returns: the full argv (starting with "timeout"), or an error naming
// the invalid input.
func TrialArgv(in TrialInput) ([]string, error) {
	if in.Hosts == "" {
		return nil, fmt.Errorf("nccl: trial: missing hosts")
	}
	if in.RankCount < 2 {
		return nil, fmt.Errorf("nccl: trial: invalid rank count %d", in.RankCount)
	}
	if in.Iface == "" {
		return nil, fmt.Errorf("nccl: trial: missing interface for %s", in.Hosts)
	}
	if in.Merge != "0" && in.Merge != "1" {
		return nil, fmt.Errorf("nccl: trial: invalid merge mode %q", in.Merge)
	}
	if in.Executable == "" {
		return nil, fmt.Errorf("nccl: trial: missing all_reduce_perf for %s", in.Hosts)
	}
	if in.Config.StartSize <= 0 || in.Config.EndSize < in.Config.StartSize {
		return nil, fmt.Errorf("nccl: trial: invalid sweep %d..%d", in.Config.StartSize, in.Config.EndSize)
	}
	if in.Config.From == "" || in.Config.To == "" {
		return nil, fmt.Errorf("nccl: trial: missing sweep labels for %s", in.Hosts)
	}
	args := []string{"timeout", "--kill-after=" + strconv.Itoa(NCCLKillAfterSeconds),
		strconv.Itoa(NCCLTimeoutSeconds),
		"mpirun", "--host", in.Hosts, "-np", strconv.Itoa(in.RankCount),
		"--mca", "oob_tcp_if_include", in.Iface,
		"--mca", "btl_tcp_if_include", in.Iface,
		"-x", "LD_LIBRARY_PATH", "-x", "NCCL_SOCKET_IFNAME", "-x", "NCCL_IB_HCA"}
	if in.IncludeGID {
		args = append(args, "-x", "NCCL_IB_GID_INDEX")
	}
	args = append(args, "-x", "NCCL_IB_MERGE_NICS="+in.Merge)
	args = append(args, in.RankCmd...)
	args = append(args, "-u", "NCCL_PROTO", "-u", "NCCL_ALGO")
	debug := in.Debug
	if debug == "" {
		debug = "WARN"
	}
	if in.evidence != nil {
		args = append(args, "NCCL_DEBUG=INFO", "NCCL_DEBUG_SUBSYS="+ringDebugSubsystems, "NCCL_DEBUG_FILE=/dev/stderr")
	} else {
		args = append(args, "NCCL_DEBUG="+debug)
	}
	algo := in.Algo
	if in.policy.ring {
		if err := in.policy.validateEnvironment(); err != nil {
			return nil, err
		}
		algo = ""
	}
	args = append(args, TrialEnv(in.LibDir, in.ExistingLD, in.Proto, algo, in.Route)...)
	for _, required := range in.policy.assignments() {
		args = append(args, required.String())
	}
	args = append(args, in.Executable, "-b", in.Config.From, "-e", in.Config.To, "-f", "2", "-g", "1")
	return args, nil
}

type ncclTrialFleet struct {
	hosts   string
	ranks   int
	control string
	rankCmd []string
	targets []string
	direct  bool
	policy  ncclFabricPolicy
	cycle   *directCycle
}

func ncclHostsIface(r runner, cycle *directCycle) (ncclTrialFleet, error) {
	var fleet ncclTrialFleet
	hostData := hostsFile()
	hostname, err := os.Hostname()
	if err != nil {
		return fleet, err
	}
	layout := fabricLayout()
	direct := fabric.DirectFabric(layout)
	peers := peerNames(hostData, hostname, direct)
	if cycle != nil {
		hostname, peers = cycle.order[0], cycle.order[1:]
		fleet.policy = cycle.policy
		fleet.cycle = cycle
	}
	names := append([]string{clusterControlHost(hostname, layout)}, peers...)
	for i, peer := range peers {
		names[i+1] = clusterControlHost(peer, layout)
		target := stateGet("mtu_lan_" + peer)
		if target == "" {
			target = clusterTransferHost(peer, hostData, direct)
		}
		fleet.targets = append(fleet.targets, target)
	}
	if len(peers) == 0 {
		if !isFakeRunner(r) {
			return fleet, fmt.Errorf("no pair peers found in /etc/hosts; run 'pair' first")
		}
		names = append(names, "spark-2-cx0")
	}
	iface, managementSubnet := "", ""
	switch {
	case direct:
		managementSubnet = stateGet("management_subnet")
	case layout == "existing":
		iface = stateGet("management_iface")
	default:
		links, err := ifaceScan()
		if err != nil {
			return fleet, fmt.Errorf("read active RoCE interfaces: %w", err)
		}
		if len(links.Ifaces) == 0 {
			return fleet, fmt.Errorf("no active RoCE interfaces")
		}
		iface = links.Ifaces[0]
	}
	fleet.hosts, fleet.ranks = strings.Join(names, ","), len(names)
	fleet.direct = direct || cycle != nil
	fleet.control, fleet.rankCmd, err = MPIBindings(direct, managementSubnet, iface)
	return fleet, err
}

func ncclRankLink(tr *tx.Tx) (string, error) {
	if tr == nil || tr.Decision != tx.DecisionPending || tr.RunDir == "" {
		return "", fmt.Errorf("NCCL rank staging requires a pending run")
	}
	self, err := os.Executable()
	if err != nil {
		return "", err
	}
	rankPath := filepath.Join(tr.RunDir, "nccl-rank")
	if err := os.Symlink(self, rankPath); err != nil {
		if !os.IsExist(err) {
			return "", err
		}
		current, err := os.Readlink(rankPath)
		if err != nil || current != self {
			return "", fmt.Errorf("unsafe NCCL rank launcher %q", rankPath)
		}
	}
	return rankPath, nil
}

func ncclStageRank(tr *tx.Tx, args []string, stdout, stderr io.Writer) int {
	if len(args) != 0 {
		return requireFail(stderr, "nccl_rank_stage takes no arguments")
	}
	rankPath, err := ncclRankLink(tr)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	_, _ = fmt.Fprintln(stdout, rankPath)
	return 0
}

func ncclRankCommand(tr *tx.Tx, targets []string, stderr io.Writer) ([]string, error) {
	rankPath, err := ncclRankLink(tr)
	if err != nil {
		return nil, err
	}
	base := ResolveBase(os.Getenv("DGX_BASE"), stateGet("base"))
	for _, target := range targets {
		var output bytes.Buffer
		code, err := peerRunBinary(target, tr.RunID, base, nil, &output, stderr, peerStaged[target],
			"_run-command", "provisional", "nccl_rank_stage")
		if err != nil || code != 0 {
			return nil, fmt.Errorf("stage NCCL rank on %s (exit %d): %v", target, code, err)
		}
		if strings.TrimSuffix(output.String(), "\n") != rankPath {
			return nil, fmt.Errorf("NCCL rank path differs on %s", target)
		}
	}
	return []string{rankPath, "_nccl-rank"}, nil
}

func verifyNCCLTrialBuild(r runner, tr *tx.Tx, home, id string, ledger *state.Ledger, targets []string, stderr io.Writer) (string, error) {
	local, err := verifyNCCLArtifacts(r, home, id, ledger, false)
	if err != nil {
		return "", err
	}
	base := ResolveBase(os.Getenv("DGX_BASE"), stateGet("base"))
	for _, target := range targets {
		dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, base)
		if err != nil {
			return "", err
		}
		var output bytes.Buffer
		code, err := peerRunBinary(target, tr.RunID, base, nil, &output, stderr, dgxPath,
			"_run-command", "provisional", "nccl_artifact", "inventory", id)
		if err != nil || code != 0 {
			return "", fmt.Errorf("NCCL build %s on %s (exit %d): %v", id, target, code, err)
		}
		if strings.TrimSpace(output.String()) != local.Fingerprint {
			return "", fmt.Errorf("NCCL build fingerprint mismatch on %s", target)
		}
	}
	return local.Fingerprint, nil
}
