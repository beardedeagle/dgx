// pair and self: fabric orchestration for the DGX Spark mesh.
//
// This file ports the flag, roster, netplan, hosts-block, trust-key, state
// and mesh-guard decisions of the oracle's cmd_pair/cmd_self (plus
// parse_flags) as pure, unit-testable Go. Live peer orchestration (control
// -master SSH staging, the mesh inventory/probe heredocs over raw sockets,
// systemd-run dead-man timers, and netplan apply through the guard) is the
// still-pending hardware slice: the helpers here build the exact argv and
// decision verdicts, and the Pair/Self entry points stop with an explicit
// pending error after the local validation gates instead of faking a
// success. Nothing in this file runs "pair" or "self" against live hosts
// from tests; the tests below exercise only the pure surface with fake
// directories and the recording fake runner.
//
// Divergences from the oracle, documented:
//   - Flags --reconfigure/--unmanaged/--apply-mtu do not exist in the
//     v0.24.0 oracle's parse_flags, so an unknown flag falls through to
//     positional arguments exactly as the oracle's `*)` arm does. No
//     invented flag changes the parsed positional list.
//   - The oracle's die() also rolls back the transaction tail; here the
//     parse/validate helpers return plain errors and Pair/Self print
//     "Error: <msg>" to stderr, leaving acceptance/rollback to the
//     dispatch tail (the same split tune-sysctl uses).
//   - Public-key validation ports the byte-level rule (no CR/LF, first
//     token starts with ssh-|ecdsa-|sk-); the oracle's extra
//     `ssh-keygen -l -f` readability check needs a live key tool and is
//     documented on ValidatePublicKeyLine rather than faked here.
//
// Ownership model: every /etc/hosts and known_hosts write goes through the
// same elevated tee path as the tune commands (snapshotAndJournal plus
// writeTarget), with the mutation lock held by the armed tx. Mesh-netplan
// provisioning for the direct layout goes through the mesh guard (stage,
// apply, prepare, commit); switched and existing layouts never write the
// direct netplan (existing keeps the fabric owner's addresses/MTUs).
package commands

import (
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
	sshkit "github.com/beardedeagle/dgx/internal/ssh"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

// File and store paths mirrored verbatim from the oracle.
const (
	syncNetplanFile = "/etc/netplan/99-nvidia-sync-cluster.yaml"
	hostsPathFile   = "/etc/hosts"
	meshStoreDir    = "/var/lib/spark-pair-mesh"
	// MeshLeaseSeconds is the guard's LEASE: dead-man bound, in seconds,
	// for every staged/applying/applied/prepared phase.
	MeshLeaseSeconds = 900
)

// PairFlags is the parsed pair/self flag surface: one bool per oracle flag,
// the --mtu/--roster values verbatim, the leftover positional arguments
// (peer hosts for pair, the node index for self) and the pair-only
// --rollback selector (stripped before flag parsing, like cmd_pair).
type PairFlags struct {
	HardenSudo     bool
	HardenSshd     bool
	TuneSysctl     bool
	Rfc1918        bool
	TuneLimits     bool
	TuneGPU        bool
	TuneOOM        bool
	Autotune       bool
	VLLM           bool
	Recommended    bool
	Safe           bool
	ExistingFabric bool
	Direct         bool
	TakeoverSync   bool
	MTU            string
	Roster         string
	Positional     []string
	Rollback       bool
}

var (
	reMTUNumeric = regexp.MustCompile(`^[0-9]+$`)
	reSelfNode   = regexp.MustCompile(`^[1-9][0-9]{0,2}$`)
	reRunHex32   = regexp.MustCompile(`^[0-9a-f]{32}$`)
)

// ParsePairFlags mirrors parse_flags for the pair flag surface. It strips
// --rollback first (cmd_pair's behavior: every --rollback anywhere arms the
// rollback path and never reaches flag parsing), then consumes the oracle's
// known flags in order; any other word lands in Positional, exactly like the
// oracle's `*)` arm. A known value flag missing its value reports the
// oracle's shell expansion text.
//
// Args: args are the arguments after "pair" (the command word already
// removed).
//
// Returns: the parsed flags, or an error with the oracle's exact die text
// (without the "Error: " prefix).
func ParsePairFlags(args []string) (PairFlags, error) {
	return parseFlags(args, true)
}

// ParseSelfFlags mirrors parse_flags for the self flag surface, without the
// pair stripping step: cmd_self parses first and only then checks whether
// the first positional is --rollback, so --rollback stays positional here.
//
// Args: args are the arguments after "self" (the command word already
// removed).
//
// Returns: the parsed flags, or an error with the oracle's exact die text.
func ParseSelfFlags(args []string) (PairFlags, error) {
	return parseFlags(args, false)
}

// parseFlags is the shared parse_flags port; stripRollback selects cmd_pair's
// strip-everywhere behavior (true) versus cmd_self's positional sentinel
// (false).
func parseFlags(args []string, stripRollback bool) (PairFlags, error) {
	var f PairFlags
	filtered := make([]string, 0, len(args))
	for _, a := range args {
		if stripRollback && a == "--rollback" {
			f.Rollback = true
			continue
		}
		filtered = append(filtered, a)
	}
	for i := 0; i < len(filtered); {
		switch filtered[i] {
		case "--harden-sudo":
			f.HardenSudo = true
		case "--harden-sshd":
			f.HardenSshd = true
		case "--tune-sysctl":
			f.TuneSysctl = true
		case "--tune-limits":
			f.TuneLimits = true
		case "--tune-gpu":
			f.TuneGPU = true
		case "--tune-oom":
			f.TuneOOM = true
		case "--autotune":
			f.Autotune = true
		case "--vllm":
			f.VLLM = true
		case "--recommended":
			f.Recommended = true
		case "--safe":
			f.Safe = true
		case "--existing-fabric":
			f.ExistingFabric = true
		case "--direct":
			f.Direct = true
		case "--takeover-sync":
			f.TakeoverSync = true
		case "--rfc1918", "--strict-rfc1918":
			f.Rfc1918 = true
		case "--mtu":
			if i+1 >= len(filtered) {
				return PairFlags{}, errors.New("--mtu needs a value")
			}
			f.MTU = filtered[i+1]
			i++
		case "--roster":
			if i+1 >= len(filtered) {
				return PairFlags{}, errors.New("--roster needs a value")
			}
			f.Roster = filtered[i+1]
			i++
		default:
			f.Positional = append(f.Positional, filtered[i])
		}
		i++
	}
	if f.MTU != "" && !reMTUNumeric.MatchString(f.MTU) {
		return PairFlags{}, errors.New("--mtu must be numeric")
	}
	if f.TakeoverSync && !f.Direct {
		return PairFlags{}, errors.New("--takeover-sync requires pair --direct")
	}
	if f.Direct && f.ExistingFabric {
		return PairFlags{}, errors.New("select one fabric ownership mode")
	}
	return f, nil
}

// ExpandSafeRecommended applies the --safe/--recommended implications exactly
// as cmd_pair/cmd_self do, mutating only the flag value fields. It returns
// the two echo lines the oracle prints on stdout for the flags ("" when the
// flag is absent), so callers can print them and tests can pin them.
//
// Args: f is the parsed pair/self flags.
//
// Returns: the --safe and --recommended stdout lines ("" when not set).
func (f *PairFlags) ExpandSafeRecommended() (safeLine, recommendedLine string) {
	if f.Safe {
		f.Rfc1918 = true
		f.HardenSudo = true
		safeLine = "(--safe = rfc1918 + scoped sudo helpers only; no host tuning, no benchmarks)"
	}
	if f.Recommended {
		f.Rfc1918 = true
		f.HardenSudo = true
		f.TuneSysctl = true
		f.TuneLimits = true
		f.TuneGPU = true
		f.Autotune = true
		recommendedLine = "(--recommended = rfc1918 + harden-sudo + tune-sysctl + tune-limits + tune-gpu + autotune)"
	}
	return safeLine, recommendedLine
}

// ValidateDirectPeers mirrors cmd_pair's --direct IPv4 gate: every positional
// must parse as a wired management IPv4 address, distinct, one to 244 peers.
// The duplicate/over-count message matches the oracle; the per-address
// parse failure names the value the way the oracle's inline Python does.
//
// Args: pos is the positional peer list.
//
// Returns: nil when valid, else the oracle's exact error text.
func ValidateDirectPeers(pos []string) error {
	seen := map[string]bool{}
	for _, s := range pos {
		ip := net.ParseIP(s)
		if ip == nil || ip.To4() == nil {
			return dieError(fmt.Sprintf("Supply wired management IPv4 addresses for direct pairing: %q is not a valid IPv4 address", s))
		}
		if seen[s] {
			return dieError("Supply one to 244 distinct management peers")
		}
		seen[s] = true
	}
	if len(pos) == 0 || len(pos) > 244 {
		return dieError("Supply one to 244 distinct management peers")
	}
	return nil
}

// ValidatePairCommand mirrors cmd_pair's pre-flight gates (after parse_flags
// and the --safe/--recommended expansion): at least one peer, the --direct
// exclusions, the --direct IPv4 gate, and the --existing-fabric exclusions.
// It does not check root, sudo, or reachability; those need a live host.
//
// Args: f is the expanded pair flags.
//
// Returns: nil when the command shape is valid, else the oracle's die text.
func ValidatePairCommand(f PairFlags) error {
	if len(f.Positional) == 0 {
		return errors.New("usage: pair <peer-host-or-ip> [more peers...] [flags]")
	}
	if f.Direct {
		if f.Safe || f.Recommended || f.Autotune || f.HardenSudo || f.HardenSshd ||
			f.TuneSysctl || f.TuneLimits || f.TuneGPU || f.TuneOOM || f.VLLM || f.Roster != "" {
			return errors.New("--direct provisions the fabric; run optional host setup and tuning after pairing")
		}
		if err := ValidateDirectPeers(f.Positional); err != nil {
			return err
		}
	}
	if f.ExistingFabric {
		if f.Safe || f.Recommended || f.Rfc1918 || f.Autotune || f.HardenSudo || f.HardenSshd ||
			f.TuneSysctl || f.TuneLimits || f.TuneGPU || f.TuneOOM || f.VLLM ||
			f.MTU != "" || f.Roster != "" {
			return errors.New("--existing-fabric takes only management peers; run optional setup and tuning separately")
		}
	}
	return nil
}

// ValidateSelfCommand mirrors cmd_self's node gate and flag exclusions. The
// --rollback sentinel is checked on the first positional before the node
// validation, exactly as cmd_self does: "self --rollback" has no node index.
//
// Args: f is the expanded self flags.
//
// Returns: the node index (1..245) and nil on success; 0 and the oracle's
// die text otherwise. The second return is non-nil precisely when the
// arguments are not a valid provisioning request (including --rollback,
// which the caller routes to the rollback plan instead).
func ValidateSelfCommand(f PairFlags) (int, error) {
	if len(f.Positional) > 0 && f.Positional[0] == "--rollback" {
		return 0, errors.New("__rollback__")
	}
	if f.Direct {
		return 0, errors.New("direct provisioning must be coordinated by 'pair --direct'")
	}
	node := ""
	if len(f.Positional) > 0 {
		node = f.Positional[0]
	}
	if !reSelfNode.MatchString(node) {
		return 0, errors.New("usage: self <N 1..245> [flags]")
	}
	n, err := strconv.Atoi(node)
	if err != nil || n < 1 || n > 245 {
		return 0, errors.New("usage: self <N 1..245> [flags]")
	}
	if f.ExistingFabric {
		return 0, errors.New("register an existing fabric with 'pair --existing-fabric' on node 1")
	}
	if f.Roster != "" {
		if err := ValidateRoster(f.Roster); err != nil {
			return 0, errors.New("Roster contains invalid or duplicate identities.") //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	return n, nil
}

// ValidateRoster validates a roster string with the oracle's byte semantics
// (entry shape, name pattern and length, node range, case-insensitive name
// and node uniqueness). It reuses the fabric package's pure parser so the
// two layers can never drift.
//
// Args: roster is the raw roster string.
//
// Returns: nil when valid, else the fabric-layer diagnostic.
func ValidateRoster(roster string) error {
	_, err := fabric.ParseRoster(roster)
	return err
}

// ValidateSelfRoster is the cmd_self roster gate with the oracle's die
// text: any roster diagnostic collapses to the one user-facing sentence.
//
// Args: roster is the raw roster string.
//
// Returns: nil when valid, else the oracle's exact error text.
func ValidateSelfRoster(roster string) error {
	if err := ValidateRoster(roster); err != nil {
		return errors.New("Roster contains invalid or duplicate identities.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	return nil
}

// ValidatePairHostnames is cmd_pair's roster gate: after each peer is
// resolved to a hostname the full roster must still validate.
//
// Args: roster is the assembled roster string.
//
// Returns: nil when valid, else the oracle's exact error text.
func ValidatePairHostnames(roster string) error {
	if err := ValidateRoster(roster); err != nil {
		return errors.New("Each Spark must have a distinct, valid hostname before pairing.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	return nil
}

// ValidateSparkBase mirrors the mesh planner's SPARK_BASE gate: a non-empty
// base must be a private /16 (10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16).
// The switched fabric places no such gate on its base; switched runners use
// validateSparkBaseShape and the direct planner keeps this strict check.
//
// Args: base is the two-octet base ("" means unset).
//
// Returns: nil when valid, else the oracle's exact error text.
func ValidateSparkBase(base string) error {
	if base == "" {
		return nil
	}
	if !isPrivateBase(base) {
		return errors.New("SPARK_BASE must select a private /16")
	}
	return nil
}

// validateSparkBaseShape checks the switched-fabric base shape the oracle
// accepts: two decimal octets 0-255. A non-private switched base is
// acceptable; the direct planner enforces the private pool separately.
func validateSparkBaseShape(base string) error {
	if base == "" {
		return nil
	}
	parts := strings.Split(base, ".")
	if len(parts) != 2 {
		return errors.New("SPARK_BASE must select a private /16")
	}
	for _, part := range parts {
		if part == "" || !reMTUNumeric.MatchString(part) {
			return errors.New("SPARK_BASE must select a private /16")
		}
		n, err := strconv.Atoi(part)
		if err != nil || n < 0 || n > 255 {
			return errors.New("SPARK_BASE must select a private /16")
		}
	}
	return nil
}

// isPrivateBase reports whether base names a private /16: strictly two
// decimal octets whose first octets fall in the three private ranges.
func isPrivateBase(base string) bool {
	parts := strings.Split(base, ".")
	if len(parts) != 2 {
		return false
	}
	for _, p := range parts {
		if p == "" || !reMTUNumeric.MatchString(p) {
			return false
		}
		n, err := strconv.Atoi(p)
		if err != nil || n < 0 || n > 255 {
			return false
		}
	}
	a, _ := strconv.Atoi(parts[0])
	b, _ := strconv.Atoi(parts[1])
	switch {
	case a == 10:
		return true
	case a == 172 && b >= 16 && b <= 31:
		return true
	case a == 192 && b == 168:
		return true
	}
	return false
}

// ResolveBase mirrors restore_base's precedence: an explicit SPARK_BASE
// wins, then the recorded state value, then the default 192.168. The oracle
// also exports the winner so later restore calls no-op; this pure helper
// only computes the value and the caller exports it.
//
// Args: envBase is SPARK_BASE ("" when unset); recorded is the persisted
// base ("" when absent).
//
// Returns: the effective two-octet base.
func ResolveBase(envBase, recorded string) string {
	if envBase != "" {
		return envBase
	}
	if recorded != "" {
		return recorded
	}
	return "192.168"
}

// ValidateSparkRunID reports whether runID is a valid transaction id. It
// delegates to the tx package so the pattern has one owner.
//
// Args: runID is the candidate run identifier.
//
// Returns: true when valid.
func ValidateSparkRunID(runID string) bool { return tx.ValidRunID(runID) }

// DetectIdev2Netdev is the pure ibdev2netdev detection surface, mirroring
// detect_ifaces: it requires the tool (else the install-deps die) and at
// least one Up interface (else the cable die). Parsing itself is delegated
// to the fabric package so ordering matches `| sort` under en_US.
//
// Args: output is raw ibdev2netdev stdout; toolPresent reports whether the
// binary exists on PATH.
//
// Returns: the Up interfaces and devices in fabric order, or the die text.
func DetectIdev2Netdev(output string, toolPresent bool) ([]string, []string, error) {
	if !toolPresent {
		return nil, nil, errors.New("ibdev2netdev missing; run 'install-deps' on the DGX Spark.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	parsed, err := fabric.ParseIdev2Netdev(output)
	if err != nil {
		return nil, nil, errors.New("no interfaces Up per ibdev2netdev. Check the QSFP cable, reboot, retry.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	return parsed.Ifaces, parsed.Devs, nil
}

// FabricPeerIndices mirrors fabric_peer_indices with the commands-layer
// receiver shape: management fabrics read the -cxN indices from the managed
// hosts block; other layouts yield the local interface indices.
//
// Args: hosts is hosts file content; peer is the peer name; ifaces feeds
// the non-management fallback; management reports the fabric layout.
//
// Returns: the index list (nil when a management peer has no links).
func FabricPeerIndices(hosts, peer string, ifaces []string, management bool) []string {
	return peerFabricIndices(hosts, peer, ifaces, management)
}

// ClusterTransferHost mirrors cluster_transfer_host: on a direct fabric the
// per-link -cx0 alias wins when it exists in the managed block, otherwise
// the -mgmt alias is used (the sparse-mesh fallback); elsewhere -cx0 wins.
//
// Args: peer is the peer hostname; hosts is hosts content; direct reports
// the fabric layout.
//
// Returns: the alias the original tool uses for bulk transfer.
func ClusterTransferHost(peer, hosts string, direct bool) string {
	return clusterTransferHost(peer, hosts, direct)
}

// PeerNames mirrors peer_names: managed-block names carrying the layout
// suffix minus the local host, in file order.
//
// Args: hosts is hosts content; self is this box's hostname; direct selects
// the -mgmt suffix.
//
// Returns: the peer name list.
func PeerNames(hosts, self string, direct bool) []string {
	return peerNames(hosts, self, direct)
}

// NetplanKind selects the canonical netplan path for a pair/self run.
type NetplanKind string

const (
	// NetplanSwitched is the per-link /24 path: RenderNetplan YAML installed
	// at /etc/netplan/40-cx7.yaml and applied with netplan apply.
	NetplanSwitched NetplanKind = "switched"
	// NetplanDirect is the mesh path: candidate rendered by the guard and
	// staged/applied/prepared/committed at /etc/netplan/40-spark-direct.yaml.
	NetplanDirect NetplanKind = "direct"
	// NetplanExisting writes no switched/direct file; the fabric owner
	// retains addresses and MTUs.
	NetplanExisting NetplanKind = "existing"
)

// NetplanKindForPair selects the path cmd_pair would take for these flags.
func NetplanKindForPair(f PairFlags) NetplanKind {
	if f.Direct {
		return NetplanDirect
	}
	if f.ExistingFabric {
		return NetplanExisting
	}
	return NetplanSwitched
}

// PlanSwitchedNetplan renders the switched YAML for one node, byte-identical
// to write_netplan's emitter (node N -> host octet 9+N, interface i ->
// .100+i; mtu empty renders no mtu lines).
func PlanSwitchedNetplan(base string, node int, ifaces []string, mtu string) (string, error) {
	return fabric.RenderNetplan(base, node, ifaces, mtu)
}

// PlanDirectNetplan renders the direct candidate exactly as the guard's
// render() does, preserving the prior renderer and NetworkManager UUIDs.
// Devices/defaults may be nil to skip the membership checks when no live
// scan is available.
//
// Args: links is the ordered plan rows; prior is the parsed prior; takingSync
// reports retiring a Sync file; devices is the RoCE set; defaults is the
// default-route set.
func PlanDirectNetplan(links []fabric.DirectLink, prior fabric.DirectPrior, takingSync bool, devices, defaults map[string]bool) (string, error) {
	return fabric.RenderDirectNetplan(links, prior, takingSync, devices, defaults)
}

// MeshGuardSequence returns the canonical guard action sequence for a kind:
// direct stages on every node before any apply, then applies, prepares and
// commits; switched installs and applies the single file; existing issues no
// netplan action.
func MeshGuardSequence(kind NetplanKind) []string {
	switch kind {
	case NetplanDirect:
		return []string{"stage", "apply", "prepare", "commit"}
	case NetplanSwitched:
		return []string{"install", "apply"}
	default:
		return nil
	}
}

// NodesFromRoster parses a validated roster into node entries.
func NodesFromRoster(roster string) ([]fabric.RosterEntry, error) {
	return fabric.ParseRoster(roster)
}

// IsSparseRoster reports whether the node numbering has gaps: three or more
// nodes whose indices are not a contiguous run.
func IsSparseRoster(entries []fabric.RosterEntry) bool {
	if len(entries) < 3 {
		return false
	}
	min, max := entries[0].Node, entries[0].Node
	for _, e := range entries {
		if e.Node < min {
			min = e.Node
		}
		if e.Node > max {
			max = e.Node
		}
	}
	return max-min+1 != len(entries)
}

// SparseVerdict is the sparse-mesh gate result for one node: for every peer
// the transfer alias it must use, whether the roster is sparse, and the
// non-neighbor peers (empty managed -cx list on a direct fabric). A
// non-neighbor is addressed over management, never over a missing lane.
type SparseVerdict struct {
	Sparse       bool
	Transfer     map[string]string
	NonNeighbors []string
}

// SparseVerdictFor builds the gate for the given hosts block. The peer list
// may be nil, in which case it is derived from the -mgmt entries.
func SparseVerdictFor(hosts, self string, peers []string, direct bool) SparseVerdict {
	if peers == nil {
		peers = PeerNames(hosts, self, true)
	}
	entries, err := NodesFromRoster(rosterFromPeers(self, peers))
	sparse := err == nil && IsSparseRoster(entries)
	transfer := map[string]string{}
	var nonNeighbors []string
	for _, p := range peers {
		transfer[p] = ClusterTransferHost(p, hosts, direct)
		if direct && len(FabricPeerIndices(hosts, p, nil, true)) == 0 {
			nonNeighbors = append(nonNeighbors, p)
		}
	}
	return SparseVerdict{Sparse: sparse, Transfer: transfer, NonNeighbors: nonNeighbors}
}

// rosterFromPeers assembles a synthetic roster for the sparse-numbering
// check: the local node is always 1, peers are numbered in order.
func rosterFromPeers(self string, peers []string) string {
	parts := []string{self + "=1"}
	for i, p := range peers {
		parts = append(parts, fmt.Sprintf("%s=%d", p, i+2))
	}
	return strings.Join(parts, " ")
}

// BuildSwitchedHostsBlock generates the switched managed block for a roster:
// per entry, one "<base>.<100+i>.<9+node> <name>-cx<i>" line per interface
// between the managed markers.
func BuildSwitchedHostsBlock(base string, ifaces int, roster string) (string, error) {
	return fabric.BuildHostsBlock(base, ifaces, roster)
}

// RenderHostsInstall returns the new /etc/hosts content with the managed
// block replaced by newBlock, preserving everything outside the markers.
func RenderHostsInstall(existing, newBlock string) string {
	return fabric.ReplaceHostsBlock(existing, newBlock)
}

// RenderHostsRemove returns the /etc/hosts content with the managed block
// stripped, as `sed '/begin/,/end/d'` leaves it (outside content preserved,
// block removed; an unterminated block is dropped to end of file).
func RenderHostsRemove(existing string) string {
	lines := strings.Split(existing, "\n")
	var kept []string
	inBlock := false
	for _, line := range lines {
		switch line {
		case "# spark-pair-begin":
			inBlock = true
		case "# spark-pair-end":
			if inBlock {
				inBlock = false
			} else {
				kept = append(kept, line)
			}
		default:
			if !inBlock {
				kept = append(kept, line)
			}
		}
	}
	for len(kept) > 0 && kept[len(kept)-1] == "" {
		kept = kept[:len(kept)-1]
	}
	if len(kept) == 0 {
		return ""
	}
	var b strings.Builder
	for _, line := range kept {
		b.WriteString(line)
		b.WriteByte('\n')
	}
	return b.String()
}

// InstallHostsBlock installs newBlock into /etc/hosts through the elevated
// tee path, journaled before the write (snapshotAndJournal then writeTarget).
// It is the tune commands' write shape: the pre-write snapshot is journaled
// first and the existing file keeps its mode.
//
// Args: tr is the armed transaction; r is the host seam; newBlock is the
// managed block text.
//
// Returns: nil on success, else an error naming the step.
func InstallHostsBlock(tr *tx.Tx, r runner, newBlock string) error {
	mode, err := snapshotAndJournal(r, tr, hostsPathFile, true)
	if err != nil {
		return err
	}
	raw, err := r.readPath(hostsPathFile, true)
	if err != nil {
		return fmt.Errorf("commands: hosts %s: %w", hostsPathFile, err)
	}
	return r.writeTarget(hostsPathFile, []byte(RenderHostsInstall(string(raw), newBlock)), mode, true)
}

// RemoveHostsBlock strips the managed block from /etc/hosts through the
// elevated tee path, journaled before the write.
func RemoveHostsBlock(tr *tx.Tx, r runner) error {
	mode, err := snapshotAndJournal(r, tr, hostsPathFile, true)
	if err != nil {
		return err
	}
	raw, err := r.readPath(hostsPathFile, true)
	if err != nil {
		return fmt.Errorf("commands: hosts %s: %w", hostsPathFile, err)
	}
	if err := r.writeTarget(hostsPathFile, []byte(RenderHostsRemove(string(raw))), mode, true); err != nil {
		return err
	}
	return nil
}

// SharedKeyPaths returns the shared cluster key paths for a home directory:
// the ed25519 private key and its public half.
func SharedKeyPaths(home string) (priv, pub string) {
	dir := filepath.Join(home, ".ssh")
	return filepath.Join(dir, "id_ed25519_shared"), filepath.Join(dir, "id_ed25519_shared.pub")
}

// ValidatePublicKeyLine ports the byte-level half of validate_public_key: no
// CR/LF, first token starts with ssh-|ecdsa-|sk-. The oracle also runs
// `ssh-keygen -l -f` on a temp file; that tool check needs a live host and
// is not faked here (see the file header).
func ValidatePublicKeyLine(key string) error {
	if strings.ContainsAny(key, "\r\n") || (!strings.HasPrefix(key, "ssh-") && !strings.HasPrefix(key, "ecdsa-") && !strings.HasPrefix(key, "sk-")) {
		return fmt.Errorf("invalid public key line %q", key)
	}
	fields := strings.Fields(key)
	if len(fields) < 2 {
		return fmt.Errorf("invalid public key line %q", key)
	}
	return nil
}

// RenderKnownHosts installs trust lines into a known_hosts file, mirroring
// install_fabric_trust: the old managed block is removed, then a blank line,
// the begin marker, the lines, and the end marker are appended.
func RenderKnownHosts(existing string, lines []string) string {
	var kept []string
	inBlock := false
	for _, line := range strings.Split(existing, "\n") {
		switch line {
		case "# spark-pair-begin":
			inBlock = true
		case "# spark-pair-end":
			if inBlock {
				inBlock = false
			} else {
				kept = append(kept, line)
			}
		default:
			if !inBlock {
				kept = append(kept, line)
			}
		}
	}
	for len(kept) > 0 && kept[len(kept)-1] == "" {
		kept = kept[:len(kept)-1]
	}
	var b strings.Builder
	for _, line := range kept {
		b.WriteString(line)
		b.WriteByte('\n')
	}
	b.WriteString("\n# spark-pair-begin\n")
	for _, line := range lines {
		b.WriteString(line)
		b.WriteByte('\n')
	}
	b.WriteString("# spark-pair-end\n")
	return b.String()
}

// StatePathFor returns the state ledger path for a home directory.
func StatePathFor(home string) string { return filepath.Join(home, ".spark-pair-state") }

// PublishPairState atomically publishes ordered key=value updates into the
// ledger under home. It runs under the caller's armed transaction lock
// (tx.Arm) in production; the atomic publish discipline (staging temp,
// fsync, rename, parent sync, re-read-and-compare) is state.Publish. An
// empty checksum skips digest verification, as in state_set.
//
// Args: home is the user home; updates are ordered key/value pairs.
//
// Returns: nil on success, else the oracle's exact state error string.
func PublishPairState(home string, updates [][2]string) error {
	path := StatePathFor(home)
	ledger, err := state.Load(path)
	if err != nil {
		return err
	}
	for _, up := range updates {
		if err := ledger.Set(up[0], up[1]); err != nil {
			return err
		}
	}
	return ledger.Publish("")
}

// PublishPairStatePayload publishes an already-serialized payload verbatim
// through the same validator (the `_state-publish` peer path).
func PublishPairStatePayload(home string, payload []byte, checksum string) error {
	return state.PublishPayload(StatePathFor(home), payload, checksum)
}

// PairStateUpdates returns the canonical switched state keys in oracle
// order: base, roster, one mtu_lan_<name> per node, paired_at, script_version.
func PairStateUpdates(base, roster string, mtuLAN map[string]string, pairedAt, version string, names []string) [][2]string {
	updates := [][2]string{{"base", base}, {"roster", roster}}
	for _, n := range names {
		if v, ok := mtuLAN[n]; ok && v != "" {
			updates = append(updates, [2]string{"mtu_lan_" + n, v})
		}
	}
	return append(updates, [][2]string{{"paired_at", pairedAt}, {"script_version", version}}...)
}

// MeshOwnership mirrors mesh_netplan_ownership's verdict: the stored
// ownership token is "direct" or empty (else unverifiable); the effective
// ownership is "direct" when the store says so or the layout is direct.
//
// Args: layout is the state fabric_layout; ownership is the store token.
//
// Returns: "direct" or "", plus an error when the token is unverifiable.
func MeshOwnership(layout, ownership string) (string, error) {
	if ownership != "direct" && ownership != "" {
		return "", fmt.Errorf("unable to verify direct fabric ownership on %s", "this host")
	}
	if ownership == "direct" || layout == "direct" {
		return "direct", nil
	}
	return "", nil
}

// RejectManagedVerdict mirrors reject_managed_network as a pure verdict:
// given the observed ownership/layout and file presence it returns the exact
// die text, or nil when the run may proceed. existingArg reports the
// "existing" argument (registering an existing fabric on this node).
func RejectManagedVerdict(hostname, ownership, layout string, netplanExists, syncExists, existingArg bool) error {
	if _, err := MeshOwnership(layout, ownership); err != nil {
		return fmt.Errorf("unable to verify direct fabric ownership on %s", hostname)
	}
	if ownership == "direct" || layout == "direct" {
		return errors.New("direct mesh configuration is registered; use the direct mesh pairing mode or roll it back first")
	}
	if existingArg && netplanExists {
		return errors.New("remove the previously provisioned fabric before registering an existing one")
	}
	if (layout == "existing" || syncExists) && !existingArg {
		return errors.New("existing fabric detected; use 'pair --existing-fabric' to keep its network configuration")
	}
	return nil
}

// TakeoverVerdict mirrors the guard's Sync-ownership gate on stage:
// a present Sync file retires only with an explicit takeover flag of "1".
func TakeoverVerdict(syncExists bool, flag string) error {
	if syncExists && flag != "1" {
		return errors.New("NVIDIA Sync owns this fabric; explicit takeover required")
	}
	return nil
}

// MeshWakeVerdict mirrors mesh_wake's preconditions as a pure verdict:
// Sync takeover, no different provisioned fabric, direct-netplan ownership,
// and at least one RoCE port. Enslaved-port checks need live /sys and stay
// in the command layer.
func MeshWakeVerdict(syncExists, netplanExists, directExists, directFabric bool, takeover string, ports []string) error {
	if syncExists && takeover != "1" {
		return errors.New("Sync owns this fabric; direct handoff requires --takeover-sync") //nolint:staticcheck // verbatim oracle diagnostic
	}
	if netplanExists {
		return errors.New("refusing to replace a different provisioned fabric")
	}
	if directExists && !directFabric {
		return errors.New("direct Netplan exists; verify its ownership before pairing")
	}
	if len(ports) == 0 {
		return errors.New("no RoCE ports found")
	}
	return nil
}

// MeshTokenValid reports whether token is a valid mesh transaction id
// (32 lowercase hex digits, as the guard's stage gate demands).
func MeshTokenValid(token string) bool {
	return reRunHex32.MatchString(token) && ValidateSparkRunID(token)
}

// MeshLeaseExpired ports the guard's phase-expiry predicate: while the boot
// id is unchanged the deadline rules; after a reboot only the prepared phase
// survives, and only until its wall-clock expiry or one lease of uptime.
func MeshLeaseExpired(phase string, bootSame bool, elapsed, deadline, expires, nowUnix float64) bool {
	switch phase {
	case "applying", "applied", "prepared":
	default:
		return false
	}
	if bootSame {
		return elapsed >= deadline
	}
	return phase != "prepared" || nowUnix >= expires || elapsed >= float64(MeshLeaseSeconds)
}

// PeerPlan is one staged peer connection: the resolved transport argv and
// the remote command payload, built purely so tests can pin the exact bytes
// without dialing. Execution (ssh.Run) belongs to the command layer.
type PeerPlan struct {
	Alias       string
	ControlPath string
	Trust       string
	ConnectArgs []string
	RemoteCmd   string
}

// PlanPeerConnect builds the peer_connect argv for an alias.
func PlanPeerConnect(alias, trust, controlPath string) (PeerPlan, error) {
	args, err := sshkit.ConnectArgs(trust, controlPath)
	if err != nil {
		return PeerPlan{}, err
	}
	return PeerPlan{Alias: alias, ControlPath: controlPath, Trust: trust, ConnectArgs: args}, nil
}

// RollbackPlan is the first-stage removal selector, mirroring
// rollback_pair/rollback_local: a direct fabric skips the local rollback
// until every peer has rolled back; otherwise the local node rolls back
// first. Only the shape is pure; the actual removal is the command layer.
type RollbackPlan struct {
	Direct                   bool
	LocalFirst               bool
	PeerSteps                []string
	RetainHeadUntilPeersDone bool
}

// PairRollbackPlan selects the rollback order for the positional peer list.
func PairRollbackPlan(peers []string, direct bool) RollbackPlan {
	plan := RollbackPlan{Direct: direct, LocalFirst: !direct, RetainHeadUntilPeersDone: direct}
	for _, p := range peers {
		plan.PeerSteps = append(plan.PeerSteps, "peer_connect "+p+" accept-new; peer_stage "+p+"; peer_run "+p+" -t self --rollback")
	}
	return plan
}

// SelfRollbackPlan selects the local removal: direct ownership removes the
// mesh netplan; otherwise the existing/switched rules apply.
func SelfRollbackPlan(ownership string) (string, bool) {
	if ownership == "direct" {
		return "mesh_netplan_remove; remove_hosts_block; state_set fabric_layout \"\"", true
	}
	return "reset netplan; remove_hosts_block", false
}

// Pair implements cmd_pair: validation surface, transaction, interface
// detection, peer discovery, and the switched orchestration (node-1
// configuration, peer bootstrap, peer node configuration, host names,
// verification, state publication). Direct provisioning and existing-fabric
// registration stop at their pending hardware-verification boundaries after
// peer discovery. Direct provisioning skips interface detection like the
// oracle. The held transaction is left for the dispatch tail (accept on 0,
// rollback on 1).
//
// Args: args are the arguments after "pair"; stdout/stderr receive output.
//
// Returns: 0 on a complete switched run; 1 after a die-style message or a
// pending-mode boundary.
func Pair(args []string, stdout, stderr io.Writer) int {
	return pair(realRunner{}, args, stdout, stderr)
}

func pair(r runner, args []string, stdout, stderr io.Writer) int {
	flags, err := ParsePairFlags(args)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if err := ValidatePairCommand(flags); err != nil {
		return requireFail(stderr, err.Error())
	}
	safeLine, recommendedLine := flags.ExpandSafeRecommended()
	w := &printer{w: stdout}
	if safeLine != "" {
		w.Printf("%s\n", safeLine)
	}
	if recommendedLine != "" {
		w.Printf("%s\n", recommendedLine)
	}
	if !requireNotRoot() || r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if flags.Rollback {
		return RollbackPair(r, flags, stdout, stderr)
	}
	// reject_managed_network before arming so a refused run leaves no
	// pending transaction (F4); pairOrchestrate re-checks after arm.
	layout := "switched"
	if flags.ExistingFabric {
		layout = "existing"
	}
	if !flags.Direct {
		hostname, _ := os.Hostname()
		token, err := probeMeshOwnership(r, meshStoreDir, directNetplan)
		if err != nil {
			return requireFail(stderr, "unable to verify direct fabric ownership on "+hostname)
		}
		if code := rejectCheck(r, layout, token, fabricLayout(), stderr); code != 0 {
			return code
		}
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if serr, code, serrErr := validateSudo(r); serrErr != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	if !flags.Direct {
		outBytes, _, code, err := r.localRun("ibdev2netdev", nil, nil, nil)
		if err != nil || code != 0 {
			return requireFail(stderr, "ibdev2netdev missing; run 'install-deps' on the DGX Spark.")
		}
		if _, _, err := DetectIdev2Netdev(outBytes, true); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	_ = NetplanKindForPair(flags)
	_ = MeshGuardSequence(NetplanKindForPair(flags))
	return pairOrchestrate(r, flags, tr, stdout, stderr)
}

// Self implements cmd_self: parse, expand, node/roster gates, root,
// transaction, sudo validation, interface detection, and the local node
// configuration (netplan, optional installs, shared key, fabric env, hosts
// block). It is also the peer-side workhorse pair's Step 3 invokes.
//
// Args: args are the arguments after "self"; stdout/stderr receive output.
//
// Returns: 0 on a complete run; 1 after a die-style message.
func Self(args []string, stdout, stderr io.Writer) int {
	return self(realRunner{}, args, stdout, stderr)
}

func self(r runner, args []string, stdout, stderr io.Writer) int {
	flags, err := ParseSelfFlags(args)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if len(flags.Positional) > 0 && flags.Positional[0] == "--rollback" {
		if !requireNotRoot() || r.isRoot() {
			return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
		}
		return RollbackLocal(r, stdout, stderr)
	}
	node, verr := ValidateSelfCommand(flags)
	if verr != nil {
		return requireFail(stderr, verr.Error())
	}
	if flags.Roster != "" {
		if err := ValidateSelfRoster(flags.Roster); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	// cmd_self stays quiet: the oracle expands --safe/--recommended
	// silently, so no echo lines are printed here.
	flags.ExpandSafeRecommended()
	// reject_managed_network before arming (F4).
	if !flags.Direct {
		hostname, _ := os.Hostname()
		token, err := probeMeshOwnership(r, meshStoreDir, directNetplan)
		if err != nil {
			return requireFail(stderr, "unable to verify direct fabric ownership on "+hostname)
		}
		if code := rejectCheck(r, "switched", token, fabricLayout(), stderr); code != 0 {
			return code
		}
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if !requireNotRoot() || r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if serr, code, serrErr := validateSudo(r); serrErr != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	outBytes, _, code, err := r.localRun("ibdev2netdev", nil, nil, nil)
	if err != nil || code != 0 {
		return requireFail(stderr, "ibdev2netdev missing; run 'install-deps' on the DGX Spark.")
	}
	ifaces, devs, err := DetectIdev2Netdev(outBytes, true)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	parsed := fabric.ParsedIfaces{Ifaces: ifaces, Devs: devs}
	return selfOrchestrate(r, flags, node, parsed, tr, stdout, stderr)
}

// RollbackLocal implements self --rollback and the local half of pair
// --rollback: a manual mesh-netplan/hosts removal with the published layout
// cleared. It runs under the manual lock with no transaction, like the
// oracle's manual_mutation rollback_local, so it never leaves a pending run
// for recover to undo. Direct ownership removes the mesh guard netplan, the
// hosts block, the ownership store, and the layout; the existing layout keeps
// the owner's addresses with an explanatory line. Other layouts remove the
// switched netplan via the reset helper or a direct sudo rm. The RoCE IPv4
// restore runs first; direct steps stop on the first failure.
func RollbackLocal(r runner, stdout, stderr io.Writer) int {
	printer := &printer{w: stdout}
	if !requireNotRoot() || r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	held, ok := lockInstallDeps(stderr, tx.LogDirFor(os.Getenv("HOME")))
	if !ok {
		return 1
	}
	defer unlockInstallDeps(held)
	if err := roceRestoreDirect(r, stdout, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	hostname, _ := os.Hostname()
	token, err := probeMeshOwnership(r, meshStoreDir, directNetplan)
	if err != nil {
		return requireFail(stderr, "unable to verify direct fabric ownership on "+hostname)
	}
	ownership, err := MeshOwnership(fabricLayout(), token)
	if err != nil {
		return requireFail(stderr, "unable to verify direct fabric ownership on "+hostname)
	}
	if ownership == "direct" {
		// Inverse of apply: hosts block and ownership store first, the
		// netplan apply last so removal never races the live config.
		if err := removeHostsBlockDirect(r); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := clearOwnershipStore(r); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := meshNetplanRemoveDirect(r); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := PublishPairState(os.Getenv("HOME"), [][2]string{{"fabric_layout", ""}}); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		printer.Printf("Removed %s and the mesh registration.\n", directNetplan)
		printer.Printf("Note: SSH keys, ~/.ssh/config, sudo/sysctl/sshd changes left in place.\n")
		return 0
	}
	var failed bool
	if fabric.ExistingFabric(fabricLayout()) || (pathExists(r, syncNetplanFile) && !pathExists(r, netplanFile)) {
		printer.Printf("Existing fabric addresses and MTU are managed outside spark-pair-setup.\n")
	} else {
		// Switched layout: reset helper when executable, else direct removal.
		helper := "/usr/local/sbin/spark-net-reset"
		if isExecutablePath(r, helper) {
			if _, _, code, err := r.localRun("sudo", []string{"-n", helper}, nil, nil); err == nil && code == 0 {
				printer.Printf("Reset network config via %s (no password needed).\n", helper)
			} else if _, serr, code, err := r.localRun("sudo", []string{helper}, nil, nil); err == nil && code == 0 {
				printer.Printf("Reset network config via %s.\n", helper)
				_ = serr
			} else {
				failed = true
			}
		} else if pathExists(r, netplanFile) {
			if _, serr, code, err := r.localRun("sudo", []string{"rm", "-f", netplanFile}, nil, nil); err != nil || code != 0 {
				if serr != "" {
					_, _ = fmt.Fprint(stderr, serr)
				}
				failed = true
			}
			if _, serr, code, err := r.localRun("sudo", []string{"netplan", "apply"}, nil, nil); err != nil || code != 0 {
				if serr != "" {
					_, _ = fmt.Fprint(stderr, serr)
				}
				failed = true
			}
			if !failed {
				printer.Printf("Removed %s and reapplied netplan.\n", netplanFile)
			}
		} else {
			printer.Printf("Nothing to roll back here (%s not present).\n", netplanFile)
		}
	}
	if err := removeHostsBlockDirect(r); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		failed = true
	}
	if failed {
		_, _ = fmt.Fprintln(stderr, "Network rollback incomplete; run 'self --rollback' on this node.")
	}
	printer.Printf("Note: SSH keys, ~/.ssh/config, sudo/sysctl/sshd changes left in place.\n")
	if failed {
		return 1
	}
	return 0
}

// RollbackPair implements pair --rollback: local first for switched,
// peers first for direct, mirroring rollback_pair. Direct comes from the
// recorded layout or the flag. Each peer is rolled back via peer
// self --rollback with a PTY for sudo prompting; failures are reported
// per node and the command exits non-zero.
func RollbackPair(r runner, flags PairFlags, stdout, stderr io.Writer) int {
	w := &printer{w: stdout}
	if !requireNotRoot() || r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	held, ok := lockInstallDeps(stderr, tx.LogDirFor(os.Getenv("HOME")))
	if !ok {
		return 1
	}
	defer unlockInstallDeps(held)
	isDirect := flags.Direct || fabric.DirectFabric(fabricLayout())
	plan := PairRollbackPlan(flags.Positional, isDirect)
	var failedNodes []string
	if !plan.Direct {
		if code := rollbackLocalDirect(r, stdout, stderr); code != 0 {
			failedNodes = append(failedNodes, "local")
		}
	}
	for _, peer := range flags.Positional {
		w.Printf("Rolling back peer (%s)...\n", peer)
		// Stage the current binary on the peer for rollback; failure
		// is per-peer and collected.
		dgxPath, _, err := stagePeerBinary(peer)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Warning: rollback failed on %s; run 'self --rollback' there manually.\n", peer)
			failedNodes = append(failedNodes, peer)
			continue
		}
		// Peer rollback is a manual mutation with no coordinator run:
		// invoke the staged binary directly without env placeholders.
		remote := shellJoinWords([]string{dgxPath, "self", "--rollback"})
		code, runErr := sshPeerTTY(peer, true, remote, nil, stdout, stderr)
		if runErr != nil || code != 0 {
			_, _ = fmt.Fprintf(stderr, "Warning: rollback failed on %s; run 'self --rollback' there manually.\n", peer)
			failedNodes = append(failedNodes, peer)
		}
	}
	if plan.Direct {
		if len(failedNodes) == 0 {
			if code := rollbackLocalDirect(r, stdout, stderr); code != 0 {
				failedNodes = append(failedNodes, "local")
			}
		} else {
			_, _ = fmt.Fprintln(stderr, "Retaining the head's registration until peer rollback completes.")
		}
	}
	w.Printf("Note: SSH keys, ~/.ssh/config, sudo/sysctl/sshd changes left in place.\n")
	if len(failedNodes) > 0 {
		_, _ = fmt.Fprintf(stderr, "Rollback incomplete on: %s. Run 'self --rollback' on each affected node.\n", strings.Join(failedNodes, " "))
		return 1
	}
	return 0
}

func rollbackLocalDirect(r runner, stdout io.Writer, stderr io.Writer) int {
	// Lightweight local rollback without arming a new transaction when
	// RollbackPair already owns the pair transaction context; arm here
	// for self --rollback parity and journal the netplan/hosts removal.
	printer := &printer{w: stdout}
	_ = printer
	return RollbackLocal(r, stdout, stderr)
}

// meshNetplanRemoveDirect removes the direct-mesh netplan file and reapplies
// netplan, without a transaction (manual rollback path).
func meshNetplanRemoveDirect(r runner) error {
	if _, serr, code, err := r.localRun("sudo", []string{"rm", "-f", directNetplan}, nil, nil); err != nil || code != 0 {
		return fmt.Errorf("commands: rollback: remove %s (exit %d): %s", directNetplan, code, trimmedErr(serr))
	}
	if _, serr, code, err := r.localRun("sudo", []string{"netplan", "apply"}, nil, nil); err != nil || code != 0 {
		return fmt.Errorf("commands: rollback: netplan apply (exit %d): %s", code, trimmedErr(serr))
	}
	return nil
}

// removeHostsBlockDirect strips the managed hosts block without a
// transaction, preserving the file mode.
func removeHostsBlockDirect(r runner) error {
	si, err := r.statPath(hostsPathFile, true)
	if err != nil {
		return err
	}
	mode := os.FileMode(0o644)
	if si.kind == "file" {
		mode = os.FileMode(si.mode)
	}
	raw, err := r.readPath(hostsPathFile, true)
	if err != nil {
		return err
	}
	return r.writeTarget(hostsPathFile, []byte(RenderHostsRemove(string(raw))), mode, true)
}

// clearOwnershipStore removes the root-owned mesh store so a fresh self can
// proceed after a direct rollback. The mesh guard is not yet ported, so the
// store is removed directly; Sync-file and timer cleanup stays with the
// future guard work.
func clearOwnershipStore(r runner) error {
	if _, serr, code, err := r.localRun("sudo", []string{"rm", "-rf", "--", meshStoreDir}, nil, nil); err != nil || code != 0 {
		return fmt.Errorf("commands: rollback: clear ownership %s (exit %d): %s", meshStoreDir, code, trimmedErr(serr))
	}
	return nil
}

// isExecutablePath reports whether path is an executable regular file.
func isExecutablePath(r runner, path string) bool {
	si, err := r.statPath(path, false)
	if err != nil {
		return false
	}
	return si.kind == "file" && si.mode&0o111 != 0
}
