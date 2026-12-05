package commands

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/netip"
	"os"
	"regexp"
	"strings"

	"github.com/beardedeagle/dgx/internal/bench"
	"github.com/beardedeagle/dgx/internal/fabric"
)

// Both benchmark modes use the same peer name rules.
var benchPeerPattern = regexp.MustCompile(`^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$`)

// benchArgs is the parsed form of `bench [peer...]` and `bench --full [peer...]`.
type benchArgs struct {
	Full  bool
	Peers []string
}

// parseBenchArgs validates bench arguments exactly as cmd_bench parses them:
// --full is only recognized as argv[0]; every other token must match the
// peer-name pattern. Error texts are the die messages without the "Error: "
// prefix (the caller applies requireFail).
func parseBenchArgs(args []string) (benchArgs, error) {
	var opts benchArgs
	rest := args
	if len(rest) > 0 && rest[0] == "--full" {
		opts.Full = true
		rest = rest[1:]
	}
	for _, p := range rest {
		if !benchPeerPattern.MatchString(p) {
			if opts.Full {
				return opts, fmt.Errorf("invalid SSH peer '%s'", p)
			}
			return opts, fmt.Errorf("invalid SSH peer '%s'; use a hostname, IPv4 address, or SSH alias", p)
		}
		opts.Peers = append(opts.Peers, p)
	}
	return opts, nil
}

// Bench implements cmd_bench: measure each path from this Spark to peers.
// --full selects the all-pairs coordinator; otherwise a per-interface report.
func Bench(args []string, stdout, stderr io.Writer) int {
	return benchCmd(realRunner{}, args, stdout, stderr)
}

func benchCmd(r runner, args []string, stdout, stderr io.Writer) int {
	// Oracle: arm_transaction "bench" readonly — no mutation lock, no run id.
	// The port mirrors that by not arming a transaction at all (HeldTx stays nil).
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	opts, err := parseBenchArgs(args)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if !r.lookPath("iperf3") {
		return requireFail(stderr, "iperf3 missing; run 'install-deps' on each Spark.")
	}
	// RDMA/timeout/docker presence mirrors check's tool table and the
	// bench_full coordinator's remote check. ``docker`` iperf3 image reuse
	// is the vllm-style fallback from install-deps: without local iperf3 the
	// --full path would pull an image, but bench itself requires a local
	// iperf3 and fails identically, so no docker fallback is attempted here.
	_ = r.lookPath("timeout")
	w := &printer{w: stdout}
	if opts.Full {
		return benchFull(r, opts, stderr, w)
	}
	if len(opts.Peers) > 0 {
		return benchExplicitPeers(r, opts.Peers, w, stderr)
	}
	// No explicit peers: roster-driven mode (detect_ifaces + peer_names).
	ifaces, err := detectIfaces()
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	_ = ifaces
	hosts := hostsFile()
	hostname, _ := os.Hostname()
	direct := fabric.DirectFabric(fabricLayout())
	peers := peerNames(hosts, hostname, direct)
	if len(peers) == 0 {
		return requireFail(stderr, "no pair peers found in /etc/hosts; use 'bench <ssh-peer> ...' before pairing.")
	}
	var failed []string
	for _, p := range peers {
		indices := peerFabricIndices(hosts, p, ifaces, fabric.ManagementFabric(fabricLayout()))
		for _, idx := range indices {
			if err := benchPeerReport(r, p, idx, w, stderr); err != nil {
				failed = append(failed, p+"/cx"+idx)
			}
		}
	}
	if len(failed) > 0 {
		_, _ = fmt.Fprintf(stderr, "Failed benchmarks: %s\n", strings.Join(failed, " "))
		return 1
	}
	w.Printf("Each result measures one interface. Use bench --full for simultaneous per-port throughput.\n")
	return 0
}

// clusterControlHost mirrors cluster_control_host: management fabrics use
// -mgmt, switched uses -cx0.
func clusterControlHost(peer, layout string) string {
	if fabric.ManagementFabric(layout) {
		return peer + "-mgmt"
	}
	return peer + "-cx0"
}

// benchExplicitPeers measures an explicit peer list via inventory discovery.
func benchExplicitPeers(r runner, peers []string, w *printer, stderr io.Writer) int {
	inventory, err := networkInventoryJSON(r)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	var failed []string
	for _, p := range peers {
		paths := benchPathsPlan(r, p, string(inventory))
		if len(paths) == 0 {
			failed = append(failed, p)
			continue
		}
		for _, path := range paths {
			w.Printf("%s, subnet via %s (%s -> %s)\n", p, path.Iface, path.Source, path.Destination)
			source, sourceErr := netip.ParseAddr(path.Source)
			destination, destErr := netip.ParseAddr(path.Destination)
			if sourceErr != nil || destErr != nil || requireDirectRoute(r, destination, source, path.Iface) != nil {
				_, _ = fmt.Fprintf(stderr, "No direct route from %s to %s on %s\n", path.Source, path.Destination, path.Iface)
				failed = append(failed, p+"/"+path.Destination)
				continue
			}
			cfg := benchCfgForPeer(p)
			if err := benchTransfer(r, transferSpec{
				source: path.Source, destination: path.Destination, mode: "", duration: 10, output: "report",
				serverHost: cfg.target, serverUser: cfg.user,
			}, w, stderr); err != nil {
				failed = append(failed, p+"/"+path.Destination)
			}
		}
	}
	if len(failed) > 0 {
		_, _ = fmt.Fprintf(stderr, "Failed benchmarks: %s\n", strings.Join(failed, " "))
		return 1
	}
	w.Printf("Each result measures one interface. Use bench --full for simultaneous per-port throughput.\n")
	return 0
}

// benchPath is one discovered fabric path (iface, bound source, destination).
type benchPath struct {
	Iface       string
	Source      string
	Destination string
}

// benchPathsPlan mirrors bench_paths: shared IPv4 subnet discovery between
// local and remote inventories fetched over the peer transport. An
// unreachable peer yields no paths (never a self-comparison).
func benchPathsPlan(r runner, peer, inventory string) []benchPath {
	remote, _, code, err := r.localRun("ssh", benchSSHArgs(peerUser(), peer, "ip -j -4 addr show"), nil, nil)
	if err != nil || code != 0 || remote == "" {
		return nil
	}
	return benchPathsFromInventory(inventory, remote)
}

// benchPathsFromInventory computes shared-subnet paths from two JSON
// inventory blobs (local, remote): intersect IPv4 networks by prefix,
// emit iface/source/destination.
func benchPathsFromInventory(local, remote string) []benchPath {
	type ipNetwork struct {
		Ifaces  []string
		Address string
	}
	parse := func(data string) map[string]ipNetwork {
		var entries []ipv4InventoryDevice
		_ = json.Unmarshal([]byte(data), &entries)
		out := map[string]ipNetwork{}
		for _, e := range entries {
			for _, a := range e.Addresses {
				ip := net.ParseIP(a.Local)
				if ip == nil {
					continue
				}
				ip4 := ip.To4()
				if ip4 == nil {
					continue
				}
				var key string
				if a.PrefixLen >= 0 && a.PrefixLen <= 32 {
					key = net.IP(ip4.Mask(net.CIDRMask(a.PrefixLen, 32))).String() + "/" + fmt.Sprint(a.PrefixLen)
				} else {
					key = fmt.Sprintf("%d.%d.%d", ip4[0], ip4[1], ip4[2])
				}
				existing := out[key]
				existing.Ifaces = append(existing.Ifaces, e.Name)
				existing.Address = a.Local
				out[key] = existing
			}
		}
		return out
	}
	l := parse(local)
	r := parse(remote)
	var keys []string
	for k := range l {
		if _, ok := r[k]; ok {
			keys = append(keys, k)
		}
	}
	for i := 0; i < len(keys); i++ {
		for j := i + 1; j < len(keys); j++ {
			if keys[j] < keys[i] {
				keys[i], keys[j] = keys[j], keys[i]
			}
		}
	}
	var out []benchPath
	for _, k := range keys {
		iface := l[k].Ifaces[0]
		src, dst := l[k].Address, r[k].Address
		if src == dst {
			continue
		}
		out = append(out, benchPath{Iface: iface, Source: src, Destination: dst})
	}
	return out
}

// benchPeerReport measures one fabric index via bench_peer report mode.
func benchPeerReport(r runner, peer, index string, w *printer, stderr io.Writer) error {
	hosts := hostsFile()
	dst := hostsIP(hosts, peer+"-cx"+index)
	if !ipv4Pattern.MatchString(dst) {
		_, _ = fmt.Fprintf(stderr, "Missing/invalid fabric endpoint: %s/cx%s\n", peer, index)
		return fmt.Errorf("missing endpoint %s/cx%s", peer, index)
	}
	source := ""
	if fabric.DirectFabric(fabricLayout()) {
		address, parseErr := netip.ParseAddr(dst)
		route, link, err := routeOutput(r, address, netip.Addr{})
		if parseErr != nil || err != nil || route.ViaGateway || !route.PreferredSource.Is4() || !roceUpFor(link) {
			_, _ = fmt.Fprintf(stderr, "%s/cx%s has no direct route on an active RoCE interface\n", peer, index)
			return fmt.Errorf("no direct route %s/cx%s", peer, index)
		}
		source = route.PreferredSource.String()
	}
	link := "cx" + index
	w.Printf("%s, subnet via %s (%s)\n", peer, link, dst)
	cfg := benchCfgForPeer(peer)
	return benchTransfer(r, transferSpec{
		source: source, destination: dst, mode: "", duration: 10, output: "report",
		serverHost: cfg.target, serverUser: cfg.user,
		clientHost: "",
	}, w, stderr)
}

// benchCfgForPeer resolves the bench SSH destination for one peer.
func benchCfgForPeer(peer string) benchCfg {
	target := stateGet("mtu_lan_" + peer)
	if target == "" {
		target = benchPeerTarget(peer)
	}
	host := target
	if ip := hostsIP(hostsFile(), target); ip != "" {
		host = ip
	}
	return benchCfg{target: host, user: peerUser()}
}

// benchPeerTarget resolves a peer name to its SSH-visible target.
func benchPeerTarget(peer string) string {
	return clusterTransferHost(peer, hostsFile(), fabric.DirectFabric(fabricLayout()))
}

// benchParseReport wraps bench.ParseReport.
func benchParseReport(data []byte, duration int) (bench.Report, error) {
	return bench.ParseReport(data, duration)
}

// benchParseFull wraps bench.ParseFull.
func benchParseFull(data []byte, duration int, localHost, remoteHost string) (bench.Score, error) {
	return bench.ParseFull(data, duration, localHost, remoteHost)
}

// benchAggregateForward wraps bench.AggregateForward.
func benchAggregateForward(trials [][]float64, paths []string) (bench.ForwardMeans, error) {
	return bench.AggregateForward(trials, paths)
}

// benchSelectWinner wraps bench.SelectWinner.
func benchSelectWinner(results []bench.CandidateResult) (bench.Winner, error) {
	return bench.SelectWinner(results)
}

// sortBenchPaths sorts paths deterministically for results listing; sweep order
// itself stays in enumeration order (see bench.PlanSweep.Steps).

// isBenchPeer reports pattern membership.
func isBenchPeer(p string) bool { return benchPeerPattern.MatchString(p) }

// bytesWriter is a tiny capture helper for tests that need exact bytes.
