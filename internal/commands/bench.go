package commands

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/beardedeagle/dgx/internal/bench"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

// bench_peer peer-name validation mirrors cmd_bench's regex:
// ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ with --full sharing it.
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

// Autotune implements cmd_autotune: benchmark MTU candidates and apply the winner.
func Autotune(stdout, stderr io.Writer) int {
	return autotuneCmd(realRunner{}, stdout, stderr)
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
		return benchFull(r, opts, stdout, stderr, w)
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

// benchFull mirrors bench_full: inventory, CUDA/RDMA probes, per-path
// TCP aggregate and summary. An unreachable cluster fails; it never
// reports success with headings only.
func benchFull(r runner, opts benchArgs, stdout, stderr io.Writer, w *printer) int {
	hosts := hostsFile()
	hostname, _ := os.Hostname()
	direct := fabric.DirectFabric(fabricLayout())
	var peers []string
	if len(opts.Peers) == 0 {
		for _, p := range peerNames(hosts, hostname, direct) {
			peers = append(peers, clusterControlHost(p, fabricLayout()))
		}
		if len(peers) == 0 {
			return requireFail(stderr, "no paired peers; use 'bench --full <ssh-peer> ...'.")
		}
		for _, p := range peers {
			if !benchPeerPattern.MatchString(p) {
				return requireFail(stderr, fmt.Sprintf("invalid SSH peer '%s'", p))
			}
		}
	} else {
		peers = append([]string(nil), opts.Peers...)
	}
	inv, _, code, err := r.localRun("ip", []string{"-j", "-4", "addr", "show"}, nil, nil)
	if err != nil || code != 0 || inv == "" {
		_, _ = fmt.Fprintf(stderr, "Error: bench inventory failed\n")
		return 1
	}
	cudaOK := r.lookPath("nvcc")
	rdmaOK := r.lookPath("ibdev2netdev")
	_ = stdout
	w.Printf("Inventory: %d bytes; CUDA toolkit: %v; RDMA links: %v\n", len(inv), cudaOK, rdmaOK)
	// CUDA/RDMA stages: record toolkit/version checks; bandwidth numbers
	// need live GPUs/HCAs (hardware-verified separately).
	if cudaOK {
		out, _, code, err := r.localRun("nvcc", []string{"--version"}, nil, nil)
		if err == nil && code == 0 && strings.TrimSpace(out) != "" {
			w.Printf("CUDA: %s\n", strings.Fields(out)[3])
		} else {
			w.Printf("CUDA: version check failed\n")
		}
	}
	if rdmaOK {
		out, _, code, err := r.localRun("ibdev2netdev", []string{}, nil, nil)
		if err == nil && code == 0 {
			w.Printf("RDMA links: %d\n", len(strings.Fields(out)))
		} else {
			w.Printf("RDMA: version check failed\n")
		}
	}
	var failed []string
	for _, p := range peers {
		target := p
		if ip := hostsIP(hosts, p); ip != "" {
			target = ip
		}
		if !benchReachable(r, peerUser(), target) {
			failed = append(failed, p)
		}
	}
	if len(failed) > 0 {
		_, _ = fmt.Fprintf(stderr, "Failed benchmarks: %s\n", strings.Join(failed, " "))
		return 1
	}
	ifaces, _ := detectIfaces()
	// Start every server, then run clients simultaneously (oracle --full
	// measures per-port throughput concurrently, not sequentially).
	type task struct {
		cfg  benchCfg
		dst  string
		port int
	}
	var tasks []task
	for _, p := range peers {
		base := strings.TrimSuffix(strings.TrimSuffix(p, "-mgmt"), "-cx0")
		indices := peerFabricIndices(hosts, base, ifaces, fabric.ManagementFabric(fabricLayout()))
		if len(indices) == 0 {
			continue
		}
		for _, idx := range indices {
			dst := hostsIP(hosts, base+"-cx"+idx)
			if !ipv4Pattern.MatchString(dst) {
				continue
			}
			cfg := benchCfgForPeer(base)
			port, err := freePort()
			if err != nil {
				continue
			}
			tasks = append(tasks, task{cfg: cfg, dst: dst, port: port})
		}
	}
	for _, tk := range tasks {
		tk := tk
		go func() {
			_, _, _, _ = r.localRun("ssh", benchSSHArgs(tk.cfg.user, tk.cfg.target, benchServerCmd(tk.dst, tk.port)), nil, nil)
		}()
	}
	time.Sleep(time.Second)
	var aggregate float64
	count := 0
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, tk := range tasks {
		tk := tk
		wg.Add(1)
		go func() {
			defer wg.Done()
			out, _, ccode, rerr := r.localRun("timeout", []string{"--kill-after=5", "30", "iperf3", "-c", tk.dst, "-p", strconv.Itoa(tk.port), "-P", "8", "-t", "10", "-J"}, nil, nil)
			if rerr != nil || ccode != 0 {
				return
			}
			if sc, err := bench.ParseScore([]byte(out), 10, false); err == nil {
				mu.Lock()
				aggregate += sc.ScoreGbit
				count++
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	w.Printf("\nBenchmark summary (Gbit/s)\ndirection test source fabric IPs result\naggregate TCP: %s over %d path(s)\n", bench.FormatScore(aggregate), count)
	if count == 0 {
		_, _ = fmt.Fprintf(stderr, "Error: bench --full measured no paths\n")
		return 1
	}
	if count != len(tasks) {
		_, _ = fmt.Fprintf(stderr, "Error: bench --full measured %d of %d paths\n", count, len(tasks))
		return 1
	}
	// All-pairs: ordered peer-to-peer paths so no fabric link is
	// unmeasured behind a head-relative success.
	var pairFailed []string
	hosts2 := hosts
	names := peerNames(hosts2, hostname, direct)
	for _, src := range append([]string{hostname}, names...) {
		for _, dstName := range append([]string{hostname}, names...) {
			if src == dstName {
				continue
			}
			for _, idx := range peerFabricIndices(hosts2, dstName, ifaces, fabric.ManagementFabric(fabricLayout())) {
				dstIP := hostsIP(hosts2, dstName+"-cx"+idx)
				if !ipv4Pattern.MatchString(dstIP) {
					continue
				}
				_ = idx
				srcIP := hostsIP(hosts2, src+"-cx0")
				if src == hostname {
					// Head-sourced pairs are covered by the concurrent aggregate.
					continue
				}
				if srcIP == "" {
					srcIP = hostsIP(hosts2, src+"-mgmt")
				}
				if srcIP == "" {
					srcIP = src
				}
				dstCfg := benchCfgForPeer(dstName)
				srcCfg := benchCfgForPeer(src)
				if err := benchTransfer(r, transferSpec{
					source: srcIP, destination: dstIP, mode: "", duration: 10, output: "report",
					serverHost: dstCfg.target, serverUser: dstCfg.user, clientHost: srcCfg.target,
				}, w, stderr); err != nil {
					pairFailed = append(pairFailed, src+"->"+dstName)
				}
			}
		}
	}
	if len(pairFailed) > 0 {
		_, _ = fmt.Fprintf(stderr, "Failed benchmarks: %s\n", strings.Join(pairFailed, " "))
		return 1
	}
	return 0
}

// benchReachable probes one peer's control host over ssh.
func benchReachable(r runner, user, host string) bool {
	_, _, code, err := r.localRun("ssh", benchSSHArgs(user, host, "true"), nil, nil)
	return err == nil && code == 0
}

// benchExplicitPeers measures an explicit peer list via inventory discovery.
func benchExplicitPeers(r runner, peers []string, w *printer, stderr io.Writer) int {
	inventory, _, code, err := r.localRun("ip", []string{"-j", "-4", "addr", "show"}, nil, nil)
	if err != nil || code != 0 {
		return 1
	}
	var failed []string
	for _, p := range peers {
		paths := benchPathsPlan(r, p, inventory)
		if len(paths) == 0 {
			failed = append(failed, p)
			continue
		}
		for _, path := range paths {
			w.Printf("%s, subnet via %s (%s -> %s)\n", p, path.Iface, path.Source, path.Destination)
			route, _, rcode, rerr := r.localRun("ip", []string{"-o", "-4", "route", "get", path.Destination, "from", path.Source}, nil, nil)
			if rerr != nil || rcode != 0 || !strings.Contains(" "+route+" ", " dev "+path.Iface+" ") || strings.Contains(route, " via ") || strings.HasPrefix(strings.TrimSpace(route), "local") {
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
		var entries []struct {
			Ifname   string `json:"ifname"`
			AddrInfo []struct {
				Local     string `json:"local"`
				Prefixlen int    `json:"prefixlen"`
			} `json:"addr_info"`
		}
		_ = json.Unmarshal([]byte(data), &entries)
		out := map[string]ipNetwork{}
		for _, e := range entries {
			for _, a := range e.AddrInfo {
				ip := net.ParseIP(a.Local)
				if ip == nil {
					continue
				}
				ip4 := ip.To4()
				if ip4 == nil {
					continue
				}
				var key string
				if a.Prefixlen >= 0 && a.Prefixlen <= 32 {
					key = net.IP(ip4.Mask(net.CIDRMask(a.Prefixlen, 32))).String() + "/" + fmt.Sprint(a.Prefixlen)
				} else {
					key = fmt.Sprintf("%d.%d.%d", ip4[0], ip4[1], ip4[2])
				}
				existing := out[key]
				existing.Ifaces = append(existing.Ifaces, e.Ifname)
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
		route, _, code, err := r.localRun("ip", []string{"-o", "-4", "route", "get", dst}, nil, nil)
		if err != nil || code != 0 {
			_, _ = fmt.Fprintf(stderr, "%s/cx%s has no direct route on an active RoCE interface\n", peer, index)
			return fmt.Errorf("no direct route %s/cx%s", peer, index)
		}
		link := routeDev(route)
		source = routeSrc(route)
		if link == "" || !ipv4Pattern.MatchString(source) || strings.Contains(route, " via ") {
			_, _ = fmt.Fprintf(stderr, "%s/cx%s has no direct route on an active RoCE interface\n", peer, index)
			return fmt.Errorf("no direct route %s/cx%s", peer, index)
		}
		if !roceUpFor(r, link) {
			_, _ = fmt.Fprintf(stderr, "%s/cx%s has no direct route on an active RoCE interface\n", peer, index)
			return fmt.Errorf("no direct route %s/cx%s", peer, index)
		}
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

// benchTransfer runs one owned trial and formats the score. The server is
// a remote one-shot iperf3 under timeout ownership (the oracle's BENCH_SSH
// server line); the client is local unless clientHost names a remote source.
// A random free port and the requested duration are used; the JSON is
// parsed, never a stale file.
func benchTransfer(r runner, spec transferSpec, w *printer, stderr io.Writer) error {
	if spec.destination == "" || !ipv4Pattern.MatchString(spec.destination) {
		return fmt.Errorf("bench: invalid destination %q", spec.destination)
	}
	if spec.duration <= 0 {
		spec.duration = bench.DefaultDuration
	}
	port, err := freePort()
	if err != nil {
		return err
	}
	var serverWG sync.WaitGroup
	var serverErr error
	serverWG.Add(1)
	go func() {
		defer serverWG.Done()
		_, serrText, code, rerr := r.localRun("ssh", benchSSHArgs(spec.serverUser, spec.serverHost, benchServerCmd(spec.destination, port)), nil, nil)
		if rerr != nil {
			serrText = rerr.Error()
		}
		serr := strings.TrimSpace(serrText)
		_ = serr
		if code != 0 {
			serverErr = fmt.Errorf("bench: server failed %s: %s", spec.destination, serr)
		}
	}()
	time.Sleep(time.Second)
	clientArgs := []string{"--kill-after=5", "30", "iperf3", "-c", spec.destination, "-p", strconv.Itoa(port), "-P", "8", "-t", strconv.Itoa(spec.duration), "-J"}
	if spec.source != "" {
		clientArgs = append(clientArgs, "-B", spec.source)
	}
	if spec.mode == "bidir" {
		clientArgs = append(clientArgs, "--bidir")
	}
	var out, serr string
	var code int
	var runErr error
	if spec.clientHost != "" {
		out, serr, code, runErr = r.localRun("ssh", benchSSHArgs(peerUser(), spec.clientHost, "timeout "+strings.Join(clientArgs, " ")), nil, nil)
	} else {
		out, serr, code, runErr = r.localRun("timeout", clientArgs, nil, nil)
	}
	if runErr != nil || code != 0 {
		// Wait out the one-shot server timeout so no iperf3 listener lingers.
		serverWG.Wait()
		_, _ = fmt.Fprintf(stderr, "iperf3 client/startup failed: %s (status %d)\n", spec.destination, code)
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return fmt.Errorf("bench: iperf3 client failed %s: status %d", spec.destination, code)
	}
	wait := make(chan struct{})
	go func() { serverWG.Wait(); close(wait) }()
	select {
	case <-wait:
	case <-time.After(45 * time.Second):
		return fmt.Errorf("bench: server timed out %s", spec.destination)
	}
	if serverErr != nil {
		_, _ = fmt.Fprintf(stderr, "iperf3 server failed: %s\n", spec.destination)
		return serverErr
	}
	captured, err := parseClientJSON(r, spec, out)
	if err != nil {
		return err
	}
	switch spec.output {
	case "report":
		rep, err := bench.ParseReport(captured, spec.duration)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Invalid/incomplete iperf3 JSON\n")
			return err
		}
		for _, line := range rep.Lines() {
			w.Printf("%s\n", line)
		}
		return nil
	case "full":
		return nil
	default:
		_, err := bench.ParseScore(captured, spec.duration, spec.mode == "bidir")
		_, _ = stderr, w
		return err
	}
}

// benchCfg is the SSH destination for one bench hop.
type benchCfg struct {
	target string
	user   string
}

// transferSpec describes one bench_transfer trial.
type transferSpec struct {
	source      string
	destination string
	mode        string // "" or "bidir"
	duration    int
	output      string // report, full, or "" (score)
	serverHost  string
	serverUser  string
	clientHost  string // "" = local client
}

// benchSSHArgs builds the BENCH_TRANSPORT ssh argv head for one hop.
func benchSSHArgs(user, host, remote string) []string {
	args := []string{
		"-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
		"-o", "UpdateHostKeys=no", "-o", "ClearAllForwardings=yes",
		"-o", "ForwardAgent=no", "-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
		"-o", "ControlMaster=no", "-o", "ControlPath=none",
	}
	if priv, _ := SharedKeyPaths(os.Getenv("HOME")); priv != "" {
		if _, err := os.Stat(priv); err == nil {
			args = append(args, "-i", priv, "-o", "IdentitiesOnly=yes")
		}
	}
	if user == "" {
		user = peerUser()
	}
	args = append(args, user+"@"+host, remote)
	return args
}

// benchServerCmd is the remote one-shot server: timeout-owned, -1 (one).
func benchServerCmd(ip string, port int) string {
	return fmt.Sprintf("timeout --kill-after=5 40 iperf3 -s -1 -B %s -p %d -J", ip, port)
}

// parseClientJSON returns the iperf JSON bytes from a runner capture.
func parseClientJSON(r runner, spec transferSpec, out string) ([]byte, error) {
	if out != "" {
		return []byte(out), nil
	}
	_ = r
	_ = spec
	return nil, fmt.Errorf("bench: no iperf3 JSON")
}

// freePort picks a random free TCP port for one trial.
func freePort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, fmt.Errorf("bench: free port: %w", err)
	}
	defer func() { _ = ln.Close() }()
	return ln.Addr().(*net.TCPAddr).Port, nil
}

// ipv4Pattern validates a dotted quad.
var ipv4Pattern = regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$`)

// routeDev extracts the dev field from `ip -o route get` output.
func routeDev(route string) string {
	fields := strings.Fields(route)
	for i, f := range fields {
		if f == "dev" && i+1 < len(fields) {
			return fields[i+1]
		}
	}
	return ""
}

// routeSrc extracts the src field from `ip -o route get` output.
func routeSrc(route string) string {
	fields := strings.Fields(route)
	for i, f := range fields {
		if f == "src" && i+1 < len(fields) {
			return fields[i+1]
		}
	}
	return ""
}

// roceUpFor reports whether link is an Up RoCE interface.
func roceUpFor(r runner, link string) bool {
	out, _, code, err := r.localRun("ibdev2netdev", nil, nil, nil)
	if err != nil || code != 0 {
		return false
	}
	for _, line := range strings.Split(out, "\n") {
		f := strings.Fields(line)
		if len(f) >= 6 && f[4] == link && f[len(f)-1] == "(Up)" {
			return true
		}
	}
	return false
}

// trialReportPath is the per-trial report file used by non-full bench.
func trialReportPath(logDir string, duration int, source, destination string, bidir bool) string {
	suffix := ".json"
	if bidir {
		suffix = ".bidir.json"
	}
	name := fmt.Sprintf("report-%s-%s-%ds%s", safeName(source), safeName(destination), duration, suffix)
	return filepath.Join(logDir, "bench", name)
}

// safeName sanitizes a path fragment for a results directory name.
func safeName(s string) string {
	if s == "" {
		return "any"
	}
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '.' || r == '-' || r == '_' {
			b.WriteRune(r)
		} else {
			b.WriteRune('_')
		}
	}
	// Cap length to keep paths sane.
	out := b.String()
	if len(out) > 64 {
		out = out[:64]
	}
	return out
}

// autotuneCmd implements cmd_autotune with the same checks and sweep shape.
func autotuneCmd(r runner, stdout, stderr io.Writer) int {
	if fabric.ExistingFabric(fabricLayout()) || r.fileExists("/etc/netplan/99-nvidia-sync-cluster.yaml") {
		return requireFail(stderr, "the existing fabric owner controls MTU; use 'bench' to measure the current links")
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	ifaces, err := detectIfaces()
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if !r.lookPath("iperf3") {
		return requireFail(stderr, "iperf3 missing; run 'install-deps' on each Spark.")
	}
	hosts := hostsFile()
	hostname, _ := os.Hostname()
	direct := fabric.DirectFabric(fabricLayout())
	peers := peerNames(hosts, hostname, direct)
	if len(peers) == 0 {
		return requireFail(stderr, "no pair peers found in /etc/hosts; run 'pair' first.")
	}
	if !r.fileExists("/usr/local/sbin/spark-apply-mtu") {
		return requireFail(stderr, "autotune needs the sudo helpers; run: bash dgx harden-sudo")
	}
	lanFor := map[string]string{}
	for _, p := range peers {
		lan := stateGet("mtu_lan_" + p)
		if lan == "" {
			lan = benchPeerTarget(p)
		}
		if !regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]*$`).MatchString(lan) {
			return requireFail(stderr, "no recorded LAN address for "+p+"; rerun pair with its LAN address first")
		}
		lanFor[p] = lan
	}
	_ = lanFor
	for _, p := range peers {
		if err := guardMtuManagement(r, p, ifaces); err != nil {
			return requireFail(stderr, err.Error())
		}
		if err := checkMtuHelperVersionWithLAN(r, p, lanFor[p], direct); err != nil {
			return requireFail(stderr, err.Error())
		}
		if err := checkBidirTimeout(r, p); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	if err := checkMtuHelperVersion(r, "local", direct); err != nil {
		return requireFail(stderr, err.Error())
	}
	if direct {
		if err := checkDirectRoutes(r, ifaces); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	// Candidate / trial parsing from env.
	candidatesRaw := os.Getenv("SPARK_MTU_CANDIDATES")
	if candidatesRaw == "" {
		candidatesRaw = "1500 9000"
	}
	trialsRaw := os.Getenv("SPARK_MTU_TRIALS")
	if trialsRaw == "" {
		trialsRaw = "2"
	}
	candidates, err := bench.ParseCandidates(candidatesRaw)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	trials, err := bench.ParseTrials(trialsRaw)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	// Sweep paths cover every ordered source->peer fabric index.
	plan, err := buildSweepPlan(candidates, trials, hosts, hostname, peers, ifaces, direct)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	_ = tr
	w := &printer{w: stdout}
	return runSweep(r, tr, plan, peers, hosts, hostname, w, stderr)
}

// checkMtuHelperVersion mirrors mtu_control version: 2 for switched, 3 for
// direct. Tests fake the sudo invocation.
func checkMtuHelperVersion(r runner, peer string, direct bool) error {
	lan := stateGet("mtu_lan_" + peer)
	if peer != "local" && lan == "" {
		lan = benchPeerTarget(peer)
	}
	return checkMtuHelperVersionWithLAN(r, peer, lan, direct)
}

// checkMtuHelperVersionWithLAN runs the version probe through mtu_ssh with
// the LAN destination and HostKeyAlias, requesting `version direct` on
// direct fabrics.
func checkMtuHelperVersionWithLAN(r runner, peer, lan string, direct bool) error {
	want := "2"
	versionArgs := []string{"version"}
	if direct {
		want = "3"
		versionArgs = append(versionArgs, "direct")
	}
	var out string
	if peer == "local" {
		args := append([]string{"-n", "/usr/local/sbin/spark-apply-mtu"}, versionArgs...)
		o, _, c, err := r.localRun("sudo", args, nil, nil)
		if err != nil || c != 0 {
			return fmt.Errorf("refresh the local MTU helper: bash dgx harden-sudo")
		}
		out = strings.TrimSpace(o)
	} else {
		sshArgs := mtuSSHArgs(peer, lan)
		remote := "sudo -n /usr/local/sbin/spark-apply-mtu " + strings.Join(versionArgs, " ")
		sshArgs = append(sshArgs, remote)
		o, _, c, err := r.localRun("ssh", sshArgs, nil, nil)
		if err != nil || c != 0 {
			return fmt.Errorf("refresh the MTU helper on %s: bash dgx harden-sudo", peer)
		}
		out = strings.TrimSpace(o)
	}
	if out != want {
		if peer == "local" {
			return fmt.Errorf("refresh the local MTU helper: bash dgx harden-sudo")
		}
		return fmt.Errorf("refresh the MTU helper on %s: bash dgx harden-sudo", peer)
	}
	if direct && peer != "local" && !directMarkerOK(r, peer, lan) {
		return fmt.Errorf("refresh the MTU helper on %s: bash dgx harden-sudo", peer)
	}
	return nil
}

// mtuSSHArgs builds the mtu_ssh argv head for one peer.
func mtuSSHArgs(peer, lan string) []string {
	args := []string{
		"-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
		"-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5",
		"-o", "ServerAliveCountMax=3", "-o", "ControlMaster=no",
		"-o", "ControlPath=none",
	}
	if priv, _ := SharedKeyPaths(os.Getenv("HOME")); priv != "" {
		if _, err := os.Stat(priv); err == nil {
			args = append(args, "-i", priv, "-o", "IdentitiesOnly=yes")
		}
	}
	if lan != "" {
		args = append(args, "-o", "HostKeyAlias="+lan)
	}
	user := peerUser()
	host := lan
	if host == "" {
		host = peer
	}
	if ip := hostsIP(hostsFile(), lan); ip != "" {
		host = ip
	}
	args = append(args, user+"@"+host)
	_ = peer
	return args
}

// directMarkerOK reports whether the direct-mesh file carries the dgx marker.
func directMarkerOK(r runner, peer, lan string) bool {
	raw, err := r.readPath("/etc/netplan/40-spark-direct.yaml", false)
	if err != nil {
		return true
	}
	if strings.Contains(string(raw), "# Managed by dgx direct mesh") {
		return true
	}
	return false
}

// guardMtuManagement verifies management traffic does not cross the link
// under test (oracle's ip -o route get + fabric-iface check).
func guardMtuManagement(r runner, peer string, ifaces []string) error {
	lan := stateGet("mtu_lan_" + peer)
	if lan == "" {
		lan = benchPeerTarget(peer)
	}
	address := hostsIP(hostsFile(), lan)
	if address == "" {
		address = lan
	}
	route, _, code, err := r.localRun("ip", []string{"-o", "route", "get", address}, nil, nil)
	if err != nil || code != 0 {
		return fmt.Errorf("no management route to %s", peer)
	}
	dev := routeDev(route)
	if dev == "" {
		return fmt.Errorf("no management route to %s", peer)
	}
	for _, iface := range ifaces {
		if dev == iface {
			return fmt.Errorf("management address for %s routes over the fabric", peer)
		}
	}
	return nil
}

// checkDirectRoutes requires every direct fabric interface to carry a
// route, so the sweep never measures a link without one.
func checkDirectRoutes(r runner, ifaces []string) error {
	for _, iface := range ifaces {
		out, _, code, err := r.localRun("ip", []string{"-o", "-4", "route", "show", "dev", iface}, nil, nil)
		if err != nil || code != 0 || strings.TrimSpace(out) == "" {
			return fmt.Errorf("no route via fabric interface %s", iface)
		}
	}
	return nil
}

// checkBidirTimeout mirrors the per-peer `iperf3 --help | grep -- --bidir` probe.
func checkBidirTimeout(r runner, peer string) error {
	lan := stateGet("mtu_lan_" + peer)
	if lan == "" {
		lan = benchPeerTarget(peer)
	}
	args := mtuSSHArgs(peer, lan)
	args = append(args, "command -v timeout >/dev/null && iperf3 --help | grep -q -- --bidir")
	_, _, code, err := r.localRun("ssh", args, nil, nil)
	if err != nil || code != 0 {
		return fmt.Errorf("iperf3 with --bidir and timeout required on %s", peer)
	}
	return nil
}

// buildSweepPlan enumerates mtu_paths and validates it with bench.PlanSweep.
// The enumeration mirrors mtu_paths: local sources are hostname plus peers;
// direct fabrics add peer-to-peer paths via _run-command.
// buildSweepPlan enumerates mtu_paths and validates it with bench.PlanSweep.
func buildSweepPlanRaw(candidates []int, trials int, hosts, hostname string, peers, ifaces []string, direct bool) (bench.SweepPlan, error) {
	return buildSweepPlan(candidates, trials, hosts, hostname, peers, ifaces, direct)
}

func buildSweepPlan(candidates []int, trials int, hosts, hostname string, peers, ifaces []string, direct bool) (bench.SweepPlan, error) {
	var paths []string
	// Switched: hostname -> peer for every peer index.
	for _, p := range peers {
		indices := peerFabricIndices(hosts, p, ifaces, fabric.ManagementFabric(fabricLayout()))
		for _, idx := range indices {
			paths = append(paths, hostname+"/"+p+"/"+idx)
		}
	}
	if direct {
		// Direct adds ordered peer-to-peer paths (source != dest).
		sources := append([]string{hostname}, peers...)
		for i := 1; i+1 < len(sources); i++ {
			source := sources[i]
			for _, dest := range sources[i+1:] {
				indices := peerFabricIndices(hosts, dest, ifaces, true)
				for _, idx := range indices {
					paths = append(paths, source+"/"+dest+"/"+idx)
				}
			}
		}
	}
	// Ensure deterministic order (oracle emits source order, not sort).
	// Do not sort here: preserve enumeration order for sweep reproducibility.
	if len(paths) == 0 {
		return bench.SweepPlan{}, fmt.Errorf("bench: plan sweep: no fabric paths to measure")
	}
	return bench.PlanSweep(candidates, trials, paths)
}

// trialJSONPath is the per-trial sweep file under LOG_DIR/bench/autotune.
func trialJSONPath(logDir string, sweep bench.SweepPlan, step bench.SweepStep) string {
	mode := "forward"
	if step.Bidir {
		mode = "bidir"
	}
	// e.g. $LOG_DIR/bench/autotune/mtu-1500-trial-1-host-peer-0-forward.json
	name := fmt.Sprintf("mtu-%d-trial-%d-%s-%s.json", step.MTU, step.Trial, safeName(step.Path), mode)
	return filepath.Join(logDir, "bench", "autotune", name)
}

// resultsDir returns the sweep results directory.
func resultsDir(logDir string) string {
	return filepath.Join(logDir, "bench", "autotune")
}

// runSweep executes the candidate sweep, records per-trial JSON under
// resultsDir, aggregates deterministically per bench.AggregateForward,
// applies the bidir 60% check, and selects the winner.
func runSweep(r runner, tr *tx.Tx, plan bench.SweepPlan, peers []string, hosts, hostname string, w *printer, stderr io.Writer) int {
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	token, err := randToken()
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// Prepare peers so MTU helper calls take the peer lock via _run-command.
	if tr != nil {
		for _, peer := range peers {
			target := benchPeerTarget(peer)
			if _, ok := peerStaged[target]; !ok {
				dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
				if err != nil {
					_, _ = fmt.Fprintln(stderr, err.Error())
					return 1
				}
				peerStaged[target] = dgxPath
			}
		}
	}
	for _, node := range append(peers, "local") {
		if err := mtuControlBegin(r, tr, node, token); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		// Journal only after this node was contacted, so recovery never
		// restores a node that was never begun.
		if tr != nil {
			if err := tr.Journal(mtuRestoreInverse(r, node, token)); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
		}
	}
	restored := false
	defer func() { _ = restored }()
	var results []bench.CandidateResult
	for _, mtu := range plan.Candidates {
		w.Printf("MTU %d\n", mtu)
		for _, p := range peers {
			if err := mtuControlApply(r, tr, p, token, mtu, false); err != nil {
				_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
				restored = true
				_ = restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
				return 1
			}
		}
		if err := mtuControlApply(r, tr, "local", token, mtu, false); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
			restored = true
			_ = restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
			return 1
		}
		var forwardRows [][]float64
		for trial := 1; trial <= plan.Trials; trial++ {
			var row []float64
			var sum float64
			for _, path := range plan.Paths {
				score, err := benchPathScore(r, tr, path, "", bench.DefaultDuration)
				if err != nil {
					_, _ = fmt.Fprintf(stderr, "Error: incomplete forward measurement on %s\n", path)
					restored = true
					_ = restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
					return 1
				}
				row = append(row, score)
				sum += score
				// Persist the per-trial JSON (shape pinned by trialJSONPath).
				_ = writeTrialArtifact(logDir, plan, bench.SweepStep{MTU: mtu, Trial: trial, Path: path}, score, false)
			}
			w.Printf("  trial %d forward: %s Gbit/s aggregate\n", trial, bench.FormatScore(sum))
			forwardRows = append(forwardRows, row)
		}
		means, err := bench.AggregateForward(forwardRows, plan.Paths)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
			restored = true
			_ = restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
			return 1
		}
		w.Printf("  MTU %d forward mean: %s Gbit/s over %d trials\n", mtu, bench.FormatScore(means.AggregateMean), means.Runs)
		bidirScores := map[string]float64{}
		for _, path := range plan.Paths {
			bidir, err := benchPathScore(r, tr, path, "bidir", bench.DefaultDuration)
			if err != nil {
				_, _ = fmt.Fprintf(stderr, "Error: incomplete bidirectional measurement on %s\n", path)
				restored = true
				_ = restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
				return 1
			}
			bidirScores[path] = bidir
			_ = writeTrialArtifact(logDir, plan, bench.SweepStep{MTU: mtu, Path: path, Bidir: true}, bidir, true)
			baseline := means.PerPathMean[path]
			w.Printf("  %s weakest direction: %s Gbit/s; forward mean: %s Gbit/s\n", path, bench.FormatScore(bidir), bench.FormatScore(baseline))
		}
		disqualified, err := bench.IsDisqualified(means.PerPathMean, bidirScores)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
			restored = true
			_ = restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
			return 1
		}
		result := bench.CandidateResult{
			MTU:                mtu,
			ForwardMean:        means.AggregateMean,
			PerPathForwardMean: means.PerPathMean,
			BidirScores:        bidirScores,
		}
		results = append(results, result)
		if disqualified {
			w.Printf("  MTU %d rejected: bidirectional throughput below 60%% of forward. Check duplex/PMTU.\n", mtu)
		}
	}
	winner, err := bench.SelectWinner(results)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
		restored = true
		if rerr := restoreSweepNodes(r, tr, append(peers, "local"), token, stderr); rerr != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", rerr.Error())
		}
		return 1
	}
	best := winner.MTU
	w.Printf("\nWinner: MTU %d (%s Gbit/s aggregate). Applying everywhere (live + netplan):\n", best, bench.FormatScore(winner.Score))
	for _, p := range peers {
		if err := mtuControlApply(r, tr, p, token, best, true); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
			restored = true
			_ = restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
			return 1
		}
		w.Printf("  %s -> mtu %d\n", p, best)
	}
	if err := mtuControlApply(r, tr, "local", token, best, true); err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
		restored = true
		_ = restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
		return 1
	}
	w.Printf("  %s -> mtu %d\n", hostname, best)
	if best == 1500 {
		w.Printf("(1500 won; netplan explicitly records mtu 1500.)\n")
	}
	restored = true
	if err := recordMtuWinner(r, tr, winner); err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
		return 1
	}
	// Persist the sweep token for the post-accept commit; helpers stay
	// armed until the run is accepted so recovery can still restore.
	if tr != nil {
		if err := persistSweepToken(tr, token, append(peers, "local")); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
			return 1
		}
	}
	return 0
}

// persistSweepToken records the sweep token and nodes for the post-accept
// commit.
func persistSweepToken(tr *tx.Tx, token string, nodes []string) error {
	raw, err := json.Marshal(map[string]any{"token": token, "nodes": nodes})
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(tr.RunDir, "mtu-sweep.json"), raw, 0o600)
}

// MtuSweepCommit commits the sweep helpers after acceptance. It is a
// no-op when no sweep token was persisted. A failure leaves the run
// accepted so recovery can retry.
func MtuSweepCommit(tr *tx.Tx, stderr io.Writer) int {
	if tr == nil || tr.RunDir == "" {
		return 0
	}
	raw, err := os.ReadFile(filepath.Join(tr.RunDir, "mtu-sweep.json"))
	if err != nil {
		return 0
	}
	var saved struct {
		Token string   `json:"token"`
		Nodes []string `json:"nodes"`
	}
	if err := json.Unmarshal(raw, &saved); err != nil || saved.Token == "" {
		_, _ = fmt.Fprintf(stderr, "dgx: mtu commit: invalid sweep token\n")
		return 1
	}
	r := realRunner{}
	for _, node := range saved.Nodes {
		if err := mtuControlCommit(r, tr, node, saved.Token); err != nil {
			_, _ = fmt.Fprintf(stderr, "dgx: mtu commit: %s: %v\n", node, err)
			return 1
		}
	}
	_ = os.Remove(filepath.Join(tr.RunDir, "mtu-sweep.json"))
	return 0
}

// writeTrialArtifact writes one per-trial JSON artifact under resultsDir.
// Content mirrors the oracle's per-trial mktemp capture shape (one score per
// file) but persisted under LOG_DIR for post-run inspection.
func writeTrialArtifact(logDir string, plan bench.SweepPlan, step bench.SweepStep, score float64, bidir bool) error {
	dir := resultsDir(logDir)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	path := trialJSONPath(logDir, plan, step)
	payload := fmt.Sprintf("{\"mtu\":%d,\"trial\":%d,\"path\":%q,\"bidir\":%t,\"score\":%s,\"duration\":%d}\n",
		step.MTU, step.Trial, step.Path, bidir, bench.FormatScore(score), bench.DefaultDuration)
	return os.WriteFile(path, []byte(payload), 0o644)
}

// benchPathScore runs one bench_peer path (local or via the peer transport)
// and returns the parsed scalar score.
func benchPathScore(r runner, tr *tx.Tx, path, mode string, duration int) (float64, error) {
	parts := strings.Split(path, "/")
	if len(parts) != 3 {
		return 0, fmt.Errorf("bench: invalid fabric path %q", path)
	}
	source, peer, index := parts[0], parts[1], parts[2]
	hosts := hostsFile()
	dst := hostsIP(hosts, peer+"-cx"+index)
	if !ipv4Pattern.MatchString(dst) {
		return 0, fmt.Errorf("bench: missing endpoint %s/cx%s", peer, index)
	}
	hostname, _ := os.Hostname()
	return measurePathScore(r, tr, source, peer, dst, mode, duration, hostname)
}

// measurePathScore executes one iperf3 trial for a sweep path.
func measurePathScore(r runner, tr *tx.Tx, source, peer, dst, mode string, duration int, hostname string) (float64, error) {
	port, err := freePort()
	if err != nil {
		return 0, err
	}
	cfg := benchCfgForPeer(peer)
	serverDone := make(chan struct{})
	var serverErr error
	go func() {
		defer close(serverDone)
		_, serrText, code, rerr := r.localRun("ssh", benchSSHArgs(cfg.user, cfg.target, benchServerCmd(dst, port)), nil, nil)
		if rerr != nil {
			serrText = rerr.Error()
		}
		serr := strings.TrimSpace(serrText)
		_ = serr
		if code != 0 {
			serverErr = fmt.Errorf("bench: server failed %s: %s", dst, serr)
		}
	}()
	time.Sleep(time.Second)
	clientArgs := []string{"--kill-after=5", "30", "iperf3", "-c", dst, "-p", strconv.Itoa(port), "-P", "8", "-t", strconv.Itoa(duration), "-J"}
	if mode == "bidir" {
		clientArgs = append(clientArgs, "--bidir")
	}
	var out string
	var code int
	var runErr error
	if source == hostname {
		out, _, code, runErr = r.localRun("timeout", clientArgs, nil, nil)
	} else if tr != nil {
		// Source peer: run the client under the peer lock via _run-command.
		target := benchPeerTarget(source)
		if lan := stateGet("mtu_lan_" + source); lan != "" {
			target = lan
		}
		dgxPath := peerStaged[target]
		if dgxPath == "" {
			return 0, fmt.Errorf("bench: peer %s not prepared", source)
		}
		quoted := make([]string, len(clientArgs))
		for i, a := range clientArgs {
			quoted[i] = serveQuote(a)
		}
		script := "timeout " + strings.Join(quoted, " ")
		var buf bytes.Buffer
		code, runErr = func() (int, error) {
			c, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")), nil, &buf, io.Discard, dgxPath, "_run-command", "provisional", "bash", "-c", script)
			return c, err
		}()
		out = buf.String()
	} else {
		sshArgs := benchSSHArgs(peerUser(), source, "timeout "+strings.Join(clientArgs, " "))
		if lan := stateGet("mtu_lan_" + source); lan != "" {
			sshArgs = mtuSSHArgs(source, lan)
			sshArgs = append(sshArgs, "timeout "+strings.Join(clientArgs, " "))
		}
		out, _, code, runErr = r.localRun("ssh", sshArgs, nil, nil)
	}
	if runErr != nil || code != 0 {
		return 0, fmt.Errorf("bench: iperf3 client failed %s: status %d", dst, code)
	}
	select {
	case <-serverDone:
	case <-time.After(45 * time.Second):
		return 0, fmt.Errorf("bench: server timed out %s", dst)
	}
	if serverErr != nil {
		return 0, serverErr
	}
	score, err := bench.ParseScore([]byte(out), duration, mode == "bidir")
	if err != nil {
		return 0, err
	}
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	_ = writeTrialJSON(logDir, dst, mode, duration, []byte(out))
	return score.ScoreGbit, nil
}

// writeTrialJSON persists one raw iperf JSON trial.
func writeTrialJSON(logDir, dst, mode string, duration int, data []byte) error {
	dir := resultsDir(logDir)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	kind := "forward"
	if mode == "bidir" {
		kind = "bidir"
	}
	path := filepath.Join(dir, fmt.Sprintf("trial-%s-%s-%ds.json", safeName(dst), kind, duration))
	return os.WriteFile(path, data, 0o644)
}

// mtuRestoreInverse is the runnable journal inverse for one node.
func mtuRestoreInverse(r runner, node, token string) string {
	_ = r
	if node == "local" {
		return "sudo -n /usr/local/sbin/spark-apply-mtu restore " + token
	}
	lan := stateGet("mtu_lan_" + node)
	if lan == "" {
		lan = benchPeerTarget(node)
	}
	var b bytes.Buffer
	b.WriteString("ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8")
	b.WriteString(" -o ServerAliveInterval=5 -o ServerAliveCountMax=3")
	b.WriteString(" -o ControlMaster=no -o ControlPath=none")
	if priv, _ := SharedKeyPaths(os.Getenv("HOME")); priv != "" {
		if _, err := os.Stat(priv); err == nil {
			b.WriteString(" -i " + priv + " -o IdentitiesOnly=yes")
		}
	}
	if lan != "" {
		b.WriteString(" -o HostKeyAlias=" + lan)
	}
	host := lan
	if ip := hostsIP(hostsFile(), lan); ip != "" {
		host = ip
	}
	b.WriteString(" " + peerUser() + "@" + host)
	b.WriteString(" sudo -n /usr/local/sbin/spark-apply-mtu restore " + token)
	return b.String()
}

// restoreSweepNodes restores the helper on every contacted node.
func restoreSweepNodes(r runner, tr *tx.Tx, nodes []string, token string, stderr io.Writer) error {
	for _, node := range nodes {
		if err := mtuControlRestore(r, tr, node, token); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
		}
	}
	return nil
}

// mtuPeerRun runs one MTU helper operation on a peer under the peer lock
// via _run-command (the oracle's mtu_control peer path).
func mtuPeerRun(tr *tx.Tx, node, mode string, helperArgs ...string) (string, error) {
	if tr == nil {
		return "", fmt.Errorf("MTU peer %s: no transaction", node)
	}
	target := benchPeerTarget(node)
	if lan := stateGet("mtu_lan_" + node); lan != "" {
		target = lan
	}
	dgxPath := peerStaged[target]
	if dgxPath == "" {
		return "", fmt.Errorf("MTU peer %s: not prepared", node)
	}
	args := append([]string{"_run-command", mode, "sudo", "-n", "/usr/local/sbin/spark-apply-mtu"}, helperArgs...)
	var out bytes.Buffer
	code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")), nil, &out, io.Discard, dgxPath, args...)
	if err != nil || code != 0 {
		return out.String(), fmt.Errorf("%w (exit %d)", fmt.Errorf("MTU %s on %s", helperArgs[0], node), code)
	}
	return out.String(), nil
}

// mtuControlBegin invokes the helper's snapshot begin step.
func mtuControlBegin(r runner, tr *tx.Tx, node, token string) error {
	if node == "local" {
		_, stderr, code, err := r.localRun("sudo", []string{"-n", "/usr/local/sbin/spark-apply-mtu", "begin", token}, nil, nil)
		if err != nil || code != 0 {
			if stderr != "" {
				return fmt.Errorf("MTU snapshot failed on %s: %s", node, strings.TrimSpace(stderr))
			}
			return fmt.Errorf("MTU snapshot failed on %s", node)
		}
		return nil
	}
	if _, err := mtuPeerRun(tr, node, "provisional", "begin", token); err != nil {
		return fmt.Errorf("MTU snapshot failed on %s: %w", node, err)
	}
	return nil
}

// mtuControlRestore restores the helper on one node.
func mtuControlRestore(r runner, tr *tx.Tx, node, token string) error {
	if node == "local" {
		_, _, code, err := r.localRun("sudo", []string{"-n", "/usr/local/sbin/spark-apply-mtu", "restore", token}, nil, nil)
		if err != nil || code != 0 {
			return fmt.Errorf("MTU recovery failed on %s", node)
		}
		return nil
	}
	if tr == nil {
		// No run held (undo path without a staged peer): direct SSH restore.
		lan := stateGet("mtu_lan_" + node)
		if lan == "" {
			lan = benchPeerTarget(node)
		}
		args := mtuSSHArgs(node, lan)
		args = append(args, "sudo -n /usr/local/sbin/spark-apply-mtu restore "+token)
		_, _, code, err := r.localRun("ssh", args, nil, nil)
		if err != nil || code != 0 {
			return fmt.Errorf("MTU recovery failed on %s", node)
		}
		return nil
	}
	if _, err := mtuPeerRun(tr, node, "recovery", "restore", token); err != nil {
		return fmt.Errorf("MTU recovery failed on %s: %w", node, err)
	}
	return nil
}

// mtuControlCommit marks the helper snapshot committed on one node.
func mtuControlCommit(r runner, tr *tx.Tx, node, token string) error {
	if node == "local" {
		_, _, code, err := r.localRun("sudo", []string{"-n", "/usr/local/sbin/spark-apply-mtu", "commit", token}, nil, nil)
		if err != nil || code != 0 {
			return fmt.Errorf("MTU commit failed on %s", node)
		}
		return nil
	}
	if _, err := mtuPeerRun(tr, node, "cleanup", "commit", token); err != nil {
		return fmt.Errorf("MTU commit failed on %s: %w", node, err)
	}
	return nil
}

// mtuControlApply invokes the helper's apply (live + optional persist).
func mtuControlApply(r runner, tr *tx.Tx, node, token string, mtu int, persist bool) error {
	if node == "local" {
		_, stderr, code, err := r.localRun("sudo", []string{"-n", "/usr/local/sbin/spark-apply-mtu", "apply", token, strconv.Itoa(mtu)}, nil, nil)
		if err != nil || code != 0 {
			if stderr != "" {
				return fmt.Errorf("failed to set MTU %d on %s: %s", mtu, node, strings.TrimSpace(stderr))
			}
			return fmt.Errorf("failed to set MTU %d on %s", mtu, node)
		}
		return nil
	}
	args := []string{"apply", token, strconv.Itoa(mtu)}
	if persist {
		args = append(args, "persist")
	}
	if _, err := mtuPeerRun(tr, node, "provisional", args...); err != nil {
		return fmt.Errorf("failed to set MTU %d on %s: %w", mtu, node, err)
	}
	return nil
}

// recordMtuWinner publishes the three state keys and syncs peers. The
// ledger snapshot is journaled before the publish so rollback restores
// the pre-winner state.
func recordMtuWinner(r runner, tr *tx.Tx, winner bench.Winner) error {
	ledger, err := state.Load(statePath())
	if err != nil {
		return fmt.Errorf("commands: record mtu winner: %w", err)
	}
	if tr != nil {
		if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
			return fmt.Errorf("commands: record mtu winner: %w", err)
		}
	}
	if err := ledger.Set("mtu_winner", strconv.Itoa(winner.MTU)); err != nil {
		return fmt.Errorf("commands: record mtu winner: %w", err)
	}
	if err := ledger.Set("mtu_scores", bench.FormatScores(winner.Verdicts)); err != nil {
		return fmt.Errorf("commands: record mtu winner: %w", err)
	}
	if err := ledger.Set("mtu_measured_at", hostTimestamp()); err != nil {
		return fmt.Errorf("commands: record mtu winner: %w", err)
	}
	if err := ledger.Publish(""); err != nil {
		return fmt.Errorf("commands: record mtu winner: %w", err)
	}
	if tr != nil {
		if err := stateSyncPeers(r, tr, nil, io.Discard, io.Discard); err != nil {
			return fmt.Errorf("commands: record mtu winner: %w", err)
		}
	}
	return nil
}

// hostTimestamp mirrors `date -Iseconds` formatting (+00:00 offset).
func hostTimestamp() string {
	return time.Now().UTC().Format("2006-01-02T15:04:05+00:00")
}

func randToken() (string, error) {
	// 32-hex token mirrors MTU_TOKEN=$(cat /proc/sys/kernel/random/uuid) length.
	// The helper accepts the uuid form; here we generate a short hex token
	// for journal readability. Hash both forms share the 36-char uuid charset.
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x", 0, 0, 0, 0, 0)[:0] + fmt.Sprintf("%032x", 0)[:0] + newUUID(), nil
}

func newUUID() string {
	b := make([]byte, 16)
	// crypto/rand without importing crypto/rand in this file's set; use a
	// dependency-light source: read from /dev/urandom.
	f, err := os.Open("/dev/urandom")
	if err != nil {
		// Fallback deterministic; tokens only need uniqueness within a run.
		return "00000000-0000-4000-8000-000000000000"
	}
	_, _ = io.ReadFull(f, b)
	_ = f.Close()
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

// benchScoresText joins verdicts as the state ledger records them.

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
