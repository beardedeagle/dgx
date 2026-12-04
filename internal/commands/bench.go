package commands

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"math/big"
	"net"
	"net/netip"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/bench"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
	"golang.org/x/sys/unix"
)

var sweepTokenPattern = regexp.MustCompile(`^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$`)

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

// Autotune implements cmd_autotune: benchmark MTU candidates and apply the winner.
func Autotune(stdout, stderr io.Writer) int {
	return autotuneCmd(realRunner{}, stdout, stderr)
}

// BenchEndpoint reports local fabric data or supervises a temporary benchmark process. It consumes
// the coordinator's start byte, stops the process when control is lost,
// and returns a nonzero status if the endpoint fails.
func BenchEndpoint(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if slices.Equal(args, []string{"inventory"}) {
		rows, err := readFullBenchInventory(realRunner{})
		if err == nil {
			err = json.NewEncoder(stdout).Encode(rows)
		}
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	}
	if len(args) == 4 && args[0] == "route" {
		destination, destErr := netip.ParseAddr(args[1])
		source, sourceErr := netip.ParseAddr(args[2])
		if destErr != nil || sourceErr != nil || !destination.Is4() || !source.Is4() {
			return requireFail(stderr, "invalid benchmark route addresses")
		}
		if err := requireDirectRoute(realRunner{}, destination, source, args[3]); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	}
	if slices.Equal(args, []string{"nvcc-path"}) {
		path, err := exec.LookPath("nvcc")
		if err != nil {
			return 1
		}
		_, _ = fmt.Fprintln(stdout, path)
		return 0
	}
	if len(args) < 2 {
		return 1
	}
	role, program := args[0], args[1]
	tcpClient := role == "tcp-client"
	rdmaClient := role == "rdma-client"
	if role != "server" && !tcpClient && !rdmaClient {
		return 1
	}
	if !benchProbePath.MatchString(program) && program != "iperf3" && program != "stdbuf" {
		return 1
	}
	if program == "stdbuf" && (len(args) < 4 || args[2] != "-oL" || args[3] != "iperf3") {
		return 1
	}
	input := bufio.NewReader(stdin)
	if tcpClient {
		if _, err := fmt.Fprintln(stdout, "READY"); err != nil {
			return 1
		}
		if start, err := input.ReadByte(); err != nil || start != 'G' {
			return 1
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, program, args[2:]...)
	cmd.Stdout, cmd.Stderr = stdout, stderr
	cmd.Env = append(os.Environ(), "LC_ALL=C", "CUDA_CACHE_DISABLE=1")
	var childInput io.WriteCloser
	if rdmaClient {
		var err error
		childInput, err = cmd.StdinPipe()
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
	}
	var start unix.Timespec
	if tcpClient {
		if err := unix.ClockGettime(unix.CLOCK_MONOTONIC, &start); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
	}
	if err := cmd.Start(); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	go func() {
		if childInput != nil {
			start, err := input.ReadByte()
			if err != nil || start != 'G' {
				cancel()
				return
			}
			if _, err := childInput.Write([]byte{start}); err != nil {
				cancel()
				return
			}
		}
		_, _ = io.Copy(io.Discard, input)
		cancel()
	}()
	if err := cmd.Wait(); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if tcpClient {
		var stop unix.Timespec
		if err := unix.ClockGettime(unix.CLOCK_MONOTONIC, &stop); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
		if _, err := fmt.Fprintf(stdout, "\nTIMES %d.%09d %d.%09d\n", start.Sec, start.Nsec, stop.Sec, stop.Nsec); err != nil {
			return 1
		}
	}
	return 0
}

var benchProbePath = regexp.MustCompile(`^/tmp/spark-bench\.[a-zA-Z0-9]{8}/probe$`)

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

type fullBenchNode struct {
	alias, name, key string
	scratch, helper  string
	links            map[netip.Prefix]fullBenchLink
	rdmaErr          error
}

type fullBenchLink struct {
	device, hca, port string
	address           netip.Addr
}

type fullBenchLane struct {
	source, destination fullBenchLink
}

type fullBenchGroup struct {
	source, destination string
	lanes               []fullBenchLane
}

var benchScratchPattern = regexp.MustCompile(`^/tmp/spark-bench\.[a-zA-Z0-9]{8}$`)
var benchLinkName = regexp.MustCompile(`^[A-Za-z0-9_.-]+$`)

func fullBenchInvocation(node *fullBenchNode, command []string) []string {
	if node.alias == "" {
		return command
	}
	args := benchTransportArgs()
	if node.key != "" {
		args = append(args, "-i", node.key, "-o", "IdentitiesOnly=yes")
	}
	args = append(args, node.alias, shellJoinWords(command))
	return append([]string{"ssh"}, args...)
}

func (node *fullBenchNode) run(r runner, duration int, stdin []byte, args ...string) (string, error) {
	argv := []string{"--kill-after=3", strconv.Itoa(duration)}
	argv = append(argv, fullBenchInvocation(node, args)...)
	out, stderr, code, err := r.localRun("timeout", argv, nil, stdin)
	if err != nil || code != 0 {
		return "", fmt.Errorf("%s on %s (exit %d): %s %v", args[0], node.name, code, trimmedErr(stderr), err)
	}
	return out, nil
}

type fullBenchInventory struct {
	Ports         []fabric.IfaceLink
	Addresses     []ipv4InventoryDevice
	PhysicalPorts map[string]string
}

func (node *fullBenchNode) identify(r runner) error {
	name, err := node.run(r, 30, nil, "hostname")
	if err != nil {
		return err
	}
	name = strings.TrimSpace(name)
	if !benchPeerPattern.MatchString(name) || strings.HasPrefix(name, "_") {
		return fmt.Errorf("invalid hostname %q", name)
	}
	node.name = name
	return nil
}

func readFullBenchInventory(r runner) (fullBenchInventory, error) {
	var result fullBenchInventory
	ports, err := ifaceScan()
	if err != nil {
		return result, err
	}
	result.Ports = ports.Links
	result.Addresses, err = ipv4Inventory(r)
	if err != nil {
		return result, err
	}
	result.PhysicalPorts = make(map[string]string, len(ports.Links))
	for _, port := range ports.Links {
		if !benchLinkName.MatchString(port.Iface) || port.Iface == "." || port.Iface == ".." {
			return result, fmt.Errorf("invalid RoCE link %q", port.Iface)
		}
		raw, err := r.readPath("/sys/class/net/"+port.Iface+"/phys_port_name", false)
		if err == nil {
			result.PhysicalPorts[port.Iface] = strings.TrimSpace(string(raw))
		}
	}
	return result, nil
}

func (node *fullBenchNode) inventory(r runner) error {
	var inventory fullBenchInventory
	var err error
	if node.alias == "" {
		inventory, err = readFullBenchInventory(r)
	} else {
		var raw string
		raw, err = node.run(r, 30, nil, node.helper, "_bench-endpoint", "inventory")
		if err == nil {
			err = json.Unmarshal([]byte(raw), &inventory)
		}
	}
	if err != nil {
		return err
	}
	node.links, err = fullBenchLinks(inventory)
	return err
}

func fullBenchLinks(inventory fullBenchInventory) (map[netip.Prefix]fullBenchLink, error) {
	devices := make(map[string]string)
	for _, port := range inventory.Ports {
		dev, hca := port.Iface, port.Dev
		if !benchLinkName.MatchString(dev) || dev == "." || dev == ".." || !benchLinkName.MatchString(hca) {
			return nil, fmt.Errorf("invalid RoCE link %q on HCA %q", dev, hca)
		}
		if previous, ok := devices[dev]; ok && previous != hca {
			return nil, fmt.Errorf("ambiguous HCA for RoCE interface %s", dev)
		}
		devices[dev] = hca
	}
	if inventory.Addresses == nil {
		return nil, fmt.Errorf("missing IPv4 inventory")
	}
	out := make(map[netip.Prefix]fullBenchLink)
	for _, iface := range inventory.Addresses {
		hca, found := devices[iface.Name]
		if !found {
			continue
		}
		for _, row := range iface.Addresses {
			if row.Scope != "global" {
				continue
			}
			address, err := netip.ParseAddr(row.Local)
			if err != nil || !address.Is4() || row.PrefixLen < 0 || row.PrefixLen > 32 {
				return nil, fmt.Errorf("invalid RoCE address %s/%d on %s", row.Local, row.PrefixLen, iface.Name)
			}
			network := netip.PrefixFrom(address, row.PrefixLen).Masked()
			if _, duplicate := out[network]; duplicate {
				return nil, fmt.Errorf("ambiguous RoCE addresses on %s", network)
			}
			port := inventory.PhysicalPorts[iface.Name]
			if port == "" {
				port = iface.Name
			}
			out[network] = fullBenchLink{iface.Name, hca, port, address}
		}
	}
	return out, nil
}

func fullBenchGroups(a, b *fullBenchNode) ([]fullBenchGroup, error) {
	var networks []netip.Prefix
	for network := range a.links {
		if _, ok := b.links[network]; ok {
			networks = append(networks, network)
		}
	}
	slices.SortFunc(networks, func(a, b netip.Prefix) int {
		if order := a.Addr().Compare(b.Addr()); order != 0 {
			return order
		}
		return a.Bits() - b.Bits()
	})
	var groups []fullBenchGroup
	groupIndices := make(map[[2]string]int)
	for _, network := range networks {
		left, right := a.links[network], b.links[network]
		if left.address == right.address {
			return nil, fmt.Errorf("duplicate fabric address %s", left.address)
		}
		ports := [2]string{left.port, right.port}
		index, ok := groupIndices[ports]
		if !ok {
			index = len(groups)
			groupIndices[ports] = index
			groups = append(groups, fullBenchGroup{source: left.port, destination: right.port})
		}
		group := &groups[index]
		matched := false
		for _, other := range group.lanes {
			sameLeft, sameRight := other.source.device == left.device, other.destination.device == right.device
			if sameLeft != sameRight {
				return nil, fmt.Errorf("ambiguous mapping between fabric interfaces on %s -> %s", left.port, right.port)
			}
			matched = matched || sameLeft
		}
		if !matched {
			group.lanes = append(group.lanes, fullBenchLane{source: left, destination: right})
		}
	}
	return groups, nil
}

func (node *fullBenchNode) route(r runner, source, destination fullBenchLink) error {
	if node.alias == "" {
		return requireDirectRoute(r, destination.address, source.address, source.device)
	}
	_, err := node.run(r, 30, nil, node.helper, "_bench-endpoint", "route", destination.address.String(), source.address.String(), source.device)
	return err
}

func (node *fullBenchNode) stage(r runner, self string, binary []byte) error {
	node.helper = self
	dir, err := node.run(r, 30, nil, "mktemp", "-d", "/tmp/spark-bench.XXXXXXXX")
	if err != nil {
		return err
	}
	dir = strings.TrimSpace(dir)
	if !benchScratchPattern.MatchString(dir) {
		return fmt.Errorf("invalid benchmark temporary directory %q", dir)
	}
	node.scratch = dir
	if node.alias == "" {
		return nil
	}
	helper := filepath.Join(dir, "dgx")
	if _, err := node.run(r, 60, binary, "dd", "of="+helper, "conv=excl,fsync", "status=none"); err != nil {
		return err
	}
	digest, err := node.run(r, 30, nil, "sha256sum", "--", helper)
	if err != nil {
		return err
	}
	if strings.TrimSpace(digest) != sha256Hex(binary)+"  "+helper {
		return fmt.Errorf("benchmark helper checksum mismatch")
	}
	if _, err := node.run(r, 30, nil, "chmod", "700", "--", helper); err != nil {
		return err
	}
	node.helper = helper
	return nil
}

func (node *fullBenchNode) buildProbe(r runner) error {
	source := filepath.Join(node.scratch, "probe.cu")
	program := filepath.Join(node.scratch, "probe")
	if _, err := node.run(r, 30, []byte(bench.CUDAProbe), "dd", "of="+source, "conv=excl,fsync", "status=none"); err != nil {
		return err
	}
	path, _ := node.run(r, 30, nil, node.helper, "_bench-endpoint", "nvcc-path")
	cuda := NCCLCUDAHome(strings.TrimSpace(path), func(path string) bool {
		_, err := node.run(r, 30, nil, "test", "-x", path)
		return err == nil
	})
	if cuda == "" {
		return fmt.Errorf("CUDA toolkit (nvcc) missing")
	}
	_, err := node.run(r, 95, nil, "env", "CUDA_CACHE_DISABLE=1", "TMPDIR="+node.scratch,
		filepath.Join(cuda, "bin", "nvcc"), "-O2", "-arch=native", "-o", program, source, "-lrdmacm", "-libverbs")
	return err
}

func (node *fullBenchNode) cleanup() error {
	if node.scratch == "" {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	for _, command := range [][]string{
		{"rm", "-f", "--", filepath.Join(node.scratch, "dgx"), filepath.Join(node.scratch, "probe"), filepath.Join(node.scratch, "probe.cu")},
		{"rmdir", "--", node.scratch},
	} {
		argv := fullBenchInvocation(node, command)
		out, err := exec.CommandContext(ctx, argv[0], argv[1:]...).CombinedOutput()
		if err != nil {
			return fmt.Errorf("cleanup on %s for %s: %w: %s", node.name, node.scratch, err, strings.TrimSpace(string(out)))
		}
	}
	return nil
}

func benchFull(r runner, opts benchArgs, stderr io.Writer, w *printer) int {
	nodes := []*fullBenchNode{{name: "local"}}
	if len(opts.Peers) == 0 {
		host, err := os.Hostname()
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		layout := fabricLayout()
		key, _ := SharedKeyPaths(os.Getenv("HOME"))
		for _, p := range peerNames(hostsFile(), host, fabric.DirectFabric(layout)) {
			alias := clusterControlHost(p, layout)
			if !benchPeerPattern.MatchString(alias) {
				return requireFail(stderr, fmt.Sprintf("invalid SSH peer '%s'", alias))
			}
			nodes = append(nodes, &fullBenchNode{alias: alias, name: alias, key: key})
		}
	} else {
		for _, alias := range opts.Peers {
			nodes = append(nodes, &fullBenchNode{alias: alias, name: alias})
		}
	}
	if len(nodes) == 1 {
		return requireFail(stderr, "no paired peers; use 'bench --full <ssh-peer> ...'.")
	}
	self, err := os.Executable()
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	binary, err := os.ReadFile(self)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	return fullBenchRun(r, nodes, self, binary, stderr, w)
}

func fullBenchRun(r runner, nodes []*fullBenchNode, self string, binary []byte, stderr io.Writer, w *printer) (status int) {
	var table []string
	record := func(pair, test, paths, result string) {
		row := fmt.Sprintf("%-32s %-14s %-40s %s", pair, test, paths, result)
		w.Printf("%s\n", row)
		table = append(table, row)
	}
	defer func() {
		for _, node := range nodes {
			if err := node.cleanup(); err != nil {
				_, _ = fmt.Fprintln(stderr, err)
				status = 1
			}
		}
		w.Printf("\nBenchmark summary (Gbit/s)\n%-32s %-14s %-40s Result\n", "Direction", "Test", "Source fabric IPs")
		for _, row := range table {
			w.Printf("%s\n", row)
		}
	}()
	available := make([]*fullBenchNode, 0, len(nodes))
	seen := make(map[string]bool)
	for _, node := range nodes {
		if err := node.identify(r); err != nil {
			record(node.name, "INVENTORY", "-", "FAILED "+err.Error())
			status = 1
			continue
		}
		if seen[node.name] {
			return requireFail(stderr, fmt.Sprintf("duplicate Spark hostname %s; supply each node once", node.name))
		}
		seen[node.name] = true
		if err := node.stage(r, self, binary); err != nil {
			record(node.name, "SETUP", "-", "FAILED "+err.Error())
			status = 1
			continue
		}
		if err := node.inventory(r); err != nil {
			record(node.name, "INVENTORY", "-", "FAILED "+err.Error())
			status = 1
			continue
		}
		available = append(available, node)
		node.rdmaErr = node.buildProbe(r)
		if node.rdmaErr != nil {
			record(node.name, "RDMA setup", "-", "FAILED "+node.rdmaErr.Error())
			status = 1
		}
	}
	trial := func(src, dst *fullBenchNode, rails []fullBenchLane, test string, duration int) {
		direction := src.name + " -> " + dst.name
		addresses := make([]string, 0, len(rails))
		for _, rail := range rails {
			addresses = append(addresses, rail.source.address.String())
		}
		ips := strings.Join(addresses, ",")
		rdma := test == "RDMA write"
		if rdma && (src.rdmaErr != nil || dst.rdmaErr != nil) {
			record(direction, test, ips, "unavailable (RDMA setup failed)")
			return
		}
		results, combined, err := runFullBenchTrial(src, dst, rails, rdma, duration)
		if err != nil {
			record(direction, test, ips, "FAILED "+err.Error())
			status = 1
			return
		}
		rates := make([]string, 0, len(results))
		for _, result := range results {
			rates = append(rates, fmt.Sprintf("%.2f", result.RateGbit))
		}
		detail := strings.Join(rates, ", ")
		if test != "TCP baseline" {
			detail = fmt.Sprintf("%.2f (rails %s)", combined, detail)
		}
		if rdma {
			detail += " GPU verified"
		}
		record(direction, test, ips, detail)
	}
	connected := make(map[*fullBenchNode]bool)
	for i, a := range available {
		for _, b := range available[i+1:] {
			pair := a.name + " -> " + b.name
			groups, err := fullBenchGroups(a, b)
			if err != nil {
				record(pair, "DISCOVERY", "-", "FAILED "+err.Error())
				status = 1
				continue
			}
			if len(groups) == 0 {
				record(pair, "TOPOLOGY", "-", "no shared active RoCE subnet")
			}
			for _, group := range groups {
				w.Printf("\n%s (%s -> %s)\n", pair, group.source, group.destination)
				var lanes, reverse []fullBenchLane
				for _, lane := range group.lanes {
					if err := a.route(r, lane.source, lane.destination); err != nil {
						record(pair, "ROUTE", lane.source.address.String(), "FAILED "+err.Error())
						status = 1
						continue
					}
					if err := b.route(r, lane.destination, lane.source); err != nil {
						record(pair, "ROUTE", lane.destination.address.String(), "FAILED "+err.Error())
						status = 1
						continue
					}
					lanes = append(lanes, lane)
					reverse = append(reverse, fullBenchLane{lane.destination, lane.source})
				}
				if len(lanes) == 0 {
					continue
				}
				connected[a], connected[b] = true, true
				for _, lane := range lanes {
					trial(a, b, []fullBenchLane{lane}, "TCP baseline", 10)
				}
				if len(lanes) != len(group.lanes) {
					record(pair, group.source+"/"+group.destination, "-", "incomplete port; combined tests skipped")
					continue
				}
				trial(a, b, lanes, "TCP combined", 20)
				trial(a, b, lanes, "RDMA write", 12)
				trial(b, a, reverse, "TCP combined", 20)
				trial(b, a, reverse, "RDMA write", 12)
			}
		}
	}
	for _, node := range available {
		if !connected[node] {
			record(node.name, "TOPOLOGY", "-", "no testable fabric peer")
			status = 1
		}
	}
	return status
}

type fullBenchProcess struct {
	command *exec.Cmd
	input   io.WriteCloser
	output  *bufio.Reader
	stderr  bytes.Buffer
	waited  bool
}

func startFullBenchProcess(ctx context.Context, node *fullBenchNode, role string, argv []string) (*fullBenchProcess, error) {
	child := append([]string{node.helper, "_bench-endpoint", role}, argv...)
	full := fullBenchInvocation(node, child)
	cmd := exec.CommandContext(ctx, full[0], full[1:]...)
	cmd.WaitDelay = 2 * time.Second
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		_ = in.Close()
		return nil, err
	}
	proc := &fullBenchProcess{command: cmd, input: in, output: bufio.NewReader(out)}
	cmd.Stderr = &proc.stderr
	if err := cmd.Start(); err != nil {
		_ = in.Close()
		_ = out.Close()
		return nil, err
	}
	return proc, nil
}

func (p *fullBenchProcess) ready(prefix string) error {
	for {
		line, err := p.output.ReadSlice('\n')
		if err != nil {
			return fmt.Errorf("endpoint exited before %s: %w", prefix, err)
		}
		if strings.HasPrefix(strings.TrimSpace(string(line)), prefix) {
			return nil
		}
	}
}

func runFullBenchTrial(a, b *fullBenchNode, lanes []fullBenchLane, rdma bool, duration int) ([]bench.Lane, float64, error) {
	ctx, cancel := context.WithTimeout(commandContext(), 65*time.Second)
	var processes, clients, servers []*fullBenchProcess
	defer func() {
		for _, p := range processes {
			_ = p.input.Close()
		}
		cancel()
		for _, p := range processes {
			if !p.waited {
				_ = p.command.Wait()
			}
		}
	}()
	for _, lane := range lanes {
		n, err := rand.Int(rand.Reader, big.NewInt(40001))
		if err != nil {
			return nil, 0, err
		}
		port := strconv.FormatInt(20000+n.Int64(), 10)
		source, destination := lane.source.address.String(), lane.destination.address.String()
		server := []string{"stdbuf", "-oL", "iperf3", "-s", "-1", "-B", destination, "-p", port, "-i", "0"}
		client := []string{"iperf3", "-c", destination, "-B", source, "-p", port, "-P", "8", "-t", strconv.Itoa(duration), "-i", "0", "-J"}
		role, ready := "tcp-client", "Server listening on "+port
		if rdma {
			n, err := rand.Int(rand.Reader, big.NewInt(1<<31-1))
			if err != nil {
				return nil, 0, err
			}
			seed := strconv.FormatInt(1+n.Int64(), 10)
			server = []string{filepath.Join(b.scratch, "probe"), "recv", destination, source, port, seed}
			client = []string{filepath.Join(a.scratch, "probe"), "send", source, destination, port, seed}
			role, ready = "rdma-client", "LISTEN "+destination
		}
		p, err := startFullBenchProcess(ctx, b, "server", server)
		if err != nil {
			return nil, 0, err
		}
		processes, servers = append(processes, p), append(servers, p)
		if err := p.ready(ready); err != nil {
			return nil, 0, err
		}
		p, err = startFullBenchProcess(ctx, a, role, client)
		if err != nil {
			return nil, 0, err
		}
		processes, clients = append(processes, p), append(clients, p)
	}
	for _, client := range clients {
		if err := client.ready("READY"); err != nil {
			return nil, 0, err
		}
	}
	for _, client := range clients {
		if _, err := io.WriteString(client.input, "G"); err != nil {
			return nil, 0, err
		}
	}
	ordered := append(clients, servers...)
	outputs := make([][]byte, len(ordered))
	errs := make([]error, len(ordered))
	var wg sync.WaitGroup
	for i, proc := range ordered {
		wg.Go(func() {
			const maxCapture = 16 << 20
			data, err := io.ReadAll(io.LimitReader(proc.output, maxCapture+1))
			if len(data) > maxCapture {
				err = fmt.Errorf("benchmark output exceeds %d bytes", maxCapture)
			}
			if err != nil {
				cancel()
			}
			waitErr := proc.command.Wait()
			proc.waited = true
			if err != nil || waitErr != nil {
				errs[i] = fmt.Errorf("endpoint failed: %v %v: %s", err, waitErr, trimmedErr(proc.stderr.String()))
				return
			}
			outputs[i] = data
		})
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, 0, err
		}
	}
	measured := make([]bench.Lane, 0, len(lanes))
	for i, lane := range lanes {
		result, err := parseFullBenchLane(lane, rdma, duration, outputs[i], outputs[i+len(lanes)])
		if err != nil {
			return nil, 0, err
		}
		measured = append(measured, result)
	}
	combined, err := bench.CombinedRate(measured, duration)
	return measured, combined, err
}

func parseFullBenchLane(lane fullBenchLane, rdma bool, duration int, client, server []byte) (bench.Lane, error) {
	var measured bench.Lane
	fields := strings.Fields(strings.TrimSpace(string(client)))
	if rdma {
		check := fmt.Sprintf("CHECK %s %s words=8388608 mismatches=0", lane.destination.address, lane.destination.hca)
		if !slices.Contains(strings.Split(string(server), "\n"), check) {
			return measured, fmt.Errorf("receiving GPU did not verify its final buffer")
		}
		if len(fields) != 6 || fields[0] != "RESULT" || fields[1] != lane.source.address.String() || fields[2] != lane.source.hca {
			return measured, fmt.Errorf("unexpected RDMA endpoint")
		}
		var err error
		measured.Bytes, err = strconv.ParseInt(fields[3], 10, 64)
		if err != nil {
			return measured, fmt.Errorf("invalid RDMA byte count: %w", err)
		}
		fields = fields[4:]
	} else {
		output := strings.TrimSpace(string(client))
		end := strings.LastIndexByte(output, '\n')
		if end < 0 {
			return measured, fmt.Errorf("missing client timestamps")
		}
		fields = strings.Fields(output[end+1:])
		if len(fields) != 3 || fields[0] != "TIMES" {
			return measured, fmt.Errorf("missing client timestamps")
		}
		score, err := bench.ParseFull([]byte(output[:end]), duration, lane.source.address.String(), lane.destination.address.String())
		if err != nil {
			return measured, err
		}
		measured.Bytes, measured.RateGbit = score.Bytes, score.ScoreGbit
		fields = fields[1:]
	}
	var err error
	measured.Start, err = strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return measured, err
	}
	measured.Stop, err = strconv.ParseFloat(fields[1], 64)
	if err != nil {
		return measured, err
	}
	if rdma {
		measured.RateGbit = float64(measured.Bytes) * 8 / (measured.Stop - measured.Start) / 1e9
	}
	return measured, bench.ValidateLane(measured, duration)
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
func benchTransportArgs() []string {
	return []string{
		"-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
		"-o", "UpdateHostKeys=no", "-o", "ClearAllForwardings=yes",
		"-o", "ForwardAgent=no", "-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
		"-o", "ControlMaster=no", "-o", "ControlPath=none",
	}
}

func benchSSHArgs(user, host, remote string) []string {
	args := benchTransportArgs()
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

// roceUpFor reports whether link is an Up RoCE interface.
func roceUpFor(link string) bool {
	parsed, err := ifaceScan()
	return err == nil && slices.Contains(parsed.Ifaces, link)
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
	if !r.fileExists("/usr/local/sbin/dgx-apply-mtu") {
		return requireFail(stderr, "autotune needs the sudo helpers; run: dgx harden-sudo")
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
		args := append([]string{"-n", "/usr/local/sbin/dgx-apply-mtu"}, versionArgs...)
		o, _, c, err := r.localRun("sudo", args, nil, nil)
		if err != nil || c != 0 {
			return fmt.Errorf("refresh the local MTU helper: dgx harden-sudo")
		}
		out = strings.TrimSpace(o)
	} else {
		sshArgs := mtuSSHArgs(peer, lan)
		remote := "sudo -n /usr/local/sbin/dgx-apply-mtu " + strings.Join(versionArgs, " ")
		sshArgs = append(sshArgs, remote)
		o, _, c, err := r.localRun("ssh", sshArgs, nil, nil)
		if err != nil || c != 0 {
			return fmt.Errorf("refresh the MTU helper on %s: dgx harden-sudo", peer)
		}
		out = strings.TrimSpace(o)
	}
	if out != want {
		if peer == "local" {
			return fmt.Errorf("refresh the local MTU helper: dgx harden-sudo")
		}
		return fmt.Errorf("refresh the MTU helper on %s: dgx harden-sudo", peer)
	}
	if direct && peer != "local" && !directMarkerOK(r, peer, lan) {
		return fmt.Errorf("refresh the MTU helper on %s: dgx harden-sudo", peer)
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
	destination, err := netip.ParseAddr(address)
	if err != nil {
		return fmt.Errorf("no management route to %s: %w", peer, err)
	}
	_, dev, err := routeOutput(r, destination, netip.Addr{})
	if err != nil {
		return fmt.Errorf("no management route to %s: %w", peer, err)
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
	links, err := r.networkLinks()
	if err != nil {
		return err
	}
	routes, err := r.networkRoutes(false)
	if err != nil {
		return err
	}
	devices := make(map[int32]bool)
	for _, route := range routes {
		if route.Table != netlink.TableMain {
			continue
		}
		devices[route.Output] = true
		for _, index := range route.Nexthops {
			devices[index] = true
		}
	}
	for _, iface := range ifaces {
		if !slices.ContainsFunc(links, func(link netlink.Link) bool { return link.Name == iface && devices[link.Index] }) {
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
	args = append(args, "timeout 5 iperf3 --help")
	out, _, code, err := r.localRun("ssh", args, nil, nil)
	if err != nil || code != 0 || !strings.Contains(out, "--bidir") {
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
			target := mtuManagementHost(peer)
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
		// A lost reply can hide a successful begin.
		if tr != nil {
			if err := tr.Journal("restore_mtu", node, token); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
		}
		if err := mtuControlBegin(r, tr, node, token); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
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
		if err := persistSweepToken(tr, token, []string{"local"}); err != nil {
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
	return atomic.Publish(filepath.Join(tr.RunDir, "mtu-sweep.json"), raw, "")
}

// MtuSweepCommit commits the sweep helpers after acceptance. It is a
// no-op when no sweep token was persisted. A failure leaves the run
// accepted so recovery can retry.
func MtuSweepCommit(tr *tx.Tx, stderr io.Writer) int {
	if tr == nil || tr.RunDir == "" {
		return 0
	}
	raw, err := os.ReadFile(filepath.Join(tr.RunDir, "mtu-sweep.json"))
	if os.IsNotExist(err) {
		return 0
	}
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "dgx: mtu commit: read sweep record: %v\n", err)
		return 1
	}
	var saved struct {
		Token string   `json:"token"`
		Nodes []string `json:"nodes"`
	}
	if err := json.Unmarshal(raw, &saved); err != nil || !sweepTokenPattern.MatchString(saved.Token) {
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
	if err := os.Remove(filepath.Join(tr.RunDir, "mtu-sweep.json")); err != nil && !os.IsNotExist(err) {
		_, _ = fmt.Fprintf(stderr, "dgx: mtu commit: clear sweep record: %v\n", err)
		return 1
	}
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
		var buf bytes.Buffer
		code, runErr = peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")),
			nil, &buf, io.Discard, dgxPath, "_run-command", "provisional", "bench_iperf",
			dst, strconv.Itoa(port), strconv.Itoa(duration), mode)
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
	target := mtuManagementHost(node)
	dgxPath := peerStaged[target]
	if dgxPath == "" {
		return "", fmt.Errorf("MTU peer %s: not prepared", node)
	}
	args := append([]string{"_run-command", mode, "mtu_helper"}, helperArgs...)
	var out bytes.Buffer
	code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")), nil, &out, io.Discard, dgxPath, args...)
	if err != nil || code != 0 {
		return out.String(), fmt.Errorf("%w (exit %d)", fmt.Errorf("MTU %s on %s", helperArgs[0], node), code)
	}
	return out.String(), nil
}

func mtuManagementHost(node string) string {
	if lan := stateGet("mtu_lan_" + node); lan != "" {
		return lan
	}
	return benchPeerTarget(node)
}

// mtuControlBegin invokes the helper's snapshot begin step.
func mtuControlBegin(r runner, tr *tx.Tx, node, token string) error {
	if node == "local" {
		_, stderr, code, err := r.localRun("sudo", []string{"-n", "/usr/local/sbin/dgx-apply-mtu", "begin", token}, nil, nil)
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
	if !sweepTokenPattern.MatchString(token) {
		return fmt.Errorf("invalid MTU restoration token")
	}
	if node == "local" {
		_, _, code, err := r.localRun("sudo", []string{"-n", "/usr/local/sbin/dgx-apply-mtu", "restore", token}, nil, nil)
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
		args = append(args, shellJoinWords([]string{"sudo", "-n", sparkMTUHelperPath, "restore", token}))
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
		_, _, code, err := r.localRun("sudo", []string{"-n", "/usr/local/sbin/dgx-apply-mtu", "commit", token}, nil, nil)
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
		_, stderr, code, err := r.localRun("sudo", []string{"-n", "/usr/local/sbin/dgx-apply-mtu", "apply", token, strconv.Itoa(mtu)}, nil, nil)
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
	var value [16]byte
	if _, err := rand.Read(value[:]); err != nil {
		return "", fmt.Errorf("generate MTU token: %w", err)
	}
	value[6] = (value[6] & 0x0f) | 0x40
	value[8] = (value[8] & 0x3f) | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", value[:4], value[4:6], value[6:8], value[8:10], value[10:]), nil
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
