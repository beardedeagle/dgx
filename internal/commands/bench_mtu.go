package commands

import (
	"crypto/rand"
	"fmt"
	"io"
	"net/netip"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/beardedeagle/dgx/internal/bench"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/tx"
)

var sweepTokenPattern = regexp.MustCompile(`^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$`)

// Autotune implements cmd_autotune: benchmark MTU candidates and apply the winner.
func Autotune(stdout, stderr io.Writer) int {
	return autotuneCmd(realRunner{}, stdout, stderr)
}

// autotuneCmd implements cmd_autotune with the same checks and sweep shape.
func autotuneCmd(r runner, stdout, stderr io.Writer) int {
	if fabric.ExistingFabric(fabricLayout()) || r.fileExists("/etc/netplan/99-nvidia-sync-cluster.yaml") {
		return requireFail(stderr, "the existing fabric owner controls MTU; use 'bench' to measure the current links")
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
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
	if !r.fileExists(installedDGXPath) {
		return requireFail(stderr, "autotune needs scoped sudo access; run: dgx harden-sudo")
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
	candidatesRaw := os.Getenv("DGX_MTU_CANDIDATES")
	if candidatesRaw == "" {
		candidatesRaw = "1500 9000"
	}
	trialsRaw := os.Getenv("DGX_MTU_TRIALS")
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
		args := mtuSudoArgs(versionArgs...)
		o, _, c, err := r.localRun("sudo", args, nil, nil)
		if err != nil || c != 0 {
			return fmt.Errorf("refresh the local MTU helper: dgx harden-sudo")
		}
		out = strings.TrimSpace(o)
	} else {
		sshArgs := mtuSSHArgs(peer, lan)
		remote := shellJoinWords(append([]string{"sudo"}, mtuSudoArgs(versionArgs...)...))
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
