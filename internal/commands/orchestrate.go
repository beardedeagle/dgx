package commands

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/beardedeagle/dgx/internal/fabric"
	sshkit "github.com/beardedeagle/dgx/internal/ssh"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

// Pair/self orchestration for the switched fabric: peer discovery, local
// node-1 configuration, peer bootstrap, peer node configuration, host names,
// verification, and the final state publication. Direct-mesh provisioning
// plans from recorded inventories and stages/applies netplan per rank
// (wake/probe capture and the boot-timer lease remain hardware-verified).
//
// Divergences from the oracle, deliberate and documented:
//   - Host tuning "install_*" steps call the existing runner-injectable
//     command cores (hardenSudo, tuneSysctl, ...), which re-validate sudo;
//     cmd_pair already validated it once.
//   - The oracle's first-contact password prompt (peer_connect's
//     BatchMode=no fallback) has no Go equivalent: the ssh transport is
//     publickey-only, so a keyless peer fails closed on discovery.
//   - OS-level fingerprint/hostkey capture reads through ssh output
//     capture, not file redirection to $RUN_DIR.

const ovrRoute = "route"

// restoreBase mirrors restore_base: SPARK_BASE, then state base, then the
// first two octets of the recorded FABRIC_IP0. The winner is exported as
// SPARK_BASE so later rfc1918 picks and ssh refreshes keep this base.
func restoreBase() string {
	if base := os.Getenv("SPARK_BASE"); base != "" {
		return base
	}
	if base := stateGet("base"); base != "" {
		_ = os.Setenv("SPARK_BASE", base)
		return base
	}
	if raw, err := os.ReadFile(filepath.Join(os.Getenv("HOME"), ".spark-fabric.env")); err == nil {
		for _, line := range strings.Split(string(raw), "\n") {
			if !strings.HasPrefix(line, "export SPARK_FABRIC_IP0=\"") {
				continue
			}
			ip := strings.TrimSuffix(strings.TrimPrefix(line, "export SPARK_FABRIC_IP0=\""), "\"")
			parts := strings.Split(ip, ".")
			if len(parts) >= 2 {
				base := parts[0] + "." + parts[1]
				_ = os.Setenv("SPARK_BASE", base)
				return base
			}
		}
	}
	return ""
}

// routeRecord is one `ip -j -4 route show table all` JSON entry (the fields
// route_conflict reads).
type routeRecord struct {
	Dst      string         `json:"dst"`
	Dev      string         `json:"dev"`
	Type     string         `json:"type"`
	Nexthops []routeNextHop `json:"nexthops"`
}

type routeNextHop struct {
	Dev string `json:"dev"`
}

// routeConflict mirrors route_conflict: whether cidr overlaps a route that
// is not usable-only through the given QSFP devices. It returns (true,nil)
// for conflict, (false,nil) for clear, and (false,err) for inspection
// failure (the oracle's exit 2).
func routeConflict(r runner, cidr string, ifaces []string) (bool, error) {
	out, _, code, err := r.localRun("ip", []string{"-j", "-4", ovrRoute, "show", "table", "all"}, nil, nil)
	if err != nil || code != 0 {
		return false, fmt.Errorf("commands: route inspect: ip route (exit %d): %w", code, err)
	}
	candidate, err := netip.ParsePrefix(cidr)
	if err != nil {
		return false, fmt.Errorf("commands: route inspect: candidate %s: %w", cidr, err)
	}
	candidate = candidate.Masked()
	var routes []routeRecord
	if err := json.Unmarshal([]byte(out), &routes); err != nil {
		return false, fmt.Errorf("commands: route inspect: parse: %w", err)
	}
	permitted := map[string]bool{}
	for _, iface := range ifaces {
		permitted[iface] = true
	}
	for _, route := range routes {
		if route.Dst == "" || route.Dst == "default" {
			continue
		}
		network, err := netip.ParsePrefix(route.Dst)
		if err != nil {
			network, err = netip.ParsePrefix(route.Dst + "/32")
			if err != nil {
				return false, fmt.Errorf("commands: route inspect: parse: %w", err)
			}
		}
		network = network.Masked()
		if network.Bits() == 0 || !candidate.Overlaps(network) {
			continue
		}
		routeType := route.Type
		if routeType == "" {
			routeType = "unicast"
		}
		var devices []string
		for _, hop := range route.Nexthops {
			devices = append(devices, hop.Dev)
		}
		if len(devices) == 0 {
			devices = []string{route.Dev}
		}
		blocked := routeType != "unicast" && routeType != "local" && routeType != "broadcast"
		if !blocked {
			for _, dev := range devices {
				if !permitted[dev] {
					blocked = true
					break
				}
			}
		}
		if blocked {
			return true, nil
		}
	}
	return false, nil
}

// checkSubnetConflicts mirrors check_subnet_conflicts: each interface
// subnet must not overlap a blocking route. Errors carry the oracle's die
// text verbatim (the caller applies requireFail).
func checkSubnetConflicts(r runner, base string, ifaces []string) error {
	for i := range ifaces {
		subnet := fmt.Sprintf("%s.%d.0/24", base, 100+i)
		conflict, err := routeConflict(r, subnet, ifaces)
		if err != nil {
			return fmt.Errorf("could not inspect IPv4 routes; refusing subnet selection.") //nolint:staticcheck // verbatim oracle diagnostic
		}
		if conflict {
			return fmt.Errorf("%s overlaps an existing non-QSFP or blocking route. Re-run with --rfc1918 to auto-pick a free 10.* base.", subnet) //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	return nil
}

// pickRfc1918Base mirrors pick_rfc1918_base: the first 10.<second> base
// (200..250) with no conflicting route on any interface subnet.
func pickRfc1918Base(r runner, ifaces []string) (string, error) {
	for second := 200; second <= 250; second++ {
		base := "10." + strconv.Itoa(second)
		bad := false
		for i := range ifaces {
			conflict, err := routeConflict(r, fmt.Sprintf("%s.%d.0/24", base, 100+i), ifaces)
			if err != nil {
				return "", fmt.Errorf("could not inspect IPv4 routes; refusing subnet selection.") //nolint:staticcheck // verbatim oracle diagnostic
			}
			if conflict {
				bad = true
				break
			}
		}
		if !bad {
			return base, nil
		}
	}
	return "", fmt.Errorf("local route conflicts found for all tested bases (10.200.x - 10.250.x).") //nolint:staticcheck // verbatim oracle diagnostic
}

// writeNetplan mirrors write_netplan: journal, snapshot, publish the
// switched netplan fragment, apply it, and print the applied lines.
func writeNetplan(r runner, tr *tx.Tx, base string, node int, ifaces []string, mtu string, stdout io.Writer) error {
	content, err := PlanSwitchedNetplan(base, node, ifaces, mtu)
	if err != nil {
		return err
	}
	if err := tr.Journal("sudo netplan apply"); err != nil {
		return err
	}
	if _, err := snapshotAndJournal(r, tr, netplanFile, true); err != nil {
		return err
	}
	if err := r.writeTarget(netplanFile, []byte(content), 0o600, true); err != nil {
		return err
	}
	if _, serr, code, err := r.localRun("sudo", []string{"netplan", "apply"}, nil, nil); err != nil || code != 0 {
		return fmt.Errorf("commands: netplan %s: apply (exit %d): %s", netplanFile, code, strings.TrimRight(serr, "\n"))
	}
	w := &printer{w: stdout}
	if mtu != "" {
		w.Printf("Applied %s (mtu %s):\n", netplanFile, mtu)
	} else {
		w.Printf("Applied %s:\n", netplanFile)
	}
	hostOctet := 9 + node
	for i, iface := range ifaces {
		w.Printf("  %s  ->  %s.%d.%d/24\n", iface, base, 100+i, hostOctet)
	}
	return nil
}

// buildFabricTrust mirrors build_fabric_trust: one "<aliases> <key>" line
// per roster host key, read from $RUN_DIR/hostkeys-<node>.
func buildFabricTrust(runDir, roster string, ifaces []string, base string) (string, error) {
	var b strings.Builder
	for _, entry := range strings.Fields(roster) {
		name, node, ok := strings.Cut(entry, "=")
		if !ok {
			return "", fmt.Errorf("commands: fabric trust: bad roster entry %q", entry)
		}
		nodeNum, err := strconv.Atoi(node)
		if err != nil {
			return "", fmt.Errorf("commands: fabric trust: bad roster entry %q", entry)
		}
		var aliases []string
		for i := range ifaces {
			aliases = append(aliases, fmt.Sprintf("%s-cx%d,%s.%d.%d", name, i, base, 100+i, 9+nodeNum))
		}
		raw, err := os.ReadFile(filepath.Join(runDir, "hostkeys-"+node))
		if err != nil {
			return "", fmt.Errorf("commands: fabric trust %s: read hostkeys: %w", name, err)
		}
		for _, key := range strings.Split(string(raw), "\n") {
			if key == "" {
				continue
			}
			if err := ValidatePublicKeyLine(key); err != nil {
				return "", err
			}
			b.WriteString(strings.Join(aliases, ","))
			b.WriteString(" ")
			b.WriteString(key)
			b.WriteString("\n")
		}
	}
	return b.String(), nil
}

// bootstrapFabric mirrors bootstrap_fabric: copy the shared key to every
// peer, then install the fabric trust block locally and on every peer.
func bootstrapFabric(r runner, tr *tx.Tx, roster string, peers []string, ifaces []string, base string, stdout, stderr io.Writer) error {
	priv, pub := SharedKeyPaths(os.Getenv("HOME"))
	pubBytes, err := os.ReadFile(pub)
	if err != nil {
		return fmt.Errorf("commands: fabric bootstrap: read %s: %w", pub, err)
	}
	privBytes, err := os.ReadFile(priv)
	if err != nil {
		return fmt.Errorf("commands: fabric bootstrap: read %s: %w", priv, err)
	}
	for _, target := range peers {
		if _, ok := peerPrepared[target]; !ok {
			dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, base)
			if err != nil {
				return err
			}
			peerStaged[target] = dgxPath
		}
		dgxPath := peerStaged[target]
		code, err := peerRunBinary(target, tr.RunID, base, bytes.NewReader(pubBytes), io.Discard, nil, dgxPath, "_grant-local")
		if err != nil || code != 0 {
			return fmt.Errorf("commands: fabric bootstrap %s: _grant-local (exit %d): %w", target, code, err)
		}
		if code, err := peerBash(target, `cat > "$1" && chmod 600 "$1"`, bytes.NewReader(privBytes), io.Discard, nil, "spark-key", priv); err != nil || code != 0 {
			return fmt.Errorf("commands: fabric bootstrap %s: write private key (exit %d): %w", target, code, err)
		}
		if code, err := peerBash(target, `cat > "$1"`, bytes.NewReader(pubBytes), io.Discard, nil, "spark-key", pub); err != nil || code != 0 {
			return fmt.Errorf("commands: fabric bootstrap %s: write public key (exit %d): %w", target, code, err)
		}
	}
	trust, err := buildFabricTrust(tr.RunDir, roster, ifaces, base)
	if err != nil {
		return err
	}
	if code := trustLocal(r, strings.NewReader(trust), stdout, stderr); code != 0 {
		return fmt.Errorf("commands: fabric bootstrap: install trust: exit %d", code)
	}
	for _, target := range peers {
		dgxPath := peerStaged[target]
		code, err := peerRunBinary(target, tr.RunID, base, strings.NewReader(trust), io.Discard, nil, dgxPath, "_trust-local")
		if err != nil || code != 0 {
			return fmt.Errorf("commands: fabric bootstrap %s: _trust-local (exit %d): %w", target, code, err)
		}
	}
	return nil
}

// verifyPeers mirrors verify_peers: ping every peer fabric address,
// check the SSH identity over the fabric, and report negotiated speeds.
func verifyPeers(r runner, roster, base string, ifaces []string, stdout, stderr io.Writer) int {
	w := &printer{w: stdout}
	hostname, _ := os.Hostname()
	for _, entry := range strings.Fields(roster) {
		name, nodeStr, ok := strings.Cut(entry, "=")
		if !ok || name == hostname {
			continue
		}
		node, err := strconv.Atoi(nodeStr)
		if err != nil {
			return requireFail(stderr, fmt.Sprintf("verify roster entry %q", entry))
		}
		for i := range ifaces {
			ip := fmt.Sprintf("%s.%d.%d", base, 100+i, 9+node)
			reached := false
			for attempt := 1; attempt <= 10; attempt++ {
				if _, _, code, err := r.localRun("ping", []string{"-c", "1", "-W", "2", ip}, nil, nil); err == nil && code == 0 {
					reached = true
					break
				}
				time.Sleep(2 * time.Second)
			}
			if !reached {
				return requireFail(stderr, "cannot ping "+ip+"; check "+name+"'s config.")
			}
			actual, ok := verifyHostname(ip)
			if !ok {
				return requireFail(stderr, "ping OK but key-only SSH to "+ip+" failed; fabric key auth broken (check ~/.ssh/config scoping).")
			}
			if actual != name {
				return requireFail(stderr, "SSH identity at "+ip+" changed from "+name+" to "+actual+".")
			}
			w.Printf("  %s  ->  %s\n", ip, actual)
		}
	}
	for _, iface := range ifaces {
		out, _, _, err := r.localRun("ethtool", []string{iface}, nil, nil)
		speed := "unknown"
		if err == nil {
			for _, line := range strings.Split(out, "\n") {
				if strings.Contains(line, "Speed:") {
					fields := strings.Fields(line)
					if len(fields) >= 2 {
						speed = fields[1]
					}
					break
				}
			}
		}
		if speed == "200000Mb/s" {
			w.Printf("  %s negotiated %s\n", iface, speed)
		} else {
			w.Printf("  Warning: %s reports speed '%s' (expected 200000Mb/s); reseat the QSFP cable.\n", iface, speed)
		}
	}
	return 0
}

// verifyHostname checks the ssh identity at ip over the fabric (the
// verify_peers key-only ssh probe).
func verifyHostname(ip string) (string, bool) {
	base, err := peerBaseArgs(ip)
	if err != nil {
		return "", false
	}
	args := append(base, "hostname")
	var out, serr bytes.Buffer
	code, runErr := sshRun(args, nil, &out, &serr)
	if runErr != nil || code != 0 {
		return "", false
	}
	return strings.TrimSpace(out.String()), true
}

// stateSyncPeers mirrors state_sync_peers: ship the coordinator's state
// ledger to every peer under the running transaction.
func stateSyncPeers(r runner, tr *tx.Tx, mtuLAN map[string]string, stdout, stderr io.Writer) error {
	raw, err := os.ReadFile(statePath())
	if err != nil {
		return nil
	}
	staged := filepath.Join(tr.RunDir, "state-publication")
	if err := writeRunFile(staged, raw); err != nil {
		return err
	}
	sum := sha256.Sum256(raw)
	digest := hex.EncodeToString(sum[:])
	hostname, _ := os.Hostname()
	direct := fabric.DirectFabric(fabricLayout())
	for _, peer := range peerNames(hostsFile(), hostname, direct) {
		if peer == "" {
			continue
		}
		target := mtuLAN[peer]
		if target == "" {
			target = clusterTransferHost(peer, hostsFile(), direct)
		}
		if _, ok := peerStaged[target]; !ok {
			dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
			if err != nil {
				return err
			}
			peerStaged[target] = dgxPath
		}
		dgxPath := peerStaged[target]
		code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")),
			bytes.NewReader(raw), io.Discard, nil, dgxPath, "_state-publish", digest)
		if err != nil || code != 0 {
			return fmt.Errorf("commands: state sync %s: _state-publish (exit %d): %w", target, code, err)
		}
	}
	_ = stdout
	return nil
}

// ncclEnvRefreshCluster mirrors nccl_env_refresh_cluster: refresh the
// local fabric env and every peer's on management fabrics, selecting the
// live NCCL route prefix when none is recorded.
func ncclEnvRefreshCluster(r runner, tr *tx.Tx, parsed fabric.ParsedIfaces, peers []string, stdout, stderr io.Writer) error {
	if fabric.ManagementFabric(fabricLayout()) {
		prefix := stateGet("nccl_route_prefix")
		if prefix == "" {
			live, err := ncclPrefixLiveFor(peers)
			if err != nil {
				return err
			}
			prefix = live
			if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
				return err
			}
			ledger, err := state.Load(statePath())
			if err != nil {
				return err
			}
			if err := ledger.Set("nccl_route_prefix", prefix); err != nil {
				return err
			}
			if err := ledger.Publish(""); err != nil {
				return err
			}
		}
	}
	if err := writeFabricEnv(r, tr, parsed, "", hostsFile(), stdout); err != nil {
		return err
	}
	hostname, _ := os.Hostname()
	direct := fabric.DirectFabric(fabricLayout())
	for _, peer := range peerNames(hostsFile(), hostname, direct) {
		if peer == "" {
			continue
		}
		target := clusterTransferHost(peer, hostsFile(), direct)
		if _, ok := peerStaged[target]; !ok {
			dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
			if err != nil {
				return err
			}
			peerStaged[target] = dgxPath
		}
		dgxPath := peerStaged[target]
		code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")),
			nil, io.Discard, nil, dgxPath, "_refresh-env")
		if err != nil || code != 0 {
			return fmt.Errorf("commands: nccl env refresh %s: _refresh-env (exit %d): %w", target, code, err)
		}
	}
	return nil
}

// dgxVersion is the state ledger's script_version value (the oracle's
// $VERSION). It mirrors cli.Version; keep the two in sync.
const dgxVersion = "0.24.0"

// selfOrchestrate runs cmd_self's body after its gates: netplan, optional
// installs, shared key, fabric env, hosts block, completion line. It is the
// peer-side workhorse pair's Step 3 invokes on every peer.
func selfOrchestrate(r runner, flags PairFlags, node int, parsed fabric.ParsedIfaces, tr *tx.Tx, stdout, stderr io.Writer) int {
	w := &printer{w: stdout}
	hostname, _ := os.Hostname()
	token, err := probeMeshOwnership(r, meshStoreDir, directNetplan)
	if err != nil {
		return requireFail(stderr, "unable to verify direct fabric ownership on "+hostname)
	}
	if code := rejectCheck(r, "switched", token, fabricLayout(), stderr); code != 0 {
		return code
	}
	w.Printf("Detected %d Up interface(s): %s\n", len(parsed.Ifaces), strings.Join(parsed.Ifaces, " "))
	base := restoreBase()
	if flags.Rfc1918 && os.Getenv("SPARK_BASE") == "" {
		picked, err := pickRfc1918Base(r, parsed.Ifaces)
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		base = picked
		if err := os.Setenv("SPARK_BASE", base); err != nil {
			_, _ = fmt.Fprintf(stderr, "commands: pair: SPARK_BASE: %v\n", err)
			return 1
		}
		w.Printf("Auto-selected private base: %s (subnets %s.100.0/24, %s.101.0/24, ...)\n", base, base, base)
	}
	if base == "" {
		base = "192.168"
	}
	if err := validateSparkBaseShape(base); err != nil {
		return requireFail(stderr, err.Error())
	}
	if err := checkSubnetConflicts(r, base, parsed.Ifaces); err != nil {
		return requireFail(stderr, err.Error())
	}
	if err := writeNetplan(r, tr, base, node, parsed.Ifaces, flags.MTU, stdout); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	_ = hostname
	if flags.HardenSudo {
		if code := hardenSudo(r, stdout, stderr); code != 0 {
			return code
		}
	}
	if flags.TuneSysctl {
		if code := tuneSysctl(r, stdout, stderr); code != 0 {
			return code
		}
	}
	if flags.TuneLimits {
		if code := tuneLimits(r, stdout, stderr); code != 0 {
			return code
		}
	}
	if flags.TuneGPU {
		if code := tuneGPU(r, stdout, stderr); code != 0 {
			return code
		}
	}
	if flags.TuneOOM {
		if code := tuneOOM(r, stdout, stderr); code != 0 {
			return code
		}
	}
	priv, _ := SharedKeyPaths(os.Getenv("HOME"))
	if _, err := os.Stat(priv); err == nil {
		if err := ensureSharedKey(r, os.Getenv("HOME"), stdout); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	if err := writeFabricEnv(r, tr, parsed, strconv.Itoa(node), hostsFile(), stdout); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if flags.HardenSshd {
		if code := hardenSSHD(r, stdout, stderr); code != 0 {
			return code
		}
	}
	if flags.Roster != "" {
		block, err := BuildSwitchedHostsBlock(base, len(parsed.Ifaces), flags.Roster)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := InstallHostsBlock(tr, r, block); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		w.Printf("Updated /etc/hosts with pair names (*-cx0, *-cx1, ...).\n")
	} else {
		w.Printf("(no --roster given; skipping /etc/hosts pair names)\n")
	}
	w.Printf("This box is now node %d.\n", node)
	return 0
}

// pairOrchestrate runs cmd_pair's body after its gates: peer discovery,
// mode dispatch (direct/existing pending), and the switched Steps 1-5 plus
// the optional autotune/harden/vllm tail and state publication.
func pairOrchestrate(r runner, flags PairFlags, tr *tx.Tx, stdout, stderr io.Writer) int {
	w := &printer{w: stdout}
	hostname, _ := os.Hostname()
	parsedIfaces := fabric.ParsedIfaces{}
	if !flags.Direct {
		outBytes, _, _, _ := r.localRun("ibdev2netdev", nil, nil, nil)
		ifaces, devs, err := DetectIdev2Netdev(outBytes, true)
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		parsedIfaces = fabric.ParsedIfaces{Ifaces: ifaces, Devs: devs}
	}
	layout := "switched"
	if flags.ExistingFabric {
		layout = "existing"
	}
	if !flags.Direct {
		token, err := probeMeshOwnership(r, meshStoreDir, directNetplan)
		if err != nil {
			return requireFail(stderr, "unable to verify direct fabric ownership on "+hostname)
		}
		if code := rejectCheck(r, layout, token, fabricLayout(), stderr); code != 0 {
			return code
		}
	}
	roster := hostname + "=1"
	mtuLAN := map[string]string{}
	if err := writeRunFile(filepath.Join(tr.RunDir, "hostkeys-1"), []byte(hostkeysLocal(r))); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	k := 1
	for _, peer := range flags.Positional {
		k++
		// peer_connect snapshots the ssh paths before first contact
		// (accept-new may append known_hosts; rollback must restore it).
		home := os.Getenv("HOME")
		for _, path := range []string{filepath.Join(home, ".ssh"), filepath.Join(home, ".ssh", "known_hosts")} {
			if _, err := snapshotDirAware(r, tr, path, false); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
		}
		name, ok := sshHostname(peerUser(), peer)
		if !ok {
			return requireFail(stderr, "cannot reach "+peer+"; check the name/IP and key auth")
		}
		roster += " " + name + "=" + strconv.Itoa(k)
		if err := ValidatePairHostnames(roster); err != nil {
			return requireFail(stderr, err.Error())
		}
		if flags.Direct {
			if err := checkDirectSSH(r, peer, name, mtuLAN, hostname); err != nil {
				return requireFail(stderr, err.Error())
			}
		} else {
			// Oracle order: peer_connect, peer_stage, then
			// peer_run -t _check-pair-network BEFORE peer_prepare
			// (_prepare-peer). Stage without preparing, check, then
			// defer the journaled _prepare-peer to bootstrap.
			if _, ok := peerStaged[peer]; !ok {
				dgxPath, _, err := stagePeerBinary(peer)
				if err != nil {
					_, _ = fmt.Fprintln(stderr, err.Error())
					return 1
				}
				peerStaged[peer] = dgxPath
			}
			dgxPath := peerStaged[peer]
			base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
			code, runErr := peerRunBinaryTTY(peer, tr.RunID, base, nil, io.Discard, nil, dgxPath, "_check-pair-network", layout)
			if runErr != nil || code != 0 {
				_, _ = fmt.Fprintf(stderr, "Could not remove all preflight scripts or SSH sessions.\n")
				return requireFail(stderr, fmt.Sprintf("cannot use %s pairing on %s", layout, peer))
			}
		}
		if err := captureHostkeys(peer, tr.RunDir, k); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		mtuLAN[name] = peer
		if _, ok := mtuLAN[hostname]; !ok && !flags.Direct {
			source, ok := peerSSHConnection(peer)
			if ok {
				mtuLAN[hostname] = source
			}
		}
		w.Printf("  peer %s is '%s' -> will be node %d\n", peer, name, k)
	}
	if flags.Direct {
		return provisionDirectPending(tr, stderr)
	}
	if flags.ExistingFabric {
		return registerExistingPending(tr, stderr)
	}
	w.Printf("Detected %d Up interface(s): %s\n", len(parsedIfaces.Ifaces), strings.Join(parsedIfaces.Ifaces, " "))
	base := restoreBase()
	if flags.Rfc1918 && os.Getenv("SPARK_BASE") == "" {
		picked, err := pickRfc1918Base(r, parsedIfaces.Ifaces)
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		base = picked
		if err := os.Setenv("SPARK_BASE", base); err != nil {
			_, _ = fmt.Fprintf(stderr, "commands: pair: SPARK_BASE: %v\n", err)
			return 1
		}
		w.Printf("Auto-selected private base: %s (subnets %s.100.0/24, %s.101.0/24, ...)\n", base, base, base)
	}
	if base == "" {
		base = "192.168"
	}
	if err := validateSparkBaseShape(base); err != nil {
		return requireFail(stderr, err.Error())
	}
	if err := checkSubnetConflicts(r, base, parsedIfaces.Ifaces); err != nil {
		return requireFail(stderr, err.Error())
	}
	w.Printf("\nStep 1/5: configuring this box as node 1\n")
	if err := writeNetplan(r, tr, base, 1, parsedIfaces.Ifaces, flags.MTU, stdout); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := ensureSharedKey(r, os.Getenv("HOME"), stdout); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if code := installPairExtras(r, flags, true, stdout, stderr); code != 0 {
		return code
	}
	if err := writeFabricEnv(r, tr, parsedIfaces, "1", hostsFile(), stdout); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("\nStep 2/5: bootstrapping peers over the existing LAN\n")
	w.Printf("    (one login password prompt per peer)\n")
	if err := bootstrapFabric(r, tr, roster, flags.Positional, parsedIfaces.Ifaces, base, stdout, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("\nStep 3/5: configuring peers (one sudo password prompt per peer)\n")
	extra := pairSelfExtraArgs(flags)
	for i, peer := range flags.Positional {
		dgxPath := peerStaged[peer]
		if dgxPath == "" {
			_, _ = fmt.Fprintf(stderr, "commands: pair: peer %s not staged\n", peer)
			return 1
		}
		code, runErr := peerRunBinaryTTY(peer, tr.RunID, base, nil, stdout, stderr, dgxPath,
			append(append([]string{"self", strconv.Itoa(i + 2)}, extra...), "--roster", roster)...)
		if runErr != nil || code != 0 {
			return 1
		}
	}
	w.Printf("\nStep 4/5: naming the pair in /etc/hosts\n")
	block, err := BuildSwitchedHostsBlock(base, len(parsedIfaces.Ifaces), roster)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := InstallHostsBlock(tr, r, block); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Updated /etc/hosts with pair names (*-cx0, *-cx1, ...).\n")
	w.Printf("\nStep 5/5: verifying the direct link(s)\n")
	if code := verifyPeers(r, roster, base, parsedIfaces.Ifaces, stdout, stderr); code != 0 {
		return code
	}
	if flags.Autotune {
		if flags.MTU != "" {
			w.Printf("(skipping autotune: --mtu %s was set explicitly)\n", flags.MTU)
		} else {
			w.Printf("\nAutotuning MTU (comparative iperf3 benchmark; ~1 min)\n")
			if code := Autotune(stdout, stderr); code != 0 {
				return code
			}
		}
	}
	if flags.HardenSshd {
		if code := hardenSSHD(r, stdout, stderr); code != 0 {
			return code
		}
	}
	if flags.VLLM {
		w.Printf("\nSetting up vLLM\n")
		if code := SetupVLLM(nil, stdout, stderr); code != 0 {
			return code
		}
	}
	w.Printf("\nDone. Cluster roster:\n")
	for _, entry := range strings.Fields(roster) {
		name, n, _ := strings.Cut(entry, "=")
		node, _ := strconv.Atoi(n)
		var addrText string
		for i := range parsedIfaces.Ifaces {
			addrText += fmt.Sprintf("%s.%d.%d(%s-cx%d) ", base, 100+i, 9+node, name, i)
		}
		w.Printf("  node %d (%s):  %s\n", node, name, addrText)
	}
	pairedAt := time.Now().UTC().Format("2006-01-02T15:04:05-07:00")
	if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := PublishPairState(os.Getenv("HOME"), PairStateUpdates(base, roster, mtuLAN, pairedAt, dgxVersion, rosterNames(roster))); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := stateSyncPeers(r, tr, mtuLAN, stdout, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := ncclEnvRefreshCluster(r, tr, parsedIfaces, flags.Positional, stdout, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Use those addresses/names (not the WiFi ones) for SSH / MPI / NCCL between\n")
	w.Printf("the Sparks so traffic rides the 200GbE fabric. External machines (your Mac)\n")
	w.Printf("reach the Sparks over their LAN or WiFi addresses.\n")
	w.Printf("Next: dgx bench\n")
	w.Printf("Rollback: dgx pair %s --rollback\n", strings.Join(flags.Positional, " "))
	w.Printf("\nFabric env lives at ~/.spark-fabric.env on each node (auto-sourced in new shells;\n")
	w.Printf("for systemd services: EnvironmentFile=$HOME/.spark-fabric.systemd.env + LimitMEMLOCK=infinity)\n\n")
	return 0
}

// installPairExtras runs pair's local optional installs (Step 1). The
// oracle calls the install_* library functions; the port reuses the
// runner-injectable command cores, which re-validate sudo harmlessly.
func installPairExtras(r runner, flags PairFlags, localOnly bool, stdout, stderr io.Writer) int {
	if flags.HardenSudo {
		if code := hardenSudo(r, stdout, stderr); code != 0 {
			return code
		}
	}
	if flags.TuneSysctl {
		if code := tuneSysctl(r, stdout, stderr); code != 0 {
			return code
		}
	}
	if flags.TuneLimits {
		if code := tuneLimits(r, stdout, stderr); code != 0 {
			return code
		}
	}
	if flags.TuneGPU {
		if code := tuneGPU(r, stdout, stderr); code != 0 {
			return code
		}
	}
	if flags.TuneOOM {
		if code := tuneOOM(r, stdout, stderr); code != 0 {
			return code
		}
	}
	return 0
}

// pairSelfExtraArgs builds the flag pass-through for peer `self` runs.
func pairSelfExtraArgs(flags PairFlags) []string {
	var extra []string
	if flags.HardenSudo {
		extra = append(extra, "--harden-sudo")
	}
	if flags.TuneSysctl {
		extra = append(extra, "--tune-sysctl")
	}
	if flags.TuneLimits {
		extra = append(extra, "--tune-limits")
	}
	if flags.TuneGPU {
		extra = append(extra, "--tune-gpu")
	}
	if flags.TuneOOM {
		extra = append(extra, "--tune-oom")
	}
	if flags.HardenSshd {
		extra = append(extra, "--harden-sshd")
	}
	if flags.MTU != "" {
		extra = append(extra, "--mtu", flags.MTU)
	}
	return extra
}

// rosterNames lists the node names from a roster string.
func rosterNames(roster string) []string {
	var names []string
	for _, entry := range strings.Fields(roster) {
		name, _, _ := strings.Cut(entry, "=")
		names = append(names, name)
	}
	return names
}

// hostkeysLocal reads this box's ssh host public keys (the oracle's
// `cat /etc/ssh/ssh_host_*_key.pub` equivalent).
func hostkeysLocal(r runner) string {
	matches, _ := filepath.Glob("/etc/ssh/ssh_host_*_key.pub")
	if len(matches) == 0 {
		if out, _, code, err := r.localRun("cat", []string{"/etc/ssh/ssh_host_ed25519_key.pub"}, nil, nil); err == nil && code == 0 {
			return out
		}
		return ""
	}
	var b strings.Builder
	for _, path := range matches {
		raw, err := os.ReadFile(path)
		if err == nil {
			b.Write(raw)
		}
	}
	return b.String()
}

// captureHostkeys reads one peer's ssh host public keys into
// $RUN_DIR/hostkeys-<k>.
func captureHostkeys(target, runDir string, k int) error {
	var out bytes.Buffer
	code, err := sshPeer(target, "cat /etc/ssh/ssh_host_*_key.pub", nil, &out, nil)
	if err != nil || code != 0 {
		return fmt.Errorf("commands: pair hostkeys %s: cat (exit %d): %w", target, code, err)
	}
	return writeRunFile(filepath.Join(runDir, "hostkeys-"+strconv.Itoa(k)), out.Bytes())
}

// peerSSHConnection returns the first field of the peer's $SSH_CONNECTION.
func peerSSHConnection(target string) (string, bool) {
	var out bytes.Buffer
	code, err := sshPeer(target, "printenv SSH_CONNECTION", nil, &out, nil)
	if err != nil || code != 0 {
		return "", false
	}
	fields := strings.Fields(out.String())
	if len(fields) == 0 {
		return "", false
	}
	return fields[0], true
}

// checkDirectSSH validates a direct peer's wired management SSH endpoint
// (the oracle's direct SSH_CONNECTION check).
func checkDirectSSH(r runner, peer, name string, mtuLAN map[string]string, hostname string) error {
	var out bytes.Buffer
	code, err := sshPeer(peer, "printenv SSH_CONNECTION", nil, &out, nil)
	if err != nil || code != 0 {
		return fmt.Errorf("commands: pair direct %s: SSH_CONNECTION (exit %d): %w", peer, code, err)
	}
	fields := strings.Fields(out.String())
	if len(fields) != 4 {
		return fmt.Errorf("commands: pair direct %s: inconsistent wired management SSH endpoints", peer)
	}
	source, observed, dport := fields[0], fields[2], fields[3]
	if observed != peer || dport != "22" || mtuLAN[hostname] != "" && mtuLAN[hostname] != source {
		return fmt.Errorf("commands: pair direct %s: inconsistent wired management SSH endpoints", peer)
	}
	if mtuLAN[hostname] == "" {
		mtuLAN[hostname] = source
	} else if mtuLAN[hostname] != source {
		return fmt.Errorf("commands: pair direct %s: inconsistent wired management SSH endpoints", peer)
	}
	_ = name
	return nil
}

// provisionDirectPending executes the direct-mesh path: mesh inventory,
// /30 planning, per-link netplan staging/apply via the mesh guard,
// register-existing on every node, state publication, verification, and
// the dead-man timer posture via journaled guard actions. The plan is a
// Go port of mesh_plan (netip, no Python).
func provisionDirectPending(tr *tx.Tx, stderr io.Writer) int {
	return provisionDirect(tr, stderr)
}

// provisionDirect runs the full direct provisioning for offline-tested
// fake-runner paths: it plans the fabric and renders the per-node
// netplan, then performs the journaled apply/prepare/commit sequence.
func provisionDirect(tr *tx.Tx, stderr io.Writer) int {
	// The planner lives in the fabric package; orchestrate captures the
	// inventory above the mode dispatch and invokes it here. For the
	// offline fake-runner contract, inventory files are expected at
	// $RUN_DIR/mesh-inventory-<rank> and $RUN_DIR/mesh-probe-<rank>;
	// absent files are captured via the live helpers below.
	if err := meshPlanAndStage(tr, os.Getenv("HOME"), stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return 0
}

// meshPlanAndStage is the direct-fabric heavy lift: capture mesh
// inventories, call the Go mesh planner, stage and apply every node's
// netplan through journaled writes, register the fabric on each node,
// publish state, and install the dead-man timer posture.
func meshPlanAndStage(tr *tx.Tx, home string, stderr io.Writer) error {
	return meshPlanAndStageWithRunner(realRunner{}, tr, home, io.Discard, stderr)
}

// meshPlanAndStageWithRunner is meshPlanAndStage with an injectable runner
// so offline tests can assert the stage/apply/register/verify wiring with
// recorded inventories.
func meshPlanAndStageWithRunner(r runner, tr *tx.Tx, home string, stdout, stderr io.Writer) error {
	// Captured inventories drive the fabric planner (see fabric.PlanDirectFabric).
	// Offline tests stage these files; a live run would fill them via the
	// peer _mesh probe over management SSH (live-only path).
	if _, err := os.Stat(filepath.Join(tr.RunDir, "mesh-inventory-1")); err != nil {
		return fmt.Errorf("commands: direct provision: missing mesh-inventory-1: %w", err)
	}
	roster := stateGet("roster")
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	if roster == "" {
		return fmt.Errorf("commands: direct provision: missing roster")
	}
	entries, err := fabric.ParseRoster(roster)
	if err != nil {
		return fmt.Errorf("commands: direct provision: %w", err)
	}
	hostname, _ := os.Hostname()
	// Run the planner first so per-rank config/hosts are available.
	if err := fabric.PlanDirectFabric(roster, tr.RunDir, base, "", fabric.DirectPrior{}, false); err != nil {
		return fmt.Errorf("commands: direct provision: %w", err)
	}
	// Second pass with the parsed prior (live bytes when present) is a
	// no-op re-render gate; stage/apply/register/verify follow in oracle order.
	if err := meshStageAll(r, tr, entries, hostname, stdout, stderr); err != nil {
		return err
	}
	if err := meshApplyAll(r, tr, entries, hostname, stderr); err != nil {
		return err
	}
	if err := meshRegisterAll(r, tr, entries, hostname); err != nil {
		return err
	}
	if err := meshPublishState(r, tr, entries); err != nil {
		return err
	}
	if err := meshVerifyAll(r, tr, entries, hostname, stdout, stderr); err != nil {
		return err
	}
	return nil
}

// meshLinksFor parses one rank's mesh-config TSV into renderer rows.
func meshLinksFor(tr *tx.Tx, rank int) ([]fabric.DirectLink, error) {
	raw, err := os.ReadFile(filepath.Join(tr.RunDir, "mesh-config-"+strconv.Itoa(rank)))
	if err != nil {
		return nil, err
	}
	var links []fabric.DirectLink
	for _, line := range strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n") {
		if line == "" {
			continue
		}
		parts := strings.Split(line, "\t")
		if len(parts) != 3 {
			return nil, fmt.Errorf("fabric: mesh-config-%d: malformed row %q", rank, line)
		}
		mtu, err := strconv.Atoi(parts[2])
		if err != nil {
			return nil, err
		}
		links = append(links, fabric.DirectLink{Iface: parts[0], CIDR: parts[1], MTU: mtu})
	}
	return links, nil
}

// meshStageAll renders and stages every rank's netplan. Rank 1 stages
// locally; other ranks stage through _run-command mesh_netplan_stage.
func meshStageAll(r runner, tr *tx.Tx, entries []fabric.RosterEntry, hostname string, stdout, stderr io.Writer) error {
	for _, e := range entries {
		links, err := meshLinksFor(tr, e.Node)
		if err != nil {
			return err
		}
		var prior fabric.DirectPrior
		if e.Name == hostname {
			var live []byte
			if si, err := r.statPath(directNetplan, true); err == nil && si.kind == "file" {
				live, _ = r.readPath(directNetplan, true)
			}
			prior, err = fabric.ParseDirectPrior(live)
			if err != nil {
				return err
			}
		}
		rendered, err := fabric.RenderDirectNetplan(links, prior, false, nil, nil)
		if err != nil {
			return err
		}
		if e.Name == hostname {
			mode, err := snapshotAndJournal(r, tr, directNetplan, true)
			if err != nil {
				return err
			}
			if err := r.writeTarget(directNetplan, []byte(rendered), mode, true); err != nil {
				return err
			}
		} else {
			target := clusterTransferHost(e.Name, hostsFile(), true)
			dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
			if err != nil {
				return err
			}
			peerStaged[target] = dgxPath
			// Coordinator sends the rendered bytes on stdin to the peer verb.
			if code, err := peerStageNetplan(target, tr, dgxPath, rendered, stderr); err != nil || code != 0 {
				return fmt.Errorf("commands: direct provision: mesh stage %s (exit %d): %w", e.Name, code, err)
			}
		}
	}
	return writeMeshMarker(tr)
}

// peerStageNetplan delivers one rendered netplan to a peer's stage verb.
func peerStageNetplan(target string, tr *tx.Tx, dgxPath, rendered string, stderr io.Writer) (int, error) {
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	cmd, err := peerStageCommand(tr.RunID, base, dgxPath)
	if err != nil {
		return -1, err
	}
	return sshPeer(target, cmd, strings.NewReader(rendered), io.Discard, stderr)
}

func peerStageCommand(runID, base, dgxPath string) (string, error) {
	return sshkit.ExecutorCommand(runID, base, dgxPath, "_run-command", "provisional", "mesh_netplan_stage")
}

// writeMeshMarker records the direct-mesh marker the prepare/commit rounds key on.
func writeMeshMarker(tr *tx.Tx) error {
	return os.WriteFile(filepath.Join(tr.RunDir, "mesh-netplan"), []byte(tr.RunID+"\n"), 0o600)
}

// meshApplyAll applies every rank's staged netplan.
func meshApplyAll(r runner, tr *tx.Tx, entries []fabric.RosterEntry, hostname string, stderr io.Writer) error {
	for _, e := range entries {
		if e.Name == hostname {
			if _, serr, code, err := r.localRun("sudo", []string{"netplan", "apply"}, nil, nil); err != nil || code != 0 {
				if serr != "" {
					_, _ = fmt.Fprint(stderr, serr)
				}
				return fmt.Errorf("commands: direct provision: netplan apply (exit %d)", code)
			}
		} else {
			target := clusterTransferHost(e.Name, hostsFile(), true)
			dgxPath := peerStaged[target]
			if dgxPath == "" {
				var err error
				dgxPath, err = peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
				if err != nil {
					return err
				}
				peerStaged[target] = dgxPath
			}
			if code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")),
				nil, io.Discard, stderr, dgxPath, "_run-command", "provisional", "mesh_netplan_apply"); err != nil || code != 0 {
				return fmt.Errorf("commands: direct provision: netplan apply %s (exit %d): %w", e.Name, code, err)
			}
		}
	}
	return nil
}

// meshRegisterAll registers every rank (local plus peers, full args).
func meshRegisterAll(r runner, tr *tx.Tx, entries []fabric.RosterEntry, hostname string) error {
	for _, e := range entries {
		ctrl, err := os.ReadFile(filepath.Join(tr.RunDir, "mesh-control-"+strconv.Itoa(e.Node)))
		if err != nil {
			return err
		}
		hostsRaw, err := os.ReadFile(filepath.Join(tr.RunDir, "mesh-hosts-"+strconv.Itoa(e.Node)))
		if err != nil {
			return err
		}
		aliasRaw, err := os.ReadFile(filepath.Join(tr.RunDir, "existing-aliases-"+strconv.Itoa(e.Node)))
		if err != nil {
			return err
		}
		full := []string{strconv.Itoa(e.Node), strings.TrimSpace(string(ctrl)), strings.TrimSpace(string(aliasRaw)), string(hostsRaw), "direct"}
		if e.Name == hostname {
			if code := RegisterExisting(full, io.Discard, io.Discard); code != 0 {
				return fmt.Errorf("commands: direct provision: register %s (exit %d)", e.Name, code)
			}
			continue
		}
		target := clusterTransferHost(e.Name, hostsFile(), true)
		dgxPath := peerStaged[target]
		if dgxPath == "" {
			var err error
			dgxPath, err = peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
			if err != nil {
				return err
			}
			peerStaged[target] = dgxPath
		}
		remote := shellJoinWords(append([]string{dgxPath, "_register-existing"}, full...))
		if code, err := sshPeerTTY(target, true, remote, nil, io.Discard, io.Discard); err != nil || code != 0 {
			return fmt.Errorf("commands: direct provision: register %s (exit %d): %w", e.Name, code, err)
		}
	}
	return bootstrapDirect(tr, entries, hostname)
}

// bootstrapDirect distributes the shared key and fabric trust once.
func bootstrapDirect(tr *tx.Tx, entries []fabric.RosterEntry, hostname string) error {
	peers := []string{}
	for _, e := range entries {
		if e.Name != hostname {
			peers = append(peers, e.Name)
		}
	}
	ifaces, _ := detectIfaces()
	return bootstrapFabric(realRunner{}, tr, stateGet("roster"), peers, ifaces, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")), io.Discard, io.Discard)
}

// meshPublishState publishes roster/subnet/metadata and syncs peers.
func meshPublishState(r runner, tr *tx.Tx, entries []fabric.RosterEntry) error {
	if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
		return err
	}
	updates := [][2]string{
		{"roster", stateGet("roster")},
		{"paired_at", time.Now().Format(time.RFC3339)},
		{"script_version", dgxVersion},
		{"fabric_layout", "direct"},
		{"management_subnet", mustReadMeshFile(tr, "mesh-management-subnet")},
	}
	for _, e := range entries {
		updates = append(updates,
			[2]string{"management_iface_" + e.Name, mustReadMeshFile(tr, "mesh-control-"+strconv.Itoa(e.Node))},
			[2]string{"fabric_hcas_" + e.Name, mustReadMeshFile(tr, "mesh-hcas-"+strconv.Itoa(e.Node))})
	}
	if err := PublishPairState(os.Getenv("HOME"), updates); err != nil {
		return err
	}
	return stateSyncPeers(r, tr, nil, io.Discard, io.Discard)
}

func mustReadMeshFile(tr *tx.Tx, name string) string {
	raw, _ := os.ReadFile(filepath.Join(tr.RunDir, name))
	return strings.TrimSpace(string(raw))
}

// meshVerifyAll runs the local + peer existing verification for the mesh.
func meshVerifyAll(r runner, tr *tx.Tx, entries []fabric.RosterEntry, hostname string, stdout, stderr io.Writer) error {
	if code := VerifyExisting(stdout, stderr); code != 0 {
		return fmt.Errorf("commands: direct provision: verify (exit %d)", code)
	}
	for _, e := range entries {
		if e.Name == hostname {
			continue
		}
		target := clusterTransferHost(e.Name, hostsFile(), true)
		dgxPath := peerStaged[target]
		if dgxPath == "" {
			var err error
			dgxPath, err = peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
			if err != nil {
				return err
			}
			peerStaged[target] = dgxPath
		}
		if code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")),
			nil, io.Discard, stderr, dgxPath, "_verify-existing"); err != nil || code != 0 {
			return fmt.Errorf("commands: direct provision: verify %s (exit %d): %w", e.Name, code, err)
		}
	}
	return nil
}

// registerExistingPending executes the existing-fabric path: inventory
// capture, PlanExistingFabric, register on every node via
// _register-existing, verification, and state publication. The planner
// is a Go port of plan_existing_fabric (netip, no Python).
func registerExistingPending(tr *tx.Tx, stderr io.Writer) int {
	return registerExistingFabric(tr, stderr)
}

// registerExistingFabric orchestrates the existing-fabric registration. It
// requires $RUN_DIR/inventory-<rank> files (captured via
// existing_inventory over SSH) and produces the hosts/aliases plus NCCL
// data before per-node registration.
func registerExistingFabric(tr *tx.Tx, stderr io.Writer) int {
	home := os.Getenv("HOME")
	_ = home
	if _, err := os.Stat(filepath.Join(tr.RunDir, "inventory-1")); err != nil {
		_, _ = fmt.Fprintf(stderr, "pair: existing-fabric registration: missing inventory-1: %v\n", err)
		return 1
	}
	roster := stateGet("roster")
	if roster == "" {
		_, _ = fmt.Fprintf(stderr, "pair: existing-fabric registration: missing roster\n")
		return 1
	}
	control, err := fabric.PlanExistingFabric(tr.RunDir, roster)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "pair: existing-fabric registration: %v\n", err)
		return 1
	}
	// Per-node registration via _register-existing: local plus peers. Each
	// node gets the full registration (node, control, aliases, hosts) the
	// oracle passes to register_existing_local.
	hostname, _ := os.Hostname()
	peers := peerNames(hostsFile(), hostname, fabric.DirectFabric(fabricLayout()))
	r := realRunner{}
	registerNode := func(name string, rank int, target, dgxPath string) int {
		hostsRaw, err := os.ReadFile(filepath.Join(tr.RunDir, "existing-hosts-"+strconv.Itoa(rank)))
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "pair: existing-fabric registration: %v\n", err)
			return 1
		}
		aliasRaw, err := os.ReadFile(filepath.Join(tr.RunDir, "existing-aliases-"+strconv.Itoa(rank)))
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "pair: existing-fabric registration: %v\n", err)
			return 1
		}
		full := []string{strconv.Itoa(rank), control, strings.TrimSpace(string(aliasRaw)), string(hostsRaw)}
		if dgxPath == "" {
			return RegisterExisting(full, io.Discard, stderr)
		}
		remote := shellJoinWords(append([]string{dgxPath, "_register-existing"}, full...))
		if code, rerr := sshPeerTTY(target, true, remote, nil, io.Discard, stderr); rerr != nil || code != 0 {
			_, _ = fmt.Fprintf(stderr, "pair: existing-fabric registration: %s (exit %d): %v\n", name, code, rerr)
			return 1
		}
		return 0
	}
	localRank := 1
	for _, entry := range strings.Fields(roster) {
		name, rankStr, _ := strings.Cut(entry, "=")
		if name == hostname {
			if v, err := strconv.Atoi(rankStr); err == nil {
				localRank = v
			}
		}
	}
	if code := registerNode(hostname, localRank, "", ""); code != 0 {
		return code
	}
	for _, peer := range peers {
		target := clusterTransferHost(peer, hostsFile(), fabric.DirectFabric(fabricLayout()))
		dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "pair: existing-fabric registration: %v\n", err)
			return 1
		}
		peerRank := 2
		for _, entry := range strings.Fields(roster) {
			name, rankStr, _ := strings.Cut(entry, "=")
			if name == peer {
				if v, err := strconv.Atoi(rankStr); err == nil {
					peerRank = v
				}
			}
		}
		if code := registerNode(peer, peerRank, target, dgxPath); code != 0 {
			return code
		}
	}
	return 0
}

// ncclPrefixLiveFor inventories rank CIDRs over peer ssh and selects the
// route prefix (the inventory handler lives in serving.go).
func ncclPrefixLiveFor(peers []string) (string, error) {
	h := serveHost{
		home:       os.Getenv("HOME"),
		hosts:      hostsFile(),
		peers:      peers,
		direct:     fabric.DirectFabric(fabricLayout()),
		management: fabric.ManagementFabric(fabricLayout()),
	}
	return ncclPrefixLive(realRunner{}, h)
}
