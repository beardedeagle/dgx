package commands

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/netip"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
	cryptossh "golang.org/x/crypto/ssh"
)

// Pair and self coordinate peer discovery, provisioning or adoption, trust,
// verification, and state publication. Direct provisioning observes links
// before staging Netplan on each rank.
//
// Divergences from the oracle, deliberate and documented:
//   - Host tuning "install_*" steps call the existing runner-injectable
//     command cores (hardenSudo, tuneSysctl, ...), which re-validate sudo;
//     cmd_pair already validated it once.
//   - OS-level fingerprint/hostkey capture reads through ssh output
//     capture, not file redirection to $RUN_DIR.

// restoreBase mirrors restore_base: DGX_BASE, then state base, then the
// first two octets of the recorded FABRIC_IP0. The winner is exported as
// DGX_BASE so later rfc1918 picks and ssh refreshes keep this base.
func restoreBase() string {
	if base := os.Getenv("DGX_BASE"); base != "" {
		return base
	}
	if base := stateGet("base"); base != "" {
		_ = os.Setenv("DGX_BASE", base)
		return base
	}
	if raw, err := os.ReadFile(filepath.Join(os.Getenv("HOME"), ".spark-fabric.env")); err == nil {
		for _, line := range strings.Split(string(raw), "\n") {
			if !strings.HasPrefix(line, "export DGX_FABRIC_IP0=\"") {
				continue
			}
			ip := strings.TrimSuffix(strings.TrimPrefix(line, "export DGX_FABRIC_IP0=\""), "\"")
			parts := strings.Split(ip, ".")
			if len(parts) >= 2 {
				base := parts[0] + "." + parts[1]
				_ = os.Setenv("DGX_BASE", base)
				return base
			}
		}
	}
	return ""
}

// routeInventory records all IPv4 tables and the active QSFP interface indices.
func routeInventory(r runner, ifaces []string) ([]netlink.Route, map[int32]bool, error) {
	links, err := r.networkLinks()
	if err != nil {
		return nil, nil, err
	}
	permitted := make(map[int32]bool, len(ifaces))
	for _, link := range links {
		if slices.Contains(ifaces, link.Name) {
			permitted[link.Index] = true
		}
	}
	routes, err := r.networkRoutes(false)
	return routes, permitted, err
}

// routeConflict rejects overlapping non-default routes unless all their
// outputs are on the selected QSFP interfaces.
func routeConflict(candidate netip.Prefix, routes []netlink.Route, permitted map[int32]bool) bool {
	for _, route := range routes {
		if route.Destination.Bits() == 0 || !candidate.Overlaps(route.Destination) {
			continue
		}
		switch route.Type {
		case netlink.RouteUnicast, netlink.RouteLocal, netlink.RouteBroadcast:
		default:
			return true
		}
		if len(route.Nexthops) == 0 {
			if !permitted[route.Output] {
				return true
			}
			continue
		}
		for _, output := range route.Nexthops {
			if !permitted[output] {
				return true
			}
		}
	}
	return false
}

// checkSubnetConflicts mirrors check_subnet_conflicts: each interface
// subnet must not overlap a blocking route. Errors carry the oracle's die
// text verbatim (the caller applies requireFail).
func checkSubnetConflicts(r runner, base string, ifaces []string) error {
	routes, permitted, err := routeInventory(r, ifaces)
	if err != nil {
		return routeInspectionError()
	}
	for i := range ifaces {
		subnet := fmt.Sprintf("%s.%d.0/24", base, 100+i)
		candidate, err := netip.ParsePrefix(subnet)
		if err != nil {
			return routeInspectionError()
		}
		if routeConflict(candidate, routes, permitted) {
			return fmt.Errorf("%s overlaps an existing non-QSFP or blocking route. Re-run with --rfc1918 to auto-pick a free 10.* base.", subnet) //nolint:staticcheck // verbatim oracle diagnostic
		}
	}
	return nil
}

func routeInspectionError() error {
	return fmt.Errorf("could not inspect IPv4 routes; refusing subnet selection.") //nolint:staticcheck // verbatim oracle diagnostic
}

// pickRfc1918Base picks the first 10.<second> base (200..250) with
// no conflicting route on any interface subnet.
func pickRfc1918Base(r runner, ifaces []string) (string, error) {
	routes, permitted, err := routeInventory(r, ifaces)
	if err != nil {
		return "", routeInspectionError()
	}
	for second := 200; second <= 250; second++ {
		bad := false
		for i := range ifaces {
			if i > 155 {
				return "", routeInspectionError()
			}
			candidate := netip.PrefixFrom(netip.AddrFrom4([4]byte{10, byte(second), byte(100 + i), 0}), 24)
			if routeConflict(candidate, routes, permitted) {
				bad = true
				break
			}
		}
		if !bad {
			return "10." + strconv.Itoa(second), nil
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
	if err := tr.Journal("apply_netplan"); err != nil {
		return err
	}
	if _, err := snapshotAndJournal(r, tr, netplanFile, true); err != nil {
		return err
	}
	if err := r.writeTarget(netplanFile, []byte(content), 0o600, true); err != nil {
		return err
	}
	if err := applyNetplan(r); err != nil {
		return fmt.Errorf("commands: netplan %s: apply: %w", netplanFile, err)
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
		var aliases string
		aliasFile := filepath.Join(runDir, "existing-aliases-"+node)
		if raw, err := os.ReadFile(aliasFile); err == nil {
			aliases = strings.TrimSpace(string(raw))
		} else if os.IsNotExist(err) {
			var switched []string
			for i := range ifaces {
				switched = append(switched, fmt.Sprintf("%s-cx%d,%s.%d.%d", name, i, base, 100+i, 9+nodeNum))
			}
			aliases = strings.Join(switched, ",")
		} else {
			return "", err
		}
		if aliases == "" || strings.ContainsAny(aliases, " \t\r\n") {
			return "", fmt.Errorf("commands: fabric trust %s: invalid host key aliases", name)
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
			b.WriteString(aliases)
			b.WriteString(" ")
			b.WriteString(key)
			b.WriteString("\n")
		}
	}
	return b.String(), nil
}

type sharedKeyPair struct {
	Private []byte
	Public  []byte
}

func installFabricKey(r runner, tr *tx.Tx, input io.Reader) error {
	if tr == nil || tr.Decision != tx.DecisionPending {
		return fmt.Errorf("install fabric key requires a pending transaction")
	}
	const limit = 64 << 10
	raw, err := io.ReadAll(io.LimitReader(input, limit+1))
	if err != nil {
		return err
	}
	var key sharedKeyPair
	if len(raw) > limit || json.Unmarshal(raw, &key) != nil {
		return fmt.Errorf("invalid fabric key payload")
	}
	signer, err := cryptossh.ParsePrivateKey(key.Private)
	if err != nil {
		return fmt.Errorf("invalid fabric private key")
	}
	public, _, options, rest, err := cryptossh.ParseAuthorizedKey(key.Public)
	if err != nil || len(options) != 0 || len(bytes.TrimSpace(rest)) != 0 ||
		!bytes.Equal(public.Marshal(), signer.PublicKey().Marshal()) {
		return fmt.Errorf("fabric public key does not match its private key")
	}
	priv, pub := SharedKeyPaths(os.Getenv("HOME"))
	if _, err := snapshotAndJournal(r, tr, priv, false); err != nil {
		return err
	}
	mode, err := snapshotAndJournal(r, tr, pub, false)
	if err != nil {
		return err
	}
	if err := r.writeTarget(priv, key.Private, 0o600, false); err != nil {
		return err
	}
	return r.writeTarget(pub, key.Public, mode, false)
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
	keyPayload, err := json.Marshal(sharedKeyPair{Private: privBytes, Public: pubBytes})
	if err != nil {
		return err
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
		if code, err := peerRunBinary(target, tr.RunID, base, bytes.NewReader(keyPayload), io.Discard, stderr,
			dgxPath, "_run-command", "provisional", "pair_shared_key"); err != nil || code != 0 {
			return fmt.Errorf("commands: fabric bootstrap %s: write shared key (exit %d): %w", target, code, err)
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
		return err
	}
	staged := filepath.Join(tr.RunDir, "state-publication")
	if err := writeRunFile(staged, raw); err != nil {
		return err
	}
	sum := sha256.Sum256(raw)
	digest := hex.EncodeToString(sum[:])
	hostname, _ := os.Hostname()
	layout := fabricLayout()
	direct := fabric.DirectFabric(layout) || registeredExistingCycle(os.Getenv("HOME"), hostname)
	for _, peer := range peerNames(hostsFile(), hostname, direct) {
		if peer == "" {
			continue
		}
		target := mtuLAN[peer]
		if target == "" {
			target = clusterTransferHost(peer, hostsFile(), direct)
		}
		if _, ok := peerStaged[target]; !ok {
			dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")))
			if err != nil {
				return err
			}
			peerStaged[target] = dgxPath
		}
		dgxPath := peerStaged[target]
		code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")),
			bytes.NewReader(raw), io.Discard, nil, dgxPath, "_state-publish", digest)
		if err != nil || code != 0 {
			return fmt.Errorf("commands: state sync %s: _state-publish (exit %d): %w", target, code, err)
		}
	}
	_ = stdout
	return nil
}

// ncclEnvRefreshCluster refreshes each node's fabric environment, selecting
// the live NCCL route prefix on management fabrics when none is recorded.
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
	// Reuse the staged management routes because rollback can remove fabric addresses.
	for _, target := range peers {
		if _, ok := peerStaged[target]; !ok {
			dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")))
			if err != nil {
				return err
			}
			peerStaged[target] = dgxPath
		}
		dgxPath := peerStaged[target]
		code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")),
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
	if flags.Rfc1918 && os.Getenv("DGX_BASE") == "" {
		picked, err := pickRfc1918Base(r, parsed.Ifaces)
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		base = picked
		if err := os.Setenv("DGX_BASE", base); err != nil {
			_, _ = fmt.Fprintf(stderr, "commands: pair: DGX_BASE: %v\n", err)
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
		if err := ensureSharedKey(r, tr, os.Getenv("HOME"), stdout); err != nil {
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

// pairOrchestrate discovers peers and provisions or registers the selected
// fabric layout. Switched pairing also runs the selected setup and tuning.
func pairOrchestrate(r runner, flags PairFlags, tr *tx.Tx, parsedIfaces fabric.ParsedIfaces, stdout, stderr io.Writer) (status int) {
	w := &printer{w: stdout}
	hostname, _ := os.Hostname()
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
	var preflightTargets []string
	preflight := true
	defer func() {
		if !preflight || status == 0 {
			return
		}
		failed := false
		for _, target := range preflightTargets {
			if dgxPath := peerStaged[target]; dgxPath != "" {
				if err := cleanupRecordedPeerStage(tr.RunDir, target, dgxPath, stderr); err != nil {
					_, _ = fmt.Fprintf(stderr, "peer cleanup on %s: %v\n", target, err)
					failed = true
					continue
				}
				delete(peerStaged, target)
			}
		}
		if failed {
			_, _ = fmt.Fprintln(stderr, "Could not remove all preflight scripts or SSH sessions.")
		}
	}()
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
		name, ok := pairPeerHostname(peer)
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
			dgxPath, err := stageRunPeer(tr, peer)
			if err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
			preflightTargets = append(preflightTargets, peer)
			base := ResolveBase(os.Getenv("DGX_BASE"), stateGet("base"))
			code, runErr := peerRunBinaryTTY(peer, tr.RunID, base, nil, io.Discard, nil, dgxPath, "_check-pair-network", layout)
			if runErr != nil || code != 0 {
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
	preflight = false
	if flags.Direct {
		if err := provisionDirect(r, tr, flags, roster, hostname, mtuLAN, stdout, stderr); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	}
	if flags.ExistingFabric {
		if err := registerExistingFabric(r, tr, roster, hostname, flags.Positional, mtuLAN, parsedIfaces, stdout, stderr); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	}
	w.Printf("Detected %d Up interface(s): %s\n", len(parsedIfaces.Ifaces), strings.Join(parsedIfaces.Ifaces, " "))
	base := restoreBase()
	if flags.Rfc1918 && os.Getenv("DGX_BASE") == "" {
		picked, err := pickRfc1918Base(r, parsedIfaces.Ifaces)
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		base = picked
		if err := os.Setenv("DGX_BASE", base); err != nil {
			_, _ = fmt.Fprintf(stderr, "commands: pair: DGX_BASE: %v\n", err)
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
	if err := ensureSharedKey(r, tr, os.Getenv("HOME"), stdout); err != nil {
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
	var pathsOutput, out bytes.Buffer
	list := shellJoinWords([]string{"find", "/etc/ssh", "-maxdepth", "1", "-name", "ssh_host_*_key.pub", "-print0"})
	code, err := sshPeer(target, list, nil, &pathsOutput, nil)
	if err != nil || code != 0 {
		return fmt.Errorf("commands: pair hostkeys %s: find (exit %d): %w", target, code, err)
	}
	paths := strings.Split(strings.TrimSuffix(pathsOutput.String(), "\x00"), "\x00")
	for _, path := range paths {
		if dir, base := filepath.Split(path); dir != "/etc/ssh/" ||
			!strings.HasPrefix(base, "ssh_host_") || !strings.HasSuffix(base, "_key.pub") ||
			strings.ContainsAny(base, "\r\n") {
			return fmt.Errorf("commands: pair hostkeys %s: invalid host key path", target)
		}
	}
	sort.Strings(paths)
	code, err = sshPeer(target, shellJoinWords(append([]string{"cat", "--"}, paths...)), nil, &out, nil)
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
	sourceIP, parseErr := netip.ParseAddr(source)
	sourcePort, portErr := strconv.ParseUint(fields[1], 10, 16)
	if observed != peer || dport != "22" || parseErr != nil || !sourceIP.Is4() || portErr != nil || sourcePort == 0 ||
		mtuLAN[hostname] != "" && mtuLAN[hostname] != source {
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

// provisionDirect captures every participant over its management session.
// The root guards stage independently before any node applies Netplan.
func provisionDirect(r runner, tr *tx.Tx, flags PairFlags, roster, hostname string, targets map[string]string, stdout, stderr io.Writer) error {
	entries, err := fabric.ParseRoster(roster)
	if err != nil {
		return err
	}
	base := ResolveBase(os.Getenv("DGX_BASE"), stateGet("base"))
	for _, peer := range flags.Positional {
		if _, err := peerPrepareForLayout(r, tr, peer, tr.RunID, base, "direct"); err != nil {
			return err
		}
	}
	invoke := func(entry fabric.RosterEntry, tty bool, stdin io.Reader, output io.Writer, args ...string) error {
		if entry.Name == hostname {
			return meshNodeCommand(r, tr, args, stdin, output)
		}
		target := targets[entry.Name]
		run := peerRunBinary
		if tty {
			run = peerRunBinaryTTY
		}
		command := append([]string{"_run-command", "provisional"}, args...)
		if code, err := run(target, tr.RunID, base, stdin, output, stderr, peerStaged[target], command...); err != nil || code != 0 {
			return fmt.Errorf("%s on %s (exit %d): %v", args[0], entry.Name, code, err)
		}
		return nil
	}
	capture := func(entry fabric.RosterEntry, file string, args ...string) error {
		var out bytes.Buffer
		if err := invoke(entry, false, nil, &out, args...); err != nil {
			return err
		}
		return writeRunFile(filepath.Join(tr.RunDir, file+"-"+strconv.Itoa(entry.Node)), out.Bytes())
	}
	takeover := "0"
	if flags.TakeoverSync {
		takeover = "1"
	}
	woke := false
	for _, entry := range entries {
		if err := invoke(entry, true, nil, io.Discard, "mesh_wake", takeover); err != nil {
			return err
		}
		var out bytes.Buffer
		if err := invoke(entry, false, nil, &out, "mesh_woke_count"); err != nil {
			return err
		}
		count, err := strconv.Atoi(strings.TrimSpace(out.String()))
		if err != nil || count < 0 {
			return fmt.Errorf("invalid wake result on %s", entry.Name)
		}
		woke = woke || count > 0
	}
	if woke {
		if err := waitMeshTraining(20 * time.Second); err != nil {
			return err
		}
	}
	var secret [16]byte
	if _, err := rand.Read(secret[:]); err != nil {
		return fmt.Errorf("generate direct-link discovery key: %w", err)
	}
	key := hex.EncodeToString(secret[:])
	for _, entry := range entries {
		if err := capture(entry, "mesh-inventory", "mesh_inventory", targets[entry.Name]); err != nil {
			return err
		}
		if err := invoke(entry, false, strings.NewReader(key), io.Discard, "mesh_probe_key"); err != nil {
			return err
		}
		if err := invoke(entry, true, nil, io.Discard, "mesh_start_probe"); err != nil {
			return err
		}
	}
	if err := waitMeshTraining(3 * time.Second); err != nil {
		return err
	}
	for _, entry := range entries {
		if err := capture(entry, "mesh-probe", "mesh_finish_probe"); err != nil {
			return err
		}
		if err := invoke(entry, true, nil, io.Discard, "mesh_restore_probe_ports"); err != nil {
			return err
		}
	}
	if err := fabric.PlanDirectFabric(roster, tr.RunDir, os.Getenv("DGX_BASE"), flags.MTU, fabric.DirectPrior{}, false); err != nil {
		return err
	}
	read := func(file string, entry fabric.RosterEntry) (string, error) {
		raw, err := os.ReadFile(filepath.Join(tr.RunDir, file+"-"+strconv.Itoa(entry.Node)))
		return strings.TrimSuffix(string(raw), "\n"), err
	}
	cidrs, err := os.ReadFile(filepath.Join(tr.RunDir, "nccl-cidrs"))
	if err != nil {
		return err
	}
	prefix, err := nccl.SelectRoute(string(cidrs))
	if err != nil {
		return err
	}
	subnet, err := os.ReadFile(filepath.Join(tr.RunDir, "mesh-management-subnet"))
	if err != nil {
		return err
	}
	pairedAt := time.Now().Format(time.RFC3339)
	updates := [][2]string{
		{"roster", roster}, {"paired_at", pairedAt}, {"script_version", dgxVersion},
		{"management_subnet", strings.TrimSpace(string(subnet))}, {"nccl_route_prefix", prefix},
	}
	pathsByHost := make(map[string]string, len(entries))
	var aliases []string
	for _, entry := range entries {
		aliases = append(aliases, entry.Name+"-mgmt")
		rows, err := read("mesh-config", entry)
		if err != nil {
			return err
		}
		paths, err := read("mesh-links", entry)
		if err != nil {
			return err
		}
		pathsByHost[entry.Name] = paths
		_, _ = fmt.Fprintf(stdout, "%s direct paths (interface, local address, peer, peer address, peer MAC):\n%s\n", entry.Name, paths)
		if err := invoke(entry, true, nil, stdout, "mesh_netplan_stage", takeover, targets[entry.Name], rows); err != nil {
			return err
		}
		control, err := read("mesh-control", entry)
		if err != nil {
			return err
		}
		hcas, err := read("mesh-hcas", entry)
		if err != nil {
			return err
		}
		updates = append(updates, [2]string{"management_iface_" + entry.Name, control},
			[2]string{"fabric_hcas_" + entry.Name, hcas}, [2]string{"mtu_lan_" + entry.Name, targets[entry.Name]})
	}
	for _, entry := range entries {
		if err := invoke(entry, true, nil, stdout, "mesh_netplan_apply"); err != nil {
			return err
		}
	}
	for _, entry := range entries {
		control, err := read("mesh-control", entry)
		if err != nil {
			return err
		}
		hosts, err := read("mesh-hosts", entry)
		if err != nil {
			return err
		}
		args := []string{strconv.Itoa(entry.Node), control, strings.Join(aliases, " "), hosts, "direct"}
		if entry.Name == hostname {
			if code := registerExisting(r, args, hostsFile, stdout, stderr); code != 0 {
				return fmt.Errorf("register %s (exit %d)", entry.Name, code)
			}
			if err := bootstrapFabric(r, tr, roster, flags.Positional, nil, base, stdout, stderr); err != nil {
				return err
			}
		} else {
			target := targets[entry.Name]
			if code, err := peerRunBinaryTTY(target, tr.RunID, base, nil, stdout, stderr, peerStaged[target],
				append([]string{"_register-existing"}, args...)...); err != nil || code != 0 {
				return fmt.Errorf("register %s (exit %d): %v", entry.Name, code, err)
			}
		}
	}
	topology, err := fabric.EncodeDirectTopology(pairedAt, entries, pathsByHost)
	if err != nil {
		return err
	}
	if err := PublishPairState(os.Getenv("HOME"), append(updates, [2]string{directTopologyKey, topology})); err != nil {
		return err
	}
	if err := stateSyncPeers(r, tr, targets, stdout, stderr); err != nil {
		return err
	}
	parsed, err := ifaceScan()
	if err != nil {
		return err
	}
	if err := ncclEnvRefreshCluster(r, tr, parsed, flags.Positional, stdout, stderr); err != nil {
		return err
	}
	for _, entry := range entries {
		if entry.Name == hostname {
			if code := verifyExisting(r, hostsFile, stdout, stderr); code != 0 {
				return fmt.Errorf("verify %s (exit %d)", entry.Name, code)
			}
		} else {
			target := targets[entry.Name]
			if code, err := peerRunBinary(target, tr.RunID, base, nil, stdout, stderr, peerStaged[target], "_verify-existing"); err != nil || code != 0 {
				return fmt.Errorf("verify %s (exit %d): %v", entry.Name, code, err)
			}
		}
		if err := invoke(entry, false, nil, stdout, "mesh_verify_links", pathsByHost[entry.Name]); err != nil {
			return err
		}
	}
	_, _ = fmt.Fprintf(stdout, "Verified direct fabric on %d nodes.\n", len(entries))
	return nil
}

func waitMeshTraining(duration time.Duration) error {
	select {
	case <-commandContext().Done():
		return commandContext().Err()
	case <-time.After(duration):
		return nil
	}
}

// registerExistingFabric captures the live inventory before installing
// any host entries. Management sessions remain the recovery path.
func registerExistingFabric(r runner, tr *tx.Tx, roster, hostname string, peers []string, targets map[string]string, parsed fabric.ParsedIfaces, stdout, stderr io.Writer) error {
	entries, err := fabric.ParseRoster(roster)
	if err != nil {
		return err
	}
	base := ResolveBase(os.Getenv("DGX_BASE"), stateGet("base"))
	for _, e := range entries {
		var inventory []byte
		if e.Name == hostname {
			inventory, err = captureExistingInventory(r, targets[hostname])
		} else {
			target := targets[e.Name]
			var output bytes.Buffer
			code, runErr := peerRunBinary(target, tr.RunID, base, nil, &output, stderr, peerStaged[target], "_existing-inventory")
			if runErr != nil || code != 0 {
				return fmt.Errorf("existing fabric inventory %s (exit %d): %v", e.Name, code, runErr)
			}
			inventory = output.Bytes()
		}
		if err != nil {
			return fmt.Errorf("existing fabric inventory %s: %w", e.Name, err)
		}
		if err := writeRunFile(filepath.Join(tr.RunDir, "inventory-"+strconv.Itoa(e.Node)), inventory); err != nil {
			return err
		}
	}
	control, err := fabric.PlanExistingFabric(tr.RunDir, roster)
	if err != nil {
		return err
	}
	cidrs, err := os.ReadFile(filepath.Join(tr.RunDir, "nccl-cidrs"))
	if err != nil {
		return err
	}
	prefix, err := nccl.SelectRoute(string(cidrs))
	if err != nil {
		return err
	}
	links := make(map[string]string, len(entries))
	for _, entry := range entries {
		path := filepath.Join(tr.RunDir, fmt.Sprintf("mesh-links-%d", entry.Node))
		rows, err := os.ReadFile(path)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return err
		}
		links[entry.Name] = string(rows)
	}
	pairedAt := time.Now().Format(time.RFC3339)
	var topology string
	if len(links) > 0 {
		if prefix == "incompatible" {
			return fmt.Errorf("existing cycle requires one NCCL IPv4 prefix that distinguishes every rail")
		}
		topology, err = fabric.EncodeDirectTopology(pairedAt, entries, links)
		if err != nil {
			return err
		}
	}
	var aliases []string
	for _, e := range entries {
		aliases = append(aliases, e.Name+"-mgmt")
	}
	updates := [][2]string{
		{"roster", roster}, {"paired_at", pairedAt},
		{"script_version", dgxVersion}, {"nccl_route_prefix", prefix},
	}
	for _, e := range entries {
		raw, err := os.ReadFile(filepath.Join(tr.RunDir, "existing-hosts-"+strconv.Itoa(e.Node)))
		if err != nil {
			return err
		}
		args := []string{strconv.Itoa(e.Node), control, strings.Join(aliases, " "), strings.TrimSuffix(string(raw), "\n")}
		updates = append(updates, [2]string{"mtu_lan_" + e.Name, hostsIP(args[3], e.Name+"-mgmt")})
		if e.Name == hostname {
			if code := registerExisting(r, args, hostsFile, stdout, stderr); code != 0 {
				return fmt.Errorf("register %s (exit %d)", e.Name, code)
			}
			if err := bootstrapFabric(r, tr, roster, peers, nil, base, stdout, stderr); err != nil {
				return err
			}
			continue
		}
		target := targets[e.Name]
		dgxPath := peerStaged[target]
		cmd := append([]string{"_register-existing"}, args...)
		if code, err := peerRunBinaryTTY(target, tr.RunID, base, nil, stdout, stderr, dgxPath, cmd...); err != nil || code != 0 {
			return fmt.Errorf("register %s (exit %d): %v", e.Name, code, err)
		}
	}
	if code := verifyExisting(r, hostsFile, stdout, stderr); code != 0 {
		return fmt.Errorf("verify %s (exit %d)", hostname, code)
	}
	for _, target := range peers {
		if code, err := peerRunBinary(target, tr.RunID, base, nil, stdout, stderr, peerStaged[target], "_verify-existing"); err != nil || code != 0 {
			return fmt.Errorf("verify %s (exit %d): %v", target, code, err)
		}
	}
	if topology != "" {
		for _, entry := range entries {
			args := []string{"mesh_verify_links", links[entry.Name]}
			if entry.Name == hostname {
				if err := meshNodeCommand(r, tr, args, nil, stdout); err != nil {
					return fmt.Errorf("verify existing rails on %s: %w", entry.Name, err)
				}
				continue
			}
			target := targets[entry.Name]
			command := append([]string{"_run-command", "provisional"}, args...)
			if code, err := peerRunBinary(target, tr.RunID, base, nil, stdout, stderr, peerStaged[target], command...); err != nil || code != 0 {
				return fmt.Errorf("verify existing rails on %s (exit %d): %v", entry.Name, code, err)
			}
		}
		updates = append(updates, [2]string{directTopologyKey, topology})
	} else if stateGet(directTopologyKey) != "" {
		updates = append(updates, [2]string{directTopologyKey, ""})
	}
	if err := PublishPairState(os.Getenv("HOME"), updates); err != nil {
		return err
	}
	if err := stateSyncPeers(r, tr, targets, stdout, stderr); err != nil {
		return err
	}
	if err := ncclEnvRefreshCluster(r, tr, parsed, peers, stdout, stderr); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "Registered existing fabric: %s. The fabric owner retains addresses and MTU.\n", roster)
	return nil
}

func captureExistingInventory(r runner, connection string) ([]byte, error) {
	parsed, err := ifaceScan()
	if err != nil {
		return nil, err
	}
	links := make([]string, 0, len(parsed.Links))
	for _, link := range parsed.Links {
		links = append(links, link.Dev+"="+link.Iface)
	}
	devices, err := ipv4Inventory(r)
	if err != nil {
		return nil, err
	}
	type existingDevice struct {
		ipv4InventoryDevice
		Address string `json:"address,omitempty"`
	}
	inventory := make([]existingDevice, 0, len(devices))
	for _, device := range devices {
		inventory = append(inventory, existingDevice{device, device.MAC})
	}
	addresses, err := json.Marshal(inventory)
	if err != nil {
		return nil, err
	}
	return fmt.Appendf(nil, "%s\n%s\n%s", strings.TrimSpace(connection), strings.Join(links, " "), addresses), nil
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
