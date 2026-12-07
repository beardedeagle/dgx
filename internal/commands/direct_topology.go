package commands

import (
	"bytes"
	"fmt"
	"io"
	"net/netip"
	"os"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
	sshkit "github.com/beardedeagle/dgx/internal/ssh"
	"github.com/beardedeagle/dgx/internal/state"
)

const directTopologyKey = "dgx_direct_topology"

func recordedDirectTopology(ledger *state.Ledger, roster []fabric.RosterEntry) (fabric.DirectTopology, bool) {
	value, _ := ledger.Get(directTopologyKey)
	stamp, _ := ledger.Get("paired_at")
	return fabric.ParseDirectTopology(value, stamp, roster)
}

func directTopologySummary(ledger *state.Ledger) (string, bool) {
	layout, _ := ledger.Get("fabric_layout")
	if !fabric.ManagementFabric(layout) {
		return "", false
	}
	roster, _ := ledger.Get("roster")
	entries, err := fabric.ParseRoster(roster)
	if err != nil {
		return "", false
	}
	topology, ok := recordedDirectTopology(ledger, entries)
	if !ok {
		return "", false
	}
	for _, entry := range entries {
		if entry.Node != 1 {
			continue
		}
		switch class, order := topology.Classify(entry.Name); class {
		case "cycle":
			return "direct topology: cycle (" + strings.Join(order, " -> ") + ")", true
		case "other":
			return "direct topology: other", false
		}
	}
	return "", false
}

func prepareNCCLTopology(r runner, home string, stdout io.Writer) (*ncclTrialFleet, error) {
	ledger, err := state.Load(StatePathFor(home))
	if err != nil {
		return nil, err
	}
	layout, _ := ledger.Get("fabric_layout")
	if !fabric.ManagementFabric(layout) {
		return nil, nil
	}
	hostname, _ := os.Hostname()
	hosts, err := r.readPath("/etc/hosts", false)
	if err != nil {
		return nil, topologyRepair(layout, "local managed hosts could not be read")
	}
	if fabric.ExistingFabric(layout) && !existingWorkloadNeedsTopology(ledger, hostname, string(hosts)) {
		return nil, nil
	}
	cycle, err := planDirectWorkloadTopology(ledger, home, hostname, string(hosts))
	if err != nil || cycle == nil {
		return nil, err
	}
	if err := cycle.policy.validateEnvironment(); err != nil {
		return nil, err
	}
	saved, _ := ledger.Get("nccl_algo")
	cycle.policy.algorithm(saved, stdout)
	fleet, err := ncclHostsIface(r, cycle)
	if err != nil {
		return nil, err
	}
	if err := verifyRingRails(r, home, hostname, string(hosts), cycle.topology, cycle.order); err != nil {
		return nil, err
	}
	cycle.reportReorder(stdout)
	return &fleet, nil
}

func requireServingTopology(h *serveHost) error {
	ledger, err := state.Load(StatePathFor(h.home))
	if err != nil {
		if h.management {
			return err
		}
		return nil
	}
	layout, _ := ledger.Get("fabric_layout")
	if fabric.DirectFabric(layout) != h.direct {
		return fmt.Errorf("fabric layout changed during serving preflight. Retry the command")
	}
	if !h.direct && (!fabric.ExistingFabric(layout) || !existingWorkloadNeedsTopology(ledger, h.hostname, h.hosts)) {
		return nil
	}
	h.cycle, err = planDirectWorkloadTopology(ledger, h.home, h.hostname, h.hosts)
	if h.cycle != nil {
		h.peers = h.cycle.order[1:]
	}
	return err
}

func planDirectWorkloadTopology(ledger *state.Ledger, home, self, hosts string) (*directCycle, error) {
	roster, _ := ledger.Get("roster")
	layout, _ := ledger.Get("fabric_layout")
	entries, err := fabric.ParseRoster(roster)
	if err != nil || !matchesDirectRoster(entries, self, hosts) {
		return nil, topologyRepair(layout, "local managed hosts do not match the pairing roster")
	}
	if topology, ok := recordedDirectTopology(ledger, entries); ok {
		switch class, order := topology.Classify(self); class {
		case "complete":
			return nil, nil
		case "cycle":
			return planDirectCycle(topology, entries, self, hosts, order)
		default:
			return nil, fmt.Errorf("direct wiring has no ring through every node")
		}
	}
	if !coversDirectPeers(entries, self, hosts) {
		return nil, topologyRepair(layout, self+" has incomplete managed fabric aliases")
	}
	key, _ := SharedKeyPaths(home)
	base, err := sshkit.BaseArgs(key, fileExists(key))
	if err != nil {
		return nil, err
	}
	for _, entry := range entries {
		peer := entry.Name
		if peer == self {
			continue
		}
		var out bytes.Buffer
		args := append(base, peerUser()+"@"+peer+"-mgmt", "cat /etc/hosts")
		if code, err := sshRun(args, nil, &out, io.Discard); err != nil || code != 0 {
			return nil, topologyRepair(layout, "managed hosts on "+peer+" could not be read")
		}
		if !coversDirectPeers(entries, peer, out.String()) {
			return nil, topologyRepair(layout, peer+" has incomplete managed fabric aliases")
		}
	}
	return nil, nil
}

func directTopologyRepair(reason string) error {
	return topologyRepair("direct", reason)
}

func topologyRepair(layout, reason string) error {
	flag := "--direct"
	if fabric.ExistingFabric(layout) {
		flag = "--existing-fabric"
	}
	return fmt.Errorf("re-pair with 'dgx pair %s' because %s", flag, reason)
}

func existingWorkloadNeedsTopology(ledger *state.Ledger, host, hosts string) bool {
	value, _ := ledger.Get(directTopologyKey)
	roster, _ := ledger.Get("roster")
	management := len(peerNames(hosts, host, true))
	return value != "" || management > len(peerNames(hosts, host, false)) ||
		(roster != "" && management+1 != len(strings.Fields(roster)))
}

func registeredExistingCycle(home, host string) bool {
	ledger, err := state.Load(StatePathFor(home))
	if err != nil {
		return false
	}
	layout, _ := ledger.Get("fabric_layout")
	return fabric.ExistingFabric(layout) && ncclPolicyForLedger(ledger, host).ring
}

func matchesDirectRoster(entries []fabric.RosterEntry, self, hosts string) bool {
	peers := peerNames(hosts, self, true)
	if len(peers) == 0 || len(peers)+1 != len(entries) {
		return false
	}
	seen := map[string]bool{self: true}
	for _, peer := range peers {
		seen[peer] = true
	}
	for _, entry := range entries {
		if !seen[entry.Name] {
			return false
		}
	}
	return true
}

func coversDirectPeers(entries []fabric.RosterEntry, self, hosts string) bool {
	neighbors := make(map[string]bool)
	for _, line := range fabric.ManagedHostsRegion(hosts) {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		ip, err := netip.ParseAddr(fields[0])
		name := fields[1]
		i := strings.LastIndex(name, "-cx")
		if err == nil && ip.Is4() && i > 0 && isAllDigits(name[i+3:]) {
			neighbors[name[:i]] = true
		}
	}
	for _, entry := range entries {
		if entry.Name != self && !neighbors[entry.Name] {
			return false
		}
	}
	return true
}
