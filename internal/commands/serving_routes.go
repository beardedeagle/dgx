package commands

import (
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/beardedeagle/dgx/internal/nccl"
)

// ncclRouteAssignments mirrors nccl_route_assignments: an empty/off prefix
// contributes no routing env; a 1..32 prefix contributes the four routing
// pairs; anything else fails with the oracle's distinguishing message.
func ncclRouteAssignments(prefix string) ([]string, error) {
	switch prefix {
	case "", "off":
		return nil, nil
	}
	if !regexp.MustCompile(`^([1-9]|[12][0-9]|3[012])$`).MatchString(prefix) {
		return nil, fmt.Errorf("No single NCCL IPv4 prefix distinguishes all registered RoCE rails (%s).", prefix) //nolint:staticcheck // verbatim oracle diagnostic
	}
	return []string{
		"NCCL_IB_SUBNET_AWARE_ROUTING=1", "NCCL_IB_SUBNET_PREFIX_LEN=" + prefix,
		"NCCL_IB_ADDR_FAMILY=AF_INET", "NCCL_NET_PLUGIN=none",
	}, nil
}

// ncclPrefixResolve resolves the route prefix the way nccl_route_prefix
// does: non-management layouts are always off; management fabrics read the
// recorded state prefix and fall back to the live inventory. The live
// inventory probe needs the rank CIDRs from every node and is structured
// behind this call so the recorded-prefix path stays testable without
// peer SSH.
func ncclPrefixResolve(r runner, h serveHost) (string, error) {
	if !h.management {
		return "off", nil
	}
	if prefix := stateValue(h.home, "nccl_route_prefix"); prefix != "" {
		return prefix, nil
	}
	return ncclPrefixLive(r, h)
}

// ncclPrefixLive inventories the rank CIDRs on this box and every peer and
// selects the distinguishing prefix. Peers under two are off. Each peer is
// probed with structured ibdev2netdev and ip addr calls (runner argv via ssh);
// the rows are validated by nccl.RankCIDRs and the prefix by nccl.SelectRoute.
var ncclPrefixLive = func(r runner, h serveHost) (string, error) {
	if len(h.peers) < 2 {
		return "off", nil
	}
	rows := make([][]string, 0, len(h.peers)+1)
	local, err := ncclRankCIDRs(r)
	if err != nil {
		return "", err
	}
	rows = append(rows, local)
	for _, peer := range h.peers {
		row, err := ncclPeerRankCIDRs(r, h, peer)
		if err != nil {
			return "", err
		}
		rows = append(rows, row)
	}
	return selectRoutePrefix(rows)
}

// ncclRankCIDRs mirrors nccl_rank_cidrs: for every Up HCA port, the first
// global IPv4 of the mapped netdev, in ibdev2netdev order.
func ncclRankCIDRs(r runner) ([]string, error) {
	ports, err := ifaceScan()
	if err != nil {
		return nil, fmt.Errorf("serving: NCCL inventory: %w", err)
	}
	devices, err := networkDevices(r, false)
	if err != nil {
		return nil, fmt.Errorf("serving: NCCL inventory: %w", err)
	}
	cidrs := make([]string, 0, len(ports.Links))
	for _, port := range ports.Links {
		cidr, err := globalIPv4(devices, port.Iface)
		if err != nil {
			return nil, fmt.Errorf("serving: NCCL inventory: %w", err)
		}
		cidrs = append(cidrs, cidr.String())
	}
	return cidrs, nil
}

// ncclPeerRankCIDRs fetches one peer's rank row with structured probes.
// The combined outputs go through nccl.RankCIDRs so missing, duplicate or
// malformed addresses fail closed instead of producing a short row.
func ncclPeerRankCIDRs(r runner, h serveHost, peer string) ([]string, error) {
	target := transferTarget(h, peer)
	user := os.Getenv("USER")
	ibOut, _, code, err := r.localRun("ssh", serveSSH(user, target, "ibdev2netdev"), nil, nil)
	if err != nil || code != 0 {
		return nil, fmt.Errorf("serving: NCCL inventory on %s failed", peer)
	}
	ifaces, _ := upNetdevs(ibOut)
	if len(ifaces) == 0 {
		return nil, fmt.Errorf("serving: NCCL inventory on %s: no up RoCE interfaces", peer)
	}
	addrOutputs := make(map[string]string, len(ifaces))
	for _, iface := range ifaces {
		remote := shellJoinWords([]string{"ip", "-o", "-4", "addr", "show", "dev", iface, "scope", "global"})
		out, _, code, err := r.localRun("ssh", serveSSH(user, target, remote), nil, nil)
		if err != nil || code != 0 {
			return nil, fmt.Errorf("serving: NCCL inventory on %s: ip addr for %s failed", peer, iface)
		}
		addrOutputs[iface] = out
	}
	row, err := nccl.RankCIDRs(nccl.RankCIDRInput{IBDev2Netdev: ibOut, AddrOutputs: addrOutputs})
	if err != nil {
		return nil, fmt.Errorf("serving: NCCL inventory on %s: %w", peer, err)
	}
	return strings.Fields(row), nil
}

// upNetdevs returns the Up netdev names in ibdev2netdev order.
func upNetdevs(output string) ([]string, error) {
	var ports []string
	for _, line := range strings.Split(output, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 6 && fields[3] == "==>" && fields[5] == "(Up)" {
			ports = append(ports, fields[4])
		}
	}
	return ports, nil
}

// selectRoutePrefix delegates to nccl.SelectRoute so the serving path and
// the NCCL package share one correct prefix decision.
func selectRoutePrefix(rows [][]string) (string, error) {
	var b strings.Builder
	for _, row := range rows {
		b.WriteString(strings.Join(row, " "))
		b.WriteString("\n")
	}
	return nccl.SelectRoute(b.String())
}
