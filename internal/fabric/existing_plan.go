package fabric

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"net/netip"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

var reExistingHCAName = regexp.MustCompile(`^[a-zA-Z0-9_.-]+$`)

type ipNIC2 struct {
	Ifname   string `json:"ifname"`
	MAC      string `json:"address"`
	AddrInfo []struct {
		Local     string `json:"local"`
		Prefixlen int    `json:"prefixlen"`
		Scope     string `json:"scope"`
	} `json:"addr_info"`
}

// PlanExistingFabric validates the roster's inventories in directory, writes
// per-node hosts, trust aliases, and NCCL CIDRs, and returns the control
// interface name. Trust aliases and NCCL CIDRs follow each node's inventory
// order. Sparse point-to-point cycles also write mesh-links for subsequent
// port-bound verification. The plan fails if an active RoCE subnet has no peer.
func PlanExistingFabric(directory, roster string) (string, error) {
	type node struct {
		name        string
		rank        int
		control     string
		controlIP   netip.Addr
		controlNet  netip.Prefix
		hcas        map[string]string
		fabric      map[netip.Prefix]netip.Addr
		fabricOrder []netip.Prefix
		port        map[netip.Prefix]string
		mac         map[string]string
	}
	var nodes []node
	seenAddr := make(map[netip.Addr]bool)
	subnetNodes := make(map[netip.Prefix]int)
	var coordinator netip.Addr
	var first node
	for i, entry := range strings.Fields(roster) {
		name, rankStr, ok := strings.Cut(entry, "=")
		if !ok {
			return "", fmt.Errorf("fabric: existing plan: invalid roster")
		}
		rank := 0
		if _, err := fmt.Sscanf(rankStr, "%d", &rank); err != nil {
			return "", fmt.Errorf("fabric: existing plan: invalid roster")
		}
		raw, err := os.ReadFile(filepath.Join(directory, fmt.Sprintf("inventory-%d", rank)))
		if err != nil {
			return "", err
		}
		sc := bufio.NewScanner(bytes.NewReader(raw))
		if !sc.Scan() {
			return "", fmt.Errorf("fabric: existing plan: missing ssh connection")
		}
		connLine := strings.TrimSpace(sc.Text())
		var mgmt netip.Addr
		if i == 0 {
			fields := strings.Fields(connLine)
			if len(fields) != 1 {
				return "", fmt.Errorf("fabric: existing plan: invalid coordinator")
			}
			addr, err := netip.ParseAddr(fields[0])
			if err != nil {
				return "", fmt.Errorf("fabric: existing plan: invalid management")
			}
			coordinator = addr
			mgmt = addr
		} else {
			fields := strings.Fields(connLine)
			if len(fields) != 4 {
				return "", fmt.Errorf("fabric: existing plan: %s: invalid connection", name)
			}
			if fields[0] != coordinator.String() || fields[3] != "22" {
				return "", fmt.Errorf("fabric: existing plan: %s: expected wired source", name)
			}
			addr, err := netip.ParseAddr(fields[2])
			if err != nil {
				return "", fmt.Errorf("fabric: existing plan: %s: invalid dst", name)
			}
			mgmt = addr
		}
		if !sc.Scan() {
			return "", fmt.Errorf("fabric: existing plan: %s: missing hcas", name)
		}
		hcaTokens := strings.Fields(sc.Text())
		if len(hcaTokens) == 0 {
			return "", fmt.Errorf("fabric: existing plan: %s: invalid RoCE inventory", name)
		}
		hcas := make(map[string]string, len(hcaTokens))
		ifaceSeen := make(map[string]bool, len(hcaTokens))
		orderedIfaces := make([]string, 0, len(hcaTokens))
		// Malformed HCA entries and duplicate HCAs take precedence over interface and name errors.
		var duplicateIface, invalidName bool
		for _, tok := range hcaTokens {
			hca, iface, ok := strings.Cut(tok, "=")
			if !ok {
				return "", fmt.Errorf("fabric: existing plan: %s: invalid hcas", name)
			}
			if _, dup := hcas[hca]; dup {
				return "", fmt.Errorf("fabric: existing plan: %s: duplicate hca", name)
			}
			hcas[hca] = iface
			duplicateIface = duplicateIface || ifaceSeen[iface]
			ifaceSeen[iface] = true
			orderedIfaces = append(orderedIfaces, iface)
			invalidName = invalidName || !reExistingHCAName.MatchString(hca) || !reIfaceName.MatchString(iface)
		}
		if duplicateIface {
			return "", fmt.Errorf("fabric: existing plan: %s: duplicate interface", name)
		}
		if invalidName {
			return "", fmt.Errorf("fabric: existing plan: %s: invalid name", name)
		}
		var jsonBuf bytes.Buffer
		for sc.Scan() {
			jsonBuf.WriteString(sc.Text())
			jsonBuf.WriteByte('\n')
		}
		var nics []ipNIC2
		if err := json.Unmarshal(jsonBuf.Bytes(), &nics); err != nil {
			return "", fmt.Errorf("fabric: existing plan: %s: invalid ip json", name)
		}
		type ifaceAddr struct {
			addr netip.Addr
			pref netip.Prefix
		}
		interfaces := make(map[string][]ifaceAddr)
		macs := make(map[string]string)
		for _, nic := range nics {
			macs[nic.Ifname] = strings.ToLower(nic.MAC)
			for _, a := range nic.AddrInfo {
				if a.Scope != "global" {
					continue
				}
				addr, err := netip.ParseAddr(a.Local)
				if err != nil {
					continue
				}
				interfaces[nic.Ifname] = append(interfaces[nic.Ifname], ifaceAddr{addr: addr, pref: netip.PrefixFrom(addr, a.Prefixlen).Masked()})
			}
		}
		var controlIface string
		var controlPref netip.Prefix
		controlCount := 0
		for iface, addrs := range interfaces {
			for _, ia := range addrs {
				if ia.addr == mgmt {
					controlIface = iface
					controlPref = ia.pref
					controlCount++
				}
			}
		}
		if controlCount != 1 {
			return "", fmt.Errorf("fabric: existing plan: %s: management not separate", name)
		}
		for _, iface := range hcas {
			if iface == controlIface {
				return "", fmt.Errorf("fabric: existing plan: %s: management must be separate", name)
			}
		}
		fabricMap := make(map[netip.Prefix]netip.Addr)
		fabricPorts := make(map[netip.Prefix]string)
		fabricOrder := make([]netip.Prefix, 0, len(orderedIfaces))
		for _, iface := range orderedIfaces {
			addrs := interfaces[iface]
			if len(addrs) != 1 {
				return "", fmt.Errorf("fabric: existing plan: %s: ambiguous fabric", name)
			}
			p := addrs[0].pref
			if _, ok := fabricMap[p]; ok {
				return "", fmt.Errorf("fabric: existing plan: %s: overlapping fabric", name)
			}
			if p.Overlaps(controlPref) || controlPref.Overlaps(p) {
				return "", fmt.Errorf("fabric: existing plan: %s: overlapping fabric", name)
			}
			fabricMap[p] = addrs[0].addr
			fabricPorts[p] = iface
			fabricOrder = append(fabricOrder, p)
			subnetNodes[p]++
		}
		for _, addr := range append([]netip.Addr{mgmt}, func() []netip.Addr {
			var v []netip.Addr
			for _, a := range fabricMap {
				v = append(v, a)
			}
			return v
		}()...) {
			if seenAddr[addr] {
				return "", fmt.Errorf("fabric: existing plan: %s: duplicate address %s", name, addr)
			}
			seenAddr[addr] = true
		}
		nd := node{
			name: name, rank: rank, control: controlIface, controlIP: mgmt, controlNet: controlPref,
			hcas: hcas, fabric: fabricMap, fabricOrder: fabricOrder,
			port: fabricPorts, mac: macs,
		}
		nodes = append(nodes, nd)
		if i == 0 {
			first = nd
		}
	}
	for _, nd := range nodes[1:] {
		if nd.control != first.control {
			return "", fmt.Errorf("fabric: existing plan: %s: management interface mismatch", nd.name)
		}
		if nd.controlNet != first.controlNet {
			return "", fmt.Errorf("fabric: existing plan: %s: management subnet mismatch", nd.name)
		}
		if len(nd.hcas) != len(first.hcas) {
			return "", fmt.Errorf("fabric: existing plan: %s: hcas mismatch", nd.name)
		}
		for k, v := range first.hcas {
			if nd.hcas[k] != v {
				return "", fmt.Errorf("fabric: existing plan: %s: hcas mismatch", nd.name)
			}
		}
	}
	sparse := false
	for i := 0; i < len(nodes); i++ {
		for j := i + 1; j < len(nodes); j++ {
			common := 0
			for sn := range nodes[i].fabric {
				if _, ok := nodes[j].fabric[sn]; ok {
					common++
				}
			}
			if common > 4 {
				return "", fmt.Errorf("fabric: existing plan: %s and %s need shared subnets", nodes[i].name, nodes[j].name)
			}
			sparse = sparse || common == 0
		}
	}
	if sparse {
		paths := make(map[string]string, len(nodes))
		for _, nd := range nodes {
			var rows []string
			for _, subnet := range nd.fabricOrder {
				if subnetNodes[subnet] != 2 || !subnet.Addr().Is4() || subnet.Bits() == 0 || subnet.Bits() > 31 {
					return "", fmt.Errorf("fabric: existing plan: sparse rail %s on %s requires a point-to-point IPv4 subnet", subnet, nd.name)
				}
				for _, peer := range nodes {
					peerIP, shared := peer.fabric[subnet]
					if peer.name == nd.name || !shared {
						continue
					}
					local := netip.PrefixFrom(nd.fabric[subnet], subnet.Bits())
					rows = append(rows, fmt.Sprintf("%s\t%s\t%s\t%s\t%s", nd.port[subnet], local, peer.name, peerIP, peer.mac[peer.port[subnet]]))
				}
			}
			paths[nd.name] = strings.Join(rows, "\n")
		}
		entries, err := ParseRoster(roster)
		if err != nil {
			return "", err
		}
		// Validate the candidate before touching registration. IP agreement
		// proposes edges. The coordinator later verifies each edge on its port.
		const candidate = "existing-fabric-plan"
		record, err := EncodeDirectTopology(candidate, entries, paths)
		if err != nil {
			return "", err
		}
		topology, _ := ParseDirectTopology(record, candidate, entries)
		if class, _ := topology.Classify(first.name); class != "cycle" {
			return "", fmt.Errorf("fabric: existing plan: sparse wiring has no ring through every node")
		}
		for _, nd := range nodes {
			path := filepath.Join(directory, fmt.Sprintf("mesh-links-%d", nd.rank))
			if err := os.WriteFile(path, []byte(paths[nd.name]), 0o600); err != nil {
				return "", err
			}
		}
	}
	var ncclLines []string
	for _, nd := range nodes {
		aliases := []string{nd.name + "-mgmt", nd.controlIP.String()}
		cidrs := make([]string, 0, len(nd.fabricOrder))
		for _, subnet := range nd.fabricOrder {
			if subnetNodes[subnet] < 2 {
				return "", fmt.Errorf("fabric: existing plan: %s: an active RoCE subnet has no cluster peer: %s", nd.name, subnet)
			}
			ip := nd.fabric[subnet]
			aliases = append(aliases, ip.String())
			cidrs = append(cidrs, netip.PrefixFrom(ip, subnet.Bits()).String())
		}
		var hosts []string
		hosts = append(hosts, "# spark-pair-begin")
		for _, peer := range nodes {
			hosts = append(hosts, fmt.Sprintf("%s %s-mgmt", peer.controlIP.String(), peer.name))
			if peer.name != nd.name {
				var shared []netip.Prefix
				for sn := range nd.fabric {
					if _, ok := peer.fabric[sn]; ok {
						shared = append(shared, sn)
					}
				}
				sort.Slice(shared, func(a, b int) bool { return shared[a].Addr().Compare(shared[b].Addr()) < 0 })
				for idx, sn := range shared {
					hosts = append(hosts, fmt.Sprintf("%s %s-cx%d", peer.fabric[sn].String(), peer.name, idx))
				}
			}
		}
		hosts = append(hosts, "# spark-pair-end")
		if err := os.WriteFile(filepath.Join(directory, fmt.Sprintf("existing-hosts-%d", nd.rank)), []byte(strings.Join(hosts, "\n")+"\n"), 0o600); err != nil {
			return "", err
		}
		maxLanes := 0
		for _, peer := range nodes {
			if peer.name == nd.name {
				continue
			}
			cnt := 0
			for sn := range nd.fabric {
				if _, ok := peer.fabric[sn]; ok {
					cnt++
				}
			}
			if cnt > maxLanes {
				maxLanes = cnt
			}
		}
		for i := 0; i < maxLanes; i++ {
			aliases = append(aliases, fmt.Sprintf("%s-cx%d", nd.name, i))
		}
		if err := os.WriteFile(filepath.Join(directory, fmt.Sprintf("existing-aliases-%d", nd.rank)), []byte(strings.Join(aliases, ",")+"\n"), 0o600); err != nil {
			return "", err
		}
		ncclLines = append(ncclLines, strings.Join(cidrs, " "))
	}
	if err := os.WriteFile(filepath.Join(directory, "nccl-cidrs"), []byte(strings.Join(ncclLines, "\n")+"\n"), 0o600); err != nil {
		return "", err
	}
	return first.control, nil
}
