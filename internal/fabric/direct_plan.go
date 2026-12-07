package fabric

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/netip"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// DirectMeshPort identifies one RoCE interface and its current IPv4 and MTU.
type DirectMeshPort struct {
	Mac       string   `json:"mac"`
	HCA       string   `json:"hca"`
	Addresses []string `json:"addresses"`
	MTU       int      `json:"mtu"`
	MinMTU    int      `json:"min_mtu"`
	MaxMTU    int      `json:"max_mtu"`
}

// DirectMeshInventory holds the authenticated management address, RoCE ports
// and IPv4 routing table from one participant.
type DirectMeshInventory struct {
	Name       string                    `json:"name"`
	Control    string                    `json:"control"`
	Management string                    `json:"management"`
	Ports      map[string]DirectMeshPort `json:"ports"`
	Routes     []map[string]any          `json:"routes"`
}

var reIfaceName = regexp.MustCompile(`^[A-Za-z0-9_.-]{1,15}$`)
var reMeshPort = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_.-]{0,14}$`)
var reMeshHCA = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$`)
var reMAC = regexp.MustCompile(`^[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}$`)

type meshEndpoint struct{ host, iface string }
type meshEdge struct{ left, right meshEndpoint }
type meshPlanRoute struct {
	prefix netip.Prefix
	owner  meshEndpoint
}

func compareEndpoints(a, b meshEndpoint) int {
	if order := strings.Compare(a.host, b.host); order != 0 {
		return order
	}
	return strings.Compare(a.iface, b.iface)
}

// PlanDirectFabric validates reciprocal link observations, preserves safe
// addresses, and writes each participant's direct plan and trust aliases.
func PlanDirectFabric(roster, directory, base, mtu string, _ DirectPrior, _ bool) error {
	entries, err := ParseRoster(roster)
	if err != nil || len(entries) < 2 {
		return fmt.Errorf("fabric: direct plan: invalid roster: %v", err)
	}
	nodes := make(map[string]DirectMeshInventory)
	ports := make(map[meshEndpoint]DirectMeshPort)
	macs := make(map[string]meshEndpoint)
	observation := make(map[meshEndpoint][]string)
	managementIPs := make(map[netip.Addr]bool)
	var managementNetwork netip.Prefix
	var routes []meshPlanRoute
	for _, entry := range entries {
		var node DirectMeshInventory
		var seen map[string][]string
		for _, input := range []struct {
			kind string
			dst  any
		}{
			{"mesh-inventory-", &node}, {"mesh-probe-", &seen},
		} {
			raw, err := os.ReadFile(filepath.Join(directory, input.kind+strconv.Itoa(entry.Node)))
			if err != nil {
				return err
			}
			if err := json.Unmarshal(raw, input.dst); err != nil {
				return fmt.Errorf("fabric: direct plan %s: %w", entry.Name, err)
			}
		}
		if strings.EqualFold(entry.Name, "local") || entry.Name != node.Name || !reIfaceName.MatchString(node.Control) ||
			len(node.Ports) == 0 || len(seen) != len(node.Ports) || node.Routes == nil {
			return fmt.Errorf("fabric: direct plan: invalid inventory on %s", entry.Name)
		}
		management, err := netip.ParsePrefix(node.Management)
		if err != nil || !management.Addr().Is4() || managementIPs[management.Addr()] ||
			managementNetwork.IsValid() && managementNetwork != management.Masked() {
			return fmt.Errorf("fabric: direct plan: participants need distinct wired IPv4 addresses on one management subnet")
		}
		managementNetwork = management.Masked()
		managementIPs[management.Addr()] = true
		routes = append(routes, meshPlanRoute{prefix: managementNetwork})
		for iface, port := range node.Ports {
			if iface == node.Control || !reMeshPort.MatchString(iface) || !reMeshHCA.MatchString(port.HCA) ||
				!validDirectMAC(port.Mac) ||
				len(seen[iface]) == 0 || macs[port.Mac].host != "" {
				return fmt.Errorf("fabric: direct plan: invalid, duplicate or unobserved port %s/%s", entry.Name, iface)
			}
			end := meshEndpoint{entry.Name, iface}
			macs[port.Mac], ports[end], observation[end] = end, port, seen[iface]
		}
		nodeRoutes, err := directPlanRoutes(node)
		if err != nil {
			return err
		}
		routes = append(routes, nodeRoutes...)
		nodes[entry.Name] = node
	}
	edges, err := directMeshEdges(ports, macs, observation)
	if err != nil {
		return err
	}
	if err := checkMeshConnected(entries, edges); err != nil {
		return err
	}
	pools, err := directAddressPools(base)
	if err != nil {
		return err
	}
	address, mtus, err := directMeshAddresses(edges, ports, routes, pools, base != "", mtu)
	if err != nil {
		return err
	}
	return writeDirectPlan(directory, entries, nodes, edges, ports, address, mtus, managementNetwork)
}

func validDirectMAC(mac string) bool {
	if !reMAC.MatchString(mac) || mac == "00:00:00:00:00:00" {
		return false
	}
	first, _ := strconv.ParseUint(mac[:2], 16, 8)
	return first&1 == 0
}

func directPlanRoutes(node DirectMeshInventory) ([]meshPlanRoute, error) {
	var routes []meshPlanRoute
	for _, row := range node.Routes {
		text, ok := row["dst"].(string)
		if !ok {
			return nil, fmt.Errorf("fabric: direct plan: %s has an invalid destination route", node.Name)
		}
		dev, _ := row["dev"].(string)
		_, mayOwn := node.Ports[dev]
		if text == "default" || text == "0.0.0.0/0" {
			if hops, ok := row["nexthops"].([]any); ok {
				for _, value := range hops {
					hop, _ := value.(map[string]any)
					name, _ := hop["dev"].(string)
					_, fabricPort := node.Ports[name]
					mayOwn = mayOwn || fabricPort
				}
			}
			if mayOwn {
				return nil, fmt.Errorf("fabric: direct plan: %s default route uses a fabric port", node.Name)
			}
			continue
		}
		prefix, err := netip.ParsePrefix(text)
		if address, addrErr := netip.ParseAddr(text); err != nil && addrErr == nil && address.Is4() {
			prefix, err = netip.PrefixFrom(address, 32), nil
		}
		if err != nil || !prefix.Addr().Is4() {
			return nil, fmt.Errorf("fabric: direct plan: invalid IPv4 route %q on %s", text, node.Name)
		}
		path := meshPlanRoute{prefix: prefix.Masked()}
		kind, _ := row["type"].(string)
		_, hasGateway := row["gateway"]
		_, hasHops := row["nexthops"]
		if mayOwn && row["protocol"] == "kernel" && !hasGateway && !hasHops &&
			(kind == "" || kind == "local" || kind == "broadcast" || kind == "unicast") {
			path.owner = meshEndpoint{node.Name, dev}
		}
		routes = append(routes, path)
	}
	return routes, nil
}

func directMeshEdges(ports map[meshEndpoint]DirectMeshPort, macs map[string]meshEndpoint, observations map[meshEndpoint][]string) ([]meshEdge, error) {
	adjacent := make(map[meshEndpoint]map[meshEndpoint]bool)
	var ordered []meshEndpoint
	for end, seen := range observations {
		ordered = append(ordered, end)
		adjacent[end] = make(map[meshEndpoint]bool)
		for _, mac := range seen {
			peer, known := macs[mac]
			if !known {
				return nil, fmt.Errorf("fabric: direct plan: unknown port %s seen on %s/%s", mac, end.host, end.iface)
			}
			adjacent[end][peer] = true
		}
	}
	for end, peers := range adjacent {
		for peer := range peers {
			if !adjacent[peer][end] {
				return nil, fmt.Errorf("fabric: direct plan: direct-link observations are not reciprocal")
			}
		}
	}
	slices.SortFunc(ordered, compareEndpoints)
	visited := make(map[meshEndpoint]bool)
	var edges []meshEdge
	for _, start := range ordered {
		if visited[start] {
			continue
		}
		segment := make(map[string][]meshEndpoint)
		pending := []meshEndpoint{start}
		for len(pending) > 0 {
			end := pending[len(pending)-1]
			pending = pending[:len(pending)-1]
			if visited[end] {
				continue
			}
			visited[end] = true
			segment[end.host] = append(segment[end.host], end)
			for peer := range adjacent[end] {
				pending = append(pending, peer)
			}
		}
		if len(segment) != 2 {
			return nil, fmt.Errorf("fabric: direct plan: a direct segment must contain two nodes")
		}
		var names []string
		for name := range segment {
			names = append(names, name)
		}
		slices.Sort(names)
		left, right := segment[names[0]], segment[names[1]]
		if len(left) != len(right) {
			return nil, fmt.Errorf("fabric: direct plan: ambiguous port observations within a segment")
		}
		for _, a := range left {
			for _, b := range right {
				if !adjacent[a][b] {
					return nil, fmt.Errorf("fabric: direct plan: ambiguous port observations within a segment")
				}
			}
		}
		laneNet := func(end meshEndpoint) netip.Addr {
			if addresses := ports[end].Addresses; len(addresses) > 0 {
				if p, err := netip.ParsePrefix(addresses[0]); err == nil {
					return p.Masked().Addr()
				}
			}
			return netip.Addr{}
		}
		compareLanes := func(a, b meshEndpoint) int {
			if order := laneNet(a).Compare(laneNet(b)); order != 0 {
				return order
			}
			return strings.Compare(a.iface, b.iface)
		}
		slices.SortFunc(left, compareLanes)
		slices.SortFunc(right, compareLanes)
		for i := range left {
			edges = append(edges, meshEdge{left[i], right[i]})
		}
	}
	slices.SortFunc(edges, func(a, b meshEdge) int {
		if order := compareEndpoints(a.left, b.left); order != 0 {
			return order
		}
		return compareEndpoints(a.right, b.right)
	})
	return edges, nil
}

func checkMeshConnected(entries []RosterEntry, edges []meshEdge) error {
	visited := map[string]bool{entries[0].Name: true}
	for changed := true; changed; {
		changed = false
		for _, e := range edges {
			if visited[e.left.host] != visited[e.right.host] {
				visited[e.left.host], visited[e.right.host], changed = true, true, true
			}
		}
	}
	if len(visited) != len(entries) {
		return fmt.Errorf("fabric: direct plan: the direct fabric is disconnected")
	}
	return nil
}

func directAddressPools(base string) ([]netip.Prefix, error) {
	if base == "" {
		var pools []netip.Prefix
		for second := 200; second <= 250; second++ {
			pools = append(pools, netip.PrefixFrom(netip.AddrFrom4([4]byte{10, byte(second), 0, 0}), 16))
		}
		return pools, nil
	}
	pool, err := netip.ParsePrefix(base + ".0.0/16")
	if err != nil || !pool.Addr().IsPrivate() {
		return nil, fmt.Errorf("fabric: direct plan: DGX_BASE must select a private /16")
	}
	return []netip.Prefix{pool}, nil
}

func directMeshAddresses(edges []meshEdge, ports map[meshEndpoint]DirectMeshPort, routes []meshPlanRoute, pools []netip.Prefix, explicitPool bool, mtu string) (map[meshEndpoint]netip.Prefix, map[meshEndpoint]int, error) {
	result := make(map[meshEndpoint]netip.Prefix)
	mtus := make(map[meshEndpoint]int)
	var occupied []netip.Prefix
	for _, route := range routes {
		occupied = append(occupied, route.prefix)
	}
	var allocated []netip.Prefix
	for _, edge := range edges {
		a, b := ports[edge.left], ports[edge.right]
		target := min(a.MTU, b.MTU)
		if mtu != "" {
			var err error
			if target, err = strconv.Atoi(mtu); err != nil {
				return nil, nil, fmt.Errorf("fabric: direct plan: invalid MTU")
			}
		}
		for _, end := range []meshEndpoint{edge.left, edge.right} {
			port := ports[end]
			maximum := port.MaxMTU
			if maximum == 0 {
				maximum = 65535
			}
			if target < max(68, port.MinMTU) || target > min(65535, maximum) {
				return nil, nil, fmt.Errorf("fabric: direct plan: %s/%s does not support MTU %d", end.host, end.iface, target)
			}
			mtus[end] = target
		}
		if len(a.Addresses) == 0 && len(b.Addresses) == 0 {
			continue
		}
		if len(a.Addresses) != 1 || len(b.Addresses) != 1 {
			return nil, nil, fmt.Errorf("fabric: direct plan: expected one existing address on both ends of %v", edge)
		}
		left, e1 := netip.ParsePrefix(a.Addresses[0])
		right, e2 := netip.ParsePrefix(b.Addresses[0])
		prefix := left.Masked()
		if e1 != nil || e2 != nil || !usableMeshAddress(left) || !usableMeshAddress(right) ||
			prefix != right.Masked() || left.Addr() == right.Addr() ||
			explicitPool && (prefix.Bits() < pools[0].Bits() || !pools[0].Contains(prefix.Addr())) {
			return nil, nil, fmt.Errorf("fabric: direct plan: incompatible existing addresses on %v", edge)
		}
		for _, route := range routes {
			if prefix.Overlaps(route.prefix) && ((route.owner != edge.left && route.owner != edge.right) || route.prefix.Bits() < prefix.Bits()) {
				return nil, nil, fmt.Errorf("fabric: direct plan: existing subnet %s conflicts with route %s", prefix, route.prefix)
			}
		}
		for _, other := range allocated {
			if prefix.Overlaps(other) {
				return nil, nil, fmt.Errorf("fabric: direct plan: existing subnet %s conflicts with another rail", prefix)
			}
		}
		result[edge.left], result[edge.right] = left, right
		allocated = append(allocated, prefix)
		occupied = append(occupied, prefix)
	}
	for _, edge := range edges {
		if result[edge.left].IsValid() {
			continue
		}
		prefix, err := freeDirectPrefix(pools, occupied)
		if err != nil {
			return nil, nil, err
		}
		occupied = append(occupied, prefix)
		result[edge.left] = netip.PrefixFrom(prefix.Addr().Next(), 30)
		result[edge.right] = netip.PrefixFrom(prefix.Addr().Next().Next(), 30)
	}
	return result, mtus, nil
}

func usableMeshAddress(address netip.Prefix) bool {
	ip := address.Addr()
	if !ip.Is4() || address.Bits() < 1 || address.Bits() > 31 || ip.IsLoopback() || ip.IsMulticast() || ip.IsUnspecified() {
		return false
	}
	return address.Bits() == 31 || ip != address.Masked().Addr() && ip != lastIPv4(address.Masked())
}

func lastIPv4(prefix netip.Prefix) netip.Addr {
	b := prefix.Addr().As4()
	mask := uint32(1)<<(32-prefix.Bits()) - 1
	return meshIPv4(binary.BigEndian.Uint32(b[:]) | mask)
}

func meshIPv4(n uint32) netip.Addr {
	var b [4]byte
	binary.BigEndian.PutUint32(b[:], n)
	return netip.AddrFrom4(b)
}

func freeDirectPrefix(pools, occupied []netip.Prefix) (netip.Prefix, error) {
	for _, pool := range pools {
		for start := pool.Addr(); start.IsValid() && pool.Contains(start); {
			candidate := netip.PrefixFrom(start, 30)
			var blockedUntil netip.Addr
			for _, route := range occupied {
				if route.Overlaps(candidate) {
					last := lastIPv4(route)
					if last.Compare(blockedUntil) > 0 {
						blockedUntil = last
					}
				}
			}
			if !blockedUntil.IsValid() {
				return candidate, nil
			}
			b := blockedUntil.As4()
			n := uint64(binary.BigEndian.Uint32(b[:])) + 4
			if n > uint64(^uint32(0)) {
				break
			}
			start = meshIPv4(uint32(n) &^ 3)
		}
	}
	return netip.Prefix{}, fmt.Errorf("fabric: direct plan: no conflict-free /30 remains")
}

func writeDirectPlan(directory string, entries []RosterEntry, nodes map[string]DirectMeshInventory, edges []meshEdge, ports map[meshEndpoint]DirectMeshPort, address map[meshEndpoint]netip.Prefix, mtus map[meshEndpoint]int, management netip.Prefix) error {
	write := func(file string, lines []string) error {
		return os.WriteFile(filepath.Join(directory, file), []byte(strings.Join(lines, "\n")+"\n"), 0o600)
	}
	if err := write("mesh-management-subnet", []string{management.String()}); err != nil {
		return err
	}
	managed := []string{"# spark-pair-begin"}
	for _, rank := range entries {
		ip, _ := netip.ParsePrefix(nodes[rank.Name].Management)
		managed = append(managed, fmt.Sprintf("%s %s-mgmt", ip.Addr(), rank.Name))
	}
	var ncclRows []string
	for _, entry := range entries {
		name := entry.Name
		node := nodes[name]
		var links []meshEdge
		var ncclCIDRs []string
		for _, edge := range edges {
			if edge.right.host == name {
				edge.left, edge.right = edge.right, edge.left
			}
			if edge.left.host == name {
				links = append(links, edge)
				ncclCIDRs = append(ncclCIDRs, address[edge.left].String())
			}
		}
		ncclRows = append(ncclRows, strings.Join(ncclCIDRs, " "))
		slices.SortStableFunc(links, func(a, b meshEdge) int {
			if order := strings.Compare(a.right.host, b.right.host); order != 0 {
				return order
			}
			return address[a.left].Masked().Addr().Compare(address[b.left].Masked().Addr())
		})
		hostRows := slices.Clone(managed)
		managementIP, _ := netip.ParsePrefix(node.Management)
		aliases := []string{name + "-mgmt", managementIP.Addr().String()}
		var config, paths, hcas []string
		perPeer := make(map[string]int)
		maxAliases := 0
		for _, link := range links {
			left, right := link.left, link.right
			peerIP := address[right].Addr()
			index := perPeer[right.host]
			perPeer[right.host]++
			maxAliases = max(maxAliases, perPeer[right.host])
			hostRows = append(hostRows, fmt.Sprintf("%s %s-cx%d", peerIP, right.host, index))
			config = append(config, fmt.Sprintf("%s\t%s\t%d", left.iface, address[left], mtus[left]))
			paths = append(paths, fmt.Sprintf("%s\t%s\t%s\t%s\t%s", left.iface, address[left], right.host, peerIP, ports[right].Mac))
			aliases = append(aliases, address[left].Addr().String())
			hcas = append(hcas, ports[left].HCA)
		}
		for i := range maxAliases {
			aliases = append(aliases, fmt.Sprintf("%s-cx%d", name, i))
		}
		hostRows = append(hostRows, "# spark-pair-end")
		slices.Sort(hcas)
		suffix := "-" + strconv.Itoa(entry.Node)
		for _, file := range []struct {
			name  string
			lines []string
		}{
			{"mesh-hosts", hostRows}, {"mesh-config", config}, {"mesh-links", paths}, {"mesh-control", []string{node.Control}},
			{"mesh-hcas", []string{strings.Join(slices.Compact(hcas), ",")}}, {"existing-aliases", []string{strings.Join(aliases, ",")}},
		} {
			if err := write(file.name+suffix, file.lines); err != nil {
				return err
			}
		}
	}
	return write("nccl-cidrs", ncclRows)
}
