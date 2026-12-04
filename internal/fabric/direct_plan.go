package fabric

import (
	"encoding/json"
	"fmt"
	"net/netip"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// DirectMeshInventory mirrors the mesh_inventory JSON shape (name, control,
// management, ports, routes) produced over management SSH.
type DirectMeshInventory struct {
	Name       string `json:"name"`
	Control    string `json:"control"`
	Management string `json:"management"`
	Ports      map[string]struct {
		Mac       string   `json:"mac"`
		HCA       string   `json:"hca"`
		Addresses []string `json:"addresses"`
		MTU       int      `json:"mtu"`
		MinMTU    int      `json:"min_mtu"`
		MaxMTU    int      `json:"max_mtu"`
	} `json:"ports"`
	Routes []map[string]any `json:"routes"`
}

var reIfaceName = regexp.MustCompile(`^[A-Za-z0-9_.-]{1,15}$`)
var reMAC = regexp.MustCompile(`^[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}:[0-9a-f]{2}$`)

// PlanDirectFabric allocates the direct mesh /30s and writes the per-node
// mesh artifacts for roster/directory/base/mtu. Prior is the parsed prior
// netplan; takingSync reports retiring a Sync file.
func PlanDirectFabric(roster, directory, base, mtu string, prior DirectPrior, takingSync bool) error {
	return planDirectFabric(roster, directory, base, mtu, prior, takingSync)
}

func planDirectFabric(roster, directory, base, mtu string, prior DirectPrior, takingSync bool) error {
	nodes := make(map[string]struct {
		rank     int
		control  string
		mgmtAddr netip.Addr
		mgmtNet  netip.Prefix
	})
	// ports records per-iface hca and mtu for link MTU selection.
	type portInfo struct {
		hca string
		mtu int
	}
	ports := make(map[string]map[string]portInfo)
	observations := make(map[string]map[string][]string)
	rankOf := make(map[string]int)
	seenMACs := make(map[string]string)
	macByEnd := make(map[string]string)
	var order []string
	for _, entry := range strings.Fields(roster) {
		name, rankStr, ok := strings.Cut(entry, "=")
		if !ok {
			return fmt.Errorf("fabric: direct plan: invalid roster")
		}
		if strings.EqualFold(name, "local") {
			return fmt.Errorf("fabric: direct plan: local reserved")
		}
		rank, err := strconv.Atoi(rankStr)
		if err != nil {
			return fmt.Errorf("fabric: direct plan: invalid roster")
		}
		rawInv, err := os.ReadFile(filepath.Join(directory, fmt.Sprintf("mesh-inventory-%d", rank)))
		if err != nil {
			return err
		}
		var inv DirectMeshInventory
		if err := json.Unmarshal(rawInv, &inv); err != nil {
			return fmt.Errorf("fabric: direct plan: inventory: %w", err)
		}
		rawProbe, err := os.ReadFile(filepath.Join(directory, fmt.Sprintf("mesh-probe-%d", rank)))
		if err != nil {
			return err
		}
		var probe map[string][]string
		if err := json.Unmarshal(rawProbe, &probe); err != nil {
			return fmt.Errorf("fabric: direct plan: probe: %w", err)
		}
		if inv.Name != name {
			return fmt.Errorf("fabric: direct plan: %s: identity mismatch", name)
		}
		if !reIfaceName.MatchString(inv.Control) {
			return fmt.Errorf("fabric: direct plan: %s: invalid control", name)
		}
		mgmt, err := netip.ParsePrefix(inv.Management)
		var mgmtAddr netip.Addr
		var mgmtNet netip.Prefix
		if err != nil {
			addr, err2 := netip.ParseAddr(inv.Management)
			if err2 != nil {
				return fmt.Errorf("fabric: direct plan: %s: invalid management", name)
			}
			mgmtAddr = addr
			mgmtNet = netip.PrefixFrom(addr, 24).Masked()
		} else {
			mgmtAddr = mgmt.Addr()
			mgmtNet = mgmt.Masked()
		}
		nodes[name] = struct {
			rank     int
			control  string
			mgmtAddr netip.Addr
			mgmtNet  netip.Prefix
		}{rank: rank, control: inv.Control, mgmtAddr: mgmtAddr, mgmtNet: mgmtNet}
		rankOf[name] = rank
		order = append(order, name)
		ports[name] = make(map[string]portInfo)
		observations[name] = make(map[string][]string)
		for iface, pp := range inv.Ports {
			mac := strings.ToLower(pp.Mac)
			if !reMAC.MatchString(mac) {
				return fmt.Errorf("fabric: direct plan: %s/%s: invalid MAC", name, iface)
			}
			if _, dup := seenMACs[mac]; dup {
				return fmt.Errorf("fabric: direct plan: duplicate MAC")
			}
			seenMACs[mac] = name + "/" + iface
			macByEnd[name+"/"+iface] = mac
			ports[name][iface] = portInfo{hca: pp.HCA, mtu: pp.MTU}
			obs := probe[iface]
			if len(obs) == 0 {
				return fmt.Errorf("fabric: direct plan: %s/%s: no neighbor", name, iface)
			}
			observations[name][iface] = obs
		}
	}
	if len(nodes) < 2 {
		return fmt.Errorf("fabric: direct plan: need two nodes")
	}
	var mgmtNet netip.Prefix
	first := true
	for _, v := range nodes {
		if first {
			mgmtNet = v.mgmtNet
			first = false
		} else if v.mgmtNet != mgmtNet {
			return fmt.Errorf("fabric: direct plan: subnet mismatch")
		}
	}
	var pools []netip.Prefix
	if base != "" {
		b, err := netip.ParsePrefix(base + ".0.0/16")
		if err != nil {
			return fmt.Errorf("fabric: direct plan: invalid base")
		}
		pools = []netip.Prefix{b.Masked()}
		private := []netip.Prefix{mustPrefix("10.0.0.0/8"), mustPrefix("172.16.0.0/12"), mustPrefix("192.168.0.0/16")}
		ok := false
		for _, pn := range private {
			if pn.Contains(pools[0].Addr()) {
				ok = true
				break
			}
		}
		if !ok {
			return fmt.Errorf("fabric: direct plan: SPARK_BASE must select a private /16")
		}
	} else {
		for s := 200; s <= 250; s++ {
			p, _ := netip.ParsePrefix(fmt.Sprintf("10.%d.0.0/16", s))
			pools = append(pools, p.Masked())
		}
	}
	// Build one edge per observed lane (parallel cables stay separate).
	type edge struct{ left, right string }
	var edges []edge
	seenEdge := map[string]bool{}
	for _, name := range order {
		for peer := range nodes {
			if name == peer {
				continue
			}
			for iface := range ports[name] {
				for _, mac := range observations[name][iface] {
					if peerEnd, ok := seenMACs[strings.ToLower(mac)]; ok {
						peerName, _, _ := strings.Cut(peerEnd, "/")
						if peerName == peer {
							key := name + "/" + iface + "|" + peerEnd
							rev := peerEnd + "|" + name + "/" + iface
							if seenEdge[key] || seenEdge[rev] {
								continue
							}
							seenEdge[key] = true
							edges = append(edges, edge{left: name + "/" + iface, right: peerEnd})
						}
					}
				}
			}
		}
	}
	sort.Slice(edges, func(i, j int) bool {
		if edges[i].left != edges[j].left {
			return edges[i].left < edges[j].left
		}
		return edges[i].right < edges[j].right
	})
	// Allocate /30s sequentially: left gets .1, right gets .2.
	addresses := make(map[string]netip.Addr)
	applMTU := make(map[string]int)
	appliedMTU := applMTU
	allocated := []netip.Prefix{}
	var occupied []netip.Prefix
	for _, e := range edges {
		ln, li, _ := strings.Cut(e.left, "/")
		rn, ri, _ := strings.Cut(e.right, "/")
		var target int
		if mtu != "" {
			v, err := strconv.Atoi(mtu)
			if err != nil {
				return fmt.Errorf("fabric: direct plan: invalid mtu")
			}
			target = v
		} else {
			a := ports[ln][li].mtu
			b := ports[rn][ri].mtu
			if a == 0 {
				a = b
			}
			if b == 0 {
				b = a
			}
			target = a
			if b < target {
				target = b
			}
			if target == 0 {
				target = 9000
			}
		}
		appliedMTU[e.left] = target
		appliedMTU[e.right] = target
		if _, ok := addresses[e.left]; ok {
			continue
		}
		net, err := allocFree30(pools, occupied, allocated)
		if err != nil {
			return err
		}
		hosts := hostsOf(net)
		if len(hosts) < 2 {
			return fmt.Errorf("fabric: direct plan: bad /30")
		}
		addresses[e.left] = hosts[0]
		addresses[e.right] = hosts[1]
		occupied = append(occupied, net)
		allocated = append(allocated, net)
	}
	if err := os.WriteFile(filepath.Join(directory, "mesh-management-subnet"), []byte(mgmtNet.String()+"\n"), 0o600); err != nil {
		return err
	}
	// Write per-node files
	for _, name := range order {
		rank := rankOf[name]
		hosts := []string{"# spark-pair-begin"}
		for _, other := range order {
			hosts = append(hosts, fmt.Sprintf("%s %s-mgmt", nodes[other].mgmtAddr.String(), other))
		}
		var config []string
		var paths []string
		var hcas []string
		counts := make(map[string]int)
		for _, e := range edges {
			for _, dir := range []struct{ me, peer string }{{e.left, e.right}, {e.right, e.left}} {
				meName, meIface, _ := strings.Cut(dir.me, "/")
				if meName != name {
					continue
				}
				peerName, _, _ := strings.Cut(dir.peer, "/")
				idx := counts[peerName]
				counts[peerName]++
				own := addresses[dir.me].String() + "/30"
				other := addresses[dir.peer].String()
				hosts = append(hosts, fmt.Sprintf("%s %s-cx%d", other, peerName, idx))
				config = append(config, fmt.Sprintf("%s\t%s\t%d", meIface, own, appliedMTU[dir.me]))
				peerMAC := macByEnd[dir.peer]
				paths = append(paths, fmt.Sprintf("%s\t%s\t%s\t%s\t%s", meIface, own, peerName, other, peerMAC))
				if pi, ok := ports[name][meIface]; ok {
					hcas = append(hcas, pi.hca)
				}
			}
		}
		hosts = append(hosts, "# spark-pair-end")
		if err := os.WriteFile(filepath.Join(directory, fmt.Sprintf("mesh-hosts-%d", rank)), []byte(strings.Join(hosts, "\n")+"\n"), 0o600); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(directory, fmt.Sprintf("mesh-config-%d", rank)), []byte(strings.Join(config, "\n")+"\n"), 0o600); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(directory, fmt.Sprintf("mesh-links-%d", rank)), []byte(strings.Join(paths, "\n")+"\n"), 0o600); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(directory, fmt.Sprintf("mesh-control-%d", rank)), []byte(nodes[name].control+"\n"), 0o600); err != nil {
			return err
		}
		hcaSet := make(map[string]bool)
		var hcaList []string
		for _, h := range hcas {
			if !hcaSet[h] {
				hcaSet[h] = true
				hcaList = append(hcaList, h)
			}
		}
		sort.Strings(hcaList)
		if err := os.WriteFile(filepath.Join(directory, fmt.Sprintf("mesh-hcas-%d", rank)), []byte(strings.Join(hcaList, ",")+"\n"), 0o600); err != nil {
			return err
		}
		aliases := []string{name + "-mgmt", nodes[name].mgmtAddr.String()}
		for _, c := range config {
			parts := strings.Split(c, "\t")
			if len(parts) >= 2 {
				aliases = append(aliases, strings.Split(parts[1], "/")[0])
			}
		}
		if err := os.WriteFile(filepath.Join(directory, fmt.Sprintf("existing-aliases-%d", rank)), []byte(strings.Join(aliases, ",")+"\n"), 0o600); err != nil {
			return err
		}
	}
	return nil
}

func mustPrefix(s string) netip.Prefix {
	p, _ := netip.ParsePrefix(s)
	return p.Masked()
}

func hostsOf(prefix netip.Prefix) []netip.Addr {
	base := prefix.Addr()
	bits := prefix.Bits()
	if bits != 30 {
		return nil
	}
	n := base.As4()
	first := uint32(n[0])<<24 | uint32(n[1])<<16 | uint32(n[2])<<8 | uint32(n[3])
	first += 1
	second := first + 1
	a1 := netip.AddrFrom4([4]byte{byte(first >> 24), byte(first >> 16), byte(first >> 8), byte(first)})
	a2 := netip.AddrFrom4([4]byte{byte(second >> 24), byte(second >> 16), byte(second >> 8), byte(second)})
	return []netip.Addr{a1, a2}
}

func allocFree30(pools, occupied, allocated []netip.Prefix) (netip.Prefix, error) {
	for _, pool := range pools {
		start := pool.Addr()
		for i := 0; i < 1000; i++ {
			cand := netip.PrefixFrom(start, 30).Masked()
			conflict := false
			for _, o := range occupied {
				if cand.Overlaps(o) {
					conflict = true
					break
				}
			}
			for _, a := range allocated {
				if cand.Overlaps(a) {
					conflict = true
					break
				}
			}
			if !conflict {
				return cand, nil
			}
			v := cand.Addr().As4()
			val := uint32(v[0])<<24 | uint32(v[1])<<16 | uint32(v[2])<<8 | uint32(v[3])
			val += 4
			start = netip.AddrFrom4([4]byte{byte(val >> 24), byte(val >> 16), byte(val >> 8), byte(val)})
			if !pool.Contains(start) {
				break
			}
		}
	}
	return netip.Prefix{}, fmt.Errorf("fabric: direct plan: no conflict-free /30 remains")
}
