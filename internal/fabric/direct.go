package fabric

import (
	"bytes"
	"fmt"
	"net"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// Direct-netplan and direct-fabric planning helpers. Every function is pure
// (no filesystem, no hardware, no network) so it can be tested exactly as
// the original shell tool computes it. The live RoCE discovery the guard
// performed (ibdev2netdev scans, default-route scans, route-table sweeps)
// stays out: the caller supplies the sets and the planned rows, which keeps
// this package deterministic.

var (
	reDirectIface = regexp.MustCompile(`^[A-Za-z0-9_.-]{1,15}$`)
	reUUID        = regexp.MustCompile(`^[a-fA-F0-9]{8}(-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}$`)
	reNodeNum     = regexp.MustCompile(`^[1-9][0-9]*$`)
	reMgmtIface   = regexp.MustCompile(`^[a-zA-Z0-9_.-]+$`)
	reAliasList   = regexp.MustCompile(`^([a-zA-Z0-9][a-zA-Z0-9.-]*-mgmt)( [a-zA-Z0-9][a-zA-Z0-9.-]*-mgmt)*$`)
	reHostsIP     = regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$`)
	reHostsName   = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9.-]*-(mgmt|cx[0-9]+)$`)
	reMtuLine     = regexp.MustCompile(`(?m)^      mtu: [0-9]+$`)
)

// DirectLink is one row of the direct plan: the fabric interface, the
// IPv4 CIDR to assign, and the MTU. Row order in the slice is the order
// the original tool emitted; the renderer preserves it exactly.
//
// The CIDR carries the desired address (for example "10.160.0.1/30"). The
// renderer validates the prefix is 1..31 and the address is neither
// multicast, unspecified nor loopback, matching the guard's checks.
type DirectLink struct {
	Iface string
	CIDR  string
	MTU   int
}

// PriorEth describes the per-interface preimage the guard preserved when
// rendering: whether the prior stanza carried unknown keys or a dhcp4 value
// other than false, whether a NetworkManager UUID was present, and whether
// that UUID stanza had extra keys.
type PriorEth struct {
	HasUnknown   bool
	DHCP4Present bool
	DHCP4IsFalse bool
	HasNM        bool
	NMUUID       string
	NMHasExtra   bool
}

// DirectPrior is the parsed view of the prior direct or Sync netplan the
// renderer preserved. Present is false when no file exists; the renderer
// then behaves as if the prior were {"network": {"version": 2}}.
//
// The fields mark the split between parsed YAML and rendering: the caller
// supplies this via ParseDirectPrior or a hand-built value; the renderer
// only inspects the fields and never touches the live host.
//
// Args: see ParseDirectPrior and RenderDirectNetplan.
type DirectPrior struct {
	Present         bool
	Malformed       bool
	Renderer        string
	RendererPresent bool
	Ethenets        map[string]PriorEth
}

// unquote removes one layer of matching quotes from a YAML scalar.
func unquote(s string) string {
	if len(s) >= 2 {
		if (s[0] == '"' && s[len(s)-1] == '"') || (s[0] == '\'' && s[len(s)-1] == '\'') {
			return s[1 : len(s)-1]
		}
	}
	return s
}

// ParseDirectPrior parses the minimal YAML subset the guard accepted for the
// prior netplan: a top-level network mapping with version, renderer and
// ethernets. It extracts the renderer and the per-interface NetworkManager
// UUIDs and flags the outside-fabric and per-interface violations the guard
// reported as ValueError, so the renderer can fail closed on the same
// inputs. Anything the parser cannot classify as inside that subset is
// flagged as Malformed rather than silently defaulted.
//
// Args: data is the prior file bytes, or nil when no file exists.
//
// Returns: the structured preimage, or an error naming the first construct
// outside the direct-fabric subset.
func ParseDirectPrior(data []byte) (DirectPrior, error) {
	if data == nil {
		return DirectPrior{Present: false, Ethenets: map[string]PriorEth{}}, nil
	}
	prior := DirectPrior{Present: true, Ethenets: map[string]PriorEth{}}
	lines := strings.Split(string(data), "\n")
	var cur string
	var lastKey string
	hasVersion := false
	for _, raw := range lines {
		trimmedRight := strings.TrimRight(raw, " \t\r")
		if trimmedRight == "" {
			continue
		}
		trimLeft := strings.TrimLeft(trimmedRight, " ")
		if strings.HasPrefix(trimLeft, "#") {
			continue
		}
		indent := len(trimmedRight) - len(trimLeft)
		content := strings.TrimRight(trimLeft, " \t")
		switch indent {
		case 0:
			if !strings.HasPrefix(content, "network:") {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			rest := strings.TrimSpace(content[len("network:"):])
			if rest != "" && rest != "{}" {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			lastKey = ""
		case 2:
			if strings.HasPrefix(content, "version:") {
				val := strings.TrimSpace(content[len("version:"):])
				hasVersion = true
				if val != "2" {
					prior.Malformed = true
					return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
				}
				lastKey = "version"
			} else if strings.HasPrefix(content, "renderer:") {
				val := strings.TrimSpace(content[len("renderer:"):])
				if val == "" {
					prior.RendererPresent = true
					prior.Renderer = ""
				} else {
					prior.RendererPresent = true
					prior.Renderer = unquote(val)
				}
				lastKey = "renderer"
			} else if strings.HasPrefix(content, "ethernets:") {
				rest := strings.TrimSpace(content[len("ethernets:"):])
				if rest != "" && rest != "{}" {
					prior.Malformed = true
					return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
				}
				lastKey = "ethernets"
			} else {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
		case 4:
			name := strings.TrimSpace(content)
			if !strings.HasSuffix(name, ":") {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			name = strings.TrimSpace(name[:len(name)-1])
			if name == "" {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			cur = name
			if _, ok := prior.Ethenets[cur]; !ok {
				prior.Ethenets[cur] = PriorEth{}
			}
			lastKey = ""
		case 6:
			if cur == "" {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			eth := prior.Ethenets[cur]
			switch {
			case strings.HasPrefix(content, "dhcp4:"):
				val := strings.TrimSpace(content[len("dhcp4:"):])
				// YAML booleans false/no cover the guard's false test.
				lower := strings.ToLower(val)
				eth.DHCP4Present = true
				eth.DHCP4IsFalse = (lower == "false" || lower == "no")
				// dhcp4 with a comment after the value still resolves to the value token.
				// Keep the simple token comparison the guard's yaml load would give.
				prior.Ethenets[cur] = eth
				lastKey = "dhcp4"
			case strings.HasPrefix(content, "mtu:"):
				lastKey = "mtu"
			case strings.HasPrefix(content, "addresses:"):
				lastKey = "addresses"
			case strings.HasPrefix(content, "networkmanager:"):
				eth.HasNM = true
				prior.Ethenets[cur] = eth
				lastKey = "networkmanager"
			default:
				eth.HasUnknown = true
				prior.Ethenets[cur] = eth
				lastKey = ""
			}
		case 8:
			if cur == "" {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			if lastKey == "networkmanager" {
				eth := prior.Ethenets[cur]
				if strings.HasPrefix(content, "uuid:") {
					val := strings.TrimSpace(content[len("uuid:"):])
					eth.NMUUID = unquote(val)
				} else {
					eth.NMHasExtra = true
				}
				prior.Ethenets[cur] = eth
			} else if lastKey == "addresses" {
				// List items under addresses are expected and ignored.
				continue
			} else {
				// An 8-space key under an unrecognized parent is still unknown at the
				// parent level; keep it visible as unknown on the interface.
				eth := prior.Ethenets[cur]
				eth.HasUnknown = true
				prior.Ethenets[cur] = eth
			}
		default:
			if indent > 8 {
				// Nested passthrough content under networkmanager.* is an extra key.
				if lastKey == "networkmanager" {
					eth := prior.Ethenets[cur]
					eth.NMHasExtra = true
					prior.Ethenets[cur] = eth
					continue
				}
				if lastKey == "addresses" {
					continue
				}
			}
			prior.Malformed = true
			return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
		}
	}
	if !hasVersion {
		prior.Malformed = true
		return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
	}
	// A prior that loaded cleanly still reports unknown/dhcp state via the
	// per-interface record; RenderDirectNetplan is the fail-closed gate.
	return prior, nil
}

// ParseDirectRows parses the tab-separated config rows the guard consumed:
// one "iface\tcidr\tmtu" line per direct interface, in emit order.
//
// Args: rows is the rows string (may be empty for no direct interfaces).
//
// Returns: the parsed links in order, or an error naming the malformed row.
func ParseDirectRows(rows string) ([]DirectLink, error) {
	if strings.TrimSpace(rows) == "" {
		return nil, fmt.Errorf("fabric: parse direct rows: Sync file must exclusively describe all selected RoCE interfaces")
	}
	var out []DirectLink
	for _, line := range strings.Split(rows, "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		parts := strings.Split(line, "\t")
		if len(parts) != 3 {
			return nil, fmt.Errorf("fabric: parse direct rows: invalid or non-fabric endpoint: %s", strings.TrimSpace(line))
		}
		iface := strings.TrimSpace(parts[0])
		cidr := strings.TrimSpace(parts[1])
		mtuStr := strings.TrimSpace(parts[2])
		if iface == "" || cidr == "" || mtuStr == "" {
			return nil, fmt.Errorf("fabric: parse direct rows: invalid or non-fabric endpoint: %s", iface)
		}
		mtu, err := strconv.Atoi(mtuStr)
		if err != nil || strconv.Itoa(mtu) != mtuStr {
			// Preserve the guard's isdecimal() rejection for non-digit input.
			allDigit := true
			for _, r := range mtuStr {
				if r < '0' || r > '9' {
					allDigit = false
					break
				}
			}
			if !allDigit || err != nil {
				return nil, fmt.Errorf("fabric: parse direct rows: invalid or non-fabric endpoint: %s", iface)
			}
		}
		out = append(out, DirectLink{Iface: iface, CIDR: cidr, MTU: mtu})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("fabric: parse direct rows: Sync file must exclusively describe all selected RoCE interfaces")
	}
	return out, nil
}

// RenderDirectNetplan reimplements the guard's render() byte-for-byte, but
// as a pure function of caller-supplied data. Discovery never happens here:
// the caller passes the RoCE device set (the guard's roce_ports) and the
// default-route device set (its "ip -j route show default" scan) alongside
// the planned rows. The prior netplan arrives pre-parsed (see
// ParseDirectPrior) so rendering stays deterministic without a YAML engine.
//
// The output is byte-identical to the guard's candidate file:
//
//	# Managed by spark-pair-setup direct mesh
//	network:
//	  version: 2
//	  renderer: NetworkManager   # only when the prior had one
//	  ethernets:
//	    <iface>:
//	      dhcp4: no
//	      mtu: <n>
//	      addresses:
//	        - <cidr>
//	      networkmanager:        # only when the prior had a valid UUID
//	        uuid: "<uuid>"
//
// Args: links is the ordered plan rows (iface, CIDR, MTU); prior is the
// parsed prior (Present false for a fresh fabric); takingSync reports
// whether the rows retire a Sync file (the guard required the Sync file to
// describe exactly the wanted interfaces in that case); devices is the
// RoCE device set; defaults is the set of interfaces carrying a default
// route. Devices and defaults may be nil to skip the membership checks
// when a caller has no live scan.
//
// Returns: the YAML bytes as a string ending with a newline, or an error
// naming the first offending row or prior construct.
func RenderDirectNetplan(links []DirectLink, prior DirectPrior, takingSync bool, devices, defaults map[string]bool) (string, error) {
	if len(links) == 0 {
		return "", fmt.Errorf("fabric: render direct netplan: Sync file must exclusively describe all selected RoCE interfaces")
	}
	if prior.Malformed {
		return "", fmt.Errorf("fabric: render direct netplan: existing file includes settings outside the direct fabric")
	}
	if prior.RendererPresent {
		if prior.Renderer != "networkd" && prior.Renderer != "NetworkManager" {
			return "", fmt.Errorf("fabric: render direct netplan: unexpected renderer %q", prior.Renderer)
		}
	}
	wanted := make(map[string]struct{}, len(links))
	var b strings.Builder
	b.WriteString("# Managed by spark-pair-setup direct mesh\n")
	b.WriteString("network:\n")
	b.WriteString("  version: 2\n")
	if prior.RendererPresent && prior.Renderer != "" {
		fmt.Fprintf(&b, "  renderer: %s\n", prior.Renderer)
	}
	b.WriteString("  ethernets:\n")
	for _, link := range links {
		iface := link.Iface
		cidr := link.CIDR
		mtu := link.MTU
		if !reDirectIface.MatchString(iface) || (devices != nil && !devices[iface]) || (defaults != nil && defaults[iface]) {
			return "", fmt.Errorf("fabric: render direct netplan: invalid or non-fabric endpoint: %s", iface)
		}
		if _, ok := wanted[iface]; ok {
			return "", fmt.Errorf("fabric: render direct netplan: invalid or non-fabric endpoint: %s", iface)
		}
		if mtu < 576 || mtu > 65535 {
			return "", fmt.Errorf("fabric: render direct netplan: invalid or non-fabric endpoint: %s", iface)
		}
		ip, ipNet, err := net.ParseCIDR(cidr)
		if err != nil {
			return "", fmt.Errorf("fabric: render direct netplan: invalid direct address: %s", cidr)
		}
		ones, bits := ipNet.Mask.Size()
		if bits != 32 || ones < 1 || ones > 31 || ip.IsMulticast() || ip.IsUnspecified() || ip.IsLoopback() {
			return "", fmt.Errorf("fabric: render direct netplan: invalid direct address: %s", cidr)
		}
		// The guard rejected multicast/unspecified/loopback on the host IP,
		// which is what ip (and ipNet.IP) now holds.
		canon := ip.String() + "/" + strconv.Itoa(ones)
		var eth PriorEth
		if prior.Present {
			if v, ok := prior.Ethenets[iface]; ok {
				eth = v
			}
		}
		if prior.Present && eth.HasUnknown {
			return "", fmt.Errorf("fabric: render direct netplan: unrecognized configuration on %s; retaining it", iface)
		}
		if prior.Present && eth.DHCP4Present && !eth.DHCP4IsFalse {
			return "", fmt.Errorf("fabric: render direct netplan: unrecognized configuration on %s; retaining it", iface)
		}
		wanted[iface] = struct{}{}
		fmt.Fprintf(&b, "    %s:\n", iface)
		b.WriteString("      dhcp4: no\n")
		fmt.Fprintf(&b, "      mtu: %d\n", mtu)
		b.WriteString("      addresses:\n")
		fmt.Fprintf(&b, "        - %s\n", canon)
		if prior.Present && eth.HasNM {
			if eth.NMHasExtra || !reUUID.MatchString(eth.NMUUID) {
				return "", fmt.Errorf("fabric: render direct netplan: unexpected NetworkManager configuration on %s", iface)
			}
			b.WriteString("      networkmanager:\n")
			fmt.Fprintf(&b, "        uuid: %q\n", eth.NMUUID)
		}
	}
	// The guard required a non-empty wanted set; already checked. When a Sync
	// file is being retired it must list exactly the wanted interfaces.
	priorKeys := map[string]struct{}{}
	if prior.Present {
		for k := range prior.Ethenets {
			priorKeys[k] = struct{}{}
		}
	}
	if takingSync {
		if len(priorKeys) != len(wanted) {
			return "", fmt.Errorf("fabric: render direct netplan: Sync file must exclusively describe all selected RoCE interfaces")
		}
		for k := range priorKeys {
			if _, ok := wanted[k]; !ok {
				return "", fmt.Errorf("fabric: render direct netplan: Sync file must exclusively describe all selected RoCE interfaces")
			}
		}
	}
	return b.String(), nil
}

// DirectNetplanSameOwned mirrors the guard's same_owned: live bytes are
// considered equal to the accepted bytes when every difference is a numeric
// MTU edit. Each "mtu:" line must hold 576..65535; all such lines are then
// stripped before comparison.
//
// Args: actual is the live managed YAML, expected is the accepted YAML.
//
// Returns: true when the two agree modulo MTU numbers.
func DirectNetplanSameOwned(actual, expected []byte) bool {
	if actual == nil {
		return false
	}
	matches := reMtuLine.FindAll(actual, -1)
	for _, m := range matches {
		fields := strings.Fields(string(m))
		if len(fields) < 2 {
			return false
		}
		n, err := strconv.Atoi(fields[1])
		if err != nil || n < 576 || n > 65535 {
			return false
		}
	}
	strippedActual := reMtuLine.ReplaceAll(actual, []byte("      mtu:"))
	strippedExpected := reMtuLine.ReplaceAll(expected, []byte("      mtu:"))
	return bytes.Equal(strippedActual, strippedExpected)
}

// DirectMgmtAlias returns the management alias for a node.
// The direct fabric addresses every node by "<name>-mgmt" on the shared
// management subnet; the original shell tool derives the same string in
// cluster_control_host.
func DirectMgmtAlias(name string) string { return name + "-mgmt" }

// DirectCxAlias returns the per-link alias "<name>-cx<i>" the direct mesh
// uses for the i-th lane to that peer.
func DirectCxAlias(name string, index int) string { return name + "-cx" + strconv.Itoa(index) }

// DirectControlHost mirrors cluster_control_host for a management fabric:
// direct and existing layouts both address the peer by -mgmt.
//
// Args: peer is the peer hostname (for example "spark-2"); management is
// whether the fabric is a management fabric (direct or existing).
//
// Returns: the alias the original tool would SSH to for orchestration.
func DirectControlHost(peer string, management bool) string {
	if management {
		return DirectMgmtAlias(peer)
	}
	return peer + "-cx0"
}

// DirectTransferHost mirrors cluster_transfer_host on a direct fabric: the
// per-link -cx0 alias wins when it exists in the managed hosts block;
// otherwise the -mgmt alias is used. On non-direct (switched) fabrics the
// -cx0 alias always wins.
//
// Args: peer is the peer hostname; hosts is the /etc/hosts content; direct
// reports whether the fabric is direct.
//
// Returns: the alias the original tool uses for bulk transfer.
func DirectTransferHost(peer, hosts string, direct bool) string {
	if !direct {
		return DirectCxAlias(peer, 0)
	}
	want := DirectCxAlias(peer, 0)
	managed := false
	for _, line := range strings.Split(hosts, "\n") {
		switch line {
		case "# spark-pair-begin":
			managed = true
		case "# spark-pair-end":
			managed = false
		default:
			if !managed {
				continue
			}
			fields := strings.Fields(line)
			if len(fields) >= 2 && fields[1] == want {
				return want
			}
		}
	}
	return DirectMgmtAlias(peer)
}

// PairingTargetParams is the pure target for one peer: the control alias
// used for orchestration, the transfer alias used for bulk data, and the
// sparse-mesh indices the verify step expects.
type PairingTargetParams struct {
	Peer     string
	Control  string
	Transfer string
	Indices  []int
}

// PlanPairingTarget plans the pairing target for one peer from pure inputs.
//
// Args: peer is the peer hostname; hosts is the /etc/hosts content; direct
// reports whether the fabric is direct; self is this box's hostname (unused
// for the per-peer target but kept for the caller symmetry); ifaces is the
// local interface list used by the non-management fallback.
//
// Returns: the computed control alias, transfer alias and sparse indices.
func PlanPairingTarget(peer, hosts, self string, direct bool, ifaces []string) PairingTargetParams {
	_ = self
	return PairingTargetParams{
		Peer:     peer,
		Control:  DirectControlHost(peer, direct || true),
		Transfer: DirectTransferHost(peer, hosts, direct),
		Indices:  DirectFabricPeerIndices(hosts, peer, ifaces, direct),
	}
}

// DirectFabricPeerIndices mirrors fabric_peer_indices: management fabrics
// read the -cxN indices from the managed hosts block (file order, duplicates
// preserved); any other layout yields the local interface indices.
//
// Args: hosts is hosts file content; peer is the peer hostname; ifaces is
// the local interface list for the non-management fallback; management
// reports whether the fabric is direct or existing.
//
// Returns: the indices for that peer, in file order.
func DirectFabricPeerIndices(hosts, peer string, ifaces []string, management bool) []int {
	if !management {
		indices := make([]int, len(ifaces))
		for i := range ifaces {
			indices[i] = i
		}
		return indices
	}
	prefix := peer + "-cx"
	var indices []int
	managed := false
	for _, line := range strings.Split(hosts, "\n") {
		switch line {
		case "# spark-pair-begin":
			managed = true
		case "# spark-pair-end":
			managed = false
		default:
			if !managed {
				continue
			}
			fields := strings.Fields(line)
			if len(fields) < 2 || !strings.HasPrefix(fields[1], prefix) {
				continue
			}
			rest := strings.TrimPrefix(fields[1], prefix)
			if rest == "" {
				continue
			}
			allDigit := true
			for _, r := range rest {
				if r < '0' || r > '9' {
					allDigit = false
					break
				}
			}
			if !allDigit {
				continue
			}
			n, err := strconv.Atoi(rest)
			if err == nil {
				indices = append(indices, n)
			}
		}
	}
	return indices
}

// SparsePeerIndicesMap collects, for every peer, the sparse-mesh indices a
// node has toward it. In a 3+ node sparse mesh a non-neighbor has no managed
// -cx lines and therefore an empty index list; the verify step treats that
// absence as a signal, not a silent pass.
//
// Args: hosts is hosts file content; self is this box's hostname; peers is
// the peer list (may be nil, in which case it is derived from the hosts
// block); direct reports whether the fabric is direct.
//
// Returns: a map from peer name to its index list.
func SparsePeerIndicesMap(hosts, self string, peers []string, direct bool) map[string][]int {
	if peers == nil {
		peers = []string{}
		// Derive from the managed block's -mgmt entries, excluding self.
		managed := false
		seen := map[string]bool{}
		for _, line := range strings.Split(hosts, "\n") {
			switch line {
			case "# spark-pair-begin":
				managed = true
			case "# spark-pair-end":
				managed = false
			default:
				if !managed {
					continue
				}
				fields := strings.Fields(line)
				if len(fields) < 2 {
					continue
				}
				name := fields[1]
				if !strings.HasSuffix(name, "-mgmt") {
					continue
				}
				peer := strings.TrimSuffix(name, "-mgmt")
				if peer == self {
					continue
				}
				if !seen[peer] {
					seen[peer] = true
					peers = append(peers, peer)
				}
			}
		}
	}
	out := make(map[string][]int, len(peers))
	for _, peer := range peers {
		out[peer] = DirectFabricPeerIndices(hosts, peer, nil, true)
	}
	_ = direct
	return out
}

// DirectMgmtNode is one node's management identity for hosts planning.
type DirectMgmtNode struct {
	Name string
	IP   string
}

// DirectHostLink is one per-peer direct link as seen by a node: the peer,
// the peer IP that appears on the -cx line, and the local CIDR whose network
// orders lanes within a segment.
type DirectHostLink struct {
	Peer    string
	PeerIP  string
	OwnCIDR string
}

// directNetworkOrder renders a CIDR's network address as an orderable integer.
func directNetworkOrder(cidr string) uint32 {
	_, ipNet, err := net.ParseCIDR(cidr)
	if err != nil {
		return 0
	}
	ip := ipNet.IP.To4()
	if ip == nil {
		return 0
	}
	return uint32(ip[0])<<24 | uint32(ip[1])<<16 | uint32(ip[2])<<8 | uint32(ip[3])
}

// BuildDirectHostsBlock generates the per-node managed hosts block the direct
// planner emitted: the -mgmt lines for every node in roster order, followed
// by the per-peer -cx lines sorted by (peer, network). Lane indices are
// assigned per-peer from 0, so each neighbor's first lane is -cx0.
//
// Args: nodes is the roster-ordered mgmt list (name and management IP);
// links is this node's direct links (peer, peer IP, own CIDR).
//
// Returns: the block text ending with a newline after the end marker.
func BuildDirectHostsBlock(nodes []DirectMgmtNode, links []DirectHostLink) string {
	sorted := append([]DirectHostLink(nil), links...)
	sort.SliceStable(sorted, func(i, j int) bool {
		if sorted[i].Peer != sorted[j].Peer {
			return sorted[i].Peer < sorted[j].Peer
		}
		return directNetworkOrder(sorted[i].OwnCIDR) < directNetworkOrder(sorted[j].OwnCIDR)
	})
	var b strings.Builder
	b.WriteString("# spark-pair-begin\n")
	for _, n := range nodes {
		fmt.Fprintf(&b, "%s %s-mgmt\n", n.IP, n.Name)
	}
	counts := map[string]int{}
	for _, l := range sorted {
		idx := counts[l.Peer]
		counts[l.Peer] = idx + 1
		fmt.Fprintf(&b, "%s %s-cx%d\n", l.PeerIP, l.Peer, idx)
	}
	b.WriteString("# spark-pair-end\n")
	return b.String()
}

// DirectAliasesForNode builds the alias list the direct planner wrote to
// existing-aliases: the node's own -mgmt alias, its management IP, the
// local per-link IPs, and the -cx aliases sized to the densest peer lane
// count.
//
// Args: name is this node's hostname; mgmtIP is its management IP; ownIPs
// is the local per-link IPs; maxLanes is the maximum lanes to any one peer
// (the alias list carries -cx0..-cx<maxLanes-1>).
//
// Returns: the alias slice in planner order.
func DirectAliasesForNode(name, mgmtIP string, ownIPs []string, maxLanes int) []string {
	aliases := []string{name + "-mgmt", mgmtIP}
	if len(ownIPs) > 0 {
		aliases = append(aliases, ownIPs...)
	}
	for i := 0; i < maxLanes; i++ {
		aliases = append(aliases, name+"-cx"+strconv.Itoa(i))
	}
	return aliases
}

// DirectExtraAliases mirrors the register-existing extra_aliases step on a
// direct fabric: cx names beyond -cx0..-cx3 are appended to the SSH config
// aliases. The -cx0..-cx3 names are already in the base Host line.
//
// Args: hosts is the proposed hosts block content.
//
// Returns: the space-prefixed extra names, or "" when none.
func DirectExtraAliases(hosts string) string {
	var out []string
	for _, line := range strings.Split(hosts, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		name := fields[1]
		if !matchCxSuffix(name) {
			continue
		}
		if matchCxLow(name) {
			continue
		}
		out = append(out, name)
	}
	if len(out) == 0 {
		return ""
	}
	return " " + strings.Join(out, " ")
}

func matchCxSuffix(name string) bool {
	// -cx[0-9]+$
	if !strings.Contains(name, "-cx") {
		return false
	}
	idx := strings.LastIndex(name, "-cx")
	rest := name[idx+3:]
	if rest == "" {
		return false
	}
	for _, r := range rest {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func matchCxLow(name string) bool {
	// -cx[0-3]$ : single digit 0..3 after -cx.
	if len(name) < 4 {
		return false
	}
	if !strings.HasSuffix(name, "-cx0") && !strings.HasSuffix(name, "-cx1") && !strings.HasSuffix(name, "-cx2") && !strings.HasSuffix(name, "-cx3") {
		return false
	}
	// Must be exactly the suffix, not part of a longer number (e.g. -cx10 ends in 0 but is not low).
	suffix := name[len(name)-4:]
	if suffix != "-cx0" && suffix != "-cx1" && suffix != "-cx2" && suffix != "-cx3" {
		return false
	}
	return true
}

// ValidateRegisterExistingInputs checks the three pure inputs the original
// tool validated with a single bracket expression: the node number is 1..245,
// the management interface matches ^[a-zA-Z0-9_.-]+$, and the alias list is
// a space-separated list of -mgmt aliases. This is the part of
// register_existing_local that decides whether to proceed at all; the file
// publication steps that follow are not part of this gate.
//
// Args: node is the node index string; managementIface is the control
// interface (for example "enP7s7"); aliases is the space-separated -mgmt
// alias list.
//
// Returns: nil on success, or an error naming the invalid value.
func ValidateRegisterExistingInputs(node, managementIface, aliases string) error {
	if !reNodeNum.MatchString(node) {
		return fmt.Errorf("fabric: validate register existing: invalid node %q", node)
	}
	n, err := strconv.Atoi(node)
	if err != nil || n < 1 || n > 245 {
		return fmt.Errorf("fabric: validate register existing: invalid node %q", node)
	}
	if !reMgmtIface.MatchString(managementIface) {
		return fmt.Errorf("fabric: validate register existing: invalid management interface %q", managementIface)
	}
	if !reAliasList.MatchString(aliases) {
		return fmt.Errorf("fabric: validate register existing: invalid aliases %q", aliases)
	}
	return nil
}

// ValidateRegisterExistingHosts checks the planned hosts block against
// itself and against the live /etc/hosts content, mirroring the awk in
// register_existing_local: every planned line must be an IPv4 with a -mgmt
// or -cxN name, planned names must be unique case-insensitively, and no
// planned name may appear on a non-managed line of the live hosts file.
//
// Args: planned is the proposed hosts block (the "hosts" argument);
// existing is the current /etc/hosts content.
//
// Returns: nil on success, or an error naming the offending name or line.
func ValidateRegisterExistingHosts(planned, existing string) error {
	plannedSet := map[string]bool{}
	plannedLines := strings.Split(planned, "\n")
	// A single trailing newline in the file terminates the last line; the
	// split artifact after it is not a blank line.
	if len(plannedLines) > 0 && plannedLines[len(plannedLines)-1] == "" {
		plannedLines = plannedLines[:len(plannedLines)-1]
	}
	for _, line := range plannedLines {
		if line == "# spark-pair-begin" || line == "# spark-pair-end" {
			continue
		}
		if strings.TrimSpace(line) == "" {
			// A blank line in the proposed block has NF 0 in awk and fails
			// the shape check.
			return fmt.Errorf("fabric: validate register existing: existing fabric aliases are invalid")
		}
		fields := strings.Fields(line)
		if len(fields) != 2 {
			return fmt.Errorf("fabric: validate register existing: existing fabric aliases are invalid")
		}
		if !reHostsIP.MatchString(fields[0]) || !reHostsName.MatchString(fields[1]) {
			return fmt.Errorf("fabric: validate register existing: existing fabric aliases are invalid")
		}
		key := strings.ToLower(fields[1])
		if plannedSet[key] {
			return fmt.Errorf("fabric: validate register existing: existing fabric aliases are invalid")
		}
		plannedSet[key] = true
	}
	if len(plannedSet) == 0 {
		return fmt.Errorf("fabric: validate register existing: existing fabric aliases are invalid")
	}
	managed := false
	for _, line := range strings.Split(existing, "\n") {
		if line == "# spark-pair-begin" {
			managed = true
			continue
		}
		if line == "# spark-pair-end" {
			managed = false
			continue
		}
		if managed {
			continue
		}
		fields := strings.Fields(line)
		for i := 1; i < len(fields); i++ {
			f := fields[i]
			if strings.HasPrefix(f, "#") {
				break
			}
			if plannedSet[strings.ToLower(f)] {
				return fmt.Errorf("fabric: validate register existing: existing fabric aliases are invalid")
			}
		}
	}
	return nil
}

// stateValue extracts a key=value entry from state file content.
func stateValue(stateContent, key string) string {
	for _, line := range strings.Split(stateContent, "\n") {
		if v, ok := strings.CutPrefix(line, key+"="); ok {
			return v
		}
	}
	return ""
}

// hostsIPFor looks up the first IPv4 for a hostname in the whole hosts file,
// scanning every line (the verify step does this for each -cx alias).
func hostsIPFor(hosts, name string) string {
	for _, line := range strings.Split(hosts, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[1] == name {
			return fields[0]
		}
	}
	return ""
}

// VerifyExistingPeer verdict for one peer, given observed hostnames the
// original tool would have collected over SSH and ping. It mirrors the
// nested loops of verify_existing_fabric without performing any I/O: the
// caller supplies controlObserved (the hostname answered on the control
// alias, "" when SSH failed) and linkObserved (index -> hostname, ""
// when the ping or SSH failed).
//
// Args: hosts is the /etc/hosts content; peer is the peer hostname; self
// is this box's hostname (unused here); direct reports whether the fabric
// is direct; controlObserved is the observed hostname on the control alias;
// linkObserved maps fabric index to its observed hostname.
//
// Returns: the per-link verification lines, or an error naming the mismatch.
func VerifyExistingPeer(hosts, peer, self string, direct bool, controlObserved string, linkObserved map[int]string) ([]string, error) {
	_ = self
	if controlObserved == "" {
		endpoint := DirectControlHost(peer, direct)
		return nil, fmt.Errorf("fabric: verify existing fabric: cannot authenticate to %s over management", endpoint)
	}
	if controlObserved != peer {
		endpoint := DirectControlHost(peer, direct)
		return nil, fmt.Errorf("fabric: verify existing fabric: unexpected host identity for %s: %s", endpoint, controlObserved)
	}
	indices := DirectFabricPeerIndices(hosts, peer, nil, true)
	if len(indices) == 0 {
		return nil, fmt.Errorf("fabric: verify existing fabric: missing fabric link to %s", peer)
	}
	var lines []string
	for _, idx := range indices {
		endpointIP := hostsIPFor(hosts, DirectCxAlias(peer, idx))
		if endpointIP == "" {
			return nil, fmt.Errorf("fabric: verify existing fabric: cannot reach %s over %s", peer, endpointIP)
		}
		actual, ok := linkObserved[idx]
		if !ok || actual == "" {
			return nil, fmt.Errorf("fabric: verify existing fabric: cannot authenticate to %s over %s", DirectCxAlias(peer, idx), endpointIP)
		}
		if actual != peer {
			return nil, fmt.Errorf("fabric: verify existing fabric: unexpected host identity for %s: %s", endpointIP, actual)
		}
		lines = append(lines, fmt.Sprintf("  %s -> %s", endpointIP, actual))
	}
	return lines, nil
}

// VerifyExistingFabric checks the pure verdict for the whole fabric from
// file contents and observed hostnames. It verifies, in the order the
// original tool verified them, that the state records a management fabric,
// that each peer's control alias authenticates to the right host, that each
// fabric link is present and authenticates, and — for a direct fabric —
// that the live direct Netplan is owned by the mesh (modulo MTU edits).
//
// Args: stateContent is ~/.spark-pair-state content; hostsContent is
// /etc/hosts content; self is this box's hostname; actualNetplan is the
// live direct netplan bytes (nil when absent); expectedNetplan is the
// accepted direct bytes to compare against; controlObserved maps peer to
// the hostname observed on its control alias; linkObserved maps peer to
// index to observed hostname.
//
// Returns: nil when every check matches, or an error naming the first
// mismatch.
func VerifyExistingFabric(stateContent, hostsContent, self string, actualNetplan, expectedNetplan []byte, controlObserved map[string]string, linkObserved map[string]map[int]string) error {
	layout := stateValue(stateContent, "fabric_layout")
	direct := layout == "direct"
	management := layout == "direct" || layout == "existing"
	if !management {
		return fmt.Errorf("fabric: verify existing fabric: unknown fabric layout %q", layout)
	}
	// Derive peers from the managed block's -mgmt entries when management,
	// otherwise (switched) from -cx0.
	var peers []string
	managed := false
	seen := map[string]bool{}
	suffix := "-mgmt"
	if !direct {
		suffix = "-cx0"
	}
	for _, line := range strings.Split(hostsContent, "\n") {
		switch line {
		case "# spark-pair-begin":
			managed = true
		case "# spark-pair-end":
			managed = false
		default:
			if !managed {
				continue
			}
			fields := strings.Fields(line)
			if len(fields) < 2 || !strings.HasSuffix(fields[1], suffix) {
				continue
			}
			name := strings.TrimSuffix(fields[1], suffix)
			if name == self {
				continue
			}
			if seen[name] {
				continue
			}
			seen[name] = true
			peers = append(peers, name)
		}
	}
	// Verify each peer's identities.
	for _, peer := range peers {
		ctrl, ok := controlObserved[peer]
		if !ok || ctrl == "" {
			return fmt.Errorf("fabric: verify existing fabric: cannot authenticate to %s over management", DirectControlHost(peer, management))
		}
		if ctrl != peer {
			return fmt.Errorf("fabric: verify existing fabric: unexpected host identity for %s: %s", DirectControlHost(peer, management), ctrl)
		}
		indices := DirectFabricPeerIndices(hostsContent, peer, nil, management)
		if len(indices) == 0 {
			return fmt.Errorf("fabric: verify existing fabric: missing fabric link to %s", peer)
		}
		for _, idx := range indices {
			ip := hostsIPFor(hostsContent, DirectCxAlias(peer, idx))
			if ip == "" {
				return fmt.Errorf("fabric: verify existing fabric: cannot reach %s over %s", peer, ip)
			}
			m, ok := linkObserved[peer]
			if !ok {
				return fmt.Errorf("fabric: verify existing fabric: cannot authenticate to %s over %s", DirectCxAlias(peer, idx), ip)
			}
			actual, ok := m[idx]
			if !ok || actual == "" {
				return fmt.Errorf("fabric: verify existing fabric: cannot authenticate to %s over %s", DirectCxAlias(peer, idx), ip)
			}
			if actual != peer {
				return fmt.Errorf("fabric: verify existing fabric: unexpected host identity for %s: %s", ip, actual)
			}
		}
	}
	// For a direct fabric the Netplan must be present and owned.
	// An existing fabric has no direct Netplan to check.
	if direct {
		if actualNetplan == nil {
			return fmt.Errorf("fabric: verify existing fabric: missing direct netplan")
		}
		if expectedNetplan != nil && !DirectNetplanSameOwned(actualNetplan, expectedNetplan) {
			return fmt.Errorf("fabric: verify existing fabric: direct netplan mismatch")
		}
	}
	return nil
}
