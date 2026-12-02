package fabric

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// lessName compares interface names the way `sort` orders them under the
// original implementation's en_US locale: case-insensitive first, then a lowercase-first
// case tie-break (so "enp1..." precedes "enP2..." — byte order reverses
// them, putting 'P' first).
func lessName(a, b string) bool {
	la, lb := strings.ToLower(a), strings.ToLower(b)
	if la != lb {
		return la < lb
	}
	for i := 0; i < len(a) && i < len(b); i++ {
		if a[i] == b[i] {
			continue
		}
		return caseRank(a[i]) < caseRank(b[i])
	}
	return len(a) < len(b)
}

// caseRank orders c for the case tie-break: lowercase before the matching
// uppercase (the en_US strcoll direction, opposite of byte order). Digits
// and punctuation can never differ at a tie-break position (case-folding
// would already have compared them equal), so they keep byte order.
func caseRank(c byte) int {
	switch {
	case c >= 'a' && c <= 'z':
		return int(c-'a')*2 + 0
	case c >= 'A' && c <= 'Z':
		return int(c-'A')*2 + 1
	default:
		return int(c)
	}
}

// IfaceLink is one ($1, $5) pair from an ibdev2netdev line whose fields read
// "==>" and "(Up)": the HCA port's device and the netdev it maps to.
type IfaceLink struct {
	Dev   string
	Iface string
}

// ParsedIfaces is the result of parsing ibdev2netdev output. Ifaces and Devs
// are ordered as the original implementation's `| sort` pipelines order them: under the
// en_US locale the original implementation runs in, letters compare case-insensitively first
// (digits before letters), with case itself only a final tie-break — not
// byte order, where 'P' precedes 'p'. Links keeps input order, matching
// mesh_inventory_ports. Keeping the three lists in one value stops a caller
// from using mismatched parses of the same output.
type ParsedIfaces struct {
	Ifaces []string
	Devs   []string
	Links  []IfaceLink
}

// ParseIdev2Netdev mirrors the pure parsing inside the original implementation's detect_ifaces
// and mesh_inventory_ports: interfaces are $5 of lines matching /Up\)/ with
// parens stripped (tr -d '()'), devices are $1 of the same lines, and links
// are ($1, $5) where $4 is "==>" and $6 is exactly "(Up)". A line whose
// "Up)" appears only inside a later field still counts as a matching line
// for Ifaces/Devs (awk's regex is unanchored) but never forms a link.
//
// Args: output is raw ibdev2netdev stdout.
//
// Returns: the parsed lists, or an error when no interface is Up (the
// original implementation's detect_ifaces aborts there, so the port fails closed here too).
func ParseIdev2Netdev(output string) (ParsedIfaces, error) {
	var parsed ParsedIfaces
	for _, line := range strings.Split(output, "\n") {
		fields := strings.Fields(line)
		if strings.Contains(line, "Up)") {
			var iface string
			if len(fields) >= 5 {
				iface = fields[4]
			}
			parsed.Ifaces = append(parsed.Ifaces, strings.NewReplacer("(", "", ")", "").Replace(iface))
			parsed.Devs = append(parsed.Devs, fields[0])
		}
		if len(fields) >= 6 && fields[3] == "==>" && fields[5] == "(Up)" {
			parsed.Links = append(parsed.Links, IfaceLink{Dev: fields[0], Iface: fields[4]})
		}
	}
	sort.Slice(parsed.Ifaces, func(i, j int) bool { return lessName(parsed.Ifaces[i], parsed.Ifaces[j]) })
	sort.Slice(parsed.Devs, func(i, j int) bool { return lessName(parsed.Devs[i], parsed.Devs[j]) })
	if len(parsed.Ifaces) == 0 {
		return ParsedIfaces{}, fmt.Errorf("fabric: parse ibdev2netdev: no interfaces Up")
	}
	return parsed, nil
}

// InterfaceAddress returns the switched-fabric /24 address for interface
// index on fleet node N: BASE.(100+index).(9+N)/24. This is the shell
// arithmetic write_netplan uses both in the netplan it emits and in its
// "Applied" summary, so one helper keeps the two from drifting apart.
//
// Args: base is the first two subnet octets (e.g. "192.168"); index is the
// zero-based interface position; node is the fleet node index (1..245, the
// roster range, so the host octet stays in 10..254).
//
// Returns: the CIDR address, or an error naming the bad input.
func InterfaceAddress(base string, index, node int) (string, error) {
	if base == "" || strings.ContainsAny(base, " \t\r\n:#") {
		return "", fmt.Errorf("fabric: interface address: base %q is invalid", base)
	}
	if index < 0 || index > 155 {
		return "", fmt.Errorf("fabric: interface address: index %d is outside 0..155", index)
	}
	if node < 1 || node > 245 {
		return "", fmt.Errorf("fabric: interface address: node %d is outside 1..245", node)
	}
	return fmt.Sprintf("%s.%d.%d/24", base, 100+index, 9+node), nil
}

// RenderNetplan renders the switched-fabric netplan YAML exactly as the
// original implementation's write_netplan emits it: network:/version: 2/ethernets with one
// stanza per interface (addresses, dhcp4: no, and mtu only when set). The
// parameters mirror the original implementation's globals: base is BASE, node is write_netplan's
// $1, ifaces is IFACES in fabric order (index i gets .100+i), and mtu is MTU
// (empty renders no mtu lines).
//
// Args: base is the first two subnet octets; node is the fleet node index;
// ifaces lists the QSFP interfaces; mtu is the link MTU or "" for none.
//
// Returns: the YAML, ending with a newline; or an error naming the bad input.
func RenderNetplan(base string, node int, ifaces []string, mtu string) (string, error) {
	if len(ifaces) == 0 {
		return "", fmt.Errorf("fabric: render netplan: no interfaces")
	}
	for _, iface := range ifaces {
		if iface == "" || strings.ContainsAny(iface, " \t\r\n:") {
			return "", fmt.Errorf("fabric: render netplan: interface %q is invalid", iface)
		}
	}
	if mtu != "" {
		if n, err := strconv.Atoi(mtu); err != nil || n <= 0 {
			return "", fmt.Errorf("fabric: render netplan: mtu %q is invalid", mtu)
		}
	}
	var b strings.Builder
	b.WriteString("network:\n  version: 2\n  ethernets:\n")
	for i, iface := range ifaces {
		addr, err := InterfaceAddress(base, i, node)
		if err != nil {
			return "", fmt.Errorf("fabric: render netplan: %w", err)
		}
		fmt.Fprintf(&b, "    %s:\n      addresses:\n        - %s\n      dhcp4: no\n", iface, addr)
		if mtu != "" {
			fmt.Fprintf(&b, "      mtu: %s\n", mtu)
		}
	}
	return b.String(), nil
}
