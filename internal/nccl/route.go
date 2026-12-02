// Package nccl implements the pure NCCL routing and measurement decisions:
// which IPv4 prefix distinguishes the registered RoCE rails, which
// environment assignments express it, and whether a benchmark capture is a
// trustworthy score. NCCL compares IPv4-mapped GIDs using one prefix length
// for the whole communicator, so the prefix decision comes from the full
// rank inventory rather than from any single rail.
//
// Every function takes its inputs explicitly — the original implementation reads them from
// globals, state, and live commands — so the behavior is exactly testable
// without hardware. Live probing (nccl_route_prefix_live) and the build,
// verify, and benchmark lifecycle stay outside this package.
package nccl

import (
	"fmt"
	"math/bits"
	"net/netip"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// routeError reports a routing-decision failure using the original implementation's exit
// sentence, so the failure stays recognizable next to original implementation output.
func routeError(detail string) error {
	return fmt.Errorf("nccl: route: Cannot determine NCCL subnet routing: %s", detail)
}

// ifacePattern mirrors the interface-name check in nccl_rank_cidrs.
var ifacePattern = regexp.MustCompile(`^[a-zA-Z0-9_.-]+$`)

// cidrPattern mirrors the address check in nccl_rank_cidrs. The original implementation
// accepts any dotted-numeric/prefix spelling here and validates the subnet
// strictly only later, so this port does the same.
var cidrPattern = regexp.MustCompile(`^[0-9.]+/[0-9]+$`)

// routingPrefixPattern mirrors the case patterns in nccl_route_assignments:
// a valid routing prefix is 1-9, 10-29, or 30-32.
var routingPrefixPattern = regexp.MustCompile(`^([1-9]|[12][0-9]|3[012])$`)

// RankCIDRInput carries the two command outputs that nccl_rank_cidrs
// combines into one rank's address row.
type RankCIDRInput struct {
	// IBDev2Netdev is the stdout of ibdev2netdev.
	IBDev2Netdev string
	// AddrOutputs maps an interface name to the stdout of
	// `ip -o -4 addr show dev <iface> scope global`.
	AddrOutputs map[string]string
}

// RouteEnvInput carries the dispatch inputs behind nccl_route_prefix and
// nccl_route_env: the fabric kind, the stored routing state, and the live
// inventory result used when nothing is stored.
type RouteEnvInput struct {
	// ManagementFabric reports the original implementation's management_fabric: an existing
	// or direct fabric routes through the stored/live prefix, while a
	// switched fabric never sets the routing variables.
	ManagementFabric bool
	// StoredPrefix is the state value nccl_route_prefix. An empty value
	// means older registrations that must be inventoried live.
	StoredPrefix string
	// LivePrefix is the nccl_route_prefix_live result, probed outside this
	// package (live probing is not part of this slice).
	LivePrefix string
	// LiveOK reports whether live probing produced LivePrefix. When false
	// and no prefix is stored, the prefix cannot be determined.
	LiveOK bool
}

// EnvAssignment is one "NAME=value" entry of the original implementation's route assignments.
type EnvAssignment struct {
	Name  string
	Value string
}

// String renders the assignment exactly as the original implementation lists it.
func (a EnvAssignment) String() string { return a.Name + "=" + a.Value }

// rankAddress is one RoCE address: the interface address and the subnet it
// belongs to (the original implementation's IPv4Interface).
type rankAddress struct {
	ip  uint32
	net netip.Prefix
}

// parseRankAddress parses one inventory field ("10.0.1.1/24", or a bare
// "10.0.1.1" which means /32) exactly as ipaddress.IPv4Interface does:
// leading-zero octets are rejected, while a leading-zero prefix length is
// accepted. netip.ParsePrefix rejects the latter, so the address and the
// prefix length are parsed separately here.
func parseRankAddress(field string) (rankAddress, error) {
	text := field
	prefixLen := 32
	if addrPart, bitsPart, found := strings.Cut(text, "/"); found {
		text = addrPart
		n, err := strconv.Atoi(bitsPart)
		if err != nil || n < 0 || n > 32 {
			return rankAddress{}, fmt.Errorf("invalid rank address %q: bad prefix length %q", field, bitsPart)
		}
		prefixLen = n
	}
	addr, err := netip.ParseAddr(text)
	if err != nil || !addr.Is4() {
		return rankAddress{}, fmt.Errorf("invalid rank address %q", field)
	}
	octets := addr.As4()
	ip := uint32(octets[0])<<24 | uint32(octets[1])<<16 | uint32(octets[2])<<8 | uint32(octets[3])
	return rankAddress{ip: ip, net: netip.PrefixFrom(addr, prefixLen).Masked()}, nil
}

// SelectRoute mirrors nccl_route_select: from one address row per rank it
// decides the single IPv4 prefix that keeps every rank pair on its own
// rail. Two ranks, or a full inventory where every rank touches every rail,
// need no routing ("off"); a partial inventory gets the tightest prefix that
// still separates every rail, or "incompatible" when none exists.
//
// Args: rankText holds one whitespace-separated address row per line, as
// the original implementation receives it on stdin.
//
// Returns: "off", a decimal prefix, or "incompatible". Malformed input is
// an error, never a guess.
func SelectRoute(rankText string) (string, error) {
	lines := strings.Split(strings.TrimSuffix(rankText, "\n"), "\n")
	rows := make([][]rankAddress, 0, len(lines))
	for _, line := range lines {
		fields := strings.Fields(line)
		row := make([]rankAddress, 0, len(fields))
		for _, field := range fields {
			addr, err := parseRankAddress(field)
			if err != nil {
				return "", routeError(err.Error())
			}
			row = append(row, addr)
		}
		rows = append(rows, row)
	}
	if len(rows) < 2 {
		return "", routeError("incomplete rank inventory")
	}
	for _, row := range rows {
		if len(row) == 0 {
			return "", routeError("incomplete rank inventory")
		}
	}
	rails := map[netip.Prefix][]uint32{}
	for _, row := range rows {
		seen := make(map[netip.Prefix]bool, len(row))
		for _, addr := range row {
			// A rank with two ports on one RoCE subnet cannot be
			// separated by any communicator-wide prefix.
			if seen[addr.net] {
				return "", routeError("multiple ports on one rank share a RoCE subnet")
			}
			seen[addr.net] = true
			rails[addr.net] = append(rails[addr.net], addr.ip)
		}
	}
	for _, group := range rails {
		if len(group) < 2 {
			return "", routeError("a RoCE subnet has duplicate addresses or no peer")
		}
		seen := make(map[uint32]bool, len(group))
		for _, ip := range group {
			if seen[ip] {
				return "", routeError("a RoCE subnet has duplicate addresses or no peer")
			}
			seen[ip] = true
		}
	}
	// A row's networks are a subset of the rails with distinct members, so
	// equal cardinality means the row touches every rail.
	if len(rows) == 2 {
		return "off", nil
	}
	full := true
	for _, row := range rows {
		if len(row) != len(rails) {
			full = false
			break
		}
	}
	if full {
		return "off", nil
	}
	preferred := 0
	for prefix := range rails {
		if prefix.Bits() > preferred {
			preferred = prefix.Bits()
		}
	}
	// upper keeps every rail internally consistent: no group's addresses
	// may differ within the routing prefix.
	upper := 33
	for _, group := range rails {
		low, high := group[0], group[0]
		for _, ip := range group {
			if ip < low {
				low = ip
			}
			if ip > high {
				high = ip
			}
		}
		if v := 32 - bits.Len32(low^high); v < upper {
			upper = v
		}
	}
	// lower keeps every rail distinguishable: adjacent addresses from
	// different rails must differ within the routing prefix.
	type ordered struct {
		ip  uint32
		net netip.Prefix
	}
	var pairs []ordered
	for prefix, group := range rails {
		for _, ip := range group {
			pairs = append(pairs, ordered{ip: ip, net: prefix})
		}
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].ip != pairs[j].ip {
			return pairs[i].ip < pairs[j].ip
		}
		return pairs[i].net.String() < pairs[j].net.String()
	})
	lower := 1
	for i := 0; i+1 < len(pairs); i++ {
		if pairs[i].net != pairs[i+1].net {
			if v := 33 - bits.Len32(pairs[i].ip^pairs[i+1].ip); v > lower {
				lower = v
			}
		}
	}
	if lower > upper {
		return "incompatible", nil
	}
	result := preferred
	if upper < result {
		result = upper
	}
	if lower > result {
		result = lower
	}
	return strconv.Itoa(result), nil
}

// splitOutputLines splits command output into lines the way the original implementation's
// command substitution sees it: a trailing newline does not add an empty
// final line.
func splitOutputLines(output string) []string {
	return strings.Split(strings.TrimSuffix(output, "\n"), "\n")
}

// awkFourthColumn mirrors `awk '{print $4}'` joined and stripped of trailing
// newlines by command substitution: every line contributes its fourth
// field, and only trailing empty fields disappear. Interior empty lines
// therefore still break a multi-line result, exactly as in the original implementation.
func awkFourthColumn(output string) string {
	parts := make([]string, 0, len(output)/16+1)
	for _, line := range splitOutputLines(output) {
		fields := strings.Fields(line)
		if len(fields) >= 4 {
			parts = append(parts, fields[3])
		} else {
			parts = append(parts, "")
		}
	}
	return strings.TrimRight(strings.Join(parts, "\n"), "\n")
}

// RankCIDRs mirrors nccl_rank_cidrs: from the RoCE interface inventory (the
// "==>" rows that are up) and each interface's address output it builds the
// rank's space-separated CIDR row. No interface, an invalid name, or a
// malformed address is an error rather than a partial row.
//
// Args: in carries the ibdev2netdev output and the per-interface
// `ip -o -4 addr show` output.
//
// Returns: the CIDRs joined by single spaces, or an error.
func RankCIDRs(in RankCIDRInput) (string, error) {
	var ifaces []string
	for _, line := range splitOutputLines(in.IBDev2Netdev) {
		fields := strings.Fields(line)
		if len(fields) >= 6 && fields[3] == "==>" && fields[5] == "(Up)" {
			ifaces = append(ifaces, fields[4])
		}
	}
	if len(ifaces) == 0 {
		return "", fmt.Errorf("nccl: route: no up RoCE interfaces reported")
	}
	cidrs := make([]string, 0, len(ifaces))
	for _, iface := range ifaces {
		if !ifacePattern.MatchString(iface) {
			return "", fmt.Errorf("nccl: route: invalid RoCE interface name %q", iface)
		}
		output, ok := in.AddrOutputs[iface]
		if !ok {
			return "", fmt.Errorf("nccl: route: missing address output for interface %q", iface)
		}
		cidr := awkFourthColumn(output)
		if !cidrPattern.MatchString(cidr) {
			return "", fmt.Errorf("nccl: route: invalid IPv4 address for interface %q", iface)
		}
		cidrs = append(cidrs, cidr)
	}
	return strings.Join(cidrs, " "), nil
}

// RoutePrefix mirrors nccl_route_prefix: a switched fabric never routes
// ("off"), a stored state value wins on a management fabric, and only an
// empty value falls through to the live inventory.
//
// Args: in carries the fabric kind and the stored/live prefix inputs.
//
// Returns: the effective prefix string, or an error when a management
// fabric has no stored prefix and live probing produced nothing.
func RoutePrefix(in RouteEnvInput) (string, error) {
	if !in.ManagementFabric {
		return "off", nil
	}
	if in.StoredPrefix != "" {
		return in.StoredPrefix, nil
	}
	if !in.LiveOK {
		return "", fmt.Errorf("nccl: route: management fabric without stored prefix requires live lookup")
	}
	return in.LivePrefix, nil
}

// RouteAssignments mirrors nccl_route_assignments: "" and "off" yield no
// variables, a valid prefix yields the four subnet-aware routing variables
// in original implementation order, and anything else is rejected because no single prefix
// separates the rails.
//
// Args: prefix is the effective routing prefix.
//
// Returns: the assignments, or an error naming the rejected prefix.
func RouteAssignments(prefix string) ([]EnvAssignment, error) {
	switch prefix {
	case "", "off":
		return nil, nil
	}
	if !routingPrefixPattern.MatchString(prefix) {
		return nil, fmt.Errorf("nccl: route: No single NCCL IPv4 prefix distinguishes all registered RoCE rails (%s)", prefix)
	}
	return []EnvAssignment{
		{Name: "NCCL_IB_SUBNET_AWARE_ROUTING", Value: "1"},
		{Name: "NCCL_IB_SUBNET_PREFIX_LEN", Value: prefix},
		{Name: "NCCL_IB_ADDR_FAMILY", Value: "AF_INET"},
		{Name: "NCCL_NET_PLUGIN", Value: "none"},
	}, nil
}

// RouteEnv mirrors nccl_route_env: it resolves the effective prefix and
// emits the corresponding assignments as data, leaving process-environment
// mutation to the caller. The switched-fabric case simply yields no
// assignments.
//
// Args: in carries the fabric kind and the stored/live prefix inputs.
//
// Returns: the assignments (nil when the fabric needs no routing), or an
// error from prefix resolution or assignment validation.
func RouteEnv(in RouteEnvInput) ([]EnvAssignment, error) {
	prefix, err := RoutePrefix(in)
	if err != nil {
		return nil, err
	}
	return RouteAssignments(prefix)
}
