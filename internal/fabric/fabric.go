// Package fabric implements the pure, locally testable parts of the DGX
// Spark pairing fabric model: roster validation, hosts-block construction,
// fabric detection and peer extraction. Every function here is a pure
// function of its arguments (no filesystem, no hardware, no network) so it
// can be tested exactly as the original implementation computes it.
//
// The orchestration that drives these (detect_ifaces, peer_connect, mesh and
// TCP/IP probing, root-owned /etc/hosts publication) stays in the command
// layer and is still to come.
package fabric

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// RosterEntry is one "name=node" pair.
type RosterEntry struct {
	Name string
	Node int
}

// entryPattern is the original implementation's name pattern rule (validate_roster).
var entryNamePattern = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9.-]*$`)

// nodePattern is the original implementation's node pattern rule (validate_roster).
var nodePattern = regexp.MustCompile(`^[1-9][0-9]*$`)

// ParseRoster validates a roster string ("name=N ...") exactly as the original implementation
// does: every entry must contain '=', the name must match
// ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ with length <= 253, the node must be a decimal
// integer in 1..245, names must be case-insensitively unique and node
// indices must be unique.
//
// Args: roster is the raw roster string.
//
// Returns: the parsed entries, or an error naming the first offending entry.
func ParseRoster(roster string) ([]RosterEntry, error) {
	var entries []RosterEntry
	names := map[string]bool{}
	nodes := map[int]bool{}
	for _, entry := range strings.Fields(roster) {
		namePart, nodePart, found := strings.Cut(entry, "=")
		if !found {
			return nil, fmt.Errorf("fabric: roster entry %q is missing '='", entry)
		}
		namePart = strings.TrimSpace(namePart)
		nodePart = strings.TrimSpace(nodePart)
		if !entryNamePattern.MatchString(namePart) || len(namePart) > 253 {
			return nil, fmt.Errorf("fabric: roster name %q is invalid", namePart)
		}
		if !nodePattern.MatchString(nodePart) {
			return nil, fmt.Errorf("fabric: roster node %q is invalid (want 1..245)", nodePart)
		}
		node, _ := strconv.Atoi(nodePart)
		if node < 1 || node > 245 {
			return nil, fmt.Errorf("fabric: roster node %q is invalid (want 1..245)", nodePart)
		}
		if names[strings.ToLower(namePart)] {
			return nil, fmt.Errorf("fabric: duplicate roster name %q", namePart)
		}
		if nodes[node] {
			return nil, fmt.Errorf("fabric: duplicate roster node index %d", node)
		}
		names[strings.ToLower(namePart)] = true
		nodes[node] = true
		entries = append(entries, RosterEntry{Name: namePart, Node: node})
	}
	return entries, nil
}

// BuildHostsBlock generates the hosts block for a roster, exactly like the
// original implementation's build_hosts_block: for each entry, emits
// "<base>.<100+i>.<9+node> <name>-cx<i>" for i in 0..ifaces-1, wrapped in the
// managed markers.
//
// Args: base is the first two subnet octets (e.g. "192.168"); ifaces is the
// number of QSFP interfaces; roster is the raw roster string.
//
// Returns: the block text for /etc/hosts (ends with a newline after the end
// marker), or an error if the roster does not validate.
func BuildHostsBlock(base string, ifaces int, roster string) (string, error) {
	entries, err := ParseRoster(roster)
	if err != nil {
		return "", err
	}
	if ifaces < 0 {
		return "", fmt.Errorf("fabric: ifaces must not be negative")
	}
	var b strings.Builder
	b.WriteString("# spark-pair-begin\n")
	for _, entry := range entries {
		for i := 0; i < ifaces; i++ {
			fmt.Fprintf(&b, "%s.%d.%d %s-cx%d\n", base, 100+i, 9+entry.Node, entry.Name, i)
		}
	}
	b.WriteString("# spark-pair-end\n")
	return b.String(), nil
}

// ReplaceHostsBlock replaces the managed block in existing with newBlock,
// preserving everything outside the markers. This mirrors install_hosts_block's
// sed semantics (delete existing block, ensure the file ends with a newline,
// append the new block) as a pure function.
//
// Args: existing is the current /etc/hosts content; newBlock is the block
// produced by BuildHostsBlock.
//
// Returns: the new file content.
func ReplaceHostsBlock(existing, newBlock string) string {
	// Strip the managed block (lines between the markers inclusive).
	lines := strings.Split(existing, "\n")
	var kept []string
	inBlock := false
	for _, line := range lines {
		switch line {
		case "# spark-pair-begin":
			inBlock = true
		case "# spark-pair-end":
			// Sed's '/begin/,/end/d' only deletes from a begin line, so an
			// end marker outside any block is preserved, not dropped.
			if inBlock {
				inBlock = false
			} else {
				kept = append(kept, line)
			}
		default:
			if !inBlock {
				kept = append(kept, line)
			}
		}
	}
	// Drop trailing empty lines, keep non-empty content, ensure a newline.
	for len(kept) > 0 && kept[len(kept)-1] == "" {
		kept = kept[:len(kept)-1]
	}
	var b strings.Builder
	for _, line := range kept {
		b.WriteString(line)
		b.WriteByte('\n')
	}
	b.WriteString(newBlock)
	return b.String()
}

// ManagedHostsRegion returns the managed block within hosts content, or nil
// when no managed block is present.
func ManagedHostsRegion(hosts string) []string {
	lines := strings.Split(hosts, "\n")
	var inBlock bool
	var block []string
	for _, line := range lines {
		switch line {
		case "# spark-pair-begin":
			inBlock = true
			continue
		case "# spark-pair-end":
			return block
		}
		if inBlock && strings.TrimSpace(line) != "" {
			block = append(block, line)
		}
	}
	return nil
}

// peerNamesFromHosts returns the peer names recorded in a hosts block,
// mirroring peer_names: exclude the local host and take the part before the
// suffix ("-cx0" for switched, "-mgmt" for direct).
//
// Duplicate names from a corrupt block (two identical suffix lines) are
// collapsed here; on a well-formed block the output matches the original implementation.
//
// Args: hosts is the hosts file content; selfName is this box's hostname;
// direct is true when the fabric is a direct (per-link) mesh.
//
// Returns: the peer name list (as printed by the original implementation: one per line).
func peerNamesFromHosts(hosts, selfName string, direct bool) []string {
	suffix := "-cx0"
	if direct {
		suffix = "-mgmt"
	}
	var peers []string
	for _, line := range ManagedHostsRegion(hosts) {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		name := fields[1]
		if !strings.HasSuffix(name, suffix) {
			continue
		}
		peer := strings.TrimSuffix(name, suffix)
		if peer == selfName {
			continue
		}
		if !containsPeer(peers, peer) {
			peers = append(peers, peer)
		}
	}
	return peers
}

func containsPeer(peers []string, p string) bool {
	for _, q := range peers {
		if q == p {
			return true
		}
	}
	return false
}

// fabricPeerIndices extracts the cx$index interfaces of one peer from a hosts
// block (management layout), mirroring fabric_peer_indices.
//
// Args: hosts is hosts file content; peerName is the peer's name (e.g.
// "spark-2").
//
// Returns: the interfaces' index list (e.g. [0 1]).
func fabricPeerIndices(hosts, peerName string) []int {
	prefix := peerName + "-cx"
	var indices []int
	for _, line := range ManagedHostsRegion(hosts) {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		name := fields[1]
		if !strings.HasPrefix(name, prefix) {
			continue
		}
		rest := strings.TrimPrefix(name, prefix)
		if _, err := strconv.Atoi(rest); err == nil {
			idx, _ := strconv.Atoi(rest)
			indices = append(indices, idx)
		}
	}
	return indices
}

// ExistingFabric reports whether the fabric layout is an existing fabrication.
func ExistingFabric(fabricLayout string) bool { return fabricLayout == "existing" }

// DirectFabric reports whether the fabric layout is a direct mesh.
func DirectFabric(fabricLayout string) bool { return fabricLayout == "direct" }

// ManagementFabric reports whether the layout is an existing or direct
// fabric (the original implementation's management_fabric).
func ManagementFabric(fabricLayout string) bool {
	return ExistingFabric(fabricLayout) || DirectFabric(fabricLayout)
}
