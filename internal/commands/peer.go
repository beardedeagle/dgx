package commands

import (
	"strconv"
	"strings"
)

// Hosts-derived peer queries. Each mirrors an original implementation awk pipeline over
// /etc/hosts exactly (line scopes, duplicate handling, ordering), taking the
// file content and this box's name as explicit params so they stay pure.

// peerNames mirrors peer_names: managed-block names carrying the layout
// suffix (-cx0 switched, -mgmt direct), minus the local host, in file
// order with duplicates preserved (the original implementation does not dedupe).
func peerNames(hosts, self string, direct bool) []string {
	suffix := "-cx0"
	if direct {
		suffix = "-mgmt"
	}
	var peers []string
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
			if len(fields) < 2 || !strings.HasSuffix(fields[1], suffix) {
				continue
			}
			name := fields[1][:len(fields[1])-len(suffix)]
			if name != self {
				peers = append(peers, name)
			}
		}
	}
	return peers
}

// clusterTransferHost mirrors cluster_transfer_host: on a direct fabric the
// mgmt address wins unless a per-link -cx0 entry genuinely exists in the
// managed block; otherwise (and on switched fabrics) the -cx0 name wins.
func clusterTransferHost(peer, hosts string, direct bool) string {
	if direct {
		want := peer + "-cx0"
		managed := false
		for _, line := range strings.Split(hosts, "\n") {
			switch line {
			case "# spark-pair-begin":
				managed = true
			case "# spark-pair-end":
				managed = false
			default:
				if managed {
					fields := strings.Fields(line)
					if len(fields) >= 2 && fields[1] == want {
						return peer + "-cx0"
					}
				}
			}
		}
		return peer + "-mgmt"
	}
	return peer + "-cx0"
}

// peerFabricIndices mirrors fabric_peer_indices: management fabrics read the
// -cxN indices from the managed hosts block (duplicates preserved); any
// other layout yields the local interface indices (the non-management arm
// of the original implementation, kept for contract completeness).
func peerFabricIndices(hosts, peer string, ifaces []string, management bool) []string {
	if !management {
		indices := make([]string, len(ifaces))
		for i := range ifaces {
			indices[i] = strconv.Itoa(i)
		}
		return indices
	}
	prefix := peer + "-cx"
	var indices []string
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
			rest := fields[1][len(prefix):]
			if rest != "" && isAllDigits(rest) {
				indices = append(indices, rest)
			}
		}
	}
	return indices
}

// hostsIP returns the first IPv4 found for a hostname in the whole hosts
// file (doctor's per-peer ping lookup scans every line, not just managed
// ones), or "" when absent.
func hostsIP(hosts, name string) string {
	for _, line := range strings.Split(hosts, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[1] == name {
			return fields[0]
		}
	}
	return ""
}

func isAllDigits(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return len(s) > 0
}
