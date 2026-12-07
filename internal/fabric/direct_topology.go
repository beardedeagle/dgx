package fabric

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// DirectRail records the peer observed on a local direct interface.
type DirectRail struct {
	Interface string `json:"interface"`
	Peer      string `json:"peer"`
	PeerMAC   string `json:"peer_mac"`
}

// DirectTopology is the set of rails recorded for one direct pairing.
type DirectTopology struct {
	PairedAt string                  `json:"paired_at"`
	Rails    map[string][]DirectRail `json:"rails"`
}

// EncodeDirectTopology records the neighbor identities from the planner's mesh-links rows.
func EncodeDirectTopology(pairedAt string, roster []RosterEntry, paths map[string]string) (string, error) {
	topology := DirectTopology{PairedAt: pairedAt, Rails: make(map[string][]DirectRail, len(roster))}
	for _, entry := range roster {
		for _, line := range strings.Split(paths[entry.Name], "\n") {
			row := strings.Split(line, "\t")
			if len(row) != 5 {
				return "", fmt.Errorf("invalid direct planner link row on %s", entry.Name)
			}
			topology.Rails[entry.Name] = append(topology.Rails[entry.Name], DirectRail{row[0], row[2], row[4]})
		}
	}
	if err := topology.validate(roster); err != nil {
		return "", err
	}
	data, err := json.Marshal(topology)
	return string(data), err
}

// ParseDirectTopology returns a topology only if it belongs to the current pairing and roster.
func ParseDirectTopology(value, pairedAt string, roster []RosterEntry) (DirectTopology, bool) {
	var topology DirectTopology
	if pairedAt == "" || json.Unmarshal([]byte(value), &topology) != nil || topology.PairedAt != pairedAt || topology.validate(roster) != nil {
		return DirectTopology{}, false
	}
	return topology, true
}

func (t DirectTopology) validate(roster []RosterEntry) error {
	if len(roster) < 2 || len(t.Rails) != len(roster) {
		return fmt.Errorf("direct topology does not match the pairing roster")
	}
	neighbors := t.neighborCounts()
	macs := make(map[string]bool)
	var edges []meshEdge
	for _, entry := range roster {
		name := entry.Name
		if len(t.Rails[name]) == 0 {
			return fmt.Errorf("direct topology has no rails on %s", name)
		}
		ports := make(map[string]bool)
		for _, rail := range t.Rails[name] {
			if !reMeshPort.MatchString(rail.Interface) || ports[rail.Interface] || !validDirectMAC(rail.PeerMAC) || macs[rail.PeerMAC] {
				return fmt.Errorf("invalid or duplicate direct rail identity on %s/%s", name, rail.Interface)
			}
			ports[rail.Interface], macs[rail.PeerMAC] = true, true
		}
		for peer, count := range neighbors[name] {
			if name == peer || neighbors[peer][name] != count {
				return fmt.Errorf("direct topology has non-reciprocal rails between %s and %s", name, peer)
			}
			edges = append(edges, meshEdge{left: meshEndpoint{host: name}, right: meshEndpoint{host: peer}})
		}
	}
	return checkMeshConnected(roster, edges)
}

func (t DirectTopology) neighborCounts() map[string]map[string]int {
	neighbors := make(map[string]map[string]int, len(t.Rails))
	for host, rails := range t.Rails {
		neighbors[host] = make(map[string]int)
		for _, rail := range rails {
			neighbors[host][rail.Peer]++
		}
	}
	return neighbors
}

// Classify returns complete, cycle or other for a validated topology. A cycle
// visits every host and starts at head, with ties broken by hostname.
func (t DirectTopology) Classify(head string) (string, []string) {
	neighbors := t.neighborCounts()
	complete := true
	for _, peers := range neighbors {
		complete = complete && len(peers) == len(neighbors)-1
	}
	if complete {
		return "complete", nil
	}
	ordered := make(map[string][]string, len(neighbors))
	for host, peers := range neighbors {
		if len(peers) < 2 {
			return "other", nil
		}
		ordered[host] = slices.Sorted(maps.Keys(peers))
	}
	path := []string{head}
	visited := map[string]bool{head: true}
	var search func(string) bool
	search = func(host string) bool {
		if len(path) == len(neighbors) {
			return neighbors[host][head] > 0
		}
		for _, peer := range ordered[host] {
			if visited[peer] {
				continue
			}
			visited[peer] = true
			path = append(path, peer)
			if search(peer) {
				return true
			}
			path = path[:len(path)-1]
			delete(visited, peer)
		}
		return false
	}
	if search(head) {
		return "cycle", path
	}
	return "other", nil
}
