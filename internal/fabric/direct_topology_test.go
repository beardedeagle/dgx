package fabric

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestDirectTopologyFromMeshLinks(t *testing.T) {
	const stamp = "2026-12-06T12:00:00Z"
	for _, tc := range []struct {
		name, hosts string
		edges       []string
		class       string
		order       []string
	}{
		{"ring with parallel rails", "ABDC", []string{"AB", "AB", "BD", "DC", "CA"}, "cycle", []string{"A", "B", "D", "C"}},
		{"ring with diagonal", "ABDC", []string{"AB", "BD", "DC", "CA", "AD"}, "cycle", []string{"A", "B", "D", "C"}},
		{"chain", "ABC", []string{"AB", "BC"}, "other", nil},
		{"two cycles with a bridge", "ABCDEF", []string{"AB", "BC", "CA", "CD", "DE", "EF", "FD"}, "other", nil},
		{"triangle", "ABC", []string{"AB", "BC", "CA"}, "complete", nil},
		{"pair", "AB", []string{"AB"}, "complete", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var roster []RosterEntry
			for i := range tc.hosts {
				roster = append(roster, RosterEntry{Name: tc.hosts[i : i+1], Node: i + 1})
			}
			rows := make(map[string][]string)
			for i, edge := range tc.edges {
				a, b := edge[:1], edge[1:]
				rows[a] = append(rows[a], fmt.Sprintf("rail%d\t10.99.0.1/30\t%s\t10.99.0.2\t02:00:00:00:00:%02x", i, b, 2*i+2))
				rows[b] = append(rows[b], fmt.Sprintf("rail%d\t10.99.0.2/30\t%s\t10.99.0.1\t02:00:00:00:00:%02x", i, a, 2*i+1))
			}
			paths := make(map[string]string)
			for host, rails := range rows {
				paths[host] = strings.Join(rails, "\n")
			}
			value, err := EncodeDirectTopology(stamp, roster, paths)
			if err != nil {
				t.Fatal(err)
			}
			topology, ok := ParseDirectTopology(value, stamp, roster)
			if !ok {
				t.Fatalf("could not read encoded topology: %s", value)
			}
			if rail := topology.Rails["A"][0]; rail != (DirectRail{"rail0", "B", "02:00:00:00:00:02"}) {
				t.Fatalf("first rail = %+v", rail)
			}
			if class, order := topology.Classify("A"); class != tc.class || !slices.Equal(order, tc.order) {
				t.Fatalf("got %s %v, want %s %v", class, order, tc.class, tc.order)
			}
			if _, ok := ParseDirectTopology(value, "2026-12-06T12:01:00Z", roster); ok {
				t.Fatal("accepted stale topology after pairing stamp changed")
			}
			if _, ok := ParseDirectTopology(strings.Replace(value, `"peer":"B"`, `"peer":"missing"`, 1), stamp, roster); ok {
				t.Fatal("accepted a rail to a node outside the roster")
			}
		})
	}
}
