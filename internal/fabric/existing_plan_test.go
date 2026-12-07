package fabric

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestPlanExistingSparseCycle(t *testing.T) {
	for _, tc := range []struct {
		name string
		size int
		bad  string
	}{
		{"four nodes", 4, ""},
		{"five nodes", 5, ""},
		{"orphan subnet", 4, "orphan"},
		{"missing MAC", 4, "mac"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			var roster []string
			for i := range tc.size {
				roster = append(roster, fmt.Sprintf("spark-%d=%d", i+1, i+1))
				mgmt := fmt.Sprintf("192.0.2.%d", i+1)
				connection := "192.0.2.1"
				if i != 0 {
					connection += " 40001 " + mgmt + " 22"
				}
				linkToPrev := (i+tc.size-1)%tc.size + 1
				if i == 0 && tc.bad == "orphan" {
					linkToPrev = 20
				}
				prev := fmt.Sprintf("10.99.%d.2", linkToPrev)
				next := fmt.Sprintf("10.99.%d.1", i+1)
				mac := fmt.Sprintf("02:00:00:00:%02x:01", i+1)
				if i == 0 && tc.bad == "mac" {
					mac = ""
				}
				raw := fmt.Sprintf(`[
{"ifname":"enP7s7","addr_info":[{"local":%q,"prefixlen":24,"scope":"global"}]},
{"ifname":"rail0","address":%q,"addr_info":[{"local":%q,"prefixlen":30,"scope":"global"}]},
{"ifname":"rail1","address":"02:00:00:00:%02x:02","addr_info":[{"local":%q,"prefixlen":30,"scope":"global"}]}
]`, mgmt, mac, next, i+1, prev)
				path := filepath.Join(dir, fmt.Sprintf("inventory-%d", i+1))
				if err := os.WriteFile(path, []byte(connection+"\nmlx5_0=rail0 mlx5_1=rail1\n"+raw), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			rosterText := strings.Join(roster, " ")
			if control, err := PlanExistingFabric(dir, rosterText); tc.bad != "" {
				if err == nil {
					t.Fatal("accepted incomplete rail inventory")
				}
				if _, err := os.Stat(filepath.Join(dir, "existing-hosts-1")); !os.IsNotExist(err) {
					t.Fatalf("invalid plan generated a registration: %v", err)
				}
				return
			} else if err != nil || control != "enP7s7" {
				t.Fatalf("control interface %q: %v", control, err)
			}
			entries, err := ParseRoster(rosterText)
			if err != nil {
				t.Fatal(err)
			}
			rows := make(map[string]string)
			for _, entry := range entries {
				raw, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("mesh-links-%d", entry.Node)))
				if err != nil {
					t.Fatal(err)
				}
				rows[entry.Name] = string(raw)
			}
			record, err := EncodeDirectTopology("fixture", entries, rows)
			if err != nil {
				t.Fatal(err)
			}
			var topology DirectTopology
			if err := json.Unmarshal([]byte(record), &topology); err != nil {
				t.Fatal(err)
			}
			class, order := topology.Classify("spark-1")
			var expected []string
			for _, entry := range entries {
				expected = append(expected, entry.Name)
			}
			if class != "cycle" || !slices.Equal(order, expected) {
				t.Fatalf("topology %s %v, want cycle %v", class, order, expected)
			}
			raw, err := os.ReadFile(filepath.Join(dir, "existing-hosts-1"))
			if err != nil {
				t.Fatal(err)
			}
			hosts := string(raw)
			if !strings.Contains(hosts, "192.0.2.3 spark-3-mgmt") || strings.Contains(hosts, "spark-3-cx") ||
				!strings.Contains(rows["spark-1"], "rail0\t10.99.1.1/30\tspark-2\t10.99.1.2\t02:00:00:00:02:02") {
				t.Fatalf("incorrect sparse aliases or rail evidence: %s\n%s", hosts, rows["spark-1"])
			}
		})
	}
}
