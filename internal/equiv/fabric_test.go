package equiv

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
)

func TestOracleDirectPlannerDiff(t *testing.T) {
	oracle := oraclePlanner(t, "mesh_plan")
	for _, test := range []struct {
		name    string
		edges   [][2]int
		shared  bool
		missing bool
	}{
		{name: "sparse mesh around a blocking route", edges: [][2]int{{1, 2}, {2, 3}, {3, 4}, {4, 1}}},
		{name: "shared segment with swapped existing lanes", edges: [][2]int{{1, 2}, {1, 2}}, shared: true},
		{name: "unobserved lane", edges: [][2]int{{1, 2}, {2, 3}}, missing: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			bashDir, goDir := t.TempDir(), t.TempDir()
			nodes, observations := directInventories(test.edges)
			var roster []string
			var artifacts []string
			for i, node := range nodes {
				rank := i + 1
				roster = append(roster, fmt.Sprintf("%s=%d", node.Name, rank))
				for _, prefix := range []string{"mesh-hosts", "mesh-config", "mesh-links", "mesh-control", "mesh-hcas", "existing-aliases"} {
					artifacts = append(artifacts, fmt.Sprintf("%s-%d", prefix, rank))
				}
			}
			base, mtu := "10.200", ""
			if test.shared {
				base, mtu = "", "9000"
				for i := range nodes {
					for slot := range 2 {
						iface := fmt.Sprintf("p%d", slot)
						subnet := (slot + i) % 2
						port := nodes[i].Ports[iface]
						port.Addresses = []string{fmt.Sprintf("10.20.%d.%d/24", subnet, i+1)}
						nodes[i].Ports[iface] = port
						nodes[i].Routes = append(nodes[i].Routes, map[string]any{
							"dst": fmt.Sprintf("10.20.%d.0/24", subnet), "dev": iface, "protocol": "kernel",
						})
						peer := nodes[1-i]
						observations[i][iface] = []string{peer.Ports["p0"].Mac, peer.Ports["p1"].Mac}
					}
				}
			} else {
				last := &nodes[len(nodes)-1]
				last.Routes = append(last.Routes, map[string]any{"dst": "10.200.0.0/17", "type": "blackhole"})
			}
			if test.missing {
				observations[0]["p0"] = []string{}
			}
			for i, node := range nodes {
				writePlannerJSON(t, []string{bashDir, goDir}, fmt.Sprintf("mesh-inventory-%d", i+1), node)
				writePlannerJSON(t, []string{bashDir, goDir}, fmt.Sprintf("mesh-probe-%d", i+1), observations[i])
			}
			rosterArg := strings.Join(roster, " ")
			out, bashErr := runOraclePlanner(t, oracle, bashDir, rosterArg, bashDir, base, mtu)
			goErr := fabric.PlanDirectFabric(rosterArg, goDir, base, mtu, fabric.DirectPrior{}, false)
			if (bashErr != nil) != test.missing || (goErr != nil) != test.missing {
				t.Fatalf("rejected = %t; Bash: %v (%s); Go: %v", test.missing, bashErr, out, goErr)
			}
			artifacts = append(artifacts, "mesh-management-subnet", "nccl-cidrs")
			comparePlannerArtifacts(t, bashDir, goDir, artifacts, test.missing)
		})
	}
}

func TestOracleExistingPlannerDiff(t *testing.T) {
	oracle := oraclePlanner(t, "plan_existing_fabric")
	const roster = "spark-1=1 spark-2=2 spark-3=3"
	for _, test := range []struct {
		name   string
		orphan bool
	}{
		{name: "three adopted subnet views"},
		{name: "orphan RoCE subnet", orphan: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			bashDir, goDir := t.TempDir(), t.TempDir()
			lanes := [][4]string{
				{"224.1", "225.1", "226.1", "227.1"},
				{"228.2", "229.2", "226.2", "227.2"},
				{"224.2", "225.2", "228.1", "229.1"},
			}
			if test.orphan {
				lanes[0][0] = "230.1"
				lanes[2][0] = "231.2"
			}
			var artifacts []string
			for i, lane := range lanes {
				rank := i + 1
				address := fmt.Sprintf("192.0.2.%d", rank+10)
				connection := "192.0.2.11"
				if rank != 1 {
					connection += " 50001 " + address + " 22"
				}
				addresses := []map[string]any{inventoryAddress("management", address)}
				for j, suffix := range lane {
					addresses = append(addresses, inventoryAddress(fmt.Sprintf("fabric%d", j), "10.100."+suffix))
				}
				inventory, err := json.Marshal(addresses)
				if err != nil {
					t.Fatal(err)
				}
				content := fmt.Sprintf("%s\nroce0=fabric0 roce1=fabric1 roce2=fabric2 roce3=fabric3\n%s\n", connection, inventory)
				writePlannerFile(t, []string{bashDir, goDir}, fmt.Sprintf("inventory-%d", rank), []byte(content))
				artifacts = append(artifacts, fmt.Sprintf("existing-hosts-%d", rank), fmt.Sprintf("existing-aliases-%d", rank))
			}
			out, bashErr := runOraclePlanner(t, oracle, bashDir, roster)
			control, goErr := fabric.PlanExistingFabric(goDir, roster)
			if (bashErr != nil) != test.orphan || (goErr != nil) != test.orphan {
				t.Fatalf("rejected = %t; Bash: %v (%s); Go: %v", test.orphan, bashErr, out, goErr)
			}
			if !test.orphan && (control != "management" || out != control+"\n") {
				t.Errorf("Bash control = %q; Go control = %q", out, control)
			}
			comparePlannerArtifacts(t, bashDir, goDir, append(artifacts, "nccl-cidrs"), test.orphan)
		})
	}
}

func oraclePlanner(t *testing.T, function string) string {
	t.Helper()
	requireLinux(t)
	path := os.Getenv("DGX_ORACLE")
	if path == "" {
		t.Skip("DGX_ORACLE unset")
	}
	source, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	_, body, found := strings.Cut(string(source), "\n"+function+"() {\n")
	body, _, closed := strings.Cut(body, "\n}\n")
	if !found || !closed {
		t.Fatalf("oracle function %s missing", function)
	}
	return function + "() {\n" + body + "\n}\n" + function + ` "$@"`
}

func runOraclePlanner(t *testing.T, script, dir string, args ...string) (string, error) {
	t.Helper()
	cmd := exec.CommandContext(t.Context(), "bash", append([]string{"-c", script, "planner"}, args...)...)
	cmd.Env = []string{"PATH=" + os.Getenv("PATH"), "RUN_DIR=" + dir}
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func directInventories(edges [][2]int) ([]fabric.DirectMeshInventory, []map[string][]string) {
	var count int
	for _, edge := range edges {
		count = max(count, edge[0], edge[1])
	}
	nodes := make([]fabric.DirectMeshInventory, count)
	observations := make([]map[string][]string, count)
	for i := range nodes {
		nodes[i] = fabric.DirectMeshInventory{
			Name:       fmt.Sprintf("spark-%d", i+1),
			Control:    "mgmt",
			Management: fmt.Sprintf("192.0.2.%d/24", i+1),
			Ports:      make(map[string]fabric.DirectMeshPort),
			Routes:     []map[string]any{{"dst": "default", "dev": "mgmt"}},
		}
		observations[i] = make(map[string][]string)
	}
	for _, edge := range edges {
		var names, macs [2]string
		for side, rank := range edge {
			node := &nodes[rank-1]
			slot := len(node.Ports)
			names[side] = fmt.Sprintf("p%d", slot)
			macs[side] = fmt.Sprintf("02:00:00:00:%02x:%02x", rank, slot)
			node.Ports[names[side]] = fabric.DirectMeshPort{Mac: macs[side], HCA: fmt.Sprintf("mlx%d", slot), Addresses: []string{}, MTU: 1500, MinMTU: 68, MaxMTU: 9000}
		}
		for side, rank := range edge {
			observations[rank-1][names[side]] = []string{macs[1-side]}
		}
	}
	return nodes, observations
}

func inventoryAddress(iface, address string) map[string]any {
	return map[string]any{
		"ifname": iface,
		"addr_info": []map[string]any{
			{"local": address, "prefixlen": 24, "scope": "global"},
		},
	}
}

func writePlannerJSON(t *testing.T, dirs []string, file string, value any) {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	writePlannerFile(t, dirs, file, data)
}

func writePlannerFile(t *testing.T, dirs []string, file string, data []byte) {
	t.Helper()
	for _, dir := range dirs {
		if err := os.WriteFile(filepath.Join(dir, file), data, 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

func comparePlannerArtifacts(t *testing.T, bashDir, goDir string, files []string, absent bool) {
	t.Helper()
	for _, file := range files {
		oraclePath := filepath.Join(bashDir, file)
		goPath := filepath.Join(goDir, file)
		if absent {
			for _, path := range []string{oraclePath, goPath} {
				if _, err := os.Lstat(path); !os.IsNotExist(err) {
					t.Errorf("rejected plan left %s: %v", path, err)
				}
			}
			continue
		}
		want, err := os.ReadFile(oraclePath)
		if err != nil {
			t.Fatal(err)
		}
		assertFileContents(t, goPath, string(want))
	}
}
