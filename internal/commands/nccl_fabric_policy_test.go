package commands

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/tx"
)

func TestCycleNCCLPolicyWritesFabricAndRankEnvironment(t *testing.T) {
	head, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	order := []string{head, "spark-b", "spark-c", "spark-d"}
	topology, outputs := ringRailFixtures(t, order)
	topology.PairedAt = "2026-12-07T00:00:00Z"
	raw, err := json.Marshal(topology)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("NCCL_ALGO", "")
	t.Setenv("NCCL_RUNTIME_CONNECT", "")
	t.Setenv("NCCL_CUMEM_ENABLE", "")
	required := []string{"NCCL_ALGO=Ring", "NCCL_RUNTIME_CONNECT=1", "NCCL_CUMEM_ENABLE=1"}
	for _, layout := range []string{"direct", "existing", "switched"} {
		t.Run(layout, func(t *testing.T) {
			releaseHeld(t)
			home, err := filepath.EvalSymlinks(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			t.Setenv("HOME", home)
			payload := fmt.Sprintf("fabric_layout=%s\nroster=%s=1 spark-b=2 spark-c=3 spark-d=4\n"+
				"paired_at=%s\nmanagement_iface=enP7s7\nmanagement_iface_%s=enP7s7\nfabric_hcas_%s=mlx5_0\n"+
				"nccl_algo=default\nnccl_route_prefix=30\n%s=%s\n", layout, head, topology.PairedAt, head, head, directTopologyKey, raw)
			if err := os.WriteFile(statePath(), []byte(payload), 0o600); err != nil {
				t.Fatal(err)
			}
			f := &fakeRunner{
				linksFound: []netlink.Link{{Index: 1, Name: "rail0"}},
				addresses:  []netlink.Addr{{Index: 1, IPv4: "198.18.1.1", PrefixLen: 30}},
			}
			hosts := outputs[head]["cat /etc/hosts"]
			tr, err := tx.Arm(tx.LogDirFor(home), "")
			if err != nil {
				t.Fatal(err)
			}
			var stdout bytes.Buffer
			if err := writeFabricEnv(f, tr, fabric.ParsedIfaces{Ifaces: []string{"rail0"}, Devs: []string{"mlx5_0"}}, "1", hosts, &stdout); err != nil {
				t.Fatal(err)
			}
			for _, name := range []string{".spark-fabric.env", ".spark-fabric.systemd.env"} {
				index := slices.IndexFunc(f.writes, func(write writeRecord) bool { return write.Path == filepath.Join(home, name) })
				if index < 0 {
					t.Fatalf("missing %s", name)
				}
				got := string(f.writes[index].Content)
				for _, assignment := range required {
					if strings.Contains(got, assignment) != (layout != "switched") {
						t.Errorf("%s: unexpected presence of %s in %q", name, assignment, got)
					}
				}
				if layout != "switched" && strings.Contains(got, "unset NCCL_ALGO") {
					t.Errorf("%s clears the required algorithm", name)
				}
			}
			if layout == "switched" {
				return
			}
			if !strings.Contains(stdout.String(), "ignoring the saved NCCL algorithm") {
				t.Errorf("missing saved verdict diagnostic: %s", &stdout)
			}
			h := serveHost{home: home, hostname: head, hosts: hosts, layout: layout, direct: layout == "direct", management: true}
			if err := requireServingTopology(&h); err != nil {
				t.Fatal(err)
			}
			env := serveEnv{ncclAlgo: "Tree", ncclSocket: "enP7s7", ncclHCA: "=mlx5_0"}
			opts, err := servingRankEnv(h, env, head, []string{"-e", "NCCL_CUMEM_ENABLE=1"}, nil)
			if err != nil {
				t.Fatal(err)
			}
			for _, assignment := range required {
				if !slices.Contains(opts, assignment) {
					t.Errorf("rank options lack %s: %v", assignment, opts)
				}
			}
			if slices.Contains(opts, "NCCL_ALGO=Tree") {
				t.Error("rank options kept the previous algorithm")
			}
		})
	}
}

func TestCycleNCCLPolicyRejectsOpaqueDockerEnvironment(t *testing.T) {
	h := serveHost{cycle: &directCycle{policy: ncclPolicyForClass("cycle")}}
	if err := validateRingServingEnvironment(h, "--env-file settings.env", io.Discard); err == nil ||
		!strings.Contains(err.Error(), "explicit Docker environment") {
		t.Fatalf("opaque serving override: %v", err)
	}
}
