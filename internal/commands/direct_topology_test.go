package commands

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/state"
)

func topologyFixtureHosts(names []string, peers ...string) string {
	var b strings.Builder
	b.WriteString("# spark-pair-begin\n")
	for i, name := range names {
		fmt.Fprintf(&b, "192.0.2.%d %s-mgmt\n", i+1, name)
	}
	for i, name := range peers {
		fmt.Fprintf(&b, "10.99.%d.1 %s-cx0\n", i, name)
	}
	b.WriteString("# spark-pair-end\n")
	return b.String()
}

func topologyFixtureRecord(t *testing.T, stamp string, edges ...[2]string) string {
	t.Helper()
	topology := fabric.DirectTopology{PairedAt: stamp, Rails: make(map[string][]fabric.DirectRail)}
	for i, edge := range edges {
		for j, host := range edge {
			topology.Rails[host] = append(topology.Rails[host], fabric.DirectRail{
				Interface: fmt.Sprintf("rail%d", i), Peer: edge[1-j], PeerMAC: fmt.Sprintf("02:00:00:00:00:%02x", 2*i+j+1),
			})
		}
	}
	data, err := json.Marshal(topology)
	if err != nil {
		t.Fatal(err)
	}
	return directTopologyKey + "=" + string(data) + "\n"
}

func TestDirectWorkloadsWithoutCurrentRecord(t *testing.T) {
	self, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name          string
		ring, stale   bool
		remoteMissing bool
		readFails     bool
		reads         int
	}{
		{name: "Bash triangle", reads: 2},
		{name: "Bash ring", ring: true},
		{name: "stale record and incomplete peer hosts", stale: true, remoteMissing: true, reads: 2},
		{name: "failed peer read", readFails: true, reads: 1},
	} {
		for _, command := range []string{"test-nccl", "vllm-up", "sglang-up"} {
			t.Run(tc.name+"/"+command, func(t *testing.T) {
				releaseHeld(t)
				home, err := filepath.EvalSymlinks(t.TempDir())
				if err != nil {
					t.Fatal(err)
				}
				t.Setenv("HOME", home)
				t.Setenv("DGX_RUN_ID", "")
				names := []string{self, "spark-b", "spark-c"}
				aliases := names[1:]
				if tc.ring {
					names = append(names, "spark-d")
				}
				var roster []string
				for i, name := range names {
					roster = append(roster, fmt.Sprintf("%s=%d", name, i+1))
				}
				payload := fmt.Sprintf("fabric_layout=direct\nroster=%s\npaired_at=2026-12-06T13:00:00Z\nnccl_route_prefix=30\n", strings.Join(roster, " "))
				if tc.stale {
					payload += topologyFixtureRecord(t, "2026-12-06T12:00:00Z", [2]string{self, "spark-b"}, [2]string{self, "spark-c"}, [2]string{"spark-b", "spark-c"})
				}
				if err := os.WriteFile(statePath(), []byte(payload), 0o600); err != nil {
					t.Fatal(err)
				}
				hosts := topologyFixtureHosts(names, aliases...)
				before := sshRun
				t.Cleanup(func() { sshRun = before })
				var reads int
				sshRun = func(args []string, _ io.Reader, out, _ io.Writer) (int, error) {
					reads++
					argv := strings.Join(args, " ")
					if !strings.Contains(argv, "BatchMode=yes") || !strings.Contains(argv, "StrictHostKeyChecking=yes") ||
						!strings.HasSuffix(argv, "-mgmt cat /etc/hosts") {
						t.Fatalf("unexpected topology SSH call %v", args)
					}
					if tc.readFails {
						return 255, fmt.Errorf("peer unreachable")
					}
					peerAliases := []string{self, "spark-c"}
					if strings.Contains(argv, "@spark-c-mgmt") {
						peerAliases[1] = "spark-b"
						if tc.remoteMissing {
							peerAliases = peerAliases[:1]
						}
					}
					_, _ = io.WriteString(out, topologyFixtureHosts(names, peerAliases...))
					return 0, nil
				}
				var out, stderr bytes.Buffer
				var code int
				if command == "test-nccl" {
					f := ncclFake(t)
					f.reads["/etc/hosts"] = []byte(hosts)
					code = benchNCCL(f, command, nil, &out, &stderr)
				} else {
					h := testServeHost(home)
					h.hostname, h.hosts, h.peers, h.layout = self, hosts, names[1:], "direct"
					h.direct, h.management = true, true
					if command == "vllm-up" {
						code = vllmUp(&fakeRunner{}, testServeEnv(home), h, []string{"model"}, &out, &stderr)
					} else {
						code = sglangUp(&fakeRunner{}, testServeEnv(home), h, []string{"model"}, &out, &stderr)
					}
				}
				if reads != tc.reads {
					t.Fatalf("read %d peer hosts, want %d (exit %d): %s", reads, tc.reads, code, &stderr)
				}
				if tc.ring || tc.remoteMissing || tc.readFails {
					if code != 1 || !strings.Contains(stderr.String(), "re-pair with 'dgx pair --direct'") || out.Len() != 0 {
						t.Fatalf("wanted topology refusal, got exit %d: %s%s", code, &out, &stderr)
					}
				} else if command == "test-nccl" && !strings.Contains(out.String(), "Validating NCCL") ||
					command != "test-nccl" && stderr.String() != "Error: docker not found.\n" {
					t.Fatalf("did not reach the normal command path: exit %d: %s%s", code, &out, &stderr)
				}
				raw, err := os.ReadFile(statePath())
				if err != nil || string(raw) != payload {
					t.Fatalf("topology guard changed the ledger: %v, %q", err, raw)
				}
			})
		}
	}
}

func TestDirectTopologySummary(t *testing.T) {
	const stamp = "2026-12-06T12:00:00Z"
	chain := [][2]string{{"A", "B"}, {"B", "D"}, {"D", "C"}}
	cycle := append(chain, [2]string{"C", "A"})
	for _, tc := range []struct {
		name, layout, roster, summary, blocked string
		edges                                  [][2]string
	}{
		{"cycle", "direct", "A=1 B=2 D=3 C=4", "direct topology: cycle (A -> B -> D -> C)", "", cycle},
		{"chain", "direct", "A=1 B=2 D=3 C=4", "direct topology: other", "no ring through every node", chain},
		{"complete", "direct", "A=1 B=2", "", "", chain[:1]},
		{"switched", "", "A=1 B=2 D=3 C=4", "", "", cycle},
	} {
		ledger, err := state.Parse([]byte("fabric_layout=" + tc.layout + "\nroster=" + tc.roster + "\npaired_at=" + stamp + "\n" +
			topologyFixtureRecord(t, stamp, tc.edges...)))
		if err != nil {
			t.Fatal(err)
		}
		if got, cycle := directTopologySummary(ledger); got != tc.summary || cycle != strings.HasPrefix(tc.summary, "direct topology: cycle (") {
			t.Fatalf("%s: got %q, want %q", tc.name, got, tc.summary)
		}
		if tc.blocked != "" {
			hosts := topologyFixtureHosts([]string{"A", "B", "D", "C"}, "B", "C")
			if _, err := planDirectWorkloadTopology(ledger, t.TempDir(), "A", hosts); err == nil || !strings.Contains(err.Error(), tc.blocked) {
				t.Fatalf("%s: expected %q, got %v", tc.name, tc.blocked, err)
			}
		}
		if tc.name == "complete" {
			hosts := topologyFixtureHosts([]string{"A", "B"})
			if plan, err := planDirectWorkloadTopology(ledger, t.TempDir(), "A", hosts); err != nil || plan != nil {
				t.Fatalf("verified complete record did not preserve the normal launch path: %v, %v", plan, err)
			}
		}
	}
}
