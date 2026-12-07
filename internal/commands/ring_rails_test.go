package commands

import (
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
)

func TestVerifyRingRails(t *testing.T) {
	order := []string{"A", "B", "D", "C"}
	for _, tc := range []struct {
		name, node, command, replacement, wantError string
	}{
		{name: "all rails on every node respond"},
		{
			name: "second rail has changed MAC", node: "B", command: "ip -j -4 neigh show to 198.18.1.1",
			replacement: `[{"dst":"198.18.1.1","dev":"rail1","lladdr":"02:00:00:00:00:ff","state":["REACHABLE"]}]`,
			wantError:   "B/rail1 to A failed verification: neighbor MAC",
		},
		{
			name: "alias routes through management", node: "A", command: "ip -j -4 route get 198.18.0.2 from 198.18.0.1",
			replacement: `[{"dst":"198.18.0.2","dev":"mgmt0","gateway":"192.0.2.254"}]`,
			wantError:   "A/rail0 to B failed verification: no direct route",
		},
		{
			name: "remote rail responds on wrong interface", node: "D", command: "ip -j -4 neigh show to 198.18.2.1",
			replacement: `[{"dst":"198.18.2.1","dev":"mgmt0","lladdr":"02:00:00:00:00:05","state":["REACHABLE"]}]`,
			wantError:   "D/rail2 to B failed verification: neighbor MAC",
		},
		{
			name: "echo fails on a remote rail", node: "C", command: "ping -4 -n -I rail4 -c 1 -w 3 198.18.4.2",
			wantError: "C/rail4 to A failed verification: no echo reply",
		},
		{
			name: "remote managed aliases are missing", node: "B", command: "cat /etc/hosts",
			replacement: "198.18.0.1 A-cx0\n198.18.1.1 A-cx1\n",
			wantError:   "B/rail0 to A failed verification: no managed peer alias",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("USER", "dgx-test")
			topology, outputs := ringRailFixtures(t, order)
			if tc.command != "" {
				if _, ok := outputs[tc.node][tc.command]; !ok {
					t.Fatalf("missing fixture %s on %s", tc.command, tc.node)
				}
				outputs[tc.node][tc.command] = tc.replacement
			}
			var pings []string
			run := func(node, command string) (string, int) {
				output, ok := outputs[node][command]
				if !ok {
					t.Fatalf("unexpected call %s on %s", command, node)
				}
				if strings.HasPrefix(command, "ping ") {
					pings = append(pings, node+" "+command)
					if tc.node == node && tc.command == command {
						return "", 1
					}
				}
				return output, 0
			}
			fake := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
				output, code := run("A", shellJoinWords(append([]string{name}, args...)))
				return output, "", code, nil
			}}
			previous := sshRun
			t.Cleanup(func() { sshRun = previous })
			sshRun = func(args []string, _ io.Reader, stdout, _ io.Writer) (int, error) {
				if !slices.Contains(args, "BatchMode=yes") || !slices.Contains(args, "StrictHostKeyChecking=yes") {
					t.Fatalf("non-strict ring probe SSH: %v", args)
				}
				host, ok := strings.CutPrefix(args[len(args)-2], "dgx-test@")
				node, management := strings.CutSuffix(host, "-mgmt")
				if !ok || !management || node == "A" {
					t.Fatalf("ring probe used a non-peer management destination: %v", args)
				}
				output, code := run(node, args[len(args)-1])
				_, err := io.WriteString(stdout, output)
				return code, err
			}
			err := verifyRingRails(fake, t.TempDir(), "A", outputs["A"]["cat /etc/hosts"], topology, order)
			if tc.wantError == "" {
				if err != nil || len(pings) != 10 {
					t.Fatalf("wanted ten verified rails, got %d pings and %v", len(pings), err)
				}
			} else if err == nil || !strings.Contains(err.Error(), tc.wantError) || !strings.Contains(err.Error(), "re-pair with 'dgx pair --direct'") {
				t.Fatalf("wanted re-pair error containing %q, got %v", tc.wantError, err)
			}
			if tc.name == "alias routes through management" && len(pings) != 0 {
				t.Fatalf("sent probe traffic after route validation failed: %v", pings)
			}
		})
	}
}

func ringRailFixtures(t *testing.T, order []string) (fabric.DirectTopology, map[string]map[string]string) {
	t.Helper()
	topology := fabric.DirectTopology{Rails: make(map[string][]fabric.DirectRail)}
	devices := make(map[string][]ipv4InventoryDevice)
	aliases := make(map[string][]string)
	outputs := make(map[string]map[string]string)
	var management []string
	for index, node := range order {
		outputs[node] = make(map[string]string)
		management = append(management, fmt.Sprintf("192.0.2.%d %s-mgmt", index+1, node))
	}
	a, b, d, c := order[0], order[1], order[2], order[3]
	for i, edge := range [][2]string{{a, b}, {a, b}, {b, d}, {d, c}, {c, a}} {
		iface := fmt.Sprintf("rail%d", i)
		for side, node := range edge {
			peer := edge[1-side]
			source := fmt.Sprintf("198.18.%d.%d", i, 1+side)
			dest := fmt.Sprintf("198.18.%d.%d", i, 2-side)
			mac := fmt.Sprintf("02:00:00:00:00:%02x", 2*i+2-side)
			topology.Rails[node] = append(topology.Rails[node], fabric.DirectRail{Interface: iface, Peer: peer, PeerMAC: mac})
			devices[node] = append(devices[node], ipv4InventoryDevice{
				Name: iface, Addresses: []ipv4Address{{Local: source, PrefixLen: 30, Scope: "global"}},
			})
			alias := fmt.Sprintf("%s %s-cx%d", dest, peer, i)
			aliases[node] = append([]string{alias}, aliases[node]...)
			outputs[node][fmt.Sprintf("ip -j -4 route get %s from %s", dest, source)] =
				fmt.Sprintf(`[{"dst":%q,"from":%q,"dev":%q,"flags":[],"cache":[]}]`, dest, source, iface)
			outputs[node][fmt.Sprintf("ping -4 -n -I %s -c 1 -w 3 %s", iface, dest)] = ""
			outputs[node]["ip -j -4 neigh show to "+dest] =
				fmt.Sprintf(`[{"dst":%q,"dev":%q,"lladdr":%q,"state":["REACHABLE"]}]`, dest, iface, mac)
		}
	}
	for _, node := range order {
		raw, err := json.Marshal(devices[node])
		if err != nil {
			t.Fatal(err)
		}
		outputs[node]["ip -j -4 addr show"] = string(raw)
		outputs[node]["cat /etc/hosts"] = "198.18.0.3 " + b + "-cx0\n# spark-pair-begin\n" +
			strings.Join(management, "\n") + "\n" + strings.Join(aliases[node], "\n") + "\n# spark-pair-end\n"
	}
	return topology, outputs
}
