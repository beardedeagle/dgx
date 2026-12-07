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
)

func TestDirectCycleWorkloadPreflight(t *testing.T) {
	head, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	order := []string{head, "spark-b", "spark-d", "spark-c"}
	for _, tc := range []struct {
		name, command, want string
		args                []string
		reorder, reverse    bool
		changedMAC, chain   bool
		existing            bool
		override, extra     string
		wantRailChecks      bool
		permit              bool
	}{
		{name: "test-nccl reorders", command: "test-nccl", reorder: true, permit: true},
		{name: "tune-nccl preserves reverse order", command: "tune-nccl", reverse: true, permit: true},
		{name: "tune-nccl refuses explicit Tree", command: "tune-nccl", args: []string{"--retry", "Tree"}, want: "Tree is unavailable on a verified cycle", wantRailChecks: true},
		{name: "vLLM tensor layout", command: "vllm-up", args: []string{"--no-ray", "--tensor-parallel-size=4", "--pipeline-parallel-size=1"}, reorder: true, permit: true},
		{name: "SGLang default pipeline layout", command: "sglang-up", permit: true},
		{name: "adopted cycle orders all management peers", command: "test-nccl", existing: true, reorder: true, permit: true},
		{name: "adopted cycle validates every serving rank", command: "sglang-up", existing: true, permit: true},
		{name: "inherited Tree", command: "test-nccl", override: "Tree", want: "requires NCCL_ALGO=Ring"},
		{name: "serving override", command: "sglang-up", extra: "--env=NCCL_CUMEM_ENABLE=0", want: "requires NCCL_CUMEM_ENABLE=1"},
		{name: "implicit Ray", command: "vllm-up", want: "--no-ray"},
		{name: "explicit Ray", command: "vllm-up", args: []string{"--ray"}, want: "--no-ray"},
		{name: "mixed layout", command: "vllm-up", args: []string{"--no-ray", "-tp", "2", "--pipeline-parallel-size=2"}, want: "uncabled pipeline pairs " + head + " to spark-d, spark-b to spark-c"},
		{name: "changed worker MAC", command: "sglang-up", changedMAC: true, want: "spark-b/rail1 to " + head + " failed verification: neighbor MAC"},
		{name: "chain", command: "test-nccl", chain: true, want: "no ring through every node"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			releaseHeld(t)
			home, err := filepath.EvalSymlinks(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			t.Setenv("HOME", home)
			t.Setenv("USER", "dgx-test")
			t.Setenv("DGX_RUN_ID", "")
			t.Setenv("NCCL_ALGO", tc.override)
			t.Setenv("NCCL_CUMEM_ENABLE", "")
			t.Setenv("NCCL_RUNTIME_CONNECT", "")
			topology, outputs := ringRailFixtures(t, order)
			const stamp = "2026-12-06T12:00:00Z"
			topology.PairedAt = stamp
			if tc.chain {
				topology.Rails[head] = topology.Rails[head][:2]
				topology.Rails["spark-c"] = topology.Rails["spark-c"][:1]
			}
			raw, err := json.Marshal(topology)
			if err != nil {
				t.Fatal(err)
			}
			layout := "direct"
			if tc.existing {
				layout = "existing"
			}
			ledger := "fabric_layout=" + layout + "\nroster=" + head + "=1 spark-b=2 spark-d=3 spark-c=4\n" +
				"paired_at=" + stamp + "\nmanagement_subnet=192.0.2.0/24\nmanagement_iface=eth0\nnccl_route_prefix=30\n" + directTopologyKey + "=" + string(raw) + "\n"
			if err := os.WriteFile(statePath(), []byte(ledger), 0o600); err != nil {
				t.Fatal(err)
			}
			hosts := outputs[head]["cat /etc/hosts"]
			const b, d, c = "192.0.2.2 spark-b-mgmt\n", "192.0.2.3 spark-d-mgmt\n", "192.0.2.4 spark-c-mgmt\n"
			if tc.reorder {
				hosts = strings.Replace(hosts, b+d+c, d+b+c, 1)
			}
			wantOrder := order
			if tc.reverse {
				hosts = strings.Replace(hosts, b+d+c, c+d+b, 1)
				wantOrder = []string{head, "spark-c", "spark-d", "spark-b"}
			}
			if tc.changedMAC {
				outputs["spark-b"]["ip -j -4 neigh show to 198.18.1.1"] =
					`[{"dst":"198.18.1.1","dev":"rail1","lladdr":"02:00:00:00:00:ff","state":["REACHABLE"]}]`
			}
			var pings int
			probe := func(host, command string) string {
				output, ok := outputs[host][command]
				if !ok {
					t.Fatalf("unexpected command on %s: %s", host, command)
				}
				if strings.HasPrefix(command, "ping ") {
					pings++
				}
				return output
			}
			f := &fakeRunner{
				look:  map[string]bool{"docker": true, "mpirun": true},
				reads: map[string][]byte{"/etc/hosts": []byte(hosts)},
				runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
					if name == "nvidia-smi" {
						return "0, Enabled\n", "", 0, nil
					}
					if name == "id" {
						return "dgx-test docker\n", "", 0, nil
					}
					if name == "docker" && args[0] == "image" && args[1] == "inspect" {
						if len(args) > 3 && args[3] == "{{.Id}}" {
							return "", "fixture image unavailable", 1, nil
						}
						return "", "", 0, nil
					}
					return probe(head, shellJoinWords(append([]string{name}, args...))), "", 0, nil
				},
			}
			oldSSH := sshRun
			t.Cleanup(func() { sshRun = oldSSH })
			sshRun = func(args []string, _ io.Reader, stdout, _ io.Writer) (int, error) {
				_, host, ok := strings.Cut(args[len(args)-2], "@")
				if !ok || !strings.HasSuffix(host, "-mgmt") {
					t.Fatalf("unexpected SSH target: %v", args)
				}
				_, err := io.WriteString(stdout, probe(strings.TrimSuffix(host, "-mgmt"), args[len(args)-1]))
				return 0, err
			}
			h := testServeHost(home)
			h.hostname, h.hosts, h.peers = head, hosts, peerNames(hosts, head, true)
			h.layout, h.direct, h.management = layout, !tc.existing, true
			env := testServeEnv(home)
			env.sglangExtraRaw = tc.extra
			if tc.permit && (tc.command == "vllm-up" || tc.command == "sglang-up") {
				planned := h
				if err := requireServingTopology(&planned); err != nil || planned.cycle == nil {
					t.Fatalf("serving topology: %v", err)
				}
				backend, flags := vllmNativeBackend, tc.args
				if tc.command == "sglang-up" {
					backend = sglangBackend
				} else {
					flags = flags[1:]
				}
				request := servingRankRequest{model: "model", headIP: clusterHeadIP(h), nodes: len(order), management: true, flags: flags}
				if err := prepareRingServing(f, &planned, backend, request, io.Discard); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(planned.peers, wantOrder[1:]) {
					t.Fatalf("worker ranks follow %v, want %v", planned.peers, wantOrder[1:])
				}
				pings = 0
			}
			var out, stderr bytes.Buffer
			var code int
			switch tc.command {
			case "test-nccl", "tune-nccl":
				if tc.permit {
					fleet, err := prepareNCCLTopology(f, home, io.Discard)
					if err != nil || fleet == nil {
						t.Fatalf("NCCL plan: %v, %v", fleet, err)
					}
					assertRingMPIHosts(t, tc.command, *fleet, wantOrder)
					pings = 0
				}
				code = benchNCCL(f, tc.command, tc.args, &out, &stderr)
			case "vllm-up":
				code = vllmUp(f, env, h, append([]string{"model"}, tc.args...), &out, &stderr)
			case "sglang-up":
				code = sglangUp(f, env, h, []string{"model"}, &out, &stderr)
			}
			want := tc.want
			benchmark := tc.command == "test-nccl" || tc.command == "tune-nccl"
			if tc.permit && benchmark {
				want = "NCCL artifact resolves outside the selected build or is unusable"
				if !strings.Contains(out.String(), "Validating NCCL") || len(f.callsTo("timeout")) != 0 {
					t.Fatalf("expected to reach artifact verification and stop before MPI: %s%s", &out, &stderr)
				}
			} else if tc.permit {
				want = "fixture image unavailable"
				if len(f.callsTo("docker")) != 2 {
					t.Fatalf("expected to reach image verification and stop before serving: %s%s", &out, &stderr)
				}
			}
			if tc.permit || tc.wantRailChecks {
				if pings != 10 {
					t.Fatalf("probed %d of 10 recorded rails", pings)
				}
			} else if !tc.changedMAC && pings != 0 {
				t.Fatalf("probed rails before rejecting %s", tc.name)
			}
			if code != 1 || !strings.Contains(stderr.String(), want) {
				t.Fatalf("wanted preflight exit with %q, got %d: %s%s", want, code, &out, &stderr)
			}
			if tc.changedMAC && !strings.Contains(stderr.String(), "re-pair") {
				t.Fatalf("missing re-pair instruction: %s", &stderr)
			}
			gotOutput := out.String()
			if tc.permit && benchmark {
				first, _, _ := strings.Cut(gotOutput, "Validating NCCL")
				gotOutput = first
			} else if tc.permit && tc.command == "sglang-up" {
				gotOutput, _, _ = strings.Cut(gotOutput, "Ensuring image")
			}
			if tc.reorder {
				if gotOutput != fmt.Sprintf("Reordered ring ranks to follow the cables (%s).\n", strings.Join(wantOrder, " -> ")) {
					t.Fatalf("unexpected reorder diagnostic: %s", &out)
				}
			} else if gotOutput != "" {
				t.Fatalf("unexpected preflight output: %s", &out)
			}
		})
	}
}

func assertRingMPIHosts(t *testing.T, command string, fleet ncclTrialFleet, order []string) {
	t.Helper()
	config, err := ParseNCCLBenchArgs(command, nil)
	if err != nil {
		t.Fatal(err)
	}
	args, err := TrialArgv(TrialInput{Hosts: fleet.hosts, RankCount: fleet.ranks, Iface: fleet.control,
		Merge: "0", Proto: "default", Algo: "default", RankCmd: fleet.rankCmd, Executable: "/fixture/all_reduce_perf", Config: config, policy: fleet.policy})
	if err != nil {
		t.Fatal(err)
	}
	var hosts []string
	for _, name := range order {
		hosts = append(hosts, name+"-mgmt")
	}
	if i := slices.Index(args, "--host"); i < 0 || args[i+1] != strings.Join(hosts, ",") {
		t.Fatalf("MPI args do not follow the cables: %v", args)
	}
	for _, required := range []string{"NCCL_ALGO=Ring", "NCCL_RUNTIME_CONNECT=1", "NCCL_CUMEM_ENABLE=1"} {
		if !slices.Contains(args, required) {
			t.Errorf("MPI rank is missing %s", required)
		}
	}
}
