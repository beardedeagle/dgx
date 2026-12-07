package commands

import (
	"bytes"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/tx"
)

func TestRingEvidenceGatesServingReadiness(t *testing.T) {
	for _, tc := range []struct{ name, invalid, want string }{
		{name: "valid"},
		{name: "truncated", invalid: "channel", want: "incomplete NCCL channel"},
		{name: "wrong-container-hostname", invalid: "hostname", want: "unexpected NCCL hostname"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			home := t.TempDir()
			t.Setenv("HOME", home)
			if err := os.Mkdir(tx.LogDirFor(home), 0o700); err != nil {
				t.Fatal(err)
			}
			cycle, capture := ringEvidenceFixture(4)
			h := testServeHost(home)
			h.cycle, h.ringPrefix, h.peers = cycle, "30", cycle.order[1:]
			env := testServeEnv(home)
			env.peerDockerEnv = make(map[string][]string)
			hosts := []string{"local"}
			hosts = append(hosts, h.peers...)
			fresh := make(map[string]string)
			targets := make(map[string]string)
			logs := make(map[string]string)
			hostnames := make(map[string]string)
			for rank, host := range cycle.order {
				entry := hosts[rank]
				id := fmt.Sprintf("%064x", rank+1)
				fresh[entry] = id
				hostname := id[len(id)-12:]
				hostnames[entry] = hostname
				for line := range strings.SplitSeq(capture, "\n") {
					if body, ok := strings.CutPrefix(line, host+":"); ok {
						logs[entry] += hostname + ":" + body + "\n"
					}
				}
				if rank > 0 {
					target := transferTarget(h, host)
					targets[env.user+"@"+target] = entry
					env.peerDockerEnv[target] = nil
				}
			}
			switch tc.invalid {
			case "channel":
				logs["local"] = strings.Replace(logs["local"], "Channel 01/02 : 0 1 2 3", "Channel 01/02 : 0 1 2", 1)
			case "hostname":
				logs["spark-2"] = strings.ReplaceAll(logs["spark-2"], hostnames["spark-2"]+":", "foreign:")
			}
			ret := &retainedState{service: "vllm", txID: testTxID, hosts: hosts, fresh: make(map[string]string)}
			var checked []string
			r := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
				entry := "local"
				command := strings.Join(args, " ")
				switch name {
				case "id":
					return "spark docker\n", "", 0, nil
				case "ssh":
					for _, arg := range args {
						if host := targets[arg]; host != "" {
							entry = host
							break
						}
					}
					command = strings.TrimPrefix(args[len(args)-1], "docker ")
					if entry == "local" {
						t.Fatalf("unexpected peer command: %v", args)
					}
				case "docker":
				default:
					t.Fatalf("unexpected command %s %v", name, args)
				}
				switch {
				case strings.HasPrefix(command, "ps "):
					return fresh[entry] + "\n", "", 0, nil
				case !strings.HasSuffix(command, fresh[entry]):
					t.Fatalf("command did not pin the current container on %s: %s", entry, command)
				case strings.Contains(command, ".Config.Labels"):
					return "dgx vllm " + ret.txID + "\n", "", 0, nil
				case strings.Contains(command, ".State.Running"):
					return "true\n", "", 0, nil
				case strings.Contains(command, ".Config.Hostname"):
					return hostnames[entry] + "\n", "", 0, nil
				case strings.HasPrefix(command, "logs "):
					checked = append(checked, entry)
					return "non-NCCL application log\n", logs[entry], 0, nil
				}
				t.Fatalf("unexpected command on %s: %s", entry, command)
				return "", "", 1, nil
			}}
			t.Cleanup(stubModels("fixture/model"))
			var out, serr bytes.Buffer
			code := waitForAPI(r, h, env, ret, vllmNativeBackend, vllmContainer, 8000, "fixture/model", 5, false, &out, &serr)
			if !slices.Equal(checked, hosts) {
				t.Fatalf("collected %v, want %v", checked, hosts)
			}
			if tc.want == "" {
				if code != 0 || !strings.Contains(out.String(), "ready on :8000") {
					t.Fatalf("valid deployment: %d %s%s", code, &out, &serr)
				}
				return
			}
			if code != 1 || out.Len() != 0 || !strings.Contains(serr.String(), tc.want) {
				t.Fatalf("invalid deployment: %d %s%s", code, &out, &serr)
			}
			raw, err := os.ReadFile(ringServingEvidencePath(home, "vllm"))
			if err != nil || !strings.Contains(string(raw), tc.want) || strings.Contains(string(raw), "non-NCCL application log") {
				t.Fatalf("wrong failure evidence: %v %s", err, raw)
			}
		})
	}
}
