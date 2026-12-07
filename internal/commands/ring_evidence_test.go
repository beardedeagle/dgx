package commands

import (
	"bytes"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
)

func ringEvidenceFixture(size int) (*directCycle, string) {
	cycle := &directCycle{topology: fabric.DirectTopology{Rails: make(map[string][]fabric.DirectRail)}}
	var log strings.Builder
	for rank := range size {
		name := fmt.Sprintf("spark-%d", rank+1)
		if size == 5 {
			name += ".example.test"
		}
		cycle.order = append(cycle.order, name)
	}
	var ranks []string
	for rank, host := range cycle.order {
		prev, next := (rank+size-1)%size, (rank+1)%size
		cycle.topology.Rails[host] = []fabric.DirectRail{{Peer: cycle.order[prev]}, {Peer: cycle.order[next]}}
		host, _, _ = strings.Cut(host, ".")
		ranks = append(ranks, strconv.Itoa(rank))
		for _, env := range []string{"NCCL_CUMEM_ENABLE set by environment to 1.",
			"NCCL_RUNTIME_CONNECT set by environment to 1.", "NCCL_IB_SUBNET_PREFIX_LEN set by environment to 30."} {
			_, _ = fmt.Fprintf(&log, "%s:234:234 [0] NCCL INFO %s\n", host, env)
		}
		_, _ = fmt.Fprintf(&log, "%s:234:567 [0] NCCL INFO [Rank %d] ncclCommInitRank comm 0xabcd rank %d nranks %d cudaDev 0 nvmlDev 0 busId 1000 commId 0x123 - Init START\n", host, rank, rank, size)
	}
	for channel := range 2 {
		_, _ = fmt.Fprintf(&log, "spark-1:234:567 [0] NCCL INFO Channel %02d/02 : %s\n", channel, strings.Join(ranks, " "))
	}
	for rank, host := range cycle.order {
		host, _, _ = strings.Cut(host, ".")
		_, _ = fmt.Fprintf(&log, "%s:234:567 [0] NCCL INFO ncclCommInitRank comm 0xabcd rank %d nranks %d cudaDev 0 nvmlDev 0 busId 1000 commId 0x123 - Init COMPLETE\n", host, rank, size)
		_, _ = fmt.Fprintf(&log, "%s:234:234 [0] NCCL INFO Channel 00/0 : %d[0] -> %d[0] [send] via NET/IB/0\n", host, rank, (rank+1)%size)
	}
	return cycle, log.String()
}

func TestRingEvidenceAcceptsCabledCommunicatorLocalRanks(t *testing.T) {
	cycle, capture := ringEvidenceFixture(4)
	capture += `spark-3:234:890 [0] NCCL INFO [Rank 0] ncclCommInitRank comm 0x1234 rank 0 nranks 2 cudaDev 0 nvmlDev 0 busId 1000 commId 0x456 - Init START
spark-4:234:890 [0] NCCL INFO [Rank 1] ncclCommInitRank comm 0x2345 rank 1 nranks 2 cudaDev 0 nvmlDev 0 busId 1000 commId 0x456 - Init START
spark-3:234:890 [0] NCCL INFO Channel 00/01 : 0 1
spark-3:234:890 [0] NCCL INFO ncclCommInitRank comm 0x1234 rank 0 nranks 2 cudaDev 0 nvmlDev 0 busId 1000 commId 0x456 - Init COMPLETE
spark-4:234:890 [0] NCCL INFO ncclCommInitRank comm 0x2345 rank 1 nranks 2 cudaDev 0 nvmlDev 0 busId 1000 commId 0x456 - Init COMPLETE
spark-3:234:234 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[0] [send] via NET/IB/0
`
	if _, err := validateRingEvidence(cycle, "30", ringLog{text: capture}); err != nil {
		t.Fatalf("cabled subgroup connection: %v", err)
	}
}

func TestRingTrialChecksEvidenceBeforeScoring(t *testing.T) {
	cycle, capture := ringEvidenceFixture(4)
	config, err := ParseNCCLBenchArgs("test-nccl", nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("NCCL_ALGO", "")
	t.Setenv("NCCL_RUNTIME_CONNECT", "")
	t.Setenv("NCCL_CUMEM_ENABLE", "")
	route, err := PlanRouteEnv(true, "30", "", false)
	if err != nil {
		t.Fatal(err)
	}
	for _, complete := range []bool{true, false} {
		t.Run(fmt.Sprintf("complete=%t", complete), func(t *testing.T) {
			log := capture
			if !complete {
				log = strings.Replace(log, "Channel 01/02 : 0 1 2 3", "Channel 01/02 : 0 1 2", 1)
			}
			r := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
				for _, v := range []string{"NCCL_DEBUG=INFO", "NCCL_DEBUG_SUBSYS=INIT,ENV,NET,GRAPH", "NCCL_DEBUG_FILE=/dev/stderr"} {
					if name != "timeout" || !slices.Contains(args, v) {
						t.Fatalf("missing %s in trial invocation: %s %v", v, name, args)
					}
				}
				return ncclCapture(config.StartSize, config.EndSize, "20"), log, 0, nil
			}}
			details, err := ensureNCCLDetailsLog(t.TempDir(), "20261207T050000-123")
			if err != nil {
				t.Fatal(err)
			}
			var stderr bytes.Buffer
			outcome, score := runTrial(r, TrialInput{
				Hosts: strings.Join(cycle.order, ","), RankCount: len(cycle.order), Iface: "eth0", Merge: "0",
				Route: route, Executable: "/fixture/all_reduce_perf", Config: config,
				policy: ncclPolicyForClass("cycle"), evidence: cycle,
			}, details, &stderr)
			got, err := os.ReadFile(details)
			if err != nil || !strings.Contains(string(got), log) {
				t.Fatalf("detail capture missing: %v", err)
			}
			if complete {
				if outcome != OutcomePassed || score != "20" {
					t.Fatalf("valid trial: %s %s, %s", outcome, score, &stderr)
				}
			} else if outcome != outcomeEvidenceFailed || score != "" || !strings.Contains(stderr.String(), details) {
				t.Fatalf("incomplete trial: %s %s, %s", outcome, score, &stderr)
			}
		})
	}
}

func TestRingEvidence(t *testing.T) {
	for _, size := range []int{4, 5} {
		t.Run(strconv.Itoa(size), func(t *testing.T) {
			cycle, capture := ringEvidenceFixture(size)
			const override = "spark-2:234:890 [0] NCCL INFO NET/IB: Subnet-aware routing: overriding dev 1 with dev 0"
			got, err := validateRingEvidence(cycle, "30", ringLog{text: capture + override + "\n"})
			if err != nil || len(got) != 1 || got[0] != override {
				t.Fatalf("evidence: %v, %v", got, err)
			}
			if size == 5 {
				truncated := strings.Replace(capture, "Channel 01/02 : 0 1 2 3 4", "Channel 01/02 : 0 1 2 3", 1)
				if _, err := validateRingEvidence(cycle, "30", ringLog{text: truncated}); err == nil {
					t.Fatal("accepted a four-rank listing for a five-rank communicator")
				}
			}
		})
	}
}

func TestRingEvidenceDeniesIncompleteOrWrongLogs(t *testing.T) {
	cycle, capture := ringEvidenceFixture(4)
	for _, tc := range []struct{ name, old, replacement, want string }{
		{"opposite-edge", "Channel 01/02 : 0 1 2 3", "Channel 01/02 : 0 2 1 3", "channel 1 connects uncabled"},
		{"uncabled-wrap", "Channel 01/02 : 0 1 2 3", "Channel 01/02 : 0 1 3 2", "connects uncabled"},
		{"wrong-rank-host", "spark-2:234:", "spark-4:234:", "rank-to-host mapping"},
		{"duplicate-rank", "Channel 01/02 : 0 1 2 3", "Channel 01/02 : 0 1 2 2", "distinct ranks"},
		{"ellipsis", "Channel 01/02 : 0 1 2 3", "Channel 01/02 : 0 1 2 ...", "incomplete NCCL channel"},
		{"silently-truncated", "Channel 01/02 : 0 1 2 3", "Channel 01/02 : 0 1 2", "incomplete NCCL channel"},
		{"missing-channel", "Channel 01/02 : 0 1 2 3", "omitted channel", "incomplete NCCL channel listings"},
		{"missing-init", "commId 0x123 - Init COMPLETE", "commId 0x123 - unrecognized", "incomplete NCCL Init COMPLETE"},
		{"connection", "1[0] -> 2[0] [send]", "1[0] -> 3[0] [send]", "connection uses uncabled"},
		{"wrong-prefix", "NCCL_IB_SUBNET_PREFIX_LEN set by environment to 30.", "NCCL_IB_SUBNET_PREFIX_LEN set by environment to 24.", "expected 30"},
		{"missing-env", "NCCL_RUNTIME_CONNECT set by environment to 1.", "unrecognized environment report", "missing NCCL_RUNTIME_CONNECT evidence"},
		{"socket", "via NET/IB/0", "via NET/Socket/0", "Socket transport"},
		{"failed-qp", "via NET/IB/0", "via NET/IB/0\nspark-1:234:890 [0] NCCL WARN ibv_modify_qp timeout", "ibv_modify_qp failure"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			physical := cycle
			log := strings.Replace(capture, tc.old, tc.replacement, 1)
			if tc.name == "wrong-rank-host" {
				log = strings.ReplaceAll(capture, "spark-2:234:", "spark-4:235:")
			}
			if tc.name == "uncabled-wrap" {
				// With this chord, the only invalid edge of 0,1,3,2 is 2 -> 0.
				physical, _ = ringEvidenceFixture(4)
				physical.topology.Rails["spark-2"] = append(physical.topology.Rails["spark-2"], fabric.DirectRail{Peer: "spark-4"})
				physical.topology.Rails["spark-4"] = append(physical.topology.Rails["spark-4"], fabric.DirectRail{Peer: "spark-2"})
			}
			_, err := validateRingEvidence(physical, "30", ringLog{text: log})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("evidence error %v, want %q", err, tc.want)
			}
		})
	}
}
