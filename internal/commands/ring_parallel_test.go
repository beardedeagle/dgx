package commands

import (
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
)

func TestRingServingParallelArguments(t *testing.T) {
	order := []string{"A", "B", "D", "C"}
	topology := fabric.DirectTopology{Rails: map[string][]fabric.DirectRail{
		"A": {{Peer: "B"}, {Peer: "C"}},
		"B": {{Peer: "A"}, {Peer: "D"}},
		"D": {{Peer: "B"}, {Peer: "C"}},
		"C": {{Peer: "A"}, {Peer: "D"}},
	}}
	for _, engine := range []struct {
		name                 string
		backend              servingBackend
		tp, pp, dp, ep, addr string
	}{
		{"vllm", vllmNativeBackend, "-tp", "-pp", "-dp", "--enable_expert_parallel", "--master-addr"},
		{"sglang", sglangBackend, "--tp-size", "--pp-size", "--dp-size", "--ep", "--nccl-init-addr"},
	} {
		for _, tc := range []struct {
			name  string
			flags []string
			want  []string
		}{
			{name: "default pipeline order"},
			{name: "tensor parallel with appended overrides", flags: []string{engine.tp, "2", engine.pp + "=2", "--tensor-parallel-size=4", "--pipeline-parallel-size", "1"}},
			{name: "unsafe final overrides", flags: []string{"--tensor-parallel-size", "4", "--pipeline-parallel-size=1", engine.tp + "=2", engine.pp, "2"}, want: []string{"A to D", "B to C"}},
			{name: "incomplete layout", flags: []string{engine.pp, "2"}, want: []string{"got TP=1 PP=2"}},
			{name: "invalid number even when superseded", flags: []string{engine.tp + "=bad", engine.tp + "=1"}, want: []string{"positive integer"}},
			{name: "missing size", flags: []string{engine.tp}, want: []string{"missing value"}},
			{name: "data parallel flag", flags: []string{engine.dp + "=1"}, want: []string{"cannot verify"}},
			{name: "expert parallel flag", flags: []string{engine.ep}, want: []string{"cannot verify"}},
			{name: "opaque config", flags: []string{"--config=config.yaml"}, want: []string{"cannot verify"}},
			{name: "abbreviated sizes", flags: []string{"--pipeline-parallel=2"}, want: []string{"requires explicit"}},
			{name: "rank override", flags: []string{"--node-rank=0"}, want: []string{"overriding --node-rank"}},
			{name: "rendezvous alias override", flags: []string{engine.addr + "=192.0.2.15"}, want: []string{"overriding " + engine.addr}},
		} {
			t.Run(engine.name+"/"+tc.name, func(t *testing.T) {
				for rank := range order {
					command, err := engine.backend.command(servingRankRequest{
						model: "local/model", headIP: "192.0.2.1", nodes: len(order), rank: rank, management: true, flags: tc.flags,
					})
					if err != nil {
						t.Fatal(err)
					}
					err = validateRingParallel(command.argv, order, topology)
					if len(tc.want) == 0 && err != nil {
						t.Fatalf("rank %d: %v", rank, err)
					}
					for _, want := range tc.want {
						if err == nil || !strings.Contains(err.Error(), want) {
							t.Fatalf("rank %d: error = %v, want %q", rank, err, want)
						}
					}
				}
			})
		}
	}
}

func TestRingServingRejectsBackendOverride(t *testing.T) {
	order := []string{"A", "B", "D", "C"}
	for _, tc := range []struct {
		backend servingBackend
		flag    string
	}{
		{vllmNativeBackend, "--distributed_executor_backend=ray"},
		{sglangBackend, "--use-ray"},
	} {
		command, err := tc.backend.command(servingRankRequest{
			model: "local/model", headIP: "192.0.2.1", nodes: len(order), management: true, flags: []string{tc.flag},
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := validateRingParallel(command.argv, order, fabric.DirectTopology{}); err == nil {
			t.Fatalf("permitted backend override %s", tc.flag)
		}
	}
}

func TestRingServingRejectsOptionInModelPosition(t *testing.T) {
	order := []string{"A", "B", "D", "C"}
	command, err := vllmNativeBackend.command(servingRankRequest{
		model: "--config", headIP: "192.0.2.1", nodes: len(order), management: true, flags: []string{"parallel.yaml"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := validateRingParallel(command.argv, order, fabric.DirectTopology{}); err == nil || !strings.Contains(err.Error(), "model argument") {
		t.Fatalf("error = %v for option in model position", err)
	}
}

func TestRingServingRejectsImplicitExpertParallelism(t *testing.T) {
	order := []string{"A", "B", "D", "C"}
	for _, flags := range [][]string{
		{"--enable-waterfill"}, {"--elastic-ep-backend=nixl"}, {"--eplb-algorithm=auto"},
		{"--moe-runner-backend=megamoe"}, {"--moe-runner-backend", "megamoe"},
	} {
		command, err := sglangBackend.command(servingRankRequest{
			model: "local/model", headIP: "192.0.2.1", nodes: len(order), management: true,
			flags: append([]string{"--tp-size=4", "--pp-size=1"}, flags...),
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := validateRingParallel(command.argv, order, fabric.DirectTopology{}); err == nil || !strings.Contains(err.Error(), "cannot verify") {
			t.Fatalf("error = %v for %v", err, flags)
		}
	}
}
