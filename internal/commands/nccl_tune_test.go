package commands

import (
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/state"
)

func TestCycleTuneMeasuresProtocolsAndSavesRing(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("NCCL_PROTO", "")
	t.Setenv("NCCL_ALGO", "")
	t.Setenv("NCCL_RUNTIME_CONNECT", "")
	t.Setenv("NCCL_CUMEM_ENABLE", "")
	cleanArtifact(t, home, "legacy")
	ledger, err := state.Load(statePath())
	if err != nil {
		t.Fatal(err)
	}
	details := filepath.Join(home, "trial.log")
	if err := os.WriteFile(details, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	flags, err := ParseNCCLBenchArgs("tune-nccl", []string{"--trials", "1"})
	if err != nil {
		t.Fatal(err)
	}
	fleet := &ncclTrialFleet{
		hosts: "a-mgmt,b-mgmt,c-mgmt,d-mgmt", ranks: 4, control: "eth0",
		rankCmd: []string{"env"}, policy: ncclPolicyForClass("cycle"),
	}
	f := ncclFake(t)
	run := f.runFn
	var measured []string
	f.runFn = func(name string, args []string, env map[string]string, input []byte) (string, string, int, error) {
		if name != "timeout" {
			return run(name, args, env, input)
		}
		proto := "default"
		for _, arg := range args {
			if value, ok := strings.CutPrefix(arg, "NCCL_PROTO="); ok {
				proto = value
			}
		}
		for _, required := range []string{"NCCL_ALGO=Ring", "NCCL_RUNTIME_CONNECT=1", "NCCL_CUMEM_ENABLE=1"} {
			if !slices.Contains(args, required) {
				t.Fatalf("rank environment lacks %s: %v", required, args)
			}
		}
		if slices.Contains(args, "NCCL_ALGO=Tree") {
			t.Fatalf("Tree reached MPI: %v", args)
		}
		measured = append(measured, proto)
		if proto == "LL128" {
			return ncclCapture(1<<20, 256<<20, "30"), "", 0, nil
		}
		return run(name, args, env, input)
	}
	candidates, err := ncclSweepCandidates("tune-nccl", "", fleet)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := ncclSweepCandidates("tune-nccl", "Tree", nil); err != nil || !slices.Equal(got, []string{"Tree"}) {
		t.Fatalf("Tree retry on a conventional fleet = %v, %v", got, err)
	}
	proto, algo := "default", "Tree"
	for _, pick := range candidates {
		outcome, _, _ := runBenchPhase(f, nil, ledger, home, fleet, flags, "compare", pick, "legacy", "legacy",
			"1", proto, algo, nil, details, io.Discard, io.Discard, flags)
		if outcome != OutcomePassed {
			t.Fatalf("candidate %s: %s", pick, outcome)
		}
		if next, _ := ledger.Get("nccl_proto"); next != "" {
			proto = next
			algo, _ = ledger.Get("nccl_algo")
		}
	}
	if want := []string{"default", "default", "default", "LL128", "LL128", "LL", "LL128", "Simple"}; !slices.Equal(measured, want) {
		t.Errorf("measured %v, want %v", measured, want)
	}
	saved, err := state.Load(statePath())
	if err != nil {
		t.Fatal(err)
	}
	if proto, _ := saved.Get("nccl_proto"); proto != "LL128" {
		t.Errorf("persisted protocol = %q, want LL128", proto)
	}
	if algo, _ := saved.Get("nccl_algo"); algo != "Ring" {
		t.Errorf("persisted algorithm = %q, want Ring", algo)
	}
}

func TestTuneNCCLComparesAgainstPromotedIncumbent(t *testing.T) {
	t.Setenv("NCCL_PROTO", "")
	t.Setenv("NCCL_ALGO", "")
	f := ncclFake(t)
	run := f.runFn
	f.runFn = func(name string, args []string, env map[string]string, input []byte) (string, string, int, error) {
		if name == "timeout" && slices.Contains(args, "1M") {
			switch {
			case slices.Contains(args, "NCCL_PROTO=LL128"):
				return ncclCapture(1<<20, 256<<20, "30"), "", 0, nil
			case slices.Contains(args, "NCCL_PROTO=LL"):
				return ncclCapture(1<<20, 256<<20, "22"), "", 0, nil
			}
		}
		return run(name, args, env, input)
	}
	code, out, stderr := runBenchNCCL(t, f, "tune-nccl", "--trials", "1", "--budget", "3")
	if code != 0 {
		t.Fatalf("tune-nccl exited %d: %s\n%s", code, stderr, out)
	}
	ledger, err := state.Load(statePath())
	if err != nil {
		t.Fatal(err)
	}
	if proto, err := ledger.Get("nccl_proto"); err != nil || proto != "LL128" {
		t.Fatalf("selected protocol %q, want LL128: %v\n%s", proto, err, out)
	}
}
