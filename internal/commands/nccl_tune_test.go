package commands

import (
	"slices"
	"testing"

	"github.com/beardedeagle/dgx/internal/state"
)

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
