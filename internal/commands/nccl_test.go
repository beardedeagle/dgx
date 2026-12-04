// Tests for the NCCL lifecycle orchestration (nccl.go). All tests use
// the fake runner seam and never execute a real binary; no live build,
// no apt, no state publication to a live host occurs here.
package commands

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

const ncclHex32 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

const ncclHex32b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

// ncclCapture builds a complete, correct capture for the sweep.
func ncclCapture(start, end int64, score string) string {
	var b strings.Builder
	for size := start; ; size *= 2 {
		fmt.Fprintf(&b, "%d %d float sum -1 100 30 %s 0 100 30 %s 0\n", size, size/4, score, score)
		if size > end/2 {
			break
		}
	}
	b.WriteString("# Out of bounds values : 0 OK\n")
	b.WriteString("# Avg bus bandwidth : " + score + "\n")
	return b.String()
}

// ncclFake builds the happy-path NCCL fake: nvcc/mpirun present,
// persistence Enabled, dpkg and nproc answering.
func ncclFake() *fakeRunner {
	f := &fakeRunner{
		look:  map[string]bool{"nvcc": true, "mpirun": true, "git": true, "dpkg": true, "nproc": true},
		files: map[string]bool{},
		reads: map[string][]byte{},
	}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		switch name {
		case "nvidia-smi":
			return "0, Enabled\n", "", 0, nil
		case "dpkg":
			return "/usr/include/mpi.h\n/usr/share/doc/openmpi/README\n", "", 0, nil
		case "nproc":
			return "2\n", "", 0, nil
		case "git":
			if len(args) >= 2 && args[0] == "-C" && args[2] == "rev-parse" {
				return "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n", "", 0, nil
			}
			if len(args) >= 1 && args[0] == "ls-remote" {
				return "abc123\trefs/tags/v1\n", "", 0, nil
			}
			return "", "", 0, nil
		case "timeout":
			for i, a := range args {
				if a == "-b" && i+1 < len(args) && args[i+1] == "1M" {
					return ncclCapture(1048576, 268435456, "20"), "", 0, nil
				}
			}
			return ncclCapture(134217728, 2147483648, "20"), "", 0, nil
		case "sudo":
			return "", "", 0, nil
		case "make":
			// Simulate a real build product for each -C source dir.
			for i, a := range args {
				if a == "-C" && i+1 < len(args) {
					src := args[i+1]
					// Tests make carries MPI=1; NCCL make does not.
					isTests := false
					for _, b := range args {
						if b == "MPI=1" {
							isTests = true
							break
						}
					}
					if isTests {
						_ = os.MkdirAll(filepath.Join(src, "build"), 0o755)
						_ = os.WriteFile(filepath.Join(src, "build", "all_reduce_perf"), []byte("fake-perf\n"), 0o755)
					} else {
						_ = os.MkdirAll(filepath.Join(src, "build", "lib"), 0o755)
						_ = os.WriteFile(filepath.Join(src, "build", "lib", "libnccl.so.2"), []byte("fake-nccl\n"), 0o644)
						_ = os.Symlink("libnccl.so.2", filepath.Join(src, "build", "lib", "libnccl.so"))
					}
				}
			}
			return "", "", 0, nil
		default:
			return "", "", 0, nil
		}
	}
	return f
}

// runBuildNCCL runs buildNCCL with an isolated HOME.
func runBuildNCCL(t *testing.T, f *fakeRunner, args ...string) (code int, out, serr string) {
	t.Helper()
	t.Cleanup(func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	})
	home := t.TempDir()
	// Resolve /var -> /private/var on macOS so owner validation passes.
	if real, err := filepath.EvalSymlinks(home); err == nil {
		home = real
	}
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	t.Setenv("SPARK_NCCL_REF", "v1")
	t.Setenv("SPARK_NCCL_TESTS_REF", "v1")
	var oBuf, eBuf bytes.Buffer
	code = buildNCCL(f, args, &oBuf, &eBuf)
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	return code, oBuf.String(), eBuf.String()
}

// runBenchNCCL runs benchNCCL with an isolated HOME.
func runBenchNCCL(t *testing.T, f *fakeRunner, command string, args ...string) (code int, out, serr string) {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	var oBuf, eBuf bytes.Buffer
	code = benchNCCL(f, command, args, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		held.Release()
	}
	return code, oBuf.String(), eBuf.String()
}

// runCleanNCCL runs cleanNCCL with an isolated HOME.
func runCleanNCCL(t *testing.T, f *fakeRunner, args ...string) (code int, out, serr string) {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	var oBuf, eBuf bytes.Buffer
	code = cleanNCCL(f, args, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		held.Release()
	}
	return code, oBuf.String(), eBuf.String()
}

func TestParseBuildNCCLArgs(t *testing.T) {
	flags, err := ParseBuildNCCLArgs(nil)
	if err != nil || flags.NoTest {
		t.Errorf("empty = (%+v,%v), want no-test false", flags, err)
	}
	flags, err = ParseBuildNCCLArgs([]string{"--no-test"})
	if err != nil || !flags.NoTest {
		t.Errorf("--no-test = (%+v,%v), want true", flags, err)
	}
	for _, args := range [][]string{
		{"--unknown"}, {"--dry-run"}, {"--no-test", "extra"}, {"a", "b"}, {"--no-test", "--no-test"},
	} {
		if _, err := ParseBuildNCCLArgs(args); err == nil || err.Error() != "usage: build-nccl [--no-test]" {
			t.Errorf("args %v err = %v, want usage", args, err)
		}
	}
}

func TestParseCleanNCCLArgs(t *testing.T) {
	flags, err := ParseCleanNCCLArgs(nil)
	if err != nil || flags.DryRun {
		t.Errorf("empty = (%+v,%v)", flags, err)
	}
	flags, err = ParseCleanNCCLArgs([]string{"--dry-run"})
	if err != nil || !flags.DryRun {
		t.Errorf("--dry-run = (%+v,%v)", flags, err)
	}
	for _, args := range [][]string{
		{"--no-test"}, {"--dry-run", "extra"}, {"x"}, {"--dry-run", "--dry-run"},
	} {
		if _, err := ParseCleanNCCLArgs(args); err == nil || err.Error() != "usage: clean-nccl [--dry-run]" {
			t.Errorf("args %v err = %v, want usage", args, err)
		}
	}
}

func TestParseNCCLBenchDefaults(t *testing.T) {
	f, err := ParseNCCLBenchArgs("test-nccl", nil)
	if err != nil {
		t.Fatal(err)
	}
	if f.Budget != 3 || f.Trials != 3 || f.Gain != 3 {
		t.Errorf("test defaults budget/trials/gain = %d/%d/%d", f.Budget, f.Trials, f.Gain)
	}
	if f.StartSize != 134217728 || f.EndSize != 2147483648 || f.From != "128M" || f.To != "2G" {
		t.Errorf("test sweep = %d..%d %s..%s", f.StartSize, f.EndSize, f.From, f.To)
	}
	f, err = ParseNCCLBenchArgs("tune-nccl", nil)
	if err != nil {
		t.Fatal(err)
	}
	if f.StartSize != 1048576 || f.EndSize != 268435456 || f.From != "1M" || f.To != "256M" {
		t.Errorf("tune sweep = %d..%d %s..%s", f.StartSize, f.EndSize, f.From, f.To)
	}
	f, err = ParseNCCLBenchArgs("tune-nccl", []string{"--fine"})
	if err != nil {
		t.Fatal(err)
	}
	if !f.Fine || f.Trials != 7 || f.Gain != 1 {
		t.Errorf("fine = %+v, want trials 7 gain 1", f)
	}
}

func TestParseNCCLBenchSuccess(t *testing.T) {
	cases := []struct {
		command string
		args    []string
		check   func(NCCLBenchFlags) error
	}{
		{"test-nccl", []string{"--next"}, func(f NCCLBenchFlags) error {
			if !f.Next || f.Retry {
				return fmt.Errorf("next=%v retry=%v", f.Next, f.Retry)
			}
			return nil
		}},
		{"test-nccl", []string{"--retry"}, func(f NCCLBenchFlags) error {
			if !f.Retry || f.Explicit != "" {
				return fmt.Errorf("retry=%v explicit=%q", f.Retry, f.Explicit)
			}
			return nil
		}},
		{"test-nccl", []string{"--retry", "merged"}, func(f NCCLBenchFlags) error {
			if f.Explicit != "merged" {
				return fmt.Errorf("explicit=%q", f.Explicit)
			}
			return nil
		}},
		{"test-nccl", []string{"--retry", "unmerged"}, func(f NCCLBenchFlags) error {
			if f.Explicit != "unmerged" {
				return fmt.Errorf("explicit=%q", f.Explicit)
			}
			return nil
		}},
		{"test-nccl", []string{"--trials", "7"}, func(f NCCLBenchFlags) error {
			if f.Trials != 7 || !f.TrialsSet {
				return fmt.Errorf("trials=%d set=%v", f.Trials, f.TrialsSet)
			}
			return nil
		}},
		{"test-nccl", []string{"--trials", "99"}, func(f NCCLBenchFlags) error {
			if f.Trials != 99 {
				return fmt.Errorf("trials=%d", f.Trials)
			}
			return nil
		}},
		{"test-nccl", []string{"--candidate-build", ncclHex32}, func(f NCCLBenchFlags) error {
			if f.CandidateBuild != ncclHex32 {
				return fmt.Errorf("candidate=%q", f.CandidateBuild)
			}
			return nil
		}},
		{"tune-nccl", []string{"--budget", "1"}, func(f NCCLBenchFlags) error {
			if f.Budget != 1 {
				return fmt.Errorf("budget=%d", f.Budget)
			}
			return nil
		}},
		{"tune-nccl", []string{"--budget", "999"}, func(f NCCLBenchFlags) error {
			if f.Budget != 999 {
				return fmt.Errorf("budget=%d", f.Budget)
			}
			return nil
		}},
		{"tune-nccl", []string{"--retry", "LL128"}, func(f NCCLBenchFlags) error {
			if f.Explicit != "LL128" {
				return fmt.Errorf("explicit=%q", f.Explicit)
			}
			return nil
		}},
		{"tune-nccl", []string{"--retry", "Tree", "--trials", "1"}, func(f NCCLBenchFlags) error {
			if f.Explicit != "Tree" || f.Trials != 1 {
				return fmt.Errorf("explicit=%q trials=%d", f.Explicit, f.Trials)
			}
			return nil
		}},
	}
	for _, tc := range cases {
		f, err := ParseNCCLBenchArgs(tc.command, tc.args)
		if err != nil {
			t.Errorf("%s %v: %v", tc.command, tc.args, err)
			continue
		}
		if err := tc.check(f); err != nil {
			t.Errorf("%s %v: %v (%+v)", tc.command, tc.args, err, f)
		}
	}
}

func TestParseNCCLBenchFailures(t *testing.T) {
	budgetErr := "--budget requires a positive number of distinct tuning candidates (1..999)"
	trialsErr := "--trials requires 1..99 repetitions per configuration"
	candidateErr := "invalid staged build identifier"
	cases := []struct {
		command string
		args    []string
		want    string
	}{
		{"test-nccl", []string{"--next", "--retry"}, "choose one continuation mode"},
		{"test-nccl", []string{"--retry", "--next"}, "choose one continuation mode"},
		{"test-nccl", []string{"--next", "--next"}, "choose one continuation mode"},
		{"test-nccl", []string{"--retry", "merged", "--retry", "unmerged"}, "choose one continuation mode"},
		{"test-nccl", []string{"--fine"}, "--fine applies to tune-nccl"},
		{"test-nccl", []string{"--budget", "3"}, budgetErr},
		{"tune-nccl", []string{"--budget"}, budgetErr},
		{"tune-nccl", []string{"--budget", "0"}, budgetErr},
		{"tune-nccl", []string{"--budget", "1000"}, budgetErr},
		{"tune-nccl", []string{"--budget", "x"}, budgetErr},
		{"test-nccl", []string{"--trials"}, trialsErr},
		{"test-nccl", []string{"--trials", "0"}, trialsErr},
		{"test-nccl", []string{"--trials", "100"}, trialsErr},
		{"test-nccl", []string{"--trials", "x"}, trialsErr},
		{"tune-nccl", []string{"--candidate-build", ncclHex32}, candidateErr},
		{"test-nccl", []string{"--candidate-build"}, candidateErr},
		{"test-nccl", []string{"--candidate-build", "short"}, candidateErr},
		{"test-nccl", []string{"--candidate-build", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"}, candidateErr},
		{"tune-nccl", []string{"--fine", "--trials", "7"}, "--fine uses seven matched trials per batch; use --fine or --trials N"},
		{"test-nccl", []string{"--unknown"}, "unknown test-nccl argument: --unknown"},
		{"tune-nccl", []string{"extra"}, "unknown tune-nccl argument: extra"},
		{"test-nccl", []string{"--retry", "Tree"}, "unknown test-nccl retry candidate: Tree"},
		{"tune-nccl", []string{"--retry", "merged"}, "unknown tune-nccl retry candidate: merged"},
		{"test-nccl", []string{"--retry", "--trials", "3"}, "unknown test-nccl argument: --trials"},
	}
	for _, tc := range cases {
		// The last case: --retry consumes only a non-flag token, so
		// --trials is reached as a flag and is valid; that shape is a
		// success, not this failure. Skip it here (covered below).
		if tc.command == "test-nccl" && len(tc.args) > 0 && tc.args[0] == "--retry" && len(tc.args) > 1 && tc.args[1] == "--trials" {
			if _, err := ParseNCCLBenchArgs(tc.command, tc.args); err != nil {
				t.Errorf("%s %v: unexpected error %v (retry+trials should parse)", tc.command, tc.args, err)
			}
			continue
		}
		if _, err := ParseNCCLBenchArgs(tc.command, tc.args); err == nil || err.Error() != tc.want {
			t.Errorf("%s %v: err = %v, want %q", tc.command, tc.args, err, tc.want)
		}
	}
}

func TestCandidateOrder(t *testing.T) {
	if got := CandidateOrder("test-nccl", ""); len(got) != 1 || got[0] != "alternate" {
		t.Errorf("test default = %v", got)
	}
	if got := CandidateOrder("test-nccl", "merged"); len(got) != 1 || got[0] != "merged" {
		t.Errorf("test merged = %v", got)
	}
	want := []string{"default", "LL128", "LL", "Simple", "Tree"}
	got := CandidateOrder("tune-nccl", "")
	if len(got) != len(want) {
		t.Fatalf("tune default = %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("tune[%d] = %q, want %q", i, got[i], want[i])
		}
	}
	if got := CandidateOrder("tune-nccl", "LL"); len(got) != 1 || got[0] != "LL" {
		t.Errorf("tune LL = %v", got)
	}
}

func TestSweepAggregates(t *testing.T) {
	for _, tc := range []struct {
		outcome string
		want    bool
	}{
		{OutcomePassed, true},
		{OutcomeFailed, true},
		{OutcomeSkipped, false},
		{OutcomeDeferred, false},
		{OutcomeActiveFailed, false},
		{OutcomeKnownFailure, true},
	} {
		if got := ConsumesBudget(tc.outcome); got != tc.want {
			t.Errorf("ConsumesBudget(%q) = %v, want %v", tc.outcome, got, tc.want)
		}
	}
	if !ContinuesPastBudget(1, 1, 3) {
		t.Error("deferred 1 count 1 budget 3 = false, want true")
	}
	if ContinuesPastBudget(0, 1, 3) {
		t.Error("deferred 0 = true, want false")
	}
	if ContinuesPastBudget(1, 3, 3) {
		t.Error("count at budget = true, want false")
	}
	for _, tc := range []struct {
		last        string
		hasBaseline bool
		want        bool
	}{
		{OutcomeFailed, false, true},
		{OutcomeKnownFailure, false, true},
		{OutcomeFailed, true, false},
		{OutcomePassed, false, false},
	} {
		if got := SeedAlternateNeeded(tc.last, tc.hasBaseline); got != tc.want {
			t.Errorf("SeedAlternateNeeded(%q,%v) = %v, want %v", tc.last, tc.hasBaseline, got, tc.want)
		}
	}
}

func TestResolveSourceRef(t *testing.T) {
	// Explicit wins over every other source.
	ref, err := ResolveSourceRef("NCCL", "explicit", "state", "candidate", "cached", "remote")
	if err != nil || ref != "explicit" {
		t.Errorf("explicit = %q,%v", ref, err)
	}
	ref, err = ResolveSourceRef("NCCL", "", "state", "candidate", "cached", "remote")
	if err != nil || ref != "state" {
		t.Errorf("state = %q,%v", ref, err)
	}
	ref, err = ResolveSourceRef("NCCL", "", "", "candidate", "cached", "remote")
	if err != nil || ref != "candidate" {
		t.Errorf("candidate = %q,%v", ref, err)
	}
	ref, err = ResolveSourceRef("NCCL", "", "", "", "cached", "remote")
	if err != nil || ref != "cached" {
		t.Errorf("cached = %q,%v", ref, err)
	}
	ref, err = ResolveSourceRef("NCCL", "", "", "", "", "remote")
	if err != nil || ref != "remote" {
		t.Errorf("remote = %q,%v", ref, err)
	}
	if _, err := ResolveSourceRef("NCCL", "", "", "", "", ""); err == nil ||
		err.Error() != "Could not resolve NCCL release; supply an explicit ref." {
		t.Errorf("empty err = %v", err)
	}
	if _, err := ResolveSourceRef("nccl-tests", "", "", "", "", ""); err == nil ||
		err.Error() != "Could not resolve nccl-tests release; supply an explicit ref." {
		t.Errorf("empty tests err = %v", err)
	}
	// Branch and tag spellings from the oracle's reuse test both pass.
	for _, ok := range []string{"main", "v1", "feature/custom", "release=stable", "missing"} {
		if _, err := ResolveSourceRef("NCCL", ok, "", "", "", ""); err != nil {
			t.Errorf("ref %q: %v", ok, err)
		}
	}
	for _, bad := range []string{"has space", "a..b", "/lead", "trail/", ".dot", "a.lock/b"} {
		if _, err := ResolveSourceRef("NCCL", bad, "", "", "", ""); err == nil {
			t.Errorf("bad ref %q accepted", bad)
		}
	}
}

func TestParseLSRemoteTags(t *testing.T) {
	out := "0123456789abcdef0123456789abcdef01234567\trefs/tags/v1\n" +
		"0123456789abcdef0123456789abcdef01234567\trefs/tags/v2\n" +
		"0123456789abcdef0123456789abcdef01234567\trefs/tags/v10\n" +
		"0123456789abcdef0123456789abcdef01234567\trefs/heads/main\n"
	if got := ParseLSRemoteTags(out); got != "v10" {
		t.Errorf("newest = %q, want v10", got)
	}
	if got := ParseLSRemoteTags(""); got != "" {
		t.Errorf("empty = %q, want empty", got)
	}
	// Version order is numeric, not lexicographic: v2 < v10.
	if got := ParseLSRemoteTags("x\trefs/tags/v2\nx\trefs/tags/v10\n"); got != "v10" {
		t.Errorf("numeric newest = %q", got)
	}
}

func TestParseMPIHome(t *testing.T) {
	out := "/usr/share/doc/openmpi/file0\n/tmp/fixt/openmpi/include/mpi.h\n/tmp/mpi/include/mpi.h\n"
	home, err := ParseMPIHome(out)
	if err != nil {
		t.Fatal(err)
	}
	if home != "/tmp/fixt/openmpi" {
		t.Errorf("home = %q, want first mpi.h root", home)
	}
	if _, err := ParseMPIHome("/usr/share/doc/x\n"); err == nil ||
		err.Error() != "mpi.h not found after installing libopenmpi-dev." {
		t.Errorf("missing err = %v", err)
	}
}

func TestNCCLCUDAHome(t *testing.T) {
	execOK := func(p string) bool { return p == "/opt/cuda/bin/nvcc" }
	if got := NCCLCUDAHome("/opt/cuda/bin/nvcc", execOK); got != "/opt/cuda" {
		t.Errorf("path root = %q", got)
	}
	// Default root when nvcc is absent from PATH.
	execDefault := func(p string) bool { return p == "/usr/local/cuda/bin/nvcc" }
	if got := NCCLCUDAHome("", execDefault); got != "/usr/local/cuda" {
		t.Errorf("default root = %q", got)
	}
	if got := NCCLCUDAHome("", func(string) bool { return false }); got != "" {
		t.Errorf("absent = %q, want empty", got)
	}
	// PATH nvcc whose bin is not executable is unusable.
	if got := NCCLCUDAHome("/opt/cuda/bin/nvcc", func(string) bool { return false }); got != "" {
		t.Errorf("unexecutable = %q, want empty", got)
	}
}

func TestBuildLineRendering(t *testing.T) {
	ncclArgs, err := NCCLMakeArgs("/h/src/nccl", "/usr/local/cuda", 2)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"make", "-C", "/h/src/nccl", "-j2", "src.build",
		"NVCC_GENCODE=-gencode=arch=compute_121,code=sm_121", "CUDA_HOME=/usr/local/cuda"}
	if len(ncclArgs) != len(want) {
		t.Fatalf("nccl make = %q", ncclArgs)
	}
	for i := range want {
		if ncclArgs[i] != want[i] {
			t.Errorf("nccl make[%d] = %q, want %q", i, ncclArgs[i], want[i])
		}
	}
	testsArgs, err := TestsMakeArgs("/h/src/nccl-tests", "/h/src/nccl/build", "/usr/local/cuda", "/usr", 2)
	if err != nil {
		t.Fatal(err)
	}
	wantTests := []string{"make", "-C", "/h/src/nccl-tests", "-j2", "MPI=1", "MPI_HOME=/usr",
		"NCCL_HOME=/h/src/nccl/build", "CUDA_HOME=/usr/local/cuda"}
	for i := range wantTests {
		if testsArgs[i] != wantTests[i] {
			t.Errorf("tests make[%d] = %q, want %q", i, testsArgs[i], wantTests[i])
		}
	}
	steps, err := BuildSteps("/h/src/nccl", "/h/src/nccl-tests", "/usr/local/cuda", "/usr", 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(steps) != 2 || steps[0].Command != "make" || steps[1].Command != "make" {
		t.Errorf("steps = %+v", steps)
	}
	clones := CloneSteps("v1", "v2", "/h/src/nccl", "/h/src/nccl-tests")
	if len(clones) != 2 || clones[0].Args[4] != "v1" || clones[1].Args[4] != "v2" {
		t.Errorf("clones = %+v", clones)
	}
	for i, want := range []string{"clone", "--depth", "1", "--branch", "v1", "--", NCCLRepoURL, "/h/src/nccl"} {
		if clones[0].Args[i] != want {
			t.Errorf("clone0[%d] = %q, want %q", i, clones[0].Args[i], want)
		}
	}
	if got := BuildBanner("v1", "v2"); got != "Building NCCL v1 for GB10 (sm_121) and nccl-tests v2\n" {
		t.Errorf("banner = %q", got)
	}
	if _, err := NCCLMakeArgs("/h/src/nccl", "", 2); err == nil {
		t.Error("empty cuda accepted")
	}
	if _, err := NCCLMakeArgs("/h/src/nccl", "/usr/local/cuda", 0); err == nil {
		t.Error("jobs 0 accepted")
	}
	if _, err := TestsMakeArgs("", "/h/b", "/c", "/m", 2); err == nil {
		t.Error("empty tests source accepted")
	}
}

func TestRoutePlanning(t *testing.T) {
	// Switched fabric never routes.
	route, err := PlanRouteEnv(false, "", "", false)
	if err != nil || route != nil {
		t.Errorf("switched = %v,%v, want nil,nil", route, err)
	}
	route, err = PlanRouteEnv(true, "24", "", false)
	if err != nil || len(route) != 4 {
		t.Fatalf("stored 24 = %v,%v", route, err)
	}
	if route[0].String() != "NCCL_IB_SUBNET_AWARE_ROUTING=1" ||
		route[1].String() != "NCCL_IB_SUBNET_PREFIX_LEN=24" ||
		route[2].String() != "NCCL_IB_ADDR_FAMILY=AF_INET" ||
		route[3].String() != "NCCL_NET_PLUGIN=none" {
		t.Errorf("stored route = %v", route)
	}
	route, err = PlanRouteEnv(true, "", "24", true)
	if err != nil || len(route) != 4 {
		t.Errorf("live 24 = %v,%v", route, err)
	}
	if _, err := PlanRouteEnv(true, "", "", false); err == nil {
		t.Error("management without prefix accepted")
	}
	if _, err := PlanRouteEnv(true, "incompatible", "", false); err == nil ||
		!strings.Contains(err.Error(), "No single NCCL IPv4 prefix") {
		t.Errorf("incompatible err = %v", err)
	}
}

func TestRankCIDRsAndSelect(t *testing.T) {
	ibdev := "mlx5_0 port 1 ==> ens1 (Up)\nmlx5_1 port 1 ==> ens2 (Up)\n"
	addrs := map[string]string{
		"ens1": "2: ens1    inet 10.0.1.1/24 brd 10.0.1.255 scope global ens1\n",
		"ens2": "2: ens2    inet 10.0.2.1/24 brd 10.0.2.255 scope global ens2\n",
	}
	row, err := PlanRankCIDRs(ibdev, addrs)
	if err != nil || row != "10.0.1.1/24 10.0.2.1/24" {
		t.Errorf("row = %q,%v", row, err)
	}
	if _, err := PlanRankCIDRs("", addrs); err == nil {
		t.Error("empty inventory accepted")
	}
	if _, err := PlanRankCIDRs(ibdev, map[string]string{"ens1": addrs["ens1"]}); err == nil {
		t.Error("missing iface accepted")
	}
	// Two ranks need no routing.
	got, err := PlanSelectRoute("10.0.1.1/24 10.0.2.1/24\n10.0.1.2/24 10.0.2.2/24\n")
	if err != nil || got != "off" {
		t.Errorf("two ranks = %q,%v", got, err)
	}
	if _, err := PlanSelectRoute("10.0.1.1/24\n"); err == nil {
		t.Error("single rank accepted")
	}
}

func TestMPIBindings(t *testing.T) {
	subnet, cmd, err := MPIBindings(true, "192.168.10.0/24", "")
	if err != nil || subnet != "192.168.10.0/24" || len(cmd) != 4 || cmd[0] != "bash" || cmd[3] != "spark-nccl" {
		t.Errorf("direct = %q,%v,%v", subnet, cmd, err)
	}
	subnet, cmd, err = MPIBindings(false, "", "cx0")
	if err != nil || subnet != "cx0" || len(cmd) != 1 || cmd[0] != "env" {
		t.Errorf("switched = %q,%v,%v", subnet, cmd, err)
	}
	if _, _, err := MPIBindings(true, "", ""); err == nil {
		t.Error("direct without subnet accepted")
	}
	if _, _, err := MPIBindings(false, "", ""); err == nil {
		t.Error("switched without iface accepted")
	}
}

func TestPersistenceParsing(t *testing.T) {
	rows, err := ParsePersistenceOutput("0, Enabled\n1, Disabled\n")
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 2 || rows[0].Mode != "Enabled" || rows[1].Mode != "Disabled" {
		t.Errorf("rows = %+v", rows)
	}
	if AllEnabled(rows) {
		t.Error("mixed rows all-enabled")
	}
	enabled, err := ParsePersistenceOutput("0, Enabled\n")
	if err != nil || !AllEnabled(enabled) {
		t.Errorf("enabled = %+v,%v", enabled, err)
	}
	for _, bad := range []string{"garbage\n", "0, Bogus\n", "x, Enabled\n", "0\n"} {
		if _, err := ParsePersistenceOutput(bad); err == nil ||
			err.Error() != "Cannot read GPU persistence state." {
			t.Errorf("bad %q err = %v", bad, err)
		}
	}
}

func TestQueryPersistence(t *testing.T) {
	f := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		return "0, Enabled\n", "", 0, nil
	}}
	rows, err := QueryPersistence(f)
	if err != nil || len(rows) != 1 || rows[0].Mode != "Enabled" {
		t.Errorf("rows = %+v,%v", rows, err)
	}
	assertArgv(t, f, "nvidia-smi", 0, "--query-gpu=index,persistence_mode", "--format=csv,noheader")
	bad := &fakeRunner{runFn: func(string, []string, map[string]string, []byte) (string, string, int, error) {
		return "", "boom\n", 1, nil
	}}
	if _, err := QueryPersistence(bad); err == nil || !strings.Contains(err.Error(), "boom") {
		t.Errorf("failure err = %v", err)
	}
}

func TestTrialArgv(t *testing.T) {
	flags, err := ParseNCCLBenchArgs("test-nccl", nil)
	if err != nil {
		t.Fatal(err)
	}
	in := TrialInput{
		Hosts: "spark-1-mgmt,spark-2-mgmt", RankCount: 2, Iface: "cx0",
		Merge: "1", Proto: "default", Algo: "default", IncludeGID: true,
		RankCmd: []string{"env"}, Route: nil,
		Executable: "/h/nccl-tests/build/all_reduce_perf",
		LibDir:     "/h/nccl/build/lib", ExistingLD: "/usr/lib",
		Debug: "WARN", Config: flags,
	}
	args, err := TrialArgv(in)
	if err != nil {
		t.Fatal(err)
	}
	// Full argv, oracle order.
	join := func(a []string) string { return strings.Join(a, " ") }
	for _, want := range []string{
		"timeout --kill-after=10 300 mpirun --host spark-1-mgmt,spark-2-mgmt -np 2",
		"--mca oob_tcp_if_include cx0 --mca btl_tcp_if_include cx0",
		"-x LD_LIBRARY_PATH -x NCCL_SOCKET_IFNAME -x NCCL_IB_HCA -x NCCL_IB_GID_INDEX",
		"-x NCCL_IB_MERGE_NICS=1 env -u NCCL_PROTO -u NCCL_ALGO NCCL_DEBUG=WARN",
		"LD_LIBRARY_PATH=/h/nccl/build/lib:/usr/lib",
		"/h/nccl-tests/build/all_reduce_perf -b 128M -e 2G -f 2 -g 1",
	} {
		if !strings.Contains(join(args), want) {
			t.Errorf("argv missing %q:\n%s", want, join(args))
		}
	}
	// No pins for default proto/algo.
	if strings.Contains(join(args), "NCCL_PROTO=LL") || strings.Contains(join(args), "NCCL_ALGO=Tree") {
		t.Errorf("default pins emitted: %s", join(args))
	}
	// Pinned proto/algo appear, in order, before the route.
	in.Proto, in.Algo = "LL", "Tree"
	in.Route = []nccl.EnvAssignment{{Name: "NCCL_IB_SUBNET_AWARE_ROUTING", Value: "1"}}
	args, err = TrialArgv(in)
	if err != nil {
		t.Fatal(err)
	}
	joined := join(args)
	iProto := strings.Index(joined, "NCCL_PROTO=LL")
	iAlgo := strings.Index(joined, "NCCL_ALGO=Tree")
	iRoute := strings.Index(joined, "NCCL_IB_SUBNET_AWARE_ROUTING=1")
	if iProto < 0 || iAlgo < 0 || iRoute < 0 || iProto >= iAlgo || iAlgo >= iRoute {
		t.Errorf("env order wrong:\n%s", joined)
	}
	// Direct-fabric rank cmd is spliced verbatim.
	direct, _, _ := MPIBindings(true, "192.168.10.0/24", "")
	_ = direct
	in.RankCmd = []string{"bash", "-ec", "wrapper", "spark-nccl"}
	in.IncludeGID = false
	args, err = TrialArgv(in)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(join(args), "NCCL_IB_GID_INDEX") {
		t.Errorf("gid emitted when disabled: %s", join(args))
	}
	if !strings.Contains(join(args), "bash -ec wrapper spark-nccl") {
		t.Errorf("rank cmd missing: %s", join(args))
	}
	// Validation failures name the operation.
	for _, bad := range []TrialInput{
		{Hosts: "", RankCount: 2, Iface: "cx0", Merge: "1", Executable: "/x", Config: flags},
		{Hosts: "h", RankCount: 1, Iface: "cx0", Merge: "1", Executable: "/x", Config: flags},
		{Hosts: "h", RankCount: 2, Iface: "", Merge: "1", Executable: "/x", Config: flags},
		{Hosts: "h", RankCount: 2, Iface: "cx0", Merge: "x", Executable: "/x", Config: flags},
		{Hosts: "h", RankCount: 2, Iface: "cx0", Merge: "1", Executable: "", Config: flags},
	} {
		if _, err := TrialArgv(bad); err == nil || !strings.Contains(err.Error(), "nccl: trial:") {
			t.Errorf("bad %+v err = %v", bad, err)
		}
	}
	if LibPathEnv("/h/lib", "") != "/h/lib" || LibPathEnv("/h/lib", "/usr") != "/h/lib:/usr" {
		t.Error("lib path registration wrong")
	}
	env := TrialEnv("", "", "default", "default", nil)
	if len(env) != 0 {
		t.Errorf("empty env = %v", env)
	}
}

func TestVerifyAssembly(t *testing.T) {
	ledger, err := state.Parse([]byte("nccl_active_digest=aaa\nnccl_candidate_build=" + ncclHex32 + "\nnccl_candidate_digest=bbb\n"))
	if err != nil {
		t.Fatal(err)
	}
	// Legacy resolves to ~/src trees and the active digest.
	in, err := BuildVerifyInput("legacy", ledger, "/h", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if in.NCCLSource != "/h/src/nccl" || in.NCCLTestsSource != "/h/src/nccl-tests" || in.ExpectedDigest != "aaa" {
		t.Errorf("legacy = %+v", in)
	}
	// Candidate resolves to the managed trees and the candidate digest.
	in, err = BuildVerifyInput(ncclHex32, ledger, "/h", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if in.NCCLSource != "/h/.local/share/spark-pair-nccl/builds/"+ncclHex32+"/nccl" || in.ExpectedDigest != "bbb" {
		t.Errorf("candidate = %+v", in)
	}
	// Neither active nor candidate: no state check.
	in, err = BuildVerifyInput(ncclHex32b, ledger, "/h", "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if in.ExpectedDigest != "" {
		t.Errorf("neither digest = %q", in.ExpectedDigest)
	}
	if _, err := BuildVerifyInput("bad-id", ledger, "/h", "", nil); err == nil ||
		err.Error() != "Invalid active NCCL build ID." {
		t.Errorf("bad id err = %v", err)
	}
	if got, err := ReadActiveBuildID(ledger); err != nil || got != "legacy" {
		t.Errorf("active = %q,%v", got, err)
	}
	bad, _ := state.Parse([]byte("nccl_active_build=bad\n"))
	if _, err := ReadActiveBuildID(bad); err == nil ||
		err.Error() != "Invalid active NCCL build ID." {
		t.Errorf("bad active err = %v", err)
	}
	src, tests, root, err := SelectBuildPaths("legacy", "/h")
	if err != nil || src != "/h/src/nccl" || tests != "/h/src/nccl-tests" || root != "" {
		t.Errorf("legacy paths = %q %q %q %v", src, tests, root, err)
	}
	if _, _, _, err := SelectBuildPaths("bad", "/h"); err == nil {
		t.Error("bad select accepted")
	}
	if VerifiedDigest(ledger) != "" {
		t.Error("verified digest nonempty")
	}
	vledger, _ := state.Parse([]byte("nccl_verified_build=legacy\nnccl_verified_digest=f8408b75784f12b7b373330d82f6a7c0e73b50f70779eb2f0924eeee11ef7dee\n"))
	if VerifiedDigest(vledger) == "" {
		t.Error("verified digest empty")
	}
}

func TestScoreAndMedians(t *testing.T) {
	// Validation sweep round-trip.
	score, err := ScoreCapture(ncclCapture(134217728, 2147483648, "20"), 134217728, 2147483648)
	if err != nil {
		t.Fatal(err)
	}
	if score.Average != 20 || score.String() != "20" || len(score.Rows) != 5 {
		t.Errorf("score = %+v", score)
	}
	// Tuning sweep round-trip.
	score, err = ScoreCapture(ncclCapture(1048576, 268435456, "20.123456789"), 1048576, 268435456)
	if err != nil {
		t.Fatal(err)
	}
	if len(score.Rows) != 9 {
		t.Errorf("tuning rows = %d", len(score.Rows))
	}
	if _, err := ScoreCapture("garbage\n", 134217728, 2147483648); err == nil {
		t.Error("garbage capture accepted")
	}
	// Medians: odd picks the middle, even averages.
	med, err := MedianBandwidth("20 20.6 20")
	if err != nil || med != "20" {
		t.Errorf("odd median = %q,%v", med, err)
	}
	med, err = MedianBandwidth("20 20.2")
	if err != nil || med != "20.1" {
		t.Errorf("even median = %q,%v", med, err)
	}
	// Promotion at exactly the threshold is not promotion (>).
	_, _, promoted, delta, err := CompareScores("20 20 20", "20.6 20.6 20.6", 3)
	if err != nil || promoted || delta != "+3.00%" {
		t.Errorf("threshold compare = promoted %v delta %q err %v", promoted, delta, err)
	}
	_, _, promoted, _, err = CompareScores("20 20 20", "20.7 20.7 20.7", 3)
	if err != nil || !promoted {
		t.Errorf("above-threshold = %v,%v", promoted, err)
	}
	// Fine threshold (1 percent).
	_, _, promoted, _, err = CompareScores("20 20 20", "20.21 20.21 20.21", 1)
	if err != nil || !promoted {
		t.Errorf("fine = %v,%v", promoted, err)
	}
	// Seed case: no candidate means winner is the median, never promoted.
	median, winner, promoted, delta, err := CompareScores("20 20 20", "", 3)
	if err != nil || median != winner || promoted || delta != "+0.00%" {
		t.Errorf("seed = %q %q %v %q %v", median, winner, promoted, delta, err)
	}
	if _, err := MedianBandwidth(""); err == nil {
		t.Error("empty samples accepted")
	}
	if _, err := MedianBandwidth("0"); err == nil {
		t.Error("zero sample accepted")
	}
}

func TestStateShapes(t *testing.T) {
	// Candidate staging: active reuse clears, distinct sets.
	updates := CandidateStateUpdates(ncclHex32, ncclHex32, "d", "v1", "v2")
	if len(updates) != 4 || updates[0].Value != "" {
		t.Errorf("candidate clear = %+v", updates)
	}
	updates = CandidateStateUpdates(ncclHex32, ncclHex32b, "d", "v1", "v2")
	if updates[0] != (StateUpdate{"nccl_candidate_build", ncclHex32b}) ||
		updates[1] != (StateUpdate{"nccl_candidate_digest", "d"}) ||
		updates[2] != (StateUpdate{"nccl_candidate_ref", "v1"}) ||
		updates[3] != (StateUpdate{"nccl_candidate_tests_ref", "v2"}) {
		t.Errorf("candidate set = %+v", updates)
	}
	// Activation: legacy clears active id, managed records refs.
	updates = ActivateUpdates("legacy", "d", nil)
	if updates[0] != (StateUpdate{"nccl_active_build", ""}) ||
		updates[1] != (StateUpdate{"nccl_active_digest", "d"}) {
		t.Errorf("activate legacy = %+v", updates)
	}
	updates = ActivateUpdates(ncclHex32, "d", []string{"v1", "v2"})
	if updates[0] != (StateUpdate{"nccl_active_build", ncclHex32}) ||
		updates[4] != (StateUpdate{"nccl_ref", "v1"}) ||
		updates[5] != (StateUpdate{"nccl_tests_ref", "v2"}) {
		t.Errorf("activate managed = %+v", updates)
	}
	// Verified verdicts.
	updates = VerifiedUpdates(ncclHex32, "d", "1", "LL", "Tree")
	if updates[2] != (StateUpdate{"nccl_merge_nics", "retained"}) {
		t.Errorf("verified merged = %+v", updates)
	}
	updates = VerifiedUpdates("legacy", "d", "0", "default", "default")
	if updates[2] != (StateUpdate{"nccl_merge_nics", "rejected"}) ||
		len(updates) != 6 || updates[5] != (StateUpdate{"nccl_active_digest", "d"}) {
		t.Errorf("verified legacy = %+v", updates)
	}
	updates = BusbwUpdate("20", "1", true, "")
	if len(updates) != 1 || updates[0].Key != "nccl_busbw_merged" {
		t.Errorf("busbw merged = %+v", updates)
	}
	updates = BusbwUpdate("20", "0", false, "")
	if len(updates) != 2 || updates[0].Key != "nccl_busbw_control" || updates[1].Value != "" {
		t.Errorf("busbw control = %+v", updates)
	}
	updates = SweepUpdate("Tree", "20.6", "20", "2026-01-01T00:00:00Z")
	if updates[0].Value != "Tree: 20.6GBs vs active 20GBs" {
		t.Errorf("sweep = %+v", updates)
	}
	if got := LegacyGuardError("legacy", ncclHex32, "aaa", "bbb"); got == "" {
		t.Error("legacy guard did not fire")
	}
	if got := LegacyGuardError("legacy", "", "aaa", "bbb"); got != "" {
		t.Errorf("legacy guard fired without bench build: %q", got)
	}
	if got := LegacyGuardError(ncclHex32, ncclHex32, "aaa", "bbb"); got != "" {
		t.Errorf("legacy guard fired for managed: %q", got)
	}
}

func TestCleanHelpers(t *testing.T) {
	if !CleanEligibleBuild(ncclHex32, "legacy") {
		t.Error("managed eligible")
	}
	if CleanEligibleBuild("legacy", "legacy") || CleanEligibleBuild(ncclHex32, ncclHex32) || CleanEligibleBuild("bad", "legacy") {
		t.Error("ineligible accepted")
	}
	if run, ok := MatchDetailLogName(ncclHex32 + ".log"); !ok || run != ncclHex32 {
		t.Errorf("detail match = %q,%v", run, ok)
	}
	if _, ok := MatchDetailLogName("not-a-log"); ok {
		t.Error("detail matched bad name")
	}
	if !MatchRunLogName("20261125T000000-123-test-nccl.log") {
		t.Error("run log match failed")
	}
	if MatchRunLogName("20261125T000000-123-other.log") {
		t.Error("run log matched bad name")
	}
	for _, key := range []string{
		"build/" + ncclHex32,
		"detail/" + ncclHex32 + ".log",
		"log/20261125T000000-123-test-nccl.log",
	} {
		if !CleanMoveKeyValid(key) {
			t.Errorf("key %q rejected", key)
		}
	}
	for _, key := range []string{"build/bad", "detail/bad.log", "log/bad", "other/x"} {
		if CleanMoveKeyValid(key) {
			t.Errorf("key %q accepted", key)
		}
	}
	run := ncclHex32
	if !CompleteDecision(run+" accepted done", run, false) {
		t.Error("accepted not terminal")
	}
	if CompleteDecision(run+" abort", run, false) || !CompleteDecision(run+" abort", run, true) {
		t.Error("abort terminal wrong")
	}
	if msg := LegacyPreservationGuard("legacy", ncclHex32, "other", "", false); msg == "" {
		t.Error("preservation guard did not fire")
	}
	if msg := LegacyPreservationGuard("legacy", ncclHex32, "legacy", "retained", true); msg != "" {
		t.Errorf("preservation guard fired: %q", msg)
	}
	if msg := HeadGuardError("", false); msg != "" {
		t.Errorf("absent head guard = %q", msg)
	}
	if msg := HeadGuardError("export SPARK_NODE_INDEX=1\n", true); msg != "" {
		t.Errorf("head guard = %q", msg)
	}
	if msg := HeadGuardError("export SPARK_NODE_INDEX=2\n", true); msg != "run clean-nccl on the paired head" {
		t.Errorf("non-head = %q", msg)
	}
	if LibraryVersion("/h/lib/libnccl.so.2.32.7") != ".2.32.7" {
		t.Errorf("lib version = %q", LibraryVersion("/h/lib/libnccl.so.2.32.7"))
	}
	if LibraryVersion("/h/lib/other.so") != "" {
		t.Error("bad lib version accepted")
	}
	// Installed version: managed reads the manifest, legacy is unknown.
	manifest := `{"version":1,"id":"` + ncclHex32 + `","refs":["v1","v2"],"commits":["` +
		"0123456789abcdef0123456789abcdef01234567" + `","` + "0123456789abcdef0123456789abcdef01234567" + `"],"digest":"` +
		"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" + `","tree":"` +
		"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" + `"}`
	ver, err := DeriveInstalledVersion(ncclHex32, []byte(manifest), nil, nil)
	if err != nil || len(ver.Refs) != 2 || ver.Refs[0] != "v1" {
		t.Errorf("managed version = %+v,%v", ver, err)
	}
	ver, err = DeriveInstalledVersion("legacy", nil, map[string]string{"nccl": "abc"}, nil)
	if err != nil || ver.Commits[0] != "abc" || ver.Commits[1] != "unknown" {
		t.Errorf("legacy version = %+v,%v", ver, err)
	}
}

func TestBuildNCCLCommand(t *testing.T) {
	f := ncclFake()
	code, out, _ := runBuildNCCL(t, f)
	if code != 0 {
		t.Fatalf("code = %d", code)
	}
	// One rank per host (two hosts -> -np 2, never 3).
	for _, c := range f.callsTo("timeout") {
		for i, a := range c.Args {
			if a == "-np" && i+1 < len(c.Args) && c.Args[i+1] != "2" {
				t.Errorf("-np = %s, want 2", c.Args[i+1])
			}
		}
	}
	if !strings.Contains(out, "Building NCCL v1 for GB10 (sm_121) and nccl-tests v1") {
		t.Errorf("banner missing: %q", out)
	}
	if !strings.Contains(out, "staged and verified") {
		t.Errorf("staged line missing: %q", out)
	}
	// Usage failure: no probe work, die text exact.
	f = ncclFake()
	code, _, serr := runBuildNCCL(t, f, "--no-test", "extra")
	if code != 1 || serr != "Error: usage: build-nccl [--no-test]\n" {
		t.Errorf("usage = %d %q", code, serr)
	}
	// Root failure.
	f = ncclFake()
	f.isRootVal = true
	code, _, serr = runBuildNCCL(t, f)
	if code != 1 || serr != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("root = %d %q", code, serr)
	}
	// Missing toolkit.
	f = ncclFake()
	f.look = map[string]bool{}
	code, _, serr = runBuildNCCL(t, f)
	if code != 1 || serr != "Error: nvcc not found; is the CUDA toolkit installed?\n" {
		t.Errorf("nvcc = %d %q", code, serr)
	}
	// --no-test appends the oracle's hint line.
	code, out, _ = runBuildNCCL(t, ncclFake(), "--no-test")
	if code != 0 || !strings.Contains(out, "Run test-nccl to evaluate this candidate.") {
		t.Errorf("no-test = %d %q", code, out)
	}
}

func TestBenchNCCLCommand(t *testing.T) {
	code, out, _ := runBenchNCCL(t, ncclFake(), "test-nccl", "--trials", "1")
	if code != 0 {
		t.Fatalf("code = %d", code)
	}
	if !strings.Contains(out, "Validating NCCL (1 candidate(s), 1 trial(s))") {
		t.Errorf("banner = %q", out)
	}
	code, out, _ = runBenchNCCL(t, ncclFake(), "tune-nccl", "--fine")
	if code != 0 || !strings.Contains(out, "7 trial(s)") {
		t.Errorf("tune fine = %d %q", code, out)
	}
	// Failures: usage, root, mpirun, fine on test.
	f := ncclFake()
	code, _, serr := runBenchNCCL(t, f, "test-nccl", "--unknown")
	if code != 1 || serr != "Error: unknown test-nccl argument: --unknown\n" {
		t.Errorf("unknown = %d %q", code, serr)
	}
	f = ncclFake()
	f.isRootVal = true
	code, _, serr = runBenchNCCL(t, f, "test-nccl")
	if code != 1 || serr != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("root = %d %q", code, serr)
	}
	f = ncclFake()
	f.look = map[string]bool{}
	code, _, serr = runBenchNCCL(t, f, "test-nccl")
	if code != 1 || serr != "Error: mpirun missing; run 'install-deps' on each Spark.\n" {
		t.Errorf("mpirun = %d %q", code, serr)
	}
	code, _, serr = runBenchNCCL(t, ncclFake(), "test-nccl", "--fine")
	if code != 1 || serr != "Error: --fine applies to tune-nccl\n" {
		t.Errorf("fine = %d %q", code, serr)
	}
}

func TestCleanNCCLCommand(t *testing.T) {
	code, out, _ := runCleanNCCL(t, &fakeRunner{reads: map[string][]byte{}})
	if code != 0 || !strings.Contains(out, "Pruning inactive NCCL builds (active legacy)") {
		t.Errorf("prune = %d %q", code, out)
	}
	code, out, _ = runCleanNCCL(t, &fakeRunner{reads: map[string][]byte{}}, "--dry-run")
	if code != 0 || !strings.Contains(out, "Preview: active legacy") {
		t.Errorf("preview = %d %q", code, out)
	}
	// Usage failure.
	code, _, serr := runCleanNCCL(t, &fakeRunner{reads: map[string][]byte{}}, "--no-test")
	if code != 1 || serr != "Error: usage: clean-nccl [--dry-run]\n" {
		t.Errorf("usage = %d %q", code, serr)
	}
	// Root failure.
	code, _, serr = runCleanNCCL(t, &fakeRunner{isRootVal: true, reads: map[string][]byte{}})
	if code != 1 || serr != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("root = %d %q", code, serr)
	}
	// Non-head fabric env refuses.
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := &fakeRunner{reads: map[string][]byte{
		filepath.Join(home, ".spark-fabric.env"): []byte("export SPARK_NODE_INDEX=2\n"),
	}}
	var oBuf, eBuf bytes.Buffer
	code = cleanNCCL(f, nil, &oBuf, &eBuf)
	if code != 1 || eBuf.String() != "Error: run clean-nccl on the paired head\n" {
		t.Errorf("head = %d %q", code, eBuf.String())
	}
}

// High-signal execution tests for N1–N7 (fakeRunner only, no live builds).

func TestTrialArgvDebugOnce(t *testing.T) {
	flags, _ := ParseNCCLBenchArgs("test-nccl", nil)
	args, err := TrialArgv(TrialInput{
		Hosts: "h1,h2", RankCount: 2, Iface: "cx0", Merge: "1", Proto: "default", Algo: "default",
		RankCmd: []string{"env"}, Executable: "/x/all_reduce_perf", LibDir: "/h/lib", Config: flags,
	})
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, a := range args {
		if a == "NCCL_DEBUG=WARN" {
			count++
		}
		if len(a) >= 11 && a[:11] == "NCCL_DEBUG=" {
			count++
			// The above counts the exact string twice; correct below.
			count-- // undo double count for the exact check, count the prefix
		}
	}
	// Count occurrences of the exact argv word.
	count = 0
	for _, a := range args {
		if a == "NCCL_DEBUG=WARN" {
			count++
		}
	}
	if count != 1 {
		t.Errorf("NCCL_DEBUG count = %d, want 1; argv=%q", count, args)
	}
	// Order: NCCL_DEBUG sits before assignments (LD_LIBRARY_PATH).
	joined := ""
	for _, a := range args {
		joined += a + " "
	}
	if !strings.Contains(joined, "NCCL_DEBUG=WARN LD_LIBRARY_PATH=") {
		t.Errorf("debug should precede assignments: %q", joined)
	}
}

func TestTuneSeedSweepIsValidation(t *testing.T) {
	f, err := ParseNCCLBenchArgs("tune-nccl", nil)
	if err != nil {
		t.Fatal(err)
	}
	if f.SeedFrom != "128M" || f.SeedTo != "2G" || f.SeedStartSize != 134217728 || f.SeedEndSize != 2147483648 {
		t.Errorf("seed sweep = %s..%s %d..%d, want 128M..2G", f.SeedFrom, f.SeedTo, f.SeedStartSize, f.SeedEndSize)
	}
	if f.From != "1M" || f.To != "256M" {
		t.Errorf("candidate sweep = %s..%s, want 1M..256M", f.From, f.To)
	}
}

func TestBusbwActiveMedian(t *testing.T) {
	updates := BusbwUpdate("20.6", "1", true, "20")
	if len(updates) != 2 || updates[0].Key != "nccl_busbw_merged" || updates[0].Value != "20.6" || updates[1].Key != "nccl_busbw_control" || updates[1].Value != "20" {
		t.Errorf("active median = %+v", updates)
	}
	updates = BusbwUpdate("20", "1", true, "")
	if len(updates) != 1 {
		t.Errorf("active seed should be single: %+v", updates)
	}
	updates = BusbwUpdate("20.6", "1", false, "20")
	if len(updates) != 2 || updates[1].Value != "" {
		t.Errorf("candidate should clear opposite: %+v", updates)
	}
}

func TestLegacyGuardStates(t *testing.T) {
	// Oracle allows when (verified==legacy or merge in {retained,rejected}) and verify ok.
	cases := []struct {
		verified, merge string
		ok              bool
		want            bool // guard fires
	}{
		{"legacy", "retained", true, false},
		{"legacy", "rejected", true, false},
		{"legacy", "", true, false},        // verified alone suffices
		{"other", "retained", true, false}, // merge alone suffices
		{"other", "", true, true},          // neither suffices
		{"other", "bogus", true, true},
		{"legacy", "retained", false, true}, // verify fails always fires
		{"legacy", "rejected", false, true},
		{"other", "retained", false, true},
	}
	for _, tc := range cases {
		msg := LegacyPreservationGuard("legacy", ncclHex32, tc.verified, tc.merge, tc.ok)
		if (msg != "") != tc.want {
			t.Errorf("verified=%q merge=%q ok=%v guard=%q wantFire=%v", tc.verified, tc.merge, tc.ok, msg, tc.want)
		}
	}
	// Non-legacy active or no candidate never fires.
	if LegacyPreservationGuard("managed", ncclHex32, "other", "", false) != "" {
		t.Error("non-legacy active should not fire")
	}
	if LegacyPreservationGuard("legacy", "", "other", "", false) != "" {
		t.Error("no candidate should not fire")
	}
}

func TestCompareScoresRoundingAndFormat(t *testing.T) {
	// 20 vs 20.535: delta = 2.675% -> half-even to 2.68% (float 2.67 is wrong).
	_, _, promoted, delta, err := CompareScores("20 20 20", "20.535 20.535 20.535", 3)
	if err != nil {
		t.Fatal(err)
	}
	_ = promoted
	if delta != "+2.68%" {
		t.Errorf("delta = %q, want +2.68%%", delta)
	}
	// Format keeps source scale: median of 20.0 stays 20.0, not 20.
	med, err := MedianBandwidth("20.0 20.0 20.0")
	if err != nil || med != "20.0" {
		t.Errorf("median format = %q,%v want 20.0", med, err)
	}
	med, err = MedianBandwidth("20 20.2")
	if err != nil || med != "20.1" {
		t.Errorf("even median = %q,%v", med, err)
	}
	med, err = MedianBandwidth("20.0 20.0")
	if err != nil || med != "20.0" {
		t.Errorf("even 20.0 median = %q,%v", med, err)
	}
}

func TestRouteMixedAndFullMesh(t *testing.T) {
	// Mixed rails: one /24, rest /30 should still be 30 (preferred wins when within bounds).
	mixed := "10.1.0.1/24 10.0.0.5/30\n10.1.0.2/24 10.0.0.9/30\n10.0.0.6/30 10.0.0.10/30"
	// Use nccl.SelectRoute via PlanSelectRoute.
	got, err := PlanSelectRoute(mixed)
	if err != nil || got != "30" {
		t.Errorf("mixed = %q,%v want 30", got, err)
	}
	// Two ranks need no routing.
	got, err = PlanSelectRoute("10.0.1.1/24 10.0.2.1/24\n10.0.1.2/24 10.0.2.2/24")
	if err != nil || got != "off" {
		t.Errorf("two ranks = %q,%v", got, err)
	}
	// Full mesh where every rank touches every rail is off (via nccl).
	full := "10.0.1.1/24 10.0.2.1/24\n10.0.1.2/24 10.0.2.2/24\n10.0.1.3/24 10.0.2.3/24"
	got, err = PlanSelectRoute(full)
	if err != nil || got != "off" {
		t.Errorf("full mesh = %q,%v want off", got, err)
	}
	// Incomplete inventory (single rank) is an error.
	if _, err := PlanSelectRoute("10.0.1.1/24"); err == nil {
		t.Error("single rank should error")
	}
}

func TestRankCIDRsRejectShortOverlong(t *testing.T) {
	ibdev := "mlx5_0 port 1 ==> ens1 (Up)\nmlx5_1 port 1 ==> ens2 (Up)\n"
	good := map[string]string{
		"ens1": "2: ens1 inet 10.0.1.1/24 brd 10.0.1.255 scope global ens1\n",
		"ens2": "2: ens2 inet 10.0.2.1/24 brd 10.0.2.255 scope global ens2\n",
	}
	if _, err := PlanRankCIDRs(ibdev, good); err != nil {
		t.Fatalf("good = %v", err)
	}
	// Short: second iface has no address (empty output -> awk gives empty -> invalid).
	short := map[string]string{
		"ens1": "2: ens1 inet 10.0.1.1/24 brd 10.0.1.255 scope global ens1\n",
		"ens2": "",
	}
	if _, err := PlanRankCIDRs(ibdev, short); err == nil {
		t.Error("short row accepted")
	}
	// Overlong: one iface has two addresses (awk joins with newline -> invalid pattern).
	over := map[string]string{
		"ens1": "2: ens1 inet 10.0.1.1/24 brd 10.0.1.255 scope global ens1\n3: ens1 inet 10.0.9.1/24 brd 10.0.9.255 scope global ens1\n",
		"ens2": "2: ens2 inet 10.0.2.1/24 brd 10.0.2.255 scope global ens2\n",
	}
	if _, err := PlanRankCIDRs(ibdev, over); err == nil {
		t.Error("overlong row accepted")
	}
	// Missing iface output is an error, not a partial row.
	if _, err := PlanRankCIDRs(ibdev, map[string]string{"ens1": good["ens1"]}); err == nil {
		t.Error("missing iface accepted")
	}
}

func TestBuildExecutionArgv(t *testing.T) {
	f := ncclFake()
	code, _, _ := runBuildNCCL(t, f, "--no-test")
	if code != 0 {
		t.Fatalf("code=%d", code)
	}
	// sudo apt-get update + install
	sudos := f.callsTo("sudo")
	if len(sudos) < 2 {
		t.Fatalf("sudo calls = %d, want >=2 (update+install)", len(sudos))
	}
	foundInstall := false
	for _, c := range sudos {
		joined := strings.Join(c.Args, " ")
		if strings.Contains(joined, "install") && strings.Contains(joined, "build-essential") {
			foundInstall = true
		}
	}
	if !foundInstall {
		t.Errorf("sudo install not found: %v", sudos)
	}
	// git clone twice (nccl + tests)
	gits := f.callsTo("git")
	cloneCount := 0
	for _, c := range gits {
		if len(c.Args) > 0 && c.Args[0] == "clone" {
			cloneCount++
			if !strings.Contains(strings.Join(c.Args, " "), "--branch") {
				t.Errorf("clone missing branch: %v", c.Args)
			}
		}
	}
	if cloneCount != 2 {
		t.Errorf("clone count = %d want 2", cloneCount)
	}
	// make twice
	makes := f.callsTo("make")
	if len(makes) != 2 {
		t.Errorf("make count = %d want 2", len(makes))
	} else {
		for _, c := range makes {
			joined := strings.Join(c.Args, " ")
			if !strings.Contains(joined, "src.build") && !strings.Contains(joined, "MPI=1") {
				t.Errorf("make argv missing expected: %v", c.Args)
			}
		}
	}
}

func TestBenchExecutionArgv(t *testing.T) {
	f := ncclFake()
	code, out, _ := runBenchNCCL(t, f, "test-nccl", "--trials", "1")
	if code != 0 {
		t.Fatalf("code=%d out=%q", code, out)
	}
	timeouts := f.callsTo("timeout")
	if len(timeouts) == 0 {
		t.Fatal("no timeout/mpirun calls")
	}
	for _, c := range timeouts {
		joined := strings.Join(c.Args, " ")
		if !strings.Contains(joined, "mpirun") || !strings.Contains(joined, "--host") || !strings.Contains(joined, "-np") {
			t.Errorf("timeout argv not mpirun: %v", c.Args)
		}
		if !strings.Contains(joined, "all_reduce_perf") {
			t.Errorf("missing all_reduce_perf: %v", c.Args)
		}
		// NCCL_DEBUG appears exactly once in the argv.
		count := 0
		for _, a := range c.Args {
			if a == "NCCL_DEBUG=WARN" {
				count++
			}
		}
		if count != 1 {
			t.Errorf("NCCL_DEBUG count in argv = %d want 1: %v", count, c.Args)
		}
	}
}

func TestCleanPruneExecution(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	t.Cleanup(func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	})
	// Seed an orphan build and terminal detail/run logs.
	// Create a fake managed build directory with a manifest.
	buildID := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	root := filepath.Join(home, ".local/share/spark-pair-nccl/builds", buildID)
	if err := os.MkdirAll(root, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, ".spark-owner"), []byte("dgx-nccl-v1 "+buildID+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	manifest := `{"version":1,"id":"` + buildID + `","refs":["v1","v1"],"commits":["` + strings.Repeat("a", 40) + `","` + strings.Repeat("a", 40) + `"],"digest":"` + strings.Repeat("b", 64) + `","tree":"` + strings.Repeat("c", 64) + `"}`
	if err := os.WriteFile(filepath.Join(root, ".spark-manifest"), []byte(manifest), 0o644); err != nil {
		t.Fatal(err)
	}
	// Seed state with active legacy and candidate = orphan.
	statePath := filepath.Join(home, ".spark-pair-state")
	if err := os.WriteFile(statePath, []byte("nccl_candidate_build="+buildID+"\nnccl_candidate_digest="+strings.Repeat("b", 64)+"\nnccl_candidate_ref=v1\nnccl_candidate_tests_ref=v1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	// Ensure an accepted build exists so the legacy guard allows pruning.
	if err := os.WriteFile(statePath, []byte("nccl_verified_build=legacy\nnccl_verified_digest="+strings.Repeat("b", 64)+"\nnccl_merge_nics=retained\nnccl_candidate_build="+buildID+"\nnccl_candidate_digest="+strings.Repeat("b", 64)+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	f := &fakeRunner{reads: map[string][]byte{}}
	var oBuf, eBuf bytes.Buffer
	code := cleanNCCL(f, nil, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		held.Release()
	}
	if code != 0 {
		t.Fatalf("prune code=%d out=%q serr=%q", code, oBuf.String(), eBuf.String())
	}
	if _, err := os.Stat(root); !os.IsNotExist(err) {
		t.Errorf("orphan build still exists after prune")
	}
	// Preview should not delete.
	root2 := filepath.Join(home, ".local/share/spark-pair-nccl/builds", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
	_ = os.MkdirAll(root2, 0o700)
	_ = os.WriteFile(filepath.Join(root2, ".spark-manifest"), []byte(manifest), 0o644)
	_ = os.WriteFile(filepath.Join(root2, ".spark-owner"), []byte("dgx-nccl-v1 bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"), 0o600)
	// Seed candidate to root2 for preview check.
	_ = os.WriteFile(statePath, []byte("nccl_verified_build=legacy\nnccl_verified_digest="+strings.Repeat("b", 64)+"\nnccl_merge_nics=retained\nnccl_candidate_build=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"), 0o600)
	oBuf.Reset()
	eBuf.Reset()
	code = cleanNCCL(f, []string{"--dry-run"}, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		held.Release()
	}
	if code != 0 {
		t.Fatalf("preview code=%d out=%q serr=%q", code, oBuf.String(), eBuf.String())
	}
	if _, err := os.Stat(root2); err != nil {
		t.Errorf("preview removed build")
	}
	// Non-terminal run blocks prune.
	logDir := tx.LogDirFor(home)
	_ = os.MkdirAll(logDir, 0o700)
	runID := "cccccccccccccccccccccccccccccccc"
	_ = os.WriteFile(filepath.Join(logDir, "decision-"+runID), []byte(runID+" pending\n"), 0o600)
	_ = os.MkdirAll(filepath.Join(logDir, "run-"+runID), 0o700)
	f2 := &fakeRunner{reads: map[string][]byte{}}
	oBuf.Reset()
	eBuf.Reset()
	code = cleanNCCL(f2, nil, &oBuf, &eBuf)
	serr := eBuf.String()
	if held := tx.HeldTx(); held != nil {
		held.Release()
	}
	if code == 0 {
		t.Errorf("non-terminal prune should fail, out=%q serr=%q", oBuf.String(), serr)
	}
	_ = os.Remove(filepath.Join(logDir, "decision-"+runID))
}

func TestActivateBuildSnapshotsState(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	logDir := tx.LogDirFor(home)
	tr, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tr.Release()
	ledger, err := ledgerFromPath(statePath())
	if err != nil {
		t.Fatalf("ledger: %v", err)
	}
	f := &fakeRunner{}
	var out, serr bytes.Buffer
	if err := activateBuild(f, tr, ledger, home, "legacy", &out, &serr); err != nil {
		t.Fatalf("activateBuild: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(tr.RunDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	journal := string(raw)
	if !strings.Contains(journal, "_restore-snapshot") || !strings.Contains(journal, ".spark-pair-state") {
		t.Errorf("journal = %q, want state restore inverse", journal)
	}
	if strings.Contains(journal, "state_set") {
		t.Errorf("journal = %q, want no state_set inverse", journal)
	}
	stateRaw, err := os.ReadFile(statePath())
	if err != nil {
		t.Fatalf("read state: %v", err)
	}
	if !strings.Contains(string(stateRaw), "nccl_active_build=") {
		t.Errorf("state = %q, want activation keys", stateRaw)
	}
}
