package commands

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/tx"
)

// NCCL build constants mirrored from the oracle.
const (
	// NCCLBuildPackages is the oracle's NCCL_BUILD_PACKAGES.
	NCCLBuildPackages = "build-essential git libopenmpi-dev openmpi-bin"

	// NCCLCUDAArch is the oracle's GB10 target.
	NCCLCUDAArch = "sm_121"

	// NCCLGenCode is the oracle's NVCC_GENCODE for the GB10 build.
	NCCLGenCode = "-gencode=arch=compute_121,code=sm_121"

	// NCCLCUDAHomeDefault is nccl_cuda_home's fallback root.
	NCCLCUDAHomeDefault = "/usr/local/cuda"

	// NCCLRepoURL is the oracle's NCCL clone URL.
	NCCLRepoURL = "https://github.com/NVIDIA/nccl.git"

	// NCCLTestsRepoURL is the oracle's nccl-tests clone URL.
	NCCLTestsRepoURL = "https://github.com/NVIDIA/nccl-tests.git"
)

// ParseMPIHome mirrors the nccl_stage_build derivation: the first
// dpkg -L libopenmpi-dev line ending in /include/mpi.h, stripped to the
// package root (dirname twice).
//
// Args: output is the captured `dpkg -L libopenmpi-dev` stdout.
//
// Returns: the MPI home, or an error carrying the oracle's
// "mpi.h not found after installing libopenmpi-dev." text.
func ParseMPIHome(output string) (string, error) {
	for _, line := range strings.Split(output, "\n") {
		if !strings.HasSuffix(line, "/include/mpi.h") {
			continue
		}
		root := filepath.Dir(filepath.Dir(line))
		if root != "." && root != "/" {
			return root, nil
		}
	}
	return "", fmt.Errorf("mpi.h not found after installing libopenmpi-dev.") //nolint:staticcheck // verbatim oracle diagnostic
}

// NCCLCUDAHome mirrors nccl_cuda_home for explicit probe inputs: the
// root derived from the nvcc path (or /usr/local/cuda), accepted only
// when its bin/nvcc is executable.
//
// Args: nvccPath is the `command -v nvcc` result ("" when absent);
// isExecutable reports whether a path is an executable file.
//
// Returns: the CUDA home, or "" when no usable nvcc exists.
func NCCLCUDAHome(nvccPath string, isExecutable func(string) bool) string {
	root := NCCLCUDAHomeDefault
	if nvccPath != "" {
		root = filepath.Dir(filepath.Dir(nvccPath))
	}
	if isExecutable(filepath.Join(root, "bin", "nvcc")) {
		return root
	}
	return ""
}

// NCCLCUDAHomeFromProbe resolves the CUDA home from the live host.
//
// Returns: the CUDA home, or "" when no usable nvcc exists.
func NCCLCUDAHomeFromProbe() string {
	nvccPath, err := exec.LookPath("nvcc")
	if err != nil {
		nvccPath = ""
	}
	return NCCLCUDAHome(nvccPath, func(p string) bool {
		info, err := os.Stat(p)
		return err == nil && !info.IsDir() && info.Mode().Perm()&0o111 != 0
	})
}

// BuildBanner renders nccl_stage_build's banner line.
//
// Args: ncclRef and testsRef are the selected refs.
//
// Returns: the banner with a trailing newline.
func BuildBanner(ncclRef, testsRef string) string {
	return fmt.Sprintf("Building NCCL %s for GB10 (%s) and nccl-tests %s\n", ncclRef, NCCLCUDAArch, testsRef)
}

// BuildLibDir returns <ncclSource>/build/lib (NCCL_HOME).
func BuildLibDir(ncclSource string) string {
	return filepath.Join(ncclSource, "build", "lib")
}

// TestsBuildDir returns <testsSource>/build.
func TestsBuildDir(testsSource string) string {
	return filepath.Join(testsSource, "build")
}

// ExecStep is one dispatch-executable argv vector (data only; this file
// never executes it).
type ExecStep struct {
	// Command is the binary name.
	Command string
	// Args are the arguments after Command.
	Args []string
	// Env holds extra environment entries for the step.
	Env map[string]string
}

// CloneSteps renders nccl_stage_build's two git-clone invocations.
//
// Args: ncclRef and testsRef are the selected refs; ncclSource and
// testsSource are the clone destinations.
//
// Returns: the two steps in oracle order.
func CloneSteps(ncclRef, testsRef, ncclSource, testsSource string) []ExecStep {
	return []ExecStep{
		{Command: "git", Args: []string{
			"clone", "--depth", "1", "--branch", ncclRef, "--", NCCLRepoURL, ncclSource}},
		{Command: "git", Args: []string{
			"clone", "--depth", "1", "--branch", testsRef, "--", NCCLTestsRepoURL, testsSource}},
	}
}

// NCCLMakeArgs renders the NCCL library make invocation.
//
// Args: ncclSource is the repo root; cudaHome is the CUDA toolkit root;
// jobs is the -j count (nproc).
//
// Returns: the argv (including "make"), or an error naming the invalid
// input.
func NCCLMakeArgs(ncclSource, cudaHome string, jobs int) ([]string, error) {
	if !filepath.IsAbs(ncclSource) && !strings.HasPrefix(ncclSource, "~") {
		return nil, fmt.Errorf("nccl: build line: invalid NCCL source %q", ncclSource)
	}
	if cudaHome == "" {
		return nil, fmt.Errorf("nccl: build line: missing CUDA home")
	}
	if jobs <= 0 {
		return nil, fmt.Errorf("nccl: build line: invalid job count %d", jobs)
	}
	return []string{"make", "-C", ncclSource, "-j" + strconv.Itoa(jobs),
		"src.build", "NVCC_GENCODE=" + NCCLGenCode, "CUDA_HOME=" + cudaHome}, nil
}

// TestsMakeArgs renders the nccl-tests make invocation.
//
// Args: testsSource is the tests repo root; ncclBuild is <nccl>/build
// (NCCL_HOME); cudaHome is the CUDA toolkit root; mpiHome is the MPI
// package root; jobs is the -j count.
//
// Returns: the argv (including "make"), or an error naming the invalid
// input.
func TestsMakeArgs(testsSource, ncclBuild, cudaHome, mpiHome string, jobs int) ([]string, error) {
	if testsSource == "" {
		return nil, fmt.Errorf("nccl: build line: missing nccl-tests source")
	}
	if ncclBuild == "" || cudaHome == "" || mpiHome == "" {
		return nil, fmt.Errorf("nccl: build line: missing build inputs")
	}
	if jobs <= 0 {
		return nil, fmt.Errorf("nccl: build line: invalid job count %d", jobs)
	}
	return []string{"make", "-C", testsSource, "-j" + strconv.Itoa(jobs),
		"MPI=1", "MPI_HOME=" + mpiHome, "NCCL_HOME=" + ncclBuild, "CUDA_HOME=" + cudaHome}, nil
}

// BuildSteps renders both make invocations in oracle order.
//
// Args: ncclSource, testsSource, cudaHome, mpiHome, jobs as for the
// individual make renderers.
//
// Returns: the two steps, or an error naming the invalid input.
func BuildSteps(ncclSource, testsSource, cudaHome, mpiHome string, jobs int) ([]ExecStep, error) {
	ncclArgs, err := NCCLMakeArgs(ncclSource, cudaHome, jobs)
	if err != nil {
		return nil, err
	}
	ncclBuild := filepath.Join(ncclSource, "build")
	testsArgs, err := TestsMakeArgs(testsSource, ncclBuild, cudaHome, mpiHome, jobs)
	if err != nil {
		return nil, err
	}
	return []ExecStep{
		{Command: ncclArgs[0], Args: ncclArgs[1:]},
		{Command: testsArgs[0], Args: testsArgs[1:]},
	}, nil
}

func buildNCCL(r runner, args []string, stdout, stderr io.Writer) int {
	flags, err := ParseBuildNCCLArgs(args)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	// nvcc detection (command -v nvcc + build dir + repo): the oracle
	// dies when no CUDA toolkit is usable.
	if !r.lookPath("nvcc") && !r.fileExists(filepath.Join(NCCLCUDAHomeDefault, "bin", "nvcc")) {
		return requireFail(stderr, "nvcc not found; is the CUDA toolkit installed?")
	}
	home := os.Getenv("HOME")
	ledger, lerr := ledgerFromPath(statePath())
	if lerr != nil {
		_, _ = fmt.Fprintln(stderr, lerr.Error())
		return 1
	}
	explicit := os.Getenv("DGX_NCCL_REF")
	testsExplicit := os.Getenv("DGX_NCCL_TESTS_REF")
	stateRef, _ := ledger.Get("nccl_ref")
	candidateRef, _ := ledger.Get("nccl_candidate_ref")
	testsStateRef, _ := ledger.Get("nccl_tests_ref")
	testsCandidateRef, _ := ledger.Get("nccl_candidate_tests_ref")
	cached := ""
	if raw, rerr := r.readPath(filepath.Join(home, "src", "nccl", ".spark-ref"), false); rerr == nil {
		cached = strings.TrimSpace(string(raw))
	}
	// Newest-tag fallback stays a caller probe; a missing fallback only
	// fails closed via ResolveSourceRef below.
	remoteTag := ""
	if explicit == "" && stateRef == "" && candidateRef == "" && cached == "" {
		out, _, code, perr := r.localRun("git",
			[]string{"ls-remote", "--tags", "--refs", NCCLRepoURL}, nil, nil)
		if perr == nil && code == 0 {
			remoteTag = ParseLSRemoteTags(out)
		}
	}
	ncclRef, rerr := ResolveSourceRef("NCCL", explicit, stateRef, candidateRef, cached, remoteTag)
	if rerr != nil {
		_, _ = fmt.Fprintln(stderr, rerr.Error())
		return 1
	}
	testsRemote := ""
	if testsExplicit == "" && testsStateRef == "" && testsCandidateRef == "" {
		out, _, code, perr := r.localRun("git",
			[]string{"ls-remote", "--tags", "--refs", NCCLTestsRepoURL}, nil, nil)
		if perr == nil && code == 0 {
			testsRemote = ParseLSRemoteTags(out)
		}
	}
	testsRef, rerr := ResolveSourceRef("nccl-tests", testsExplicit, testsStateRef, testsCandidateRef, "", testsRemote)
	if rerr != nil {
		_, _ = fmt.Fprintln(stderr, rerr.Error())
		return 1
	}
	// Arm the build transaction so the staged directory is owned.
	tr, aerr := tx.Arm(tx.LogDirFor(home), os.Getenv("DGX_RUN_ID"))
	if aerr != nil {
		_, _ = fmt.Fprintln(stderr, aerr.Error())
		return 1
	}
	if !flags.NoTest {
		if _, err := prepareNCCLTopology(r, home, stdout); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if serr, code, perr := r.sudoValidate(); perr != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	w := &printer{w: stdout}
	w.Printf("Installing build dependencies\n")
	if _, _, _, perr := r.localRun("sudo", []string{"apt-get", "update", "-qq"}, nil, nil); perr != nil {
		// Oracle tolerates update failure (|| true).
		_, _ = fmt.Fprintln(stderr, perr.Error())
	}
	if _, serr, code, perr := r.localRun("sudo", []string{"apt-get", "install", "-y", "-qq", "build-essential", "git", "libopenmpi-dev", "openmpi-bin"}, nil, nil); perr != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		if perr != nil {
			_, _ = fmt.Fprintln(stderr, perr.Error())
		}
		return 1
	}
	// Read-only persistence sw-check: GPU persistence rows via the runner seam.
	if _, perr := QueryPersistence(r); perr != nil {
		_, _ = fmt.Fprintln(stderr, perr.Error())
		return 1
	}
	home2 := home
	_ = home2
	staged, serr := stageBuild(r, tr, home, ncclRef, testsRef, stdout, stderr)
	if serr != nil {
		_, _ = fmt.Fprintln(stderr, serr.Error())
		return 1
	}
	w.Printf("NCCL build %s staged and verified on all participating nodes.\n", staged)
	if flags.NoTest {
		w.Printf("Run test-nccl to evaluate this candidate.\n")
		return 0
	}
	w.Printf("Chained test-nccl plan ready.\n")
	// Chain to test-nccl for this candidate when dispatch has armed; the
	// current transaction is released so the chained call arms its own.
	if CommitRun(tr, stderr) != 0 {
		return 1
	}
	tr.Release()
	peerStaged = make(map[string]string)
	peerPrepared = make(map[string]bool)
	return benchNCCL(r, "test-nccl", []string{"--candidate-build", staged}, stdout, stderr)
}

// stageBuild stages NCCL and nccl-tests at the resolved refs, seals the
// manifest, and publishes the candidate state.
//
// Args: r is the host seam; tr is the armed transaction; home is $HOME;
// ncclRef and testsRef are the selected refs; stdout and stderr receive
// output.
//
// Returns: the staged build id, or an error naming the failure.
func stageBuild(r runner, tr *tx.Tx, home, ncclRef, testsRef string, stdout, stderr io.Writer) (string, error) {
	cudaHome := NCCLCUDAHomeFromProbe()
	if cudaHome == "" {
		cudaHome = NCCLCUDAHomeDefault
	}
	mpiHome := ""
	if out, _, code, perr := r.localRun("dpkg", []string{"-L", "libopenmpi-dev"}, nil, nil); perr != nil || code != 0 {
		return "", fmt.Errorf("nccl: stage: dpkg -L libopenmpi-dev (exit %d): %w", code, perr)
	} else {
		mh, merr := ParseMPIHome(out)
		if merr != nil {
			return "", merr
		}
		mpiHome = mh
	}
	jobs := 1
	if out, _, code, perr := r.localRun("nproc", nil, nil, nil); perr == nil && code == 0 {
		if v, verr := strconv.Atoi(strings.TrimSpace(out)); verr == nil && v > 0 {
			jobs = v
		}
	}
	store := filepath.Join(home, ".local", "share", "spark-pair-nccl")
	root := filepath.Join(store, "builds", tr.RunID)
	if _, err := os.Lstat(root); !os.IsNotExist(err) {
		return "", fmt.Errorf("nccl: stage: unsafe or occupied staging path: %s", root)
	}
	if err := tr.Journal("nccl_discard_stage", tr.RunID); err != nil {
		return "", fmt.Errorf("nccl: stage: journal: %w", err)
	}
	if err := os.MkdirAll(filepath.Join(store, "builds"), 0o700); err != nil {
		return "", fmt.Errorf("nccl: stage: mkdir builds: %w", err)
	}
	if err := os.Mkdir(root, 0o700); err != nil {
		return "", fmt.Errorf("nccl: stage: mkdir %s: %w", root, err)
	}
	if err := atomic.Publish(filepath.Join(root, ".spark-owner"), []byte(nccl.BuildOwnerPrefix+tr.RunID+"\n"), ""); err != nil {
		return "", fmt.Errorf("nccl: stage: owner: %w", err)
	}
	ncclSource, testsSource, _, err := SelectBuildPaths(tr.RunID, home)
	if err != nil {
		return "", err
	}
	_ = os.MkdirAll(ncclSource, 0o755)
	_ = os.MkdirAll(testsSource, 0o755)
	w := &printer{w: stdout}
	w.Printf("%s", BuildBanner(ncclRef, testsRef))
	_ = stderr
	for _, step := range CloneSteps(ncclRef, testsRef, ncclSource, testsSource) {
		if _, serr, code, perr := r.localRun(step.Command, step.Args, nil, nil); perr != nil || code != 0 {
			return "", fmt.Errorf("nccl: stage: %s %v (exit %d): %s %w", step.Command, step.Args, code, serr, perr)
		}
	}
	if err := os.WriteFile(filepath.Join(ncclSource, ".spark-ref"), []byte(ncclRef+"\n"), 0o644); err != nil {
		return "", fmt.Errorf("nccl: stage: .spark-ref: %w", err)
	}
	if err := os.WriteFile(filepath.Join(testsSource, ".spark-ref"), []byte(testsRef+"\n"), 0o644); err != nil {
		return "", fmt.Errorf("nccl: stage: .spark-ref: %w", err)
	}
	steps, err := BuildSteps(ncclSource, testsSource, cudaHome, mpiHome, jobs)
	if err != nil {
		return "", err
	}
	for _, step := range steps {
		if _, serr, code, perr := r.localRun(step.Command, step.Args, nil, nil); perr != nil || code != 0 {
			return "", fmt.Errorf("nccl: stage: %s %v (exit %d): %s %w", step.Command, step.Args, code, serr, perr)
		}
	}
	digest, err := sealBuild(r, tr.RunID, root, ncclSource, testsSource, ncclRef, testsRef)
	if err != nil {
		return "", err
	}
	ledger, lerr := ledgerFromPath(statePath())
	if lerr != nil {
		return "", lerr
	}
	activeID, err := ReadActiveBuildID(ledger)
	if err != nil {
		return "", err
	}
	// Reuse an identical existing build when identity matches.
	identity, err := buildIdentity(home, tr.RunID)
	if err != nil {
		return "", err
	}
	staged := tr.RunID
	candidate, _ := ledger.Get("nccl_candidate_build")
	for _, existing := range []string{activeID, candidate} {
		if !ncclBuildIDPattern.MatchString(existing) {
			continue
		}
		prior, err := buildIdentity(home, existing)
		if err != nil || prior != identity {
			continue
		}
		if _, err := verifyNCCLArtifacts(r, home, existing, ledger, true); err != nil {
			continue
		}
		if err := ncclDiscardStage(tr.RunID); err != nil {
			return "", err
		}
		staged = existing
		w.Printf("Reusing identical verified NCCL build %s\n", existing)
		break
	}
	updates := CandidateStateUpdates(activeID, staged, digest, ncclRef, testsRef)
	// Peers must verify the staged build before the candidate is
	// published locally; a peer failure leaves the previous selection.
	if err := stageToPeers(r, tr, home, staged, updates, stdout, stderr); err != nil {
		return "", err
	}
	if _, err := snapshotDirAware(r, tr, statePath(), false); err != nil {
		return "", err
	}
	for _, u := range updates {
		if err := ledger.Set(u.Key, u.Value); err != nil {
			return "", err
		}
	}
	if err := ledger.Publish(""); err != nil {
		return "", fmt.Errorf("nccl: stage: publish state: %w", err)
	}
	return staged, nil
}
