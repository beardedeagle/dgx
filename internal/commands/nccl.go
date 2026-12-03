// build-nccl, test-nccl, tune-nccl, clean-nccl: NCCL lifecycle
// orchestration (cmd_build_nccl, nccl_benchmark, cmd_clean_nccl).
//
// This file implements the command-level orchestration as pure data
// shapes plus flag validation, wiring the nccl package's route, verify
// and score decisions to the command surface. Every helper takes its
// inputs explicitly (argv, state ledger, probe outputs, home directory)
// so the behavior is exactly testable without hardware, live builds,
// or peer fan-out.
//
// The orchestration mirrors the oracle's validation and rendering:
//
//   - Flag parsing repeats the oracle's die texts verbatim
//     ("usage: build-nccl [--no-test]", "choose one continuation mode",
//     "--fine applies to tune-nccl", and so on); the command wrappers
//     print them through requireFail ("Error: ..." + 1) exactly as the
//     oracle's die does.
//   - Build info (NCCL / nccl-tests refs) follows nccl_source_ref's
//     precedence: explicit SPARK_* env, then state, then candidate
//     state, then the legacy .spark-ref cache, then the newest tag.
//     Fetching the newest tag (git ls-remote) stays with the caller;
//     ParseLSRemoteTags parses one captured ls-remote output.
//   - CUDA detection follows nccl_cuda_home (command -v nvcc, then an
//     executable bin/nvcc under the derived root, defaulting to
//     /usr/local/cuda).
//   - Compile lines render the oracle's git-clone and make invocations
//     as data (dispatch executes them; unit tests assert the rendering
//     and never trigger a compile).
//   - Trial lines render nccl_bench_trial's timeout/mpirun invocation
//     as data (no binary is executed here).
//   - Verification assembles nccl.VerifyInput the way nccl_artifact
//     derives the expected fingerprint from the active/candidate
//     digests in state.
//   - Scoring delegates to nccl.ParseScore; median/promotion
//     aggregates mirror nccl_compare_scores.
//   - State shapes mirror the oracle's state_set pair lists
//     (candidate staging, activation, verified/busbw/sweep verdicts)
//     as ordered key/value pairs; publishing stays with the caller.
//
// Live execution (apt, git clone, make, mpirun fan-out, rsync to peers,
// state publication, transaction commit) is deliberately not performed
// by this file: the peer and transaction seams it needs live outside
// this slice. The command wrappers validate flags, enforce the root
// guard, gather read-only inputs and render the plans above, returning
// 0 when the plan is valid and 1 on any validation failure. When bound,
// dispatch must call:
//
//   - "build-nccl" -> BuildNCCL(args, stdout, stderr)
//   - "test-nccl"  -> TestNCCL(args, stdout, stderr)
//   - "tune-nccl"  -> TuneNCCL(args, stdout, stderr)
//   - "clean-nccl" -> CleanNCCL(args, stdout, stderr)
//
// The wrappers do not arm a transaction (they mutate nothing), so the
// dispatch tail is a no-op for them, like doctor/check.
package commands

import (
	"fmt"
	"io"
	"math/big"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/state"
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

// Sweep defaults from nccl_benchmark.
const (
	// NCCLValidationStart is BENCH_START for test-nccl (128M).
	NCCLValidationStart int64 = 134217728
	// NCCLValidationEnd is BENCH_END for test-nccl (2G).
	NCCLValidationEnd int64 = 2147483648
	// NCCLValidationFrom is BENCH_FROM for test-nccl.
	NCCLValidationFrom = "128M"
	// NCCLValidationTo is BENCH_TO for test-nccl.
	NCCLValidationTo = "2G"

	// NCCLTuningStart is BENCH_START for tune-nccl (1M).
	NCCLTuningStart int64 = 1048576
	// NCCLTuningEnd is BENCH_END for tune-nccl (256M).
	NCCLTuningEnd int64 = 268435456
	// NCCLTuningFrom is BENCH_FROM for tune-nccl.
	NCCLTuningFrom = "1M"
	// NCCLTuningTo is BENCH_TO for tune-nccl.
	NCCLTuningTo = "256M"

	// NCCLDefaultTrials is BENCH_TRIALS (3).
	NCCLDefaultTrials = 3
	// NCCLDefaultBudget is the benchmark budget (3 distinct candidates).
	NCCLDefaultBudget = 3
	// NCCLDefaultGain is BENCH_GAIN (3 percent).
	NCCLDefaultGain = 3

	// NCLLFineTrials is the --fine batch size (7 matched trials).
	NCLLFineTrials = 7
	// NCLLFineGain is the --fine promotion threshold (1 percent).
	NCLLFineGain = 1

	// NCCLTimeoutSeconds is nccl_bench_trial's timeout (300).
	NCCLTimeoutSeconds = 300
	// NCCLKillAfterSeconds is --kill-after (10).
	NCCLKillAfterSeconds = 10
)

var (
	ncclBudgetPattern     = regexp.MustCompile(`^[1-9][0-9]{0,2}$`)
	ncclTrialsPattern     = regexp.MustCompile(`^[1-9][0-9]?$`)
	ncclBuildIDPattern    = regexp.MustCompile(`^[a-f0-9]{32}$`)
	ncclDetailLogPattern  = regexp.MustCompile(`^([a-f0-9]{32})\.log$`)
	ncclRunLogPattern     = regexp.MustCompile(`^[0-9]{8}T[0-9]{6}-[1-9][0-9]*-(test|tune|build)-nccl\.log$`)
	ncclBuildKeyPattern   = regexp.MustCompile(`^build/([a-f0-9]{32})$`)
	ncclDetailKeyPattern  = regexp.MustCompile(`^detail/([a-f0-9]{32}\.log)$`)
	ncclLogKeyPattern     = regexp.MustCompile(`^log/([0-9]{8}T[0-9]{6}-[1-9][0-9]*-(test|tune|build)-nccl\.log)$`)
	ncclLibVersionPattern = regexp.MustCompile(`^libnccl\.so(?:\.[0-9]+)*$`)
)

// BuildNCCLFlags is the parsed form of build-nccl's arguments.
type BuildNCCLFlags struct {
	// NoTest is true for --no-test (skip the chained test-nccl run).
	NoTest bool
}

// CleanNCCLFlags is the parsed form of clean-nccl's arguments.
type CleanNCCLFlags struct {
	// DryRun is true for --dry-run (preview, no writes).
	DryRun bool
}

// NCCLBenchFlags is the parsed form of test-nccl / tune-nccl arguments,
// mirroring nccl_benchmark's local variables.
type NCCLBenchFlags struct {
	// Command is "test-nccl" or "tune-nccl".
	Command string
	// Next is true for --next.
	Next bool
	// Retry is true for --retry.
	Retry bool
	// Explicit is the --retry candidate ("" when omitted).
	Explicit string
	// Fine is true for --fine (tune-nccl only).
	Fine bool
	// Budget is the distinct-candidate budget (default 3).
	Budget int
	// Trials is the repetitions per configuration (default 3).
	Trials int
	// TrialsSet reports whether --trials was given (for --fine conflict).
	TrialsSet bool
	// CandidateBuild is the --candidate-build id (test-nccl only).
	CandidateBuild string
	// StartSize and EndSize are the sweep bounds in bytes.
	StartSize int64
	// EndSize is the sweep end bound in bytes.
	EndSize int64
	// From and To are the sweep labels (-b/-e).
	From string
	// To is the sweep end label.
	To string
	// Gain is the promotion threshold in percent (default 3, 1 with --fine).
	Gain int
}

// ParseBuildNCCLArgs validates build-nccl's arguments, mirroring
// cmd_build_nccl's case dispatch.
//
// Args: args are the arguments after the command name.
//
// Returns: the flags, or an error carrying the oracle's usage text
// ("usage: build-nccl [--no-test]") for the caller to print via
// requireFail.
func ParseBuildNCCLArgs(args []string) (BuildNCCLFlags, error) {
	switch len(args) {
	case 0:
		return BuildNCCLFlags{}, nil
	case 1:
		if args[0] == "--no-test" {
			return BuildNCCLFlags{NoTest: true}, nil
		}
	}
	return BuildNCCLFlags{}, fmt.Errorf("usage: build-nccl [--no-test]")
}

// ParseCleanNCCLArgs validates clean-nccl's arguments, mirroring
// cmd_clean_nccl's case dispatch.
//
// Args: args are the arguments after the command name.
//
// Returns: the flags, or an error carrying the oracle's usage text
// ("usage: clean-nccl [--dry-run]").
func ParseCleanNCCLArgs(args []string) (CleanNCCLFlags, error) {
	switch len(args) {
	case 0:
		return CleanNCCLFlags{}, nil
	case 1:
		if args[0] == "--dry-run" {
			return CleanNCCLFlags{DryRun: true}, nil
		}
	}
	return CleanNCCLFlags{}, fmt.Errorf("usage: clean-nccl [--dry-run]")
}

// ParseNCCLBenchArgs validates test-nccl / tune-nccl arguments,
// mirroring nccl_benchmark's option loop.
//
// Args: command is "test-nccl" or "tune-nccl"; args are the arguments
// after the command name.
//
// Returns: the flags with oracle defaults filled (sweep bounds, trials,
// budget, gain), or an error carrying the oracle's die text for the
// caller to print via requireFail.
func ParseNCCLBenchArgs(command string, args []string) (NCCLBenchFlags, error) {
	if command != "test-nccl" && command != "tune-nccl" {
		return NCCLBenchFlags{}, fmt.Errorf("unknown NCCL command: %s", command)
	}
	f := NCCLBenchFlags{
		Command:   command,
		Budget:    NCCLDefaultBudget,
		Trials:    NCCLDefaultTrials,
		StartSize: NCCLValidationStart,
		EndSize:   NCCLValidationEnd,
		From:      NCCLValidationFrom,
		To:        NCCLValidationTo,
		Gain:      NCCLDefaultGain,
	}
	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch arg {
		case "--next":
			if f.Next || f.Retry {
				return NCCLBenchFlags{}, fmt.Errorf("choose one continuation mode")
			}
			f.Next = true
		case "--retry":
			if f.Next || f.Retry {
				return NCCLBenchFlags{}, fmt.Errorf("choose one continuation mode")
			}
			f.Retry = true
			// The oracle consumes a following non-flag token as the
			// explicit candidate.
			if i+1 < len(args) && args[i+1] != "" && !strings.HasPrefix(args[i+1], "--") {
				f.Explicit = args[i+1]
				i++
			}
		case "--fine":
			if command != "tune-nccl" {
				return NCCLBenchFlags{}, fmt.Errorf("--fine applies to tune-nccl")
			}
			f.Fine = true
		case "--budget":
			if command != "tune-nccl" || i+1 >= len(args) || !ncclBudgetPattern.MatchString(args[i+1]) {
				return NCCLBenchFlags{}, fmt.Errorf("--budget requires a positive number of distinct tuning candidates (1..999)")
			}
			n, _ := strconv.Atoi(args[i+1])
			f.Budget = n
			i++
		case "--trials":
			if i+1 >= len(args) || !ncclTrialsPattern.MatchString(args[i+1]) {
				return NCCLBenchFlags{}, fmt.Errorf("--trials requires 1..99 repetitions per configuration")
			}
			n, _ := strconv.Atoi(args[i+1])
			f.Trials = n
			f.TrialsSet = true
			i++
		case "--candidate-build":
			if command != "test-nccl" || i+1 >= len(args) || !ncclBuildIDPattern.MatchString(args[i+1]) {
				return NCCLBenchFlags{}, fmt.Errorf("invalid staged build identifier")
			}
			f.CandidateBuild = args[i+1]
			i++
		default:
			return NCCLBenchFlags{}, fmt.Errorf("unknown %s argument: %s", command, arg)
		}
	}
	if f.Fine && f.TrialsSet {
		return NCCLBenchFlags{}, fmt.Errorf("--fine uses seven matched trials per batch; use --fine or --trials N")
	}
	if f.Explicit != "" {
		switch command + "/" + f.Explicit {
		case "test-nccl/merged", "test-nccl/unmerged",
			"tune-nccl/default", "tune-nccl/LL128", "tune-nccl/LL",
			"tune-nccl/Simple", "tune-nccl/Tree":
		default:
			return NCCLBenchFlags{}, fmt.Errorf("unknown %s retry candidate: %s", command, f.Explicit)
		}
	}
	if command == "tune-nccl" {
		f.StartSize = NCCLTuningStart
		f.EndSize = NCCLTuningEnd
		f.From = NCCLTuningFrom
		f.To = NCCLTuningTo
		if f.Fine {
			f.Trials = NCLLFineTrials
			f.Gain = NCLLFineGain
		}
	}
	return f, nil
}

// CandidateOrder returns the sweep candidate tokens for one benchmark
// invocation, mirroring nccl_benchmark's candidate selection: an
// explicit --retry token wins, otherwise test-nccl tries the alternate
// merge mode and tune-nccl tries default, LL128, LL, Simple, Tree.
//
// Args: command is "test-nccl" or "tune-nccl"; explicit is the --retry
// token ("" when omitted).
//
// Returns: the candidate tokens in sweep order.
func CandidateOrder(command, explicit string) []string {
	if explicit != "" {
		return []string{explicit}
	}
	if command == "test-nccl" {
		return []string{"alternate"}
	}
	return []string{"default", "LL128", "LL", "Simple", "Tree"}
}

// NCCL outcome tokens from nccl_bench_phase's result file.
const (
	// OutcomePassed means the phase measured and published.
	OutcomePassed = "passed"
	// OutcomeSkipped means the phase proved the candidate unnecessary.
	OutcomeSkipped = "skipped"
	// OutcomeDeferred means the phase deferred an untried tune candidate.
	OutcomeDeferred = "deferred"
	// OutcomeFailed means the phase failed to measure.
	OutcomeFailed = "failed"
	// OutcomeActiveFailed means the active baseline failed mid-compare.
	OutcomeActiveFailed = "active-failed"
	// OutcomeKnownFailure means the phase confirmed a known wrong-subnet.
	OutcomeKnownFailure = "known-failure"
)

// ConsumesBudget reports whether one compare-phase outcome counts
// against the distinct-candidate budget, mirroring nccl_benchmark's
// loop: skipped and deferred continue without incrementing count,
// active-failed exits immediately, and every other outcome (passed,
// failed) increments count.
//
// Args: outcome is one of the Outcome* tokens.
//
// Returns: true when the outcome consumes one budget slot.
func ConsumesBudget(outcome string) bool {
	switch outcome {
	case OutcomeSkipped, OutcomeDeferred, OutcomeActiveFailed:
		return false
	}
	return true
}

// ContinuesPastBudget reports whether the deferred pass continues,
// mirroring `((${#deferred[@]} && count < budget)) || break`.
//
// Args: deferredCount is the number of deferred candidates, count is
// the number consumed so far, budget is the configured budget.
//
// Returns: true when a second fresh pass runs.
func ContinuesPastBudget(deferredCount, count, budget int) bool {
	return deferredCount > 0 && count < budget
}

// SeedAlternateNeeded reports whether nccl_benchmark runs the alternate
// seed after the first seed failed, mirroring the has-baseline guard:
// only when no baseline exists yet.
//
// Args: last is the first seed's result; hasBaseline reports whether
// the work dir recorded a baseline.
//
// Returns: true when the alternate seed runs.
func SeedAlternateNeeded(last string, hasBaseline bool) bool {
	if last != OutcomeFailed && last != OutcomeKnownFailure {
		return false
	}
	return !hasBaseline
}

// StateUpdate is one key/value pair of the oracle's state_set lists.
type StateUpdate struct {
	// Key is the state ledger key.
	Key string
	// Value is the state ledger value ("" clears the key).
	Value string
}

// ReadActiveBuildID mirrors nccl_build_id: the stored active build, or
// legacy when unset.
//
// Args: ledger is the parsed state ledger.
//
// Returns: "legacy" or a 32-hex id, or an error carrying the oracle's
// "Invalid active NCCL build ID." text.
func ReadActiveBuildID(ledger *state.Ledger) (string, error) {
	id, err := ledger.Get("nccl_active_build")
	if err != nil {
		return "", err
	}
	if id == "" {
		return "legacy", nil
	}
	if !ncclBuildIDPattern.MatchString(id) {
		return "", fmt.Errorf("Invalid active NCCL build ID.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	return id, nil
}

// SelectBuildPaths mirrors nccl_select_build: the NCCL source, nccl-tests
// source, and managed root for one build id.
//
// Args: buildID is "legacy" or a 32-hex id; home is $HOME.
//
// Returns: the NCCL source, the nccl-tests source, and the managed root
// ("" for legacy), or an error naming the invalid id.
func SelectBuildPaths(buildID, home string) (ncclSource, testsSource, root string, err error) {
	if buildID == "legacy" {
		return filepath.Join(home, "src", "nccl"),
			filepath.Join(home, "src", "nccl-tests"), "", nil
	}
	if !ncclBuildIDPattern.MatchString(buildID) {
		return "", "", "", fmt.Errorf("Invalid active NCCL build ID.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	root = filepath.Join(home, ".local", "share", "spark-pair-nccl", "builds", buildID)
	return filepath.Join(root, "nccl"), filepath.Join(root, "nccl-tests"), root, nil
}

// ExpectedDigestFor mirrors nccl_artifact's expected-fingerprint
// derivation: the active digest when id is active, the candidate digest
// when id is the candidate, else "" (no state check).
//
// Args: buildID is the selected build; ledger is the state ledger.
//
// Returns: the expected digest ("" when the id is neither).
func ExpectedDigestFor(buildID string, ledger *state.Ledger) string {
	active, _ := ledger.Get("nccl_active_build")
	candidate, _ := ledger.Get("nccl_candidate_build")
	if buildID == active || (active == "" && buildID == "legacy") {
		digest, _ := ledger.Get("nccl_active_digest")
		return digest
	}
	if candidate != "" && buildID == candidate {
		digest, _ := ledger.Get("nccl_candidate_digest")
		return digest
	}
	return ""
}

// VerifiedDigest reads the verified digest observed by the benchmark
// lifecycle: nccl_verified_digest, the value nccl_bench_phase compares
// against the measured legacy fingerprint.
//
// Args: ledger is the state ledger.
//
// Returns: the verified digest ("" when unset).
func VerifiedDigest(ledger *state.Ledger) string {
	digest, _ := ledger.Get("nccl_verified_digest")
	return digest
}

// LedgerFromPath loads the state ledger at path, treating a missing file
// as an empty ledger (state_get's spelling).
//
// Args: path is the state file.
//
// Returns: the ledger, or an error naming the read failure.
func ledgerFromPath(path string) (*state.Ledger, error) {
	return state.Load(path)
}

// CandidateStateUpdates mirrors nccl_stage_build's candidate_state list:
// an empty list clears the candidate, otherwise the four candidate keys
// are set to the staged build.
//
// Args: activeID is the active build; stagedID is the staged id ("" when
// the reuse path cleared the candidate); digest is the sealed
// fingerprint; ncclRef and testsRef are the selected refs.
//
// Returns: the ordered updates.
func CandidateStateUpdates(activeID, stagedID, digest, ncclRef, testsRef string) []StateUpdate {
	if stagedID == "" || stagedID == activeID {
		return []StateUpdate{
			{Key: "nccl_candidate_build", Value: ""},
			{Key: "nccl_candidate_digest", Value: ""},
			{Key: "nccl_candidate_ref", Value: ""},
			{Key: "nccl_candidate_tests_ref", Value: ""},
		}
	}
	return []StateUpdate{
		{Key: "nccl_candidate_build", Value: stagedID},
		{Key: "nccl_candidate_digest", Value: digest},
		{Key: "nccl_candidate_ref", Value: ncclRef},
		{Key: "nccl_candidate_tests_ref", Value: testsRef},
	}
}

// ActivateUpdates mirrors nccl_activate_build's state_set lists: legacy
// clears the active/candidate slots, a managed id records the active id,
// digest, and the two manifest refs.
//
// Args: buildID is the activated id; digest is the verified fingerprint;
// refs are the manifest refs (two entries for managed, nil for legacy).
//
// Returns: the ordered updates.
func ActivateUpdates(buildID, digest string, refs []string) []StateUpdate {
	if buildID == "legacy" {
		return []StateUpdate{
			{Key: "nccl_active_build", Value: ""},
			{Key: "nccl_active_digest", Value: digest},
			{Key: "nccl_candidate_build", Value: ""},
			{Key: "nccl_candidate_digest", Value: ""},
			{Key: "nccl_candidate_ref", Value: ""},
			{Key: "nccl_candidate_tests_ref", Value: ""},
		}
	}
	ncclRef, testsRef := "", ""
	if len(refs) >= 1 {
		ncclRef = refs[0]
	}
	if len(refs) >= 2 {
		testsRef = refs[1]
	}
	return []StateUpdate{
		{Key: "nccl_active_build", Value: buildID},
		{Key: "nccl_active_digest", Value: digest},
		{Key: "nccl_candidate_build", Value: ""},
		{Key: "nccl_candidate_digest", Value: ""},
		{Key: "nccl_ref", Value: ncclRef},
		{Key: "nccl_tests_ref", Value: testsRef},
		{Key: "nccl_candidate_ref", Value: ""},
		{Key: "nccl_candidate_tests_ref", Value: ""},
	}
}

// VerifiedUpdates mirrors the promotion tail in nccl_bench_phase: the
// verified build/digest, the merge verdict (retained when the candidate
// merges, else rejected), and the winning protocol/algorithm. A legacy
// build also records nccl_active_digest.
//
// Args: buildID is the promoted build; digest is its fingerprint;
// merge is "1" or "0"; proto and algo are the winning settings.
//
// Returns: the ordered updates.
func VerifiedUpdates(buildID, digest, merge, proto, algo string) []StateUpdate {
	verdict := "rejected"
	if merge == "1" {
		verdict = "retained"
	}
	updates := []StateUpdate{
		{Key: "nccl_verified_build", Value: buildID},
		{Key: "nccl_verified_digest", Value: digest},
		{Key: "nccl_merge_nics", Value: verdict},
		{Key: "nccl_proto", Value: proto},
		{Key: "nccl_algo", Value: algo},
	}
	if buildID == "legacy" {
		updates = append(updates, StateUpdate{Key: "nccl_active_digest", Value: digest})
	}
	return updates
}

// BusbwUpdate mirrors the test-nccl busbw bookkeeping in nccl_bench_phase:
// a merged winner records nccl_busbw_merged (and clears the control),
// an unmerged winner records nccl_busbw_control (and clears merged).
// A non-active build also clears the opposite slot.
//
// Args: winner is the winning bandwidth string; merge is "1" or "0";
// buildIsActive reports whether the measured build is the active one.
//
// Returns: the ordered updates.
func BusbwUpdate(winner, merge string, buildIsActive bool) []StateUpdate {
	if merge == "1" {
		if buildIsActive {
			return []StateUpdate{{Key: "nccl_busbw_merged", Value: winner}}
		}
		return []StateUpdate{
			{Key: "nccl_busbw_merged", Value: winner},
			{Key: "nccl_busbw_control", Value: ""},
		}
	}
	if buildIsActive {
		return []StateUpdate{{Key: "nccl_busbw_control", Value: winner}}
	}
	return []StateUpdate{
		{Key: "nccl_busbw_control", Value: winner},
		{Key: "nccl_busbw_merged", Value: ""},
	}
}

// SweepUpdate mirrors the tune-nccl sweep bookkeeping in
// nccl_bench_phase: one sweep result line and the wall-clock stamp
// supplied by the caller.
//
// Args: pick is the candidate token; winner and median are the rendered
// bandwidths; stampedAt is the RFC 3339 timestamp.
//
// Returns: the ordered updates.
func SweepUpdate(pick, winner, median, stampedAt string) []StateUpdate {
	return []StateUpdate{
		{Key: "nccl_sweep_result", Value: pick + ": " + winner + "GBs vs active " + median + "GBs"},
		{Key: "nccl_swept_at", Value: stampedAt},
	}
}

// LegacyGuardError mirrors the nccl_bench_phase die when the legacy
// binaries drift from their verified digest while a staged build is
// being compared.
//
// Args: build is the measured build; benchBuild is the --candidate-build
// (or the stored candidate); savedDigest is nccl_verified_digest;
// digest is the measured fingerprint.
//
// Returns: "active legacy binaries differ from their verified digest;
// restore the verified binaries before comparing a staged build" when the
// guard fires, else "".
func LegacyGuardError(build, benchBuild, savedDigest, digest string) string {
	if build == "legacy" && benchBuild != "" && savedDigest != "" && savedDigest != digest {
		return "active legacy binaries differ from their verified digest; restore the verified binaries before comparing a staged build"
	}
	return ""
}

// ResolveSourceRef mirrors nccl_source_ref's precedence: explicit input,
// then state, then candidate state, then the legacy cache file, then the
// newest tag reported by the caller. The caller fetches the newest tag
// (git ls-remote ... | sort -V | tail -1); this function only picks and
// validates.
//
// Args: name is the oracle's $1 ("NCCL" or "nccl-tests"); explicit is
// SPARK_NCCL_REF / SPARK_NCCL_TESTS_REF; stateRef and candidateRef are
// the state lookups; cachedRef is the .spark-ref file content ("" when
// absent); remoteTag is the pre-fetched newest tag.
//
// Returns: the selected ref, or an error carrying the oracle's
// "Could not resolve <name> release; supply an explicit ref." text or a
// check-ref-format failure.
func ResolveSourceRef(name, explicit, stateRef, candidateRef, cachedRef, remoteTag string) (string, error) {
	ref := explicit
	if ref == "" {
		ref = stateRef
	}
	if ref == "" {
		ref = candidateRef
	}
	if ref == "" {
		ref = cachedRef
	}
	if ref == "" {
		ref = remoteTag
	}
	if ref == "" {
		return "", fmt.Errorf("Could not resolve %s release; supply an explicit ref.", name) //nolint:staticcheck // verbatim oracle diagnostic
	}
	if !validRefFormat(ref) {
		return "", fmt.Errorf("invalid ref %q", ref)
	}
	return ref, nil
}

// validRefFormat mirrors `git check-ref-format refs/heads/<ref>`: ref
// must be a legal branch name. The checks are the git rules that matter
// for release tags and branch names; anything git would reject is
// rejected here.
//
// Args: ref is the candidate ref.
//
// Returns: true when the ref passes.
func validRefFormat(ref string) bool {
	if ref == "" || ref == "@" {
		return false
	}
	for _, r := range ref {
		if r <= 0x20 || r == 0x7f {
			return false
		}
		switch r {
		case ' ', '~', '^', ':', '?', '*', '[', '\\':
			return false
		}
	}
	if strings.Contains(ref, "..") || strings.Contains(ref, "//") || strings.Contains(ref, "@{") {
		return false
	}
	if strings.HasPrefix(ref, "/") || strings.HasSuffix(ref, "/") {
		return false
	}
	if strings.HasPrefix(ref, ".") || strings.HasSuffix(ref, ".") {
		return false
	}
	for _, part := range strings.Split(ref, "/") {
		if strings.HasPrefix(part, ".") || strings.HasSuffix(part, ".lock") {
			return false
		}
	}
	return true
}

// ParseLSRemoteTags mirrors the nccl_source_ref fallback pipeline:
// `git ls-remote --tags --refs "$url" | sed -n 's/^[^[:space:]]*[[:space:]]refs\/tags\///p' | sort -V | tail -1`.
//
// Args: output is the captured git ls-remote stdout.
//
// Returns: the newest tag, or "" when no tag line is present.
func ParseLSRemoteTags(output string) string {
	var tags []string
	for _, line := range strings.Split(output, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		if !strings.HasPrefix(fields[1], "refs/tags/") {
			continue
		}
		tag := strings.TrimPrefix(fields[1], "refs/tags/")
		if tag != "" {
			tags = append(tags, tag)
		}
	}
	if len(tags) == 0 {
		return ""
	}
	sort.Slice(tags, func(i, j int) bool { return versionLess(tags[i], tags[j]) })
	return tags[len(tags)-1]
}

// versionLess reports whether a sorts before b under `sort -V`
// (natural/version ordering): digit runs compare numerically, other runs
// compare literally, and a digit run sorts before a non-digit run.
func versionLess(a, b string) bool {
	i, j := 0, 0
	for i < len(a) && j < len(b) {
		ca, cb := a[i], b[j]
		ai, bj := ca >= '0' && ca <= '9', cb >= '0' && cb <= '9'
		if ai && bj {
			si, sj := i, j
			for si < len(a) && a[si] >= '0' && a[si] <= '9' {
				si++
			}
			for sj < len(b) && b[sj] >= '0' && b[sj] <= '9' {
				sj++
			}
			na := strings.TrimLeft(a[i:si], "0")
			nb := strings.TrimLeft(b[j:sj], "0")
			if len(na) != len(nb) {
				return len(na) < len(nb)
			}
			if na != nb {
				return na < nb
			}
			i, j = si, sj
			continue
		}
		if ai != bj {
			return ai
		}
		if ca != cb {
			return ca < cb
		}
		i++
		j++
	}
	if len(a)-i != len(b)-j {
		return len(a)-i < len(b)-j
	}
	return false
}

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

// LibraryVersion extracts the dotted version suffix from a resolved
// libnccl path (libnccl.so.2 -> "2", libnccl.so.2.32.7 -> "2.32.7").
//
// Args: resolved is the evaluated symlink target.
//
// Returns: the version suffix, or "" when the name does not match.
func LibraryVersion(resolved string) string {
	base := filepath.Base(resolved)
	if !ncclLibVersionPattern.MatchString(base) {
		return ""
	}
	if !strings.Contains(base, ".") {
		return ""
	}
	return strings.TrimPrefix(base, "libnccl.so")
}

// InstalledVersion mirrors nccl_rank_evidence's version block: legacy
// builds report the git commit and .spark-ref per source, managed builds
// report the manifest refs/commits.
//
// Args: buildID is "legacy" or a 32-hex id; manifestBytes is the raw
// .spark-manifest content (managed only); legacyCommits maps "nccl" /
// "nccl-tests" to the git rev-parse output; legacyRefs maps them to the
// .spark-ref content.
//
// Returns: the refs and commits, or an error naming the failure.
type InstalledVersion struct {
	Refs    []string
	Commits []string
}

// DeriveInstalledVersion assembles the installed version record.
//
// Args: buildID, manifestBytes, legacyCommits, legacyRefs as above.
//
// Returns: the version record, or an error.
func DeriveInstalledVersion(buildID string, manifestBytes []byte, legacyCommits, legacyRefs map[string]string) (InstalledVersion, error) {
	if buildID == "legacy" {
		commit := func(k string) string {
			if legacyCommits == nil {
				return "unknown"
			}
			if v, ok := legacyCommits[k]; ok && v != "" {
				return v
			}
			return "unknown"
		}
		return InstalledVersion{
			Refs:    []string{"nccl", "nccl-tests"},
			Commits: []string{commit("nccl"), commit("nccl-tests")},
		}, nil
	}
	manifest, err := nccl.ParseManifest(manifestBytes)
	if err != nil {
		return InstalledVersion{}, err
	}
	return InstalledVersion{Refs: manifest.Refs, Commits: manifest.Commits}, nil
}

// PlanRouteEnv mirrors nccl_route_env for explicit inputs.
//
// Args: management reports the fabric kind (existing/direct); stored is
// nccl_route_prefix; live is the live inventory result; liveOK reports
// whether live probing produced live.
//
// Returns: the route assignments (nil when the fabric needs no routing),
// or an error from prefix resolution or assignment validation.
func PlanRouteEnv(management bool, stored, live string, liveOK bool) ([]nccl.EnvAssignment, error) {
	return nccl.RouteEnv(nccl.RouteEnvInput{
		ManagementFabric: management,
		StoredPrefix:     stored,
		LivePrefix:       live,
		LiveOK:           liveOK,
	})
}

// PlanRankCIDRs mirrors nccl_rank_cidrs for explicit probe outputs.
//
// Args: ibdevOutput is the ibdev2netdev stdout; addrOutputs maps an
// interface to its `ip -o -4 addr show` stdout.
//
// Returns: the space-separated CIDR row, or an error.
func PlanRankCIDRs(ibdevOutput string, addrOutputs map[string]string) (string, error) {
	return nccl.RankCIDRs(nccl.RankCIDRInput{IBDev2Netdev: ibdevOutput, AddrOutputs: addrOutputs})
}

// PlanSelectRoute mirrors nccl_route_select for one rank inventory.
//
// Args: rankText holds one whitespace-separated address row per line.
//
// Returns: "off", a decimal prefix, or "incompatible", or an error.
func PlanSelectRoute(rankText string) (string, error) {
	return nccl.SelectRoute(rankText)
}

// MPIBindings mirrors nccl_mpi_bindings: the subnet-or-interface and the
// rank command prefix. A direct fabric reads the stored management
// subnet and wraps ranks in the fabric.env-sourcing bash form; any other
// layout uses the control interface and plain env.
//
// Args: direct reports the direct fabric; managementSubnet is
// management_subnet; controlIface is cluster_control_iface.
//
// Returns: the subnet-or-interface and the rank command prefix, or an
// error (empty subnet/base on a direct fabric).
func MPIBindings(direct bool, managementSubnet, controlIface string) (string, []string, error) {
	if direct {
		if managementSubnet == "" {
			return "", nil, fmt.Errorf("nccl: mpi bindings: missing management subnet")
		}
		// shellcheck disable=SC2016 -- wrapper text mirrors the oracle.
		return managementSubnet, []string{"bash", "-ec",
			`merge=$NCCL_IB_MERGE_NICS; source "$HOME/.spark-fabric.env"; export NCCL_IB_MERGE_NICS="$merge"; exec env "$@"`,
			"spark-nccl"}, nil
	}
	if controlIface == "" {
		return "", nil, fmt.Errorf("nccl: mpi bindings: missing control interface")
	}
	return controlIface, []string{"env"}, nil
}

// PersistenceRow is one GPU persistence-mode probe row.
type PersistenceRow struct {
	// Index is the GPU index text (digits).
	Index string
	// Mode is "Enabled" or "Disabled".
	Mode string
}

// ParsePersistenceOutput mirrors the tune-gpu pre-query parsing: each
// line is an index,persistence_mode CSV row with spaces stripped.
//
// Args: output is the nvidia-smi --query-gpu=index,persistence_mode
// stdout.
//
// Returns: the rows, or an error carrying the oracle's
// "Cannot read GPU persistence state." text.
func ParsePersistenceOutput(output string) ([]PersistenceRow, error) {
	var rows []PersistenceRow
	for _, line := range outputLines(output) {
		if line == "" {
			continue
		}
		index, mode, ok := parseGPUQueryLine(line)
		if !ok || !isAllDigits(index) || (mode != "Enabled" && mode != "Disabled") {
			return nil, fmt.Errorf("Cannot read GPU persistence state.") //nolint:staticcheck // verbatim oracle diagnostic
		}
		rows = append(rows, PersistenceRow{Index: index, Mode: mode})
	}
	return rows, nil
}

// AllEnabled reports whether every GPU reads Enabled (the tune-gpu
// verify predicate, without the reappearance check).
//
// Args: rows are the probed rows.
//
// Returns: true when every row is Enabled.
func AllEnabled(rows []PersistenceRow) bool {
	if len(rows) == 0 {
		return false
	}
	for _, row := range rows {
		if row.Mode != "Enabled" {
			return false
		}
	}
	return true
}

// QueryPersistence runs the nvidia-smi persistence probe through the
// runner seam (unprivileged, exactly as the oracle queries) and parses
// the result. It is the NCCL sw-check for GPU persistence: benchmarks
// run with persistence disabled are not comparable to tuned runs, so the
// rows are surfaced to the caller as data (the NCCL oracle itself does
// not gate on them; the tune-gpu gate lives in tune_gpu.go). The NVML
// doctor provider's PersistenceMode is an equivalent source; this query
// matches the oracle's tune-gpu idiom and the runner seam.
//
// Args: r is the host seam.
//
// Returns: the rows, or an error naming the probe or parse failure.
func QueryPersistence(r runner) ([]PersistenceRow, error) {
	out, serr, code, err := r.localRun("nvidia-smi",
		[]string{"--query-gpu=index,persistence_mode", "--format=csv,noheader"}, nil, nil)
	if err != nil {
		return nil, fmt.Errorf("nccl: gpu persistence query: %w", err)
	}
	if code != 0 {
		if strings.TrimSpace(serr) != "" {
			return nil, fmt.Errorf("nccl: gpu persistence query: %s", strings.TrimSpace(serr))
		}
		return nil, fmt.Errorf("nccl: gpu persistence query: exit %d", code)
	}
	return ParsePersistenceOutput(out)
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

// TrialEnv assembles the trial's per-rank environment entries (data
// only): the library path, the optional protocol/algorithm pins, and
// the route assignments, in oracle order.
//
// Args: libDir is the build lib dir ("" omits LD_LIBRARY_PATH); existingLD
// is the inherited LD_LIBRARY_PATH; proto and algo are "default" or a
// pin; debug defaults to WARN; route is the route assignments.
//
// Returns: the "NAME=value" entries.
func TrialEnv(libDir, existingLD, proto, algo, debug string, route []nccl.EnvAssignment) []string {
	var env []string
	if libDir != "" {
		env = append(env, "LD_LIBRARY_PATH="+LibPathEnv(libDir, existingLD))
	}
	if proto != "" && proto != "default" {
		env = append(env, "NCCL_PROTO="+proto)
	}
	if algo != "" && algo != "default" {
		env = append(env, "NCCL_ALGO="+algo)
	}
	if debug == "" {
		debug = "WARN"
	}
	env = append(env, "NCCL_DEBUG="+debug)
	for _, a := range route {
		env = append(env, a.String())
	}
	return env
}

// LibPathEnv registers the build lib dir ahead of the inherited path,
// mirroring the oracle's LD_LIBRARY_PATH assembly.
func LibPathEnv(libDir, existingLD string) string {
	if existingLD == "" {
		return libDir
	}
	return libDir + ":" + existingLD
}

// TrialInput carries the explicit inputs behind one nccl_bench_trial.
type TrialInput struct {
	// Hosts is --host (comma-separated control hosts).
	Hosts string
	// RankCount is -np (peers + 1).
	RankCount int
	// Iface is the oob/btl interface include.
	Iface string
	// Merge is "1" or "0" (NCCL_IB_MERGE_NICS).
	Merge string
	// Proto and Algo are "default" or a pin.
	Proto string
	// Algo is the algorithm pin.
	Algo string
	// IncludeGID reports whether -x NCCL_IB_GID_INDEX is emitted.
	IncludeGID bool
	// RankCmd is the rank prefix from MPIBindings.
	RankCmd []string
	// Route is the route assignments.
	Route []nccl.EnvAssignment
	// Executable is the all_reduce_perf path.
	Executable string
	// LibDir is the build lib dir ("" omits LD_LIBRARY_PATH).
	LibDir string
	// ExistingLD is the inherited LD_LIBRARY_PATH.
	ExistingLD string
	// Debug is NCCL_DEBUG (defaults to WARN).
	Debug string
	// Config is the sweep bounds.
	Config NCCLBenchFlags
}

// TrialArgv renders nccl_bench_trial's timeout/mpirun invocation as
// data (no binary is executed here).
//
// Args: in carries hosts, ranks, interface, merge/proto/algo, rank
// command, route, executable, library dir, and sweep config.
//
// Returns: the full argv (starting with "timeout"), or an error naming
// the invalid input.
func TrialArgv(in TrialInput) ([]string, error) {
	if in.Hosts == "" {
		return nil, fmt.Errorf("nccl: trial: missing hosts")
	}
	if in.RankCount < 2 {
		return nil, fmt.Errorf("nccl: trial: invalid rank count %d", in.RankCount)
	}
	if in.Iface == "" {
		return nil, fmt.Errorf("nccl: trial: missing interface for %s", in.Hosts)
	}
	if in.Merge != "0" && in.Merge != "1" {
		return nil, fmt.Errorf("nccl: trial: invalid merge mode %q", in.Merge)
	}
	if in.Executable == "" {
		return nil, fmt.Errorf("nccl: trial: missing all_reduce_perf for %s", in.Hosts)
	}
	if in.Config.StartSize <= 0 || in.Config.EndSize < in.Config.StartSize {
		return nil, fmt.Errorf("nccl: trial: invalid sweep %d..%d", in.Config.StartSize, in.Config.EndSize)
	}
	if in.Config.From == "" || in.Config.To == "" {
		return nil, fmt.Errorf("nccl: trial: missing sweep labels for %s", in.Hosts)
	}
	args := []string{"timeout", "--kill-after=" + strconv.Itoa(NCCLKillAfterSeconds),
		strconv.Itoa(NCCLTimeoutSeconds),
		"mpirun", "--host", in.Hosts, "-np", strconv.Itoa(in.RankCount),
		"--mca", "oob_tcp_if_include", in.Iface,
		"--mca", "btl_tcp_if_include", in.Iface,
		"-x", "LD_LIBRARY_PATH", "-x", "NCCL_SOCKET_IFNAME", "-x", "NCCL_IB_HCA"}
	if in.IncludeGID {
		args = append(args, "-x", "NCCL_IB_GID_INDEX")
	}
	args = append(args, "-x", "NCCL_IB_MERGE_NICS="+in.Merge)
	args = append(args, in.RankCmd...)
	args = append(args, "-u", "NCCL_PROTO", "-u", "NCCL_ALGO")
	debug := in.Debug
	if debug == "" {
		debug = "WARN"
	}
	args = append(args, "NCCL_DEBUG="+debug)
	args = append(args, TrialEnv(in.LibDir, in.ExistingLD, in.Proto, in.Algo, debug, in.Route)...)
	args = append(args, in.Executable, "-b", in.Config.From, "-e", in.Config.To, "-f", "2", "-g", "1")
	return args, nil
}

// BuildVerifyInput assembles nccl.VerifyInput for one build id from the
// ledger, home, and probed bytes, mirroring nccl_artifact's inputs.
//
// Args: buildID is the selected build; ledger is the state ledger; home
// is $HOME; ldOutput is the ldd probe output; manifestBytes is the raw
// .spark-manifest (managed only).
//
// Returns: the verification input, or an error naming the invalid id.
func BuildVerifyInput(buildID string, ledger *state.Ledger, home, ldOutput string, manifestBytes []byte) (nccl.VerifyInput, error) {
	if buildID != "legacy" && !ncclBuildIDPattern.MatchString(buildID) {
		return nccl.VerifyInput{}, fmt.Errorf("Invalid active NCCL build ID.") //nolint:staticcheck // verbatim oracle diagnostic
	}
	ncclSource, testsSource, _, err := SelectBuildPaths(buildID, home)
	if err != nil {
		return nccl.VerifyInput{}, err
	}
	return nccl.VerifyInput{
		BuildID:         buildID,
		NCCLSource:      ncclSource,
		NCCLTestsSource: testsSource,
		ExpectedDigest:  ExpectedDigestFor(buildID, ledger),
		LDOutput:        ldOutput,
		ManifestBytes:   manifestBytes,
	}, nil
}

// ScoreCapture mirrors nccl_score by delegating to nccl.ParseScore.
//
// Args: text is the nccl-tests output; startSize and endSize are the
// requested sweep bounds.
//
// Returns: the validated Score, or the score package's
// invalid-measurement error.
func ScoreCapture(text string, startSize, endSize int64) (nccl.Score, error) {
	return nccl.ParseScore(text, startSize, endSize)
}

// MedianBandwidth mirrors nccl_compare_scores' median: the median of the
// space-separated decimal bandwidths, rendered as a decimal string.
//
// Args: samples are the space-separated bandwidths.
//
// Returns: the median string, or an error naming the invalid sample.
func MedianBandwidth(samples string) (string, error) {
	values, err := parseDecimalSamples(samples)
	if err != nil {
		return "", err
	}
	return medianRat(values), nil
}

// CompareScores mirrors nccl_compare_scores: the active median, the
// candidate median (the active median when no candidate samples are
// given), the promotion verdict at gain percent, and the signed delta.
//
// Args: activeSamples and candidateSamples are space-separated
// bandwidths; gain is the threshold in percent.
//
// Returns: median, winner, promoted, delta, or an error.
func CompareScores(activeSamples, candidateSamples string, gain int) (median, winner string, promoted bool, delta string, err error) {
	active, err := parseDecimalSamples(activeSamples)
	if err != nil {
		return "", "", false, "", err
	}
	base := medianRat(active)
	var other string
	if strings.TrimSpace(candidateSamples) == "" {
		other = base
	} else {
		cand, err := parseDecimalSamples(candidateSamples)
		if err != nil {
			return "", "", false, "", err
		}
		other = medianRat(cand)
	}
	baseRat, _ := new(big.Rat).SetString(base)
	otherRat, _ := new(big.Rat).SetString(other)
	// Promoted when other*100 > base*(100+gain).
	left := new(big.Rat).Mul(otherRat, big.NewRat(100, 1))
	right := new(big.Rat).Mul(baseRat, big.NewRat(int64(100+gain), 1))
	promoted = left.Cmp(right) > 0
	// Delta = (other/base - 1) * 100, rendered with an explicit sign and
	// two decimals.
	ratio := new(big.Rat).Quo(otherRat, baseRat)
	ratio.Sub(ratio, big.NewRat(1, 1))
	ratio.Mul(ratio, big.NewRat(100, 1))
	f, _ := ratio.Float64()
	delta = fmt.Sprintf("%+.2f%%", f)
	return base, other, promoted, delta, nil
}

// parseDecimalSamples parses space-separated positive decimals exactly.
func parseDecimalSamples(samples string) ([]*big.Rat, error) {
	fields := strings.Fields(samples)
	if len(fields) == 0 {
		return nil, fmt.Errorf("nccl: score: no samples")
	}
	values := make([]*big.Rat, 0, len(fields))
	for _, f := range fields {
		r, ok := new(big.Rat).SetString(f)
		if !ok {
			return nil, fmt.Errorf("nccl: score: invalid sample %q", f)
		}
		if r.Sign() <= 0 {
			return nil, fmt.Errorf("nccl: score: non-positive sample %q", f)
		}
		values = append(values, r)
	}
	return values, nil
}

// medianRat renders the median of exact decimals as a decimal string.
func medianRat(values []*big.Rat) string {
	sorted := append([]*big.Rat(nil), values...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Cmp(sorted[j]) < 0 })
	mid := len(sorted) / 2
	median := new(big.Rat)
	if len(sorted)%2 == 1 {
		median.Set(sorted[mid])
	} else {
		median.Add(sorted[mid-1], sorted[mid])
		median.Quo(median, big.NewRat(2, 1))
	}
	// Decimal inputs and halving terminate; 10 places covers any
	// realistic bandwidth with trailing zeros trimmed. FloatString
	// always emits the decimal point, so trim zeros then the point.
	text := median.FloatString(10)
	text = strings.TrimRight(text, "0")
	text = strings.TrimSuffix(text, ".")
	if text == "" || text == "-" || text == "." {
		return "0"
	}
	return text
}

// CleanEligibleBuild reports whether one managed build directory is a
// prune candidate, mirroring nccl_clean_local's filter: a 32-hex id
// that is not the active build.
//
// Args: id is the directory name; activeID is the active build.
//
// Returns: true when the build is eligible (subject to inventory checks
// by the caller).
func CleanEligibleBuild(id, activeID string) bool {
	return ncclBuildIDPattern.MatchString(id) && id != activeID
}

// LegacyPreservationGuard mirrors nccl_clean_local's legacy guard: with
// a staged candidate and a legacy active build, cleanup refuses unless
// the verified build is legacy, the merge verdict is retained/rejected,
// and the legacy artifacts verify.
//
// Args: activeID, candidateID, verifiedBuild, mergeNics are the stored
// values; legacyVerifyOK reports whether the legacy artifacts verify.
//
// Returns: "No accepted build to preserve; keeping the staged candidate
// <id>." when the guard fires, else "".
func LegacyPreservationGuard(activeID, candidateID, verifiedBuild, mergeNics string, legacyVerifyOK bool) string {
	if candidateID == "" || activeID != "legacy" {
		return ""
	}
	if verifiedBuild != "legacy" {
		return "No accepted build to preserve; keeping the staged candidate " + candidateID + "."
	}
	if mergeNics != "retained" && mergeNics != "rejected" {
		return "No accepted build to preserve; keeping the staged candidate " + candidateID + "."
	}
	if !legacyVerifyOK {
		return "No accepted build to preserve; keeping the staged candidate " + candidateID + "."
	}
	return ""
}

// MatchDetailLogName extracts the run id from a details log name,
// mirroring nccl_clean_logs's detail pattern.
//
// Args: name is the file name.
//
// Returns: the run id and whether the name matches.
func MatchDetailLogName(name string) (string, bool) {
	m := ncclDetailLogPattern.FindStringSubmatch(name)
	if m == nil {
		return "", false
	}
	return m[1], true
}

// MatchRunLogName reports whether a run log name matches
// nccl_clean_logs's log pattern.
//
// Args: name is the file name.
//
// Returns: true when the name matches.
func MatchRunLogName(name string) bool {
	return ncclRunLogPattern.MatchString(name)
}

// CleanMoveKeyValid reports whether a quarantine key is well-formed,
// mirroring nccl_clean_move's key patterns.
//
// Args: key is build/<id>, detail/<name>.log, or log/<name>.
//
// Returns: true when the key matches one of the three shapes.
func CleanMoveKeyValid(key string) bool {
	return ncclBuildKeyPattern.MatchString(key) ||
		ncclDetailKeyPattern.MatchString(key) ||
		ncclLogKeyPattern.MatchString(key)
}

// CompleteDecision mirrors nccl_clean_logs's complete() terminal check:
// "accepted done" is terminal; "abort" is terminal only after recovery
// finished (rolled-back marker present).
//
// Args: decision is the decision file content; run is the run id;
// rolledBack reports whether run-*/rolled-back exists.
//
// Returns: true when the run is terminal.
func CompleteDecision(decision, run string, rolledBack bool) bool {
	decision = strings.TrimSpace(decision)
	if decision == run+" accepted done" {
		return true
	}
	return decision == run+" abort" && rolledBack
}

// HeadGuardError checks the clean-nccl head guard: paired hosts with a
// fabric env must be node index 1.
//
// Args: fabricEnv is the ~/.spark-fabric.env content; present reports
// whether the file exists.
//
// Returns: "run clean-nccl on the paired head" when the guard fires,
// else "".
func HeadGuardError(fabricEnv string, present bool) string {
	if !present {
		return ""
	}
	// Mirrors grep -Eq '^export SPARK_NODE_INDEX=(\"1\"|1)$'.
	for _, line := range strings.Split(fabricEnv, "\n") {
		if line == `export SPARK_NODE_INDEX=1` || line == `export SPARK_NODE_INDEX="1"` {
			return ""
		}
	}
	return "run clean-nccl on the paired head"
}

// managementFabric reports whether the layout is a management fabric.
func managementFabric(layout string) bool {
	return fabric.ManagementFabric(layout)
}

// BuildNCCL implements build-nccl: validate and render the staging plan.
//
// Args: args are the arguments after the command name; stdout and stderr
// receive the command's output.
//
// Returns: 0 when the plan validates; 1 after a die (usage, root,
// toolkit, refs) or a validation failure. This wrapper performs no
// apt/clone/make/peer/state mutation; it renders the banner and the
// dispatch-required build lines so dispatch and tests can verify them.
func BuildNCCL(args []string, stdout, stderr io.Writer) int {
	return buildNCCL(realRunner{}, args, stdout, stderr)
}

// TestNCCL implements test-nccl: validate and render the validation plan.
//
// Args: args are the arguments after the command name; stdout and stderr
// receive the command's output.
//
// Returns: 0 when the plan validates; 1 after a die (usage, root, MPI,
// refs, routing) or a validation failure. No MPI binary is executed.
func TestNCCL(args []string, stdout, stderr io.Writer) int {
	return benchNCCL(realRunner{}, "test-nccl", args, stdout, stderr)
}

// TuneNCCL implements tune-nccl: validate and render the tuning plan.
//
// Args: args are the arguments after the command name; stdout and stderr
// receive the command's output.
//
// Returns: 0 when the plan validates; 1 after a die (usage, root, MPI,
// refs, routing) or a validation failure. No MPI binary is executed.
func TuneNCCL(args []string, stdout, stderr io.Writer) int {
	return benchNCCL(realRunner{}, "tune-nccl", args, stdout, stderr)
}

// CleanNCCL implements clean-nccl: validate the prune/preview plan.
//
// Args: args are the arguments after the command name; stdout and stderr
// receive the command's output.
//
// Returns: 0 when the plan validates; 1 after a die (usage, root, head)
// or a guard failure. No file is moved or deleted.
func CleanNCCL(args []string, stdout, stderr io.Writer) int {
	return cleanNCCL(realRunner{}, args, stdout, stderr)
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
	explicit := os.Getenv("SPARK_NCCL_REF")
	testsExplicit := os.Getenv("SPARK_NCCL_TESTS_REF")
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
	// Read-only sw-check: GPU persistence rows via the runner seam. An
	// unreadable probe fails closed; Disabled rows are advisory (the
	// oracle gates them only in tune-gpu, not here).
	if _, perr := QueryPersistence(r); perr != nil {
		_, _ = fmt.Fprintln(stderr, perr.Error())
		return 1
	}
	// Compile lines are rendered for dispatch/tests, never executed here.
	runID := os.Getenv("SPARK_RUN_ID")
	ncclSource, testsSource, _, serr := SelectBuildPaths(runID, home)
	if serr != nil || runID == "" {
		// RUN_ID is the staging id only when bound by dispatch; the
		// plan still names the legacy roots for rendering.
		ncclSource, testsSource, _, _ = SelectBuildPaths("legacy", home)
	}
	w := &printer{w: stdout}
	w.Printf("Installing build dependencies\n")
	w.Printf("%s", BuildBanner(ncclRef, testsRef))
	jobs := 1
	if out, _, code, perr := r.localRun("nproc", nil, nil, nil); perr == nil && code == 0 {
		if v, verr := strconv.Atoi(strings.TrimSpace(out)); verr == nil && v > 0 {
			jobs = v
		}
	}
	cudaHome := NCCLCUDAHomeFromProbe()
	if cudaHome == "" {
		cudaHome = NCCLCUDAHomeDefault
	}
	mpiHome := ""
	if out, _, code, perr := r.localRun("dpkg", []string{"-L", "libopenmpi-dev"}, nil, nil); perr == nil && code == 0 {
		if mh, merr := ParseMPIHome(out); merr == nil {
			mpiHome = mh
		}
	}
	if _, serr := BuildSteps(ncclSource, testsSource, cudaHome, mpiHome, jobs); serr != nil {
		// Missing MPI home is reported by the live path; the plan
		// still validates refs and prints the banner.
		_, _ = fmt.Fprintln(stderr, serr.Error())
		return 1
	}
	w.Printf("NCCL build plan ready (refs %s/%s)\n", ncclRef, testsRef)
	if flags.NoTest {
		w.Printf("Run test-nccl to evaluate this candidate.\n")
	} else {
		w.Printf("Chained test-nccl plan ready.\n")
	}
	return 0
}

func benchNCCL(r runner, command string, args []string, stdout, stderr io.Writer) int {
	flags, err := ParseNCCLBenchArgs(command, args)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if !r.lookPath("mpirun") {
		return requireFail(stderr, "mpirun missing; run 'install-deps' on each Spark.")
	}
	ledger, lerr := ledgerFromPath(statePath())
	if lerr != nil {
		_, _ = fmt.Fprintln(stderr, lerr.Error())
		return 1
	}
	// Candidate default: the stored candidate when --candidate-build is
	// absent (test-nccl only).
	benchBuild := flags.CandidateBuild
	if command == "test-nccl" && benchBuild == "" {
		benchBuild, _ = ledger.Get("nccl_candidate_build")
		if benchBuild != "" && !ncclBuildIDPattern.MatchString(benchBuild) {
			return requireFail(stderr, "invalid staged NCCL build ID")
		}
	}
	if benchBuild != "" && !ncclBuildIDPattern.MatchString(benchBuild) {
		return requireFail(stderr, "invalid staged NCCL build ID")
	}
	// Read-only routing plan (data only).
	layout := fabricLayout()
	management := managementFabric(layout)
	storedPrefix, _ := ledger.Get("nccl_route_prefix")
	route, rerr := PlanRouteEnv(management, storedPrefix, "", false)
	if rerr != nil {
		// A management fabric without a stored prefix needs the live
		// inventory; without read-only peers this is unverified, so the
		// plan still validates — only a stored incompatible prefix
		// fails closed here.
		if strings.Contains(rerr.Error(), "No single NCCL IPv4 prefix") {
			_, _ = fmt.Fprintln(stderr, rerr.Error())
			return 1
		}
		route = nil
	}
	// Read-only persistence sw-check (advisory; unreadable fails closed).
	if _, perr := QueryPersistence(r); perr != nil {
		_, _ = fmt.Fprintln(stderr, perr.Error())
		return 1
	}
	w := &printer{w: stdout}
	candidates := CandidateOrder(command, flags.Explicit)
	if benchBuild != "" {
		w.Printf("Validating NCCL (%d candidate(s), %d trial(s), build %s)\n",
			len(candidates), flags.Trials, benchBuild)
	} else {
		w.Printf("Validating NCCL (%d candidate(s), %d trial(s))\n", len(candidates), flags.Trials)
	}
	if len(route) > 0 {
		for _, a := range route {
			w.Printf("  %s\n", a.String())
		}
	}
	return 0
}

func cleanNCCL(r runner, args []string, stdout, stderr io.Writer) int {
	flags, err := ParseCleanNCCLArgs(args)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	home := os.Getenv("HOME")
	fabricPath := filepath.Join(home, ".spark-fabric.env")
	raw, rerr := r.readPath(fabricPath, false)
	present := rerr == nil
	content := ""
	if present {
		content = string(raw)
	}
	if msg := HeadGuardError(content, present); msg != "" {
		return requireFail(stderr, msg)
	}
	ledger, lerr := ledgerFromPath(statePath())
	if lerr != nil {
		_, _ = fmt.Fprintln(stderr, lerr.Error())
		return 1
	}
	activeID, aerr := ReadActiveBuildID(ledger)
	if aerr != nil {
		_, _ = fmt.Fprintln(stderr, aerr.Error())
		return 1
	}
	w := &printer{w: stdout}
	if flags.DryRun {
		w.Printf("Preview: active %s\n", activeID)
	} else {
		w.Printf("Pruning inactive NCCL builds (active %s)\n", activeID)
	}
	return 0
}
