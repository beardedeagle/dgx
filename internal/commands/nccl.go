// build-nccl, test-nccl, tune-nccl, clean-nccl: NCCL lifecycle
// orchestration (cmd_build_nccl, nccl_benchmark, cmd_clean_nccl).
//
// This file implements flag validation plus live execution through the
// runner seam: apt, git clone, make, and mpirun trials are argv vectors,
// state is published through the ledger, and trials are validated with
// the nccl score checks. The pure helpers (ref parsing, route planning,
// median/promotion, state shapes) stay testable without hardware.
//
//   - Flag parsing repeats the oracle's die texts verbatim; wrappers
//     print them through requireFail ("Error: ..." + 1) exactly as die.
//   - Build refs follow nccl_source_ref precedence: explicit env, state,
//     candidate state, legacy cache, newest tag (git ls-remote).
//   - Stage clones and builds at the resolved refs, seals the manifest,
//     and publishes the candidate state. Peers are staged via the ssh
//     transport; failures return 1 where the oracle exits 1.
//   - Trials run the oracle's timeout/mpirun argv; only validated
//     all-reduce captures are promoted.
//   - Work locking, details logs, and experiment history are maintained
//     so clean-nccl can prune only terminal, owned artifacts.
package commands

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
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
	"syscall"
	"time"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/state"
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
	// StartSize and EndSize are the candidate sweep bounds. For
	// tune-nccl they are the tuning sweep (1M-256M) while seeds remain
	// validation.
	StartSize int64
	// EndSize is the candidate sweep end bound in bytes.
	EndSize int64
	// From and To are the candidate sweep labels (-b/-e).
	From string
	// To is the candidate sweep end label.
	To string
	// SeedStartSize and SeedEndSize are always validation (128M-2G).
	SeedStartSize int64
	// SeedEndSize is the seed sweep end bound in bytes.
	SeedEndSize int64
	// SeedFrom and SeedTo are the seed sweep labels.
	SeedFrom string
	// SeedTo is the seed sweep end label.
	SeedTo string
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
		Command:       command,
		Budget:        NCCLDefaultBudget,
		Trials:        NCCLDefaultTrials,
		StartSize:     NCCLValidationStart,
		EndSize:       NCCLValidationEnd,
		From:          NCCLValidationFrom,
		To:            NCCLValidationTo,
		SeedStartSize: NCCLValidationStart,
		SeedEndSize:   NCCLValidationEnd,
		SeedFrom:      NCCLValidationFrom,
		SeedTo:        NCCLValidationTo,
		Gain:          NCCLDefaultGain,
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
// A non-active build clears the opposite slot; an active compare that flips
// the merge mode records the active median in the opposite slot.
//
// Args: winner is the winning bandwidth string; merge is "1" or "0";
// buildIsActive reports whether the measured build is the active one;
// median is the active median when the merge mode flipped.
//
// Returns: the ordered updates.
func BusbwUpdate(winner, merge string, buildIsActive bool, median string) []StateUpdate {
	if merge == "1" {
		if !buildIsActive {
			return []StateUpdate{
				{Key: "nccl_busbw_merged", Value: winner},
				{Key: "nccl_busbw_control", Value: ""},
			}
		}
		if median != "" && median != winner {
			return []StateUpdate{
				{Key: "nccl_busbw_merged", Value: winner},
				{Key: "nccl_busbw_control", Value: median},
			}
		}
		return []StateUpdate{{Key: "nccl_busbw_merged", Value: winner}}
	}
	if !buildIsActive {
		return []StateUpdate{
			{Key: "nccl_busbw_control", Value: winner},
			{Key: "nccl_busbw_merged", Value: ""},
		}
	}
	if median != "" && median != winner {
		return []StateUpdate{
			{Key: "nccl_busbw_control", Value: winner},
			{Key: "nccl_busbw_merged", Value: median},
		}
	}
	return []StateUpdate{{Key: "nccl_busbw_control", Value: winner}}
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

// MPIBindings returns the subnet or interface for the MPI control plane
// and the default rank command. Direct trials install a Go rank command
// after the participating peers have been prepared.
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
		return managementSubnet, []string{"env"}, nil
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

// TrialEnv assembles the trial's per-rank assignments (data only): the
// library path, the optional protocol/algorithm pins, and the route
// assignments. NCCL_DEBUG is emitted once by TrialArgv before these.
//
// Args: libDir is the build lib dir ("" omits LD_LIBRARY_PATH); existingLD
// is the inherited LD_LIBRARY_PATH; proto and algo are "default" or a pin;
// loadFabricEnvForNCCL sources ~/.spark-fabric.env for the NCCL_* knobs
// the -x passthrough carries, like the oracle sourcing before mpirun.
// Already-set variables win.
func loadFabricEnvForNCCL(home string) {
	raw, err := os.ReadFile(filepath.Join(home, ".spark-fabric.env"))
	if err != nil {
		return
	}
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		line = strings.TrimPrefix(line, "export ")
		key, value, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		key = strings.TrimSpace(key)
		value = strings.TrimSpace(value)
		if key == "" || os.Getenv(key) != "" {
			continue
		}
		// Strip matching single/double quotes, like the shell.
		if len(value) >= 2 && ((value[0] == '"' && value[len(value)-1] == '"') || (value[0] == '\'' && value[len(value)-1] == '\'')) {
			value = value[1 : len(value)-1]
		}
		_ = os.Setenv(key, value)
	}
}

var ncclEnvName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

func ncclRankEnvironment(raw string, inherited []string) (map[string]string, error) {
	env := make(map[string]string, len(inherited))
	for _, entry := range inherited {
		if key, value, ok := strings.Cut(entry, "="); ok {
			env[key] = value
		}
	}
	merge := env["NCCL_IB_MERGE_NICS"]
	for n, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if name, ok := strings.CutPrefix(line, "unset "); ok && ncclEnvName.MatchString(name) {
			delete(env, name)
			continue
		}
		assignment, exported := strings.CutPrefix(line, "export ")
		name, text, defined := strings.Cut(assignment, "=")
		value, ok := ncclRankValue(text)
		if !exported || !defined || !ok || !ncclEnvName.MatchString(name) {
			return nil, fmt.Errorf("invalid fabric environment assignment on line %d", n+1)
		}
		// The generated library setting prepends its path to the
		// library search path inherited by this rank.
		if name == "LD_LIBRARY_PATH" && strings.HasPrefix(text, "\"") {
			value = strings.ReplaceAll(value, "${LD_LIBRARY_PATH:-}", env[name])
		}
		env[name] = value
	}
	env["NCCL_IB_MERGE_NICS"] = merge
	return env, nil
}

func ncclRankValue(text string) (string, bool) {
	var value, tail string
	if len(text) > 0 && (text[0] == '"' || text[0] == '\'') {
		var closed bool
		value, tail, closed = strings.Cut(text[1:], text[:1])
		if !closed {
			return "", false
		}
	} else if at := strings.IndexAny(text, " \t"); at >= 0 {
		value, tail = text[:at], text[at:]
	} else {
		value = text
	}
	tail = strings.TrimSpace(tail)
	return value, !strings.ContainsAny(value, "\r\x00") && (tail == "" || strings.HasPrefix(tail, "#"))
}

// NCCLRank loads this node's generated fabric environment and replaces
// the rank process with all_reduce_perf using the selected trial settings.
func NCCLRank(args []string, stderr io.Writer) int {
	if len(args) < 5 || args[0] != "-u" || args[1] != "NCCL_PROTO" || args[2] != "-u" || args[3] != "NCCL_ALGO" {
		return requireFail(stderr, "invalid NCCL rank invocation")
	}
	raw, err := os.ReadFile(filepath.Join(os.Getenv("HOME"), ".spark-fabric.env"))
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	env, err := ncclRankEnvironment(string(raw), os.Environ())
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	delete(env, "NCCL_PROTO")
	delete(env, "NCCL_ALGO")
	argv := args[4:]
	for len(argv) > 0 && !filepath.IsAbs(argv[0]) {
		name, value, ok := strings.Cut(argv[0], "=")
		if !ok {
			break
		}
		if !ncclEnvName.MatchString(name) || strings.ContainsRune(value, 0) {
			return requireFail(stderr, "invalid NCCL trial environment")
		}
		env[name] = value
		argv = argv[1:]
	}
	if len(argv) == 0 || !filepath.IsAbs(argv[0]) || filepath.Clean(argv[0]) != argv[0] ||
		filepath.Base(argv[0]) != "all_reduce_perf" {
		return requireFail(stderr, "NCCL rank requires an all_reduce_perf path")
	}
	environment := make([]string, 0, len(env))
	for name, value := range env {
		environment = append(environment, name+"="+value)
	}
	if err := syscall.Exec(argv[0], argv, environment); err != nil {
		return requireFail(stderr, err.Error())
	}
	return 0
}

// TrialEnv renders the trial environment from the lib dir, inherited path,
// proto/algo pins, and route assignments.
//
// Returns: the "NAME=value" entries.
func TrialEnv(libDir, existingLD, proto, algo string, route []nccl.EnvAssignment) []string {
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
	// RankCount is -np (one rank per host).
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
	args = append(args, TrialEnv(in.LibDir, in.ExistingLD, in.Proto, in.Algo, in.Route)...)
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

// decimalSample is one parsed decimal bandwidth with its exact value and
// source scale (digits after the point) so the median keeps Decimal formatting.
type decimalSample struct {
	rat   *big.Rat
	text  string
	scale int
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
	left := new(big.Rat).Mul(otherRat, big.NewRat(100, 1))
	right := new(big.Rat).Mul(baseRat, big.NewRat(int64(100+gain), 1))
	promoted = left.Cmp(right) > 0
	ratio := new(big.Rat).Quo(otherRat, baseRat)
	ratio.Sub(ratio, big.NewRat(1, 1))
	ratio.Mul(ratio, big.NewRat(100, 1))
	return base, other, promoted, formatDeltaPercent(ratio), nil
}

// parseDecimalSamples parses space-separated positive decimals exactly.
func parseDecimalSamples(samples string) ([]decimalSample, error) {
	fields := strings.Fields(samples)
	if len(fields) == 0 {
		return nil, fmt.Errorf("nccl: score: no samples")
	}
	values := make([]decimalSample, 0, len(fields))
	for _, f := range fields {
		r, ok := new(big.Rat).SetString(f)
		if !ok {
			return nil, fmt.Errorf("nccl: score: invalid sample %q", f)
		}
		if r.Sign() <= 0 {
			return nil, fmt.Errorf("nccl: score: non-positive sample %q", f)
		}
		scale := 0
		if idx := strings.IndexByte(f, '.'); idx >= 0 {
			scale = len(f) - idx - 1
		}
		values = append(values, decimalSample{rat: r, text: f, scale: scale})
	}
	return values, nil
}

// medianRat renders the median like Python statistics.median over Decimal.
func medianRat(values []decimalSample) string {
	sorted := append([]decimalSample(nil), values...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].rat.Cmp(sorted[j].rat) < 0 })
	mid := len(sorted) / 2
	if len(sorted)%2 == 1 {
		return normalizeDecimalText(sorted[mid].text)
	}
	a, b := sorted[mid-1], sorted[mid]
	sum := new(big.Rat).Add(a.rat, b.rat)
	avg := new(big.Rat).Quo(sum, big.NewRat(2, 1))
	maxScale := a.scale
	if b.scale > maxScale {
		maxScale = b.scale
	}
	if need := minimalDecimalScale(avg); need > maxScale {
		maxScale = need
	}
	return renderDecimalWithScale(avg, maxScale)
}

// normalizeDecimalText normalizes a Decimal spelling like Python str(Decimal).
func normalizeDecimalText(s string) string {
	neg := strings.HasPrefix(s, "-")
	body := strings.TrimPrefix(s, "-")
	body = strings.TrimPrefix(body, "+")
	intPart, fracPart, hasDot := strings.Cut(body, ".")
	intPart = strings.TrimLeft(intPart, "0")
	if intPart == "" {
		intPart = "0"
	}
	var out string
	if hasDot {
		out = intPart + "." + fracPart
	} else {
		out = intPart
	}
	if neg {
		return "-" + out
	}
	return out
}

// minimalDecimalScale returns the smallest p with rat*10^p integral.
func minimalDecimalScale(rat *big.Rat) int {
	if rat.Sign() == 0 {
		return 0
	}
	den := new(big.Int).Set(rat.Denom())
	for p := 0; p < 30; p++ {
		pow := new(big.Int).Exp(big.NewInt(10), big.NewInt(int64(p)), nil)
		_, rem := new(big.Int).DivMod(pow, den, new(big.Int))
		if rem.Sign() == 0 {
			return p
		}
	}
	return 30
}

// renderDecimalWithScale renders rat with exactly scale digits.
func renderDecimalWithScale(rat *big.Rat, scale int) string {
	scaled := new(big.Rat).Mul(rat, new(big.Rat).SetInt(new(big.Int).Exp(big.NewInt(10), big.NewInt(int64(scale)), nil)))
	if scaled.Denom().Cmp(big.NewInt(1)) != 0 {
		return rat.FloatString(scale)
	}
	num := new(big.Int).Set(scaled.Num())
	neg := num.Sign() < 0
	num.Abs(num)
	s := num.String()
	if scale == 0 {
		if neg {
			return "-" + s
		}
		return s
	}
	for len(s) <= scale {
		s = "0" + s
	}
	intPart := s[:len(s)-scale]
	fracPart := s[len(s)-scale:]
	intPart = strings.TrimLeft(intPart, "0")
	if intPart == "" {
		intPart = "0"
	}
	out := intPart + "." + fracPart
	if neg {
		return "-" + out
	}
	return out
}

// formatDeltaPercent renders a percent Rat with sign and 2 decimals, half-even.
func formatDeltaPercent(rat *big.Rat) string {
	scaled := new(big.Rat).Mul(rat, big.NewRat(100, 1))
	neg := scaled.Sign() < 0
	absScaled := new(big.Rat).Abs(new(big.Rat).Set(scaled))
	num, den := absScaled.Num(), absScaled.Denom()
	quot, rem := new(big.Int).QuoRem(num, den, new(big.Int))
	twoRem := new(big.Int).Mul(rem, big.NewInt(2))
	cmp := twoRem.Cmp(den)
	if cmp > 0 || (cmp == 0 && quot.Bit(0) == 1) {
		quot.Add(quot, big.NewInt(1))
	}
	if neg {
		quot.Neg(quot)
	}
	sign := "+"
	if neg {
		sign = "-"
	}
	absQ := new(big.Int).Set(quot)
	if neg {
		absQ.Abs(absQ)
	}
	intPart := new(big.Int).Quo(absQ, big.NewInt(100))
	fracPart := new(big.Int).Rem(absQ, big.NewInt(100))
	return fmt.Sprintf("%s%s.%02d%%", sign, intPart.String(), fracPart.Int64())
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
// a staged candidate and a legacy active build, cleanup refuses when the
// verified build and merge verdict do not jointly name an accepted build
// or when the legacy artifacts do not verify.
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
	verifiedOK := verifiedBuild == "legacy"
	mergeOK := mergeNics == "retained" || mergeNics == "rejected"
	if !verifiedOK && !mergeOK {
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

// BuildNCCL implements build-nccl: install build dependencies, stage the
// NCCL and nccl-tests sources at the resolved refs, seal the manifest, and
// publish the staged candidate.
//
// Args: args are the arguments after the command name; stdout and stderr
// receive the command's output.
//
// Returns: 0 on success; 1 after a die or stage failure.
func BuildNCCL(args []string, stdout, stderr io.Writer) int {
	return buildNCCL(realRunner{}, args, stdout, stderr)
}

// TestNCCL implements test-nccl: run seed and compare trials and publish
// the validated selection.
//
// Args: args are the arguments after the command name; stdout and stderr
// receive the command's output.
//
// Returns: 0 on success; 1 after a die or trial failure.
func TestNCCL(args []string, stdout, stderr io.Writer) int {
	return benchNCCL(realRunner{}, "test-nccl", args, stdout, stderr)
}

// TuneNCCL implements tune-nccl: run seed and candidate trials and promote
// only validated winners.
//
// Args: args are the arguments after the command name; stdout and stderr
// receive the command's output.
//
// Returns: 0 on success; 1 after a die or trial failure.
func TuneNCCL(args []string, stdout, stderr io.Writer) int {
	return benchNCCL(realRunner{}, "tune-nccl", args, stdout, stderr)
}

// CleanNCCL implements clean-nccl: prune inactive managed builds and
// terminal NCCL logs.
//
// Args: args are the arguments after the command name; stdout and stderr
// receive the command's output.
//
// Returns: 0 on success; 1 after a die or guard failure.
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
	// Arm the build transaction so the staged directory is owned.
	tr, aerr := tx.Arm(tx.LogDirFor(home), os.Getenv("SPARK_RUN_ID"))
	if aerr != nil {
		_, _ = fmt.Fprintln(stderr, aerr.Error())
		return 1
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

// sealBuild writes the build manifest and returns the fingerprint.
//
// Args: r is the host seam; id is the staged run id; root is the build
// root; ncclSource and testsSource are the repo roots; ncclRef and testsRef
// are the selected refs.
//
// Returns: the fingerprint, or an error.
func sealBuild(r runner, id, root, ncclSource, testsSource, ncclRef, testsRef string) (string, error) {
	libPath := filepath.Join(ncclSource, "build", "lib", "libnccl.so")
	if _, err := os.Stat(libPath); err != nil {
		return "", fmt.Errorf("nccl: seal: missing library %s: %w", libPath, err)
	}
	binPath := filepath.Join(testsSource, "build", "all_reduce_perf")
	if _, err := os.Stat(binPath); err != nil {
		return "", fmt.Errorf("nccl: seal: missing test binary %s: %w", binPath, err)
	}
	libResolved, err := filepath.EvalSymlinks(libPath)
	if err != nil {
		libResolved = libPath
	}
	binResolved, err := filepath.EvalSymlinks(binPath)
	if err != nil {
		binResolved = binPath
	}
	fingerprint, err := nccl.Fingerprint(libResolved, binResolved)
	if err != nil {
		return "", fmt.Errorf("nccl: seal: fingerprint: %w", err)
	}
	commit := func(src string) (string, error) {
		out, _, code, perr := r.localRun("git", []string{"-C", src, "rev-parse", "HEAD"}, nil, nil)
		if perr != nil || code != 0 {
			return "", fmt.Errorf("nccl: seal: git %s: %v", src, perr)
		}
		s := strings.TrimSpace(out)
		if len(s) != 40 && len(s) != 64 {
			return "", fmt.Errorf("nccl: seal: git %s: invalid commit %q", src, s)
		}
		return s, nil
	}
	c1, err := commit(ncclSource)
	if err != nil {
		return "", err
	}
	c2, err := commit(testsSource)
	if err != nil {
		return "", err
	}
	tree, err := treeDigest(root)
	if err != nil {
		return "", err
	}
	manifest := nccl.Manifest{Version: 1, ID: id, Refs: []string{ncclRef, testsRef}, Commits: []string{c1, c2}, Digest: fingerprint, Tree: tree}
	raw, err := json.Marshal(manifest)
	if err != nil {
		return "", fmt.Errorf("nccl: seal: %w", err)
	}
	if err := atomic.Publish(filepath.Join(root, ".spark-manifest"), raw, ""); err != nil {
		return "", fmt.Errorf("nccl: seal: manifest: %w", err)
	}
	// Verify the newly sealed build before publishing.
	ledger, err := ledgerFromPath(statePath())
	if err != nil {
		return "", err
	}
	if _, verr := verifyNCCLArtifacts(r, os.Getenv("HOME"), id, ledger, true); verr != nil {
		return "", fmt.Errorf("nccl: seal: verify: %w", verr)
	}
	return fingerprint, nil
}

// buildIdentity renders the reuse identity for one build.
func buildIdentity(home, id string) (string, error) {
	if id == "" || id == "legacy" {
		return "", fmt.Errorf("nccl: identity: legacy")
	}
	_, _, root, err := SelectBuildPaths(id, home)
	if err != nil {
		return "", err
	}
	raw, err := os.ReadFile(filepath.Join(root, ".spark-manifest"))
	if err != nil {
		return "", err
	}
	m, err := nccl.ParseManifest(raw)
	if err != nil {
		return "", err
	}
	enc, _ := json.Marshal([]any{m.Refs, m.Commits, m.Digest})
	h := sha256.Sum256(enc)
	return hex.EncodeToString(h[:]), nil
}

// treeDigest hashes file names, types, sizes, and symlink targets.
func treeDigest(root string) (string, error) {
	h := sha256.New()
	err := filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(root, path)
		if rel == ".spark-manifest" || rel == "." {
			return nil
		}
		var kind string
		if info.Mode()&os.ModeSymlink != 0 {
			target, err := os.Readlink(path)
			if err != nil {
				return err
			}
			kind = "link:" + target
		} else if info.Mode().IsRegular() {
			kind = "file:" + strconv.FormatInt(info.Size(), 10)
		} else if info.IsDir() {
			kind = "dir"
		} else {
			return fmt.Errorf("nccl: tree: unexpected file type: %s", path)
		}
		_, _ = h.Write([]byte(rel))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write([]byte(kind))
		_, _ = h.Write([]byte{0})
		return nil
	})
	if err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func verifyNCCLArtifacts(r runner, home, id string, ledger *state.Ledger, inventory bool) (nccl.VerifyResult, error) {
	_, _, root, err := SelectBuildPaths(id, home)
	if err != nil {
		return nccl.VerifyResult{}, err
	}
	var raw []byte
	if root != "" {
		path := filepath.Join(root, ".spark-manifest")
		info, err := os.Lstat(path)
		if err != nil || !info.Mode().IsRegular() {
			return nccl.VerifyResult{}, fmt.Errorf("missing or unsafe NCCL build manifest for %s", id)
		}
		raw, err = os.ReadFile(path)
		if err != nil {
			return nccl.VerifyResult{}, err
		}
	}
	in, err := BuildVerifyInput(id, ledger, home, "", raw)
	if err != nil {
		return nccl.VerifyResult{}, err
	}
	in.ProbeLoader = func(binary, libDir string) (string, error) {
		path := libDir
		if inherited := os.Getenv("LD_LIBRARY_PATH"); inherited != "" {
			path += ":" + inherited
		}
		out, stderr, code, err := r.localRun("ldd", []string{binary}, map[string]string{"LC_ALL": "C", "LD_LIBRARY_PATH": path}, nil)
		if err != nil || code != 0 {
			return "", fmt.Errorf("NCCL loader check for %s (exit %d): %s %v", binary, code, trimmedErr(stderr), err)
		}
		return out, nil
	}
	result, err := nccl.VerifyBuild(in)
	if err != nil {
		return nccl.VerifyResult{}, err
	}
	if inventory && root != "" {
		manifest, err := nccl.ParseManifest(raw)
		if err != nil {
			return nccl.VerifyResult{}, err
		}
		actual, err := treeDigest(root)
		if err != nil {
			return nccl.VerifyResult{}, err
		}
		if actual != manifest.Tree {
			return nccl.VerifyResult{}, fmt.Errorf("NCCL build inventory changed: %s", root)
		}
	}
	return result, nil
}

// stageToPeers replicates the staged build and candidate state to peers.
// It shards through the runner seam so unit tests can assert the argv.
//
// Args: r is the host seam; tr is the transaction; home is $HOME;
// id is the staged id; updates are the candidate state; stdout and stderr
// receive output.
//
// Returns: an error naming the failed peer.
func stageToPeers(r runner, tr *tx.Tx, home, id string, updates []StateUpdate, stdout, stderr io.Writer) error {
	hosts := hostsFile()
	hostname, _ := os.Hostname()
	direct := fabric.DirectFabric(fabricLayout())
	peers := peerNames(hosts, hostname, direct)
	if len(peers) == 0 {
		return nil
	}
	_, _, root, err := SelectBuildPaths(id, home)
	if err != nil {
		return err
	}
	active, err := ledgerFromPath(statePath())
	if err != nil {
		return err
	}
	activeID, err := ReadActiveBuildID(active)
	if err != nil {
		return err
	}
	local, err := verifyNCCLArtifacts(r, home, id, active, true)
	if err != nil {
		return err
	}
	for _, peer := range peers {
		target := clusterTransferHost(peer, hosts, direct)
		dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
		if err != nil {
			return err
		}
		peerStaged[target] = dgxPath
		w := &printer{w: stdout}
		w.Printf("Staging build %s on %s via %s\n", id, peer, target)
		if id == tr.RunID {
			if code, rerr := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")), nil, io.Discard, stderr, dgxPath, "_run-command", "provisional", "nccl_reserve_stage", id); rerr != nil || code != 0 {
				return fmt.Errorf("nccl: reserve stage on %s (exit %d): %w", peer, code, rerr)
			}
			if err := copyBuildToPeer(tr, target, dgxPath, root, stderr); err != nil {
				return err
			}
		}
		// Verify MPI for reused artifacts as well as freshly staged copies.
		base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
		code, err := peerRunBinary(target, tr.RunID, base, nil, io.Discard, stderr, dgxPath, "_run-command", "provisional", "nccl_mpi", "check")
		if err != nil || code != 0 && code != 1 {
			return fmt.Errorf("nccl: check MPI on %s (exit %d): %v", peer, code, err)
		}
		if code == 1 {
			if code, rerr := peerRunBinaryTTY(target, tr.RunID, base, nil, stdout, stderr, dgxPath, "_run-command", "provisional", "nccl_mpi", "install"); rerr != nil || code != 0 {
				return fmt.Errorf("nccl: provision MPI on %s (exit %d): %v", peer, code, rerr)
			}
		}
		// Inventory fingerprint must match the head.
		var invOut bytes.Buffer
		if code, rerr := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")), nil, &invOut, stderr, dgxPath, "_run-command", "provisional", "nccl_artifact", "inventory", id); rerr != nil || code != 0 {
			return fmt.Errorf("nccl: inventory on %s (exit %d): %w", peer, code, rerr)
		}
		if strings.TrimSpace(invOut.String()) != local.Fingerprint {
			_, _ = fmt.Fprintf(stderr, "NCCL build fingerprint mismatch on %s.\n", peer)
			return fmt.Errorf("nccl: fingerprint mismatch on %s", peer)
		}
		// Active selection must match.
		var idOut bytes.Buffer
		if code, rerr := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")), nil, &idOut, stderr, dgxPath, "_run-command", "provisional", "nccl_build_id"); rerr != nil || code != 0 {
			return fmt.Errorf("nccl: active build on %s (exit %d): %w", peer, code, rerr)
		}
		if strings.TrimSpace(idOut.String()) != activeID {
			_, _ = fmt.Fprintf(stderr, "Active NCCL selection differs on %s.\n", peer)
			return fmt.Errorf("nccl: active selection differs on %s", peer)
		}
		// Sync candidate state to the peer.
		var pairs []string
		for _, u := range updates {
			pairs = append(pairs, u.Key, u.Value)
		}
		if len(pairs) > 0 {
			args := append([]string{"_run-command", "provisional", "state_set"}, pairs...)
			if code, rerr := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")), nil, io.Discard, stderr, dgxPath, args...); rerr != nil || code != 0 {
				return fmt.Errorf("nccl: state sync on %s (exit %d): %w", peer, code, rerr)
			}
		}
	}
	return nil
}

func ncclPeerMPI(r runner, args []string, stdout, stderr io.Writer) int {
	if len(args) != 1 {
		return requireFail(stderr, "nccl_mpi requires check or install")
	}
	switch args[0] {
	case "check":
		if r.lookPath("mpirun") {
			return 0
		}
		return 1
	case "install":
		for _, argv := range [][]string{
			{"apt-get", "update", "-qq"},
			{"DEBIAN_FRONTEND=noninteractive", "apt-get", "install", "-y", "-qq", "libopenmpi-dev", "openmpi-bin"},
		} {
			out, detail, code, err := r.localRun("sudo", argv, nil, nil)
			_, _ = fmt.Fprint(stdout, out)
			_, _ = fmt.Fprint(stderr, detail)
			if err != nil || code != 0 {
				return requireFail(stderr, fmt.Sprintf("NCCL MPI setup (exit %d): %v", code, err))
			}
		}
		return 0
	default:
		return requireFail(stderr, "nccl_mpi requires check or install")
	}
}

// copyBuildToPeer copies one sealed build root to a peer via tar over the
// peer SSH seam, excluding the stage owner record (already reserved).
func copyBuildToPeer(tr *tx.Tx, target, dgxPath, root string, stderr io.Writer) error {
	file := exec.CommandContext(commandContext(), "tar", "--exclude=./.spark-owner", "-cf", "-", "-C", root, ".")
	var archiveErrors bytes.Buffer
	file.Stderr = &archiveErrors
	stream, err := file.StdoutPipe()
	if err != nil {
		return err
	}
	if err := file.Start(); err != nil {
		_ = stream.Close()
		return err
	}
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	code, err := peerRunBinary(target, tr.RunID, base, stream, io.Discard, stderr, dgxPath,
		"_run-command", "provisional", "nccl_receive_build", tr.RunID)
	_ = stream.Close()
	archiveErr := file.Wait()
	if err != nil || code != 0 {
		return fmt.Errorf("nccl: copy build to %s (exit %d): %v", target, code, err)
	}
	if archiveErr != nil {
		return fmt.Errorf("nccl: archive build %s: %w: %s", root, archiveErr, trimmedErr(archiveErrors.String()))
	}
	return nil
}

func receiveNCCLBuild(ctx context.Context, tr *tx.Tx, id string, stdin io.Reader, stdout, stderr io.Writer) error {
	if tr == nil || tr.Decision != tx.DecisionPending || id != tr.RunID {
		return fmt.Errorf("NCCL archive requires the pending stage transaction")
	}
	_, _, root, err := SelectBuildPaths(id, os.Getenv("HOME"))
	if err != nil {
		return err
	}
	if resolved, err := filepath.EvalSymlinks(root); err != nil || resolved != root {
		return fmt.Errorf("unsafe NCCL staging directory: %s", root)
	}
	marker := filepath.Join(root, ".spark-owner")
	if !ownedRegular(marker) {
		return fmt.Errorf("unsafe NCCL stage owner marker: %s", marker)
	}
	data, err := os.ReadFile(marker)
	if err != nil {
		return err
	}
	if string(data) != nccl.BuildOwnerPrefix+id+"\n" {
		return fmt.Errorf("NCCL archive stage owner mismatch: %s", root)
	}
	cmd := exec.CommandContext(ctx, "tar", "--exclude=./.spark-owner", "-xf", "-", "-C", root)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = stdin, stdout, stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("extract NCCL build in %s: %w", root, err)
	}
	return nil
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
	// Candidate default: the stored candidate when --candidate-build is absent.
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
	flags.CandidateBuild = benchBuild
	layout := fabricLayout()
	management := managementFabric(layout)
	storedPrefix, _ := ledger.Get("nccl_route_prefix")
	route, rerr := PlanRouteEnv(management, storedPrefix, "", false)
	if rerr != nil {
		if strings.Contains(rerr.Error(), "No single NCCL IPv4 prefix") {
			_, _ = fmt.Fprintln(stderr, rerr.Error())
			return 1
		}
		route = nil
		if management && storedPrefix == "" {
			live, lerr := ncclPrefixLiveFor(nil)
			if lerr == nil {
				route, _ = PlanRouteEnv(true, "", live, true)
			}
		}
	}
	if _, perr := QueryPersistence(r); perr != nil {
		_, _ = fmt.Fprintln(stderr, perr.Error())
		return 1
	}
	home := os.Getenv("HOME")
	logDir := tx.LogDirFor(home)
	_ = os.MkdirAll(logDir, 0o700)
	workFile, werr := acquireNCCLWorkLock(logDir)
	if werr != nil {
		_, _ = fmt.Fprintln(stderr, werr.Error())
		return 1
	}
	defer releaseNCCLWorkLock(workFile)
	// Arm the benchmark transaction.
	tr, aerr := tx.Arm(logDir, os.Getenv("SPARK_RUN_ID"))
	if aerr != nil {
		_, _ = fmt.Fprintln(stderr, aerr.Error())
		return 1
	}
	// Per-run log marker and details log.
	runLog, _ := ensureNCCLRunLog(logDir, tr.RunID, command)
	if runLog != "" {
		_ = runLog
	}
	detailPath, derr := ensureNCCLDetailsLog(home, tr.RunID)
	if derr != nil {
		_, _ = fmt.Fprintln(stderr, derr.Error())
		return 1
	}
	_ = ensureNCCLExperiments(logDir)
	w := &printer{w: stdout}
	candidates := CandidateOrder(command, flags.Explicit)
	if benchBuild != "" {
		w.Printf("Validating NCCL (%d candidate(s), %d trial(s), build %s)\n", len(candidates), flags.Trials, benchBuild)
	} else {
		w.Printf("Validating NCCL (%d candidate(s), %d trial(s))\n", len(candidates), flags.Trials)
	}
	if len(route) > 0 {
		for _, a := range route {
			w.Printf("  %s\n", a.String())
		}
	}
	name := "test-nccl"
	if command == "tune-nccl" {
		name = "tune-nccl"
	}
	_ = name
	// Seed phase at validation sweep.
	activeID, err := ReadActiveBuildID(ledger)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	candidate, _ := ledger.Get("nccl_candidate_build")
	if benchBuild != "" && benchBuild != activeID && benchBuild != candidate {
		return requireFail(stderr, "build "+benchBuild+" is not the staged candidate")
	}
	verified, _ := ledger.Get("nccl_verified_build")
	storedMerge, _ := ledger.Get("nccl_merge_nics")
	hasBaseline := verified != "" || storedMerge != "" || activeID != "legacy"
	seedID := activeID
	if benchBuild != "" && !hasBaseline {
		seedID = benchBuild
	}
	merge := "0"
	if v, _ := ledger.Get("nccl_merge_nics"); v == "retained" {
		merge = "1"
	} else if v == "rejected" {
		merge = "0"
	} else if len(route) != 0 {
		merge = "1"
	}
	proto, _ := ledger.Get("nccl_proto")
	if proto == "" {
		proto = os.Getenv("NCCL_PROTO")
		if proto == "" {
			proto = "default"
		}
	}
	algo, _ := ledger.Get("nccl_algo")
	if algo == "" {
		algo = os.Getenv("NCCL_ALGO")
		if algo == "" {
			algo = "default"
		}
	}
	// Seed active.
	seedCfg := flags
	seedCfg.StartSize, seedCfg.EndSize, seedCfg.From, seedCfg.To = flags.SeedStartSize, flags.SeedEndSize, flags.SeedFrom, flags.SeedTo
	seedOutcome, _, _ := runBenchPhase(r, tr, ledger, home, flags, "seed", "active", activeID, seedID, merge, proto, algo, route, detailPath, stdout, stderr, seedCfg)
	if seedOutcome == OutcomeFailed || seedOutcome == OutcomeKnownFailure {
		if SeedAlternateNeeded(seedOutcome, hasBaseline) {
			w.Printf("Initial configuration failed. Validating the other merge mode independently.\n")
			outcome, _, _ := runBenchPhase(r, tr, ledger, home, flags, "seed", "alternate", activeID, seedID, merge, proto, algo, route, detailPath, stdout, stderr, seedCfg)
			if outcome == OutcomePassed {
				// Known-failure promoted to passed: succeed.
				return 0
			}
			if outcome == OutcomeKnownFailure {
				w.Printf("No eligible validation candidate remains. Use --retry or change the build or fabric.\n")
				return 0
			}
		}
		_, _ = fmt.Fprintln(stderr, "Validation failed. Inspect the captured MPI or correctness diagnostic.")
		return 1
	}
	readIncumbent := func() {
		activeID, _ = ReadActiveBuildID(ledger)
		proto, _ = ledger.Get("nccl_proto")
		algo, _ = ledger.Get("nccl_algo")
		merge = "0"
		if verdict, _ := ledger.Get("nccl_merge_nics"); verdict == "retained" {
			merge = "1"
		}
	}
	readIncumbent()
	// Compare staged build for test-nccl.
	if benchBuild != "" && benchBuild != activeID {
		cfg := flags
		if command == "tune-nccl" {
			cfg.StartSize, cfg.EndSize, cfg.From, cfg.To = flags.SeedStartSize, flags.SeedEndSize, flags.SeedFrom, flags.SeedTo
		} else {
			cfg.StartSize, cfg.EndSize, cfg.From, cfg.To = flags.StartSize, flags.EndSize, flags.From, flags.To
		}
		outcome, _, _ := runBenchPhase(r, tr, ledger, home, flags, "compare", "build", activeID, benchBuild, merge, proto, algo, route, detailPath, stdout, stderr, cfg)
		if strings.Contains(outcome, "failed") {
			return 1
		}
		readIncumbent()
		if activeID != benchBuild {
			return 0
		}
	}
	// Candidate sweep.
	if command == "test-nccl" {
		for _, pick := range candidates {
			cfg := flags
			outcome, _, _ := runBenchPhase(r, tr, ledger, home, flags, "compare", pick, activeID, activeID, merge, proto, algo, route, detailPath, stdout, stderr, cfg)
			if outcome == OutcomeActiveFailed {
				return 1
			}
			if outcome == OutcomeFailed {
				return 1
			}
		}
		return 0
	}
	// tune-nccl candidate loop with budget and deferred handling.
	count, failed := 0, 0
	var deferred []string
	for _, fresh := range []int{1, 0} {
		_ = fresh
		deferred = nil
		for _, pick := range candidates {
			if count >= flags.Budget {
				break
			}
			cfg := flags
			outcome, _, _ := runBenchPhase(r, tr, ledger, home, flags, "compare", pick, activeID, activeID, merge, proto, algo, route, detailPath, stdout, stderr, cfg)
			switch outcome {
			case OutcomeSkipped:
				continue
			case OutcomeDeferred:
				deferred = append(deferred, pick)
				continue
			case OutcomeActiveFailed:
				return 1
			case OutcomeFailed:
				failed = 1
			}
			count++
		}
		if !ContinuesPastBudget(len(deferred), count, flags.Budget) {
			break
		}
		candidates = append([]string(nil), deferred...)
	}
	if count == 0 {
		w.Printf("No eligible candidates remain for %s. Use --retry for an explicit rerun or tune-nccl for protocol and algorithm comparisons.\n", command)
	}
	if failed != 0 {
		return 1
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
	candidateID, _ := ledger.Get("nccl_candidate_build")
	logDir := tx.LogDirFor(home)
	hosts := hostsFile()
	hostname, err := os.Hostname()
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	direct := fabric.DirectFabric(fabricLayout())
	var targets []string
	for _, peer := range peerNames(hosts, hostname, direct) {
		targets = append(targets, clusterTransferHost(peer, hosts, direct))
	}
	w := &printer{w: stdout}
	if flags.DryRun {
		w.Printf("Preview: active %s\n", activeID)
		err := ncclCleanPreview(r, home, activeID, candidateID, stdout, stderr)
		for i := 0; err == nil && i < len(targets); i++ {
			w.Printf("Preview on %s\n", targets[i])
			err = ncclPreviewPeer(targets[i], activeID, candidateID, stdout, stderr)
		}
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
		return 0
	}

	if err := os.MkdirAll(logDir, 0o700); err != nil {
		return requireFail(stderr, err.Error())
	}
	work, err := acquireNCCLWorkLock(logDir)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	defer releaseNCCLWorkLock(work)
	tr, err := tx.Arm(logDir, os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	for _, target := range targets {
		if _, err := peerPrepareReal(r, tr, target, tr.RunID, base); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	w.Printf("Pruning inactive NCCL builds (active %s)\n", activeID)
	if err := ncclCleanLocal(r, tr, home, activeID, candidateID, stdout, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	for _, target := range targets {
		w.Printf("Pruning on %s\n", target)
		code, err := peerRunBinary(target, tr.RunID, base, nil, stdout, stderr, peerStaged[target],
			"_run-command", "provisional", "nccl_clean_local", "prune", activeID, candidateID)
		if err != nil || code != 0 {
			_, _ = fmt.Fprintf(stderr, "NCCL cleanup on %s (exit %d): %v\n", target, code, err)
			return 1
		}
	}
	return 0
}

func ncclPreviewPeer(target, activeID, candidateID string, stdout, stderr io.Writer) (previewErr error) {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	binary, err := os.ReadFile(exe)
	if err != nil {
		return err
	}
	peer := peerStageRemote{target: target}
	uid, err := peer.uid()
	if err != nil {
		return err
	}
	rawDir, err := peer.run(nil, "mktemp", "-d", "/tmp/spark-nccl-preview.XXXXXXXX")
	if err != nil {
		return err
	}
	dir := strings.TrimSuffix(rawDir, "\n")
	if !ncclPreviewDirectory.MatchString(dir) {
		return fmt.Errorf("unsafe NCCL preview directory on %s: %q", target, dir)
	}
	info, err := peer.stat(dir)
	if err != nil {
		return err
	}
	if !info.ownedDir(uid, 0o077) {
		return fmt.Errorf("unsafe NCCL preview directory on %s: %q", target, dir)
	}
	staged := filepath.Join(dir, "dgx")
	defer func() {
		cleanup := peerStageRemote{target: target, recovery: true}
		if _, err := cleanup.run(nil, "rm", "-f", "--", staged, staged+".tmp"); err != nil {
			previewErr = errors.Join(previewErr, err)
			return
		}
		previewErr = errors.Join(previewErr, cleanup.rmdir(dir))
	}()
	if err := peer.upload(staged, binary, uid); err != nil {
		return err
	}
	remote := shellJoinWords([]string{staged, "_run-command", "preview", "nccl_clean_local", "preview", activeID, candidateID})
	code, err := sshPeer(target, remote, nil, stdout, stderr)
	if err != nil || code != 0 {
		return fmt.Errorf("NCCL cleanup preview on %s (exit %d): %v", target, code, err)
	}
	return nil
}

var ncclPreviewDirectory = regexp.MustCompile(`^/tmp/spark-nccl-preview\.[a-zA-Z0-9]{8}$`)

func ncclCleanPreview(r runner, home, activeID, candidateID string, stdout, stderr io.Writer) error {
	logDir := tx.LogDirFor(home)
	if info, err := os.Lstat(logDir); err == nil {
		if !info.IsDir() {
			return fmt.Errorf("unsafe NCCL log directory: %s", logDir)
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	for _, lock := range []struct {
		name, message string
		mode          int
	}{
		{"nccl-work.lock", "an NCCL experiment is running", syscall.LOCK_EX},
		{"mutation.lock", "another mutating invocation is running", syscall.LOCK_SH},
	} {
		path := filepath.Join(logDir, lock.name)
		fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_CLOEXEC|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return fmt.Errorf("open %s: %w", path, err)
		}
		file := os.NewFile(uintptr(fd), path)
		defer func() { _ = file.Close() }()
		info, err := file.Stat()
		if err != nil || !info.Mode().IsRegular() {
			return fmt.Errorf("unsafe NCCL lock: %s", path)
		}
		if err := syscall.Flock(fd, lock.mode|syscall.LOCK_NB); err != nil {
			return fmt.Errorf("%s: %w", lock.message, err)
		}
	}
	if _, err := os.Lstat(filepath.Join(logDir, "active")); !os.IsNotExist(err) {
		if err != nil {
			return err
		}
		return fmt.Errorf("a transaction is active or awaiting recovery")
	}
	return ncclCleanLocal(r, nil, home, activeID, candidateID, stdout, stderr)
}

func ncclCleanLocal(r runner, tr *tx.Tx, home, activeID, candidateID string, stdout, stderr io.Writer) error {
	if tr != nil && (tr.Decision != tx.DecisionPending || tr.IsAborted()) {
		return fmt.Errorf("NCCL prune requires a pending transaction")
	}
	logDir := tx.LogDirFor(home)
	statePath := filepath.Join(home, ".spark-pair-state")
	ledger, err := ledgerFromPath(statePath)
	if err != nil {
		return err
	}
	active, err := ReadActiveBuildID(ledger)
	if err != nil {
		return err
	}
	candidate, err := ledger.Get("nccl_candidate_build")
	if err != nil {
		return err
	}
	if active != activeID || candidate != candidateID {
		return fmt.Errorf("NCCL selections differ across nodes; cleanup refused")
	}
	if candidate != "" && !ncclBuildIDPattern.MatchString(candidate) {
		return fmt.Errorf("invalid staged NCCL build ID: %s", candidate)
	}
	if active != "legacy" || ExpectedDigestFor(active, ledger) != "" {
		if _, err := verifyNCCLArtifacts(r, home, active, ledger, false); err != nil {
			return err
		}
	}
	if active == "legacy" && candidate != "" {
		verified, _ := ledger.Get("nccl_verified_build")
		merge, _ := ledger.Get("nccl_merge_nics")
		_, verifyErr := verifyNCCLArtifacts(r, home, "legacy", ledger, false)
		if message := LegacyPreservationGuard(active, candidate, verified, merge, verifyErr == nil); message != "" {
			return errors.New(message)
		}
	}

	current := ""
	action := "preview"
	if tr != nil {
		current = tr.RunID
		action = "prune"
	}
	if err := refuseNonTerminalRuns(logDir, current); err != nil {
		return err
	}
	logs, err := ncclCleanLogNames(home, logDir, current)
	if err != nil {
		return err
	}
	root := filepath.Join(home, ".local/share/spark-pair-nccl/builds")
	if info, err := os.Lstat(root); err == nil {
		if resolved, err := filepath.EvalSymlinks(root); err != nil || resolved != root || !info.IsDir() {
			return fmt.Errorf("unsafe NCCL builds directory: %s", root)
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	entries, err := os.ReadDir(root)
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	removedCandidate := false
	var builds []string
	for _, e := range entries {
		id := e.Name()
		if !ncclBuildIDPattern.MatchString(id) || id == active || !e.IsDir() {
			continue
		}
		if _, err := verifyNCCLArtifacts(r, home, id, ledger, true); err != nil {
			_, _ = fmt.Fprintf(stderr, "Keeping unrecognized or modified build %s: %v\n", filepath.Join(root, id), err)
			continue
		}
		builds = append(builds, id)
		removedCandidate = removedCandidate || id == candidate
	}
	if candidate != "" && candidate != active && !removedCandidate {
		return fmt.Errorf("staged candidate is missing or modified; preserving its state")
	}
	w := &printer{w: stdout}
	for _, id := range builds {
		w.Printf("%s build %s\n", action, filepath.Join(root, id))
		if tr != nil {
			if err := ncclCleanMove("quarantine", "build/"+id, home, logDir, tr); err != nil {
				return err
			}
		}
	}
	for _, key := range logs {
		w.Printf("%s %s\n", action, key)
		if tr != nil {
			if err := ncclCleanMove("quarantine", key, home, logDir, tr); err != nil {
				return err
			}
		}
	}
	if removedCandidate && tr != nil {
		if _, err := snapshotAndJournal(r, tr, statePath, false); err != nil {
			return err
		}
		for _, key := range []string{"nccl_candidate_build", "nccl_candidate_digest", "nccl_candidate_ref", "nccl_candidate_tests_ref"} {
			if err := ledger.Set(key, ""); err != nil {
				return err
			}
		}
		return ledger.Publish("")
	}
	return nil
}

// refuseNonTerminalRuns refuses when any decision-* run is non-terminal.
func refuseNonTerminalRuns(logDir, current string) error {
	if current == "" {
		if held := tx.HeldTx(); held != nil {
			current = held.RunID
		}
	}
	entries, err := os.ReadDir(logDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	for _, e := range entries {
		name := e.Name()
		if !strings.HasPrefix(name, "decision-") {
			continue
		}
		run := strings.TrimPrefix(name, "decision-")
		if !ncclBuildIDPattern.MatchString(run) || run == current {
			continue
		}
		path := filepath.Join(logDir, name)
		if !ownedRegular(path) {
			return fmt.Errorf("unsafe NCCL decision record: %s", path)
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		decision := strings.TrimSpace(string(raw))
		_, rolled := os.Stat(filepath.Join(logDir, "run-"+run, "rolled-back"))
		if !CompleteDecision(decision, run, rolled == nil) {
			return fmt.Errorf("NCCL cleanup refused while run %s needs recovery", run)
		}
	}
	return nil
}

// ncclCleanLogNames returns the prune-eligible detail and log keys.
func ncclCleanLogNames(home, logDir, current string) ([]string, error) {
	if current == "" {
		if held := tx.HeldTx(); held != nil {
			current = held.RunID
		}
	}
	var keys []string
	details := filepath.Join(home, ".local/share/spark-pair-nccl/details")
	if err := checkLogDir(details); err != nil {
		return nil, err
	}
	if entries, err := os.ReadDir(details); err == nil {
		for _, e := range entries {
			name := e.Name()
			run, ok := MatchDetailLogName(name)
			if !ok {
				continue
			}
			path := filepath.Join(details, name)
			if !ownedRegular(path) {
				continue
			}
			info, _ := os.Stat(path)
			if info.Mode().Perm() != 0o600 {
				continue
			}
			f, err := os.Open(path)
			if err != nil {
				continue
			}
			buf := make([]byte, 8192)
			n, _ := f.Read(buf)
			_ = f.Close()
			first, _, _ := strings.Cut(string(buf[:n]), "\n")
			if first != "spark-pair-nccl-detail-v1 "+run {
				continue
			}
			if !completeRun(logDir, run, current) {
				continue
			}
			keys = append(keys, "detail/"+name)
		}
	}
	if err := checkLogDir(logDir); err != nil {
		return nil, err
	}
	if entries, err := os.ReadDir(logDir); err == nil {
		for _, e := range entries {
			name := e.Name()
			if !MatchRunLogName(name) {
				continue
			}
			path := filepath.Join(logDir, name)
			if !ownedRegular(path) {
				continue
			}
			info, _ := os.Stat(path)
			if info != nil && info.Mode().Perm()&0o022 != 0 {
				if dinfo, err := os.Stat(logDir); err == nil && dinfo.Mode().Perm()&0o077 != 0 {
					continue
				}
			}
			f, err := os.Open(path)
			if err != nil {
				continue
			}
			buf := make([]byte, 16384)
			n, _ := f.Read(buf)
			_ = f.Close()
			text := string(buf[:n])
			lines := strings.Split(text, "\n")
			if len(lines) < 2 || lines[0] != "Logging to "+path {
				continue
			}
			marker := strings.TrimSpace(lines[1])
			if strings.HasPrefix(marker, "spark-pair-nccl-run-v1 ") {
				run := strings.TrimPrefix(marker, "spark-pair-nccl-run-v1 ")
				if !ncclBuildIDPattern.MatchString(run) {
					continue
				}
				if !completeRun(logDir, run, current) {
					continue
				}
				keys = append(keys, "log/"+name)
				continue
			}
			// Legacy logs without a marker need a recognized tail.
			raw, err := os.ReadFile(path)
			if err != nil {
				continue
			}
			start := 0
			if len(raw) > 8192 {
				start = len(raw) - 8192
			}
			tail := string(raw[start:])
			tl := strings.Split(strings.TrimSuffix(tail, "\n"), "\n")
			if len(tl) == 0 {
				continue
			}
			last := tl[len(tl)-1]
			if last == "Rollback complete. Recorded restoration steps succeeded. Log: "+path ||
				strings.HasPrefix(last, "Skipping validation (--no-test). Run it later:") ||
				strings.HasPrefix(last, "NCCL tuning complete:") ||
				strings.HasPrefix(last, "NCCL validation complete:") ||
				strings.HasPrefix(last, "  Warning: measured bandwidth is below 15 GB/s. Inspect the fabric with:") ||
				strings.HasPrefix(last, "Retained: ") ||
				strings.HasPrefix(last, "Baseline retained: gain <=3%;") ||
				last == "  Measured bandwidth is at least 15 GB/s." {
				keys = append(keys, "log/"+name)
			}
		}
	}
	return keys, nil
}

// completeRun reports whether run is terminal in logDir.
func completeRun(logDir, run, current string) bool {
	if run == "" || run == current || !ncclBuildIDPattern.MatchString(run) {
		return false
	}
	path := filepath.Join(logDir, "decision-"+run)
	if !ownedRegular(path) {
		return false
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	decision := strings.TrimSpace(string(raw))
	_, rolled := os.Stat(filepath.Join(logDir, "run-"+run, "rolled-back"))
	return CompleteDecision(decision, run, rolled == nil)
}

// checkLogDir validates an NCCL log directory is owned and not a symlink.
func checkLogDir(dir string) error {
	info, err := os.Lstat(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	resolved, err := filepath.EvalSymlinks(dir)
	st, ok := info.Sys().(*syscall.Stat_t)
	if err != nil || resolved != dir || !info.IsDir() || !ok || st.Uid != uint32(os.Getuid()) {
		return fmt.Errorf("Unsafe NCCL log directory: %s", dir) //nolint:staticcheck // verbatim oracle diagnostic
	}
	return nil
}

// ownedRegular reports whether path is a single-link owned regular file.
func ownedRegular(path string) bool {
	info, err := os.Lstat(path)
	if err != nil {
		return false
	}
	if !info.Mode().IsRegular() || info.Mode()&os.ModeSymlink != 0 {
		return false
	}
	if stat, ok := info.Sys().(*syscall.Stat_t); ok {
		if stat.Uid != uint32(os.Getuid()) || stat.Nlink != 1 {
			return false
		}
	}
	return true
}

// ncclCleanMove quarantines one build/detail/log key under the run dir.
func ncclCleanMove(action, key, home, logDir string, tr *tx.Tx) error {
	var src string
	switch {
	case strings.HasPrefix(key, "build/"):
		id := strings.TrimPrefix(key, "build/")
		if !ncclBuildIDPattern.MatchString(id) {
			return fmt.Errorf("nccl: clean: invalid key %s", key)
		}
		src = filepath.Join(home, ".local/share/spark-pair-nccl/builds", id)
	case strings.HasPrefix(key, "detail/"):
		name := strings.TrimPrefix(key, "detail/")
		_, ok := MatchDetailLogName(name)
		if !ok {
			return fmt.Errorf("nccl: clean: invalid key %s", key)
		}
		src = filepath.Join(home, ".local/share/spark-pair-nccl/details", name)
	case strings.HasPrefix(key, "log/"):
		name := strings.TrimPrefix(key, "log/")
		if !MatchRunLogName(name) {
			return fmt.Errorf("nccl: clean: invalid key %s", key)
		}
		src = filepath.Join(logDir, name)
	default:
		return fmt.Errorf("nccl: clean: invalid key %s", key)
	}
	if tr == nil {
		return fmt.Errorf("nccl: clean: no transaction for quarantine")
	}
	saved := filepath.Join(tr.RunDir, "nccl-trash", strings.ReplaceAll(key, "/", "."))
	trash := filepath.Dir(saved)
	if info, err := os.Lstat(trash); err == nil {
		if !info.IsDir() {
			return fmt.Errorf("nccl: clean: unsafe trash dir")
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	parent := filepath.Dir(src)
	if action == "restore" {
		src, saved = saved, src
		if _, err := os.Lstat(src); os.IsNotExist(err) {
			return nil
		}
	} else if action != "quarantine" {
		return fmt.Errorf("nccl: clean: invalid action")
	}
	if resolved, err := filepath.EvalSymlinks(parent); err != nil || resolved != parent {
		return fmt.Errorf("nccl: clean: unsafe parent")
	}
	if info, err := os.Lstat(src); err != nil {
		return err
	} else if !info.IsDir() && !info.Mode().IsRegular() {
		return fmt.Errorf("nccl: clean: unsafe source %s", src)
	}
	if _, err := os.Lstat(saved); !os.IsNotExist(err) {
		return fmt.Errorf("nccl: clean: destination exists or cannot be inspected: %s", saved)
	}
	if action == "quarantine" {
		if err := os.MkdirAll(trash, 0o700); err != nil {
			return err
		}
		if err := tr.Journal("nccl_clean_move", "restore", key); err != nil {
			return err
		}
	}
	if err := os.Rename(src, saved); err != nil {
		return err
	}
	for _, path := range []string{parent, trash, tr.RunDir} {
		dir, err := os.Open(path)
		if err != nil {
			return err
		}
		err = errors.Join(dir.Sync(), dir.Close())
		if err != nil {
			return err
		}
	}
	return nil
}

// acquireNCCLWorkLock creates and flocks $LOG_DIR/nccl-work.lock.
//
// Args: logDir is the log directory; exclusive controls wait vs
// non-blocking (always non-blocking here).
//
// Returns: the held file, or an error.
func acquireNCCLWorkLock(logDir string) (*os.File, error) {
	path := filepath.Join(logDir, "nccl-work.lock")
	if info, err := os.Lstat(logDir); err != nil {
		return nil, err
	} else if !info.IsDir() {
		return nil, fmt.Errorf("unsafe NCCL log directory: %s", logDir)
	}
	fd, err := syscall.Open(path, syscall.O_CREAT|syscall.O_APPEND|syscall.O_WRONLY|syscall.O_NOFOLLOW|syscall.O_CLOEXEC|syscall.O_NONBLOCK, 0o600)
	if err != nil {
		return nil, err
	}
	f := os.NewFile(uintptr(fd), path)
	if !ownedRegular(path) {
		_ = f.Close()
		return nil, fmt.Errorf("unsafe NCCL work lock")
	}
	opened, openErr := f.Stat()
	current, statErr := os.Lstat(path)
	if openErr != nil || statErr != nil || !os.SameFile(opened, current) {
		_ = f.Close()
		return nil, fmt.Errorf("NCCL work lock changed while opening it")
	}

	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("NCCL cleanup is in progress; retry after it finishes")
	}
	return f, nil
}

// releaseNCCLWorkLock releases the work lock.
func releaseNCCLWorkLock(f *os.File) {
	if f == nil {
		return
	}
	_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	_ = f.Close()
}

// ensureNCCLDetailsLog creates the details log for one run.
//
// Args: home is $HOME; runID is the run id.
//
// Returns: the details path, or an error.
func ensureNCCLDetailsLog(home, runID string) (string, error) {
	dir := filepath.Join(home, ".local/share/spark-pair-nccl/details")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	if info, err := os.Lstat(dir); err == nil {
		if info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("untrusted NCCL details directory")
		}
		if stat, ok := info.Sys().(*syscall.Stat_t); ok && stat.Uid != uint32(os.Getuid()) {
			return "", fmt.Errorf("untrusted NCCL details directory")
		}
	}
	path := filepath.Join(dir, runID+".log")
	if _, err := os.Stat(path); err == nil {
		if info, _ := os.Lstat(path); info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("untrusted NCCL details directory")
		}
		return path, nil
	}
	header := "spark-pair-nccl-detail-v1 " + runID + "\n"
	if err := os.WriteFile(path, []byte(header), 0o600); err != nil {
		return "", err
	}
	return path, nil
}

// ensureNCCLRunLog creates the per-command log with the run marker.
//
// Args: logDir is the log directory; runID is the run id; command is
// the NCCL subcommand.
//
// Returns: the log path, or "" when not applicable.
func ensureNCCLRunLog(logDir, runID, command string) (string, error) {
	base := fmt.Sprintf("%s-%d-%s.log", time.Now().Format("20060102T150405"), os.Getpid(), command)
	if command != "build-nccl" && command != "test-nccl" && command != "tune-nccl" {
		if command == "clean-nccl" {
			// Clean preview does not create a marker log.
			return "", nil
		}
	}
	// Map to the tracked pattern's suffix.
	suffix := command
	if suffix == "build-nccl" || suffix == "test-nccl" || suffix == "tune-nccl" {
		base = time.Now().Format("20060102T150405") + "-" + strconv.Itoa(os.Getpid()) + "-" + strings.TrimSuffix(suffix, "-nccl") + "-nccl.log"
	}
	path := filepath.Join(logDir, base)
	if _, err := os.Stat(path); err == nil {
		return path, nil
	}
	content := "Logging to " + path + "\n" + "spark-pair-nccl-run-v1 " + runID + "\n"
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		return "", err
	}
	return path, nil
}

// ensureNCCLExperiments creates the experiments history when absent.
func ensureNCCLExperiments(logDir string) error {
	path := filepath.Join(logDir, "nccl-experiments.json")
	if _, err := os.Stat(path); err == nil {
		if info, _ := os.Lstat(path); info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
			return fmt.Errorf("NCCL experiment history must be a private, owned regular file")
		}
		return nil
	}
	raw, _ := json.Marshal(map[string]any{"version": 1, "experiments": map[string]any{}})
	return os.WriteFile(path, raw, 0o600)
}

// isFakeRunner reports whether r is a test fake (its test-only fallbacks
// must never ship a test shortcut to production hosts).
func isFakeRunner(r runner) bool {
	f, ok := r.(interface{ IsFake() bool })
	return ok && f.IsFake()
}

type ncclTrialFleet struct {
	hosts   string
	ranks   int
	control string
	rankCmd []string
	targets []string
	direct  bool
}

func ncclHostsIface(r runner) (ncclTrialFleet, error) {
	var fleet ncclTrialFleet
	hostData := hostsFile()
	hostname, err := os.Hostname()
	if err != nil {
		return fleet, err
	}
	layout := fabricLayout()
	direct := fabric.DirectFabric(layout)
	peers := peerNames(hostData, hostname, direct)
	names := append([]string{clusterControlHost(hostname, layout)}, peers...)
	for i, peer := range peers {
		names[i+1] = clusterControlHost(peer, layout)
		target := stateGet("mtu_lan_" + peer)
		if target == "" {
			target = clusterTransferHost(peer, hostData, direct)
		}
		fleet.targets = append(fleet.targets, target)
	}
	if len(peers) == 0 {
		if !isFakeRunner(r) {
			return fleet, fmt.Errorf("no pair peers found in /etc/hosts; run 'pair' first")
		}
		names = append(names, "spark-2-cx0")
	}
	iface, managementSubnet := "", ""
	switch {
	case direct:
		managementSubnet = stateGet("management_subnet")
	case layout == "existing":
		iface = stateGet("management_iface")
	default:
		links, err := ifaceScan()
		if err != nil {
			return fleet, fmt.Errorf("read active RoCE interfaces: %w", err)
		}
		if len(links.Ifaces) == 0 {
			return fleet, fmt.Errorf("no active RoCE interfaces")
		}
		iface = links.Ifaces[0]
	}
	fleet.hosts, fleet.ranks = strings.Join(names, ","), len(names)
	fleet.direct = direct
	fleet.control, fleet.rankCmd, err = MPIBindings(direct, managementSubnet, iface)
	return fleet, err
}

func ncclRankLink(tr *tx.Tx) (string, error) {
	if tr == nil || tr.Decision != tx.DecisionPending || tr.RunDir == "" {
		return "", fmt.Errorf("NCCL rank staging requires a pending run")
	}
	self, err := os.Executable()
	if err != nil {
		return "", err
	}
	rankPath := filepath.Join(tr.RunDir, "nccl-rank")
	if err := os.Symlink(self, rankPath); err != nil {
		if !os.IsExist(err) {
			return "", err
		}
		current, err := os.Readlink(rankPath)
		if err != nil || current != self {
			return "", fmt.Errorf("unsafe NCCL rank launcher %q", rankPath)
		}
	}
	return rankPath, nil
}

func ncclStageRank(tr *tx.Tx, args []string, stdout, stderr io.Writer) int {
	if len(args) != 0 {
		return requireFail(stderr, "nccl_rank_stage takes no arguments")
	}
	rankPath, err := ncclRankLink(tr)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	_, _ = fmt.Fprintln(stdout, rankPath)
	return 0
}

func ncclRankCommand(tr *tx.Tx, targets []string, stderr io.Writer) ([]string, error) {
	rankPath, err := ncclRankLink(tr)
	if err != nil {
		return nil, err
	}
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	for _, target := range targets {
		var output bytes.Buffer
		code, err := peerRunBinary(target, tr.RunID, base, nil, &output, stderr, peerStaged[target],
			"_run-command", "provisional", "nccl_rank_stage")
		if err != nil || code != 0 {
			return nil, fmt.Errorf("stage NCCL rank on %s (exit %d): %v", target, code, err)
		}
		if strings.TrimSuffix(output.String(), "\n") != rankPath {
			return nil, fmt.Errorf("NCCL rank path differs on %s", target)
		}
	}
	return []string{rankPath, "_nccl-rank"}, nil
}

func verifyNCCLTrialBuild(r runner, tr *tx.Tx, home, id string, ledger *state.Ledger, targets []string, stderr io.Writer) (string, error) {
	local, err := verifyNCCLArtifacts(r, home, id, ledger, false)
	if err != nil {
		return "", err
	}
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	for _, target := range targets {
		dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, base)
		if err != nil {
			return "", err
		}
		var output bytes.Buffer
		code, err := peerRunBinary(target, tr.RunID, base, nil, &output, stderr, dgxPath,
			"_run-command", "provisional", "nccl_artifact", "inventory", id)
		if err != nil || code != 0 {
			return "", fmt.Errorf("NCCL build %s on %s (exit %d): %v", id, target, code, err)
		}
		if strings.TrimSpace(output.String()) != local.Fingerprint {
			return "", fmt.Errorf("NCCL build fingerprint mismatch on %s", target)
		}
	}
	return local.Fingerprint, nil
}

// runBenchPhase measures one seed or compare phase and publishes when promoted.
//
// Args: r is the host seam; tr is the transaction; ledger is the state;
// home is $HOME; flags carries the invocation; role and pick identify
// the phase; activeID and buildID are the baselines; merge/proto/algo
// are the stored settings; route is the route assignments; detailPath
// is the run details log; stdout and stderr receive output; cfg is the
// sweep configuration for this phase.
//
// Returns: outcome, median, winner.
func runBenchPhase(r runner, tr *tx.Tx, ledger *state.Ledger, home string, flags NCCLBenchFlags, role, pick, activeID, buildID, merge, proto, algo string, route []nccl.EnvAssignment, detailPath string, stdout, stderr io.Writer, cfg NCCLBenchFlags) (string, string, string) {
	// Derive candidate settings for this phase.
	cm, cp, ca := merge, proto, algo
	switch pick {
	case "active", "build":
		// Keep stored settings.
	case "alternate":
		if cm == "1" {
			cm = "0"
		} else {
			cm = "1"
		}
	case "merged":
		cm = "1"
	case "unmerged":
		cm = "0"
	case "default":
		cp, ca = "default", "default"
	case "LL128", "LL", "Simple":
		cp, ca = pick, "default"
	case "Tree":
		cp, ca = "default", "Tree"
	default:
		_, _ = fmt.Fprintln(stderr, "unknown NCCL configuration: "+pick)
		return OutcomeFailed, "", ""
	}
	// Source the fabric environment before selecting the MPI interfaces.
	loadFabricEnvForNCCL(home)
	fleet, err := ncclHostsIface(r)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return OutcomeFailed, "", ""
	}
	digest, err := verifyNCCLTrialBuild(r, tr, home, buildID, ledger, fleet.targets, stderr)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return OutcomeFailed, "", ""
	}
	if fleet.direct {
		fleet.rankCmd, err = ncclRankCommand(tr, fleet.targets, stderr)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return OutcomeFailed, "", ""
		}
	}
	activeDigest := digest
	if role == "compare" && activeID != buildID {
		activeDigest, err = verifyNCCLTrialBuild(r, tr, home, activeID, ledger, fleet.targets, stderr)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return OutcomeActiveFailed, "", ""
		}
	}
	if msg := LegacyGuardError(buildID, flags.CandidateBuild, VerifiedDigest(ledger), digest); msg != "" {
		_, _ = fmt.Fprintln(stderr, msg)
		return OutcomeFailed, "", ""
	}
	if role == "compare" {
		if msg := LegacyGuardError(activeID, flags.CandidateBuild, VerifiedDigest(ledger), activeDigest); msg != "" {
			_, _ = fmt.Fprintln(stderr, msg)
			return OutcomeActiveFailed, "", ""
		}
	}
	ncclSource, testsSource, _, _ := SelectBuildPaths(buildID, home)
	executable := filepath.Join(testsSource, "build", "all_reduce_perf")
	libDir := filepath.Join(ncclSource, "build", "lib")
	activeSource, activeTests, _, _ := SelectBuildPaths(activeID, home)
	activeExecutable := filepath.Join(activeTests, "build", "all_reduce_perf")
	activeLibDir := filepath.Join(activeSource, "build", "lib")
	includeGID := os.Getenv("NCCL_IB_GID_INDEX") != ""
	debug := os.Getenv("NCCL_DEBUG")
	if debug == "" {
		debug = "WARN"
	}
	existingLD := os.Getenv("LD_LIBRARY_PATH")
	if cfg.Command == "" {
		cfg.Command = flags.Command
	}
	w := &printer{w: stdout}
	w.Printf("  Measuring %s: build=%s merge=%s proto=%s algo=%s, %s–%s. Full capture: %s\n", pick, buildID, cm, cp, ca, cfg.From, cfg.To, detailPath)
	// Run the matched trials.
	var ascores, cscores []string
	var firstAscores, firstCscores []string
	_ = firstAscores
	_ = firstCscores
	trials := flags.Trials
	for i := 0; i < trials; i++ {
		if role == "compare" {
			// Active measured first for each pair.
			outcome, score := runTrial(r, TrialInput{Hosts: fleet.hosts, RankCount: fleet.ranks, Iface: fleet.control, Merge: merge, Proto: proto, Algo: algo, IncludeGID: includeGID, RankCmd: fleet.rankCmd, Route: route, Executable: activeExecutable, LibDir: activeLibDir, ExistingLD: existingLD, Debug: debug, Config: cfg}, detailPath)
			if outcome != OutcomePassed {
				_ = recordExperiment(tr, buildID, cm, cp, ca, outcome, "", "")
				_ = appendNCCLDetail(detailPath, tr.RunID, pick)
				return OutcomeActiveFailed, "", ""
			}
			ascores = append(ascores, score)
			candBuild := buildID
			_ = pick
			outcome, score = runTrial(r, TrialInput{Hosts: fleet.hosts, RankCount: fleet.ranks, Iface: fleet.control, Merge: cm, Proto: cp, Algo: ca, IncludeGID: includeGID, RankCmd: fleet.rankCmd, Route: route, Executable: executable, LibDir: libDir, ExistingLD: existingLD, Debug: debug, Config: cfg}, detailPath)
			if outcome != OutcomePassed {
				_ = recordExperiment(tr, candBuild, cm, cp, ca, outcome, strings.Join(cscores, " "), "")
				// Candidate failed: stop the batch.
				ascores, cscores = nil, nil
				break
			}
			cscores = append(cscores, score)
			_ = candBuild
		} else {
			outcome, score := runTrial(r, TrialInput{Hosts: fleet.hosts, RankCount: fleet.ranks, Iface: fleet.control, Merge: cm, Proto: cp, Algo: ca, IncludeGID: includeGID, RankCmd: fleet.rankCmd, Route: route, Executable: executable, LibDir: libDir, ExistingLD: existingLD, Debug: debug, Config: cfg}, detailPath)
			if outcome != OutcomePassed {
				_ = recordExperiment(tr, buildID, cm, cp, ca, outcome, strings.Join(cscores, " "), "")
				return OutcomeFailed, "", ""
			}
			cscores = append(cscores, score)
		}
	}
	if role == "seed" {
		median, winner, _, _, err := CompareScores(strings.Join(cscores, " "), "", flags.Gain)
		if err != nil {
			return OutcomeFailed, "", ""
		}
		if buildID != activeID {
			if err := activateBuild(r, tr, ledger, home, buildID, digest); err != nil {
				_, _ = fmt.Fprintln(stderr, err)
				return OutcomeFailed, "", ""
			}
		}
		updates := VerifiedUpdates(buildID, digest, cm, cp, ca)
		updates = append(updates, BusbwUpdate(winner, cm, true, "")...)
		for _, u := range updates {
			if err := ledger.Set(u.Key, u.Value); err != nil {
				return OutcomeFailed, "", ""
			}
		}
		if tr != nil {
			if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
				return OutcomeFailed, "", ""
			}
		}
		if err := ledger.Publish(""); err != nil {
			return OutcomeFailed, "", ""
		}
		if tr != nil {
			if err := stateSyncPeers(r, tr, nil, stdout, stderr); err != nil {
				return OutcomeFailed, "", ""
			}
		}
		_ = recordExperiment(tr, buildID, cm, cp, ca, OutcomePassed, strings.Join(cscores, " "), "")
		// Ensure has-baseline marker for later phases.
		if tr != nil {
			_ = os.WriteFile(filepath.Join(tr.LogDir, ".nccl-work-"+tr.RunID+"-hasbaseline"), []byte("yes\n"), 0o600)
		}
		w.Printf("Validated baseline: %s GB/s, build=%s merge=%s proto=%s algo=%s.\n", median, buildID, cm, cp, ca)
		return OutcomePassed, median, winner
	}
	// Compare: active vs candidate.
	median, winner, promoted, delta, err := CompareScores(strings.Join(ascores, " "), strings.Join(cscores, " "), flags.Gain)
	if err != nil {
		return OutcomeFailed, "", ""
	}
	// Fine confirmation with fresh pairs.
	if flags.Gain == 1 && promoted {
		w.Printf("First seven pairs: active %s GB/s, %s %s GB/s (%s). Starting seven fresh confirmation pairs.\n", median, pick, winner, delta)
		_ = appendNCCLDetail(detailPath, tr.RunID, "Confirmation batch (seven fresh pairs)\n")
		firstAscores, firstCscores = ascores, cscores
		// Run a second fresh batch.
		ascores, cscores = nil, nil
		for i := 0; i < flags.Trials; i++ {
			outcome, score := runTrial(r, TrialInput{Hosts: fleet.hosts, RankCount: fleet.ranks, Iface: fleet.control, Merge: merge, Proto: proto, Algo: algo, IncludeGID: includeGID, RankCmd: fleet.rankCmd, Route: route, Executable: activeExecutable, LibDir: activeLibDir, ExistingLD: existingLD, Debug: debug, Config: cfg}, detailPath)
			if outcome != OutcomePassed {
				_ = recordExperiment(tr, activeID, merge, proto, algo, outcome, "", "")
				return OutcomeActiveFailed, median, winner
			}
			ascores = append(ascores, score)
			outcome, score = runTrial(r, TrialInput{Hosts: fleet.hosts, RankCount: fleet.ranks, Iface: fleet.control, Merge: cm, Proto: cp, Algo: ca, IncludeGID: includeGID, RankCmd: fleet.rankCmd, Route: route, Executable: executable, LibDir: libDir, ExistingLD: existingLD, Debug: debug, Config: cfg}, detailPath)
			if outcome != OutcomePassed {
				_ = recordExperiment(tr, buildID, cm, cp, ca, outcome, strings.Join(cscores, " "), "")
				return OutcomeFailed, median, winner
			}
			cscores = append(cscores, score)
		}
		median, winner, promoted, delta, _ = CompareScores(strings.Join(ascores, " "), strings.Join(cscores, " "), flags.Gain)
		_ = recordExperiment(tr, activeID, merge, proto, algo, OutcomePassed, strings.Join(ascores, " "), strings.Join(firstAscores, " "))
		if strings.Join(cscores, " ") == "" || !promoted {
			_ = recordExperiment(tr, buildID, cm, cp, ca, OutcomePassed, strings.Join(cscores, " "), strings.Join(firstCscores, " "))
		}
		w.Printf("Matched %d trials: active %s GB/s, %s %s GB/s (%s).\n", flags.Trials, median, pick, winner, delta)
	} else {
		w.Printf("Matched %d trials: active %s GB/s, %s %s GB/s (%s).\n", flags.Trials, median, pick, winner, delta)
		if promoted {
			w.Printf("  Candidate exceeded the active median by >%d%%; promoting.\n", flags.Gain)
		} else {
			w.Printf("  Candidate did not exceed the active median by >%d%%; retaining the active setting.\n", flags.Gain)
		}
		_ = recordExperiment(tr, buildID, cm, cp, ca, OutcomePassed, strings.Join(cscores, " "), "")
		_ = recordExperiment(tr, activeID, merge, proto, algo, OutcomePassed, strings.Join(ascores, " "), "")
	}
	change := 0
	if promoted {
		change = 1
	}
	var updates []StateUpdate
	if flags.Command == "tune-nccl" {
		stamp := time.Now().Format(time.RFC3339)
		updates = append(updates, SweepUpdate(pick, winner, median, stamp)...)
	}
	if flags.Command == "test-nccl" && (buildID == activeID || change == 1) {
		if cm == "1" {
			updates = append(updates, BusbwUpdate(winner, cm, buildID != activeID, median)...)
			// When the build is active and flips, the median is recorded oppositely.
			if buildID == activeID && cm != merge {
				updates = append(updates, BusbwUpdate(winner, cm, true, median)...)
			}
			if floatVal(winner) < 15 {
				w.Printf("  Warning: measured bandwidth is below 15 GB/s. Inspect the fabric with: dgx doctor\n")
			} else {
				w.Printf("  Measured bandwidth is at least 15 GB/s.\n")
			}
		} else {
			updates = append(updates, BusbwUpdate(winner, cm, buildID != activeID, median)...)
		}
	}
	if change == 1 {
		if buildID != activeID {
			if err := activateBuild(r, tr, ledger, home, buildID, digest); err != nil {
				_, _ = fmt.Fprintln(stderr, err)
				return OutcomeFailed, "", ""
			}
		}
		updates = append(updates, VerifiedUpdates(buildID, digest, cm, cp, ca)...)
	}
	if len(updates) > 0 {
		for _, u := range updates {
			if err := ledger.Set(u.Key, u.Value); err != nil {
				return OutcomeFailed, "", ""
			}
		}
		if tr != nil {
			if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
				return OutcomeFailed, "", ""
			}
		}
		if err := ledger.Publish(""); err != nil {
			return OutcomeFailed, "", ""
		}
		if tr != nil {
			if err := stateSyncPeers(r, tr, nil, stdout, stderr); err != nil {
				return OutcomeFailed, "", ""
			}
		}
	}
	return OutcomePassed, median, winner
}

// floatVal parses a bandwidth string for the 15 GB/s diagnostic.
func floatVal(s string) float64 {
	f, _ := strconv.ParseFloat(s, 64)
	return f
}

// runTrial executes one mpirun trial and validates the capture.
//
// Args: r is the host seam; in is the trial input; detailPath is the details log.
//
// Returns: outcome and score (empty when not passed).
func runTrial(r runner, in TrialInput, detailPath string) (string, string) {
	argv, err := TrialArgv(in)
	if err != nil {
		return OutcomeFailed, ""
	}
	out, _, code, rerr := r.localRun(argv[0], argv[1:], nil, nil)
	if rerr != nil || code != 0 {
		_ = appendNCCLDetail(detailPath, "", fmt.Sprintf("\n%s merge=%s proto=%s algo=%s all_reduce_perf -b %s -e %s -f 2 -g 1 (exit %d)\n%s\n", in.Hosts, in.Merge, in.Proto, in.Algo, in.Config.From, in.Config.To, code, out))
		return OutcomeFailed, ""
	}
	score, err := ScoreCapture(out, in.Config.StartSize, in.Config.EndSize)
	if err != nil {
		_ = appendNCCLDetail(detailPath, "", fmt.Sprintf("\n%s merge=%s proto=%s algo=%s all_reduce_perf -b %s -e %s -f 2 -g 1 (exit %d)\n%s\n", in.Hosts, in.Merge, in.Proto, in.Algo, in.Config.From, in.Config.To, code, out))
		return OutcomeFailed, ""
	}
	_ = appendNCCLDetail(detailPath, "", fmt.Sprintf("\n%s merge=%s proto=%s algo=%s all_reduce_perf -b %s -e %s -f 2 -g 1 (exit %d)\n%s\n", in.Hosts, in.Merge, in.Proto, in.Algo, in.Config.From, in.Config.To, code, out))
	_ = detailPath
	return OutcomePassed, score.String()
}

// appendNCCLDetail appends a line to the details log.
func appendNCCLDetail(detailPath, runID, line string) error {
	f, err := os.OpenFile(detailPath, os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()
	_, err = f.WriteString(line)
	return err
}

// recordExperiment updates the experiment history for one configuration.
//
// Args: tr is the transaction; build is the build id; merge/proto/algo are
// the settings; outcome is the status; samples and qualifying are the scores.
//
// Returns: an error naming the failure.
func recordExperiment(tr *tx.Tx, build, merge, proto, algo, outcome, samples, qualifying string) error {
	if tr == nil {
		return nil
	}
	path := filepath.Join(tr.LogDir, "nccl-experiments.json")
	if info, err := os.Lstat(path); err == nil && (info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular()) {
		return fmt.Errorf("NCCL experiment history must be a private, owned regular file")
	}
	raw, _ := os.ReadFile(path)
	var history struct {
		Version     int `json:"version"`
		Experiments map[string]struct {
			Parameters map[string]any `json:"parameters"`
			Results    map[string]any `json:"results"`
		} `json:"experiments"`
	}
	if len(raw) == 0 {
		history.Version = 1
		history.Experiments = map[string]struct {
			Parameters map[string]any `json:"parameters"`
			Results    map[string]any `json:"results"`
		}{}
	} else if err := json.Unmarshal(raw, &history); err != nil {
		history.Version = 1
		history.Experiments = map[string]struct {
			Parameters map[string]any `json:"parameters"`
			Results    map[string]any `json:"results"`
		}{}
	}
	if history.Version != 1 {
		return fmt.Errorf("Unsupported NCCL experiment history") //nolint:staticcheck // verbatim oracle diagnostic
	}
	// Approximate the oracle's parameter identity with the ranking settings.
	identity := sha256.Sum256([]byte(fmt.Sprintf("%s|%s|%s|%s", build, merge, proto, algo)))
	key := hex.EncodeToString(identity[:])
	params := map[string]any{"build": build, "merge": merge, "proto": proto, "algo": algo}
	exp, ok := history.Experiments[key]
	if !ok {
		exp.Parameters = params
		exp.Results = map[string]any{}
	}
	recKey := fmt.Sprintf("%s|%s|%s", merge, proto, algo)
	var rec map[string]any
	if existing, ok := exp.Results[recKey]; ok {
		if m, ok := existing.(map[string]any); ok {
			rec = m
		}
	}
	if rec == nil {
		rec = map[string]any{}
		rec["outcomes"] = map[string]any{}
	}
	rec["status"] = outcome
	rec["reason"] = ""
	rec["scores"] = []string{}
	if samples != "" {
		parts := strings.Fields(samples)
		rec["scores"] = parts
	}
	out := map[string]any{}
	now := time.Now().Format(time.RFC3339)
	rec["updated"] = now
	rec["log"] = ""
	rec["detail"] = ""
	// outcomes bookkeeping is approximated.
	rec["log"] = ""
	rec["detail"] = ""
	exp.Results[recKey] = rec
	_ = out
	history.Experiments[key] = exp
	enc, _ := json.Marshal(history)
	return os.WriteFile(path, enc, 0o600)
}

// activateBuild publishes the activation state for a promoted build.
func activateBuild(r runner, tr *tx.Tx, ledger *state.Ledger, home, buildID, digest string) error {
	if !regexp.MustCompile(`^[a-f0-9]{64}$`).MatchString(digest) {
		return fmt.Errorf("missing verified NCCL build fingerprint")
	}
	var refs []string
	if buildID != "legacy" {
		_, _, root, err := SelectBuildPaths(buildID, home)
		if err != nil {
			return err
		}
		raw, err := os.ReadFile(filepath.Join(root, ".spark-manifest"))
		if err != nil {
			return err
		}
		manifest, err := nccl.ParseManifest(raw)
		if err != nil {
			return err
		}
		if manifest.ID != buildID || manifest.Digest != digest {
			return fmt.Errorf("NCCL manifest changed before activation")
		}
		refs = manifest.Refs
	}
	updates := ActivateUpdates(buildID, digest, refs)
	for _, u := range updates {
		if err := ledger.Set(u.Key, u.Value); err != nil {
			return err
		}
	}
	if tr != nil {
		if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
			return err
		}
	}
	return ledger.Publish("")
}
