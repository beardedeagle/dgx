// build-nccl, test-nccl, tune-nccl, clean-nccl: NCCL lifecycle
// orchestration (cmd_build_nccl, nccl_benchmark, cmd_clean_nccl).
//
// The NCCL commands validate flags and execute through the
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
	"fmt"
	"io"
	"regexp"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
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
	// Mirrors grep -Eq '^export DGX_NODE_INDEX=(\"1\"|1)$'.
	for _, line := range strings.Split(fabricEnv, "\n") {
		if line == `export DGX_NODE_INDEX=1` || line == `export DGX_NODE_INDEX="1"` {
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

// isFakeRunner reports whether r is a test fake (its test-only fallbacks
// must never ship a test shortcut to production hosts).
func isFakeRunner(r runner) bool {
	f, ok := r.(interface{ IsFake() bool })
	return ok && f.IsFake()
}
