package commands

import (
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"github.com/beardedeagle/dgx/internal/tx"
)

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

func ncclSweepCandidates(command, explicit string, fleet *ncclTrialFleet) ([]string, error) {
	candidates := CandidateOrder(command, explicit)
	if fleet == nil || !fleet.policy.ring || command != "tune-nccl" {
		return candidates, nil
	}
	if explicit == "Tree" {
		return nil, fmt.Errorf("tune-nccl: Tree is unavailable on a verified cycle because its NCCL algorithm must be Ring")
	}
	return slices.DeleteFunc(candidates, func(pick string) bool { return pick == "Tree" }), nil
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
	if last != OutcomeFailed && last != OutcomeKnownFailure && last != outcomeEvidenceFailed {
		return false
	}
	return !hasBaseline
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
	tr, aerr := tx.Arm(logDir, os.Getenv("DGX_RUN_ID"))
	if aerr != nil {
		_, _ = fmt.Fprintln(stderr, aerr.Error())
		return 1
	}
	fleet, err := prepareNCCLTopology(r, home, stdout)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	candidates, err := ncclSweepCandidates(command, flags.Explicit, fleet)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if fleet != nil && plannedEvidencePrefix(route) == "" {
		return requireFail(stderr, "NCCL ring evidence requires a planned subnet prefix; re-pair with dgx")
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
	seedOutcome, _, _ := runBenchPhase(r, tr, ledger, home, fleet, flags, "seed", "active", activeID, seedID, merge, proto, algo, route, detailPath, stdout, stderr, seedCfg)
	if seedOutcome == OutcomeFailed || seedOutcome == OutcomeKnownFailure || seedOutcome == outcomeEvidenceFailed {
		if SeedAlternateNeeded(seedOutcome, hasBaseline) {
			w.Printf("Initial configuration failed. Validating the other merge mode independently.\n")
			outcome, _, _ := runBenchPhase(r, tr, ledger, home, fleet, flags, "seed", "alternate", activeID, seedID, merge, proto, algo, route, detailPath, stdout, stderr, seedCfg)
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
	readIncumbent := func() error {
		var err error
		if activeID, err = ReadActiveBuildID(ledger); err != nil {
			return err
		}
		if proto, err = ledger.Get("nccl_proto"); err != nil {
			return err
		}
		if algo, err = ledger.Get("nccl_algo"); err != nil {
			return err
		}
		verdict, err := ledger.Get("nccl_merge_nics")
		if err != nil {
			return err
		}
		merge = "0"
		if verdict == "retained" {
			merge = "1"
		}
		return nil
	}
	if err := readIncumbent(); err != nil {
		return requireFail(stderr, err.Error())
	}
	// Compare staged build for test-nccl.
	if benchBuild != "" && benchBuild != activeID {
		cfg := flags
		if command == "tune-nccl" {
			cfg.StartSize, cfg.EndSize, cfg.From, cfg.To = flags.SeedStartSize, flags.SeedEndSize, flags.SeedFrom, flags.SeedTo
		} else {
			cfg.StartSize, cfg.EndSize, cfg.From, cfg.To = flags.StartSize, flags.EndSize, flags.From, flags.To
		}
		outcome, _, _ := runBenchPhase(r, tr, ledger, home, fleet, flags, "compare", "build", activeID, benchBuild, merge, proto, algo, route, detailPath, stdout, stderr, cfg)
		if strings.Contains(outcome, "failed") {
			return 1
		}
		if err := readIncumbent(); err != nil {
			return requireFail(stderr, err.Error())
		}
		if activeID != benchBuild {
			return 0
		}
	}
	// Candidate sweep.
	if command == "test-nccl" {
		for _, pick := range candidates {
			cfg := flags
			outcome, _, _ := runBenchPhase(r, tr, ledger, home, fleet, flags, "compare", pick, activeID, activeID, merge, proto, algo, route, detailPath, stdout, stderr, cfg)
			if outcome == OutcomeActiveFailed || outcome == outcomeEvidenceFailed {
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
			outcome, _, _ := runBenchPhase(r, tr, ledger, home, fleet, flags, "compare", pick, activeID, activeID, merge, proto, algo, route, detailPath, stdout, stderr, cfg)
			switch outcome {
			case OutcomeSkipped:
				continue
			case OutcomeDeferred:
				deferred = append(deferred, pick)
				continue
			case OutcomeActiveFailed, outcomeEvidenceFailed:
				return 1
			case OutcomeFailed:
				failed = 1
			case OutcomePassed:
				if err := readIncumbent(); err != nil {
					return requireFail(stderr, err.Error())
				}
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
