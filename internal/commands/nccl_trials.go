package commands

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

const outcomeEvidenceFailed = "evidence-failed"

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
func runBenchPhase(r runner, tr *tx.Tx, ledger *state.Ledger, home string, planned *ncclTrialFleet, flags NCCLBenchFlags, role, pick, activeID, buildID, merge, proto, algo string, route []nccl.EnvAssignment, detailPath string, stdout, stderr io.Writer, cfg NCCLBenchFlags) (string, string, string) {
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
	var fleet ncclTrialFleet
	if planned == nil {
		var err error
		fleet, err = ncclHostsIface(r, nil)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return OutcomeFailed, "", ""
		}
	} else {
		fleet = *planned
	}
	algo = fleet.policy.algorithm(algo, nil)
	ca = fleet.policy.algorithm(ca, nil)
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
	trial := func(sample int, merge, proto, algo, executable, libDir string) (string, string) {
		in := TrialInput{Hosts: fleet.hosts, RankCount: fleet.ranks, Iface: fleet.control, Merge: merge,
			Proto: proto, Algo: algo, IncludeGID: includeGID, RankCmd: fleet.rankCmd, Route: route,
			Executable: executable, LibDir: libDir, ExistingLD: existingLD, Debug: debug, Config: cfg, policy: fleet.policy}
		if sample == 0 {
			in.evidence = fleet.cycle
		}
		return runTrial(r, in, detailPath, stderr)
	}
	// Run the matched trials.
	var ascores, cscores []string
	var firstAscores, firstCscores []string
	_ = firstAscores
	_ = firstCscores
	trials := flags.Trials
	for i := 0; i < trials; i++ {
		if role == "compare" {
			// Active measured first for each pair.
			outcome, score := trial(i, merge, proto, algo, activeExecutable, activeLibDir)
			if outcome != OutcomePassed {
				_ = recordExperiment(tr, buildID, cm, cp, ca, outcome, "", "")
				_ = appendNCCLDetail(detailPath, tr.RunID, pick)
				if outcome == outcomeEvidenceFailed {
					return outcome, "", ""
				}
				return OutcomeActiveFailed, "", ""
			}
			ascores = append(ascores, score)
			candBuild := buildID
			_ = pick
			outcome, score = trial(i, cm, cp, ca, executable, libDir)
			if outcome != OutcomePassed {
				_ = recordExperiment(tr, candBuild, cm, cp, ca, outcome, strings.Join(cscores, " "), "")
				if outcome == outcomeEvidenceFailed {
					return outcome, "", ""
				}
				// Candidate failed: stop the batch.
				ascores, cscores = nil, nil
				break
			}
			cscores = append(cscores, score)
			_ = candBuild
		} else {
			outcome, score := trial(i, cm, cp, ca, executable, libDir)
			if outcome != OutcomePassed {
				_ = recordExperiment(tr, buildID, cm, cp, ca, outcome, strings.Join(cscores, " "), "")
				return outcome, "", ""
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
			outcome, score := trial(i, merge, proto, algo, activeExecutable, activeLibDir)
			if outcome != OutcomePassed {
				_ = recordExperiment(tr, activeID, merge, proto, algo, outcome, "", "")
				if outcome == outcomeEvidenceFailed {
					return outcome, median, winner
				}
				return OutcomeActiveFailed, median, winner
			}
			ascores = append(ascores, score)
			outcome, score = trial(i, cm, cp, ca, executable, libDir)
			if outcome != OutcomePassed {
				_ = recordExperiment(tr, buildID, cm, cp, ca, outcome, strings.Join(cscores, " "), "")
				return outcome, median, winner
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
// Args: r is the host seam; in is the trial input; detailPath is the details log;
// diagnostics receives ring evidence failures and device overrides.
//
// Returns: outcome and score (empty when not passed).
func runTrial(r runner, in TrialInput, detailPath string, diagnostics io.Writer) (string, string) {
	prefix := plannedEvidencePrefix(in.Route)
	if in.evidence != nil && prefix == "" {
		_, _ = fmt.Fprintln(diagnostics, "NCCL ring evidence requires a planned subnet prefix")
		return outcomeEvidenceFailed, ""
	}
	argv, err := TrialArgv(in)
	if err != nil {
		return OutcomeFailed, ""
	}
	out, stderr, code, rerr := r.localRun(argv[0], argv[1:], nil, nil)
	capture := fmt.Sprintf("\n%s merge=%s proto=%s algo=%s all_reduce_perf -b %s -e %s -f 2 -g 1 (exit %d)\n%s\n", in.Hosts, in.Merge, in.Proto, in.Algo, in.Config.From, in.Config.To, code, out)
	if in.evidence != nil {
		overrides, err := validateRingEvidence(in.evidence, prefix, ringLog{text: stderr}, ringLog{text: out})
		for _, override := range overrides {
			_, _ = fmt.Fprintln(diagnostics, override)
		}
		capture += stderr + "\n"
		if err != nil {
			capture += fmt.Sprintf("NCCL ring evidence failed: %v\n", err)
		}
		if logErr := appendNCCLDetail(detailPath, "", capture); logErr != nil {
			_, _ = fmt.Fprintf(diagnostics, "Record NCCL ring evidence: %v\n", logErr)
			return outcomeEvidenceFailed, ""
		}
		if err != nil {
			_, _ = fmt.Fprintf(diagnostics, "NCCL ring evidence failed: %v. Full capture: %s\n", err, detailPath)
			return outcomeEvidenceFailed, ""
		}
	} else {
		_ = appendNCCLDetail(detailPath, "", capture)
	}
	if rerr != nil || code != 0 {
		return OutcomeFailed, ""
	}
	score, err := ScoreCapture(out, in.Config.StartSize, in.Config.EndSize)
	if err != nil {
		return OutcomeFailed, ""
	}
	return OutcomePassed, score.String()
}

func plannedEvidencePrefix(route []nccl.EnvAssignment) string {
	for _, item := range route {
		if item.Name == "NCCL_IB_SUBNET_PREFIX_LEN" {
			return item.Value
		}
	}
	return ""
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
