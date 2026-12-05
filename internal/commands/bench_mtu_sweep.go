package commands

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/bench"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

// runSweep executes the candidate sweep, records per-trial JSON under
// resultsDir, aggregates deterministically per bench.AggregateForward,
// applies the bidir 60% check, and selects the winner.
func runSweep(r runner, tr *tx.Tx, plan bench.SweepPlan, peers []string, hosts, hostname string, w *printer, stderr io.Writer) int {
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	token, err := randToken()
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// Prepare peers so MTU helper calls take the peer lock via _run-command.
	if tr != nil {
		for _, peer := range peers {
			target := mtuManagementHost(peer)
			if _, ok := peerStaged[target]; !ok {
				dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")))
				if err != nil {
					_, _ = fmt.Fprintln(stderr, err.Error())
					return 1
				}
				peerStaged[target] = dgxPath
			}
		}
	}
	for _, node := range append(peers, "local") {
		// A lost reply can hide a successful begin.
		if tr != nil {
			if err := tr.Journal("restore_mtu", node, token); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
		}
		if err := mtuControlBegin(r, tr, node, token); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	var results []bench.CandidateResult
	for _, mtu := range plan.Candidates {
		w.Printf("MTU %d\n", mtu)
		for _, p := range peers {
			if err := mtuControlApply(r, tr, p, token, mtu, false); err != nil {
				_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
				restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
				return 1
			}
		}
		if err := mtuControlApply(r, tr, "local", token, mtu, false); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
			restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
			return 1
		}
		var forwardRows [][]float64
		for trial := 1; trial <= plan.Trials; trial++ {
			var row []float64
			var sum float64
			for _, path := range plan.Paths {
				score, err := benchPathScore(r, tr, path, "", bench.DefaultDuration)
				if err != nil {
					_, _ = fmt.Fprintf(stderr, "Error: incomplete forward measurement on %s\n", path)
					restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
					return 1
				}
				row = append(row, score)
				sum += score
				// Persist the per-trial JSON (shape pinned by trialJSONPath).
				_ = writeTrialArtifact(logDir, plan, bench.SweepStep{MTU: mtu, Trial: trial, Path: path}, score, false)
			}
			w.Printf("  trial %d forward: %s Gbit/s aggregate\n", trial, bench.FormatScore(sum))
			forwardRows = append(forwardRows, row)
		}
		means, err := bench.AggregateForward(forwardRows, plan.Paths)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
			restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
			return 1
		}
		w.Printf("  MTU %d forward mean: %s Gbit/s over %d trials\n", mtu, bench.FormatScore(means.AggregateMean), means.Runs)
		bidirScores := map[string]float64{}
		for _, path := range plan.Paths {
			bidir, err := benchPathScore(r, tr, path, "bidir", bench.DefaultDuration)
			if err != nil {
				_, _ = fmt.Fprintf(stderr, "Error: incomplete bidirectional measurement on %s\n", path)
				restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
				return 1
			}
			bidirScores[path] = bidir
			_ = writeTrialArtifact(logDir, plan, bench.SweepStep{MTU: mtu, Path: path, Bidir: true}, bidir, true)
			baseline := means.PerPathMean[path]
			w.Printf("  %s weakest direction: %s Gbit/s; forward mean: %s Gbit/s\n", path, bench.FormatScore(bidir), bench.FormatScore(baseline))
		}
		disqualified, err := bench.IsDisqualified(means.PerPathMean, bidirScores)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
			restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
			return 1
		}
		result := bench.CandidateResult{
			MTU:                mtu,
			ForwardMean:        means.AggregateMean,
			PerPathForwardMean: means.PerPathMean,
			BidirScores:        bidirScores,
		}
		results = append(results, result)
		if disqualified {
			w.Printf("  MTU %d rejected: bidirectional throughput below 60%% of forward. Check duplex/PMTU.\n", mtu)
		}
	}
	winner, err := bench.SelectWinner(results)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
		restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
		return 1
	}
	best := winner.MTU
	w.Printf("\nWinner: MTU %d (%s Gbit/s aggregate). Applying everywhere (live + netplan):\n", best, bench.FormatScore(winner.Score))
	for _, p := range peers {
		if err := mtuControlApply(r, tr, p, token, best, true); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
			restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
			return 1
		}
		w.Printf("  %s -> mtu %d\n", p, best)
	}
	if err := mtuControlApply(r, tr, "local", token, best, true); err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
		restoreSweepNodes(r, tr, append(peers, "local"), token, stderr)
		return 1
	}
	w.Printf("  %s -> mtu %d\n", hostname, best)
	if best == 1500 {
		w.Printf("(1500 won; netplan explicitly records mtu 1500.)\n")
	}
	if err := recordMtuWinner(r, tr, winner); err != nil {
		_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
		return 1
	}
	// Persist the sweep token for the post-accept commit; helpers stay
	// armed until the run is accepted so recovery can still restore.
	if tr != nil {
		if err := persistSweepToken(tr, token, []string{"local"}); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
			return 1
		}
	}
	return 0
}

// persistSweepToken records the sweep token and nodes for the post-accept
// commit.
func persistSweepToken(tr *tx.Tx, token string, nodes []string) error {
	raw, err := json.Marshal(map[string]any{"token": token, "nodes": nodes})
	if err != nil {
		return err
	}
	return atomic.Publish(filepath.Join(tr.RunDir, "mtu-sweep.json"), raw, "")
}

// MtuSweepCommit commits the sweep helpers after acceptance. It is a
// no-op when no sweep token was persisted. A failure leaves the run
// accepted so recovery can retry.
func MtuSweepCommit(tr *tx.Tx, stderr io.Writer) int {
	if tr == nil || tr.RunDir == "" {
		return 0
	}
	raw, err := os.ReadFile(filepath.Join(tr.RunDir, "mtu-sweep.json"))
	if os.IsNotExist(err) {
		return 0
	}
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "dgx: mtu commit: read sweep record: %v\n", err)
		return 1
	}
	var saved struct {
		Token string   `json:"token"`
		Nodes []string `json:"nodes"`
	}
	if err := json.Unmarshal(raw, &saved); err != nil || !sweepTokenPattern.MatchString(saved.Token) {
		_, _ = fmt.Fprintf(stderr, "dgx: mtu commit: invalid sweep token\n")
		return 1
	}
	r := realRunner{}
	for _, node := range saved.Nodes {
		if err := mtuControlCommit(r, tr, node, saved.Token); err != nil {
			_, _ = fmt.Fprintf(stderr, "dgx: mtu commit: %s: %v\n", node, err)
			return 1
		}
	}
	if err := os.Remove(filepath.Join(tr.RunDir, "mtu-sweep.json")); err != nil && !os.IsNotExist(err) {
		_, _ = fmt.Fprintf(stderr, "dgx: mtu commit: clear sweep record: %v\n", err)
		return 1
	}
	return 0
}

// writeTrialArtifact writes one per-trial JSON artifact under resultsDir.
// Content mirrors the oracle's per-trial mktemp capture shape (one score per
// file) but persisted under LOG_DIR for post-run inspection.
func writeTrialArtifact(logDir string, plan bench.SweepPlan, step bench.SweepStep, score float64, bidir bool) error {
	dir := resultsDir(logDir)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	path := trialJSONPath(logDir, plan, step)
	payload := fmt.Sprintf("{\"mtu\":%d,\"trial\":%d,\"path\":%q,\"bidir\":%t,\"score\":%s,\"duration\":%d}\n",
		step.MTU, step.Trial, step.Path, bidir, bench.FormatScore(score), bench.DefaultDuration)
	return os.WriteFile(path, []byte(payload), 0o644)
}

// writeTrialJSON persists one raw iperf JSON trial.
func writeTrialJSON(logDir, dst, mode string, duration int, data []byte) error {
	dir := resultsDir(logDir)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	kind := "forward"
	if mode == "bidir" {
		kind = "bidir"
	}
	path := filepath.Join(dir, fmt.Sprintf("trial-%s-%s-%ds.json", safeName(dst), kind, duration))
	return os.WriteFile(path, data, 0o644)
}

// restoreSweepNodes attempts restoration on every contacted node and reports
// failures without stopping recovery on the other nodes.
func restoreSweepNodes(r runner, tr *tx.Tx, nodes []string, token string, stderr io.Writer) {
	for _, node := range nodes {
		if err := mtuControlRestore(r, tr, node, token); err != nil {
			_, _ = fmt.Fprintf(stderr, "Error: %s\n", err.Error())
		}
	}
}

// mtuPeerRun runs one MTU helper operation on a peer under the peer lock
// via _run-command (the oracle's mtu_control peer path).
func mtuPeerRun(tr *tx.Tx, node, mode string, helperArgs ...string) (string, error) {
	if tr == nil {
		return "", fmt.Errorf("MTU peer %s: no transaction", node)
	}
	target := mtuManagementHost(node)
	dgxPath := peerStaged[target]
	if dgxPath == "" {
		return "", fmt.Errorf("MTU peer %s: not prepared", node)
	}
	args := append([]string{"_run-command", mode, "mtu_helper"}, helperArgs...)
	var out bytes.Buffer
	code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")), nil, &out, io.Discard, dgxPath, args...)
	if err != nil || code != 0 {
		return out.String(), fmt.Errorf("%w (exit %d)", fmt.Errorf("MTU %s on %s", helperArgs[0], node), code)
	}
	return out.String(), nil
}

func mtuManagementHost(node string) string {
	if lan := stateGet("mtu_lan_" + node); lan != "" {
		return lan
	}
	return benchPeerTarget(node)
}

// mtuControlBegin invokes the helper's snapshot begin step.
func mtuControlBegin(r runner, tr *tx.Tx, node, token string) error {
	if node == "local" {
		_, stderr, code, err := r.localRun("sudo", mtuSudoArgs("begin", token), nil, nil)
		if err != nil || code != 0 {
			if stderr != "" {
				return fmt.Errorf("MTU snapshot failed on %s: %s", node, strings.TrimSpace(stderr))
			}
			return fmt.Errorf("MTU snapshot failed on %s", node)
		}
		return nil
	}
	if _, err := mtuPeerRun(tr, node, "provisional", "begin", token); err != nil {
		return fmt.Errorf("MTU snapshot failed on %s: %w", node, err)
	}
	return nil
}

// mtuControlRestore restores the helper on one node.
func mtuControlRestore(r runner, tr *tx.Tx, node, token string) error {
	if !sweepTokenPattern.MatchString(token) {
		return fmt.Errorf("invalid MTU restoration token")
	}
	if node == "local" {
		_, _, code, err := r.localRun("sudo", mtuSudoArgs("restore", token), nil, nil)
		if err != nil || code != 0 {
			return fmt.Errorf("MTU recovery failed on %s", node)
		}
		return nil
	}
	if tr == nil {
		// No run held (undo path without a staged peer): direct SSH restore.
		lan := stateGet("mtu_lan_" + node)
		if lan == "" {
			lan = benchPeerTarget(node)
		}
		args := mtuSSHArgs(node, lan)
		args = append(args, shellJoinWords(append([]string{"sudo"}, mtuSudoArgs("restore", token)...)))
		_, _, code, err := r.localRun("ssh", args, nil, nil)
		if err != nil || code != 0 {
			return fmt.Errorf("MTU recovery failed on %s", node)
		}
		return nil
	}
	if _, err := mtuPeerRun(tr, node, "recovery", "restore", token); err != nil {
		return fmt.Errorf("MTU recovery failed on %s: %w", node, err)
	}
	return nil
}

// mtuControlCommit marks the helper snapshot committed on one node.
func mtuControlCommit(r runner, tr *tx.Tx, node, token string) error {
	if node == "local" {
		_, _, code, err := r.localRun("sudo", mtuSudoArgs("commit", token), nil, nil)
		if err != nil || code != 0 {
			return fmt.Errorf("MTU commit failed on %s", node)
		}
		return nil
	}
	if _, err := mtuPeerRun(tr, node, "cleanup", "commit", token); err != nil {
		return fmt.Errorf("MTU commit failed on %s: %w", node, err)
	}
	return nil
}

// mtuControlApply applies the MTU live and writes it to Netplan when requested.
func mtuControlApply(r runner, tr *tx.Tx, node, token string, mtu int, persist bool) error {
	args := []string{"apply", token, strconv.Itoa(mtu)}
	if persist {
		args = append(args, "persist")
	}
	if node == "local" {
		_, stderr, code, err := r.localRun("sudo", mtuSudoArgs(args...), nil, nil)
		if err != nil || code != 0 {
			if stderr != "" {
				return fmt.Errorf("failed to set MTU %d on %s: %s", mtu, node, strings.TrimSpace(stderr))
			}
			return fmt.Errorf("failed to set MTU %d on %s", mtu, node)
		}
		return nil
	}
	if _, err := mtuPeerRun(tr, node, "provisional", args...); err != nil {
		return fmt.Errorf("failed to set MTU %d on %s: %w", mtu, node, err)
	}
	return nil
}

// recordMtuWinner publishes the three state keys and syncs peers. The
// ledger snapshot is journaled before the publish so rollback restores
// the pre-winner state.
func recordMtuWinner(r runner, tr *tx.Tx, winner bench.Winner) error {
	ledger, err := state.Load(statePath())
	if err != nil {
		return fmt.Errorf("commands: record mtu winner: %w", err)
	}
	if tr != nil {
		if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
			return fmt.Errorf("commands: record mtu winner: %w", err)
		}
	}
	if err := ledger.Set("mtu_winner", strconv.Itoa(winner.MTU)); err != nil {
		return fmt.Errorf("commands: record mtu winner: %w", err)
	}
	if err := ledger.Set("mtu_scores", bench.FormatScores(winner.Verdicts)); err != nil {
		return fmt.Errorf("commands: record mtu winner: %w", err)
	}
	if err := ledger.Set("mtu_measured_at", hostTimestamp()); err != nil {
		return fmt.Errorf("commands: record mtu winner: %w", err)
	}
	if err := ledger.Publish(""); err != nil {
		return fmt.Errorf("commands: record mtu winner: %w", err)
	}
	if tr != nil {
		if err := stateSyncPeers(r, tr, nil, io.Discard, io.Discard); err != nil {
			return fmt.Errorf("commands: record mtu winner: %w", err)
		}
	}
	return nil
}

// hostTimestamp mirrors `date -Iseconds` formatting (+00:00 offset).
func hostTimestamp() string {
	return time.Now().UTC().Format("2006-01-02T15:04:05+00:00")
}
