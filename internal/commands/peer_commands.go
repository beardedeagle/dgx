package commands

import (
	"fmt"
	"io"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/sysctl"
	"github.com/beardedeagle/dgx/internal/tx"
)

// StatePublish implements _state-publish: validate the piped state payload
// and publish it atomically under the transaction. Unlike the other
// commands, the staging is owned by the caller (state_sync_peers pipes the
// coordinator's file over ssh), so this only snapshots, validates and
// publishes.
//
// Args: args are [digest] (optional; empty means unchecked); stdin carries
// the payload bytes; stdout and stderr receive output.
func StatePublish(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	return statePublish(realRunner{}, args, stdin, stdout, stderr)
}

func statePublish(r runner, args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	digest := ""
	if len(args) > 0 {
		digest = args[0]
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	payload, err := io.ReadAll(stdin)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// An interrupt rollback wins: never publish after abort.
	if tr.IsAborted() {
		return 1
	}
	if err := state.PublishPayload(statePath(), payload, digest); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	_ = stdout
	return 0
}

// RunCommand dispatches scoped peer operations. Provisional, cleanup and
// recovery operations hold the run lock and check its decision before executing.
// Manual operations hold the manual mutation lock. Preview reads only.
func RunCommand(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) < 1 {
		return 1
	}
	mode := args[0]
	inner := args[1:]
	if mode == "preview" {
		if len(inner) != 4 || inner[0] != "nccl_clean_local" || inner[1] != "preview" {
			return 1
		}
		r := realRunner{}
		if r.isRoot() {
			return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
		}
		if err := ncclCleanPreview(r, os.Getenv("HOME"), inner[2], inner[3], stdout, stderr); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	}
	switch mode {
	case "manual":
		held, ok := lockInstallDeps(stderr, tx.LogDirFor(os.Getenv("HOME")))
		if !ok {
			return 1
		}
		defer unlockInstallDeps(held)
		return runInnerCommand(inner, nil, stdin, stdout, stderr)
	case "provisional", "cleanup", "recovery":
		runID := os.Getenv("DGX_RUN_ID")
		if runID == "" {
			runID = os.Getenv("RUN_ID")
		}
		tr, err := tx.Load(tx.LogDirFor(os.Getenv("HOME")), runID)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		defer tr.Release()
		if tr.RunDir == "" {
			return 1
		}
		switch mode {
		case "provisional":
			if tr.Decision != tx.DecisionPending {
				return 1
			}
			if _, err := os.Stat(tr.RunDir); err != nil {
				return 1
			}
			if _, err := os.Stat(filepath.Join(tr.RunDir, "prepared")); err == nil {
				return 1
			}
		case "cleanup":
			if tr.Decision != tx.DecisionAccepted {
				return 1
			}
		default: // recovery
			if _, err := os.Stat(filepath.Join(tr.RunDir, "rolled-back")); err == nil {
				if readActivePointer(tx.LogDirFor(os.Getenv("HOME"))) != runID {
					return 1
				}
			}
			if _, err := os.Stat(filepath.Join(tr.RunDir, "prepared")); err == nil {
				if code := ResolveRunDecision(tr, stderr); code != 0 {
					return code
				}
			}
			if tr.Decision == tx.DecisionAccepted {
				return 1
			}
		}
		return runInnerCommand(inner, tr, stdin, stdout, stderr)
	default:
		return 1
	}
}

// runInnerCommand dispatches one _run-command inner verb. tr is the loaded
// peer run (nil for manual).
func runInnerCommand(inner []string, tr *tx.Tx, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(inner) == 0 {
		return 1
	}
	switch inner[0] {
	case "nccl_mpi":
		if tr == nil || tr.Decision != tx.DecisionPending {
			return 1
		}
		return ncclPeerMPI(realRunner{}, inner[1:], stdout, stderr)
	case "nccl_rank_stage":
		return ncclStageRank(tr, inner[1:], stdout, stderr)
	case "pair_shared_key":
		if len(inner) != 1 {
			return 1
		}
		if err := installFabricKey(realRunner{}, tr, stdin); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "bench_iperf":
		if tr == nil || tr.Decision != tx.DecisionPending || len(inner) != 5 {
			return 1
		}
		dst, addrErr := netip.ParseAddr(inner[1])
		port, portErr := strconv.ParseUint(inner[2], 10, 16)
		duration, durationErr := strconv.Atoi(inner[3])
		if addrErr != nil || !dst.Is4() || portErr != nil || port == 0 || durationErr != nil ||
			duration < 1 || duration > 30 || (inner[4] != "" && inner[4] != "bidir") {
			return requireFail(stderr, "invalid benchmark endpoint")
		}
		args := []string{"--kill-after=5", "30", "iperf3", "-c", dst.String(), "-p", strconv.Itoa(int(port)),
			"-P", "8", "-t", strconv.Itoa(duration), "-J"}
		if inner[4] == "bidir" {
			args = append(args, "--bidir")
		}
		return runScopedPeerTool(stdout, stderr, "timeout", args)
	case "mtu_helper":
		if tr == nil {
			return 1
		}
		op, token, _, _, err := parseMTUHelper(inner[1:])
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		if (op == "commit") != (tr.Decision == tx.DecisionAccepted) ||
			((op == "begin" || op == "apply") && tr.Decision != tx.DecisionPending) {
			return requireFail(stderr, "MTU operation conflicts with transaction decision")
		}
		if op == "begin" {
			if err := persistSweepToken(tr, token, []string{"local"}); err != nil {
				return requireFail(stderr, err.Error())
			}
		}
		return runScopedPeerTool(stdout, stderr, "sudo", mtuSudoArgs(inner[1:]...))
	case "state_set":
		rest := inner[1:]
		if len(rest) == 0 || len(rest)%2 != 0 {
			_, _ = fmt.Fprintf(stderr, "dgx: _run-command state_set: want key/value pairs\n")
			return 1
		}
		r := realRunner{}
		if tr != nil {
			if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
		}
		var updates [][2]string
		for i := 0; i < len(rest); i += 2 {
			updates = append(updates, [2]string{rest[i], rest[i+1]})
		}
		if err := PublishPairState(os.Getenv("HOME"), updates); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "roce_ipv4_plan":
		if len(inner) != 2 || inner[1] != "apply" {
			return 1
		}
		r := realRunner{}
		envRaw, _ := os.ReadFile(filepath.Join(os.Getenv("HOME"), ".spark-fabric.env"))
		if _, err := selectRoCEDevices(r, string(envRaw), "", os.Getenv("SSH_CONNECTION")); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "roce_ipv4_local":
		if len(inner) != 2 || inner[1] != "apply" {
			return 1
		}
		if tr == nil {
			return 1
		}
		r := realRunner{}
		envRaw, _ := os.ReadFile(filepath.Join(os.Getenv("HOME"), ".spark-fabric.env"))
		rows, err := selectRoCEDevices(r, string(envRaw), "", os.Getenv("SSH_CONNECTION"))
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if len(rows) == 0 {
			return 1
		}
		// No tune.Plan for peer apply; write the policy directly via the
		// local apply path with an empty plan (values come from rows).
		return rocePeerApply(r, tr, rows, stdout, stderr)
	case "nccl_reserve_stage":
		if len(inner) != 2 || tr == nil || tr.Decision != tx.DecisionPending || inner[1] != tr.RunID {
			return 1
		}
		if err := ncclReserveStage(inner[1]); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case "nccl_receive_build":
		if len(inner) != 2 {
			return 1
		}
		if err := receiveNCCLBuild(commandContext(), tr, inner[1], stdin, stdout, stderr); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "nccl_build_id":
		ledger, err := ledgerFromPath(statePath())
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		id, err := ReadActiveBuildID(ledger)
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		_, _ = fmt.Fprint(stdout, id)
		return 0
	case "nccl_artifact":
		if len(inner) != 3 || (inner[1] != "inventory" && inner[1] != "library") {
			return 1
		}
		if inner[1] == "library" && (tr == nil || tr.Decision != tx.DecisionPending) {
			return 1
		}
		ledger, err := ledgerFromPath(statePath())
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		artifact, err := verifyNCCLArtifacts(realRunner{}, os.Getenv("HOME"), inner[2], ledger, true)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if inner[1] == "library" {
			_, _ = fmt.Fprint(stdout, artifact.Library)
		} else {
			_, _ = fmt.Fprint(stdout, artifact.Fingerprint)
		}
		return 0
	case "nccl_clean_local":
		if len(inner) != 4 || inner[1] != "prune" || tr == nil {
			return 1
		}
		r := realRunner{}
		if r.isRoot() {
			return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
		}
		work, err := acquireNCCLWorkLock(tr.LogDir)
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		defer releaseNCCLWorkLock(work)
		if err := ncclCleanLocal(r, tr, os.Getenv("HOME"), inner[2], inner[3], stdout, stderr); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	case "mesh_wake", "mesh_woke_count", "mesh_inventory", "mesh_probe_key",
		"mesh_start_probe", "mesh_finish_probe", "mesh_restore_probe_ports",
		"mesh_netplan_stage", "mesh_netplan_apply", "mesh_verify_links":
		if err := meshNodeCommand(realRunner{}, tr, inner, stdin, stdout); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	default:
		_, _ = fmt.Fprintf(stderr, "dgx: _run-command: not yet implemented: %s\n", inner[0])
		return 1
	}
}

func runScopedPeerTool(stdout, stderr io.Writer, executable string, argv []string) int {
	out, serr, code, err := (realRunner{}).localRun(executable, argv, nil, nil)
	_, _ = fmt.Fprint(stdout, out)
	_, _ = fmt.Fprint(stderr, serr)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	return code
}

// rocePeerApply applies roce-ipv4-only locally on a peer under its loaded
// run (no tune.Plan: rows carry the values, the policy is rendered here).
func rocePeerApply(r runner, tr *tx.Tx, rows []sysctl.RoCEIPv4Row, stdout, stderr io.Writer) int {
	confStat, err := r.statPath(sysctl.RoCEIPv4ConfPath, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	mode, err := snapshotAndJournal(r, tr, sysctl.RoCEIPv4ConfPath, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if confStat.kind == "absent" {
		content, err := sysctl.RoCEIPv4Conf(rows)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := r.writeTarget(sysctl.RoCEIPv4ConfPath, content, mode, true); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	host, _ := os.Hostname()
	w := &printer{w: stdout}
	for _, row := range rows {
		key := "net/ipv6/conf/" + row.Name + "/disable_ipv6"
		raw, err := r.readPath("/proc/sys/net/ipv6/conf/"+row.Name+"/disable_ipv6", false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		current := strings.TrimSpace(string(raw))
		addr, err := r.readPath("/sys/class/net/"+row.Name+"/address", false)
		if err != nil || strings.TrimSpace(string(addr)) != row.MAC {
			_, _ = fmt.Fprintln(stderr, "tune: roce-ipv4-only: identity changed on "+row.Name)
			return 1
		}
		if current != "1" {
			if err := tr.Journal("roce_ipv4_set", row.Name, row.MAC, current); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
			if _, serr, code, err := r.localRun("sudo", []string{"sysctl", "-q", "-w", key + "=1"}, nil, nil); err != nil || code != 0 {
				_, _ = fmt.Fprint(stderr, serr)
				return 1
			}
			got, _, code, err := r.localRun("sysctl", []string{"-n", key}, nil, nil)
			if err != nil || code != 0 || strings.TrimSpace(got) != "1" {
				_, _ = fmt.Fprintln(stderr, "tune: roce-ipv4-only: verify "+key+" failed")
				return 1
			}
		}
		w.Printf("%s %s disable_ipv6=1\n", host, row.Name)
	}
	if err := verifyRoCE(r, rows); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return 0
}

// ncclReserveStage mirrors nccl_reserve_stage: validate the run id, journal
// the discard inverse, and create the stage dir with the dgx owner marker.
func ncclReserveStage(id string) error {
	runID := os.Getenv("DGX_RUN_ID")
	if runID == "" {
		runID = os.Getenv("RUN_ID")
	}
	if id != runID || !validNCCLHex32(id) {
		return fmt.Errorf("commands: nccl reserve: id does not match run")
	}
	home := os.Getenv("HOME")
	root := filepath.Join(home, ".local", "share", "spark-pair-nccl", "builds")
	dir := filepath.Join(root, id)
	if err := os.MkdirAll(root, 0o700); err != nil {
		return err
	}
	if info, err := os.Lstat(root); err != nil || info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return fmt.Errorf("commands: nccl reserve: unsafe store")
	}
	if _, err := os.Lstat(dir); err == nil {
		return fmt.Errorf("commands: nccl reserve: stage exists")
	}
	tr := tx.HeldTx()
	if tr != nil {
		// Journals the discard inverse with the oracle name so oracle
		// replay also understands it (handler added for that purpose).
		if err := tr.Journal("nccl_discard_stage", id); err != nil {
			return err
		}
	}
	if err := os.Mkdir(dir, 0o700); err != nil {
		return err
	}
	return atomic.Publish(filepath.Join(dir, ".spark-owner"), []byte(nccl.BuildOwnerPrefix+id+"\n"), "")
}
