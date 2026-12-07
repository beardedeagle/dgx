package commands

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/tx"
)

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
	direct := fabric.DirectFabric(fabricLayout()) || registeredExistingCycle(home, hostname)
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
		dgxPath, err := peerPrepareReal(r, tr, target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")))
		if err != nil {
			return err
		}
		peerStaged[target] = dgxPath
		w := &printer{w: stdout}
		w.Printf("Staging build %s on %s via %s\n", id, peer, target)
		if id == tr.RunID {
			if code, rerr := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")), nil, io.Discard, stderr, dgxPath, "_run-command", "provisional", "nccl_reserve_stage", id); rerr != nil || code != 0 {
				return fmt.Errorf("nccl: reserve stage on %s (exit %d): %w", peer, code, rerr)
			}
			if err := copyBuildToPeer(tr, target, dgxPath, root, stderr); err != nil {
				return err
			}
		}
		// Verify MPI for reused artifacts as well as freshly staged copies.
		base := ResolveBase(os.Getenv("DGX_BASE"), stateGet("base"))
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
		if code, rerr := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")), nil, &invOut, stderr, dgxPath, "_run-command", "provisional", "nccl_artifact", "inventory", id); rerr != nil || code != 0 {
			return fmt.Errorf("nccl: inventory on %s (exit %d): %w", peer, code, rerr)
		}
		if strings.TrimSpace(invOut.String()) != local.Fingerprint {
			_, _ = fmt.Fprintf(stderr, "NCCL build fingerprint mismatch on %s.\n", peer)
			return fmt.Errorf("nccl: fingerprint mismatch on %s", peer)
		}
		// Active selection must match.
		var idOut bytes.Buffer
		if code, rerr := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")), nil, &idOut, stderr, dgxPath, "_run-command", "provisional", "nccl_build_id"); rerr != nil || code != 0 {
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
			if code, rerr := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")), nil, io.Discard, stderr, dgxPath, args...); rerr != nil || code != 0 {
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
	base := ResolveBase(os.Getenv("DGX_BASE"), stateGet("base"))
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
