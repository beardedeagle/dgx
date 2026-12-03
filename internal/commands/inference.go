// sync-models and tune-inference (cmd_sync_models, cmd_tune_inference).
//
// sync-models copies a local model directory to every pair peer with rsync
// over the fabric. tune-inference installs an ollama systemd drop-in (flash
// attention, quantized KV cache, OLLAMA_HOST) when ollama is present and
// always prints the llama.cpp example. Both mirror the oracle command shape:
// arm the transaction, require a regular user, then run the plan (sync-models
// arms before the peer checks; tune-inference validates sudo next, like the
// other tune commands). The armed transaction is left held: dispatch accepts
// on success and rolls back on failure, so these functions never call
// tx.Release.
//
// Deliberate divergences from the oracle:
//   - rsync-path is the plain "rsync" binary on the peer. The oracle resolves
//     it through peer_rsync_path, which dispatches through _run-command (and
//     therefore peer_stage) — a shell-function dispatcher with no Go
//     equivalent yet. Plain "rsync" is the honest fallback until that
//     transport lands (see RunCommand in misc.go).
//   - peer_prepare rides the syncPeerPrepare seam (tests substitute a fake);
//     its default reports not-implemented, matching the grant/purge seams.
//     The oracle additionally journals rollback_peer from inside
//     peer_prepare; the port's hook journals nothing yet.
//   - The drop-in's EnvironmentFile keeps the literal "$HOME" path. The
//     oracle's unquoted heredoc would expand it to the invoking shell's home
//     at write time; systemd EnvironmentFile does not expand $HOME, so the
//     literal keeps the installed unit portable across accounts.
//   - The ollama service snapshot queries run through the runner seam
//     (systemctl is-enabled/is-active) rather than the D-Bus captureService
//     helper, so tests drive them with fakeRunner; the journal inverse is
//     still tune.ServiceInverse, with the unit spelled "ollama.service" so
//     its allowlist accepts it (the oracle queries bare "ollama"; systemctl
//     resolves both names identically).
//   - The drop-in directory snapshot uses snapshotDirAware (the tune-oom
//     helper): exec.go's snapshotAndJournal rejects non-file kinds, and the
//     oracle snapshots the directory (metadata only).
package commands

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// syncPeerPrepare stages the peer recovery entry point (peer_prepare) before
// one rsync. Tests substitute a fake; the default stages the running binary
// and runs _prepare-peer on it (see peertransport.go).
var syncPeerPrepare = func(target string) error {
	tr := tx.HeldTx()
	if tr == nil {
		return fmt.Errorf("commands: peer prepare %s: no transaction", target)
	}
	dgxPath, err := peerPrepareReal(realRunner{}, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
	if err != nil {
		return err
	}
	peerStaged[target] = dgxPath
	return nil
}

// SyncModels implements sync-models: copy one local model directory to every
// pair peer with rsync over the fabric.
//
// Args: args carry the local model directory (exactly one; extras ignored).
// stdout and stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die (usage, not-a-directory, root, missing
// rsync, no peers) or an operational failure (arm, peer prepare, rsync). The
// held transaction is left for the dispatch tail (accept on 0, rollback on 1).
func SyncModels(args []string, stdout, stderr io.Writer) int {
	hostname, _ := os.Hostname()
	return syncModels(realRunner{}, args, hostsFile(), hostname, fabricLayout() == "direct", stdout, stderr)
}

func syncModels(r runner, args []string, hosts, hostname string, direct bool, stdout, stderr io.Writer) int {
	if len(args) == 0 || args[0] == "" {
		return requireFail(stderr, "usage: sync-models <local-model-dir>")
	}
	src := strings.TrimSuffix(args[0], "/")
	if info, err := os.Stat(src); err != nil || !info.IsDir() {
		return requireFail(stderr, "not a directory: "+src)
	}
	if _, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID")); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if !r.lookPath("rsync") {
		return requireFail(stderr, "rsync missing; run 'install-deps' on each Spark.")
	}
	peers := peerNames(hosts, hostname, direct)
	if len(peers) == 0 {
		return requireFail(stderr, "no pair peers found in /etc/hosts; run 'pair' first.")
	}
	w := &printer{w: stdout}
	user := os.Getenv("USER")
	dir := filepath.Dir(src)
	for _, peer := range peers {
		target := clusterTransferHost(peer, hosts, direct)
		w.Printf("%s  ->  %s:%s/\n", src, target, dir)
		if err := syncPeerPrepare(target); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		argv := []string{
			"-aH", "--partial", "--inplace", "--info=progress2",
			"--rsync-path=rsync",
			"-e", "ssh -o BatchMode=yes -o ControlPersist=no",
			src, user + "@" + target + ":" + dir + "/",
		}
		out, serr, code, err := r.localRun("rsync", argv, nil, nil)
		if out != "" {
			_, _ = fmt.Fprint(stdout, out)
		}
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "commands: rsync %s to %s: %v\n", src, target, err)
			return 1
		}
		if code != 0 {
			_, _ = fmt.Fprintf(stderr, "commands: rsync %s to %s: exit %d\n", src, target, code)
			return 1
		}
	}
	w.Printf("Model directory copied to all peers.\n")
	return 0
}

// Reserved ollama paths, mirrored verbatim from the oracle.
const (
	ollamaDropInDir  = "/etc/systemd/system/ollama.service.d"
	ollamaDropInPath = "/etc/systemd/system/ollama.service.d/20-spark-pair.conf"
)

// llamaCppBlock is the oracle's llama.cpp guidance verbatim (the quoted
// heredoc after the ollama branch): a leading blank line, the example, and a
// trailing newline.
const llamaCppBlock = "\n" +
	"llama.cpp example\n" +
	"Load the fabric environment and set flash attention, quantized KV cache,\n" +
	"loopback binding, and GPU layer offload:\n" +
	"\n" +
	"  source ~/.spark-fabric.env\n" +
	"  llama-server \\\n" +
	"      -fa \\\n" +
	"      --cache-type-k q8_0 --cache-type-v q8_0 \\\n" +
	"      --host 127.0.0.1 \\\n" +
	"      -ngl 99\n" +
	"\n" +
	"Use --host 0.0.0.0 for LAN access. Other servers and llama.cpp versions may\n" +
	"use different flags; check the installed server's help.\n"

// ollamaDropInContent returns the ollama drop-in bytes for one OLLAMA_HOST
// value (127.0.0.1:11434 loopback, or 0.0.0.0:11434 with --lan).
func ollamaDropInContent(host string) []byte {
	var b strings.Builder
	b.WriteString("# Installed by spark-pair-setup tune-inference. Remove file + daemon-reload + restart to undo.\n")
	b.WriteString("[Service]\n")
	b.WriteString("Environment=\"OLLAMA_FLASH_ATTENTION=1\"\n")
	b.WriteString("Environment=\"OLLAMA_KV_CACHE_TYPE=q8_0\"\n")
	b.WriteString("Environment=\"OLLAMA_HOST=" + host + "\"\n")
	b.WriteString("EnvironmentFile=-$HOME/.spark-fabric.systemd.env\n")
	b.WriteString("LimitMEMLOCK=infinity\n")
	b.WriteString("LimitNOFILE=1048576\n")
	return []byte(b.String())
}

// ollamaDetected reports whether ollama is installed: the binary on PATH, or
// an ollama.service unit present (the oracle's `command -v ollama || systemctl
// cat ollama.service` short-circuit).
func ollamaDetected(r runner) bool {
	if r.lookPath("ollama") {
		return true
	}
	_, _, code, err := r.localRun("systemctl", []string{"cat", "ollama.service"}, nil, nil)
	return err == nil && code == 0
}

// captureOllamaService records the ollama unit's is-enabled/is-active verdicts
// via the runner seam and journals the restore_service inverse before the
// drop-in write (the oracle's snapshot_service, journaled via
// tune.ServiceInverse as journal_cmd would).
//
// Returns an error naming the failure (start failure, empty output, invalid
// verdict, or journal failure); nothing is journaled when capture fails.
func captureOllamaService(r runner, tr *tx.Tx) error {
	enabledOut, _, _, err := r.localRun("systemctl", []string{"is-enabled", "ollama.service"}, nil, nil)
	if err != nil {
		return fmt.Errorf("commands: capture service ollama.service: %w", err)
	}
	enabled := strings.TrimSpace(enabledOut)
	if enabled == "" {
		return fmt.Errorf("commands: capture service ollama.service: no output")
	}
	activeOut, _, _, err := r.localRun("systemctl", []string{"is-active", "ollama.service"}, nil, nil)
	if err != nil {
		return fmt.Errorf("commands: capture service ollama.service: %w", err)
	}
	active := strings.TrimSpace(activeOut)
	if active == "" {
		return fmt.Errorf("commands: capture service ollama.service: no output")
	}
	inverse, err := tune.ServiceInverse("ollama.service", enabled, active)
	if err != nil {
		return fmt.Errorf("commands: capture service ollama.service: %w", err)
	}
	if err := tr.Journal(inverse); err != nil {
		return fmt.Errorf("commands: capture service ollama.service: journal: %w", err)
	}
	return nil
}

// TuneInference implements tune-inference: install the ollama systemd drop-in
// when ollama is present, then print the llama.cpp example either way.
//
// Args: args may carry --lan to bind 0.0.0.0:11434 instead of 127.0.0.1:11434
// (extra arguments ignored). stdout and stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die (root) or an operational failure (arm,
// sudo validation, capture, journal, snapshot, mkdir, write, exec). The held
// transaction is left for the dispatch tail (accept on 0, rollback on 1).
func TuneInference(args []string, stdout, stderr io.Writer) int {
	return tuneInference(realRunner{}, args, stdout, stderr)
}

func tuneInference(r runner, args []string, stdout, stderr io.Writer) int {
	lan := len(args) > 0 && args[0] == "--lan"
	host := "127.0.0.1:11434"
	if lan {
		host = "0.0.0.0:11434"
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if serr, code, err := r.sudoValidate(); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	w := &printer{w: stdout}
	if ollamaDetected(r) {
		w.Printf("ollama detected; installing systemd drop-in\n")
		if err := captureOllamaService(r, tr); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if _, err := snapshotDirAware(r, tr, ollamaDropInDir, true); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if _, err := snapshotAndJournal(r, tr, ollamaDropInPath, true); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if _, serr, code, err := r.localRun("sudo", []string{"mkdir", "-p", ollamaDropInDir}, nil, nil); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		} else if code != 0 {
			if serr != "" {
				_, _ = fmt.Fprint(stderr, serr)
			}
			return 1
		}
		if err := r.writeTarget(ollamaDropInPath, ollamaDropInContent(host), 0o644, true); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		for _, step := range [][]string{{"daemon-reload"}, {"restart", "ollama"}} {
			if _, serr, code, err := r.localRun("sudo", append([]string{"systemctl"}, step...), nil, nil); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			} else if code != 0 {
				if serr != "" {
					_, _ = fmt.Fprint(stderr, serr)
				}
				return 1
			}
		}
		w.Printf("  Ollama restarted with:\n")
		w.Printf("    OLLAMA_FLASH_ATTENTION=1      (flash attention on)\n")
		w.Printf("    OLLAMA_KV_CACHE_TYPE=q8_0     (quantized KV cache)\n")
		if lan {
			w.Printf("    OLLAMA_HOST=0.0.0.0:11434     (LAN access without authentication)\n")
		} else {
			w.Printf("    OLLAMA_HOST=127.0.0.1:11434   (loopback)\n")
			w.Printf("    Use 'tune-inference --lan' to allow unauthenticated LAN access.\n")
		}
		w.Printf("    Fabric environment, unlimited memlock, and nofile=1048576 set in the unit.\n")
	} else {
		w.Printf("ollama not installed; skipping its drop-in (install it, then re-run 'tune-inference')\n")
	}
	_, _ = fmt.Fprint(stdout, llamaCppBlock)
	return 0
}
