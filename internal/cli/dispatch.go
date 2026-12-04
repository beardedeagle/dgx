package cli

import (
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/beardedeagle/dgx/internal/commands"
	"github.com/beardedeagle/dgx/internal/tx"
)

// commandNames is the full dispatch-table name set mirrored from the
// original implementation's `case "${1:-}" in` block (and the `mac` intercept before it).
// Every entry is a known command for routing purposes; anything beyond
// --help/--version and the commands with a real implementation reports
// "not yet implemented".
var commandNames = map[string]bool{
	// Transaction-context internals (run with SPARK_RUN_ID set, not by users):
	"_client-serve": true, "_purge-local": true, "_run-command": true,
	"recover": true, "_rollback-local": true, "_prepare-peer": true, "_prepare-commit": true,
	"_commit-local": true, "_state-publish": true, "_grant-local": true,
	"_trust-local": true, "_check-pair-network": true, "_register-existing": true,
	"_verify-existing": true, "_docker-group": true, "_refresh-env": true,
	"_sync-receive": true, "_forward": true,
	// User-facing commands:
	"install-deps": true, "pair": true, "self": true, "grant": true,
	"bench": true, "harden-sudo": true, "harden-sshd": true,
	"roce-ipv4-only": true, "tune-sysctl": true, "tune-limits": true,
	"tune-gpu": true, "tune-oom": true, "tune-fstab": true, "tune-swap": true,
	"tune-cpu": true, "tune-docker": true, "sync-models": true, "doctor": true,
	"autotune": true, "build-nccl": true, "test-nccl": true, "clean-nccl": true,
	"tune-inference": true, "check": true, "purge": true, "setup-vllm": true,
	"vllm-up": true, "vllm-down": true, "sglang-up": true, "sglang-down": true,
	"tune-nccl": true,
	// Dispatched through the original implementation's `mac` intercept:
	"mac": true,
}

// writef renders s to w, explicitly discarding the error (process streams
// cannot realistically be retried; a broken pipe is not recoverable here).
func writef(w io.Writer, format string, args ...any) {
	_, _ = fmt.Fprintf(w, format, args...)
}

// tailOptOuts are commands whose case bodies exit directly and therefore
// never run the transaction tail. Everything else runs the tail when a
// transaction was armed (in the original implementation, transaction_commit).
var tailOptOuts = map[string]bool{
	"_run-command": true, "recover": true, "_rollback-local": true, "_prepare-commit": true,
	"_commit-local": true, "_check-pair-network": true,
	"_restore-snapshot": true, "_forward": true,
}

// Run executes the command line argv (without the program name) against the
// given streams. It returns the process exit code.
//
// Semantics mirror the original implementation dispatch table and exit-code contract:
//   - no arguments, or an unrecognized command: usage on stdout, exit 1
//     (the original implementation's `*)` branch);
//   - version/--version/-v: the version line on stdout, exit 0;
//   - help/--help/-h: the usage body on stdout, exit 0;
//   - any other known command: dispatched to its implementation.
//
// When a command arms a transaction (runs that do), the original implementation's transaction
// tail runs: the run is accepted on success and rolled back on failure. The
// transaction-context internals (_run-command, recover, ...) skip
// the tail, like the original implementation does.
func Run(argv []string, stdout, stderr io.Writer) int {
	// Interrupt handling (the oracle's INT/TERM traps): a signal prints
	// the interruption line, rolls back the held run, then the process
	// exits 130. HUP is owned by _client-serve alone, as in the oracle.
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)
	go func() {
		sig := <-sigCh
		_, _ = fmt.Fprintln(stderr, "")
		_, _ = fmt.Fprintln(stderr, "Interrupted; rolling back.")
		if held := tx.HeldTx(); held != nil {
			_ = held.Rollback(held.LogFile, stderr)
			held.Release()
		}
		os.Exit(signalExitCode(sig))
	}()

	if len(argv) == 0 {
		writef(stdout, "%s", Usage())
		return 1
	}

	cmd := argv[0]
	switch cmd {
	case "version", "--version", "-v":
		writef(stdout, "%s\n", VersionLine)
		return 0
	case "help", "--help", "-h":
		writef(stdout, "%s", Usage())
		return 0
	}
	if os.Getenv("SPARK_DEBUG") != "" {
		writef(stderr, "+ dgx %s\n", cmd)
	}
	// Per-command log (the oracle tees all output to
	// <LOG_DIR>/<time>-<pid>-<cmd>.log): lazily created on first write
	// under the resolved log directory. Version and help return before
	// this so they never create a log.
	logTee := &logTee{dir: tx.LogDirFor(os.Getenv("HOME")), cmd: cmd}
	stdout = io.MultiWriter(stdout, logTee)
	stderr = io.MultiWriter(stderr, logTee)

	if cmd == "recover" || cmd == "_rollback-local" {
		return cliRollbackLocal(argv[1:], stderr)
	}

	// Transaction tail (oracle's transaction_commit path): every command
	// that armed a run commits on success and rolls back on failure. The
	// tail is gated on SPARK_RUN_ID being empty: a peer running under
	// someone else's run must wait for the coordinator's vote.
	code := func() int {
		switch cmd {
		case "doctor":
			return commands.Doctor(stdout, stderr)
		case "check":
			return commands.Check(argv[1:], stdout, stderr)
		case "install-deps":
			return commands.InstallDeps(argv[1:], stdout, stderr)
		case "pair":
			return commands.Pair(argv[1:], stdout, stderr)
		case "self":
			return commands.Self(argv[1:], stdout, stderr)
		case "grant":
			return commands.Grant(argv[1:], stdout, stderr)
		case "_grant-local":
			return commands.GrantLocal(os.Stdin, stdout, stderr)
		case "_state-publish":
			return commands.StatePublish(argv[1:], os.Stdin, stdout, stderr)
		case "_run-command":
			return commands.RunCommand(argv[1:], os.Stdin, stdout, stderr)
		case "bench":
			return commands.Bench(argv[1:], stdout, stderr)
		case "autotune":
			return commands.Autotune(stdout, stderr)
		case "build-nccl":
			return commands.BuildNCCL(argv[1:], stdout, stderr)
		case "test-nccl":
			return commands.TestNCCL(argv[1:], stdout, stderr)
		case "tune-nccl":
			return commands.TuneNCCL(argv[1:], stdout, stderr)
		case "clean-nccl":
			return commands.CleanNCCL(argv[1:], stdout, stderr)
		case "setup-vllm":
			return commands.SetupVLLM(argv[1:], stdout, stderr)
		case "vllm-up":
			return commands.VLLMUp(argv[1:], stdout, stderr)
		case "vllm-down":
			return commands.VLLMDown(stdout, stderr)
		case "sglang-up":
			return commands.SGLangUp(argv[1:], stdout, stderr)
		case "sglang-down":
			return commands.SGLangDown(stdout, stderr)
		case "purge":
			return commands.Purge(argv[1:], stdout, stderr)
		case "_purge-local":
			return commands.PurgeLocal(argv[1:], stdout, stderr)
		case "mac":
			return commands.Mac(argv[1:], stdout, stderr)
		case "_forward":
			return commands.Forward(argv[1:], stdout, stderr)
		case "_client-serve":
			return commands.ClientServe(argv[1:], os.Stdin, stdout, stderr)
		case "sync-models":
			return commands.SyncModels(argv[1:], stdout, stderr)
		case "tune-inference":
			return commands.TuneInference(argv[1:], stdout, stderr)
		case "_prepare-peer":
			return commands.PreparePeer(argv[1:], stdout, stderr)
		case "_prepare-commit":
			return commands.PrepareCommit(stdout, stderr)
		case "_commit-local":
			return commands.CommitLocal(stdout, stderr)
		case "_trust-local":
			return commands.TrustLocal(os.Stdin, stdout, stderr)
		case "_check-pair-network":
			return commands.CheckPairNetwork(argv[1:], stdout, stderr)
		case "_register-existing":
			return commands.RegisterExisting(argv[1:], stdout, stderr)
		case "_verify-existing":
			return commands.VerifyExisting(stdout, stderr)
		case "_docker-group":
			return commands.DockerGroup(stdout, stderr)
		case "_refresh-env":
			return commands.RefreshEnv(stdout, stderr)
		case "_sync-receive":
			dest := ""
			if len(argv) > 1 {
				dest = argv[1]
			}
			return commands.SyncReceive(dest, os.Stdin, stdout, stderr)
		case "_undo":
			return commands.Undo(argv[1:], stdout, stderr)
		case "tune-sysctl":
			return commands.TuneSysctl(stdout, stderr)
		case "tune-limits":
			return commands.TuneLimits(stdout, stderr)
		case "tune-swap":
			return commands.TuneSwap(stdout, stderr)
		case "tune-gpu":
			return commands.TuneGPU(stdout, stderr)
		case "tune-oom":
			return commands.TuneOOM(stdout, stderr)
		case "tune-cpu":
			return commands.TuneCPU(stdout, stderr)
		case "tune-fstab":
			return commands.TuneFstab(stdout, stderr)
		case "roce-ipv4-only":
			return commands.RoCEIPv4OnlyArgs(argv[1:], stdout, stderr)
		case "harden-sudo":
			return commands.HardenSudo(stdout, stderr)
		case "harden-sshd":
			return commands.HardenSSHD(stdout, stderr)
		case "tune-docker":
			return commands.TuneDocker(stdout, stderr)
		case "_restore-snapshot":
			return commands.RestoreSnapshot(argv[1:], stderr)
		}

		stub := 0
		switch {
		case commandNames[cmd]:
			writef(stderr, "dgx: command %q is not yet implemented: %s\n", cmd, stubHint(cmd))
			stub = 1
		default:
			// Unknown command: mirror the original implementation's `*)` branch.
			writef(stdout, "%s", Usage())
			return 1
		}
		return stub
	}()

	// Transaction tail for commands that armed a run: accept on success,
	// roll back on failure. Peer runs (SPARK_RUN_ID set) wait for the
	// coordinator's vote, exactly like the oracle's SPARK_RUN_ID gate.
	if tailOptOuts[cmd] || os.Getenv("SPARK_RUN_ID") != "" {
		return code
	}
	return finishTail(code, stderr)
}

// finishTail runs the transaction tail for the given handler exit code:
// peers vote first, then the coordinator accepts, then peers commit,
// then accepted-run cleanup (transaction_cleanup); failures roll back.
func finishTail(code int, stderr io.Writer) int {
	held := tx.HeldTx()
	if held == nil {
		return code
	}
	defer held.Release()
	// An interrupt already rolled back; do not accept on top of abort.
	if held.IsAborted() {
		return 1
	}
	if code == 0 {
		if commands.PrepareRound(held, stderr) != 0 {
			_ = held.Rollback(held.LogFile, stderr)
			return 1
		}
		if err := held.Accept(); err != nil {
			commitFailure(held, stderr)
			return 1
		}
		if commands.CommitRound(held, stderr) != 0 {
			return 1
		}
		if commands.ServingCommit(held, stderr) != 0 {
			return 1
		}
		if commands.MtuSweepCommit(held, stderr) != 0 {
			return 1
		}
		if err := held.CleanupAccepted(); err != nil {
			writef(stderr, "dgx: cleanup: %s\n", err.Error())
			return 1
		}
		return 0
	}
	// Command failed: rollback (original implementation's on_err -> rollback_run).
	_ = held.Rollback(held.LogFile, stderr)
	return code
}

// logTee lazily tees output into the per-command log under dir. The file
// is created with the oracle's YYYYmmddTHHMMSS-<pid>-<cmd>.log name on
// first write, and starts with the oracle's "Logging to" header.
type logTee struct {
	dir, cmd string
	f        *os.File
	path     string
}

func (l *logTee) Write(p []byte) (int, error) {
	if l.f == nil {
		if err := os.MkdirAll(l.dir, 0o700); err != nil {
			return len(p), nil
		}
		name := fmt.Sprintf("%s-%d-%s.log", time.Now().Format("20060102T150405"), os.Getpid(), strings.ReplaceAll(l.cmd, "/", "_"))
		l.path = filepath.Join(l.dir, name)
		f, err := os.OpenFile(l.path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err != nil {
			return len(p), nil
		}
		l.f = f
		if _, err := fmt.Fprintf(f, "Logging to %s\n", l.path); err != nil {
			return len(p), nil
		}
	}
	if _, err := l.f.Write(p); err != nil {
		return len(p), nil
	}
	return len(p), nil
}

// signalExitCode maps an interrupt signal to its exit code. The oracle
// exits 130 for both INT and TERM.
func signalExitCode(sig os.Signal) int {
	switch sig {
	case os.Interrupt, syscall.SIGTERM:
		return 130
	default:
		return 1
	}
}

// commitFailure mirrors the original implementation's tail failure branch: if the decision is
// accepted, note the accepted-but-incomplete run; otherwise roll back.
func commitFailure(tr *tx.Tx, stderr io.Writer) {
	decision, _, err := tx.DecisionRecord(tr.LogDir, tr.RunID)
	if err == nil && decision == tx.DecisionAccepted {
		writef(stderr, "Run %s accepted; cleanup is incomplete. Retry: %s recover %s\n",
			tr.RunID, tx.InvokeFile, tr.RunID)
		return
	}
	_ = tr.Rollback(tr.LogFile, stderr)
}

// stubHint says which area owns the missing implementation, for the
// not-implemented diagnostic. cmd must be a known command (checked by the
// caller).
func stubHint(cmd string) string {
	switch cmd {
	case "mac":
		return "mac companion commands"
	case "pair", "self", "_register-existing", "_verify-existing", "_prepare-peer",
		"_prepare-commit", "_commit-local", "_check-pair-network":
		return "fabric orchestration: pair and self"
	case "bench", "autotune", "build-nccl", "test-nccl", "tune-nccl",
		"clean-nccl", "tune-inference":
		return "benchmarks and the NCCL workflow"
	case "setup-vllm", "vllm-up", "vllm-down", "sglang-up", "sglang-down",
		"_client-serve":
		return "serving and the client-serve path"
	case "tune-docker", "harden-sudo", "harden-sshd":
		return "host tuning"
	case "grant", "sync-models", "purge", "_purge-local",
		"_grant-local", "_trust-local", "_docker-group", "_state-publish",
		"_run-command", "_refresh-env":
		return "not yet implemented"
	default:
		return "not yet implemented"
	}
}

// cliRollbackLocal implements the original implementation's `recover <run-id>` path:
// validate the id, load the run, and replay the journal in fresh shells.
//
// Args: args are the positional arguments after `recover`
// ([run-id, [--coordinator]]).
//
// Returns: the exit code — 0 on success, 1 on error.
func cliRollbackLocal(args []string, stderr io.Writer) int {
	if os.Geteuid() == 0 || os.Getenv("SUDO_USER") != "" {
		writef(stderr, "run as your regular user, not root/sudo (sudo is used internally).\n")
		return 1
	}

	runID := ""
	coordinator := false
	if len(args) > 0 {
		runID = args[0]
	}
	if len(args) > 1 {
		for _, a := range args[1:] {
			if a == "--coordinator" {
				coordinator = true
			}
		}
	}

	if !tx.ValidRunID(runID) {
		writef(stderr, "Recovery requires the original run identifier.\n")
		return 1
	}

	logDir := tx.LogDirFor(os.Getenv("HOME"))
	if coordinator {
		_, runErr := os.Stat(filepath.Join(logDir, "run-"+runID))
		_, accErr := os.Stat(filepath.Join(logDir, "accepted-"+runID))
		if runErr != nil && accErr != nil {
			// Coordinator recovery without local snapshots succeeds early.
			return 0
		}
	}
	// A finished accepted run (accepted done, artifacts already dropped)
	// needs no work on a second recovery.
	if raw, err := os.ReadFile(filepath.Join(logDir, "decision-"+runID)); err == nil && strings.TrimSuffix(string(raw), "\n") == runID+" accepted done" {
		if _, err := os.Stat(filepath.Join(logDir, "accepted-"+runID)); err != nil {
			if _, err := os.Stat(filepath.Join(logDir, "run-"+runID)); err != nil {
				return 0
			}
		}
	}
	tr, err := tx.Load(logDir, runID)
	if err != nil {
		writef(stderr, "dgx: recover: %s\n", err.Error())
		return 1
	}
	defer tr.Release()

	// A prepared run is waiting on the coordinator's vote: resolve it
	// before any local action (resolve_run_decision).
	if _, err := os.Stat(filepath.Join(tr.RunDir, "prepared")); err == nil {
		if code := commands.ResolveRunDecision(tr, stderr); code != 0 {
			return code
		}
	}

	// Already rolled back and the active pointer still names this run:
	// finish the final cleanup and return success, like the original implementation.
	// A peer run without coordinator authorization keeps its active pointer.
	if tr.Decision == tx.DecisionAbort {
		if _, err := os.Stat(filepath.Join(tr.RunDir, "rolled-back")); err == nil {
			active, err := activeRunFor(logDir)
			if err != nil {
				writef(stderr, "dgx: recover: %s\n", err.Error())
				return 1
			}
			if active != runID {
				return 0
			}
			if !coordinator {
				commands.ReleaseRollbackOwner(tr, logDir, runID, stderr)
				return 0
			}
			if err := os.Remove(filepath.Join(logDir, "active")); err != nil && !os.IsNotExist(err) {
				writef(stderr, "dgx: recover: %s\n", err.Error())
				return 1
			}
			return 0
		}
	}

	if _, err := os.Stat(tr.RunDir); err != nil {
		if !coordinator {
			writef(stderr, "Missing recovery snapshots: %s\n", tr.RunDir)
			return 1
		}
		// Coordinator recovery without local snapshots succeeds early.
		return 0
	}

	logPath := tr.LogFile
	if logPath == "" {
		logPath = filepath.Join(logDir, "recovery-"+runID+".log")
	}
	// An accepted run resumes peer/serving cleanup before finishing;
	// a failure leaves it accepted for retry instead of deleting.
	if tr.Decision == tx.DecisionAccepted {
		if commands.ResumeAcceptedCleanup(tr, stderr) != 0 {
			return 1
		}
	}
	if err := tr.Rollback(logPath, stderr); err != nil {
		writef(stderr, "dgx: recover: %s\n", err.Error())
		return 1
	}
	// A peer keeps its active pointer until the coordinator finishes
	// recovery (release_rollback_owner); an authorized recovery releases it.
	if !coordinator {
		commands.ReleaseRollbackOwner(tr, logDir, runID, stderr)
	}
	return 0
}

// activeRunFor mirrors the tx active-run pointer read for the recovery cli.
func activeRunFor(logDir string) (string, error) {
	raw, err := os.ReadFile(filepath.Join(logDir, "active"))
	if err != nil {
		if os.IsNotExist(err) {
			return "", nil
		}
		return "", err
	}
	return strings.TrimSuffix(string(raw), "\n"), nil
}
