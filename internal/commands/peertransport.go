package commands

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	osuser "os/user"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/fabric"
	sshkit "github.com/beardedeagle/dgx/internal/ssh"
	"github.com/beardedeagle/dgx/internal/tx"
)

// sha256Hex renders the hex checksum of data.
func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// Peer transport mirroring the oracle's peer_stage / peer_run / peer_prepare
// (spark-pair-setup.sh:1837-1895): the coordinator stages its own tool on
// the peer and runs internal commands against it under the run context.
// The Go port stages the running dgx binary itself (where the oracle stages
// the script payload), so peers need no pre-installed tool.
//
// Every peer invocation goes through the ssh SDK (internal/ssh); no ssh
// child process is spawned.

// peerStaged remembers the staged binary path per target within one
// process (peer_prepare stages once, then peer_run reuses it).
var peerStaged = map[string]string{}

// peerPrepared tracks whether _prepare-peer has been issued for a target
// in this process (journaled rollback + transaction arming). The staged
// check (_check-pair-network) runs before this, mirroring the oracle's
// peer_stage -> _check-pair-network -> peer_prepare order.
var peerPrepared = map[string]bool{}

// peerUser resolves the ssh login user (USER, then the OS user).
func peerUser() string {
	if u := os.Getenv("USER"); u != "" {
		return u
	}
	if current, err := osuser.Current(); err == nil && current != nil {
		return current.Username
	}
	return ""
}

// peerBaseArgs builds the ssh argv head for one peer: BaseArgs with the
// shared key when present (the oracle's peer_ssh identity rule: -i
// $SHARED_KEY only when the file exists), plus the control-master flags so
// the SDK client cache (X3: persistent session across the run) applies.
// Password fallback rides no-BatchMode on first connect; the SDK gate
// removes BatchMode for the establish attempt so BatchMode never blocks
// the password prompt.
func peerBaseArgs(target string) ([]string, error) {
	priv, _ := SharedKeyPaths(os.Getenv("HOME"))
	useKey := false
	if _, err := os.Stat(priv); err == nil {
		useKey = true
	}
	base, err := sshkit.BaseArgs(priv, useKey)
	if err != nil {
		return nil, err
	}
	if !useKey {
		// First connect: allow the password prompt (oracle batch=no).
		var filtered []string
		for i := 0; i < len(base); i++ {
			if base[i] == "-o" && i+1 < len(base) && base[i+1] == "BatchMode=yes" {
				i++
				continue
			}
			filtered = append(filtered, base[i])
		}
		base = filtered
	}
	if control, err := sshkit.ConnectArgs("yes", peerControlPath(target)); err == nil {
		base = append(base, control...)
	}
	return append(base, peerUser()+"@"+target), nil
}

// peerControlPath is the cached-client socket path for one target.
func peerControlPath(target string) string {
	home, _ := os.UserHomeDir()
	name := strings.ReplaceAll(target, " ", "_")
	name = strings.ReplaceAll(name, "/", "_")
	return filepath.Join(home, ".spark-pair-logs", "control-"+name)
}

// sshPeer runs one remote command on target through the ssh SDK, streaming
// stdin/stdout/stderr through. A nil stdout/stderr discards.
func sshPeer(target, remote string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	base, err := peerBaseArgs(target)
	if err != nil {
		return -1, err
	}
	args := append(base, remote)
	return sshkit.Run(args, stdin, stdout, stderr)
}

// stagePeerBinary creates the peer's recovery directory and uploads the
// running binary there, returning the staged path and the directory. It
// mirrors peer_stage's directory checks (user-owned, no group/other write
// bits, peer.XXXXXXXX shape) and its cat+chmod upload.
func stagePeerBinary(target string) (string, string, error) {
	const mkdirScript = "set -e\n" +
		"umask 077\n" +
		"directory=\"$HOME/.spark-pair-logs\"\n" +
		"test ! -L \"$directory\"\n" +
		"mkdir -p -- \"$directory\"\n" +
		"test -O \"$directory\"\n" +
		"mode=$(stat -c %a \"$directory\")\n" +
		"test \"$((0$mode & 022))\" -eq 0\n" +
		"mktemp -d \"$directory/peer.XXXXXXXX\"\n"
	base, err := peerBaseArgs(target)
	if err != nil {
		return "", "", err
	}
	var out bytes.Buffer
	args := append(base, "bash", "-s")
	code, err := sshkit.Run(args, strings.NewReader(mkdirScript), &out, nil)
	if err != nil || code != 0 {
		return "", "", fmt.Errorf("commands: peer stage %s: mkdir (exit %d): %w", target, code, err)
	}
	dir := strings.TrimSuffix(out.String(), "\n")
	if !filepath.IsAbs(dir) || !strings.Contains(dir, "/.spark-pair-logs/peer.") {
		return "", "", fmt.Errorf("commands: peer stage %s: unexpected directory %q", target, dir)
	}
	stageCmd, err := sshkit.StageBinaryCommand(dir)
	if err != nil {
		return "", "", err
	}
	self, err := os.Executable()
	if err != nil {
		return "", "", fmt.Errorf("commands: peer stage %s: read own binary: %w", target, err)
	}
	binary, err := os.ReadFile(self)
	if err != nil {
		return "", "", fmt.Errorf("commands: peer stage %s: read own binary: %w", target, err)
	}
	code, err = sshPeer(target, stageCmd, bytes.NewReader(binary), io.Discard, io.Discard)
	if err != nil || code != 0 {
		return "", "", fmt.Errorf("commands: peer stage %s: upload (exit %d): %w", target, code, err)
	}
	// X8: verify size and checksum of the staged binary.
	wantSize := len(binary)
	var sumOut bytes.Buffer
	sizeCmd := "sha256sum " + dir + "/dgx; wc -c < " + dir + "/dgx"
	scode, serr := sshPeer(target, sizeCmd, nil, &sumOut, nil)
	if serr != nil || scode != 0 {
		return "", "", fmt.Errorf("commands: peer stage %s: verify (exit %d): %w", target, scode, serr)
	}
	wantSum := sha256Hex(binary)
	remoteSum := strings.Fields(sumOut.String())
	if len(remoteSum) < 2 || remoteSum[0] != wantSum {
		return "", "", fmt.Errorf("commands: peer stage %s: checksum mismatch", target)
	}
	if c, err := strconv.Atoi(strings.TrimSpace(remoteSum[1])); err != nil || c != wantSize {
		return "", "", fmt.Errorf("commands: peer stage %s: size mismatch", target)
	}
	return dir + "/dgx", dir, nil
}

// peerRunBinary runs one internal command on the staged peer binary under
// the run context, streaming stdin through (the oracle's peer_run stdin
// contract: payloads such as the grant key ride on stdin).
func peerRunBinary(target, runID, base string, stdin io.Reader, stdout, stderr io.Writer, dgxPath string, args ...string) (int, error) {
	cmd, err := sshkit.ExecutorCommand(runID, base, dgxPath, args...)
	if err != nil {
		return -1, err
	}
	return sshPeer(target, cmd, stdin, stdout, stderr)
}

// peerBash runs one bash snippet on target over ssh with printf-style args
// (the oracle's _run-command provisional bash -c form, minus the
// transaction-context wrapper; callers needing SPARK_RUN_ID should prefer
// peerRunBinary).
func peerBash(target, script string, stdin io.Reader, stdout, stderr io.Writer, args ...string) (int, error) {
	remote := shellJoinWords(append([]string{"bash", "-c", script}, args...))
	return sshPeer(target, remote, stdin, stdout, stderr)
}

// sshPeerTTY runs one remote command with a PTY (-t) so the peer's sudo
// password prompt can reach the controlling terminal. Non-TTY peers keep
// the default sshPeer path.
func sshPeerTTY(target string, tty bool, remote string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	base, err := peerBaseArgsWithTTY(target, tty)
	if err != nil {
		return -1, err
	}
	args := append(base, remote)
	return sshkit.Run(args, stdin, stdout, stderr)
}

// peerBaseArgsWithTTY adds -t before the destination when tty is set. The
// SDK transport maps -t to RequestPty on the session channel.
func peerBaseArgsWithTTY(target string, tty bool) ([]string, error) {
	priv, _ := SharedKeyPaths(os.Getenv("HOME"))
	useKey := false
	if _, err := os.Stat(priv); err == nil {
		useKey = true
	}
	base, err := sshkit.BaseArgs(priv, useKey)
	if err != nil {
		return nil, err
	}
	if tty {
		base = append(base, "-t")
	}
	return append(base, peerUser()+"@"+target), nil
}

// peerRunBinaryTTY runs one internal command on the staged peer binary
// with an optional PTY for interactive sudo prompting (self/apply paths).
func peerRunBinaryTTY(target, runID, base string, stdin io.Reader, stdout, stderr io.Writer, dgxPath string, args ...string) (int, error) {
	cmd, err := sshkit.ExecutorCommand(runID, base, dgxPath, args...)
	if err != nil {
		return -1, err
	}
	return sshPeerTTY(target, true, cmd, stdin, stdout, stderr)
}

// peerRollbackInverse builds the coordinator-side rollback inverse for one
// staged peer (oracle rollback_peer): ssh to the peer and run its staged
// binary's recover as coordinator. The inverse runs through the
// local rollback's bash replay, so it is a plain shell word string.
// X5: shared key, keepalives and a PTY match the oracle.
func peerRollbackInverse(target, dgxPath, runID string) string {
	remote := shellJoinWords([]string{dgxPath, "recover", runID, "--coordinator"})
	args := []string{"ssh", "-t", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
		"-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3"}
	if priv, _ := SharedKeyPaths(os.Getenv("HOME")); priv != "" {
		if _, err := os.Stat(priv); err == nil {
			args = append(args, "-i", priv, "-o", "IdentitiesOnly=yes")
		}
	}
	args = append(args, peerUser()+"@"+target, remote)
	return shellJoinWords(args)
}

// ensureSharedKeyConfigBlock writes the ~/.ssh/config block that picks the
// shared key for fabric hosts, so peer undo can log in after revocation.
// The Host list scopes to fabric aliases, never "*".
func ensureSharedKeyConfigBlock() error {
	home, err := os.UserHomeDir()
	if err != nil {
		return err
	}
	dir := filepath.Join(home, ".ssh")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	path := filepath.Join(dir, "config")
	block := "# spark-pair-begin\n# Limit automatic key selection to fabric hosts.\nHost *-cx0 *-cx1 *-cx2 *-cx3 *-mgmt\n    IdentityFile ~/.ssh/id_ed25519_shared\n    IdentitiesOnly yes\n# spark-pair-end\n"
	raw, err := os.ReadFile(path)
	text := string(raw)
	if err == nil && strings.Contains(text, "# spark-pair-begin") {
		// Replace the managed block idempotently via the same strip the
		// purge path uses.
		text = removeManagedBlock(text)
	}
	text += block
	return os.WriteFile(path, []byte(text), 0o600)
}

// stagedPeersPath is the persisted staged-peer list inside the run dir,
// so an accepted recovery can resume the commit round in a new process.
func stagedPeersPath(tr *tx.Tx) string {
	return filepath.Join(tr.RunDir, "peers")
}

// saveStagedPeers persists the in-memory staged map into the run dir.
func saveStagedPeers(tr *tx.Tx) {
	if tr == nil || tr.RunDir == "" || len(peerStaged) == 0 {
		return
	}
	var b strings.Builder
	for target, dgxPath := range peerStaged {
		b.WriteString(target)
		b.WriteByte('\t')
		b.WriteString(dgxPath)
		b.WriteByte('\n')
	}
	_ = os.WriteFile(stagedPeersPath(tr), []byte(b.String()), 0o600)
}

// loadStagedPeers restores the staged map from the run dir when it is empty
// (a recovery process). Returns true when a persisted list was found.
func loadStagedPeers(tr *tx.Tx) bool {
	if tr == nil || len(peerStaged) != 0 {
		return len(peerStaged) != 0
	}
	raw, err := os.ReadFile(stagedPeersPath(tr))
	if err != nil {
		return false
	}
	loaded := false
	for _, line := range strings.Split(string(raw), "\n") {
		if line == "" {
			continue
		}
		target, dgxPath, ok := strings.Cut(line, "\t")
		if !ok || target == "" || dgxPath == "" {
			continue
		}
		peerStaged[target] = dgxPath
		loaded = true
	}
	return loaded
}

// PrepareRound asks every staged peer to vote (the oracle's
// transaction_accept round): peer_run _prepare-commit per staged target.
// It runs before the coordinator accepts; any failure leaves the run
// pending for recovery.
//
// Args: tr is the coordinator's held transaction; stderr receives
// diagnostics.
//
// Returns: 0 when every staged peer voted yes; 1 otherwise.
func PrepareRound(tr *tx.Tx, stderr io.Writer) int {
	loadStagedPeers(tr)
	saveStagedPeers(tr)
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	for target, dgxPath := range peerStaged {
		code, err := peerRunBinary(target, tr.RunID, base, nil, io.Discard, stderr, dgxPath, "_prepare-commit")
		if err != nil || code != 0 {
			_, _ = fmt.Fprintf(stderr, "commands: commit vote %s failed (exit %d): %v\n", target, code, err)
			return 1
		}
	}
	return 0
}

// CommitRound runs the transaction commit round: every staged peer commits
// via _commit-local (the oracle's transaction_cleanup round), after the
// coordinator accepted.
//
// Args: tr is the coordinator's held transaction; stderr receives
// diagnostics.
//
// Returns: 0 when every staged peer committed; 1 otherwise.
func CommitRound(tr *tx.Tx, stderr io.Writer) int {
	loadStagedPeers(tr)
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	failed := false
	for target, dgxPath := range peerStaged {
		code, err := peerRunBinary(target, tr.RunID, base, nil, io.Discard, stderr, dgxPath, "_commit-local")
		if err != nil || code != 0 {
			_, _ = fmt.Fprintf(stderr, "Accepted configuration; cleanup pending on %s.\n", target)
			failed = true
		}
	}
	if failed {
		return 1
	}
	return 0
}

// ResumeAcceptedCleanup resumes transaction_cleanup for an accepted run
// after a coordinator crash: peer commits, then serving retained cleanup.
// The caller finishes with Rollback (accepted done + delete) only when this
// returns 0; a failure leaves the run accepted for retry.
func ResumeAcceptedCleanup(tr *tx.Tx, stderr io.Writer) int {
	loadStagedPeers(tr)
	if CommitRound(tr, stderr) != 0 {
		return 1
	}
	if ServingCommit(tr, stderr) != 0 {
		return 1
	}
	if MtuSweepCommit(tr, stderr) != 0 {
		return 1
	}
	return 0
}

// peerStageOnly stages the binary on a peer WITHOUT arming a peer run
// (X7/O5: purge copies the tool only, never peer_prepare).
func peerStageOnly(target string) (string, error) {
	dgxPath, _, err := stagePeerBinary(target)
	if err != nil {
		return "", err
	}
	peerStaged[target] = dgxPath
	return dgxPath, nil
}

// cleanupPeerStaged removes staged binaries from peers after the run (X8:
// cleanup_peer_scripts equivalent).
func cleanupPeerStaged(targets []string, stderr io.Writer) {
	for _, target := range targets {
		dgxPath := peerStaged[target]
		if dgxPath == "" {
			continue
		}
		dir := filepath.Dir(dgxPath)
		script := "rm -f -- " + dir + "/dgx " + dir + "/dgx.tmp; rmdir -- " + dir
		_, _ = peerBash(target, script, nil, io.Discard, stderr)
		delete(peerStaged, target)
		delete(peerPrepared, target)
	}
}

// ResolveRunDecision mirrors resolve_run_decision: on a prepared peer run
// it fetches the coordinator's decision record over ssh and records it
// locally (accept or abort). A still-pending coordinator leaves everything
// untouched and returns 1 with the retry line.
//
// Args: tr is the loaded peer transaction; stderr receives diagnostics.
//
// Returns: 0 once the decision is local (or already local); 1 while the
// coordinator is unreachable or still pending.
func ResolveRunDecision(tr *tx.Tx, stderr io.Writer) int {
	decision, _, err := tx.DecisionRecord(tr.LogDir, tr.RunID)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if decision != tx.DecisionPending {
		return 0
	}
	coordinator, coordLogDir := coordinatorRoute(tr.RunDir)
	if coordinator == "" || !filepath.IsAbs(coordLogDir) {
		_, _ = fmt.Fprintf(stderr, "Run %s has no recorded coordinator route; recovery remains pending.\n", tr.RunID)
		return 1
	}
	decisionPath := filepath.Join(coordLogDir, "decision-"+tr.RunID)
	var out bytes.Buffer
	code, runErr := sshPeer(coordinator, "cat -- "+serveQuote(decisionPath), nil, &out, nil)
	record := strings.TrimSpace(out.String())
	if runErr != nil || code != 0 {
		_, _ = fmt.Fprintf(stderr, "Run %s: decision pending on %s: Retry: dgx recover %s\n", tr.RunID, coordinator, tr.RunID)
		return 1
	}
	switch {
	case record == tr.RunID+" accepted" || strings.HasPrefix(record, tr.RunID+" accepted "):
		if err := tr.Accept(); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case record == tr.RunID+" abort":
		if err := atomic.Publish(filepath.Join(tr.LogDir, "decision-"+tr.RunID), []byte(record+"\n"), ""); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		return 0
	case record == tr.RunID+" pending":
		_, _ = fmt.Fprintf(stderr, "Run %s: decision pending on %s: Retry: dgx recover %s\n", tr.RunID, coordinator, tr.RunID)
		return 1
	default:
		_, _ = fmt.Fprintf(stderr, "Invalid decision from %s for run %s; recovery remains pending.\n", coordinator, tr.RunID)
		return 1
	}
}

// ReleaseRollbackOwner keeps the peer's active pointer until the
// coordinator completes recovery (release_rollback_owner): it rewrites the
// active file rollback cleared and notes the retained ownership.
//
// Args: tr is the just-recovered transaction; logDir/runID locate the
// active file; stderr receives the ownership note.
func ReleaseRollbackOwner(tr *tx.Tx, logDir, runID string, stderr io.Writer) {
	coordinator, _ := coordinatorRoute(tr.RunDir)
	if coordinator == "" {
		return
	}
	if err := os.WriteFile(filepath.Join(logDir, "active"), []byte(runID), 0o644); err != nil {
		_, _ = fmt.Fprintf(stderr, "dgx: recover: restore active pointer: %v\n", err)
		return
	}
	_, _ = fmt.Fprintf(stderr, "Local restoration finished; run %s remains owned until %s completes recovery.\n", runID, coordinator)
}

// coordinatorRoute resolves the coordinator route for a peer run. It reads
// the Go payload (<RunDir>/coordinator) first, then falls back to the
// oracle's declare -p context (<RunDir>/context, RUN_COORDINATOR /
// RUN_COORD_LOG_DIR) so a run started by either binary can be resolved.
func coordinatorRoute(runDir string) (coordinator, coordLogDir string) {
	raw, err := os.ReadFile(filepath.Join(runDir, "coordinator"))
	if err == nil {
		for _, line := range strings.Split(string(raw), "\n") {
			switch {
			case strings.HasPrefix(line, "RUN_COORDINATOR="):
				coordinator = strings.TrimPrefix(line, "RUN_COORDINATOR=")
			case strings.HasPrefix(line, "RUN_COORD_LOG_DIR="):
				coordLogDir = strings.TrimPrefix(line, "RUN_COORD_LOG_DIR=")
			}
		}
		if coordinator != "" && coordLogDir != "" {
			return coordinator, coordLogDir
		}
	}
	return coordinatorFromContext(runDir)
}

// coordinatorFromContext parses the declare -p lines in <RunDir>/context
// for RUN_COORDINATOR and RUN_COORD_LOG_DIR.
func coordinatorFromContext(runDir string) (coordinator, coordLogDir string) {
	raw, err := os.ReadFile(filepath.Join(runDir, "context"))
	if err != nil {
		return "", ""
	}
	for _, line := range strings.Split(string(raw), "\n") {
		for _, key := range []string{"RUN_COORDINATOR=", "RUN_COORD_LOG_DIR="} {
			idx := strings.Index(line, key)
			if idx < 0 {
				continue
			}
			value, err := unquoteContextValue(strings.TrimSpace(line[idx+len(key):]))
			if err != nil {
				continue
			}
			if key == "RUN_COORDINATOR=" {
				coordinator = value
			} else {
				coordLogDir = value
			}
		}
	}
	return coordinator, coordLogDir
}

// unquoteContextValue decodes one declare -p value: a double-quoted string
// with backslash escapes or a plain token.
func unquoteContextValue(s string) (string, error) {
	if s == "" {
		return "", fmt.Errorf("empty")
	}
	var b strings.Builder
	if strings.HasPrefix(s, "\"") {
		for i := 1; i < len(s); i++ {
			if s[i] == '"' {
				return b.String(), nil
			}
			if s[i] == '\\' && i+1 < len(s) {
				i++
				switch s[i] {
				case 'n':
					b.WriteByte('\n')
				case 't':
					b.WriteByte('\t')
				case 'r':
					b.WriteByte('\r')
				default:
					b.WriteByte(s[i])
				}
				continue
			}
			b.WriteByte(s[i])
		}
		return b.String(), nil
	}
	if strings.HasPrefix(s, "'") && strings.HasSuffix(s, "'") && len(s) >= 2 {
		return strings.ReplaceAll(s[1:len(s)-1], `'\''`, `'`), nil
	}
	fields := strings.Fields(s)
	if len(fields) > 0 {
		return fields[0], nil
	}
	return s, nil
}

// peerPrepareReal mirrors peer_prepare: stage the binary, journal the peer
// rollback inverse, then run _prepare-peer on the peer with the
// coordinator/alias selection (existing fabric: control host; direct:
// host-mgmt). It returns the staged binary path. A staged-but-unprepared
// target (the _check-pair-network path) reuses its staged binary and only
// journals plus _prepare-peer; a prepared target is a no-op.
func peerPrepareReal(r runner, tr *tx.Tx, target, runID, base string) (string, error) {
	home := os.Getenv("HOME")
	for _, path := range []string{filepath.Join(home, ".ssh"), filepath.Join(home, ".ssh", "known_hosts")} {
		if _, err := snapshotDirAware(r, tr, path, false); err != nil {
			return "", err
		}
	}
	var dgxPath string
	var err error
	if existing, ok := peerStaged[target]; ok {
		dgxPath = existing
	} else {
		dgxPath, _, err = stagePeerBinary(target)
		if err != nil {
			return "", err
		}
		peerStaged[target] = dgxPath
	}
	if peerPrepared[target] {
		return dgxPath, nil
	}
	if err := tr.Journal(peerRollbackInverse(target, dgxPath, runID)); err != nil {
		return "", err
	}
	hostname, _ := os.Hostname()
	coordinator := hostname + ".local"
	alias := hostname + "-cx0"
	if fabric.ExistingFabric(fabricLayout()) {
		coordinator = clusterControlName(hostname, true)
		alias = coordinator
	}
	if fabric.DirectFabric(fabricLayout()) {
		coordinator = hostname + "-mgmt"
		alias = coordinator
	}
	code, err := peerRunBinary(target, runID, base, nil, io.Discard, nil, dgxPath,
		"_prepare-peer", coordinator, tr.LogDir, alias)
	if err != nil || code != 0 {
		return "", fmt.Errorf("commands: peer prepare %s: _prepare-peer (exit %d): %w", target, code, err)
	}
	peerPrepared[target] = true
	return dgxPath, nil
}
