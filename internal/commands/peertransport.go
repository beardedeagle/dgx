package commands

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	osuser "os/user"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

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
		base = append(base, control[1:]...)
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

func pairPeerHostname(target string) (string, bool) {
	destination := peerUser() + "@" + target
	priv, _ := SharedKeyPaths(os.Getenv("HOME"))
	for _, trust := range []string{"yes", "accept-new"} {
		_, keyErr := os.Stat(priv)
		identity, err := sshkit.BaseArgs(priv, trust == "yes" && keyErr == nil)
		if err != nil {
			return "", false
		}
		control, err := sshkit.ConnectArgs(trust, peerControlPath(target))
		if err != nil {
			return "", false
		}
		if trust == "accept-new" {
			identity = nil
		}
		var out bytes.Buffer
		// A successful first login remains available while pairing changes keys.
		args := append(identity, control[1:]...)
		if code, err := sshRun(append(args, destination, "hostname"), nil, &out, nil); err == nil && code == 0 {
			return strings.TrimSpace(out.String()), true
		}
	}
	return "", false
}

// sshPeer runs one remote command on target through the ssh SDK, streaming
// stdin/stdout/stderr through. A nil stdout/stderr discards.
func sshPeer(target, remote string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	base, err := peerBaseArgs(target)
	if err != nil {
		return -1, err
	}
	args := append(base, remote)
	return sshRun(args, stdin, stdout, stderr)
}

// stagePeerBinary creates the peer's recovery directory and uploads the
// running binary there, returning the verified staged executable path.
func stagePeerBinary(target string) (string, error) {
	return stagePeerBinaryWithRecovery(target, nil)
}

func stagePeerBinaryWithRecovery(target string, tr *tx.Tx) (dgxPath string, stageErr error) {
	self, err := os.Executable()
	if err != nil {
		return "", fmt.Errorf("commands: peer stage %s: read own binary: %w", target, err)
	}
	binary, err := os.ReadFile(self)
	if err != nil {
		return "", fmt.Errorf("commands: peer stage %s: read own binary: %w", target, err)
	}
	remote := peerStageRemote{target: target}
	home, err := remote.run(nil, "printenv", "HOME")
	if err != nil {
		return "", err
	}
	logDir := strings.TrimSuffix(home, "\n") + "/.spark-pair-logs"
	var token [16]byte
	if _, err := rand.Read(token[:]); err != nil {
		return "", fmt.Errorf("commands: peer stage %s: random identifier: %w", target, err)
	}
	dir := logDir + "/peer.dgx" + hex.EncodeToString(token[:])
	if !validPeerStageDir(dir) {
		return "", fmt.Errorf("commands: peer stage %s: unexpected directory %q", target, dir)
	}
	stagedBinary := filepath.Join(dir, "dgx")
	if tr != nil {
		if err := tr.Journal("cleanup_peer_stage", target, stagedBinary); err != nil {
			return "", fmt.Errorf("commands: peer stage %s: record cleanup: %w", target, err)
		}
	}
	stageExists := false
	defer func() {
		if stageErr == nil {
			return
		}
		var err error
		if stageExists {
			// An exclusive mkdir failure does not transfer ownership of
			// an existing directory to this run.
			if tr != nil {
				err = atomic.Publish(peerStageRetirementMarker(tr.RunDir, target, stagedBinary), []byte(peerStageRetired), "")
			}
		} else if tr != nil {
			err = cleanupRecordedPeerStage(tr.RunDir, target, stagedBinary, io.Discard)
		} else {
			err = removePeerStage(target, stagedBinary, io.Discard)
		}
		if err != nil {
			stageErr = errors.Join(stageErr, fmt.Errorf("commands: peer stage %s: cleanup: %w", target, err))
		}
	}()
	uid, err := remote.uid()
	if err != nil {
		return "", err
	}
	logInfo, err := remote.stat(logDir)
	if errors.Is(err, os.ErrNotExist) {
		if err = remote.mkdir(logDir); err != nil && !errors.Is(err, os.ErrExist) {
			return "", err
		}
		logInfo, err = remote.stat(logDir)
	}
	if err != nil {
		return "", err
	}
	if !logInfo.ownedDir(uid, 0o022) {
		return "", fmt.Errorf("commands: peer stage %s: unsafe log directory %q", target, logDir)
	}
	if err := remote.mkdir(dir); err != nil {
		stageExists = errors.Is(err, os.ErrExist)
		return "", err
	}
	if err := remote.mkdir(filepath.Join(dir, peerStageOwnership)); err != nil {
		return "", err
	}
	if err := remote.upload(stagedBinary, binary, uid); err != nil {
		return "", err
	}
	return stagedBinary, nil
}

func (p peerStageRemote) upload(stagedBinary string, binary []byte, uid uint64) error {
	temporary := stagedBinary + ".tmp"
	if _, err := p.run(bytes.NewReader(binary), "dd", "of="+temporary, "bs=1M", "status=none", "conv=excl,fsync"); err != nil {
		return err
	}
	if _, err := p.run(nil, "chmod", "0700", "--", temporary); err != nil {
		return err
	}
	if _, err := p.run(nil, "mv", "-T", "--", temporary, stagedBinary); err != nil {
		return err
	}
	info, err := p.stat(stagedBinary)
	if err != nil {
		return err
	}
	if info.mode != 0o100700 || info.uid != uid || info.links != 1 || info.size != uint64(len(binary)) {
		return fmt.Errorf("commands: peer stage %s: unexpected executable metadata", p.target)
	}
	digest, err := p.run(nil, "sha256sum", "-zb", "--", stagedBinary)
	if err != nil {
		return err
	}
	if digest != sha256Hex(binary)+" *"+stagedBinary+"\x00" {
		return fmt.Errorf("commands: peer stage %s: checksum mismatch", p.target)
	}
	return nil
}

const peerStageOwnership = ".dgx-stage"

// peerStageRemote invokes one Linux bootstrap executable at a time. A
// fixed locale makes coreutils' missing-file and collision errors unambiguous.
type peerStageRemote struct {
	target   string
	recovery bool
}

func (p peerStageRemote) run(stdin io.Reader, program string, args ...string) (string, error) {
	command := shellJoinWords(append([]string{"env", "LC_ALL=C", program}, args...))
	var out, diagnostics bytes.Buffer
	var code int
	var err error
	if p.recovery {
		code, err = sshPeerWithRecovery(p.target, false, command, func(args []string) (int, error) {
			// A lost connection may already have returned part of a row.
			out.Reset()
			diagnostics.Reset()
			return sshRun(args, nil, &out, &diagnostics)
		})
	} else {
		code, err = sshPeer(p.target, command, stdin, &out, &diagnostics)
	}
	if err != nil {
		return "", fmt.Errorf("commands: peer stage %s: %s: %w", p.target, program, err)
	}
	if code == 0 {
		return out.String(), nil
	}
	detail := strings.TrimSpace(diagnostics.String())
	if (program == "stat" || program == "rmdir") && strings.HasSuffix(detail, ": No such file or directory") {
		return "", os.ErrNotExist
	}
	if program == "mkdir" && strings.HasSuffix(detail, ": File exists") {
		return "", os.ErrExist
	}
	return "", fmt.Errorf("commands: peer stage %s: %s (exit %d): %s", p.target, program, code, detail)
}

func (p peerStageRemote) uid() (uint64, error) {
	output, err := p.run(nil, "id", "-u")
	if err != nil {
		return 0, err
	}
	uid, err := strconv.ParseUint(strings.TrimSuffix(output, "\n"), 10, 32)
	if err != nil {
		return 0, fmt.Errorf("commands: peer stage %s: invalid user id", p.target)
	}
	return uid, nil
}

type peerStageStat struct {
	mode, uid, size, links uint64
}

func (s peerStageStat) ownedDir(uid uint64, forbiddenMode uint64) bool {
	return s.mode&0o170000 == 0o040000 && s.mode&forbiddenMode == 0 && s.uid == uid
}

func (p peerStageRemote) stat(path string) (peerStageStat, error) {
	output, err := p.run(nil, "stat", "-c", "%f %u %s %h", "--", path)
	if err != nil {
		return peerStageStat{}, err
	}
	fields := strings.Fields(output)
	if len(fields) == 4 {
		mode, modeErr := strconv.ParseUint(fields[0], 16, 32)
		uid, uidErr := strconv.ParseUint(fields[1], 10, 32)
		size, sizeErr := strconv.ParseUint(fields[2], 10, 64)
		links, linksErr := strconv.ParseUint(fields[3], 10, 64)
		if modeErr == nil && uidErr == nil && sizeErr == nil && linksErr == nil {
			return peerStageStat{mode: mode, uid: uid, size: size, links: links}, nil
		}
	}
	return peerStageStat{}, fmt.Errorf("commands: peer stage %s: invalid metadata for %q", p.target, path)
}

func (p peerStageRemote) mkdir(path string) error {
	_, err := p.run(nil, "mkdir", "-m", "0700", "--", path)
	return err
}

func (p peerStageRemote) rmdir(path string) error {
	_, err := p.run(nil, "rmdir", "--", path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

var peerStageDirName = regexp.MustCompile(`^peer\.dgx[0-9a-f]{32}$`)

func validPeerStageDir(dir string) bool {
	return filepath.IsAbs(dir) && filepath.Clean(dir) == dir &&
		filepath.Base(filepath.Dir(dir)) == ".spark-pair-logs" &&
		peerStageDirName.MatchString(filepath.Base(dir)) && !strings.ContainsAny(dir, "\n\r\x00")
}

func validPeerBinaryPath(path string) bool {
	dir := filepath.Dir(path)
	return path == filepath.Join(dir, "dgx") && validPeerStageDir(dir)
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

// sshPeerTTY runs one remote command with a PTY (-t) so the peer's sudo
// password prompt can reach the controlling terminal. Non-TTY peers keep
// the default sshPeer path.
func sshPeerTTY(target string, tty bool, remote string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	base, err := peerBaseArgsWithTTY(target, tty)
	if err != nil {
		return -1, err
	}
	args := append(base, remote)
	return sshRun(args, stdin, stdout, stderr)
}

// sshPeerRecovery keeps strict host-key checking when recovery has to
// reconnect after the peer changes its authorized keys.
func sshPeerRecovery(target string, tty bool, remote string, stderr io.Writer) (int, error) {
	return sshPeerWithRecovery(target, tty, remote, func(args []string) (int, error) {
		return sshRun(args, nil, io.Discard, stderr)
	})
}

func sshPeerWithRecovery(target string, tty bool, remote string, run func([]string) (int, error)) (int, error) {
	base, err := peerBaseArgsWithTTY(target, tty)
	if err != nil {
		return -1, err
	}
	code, err := run(append(base, remote))
	if err == nil {
		return code, nil
	}
	fallback := make([]string, 0, len(base))
	for i := 0; i < len(base); i++ {
		if i+1 < len(base) && (base[i] == "-i" ||
			base[i] == "-o" && (base[i+1] == "BatchMode=yes" || base[i+1] == "IdentitiesOnly=yes")) {
			i++
			continue
		}
		fallback = append(fallback, base[i])
	}
	if len(fallback) < len(base) {
		return run(append(fallback, remote))
	}
	return code, err
}

// peerBaseArgsWithTTY adds -t before the destination when tty is set. The
// SDK transport maps -t to RequestPty on the session channel.
func peerBaseArgsWithTTY(target string, tty bool) ([]string, error) {
	base, err := peerBaseArgs(target)
	if err != nil {
		return nil, err
	}
	if tty {
		destination := base[len(base)-1]
		base = append(base[:len(base)-1], "-t", destination)
	}
	return base, nil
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

// stagedPeersPath is the persisted staged-peer list inside the run dir,
// so an accepted recovery can resume the commit round in a new process.
func stagedPeersPath(tr *tx.Tx) string {
	return filepath.Join(tr.RunDir, "peers")
}

// saveStagedPeers persists the in-memory staged map into the run dir.
func saveStagedPeers(tr *tx.Tx) error {
	if tr == nil || tr.RunDir == "" || len(peerStaged) == 0 {
		return nil
	}
	var b strings.Builder
	for _, target := range stagedPeerTargets() {
		b.WriteString(target)
		b.WriteByte('\t')
		b.WriteString(peerStaged[target])
		b.WriteByte('\n')
	}
	return atomic.Publish(stagedPeersPath(tr), []byte(b.String()), "")
}

// loadStagedPeers restores the staged map when a recovery process starts.
func loadStagedPeers(tr *tx.Tx) error {
	if tr == nil || tr.RunDir == "" || len(peerStaged) != 0 {
		return nil
	}
	raw, err := os.ReadFile(stagedPeersPath(tr))
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	staged := make(map[string]string)
	for _, line := range strings.Split(string(raw), "\n") {
		if line == "" {
			continue
		}
		target, dgxPath, ok := strings.Cut(line, "\t")
		if !ok || target == "" || strings.ContainsAny(target, "\t\n\r\x00") ||
			!validPeerBinaryPath(dgxPath) || staged[target] != "" {
			return fmt.Errorf("invalid staged peer entry in %s", stagedPeersPath(tr))
		}
		staged[target] = dgxPath
	}
	peerStaged = staged
	return nil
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
	if err := saveStagedPeers(tr); err != nil {
		_, _ = fmt.Fprintf(stderr, "record staged peers: %v\n", err)
		return 1
	}
	pending, err := meshGuardPending(tr)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	run := peerRunBinary
	if pending {
		run = peerRunBinaryTTY
	}
	started := time.Now()
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	for _, target := range stagedPeerTargets() {
		code, err := run(target, tr.RunID, base, nil, io.Discard, stderr, peerStaged[target], "_prepare-commit")
		if err != nil || code != 0 {
			_, _ = fmt.Fprintf(stderr, "commands: commit vote %s failed (exit %d): %v\n", target, code, err)
			return 1
		}
	}
	if err := meshGuardPhase(realRunner{}, tr, "prepare"); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if pending && time.Since(started) >= 14*time.Minute {
		_, _ = fmt.Fprintln(stderr, "Mesh prepare exceeded its decision window.")
		return 1
	}
	return 0
}

// CommitRound commits the coordinator's mesh guard and every staged peer
// after the coordinator accepts. It attempts every peer even if the guard
// or another peer reports an error.
//
// Args: tr is the coordinator's held transaction; stderr receives
// diagnostics.
//
// Returns: 0 when the guard and every staged peer committed; 1 otherwise.
func CommitRound(tr *tx.Tx, stderr io.Writer) int {
	if err := loadStagedPeers(tr); err != nil {
		_, _ = fmt.Fprintf(stderr, "load staged peers: %v\n", err)
		return 1
	}
	return commitRound(realRunner{}, tr, stderr)
}

func commitRound(r runner, tr *tx.Tx, stderr io.Writer) int {
	pending, guardErr := meshGuardPending(tr)
	tty := pending || guardErr != nil
	if pending {
		guardErr = meshGuardCall(r, nil, "commit", tr.RunID)
	}
	if guardErr != nil {
		_, _ = fmt.Fprintln(stderr, guardErr)
	}
	run := peerRunBinary
	if tty {
		run = peerRunBinaryTTY
	}
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	failed := guardErr != nil
	for _, target := range stagedPeerTargets() {
		code, err := run(target, tr.RunID, base, nil, io.Discard, stderr, peerStaged[target], "_commit-local")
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
// after a coordinator crash. It commits the peers and cleans up serving
// and MTU state before retiring the peer executables.
// The caller records accepted done and drops snapshots only when this
// returns 0; a failure leaves the run accepted for retry.
func ResumeAcceptedCleanup(tr *tx.Tx, stderr io.Writer) int {
	return resumeAcceptedCleanup(realRunner{}, tr, stderr)
}

func resumeAcceptedCleanup(r runner, tr *tx.Tx, stderr io.Writer) int {
	if err := loadStagedPeers(tr); err != nil {
		_, _ = fmt.Fprintf(stderr, "load staged peers: %v\n", err)
		return 1
	}
	if tr.Finalized {
		return cleanupPeerStaged(tr.RunDir, stagedPeerTargets(), stderr)
	}
	marker := filepath.Join(tr.RunDir, "peer-retire-ready")
	ready, err := os.ReadFile(marker)
	switch {
	case os.IsNotExist(err):
		if commitRound(r, tr, stderr) != 0 {
			return 1
		}
		if ServingCommit(tr, stderr) != 0 || MtuSweepCommit(tr, stderr) != 0 {
			return 1
		}
		if len(peerStaged) == 0 {
			return 0
		}
		if err := atomic.Publish(marker, []byte(tr.RunID+"\n"), ""); err != nil {
			_, _ = fmt.Fprintf(stderr, "prepare peer retirement: %v\n", err)
			return 1
		}
	case err != nil || string(ready) != tr.RunID+"\n":
		_, _ = fmt.Fprintf(stderr, "invalid peer retirement record for run %s\n", tr.RunID)
		return 1
	}
	return cleanupPeerStaged(tr.RunDir, stagedPeerTargets(), stderr)
}

// CommitRun votes, accepts and completes cleanup for an armed coordinator
// run. The caller owns rollback on failure before the accepted decision.
func CommitRun(tr *tx.Tx, stderr io.Writer) int {
	if commandContext().Err() != nil || PrepareRound(tr, stderr) != 0 || commandContext().Err() != nil {
		return 1
	}
	if err := tr.Accept(); err != nil {
		_, _ = fmt.Fprintf(stderr, "dgx: accept: %v\n", err)
		return 1
	}
	if ResumeAcceptedCleanup(tr, stderr) != 0 || commandContext().Err() != nil {
		return 1
	}
	if err := tr.CleanupAccepted(); err != nil {
		_, _ = fmt.Fprintf(stderr, "dgx: cleanup: %v\n", err)
		return 1
	}
	return 0
}

// peerStageOnly stages the binary on a peer WITHOUT arming a peer run
// (X7/O5: purge copies the tool only, never peer_prepare).
func peerStageOnly(target string) (string, error) {
	dgxPath, err := stagePeerBinary(target)
	if err != nil {
		return "", err
	}
	peerStaged[target] = dgxPath
	return dgxPath, nil
}

func stageRunPeer(tr *tx.Tx, target string) (string, error) {
	if dgxPath := peerStaged[target]; dgxPath != "" {
		return dgxPath, nil
	}
	dgxPath, err := stagePeerBinaryWithRecovery(target, tr)
	if err != nil {
		return "", err
	}
	peerStaged[target] = dgxPath
	return dgxPath, nil
}

func stagedPeerTargets() []string {
	targets := make([]string, 0, len(peerStaged))
	for target := range peerStaged {
		targets = append(targets, target)
	}
	slices.Sort(targets)
	return targets
}

var removePeerStage = func(target, dgxPath string, _ io.Writer) error {
	if !validPeerBinaryPath(dgxPath) {
		return fmt.Errorf("invalid staged executable path")
	}
	remote := peerStageRemote{target: target, recovery: true}
	dir := filepath.Dir(dgxPath)
	logDir := filepath.Dir(dir)
	uid, err := remote.uid()
	if err != nil {
		return err
	}
	logInfo, err := remote.stat(logDir)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if !logInfo.ownedDir(uid, 0o022) {
		return fmt.Errorf("unsafe peer stage log directory %q", logDir)
	}
	sidecar := dir + ".retiring"
	sidecarInfo, err := remote.stat(sidecar)
	retiring := err == nil
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if retiring && !sidecarInfo.ownedDir(uid, 0o077) {
		return fmt.Errorf("unsafe peer retirement marker %q", sidecar)
	}
	stageInfo, err := remote.stat(dir)
	if errors.Is(err, os.ErrNotExist) {
		if retiring {
			return remote.rmdir(sidecar)
		}
		return nil
	}
	if err != nil {
		return err
	}
	if !stageInfo.ownedDir(uid, 0o077) {
		return fmt.Errorf("unsafe peer stage directory %q", dir)
	}
	marker := filepath.Join(dir, peerStageOwnership)
	owner, err := remote.stat(marker)
	if retiring {
		if !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("peer stage %q has an inconsistent retirement marker", dir)
		}
	} else {
		if errors.Is(err, os.ErrNotExist) {
			// A lost mkdir reply may leave only the empty directory.
			return remote.rmdir(dir)
		}
		if err != nil {
			return err
		}
		if !owner.ownedDir(uid, 0o077) {
			return fmt.Errorf("unsafe peer stage ownership marker %q", marker)
		}
		// Keep ownership recoverable until the stage itself is gone.
		// A disconnected upload can still finish renaming a file.
		if _, err := remote.run(nil, "mv", "-T", "--no-clobber", "--", marker, sidecar); err != nil {
			return err
		}
		if _, err := remote.stat(marker); !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("could not claim peer stage %q for retirement", dir)
		}
		claimed, err := remote.stat(sidecar)
		if err != nil {
			return err
		}
		if !claimed.ownedDir(uid, 0o077) {
			return fmt.Errorf("unsafe peer retirement marker %q", sidecar)
		}
	}
	if _, err := remote.run(nil, "rm", "-f", "--", dgxPath+".tmp", dgxPath); err != nil {
		return err
	}
	if err := remote.rmdir(dir); err != nil {
		return err
	}
	return remote.rmdir(sidecar)
}

// cleanupRecordedPeerStage records retirement so a retry can skip a peer
// whose staged executable has already been removed.
func cleanupRecordedPeerStage(runDir, target, dgxPath string, stderr io.Writer) error {
	if runDir == "" || target == "" || !validPeerBinaryPath(dgxPath) {
		return fmt.Errorf("invalid peer stage cleanup record")
	}
	marker := peerStageRetirementMarker(runDir, target, dgxPath)
	raw, err := os.ReadFile(marker)
	if err == nil {
		if string(raw) != peerStageRetired {
			return fmt.Errorf("invalid peer cleanup marker for %s", target)
		}
		return nil
	}
	if !os.IsNotExist(err) {
		return fmt.Errorf("read peer cleanup marker for %s: %w", target, err)
	}
	if err := removePeerStage(target, dgxPath, stderr); err != nil {
		return err
	}
	return atomic.Publish(marker, []byte(peerStageRetired), "")
}

const peerStageRetired = "removed\n"

func peerStageRetirementMarker(runDir, target, dgxPath string) string {
	return filepath.Join(runDir, "peer-retired-"+sha256Hex([]byte(target+"\x00"+dgxPath)))
}

func cleanupPeerStaged(runDir string, targets []string, stderr io.Writer) int {
	status := 0
	for _, target := range targets {
		dgxPath := peerStaged[target]
		if dgxPath == "" {
			continue
		}
		var err error
		if runDir == "" {
			err = removePeerStage(target, dgxPath, stderr)
		} else {
			err = cleanupRecordedPeerStage(runDir, target, dgxPath, stderr)
		}
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "peer cleanup on %s: %v\n", target, err)
			status = 1
			continue
		}
		delete(peerStaged, target)
		delete(peerPrepared, target)
	}
	return status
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

// RetainRollbackOwner keeps the active pointer of a peer run until the
// coordinator authorizes release. It reports false for a local run.
func RetainRollbackOwner(tr *tx.Tx, stderr io.Writer) (bool, error) {
	coordinator, _ := coordinatorRoute(tr.RunDir)
	if coordinator == "" {
		return false, nil
	}
	if err := atomic.Publish(filepath.Join(tr.LogDir, "active"), []byte(tr.RunID+"\n"), ""); err != nil {
		return false, fmt.Errorf("restore active pointer: %w", err)
	}
	_, _ = fmt.Fprintf(stderr, "Local restoration finished; run %s remains owned until %s completes recovery.\n", tr.RunID, coordinator)
	return true, nil
}

// coordinatorRoute reads the coordinator route recorded for a peer run.
func coordinatorRoute(runDir string) (coordinator, coordLogDir string) {
	raw, err := os.ReadFile(filepath.Join(runDir, "coordinator"))
	if err != nil {
		return "", ""
	}
	for _, line := range strings.Split(string(raw), "\n") {
		switch {
		case strings.HasPrefix(line, "RUN_COORDINATOR="):
			coordinator = strings.TrimPrefix(line, "RUN_COORDINATOR=")
		case strings.HasPrefix(line, "RUN_COORD_LOG_DIR="):
			coordLogDir = strings.TrimPrefix(line, "RUN_COORD_LOG_DIR=")
		}
	}
	return coordinator, coordLogDir
}

// peerPrepareReal mirrors peer_prepare: stage the binary, journal the peer
// rollback inverse, then run _prepare-peer on the peer with the
// coordinator/alias selection (existing fabric: control host; direct:
// host-mgmt). It returns the staged binary path. A staged-but-unprepared
// target (the _check-pair-network path) reuses its staged binary and only
// journals plus _prepare-peer; a prepared target is a no-op.
func peerPrepareReal(r runner, tr *tx.Tx, target, runID, base string) (string, error) {
	return peerPrepareForLayout(r, tr, target, runID, base, fabricLayout())
}

func peerPrepareForLayout(r runner, tr *tx.Tx, target, runID, base, layout string) (string, error) {
	home := os.Getenv("HOME")
	for _, path := range []string{filepath.Join(home, ".ssh"), filepath.Join(home, ".ssh", "known_hosts")} {
		if _, err := snapshotDirAware(r, tr, path, false); err != nil {
			return "", err
		}
	}
	dgxPath, err := stageRunPeer(tr, target)
	if err != nil {
		return "", err
	}
	if peerPrepared[target] {
		return dgxPath, nil
	}
	if err := tr.Journal("rollback_peer", target, dgxPath, runID); err != nil {
		return "", err
	}
	hostname, _ := os.Hostname()
	coordinator := hostname + ".local"
	alias := hostname + "-cx0"
	if fabric.ExistingFabric(layout) {
		coordinator = clusterControlName(hostname, true)
		alias = coordinator
	}
	if fabric.DirectFabric(layout) {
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
