package commands

import (
	"bytes"
	"fmt"
	"io"
	"os"
	osuser "os/user"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
	sshkit "github.com/beardedeagle/dgx/internal/ssh"
	"github.com/beardedeagle/dgx/internal/tx"
)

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
// $SHARED_KEY only when the file exists), plus the user@target destination.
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
	return append(base, peerUser()+"@"+target), nil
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

// peerRollbackInverse builds the coordinator-side rollback inverse for one
// staged peer (oracle rollback_peer): ssh to the peer and run its staged
// binary's _rollback-local as coordinator. The inverse runs through the
// local rollback's bash replay, so it is a plain shell word string.
func peerRollbackInverse(target, dgxPath, runID string) string {
	remote := shellJoinWords([]string{dgxPath, "_rollback-local", runID, "--coordinator"})
	return shellJoinWords([]string{"ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
		"-o", "ConnectTimeout=8", peerUser() + "@" + target, remote})
}

// peerPrepareReal mirrors peer_prepare: stage the binary, journal the peer
// rollback inverse, then run _prepare-peer on the peer with the
// coordinator/alias selection (existing fabric: control host; direct:
// host-mgmt). It returns the staged binary path.
func peerPrepareReal(r runner, tr *tx.Tx, target, runID, base string) (string, error) {
	home := os.Getenv("HOME")
	for _, path := range []string{filepath.Join(home, ".ssh"), filepath.Join(home, ".ssh", "known_hosts")} {
		if _, err := snapshotAndJournal(r, tr, path, false); err != nil {
			return "", err
		}
	}
	dgxPath, _, err := stagePeerBinary(target)
	if err != nil {
		return "", err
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
	return dgxPath, nil
}
