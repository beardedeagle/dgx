// Host hardening and grants record undo operations before publishing
// changes. Purge uses the mutation lock and restores first-tune baselines
// before removing access.
package commands

import (
	"bufio"
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/tx"
)

// purgePeerRun runs one _purge-local phase on a peer. Purge is manual with
// no coordinator run, so the staged binary is invoked directly without env
// placeholders. Tests substitute a fake.
var purgePeerRun = func(target, phase string) error {
	dgxPath := peerStaged[target]
	if dgxPath == "" {
		return fmt.Errorf("commands: peer %s %s: not prepared", target, phase)
	}
	remote := shellJoinWords([]string{dgxPath, "_purge-local", phase})
	code, err := sshPeerTTY(target, true, remote, nil, io.Discard, nil)
	if err != nil || code != 0 {
		return fmt.Errorf("commands: peer %s %s (exit %d): %w", target, phase, code, err)
	}
	return nil
}

// purgePeerPrepare stages the peer for purge (peer_stage only: copies the
// tool WITHOUT arming a peer run, X7/O5).
var purgePeerPrepare = func(target string) error {
	if _, err := peerStageOnly(target); err != nil {
		return err
	}
	return nil
}

// Purge implements purge: prompt unless --yes, purge peers' config first,
// then local config, then peers' access, then local access. Args: args
// are ["--yes"] or empty. It runs under the manual lock (no transaction),
// mirroring manual_mutation cmd_purge.
func Purge(args []string, stdout, stderr io.Writer) int {
	return purge(realRunner{}, args, stdout, stderr)
}

func purge(r runner, args []string, stdout, stderr io.Writer) int {
	yes := len(args) > 0 && args[0] == "--yes"
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	w := &printer{w: stdout}
	peers := grantPeerNames()
	hostname, _ := os.Hostname()
	if !yes {
		w.Printf("This removes managed dgx configuration on %s and %d peer(s): %s.\n",
			hostname, len(peers), strings.Join(peers, " "))
		if len(peers) == 0 {
			w.Printf("This removes managed dgx configuration on %s and 0 peer(s): none.\n", hostname)
		}
		w.Printf("Kept: models, ~/src builds, docker images. Inter-node SSH access is revoked.\n")
		w.Printf("Continue? [y/N] ")
		if !confirmPurge() {
			w.Printf("Aborted.\n")
			return 0
		}
	}
	held, ok := lockInstallDeps(stderr, tx.LogDirFor(os.Getenv("HOME")))
	if !ok {
		return 1
	}
	defer unlockInstallDeps(held)
	// sudo cache first (the oracle's `sudo -v` after the prompt).
	if serr, code, err := r.sudoValidate(); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	hosts := hostsFile()
	direct := fabricLayout() == "direct"
	var targets []string
	for _, p := range peers {
		target := stateGet("mtu_lan_" + p)
		if target == "" {
			target = clusterTransferHost(p, hosts, direct)
		}
		targets = append(targets, target)
		if err := purgePeerPrepare(target); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	for _, target := range targets {
		w.Printf("purging %s\n", target)
		if err := purgePeerRun(target, "config"); err != nil {
			_, _ = fmt.Fprintf(stderr, "Purge incomplete on %s; local management access retained.\n", target)
			return 1
		}
	}
	w.Printf("purging %s\n", hostname)
	// O10: the outer lock stays held; the inner purge runs unlocked.
	if code := purgeConfig(r, stdout, stderr); code != 0 {
		return code
	}
	defer cleanupPeerStaged("", targets, stderr)
	for _, target := range targets {
		if err := purgePeerRun(target, "access"); err != nil {
			_, _ = fmt.Fprintf(stderr, "Purge/revocation incomplete on %s; local management access retained.\n", target)
			return 1
		}
	}
	if code := purgeAccess(r, stdout, stderr); code != 0 {
		return code
	}
	w.Printf("\nPurge complete. Configuration cleanup and key revocation steps succeeded.\n")
	return 0
}

// confirmPurge reads one line from stdin (the oracle's `read -r -p
// "Continue? [y/N] "` prompt). It is a variable so tests substitute a
// canned answer without blocking on a terminal.
var confirmPurge = func() bool {
	line, err := readLineStdin()
	if err != nil {
		return false
	}
	line = strings.TrimSpace(line)
	return line == "y" || line == "Y"
}

func readLineStdin() (string, error) {
	return readLine(os.Stdin)
}

func readLine(f io.Reader) (string, error) {
	// O9: read one line (not all input) so typing "n" returns immediately.
	r := bufio.NewReader(f)
	line, err := r.ReadString('\n')
	if err != nil && line == "" {
		return "", err
	}
	return strings.TrimSuffix(line, "\n"), nil
}

// PurgeLocal implements _purge-local: purge one node's managed config.
// Args: args are [phase] ("config", "access" or "all"; empty means all).
// It runs under the manual lock (no transaction).
func PurgeLocal(args []string, stdout, stderr io.Writer) int {
	return purgeLocal(realRunner{}, args, stdout, stderr)
}

func purgeLocal(r runner, args []string, stdout, stderr io.Writer) int {
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	phase := "all"
	if len(args) > 0 && args[0] != "" {
		phase = args[0]
	}
	if phase != "config" && phase != "access" && phase != "all" {
		_, _ = fmt.Fprintln(stderr, "commands: _purge-local: unknown phase "+phase)
		return 1
	}
	// Manual lock (the oracle's manual_mutation wrapper); Purge already
	// holds it via the shared installHeld mutex (a second acquire is a
	// no-op success, like RUN_LOCK_FD).
	held, ok := lockInstallDeps(stderr, tx.LogDirFor(os.Getenv("HOME")))
	if !ok {
		return 1
	}
	defer unlockInstallDeps(held)
	if phase == "access" {
		return purgeAccess(r, stdout, stderr)
	}
	if code := purgeConfig(r, stdout, stderr); code != 0 {
		return code
	}
	if phase == "all" {
		return purgeAccess(r, stdout, stderr)
	}
	return 0
}

// purgeAccess revokes the passwordless DGX policy and the shared key.
// It runs after the config phase (management access is the last thing
// revoked).
func purgeAccess(r runner, stdout, stderr io.Writer) int {
	if _, _, code, err := r.localRun("sudo", []string{"rm", "-f", sparkSudoersPath}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: remove passwordless sudo policy")
		return 1
	}
	// Strip only the managed hosts block.
	if _, _, code, err := r.localRun("sudo", []string{"sed", "-i", "/^# spark-pair-begin$/,/^# spark-pair-end$/d", "/etc/hosts"}, nil, nil); err != nil || code != 0 {
		return 1
	}
	// Revoke the shared key from authorized_keys (the oracle's python
	// regex skips comments and removes the key's lines; a missing
	// authorized_keys skips, and comment lines are removed even when the
	// pub file is already gone).
	keys := authorizedKeysPath()
	if ksi, kerr := r.statPath(keys, false); kerr == nil && ksi.kind != "absent" {
		old, err := r.readPath(keys, false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		pubRaw := ""
		if si, err := r.statPath(sharedKeyPath()+".pub", false); err == nil && si.kind == "file" {
			raw, rerr := r.readPath(sharedKeyPath()+".pub", false)
			if rerr != nil {
				_, _ = fmt.Fprintln(stderr, rerr.Error())
				return 1
			}
			if err := validatePublicKey(r, strings.TrimRight(string(raw), "\n")); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
			pubRaw = string(raw)
		}
		kept := revokeSharedKey(old, pubRaw)
		if !bytes.Equal(kept, old) {
			if err := r.writeTarget(keys, kept, 0o600, false); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
		}
	}
	for _, p := range []string{sharedKeyPath(), sharedKeyPath() + ".pub"} {
		if _, _, code, err := r.localRun("rm", []string{"-f", p}, nil, nil); err != nil || code != 0 {
			_, _ = fmt.Fprintln(stderr, "commands: purge: remove shared key")
			return 1
		}
	}
	for _, p := range []string{
		filepath.Join(os.Getenv("HOME"), ".ssh", "config"),
		filepath.Join(os.Getenv("HOME"), ".ssh", "known_hosts"),
	} {
		if !r.fileExists(p) {
			continue
		}
		raw, err := r.readPath(p, false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		filtered := removeManagedBlock(string(raw))
		if !bytes.Equal([]byte(filtered), raw) {
			if err := r.writeTarget(p, []byte(filtered), 0o600, false); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
		}
	}
	if _, _, code, err := r.localRun("rm", []string{"-f", statePath()}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: remove state")
		return 1
	}
	hostname, _ := os.Hostname()
	w := &printer{w: stdout}
	w.Printf("  %s: netplan, hosts, sudo/sysctl/limits/sshd/ollama config, GPU unit, env file, ssh block, state, shared key; all removed.\n", hostname)
	return 0
}
