package commands

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/beardedeagle/dgx/internal/tx"
)

// System paths managed by the hardening commands.
const (
	sparkSudoersPath    = "/etc/sudoers.d/spark-pair"
	sparkSSHDDropinPath = "/etc/ssh/sshd_config.d/60-spark-pair.conf"
	sparkSSHDCfgPath    = "/etc/ssh/sshd_config"
	sparkSSHRecordPath  = "/etc/ssh/.spark-pair-sshd.json"
	sparkSSHDDropinDir  = "/etc/ssh/sshd_config.d"
)

// sshdDropinContent returns the managed sshd drop-in bytes: key-only auth.
func sshdDropinContent() []byte {
	return []byte("PasswordAuthentication no\nKbdInteractiveAuthentication no\n")
}

// sshdRecordContent returns the managed-path record bytes (sorted paths,
// one JSON string list plus a trailing newline, as the oracle writes).
func sshdRecordContent(paths []string) []byte {
	sorted := append([]string(nil), paths...)
	for i := 0; i < len(sorted); i++ {
		for j := i + 1; j < len(sorted); j++ {
			if sorted[j] < sorted[i] {
				sorted[i], sorted[j] = sorted[j], sorted[i]
			}
		}
	}
	raw, _ := json.Marshal(sorted)
	return append(raw, '\n')
}

// parseSSHDListen parses `sshd -T` output for the first loopback listener,
// mirroring sshd_key_login's listenaddress scan: 0.0.0.0 maps to
// 127.0.0.1, 127.* keeps its address, [::]/[::1] map to ::1. It returns
// the dial host and port, or an error when no usable listener exists.
func parseSSHDListen(settings string) (host, port string, err error) {
	for _, line := range strings.Split(settings, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 || fields[0] != "listenaddress" {
			continue
		}
		value := fields[1]
		colon := strings.LastIndex(value, ":")
		if colon < 0 {
			continue
		}
		p := value[colon+1:]
		addrPart := value[:colon]
		var h string
		switch {
		case addrPart == "0.0.0.0":
			h = "127.0.0.1"
		case strings.HasPrefix(addrPart, "127."):
			h = addrPart
		case addrPart == "[::]" || addrPart == "[::1]":
			h = "::1"
		default:
			continue
		}
		return h, p, nil
	}
	return "", "", fmt.Errorf("commands: sshd: no loopback listener")
}

// parseSSHDHostKeys returns the hostkey paths from `sshd -T` output.
func parseSSHDHostKeys(settings string) []string {
	var out []string
	for _, line := range strings.Split(settings, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[0] == "hostkey" {
			out = append(out, fields[1])
		}
	}
	return out
}

// sshdKeyLogin verifies a fresh local key-only login, mirroring
// sshd_key_login: it stages known_hosts from the hostkey pubs (or derived
// pubs), validates them with `ssh-keygen -l -f`, then runs
// `timeout --kill-after=1 10 ssh ... localhost true` with the shared key
// when present. It returns the "host port" loopback for the policy check.
func sshdKeyLogin(r runner, settings, user, sharedKey string) (string, error) {
	host, port, err := parseSSHDListen(settings)
	if err != nil {
		return "", err
	}
	keys := parseSSHDHostKeys(settings)
	dir, err := os.MkdirTemp("", "spark-sshd-*")
	if err != nil {
		return "", fmt.Errorf("commands: sshd: %w", err)
	}
	defer func() { _ = os.RemoveAll(dir) }()
	knownHosts := filepath.Join(dir, "known_hosts")
	name := "[" + host + "]:" + port
	var lines []string
	for _, keyPath := range keys {
		pub, ok := readHostKeyPub(r, keyPath)
		if !ok {
			continue
		}
		lines = append(lines, name+" "+pub)
	}
	if len(lines) == 0 {
		return "", fmt.Errorf("commands: sshd: no readable host key")
	}
	if err := os.WriteFile(knownHosts, []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		return "", fmt.Errorf("commands: sshd: %w", err)
	}
	if _, _, code, err := r.localRun("ssh-keygen", []string{"-l", "-f", knownHosts}, nil, nil); err != nil || code != 0 {
		return "", fmt.Errorf("commands: sshd: host key verification failed")
	}
	sshArgs := []string{
		"-T", "-S", "none",
		"-o", "ControlMaster=no", "-o", "ControlPersist=no",
		"-o", "BatchMode=yes",
		"-o", "PreferredAuthentications=publickey",
		"-o", "PasswordAuthentication=no",
		"-o", "KbdInteractiveAuthentication=no",
		"-o", "StrictHostKeyChecking=yes",
		"-o", "UpdateHostKeys=no",
		"-o", "KnownHostsCommand=none",
		"-o", "VerifyHostKeyDNS=no",
		"-o", "ClearAllForwardings=yes",
		"-o", "RemoteCommand=none",
		"-o", "UserKnownHostsFile=" + knownHosts,
		"-o", "GlobalKnownHostsFile=/dev/null",
		"-o", "HostName=" + host,
		"-o", "HostKeyAlias=" + name,
		"-o", "ProxyCommand=none",
		"-o", "ProxyJump=none",
		"-o", "ConnectTimeout=5",
		"-p", port,
	}
	if sharedKey != "" {
		sshArgs = append(sshArgs, "-i", sharedKey, "-o", "IdentitiesOnly=yes")
	}
	sshArgs = append(sshArgs, user+"@localhost", "true")
	timeoutArgs := append([]string{"--kill-after=1", "10", "ssh"}, sshArgs...)
	if _, _, code, err := r.localRun("timeout", timeoutArgs, nil, nil); err != nil || code != 0 {
		return "", fmt.Errorf("commands: sshd: key login verification failed")
	}
	return host + " " + port, nil
}

// readHostKeyPub returns one hostkey's public line, mirroring
// sshd_key_login's probe: the readable .pub file when present, otherwise
// the pub derived from the private key. ok is false when neither reads.
func readHostKeyPub(r runner, keyPath string) (string, bool) {
	if _, _, code, err := r.localRun("sudo", []string{"test", "-r", keyPath + ".pub"}, nil, nil); err == nil && code == 0 {
		out, _, code, err := r.localRun("sudo", []string{"cat", "--", keyPath + ".pub"}, nil, nil)
		if err == nil && code == 0 {
			return strings.TrimSpace(out), true
		}
	}
	if _, _, code, err := r.localRun("sudo", []string{"test", "-r", keyPath}, nil, nil); err == nil && code == 0 {
		out, _, code, err := r.localRun("sudo", []string{"ssh-keygen", "-y", "-P", "", "-f", keyPath}, nil, nil)
		if err == nil && code == 0 {
			return strings.TrimSpace(out), true
		}
	}
	return "", false
}

// parseSSHDTEffective reads the four policy fields from one `sshd -T`
// output block (the oracle reads them via dict over `split(' ',1)`).
// Missing fields read as "".
func parseSSHDTEffective(text string) map[string]string {
	vals := map[string]string{}
	for _, line := range strings.Split(strings.TrimSuffix(text, "\n"), "\n") {
		if k, v, ok := strings.Cut(line, " "); ok {
			vals[k] = v
		}
	}
	return vals
}

// checkSSHDPolicy enforces the effective-policy gate of SPARK_SSHD_POLICY:
// password and keyboard-interactive auth must be off globally and per
// connection; per-connection pubkey auth must allow a key-only method set.
// global is `sshd -T -f /etc/ssh/sshd_config`; perConn holds one block per
// checked connection. It returns the oracle's verbatim incompatibility
// text on failure.
func checkSSHDPolicy(global string, perConn []string) error {
	blocks := append([]string{global}, perConn...)
	for idx, block := range blocks {
		vals := parseSSHDTEffective(block)
		if vals["passwordauthentication"] != "no" || vals["kbdinteractiveauthentication"] != "no" {
			return dieError("Effective sshd policy is incompatible with key-only hardening; existing authentication requirements were not changed.")
		}
		if idx == 0 {
			continue
		}
		if vals["pubkeyauthentication"] != "yes" {
			return dieError("Effective sshd policy is incompatible with key-only hardening; existing authentication requirements were not changed.")
		}
		methods := strings.Fields(vals["authenticationmethods"])
		ok := false
		for _, alt := range methods {
			keyOnly := true
			for _, m := range strings.Split(alt, ",") {
				first := strings.SplitN(m, ":", 2)[0]
				if first == "password" || first == "keyboard-interactive" {
					keyOnly = false
					break
				}
			}
			if keyOnly {
				ok = true
				break
			}
		}
		if !ok {
			return dieError("Effective sshd policy is incompatible with key-only hardening; existing authentication requirements were not changed.")
		}
	}
	return nil
}

// snapshotSSHDAndMode snapshots one sshd plan path and returns the mode the
// apply write should publish (the referent's mode for a symlink).
func snapshotSSHDAndMode(r runner, tr *tx.Tx, path string) (os.FileMode, error) {
	si, err := r.statPath(path, true)
	if err != nil {
		return 0, fmt.Errorf("commands: sshd: snapshot %s: %w", path, err)
	}
	if si.kind == "link" {
		if _, err := baselineSnapshot(r, tr, path); err != nil {
			return 0, err
		}
		resolved, err := r.resolveLink(path, true)
		if err != nil {
			return 0, fmt.Errorf("commands: sshd: resolve %s: %w", path, err)
		}
		rsi, err := r.statPath(resolved, true)
		if err != nil {
			return 0, fmt.Errorf("commands: sshd: snapshot %s: %w", resolved, err)
		}
		return os.FileMode(rsi.mode), nil
	}
	return snapshotAndJournal(r, tr, path, true)
}

// removeSSHDHardening undoes sshd_config_edit apply (the oracle's
// sshd_config_edit remove): strip the marker blocks from the recorded
// files, then remove the drop-in and record. Purge calls it before the
// sshd -t gate.
func removeSSHDHardening(r runner) error {
	old, err := readSSHDRecord(r)
	if err != nil {
		return err
	}
	for _, path := range old {
		raw, rerr := r.readPath(path, true)
		if rerr != nil {
			// The recorded file is gone; there is nothing to strip.
			continue
		}
		if !strings.Contains(string(raw), sshdMarker) {
			continue
		}
		stripped := strings.ReplaceAll(string(raw), sshdMarker, "")
		mode := os.FileMode(0o644)
		if si, serr := r.statPath(path, true); serr == nil && si.kind == "file" {
			mode = os.FileMode(si.mode)
		}
		if err := r.writeTarget(path, []byte(stripped), mode, true); err != nil {
			return err
		}
	}
	for _, p := range []string{sparkSSHDDropinPath, sparkSSHRecordPath} {
		if _, _, code, err := r.localRun("sudo", []string{"rm", "-f", p}, nil, nil); err != nil || code != 0 {
			return fmt.Errorf("commands: sshd: remove %s", p)
		}
	}
	return nil
}

// HardenSSHD implements harden-sshd: require SSH keys and install the
// managed drop-in. The sshd_config_edit Include/Match rewriting (marker
// Includes before conditional password conflicts, record file) is ported
// by sshdConfigEditPlan; the key-login verification and the
// effective-policy gate are ported.
func HardenSSHD(stdout, stderr io.Writer) int {
	return hardenSSHD(realRunner{}, stdout, stderr)
}

func hardenSSHD(r runner, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if serr, code, err := validateSudo(r); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	home := os.Getenv("HOME")
	authKeys := filepath.Join(home, ".ssh", "authorized_keys")
	if _, _, code, err := r.localRun("ssh-keygen", []string{"-l", "-f", authKeys}, nil, nil); err != nil || code != 0 {
		return requireFail(stderr, "no valid authorized public keys; install client keys with 'grant' before hardening sshd.")
	}
	if _, serr, code, err := r.localRun("sudo", []string{"sshd", "-t"}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	settings, serr, code, err := r.localRun("sudo", []string{"sshd", "-T"}, nil, nil)
	if err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	user := os.Getenv("USER")
	sharedKey := filepath.Join(home, ".ssh", "id_ed25519_shared")
	if _, err := os.Stat(sharedKey); err != nil {
		sharedKey = ""
	}
	loopback, err := sshdKeyLogin(r, settings, user, sharedKey)
	if err != nil {
		return requireFail(stderr, "fresh local key-only login failed; SSH configuration was not changed.")
	}
	w := &printer{w: stdout}
	w.Printf("Hardening sshd (key-only login)...\n")
	// Journal the reload inverse before any write, plan the sshd_config
	// edit, then snapshot every affected path before rewriting them.
	if err := tr.Journal("reload_ssh"); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	plan, err := sshdConfigEditPlan(r)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	modes := map[string]os.FileMode{}
	for _, p := range plan.snapshotPaths {
		mode, err := snapshotSSHDAndMode(r, tr, p)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		modes[p] = mode
	}
	// Apply through each file's referent, preserving its mode.
	applyPaths := make([]string, 0, len(plan.changes))
	for p := range plan.changes {
		applyPaths = append(applyPaths, p)
	}
	sort.Strings(applyPaths)
	for _, p := range applyPaths {
		mode, ok := modes[p]
		if !ok {
			mode = 0o644
		}
		if err := r.writeTarget(p, plan.changes[p], mode, true); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	if _, serr, code, err := r.localRun("sudo", []string{"sshd", "-t"}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	if err := verifySSHDPolicy(r, loopback, user); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := reloadSSHD(r); err != nil {
		return requireFail(stderr, err.Error())
	}
	settings, serr, code, err = r.localRun("sudo", []string{"sshd", "-T"}, nil, nil)
	if err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	if _, err := sshdKeyLogin(r, settings, user, sharedKey); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("  password auth disabled (%s); fresh local key login verified; existing sessions unaffected.\n", sparkSSHDDropinPath)
	return 0
}

func reloadSSHD(r runner) error {
	if err := systemdChange(r, "reload", "ssh"); err == nil {
		return nil
	}
	if err := systemdChange(r, "reload", "sshd"); err == nil {
		return nil
	}
	return fmt.Errorf("commands: harden-sshd: reload sshd")
}

// verifySSHDPolicy runs the effective-config gate: the global `sshd -T`
// block plus one `sshd -T -C connection` block per checked connection
// (loopback, plus the management connection when SSH_CONNECTION names
// one), mirroring SPARK_SSHD_POLICY's connections list.
func verifySSHDPolicy(r runner, loopback, user string) error {
	global, _, code, err := r.localRun("sudo", []string{"sshd", "-T", "-f", sparkSSHDCfgPath}, nil, nil)
	if err != nil || code != 0 {
		return fmt.Errorf("commands: sshd: policy check failed")
	}
	type conn struct{ source, dest, port string }
	var conns []conn
	if fields := strings.Fields(loopback); len(fields) == 2 {
		conns = append(conns, conn{fields[0], fields[0], fields[1]})
	}
	if mgmt := os.Getenv("SSH_CONNECTION"); mgmt != "" {
		if f := strings.Fields(mgmt); len(f) == 4 {
			conns = append(conns, conn{f[0], f[2], f[3]})
		}
	}
	var perConn []string
	for _, c := range conns {
		connStr := fmt.Sprintf("user=%s,host=%s,addr=%s,laddr=%s,lport=%s", user, c.source, c.source, c.dest, c.port)
		out, _, code, err := r.localRun("sudo", []string{"sshd", "-T", "-f", sparkSSHDCfgPath, "-C", connStr}, nil, nil)
		if err != nil || code != 0 {
			return fmt.Errorf("commands: sshd: policy check failed")
		}
		perConn = append(perConn, out)
	}
	return checkSSHDPolicy(global, perConn)
}
