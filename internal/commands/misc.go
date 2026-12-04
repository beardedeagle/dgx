// Host hardening and grants record undo operations before publishing
// changes. Purge uses the mutation lock and restores first-tune baselines
// before removing access.
package commands

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/netip"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/nccl"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/sysctl"
	"github.com/beardedeagle/dgx/internal/tune"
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

// Scope passwordless access to the actual caller and the privileged argument
// forms. The subcommands also validate the values before changing any state.
func sparkPairSudoers(uid int) []byte {
	const mtuArgs = `^` + mtuCommand + ` (version( direct)?|(begin|restore|commit) [a-f0-9-]+|apply [a-f0-9-]+ [0-9]+( persist)?)$`
	return fmt.Appendf(nil, "#%d ALL=(root) NOPASSWD: %s %s, %s %s --ownership, %s %s\n",
		uid, installedDGXPath, netResetCommand, installedDGXPath, netResetCommand, installedDGXPath, mtuArgs)
}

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

// validateSudo mirrors validate_sudo: `sudo -n true` with a `sudo -v`
// fallback, for hosts whose mixed PASSWD/NOPASSWD rules need a password
// for the cache alone. It reports the stderr to forward and the exit
// code like runner.sudoValidate.
func validateSudo(r runner) (stderr string, exitCode int, err error) {
	_, _, code, err := r.localRun("sudo", []string{"-n", "true"}, nil, nil)
	if err == nil && code == 0 {
		return "", 0, nil
	}
	return r.sudoValidate()
}

var publicKeyShape = regexp.MustCompile(`^(ssh-|ecdsa-|sk-)`)

// validatePublicKey mirrors validate_public_key: single line, no CR/LF,
// ssh-/ecdsa-/sk- prefix, and `ssh-keygen -l -f` parses on a temp file.
// The key is treated as data; the temp file is removed.
func validatePublicKey(r runner, key string) error {
	if key == "" || strings.Contains(key, "\n") || strings.Contains(key, "\r") {
		return fmt.Errorf("commands: validate public key: invalid key line")
	}
	if !publicKeyShape.MatchString(key) {
		return fmt.Errorf("commands: validate public key: invalid key line")
	}
	tmp, err := os.CreateTemp("", "dgx-key-*")
	if err != nil {
		return fmt.Errorf("commands: validate public key: %w", err)
	}
	name := tmp.Name()
	defer func() { _ = os.Remove(name) }()
	if _, err := tmp.WriteString(key + "\n"); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("commands: validate public key: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("commands: validate public key: %w", err)
	}
	_, _, code, err := r.localRun("ssh-keygen", []string{"-l", "-f", name}, nil, nil)
	if err != nil {
		return fmt.Errorf("commands: validate public key: %w", err)
	}
	if code != 0 {
		return fmt.Errorf("commands: validate public key: rejected")
	}
	return nil
}

// authorizedKeyAppend returns the new authorized_keys bytes with key
// appended when absent, mirroring grant_local's python present check
// (exact line match) and newline handling.
func authorizedKeyAppend(old []byte, key string) []byte {
	keyLine := strings.TrimRight(key, "\n")
	for _, line := range strings.Split(string(old), "\n") {
		if line == keyLine {
			return old
		}
	}
	out := append([]byte(nil), old...)
	if len(out) > 0 && out[len(out)-1] != '\n' {
		out = append(out, '\n')
	}
	out = append(out, keyLine...)
	out = append(out, '\n')
	return out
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

// TuneDocker implements tune-docker: merge Docker logging, ulimit and
// runtime defaults into the daemon config and restart Docker.
func TuneDocker(stdout, stderr io.Writer) int {
	return tuneDocker(realRunner{}, stdout, stderr)
}

func tuneDocker(r runner, stdout, stderr io.Writer) int {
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
	w.Printf("Tuning docker daemon (/etc/docker/daemon.json; merged, existing keys kept)...\n")
	if !r.lookPath("docker") {
		return requireFail(stderr, "docker not found.")
	}
	// Journal service state and the daemon config BEFORE reading and
	// writing (snapshot_service + snapshot_file order).
	if _, _, err := captureService(tr, "docker"); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	snapMode, err := snapshotAndJournal(r, tr, sysctl.DockerDaemonPath, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// Read the existing config elevated (sudo cat); an absent file stands
	// in as {} exactly as the oracle seeds it.
	si, err := r.statPath(sysctl.DockerDaemonPath, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	var existing []byte
	switch si.kind {
	case "file":
		existing, err = r.readPath(sysctl.DockerDaemonPath, true)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	case "absent":
		existing = nil
	default:
		_, _ = fmt.Fprintln(stderr, "tune: tune-docker: cannot read daemon.json")
		return 1
	}
	plan, err := tune.DockerPlan(existing)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := plan.Validate(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if len(plan.Writes) != 1 || len(plan.Execs) != 1 || len(plan.Services) != 1 {
		_, _ = fmt.Fprintln(stderr, "tune-docker: unexpected plan shape")
		return 1
	}
	write := plan.Writes[0]
	// Staged dockerd --validate gate before publishing (validateStaged
	// probes dockerd --help for --validate and skips when absent, the
	// oracle's fallback allowance).
	if err := validateStaged(r, write.PublishCheck, write.Content); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	printDockerRotation(w, write.Content)
	if err := r.writeTarget(write.Path, write.Content, snapMode, true); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("  Nonlogging defaults merged; nofile=1048576 and memlock=unlimited.\n")
	w.Printf("  Restarting Docker to apply the merged configuration.\n")
	// Restart last, under sudo, as the plan's single Execs step.
	step := plan.Execs[0]
	if err := systemdChange(r, step.Args...); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return requireFail(stderr, "Docker restart failed after configuration installation; restoring this run's preimage.")
	}
	return 0
}

// printDockerRotation prints the merge's rotation line the oracle's
// python prints: the log driver plus its max-size/max-file when the
// driver is json-file or local, otherwise the preserved-driver line.
func printDockerRotation(w *printer, merged []byte) {
	var cur map[string]any
	if err := json.Unmarshal(merged, &cur); err != nil {
		return
	}
	driver, _ := cur["log-driver"].(string)
	if driver == "" {
		driver = "json-file"
	}
	if driver == "json-file" || driver == "local" {
		maxSize, maxFile := "50m", "3"
		if lo, ok := cur["log-opts"].(map[string]any); ok {
			if v, ok := lo["max-size"].(string); ok {
				maxSize = v
			}
			if v, ok := lo["max-file"].(string); ok {
				maxFile = v
			}
		}
		w.Printf("  %s: rotation max-size=%s, max-file=%s (new containers).\n", driver, maxSize, maxFile)
		return
	}
	w.Printf("  %s: rotation remains managed by this driver; logging options preserved.\n", driver)
}

// HardenSudo installs DGX at its canonical path and enables passwordless sudo
// for its network reset and MTU subcommands. It returns the CLI exit status.
func HardenSudo(stdout, stderr io.Writer) int {
	return hardenSudo(realRunner{}, stdout, stderr)
}

func hardenSudo(r runner, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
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
	w := &printer{w: stdout}
	w.Printf("Installing scoped NOPASSWD rules...\n")
	uid := os.Getuid()
	self, err := os.Executable()
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	present, err := installedDGX(r)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if !present {
		if err := checkDGXInstallDirectory(r); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	info, err := r.statPath(sparkSudoersPath, true)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if info.kind != "absent" && info.kind != "file" {
		return requireFail(stderr, "unsafe sudoers path "+sparkSudoersPath)
	}
	policy := sparkPairSudoers(uid)
	stagedPolicy := filepath.Join(tr.RunDir, "sudoers-dgx")
	if err := atomic.Publish(stagedPolicy, policy, ""); err != nil {
		return requireFail(stderr, err.Error())
	}
	// Verify the policy before publishing it, since invalid sudoers could
	// prevent the same process from invoking sudo to recover.
	if _, serr, code, err := r.localRun("sudo", []string{"visudo", "-cf", stagedPolicy}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return requireFail(stderr, "sudoers validation failed")
	}
	install := !present || self != installedDGXPath
	var binary []byte
	if install {
		binary, err = os.ReadFile(self)
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		if present {
			current, err := r.readPath(installedDGXPath, true)
			if err != nil {
				return requireFail(stderr, err.Error())
			}
			install = !bytes.Equal(current, binary)
		}
	}
	if install {
		if _, err := snapshotAndJournal(r, tr, installedDGXPath, true); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	if _, err := snapshotAndJournal(r, tr, sparkSudoersPath, true); err != nil {
		return requireFail(stderr, err.Error())
	}
	if install {
		if err := r.writeTarget(installedDGXPath, binary, 0o755, true); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	if err := r.writeTarget(sparkSudoersPath, policy, 0o440, true); err != nil {
		return requireFail(stderr, err.Error())
	}
	w.Printf("  sudoers drop-in validated (%s)\n", sparkSudoersPath)
	w.Printf("  Passwordless network reset and MTU commands for UID %d via %s.\n", uid, installedDGXPath)
	return 0
}

// sshdMarker is the managed Include block the oracle inserts ahead of every
// conflict (and at the head of the main config).
const sshdMarker = "# spark-pair-sshd-begin\n" +
	"Include \"/etc/ssh/sshd_config.d/60-spark-pair.conf\"\n" +
	"# spark-pair-sshd-end\n"

// sshdListChildren lists Include matches in lexical order. It is a variable
// so unit tests substitute canned listings without touching the filesystem.
var sshdListChildren = func(pattern string) []string {
	matches, _ := filepath.Glob(pattern)
	sort.Strings(matches)
	return matches
}

// sshdPlanResult is one sshd_config_edit plan: the rewritten file bytes per
// resolved path (including the drop-in and record) plus the snapshot set.
type sshdPlanResult struct {
	changes       map[string][]byte
	snapshotPaths []string
	insertions    []string
}

// sshdConfigEditPlan walks the sshd_config Include graph and plans the
// marker insertions, mirroring sshd_config_edit plan. It reads the existing
// record, follows includes in lexical order, and records a marker Include
// before each conditional PasswordAuthentication/KbdInteractiveAuthentication
// yes (including the ChallengeResponseAuthentication alias). The main config
// always gets a marker at line 0.
func sshdConfigEditPlan(r runner) (*sshdPlanResult, error) {
	old, err := readSSHDRecord(r)
	if err != nil {
		return nil, err
	}
	oldSet := make(map[string]bool, len(old))
	for _, p := range old {
		oldSet[p] = true
	}
	pl := &sshdPlanner{
		r:          r,
		oldSet:     oldSet,
		contents:   map[string]string{},
		originals:  map[string]string{},
		aliases:    map[string]bool{},
		insertions: map[string]map[int]bool{},
	}
	if err := pl.visit(sparkSSHDCfgPath, false, nil, nil); err != nil {
		return nil, err
	}
	mainResolved, err := pl.readConfig(sparkSSHDCfgPath)
	if err != nil {
		return nil, err
	}
	pl.mark(mainResolved, 0)
	pl.render()
	changes := map[string][]byte{}
	for target, text := range pl.contents {
		if text != pl.originals[target] {
			changes[target] = []byte(text)
		}
	}
	var insertionKeys []string
	for target := range pl.insertions {
		insertionKeys = append(insertionKeys, target)
	}
	sort.Strings(insertionKeys)
	changes[sparkSSHDDropinPath] = sshdDropinContent()
	changes[sparkSSHRecordPath] = sshdRecordContent(insertionKeys)
	snapSet := map[string]bool{}
	for a := range pl.aliases {
		snapSet[a] = true
	}
	for c := range changes {
		snapSet[c] = true
	}
	var snaps []string
	for s := range snapSet {
		snaps = append(snaps, s)
	}
	sort.Strings(snaps)
	return &sshdPlanResult{changes: changes, snapshotPaths: snaps, insertions: insertionKeys}, nil
}

// readSSHDRecord reads the managed-path record ([] records nothing yet).
func readSSHDRecord(r runner) ([]string, error) {
	raw, err := r.readPath(sparkSSHRecordPath, true)
	if err != nil {
		return nil, nil
	}
	var old []string
	if err := json.Unmarshal(raw, &old); err != nil {
		return nil, fmt.Errorf("commands: sshd: invalid managed sshd path record")
	}
	for _, p := range old {
		if p == "" || !filepath.IsAbs(p) {
			return nil, fmt.Errorf("commands: sshd: invalid managed sshd path record")
		}
	}
	if old == nil {
		return []string{}, nil
	}
	return old, nil
}

// sshdPlanner holds the planning walk state.
type sshdPlanner struct {
	r          runner
	oldSet     map[string]bool
	contents   map[string]string
	originals  map[string]string
	aliases    map[string]bool
	insertions map[string]map[int]bool
}

// readConfig reads one config once, retaining its link path for snapshots,
// and returns its resolved path. Previously managed paths have their marker
// stripped so re-planning is idempotent.
func (p *sshdPlanner) readConfig(path string) (string, error) {
	p.aliases[path] = true
	resolved, err := p.r.resolveLink(path, true)
	if err != nil {
		return "", fmt.Errorf("commands: sshd: resolve %s: %w", path, err)
	}
	if _, ok := p.contents[resolved]; ok {
		return resolved, nil
	}
	raw, err := p.r.readPath(path, true)
	if err != nil {
		return "", fmt.Errorf("commands: sshd: read %s: %w", path, err)
	}
	text := string(raw)
	p.originals[resolved] = text
	if p.oldSet[resolved] {
		text = strings.ReplaceAll(text, sshdMarker, "")
	}
	p.contents[resolved] = text
	return resolved, nil
}

// mark records one marker insertion.
func (p *sshdPlanner) mark(target string, index int) {
	if p.insertions[target] == nil {
		p.insertions[target] = map[int]bool{}
	}
	p.insertions[target][index] = true
}

// render materializes the marker insertions into contents.
func (p *sshdPlanner) render() {
	for target, indices := range p.insertions {
		lines := splitKeepEnds(p.contents[target])
		sortedIdx := make([]int, 0, len(indices))
		for i := range indices {
			sortedIdx = append(sortedIdx, i)
		}
		sort.Sort(sort.Reverse(sort.IntSlice(sortedIdx)))
		for _, i := range sortedIdx {
			lines = append(lines[:i], append([]string{sshdMarker}, lines[i:]...)...)
		}
		p.contents[target] = strings.Join(lines, "")
	}
}

// visit walks one config, following includes in lexical order and recording
// conditional password-auth conflicts.
func (p *sshdPlanner) visit(path string, conditional bool, seen map[string]bool, stack []string) error {
	// Skip the managed drop-in itself.
	if path == sparkSSHDDropinPath {
		return nil
	}
	// Resolve the drop-in alias too (a symlink spelling of it).
	if resolved, err := p.r.resolveLink(path, true); err == nil && resolved == sparkSSHDDropinPath {
		return nil
	}
	target, err := p.readConfig(path)
	if err != nil {
		return err
	}
	for _, s := range stack {
		if s == target {
			return fmt.Errorf("commands: sshd: cyclic or excessive sshd includes")
		}
	}
	if len(stack) > 16 {
		return fmt.Errorf("commands: sshd: cyclic or excessive sshd includes")
	}
	innerSeen := seen
	if innerSeen == nil {
		innerSeen = map[string]bool{}
	}
	innerConditional := conditional
	for index, line := range splitKeepEnds(p.contents[target]) {
		keyword, rest, ok := parseSSHDLine(line)
		if !ok {
			continue
		}
		switch keyword {
		case "match":
			innerConditional = true
			innerSeen = map[string]bool{}
		case "include":
			patterns, perr := sshdArguments(strings.TrimRight(rest, "\r\n"))
			if perr != nil {
				return fmt.Errorf("commands: sshd: %w", perr)
			}
			for _, pattern := range patterns {
				resolved := pattern
				if !strings.HasPrefix(resolved, "/") && !strings.HasPrefix(resolved, "~") {
					resolved = filepath.Join("/etc/ssh", resolved)
				}
				resolved = escapeIncludePattern(resolved)
				for _, child := range sshdListChildren(resolved) {
					if err := p.visit(child, innerConditional, innerSeen, append(append([]string(nil), stack...), target)); err != nil {
						return err
					}
				}
			}
		case "passwordauthentication", "kbdinteractiveauthentication", "challengeresponseauthentication":
			if !innerConditional {
				continue
			}
			values, perr := sshdArguments(strings.TrimRight(rest, "\r\n"))
			if perr != nil {
				return fmt.Errorf("commands: sshd: %w", perr)
			}
			canonical := keyword
			if canonical == "challengeresponseauthentication" {
				canonical = "kbdinteractiveauthentication"
			}
			if !innerSeen[canonical] && isYes(values) {
				p.mark(target, index)
				innerSeen["passwordauthentication"] = true
				innerSeen["kbdinteractiveauthentication"] = true
			}
			innerSeen[canonical] = true
		}
	}
	return nil
}

func parseSSHDLine(line string) (keyword, rest string, ok bool) {
	trimmed := strings.TrimLeft(line, " \t")
	if trimmed == "" || strings.HasPrefix(trimmed, "#") {
		return "", "", false
	}
	i := 0
	for i < len(trimmed) && ((trimmed[i] >= 'A' && trimmed[i] <= 'Z') || (trimmed[i] >= 'a' && trimmed[i] <= 'z')) {
		i++
	}
	if i == 0 {
		return "", "", false
	}
	keyword = strings.ToLower(trimmed[:i])
	rest = trimmed[i:]
	if rest == "" {
		return "", "", false
	}
	switch rest[0] {
	case '=':
		rest = strings.TrimLeft(rest[1:], " \t")
	case ' ', '\t', '\r', '\n':
		rest = strings.TrimLeft(rest, " \t")
		// sshd allows "Keyword = value" with spaces around "=".
		if strings.HasPrefix(rest, "=") {
			rest = strings.TrimLeft(rest[1:], " \t")
		}
	default:
		return "", "", false
	}
	return keyword, rest, true
}

func isYes(values []string) bool {
	if len(values) != 1 {
		return false
	}
	return strings.EqualFold(values[0], "yes")
}

// sshdArguments tokenizes OpenSSH quotes, comments and limited escapes.
func sshdArguments(line string) ([]string, error) {
	var tokens []string
	var token strings.Builder
	quote := byte(0)
	started := false
	for i := 0; i < len(line); i++ {
		c := line[i]
		switch {
		case quote == 0 && (c == ' ' || c == '\t' || c == '\r' || c == '\n'):
			if started {
				tokens = append(tokens, token.String())
				token.Reset()
				started = false
			}
		case quote == 0 && c == '#' && !started:
			return tokens, nil
		case c == '\\' && i+1 < len(line) && (line[i+1] == '\\' || line[i+1] == '"' || line[i+1] == '\'' || (quote == 0 && line[i+1] == ' ')):
			i++
			token.WriteByte(line[i])
			started = true
		case (c == '"' || c == '\'') && (quote == 0 || quote == c):
			if quote != 0 {
				quote = 0
			} else {
				quote = c
			}
			started = true
		default:
			token.WriteByte(c)
			started = true
		}
	}
	if quote != 0 {
		return nil, fmt.Errorf("unterminated sshd argument quote")
	}
	if started {
		tokens = append(tokens, token.String())
	}
	return tokens, nil
}

func escapeIncludePattern(pattern string) string {
	var b strings.Builder
	for i := 0; i < len(pattern); i++ {
		if pattern[i] == '\\' && i+1 < len(pattern) {
			b.WriteByte('\\')
			i++
			b.WriteByte(pattern[i])
			continue
		}
		b.WriteByte(pattern[i])
	}
	return b.String()
}

func splitKeepEnds(s string) []string {
	if s == "" {
		return nil
	}
	parts := strings.SplitAfter(s, "\n")
	// SplitAfter leaves a trailing "" when s ends with \n; drop it.
	if parts[len(parts)-1] == "" {
		parts = parts[:len(parts)-1]
	}
	return parts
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
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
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

// Shared paths, resolved per call (HOME is test-seamable).
func sharedKeyPath() string { return filepath.Join(os.Getenv("HOME"), ".ssh", "id_ed25519_shared") }
func authorizedKeysPath() string {
	return filepath.Join(os.Getenv("HOME"), ".ssh", "authorized_keys")
}
func sshDirPath() string { return filepath.Join(os.Getenv("HOME"), ".ssh") }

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
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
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

// GrantLocal implements _grant-local: add the stdin key line to this
// node's authorized_keys under the transaction.
func GrantLocal(stdin io.Reader, stdout, stderr io.Writer) int {
	return grantLocal(realRunner{}, stdin, stdout, stderr)
}

func grantLocal(r runner, stdin io.Reader, stdout, stderr io.Writer) int {
	raw, err := io.ReadAll(stdin)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// The oracle reads `key=$(cat)`: command substitution strips trailing
	// newlines; validate_public_key then rejects embedded newlines.
	key := strings.TrimRight(string(raw), "\n")
	if err := validatePublicKey(r, key); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := snapshotDirAware(r, tr, sshDirPath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := snapshotDirAware(r, tr, authorizedKeysPath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return grantLocalWrite(r, key, stderr)
}

// grantLocalWrite performs the directory and file mutations after the
// snapshots are journaled: mkdir 700, append the key when absent, mode
// 600. It is split out so tests can assert the journal-before-write order.
func grantLocalWrite(r runner, key string, stderr io.Writer) int {
	if _, _, code, err := r.localRun("mkdir", []string{"-p", sshDirPath()}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: grant: mkdir .ssh")
		return 1
	}
	if _, _, code, err := r.localRun("chmod", []string{"700", sshDirPath()}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: grant: chmod .ssh")
		return 1
	}
	var old []byte
	si, err := r.statPath(authorizedKeysPath(), false)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if si.kind == "file" {
		old, err = r.readPath(authorizedKeysPath(), false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	next := authorizedKeyAppend(old, key)
	if !bytes.Equal(next, old) {
		if err := r.writeTarget(authorizedKeysPath(), next, 0o600, false); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	} else {
		// Present already: the oracle still chmods to 600 (it's the
		// python's trailing p.chmod), so mirror that.
		if _, _, code, err := r.localRun("chmod", []string{"600", authorizedKeysPath()}, nil, nil); err != nil || code != 0 {
			_, _ = fmt.Fprintln(stderr, "commands: grant: chmod authorized_keys")
			return 1
		}
	}
	return 0
}

// grantPeerNames lists the grant/purge fleet peers from /etc/hosts.
var grantPeerNames = func() []string {
	hostname, _ := os.Hostname()
	direct := fabricLayout() == "direct"
	return peerNames(hostsFile(), hostname, direct)
}

// grantPeerPrepare stages the peer recovery entry point (peer_prepare).
// Tests substitute a fake; the default stages the running binary and runs
// _prepare-peer on it (see peertransport.go).
var grantPeerPrepare = func(target string) error {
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

// grantPeerRun runs one _grant-local on a peer with the key on stdin.
// Tests substitute a fake.
var grantPeerRun = func(target, key string) error {
	tr := tx.HeldTx()
	if tr == nil {
		return fmt.Errorf("commands: peer run %s: no transaction", target)
	}
	dgxPath := peerStaged[target]
	if dgxPath == "" {
		return fmt.Errorf("commands: peer run %s: not prepared", target)
	}
	code, err := peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")),
		strings.NewReader(key+"\n"), io.Discard, nil, dgxPath, "_grant-local")
	if err != nil || code != 0 {
		return fmt.Errorf("commands: peer run %s: _grant-local (exit %d): %w", target, code, err)
	}
	return nil
}

// Grant implements grant: validate the key, arm, add it locally, then on
// every peer. Args: args are [key] (exactly one).
func Grant(args []string, stdout, stderr io.Writer) int {
	return grant(realRunner{}, args, stdout, stderr)
}

func grant(r runner, args []string, stdout, stderr io.Writer) int {
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	key := ""
	if len(args) > 0 {
		key = args[0]
	}
	if err := validatePublicKey(r, key); err != nil {
		return requireFail(stderr, "grant requires one valid public key line.")
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	_ = tr
	if _, err := snapshotDirAware(r, tr, sshDirPath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := snapshotDirAware(r, tr, authorizedKeysPath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if code := grantLocalWrite(r, key, stderr); code != 0 {
		return code
	}
	w := &printer{w: stdout}
	hostname, _ := os.Hostname()
	w.Printf("  key added on %s\n", hostname)
	hosts := hostsFile()
	direct := fabricLayout() == "direct"
	for _, peer := range grantPeerNames() {
		if peer == "" {
			continue
		}
		target := clusterTransferHost(peer, hosts, direct)
		if err := grantPeerPrepare(target); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := grantPeerRun(target, key); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		w.Printf("  key added on %s\n", peer)
	}
	return 0
}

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

// purgeNetplanTargets selects the fabric netplan removals for one layout.
// An existing (externally owned) fabric keeps every file; a direct layout
// removes only the direct file, switched only the switched file. An empty
// layout (unpaired) removes both managed candidates.
func purgeNetplanTargets(layout string) []string {
	switch layout {
	case "existing":
		return nil
	case "direct":
		return []string{"/etc/netplan/40-spark-direct.yaml", sysctl.RoCEIPv4ConfPath}
	case "switched":
		return []string{"/etc/netplan/40-cx7.yaml", sysctl.RoCEIPv4ConfPath}
	default:
		return []string{"/etc/netplan/40-cx7.yaml", "/etc/netplan/40-spark-direct.yaml", sysctl.RoCEIPv4ConfPath}
	}
}

// purgeDockerContainer stops and removes one serving container. An absent
// container is tolerated (idempotent purge); a present container is removed
// only when dgx owns it, and a stop/removal failure is reported.
func purgeDockerContainer(r runner, name string, stderr io.Writer) bool {
	out, _, code, err := r.localRun("docker", []string{"ps", "-a", "--no-trunc", "--filter", "name=^/" + name + "$", "--format", "{{.ID}}"}, nil, nil)
	id := strings.TrimSpace(out)
	if err != nil || code != 0 {
		_, _ = fmt.Fprintf(stderr, "commands: purge: cannot identify container %s (exit %d): %v\n", name, code, err)
		return false
	}
	if id == "" {
		return true
	}
	service := strings.TrimPrefix(name, "spark-")
	env := resolveServeEnv()
	if err := servingOwned(r, env, "local", "", id, service, ""); err != nil {
		_, _ = fmt.Fprintf(stderr, "Preserving unmanaged container %s (%s)\n", id, name)
		return true
	}
	if _, serr, code, err := r.localRun("docker", []string{"stop", "-t", "5", id}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprintf(stderr, "%s", serr)
		}
		_, _ = fmt.Fprintf(stderr, "commands: purge: stop container %s\n", name)
		return false
	}
	if _, serr, code, err := r.localRun("docker", []string{"rm", "-f", id}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprintf(stderr, "%s", serr)
		}
		_, _ = fmt.Fprintf(stderr, "commands: purge: remove container %s\n", name)
		return false
	}
	return true
}

// purgeConfig removes the local managed system config (the oracle's
// purge_local config phase). Policy baselines, serving containers and the
// sshd drop-in removal are omitted here; see RunCommand's gap list and the
// file header for what purgeLocal skips and why.
func purgeConfig(r runner, stdout, stderr io.Writer) int {
	// O1: serving containers, fabric netplan/hosts, RoCE undo, sshd
	// hardening and first-tune baselines must all go before the
	// "all removed" line is printed.
	if err := roceRestoreDirect(r, stdout, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if r.lookPath("docker") {
		for _, name := range []string{"spark-ray-gateway", "spark-vllm", "spark-sglang"} {
			if !purgeDockerContainer(r, name, stderr) {
				return 1
			}
		}
	}
	// Fabric netplan removal honors the recorded layout: an existing
	// (externally owned) fabric keeps its files and addresses.
	layout := stateGet("fabric_layout")
	netplans := purgeNetplanTargets(layout)
	if layout == "direct" {
		if err := meshNetplanRemoveDirect(r); err != nil {
			return requireFail(stderr, err.Error())
		}
		netplans = nil
	}
	for _, p := range netplans {
		if _, _, code, err := r.localRun("sudo", []string{"rm", "-f", p}, nil, nil); err != nil || code != 0 {
			_, _ = fmt.Fprintln(stderr, "commands: purge: remove fabric netplan")
			return 1
		}
	}
	_ = stdout
	// Undo the sshd hardening: strip marker Includes, remove drop-in/record
	// (oracle sshd_config_edit remove), then validate below.
	if err := removeSSHDHardening(r); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, _, code, err := r.localRun("sudo", []string{"sshd", "-t"}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: sshd -t")
		return 1
	}
	// sysctl_roce undo: remove the RoCE IPv4 conf and reload.
	_, _, _, _ = r.localRun("sudo", []string{"rm", "-f", sysctl.RoCEIPv4ConfPath}, nil, nil)
	remove := []string{sysctl.SysctlConfPath, sysctl.LimitsConfPath}
	args := append([]string{"rm", "-f"}, remove...)
	if _, _, code, err := r.localRun("sudo", args, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: remove tune files")
		return 1
	}
	// The unit may already be absent during a purge retry.
	_ = systemdChange(r, "disable", "--now", "spark-gpu-persistence.service")
	if _, _, code, err := r.localRun("sudo", []string{"rm", "-f", sysctl.GPUPersistenceUnitPath}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: remove gpu unit")
		return 1
	}
	if _, _, code, err := r.localRun("sudo", []string{"rm", "-f", "/etc/systemd/system/ollama.service.d/20-spark-pair.conf"}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: remove ollama drop-in")
		return 1
	}
	if err := systemdChange(r, "daemon-reload"); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if err := reloadSSHD(r); err != nil {
		_, _ = fmt.Fprintln(stderr, "commands: purge: reload sshd")
		return 1
	}
	if serviceRunning(r, "ollama") {
		if err := systemdChange(r, "restart", "ollama"); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
	}
	// Restore swap/oom policy baselines when present.
	for _, policy := range []string{tune.PolicySwap, tune.PolicyOOM} {
		if err := restorePolicyBaseline(r, tx.LogDirFor(os.Getenv("HOME")), policy, stdout, stderr); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	// Restore the saved fstab baseline before remounting.
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	fstabBase := filepath.Join(logDir, "baseline-fstab")
	if _, err := os.Lstat(fstabBase); err == nil {
		if err := restoreFileBaseline(r, logDir, "baseline-fstab", "/etc/fstab"); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if _, serr, code, err := r.localRun("sudo", []string{"mount", "-o", "remount,relatime", "/"}, nil, nil); err != nil || code != 0 {
			if serr != "" {
				_, _ = fmt.Fprint(stderr, serr)
			}
			return 1
		}
		if err := os.RemoveAll(fstabBase); err != nil {
			return requireFail(stderr, err.Error())
		}
	} else if !os.IsNotExist(err) {
		return requireFail(stderr, err.Error())
	}
	// CPU performance unit (when installed); the missing-unit disable
	// is tolerated like the original's grep guard.
	_ = systemdChange(r, "disable", "--now", "spark-cpu-performance.service")
	if _, _, code, err := r.localRun("sudo", []string{"rm", "-f", sysctl.CPUPerformanceUnitPath}, nil, nil); err != nil || code != 0 {
		_, _ = fmt.Fprintln(stderr, "commands: purge: remove cpu unit")
		return 1
	}
	// Restore the saved Docker configuration before restarting the daemon.
	dockerBase := filepath.Join(logDir, "baseline-docker")
	if _, err := os.Lstat(dockerBase); err == nil {
		if err := restoreFileBaseline(r, logDir, "baseline-docker", sysctl.DockerDaemonPath); err != nil {
			return requireFail(stderr, err.Error())
		}
		// dockerd --validate gate (skipped when --validate is absent,
		// exactly as validateStaged does for tune-docker).
		if _, _, code, err := r.localRun("sudo", []string{"dockerd", "--help"}, nil, nil); err == nil && code == 0 {
			cfgStat, _ := r.statPath(sysctl.DockerDaemonPath, true)
			if cfgStat.kind == "file" {
				// Validated via validateStaged against the restored bytes.
				restored, err := r.readPath(sysctl.DockerDaemonPath, true)
				if err != nil {
					_, _ = fmt.Fprintln(stderr, err.Error())
					return 1
				}
				if err := validateStaged(r, tune.PublishCheckDockerdValidate, restored); err != nil {
					_, _ = fmt.Fprintln(stderr, err.Error())
					return 1
				}
			}
		}
		if err := systemdChange(r, "restart", "docker"); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
		if err := os.RemoveAll(dockerBase); err != nil {
			return requireFail(stderr, err.Error())
		}
	} else if !os.IsNotExist(err) {
		return requireFail(stderr, err.Error())
	}
	// Shell init block and fabric env.
	bashrc := filepath.Join(os.Getenv("HOME"), ".bashrc")
	if r.fileExists(bashrc) {
		raw, err := r.readPath(bashrc, false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		filtered := removeManagedBlock(string(raw))
		if !bytes.Equal([]byte(filtered), raw) {
			if err := r.writeTarget(bashrc, []byte(filtered), 0o644, false); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
		}
	}
	for _, p := range []string{
		filepath.Join(os.Getenv("HOME"), ".spark-fabric.env"),
		filepath.Join(os.Getenv("HOME"), ".spark-fabric.systemd.env"),
	} {
		if _, _, code, err := r.localRun("rm", []string{"-f", p}, nil, nil); err != nil || code != 0 {
			_, _ = fmt.Fprintln(stderr, "commands: purge: remove env")
			return 1
		}
	}
	_ = stdout
	return 0
}

// removeManagedBlock strips spark-pair managed blocks, mirroring the
// oracle's `sed -i '/^# spark-pair-begin$/, /^# spark-pair-end$/d'`.
func removeManagedBlock(text string) string {
	var out []string
	managed := false
	for _, line := range strings.SplitAfter(text, "\n") {
		trim := strings.TrimSuffix(line, "\n")
		switch trim {
		case "# spark-pair-begin":
			managed = true
			continue
		case "# spark-pair-end":
			managed = false
			continue
		}
		if managed {
			continue
		}
		out = append(out, line)
	}
	return strings.Join(out, "")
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

// revokeSharedKey removes the shared key's lines from authorized_keys,
// mirroring the oracle's SPARK_REVOKE regex exactly: one optional options
// field (quoted spaces belong to it), then (ssh-|ecdsa-|sk-)\S+ blob, and
// removal when the key pair matches OR the trailing comment is exactly
// shared-cluster-key.
func revokeSharedKey(auth []byte, pub string) []byte {
	keyType, keyBlob := revokeKeyParts(pub)
	var out []byte
	for _, line := range strings.SplitAfter(string(auth), "\n") {
		if isRevokeLine(line, keyType, keyBlob) {
			continue
		}
		out = append(out, line...)
	}
	return out
}

// revokeKeyParts extracts (type, blob) from the public key (first two
// whitespace-separated fields).
func revokeKeyParts(pub string) (string, string) {
	fields := strings.Fields(pub)
	if len(fields) >= 2 {
		return fields[0], fields[1]
	}
	return "", ""
}

// isRevokeLine reports whether one authorized_keys line must be removed.
func isRevokeLine(line, keyType, keyBlob string) bool {
	stripped := strings.TrimLeft(line, " \t")
	if stripped == "" || strings.HasPrefix(stripped, "#") {
		return false
	}
	mType, mBlob, rest, ok := matchAuthorizedKey(stripped)
	if !ok {
		return false
	}
	if mType == keyType && mBlob == keyBlob {
		return true
	}
	if strings.TrimSpace(rest) == "shared-cluster-key" {
		return true
	}
	return false
}

// matchAuthorizedKey parses one line like the oracle regex: optional
// options field, then type + blob. Quoted sections keep spaces inside the
// options field.
func matchAuthorizedKey(stripped string) (keyType, keyBlob, rest string, ok bool) {
	// Skip an optional options field: the oracle allows one field of
	// quoted/escaped words before the type.
	pos := 0
	// Try with options: parse one options field, then expect type/blob.
	if fields, end, err := parseOptionsField(stripped); err == nil && end > 0 {
		tail := strings.TrimLeft(stripped[end:], " \t")
		if kt, kb, r, ok2 := parseTypeBlob(tail); ok2 {
			return kt, kb, r, true
		}
		_ = fields
	}
	kt, kb, r, ok2 := parseTypeBlob(stripped)
	if ok2 {
		return kt, kb, r, true
	}
	_ = pos
	return "", "", "", false
}

// parseOptionsField returns the span of the leading options field.
func parseOptionsField(s string) (string, int, error) {
	// Optional single options field: sequence of quoted or non-space
	// words ending at the first unquoted space followed by a type.
	i := 0
	for i < len(s) {
		c := s[i]
		if c == '\\' {
			i += 2
			continue
		}
		if c == '"' {
			i++
			for i < len(s) && s[i] != '"' {
				if s[i] == '\\' {
					i++
				}
				i++
			}
			if i >= len(s) {
				return "", 0, fmt.Errorf("unterminated quote")
			}
			i++
			continue
		}
		if c == ' ' || c == '\t' {
			// End of the candidate options field.
			return s[:i], i, nil
		}
		i++
	}
	return "", 0, fmt.Errorf("no options field")
}

// parseTypeBlob parses "(ssh-|ecdsa-|sk-)\S+ blob" at the start of s.
func parseTypeBlob(s string) (string, string, string, bool) {
	// The type is the first whitespace-separated token.
	sp := strings.IndexAny(s, " \t")
	if sp < 0 {
		return "", "", "", false
	}
	typ := s[:sp]
	if !publicKeyShape.MatchString(typ) {
		return "", "", "", false
	}
	rest := strings.TrimLeft(s[sp:], " \t")
	sp2 := strings.IndexAny(rest, " \t")
	var blob, tail string
	if sp2 < 0 {
		blob, tail = rest, ""
	} else {
		blob, tail = rest[:sp2], rest[sp2:]
	}
	if blob == "" {
		return "", "", "", false
	}
	return typ, blob, tail, true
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
		runID := os.Getenv("SPARK_RUN_ID")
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
	runID := os.Getenv("SPARK_RUN_ID")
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
