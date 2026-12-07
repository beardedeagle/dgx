// _prepare-peer, _prepare-commit, _commit-local, _trust-local,
// _check-pair-network, _register-existing, _verify-existing, _docker-group
// and _refresh-env: the transaction-context internal commands.
//
// Each function mirrors the oracle dispatch arm for the same command
// (spark-pair-setup.sh:8705-8840) and the callee it names: cmd_prepare_peer
// (1902), cmd_prepare_commit (1988), cmd_commit_local (1996),
// install_fabric_trust (4218), reject_managed_network (2185),
// register_existing_local (8213), verify_existing_fabric (8248),
// ensure_docker_group (6109) and cmd_refresh_env (6041) plus write_fabric_env
// (4277). Armed commands (prepare-peer, trust-local, register-existing,
// docker-group, refresh-env) leave the transaction held for the CLI tail to
// accept on 0 or roll back on 1, like pair/self; the tail opt-outs
// (prepare-commit, commit-local) release their own load lock before
// returning.
//
// Divergences, deliberate and documented:
//   - cmd_prepare_peer's save_run_context is only partly ported: the Go tx
//     context records RUN_ID/RUN_DIR/LOG_DIR (tx contextLines) and Round-trip
//     recovery reads it back via Load. Coordinator/log-dir/alias live in
//     <RunDir>/coordinator; recovery also reads the oracle's context file as
//     a fallback (coordinatorRoute).
//   - mesh_guard_prepare/commit have no Go equivalent (embedded Python
//     guard). PrepareCommit fails when mesh-netplan is present, and
//     CommitLocal skips the mesh commit after Accept.
//   - Registry detection uses netlink.ScanSys (sysfs) instead of the
//     ibdev2netdev binary, so the missing-tool and no-interfaces oracle dies
//     both read as the missing-tool die here.
//   - VerifyExisting dials through the ssh SDK (sshkit.Run) behind the
//     sshRun seam; ping goes through runner.localRun because netlink has no
//     ping API.
//   - writeFabricEnv's nccl_select_active has no env side effect beyond the
//     NCCL source dir for the LD_LIBRARY_PATH gate, which is resolved
//     directly from the recorded build id.
//   - ensure-shared-key in register-existing is minimal (generate, validate);
//     the oracle's authorized_keys grant and ~/.ssh/config Host scoping are
//     not replicated here.
package commands

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
	sshkit "github.com/beardedeagle/dgx/internal/ssh"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

// ifaceScan is the netlink scan seam; tests replace it with canned crops.
var ifaceScan = netlink.ScanSys

// sshRun executes one ssh invocation with args (and BaseArgs head) through
// the SDK. Tests replace it with a canned hostname answer.
var sshRun = func(args []string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	finish := traceExternal("ssh")
	code, err := sshkit.Run(args, stdin, stdout, stderr)
	if finish != nil {
		finish(code)
	}
	return code, err
}

// coordinatorInHosts mirrors cmd_prepare_peer's awk existence test: some
// line whose first field is address carries name in fields 2..NF.
func coordinatorInHosts(hosts, address, name string) bool {
	for _, line := range strings.Split(hosts, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 1 || fields[0] != address {
			continue
		}
		for _, f := range fields[1:] {
			if f == name {
				return true
			}
		}
	}
	return false
}

// resolvePeerCoordinator selects RUN_COORDINATOR for prepare-peer: the
// first SSH_CONNECTION field wins unless it is empty, the alias is a -mgmt
// name equal to the coordinator argument, or the address is already
// recorded as the fabric alias in hosts.
func resolvePeerCoordinator(coordinatorArg, alias, sshConnection, hosts string) string {
	cp := ""
	if f := strings.Fields(sshConnection); len(f) > 0 {
		cp = f[0]
	}
	if cp == "" {
		return coordinatorArg
	}
	if strings.HasSuffix(alias, "-mgmt") && alias == coordinatorArg {
		return coordinatorArg
	}
	if coordinatorInHosts(hosts, cp, alias) {
		return coordinatorArg
	}
	return cp
}

// PreparePeer implements _prepare-peer <coordinator> <coordLogDir> <alias>.
// It arms the peer transaction, records the coordinator route in the run
// directory, and snapshots the ssh trust paths for rollback.
//
// Args: args are the arguments after "_prepare-peer" (coordinator, log
// directory, alias, each defaulting to ""). stdout is unused; stderr
// receives dispatch errors.
//
// Returns: 0 on success (transaction held for the CLI tail); 1 after a
// die-style or plain error.
func PreparePeer(args []string, stdout, stderr io.Writer) int {
	return preparePeer(realRunner{}, args, hostsFile, stdout, stderr)
}

func preparePeer(r runner, args []string, hostsFn func() string, stdout, stderr io.Writer) int {
	if !requireNotRoot() || r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	coordinatorArg, coordLogDir, alias := "", "", ""
	if len(args) > 0 {
		coordinatorArg = args[0]
	}
	if len(args) > 1 {
		coordLogDir = args[1]
	}
	if len(args) > 2 {
		alias = args[2]
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	coordinator := resolvePeerCoordinator(coordinatorArg, alias, os.Getenv("SSH_CONNECTION"), hostsFn())
	payload := "RUN_COORDINATOR=" + coordinator + "\n" +
		"RUN_COORD_LOG_DIR=" + coordLogDir + "\n" +
		"RUN_COORD_ALIAS=" + alias + "\n"
	if err := atomic.Publish(filepath.Join(tr.RunDir, "coordinator"), []byte(payload), ""); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	home := os.Getenv("HOME")
	priv, pub := SharedKeyPaths(home)
	paths := []string{
		filepath.Join(home, ".ssh"),
		priv,
		pub,
		filepath.Join(home, ".ssh", "authorized_keys"),
		filepath.Join(home, ".ssh", "config"),
		filepath.Join(home, ".ssh", "known_hosts"),
	}
	for _, p := range paths {
		if _, err := snapshotAndJournal(r, tr, p, false); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	return 0
}

// PrepareCommit implements _prepare-commit. It loads the peer run, checks
// that it is pending, and writes the prepared marker. Direct-mesh runs
// verify the staged netplan is owned before voting.
//
// Args: stdout is unused; stderr receives load and guard errors.
//
// Returns: 0 once the prepared marker is written; 1 when the run is absent,
// not pending, or the mesh netplan is not owned.
func PrepareCommit(stdout, stderr io.Writer) int {
	return prepareCommit(stdout, stderr)
}

func prepareCommit(stdout, stderr io.Writer) int {
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	tr, err := tx.Load(logDir, os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	defer tr.Release()
	if _, err := os.Stat(tr.RunDir); err != nil {
		return 1
	}
	if tr.Decision != tx.DecisionPending {
		return 1
	}
	if err := meshGuardPhase(realRunner{}, tr, "prepare"); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if err := atomic.Publish(filepath.Join(tr.RunDir, "prepared"), []byte(tr.RunID+"\n"), ""); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return 0
}

// CommitLocal implements _commit-local. It loads the peer run and accepts
// it, then finishes cleanup (transaction_cleanup): accepted done with the
// artifacts dropped, like the coordinator. The direct-mesh commit has no
// Go guard and is skipped after Accept.
//
// Args: stdout is unused; stderr receives load and accept errors.
//
// Returns: 0 after Accept and cleanup; 1 when the run is missing or the
// accept or cleanup fails.
func CommitLocal(stdout, stderr io.Writer) int {
	return commitLocal(stdout, stderr)
}

func commitLocal(stdout, stderr io.Writer) int {
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	tr, err := tx.Load(logDir, os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	defer tr.Release()
	if !tr.Finalized {
		if err := tr.Accept(); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := meshGuardPhase(realRunner{}, tr, "commit"); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
		if MtuSweepCommit(tr, stderr) != 0 {
			return 1
		}
	}
	if err := tr.CleanupAccepted(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return 0
}

// stripManagedBlock drops the spark-pair-begin/end region the way
// install_fabric_trust's sed does: lines from a begin marker through an
// end marker (inclusive) are removed, outside content is preserved.
func stripManagedBlock(data []byte) []byte {
	var kept []string
	inBlock := false
	for _, line := range strings.Split(string(data), "\n") {
		switch line {
		case "# spark-pair-begin":
			inBlock = true
		case "# spark-pair-end":
			if inBlock {
				inBlock = false
			} else {
				kept = append(kept, line)
			}
		default:
			if !inBlock {
				kept = append(kept, line)
			}
		}
	}
	for len(kept) > 0 && kept[len(kept)-1] == "" {
		kept = kept[:len(kept)-1]
	}
	if len(kept) == 0 {
		return []byte{}
	}
	var b strings.Builder
	for _, line := range kept {
		b.WriteString(line)
		b.WriteByte('\n')
	}
	return []byte(b.String())
}

// TrustLocal implements _trust-local. It snapshots the ssh trust paths,
// then appends the stdin trust block to known_hosts under the managed
// markers.
//
// Args: stdin carries the trust lines; stdout is unused; stderr receives
// snapshot and write errors.
//
// Returns: 0 after the known_hosts publish; 1 after an error.
func TrustLocal(stdin io.Reader, stdout, stderr io.Writer) int {
	return trustLocal(realRunner{}, stdin, stdout, stderr)
}

func trustLocal(r runner, stdin io.Reader, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	home := os.Getenv("HOME")
	sshDir := filepath.Join(home, ".ssh")
	knownHosts := filepath.Join(sshDir, "known_hosts")
	if _, err := snapshotAndJournal(r, tr, sshDir, false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, err := snapshotAndJournal(r, tr, knownHosts, false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := os.MkdirAll(sshDir, 0o700); err != nil {
		_, _ = fmt.Fprintf(stderr, "commands: mkdir %s: %v\n", sshDir, err)
		return 1
	}
	if err := os.Chmod(sshDir, 0o700); err != nil {
		_, _ = fmt.Fprintf(stderr, "commands: chmod %s: %v\n", sshDir, err)
		return 1
	}
	f, err := os.OpenFile(knownHosts, os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		_, _ = fmt.Fprintf(stderr, "commands: touch %s: %v\n", knownHosts, err)
		return 1
	}
	_ = f.Close()
	trust, err := io.ReadAll(stdin)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	si, err := r.statPath(knownHosts, false)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	var existing []byte
	if si.kind == "file" {
		existing, err = r.readPath(knownHosts, false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	content := append([]byte{}, stripManagedBlock(existing)...)
	content = append(content, []byte("\n# spark-pair-begin\n")...)
	content = append(content, trust...)
	content = append(content, []byte("# spark-pair-end\n")...)
	if err := r.writeTarget(knownHosts, content, 0o644, false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return 0
}

// CheckPairNetwork implements _check-pair-network <layout>. It rejects a
// provisioned managed fabric before a new pair/self run.
//
// Args: args are the arguments after "_check-pair-network" (the layout,
// defaulting to "switched" like the oracle dispatch). stdout is unused;
// stderr receives die-style diagnostics.
//
// Returns: 0 when no provisioned fabric blocks the run; 1 after a die.
func CheckPairNetwork(args []string, stdout, stderr io.Writer) int {
	return checkPairNetwork(realRunner{}, args, stdout, stderr)
}

func checkPairNetwork(r runner, args []string, stdout, stderr io.Writer) int {
	layoutArg := "switched"
	if len(args) > 0 {
		layoutArg = args[0]
	}
	hostname, _ := os.Hostname()
	token, err := probeMeshOwnership(r, meshStoreDir, directNetplan)
	if err != nil {
		return requireFail(stderr, "unable to verify direct fabric ownership on "+hostname)
	}
	return rejectCheck(r, layoutArg, token, fabricLayout(), stderr)
}

// rejectCheck applies reject_managed_network with explicit ownership and
// layout probes, so tests do not need a real /var/lib/spark-pair-mesh
// store or state ledger.
func rejectCheck(r runner, layoutArg, token, layout string, stderr io.Writer) int {
	hostname, _ := os.Hostname()
	netplanExists := pathExists(r, netplanFile)
	syncExists := pathExists(r, syncNetplanFile)
	if err := RejectManagedVerdict(hostname, token, layout, netplanExists, syncExists, layoutArg == "existing"); err != nil {
		return requireFail(stderr, err.Error())
	}
	return 0
}

// pathExists reports whether path is present (file or symlink) through the
// runner seam, mirroring [[ -e path || -L path ]].
func pathExists(r runner, path string) bool {
	si, err := r.statPath(path, false)
	if err != nil {
		return false
	}
	return si.kind != "absent"
}

// probeMeshOwnership reads the root-owned 0700 mesh store via sudo (the
// runner's elevated stat) and mirrors mesh_read_ownership plus the sudo
// fallback in mesh_netplan_ownership. The store is never read as the
// unprivileged user; an unverifiable state fails closed and the caller
// dies. Errors are never discarded by the caller.
func probeMeshOwnership(r runner, store, config string) (string, error) {
	si, err := r.statPath(store, true)
	if err != nil {
		return "", fmt.Errorf("probe mesh store: %w", err)
	}
	if si.kind != "absent" {
		if si.kind == "link" {
			return "", fmt.Errorf("probe mesh store: symlink")
		}
		if si.kind != "directory" {
			return "", fmt.Errorf("probe mesh store: not a directory")
		}
		if si.mode&0o111 == 0 {
			return "", fmt.Errorf("probe mesh store: not executable")
		}
		if asi, err := r.statPath(filepath.Join(store, "active"), true); err != nil {
			return "", fmt.Errorf("probe mesh store: %w", err)
		} else if asi.kind != "absent" {
			return "", fmt.Errorf("probe mesh store: active transaction")
		}
		if osi, err := r.statPath(filepath.Join(store, "owner.json"), true); err != nil {
			return "", fmt.Errorf("probe mesh store: %w", err)
		} else if osi.kind != "absent" {
			return "direct", nil
		}
	}
	ci, err := r.statPath(config, true)
	if err != nil {
		return "", fmt.Errorf("probe mesh store: %w", err)
	}
	if ci.kind != "absent" {
		return "", fmt.Errorf("probe mesh store: unrecorded direct netplan")
	}
	return "", nil
}

var (
	reExistingNode  = regexp.MustCompile(`^[1-9][0-9]*$`)
	reExistingIface = regexp.MustCompile(`^[a-zA-Z0-9_.-]+$`)
	reExistingAlias = regexp.MustCompile(`^([a-zA-Z0-9][a-zA-Z0-9.-]*-mgmt)(\ [a-zA-Z0-9][a-zA-Z0-9.-]*-mgmt)*$`)
	reHostsIPv4     = regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$`)
	reHostsName     = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9.-]*-(mgmt|cx[0-9]+)$`)
)

// existingHostsConflict mirrors register_existing_local's awk: planned
// names (case-insensitive) from hostsArg must be well-formed lines and
// must not collide with non-managed /etc/hosts entries.
//
// Args: hostsArg is the proposed block content; hostsContent is the
// current /etc/hosts content.
//
// Returns: true when the awk pipeline would exit 1.
func existingHostsConflict(hostsArg, hostsContent string) bool {
	planned := map[string]bool{}
	for _, line := range strings.Split(hostsArg, "\n") {
		if line == "# spark-pair-begin" || line == "# spark-pair-end" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) != 2 || !reHostsIPv4.MatchString(fields[0]) || !reHostsName.MatchString(fields[1]) {
			return true
		}
		key := strings.ToLower(fields[1])
		if planned[key] {
			return true
		}
		planned[key] = true
	}
	managed := false
	for _, line := range strings.Split(hostsContent, "\n") {
		switch line {
		case "# spark-pair-begin":
			managed = true
		case "# spark-pair-end":
			managed = false
		default:
			if managed {
				continue
			}
			fields := strings.Fields(line)
			if len(fields) < 2 {
				continue
			}
			for _, f := range fields[1:] {
				if strings.HasPrefix(f, "#") {
					break
				}
				if planned[strings.ToLower(f)] {
					return true
				}
			}
		}
	}
	return false
}

// RegisterExisting implements _register-existing <node> <iface> <aliases>
// <hosts> [layout]. It validates the registration, checks the hosts
// block against /etc/hosts, installs the block, records the fabric
// layout, and refreshes the fabric environment.
//
// Args: args are the arguments after "_register-existing"; stdout/stderr
// receive output and die-style diagnostics.
//
// Returns: 0 on success (transaction held for the CLI tail); 1 after a
// die or an error.
func RegisterExisting(args []string, stdout, stderr io.Writer) int {
	return registerExisting(realRunner{}, args, hostsFile, stdout, stderr)
}

func registerExisting(r runner, args []string, hostsFn func() string, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if !requireNotRoot() || r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	node, iface, aliases, hostsArg, layout := "", "", "", "", "existing"
	if len(args) > 0 {
		node = args[0]
	}
	if len(args) > 1 {
		iface = args[1]
	}
	if len(args) > 2 {
		aliases = args[2]
	}
	if len(args) > 3 {
		hostsArg = args[3]
	}
	if len(args) > 4 {
		layout = args[4]
	}
	nodeNum, convErr := strconv.Atoi(node)
	if convErr != nil || !reExistingNode.MatchString(node) || nodeNum < 1 || nodeNum > 245 ||
		!reExistingIface.MatchString(iface) || !reExistingAlias.MatchString(aliases) {
		return requireFail(stderr, "invalid existing fabric registration")
	}
	hostsContent := hostsFn()
	if existingHostsConflict(hostsArg, hostsContent) {
		return requireFail(stderr, "existing fabric aliases are invalid or conflict with /etc/hosts")
	}
	if layout != "direct" {
		hostname, _ := os.Hostname()
		token, err := probeMeshOwnership(r, meshStoreDir, directNetplan)
		if err != nil {
			return requireFail(stderr, "unable to verify direct fabric ownership on "+hostname)
		}
		if err := RejectManagedVerdict(hostname, token, fabricLayout(), pathExists(r, netplanFile), pathExists(r, syncNetplanFile), true); err != nil {
			return requireFail(stderr, err.Error())
		}
	}
	if serr, code, serrErr := validateSudo(r); serrErr != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	parsed, scanErr := ifaceScan()
	if scanErr != nil || len(parsed.Ifaces) == 0 {
		return requireFail(stderr, "ibdev2netdev missing; run 'install-deps' on the DGX Spark.")
	}
	w := &printer{w: stdout}
	w.Printf("Detected %d Up interface(s): %s\n", len(parsed.Ifaces), strings.Join(parsed.Ifaces, " "))
	home := os.Getenv("HOME")
	if _, err := snapshotDirAware(r, tr, filepath.Join(home, ".ssh"), false); err != nil {
		return requireFail(stderr, err.Error())
	}
	if err := ensureSharedKey(r, tr, home, stdout); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	block := hostsArg
	if !strings.HasSuffix(block, "\n") {
		block += "\n"
	}
	if err := InstallHostsBlock(tr, r, block); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	w.Printf("Updated /etc/hosts with pair names (*-cx0, *-cx1, ...).\n")
	var updates [][2]string
	hostname, _ := os.Hostname()
	if layout == "direct" {
		updates = [][2]string{{"fabric_layout", "direct"}, {"management_iface_" + hostname, iface}}
	} else {
		updates = [][2]string{{"fabric_layout", "existing"}, {"management_iface", iface}}
	}
	if _, err := snapshotAndJournal(r, tr, statePath(), false); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := PublishPairState(home, updates); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// F7: the alias list scopes the shared key in ~/.ssh/config and the
	// grant is mirrored in authorized_keys (oracle ensure_shared_key).
	if err := ensureSharedKeyGrant(r, home, aliases); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := installSSHConfigBlock(r, tr, home, aliases); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := writeFabricEnv(r, tr, parsed, node, hostsFn(), stdout); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return 0
}

// ensureSharedKey journals both key paths before generation so a failed pair
// can restore or remove its key material.
func ensureSharedKey(r runner, tr *tx.Tx, home string, stdout io.Writer) error {
	sshDir := filepath.Join(home, ".ssh")
	priv, pub := SharedKeyPaths(home)
	if err := os.MkdirAll(sshDir, 0o700); err != nil {
		return fmt.Errorf("commands: mkdir %s: %w", sshDir, err)
	}
	if err := os.Chmod(sshDir, 0o700); err != nil {
		return fmt.Errorf("commands: chmod %s: %w", sshDir, err)
	}
	if !r.fileExists(priv) {
		for _, path := range []string{priv, pub} {
			if _, err := snapshotAndJournal(r, tr, path, false); err != nil {
				return err
			}
		}
		if stdout != nil {
			_, _ = fmt.Fprintf(stdout, "Generating shared SSH key...\n")
		}
		_, serr, code, err := r.localRun("ssh-keygen", []string{"-t", "ed25519", "-N", "", "-f", priv, "-q", "-C", "shared-cluster-key"}, nil, nil)
		if err != nil {
			return fmt.Errorf("commands: ssh-keygen %s: %w", priv, err)
		}
		if code != 0 {
			if serr != "" {
				return fmt.Errorf("commands: ssh-keygen %s: %s", priv, strings.TrimRight(serr, "\n"))
			}
			return fmt.Errorf("commands: ssh-keygen %s: exit %d", priv, code)
		}
	}
	raw, err := r.readPath(pub, false)
	if err != nil {
		return fmt.Errorf("commands: read %s: %w", pub, err)
	}
	pubLine := strings.TrimRight(string(raw), "\n")
	if err := ValidatePublicKeyLine(pubLine); err != nil {
		return err
	}
	return nil
}

// ensureSharedKeyGrant mirrors the oracle's ensure_shared_key grant: the
// shared public key is added to authorized_keys when absent.
func ensureSharedKeyGrant(r runner, home, _ string) error {
	sshDir := filepath.Join(home, ".ssh")
	priv, pub := SharedKeyPaths(home)
	_ = priv
	raw, err := r.readPath(pub, false)
	if err != nil {
		return fmt.Errorf("commands: read %s: %w", pub, err)
	}
	pubLine := strings.TrimRight(string(raw), "\n")
	if err := ValidatePublicKeyLine(pubLine); err != nil {
		return err
	}
	authKeys := filepath.Join(sshDir, "authorized_keys")
	if held := tx.HeldTx(); held != nil {
		if _, err := snapshotAndJournal(r, held, authKeys, false); err != nil {
			return err
		}
	}
	// Delegate to grantLocal logic via file helpers: read existing,
	// append when absent.
	var existing []byte
	if si, err := r.statPath(authKeys, false); err == nil && si.kind == "file" {
		existing, _ = r.readPath(authKeys, false)
	}
	present := false
	firstTwo := func(line string) []string {
		f := strings.Fields(line)
		if len(f) >= 2 {
			return f[:2]
		}
		return f
	}
	want := firstTwo(pubLine)
	for _, line := range strings.Split(string(existing), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		got := firstTwo(line)
		if len(got) == 2 && len(want) == 2 && got[0] == want[0] && got[1] == want[1] {
			present = true
			break
		}
	}
	if present {
		return nil
	}
	content := append([]byte{}, existing...)
	if len(content) > 0 && !strings.HasSuffix(string(content), "\n") {
		content = append(content, '\n')
	}
	content = append(content, []byte(pubLine+"\n")...)
	mode := os.FileMode(0o600)
	if si, err := r.statPath(authKeys, false); err == nil && si.kind == "file" {
		mode = os.FileMode(si.mode)
	}
	if err := r.writeTarget(authKeys, content, mode, false); err != nil {
		return err
	}
	return nil
}

// installSSHConfigBlock writes the managed Host scoping block with the
// alias list, mirroring ensure_shared_key's config install.
func installSSHConfigBlock(r runner, tr *tx.Tx, home, aliases string) error {
	sshDir := filepath.Join(home, ".ssh")
	configPath := filepath.Join(sshDir, "config")
	if err := os.MkdirAll(sshDir, 0o700); err != nil {
		return fmt.Errorf("commands: mkdir %s: %w", sshDir, err)
	}
	if err := os.Chmod(sshDir, 0o700); err != nil {
		return fmt.Errorf("commands: chmod %s: %w", sshDir, err)
	}
	mode, err := snapshotAndJournal(r, tr, configPath, false)
	if err != nil {
		return err
	}
	var existing []byte
	if si, err := r.statPath(configPath, false); err == nil && si.kind == "file" {
		existing, _ = r.readPath(configPath, false)
	}
	content := string(stripManagedBlock(existing))
	if content != "" && !strings.HasSuffix(content, "\n") {
		content += "\n"
	}
	hostLine := "Host *-cx0 *-cx1 *-cx2 *-cx3"
	if aliases != "" {
		hostLine += " " + aliases
	}
	content += "# spark-pair-begin\n" + hostLine + "\n    IdentityFile ~/.ssh/id_ed25519_shared\n    IdentitiesOnly yes\n# spark-pair-end\n"
	return r.writeTarget(configPath, []byte(content), mode, false)
}

// sshHostname runs ssh hostname against host through the ssh SDK seam.
// It first tries the strict publickey path (BaseArgs head); on failure it
// falls back to the oracle's first-pair path: accept-new host key with
// interactive password prompting (no BatchMode), which prompts on /dev/tty.
// It returns the trimmed hostname and whether the dial succeeded.
// sshHostnameStrict is the verifying-path variant: strict publickey only,
// unknown host fails closed, never accept-new.
func sshHostname(user, host string) (string, bool) {
	if name, ok := sshHostnameOnce(user, host, false); ok {
		return name, true
	}
	return sshHostnameOnce(user, host, true)
}

func sshHostnameStrict(user, host string) (string, bool) {
	return sshHostnameOnce(user, host, false)
}

// sshHostnameOnce runs one ssh hostname attempt: interactive selects the
// first-pair argument shape (accept-new, no BatchMode => password prompt).
func sshHostnameOnce(user, host string, interactive bool) (string, bool) {
	var args []string
	if interactive {
		args = []string{
			"-o", "StrictHostKeyChecking=accept-new",
			"-o", "ConnectTimeout=8",
			"-o", "ServerAliveInterval=5",
			"-o", "ServerAliveCountMax=3",
			user + "@" + host, "hostname",
		}
	} else {
		base, err := sshkit.BaseArgs("", false)
		if err != nil {
			return "", false
		}
		args = append(append([]string{}, base...), user+"@"+host, "hostname")
	}
	var out, serr bytes.Buffer
	code, runErr := sshRun(args, nil, &out, &serr)
	if runErr != nil || code != 0 {
		return "", false
	}
	return strings.TrimSpace(out.String()), true
}

// VerifyExisting implements _verify-existing. It authenticates every
// peer over management and every fabric link, checking the remote
// hostname matches.
//
// Args: stdout receives the per-link "endpoint -> actual" lines; stderr
// receives die-style diagnostics.
//
// Returns: 0 when every peer verifies; 1 after a die.
func VerifyExisting(stdout, stderr io.Writer) int {
	return verifyExisting(realRunner{}, hostsFile, stdout, stderr)
}

func verifyExisting(r runner, hostsFn func() string, stdout, stderr io.Writer) int {
	hostname, _ := os.Hostname()
	hosts := hostsFn()
	layout := fabricLayout()
	direct := fabric.DirectFabric(layout)
	management := fabric.ManagementFabric(layout)
	user := os.Getenv("USER")
	w := &printer{w: stdout}
	for _, peer := range peerNames(hosts, hostname, direct) {
		endpoint := clusterControlName(peer, management)
		actual, ok := sshHostnameStrict(user, endpoint)
		if !ok {
			return requireFail(stderr, "cannot authenticate to "+endpoint+" over management")
		}
		if actual != peer {
			return requireFail(stderr, "unexpected host identity for "+endpoint+": "+actual)
		}
		for _, index := range peerFabricIndices(hosts, peer, nil, management) {
			if index == "" {
				return requireFail(stderr, "missing fabric link to "+peer)
			}
			linkEndpoint := hostsIP(hosts, peer+"-cx"+index)
			_, _, code, err := r.localRun("ping", []string{"-n", "-c", "1", "-W", "2", linkEndpoint}, nil, nil)
			if err != nil || code != 0 {
				return requireFail(stderr, "cannot reach "+peer+" over "+linkEndpoint)
			}
			linkActual, ok := sshHostnameStrict(user, peer+"-cx"+index)
			if !ok {
				return requireFail(stderr, "cannot authenticate to "+peer+" over "+linkEndpoint)
			}
			if linkActual != peer {
				return requireFail(stderr, "unexpected host identity for "+linkEndpoint+": "+linkActual)
			}
			w.Printf("  %s -> %s\n", linkEndpoint, linkActual)
		}
	}
	return 0
}

// DockerGroup implements _docker-group. It adds the caller to the docker
// group when missing, journaling the inverse before mutating.
//
// Args: stdout is unused; stderr receives sudo validation, journal, and
// usermod errors.
//
// Returns: 0 after membership is ensured; 1 after an error.
func DockerGroup(stdout, stderr io.Writer) int {
	return dockerGroup(realRunner{}, stdout, stderr)
}

func dockerGroup(r runner, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if !requireNotRoot() || r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	if serr, code, serrErr := r.sudoValidate(); serrErr != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	user := os.Getenv("USER")
	out, _, code, err := r.localRun("id", []string{"-nG", user}, nil, nil)
	if err == nil && code == 0 {
		for _, tok := range strings.Fields(out) {
			if tok == "docker" {
				return 0
			}
		}
	}
	if _, _, code, err := r.localRun("getent", []string{"group", "docker"}, nil, nil); err != nil || code != 0 {
		if _, serr, code, err := r.localRun("sudo", []string{"groupadd", "docker"}, nil, nil); err != nil || code != 0 {
			if serr != "" {
				_, _ = fmt.Fprint(stderr, serr)
			} else {
				_, _ = fmt.Fprintf(stderr, "docker groupadd failed (exit %d)\n", code)
			}
			return 1
		}
	}
	if err := tr.Journal("remove_docker_membership", user); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if _, serr, code, err := r.localRun("sudo", []string{"usermod", "-aG", "docker", user}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		} else {
			_, _ = fmt.Fprintf(stderr, "docker usermod failed (exit %d)\n", code)
		}
		return 1
	}
	return 0
}

// RefreshEnv implements _refresh-env. It redetects the Up interfaces and
// rewrites the fabric environment files.
//
// Args: stdout/stderr receive output and die-style diagnostics.
//
// Returns: 0 after the env files are rewritten; 1 after a die or error.
func RefreshEnv(stdout, stderr io.Writer) int {
	return refreshEnv(realRunner{}, hostsFile, stdout, stderr)
}

func refreshEnv(r runner, hostsFn func() string, stdout, stderr io.Writer) int {
	if !requireNotRoot() || r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("DGX_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	parsed, scanErr := ifaceScan()
	if scanErr != nil || len(parsed.Ifaces) == 0 {
		return requireFail(stderr, "ibdev2netdev missing; run 'install-deps' on the DGX Spark.")
	}
	w := &printer{w: stdout}
	w.Printf("Detected %d Up interface(s): %s\n", len(parsed.Ifaces), strings.Join(parsed.Ifaces, " "))
	if err := writeFabricEnv(r, tr, parsed, "", hostsFn(), stdout); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return 0
}

// fabricControlIface mirrors cluster_control_iface: management fabrics
// read the interface from state only (no fallback to the first detected
// interface); other layouts report the first detected interface.
func fabricControlIface(layout string, ifaces []string, host string) string {
	if layout == "direct" {
		return stateGet("management_iface_" + host)
	}
	if layout == "existing" {
		return stateGet("management_iface")
	}
	if len(ifaces) > 0 {
		return ifaces[0]
	}
	return ""
}

// fabricControlIP mirrors cluster_control_ip for this box: the first
// hosts entry for the -mgmt control name, or "" when absent.
func fabricControlIP(host, hosts string) string {
	want := host + "-mgmt"
	for _, line := range strings.Split(hosts, "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 && fields[1] == want {
			return fields[0]
		}
	}
	return ""
}

// detectGIDIndex mirrors detect_gid_index: the show_gids v2 index shared
// by all HCAs, else "" when the tool is missing or indices differ.
func detectGIDIndex(r runner, devs []string) string {
	if !r.lookPath("show_gids") {
		return ""
	}
	var idxs []string
	for _, dev := range devs {
		out, _, code, err := r.localRun("show_gids", nil, nil, nil)
		if err != nil || code != 0 {
			return ""
		}
		found := ""
		for _, line := range strings.Split(out, "\n") {
			fields := strings.Fields(line)
			if len(fields) < 3 || fields[0] != dev {
				continue
			}
			for _, f := range fields {
				if f == "v2" {
					found = fields[2]
					break
				}
			}
			if found != "" {
				break
			}
		}
		if found == "" {
			return ""
		}
		idxs = append(idxs, found)
	}
	uniq := map[string]bool{}
	for _, s := range idxs {
		uniq[s] = true
	}
	if len(uniq) != 1 {
		return ""
	}
	return idxs[0]
}

// ncclSourceDir resolves the NCCL source dir the way nccl_select_active
// would for the write path: the recorded build when it is not legacy,
// else ~/src/nccl.
func ncclSourceDir(home string) string {
	id := stateGet("nccl_active_build")
	if id == "" || id == "legacy" {
		return filepath.Join(home, "src", "nccl")
	}
	return filepath.Join(home, ".local", "share", "spark-pair-nccl", "builds", id, "nccl")
}

// baseFromEnvFile reads the base (first two octets) recorded in an
// existing fabric env file, as restore_base's DGX_FABRIC_IP0 fallback
// does.
func baseFromEnvFile(envFile string) string {
	raw, err := os.ReadFile(envFile)
	if err != nil {
		return ""
	}
	re := regexp.MustCompile(`^export DGX_FABRIC_IP0="([0-9]+\.[0-9]+)\.`)
	for _, line := range strings.Split(string(raw), "\n") {
		if m := re.FindStringSubmatch(line); m != nil {
			return m[1]
		}
	}
	return ""
}

// nodeIndexFromEnvFile reads the DGX_NODE_INDEX recorded in an existing
// fabric env file, as write_fabric_env's awk fallback does.
func nodeIndexFromEnvFile(envFile string) string {
	raw, err := os.ReadFile(envFile)
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(raw), "\n") {
		if v, ok := strings.CutPrefix(line, "export DGX_NODE_INDEX="); ok {
			return v
		}
	}
	return ""
}

// systemdEnvFromShell renders the systemd EnvironmentFile variant of a
// shell fabric env, mirroring write_fabric_env's sed pipeline: strip
// 'export ', keep assignment lines only, drop trailing comments, and
// strip the shell-only ${LD_LIBRARY_PATH:-} expansion.
func systemdEnvFromShell(shell string) string {
	var b strings.Builder
	for _, line := range strings.Split(shell, "\n") {
		line = strings.TrimPrefix(line, "export ")
		if !regexp.MustCompile(`^[A-Za-z_][A-Za-z_0-9]*=`).MatchString(line) {
			continue
		}
		if idx := strings.Index(line, "#"); idx >= 0 {
			line = strings.TrimRight(line[:idx], " \t")
		}
		line = strings.ReplaceAll(line, "${LD_LIBRARY_PATH:-}", "")
		b.WriteString(line)
		b.WriteByte('\n')
	}
	return b.String()
}

// writeFabricEnv mirrors write_fabric_env: it writes ~/.spark-fabric.env,
// ~/.spark-fabric.systemd.env and the bashrc sourcing block, snapshotting
// and journaling each file before it is replaced.
//
// Args: r is the host seam; tr is the armed transaction; parsed carries
// the scanned interfaces and devices; node is the node index ("" reads
// the recorded one from the existing env file); hosts is /etc/hosts
// content for the control address; stdout receives the oracle's echo
// lines.
//
// Returns: nil on success (including the skipped-env-file path); an error
// naming the failed step otherwise.
func writeFabricEnv(r runner, tr *tx.Tx, parsed fabric.ParsedIfaces, node, hosts string, stdout io.Writer) error {
	home := os.Getenv("HOME")
	envFile := filepath.Join(home, ".spark-fabric.env")
	systemdFile := filepath.Join(home, ".spark-fabric.systemd.env")
	bashrc := filepath.Join(home, ".bashrc")
	ifaces, devs := parsed.Ifaces, parsed.Devs
	layout := fabricLayout()
	management := fabric.ManagementFabric(layout)
	if node == "" {
		if _, err := os.Stat(envFile); err == nil {
			node = nodeIndexFromEnvFile(envFile)
		}
	}
	if node == "" {
		if stdout != nil {
			_, _ = fmt.Fprintf(stdout, "(node index unknown; run 'pair' first; skipping env file)\n")
		}
		return nil
	}
	envMode, err := snapshotAndJournal(r, tr, envFile, false)
	if err != nil {
		return err
	}
	systemdMode, err := snapshotAndJournal(r, tr, systemdFile, false)
	if err != nil {
		return err
	}
	bashrcMode, err := snapshotAndJournal(r, tr, bashrc, false)
	if err != nil {
		return err
	}
	base := "192.168"
	if v := os.Getenv("DGX_BASE"); v != "" {
		base = v
	} else if !management {
		recorded := stateGet("base")
		if recorded == "" {
			recorded = baseFromEnvFile(envFile)
		}
		if recorded != "" {
			base = recorded
			if stdout != nil {
				_, _ = fmt.Fprintf(stdout, "Fabric base restored from recorded state: %s\n", base)
			}
		}
	}
	gid := ""
	if !management {
		gid = detectGIDIndex(r, devs)
	}
	hca := strings.Join(devs, ",")
	stamp := time.Now().Format("2006-01-02T15:04:05-07:00")
	nodeName, _ := os.Hostname()
	ledger, err := state.Load(StatePathFor(home))
	if err != nil {
		return err
	}
	protoV, _ := ledger.Get("nccl_proto")
	algoV, _ := ledger.Get("nccl_algo")
	policy := ncclPolicyForLedger(ledger, nodeName)
	controlIface := fabricControlIface(layout, ifaces, nodeName)
	ucxDevices := ""
	if len(ifaces) > 0 {
		ucxDevices = ifaces[0]
	}
	mergeDefault := 1
	var controlIP string
	nodeNum, convErr := strconv.Atoi(strings.TrimSpace(node))
	if convErr != nil {
		return fmt.Errorf("commands: fabric-env: invalid node index %q", node)
	}
	if management {
		controlIP = fabricControlIP(nodeName, hosts)
		if controlIface == "" || controlIP == "" {
			return fmt.Errorf("commands: fabric-env: missing control interface or address")
		}
		mergeDefault = 0
		ucxDevices = ""
		for _, dev := range devs {
			ucxDevices += dev + ":1,"
		}
		ucxDevices = strings.TrimSuffix(ucxDevices, ",")
	} else {
		controlIP = fmt.Sprintf("%s.100.%d", base, 9+nodeNum)
	}
	lines := []string{
		"# Generated by dgx (" + stamp + "); fabric env for NCCL/MPI/UCX",
		"export DGX_NODE_NAME=\"" + nodeName + "\"",
		"export DGX_NODE_INDEX=" + node,
	}
	var devices []networkDevice
	if management {
		devices, err = networkDevices(r, false)
		if err != nil {
			return fmt.Errorf("commands: fabric-env: %w", err)
		}
	}
	for i, iface := range ifaces {
		var fabricIP string
		if management {
			cidr, err := globalIPv4(devices, iface)
			if err != nil {
				return fmt.Errorf("commands: fabric-env: %w", err)
			}
			fabricIP = cidr.Addr().String()
		} else {
			fabricIP = fmt.Sprintf("%s.%d.%d", base, 100+i, 9+nodeNum)
		}
		lines = append(lines, "export DGX_FABRIC_IP"+strconv.Itoa(i)+"=\""+fabricIP+"\"")
	}
	lines = append(lines,
		"export NCCL_SOCKET_IFNAME=\""+controlIface+"\"",
		"export NCCL_IB_HCA=\"="+hca+"\"   # leading '=' is NCCL's exact-match operator",
	)
	if management {
		prefix := stateGet("nccl_route_prefix")
		if prefix != "incompatible" {
			route, err := ncclRouteAssignments(prefix)
			if err != nil {
				return err
			}
			for _, assign := range route {
				lines = append(lines, "export "+assign)
			}
			if len(route) > 0 {
				mergeDefault = 1
			}
		}
	}
	switch stateGet("nccl_merge_nics") {
	case "rejected":
		mergeDefault = 0
	case "retained":
		mergeDefault = 1
	}
	lines = append(lines, "export NCCL_IB_MERGE_NICS="+strconv.Itoa(mergeDefault))
	switch protoV {
	case "default":
		lines = append(lines, "unset NCCL_PROTO")
	case "":
	default:
		lines = append(lines, "export NCCL_PROTO="+protoV+"   # retained by tune-nccl measurement")
	}
	if policy.ring {
		policy.algorithm(algoV, stdout)
		for _, required := range policy.assignments() {
			lines = append(lines, "export "+required.String())
		}
	} else {
		switch algoV {
		case "default":
			lines = append(lines, "unset NCCL_ALGO")
		case "":
		default:
			lines = append(lines, "export NCCL_ALGO="+algoV+"   # retained by tune-nccl measurement")
		}
	}
	if management {
		lines = append(lines, "unset NCCL_IB_GID_INDEX", "# NCCL selects the IPv4 RoCEv2 GID per interface.")
	} else if gid != "" {
		lines = append(lines, "export NCCL_IB_GID_INDEX="+gid+"   # RoCEv2 GID, auto-detected via show_gids")
	} else {
		lines = append(lines, "# NCCL_IB_GID_INDEX: no consistent RoCEv2 index across HCAs; check 'show_gids' and set manually.")
	}
	lines = append(lines,
		"export UCX_NET_DEVICES=\""+ucxDevices+"\"",
		"export OMPI_MCA_btl_tcp_if_include=\""+controlIface+"\"",
		"# multi-node serving frameworks:",
		"export VLLM_HOST_IP=\""+controlIP+"\"   # vLLM binds its control plane here",
		"export GLOO_SOCKET_IFNAME=\""+controlIface+"\"          # torch/gloo CPU comms",
		"export TP_SOCKET_IFNAME=\""+controlIface+"\"            # vLLM tensor-parallel handshake",
	)
	if info, err := os.Stat(filepath.Join(ncclSourceDir(home), "build", "lib")); err == nil && info.IsDir() {
		ncclSrc := ncclSourceDir(home)
		lines = append(lines,
			"export NCCL_HOME=\""+ncclSrc+"/build\"",
			"export LD_LIBRARY_PATH=\""+ncclSrc+"/build/lib:${LD_LIBRARY_PATH:-}\"   # source-built NCCL (sm_121)",
		)
	}
	shell := strings.Join(lines, "\n") + "\n"
	if err := r.writeTarget(envFile, []byte(shell), envMode, false); err != nil {
		return err
	}
	if err := r.writeTarget(systemdFile, []byte(systemdEnvFromShell(shell)), systemdMode, false); err != nil {
		return err
	}
	var bashrcExisting []byte
	if si, err := r.statPath(bashrc, false); err == nil && si.kind == "file" {
		bashrcExisting, err = r.readPath(bashrc, false)
		if err != nil {
			return err
		}
	}
	bashrcContent := string(stripManagedBlock(bashrcExisting))
	// Oracle parity: after sed deletion the python closer ensures the
	// file ends with a newline before the block; a trailing blank line
	// already present is preserved. If the remaining content ends with
	// a newline, the block starts on the next line without an extra blank.
	if bashrcContent != "" && !strings.HasSuffix(bashrcContent, "\n") {
		bashrcContent += "\n"
	}
	bashrcContent += "# spark-pair-begin\n[ -f ~/.spark-fabric.env ] && . ~/.spark-fabric.env\n# spark-pair-end\n"
	if err := r.writeTarget(bashrc, []byte(bashrcContent), bashrcMode, false); err != nil {
		return err
	}
	if stdout != nil {
		_, _ = fmt.Fprintf(stdout, "Wrote %s (+ managed sourcing block in ~/.bashrc; new shells get it automatically).\n", envFile)
	}
	return nil
}
