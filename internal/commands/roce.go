// roce-ipv4-only preflights all ranks before journaling and changing
// the registered RoCE ports. It refuses devices shared with management.
package commands

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/sysctl"
	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// Peer orchestration seams for roce-ipv4-only. Tests substitute fakes;
// defaults ride the staged-dgx peer transport.
var rocePeerNames = func() []string {
	hostname, _ := os.Hostname()
	return peerNames(hostsFile(), hostname, fabricLayout() == "direct")
}

var rocePeerPrepare = func(tr *tx.Tx, target string) (string, error) {
	return peerPrepareReal(realRunner{}, tr, target, tr.RunID, ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base")))
}

var rocePeerRunPlan = func(target, runID, base, dgxPath string) error {
	code, err := peerRunBinary(target, runID, base, nil, io.Discard, io.Discard, dgxPath,
		"_run-command", "provisional", "roce_ipv4_plan", "apply")
	if err != nil || code != 0 {
		return fmt.Errorf("commands: roce-ipv4-only: peer plan %s (exit %d): %w", target, code, err)
	}
	return nil
}

var rocePeerRunLocal = func(target, runID, base, dgxPath string) error {
	code, err := peerRunBinaryTTY(target, runID, base, nil, io.Discard, io.Discard, dgxPath,
		"_run-command", "provisional", "roce_ipv4_local", "apply")
	if err != nil || code != 0 {
		return fmt.Errorf("commands: roce-ipv4-only: peer apply %s (exit %d): %w", target, code, err)
	}
	return nil
}

// RoCEIPv4Only implements roce-ipv4-only: disable IPv6 on the RoCE devices
// registered in ~/.spark-fabric.env, preflighting and applying every peer
// around the head's local apply. It takes no arguments.
//
// Args: stdout and stderr receive the command's output.
//
// Returns: 0 on success; 1 after a die (usage, root, head, no peers, tool,
// selector, snapshot, journal, write, set, verify) or an operational
// failure. The held transaction is left for the dispatch tail (accept on 0,
// rollback on 1).
func RoCEIPv4Only(stdout, stderr io.Writer) int {
	return roceIPv4Only(realRunner{}, nil, stdout, stderr)
}

// RoCEIPv4OnlyArgs implements roce-ipv4-only with explicit arguments:
// any argument is the usage error, like the shell.
func RoCEIPv4OnlyArgs(args []string, stdout, stderr io.Writer) int {
	return roceIPv4Only(realRunner{}, args, stdout, stderr)
}

// RoCEIPv4Restore implements the roce-ipv4-only restore (purge /
// self --rollback hook): set each device's recorded original value back
// and remove the policy file.
func RoCEIPv4Restore(stdout, stderr io.Writer) int {
	return roceIPv4Restore(realRunner{}, stdout, stderr)
}

var (
	roceFabricIPPattern = regexp.MustCompile(`(?m)^export SPARK_FABRIC_IP[0-9]+="([0-9.]+)"$`)
	roceHeadPattern     = regexp.MustCompile(`(?m)^export SPARK_NODE_INDEX=("1"|1)$`)
	roceDevicePattern   = regexp.MustCompile(`^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,14}$`)
	roceMACPattern      = regexp.MustCompile(`^(?:[0-9a-f]{2}:){5}[0-9a-f]{2}$`)
	rocePriorPattern    = regexp.MustCompile(`(?m)^# ([A-Za-z0-9_-][A-Za-z0-9_.-]{0,14}) ((?:[0-9a-f]{2}:){5}[0-9a-f]{2}) ([01])$`)
)

// defaultRouteOutputs includes every table and every IPv4 or IPv6 next hop.
func defaultRouteOutputs(r runner) (map[int32]bool, error) {
	outputs := make(map[int32]bool)
	for _, ipv6 := range []bool{false, true} {
		routes, err := r.networkRoutes(ipv6)
		if err != nil {
			return nil, err
		}
		for _, route := range routes {
			if route.Destination.Bits() != 0 {
				continue
			}
			if route.Output == 0 && len(route.Nexthops) == 0 && (route.Type == netlink.RouteUnicast || route.ViaGateway) {
				return nil, fmt.Errorf("cannot resolve default route output")
			}
			outputs[route.Output] = true
			for _, hop := range route.Nexthops {
				outputs[hop] = true
			}
		}
	}
	return outputs, nil
}

// rocePrior is one device's rollback metadata from an existing policy file.
type rocePrior struct {
	mac      string
	original string
}

// parseRoCEPolicy validates an existing policy file's bytes and returns
// the prior rollback metadata per device. It mirrors the oracle's python
// checks (regular-file and permission hygiene is done by the caller via
// stat; here: header, line parity, per-line metadata, exact settings).
func parseRoCEPolicy(confPath string, content []byte) (map[string]rocePrior, error) {
	lines := strings.Split(strings.TrimSuffix(string(content), "\n"), "\n")
	if len(lines) == 0 || (lines[0] != "# dgx roce-ipv4-only v1" && lines[0] != "# spark-pair-setup roce-ipv4-only v1") ||
		len(lines) < 3 || len(lines)%2 != 1 {
		return nil, fmt.Errorf("tune: roce-ipv4-only: Unrecognized IPv4 policy at %s", confPath)
	}
	prior := map[string]rocePrior{}
	for i := 1; i+1 < len(lines); i += 2 {
		m := rocePriorPattern.FindStringSubmatch(lines[i])
		if m == nil {
			return nil, fmt.Errorf("tune: roce-ipv4-only: Invalid rollback metadata at %s", confPath)
		}
		if _, dup := prior[m[1]]; dup || lines[i+1] != "net/ipv6/conf/"+m[1]+"/disable_ipv6 = 1" {
			return nil, fmt.Errorf("tune: roce-ipv4-only: Modified IPv4 policy at %s", confPath)
		}
		prior[m[1]] = rocePrior{mac: m[2], original: m[3]}
	}
	return prior, nil
}

// selectRoCEDevices picks the RoCE devices for roce-ipv4-only from the
// registered fabric addresses, mirroring the oracle's SPARK_ROCE_IPV4
// selector (apply mode). envRaw is the ~/.spark-fabric.env content. rows
// come back in ip -j addr order with the pre-change disable_ipv6 value as
// Original (from the existing policy file when one is present).
func selectRoCEDevices(r runner, envRaw string, managementGP, sshConn string) ([]sysctl.RoCEIPv4Row, error) {
	registered := roceFabricIPPattern.FindAllStringSubmatch(envRaw, -1)
	regIPs := make([]string, 0, len(registered))
	for _, m := range registered {
		regIPs = append(regIPs, m[1])
	}
	nics, err := networkDevices(r, true)
	if err != nil {
		return nil, err
	}
	var matched []struct {
		name, ip string
	}
	selected := map[string]bool{}
	regSet := map[string]bool{}
	for _, ip := range regIPs {
		regSet[ip] = true
	}
	for _, d := range nics {
		for _, a := range d.addresses {
			if regSet[a.IPv4] {
				matched = append(matched, struct{ name, ip string }{d.Name, a.IPv4})
				selected[d.Name] = true
			}
		}
	}
	matchedIPs := make([]string, 0, len(matched))
	for _, m := range matched {
		matchedIPs = append(matchedIPs, m.ip)
	}
	prior := map[string]rocePrior{}
	if si, err := r.statPath(sysctl.RoCEIPv4ConfPath, true); err == nil {
		switch si.kind {
		case "absent":
		case "link":
			return nil, fmt.Errorf("tune: roce-ipv4-only: Refusing symlink at %s", sysctl.RoCEIPv4ConfPath)
		case "file":
			if si.uid != 0 || si.mode&0o022 != 0 {
				return nil, fmt.Errorf("tune: roce-ipv4-only: Untrusted IPv4 policy at %s", sysctl.RoCEIPv4ConfPath)
			}
			raw, err := r.readPath(sysctl.RoCEIPv4ConfPath, false)
			if err != nil {
				return nil, fmt.Errorf("tune: roce-ipv4-only: read policy %s: %w", sysctl.RoCEIPv4ConfPath, err)
			}
			prior, err = parseRoCEPolicy(sysctl.RoCEIPv4ConfPath, raw)
			if err != nil {
				return nil, err
			}
		default:
			return nil, fmt.Errorf("tune: roce-ipv4-only: Untrusted IPv4 policy at %s", sysctl.RoCEIPv4ConfPath)
		}
	}
	sortedMatched := append([]string(nil), matchedIPs...)
	sort.Strings(sortedMatched)
	sortedReg := append([]string(nil), regIPs...)
	sort.Strings(sortedReg)
	join := func(xs []string) string { return strings.Join(xs, "\x00") }
	if len(regIPs) == 0 || join(sortedMatched) != join(sortedReg) ||
		len(selected) != len(regSet) || len(selected) != len(matched) ||
		(len(prior) > 0 && !sameKeys(prior, selected)) {
		return nil, fmt.Errorf("tune: roce-ipv4-only: Registered RoCE endpoints are missing, ambiguous or changed")
	}
	ports, err := r.rocePorts()
	if err != nil {
		return nil, err
	}
	hcas := make(map[string]string, len(ports))
	for _, port := range ports {
		if !selected[port.Iface] {
			continue
		}
		if hcas[port.Iface] != "" || !reExistingIface.MatchString(port.Dev) || port.Dev == "." || port.Dev == ".." {
			return nil, fmt.Errorf("tune: roce-ipv4-only: Invalid RoCE interface identity")
		}
		hcas[port.Iface] = port.Dev
	}
	for name := range selected {
		if hcas[name] == "" || name == "all" || name == "default" || name == "lo" || name == managementGP {
			return nil, fmt.Errorf("tune: roce-ipv4-only: Refusing a non-RoCE or management interface")
		}
	}
	carrying, err := defaultRouteOutputs(r)
	if err != nil {
		return nil, err
	}
	for _, device := range nics {
		if selected[device.Name] && carrying[device.Index] {
			return nil, fmt.Errorf("tune: roce-ipv4-only: A selected RoCE port carries a default route")
		}
	}
	var sshLocal string
	if fields := strings.Fields(sshConn); len(fields) == 4 {
		sshLocal = strings.Split(fields[2], "%")[0]
	}
	rows := []sysctl.RoCEIPv4Row{}
	for _, d := range nics {
		name := d.Name
		if !selected[name] {
			continue
		}
		address := strings.ToLower(d.MAC)
		if !roceDevicePattern.MatchString(name) || !roceMACPattern.MatchString(address) {
			return nil, fmt.Errorf("tune: roce-ipv4-only: Invalid RoCE interface identity")
		}
		if d.Master != 0 {
			return nil, fmt.Errorf("tune: roce-ipv4-only: Refusing to change a shared or explicitly addressed interface: %s", name)
		}
		for _, a := range d.addresses {
			if sshLocal != "" && (a.IPv4 == sshLocal || a.IPv6 == sshLocal) ||
				a.IPv6 != "" && a.Scope != netlink.ScopeLink ||
				a.IPv4 != "" && !regSet[a.IPv4] {
				return nil, fmt.Errorf("tune: roce-ipv4-only: Refusing to change a shared or explicitly addressed interface: %s", name)
			}
		}
		raw, err := r.readPath("/proc/sys/net/ipv6/conf/"+name+"/disable_ipv6", false)
		if err != nil {
			return nil, fmt.Errorf("tune: roce-ipv4-only: RoCE interface identity or IPv6 state changed: %s", name)
		}
		current := strings.TrimSpace(string(raw))
		if current != "0" && current != "1" {
			return nil, fmt.Errorf("tune: roce-ipv4-only: RoCE interface identity or IPv6 state changed: %s", name)
		}
		gids, err := r.roceV4GIDs(hcas[name], name)
		if err != nil {
			return nil, err
		}
		for _, a := range d.addresses {
			if a.IPv4 != "" && !gids[a.IPv4] {
				return nil, fmt.Errorf("tune: roce-ipv4-only: Missing IPv4 RoCEv2 GID on %s", name)
			}
		}
		originalMAC, original := address, current
		if p, ok := prior[name]; ok {
			originalMAC, original = p.mac, p.original
		}
		if originalMAC != address {
			return nil, fmt.Errorf("tune: roce-ipv4-only: RoCE interface identity or IPv6 state changed: %s", name)
		}
		rows = append(rows, sysctl.RoCEIPv4Row{Name: name, MAC: address, Original: original})
	}
	if len(rows) != len(selected) {
		return nil, fmt.Errorf("tune: roce-ipv4-only: A recorded RoCE device is missing")
	}
	return rows, nil
}

// sameKeys reports whether prior's key set equals selected.
func sameKeys(prior map[string]rocePrior, selected map[string]bool) bool {
	if len(prior) != len(selected) {
		return false
	}
	for name := range selected {
		if _, ok := prior[name]; !ok {
			return false
		}
	}
	return true
}

// verifyRoCE re-checks each device after the local apply: disable_ipv6
// must read back 1 and the device must carry no inet6 address.
func verifyRoCE(r runner, rows []sysctl.RoCEIPv4Row) error {
	nics, err := networkDevices(r, true)
	if err != nil {
		return err
	}
	byName := map[string]networkDevice{}
	for _, d := range nics {
		byName[d.Name] = d
	}
	for _, row := range rows {
		raw, err := r.readPath("/proc/sys/net/ipv6/conf/"+row.Name+"/disable_ipv6", false)
		if err != nil || strings.TrimSpace(string(raw)) != "1" {
			return fmt.Errorf("tune: roce-ipv4-only: IPv6 is still active on %s", row.Name)
		}
		d, ok := byName[row.Name]
		if !ok {
			return fmt.Errorf("tune: roce-ipv4-only: A recorded RoCE device is missing")
		}
		for _, a := range d.addresses {
			if a.IPv6 != "" {
				return fmt.Errorf("tune: roce-ipv4-only: IPv6 is still active on %s", row.Name)
			}
		}
	}
	return nil
}

func roceIPv4Only(r runner, args []string, stdout, stderr io.Writer) int {
	if len(args) != 0 {
		return requireFail(stderr, "usage: roce-ipv4-only")
	}
	if r.isRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	envPath := filepath.Join(os.Getenv("HOME"), ".spark-fabric.env")
	envRaw, err := r.readPath(envPath, false)
	if err != nil || !roceHeadPattern.MatchString(string(envRaw)) {
		return requireFail(stderr, "run roce-ipv4-only from the paired head")
	}
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if serr, code, err := r.sudoValidate(); err != nil || code != 0 {
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return 1
	}
	peers := rocePeerNames()
	if len(peers) == 0 {
		return requireFail(stderr, "no registered peers")
	}
	management := stateGet("management_iface_" + hostnameOrEmpty())
	if management == "" {
		management = stateGet("management_iface")
	}
	rows, err := selectRoCEDevices(r, string(envRaw), management, os.Getenv("SSH_CONNECTION"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	plan, err := tune.RoCEPlan(rows)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := plan.Validate(); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if len(plan.Writes) != 1 || len(plan.Execs) != 2*len(rows) {
		_, _ = fmt.Fprintln(stderr, "roce-ipv4-only: unexpected plan shape")
		return 1
	}
	// Head preflight (the oracle's roce_ipv4_plan apply on the head), then
	// peer prepare + peer plan for every peer before the head mutates.
	base := ResolveBase(os.Getenv("SPARK_BASE"), stateGet("base"))
	var targets []string
	peerPaths := map[string]string{}
	for _, peer := range peers {
		var target string
		if fabricLayout() == "existing" || fabricLayout() == "direct" {
			target = clusterControlHost(peer, fabricLayout())
		} else {
			target = stateGet("mtu_lan_" + peer)
		}
		if target == "" {
			return requireFail(stderr, "missing management address for "+peer)
		}
		dgxPath, err := rocePeerPrepare(tr, target)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		if err := rocePeerRunPlan(target, tr.RunID, base, dgxPath); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
		targets = append(targets, target)
		peerPaths[target] = dgxPath
	}
	if code := roceIPv4LocalApply(r, tr, rows, plan, stdout, stderr); code != 0 {
		return code
	}
	// Peer applies run only after the head succeeded.
	for _, target := range targets {
		if err := rocePeerRunLocal(target, tr.RunID, base, peerPaths[target]); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	return 0
}

// roceIPv4LocalApply runs the head's local policy write + per-device set,
// like the oracle's roce_ipv4_local apply.
func roceIPv4LocalApply(r runner, tr *tx.Tx, rows []sysctl.RoCEIPv4Row, plan tune.Plan, stdout, stderr io.Writer) int {
	write := plan.Writes[0]
	confStat, err := r.statPath(sysctl.RoCEIPv4ConfPath, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	confExists := confStat.kind == "file"
	mode, err := snapshotAndJournal(r, tr, sysctl.RoCEIPv4ConfPath, true)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	// The oracle writes the policy file only when it is absent.
	if !confExists {
		if err := r.writeTarget(write.Path, write.Content, mode, true); err != nil {
			_, _ = fmt.Fprintln(stderr, err.Error())
			return 1
		}
	}
	host, _ := os.Hostname()
	w := &printer{w: stdout}
	for i, row := range rows {
		key := "net/ipv6/conf/" + row.Name + "/disable_ipv6"
		raw, err := r.readPath("/proc/sys/net/ipv6/conf/"+row.Name+"/disable_ipv6", false)
		if err != nil {
			_, _ = fmt.Fprintln(stderr, fmt.Errorf("tune: roce-ipv4-only: RoCE interface identity or IPv6 state changed: %s", row.Name).Error())
			return 1
		}
		current := strings.TrimSpace(string(raw))
		addr, err := r.readPath("/sys/class/net/"+row.Name+"/address", false)
		if err != nil || strings.TrimSpace(string(addr)) != row.MAC {
			_, _ = fmt.Fprintln(stderr, fmt.Errorf("tune: roce-ipv4-only: RoCE interface identity or IPv6 state changed: %s", row.Name).Error())
			return 1
		}
		if current != "1" {
			// Journal the live inverse before the set (oracle's
			// journal_cmd roce_ipv4_set ... "$current").
			if err := tr.Journal("roce_ipv4_set", row.Name, row.MAC, current); err != nil {
				_, _ = fmt.Fprintln(stderr, err.Error())
				return 1
			}
			set := plan.Execs[i*2]
			if _, serr, code, err := r.localRun("sudo", append([]string{set.Command}, set.Args...), nil, nil); err != nil || code != 0 {
				if serr != "" {
					_, _ = fmt.Fprint(stderr, serr)
				}
				return 1
			}
			verify := plan.Execs[i*2+1]
			got, _, code, err := r.localRun(verify.Command, verify.Args, nil, nil)
			if err != nil || code != 0 || strings.TrimSpace(got) != "1" {
				_, _ = fmt.Fprintln(stderr, fmt.Errorf("tune: roce-ipv4-only: verify %s failed", key).Error())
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

func roceIPv4Restore(r runner, stdout, stderr io.Writer) int {
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), os.Getenv("SPARK_RUN_ID"))
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	if err := roceIPv4RestoreWithTx(r, tr, stdout, stderr); err != nil {
		_, _ = fmt.Fprintln(stderr, err.Error())
		return 1
	}
	return 0
}

// roceRestoreDirect restores roce-ipv4-only without a transaction, for the
// manual rollback/purge path (oracle roce_ipv4_local restore under
// manual_mutation, where snapshot_file is a no-op for lack of RUN_DIR).
func roceRestoreDirect(r runner, stdout, stderr io.Writer) error {
	si, err := r.statPath(sysctl.RoCEIPv4ConfPath, true)
	if err != nil {
		return err
	}
	if si.kind == "absent" {
		return nil
	}
	raw, err := r.readPath(sysctl.RoCEIPv4ConfPath, true)
	if err != nil {
		return fmt.Errorf("tune: roce-ipv4-only: read policy %s: %w", sysctl.RoCEIPv4ConfPath, err)
	}
	prior, err := parseRoCEPolicy(sysctl.RoCEIPv4ConfPath, raw)
	if err != nil {
		return err
	}
	if len(prior) == 0 {
		return fmt.Errorf("tune: roce-ipv4-only: A recorded RoCE device is missing")
	}
	names := make([]string, 0, len(prior))
	for name := range prior {
		names = append(names, name)
	}
	sort.Strings(names)
	host, _ := os.Hostname()
	w := &printer{w: stdout}
	for _, name := range names {
		meta := prior[name]
		current, err := readDisableIPv6(r, name)
		if err != nil {
			return err
		}
		addr, err := r.readPath("/sys/class/net/"+name+"/address", false)
		if err != nil || strings.TrimSpace(string(addr)) != meta.mac {
			return fmt.Errorf("tune: roce-ipv4-only: RoCE interface identity or IPv6 state changed: %s", name)
		}
		if current != meta.original {
			key := "net/ipv6/conf/" + name + "/disable_ipv6"
			if _, serr, code, err := r.localRun("sudo", []string{"sysctl", "-q", "-w", key + "=" + meta.original}, nil, nil); err != nil || code != 0 {
				if serr != "" {
					return fmt.Errorf("tune: roce-ipv4-only: restore %s: %s", name, strings.TrimRight(serr, "\n"))
				}
				return fmt.Errorf("tune: roce-ipv4-only: restore %s: exit %d", name, code)
			}
			got, _, code, err := r.localRun("sysctl", []string{"-n", key}, nil, nil)
			if err != nil || code != 0 || strings.TrimSpace(got) != meta.original {
				return fmt.Errorf("tune: roce-ipv4-only: verify %s failed", key)
			}
		}
		w.Printf("%s %s disable_ipv6=%s\n", host, name, meta.original)
	}
	if _, serr, code, err := r.localRun("sudo", []string{"rm", "--", sysctl.RoCEIPv4ConfPath}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			return fmt.Errorf("tune: roce-ipv4-only: remove policy: %s", strings.TrimRight(serr, "\n"))
		}
		return fmt.Errorf("tune: roce-ipv4-only: remove policy: exit %d", code)
	}
	return nil
}

// roceIPv4RestoreWithTx runs the restore under an armed transaction: it
// sets every recorded device back to its original value (each step
// journaled first) and removes the policy file, like the oracle's
// roce_ipv4_local restore. Purge and self --rollback call it.
func roceIPv4RestoreWithTx(r runner, tr *tx.Tx, stdout, stderr io.Writer) error {
	si, err := r.statPath(sysctl.RoCEIPv4ConfPath, true)
	if err != nil {
		return err
	}
	if si.kind == "absent" {
		return nil
	}
	raw, err := r.readPath(sysctl.RoCEIPv4ConfPath, true)
	if err != nil {
		return fmt.Errorf("tune: roce-ipv4-only: read policy %s: %w", sysctl.RoCEIPv4ConfPath, err)
	}
	prior, err := parseRoCEPolicy(sysctl.RoCEIPv4ConfPath, raw)
	if err != nil {
		return err
	}
	// A policy with no devices cannot verify; the oracle fails the plan.
	if len(prior) == 0 {
		return fmt.Errorf("tune: roce-ipv4-only: A recorded RoCE device is missing")
	}
	if _, err := snapshotAndJournal(r, tr, sysctl.RoCEIPv4ConfPath, true); err != nil {
		return err
	}
	names := make([]string, 0, len(prior))
	for name := range prior {
		names = append(names, name)
	}
	sort.Strings(names)
	host, _ := os.Hostname()
	w := &printer{w: stdout}
	for _, name := range names {
		meta := prior[name]
		current, err := readDisableIPv6(r, name)
		if err != nil {
			return err
		}
		addr, err := r.readPath("/sys/class/net/"+name+"/address", false)
		if err != nil || strings.TrimSpace(string(addr)) != meta.mac {
			return fmt.Errorf("tune: roce-ipv4-only: RoCE interface identity or IPv6 state changed: %s", name)
		}
		if current != meta.original {
			key := "net/ipv6/conf/" + name + "/disable_ipv6"
			if err := tr.Journal("roce_ipv4_set", name, meta.mac, current); err != nil {
				return err
			}
			if _, serr, code, err := r.localRun("sudo", []string{"sysctl", "-q", "-w", key + "=" + meta.original}, nil, nil); err != nil || code != 0 {
				if serr != "" {
					return fmt.Errorf("tune: roce-ipv4-only: restore %s: %s", name, strings.TrimRight(serr, "\n"))
				}
				return fmt.Errorf("tune: roce-ipv4-only: restore %s: exit %d", name, code)
			}
			got, _, code, err := r.localRun("sysctl", []string{"-n", key}, nil, nil)
			if err != nil || code != 0 || strings.TrimSpace(got) != meta.original {
				return fmt.Errorf("tune: roce-ipv4-only: verify %s failed", key)
			}
		}
		w.Printf("%s %s disable_ipv6=%s\n", host, name, meta.original)
	}
	if _, serr, code, err := r.localRun("sudo", []string{"rm", "--", sysctl.RoCEIPv4ConfPath}, nil, nil); err != nil || code != 0 {
		if serr != "" {
			return fmt.Errorf("tune: roce-ipv4-only: remove policy: %s", strings.TrimRight(serr, "\n"))
		}
		return fmt.Errorf("tune: roce-ipv4-only: remove policy: exit %d", code)
	}
	return nil
}

func readDisableIPv6(r runner, name string) (string, error) {
	raw, err := r.readPath("/proc/sys/net/ipv6/conf/"+name+"/disable_ipv6", false)
	if err != nil {
		return "", fmt.Errorf("tune: roce-ipv4-only: RoCE interface identity or IPv6 state changed: %s", name)
	}
	return strings.TrimSpace(string(raw)), nil
}

// hostnameOrEmpty returns the local hostname ("" when unavailable).
func hostnameOrEmpty() string {
	host, _ := os.Hostname()
	return host
}
