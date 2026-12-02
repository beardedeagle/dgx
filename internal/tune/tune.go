// Package tune is the planning layer for install-deps and the host tuning
// commands. It turns observed host state (deps.Host, installed verdicts,
// existing config bytes) into explicit, well-typed plans: file writes with
// destination, bytes and mode, snapshots and service state to capture first,
// live sysctl keys to capture, and argv steps to run under sudo.
//
// This package never executes anything. No exec, no sudo, no file mutation,
// no transaction Arm/Journal/Publish call appears here; every behaviour that
// needs the host is returned as data. That purity is what lets callers and
// tests assert exact argv, bytes, ordering and rejection cases without
// touching a host. The executor contract is:
//
//  1. Arm a transaction, then capture every snapshot, service record and
//     live key in the plan and journal each restore inverse BEFORE any
//     write or argv mutation (no mutation before journaling).
//  2. Run PreExecs (host-mutating steps that must precede file writes, such
//     as package installs and directory creation).
//  3. Validate staged write contents against their PublishCheck, then
//     publish each write atomically with its Mode.
//  4. Run Execs in order; steps with Verify set must succeed and their
//     observed state must match the plan.
//
// Wiring note for the integration pass (documented here, not wired yet).
// The CLI dispatcher keeps returning "not yet implemented" until the command
// layer binds each planner below to a transaction, snapshot capture, atomic
// publish and exec runner. The dispatch cases this package unlocks are:
//
//   - "install-deps" -> PlanInstallDeps plus CheckInstallDepsTools and
//     CheckInstallDepsArgs; the executor runs Update then Install under sudo
//     with InstallEnv for install.
//   - "tune-sysctl" -> TuneSysctl.
//   - "tune-limits" -> TuneLimits.
//   - "tune-gpu" -> TuneGPU; the executor runs the PreExecs query, journals
//     one GPUDeviceRestoreArgs inverse per observed device, applies writes,
//     then runs Execs including the post-restart verify query.
//   - "tune-oom" -> TuneOOM; the executor probes earlyoom presence, passes it
//     as earlyoomPresent, journals policy-state inverses for the Services
//     units, runs PreExecs (including apt when absent), applies writes, then
//     runs Execs.
//   - "tune-swap" -> TuneSwap.
//   - "tune-cpu" -> TuneCPU; the executor globs GovernorGlob, journals one
//     GovernorRestoreInverse per observed governor path, applies writes, then
//     runs Execs.
//   - "tune-docker" -> DockerPlan over the existing daemon.json bytes; the
//     executor runs the dockerd validate check named by PublishCheck on
//     staged bytes when dockerd supports it, then publishes and restarts.
//   - "tune-fstab" -> FstabPlan over the existing fstab bytes and live mount
//     options; the executor journals the remount inverse derived from
//     RemountInverseOptions before any remount and runs the findmnt verify
//     check named by PublishCheck on staged bytes before publishing.
//   - "roce-ipv4-only" -> RoCEPlan over the selected device rows; the
//     executor derives rows from the fabric plan, journals one live-key
//     inverse per device, applies writes and per-device Execs in row order.
//
// Remaining gap, explicit. The Go transaction layer has Journal but no
// snapshot-capture helper, so exact-bytes capture (copy file bytes and
// metadata into run-dir/file-<hash>/ and journal the restore inverse) and
// first-tune baseline and policy-state expansion remain executor work. The
// plans declare every file, service and live key to capture; the inverse
// builders below cover the shell-string shapes that tx.Journal persists by
// restricting inputs to allowlisted constants, so quoting cannot be abused
// to smuggle commands. Executor-probed behaviour that this package cannot
// fix at plan time (GPU device lists, governor enumeration, dockerd
// --validate support, live mount options) is documented per builder.
package tune

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/beardedeagle/dgx/internal/deps"
	"github.com/beardedeagle/dgx/internal/sysctl"
)

// Tune file destinations that live outside the sysctl package.
const (
	// FstabPath is the destination of the tune-fstab fstab rewrite.
	FstabPath = "/etc/fstab"
	// FstabBackupPath is the pre-tune backup tune-fstab preserves.
	FstabBackupPath = "/etc/fstab.spark-bak"
	// EarlyoomDropInDir is the tune-oom systemd drop-in directory.
	EarlyoomDropInDir = "/etc/systemd/system/earlyoom.service.d"
	// GovernorGlob is the CPU governor file glob tune-cpu enumerates.
	GovernorGlob = "/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
)

// Pre-publish validation kinds for WriteReq.PublishCheck. The executor runs
// the named check against staged bytes before publishing; empty means none.
const (
	// PublishCheckDockerdValidate runs dockerd --validate on staged bytes when dockerd supports it.
	PublishCheckDockerdValidate = "dockerd-validate"
	// PublishCheckFindmntVerify runs findmnt --verify on staged bytes before publishing.
	PublishCheckFindmntVerify = "findmnt-verify"
)

// InstallDepsPlan is the argv-level run plan for install-deps. Update and
// Install are nil when nothing is missing, so the executor has no work.
// Sudo wrapping is the executor's job; InstallEnv applies only to Install.
type InstallDepsPlan struct {
	Missing    []string
	Update     []string
	Install    []string
	InstallEnv map[string]string
}

// SnapshotReq orders one file capture before any write. Root selects the
// privileged snapshot variant; every tune path here is root-owned.
type SnapshotReq struct {
	Path string
	Root bool
}

// ServiceReq orders one systemd unit state record before any write. The
// executor records is-enabled/is-active and journals the restore inverse.
type ServiceReq struct {
	Unit string
}

// LiveKeyReq orders one live sysctl key capture before any write. The
// executor records the current value and journals the restore inverse.
type LiveKeyReq struct {
	Key string
}

// WriteReq is one atomic file publish: exact bytes at Path with Mode. An
// empty PublishCheck needs no staged validation.
type WriteReq struct {
	Path         string
	Content      []byte
	Mode         os.FileMode
	PublishCheck string
}

// ExecReq is one argv step. Optional tolerates failure (the original shell
// tool's "|| true" steps); Verify requires success plus observed state.
type ExecReq struct {
	Command  string
	Args     []string
	Env      map[string]string
	Optional bool
	Verify   bool
}

// TunePlan is every tune command's data. Snapshots, Services and LiveKeys
// are the journal-before-mutation set; PreExecs run after journaling and
// before writes; writes publish atomically; Execs run last in order.
type TunePlan struct {
	Command   string
	Requires  []string
	Snapshots []SnapshotReq
	Services  []ServiceReq
	LiveKeys  []LiveKeyReq
	PreExecs  []ExecReq
	Writes    []WriteReq
	Execs     []ExecReq
	NoOp      bool
}

// LiveValue pairs one observed sysctl key with its current value.
type LiveValue struct {
	Key   string
	Value string
}

var (
	packagePattern      = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9+._-]*$`)
	unitPattern         = regexp.MustCompile(`^(docker|[A-Za-z0-9][A-Za-z0-9@_.-]*\.(service|socket))$`)
	gpuIndexPattern     = regexp.MustCompile(`^[0-9]+$`)
	governorPrevPattern = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)
	roceKeyPattern      = regexp.MustCompile(`^net/ipv6/conf/[A-Za-z0-9_-][A-Za-z0-9_.-]{0,14}/disable_ipv6$`)
	governorPathPattern = regexp.MustCompile(`^/sys/devices/system/cpu/cpu[0-9]+/cpufreq/scaling_governor$`)
	requirePattern      = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)

	requireCommands = map[string]bool{
		"apt-get": true, "sysctl": true, "systemctl": true,
		"nvidia-smi": true, "mount": true, "mkdir": true, "findmnt": true,
	}
	tuneCommands = map[string]bool{
		"tune-sysctl": true, "tune-limits": true, "tune-gpu": true,
		"tune-oom": true, "tune-swap": true, "tune-cpu": true,
		"tune-docker": true, "tune-fstab": true, "roce-ipv4-only": true,
	}
	sysctlLiveKeySet = map[string]bool{
		"net.core.rmem_max": true, "net.core.wmem_max": true,
		"net.ipv4.tcp_rmem": true, "net.ipv4.tcp_wmem": true,
		"net.core.netdev_max_backlog": true, "net.core.default_qdisc": true,
		"vm.swappiness": true, "vm.vfs_cache_pressure": true,
	}
)

var sysctlLiveKeys = []string{
	"net.core.rmem_max", "net.core.wmem_max",
	"net.ipv4.tcp_rmem", "net.ipv4.tcp_wmem",
	"net.core.netdev_max_backlog", "net.core.default_qdisc",
	"vm.swappiness", "vm.vfs_cache_pressure",
}

var swapLiveKeys = []string{"vm.swappiness", "vm.vfs_cache_pressure"}

// UpdateArgv returns the apt index-refresh argv for install-deps. It mirrors
// the original shell tool's update invocation exactly, without the sudo
// wrapper the executor adds. Callers get a fresh slice.
func UpdateArgv() []string {
	return []string{"apt-get", "update", "--error-on=any"}
}

// InstallArgv returns the package-install argv for the missing set in order.
// Args: missing are the packages deps reports absent.
//
// Returns: the argv, or an error naming the first invalid package. The
// returned slice never aliases missing.
func InstallArgv(missing []string) ([]string, error) {
	if len(missing) == 0 {
		return nil, fmt.Errorf("tune: install-deps: no missing packages to install")
	}
	seen := make(map[string]bool, len(missing))
	for _, pkg := range missing {
		if pkg == "" || len(pkg) > 128 {
			return nil, fmt.Errorf("tune: install-deps: invalid package %q", pkg)
		}
		if !packagePattern.MatchString(pkg) {
			return nil, fmt.Errorf("tune: install-deps: invalid package %q", pkg)
		}
		if seen[pkg] {
			return nil, fmt.Errorf("tune: install-deps: duplicate package %q", pkg)
		}
		seen[pkg] = true
	}
	out := make([]string, 0, 5+len(missing))
	out = append(out, "apt-get", "install", "-y", "--no-install-recommends", "--no-remove")
	out = append(out, missing...)
	return out, nil
}

// CheckInstallDepsTools reports whether the apt/dpkg pair is usable.
// Args: hasAptGet and hasDpkgQuery are the PATH verdicts the executor probed.
//
// Returns: nil when both are present, otherwise the original shell tool's
// die text, prefixed for caller attribution.
func CheckInstallDepsTools(hasAptGet, hasDpkgQuery bool) error {
	if !hasAptGet || !hasDpkgQuery {
		return fmt.Errorf("tune: install-deps requires APT and dpkg.")
	}
	return nil
}

// CheckInstallDepsArgs validates the argument count for install-deps. The
// command takes no arguments; anything else is the original usage error.
//
// Args: args are the arguments after the command name.
//
// Returns: nil when empty, otherwise the usage error.
func CheckInstallDepsArgs(args []string) error {
	if len(args) != 0 {
		return fmt.Errorf("tune: usage: install-deps (installs packages on this host)")
	}
	return nil
}

// PlanInstallDeps builds the install-deps argv plan from observed host state.
// The package set conditioning (DGX OS, ibdev2netdev presence) is delegated
// to deps, so this function only adds precondition and argv concerns.
//
// Args: h describes the host preconditions; installed maps package names to
// the dpkg installed verdict; hasAptGet and hasDpkgQuery are the PATH
// verdicts for the apt-get and dpkg-query binaries.
//
// Returns: the plan with Update/Install nil when nothing is missing, or an
// error naming the failed precondition or invalid package.
func PlanInstallDeps(h deps.Host, installed map[string]bool, hasAptGet, hasDpkgQuery bool) (InstallDepsPlan, error) {
	if err := CheckInstallDepsTools(hasAptGet, hasDpkgQuery); err != nil {
		return InstallDepsPlan{}, err
	}
	missing := deps.Missing(h, installed)
	if len(missing) == 0 {
		return InstallDepsPlan{}, nil
	}
	install, err := InstallArgv(missing)
	if err != nil {
		return InstallDepsPlan{}, err
	}
	return InstallDepsPlan{
		Missing:    append([]string(nil), missing...),
		Update:     UpdateArgv(),
		Install:    install,
		InstallEnv: map[string]string{"DEBIAN_FRONTEND": "noninteractive"},
	}, nil
}

// isTunePath reports whether path is a fixed tune destination. Inverses are
// only built for these constants, so no untrusted byte reaches a journal
// string. Snapshot directories under the run dir are handled by run dir
// validation instead.
func isTunePath(path string) bool {
	switch path {
	case sysctl.SysctlConfPath, sysctl.LimitsConfPath, sysctl.GPUPersistenceUnitPath,
		sysctl.EarlyoomDefaultPath, sysctl.EarlyoomOverridePath, sysctl.RoCEIPv4ConfPath,
		sysctl.SwapConfPath, sysctl.CPUPerformanceUnitPath, sysctl.DockerDaemonPath,
		FstabPath, FstabBackupPath, EarlyoomDropInDir:
		return true
	}
	return false
}

// shellQuote renders s as one shell single-quoted word, escaping interior
// quotes. Inputs here are already allowlisted; quoting is defence in depth
// so a future allowlist widening cannot inject commands.
func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// validateRunDir rejects run dirs that could smuggle shell syntax. The
// executor passes the transaction RunDir (absolute, canonical); anything
// else is refused rather than quoted around.
func validateRunDir(runDir string) error {
	if !strings.HasPrefix(runDir, "/") {
		return fmt.Errorf("tune: snapshot inverse: invalid run directory %q", runDir)
	}
	if strings.HasSuffix(runDir, "/") && runDir != "/" {
		return fmt.Errorf("tune: snapshot inverse: invalid run directory %q", runDir)
	}
	for _, r := range runDir {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '_', r == '.', r == '/', r == '-', r == '+', r == '@':
		default:
			return fmt.Errorf("tune: snapshot inverse: invalid run directory %q", runDir)
		}
	}
	if strings.Contains(runDir, "//") || strings.Contains(runDir, "/./") || strings.Contains(runDir, "/../") {
		return fmt.Errorf("tune: snapshot inverse: invalid run directory %q", runDir)
	}
	return nil
}

// SnapshotInverse builds the journal inverse that restores one tune path
// from its captured snapshot. It mirrors the original shell tool's
// snapshot_file journal line; the executor passes it to tx.Journal verbatim.
// Keeping the path allowlisted is what makes the shell string trustworthy.
//
// Args: runDir is the transaction run directory; path is the tune
// destination; root selects the privileged snapshot variant.
//
// Returns: the inverse shell snippet, or an error naming the invalid input.
func SnapshotInverse(runDir, path string, root bool) (string, error) {
	if err := validateRunDir(runDir); err != nil {
		return "", err
	}
	if !isTunePath(path) {
		return "", fmt.Errorf("tune: snapshot inverse: refusing non-tune path %q", path)
	}
	sum := sha256.Sum256([]byte(path))
	dir := runDir + "/file-" + hex.EncodeToString(sum[:])
	privilege := ""
	if root {
		privilege = "root"
	}
	return "file_snapshot restore " + shellQuote(dir) + " " + shellQuote(path) + " " + shellQuote(privilege), nil
}

// isServiceEnabled reports whether enabled is a systemd enablement verdict
// the original restore_service understands.
func isServiceEnabled(enabled string) bool {
	switch enabled {
	case "enabled", "enabled-runtime", "disabled", "masked", "masked-runtime",
		"static", "indirect", "generated", "transient", "alias", "not-found":
		return true
	}
	return false
}

// isServiceActive reports whether active is a systemd activity verdict the
// original restore_service understands.
func isServiceActive(active string) bool {
	switch active {
	case "active", "inactive", "failed", "unknown":
		return true
	}
	return false
}

// ServiceInverse builds the journal inverse that restores one unit's
// enablement and activity. It mirrors snapshot_service's journal line.
//
// Args: unit is the unit name; enabled and active are the observed
// is-enabled/is-active verdicts.
//
// Returns: the inverse shell snippet, or an error naming the invalid input.
func ServiceInverse(unit, enabled, active string) (string, error) {
	if !unitPattern.MatchString(unit) {
		return "", fmt.Errorf("tune: service inverse: invalid unit %q", unit)
	}
	if !isServiceEnabled(enabled) {
		return "", fmt.Errorf("tune: service inverse: invalid enabled state %q for %q", enabled, unit)
	}
	if !isServiceActive(active) {
		return "", fmt.Errorf("tune: service inverse: invalid active state %q for %q", active, unit)
	}
	return "restore_service " + shellQuote(unit) + " " + shellQuote(enabled) + " " + shellQuote(active), nil
}

// LiveSysctlInverse builds the journal inverse that restores observed live
// sysctl values. It mirrors the original shell tool's snapshot_sysctls
// journal string; every key and value is allowlisted before quoting, so the
// concatenated snippet cannot inject commands.
//
// Args: values are the observed key/value pairs in journal order.
//
// Returns: the inverse shell snippet (empty for no values), or an error
// naming the first invalid key or value.
func LiveSysctlInverse(values []LiveValue) (string, error) {
	seen := make(map[string]bool, len(values))
	var b strings.Builder
	for _, v := range values {
		if !sysctlLiveKeySet[v.Key] {
			return "", fmt.Errorf("tune: live sysctl inverse: unknown key %q", v.Key)
		}
		if seen[v.Key] {
			return "", fmt.Errorf("tune: live sysctl inverse: duplicate key %q", v.Key)
		}
		seen[v.Key] = true
		if !isSysctlValue(v.Value) {
			return "", fmt.Errorf("tune: live sysctl inverse: invalid value %q for %q", v.Value, v.Key)
		}
		b.WriteString("sudo sysctl -w ")
		b.WriteString(v.Key)
		b.WriteString("=")
		b.WriteString(shellQuote(v.Value))
		b.WriteString(" > /dev/null; ")
	}
	return b.String(), nil
}

// isSysctlValue reports whether value is safe inside single quotes: no
// quote, newline or shell metacharacter, and no stray surrounding space.
func isSysctlValue(v string) bool {
	if v == "" || strings.TrimSpace(v) != v {
		return false
	}
	for _, r := range v {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == ' ', r == '_', r == '.', r == '-', r == '+':
		default:
			return false
		}
	}
	return true
}

// GPUDeviceRestoreArgs returns the nvidia-smi argv fragment that restores
// one GPU's persistence mode while journaling GPU state. The executor runs
// the query, journals one fragment per observed device, then applies the
// unit that re-enables persistence at boot.
//
// Args: index is the GPU index; mode is the observed Enabled/Disabled text.
//
// Returns: the argv fragment, or an error naming the invalid input.
func GPUDeviceRestoreArgs(index, mode string) ([]string, error) {
	if !gpuIndexPattern.MatchString(index) {
		return nil, fmt.Errorf("tune: gpu device restore: invalid index %q", index)
	}
	flag := ""
	switch mode {
	case "Enabled":
		flag = "1"
	case "Disabled":
		flag = "0"
	default:
		return nil, fmt.Errorf("tune: gpu device restore: invalid mode %q", mode)
	}
	return []string{"-i", index, "-pm", flag}, nil
}

// GovernorRestoreInverse builds the journal inverse that restores one CPU
// governor file. It mirrors the original shell tool's restore_governor
// journal line; only canonical governor paths and simple governor names
// pass, so the shell string cannot inject.
//
// Args: governorPath is the resolved scaling_governor path; previous is the
// observed governor name.
//
// Returns: the inverse shell snippet, or an error naming the invalid input.
func GovernorRestoreInverse(governorPath, previous string) (string, error) {
	if !governorPathPattern.MatchString(governorPath) {
		return "", fmt.Errorf("tune: governor restore: invalid governor path %q", governorPath)
	}
	if !governorPrevPattern.MatchString(previous) {
		return "", fmt.Errorf("tune: governor restore: invalid governor %q for %q", previous, governorPath)
	}
	return "restore_governor " + shellQuote(governorPath) + " " + shellQuote(previous), nil
}

// RemountInverseOptions derives the journaled mount options that clear the
// noatime requested by tune-fstab. The original shell tool records the live
// options verbatim, appending strictatime when relatime is absent (findmnt
// omits strictatime; requesting it explicitly clears noatime on rollback).
//
// Args: mountOptions is the live root mount options string.
//
// Returns: the rollback options, or an error naming the invalid options.
func RemountInverseOptions(mountOptions string) (string, error) {
	if err := validateMountOptions(mountOptions); err != nil {
		return "", err
	}
	current := mountOptions
	if !hasToken(current, "relatime") {
		current += ",strictatime"
	}
	return current, nil
}

// validateMountOptions rejects mount option strings that could smuggle shell
// syntax into journaled or executed argv. Options are a comma-separated
// token list without whitespace, so anything else is refused.
func validateMountOptions(mountOptions string) error {
	if mountOptions == "" {
		return fmt.Errorf("tune: tune-fstab: invalid mount options %q", mountOptions)
	}
	if strings.ContainsAny(mountOptions, " \t\n\r'\"`$\\;|&<>*?()[]{}!#~^") {
		return fmt.Errorf("tune: tune-fstab: invalid mount options %q", mountOptions)
	}
	if strings.HasPrefix(mountOptions, ",") || strings.HasSuffix(mountOptions, ",") || strings.Contains(mountOptions, ",,") {
		return fmt.Errorf("tune: tune-fstab: invalid mount options %q", mountOptions)
	}
	return nil
}

// hasToken reports whether the comma-separated list carries the exact token.
func hasToken(list, token string) bool {
	for _, part := range strings.Split(list, ",") {
		if part == token {
			return true
		}
	}
	return false
}

// liveKeys copies keys into LiveKeyReq values so plans never alias the
// module-level slices.
func liveKeys(keys []string) []LiveKeyReq {
	out := make([]LiveKeyReq, 0, len(keys))
	for _, k := range keys {
		out = append(out, LiveKeyReq{Key: k})
	}
	return out
}

// TuneSysctl returns the tune-sysctl plan: socket-buffer and queue settings
// for the fabric links. The executor captures the live keys, snapshots the
// fragment, publishes it, then loads it with sysctl -p.
func TuneSysctl() TunePlan {
	return TunePlan{
		Command:   "tune-sysctl",
		Requires:  []string{"sysctl"},
		Snapshots: []SnapshotReq{{Path: sysctl.SysctlConfPath, Root: true}},
		LiveKeys:  liveKeys(sysctlLiveKeys),
		Writes:    []WriteReq{{Path: sysctl.SysctlConfPath, Content: sysctl.Conf(), Mode: 0o644}},
		Execs: []ExecReq{
			{Command: "sysctl", Args: []string{"-p", sysctl.SysctlConfPath}, Verify: true},
		},
	}
}

// TuneLimits returns the tune-limits plan: pinned-memory and
// file-descriptor headroom for RDMA. It applies on the next login, so the
// plan carries no apply step.
func TuneLimits() TunePlan {
	return TunePlan{
		Command:   "tune-limits",
		Snapshots: []SnapshotReq{{Path: sysctl.LimitsConfPath, Root: true}},
		Writes:    []WriteReq{{Path: sysctl.LimitsConfPath, Content: sysctl.LimitsConf(), Mode: 0o644}},
	}
}

// TuneGPU returns the tune-gpu plan: the GPU persistence unit reapplies
// persistence mode at every boot. The executor runs the pre-query, journals
// one GPUDeviceRestoreArgs inverse per observed device, snapshots the unit
// and its service state, publishes, then daemon-reloads, enables, restarts
// and verifies with the post-query.
func TuneGPU() TunePlan {
	query := []string{"--query-gpu=index,persistence_mode", "--format=csv,noheader"}
	return TunePlan{
		Command:   "tune-gpu",
		Requires:  []string{"nvidia-smi"},
		Snapshots: []SnapshotReq{{Path: sysctl.GPUPersistenceUnitPath, Root: true}},
		Services:  []ServiceReq{{Unit: "spark-gpu-persistence.service"}},
		PreExecs: []ExecReq{
			{Command: "nvidia-smi", Args: append([]string(nil), query...), Verify: true},
		},
		Writes: []WriteReq{{Path: sysctl.GPUPersistenceUnitPath, Content: sysctl.GPUPersistenceUnit(), Mode: 0o644}},
		Execs: []ExecReq{
			{Command: "systemctl", Args: []string{"daemon-reload"}},
			{Command: "systemctl", Args: []string{"enable", "spark-gpu-persistence.service"}},
			{Command: "systemctl", Args: []string{"restart", "spark-gpu-persistence.service"}},
			{Command: "nvidia-smi", Args: append([]string(nil), query...), Verify: true},
		},
	}
}

// TuneOOM returns the tune-oom plan: earlyoom unified-memory protection
// replacing systemd-oomd. Args: earlyoomPresent reports whether the earlyoom
// binary is already installed; when absent the PreExecs carry the apt index
// refresh (failure-tolerant, as in the original) and the package install,
// and Requires names apt-get.
func TuneOOM(earlyoomPresent bool) TunePlan {
	requires := []string{"systemctl"}
	pre := []ExecReq{
		{Command: "mkdir", Args: []string{"-p", EarlyoomDropInDir}},
	}
	if !earlyoomPresent {
		requires = append(requires, "apt-get")
		pre = append(pre,
			ExecReq{Command: "apt-get", Args: []string{"update", "-qq"}, Optional: true},
			ExecReq{Command: "apt-get", Args: []string{"install", "-y", "-qq", "earlyoom"}, Env: map[string]string{"DEBIAN_FRONTEND": "noninteractive"}},
		)
	}
	return TunePlan{
		Command:  "tune-oom",
		Requires: requires,
		Snapshots: []SnapshotReq{
			{Path: sysctl.EarlyoomDefaultPath, Root: true},
			{Path: EarlyoomDropInDir, Root: true},
			{Path: sysctl.EarlyoomOverridePath, Root: true},
		},
		Services: []ServiceReq{
			{Unit: "earlyoom.service"},
			{Unit: "systemd-oomd.service"},
			{Unit: "systemd-oomd.socket"},
		},
		PreExecs: pre,
		Writes: []WriteReq{
			{Path: sysctl.EarlyoomDefaultPath, Content: sysctl.EarlyoomDefault(), Mode: 0o644},
			{Path: sysctl.EarlyoomOverridePath, Content: sysctl.EarlyoomOverride(), Mode: 0o644},
		},
		Execs: []ExecReq{
			{Command: "systemctl", Args: []string{"daemon-reload"}},
			{Command: "systemctl", Args: []string{"enable", "earlyoom"}},
			{Command: "systemctl", Args: []string{"restart", "earlyoom"}},
			{Command: "systemctl", Args: []string{"is-active", "--quiet", "earlyoom"}, Verify: true},
		},
	}
}

// TuneSwap returns the tune-swap plan: reduced swapping and faster cache
// reclaim, loaded live and persisted via the sysctl fragment.
func TuneSwap() TunePlan {
	return TunePlan{
		Command:   "tune-swap",
		Requires:  []string{"sysctl"},
		Snapshots: []SnapshotReq{{Path: sysctl.SwapConfPath, Root: true}},
		LiveKeys:  liveKeys(swapLiveKeys),
		Writes:    []WriteReq{{Path: sysctl.SwapConfPath, Content: sysctl.SwapConf(), Mode: 0o644}},
		Execs: []ExecReq{
			{Command: "sysctl", Args: []string{"-p", sysctl.SwapConfPath}, Verify: true},
		},
	}
}

// TuneCPU returns the tune-cpu plan: the performance-governor unit sets
// every cpufreq governor at boot. The executor globs GovernorGlob, journals
// one GovernorRestoreInverse per observed file, snapshots the unit and its
// service state, publishes, then daemon-reloads, enables, restarts and
// verifies each governor reads back performance.
func TuneCPU() TunePlan {
	return TunePlan{
		Command:   "tune-cpu",
		Requires:  []string{"systemctl"},
		Snapshots: []SnapshotReq{{Path: sysctl.CPUPerformanceUnitPath, Root: true}},
		Services:  []ServiceReq{{Unit: "spark-cpu-performance.service"}},
		Writes:    []WriteReq{{Path: sysctl.CPUPerformanceUnitPath, Content: sysctl.CPUPerformanceUnit(), Mode: 0o644}},
		Execs: []ExecReq{
			{Command: "systemctl", Args: []string{"daemon-reload"}},
			{Command: "systemctl", Args: []string{"enable", "spark-cpu-performance.service"}},
			{Command: "systemctl", Args: []string{"restart", "spark-cpu-performance.service"}},
		},
	}
}

// RoCEPlan returns the roce-ipv4-only plan for the selected rows: IPv6
// disabled on the RoCE fabrics, with the rendered policy file carrying the
// rollback metadata. The executor snapshots the policy file, journals each
// device live key, publishes the file, then writes 1 and reads back each
// device in row order.
//
// Args: rows are the selected devices in row order.
//
// Returns: the plan, or an error naming the invalid row set.
func RoCEPlan(rows []sysctl.RoCEIPv4Row) (TunePlan, error) {
	if len(rows) == 0 {
		return TunePlan{}, fmt.Errorf("tune: roce-ipv4-only: no RoCE devices selected")
	}
	content, err := sysctl.RoCEIPv4Conf(rows)
	if err != nil {
		return TunePlan{}, fmt.Errorf("tune: roce-ipv4-only: %w", err)
	}
	live := make([]LiveKeyReq, 0, len(rows))
	execs := make([]ExecReq, 0, 2*len(rows))
	for _, row := range rows {
		key := "net/ipv6/conf/" + row.Name + "/disable_ipv6"
		live = append(live, LiveKeyReq{Key: key})
		execs = append(execs,
			ExecReq{Command: "sysctl", Args: []string{"-q", "-w", key + "=1"}},
			ExecReq{Command: "sysctl", Args: []string{"-n", key}, Verify: true},
		)
	}
	return TunePlan{
		Command:   "roce-ipv4-only",
		Requires:  []string{"sysctl"},
		Snapshots: []SnapshotReq{{Path: sysctl.RoCEIPv4ConfPath, Root: true}},
		LiveKeys:  live,
		Writes:    []WriteReq{{Path: sysctl.RoCEIPv4ConfPath, Content: content, Mode: 0o644}},
		Execs:     execs,
	}, nil
}

// DockerPlan returns the tune-docker plan: the merged daemon.json with
// logging, ulimit and runtime defaults. Args: existing is the current
// daemon.json bytes (nil or empty for a missing file). The merge itself is
// pure Go, so python3 is not required; docker is.
//
// Returns: the plan, or an error naming the malformed configuration.
//
// The write validates staged bytes with dockerd --validate before publishing
// when dockerd supports it, then restarts docker to apply.
func DockerPlan(existing []byte) (TunePlan, error) {
	merged, err := sysctl.DockerDaemonJSON(existing)
	if err != nil {
		return TunePlan{}, fmt.Errorf("tune: tune-docker: %w", err)
	}
	return TunePlan{
		Command:   "tune-docker",
		Requires:  []string{"docker"},
		Snapshots: []SnapshotReq{{Path: sysctl.DockerDaemonPath, Root: true}},
		Services:  []ServiceReq{{Unit: "docker"}},
		Writes: []WriteReq{
			{Path: sysctl.DockerDaemonPath, Content: merged, Mode: 0o644, PublishCheck: PublishCheckDockerdValidate},
		},
		Execs: []ExecReq{
			{Command: "systemctl", Args: []string{"restart", "docker"}, Verify: true},
		},
	}, nil
}

// FstabPlan returns the tune-fstab plan: noatime on the root filesystem and
// the live mount. Args: existing is the current fstab bytes; mountOptions
// is the live root mount options string from findmnt.
//
// Returns: the plan, or an error naming the invalid input. When noatime is
// already persistent and live the plan is NoOp with no writes or execs.
// The executor journals the remount inverse (RemountInverseOptions) before
// any remount and validates staged bytes with findmnt --verify before
// publishing.
func FstabPlan(existing string, mountOptions string) (TunePlan, error) {
	if err := validateMountOptions(mountOptions); err != nil {
		return TunePlan{}, err
	}
	rewritten, err := sysctl.FstabNoatime(existing)
	if err != nil {
		return TunePlan{}, fmt.Errorf("tune: tune-fstab: %w", err)
	}
	persistent := rewritten == existing
	live := hasToken(mountOptions, "noatime")
	plan := TunePlan{
		Command:   "tune-fstab",
		Requires:  []string{"mount", "findmnt"},
		Snapshots: []SnapshotReq{{Path: FstabPath, Root: true}},
	}
	if !persistent {
		plan.Snapshots = append(plan.Snapshots, SnapshotReq{Path: FstabBackupPath, Root: true})
		plan.Writes = []WriteReq{
			{Path: FstabPath, Content: []byte(rewritten), Mode: 0o644, PublishCheck: PublishCheckFindmntVerify},
		}
	}
	if !live {
		opts := "remount," + mountOptions + ",noatime"
		plan.Execs = []ExecReq{
			{Command: "mount", Args: []string{"-o", opts, "/"}, Verify: true},
		}
	}
	if persistent && live {
		plan.NoOp = true
	}
	return plan, nil
}

// isLiveKey reports whether key is a captureable live key: one of the
// sysctl/swap keys or a per-device RoCE disable_ipv6 key.
func isLiveKey(key string) bool {
	if sysctlLiveKeySet[key] {
		return true
	}
	if !roceKeyPattern.MatchString(key) {
		return false
	}
	name := strings.TrimPrefix(strings.TrimSuffix(key, "/disable_ipv6"), "net/ipv6/conf/")
	return name != "all" && name != "default" && name != "lo"
}

// Validate checks a plan for malformed or unsafe data before an executor
// acts on it. Every builder's output passes; hand-assembled plans must, too.
//
// Returns: nil when the plan is safe to bind, or an error naming the first
// invalid field.
func (p TunePlan) Validate() error {
	if !tuneCommands[p.Command] {
		return fmt.Errorf("tune: validate plan: unknown command %q", p.Command)
	}
	seenRequires := make(map[string]bool, len(p.Requires))
	for _, r := range p.Requires {
		if !requirePattern.MatchString(r) {
			return fmt.Errorf("tune: validate plan %q: invalid requirement %q", p.Command, r)
		}
		if seenRequires[r] {
			return fmt.Errorf("tune: validate plan %q: duplicate requirement %q", p.Command, r)
		}
		seenRequires[r] = true
	}
	seenSnapshots := make(map[string]bool, len(p.Snapshots))
	for _, s := range p.Snapshots {
		if !isTunePath(s.Path) {
			return fmt.Errorf("tune: validate plan %q: snapshot path %q is not a tune path", p.Command, s.Path)
		}
		if seenSnapshots[s.Path] {
			return fmt.Errorf("tune: validate plan %q: duplicate snapshot %q", p.Command, s.Path)
		}
		seenSnapshots[s.Path] = true
	}
	for _, svc := range p.Services {
		if !unitPattern.MatchString(svc.Unit) {
			return fmt.Errorf("tune: validate plan %q: invalid unit %q", p.Command, svc.Unit)
		}
	}
	seenLive := make(map[string]bool, len(p.LiveKeys))
	for _, k := range p.LiveKeys {
		if !isLiveKey(k.Key) {
			return fmt.Errorf("tune: validate plan %q: invalid live key %q", p.Command, k.Key)
		}
		if seenLive[k.Key] {
			return fmt.Errorf("tune: validate plan %q: duplicate live key %q", p.Command, k.Key)
		}
		seenLive[k.Key] = true
	}
	if p.NoOp && (len(p.Writes) != 0 || len(p.PreExecs) != 0 || len(p.Execs) != 0) {
		return fmt.Errorf("tune: validate plan %q: no-op plan carries writes or execs", p.Command)
	}
	for _, w := range p.Writes {
		if !isTunePath(w.Path) {
			return fmt.Errorf("tune: validate plan %q: write path %q is not a tune path", p.Command, w.Path)
		}
		if w.Mode != 0o644 {
			return fmt.Errorf("tune: validate plan %q: write %q has mode %o, want 644", p.Command, w.Path, w.Mode)
		}
		if len(w.Content) == 0 {
			return fmt.Errorf("tune: validate plan %q: write %q has empty content", p.Command, w.Path)
		}
		if w.PublishCheck != "" && w.PublishCheck != PublishCheckDockerdValidate && w.PublishCheck != PublishCheckFindmntVerify {
			return fmt.Errorf("tune: validate plan %q: write %q has unknown publish check %q", p.Command, w.Path, w.PublishCheck)
		}
	}
	for _, e := range append(append([]ExecReq(nil), p.PreExecs...), p.Execs...) {
		if !requireCommands[e.Command] {
			return fmt.Errorf("tune: validate plan %q: unknown command %q", p.Command, e.Command)
		}
		for _, a := range e.Args {
			if strings.ContainsAny(a, "\n\r\x00") {
				return fmt.Errorf("tune: validate plan %q: arg for %q contains newline", p.Command, e.Command)
			}
		}
		for k, v := range e.Env {
			if k == "" || strings.ContainsAny(k, "\n\r\x00=") || strings.ContainsAny(v, "\n\r\x00") {
				return fmt.Errorf("tune: validate plan %q: invalid env for %q", p.Command, e.Command)
			}
		}
	}
	return nil
}


