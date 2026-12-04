package tune

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/deps"
	"github.com/beardedeagle/dgx/internal/sysctl"
)

var wantDGXWithMlnx = []string{
	"python3", "openssh-client", "openssh-server", "netplan.io", "iproute2",
	"iputils-ping", "netcat-openbsd", "ethtool", "iperf3", "fio",
	"openssl", "build-essential", "git", "libopenmpi-dev", "openmpi-bin",
	"libibverbs-dev", "librdmacm-dev", "nvidia-mlnx-tools",
}

var wantDGXWithoutMlnx = []string{
	"python3", "openssh-client", "openssh-server", "netplan.io", "iproute2",
	"iputils-ping", "netcat-openbsd", "ethtool", "iperf3", "fio",
	"openssl", "build-essential", "git", "libopenmpi-dev", "openmpi-bin",
	"libibverbs-dev", "librdmacm-dev",
}

var wantNonDGX = []string{
	"python3", "openssh-client", "openssh-server", "netplan.io", "iproute2",
	"iputils-ping", "netcat-openbsd", "ethtool", "iperf3", "fio",
	"openssl", "build-essential", "git", "libopenmpi-dev", "openmpi-bin",
}

func allInstalled(set []string) map[string]bool {
	m := make(map[string]bool, len(set))
	for _, p := range set {
		m[p] = true
	}
	return m
}

func TestUpdateArgvExact(t *testing.T) {
	want := []string{"apt-get", "update", "--error-on=any"}
	if got := UpdateArgv(); !slices.Equal(got, want) {
		t.Errorf("UpdateArgv() = %v, want %v", got, want)
	}
	first := UpdateArgv()
	first[0] = "mutated"
	if got := UpdateArgv(); !slices.Equal(got, want) {
		t.Errorf("UpdateArgv() aliases for reuse: %v", got)
	}
}

func TestInstallArgvExact(t *testing.T) {
	missing := []string{"ethtool", "fio"}
	got, err := InstallArgv(missing)
	if err != nil {
		t.Fatalf("InstallArgv: %v", err)
	}
	want := []string{"apt-get", "install", "-y", "--no-install-recommends", "--no-remove", "ethtool", "fio"}
	if !slices.Equal(got, want) {
		t.Errorf("InstallArgv() = %v, want %v", got, want)
	}
	missing[0] = "mutated"
	if !slices.Equal(got, want) {
		t.Errorf("InstallArgv() aliases input: %v", got)
	}
}

func TestInstallArgvValidation(t *testing.T) {
	for _, missing := range [][]string{nil, {}, {""}, {"ethtool fio"}, {"../evil"}, {"ethtool;rm"}, {"ethtool\nfio"}, {"ethtool", "ethtool"}, {"a/b"}} {
		if _, err := InstallArgv(missing); err == nil {
			t.Errorf("InstallArgv(%q) = nil error, want rejection", missing)
		} else if !strings.HasPrefix(err.Error(), "tune: ") {
			t.Errorf("InstallArgv(%q) error = %q, want tune: prefix", missing, err.Error())
		}
	}
	got, err := InstallArgv([]string{"libopenmpi-dev", "nvidia-mlnx-tools", "netplan.io"})
	if err != nil {
		t.Fatalf("InstallArgv(valid): %v", err)
	}
	if len(got) != 8 {
		t.Errorf("InstallArgv(valid) len = %d, want 8", len(got))
	}
}

func TestCheckInstallDepsTools(t *testing.T) {
	if err := CheckInstallDepsTools(true, true); err != nil {
		t.Fatalf("CheckInstallDepsTools(both) = %v, want nil", err)
	}
	for _, tc := range [][2]bool{{false, true}, {true, false}, {false, false}} {
		err := CheckInstallDepsTools(tc[0], tc[1])
		if err == nil {
			t.Errorf("CheckInstallDepsTools(%v,%v) = nil error, want rejection", tc[0], tc[1])
			continue
		}
		if !strings.Contains(err.Error(), "install-deps requires APT and dpkg.") {
			t.Errorf("CheckInstallDepsTools error = %q, want die text", err.Error())
		}
		if !strings.HasPrefix(err.Error(), "tune: ") {
			t.Errorf("CheckInstallDepsTools error = %q, want tune: prefix", err.Error())
		}
	}
}

func TestCheckInstallDepsArgs(t *testing.T) {
	if err := CheckInstallDepsArgs(nil); err != nil {
		t.Errorf("CheckInstallDepsArgs(nil) = %v, want nil", err)
	}
	err := CheckInstallDepsArgs([]string{"extra"})
	if err == nil {
		t.Fatalf("CheckInstallDepsArgs(extra) = nil error, want rejection")
	}
	if !strings.Contains(err.Error(), "usage: install-deps (installs packages on this host)") {
		t.Errorf("CheckInstallDepsArgs error = %q, want usage text", err.Error())
	}
	if !strings.HasPrefix(err.Error(), "tune: ") {
		t.Errorf("CheckInstallDepsArgs error = %q, want tune: prefix", err.Error())
	}
}

func TestPlanInstallDepsConditioning(t *testing.T) {
	cases := []struct {
		name string
		host deps.Host
		want []string
	}{
		{"DGX without ibdev2netdev", deps.Host{DGX: true, Ibdev2netdev: false}, wantDGXWithMlnx},
		{"DGX with ibdev2netdev", deps.Host{DGX: true, Ibdev2netdev: true}, wantDGXWithoutMlnx},
		{"Non-DGX ignores ibdev2netdev false", deps.Host{DGX: false, Ibdev2netdev: false}, wantNonDGX},
		{"Non-DGX ignores ibdev2netdev true", deps.Host{DGX: false, Ibdev2netdev: true}, wantNonDGX},
	}
	for _, tc := range cases {
		plan, err := PlanInstallDeps(tc.host, nil, true, true)
		if err != nil {
			t.Errorf("%s: PlanInstallDeps = %v, want nil", tc.name, err)
			continue
		}
		if !slices.Equal(plan.Missing, tc.want) {
			t.Errorf("%s: Missing = %v, want %v", tc.name, plan.Missing, tc.want)
		}
		if !slices.Equal(plan.Update, []string{"apt-get", "update", "--error-on=any"}) {
			t.Errorf("%s: Update = %v", tc.name, plan.Update)
		}
		wantInstall := append([]string{"apt-get", "install", "-y", "--no-install-recommends", "--no-remove"}, tc.want...)
		if !slices.Equal(plan.Install, wantInstall) {
			t.Errorf("%s: Install = %v, want %v", tc.name, plan.Install, wantInstall)
		}
		if !slices.Equal([]string{plan.InstallEnv["DEBIAN_FRONTEND"]}, []string{"noninteractive"}) {
			t.Errorf("%s: InstallEnv = %v", tc.name, plan.InstallEnv)
		}
	}
}

func TestPlanInstallDepsNoWorkAndOrder(t *testing.T) {
	installed := allInstalled(wantDGXWithMlnx)
	delete(installed, "ethtool")
	delete(installed, "nvidia-mlnx-tools")
	plan, err := PlanInstallDeps(deps.Host{DGX: true, Ibdev2netdev: false}, installed, true, true)
	if err != nil {
		t.Fatalf("PlanInstallDeps: %v", err)
	}
	if !slices.Equal(plan.Missing, []string{"ethtool", "nvidia-mlnx-tools"}) {
		t.Errorf("Missing = %v, want [ethtool nvidia-mlnx-tools]", plan.Missing)
	}
	installed = allInstalled(wantDGXWithMlnx)
	plan, err = PlanInstallDeps(deps.Host{DGX: true, Ibdev2netdev: false}, installed, true, true)
	if err != nil {
		t.Fatalf("PlanInstallDeps(none missing): %v", err)
	}
	if len(plan.Missing) != 0 || plan.Update != nil || plan.Install != nil || plan.InstallEnv != nil {
		t.Errorf("none-missing plan = %+v, want empty", plan)
	}
}

func TestPlanInstallDepsToolPrecondition(t *testing.T) {
	_, err := PlanInstallDeps(deps.Host{DGX: false}, nil, false, true)
	if err == nil {
		t.Fatalf("PlanInstallDeps(no apt-get) = nil error, want rejection")
	}
	if !strings.Contains(err.Error(), "install-deps requires APT and dpkg.") {
		t.Errorf("error = %q, want die text", err.Error())
	}
}

func checkWrite(t *testing.T, w WriteReq, path string, content []byte) {
	t.Helper()
	if w.Path != path {
		t.Errorf("write path = %q, want %q", w.Path, path)
	}
	if !bytes.Equal(w.Content, content) {
		t.Errorf("write %q content mismatch", path)
	}
	if w.Mode != 0o644 {
		t.Errorf("write %q mode = %o, want 644", path, w.Mode)
	}
}

func TestStaticPlansExact(t *testing.T) {
	plan := PlanSysctl()
	if plan.Command != "tune-sysctl" {
		t.Errorf("Command = %q, want tune-sysctl", plan.Command)
	}
	if !slices.Equal(plan.Requires, []string{"sysctl"}) {
		t.Errorf("Requires = %v", plan.Requires)
	}
	if len(plan.Snapshots) != 1 || plan.Snapshots[0] != (SnapshotReq{Path: sysctl.SysctlConfPath, Root: true}) {
		t.Errorf("Snapshots = %+v", plan.Snapshots)
	}
	wantLive := []string{"net.core.rmem_max", "net.core.wmem_max", "net.ipv4.tcp_rmem", "net.ipv4.tcp_wmem", "net.core.netdev_max_backlog", "net.core.default_qdisc", "vm.swappiness", "vm.vfs_cache_pressure"}
	var gotLive []string
	for _, k := range plan.LiveKeys {
		gotLive = append(gotLive, k.Key)
	}
	if !slices.Equal(gotLive, wantLive) {
		t.Errorf("LiveKeys = %v, want %v", gotLive, wantLive)
	}
	if len(plan.Writes) != 1 {
		t.Fatalf("Writes = %+v", plan.Writes)
	}
	checkWrite(t, plan.Writes[0], sysctl.SysctlConfPath, sysctl.Conf())
	if len(plan.Execs) != 1 || plan.Execs[0].Command != "sysctl" || !slices.Equal(plan.Execs[0].Args, []string{"-p", sysctl.SysctlConfPath}) || !plan.Execs[0].Verify {
		t.Errorf("Execs = %+v", plan.Execs)
	}
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate: %v", err)
	}

	plan = PlanLimits()
	if plan.Command != "tune-limits" || len(plan.Writes) != 1 || len(plan.Execs) != 0 {
		t.Errorf("limits plan = %+v", plan)
	}
	checkWrite(t, plan.Writes[0], sysctl.LimitsConfPath, sysctl.LimitsConf())
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate limits: %v", err)
	}

	plan = PlanSwap()
	if plan.Command != "tune-swap" {
		t.Errorf("swap command = %q", plan.Command)
	}
	if len(plan.LiveKeys) != 2 || plan.LiveKeys[0].Key != "vm.swappiness" || plan.LiveKeys[1].Key != "vm.vfs_cache_pressure" {
		t.Errorf("swap live = %+v", plan.LiveKeys)
	}
	checkWrite(t, plan.Writes[0], sysctl.SwapConfPath, sysctl.SwapConf())
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate swap: %v", err)
	}

	plan = PlanCPU()
	if plan.Command != "tune-cpu" || len(plan.Services) != 1 || plan.Services[0].Unit != "spark-cpu-performance.service" {
		t.Errorf("cpu plan = %+v", plan)
	}
	checkWrite(t, plan.Writes[0], sysctl.CPUPerformanceUnitPath, sysctl.CPUPerformanceUnit())
	if len(plan.Execs) != 3 {
		t.Errorf("cpu execs = %+v", plan.Execs)
	}
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate cpu: %v", err)
	}
}

func TestPlanSysctlBytesLiteral(t *testing.T) {
	want := []byte("# dgx --tune-sysctl: buffers/queues for 200GbE direct links\n" +
		"net.core.rmem_max = 536870912\n" +
		"net.core.wmem_max = 536870912\n" +
		"net.ipv4.tcp_rmem = 4096 87380 536870912\n" +
		"net.ipv4.tcp_wmem = 4096 65536 536870912\n" +
		"net.core.netdev_max_backlog = 250000\n" +
		"net.core.default_qdisc = fq\n")
	got := PlanSysctl().Writes[0].Content
	if !bytes.Equal(got, want) {
		t.Errorf("sysctl bytes mismatch\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestPlanGPUExact(t *testing.T) {
	plan := PlanGPU()
	if plan.Command != "tune-gpu" || !slices.Equal(plan.Requires, []string{"nvidia-smi"}) {
		t.Errorf("gpu plan = %+v", plan)
	}
	if len(plan.Services) != 1 || plan.Services[0].Unit != "spark-gpu-persistence.service" {
		t.Errorf("gpu services = %+v", plan.Services)
	}
	query := []string{"--query-gpu=index,persistence_mode", "--format=csv,noheader"}
	if len(plan.PreExecs) != 1 || plan.PreExecs[0].Command != "nvidia-smi" || !slices.Equal(plan.PreExecs[0].Args, query) || !plan.PreExecs[0].Verify {
		t.Errorf("gpu pre = %+v", plan.PreExecs)
	}
	checkWrite(t, plan.Writes[0], sysctl.GPUPersistenceUnitPath, sysctl.GPUPersistenceUnit())
	if len(plan.Execs) != 4 {
		t.Fatalf("gpu execs = %+v", plan.Execs)
	}
	if !slices.Equal(plan.Execs[0].Args, []string{"daemon-reload"}) {
		t.Errorf("gpu exec0 = %+v", plan.Execs[0])
	}
	if !slices.Equal(plan.Execs[1].Args, []string{"enable", "spark-gpu-persistence.service"}) {
		t.Errorf("gpu exec1 = %+v", plan.Execs[1])
	}
	if !slices.Equal(plan.Execs[2].Args, []string{"restart", "spark-gpu-persistence.service"}) {
		t.Errorf("gpu exec2 = %+v", plan.Execs[2])
	}
	if plan.Execs[3].Command != "nvidia-smi" || !slices.Equal(plan.Execs[3].Args, query) || !plan.Execs[3].Verify {
		t.Errorf("gpu exec3 = %+v", plan.Execs[3])
	}
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate: %v", err)
	}
}

func TestPlanOOMBothBranches(t *testing.T) {
	present := PlanOOM(true)
	if present.Command != "tune-oom" || !slices.Equal(present.Requires, []string{"systemctl"}) {
		t.Errorf("oom present req = %+v", present.Requires)
	}
	if len(present.PreExecs) != 1 || present.PreExecs[0].Command != "mkdir" || !slices.Equal(present.PreExecs[0].Args, []string{"-p", EarlyoomDropInDir}) {
		t.Errorf("oom present pre = %+v", present.PreExecs)
	}
	if len(present.Writes) != 2 {
		t.Fatalf("oom writes = %+v", present.Writes)
	}
	checkWrite(t, present.Writes[0], sysctl.EarlyoomDefaultPath, sysctl.EarlyoomDefault())
	checkWrite(t, present.Writes[1], sysctl.EarlyoomOverridePath, sysctl.EarlyoomOverride())
	if len(present.Snapshots) != 3 {
		t.Errorf("oom snapshots = %+v", present.Snapshots)
	}
	if present.Execs[1].Command != "systemctl" {
		t.Errorf("oom exec1 = %+v", present.Execs)
	}
	if !slices.Equal(present.Execs[1].Args, []string{"enable", "earlyoom"}) {
		t.Errorf("oom enable = %+v", present.Execs[1])
	}
	if !slices.Equal(present.Execs[2].Args, []string{"restart", "earlyoom"}) {
		t.Errorf("oom restart = %+v", present.Execs[2])
	}
	if !slices.Equal(present.Execs[3].Args, []string{"is-active", "--quiet", "earlyoom"}) || !present.Execs[3].Verify {
		t.Errorf("oom verify = %+v", present.Execs[3])
	}
	if err := present.Validate(); err != nil {
		t.Errorf("Validate present: %v", err)
	}

	absent := PlanOOM(false)
	if !slices.Equal(absent.Requires, []string{"systemctl", "apt-get"}) {
		t.Errorf("oom absent req = %+v", absent.Requires)
	}
	if len(absent.PreExecs) != 3 {
		t.Fatalf("oom absent pre = %+v", absent.PreExecs)
	}
	if absent.PreExecs[1].Command != "apt-get" || !slices.Equal(absent.PreExecs[1].Args, []string{"update", "-qq"}) || !absent.PreExecs[1].Optional {
		t.Errorf("oom update = %+v", absent.PreExecs[1])
	}
	if absent.PreExecs[2].Command != "apt-get" || !slices.Equal(absent.PreExecs[2].Args, []string{"install", "-y", "-qq", "earlyoom"}) || absent.PreExecs[2].Env["DEBIAN_FRONTEND"] != "noninteractive" {
		t.Errorf("oom install = %+v", absent.PreExecs[2])
	}
	if err := absent.Validate(); err != nil {
		t.Errorf("Validate absent: %v", err)
	}
}

// Fstab fixtures: root line plus a non-root line.
const (
	fstabBase    = "/dev/sda1 / ext4 defaults,relatime 0 1\nproc /proc proc defaults 0 0\n"
	fstabNoatime = "/dev/sda1 / ext4 defaults,relatime,noatime 0 1\nproc /proc proc defaults 0 0\n"
)

func TestRoCEPlanExact(t *testing.T) {
	rows := []sysctl.RoCEIPv4Row{
		{Name: "mlx5_0", MAC: "aa:bb:cc:dd:ee:ff", Original: "0"},
		{Name: "mlx5_1", MAC: "00:11:22:33:44:55", Original: "1"},
	}
	plan, err := RoCEPlan(rows)
	if err != nil {
		t.Fatalf("RoCEPlan: %v", err)
	}
	if plan.Command != "roce-ipv4-only" || !slices.Equal(plan.Requires, []string{"sysctl"}) {
		t.Errorf("roce plan = %+v", plan)
	}
	wantContent, _ := sysctl.RoCEIPv4Conf(rows)
	checkWrite(t, plan.Writes[0], sysctl.RoCEIPv4ConfPath, wantContent)
	if len(plan.LiveKeys) != 2 || plan.LiveKeys[0].Key != "net/ipv6/conf/mlx5_0/disable_ipv6" {
		t.Errorf("roce live = %+v", plan.LiveKeys)
	}
	if len(plan.Execs) != 4 {
		t.Fatalf("roce execs = %+v", plan.Execs)
	}
	if !slices.Equal(plan.Execs[0].Args, []string{"-q", "-w", "net/ipv6/conf/mlx5_0/disable_ipv6=1"}) {
		t.Errorf("roce exec0 = %+v", plan.Execs[0])
	}
	if !slices.Equal(plan.Execs[1].Args, []string{"-n", "net/ipv6/conf/mlx5_0/disable_ipv6"}) || !plan.Execs[1].Verify {
		t.Errorf("roce exec1 = %+v", plan.Execs[1])
	}
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate: %v", err)
	}
}

func TestRoCEPlanRejections(t *testing.T) {
	if _, err := RoCEPlan(nil); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
		t.Errorf("RoCEPlan(nil) err = %v, want tune: rejection", err)
	}
	for _, rows := range [][]sysctl.RoCEIPv4Row{
		{{Name: "bad/name", MAC: "aa:bb:cc:dd:ee:ff", Original: "0"}},
		{{Name: "lo", MAC: "aa:bb:cc:dd:ee:ff", Original: "0"}},
		{
			{Name: "mlx5_0", MAC: "aa:bb:cc:dd:ee:ff", Original: "0"},
			{Name: "mlx5_0", MAC: "00:11:22:33:44:55", Original: "1"},
		},
	} {
		if _, err := RoCEPlan(rows); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
			t.Errorf("RoCEPlan(%+v) err = %v, want tune: rejection", rows, err)
		}
	}
}

func TestDockerPlanExact(t *testing.T) {
	plan, err := DockerPlan(nil)
	if err != nil {
		t.Fatalf("DockerPlan(nil): %v", err)
	}
	if plan.Command != "tune-docker" || !slices.Equal(plan.Requires, []string{"docker"}) {
		t.Errorf("docker plan = %+v", plan)
	}
	want, _ := MergeDockerDaemonJSON(nil)
	checkWrite(t, plan.Writes[0], sysctl.DockerDaemonPath, want)
	if plan.Writes[0].PublishCheck != PublishCheckDockerdValidate {
		t.Errorf("PublishCheck = %q", plan.Writes[0].PublishCheck)
	}
	if len(plan.Services) != 1 || plan.Services[0].Unit != "docker" {
		t.Errorf("docker services = %+v", plan.Services)
	}
	if len(plan.Execs) != 1 || !slices.Equal(plan.Execs[0].Args, []string{"restart", "docker"}) || !plan.Execs[0].Verify {
		t.Errorf("docker execs = %+v", plan.Execs)
	}
	var m map[string]any
	if err := json.Unmarshal(plan.Writes[0].Content, &m); err != nil {
		t.Fatalf("docker content not JSON: %v", err)
	}
	if m["log-driver"] != "json-file" {
		t.Errorf("log-driver = %v", m["log-driver"])
	}
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate: %v", err)
	}
}

func TestDockerPlanPreservesAndRejects(t *testing.T) {
	plan, err := DockerPlan([]byte(`{"debug": true, "live-restore": false}`))
	if err != nil {
		t.Fatalf("DockerPlan(existing): %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(plan.Writes[0].Content, &m); err != nil {
		t.Fatalf("docker content not JSON: %v", err)
	}
	if m["debug"] != true || m["live-restore"] != false {
		t.Errorf("preserved values lost: %v", m)
	}
	if _, err := DockerPlan([]byte(`[]`)); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
		t.Errorf("DockerPlan([]) err = %v, want tune: rejection", err)
	}
	if _, err := DockerPlan([]byte(`{bad`)); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
		t.Errorf("DockerPlan(bad) err = %v, want tune: rejection", err)
	}
	// A present-but-empty file is rejected, not treated as {}.
	if _, err := DockerPlan([]byte{}); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
		t.Errorf("DockerPlan(empty) err = %v, want tune: rejection", err)
	}
	if _, err := DockerPlan([]byte("  \n")); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
		t.Errorf("DockerPlan(blank) err = %v, want tune: rejection", err)
	}
}

func TestDockerMergeOrderedPrecision(t *testing.T) {
	// Key order follows the oracle (first-seen) and large integers keep
	// their exact decimal value.
	existing := []byte(`{"zeta": 12345678901234567890, "alpha": "keep", "log-driver": "json-file"}`)
	merged, err := MergeDockerDaemonJSON(existing)
	if err != nil {
		t.Fatalf("MergeDockerDaemonJSON: %v", err)
	}
	if !strings.Contains(string(merged), "12345678901234567890") {
		t.Errorf("large int lost precision:\n%s", merged)
	}
	iZeta := strings.Index(string(merged), `"zeta"`)
	iAlpha := strings.Index(string(merged), `"alpha"`)
	iDriver := strings.Index(string(merged), `"log-driver"`)
	iLive := strings.Index(string(merged), `"live-restore"`)
	if iZeta < 0 || iAlpha < 0 || iDriver < 0 || iLive < 0 {
		t.Fatalf("merged missing keys:\n%s", merged)
	}
	if iZeta >= iAlpha || iAlpha >= iDriver || iDriver >= iLive {
		t.Errorf("key order not first-seen: zeta=%d alpha=%d driver=%d live=%d\n%s", iZeta, iAlpha, iDriver, iLive, merged)
	}
	if _, err := MergeDockerDaemonJSON([]byte{}); err == nil {
		t.Error("MergeDockerDaemonJSON(empty) = nil error, want rejection")
	}
	if _, err := MergeDockerDaemonJSON(nil); err != nil {
		t.Errorf("MergeDockerDaemonJSON(nil) = %v, want {} seed", err)
	}
}

func TestLiveSysctlInverseTabs(t *testing.T) {
	// The kernel separates tcp_rmem/tcp_wmem tuples with tabs; the inverse
	// must accept them.
	values := []LiveValue{
		{Key: "net.ipv4.tcp_rmem", Value: "4096\t87380\t536870912"},
		{Key: "net.ipv4.tcp_wmem", Value: "4096  65536\t536870912"},
	}
	got, err := LiveSysctlInverse(values)
	if err != nil {
		t.Fatalf("LiveSysctlInverse(tabs): %v", err)
	}
	if !strings.Contains(got, "'4096\t87380\t536870912'") {
		t.Errorf("tab value not journaled verbatim: %q", got)
	}
	// Leading/trailing tab stays rejected (stray surrounding space).
	if _, err := LiveSysctlInverse([]LiveValue{{Key: "net.ipv4.tcp_rmem", Value: "\t4096"}}); err == nil {
		t.Error("leading-tab value accepted, want rejection")
	}
}

func TestGovernorRestoreInversePolicyN(t *testing.T) {
	// readlink -f resolves .../cpuN/cpufreq/scaling_governor to
	// .../cpuN/cpufreq/policyN/scaling_governor on the normal layout.
	for _, path := range []string{
		"/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
		"/sys/devices/system/cpu/cpu3/cpufreq/policy3/scaling_governor",
		"/sys/devices/system/cpu/cpu12/cpufreq/policy12/scaling_governor",
	} {
		if _, err := GovernorRestoreInverse(path, "powersave"); err != nil {
			t.Errorf("GovernorRestoreInverse(%q) = %v, want nil", path, err)
		}
	}
	for _, path := range []string{
		"/sys/devices/system/cpu/cpu0/cpufreq/policyX/scaling_governor",
		"/sys/devices/system/cpu/cpu0/scaling_governor",
		"/sys/devices/system/cpu/cpu0/cpufreq/policy0",
	} {
		if _, err := GovernorRestoreInverse(path, "powersave"); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
			t.Errorf("GovernorRestoreInverse(%q) err = %v, want tune: rejection", path, err)
		}
	}
}

func TestBaselinePathsAndPolicyState(t *testing.T) {
	paths, err := BaselinePaths(PolicyOOM)
	if err != nil {
		t.Fatalf("BaselinePaths(oom): %v", err)
	}
	if len(paths) != 3 || paths[1] != EarlyoomDropInDir {
		t.Errorf("oom paths = %v", paths)
	}
	paths, err = BaselinePaths(PolicySwap)
	if err != nil {
		t.Fatalf("BaselinePaths(swap): %v", err)
	}
	if len(paths) != 1 || paths[0] != sysctl.SwapConfPath {
		t.Errorf("swap paths = %v", paths)
	}
	if _, err := BaselinePaths("bogus"); err == nil {
		t.Error("BaselinePaths(bogus) = nil error, want rejection")
	}
	if _, err := FileBaselinePath(PolicyDocker); err != nil {
		t.Fatalf("FileBaselinePath(docker): %v", err)
	}
	if BaselineDir("/logs", PolicyOOM) != "/logs/baseline-oom" {
		t.Errorf("BaselineDir = %q", BaselineDir("/logs", PolicyOOM))
	}
	rendered, err := RenderPolicyState(PolicyOOM, []PolicyStateRow{
		{Key: "earlyoom.service", Enabled: "enabled", Active: "active"},
		{Key: "systemd-oomd.service", Enabled: "disabled", Active: "inactive"},
		{Key: "systemd-oomd.socket", Enabled: "not-found", Active: "unknown"},
	})
	if err != nil {
		t.Fatalf("RenderPolicyState: %v", err)
	}
	if err := ParsePolicyState(rendered, PolicyOOM); err != nil {
		t.Errorf("ParsePolicyState(round-trip): %v", err)
	}
	if err := ParsePolicyState([]byte("earlyoom.service bogus active\nsystemd-oomd.service disabled inactive\nsystemd-oomd.socket not-found unknown\n"), PolicyOOM); err == nil {
		t.Error("ParsePolicyState(bogus) = nil error, want rejection")
	}
	if err := ParsePolicyState([]byte("vm.swappiness 10\nvm.vfs_cache_pressure 150\n"), PolicySwap); err != nil {
		t.Errorf("ParsePolicyState(swap): %v", err)
	}
	if _, err := RenderPolicyState(PolicySwap, []PolicyStateRow{{Key: "vm.swappiness", Enabled: "10", Active: "x"}, {Key: "vm.vfs_cache_pressure", Enabled: "150"}}); err == nil {
		t.Error("RenderPolicyState(swap with active) = nil error, want rejection")
	}
}

func TestFstabPlanCombos(t *testing.T) {
	// Persistent + live: nothing to do.
	plan, err := FstabPlan(fstabNoatime, "rw,relatime,noatime")
	if err != nil {
		t.Fatalf("FstabPlan(no-op): %v", err)
	}
	if !plan.NoOp || len(plan.Writes) != 0 || len(plan.Execs) != 0 {
		t.Errorf("no-op plan = %+v, want NoOp with no writes/execs", plan)
	}
	if len(plan.Snapshots) != 1 || plan.Snapshots[0].Path != FstabPath {
		t.Errorf("no-op snapshots = %+v", plan.Snapshots)
	}
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate no-op: %v", err)
	}

	// Persistent + not live: remount only.
	plan, err = FstabPlan(fstabNoatime, "rw,relatime")
	if err != nil {
		t.Fatalf("FstabPlan(remount-only): %v", err)
	}
	if plan.NoOp || len(plan.Writes) != 0 || len(plan.Execs) != 1 {
		t.Errorf("remount-only plan = %+v", plan)
	}
	if plan.Execs[0].Command != "mount" || !slices.Equal(plan.Execs[0].Args, []string{"-o", "remount,rw,relatime,noatime", "/"}) || !plan.Execs[0].Verify {
		t.Errorf("remount exec = %+v", plan.Execs[0])
	}
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate remount-only: %v", err)
	}

	// Not persistent + live: write only.
	plan, err = FstabPlan(fstabBase, "rw,relatime,noatime")
	if err != nil {
		t.Fatalf("FstabPlan(write-only): %v", err)
	}
	if plan.NoOp || len(plan.Writes) != 1 || len(plan.Execs) != 0 {
		t.Errorf("write-only plan = %+v", plan)
	}
	if string(plan.Writes[0].Content) != fstabNoatime {
		t.Errorf("write content = %q, want %q", plan.Writes[0].Content, fstabNoatime)
	}
	if plan.Writes[0].PublishCheck != PublishCheckFindmntVerify {
		t.Errorf("PublishCheck = %q", plan.Writes[0].PublishCheck)
	}
	if len(plan.Snapshots) != 2 || plan.Snapshots[1].Path != FstabBackupPath {
		t.Errorf("write snapshots = %+v", plan.Snapshots)
	}
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate write-only: %v", err)
	}

	// Not persistent + not live: write + remount.
	plan, err = FstabPlan(fstabBase, "rw,relatime")
	if err != nil {
		t.Fatalf("FstabPlan(both): %v", err)
	}
	if plan.NoOp || len(plan.Writes) != 1 || len(plan.Execs) != 1 {
		t.Errorf("both plan = %+v", plan)
	}
	if err := plan.Validate(); err != nil {
		t.Errorf("Validate both: %v", err)
	}
}

func TestFstabPlanRejections(t *testing.T) {
	for _, mount := range []string{"", "rw relatime", "rw,relatime; rm", "rw,relatime\n", "rw,,relatime", ",rw"} {
		if _, err := FstabPlan(fstabBase, mount); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
			t.Errorf("FstabPlan(mount=%q) err = %v, want tune: rejection", mount, err)
		}
	}
	if _, err := FstabPlan("proc /proc proc defaults 0 0\n", "rw,relatime"); err == nil {
		t.Errorf("FstabPlan(no-root) = nil error, want rejection")
	}
}

func TestRemountInverseOptions(t *testing.T) {
	got, err := RemountInverseOptions("rw,relatime")
	if err != nil {
		t.Fatalf("RemountInverseOptions: %v", err)
	}
	if got != "rw,relatime" {
		t.Errorf("got %q, want %q", got, "rw,relatime")
	}
	got, err = RemountInverseOptions("rw,exec")
	if err != nil {
		t.Fatalf("RemountInverseOptions(no relatime): %v", err)
	}
	if got != "rw,exec,strictatime" {
		t.Errorf("got %q, want %q", got, "rw,exec,strictatime")
	}
	if _, err := RemountInverseOptions(""); err == nil {
		t.Errorf("RemountInverseOptions(empty) = nil error, want rejection")
	}
	if _, err := RemountInverseOptions("rw,relatime; rm -rf /"); err == nil {
		t.Errorf("RemountInverseOptions(injection) = nil error, want rejection")
	}
}

func assertShellSafe(t *testing.T, s string) {
	t.Helper()
	if strings.Contains(s, "\n") || strings.Contains(s, "\r") {
		t.Errorf("inverse has newline: %q", s)
	}
	if strings.Contains(s, "$(") || strings.Contains(s, "`") {
		t.Errorf("inverse has substitution: %q", s)
	}
	if !strings.HasPrefix(s, "file_snapshot restore '") && !strings.HasPrefix(s, "restore_service '") && !strings.HasPrefix(s, "restore_governor '") && !strings.HasPrefix(s, "sudo sysctl -w ") {
		t.Errorf("inverse has unexpected shape: %q", s)
	}
}

func TestServiceInverse(t *testing.T) {
	got, err := ServiceInverse("spark-gpu-persistence.service", "disabled", "inactive")
	if err != nil {
		t.Fatalf("ServiceInverse: %v", err)
	}
	if got != "restore_service 'spark-gpu-persistence.service' 'disabled' 'inactive'" {
		t.Errorf("ServiceInverse() = %q", got)
	}
	assertShellSafe(t, got)
	got, err = ServiceInverse("docker", "enabled", "active")
	if err != nil {
		t.Fatalf("ServiceInverse(docker): %v", err)
	}
	if got != "restore_service 'docker' 'enabled' 'active'" {
		t.Errorf("ServiceInverse(docker) = %q", got)
	}
	for _, tc := range []struct{ unit, enabled, active string }{
		{"bad; rm", "disabled", "inactive"},
		{"/abs/unit", "disabled", "inactive"},
		{"docker.service", "bogus", "inactive"},
		{"docker.service", "disabled", "bogus"},
		{"docker.service", "disabled'; rm", "inactive"},
	} {
		if _, err := ServiceInverse(tc.unit, tc.enabled, tc.active); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
			t.Errorf("ServiceInverse(%+v) err = %v, want tune: rejection", tc, err)
		}
	}
}

func TestLiveSysctlInverse(t *testing.T) {
	values := []LiveValue{
		{Key: "net.core.rmem_max", Value: "536870912"},
		{Key: "net.ipv4.tcp_rmem", Value: "4096 87380 536870912"},
		{Key: "net.core.default_qdisc", Value: "fq"},
	}
	got, err := LiveSysctlInverse(values)
	if err != nil {
		t.Fatalf("LiveSysctlInverse: %v", err)
	}
	want := "sudo sysctl -w net.core.rmem_max='536870912' > /dev/null; " +
		"sudo sysctl -w net.ipv4.tcp_rmem='4096 87380 536870912' > /dev/null; " +
		"sudo sysctl -w net.core.default_qdisc='fq' > /dev/null; "
	if got != want {
		t.Errorf("LiveSysctlInverse()\ngot:\n%q\nwant:\n%q", got, want)
	}
	assertShellSafe(t, got)
	got, err = LiveSysctlInverse(nil)
	if err != nil || got != "" {
		t.Errorf("LiveSysctlInverse(nil) = %q, %v, want empty", got, err)
	}
	for _, values := range [][]LiveValue{
		{{Key: "bogus.key", Value: "1"}},
		{{Key: "net.core.rmem_max", Value: "1'; rm -rf /"}},
		{{Key: "net.core.rmem_max", Value: "1; rm"}},
		{{Key: "net.core.rmem_max", Value: ""}},
		{{Key: "net.core.rmem_max", Value: "1\n2"}},
		{
			{Key: "net.core.rmem_max", Value: "1"},
			{Key: "net.core.rmem_max", Value: "2"},
		},
	} {
		if _, err := LiveSysctlInverse(values); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
			t.Errorf("LiveSysctlInverse(%+v) err = %v, want tune: rejection", values, err)
		}
	}
}

func TestGPUDeviceRestoreArgs(t *testing.T) {
	got, err := GPUDeviceRestoreArgs("0", "Enabled")
	if err != nil {
		t.Fatalf("GPUDeviceRestoreArgs: %v", err)
	}
	if !slices.Equal(got, []string{"-i", "0", "-pm", "1"}) {
		t.Errorf("Enabled = %v", got)
	}
	got, err = GPUDeviceRestoreArgs("12", "Disabled")
	if err != nil {
		t.Fatalf("GPUDeviceRestoreArgs: %v", err)
	}
	if !slices.Equal(got, []string{"-i", "12", "-pm", "0"}) {
		t.Errorf("Disabled = %v", got)
	}
	for _, tc := range [][2]string{
		{"", "Enabled"}, {"-1", "Enabled"}, {"0a", "Enabled"},
		{"0", "enabled"}, {"0", ""}, {"0", "Enabled; rm"},
	} {
		if _, err := GPUDeviceRestoreArgs(tc[0], tc[1]); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
			t.Errorf("GPUDeviceRestoreArgs(%+v) err = %v, want tune: rejection", tc, err)
		}
	}
}

func TestGovernorRestoreInverse(t *testing.T) {
	path := "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
	got, err := GovernorRestoreInverse(path, "powersave")
	if err != nil {
		t.Fatalf("GovernorRestoreInverse: %v", err)
	}
	if got != "restore_governor '/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor' 'powersave'" {
		t.Errorf("GovernorRestoreInverse() = %q", got)
	}
	assertShellSafe(t, got)
	for _, tc := range [][2]string{
		{"/sys/devices/system/cpu/cpuX/cpufreq/scaling_governor", "powersave"},
		{"/etc/passwd", "powersave"},
		{path, ""},
		{path, "powersave; rm"},
		{path, "power save"},
	} {
		if _, err := GovernorRestoreInverse(tc[0], tc[1]); err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
			t.Errorf("GovernorRestoreInverse(%+v) err = %v, want tune: rejection", tc, err)
		}
	}
}

func TestValidateRejections(t *testing.T) {
	valid := PlanSysctl()
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid plan should pass: %v", err)
	}
	cases := []struct {
		name string
		plan Plan
	}{
		{"unknown command", Plan{Command: "tune-bogus"}},
		{"bad snapshot", Plan{Command: "tune-sysctl", Snapshots: []SnapshotReq{{Path: "/etc/passwd", Root: true}}}},
		{"duplicate snapshot", Plan{Command: "tune-sysctl", Snapshots: []SnapshotReq{{Path: sysctl.SysctlConfPath, Root: true}, {Path: sysctl.SysctlConfPath, Root: true}}}},
		{"bad mode", Plan{Command: "tune-sysctl", Writes: []WriteReq{{Path: sysctl.SysctlConfPath, Content: []byte("x"), Mode: 0o600}}}},
		{"empty content", Plan{Command: "tune-sysctl", Writes: []WriteReq{{Path: sysctl.SysctlConfPath, Mode: 0o644}}}},
		{"bad publish check", Plan{Command: "tune-sysctl", Writes: []WriteReq{{Path: sysctl.SysctlConfPath, Content: []byte("x"), Mode: 0o644, PublishCheck: "bogus"}}}},
		{"bad exec", Plan{Command: "tune-sysctl", Execs: []ExecReq{{Command: "rm", Args: []string{"-rf", "/"}}}}},
		{"newline arg", Plan{Command: "tune-sysctl", Execs: []ExecReq{{Command: "sysctl", Args: []string{"a\nb"}}}}},
		{"bad live key", Plan{Command: "tune-sysctl", LiveKeys: []LiveKeyReq{{Key: "bogus.key"}}}},
		{"noop with write", Plan{Command: "tune-fstab", NoOp: true, Writes: []WriteReq{{Path: FstabPath, Content: []byte("x"), Mode: 0o644}}}},
	}
	for _, tc := range cases {
		err := tc.plan.Validate()
		if err == nil || !strings.HasPrefix(err.Error(), "tune: ") {
			t.Errorf("%s: Validate err = %v, want tune: rejection", tc.name, err)
		}
	}
}

func TestAllBuildersValidate(t *testing.T) {
	plans := []Plan{PlanSysctl(), PlanLimits(), PlanGPU(), PlanOOM(true), PlanOOM(false), PlanSwap(), PlanCPU()}
	roce, err := RoCEPlan([]sysctl.RoCEIPv4Row{{Name: "mlx5_0", MAC: "aa:bb:cc:dd:ee:ff", Original: "0"}})
	if err != nil {
		t.Fatalf("RoCEPlan: %v", err)
	}
	plans = append(plans, roce)
	docker, err := DockerPlan(nil)
	if err != nil {
		t.Fatalf("DockerPlan: %v", err)
	}
	plans = append(plans, docker)
	fstab, err := FstabPlan(fstabBase, "rw,relatime")
	if err != nil {
		t.Fatalf("FstabPlan: %v", err)
	}
	plans = append(plans, fstab)
	for _, p := range plans {
		if err := p.Validate(); err != nil {
			t.Errorf("Validate(%q): %v", p.Command, err)
		}
	}
}
