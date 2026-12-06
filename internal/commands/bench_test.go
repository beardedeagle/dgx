package commands

import (
	"bytes"
	"errors"
	"io"
	"net/netip"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/beardedeagle/dgx/internal/bench"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/tx"
	"go.yaml.in/yaml/v3"
)

func TestDirectMTUPreflightUsesTargetNetplan(t *testing.T) {
	for _, tc := range []struct {
		name, localConfig, peerVersion string
		peerStatus                     int
		wantOK                         bool
	}{
		{"managed peer, unmanaged coordinator", "# other owner\n", "4\n", 0, true},
		{"unmanaged peer, managed coordinator", "# Managed by dgx direct mesh\n", "", 1, false},
		{"older peer", "# Managed by dgx direct mesh\n", "3\n", 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &fakeRunner{
				reads: map[string][]byte{directNetplan: []byte(tc.localConfig)},
				runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
					if name != "ssh" || !strings.HasSuffix(args[len(args)-2], "@192.0.2.9") ||
						args[len(args)-1] != shellJoinWords(append([]string{"sudo"}, mtuSudoArgs("version", "direct")...)) {
						t.Fatalf("unexpected preflight command: %s %q", name, args)
					}
					return tc.peerVersion, "", tc.peerStatus, nil
				},
			}
			err := checkMtuHelperVersionWithLAN(f, "spark-2", "192.0.2.9", true)
			if (err == nil) != tc.wantOK {
				t.Fatalf("peer preflight: %v, want success %t", err, tc.wantOK)
			}
		})
	}
}

func TestFullBenchInventoryFindsPeerOnlyRails(t *testing.T) {
	makeNode := func(device, hca, management, fabricIP string) *fullBenchNode {
		t.Helper()
		inventory := fullBenchInventory{
			Ports: []fabric.IfaceLink{{Dev: hca, Iface: device}},
			Addresses: []ipv4InventoryDevice{
				{Name: "mgmt", Addresses: []ipv4Address{{Local: management, PrefixLen: 24, Scope: "global"}}},
				{Name: device, Addresses: []ipv4Address{{Local: fabricIP, PrefixLen: 30, Scope: "global"}}},
			},
		}
		links, err := fullBenchLinks(inventory)
		if err != nil {
			t.Fatal(err)
		}
		return &fullBenchNode{links: links}
	}
	head := makeNode("head0", "mlx5_0", "192.0.2.1", "10.0.0.1")
	first := makeNode("first7", "mlx5_1", "192.0.2.2", "10.0.3.1")
	second := makeNode("second3", "mlx5_9", "192.0.2.3", "10.0.3.2")
	if groups, err := fullBenchGroups(head, first); err != nil || len(groups) != 0 {
		t.Fatalf("management subnet counted as a RoCE path: %+v, %v", groups, err)
	}
	groups, err := fullBenchGroups(first, second)
	if err != nil || len(groups) != 1 || len(groups[0].lanes) != 1 {
		t.Fatalf("peer-only group = %+v, %v", groups, err)
	}
	lane := groups[0].lanes[0]
	if lane.source.device != "first7" || lane.destination.device != "second3" ||
		lane.source.address.String() != "10.0.3.1" || lane.destination.address.String() != "10.0.3.2" {
		t.Fatalf("incorrect peer-only lane: %+v", lane)
	}
}

func TestFullBenchRDMARequiresReceivingGPUProof(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "endpoint")
	helper := `#!/bin/bash
set -euo pipefail
case "$2" in
server)
    printf 'LISTEN %s\nCHECK %s mlx5_recv words=8388608 mismatches=%s\n' "$5" "$5" "${MISMATCHES:-0}"
    ;;
rdma-client)
    printf 'READY\n'
    read -r -n 1 token
    [[ "$token" == G ]]
    printf 'RESULT %s mlx5_send 30000000000 100.0 112.0\n' "$5"
    ;;
*) exit 2 ;;
esac
`
	if err := os.WriteFile(path, []byte(helper), 0o700); err != nil {
		t.Fatal(err)
	}
	src := &fullBenchNode{helper: path, scratch: dir}
	dst := &fullBenchNode{helper: path, scratch: dir}
	lanes := []fullBenchLane{{
		source:      fullBenchLink{hca: "mlx5_send", address: netip.MustParseAddr("10.0.0.1")},
		destination: fullBenchLink{hca: "mlx5_recv", address: netip.MustParseAddr("10.0.0.2")},
	}}
	measured, combined, err := runFullBenchTrial(src, dst, lanes, true, 12)
	if err != nil || combined != 20 || len(measured) != 1 || measured[0].RateGbit != 20 {
		t.Fatalf("measurement = %+v, %f, %v", measured, combined, err)
	}
	t.Setenv("MISMATCHES", "1")
	if _, _, err := runFullBenchTrial(src, dst, lanes, true, 12); err == nil || !strings.Contains(err.Error(), "receiving GPU") {
		t.Fatalf("corrupt receiving buffer accepted: %v", err)
	}
}

func TestBenchEndpointStopsListenerWhenCoordinatorDisconnects(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "iperf3")
	if err := os.WriteFile(path, []byte("#!/bin/sh\nprintf 'listening\\n'\nexec sleep 60\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	control, controller := io.Pipe()
	listener, stdout := io.Pipe()
	defer func() { _, _, _, _ = control.Close(), controller.Close(), listener.Close(), stdout.Close() }()
	exited := make(chan int, 1)
	go func() {
		exited <- BenchEndpoint([]string{"server", "iperf3"}, control, stdout, io.Discard)
		_ = stdout.Close()
	}()
	listening := make([]byte, len("listening\n"))
	if _, err := io.ReadFull(listener, listening); err != nil || string(listening) != "listening\n" {
		t.Fatalf("listener did not start: %q, %v", listening, err)
	}
	if err := controller.Close(); err != nil {
		t.Fatal(err)
	}
	select {
	case result := <-exited:
		if result == 0 {
			t.Fatal("disconnected listener reported success")
		}
	case <-time.After(3 * time.Second):
		t.Fatal("listener kept running after controller exit")
	}
}

// fakeBenchRunner builds a fakeRunner that passes boot guards for bench/autotune.
func fakeBenchRunner() *fakeRunner {
	f := &fakeRunner{
		look:  map[string]bool{"iperf3": true, "timeout": true},
		files: map[string]bool{installedDGXPath: true},
	}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		// Version probe for the MTU helper expects "2" or "3" on stdout.
		joined := strings.Join(args, " ")
		if strings.Contains(joined, "version") {
			return "2\n", "", 0, nil
		}
		if strings.Contains(joined, "tester") || name == "ssh" {
			// generic ssh/bidir probe success
			return "", "", 0, nil
		}
		return "", "", 0, nil
	}
	return f
}

func TestParseBenchArgs(t *testing.T) {
	cases := []struct {
		args      []string
		wantErr   string
		wantFull  bool
		wantPeers []string
	}{
		{nil, "", false, nil},
		{[]string{"spark-2"}, "", false, []string{"spark-2"}},
		{[]string{"spark-2", "192.168.1.10"}, "", false, []string{"spark-2", "192.168.1.10"}},
		{[]string{"--full"}, "", true, nil},
		{[]string{"--full", "left", "right"}, "", true, []string{"left", "right"}},
		// invalid: leading dash, second-position --full, empty, bad charset
		{[]string{"-oProxyCommand=false"}, "invalid SSH peer '-oProxyCommand=false'; use a hostname, IPv4 address, or SSH alias", false, nil},
		{[]string{"--full", "-oProxyCommand=false"}, "invalid SSH peer '-oProxyCommand=false'", true, nil},
		{[]string{"left", "--full"}, "invalid SSH peer '--full'; use a hostname, IPv4 address, or SSH alias", false, nil},
		{[]string{"--full", "--full"}, "invalid SSH peer '--full'", true, nil},
		{[]string{""}, "invalid SSH peer ''; use a hostname, IPv4 address, or SSH alias", false, nil},
		{[]string{"spark-2; rm -rf /"}, `invalid SSH peer 'spark-2; rm -rf /'; use a hostname, IPv4 address, or SSH alias`, false, nil},
	}
	for _, tc := range cases {
		opts, err := parseBenchArgs(tc.args)
		if tc.wantErr == "" {
			if err != nil {
				t.Errorf("parse(%v) err=%v want nil", tc.args, err)
			}
		} else {
			if err == nil || err.Error() != tc.wantErr {
				t.Errorf("parse(%v) err=%v want %q", tc.args, err, tc.wantErr)
			}
		}
		if err == nil {
			if opts.Full != tc.wantFull {
				t.Errorf("parse(%v) Full=%v want %v", tc.args, opts.Full, tc.wantFull)
			}
			if len(opts.Peers) != len(tc.wantPeers) {
				t.Errorf("parse(%v) peers=%v want %v", tc.args, opts.Peers, tc.wantPeers)
			}
			for i := range tc.wantPeers {
				if opts.Peers[i] != tc.wantPeers[i] {
					t.Errorf("parse(%v) peers[%d]=%q want %q", tc.args, i, opts.Peers[i], tc.wantPeers[i])
				}
			}
		}
	}
}

func TestBenchPeerPatternMatchesOracle(t *testing.T) {
	valid := []string{"a", "spark-2", "spark_2", "spark.2", "1", "_foo", "192.168.1.10", "spark-2.local-1"}
	for _, p := range valid {
		if !isBenchPeer(p) {
			t.Errorf("isBenchPeer(%q) false want true", p)
		}
	}
	invalid := []string{"", "-x", ".x", "-oProxyCommand=false", "--full", "a b", "a/b", "a;rm"}
	for _, p := range invalid {
		if isBenchPeer(p) {
			t.Errorf("isBenchPeer(%q) true want false", p)
		}
	}
}

func TestBenchParseWrappers(t *testing.T) {
	// Valid report payload mirrors bench.ParseReport contract: need a full
	// valid iperf JSON. Use the bench package's own test fixture shape via
	// ParseScore rejection on malformed bytes instead of crafting a huge DLL.
	if _, err := bench.ParseScore([]byte("not json"), 8, false); err == nil {
		t.Error("bench.ParseScore malformed success want error")
	}
	if _, err := benchParseReport([]byte("{}"), 8); err == nil {
		t.Error("benchParseReport malformed success want error")
	}
	if _, err := benchParseFull([]byte("{}"), 8, "1.1.1.1", "1.1.1.2"); err == nil {
		t.Error("benchParseFull malformed success want error")
	}
	// Duration guard is surfaces without JSON parsing.
	if _, err := bench.ParseScore([]byte("{}"), 0, false); err == nil || !strings.Contains(err.Error(), "duration") {
		t.Errorf("bench.ParseScore duration error = %v", err)
	}
}

func TestBuildSweepPlanAndSteps(t *testing.T) {
	// Switched enumeration: hostname -> peer indexes.
	hosts := "# spark-pair-begin\n192.168.100.10 spark-1-cx0\n192.168.100.11 spark-2-cx0\n192.168.101.11 spark-2-cx1\n# spark-pair-end\n"
	// Save/restore hostsFile dependency by stubbing via direct helper instead of global.
	// We test buildSweepPlan directly with fabricated hosts block.
	plan, err := buildSweepPlanRaw([]int{1500, 9000}, 2, hosts, "spark-1", []string{"spark-2"}, []string{"cx0", "cx1"}, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.Candidates) != 2 || plan.Trials != 2 {
		t.Fatalf("plan %+v", plan)
	}
	if len(plan.Paths) != 2 {
		t.Fatalf("paths=%v want 2", plan.Paths)
	}
	steps := plan.Steps()
	// 2 candidates * (2 trials * 2 paths + 2 bidir) = 12
	if len(steps) != 12 {
		t.Fatalf("steps %d want 12: %+v", len(steps), steps)
	}
	if steps[0] != (bench.SweepStep{MTU: 1500, Trial: 1, Path: plan.Paths[0]}) {
		t.Errorf("first step %+v", steps[0])
	}
	if !steps[len(steps)-1].Bidir {
		t.Errorf("last step not bidir %+v", steps[len(steps)-1])
	}
}

func TestBuildSweepPlanDirectAddsPeerToPeer(t *testing.T) {
	hosts := "# spark-pair-begin\n192.168.100.10 spark-1-cx0\n192.168.100.11 spark-2-cx0\n192.168.100.12 spark-3-cx0\n# spark-pair-end\n"
	plan, err := buildSweepPlanRaw([]int{9000}, 1, hosts, "spark-1", []string{"spark-2", "spark-3"}, []string{"cx0"}, true)
	if err != nil {
		t.Fatal(err)
	}
	// switched part: spark-1 -> spark-2, spark-1 -> spark-3 =2; direct adds spark-2->spark-3 =1 => total 3
	if len(plan.Paths) != 3 {
		t.Fatalf("paths=%v want 3", plan.Paths)
	}
	// Contains a peer-to-peer path.
	hasPP := false
	for _, p := range plan.Paths {
		if strings.HasPrefix(p, "spark-2/") && strings.Contains(p, "spark-3") {
			hasPP = true
		}
	}
	if !hasPP {
		t.Errorf("no peer-to-peer path in %v", plan.Paths)
	}
}

func TestTrialOutputPaths(t *testing.T) {
	logDir := "/tmp/logs"
	plan := bench.SweepPlan{Candidates: []int{9000}, Trials: 2, Paths: []string{"spark-1/spark-2/0", "spark-1/spark-3/1"}}
	// forward vs bidir distinct.
	fwd := trialJSONPath(logDir, plan, bench.SweepStep{MTU: 9000, Trial: 1, Path: "spark-1/spark-2/0"})
	bidi := trialJSONPath(logDir, plan, bench.SweepStep{MTU: 9000, Path: "spark-1/spark-2/0", Bidir: true})
	if fwd == bidi {
		t.Errorf("forward and bidir same %s", fwd)
	}
	if !strings.HasPrefix(fwd, filepath.Join(logDir, "bench", "autotune")) {
		t.Errorf("fwd %s not under results dir", fwd)
	}
	// TrialReportPath shape
	rep := trialReportPath(logDir, bench.DefaultDuration, "10.0.0.1", "10.0.0.2", false)
	repB := trialReportPath(logDir, bench.DefaultDuration, "10.0.0.1", "10.0.0.2", true)
	if rep == repB || !strings.HasSuffix(rep, ".json") || !strings.HasSuffix(repB, ".bidir.json") {
		t.Errorf("report paths %s %s", rep, repB)
	}
	if !strings.HasPrefix(rep, filepath.Join(logDir, "bench")) {
		t.Errorf("rep %s not under bench", rep)
	}
	// safeName sanitizes slashes and caps length.
	if safeName("a/b") != "a_b" {
		t.Errorf("safeName slash %q", safeName("a/b"))
	}
	if got := safeName(strings.Repeat("x", 100)); len(got) != 64 {
		t.Errorf("safeName long %d", len(got))
	}
	if safeName("") != "any" {
		t.Errorf("safeName empty %q", safeName(""))
	}
	if resultsDir(logDir) != filepath.Join(logDir, "bench", "autotune") {
		t.Errorf("resultsDir %s", resultsDir(logDir))
	}
}

func TestAggregateAndWinnerMirrors(t *testing.T) {
	// Aggregate forward mirrors bench.AggregateForward via wrapper.
	trials := [][]float64{{10, 20}, {12, 22}}
	paths := []string{"p1", "p2"}
	means, err := benchAggregateForward(trials, paths)
	if err != nil {
		t.Fatal(err)
	}
	if means.AggregateMean != 32 { // (30 + 34)/2
		t.Errorf("AggregateMean=%v want 32", means.AggregateMean)
	}
	if means.PerPathMean["p1"] != 11 || means.PerPathMean["p2"] != 21 {
		t.Errorf("PerPathMean %+v", means.PerPathMean)
	}
	if means.Runs != 2 {
		t.Errorf("Runs %d", means.Runs)
	}
	// Winner selection: margin keeps earlier on tie.
	mk := func(mtu int, f float64) bench.CandidateResult {
		return bench.CandidateResult{MTU: mtu, ForwardMean: f, PerPathForwardMean: map[string]float64{"p": f}, BidirScores: map[string]float64{"p": f}}
	}
	// Within margin 0.001 the later does not replace earlier.
	w, err := benchSelectWinner([]bench.CandidateResult{mk(1500, 10), mk(9000, 10.0005)})
	if err != nil {
		t.Fatal(err)
	}
	if w.MTU != 1500 {
		t.Errorf("margin tie winner %d want 1500", w.MTU)
	}
	// Beyond margin replaces.
	w2, err := benchSelectWinner([]bench.CandidateResult{mk(1500, 10), mk(9000, 10.002)})
	if err != nil {
		t.Fatal(err)
	}
	if w2.MTU != 9000 {
		t.Errorf("margin exceed winner %d", w2.MTU)
	}
	// All disqualified => error and verdict marks.
	disq := bench.CandidateResult{MTU: 1500, ForwardMean: 10, PerPathForwardMean: map[string]float64{"p": 10}, BidirScores: map[string]float64{"p": 5}}
	w3, err := benchSelectWinner([]bench.CandidateResult{disq})
	if err == nil {
		t.Errorf("all-disqualified err nil want error, winner %+v", w3)
	}
	if len(w3.Verdicts) != 1 || !w3.Verdicts[0].Disqualified {
		t.Errorf("verdict %+v", w3.Verdicts)
	}
	// Short-sweep degenerate: single candidate single trial.
	means2, _ := benchAggregateForward([][]float64{{42}}, []string{"only"})
	if means2.AggregateMean != 42 || means2.Runs != 1 {
		t.Errorf("single means %+v", means2)
	}
	w4, _ := benchSelectWinner([]bench.CandidateResult{mk(9000, 42)})
	if w4.MTU != 9000 {
		t.Errorf("single winner %d", w4.MTU)
	}
	// FormatScores mirrors oracle state string.
	text := bench.FormatScores(w4.Verdicts)
	if text != "9000=42G " {
		t.Errorf("FormatScores %q", text)
	}
}

func TestWinnerScoreCounters(t *testing.T) {
	// Counts/retries wrapper: AggregateForward totals reflect trials*paths.
	trials := [][]float64{{5, 5, 5}, {6, 6, 6}, {7, 7, 7}}
	paths := []string{"a", "b", "c"}
	means, err := benchAggregateForward(trials, paths)
	if err != nil {
		t.Fatal(err)
	}
	if means.Runs != 3 || len(means.TrialTotals) != 3 {
		t.Fatalf("means %+v", means)
	}
	if means.TrialTotals[0] != 15 || means.TrialTotals[2] != 21 {
		t.Errorf("trialTotals %v", means.TrialTotals)
	}
	// Per-path mean checks.
	for _, p := range paths {
		if means.PerPathMean[p] != 6 {
			t.Errorf("per-path %s %v want 6", p, means.PerPathMean[p])
		}
	}
}

func TestBenchCmdDieTexts(t *testing.T) {
	var out, serr bytes.Buffer
	f := fakeBenchRunner()
	f.isRootVal = true
	if code := benchCmd(f, nil, &out, &serr); code != 1 || !strings.Contains(serr.String(), "run as your regular user") {
		t.Errorf("root code=%d serr=%q", code, serr.String())
	}
	// Invalid peer.
	out.Reset()
	serr.Reset()
	f = fakeBenchRunner()
	if code := benchCmd(f, []string{"--full", "-oProxyCommand=false"}, &out, &serr); code != 1 || !strings.Contains(serr.String(), "invalid SSH peer") {
		t.Errorf("invalid full code=%d serr=%q", code, serr.String())
	}
	// Missing iperf3.
	out.Reset()
	serr.Reset()
	f = fakeBenchRunner()
	f.look["iperf3"] = false
	if code := benchCmd(f, []string{"spark-2"}, &out, &serr); code != 1 || !strings.Contains(serr.String(), "iperf3 missing") {
		t.Errorf("missing iperf code=%d serr=%q", code, serr.String())
	}
}

func TestAutotuneExistingFabricBlocked(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	var out, serr bytes.Buffer
	f := fakeBenchRunner()
	// Fake existing fabric by file.
	f.files["/etc/netplan/99-nvidia-sync-cluster.yaml"] = true
	if code := autotuneCmd(f, &out, &serr); code != 1 || !strings.Contains(serr.String(), "existing fabric owner") {
		t.Errorf("existing code=%d serr=%q", code, serr.String())
	}
	// Arm failure path (invalid RUN_ID) surfaces arm error before fabric check order? Our order: fabric first then arm.
	// So with fabric cleared and bad RUN_ID, arm should fail.
	t.Setenv("DGX_RUN_ID", "not-a-run-id")
	out.Reset()
	serr.Reset()
	f = fakeBenchRunner()
	if code := autotuneCmd(f, &out, &serr); code != 1 || !strings.Contains(serr.String(), "invalid run id") {
		t.Errorf("arm code=%d serr=%q", code, serr.String())
	}
	// Need to clear held tx if any.
	if h := tx.HeldTx(); h != nil {
		h.Release()
	}
}

func TestMTUControlApplyLocalPersistence(t *testing.T) {
	const token = "12345678-9abc-4def-a123-456789abcdef"
	r := &fakeRunner{}
	if err := mtuControlApply(r, nil, "local", token, 1500, false); err != nil {
		t.Fatalf("apply trial MTU: %v", err)
	}
	assertArgv(t, r, "sudo", 0, "-n", installedDGXPath, mtuCommand, "apply", token, "1500")
	if err := mtuControlApply(r, nil, "local", token, 9000, true); err != nil {
		t.Fatalf("apply winning MTU: %v", err)
	}
	assertArgv(t, r, "sudo", 1, "-n", installedDGXPath, mtuCommand, "apply", token, "9000", "persist")
}

func TestMTUApplyRequiresNetplanForPersistence(t *testing.T) {
	config := filepath.Join(t.TempDir(), "40-cx7.yaml")
	err := applyMTUSnapshot(t.Context(), config, nil, 9000, true)
	if !errors.Is(err, os.ErrNotExist) || !strings.Contains(err.Error(), config) {
		t.Fatalf("persistent MTU without Netplan = %v, want missing config error", err)
	}
	if err := applyMTUSnapshot(t.Context(), config, nil, 1500, false); err != nil {
		t.Fatalf("live-only MTU checked Netplan: %v", err)
	}
}

func TestMTUNetplanUpdatesCapturedInterfaces(t *testing.T) {
	const before = `# Managed by dgx direct mesh
network:
  version: 2
  renderer: networkd
  ethernets:
    cx0: {dhcp4: no, addresses: [192.0.2.10/24]}
    cx1:
      dhcp4: false
      addresses: [198.51.100.10/24]
      mtu: 1500
    cx2: &shared {dhcp4: false, mtu: 1500}
    cx3: *shared
    eth0: {dhcp4: true, mtu: 1500}
`
	const want = `network:
  version: 2
  renderer: networkd
  ethernets:
    cx0: {dhcp4: no, addresses: [192.0.2.10/24], mtu: 9000}
    cx1:
      dhcp4: false
      addresses: [198.51.100.10/24]
      mtu: 9000
    cx2: &shared {dhcp4: false, mtu: 9000}
    cx3: *shared
    eth0: {dhcp4: true, mtu: 1500}
`
	links := []mtuLink{{Name: "cx0"}, {Name: "cx1"}, {Name: "cx2"}, {Name: "cx3"}}
	got, err := mtuNetplan([]byte(before), links, 9000)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(got), "# Managed by dgx direct mesh\n") {
		t.Fatalf("updated Netplan lost its ownership marker:\n%s", got)
	}
	var actual, expected map[string]any
	if err := yaml.Unmarshal(got, &actual); err != nil {
		t.Fatal(err)
	}
	if err := yaml.Unmarshal([]byte(want), &expected); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(actual, expected) {
		t.Errorf("updated Netplan:\n%s\nwant equivalent to:\n%s", got, want)
	}
}

func TestMTUNetplanRejectsAmbiguousTargets(t *testing.T) {
	for _, tc := range []struct {
		name, yaml string
	}{
		{name: "missing captured interface", yaml: "network: {ethernets: {cx0: {}}}\n"},
		{name: "duplicate MTU", yaml: "network: {ethernets: {cx0: {}, cx1: {mtu: 1500, mtu: 1600}}}\n"},
		{name: "alias shared with uncaptured interface", yaml: "network: {ethernets: {cx0: &shared {}, cx1: {}, eth0: *shared}}\n"},
		{name: "second document", yaml: "network: {ethernets: {cx0: {}, cx1: {}}}\n---\nnetwork: {}\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := mtuNetplan([]byte(tc.yaml), []mtuLink{{Name: "cx0"}, {Name: "cx1"}}, 9000)
			if err == nil || got != nil {
				t.Fatalf("rewrite = (%q, %v), want rejected config", got, err)
			}
		})
	}
}

func TestSweepPlanEnvDefaults(t *testing.T) {
	// Empty env defaults to "1500 9000" and "2" as bench.Default* do.
	if cands := bench.DefaultCandidates; len(cands) != 2 || cands[0] != 1500 || cands[1] != 9000 {
		t.Errorf("defaults %v", cands)
	}
	if bench.DefaultTrials != 2 {
		t.Errorf("default trials %d", bench.DefaultTrials)
	}
	// ParseCandidates empty mirrors die 'empty MTU candidates' via bench error.
	if _, err := bench.ParseCandidates(""); err == nil || !strings.Contains(err.Error(), "empty MTU candidates") {
		t.Errorf("ParseCandidates empty %v", err)
	}
	if _, err := bench.ParseCandidates("1500 9000"); err != nil {
		t.Errorf("ParseCandidates valid %v", err)
	}
	if _, err := bench.ParseCandidates("0"); err == nil {
		t.Error("ParseCandidates 0 success want error")
	}
	if _, err := bench.ParseTrials("0"); err == nil || !strings.Contains(err.Error(), "DGX_MTU_TRIALS") {
		t.Errorf("ParseTrials 0 %v", err)
	}
	if _, err := bench.ParseTrials("2"); err != nil {
		t.Errorf("ParseTrials 2 %v", err)
	}
}

// TestBenchPathsSharedSubnet exercises the /24 share logic.
func TestBenchPathsSharedSubnet(t *testing.T) {
	local := `[{"ifname":"cx0","addr_info":[{"local":"192.168.100.1","prefixlen":24}]}]`
	remote := `[{"ifname":"cx0","addr_info":[{"local":"192.168.100.2","prefixlen":24}]}]`
	got := benchPathsFromInventory(local, remote)
	if len(got) != 1 || got[0].Iface != "cx0" || got[0].Source != "192.168.100.1" || got[0].Destination != "192.168.100.2" {
		t.Fatalf("shared paths = %+v", got)
	}
	if got := benchPathsFromInventory(local, "[]"); len(got) != 0 {
		t.Fatalf("no-shared paths = %+v want empty", got)
	}
	if got := benchPathsFromInventory("not json", "[]"); len(got) != 0 {
		t.Fatalf("malformed paths = %+v want empty", got)
	}
}

// TestHostTimestampOffset pins the +00:00 form.
func TestHostTimestampOffset(t *testing.T) {
	ts := hostTimestamp()
	if !strings.HasSuffix(ts, "+00:00") {
		t.Fatalf("timestamp %q lacks +00:00", ts)
	}
}

// TestMtuRestoreInverseRunnable pins the runnable journal shape.

func TestMtuSSHArgsContainsDestination(t *testing.T) {
	args := mtuSSHArgs("spark-2", "spark-2")
	joined := strings.Join(args, " ")
	if !strings.Contains(joined, "spark-2") || !strings.Contains(joined, "HostKeyAlias=spark-2") {
		t.Fatalf("mtu args %v missing destination/alias", args)
	}
	if !strings.Contains(joined, "ServerAliveInterval=5") {
		t.Fatalf("mtu args %v missing keepalive", args)
	}
}
