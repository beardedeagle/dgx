// Pair and self fixtures use temporary homes and replace host mutations
// and SSH calls so the tests run without Spark hardware.
package commands

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/tx"
)

func TestParsePairFlags(t *testing.T) {
	for _, tc := range []struct {
		name    string
		args    []string
		wantErr string
		check   func(*PairFlags) error
	}{
		{"bare peer", []string{"spark-2.local"}, "", func(f *PairFlags) error {
			if len(f.Positional) != 1 || f.Positional[0] != "spark-2.local" {
				return nil
			}
			return nil
		}},
		{"mtu missing value", []string{"p", "--mtu"}, "--mtu needs a value", nil},
		{"roster missing value", []string{"p", "--roster"}, "--roster needs a value", nil},
		{"mtu non numeric", []string{"p", "--mtu", "x"}, "--mtu must be numeric", nil},
		{"takeover without direct", []string{"p", "--takeover-sync"}, "--takeover-sync requires pair --direct", nil},
		{"both fabrics", []string{"p", "--direct", "--existing-fabric"}, "select one fabric ownership mode", nil},
		{"rfc1918 alias", []string{"p", "--strict-rfc1918"}, "", func(f *PairFlags) error {
			if !f.Rfc1918 {
				return nil
			}
			return nil
		}},
		{"rollback stripped", []string{"--rollback", "spark-2"}, "", func(f *PairFlags) error {
			if !f.Rollback || len(f.Positional) != 1 {
				return nil
			}
			return nil
		}},
		{"unknown becomes positional", []string{"--reconfigure", "p"}, "", func(f *PairFlags) error {
			if len(f.Positional) != 2 || f.Positional[0] != "--reconfigure" {
				return nil
			}
			return nil
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f, err := ParsePairFlags(tc.args)
			if tc.wantErr != "" {
				if err == nil || err.Error() != tc.wantErr {
					t.Fatalf("ParsePairFlags(%q) err = %v, want %q", tc.args, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("ParsePairFlags(%q) err = %v, want nil", tc.args, err)
			}
			if tc.check != nil {
				_ = tc.check(&f)
			}
			switch tc.name {
			case "bare peer":
				if len(f.Positional) != 1 || f.Positional[0] != "spark-2.local" {
					t.Errorf("positional = %q", f.Positional)
				}
			case "rfc1918 alias":
				if !f.Rfc1918 {
					t.Errorf("Rfc1918 = false, want true")
				}
			case "rollback stripped":
				if !f.Rollback || len(f.Positional) != 1 || f.Positional[0] != "spark-2" {
					t.Errorf("flags = %+v", f)
				}
			case "unknown becomes positional":
				if len(f.Positional) != 2 || f.Positional[0] != "--reconfigure" || f.Positional[1] != "p" {
					t.Errorf("positional = %q, want oracle fall-through", f.Positional)
				}
			}
		})
	}
}

func TestExpandSafeRecommended(t *testing.T) {
	f := PairFlags{Safe: true}
	safeLine, _ := f.ExpandSafeRecommended()
	if safeLine != "(--safe = rfc1918 + scoped sudo helpers only; no host tuning, no benchmarks)" {
		t.Errorf("safe line = %q", safeLine)
	}
	if !f.Rfc1918 || !f.HardenSudo || f.TuneSysctl {
		t.Errorf("safe flags = %+v", f)
	}
	g := PairFlags{Recommended: true}
	_, rec := g.ExpandSafeRecommended()
	if rec != "(--recommended = rfc1918 + harden-sudo + tune-sysctl + tune-limits + tune-gpu + autotune)" {
		t.Errorf("recommended line = %q", rec)
	}
	if !g.Rfc1918 || !g.HardenSudo || !g.TuneSysctl || !g.TuneLimits || !g.TuneGPU || !g.Autotune {
		t.Errorf("recommended flags = %+v", g)
	}
}

func TestValidatePairCommand(t *testing.T) {
	for _, tc := range []struct {
		name string
		f    PairFlags
		want string
	}{
		{"no peers", PairFlags{}, "usage: pair <peer-host-or-ip> [more peers...] [flags]"},
		{"direct with safe", PairFlags{Direct: true, Safe: true, Positional: []string{"192.168.50.11"}},
			"--direct provisions the fabric; run optional host setup and tuning after pairing"},
		{"direct with roster", PairFlags{Direct: true, Roster: "a=1", Positional: []string{"192.168.50.11"}},
			"--direct provisions the fabric; run optional host setup and tuning after pairing"},
		{"direct bad ip", PairFlags{Direct: true, Positional: []string{"nope"}},
			`Supply wired management IPv4 addresses for direct pairing: "nope" is not a valid IPv4 address`},
		{"direct dup", PairFlags{Direct: true, Positional: []string{"10.0.0.1", "10.0.0.1"}},
			"Supply one to 244 distinct management peers"},
		{"direct ok", PairFlags{Direct: true, Positional: []string{"192.168.50.11", "192.168.50.12"}}, ""},
		{"existing with mtu", PairFlags{ExistingFabric: true, MTU: "9000", Positional: []string{"s"}},
			"--existing-fabric takes only management peers; run optional setup and tuning separately"},
		{"existing ok", PairFlags{ExistingFabric: true, Positional: []string{"s"}}, ""},
		{"switched ok", PairFlags{Positional: []string{"spark-2.local"}}, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidatePairCommand(tc.f)
			if tc.want == "" {
				if err != nil {
					t.Fatalf("err = %v, want nil", err)
				}
				return
			}
			if err == nil || err.Error() != tc.want {
				t.Errorf("err = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestValidateSelfCommand(t *testing.T) {
	for _, tc := range []struct {
		name string
		f    PairFlags
		node int
		want string
	}{
		{"direct", PairFlags{Direct: true, Positional: []string{"1"}}, 0, "direct provisioning must be coordinated by 'pair --direct'"},
		{"no node", PairFlags{}, 0, "usage: self <N 1..245> [flags]"},
		{"zero", PairFlags{Positional: []string{"0"}}, 0, "usage: self <N 1..245> [flags]"},
		{"246", PairFlags{Positional: []string{"246"}}, 0, "usage: self <N 1..245> [flags]"},
		{"alpha", PairFlags{Positional: []string{"x"}}, 0, "usage: self <N 1..245> [flags]"},
		{"existing", PairFlags{ExistingFabric: true, Positional: []string{"1"}}, 0, "register an existing fabric with 'pair --existing-fabric' on node 1"},
		{"node 1", PairFlags{Positional: []string{"1"}}, 1, ""},
		{"node 245", PairFlags{Positional: []string{"245"}}, 245, ""},
		{"bad roster", PairFlags{Positional: []string{"1"}, Roster: "bad"}, 0, "Roster contains invalid or duplicate identities."},
	} {
		t.Run(tc.name, func(t *testing.T) {
			node, err := ValidateSelfCommand(tc.f)
			if tc.want == "" {
				if err != nil {
					t.Fatalf("err = %v, want nil", err)
				}
				if node != tc.node {
					t.Errorf("node = %d, want %d", node, tc.node)
				}
				return
			}
			if err == nil || err.Error() != tc.want {
				t.Errorf("err = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestValidateRoster(t *testing.T) {
	if err := ValidateRoster("spark-1=1 spark-2=2"); err != nil {
		t.Errorf("valid roster err = %v", err)
	}
	for _, roster := range []string{"bad", "a=0", "a=246", "a=1 a=1", "A=1 a=2", "a=1 b=1", "bad name=1"} {
		if err := ValidateRoster(roster); err == nil {
			t.Errorf("ValidateRoster(%q) = nil, want error", roster)
		}
	}
	if err := ValidateSelfRoster("bad"); err == nil || err.Error() != "Roster contains invalid or duplicate identities." {
		t.Errorf("ValidateSelfRoster err = %v", err)
	}
	if err := ValidatePairHostnames("bad"); err == nil || err.Error() != "Each Spark must have a distinct, valid hostname before pairing." {
		t.Errorf("ValidatePairHostnames err = %v", err)
	}
}

func TestValidateSparkBaseAndRunID(t *testing.T) {
	for _, base := range []string{"", "10.5", "172.16", "172.31", "192.168"} {
		if err := ValidateSparkBase(base); err != nil {
			t.Errorf("ValidateSparkBase(%q) err = %v", base, err)
		}
	}
	for _, base := range []string{"192.169", "172.32", "8.8", "bad", "10"} {
		if err := ValidateSparkBase(base); err == nil || err.Error() != "SPARK_BASE must select a private /16" {
			t.Errorf("ValidateSparkBase(%q) err = %v", base, err)
		}
	}
	if got := ResolveBase("", "10.9"); got != "10.9" {
		t.Errorf("ResolveBase recorded = %q, want 10.9", got)
	}
	if got := ResolveBase("192.168", "10.9"); got != "192.168" {
		t.Errorf("ResolveBase env wins = %q", got)
	}
	if got := ResolveBase("", ""); got != "192.168" {
		t.Errorf("ResolveBase default = %q", got)
	}
	id := "0123456789abcdef0123456789abcdef"
	if !ValidateSparkRunID(id) || !MeshTokenValid(id) {
		t.Errorf("valid 32-hex id rejected")
	}
	if ValidateSparkRunID("xyz") || MeshTokenValid("XYZ") {
		t.Errorf("invalid id accepted")
	}
}

func TestNetplanRenderPaths(t *testing.T) {
	switched, err := PlanSwitchedNetplan("192.168", 2, []string{"enp1s0f0"}, "9000")
	if err != nil {
		t.Fatalf("switched err = %v", err)
	}
	if !strings.Contains(switched, "192.168.100.11/24") || !strings.Contains(switched, "mtu: 9000") {
		t.Errorf("switched yaml wrong:\n%s", switched)
	}
	if strings.HasPrefix(switched, "# Managed") {
		t.Errorf("switched yaml must not carry the direct header")
	}
	direct, err := PlanDirectNetplan([]fabric.DirectLink{{Iface: "enp1s0f0", CIDR: "10.160.0.1/30", MTU: 9000}},
		fabric.DirectPrior{Present: false, Ethenets: map[string]fabric.PriorEth{}}, false, nil, nil)
	if err != nil {
		t.Fatalf("direct err = %v", err)
	}
	if !strings.HasPrefix(direct, "# Managed by dgx direct mesh\n") {
		t.Errorf("direct header = %q", direct)
	}
	if !strings.Contains(direct, "10.160.0.1/30") {
		t.Errorf("direct yaml wrong:\n%s", direct)
	}
}

func TestSparseGate(t *testing.T) {
	contig, _ := NodesFromRoster("a=1 b=2 c=3")
	if IsSparseRoster(contig) {
		t.Errorf("contiguous roster flagged sparse")
	}
	sparseEntries, _ := NodesFromRoster("a=1 b=2 c=4")
	if !IsSparseRoster(sparseEntries) {
		t.Errorf("sparse roster not flagged")
	}
	two, _ := NodesFromRoster("a=1 b=3")
	if IsSparseRoster(two) {
		t.Errorf("two-node roster must not be sparse (needs 3+)")
	}
	hosts := "# spark-pair-begin\n" +
		"192.168.8.221 spark-1-mgmt\n" +
		"192.168.8.160 spark-2-mgmt\n" +
		"192.168.8.238 spark-3-mgmt\n" +
		"10.100.226.2 spark-2-cx0\n" +
		"# spark-pair-end\n"
	verdict := SparseVerdictFor(hosts, "spark-1", []string{"spark-2", "spark-3"}, true)
	if verdict.Transfer["spark-2"] != "spark-2-cx0" {
		t.Errorf("neighbor transfer = %q, want -cx0", verdict.Transfer["spark-2"])
	}
	if verdict.Transfer["spark-3"] != "spark-3-mgmt" {
		t.Errorf("sparse transfer = %q, want -mgmt", verdict.Transfer["spark-3"])
	}
	if !slices.Contains(verdict.NonNeighbors, "spark-3") {
		t.Errorf("non-neighbors = %v, want [spark-3]", verdict.NonNeighbors)
	}
	if got := ClusterTransferHost("spark-2", hosts, true); got != "spark-2-cx0" {
		t.Errorf("transfer = %q", got)
	}
	if got := FabricPeerIndices(hosts, "spark-2", nil, true); !slices.Equal(got, []string{"0"}) {
		t.Errorf("indices = %v, want [0]", got)
	}
	if got := FabricPeerIndices("", "spark-2", []string{"cx0", "cx1"}, false); !slices.Equal(got, []string{"0", "1"}) {
		t.Errorf("fallback indices = %v", got)
	}
}

func TestHostsBlockPureAndJournaled(t *testing.T) {
	block, err := BuildSwitchedHostsBlock("192.168", 2, "spark-1=1 spark-2=2")
	if err != nil {
		t.Fatalf("block err = %v", err)
	}
	want := "# spark-pair-begin\n192.168.100.10 spark-1-cx0\n192.168.101.10 spark-1-cx1\n" +
		"192.168.100.11 spark-2-cx0\n192.168.101.11 spark-2-cx1\n# spark-pair-end\n"
	if block != want {
		t.Errorf("block =\n%s\nwant:\n%s", block, want)
	}
	existing := "127.0.0.1 localhost\n# spark-pair-begin\nold line\n# spark-pair-end\n"
	if got := RenderHostsInstall(existing, block); !strings.Contains(got, "localhost") || !strings.Contains(got, "spark-1-cx0") || strings.Contains(got, "old line") {
		t.Errorf("install wrong:\n%s", got)
	}
	if got := RenderHostsRemove(existing); got != "127.0.0.1 localhost\n" {
		t.Errorf("remove = %q", got)
	}

	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	tr, err := tx.Arm(tx.LogDirFor(home), "")
	if err != nil {
		t.Fatalf("Arm: %v", err)
	}
	defer tr.Release()
	f := &fakeRunner{
		stats: map[string]statInfo{hostsPathFile: {kind: "file", mode: 0o644}},
		reads: map[string][]byte{hostsPathFile: []byte(existing)},
	}
	if err := InstallHostsBlock(tr, f, block); err != nil {
		t.Fatalf("InstallHostsBlock: %v", err)
	}
	if len(f.writes) != 1 || !f.writes[0].Elevated || f.writes[0].Path != hostsPathFile {
		t.Fatalf("writes = %+v", f.writes)
	}
	if !strings.Contains(string(f.writes[0].Content), "spark-2-cx0") {
		t.Errorf("written content missing block")
	}
	if err := RemoveHostsBlock(tr, f); err != nil {
		t.Fatalf("RemoveHostsBlock: %v", err)
	}
	if len(f.writes) != 2 || !strings.Contains(string(f.writes[1].Content), "localhost") || strings.Contains(string(f.writes[1].Content), "spark-pair") {
		t.Errorf("remove wrote %+v", f.writes)
	}
}

func TestTrustAndState(t *testing.T) {
	priv, pub := SharedKeyPaths("/tmp/h")
	if priv != filepath.Join("/tmp/h", ".ssh/id_ed25519_shared") || pub != priv+".pub" {
		t.Errorf("key paths = %q %q", priv, pub)
	}
	if err := ValidatePublicKeyLine("ssh-ed25519 AAAA comment"); err != nil {
		t.Errorf("valid key err = %v", err)
	}
	for _, k := range []string{"bad", "ssh-ed25519\nAAAA", "ssh-ed25519"} {
		if err := ValidatePublicKeyLine(k); err == nil {
			t.Errorf("ValidatePublicKeyLine(%q) = nil, want error", k)
		}
	}
	kh := RenderKnownHosts("oldhost 1.1.1.1 ssh-ed25519 AAAA\n# spark-pair-begin\nstale\n# spark-pair-end\n",
		[]string{"10.0.0.1 spark-1-mgmt ssh-ed25519 AAAA"})
	if !strings.Contains(kh, "oldhost") || strings.Contains(kh, "stale") || !strings.Contains(kh, "# spark-pair-begin\n10.0.0.1") {
		t.Errorf("known_hosts = %q", kh)
	}

	home := t.TempDir()
	updates := PairStateUpdates("192.168", "spark-1=1 spark-2=2", map[string]string{"spark-1": "1.2.3.4"}, "2026-01-01", "0.24.0", []string{"spark-1", "spark-2"})
	if len(updates) < 4 || updates[0][0] != "base" || updates[1][0] != "roster" {
		t.Errorf("updates = %v", updates)
	}
	if err := PublishPairState(home, updates); err != nil {
		t.Fatalf("PublishPairState: %v", err)
	}
	raw, err := os.ReadFile(StatePathFor(home))
	if err != nil {
		t.Fatalf("read state: %v", err)
	}
	if !strings.Contains(string(raw), "roster=spark-1=1 spark-2=2\n") || !strings.HasSuffix(string(raw), "script_version=0.24.0\n") {
		t.Errorf("state = %q", raw)
	}
	payload := []byte("roster=spark-1=1\n")
	if err := PublishPairStatePayload(home, payload, strings.Repeat("0", 64)); err == nil || err.Error() != "State checksum mismatch" {
		t.Errorf("checksum err = %v, want mismatch", err)
	}
	sum := sha256.Sum256(payload)
	if err := PublishPairStatePayload(home, payload, hex.EncodeToString(sum[:])); err != nil {
		t.Errorf("good checksum err = %v", err)
	}
}

func TestMeshVerdicts(t *testing.T) {
	if got, err := MeshOwnership("direct", ""); err != nil || got != "direct" {
		t.Errorf("direct layout = %q %v", got, err)
	}
	if got, err := MeshOwnership("", "direct"); err != nil || got != "direct" {
		t.Errorf("direct store = %q %v", got, err)
	}
	if got, err := MeshOwnership("", ""); err != nil || got != "" {
		t.Errorf("clean = %q %v", got, err)
	}
	if _, err := MeshOwnership("", "bogus"); err == nil {
		t.Errorf("bogus ownership accepted")
	}
	if err := RejectManagedVerdict("h", "direct", "", false, false, false); err == nil ||
		err.Error() != "direct mesh configuration is registered; use the direct mesh pairing mode or roll it back first" {
		t.Errorf("direct reject = %v", err)
	}
	if err := RejectManagedVerdict("h", "", "", true, false, true); err == nil ||
		err.Error() != "remove the previously provisioned fabric before registering an existing one" {
		t.Errorf("existing arg reject = %v", err)
	}
	if err := RejectManagedVerdict("h", "", "existing", false, false, false); err == nil ||
		err.Error() != "existing fabric detected; use 'pair --existing-fabric' to keep its network configuration" {
		t.Errorf("existing layout reject = %v", err)
	}
	if err := RejectManagedVerdict("h", "", "", false, false, false); err != nil {
		t.Errorf("clean verdict err = %v", err)
	}
	if err := TakeoverVerdict(true, "0"); err == nil || err.Error() != "NVIDIA Sync owns this fabric; explicit takeover required" {
		t.Errorf("takeover = %v", err)
	}
	if err := TakeoverVerdict(true, "1"); err != nil {
		t.Errorf("took over err = %v", err)
	}
	if err := MeshWakeVerdict(true, false, false, false, "0", []string{"enp1"}); err == nil ||
		err.Error() != "Sync owns this fabric; direct handoff requires --takeover-sync" {
		t.Errorf("wake sync = %v", err)
	}
	if err := MeshWakeVerdict(false, true, false, false, "0", []string{"enp1"}); err == nil ||
		err.Error() != "refusing to replace a different provisioned fabric" {
		t.Errorf("wake netplan = %v", err)
	}
	if err := MeshWakeVerdict(false, false, false, false, "0", nil); err == nil || err.Error() != "no RoCE ports found" {
		t.Errorf("wake empty = %v", err)
	}
	if err := MeshWakeVerdict(false, false, false, false, "0", []string{"enp1"}); err != nil {
		t.Errorf("wake clean err = %v", err)
	}
	if !MeshLeaseExpired("applying", true, 1000, 900, 0, 0) {
		t.Errorf("same-boot deadline must expire")
	}
	if MeshLeaseExpired("staged", true, 1000, 900, 0, 0) {
		t.Errorf("staged must never expire")
	}
	if !MeshLeaseExpired("prepared", false, 10, 0, 500, 600) {
		t.Errorf("reboot wall expiry must fire")
	}
	if MeshLeaseExpired("prepared", false, 10, 0, 500, 400) {
		t.Errorf("reboot before wall expiry must not fire")
	}
	if !MeshLeaseExpired("applying", false, 10, 0, 9999, 0) {
		t.Errorf("reboot non-prepared must expire")
	}
}

func TestPeerPlans(t *testing.T) {
	plan, err := PlanPeerConnect("spark-2", "accept-new", "/tmp/ctl")
	if err != nil {
		t.Fatalf("connect err = %v", err)
	}
	joined := strings.Join(plan.ConnectArgs, " ")
	if !strings.Contains(joined, "-MNf") || !strings.Contains(joined, "-S /tmp/ctl") {
		t.Errorf("connect args = %v", plan.ConnectArgs)
	}
}

func TestRollbackPlans(t *testing.T) {
	sw := PairRollbackPlan([]string{"p1", "p2"}, false)
	if !sw.LocalFirst || sw.RetainHeadUntilPeersDone || len(sw.PeerSteps) != 2 {
		t.Errorf("switched plan = %+v", sw)
	}
	dir := PairRollbackPlan([]string{"192.168.50.11"}, true)
	if dir.LocalFirst || !dir.RetainHeadUntilPeersDone {
		t.Errorf("direct plan = %+v", dir)
	}
	steps, direct := SelfRollbackPlan("direct")
	if !direct || !strings.Contains(steps, "mesh_netplan_remove") {
		t.Errorf("self direct = %q %v", steps, direct)
	}
	if _, direct := SelfRollbackPlan(""); direct {
		t.Errorf("self switched flagged direct")
	}
}

func TestManualPairRollbackHoldsLockAndRetiresStage(t *testing.T) {
	for _, tc := range []struct {
		name       string
		exit       int
		transport  error
		wantRetain bool
	}{
		{name: "success"},
		{name: "confirmed command failure", exit: 1},
		{name: "connection lost before exit", exit: -1, transport: fmt.Errorf("connection lost"), wantRetain: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			home := t.TempDir()
			t.Setenv("HOME", home)
			t.Setenv("USER", "spark-test")
			remoteHome := t.TempDir()
			lockPath := filepath.Join(tx.LogDirFor(home), "mutation.lock")
			tryLock := func() error {
				f, err := os.OpenFile(lockPath, os.O_WRONLY, 0)
				if err != nil {
					return err
				}
				defer func() { _ = f.Close() }()
				return syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
			}
			originalSSH := sshRun
			t.Cleanup(func() { sshRun = originalSSH })
			var staged string
			sshRun = func(args []string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
				command := args[len(args)-1]
				if err := tryLock(); err != syscall.EWOULDBLOCK {
					t.Fatalf("mutation lock should block a second invocation during %q: %v", command, err)
				}
				switch {
				case strings.HasSuffix(command, "self --rollback"):
					matches, err := filepath.Glob(filepath.Join(remoteHome, ".spark-pair-logs", "peer.*", "dgx"))
					if err != nil || len(matches) != 1 {
						t.Fatalf("rollback stage = %v, %v", matches, err)
					}
					staged = matches[0]
					if _, err := os.Stat(staged); err != nil {
						t.Fatalf("stage unavailable while rolling back: %v", err)
					}
					return tc.exit, tc.transport
				case strings.HasPrefix(command, "env LC_ALL=C "):
					if tc.wantRetain && staged != "" {
						t.Fatal("cleanup attempted without a confirmed remote exit")
					}
					return runPeerFixture(t, remoteHome, peerFixtureArgs(t, command), stdin, stdout, stderr)
				default:
					t.Fatalf("unexpected remote command %q", command)
					return -1, nil
				}
			}
			f := &fakeRunner{reads: map[string][]byte{hostsPathFile: []byte("127.0.0.1 localhost\n")}}
			var stderr bytes.Buffer
			want := 0
			if tc.exit != 0 {
				want = 1
			}
			if code := pair(f, []string{"--rollback", "worker"}, io.Discard, &stderr); code != want {
				t.Fatalf("pair --rollback exit = %d, want %d; stderr: %s", code, want, &stderr)
			}
			if err := tryLock(); err != nil {
				t.Fatalf("mutation lock should be released after pair --rollback: %v", err)
			}
			_, err := os.Stat(staged)
			if tc.wantRetain {
				if err != nil || !strings.Contains(stderr.String(), staged) {
					t.Fatalf("stage = %q, stat = %v, stderr = %s", staged, err, &stderr)
				}
			} else if !os.IsNotExist(err) {
				t.Fatalf("stage %q remains after remote exit: %v", staged, err)
			}
		})
	}
}

func TestRollbackLocalLeavesNoRun(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	f := &fakeRunner{}
	var o, e bytes.Buffer
	code := RollbackLocal(f, &o, &e)
	// Empty fake: hosts read fails, so rollback fails, but it must not arm.
	if tx.HeldTx() != nil {
		t.Error("rollback held a transaction")
	}
	logDir := tx.LogDirFor(home)
	if _, err := os.Stat(filepath.Join(logDir, "active")); err == nil {
		t.Error("active pointer left behind")
	}
	if entries, _ := filepath.Glob(filepath.Join(logDir, "run-*")); len(entries) != 0 {
		t.Errorf("run dirs left: %v", entries)
	}
	// Next command must be able to arm.
	tr, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("arm after rollback: %v", err)
	}
	tr.Release()
	_ = code
}

func TestRollbackLocalHelperFailureDoesNotFallback(t *testing.T) {
	releaseHeld(t)
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := &fakeRunner{
		stats: map[string]statInfo{
			"/usr/local/sbin/dgx-net-reset": {kind: "file", mode: 0o755, uid: 0, gid: 0},
			hostsPathFile:                   {kind: "file", mode: 0o644, uid: 0, gid: 0},
		},
		reads: map[string][]byte{hostsPathFile: []byte("127.0.0.1 localhost\n")},
	}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "sudo" {
			for _, a := range args {
				if a == "/usr/local/sbin/dgx-net-reset" {
					return "", "helper failed", 1, nil
				}
			}
		}
		return "", "", 0, nil
	}
	var o, e bytes.Buffer
	if code := RollbackLocal(f, &o, &e); code != 1 {
		t.Errorf("code = %d, want 1 when helper fails", code)
	}
	// Direct rm fallback must not run when the helper exists.
	for _, c := range f.callsTo("sudo") {
		if len(c.Args) >= 1 && c.Args[0] == "rm" {
			t.Errorf("fallback rm ran despite helper failure: %q", c.Args)
		}
	}
}

func TestPairSelfEntryValidation(t *testing.T) {
	releaseHeld(t)
	t.Setenv("HOME", t.TempDir())
	f := &fakeRunner{}
	var o, e bytes.Buffer
	if code := pair(f, nil, &o, &e); code != 1 || !strings.Contains(e.String(), "Error: usage: pair") {
		t.Errorf("pair no args code=%d stderr=%q", code, e.String())
	}
	e.Reset()
	o.Reset()
	if code := pair(f, []string{"--mtu", "x", "p"}, &o, &e); code != 1 || !strings.Contains(e.String(), "Error: --mtu must be numeric") {
		t.Errorf("pair bad mtu code=%d stderr=%q", code, e.String())
	}
	e.Reset()
	o.Reset()
	if code := self(f, []string{"--direct", "1"}, &o, &e); code != 1 ||
		!strings.Contains(e.String(), "Error: direct provisioning must be coordinated") {
		t.Errorf("self direct code=%d stderr=%q", code, e.String())
	}
	e.Reset()
	o.Reset()
	if code := self(f, []string{"0"}, &o, &e); code != 1 || !strings.Contains(e.String(), "Error: usage: self") {
		t.Errorf("self node code=%d stderr=%q", code, e.String())
	}
	e.Reset()
	o.Reset()
	if code := self(f, []string{"--rollback"}, &o, &e); code != 1 ||
		!strings.Contains(o.String(), "Note: SSH keys") {
		t.Errorf("self rollback code=%d stdout=%q stderr=%q", code, o.String(), e.String())
	}
}

func TestPairSelfSafeEcho(t *testing.T) {
	releaseHeld(t)
	t.Setenv("HOME", t.TempDir())
	f := &fakeRunner{}
	var o, e bytes.Buffer
	if code := pair(f, []string{"--safe", "p"}, &o, &e); code != 1 ||
		!strings.Contains(o.String(), "(--safe = rfc1918") {
		t.Errorf("pair safe code=%d stdout=%q", code, o.String())
	}
}
