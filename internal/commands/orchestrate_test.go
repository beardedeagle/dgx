// Tests for the pair/self orchestration (orchestrate.go) against
// fakeRunner: route conflict inspection, base restoration/picking, netplan
// publish ordering, fabric trust bytes, peer verification, and the local
// node configuration path. No live hosts, no real ssh, no netplan apply.
package commands

import (
	"bytes"
	"fmt"
	"io"
	"net/netip"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

func TestCheckSubnetConflicts(t *testing.T) {
	subnet := netip.MustParsePrefix("192.168.100.0/24")
	for _, tc := range []struct {
		name     string
		route    netlink.Route
		conflict bool
	}{
		{"default", netlink.Route{Destination: netip.MustParsePrefix("0.0.0.0/0"), Output: 1, Type: netlink.RouteUnicast}, false},
		{"management overlap", netlink.Route{Destination: subnet, Output: 1, Type: netlink.RouteUnicast}, true},
		{"owned local route", netlink.Route{Destination: subnet, Output: 2, Type: netlink.RouteLocal}, false},
		{"fabric multipath", netlink.Route{Destination: subnet, Nexthops: []int32{2, 3}, Type: netlink.RouteUnicast}, false},
		{"mixed multipath", netlink.Route{Destination: subnet, Nexthops: []int32{2, 1}, Type: netlink.RouteUnicast}, true},
		{"unknown nexthop", netlink.Route{Destination: subnet, Nexthops: []int32{2, 99}, Type: netlink.RouteUnicast}, true},
		{"blocking route", netlink.Route{Destination: subnet, Type: 6}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &fakeRunner{
				linksFound: []netlink.Link{{Index: 1, Name: "eth0"}, {Index: 2, Name: "rail0"}, {Index: 3, Name: "rail1"}},
				routes:     map[bool][]netlink.Route{false: {tc.route}},
			}
			err := checkSubnetConflicts(f, "192.168", []string{"rail0", "rail1"})
			if tc.conflict {
				if err == nil || !strings.Contains(err.Error(), "overlaps an existing non-QSFP or blocking route") {
					t.Fatalf("expected route conflict, got %v", err)
				}
			} else if err != nil {
				t.Fatal(err)
			}
		})
	}
	f := &fakeRunner{routeErr: fmt.Errorf("route dump interrupted")}
	if err := checkSubnetConflicts(f, "192.168", []string{"rail0"}); err == nil || !strings.Contains(err.Error(), "refusing subnet selection") {
		t.Fatalf("expected refusal after failed inspection, got %v", err)
	}
}

func TestPickRfc1918Base(t *testing.T) {
	f := &fakeRunner{
		routes: map[bool][]netlink.Route{false: {{Destination: netip.MustParsePrefix("10.200.100.0/24"), Output: 1, Type: netlink.RouteUnicast}}},
	}
	base, err := pickRfc1918Base(f, []string{"rail0"})
	if err != nil || base != "10.201" {
		t.Errorf("base = %q, err = %v, want 10.201", base, err)
	}
}

func TestRestoreBasePrecedence(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_BASE", "")
	ledger, err := state.Load(filepath.Join(home, ".spark-pair-state"))
	if err != nil {
		t.Fatal(err)
	}
	if err := ledger.Set("base", "192.168"); err != nil {
		t.Fatal(err)
	}
	if err := ledger.Publish(""); err != nil {
		t.Fatal(err)
	}
	if got := restoreBase(); got != "192.168" {
		t.Errorf("state restore = %q, want 192.168", got)
	}
	t.Setenv("SPARK_BASE", "10.44")
	if got := restoreBase(); got != "10.44" {
		t.Errorf("env restore = %q, want 10.44", got)
	}
}

func TestRestoreBaseEnvFile(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_BASE", "")
	if err := os.WriteFile(filepath.Join(home, ".spark-fabric.env"),
		[]byte("export SPARK_FABRIC_IP0=\"10.200.100.11\"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := restoreBase(); got != "10.200" {
		t.Errorf("env file restore = %q, want 10.200", got)
	}
}

func TestWriteNetplanOrdering(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	tr, err := tx.Arm(tx.LogDirFor(home), "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { tr.Release() })
	f := &fakeRunner{}
	var out, serr bytes.Buffer
	if err := writeNetplan(f, tr, "192.168", 2, []string{"enP1p2s0"}, "9000", &out); err != nil {
		t.Fatalf("writeNetplan: %v", err)
	}
	// Journal-before-write: the netplan-apply inverse is journaled.
	journal := journalText(t, tr)
	if !strings.Contains(journal, "apply_netplan") {
		t.Errorf("journal = %q, want sudo netplan apply journaled", journal)
	}
	// Published through the elevated path with mode 600.
	var wrote *writeRecord
	for i := range f.writes {
		if f.writes[i].Path == netplanFile {
			wrote = &f.writes[i]
		}
	}
	if wrote == nil || !wrote.Elevated || wrote.Mode != 0o600 {
		t.Errorf("wrote = %+v, want elevated 0600 netplan", wrote)
	}
	if !strings.Contains(string(wrote.Content), "mtu: 9000") {
		t.Errorf("content missing mtu:\n%s", wrote.Content)
	}
	if len(f.callsTo("sudo")) == 0 {
		t.Error("want sudo netplan apply call")
	}
	if !strings.Contains(out.String(), "Applied "+netplanFile+" (mtu 9000):") {
		t.Errorf("stdout = %q", out.String())
	}
	if serr.Len() != 0 {
		t.Errorf("stderr = %q, want empty", serr.String())
	}
}

func TestBuildFabricTrust(t *testing.T) {
	dir := t.TempDir()
	key1 := "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl test"
	if err := os.WriteFile(filepath.Join(dir, "hostkeys-1"), []byte(key1+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := buildFabricTrust(dir, "spark-1=1", []string{"enP1p2s0"}, "192.168")
	if err != nil {
		t.Fatal(err)
	}
	want := "spark-1-cx0,192.168.100.10 " + key1 + "\n"
	if got != want {
		t.Errorf("trust = %q, want %q", got, want)
	}
}

func TestVerifyPeersHappy(t *testing.T) {
	f := &fakeRunner{}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		switch name {
		case "ping":
			return "", "", 0, nil
		case "ethtool":
			return "Speed: 200000Mb/s\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	withSSHRun(t, map[string]string{"192.168.100.11": "spark-2"}, 0)
	var out, serr bytes.Buffer
	if code := verifyPeers(f, "spark-2=2", "192.168", []string{"enP1p2s0"}, &out, &serr); code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr.String())
	}
	if !strings.Contains(out.String(), "192.168.100.11  ->  spark-2") {
		t.Errorf("stdout = %q, want identity line", out.String())
	}
	if !strings.Contains(out.String(), "negotiated 200000Mb/s") {
		t.Errorf("stdout = %q, want speed line", out.String())
	}
}

func TestVerifyPeersPingFailure(t *testing.T) {
	f := &fakeRunner{}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "ping" {
			return "", "", 1, nil
		}
		return "", "", 0, nil
	}
	withSSHRun(t, map[string]string{}, 0)
	var out, serr bytes.Buffer
	code := verifyPeers(f, "spark-2=2", "192.168", []string{"enP1p2s0"}, &out, &serr)
	if code != 1 || !strings.Contains(serr.String(), "cannot ping 192.168.100.11") {
		t.Errorf("code = %d, stderr = %q, want ping die", code, serr.String())
	}
}

func TestVerifyPeersIdentityMismatch(t *testing.T) {
	f := &fakeRunner{}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "ping" {
			return "", "", 0, nil
		}
		return "", "", 0, nil
	}
	withSSHRun(t, map[string]string{"192.168.100.11": "spark-9"}, 0)
	var out, serr bytes.Buffer
	code := verifyPeers(f, "spark-2=2", "192.168", []string{"enP1p2s0"}, &out, &serr)
	if code != 1 || !strings.Contains(serr.String(), "SSH identity at 192.168.100.11 changed from spark-2 to spark-9") {
		t.Errorf("code = %d, stderr = %q, want identity die", code, serr.String())
	}
}

func TestSSHHostnameFirstPairFallback(t *testing.T) {
	// First attempt (strict BatchMode) fails; the fallback must switch to
	// accept-new interactive (no BatchMode) and succeed.
	var attempts [][]string
	orig := sshRun
	sshRun = func(args []string, _ io.Reader, stdout, stderr io.Writer) (int, error) {
		attempts = append(attempts, append([]string(nil), args...))
		if len(attempts) == 1 {
			return -1, fmt.Errorf("strict dial failed")
		}
		if stdout != nil {
			_, _ = stdout.Write([]byte("spark-9\n"))
		}
		return 0, nil
	}
	t.Cleanup(func() { sshRun = orig })
	name, ok := sshHostname("spark", "spark-9")
	if !ok || name != "spark-9" {
		t.Fatalf("name = %q, ok = %v, want spark-9", name, ok)
	}
	if len(attempts) != 2 {
		t.Fatalf("attempts = %d, want 2", len(attempts))
	}
	joined := strings.Join(attempts[1], " ")
	if !strings.Contains(joined, "accept-new") || strings.Contains(joined, "BatchMode") {
		t.Errorf("second attempt = %q, want accept-new interactive (no BatchMode)", joined)
	}
}

func TestSSHHostnameBothFail(t *testing.T) {
	orig := sshRun
	sshRun = func(args []string, _ io.Reader, stdout, stderr io.Writer) (int, error) {
		return -1, fmt.Errorf("unreachable")
	}
	t.Cleanup(func() { sshRun = orig })
	if _, ok := sshHostname("spark", "nope"); ok {
		t.Error("ok = true, want false when both attempts fail")
	}
}

func TestPairSelfExtraArgs(t *testing.T) {
	flags := PairFlags{HardenSudo: true, HardenSshd: true, MTU: "9000"}
	got := pairSelfExtraArgs(flags)
	want := []string{"--harden-sudo", "--harden-sshd", "--mtu", "9000"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("extra = %q, want %q", got, want)
	}
}

func TestPairPreflightRetiresStagedPeers(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USER", "spark-test")
	t.Setenv("SPARK_RUN_ID", "")
	t.Setenv("SPARK_BASE", "")
	tr, err := tx.Arm(tx.LogDirFor(home), "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(tr.Release)

	remoteHomes := map[string]string{
		"worker-a": filepath.Join(t.TempDir(), "remote home"),
		"worker-b": filepath.Join(t.TempDir(), "remote home"),
	}
	for _, home := range remoteHomes {
		if err := os.Mkdir(home, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	stages := make(map[string]string)
	previousStaged, previousSSH := peerStaged, sshRun
	peerStaged = map[string]string{}
	t.Cleanup(func() {
		peerStaged, sshRun = previousStaged, previousSSH
	})
	sshRun = func(args []string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
		command := args[len(args)-1]
		target := strings.TrimPrefix(args[len(args)-2], "spark-test@")
		switch {
		case command == "hostname":
			_, err := fmt.Fprintln(stdout, target+"-fixture")
			return 0, err
		case command == "printenv SSH_CONNECTION":
			_, err := fmt.Fprintln(stdout, "192.0.2.1 58344 192.0.2.2 22")
			return 0, err
		case strings.HasPrefix(command, "find /etc/ssh "):
			_, err := fmt.Fprint(stdout, "/etc/ssh/ssh_host_ed25519_key.pub\x00")
			return 0, err
		case strings.HasPrefix(command, "cat -- /etc/ssh/"):
			_, err := fmt.Fprintln(stdout, "fixture host key")
			return 0, err
		case strings.Contains(command, "_check-pair-network"):
			matches, err := filepath.Glob(filepath.Join(remoteHomes[target], ".spark-pair-logs", "peer.*"))
			if err != nil || len(matches) != 1 {
				t.Fatalf("%s remote stages = %v, %v", target, matches, err)
			}
			stages[target] = matches[0]
			if target == "worker-b" {
				return 1, nil
			}
			return 0, nil
		case strings.HasPrefix(command, "env LC_ALL=C "):
			return runPeerFixture(t, remoteHomes[target], peerFixtureArgs(t, command), stdin, stdout, stderr)
		default:
			t.Errorf("unexpected peer command: %s", command)
			return 1, nil
		}
	}
	f := &fakeRunner{runFn: func(name string, _ []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "ibdev2netdev" {
			return "mlx5_0 port 1 ==> rail0 (Up)\n", "", 0, nil
		}
		return "", "", 0, nil
	}}
	var stderr bytes.Buffer
	flags := PairFlags{Positional: []string{"worker-a", "worker-b"}}
	if code := pairOrchestrate(f, flags, tr, fabric.ParsedIfaces{Ifaces: []string{"eno1"}, Devs: []string{"mlx5_0"}}, io.Discard, &stderr); code != 1 {
		t.Fatalf("pair exit = %d, stderr = %q", code, stderr.String())
	}
	if !strings.Contains(stderr.String(), "cannot use switched pairing on worker-b") ||
		strings.Contains(stderr.String(), "Could not remove all preflight") {
		t.Fatalf("stderr = %q", stderr.String())
	}
	if len(stages) != 2 {
		t.Fatalf("created stages = %v, want one on each peer", stages)
	}
	sshRun = func(_ []string, _ io.Reader, _, _ io.Writer) (int, error) {
		return 1, fmt.Errorf("peer disconnected after preflight")
	}
	for target, dir := range stages {
		if _, err := os.Stat(dir); !os.IsNotExist(err) {
			t.Errorf("%s stage remains after preflight: %v", target, err)
		}
		if err := cleanupRecordedPeerStage(tr.RunDir, target, filepath.Join(dir, "dgx"), io.Discard); err != nil {
			t.Errorf("retry cleanup on %s: %v", target, err)
		}
	}
}

func TestSelfOrchestrateHappy(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_BASE", "192.168")
	t.Setenv("USER", "spark-test")
	tr, err := tx.Arm(tx.LogDirFor(home), "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { tr.Release() })
	f := &fakeRunner{}
	f.look = map[string]bool{"show_gids": true}
	f.reads = map[string][]byte{"/etc/hosts": []byte("127.0.0.1 localhost\n")}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "show_gids" {
			return "mlx5_0 0 5 v2 0\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	parsed := fabric.ParsedIfaces{Ifaces: []string{"enoAA"}, Devs: []string{"mlx5_0"}}
	flags := PairFlags{Roster: "spark-1=1 spark-2=2"}
	var out, serr bytes.Buffer
	if code := selfOrchestrate(f, flags, 2, parsed, tr, &out, &serr); code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr.String())
	}
	var netplanWrite *writeRecord
	var envWrite *writeRecord
	for i := range f.writes {
		if f.writes[i].Path == netplanFile {
			netplanWrite = &f.writes[i]
		}
		if strings.HasSuffix(f.writes[i].Path, ".spark-fabric.env") {
			envWrite = &f.writes[i]
		}
	}
	if netplanWrite == nil || !netplanWrite.Elevated {
		t.Error("want elevated netplan write")
	}
	if envWrite == nil || !strings.Contains(string(envWrite.Content), "export SPARK_NODE_INDEX=2") {
		t.Error("want fabric env write with node index")
	}
	if !strings.Contains(out.String(), "This box is now node 2.") {
		t.Errorf("stdout = %q, want completion line", out.String())
	}
}
func TestExistingInventoryFeedsFreshRegistration(t *testing.T) {
	const local = "192.0.2.1"
	const localAddress = `[{"ifname":"eth0","addr_info":[{"local":"192.0.2.1","prefixlen":24,"scope":"global"}]},{"ifname":"rail0","addr_info":[{"local":"10.10.0.1","prefixlen":24,"scope":"global"}]}]`
	withScan(t, fabric.ParsedIfaces{Links: []fabric.IfaceLink{{Dev: "mlx5_0", Iface: "rail0"}}}, nil)
	f := &fakeRunner{
		linksFound: []netlink.Link{{Index: 1, Name: "eth0"}, {Index: 2, Name: "rail0"}},
		addresses:  []netlink.Addr{{Index: 1, IPv4: local, PrefixLen: 24}, {Index: 2, IPv4: "10.10.0.1", PrefixLen: 24}},
	}
	data, err := captureExistingInventory(f, local)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "inventory-1"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	peer := local + " 42000 192.0.2.2 22\nmlx5_0=rail0\n" +
		strings.NewReplacer(local, "192.0.2.2", "10.10.0.1", "10.10.0.2").Replace(localAddress)
	if err := os.WriteFile(filepath.Join(dir, "inventory-2"), []byte(peer), 0o600); err != nil {
		t.Fatal(err)
	}
	control, err := fabric.PlanExistingFabric(dir, "head=1 worker=2")
	if err != nil || control != "eth0" {
		t.Fatalf("control interface = %q, %v", control, err)
	}
	hosts, err := os.ReadFile(filepath.Join(dir, "existing-hosts-1"))
	const want = "# spark-pair-begin\n192.0.2.1 head-mgmt\n192.0.2.2 worker-mgmt\n10.10.0.2 worker-cx0\n# spark-pair-end\n"
	if err != nil || string(hosts) != want {
		t.Fatalf("planned head hosts = %q, %v", hosts, err)
	}
}
