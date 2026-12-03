// Tests for the pair/self orchestration (orchestrate.go) against
// fakeRunner: route conflict inspection, base restoration/picking, netplan
// publish ordering, fabric trust bytes, peer verification, and the local
// node configuration path. No live hosts, no real ssh, no netplan apply.
package commands

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/state"
	"github.com/beardedeagle/dgx/internal/tx"
)

func routeRunner(routes string, fail bool) *fakeRunner {
	f := &fakeRunner{}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "ip" {
			if fail {
				return "", "boom", 1, nil
			}
			return routes, "", 0, nil
		}
		return "", "", 0, nil
	}
	return f
}

const clearRoutes = `[{"dst":"default","dev":"eth0"},{"dst":"172.20.0.0/16","dev":"eth0"}]`

const conflictRoutes = `[{"dst":"192.168.100.0/24","dev":"eth0"}]`

func TestRouteConflictClear(t *testing.T) {
	conflict, err := routeConflict(routeRunner(clearRoutes, false), "192.168.100.0/24", []string{"enP1p2s0"})
	if err != nil || conflict {
		t.Errorf("conflict = %v, err = %v, want clear", conflict, err)
	}
}

func TestRouteConflictBlocking(t *testing.T) {
	conflict, err := routeConflict(routeRunner(conflictRoutes, false), "192.168.100.0/24", []string{"enP1p2s0"})
	if err != nil || !conflict {
		t.Errorf("conflict = %v, err = %v, want blocking", conflict, err)
	}
}

func TestRouteConflictQSFPOnly(t *testing.T) {
	routes := `[{"dst":"192.168.100.0/24","dev":"enP1p2s0"}]`
	conflict, err := routeConflict(routeRunner(routes, false), "192.168.100.0/24", []string{"enP1p2s0"})
	if err != nil || conflict {
		t.Errorf("conflict = %v, err = %v, want clear (QSFP-owned route)", conflict, err)
	}
}

func TestRouteConflictInspectFailure(t *testing.T) {
	if _, err := routeConflict(routeRunner("", true), "192.168.100.0/24", []string{"enP1p2s0"}); err == nil {
		t.Error("want inspection error")
	}
}

func TestCheckSubnetConflicts(t *testing.T) {
	f := routeRunner(conflictRoutes, false)
	if err := checkSubnetConflicts(f, "192.168", []string{"enP1p2s0"}); err == nil ||
		!strings.Contains(err.Error(), "overlaps an existing non-QSFP or blocking route") {
		t.Errorf("err = %v, want overlap die", err)
	}
}

func TestPickRfc1918Base(t *testing.T) {
	f := &fakeRunner{}
	calls := 0
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name != "ip" {
			return "", "", 0, nil
		}
		// First probe (10.200.x) is blocked; later bases are clear.
		calls++
		if calls == 1 {
			return `[{"dst":"10.200.100.0/24","dev":"eth0"}]`, "", 0, nil
		}
		return clearRoutes, "", 0, nil
	}
	base, err := pickRfc1918Base(f, []string{"enP1p2s0"})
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
	f := routeRunner(clearRoutes, false)
	var out, serr bytes.Buffer
	if err := writeNetplan(f, tr, "192.168", 2, []string{"enP1p2s0"}, "9000", &out); err != nil {
		t.Fatalf("writeNetplan: %v", err)
	}
	// Journal-before-write: the netplan-apply inverse is journaled.
	journal := journalText(t, tr)
	if !strings.Contains(journal, "sudo netplan apply") {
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
	f := routeRunner(clearRoutes, false)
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
	f := routeRunner(clearRoutes, false)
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
	f := routeRunner(clearRoutes, false)
	f.look = map[string]bool{"show_gids": true}
	f.reads = map[string][]byte{"/etc/hosts": []byte("127.0.0.1 localhost\n")}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "ip" {
			return clearRoutes, "", 0, nil
		}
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
