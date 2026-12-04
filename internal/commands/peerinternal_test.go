// Tests for the transaction-context internal commands in peerinternal.go.
// Every test runs the unexported helpers against fakeRunner (plus the
// ifaceScan/sshRun seams) with a temporary HOME; no real ssh, sudo or
// network is touched.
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
	"github.com/beardedeagle/dgx/internal/tx"
)

// runPeer sets HOME/SPARK_RUN_ID/USER, runs fn with the fake runner, and
// releases the held transaction after the test. It returns the exit code,
// captured streams, the temporary home and the held run directory.
func runPeer(t *testing.T, f *fakeRunner, fn func(r runner, out, serr *bytes.Buffer) int) (code int, out, serr, home, runDir string) {
	t.Helper()
	home = t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("SPARK_RUN_ID", "")
	t.Setenv("USER", "spark-test")
	t.Setenv("SPARK_BASE", "")
	t.Cleanup(func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	})
	var oBuf, eBuf bytes.Buffer
	code = fn(f, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		runDir = held.RunDir
	}
	return code, oBuf.String(), eBuf.String(), home, runDir
}

// withScan swaps the ifaceScan seam for one test.
func withScan(t *testing.T, parsed fabric.ParsedIfaces, err error) {
	t.Helper()
	orig := ifaceScan
	ifaceScan = func() (fabric.ParsedIfaces, error) { return parsed, err }
	t.Cleanup(func() { ifaceScan = orig })
}

// withSSHRun swaps the sshRun seam for the given host->host-seam map.
func withSSHRun(t *testing.T, replies map[string]string, failCode int) {
	t.Helper()
	orig := sshRun
	sshRun = func(args []string, _ io.Reader, stdout, stderr io.Writer) (int, error) {
		if len(args) < 2 {
			return failCode, fmt.Errorf("fake ssh: missing destination")
		}
		dest := args[len(args)-2]
		host := dest[strings.LastIndex(dest, "@")+1:]
		reply, ok := replies[host]
		if !ok && failCode != 0 {
			return failCode, nil
		}
		if stderr != nil {
			_, _ = stderr.Write([]byte(""))
		}
		if stdout != nil {
			_, _ = stdout.Write([]byte(reply))
		}
		return 0, nil
	}
	t.Cleanup(func() { sshRun = orig })
}

func TestPreparePeerCoordinatorFromSSH(t *testing.T) {
	t.Setenv("SSH_CONNECTION", "192.168.44.10 22 192.168.44.20 54321")
	f := &fakeRunner{}
	hosts := "192.168.44.10 spark-1-mgmt\n"
	code, _, serr, _, runDir := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return preparePeer(r, []string{"10.0.0.1", "/tmp/logs", "spark-1-mgmt"}, func() string { return hosts }, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	raw, err := os.ReadFile(filepath.Join(runDir, "coordinator"))
	if err != nil {
		t.Fatalf("read coordinator: %v", err)
	}
	if !strings.Contains(string(raw), "RUN_COORDINATOR=192.168.44.10") {
		t.Errorf("coordinator = %q, want SSH address", raw)
	}
	if !strings.Contains(string(raw), "RUN_COORD_ALIAS=spark-1-mgmt") {
		t.Errorf("alias missing: %q", raw)
	}
	if !strings.Contains(heldJournal(t), "_restore-snapshot") {
		t.Errorf("journal = %q, want restore inverses", heldJournal(t))
	}
}

func TestPreparePeerFallbackEmptySSH(t *testing.T) {
	t.Setenv("SSH_CONNECTION", "")
	f := &fakeRunner{}
	code, _, serr, _, runDir := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return preparePeer(r, []string{"10.0.0.1", "/tmp/logs", "spark-2-cx0"}, func() string { return "" }, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	raw, err := os.ReadFile(filepath.Join(runDir, "coordinator"))
	if err != nil {
		t.Fatalf("read coordinator: %v", err)
	}
	if !strings.Contains(string(raw), "RUN_COORDINATOR=10.0.0.1") {
		t.Errorf("coordinator = %q, want coordinator argument", raw)
	}
}

func TestPreparePeerFallbackMgmtEquals(t *testing.T) {
	t.Setenv("SSH_CONNECTION", "192.168.44.10 22")
	f := &fakeRunner{}
	hosts := "192.168.44.10 spark-1-mgmt\n"
	code, _, serr, _, runDir := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return preparePeer(r, []string{"spark-1-mgmt", "/tmp/logs", "spark-1-mgmt"}, func() string { return hosts }, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	raw, err := os.ReadFile(filepath.Join(runDir, "coordinator"))
	if err != nil {
		t.Fatalf("read coordinator: %v", err)
	}
	if !strings.Contains(string(raw), "RUN_COORDINATOR=spark-1-mgmt") {
		t.Errorf("coordinator = %q, want coordinator argument", raw)
	}
	if strings.Contains(string(raw), "RUN_COORDINATOR=192.") {
		t.Errorf("coordinator = %q, want argument not SSH", raw)
	}
}

func TestPreparePeerRoot(t *testing.T) {
	t.Setenv("SSH_CONNECTION", "")
	f := &fakeRunner{isRootVal: true}
	code, _, serr, _, runDir := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return preparePeer(r, []string{"10.0.0.1", "/tmp/logs", "a-cx0"}, func() string { return "" }, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: run as your regular user, not root/sudo (sudo is used internally).\n" {
		t.Errorf("stderr = %q", serr)
	}
	if runDir != "" {
		t.Errorf("runDir = %q, want empty (no arm)", runDir)
	}
}

// armTestRun creates a pending run under home and returns its log dir and id.
func armTestRun(t *testing.T, home string) (logDir, runID string) {
	t.Helper()
	logDir = tx.LogDirFor(home)
	tr, err := tx.Arm(logDir, "")
	if err != nil {
		t.Fatalf("arm: %v", err)
	}
	runID = tr.RunID
	tr.Release()
	return logDir, runID
}

func TestPrepareCommitHappy(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USER", "spark-test")
	_, runID := armTestRun(t, home)
	t.Setenv("SPARK_RUN_ID", runID)
	logDir := tx.LogDirFor(home)
	var out, serr bytes.Buffer
	code := prepareCommit(&out, &serr)
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr.String())
	}
	raw, err := os.ReadFile(filepath.Join(logDir, "run-"+runID, "prepared"))
	if err != nil {
		t.Fatalf("read prepared: %v", err)
	}
	if string(raw) != runID+"\n" {
		t.Errorf("prepared = %q", raw)
	}
	if held := tx.HeldTx(); held != nil {
		held.Release()
	}
}

func TestPrepareCommitMeshNetplan(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USER", "spark-test")
	logDir, runID := armTestRun(t, home)
	if err := os.WriteFile(filepath.Join(logDir, "run-"+runID, "mesh-netplan"), []byte("x\n"), 0o600); err != nil {
		t.Fatalf("write mesh-netplan: %v", err)
	}
	t.Setenv("SPARK_RUN_ID", runID)
	var out, serr bytes.Buffer
	code := prepareCommit(&out, &serr)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr.String() == "" {
		t.Errorf("stderr empty, want mesh guard diagnostic")
	}
	if _, err := os.Stat(filepath.Join(logDir, "run-"+runID, "prepared")); err == nil {
		t.Errorf("prepared written despite mesh-netplan")
	}
	if held := tx.HeldTx(); held != nil {
		held.Release()
	}
}

func TestPrepareCommitBadRun(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USER", "spark-test")
	t.Setenv("SPARK_RUN_ID", "not-a-run-id")
	var out, serr bytes.Buffer
	code := prepareCommit(&out, &serr)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr.String() == "" {
		t.Errorf("stderr empty, want load error")
	}
}

func TestCommitLocalHappy(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USER", "spark-test")
	logDir, runID := armTestRun(t, home)
	t.Setenv("SPARK_RUN_ID", runID)
	var out, serr bytes.Buffer
	code := commitLocal(&out, &serr)
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr.String())
	}
	decision, _, err := tx.DecisionRecord(logDir, runID)
	if err != nil {
		t.Fatalf("DecisionRecord: %v", err)
	}
	if decision != tx.DecisionAccepted {
		t.Errorf("decision = %q, want accepted", decision)
	}
	record, err := os.ReadFile(filepath.Join(logDir, "decision-"+runID))
	if err != nil {
		t.Fatalf("read decision: %v", err)
	}
	if string(record) != runID+" accepted done\n" {
		t.Errorf("decision record = %q, want accepted done", record)
	}
	if _, err := os.Stat(filepath.Join(logDir, "accepted-"+runID)); !os.IsNotExist(err) {
		t.Errorf("accepted dir retained: %v", err)
	}
	if held := tx.HeldTx(); held != nil {
		held.Release()
	}
}

func TestCommitLocalMissingRun(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USER", "spark-test")
	t.Setenv("SPARK_RUN_ID", "0123456789abcdef0123456789abcdef")
	var out, serr bytes.Buffer
	code := commitLocal(&out, &serr)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if held := tx.HeldTx(); held != nil {
		held.Release()
	}
}

func TestTrustLocalHappy(t *testing.T) {
	f := &fakeRunner{}
	trust := "192.168.55.10 spark-2,ssh-ed25519 AAAAC2sh AAA\n"
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return trustLocal(r, strings.NewReader(trust), out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	if len(f.writes) != 1 {
		t.Fatalf("writes = %d, want 1", len(f.writes))
	}
	wr := f.writes[0]
	want := "\n# spark-pair-begin\n" + trust + "# spark-pair-end\n"
	if string(wr.Content) != want {
		t.Errorf("content = %q, want %q", wr.Content, want)
	}
	if wr.Mode != 0o644 || wr.Elevated {
		t.Errorf("mode/elevated = %o/%v, want 0644/false", wr.Mode, wr.Elevated)
	}
	if !strings.Contains(heldJournal(t), "_restore-snapshot") {
		t.Errorf("journal = %q", heldJournal(t))
	}
}

func TestTrustLocalStripOldBlock(t *testing.T) {
	f := &fakeRunner{stats: map[string]statInfo{}, reads: map[string][]byte{}}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		kh := filepath.Join(os.Getenv("HOME"), ".ssh", "known_hosts")
		old := "192.168.55.99 spark-old,ssh-ed25519 OLD\n# spark-pair-begin\n192.168.55.10 spark-2,ssh-ed25519 OLD\n# spark-pair-end\n"
		f.stats[kh] = statInfo{kind: "file", mode: 0o644, uid: 1000, gid: 1000}
		f.reads[kh] = []byte(old)
		return trustLocal(r, strings.NewReader("new-trust\n"), out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	if len(f.writes) != 1 {
		t.Fatalf("writes = %d, want 1", len(f.writes))
	}
	got := string(f.writes[0].Content)
	want := "192.168.55.99 spark-old,ssh-ed25519 OLD\n\n# spark-pair-begin\nnew-trust\n# spark-pair-end\n"
	if got != want {
		t.Errorf("content = %q, want %q", got, want)
	}
}

func TestCheckPairNetworkDirect(t *testing.T) {
	f := &fakeRunner{}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return rejectCheck(r, "switched", "direct", "", serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: direct mesh configuration is registered; use the direct mesh pairing mode or roll it back first\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestCheckPairNetworkRemoveFabric(t *testing.T) {
	f := &fakeRunner{stats: map[string]statInfo{netplanFile: {kind: "file", mode: 0o644}}}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return rejectCheck(r, "existing", "", "", serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: remove the previously provisioned fabric before registering an existing one\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestCheckPairNetworkExistingDetected(t *testing.T) {
	f := &fakeRunner{stats: map[string]statInfo{syncNetplanFile: {kind: "file", mode: 0o644}}}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return rejectCheck(r, "switched", "", "existing", serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: existing fabric detected; use 'pair --existing-fabric' to keep its network configuration\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestCheckPairNetworkOK(t *testing.T) {
	f := &fakeRunner{}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return rejectCheck(r, "switched", "", "", serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	if serr != "" {
		t.Errorf("stderr = %q, want empty", serr)
	}
}

func TestRegisterExistingInvalid(t *testing.T) {
	f := &fakeRunner{}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return registerExisting(r, []string{"0", "eth0", "spark-2-mgmt", "192.168.55.11 spark-2-mgmt"}, func() string { return "" }, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: invalid existing fabric registration\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestRegisterExistingConflict(t *testing.T) {
	f := &fakeRunner{}
	hosts := "192.168.55.11 spark-2-mgmt\n"
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return registerExisting(r, []string{"2", "eth0", "spark-2-mgmt", "192.168.55.99 spark-2-mgmt"}, func() string { return hosts }, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: existing fabric aliases are invalid or conflict with /etc/hosts\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestRegisterExistingHappy(t *testing.T) {
	withScan(t, fabric.ParsedIfaces{Ifaces: []string{"eno1"}, Devs: []string{"mlx5_0"}}, nil)
	f := &fakeRunner{stats: map[string]statInfo{}, reads: map[string][]byte{}, files: map[string]bool{}}
	hostname, _ := os.Hostname()
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "ip" {
			return "2: eno1 inet 192.168.55.20/24 brd 192.168.55.255 scope global eno1\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, out, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		priv, pub := SharedKeyPaths(os.Getenv("HOME"))
		f.reads[pub] = []byte("ssh-ed25519 AAAAC2sh test\n")
		f.reads[hostsPathFile] = []byte("# spark-pair-begin\n192.168.55.10 " + hostname + "-mgmt\n# spark-pair-end\n")
		f.files[priv] = false
		hostsContent := "# spark-pair-begin\n192.168.55.10 " + hostname + "-mgmt\n# spark-pair-end\n"
		block := "# spark-pair-begin\n192.168.55.11 spark-2-mgmt\n192.168.55.21 spark-2-cx0\n# spark-pair-end"
		return registerExisting(r, []string{"2", "eth0", "spark-2-mgmt", block}, func() string { return hostsContent }, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	if !strings.Contains(out, "Updated /etc/hosts with pair names") {
		t.Errorf("stdout = %q, want Updated line", out)
	}
	if !strings.Contains(out, "Wrote ") {
		t.Errorf("stdout = %q, want Wrote line", out)
	}
	foundHosts := false
	for _, w := range f.writes {
		if w.Path == "/etc/hosts" {
			foundHosts = true
			if !strings.Contains(string(w.Content), "spark-2-mgmt") {
				t.Errorf("hosts write = %q", w.Content)
			}
		}
	}
	if !foundHosts {
		t.Errorf("no hosts write; writes = %v", f.writes)
	}
	if len(f.callsTo("ssh-keygen")) != 1 {
		t.Errorf("ssh-keygen calls = %d, want 1", len(f.callsTo("ssh-keygen")))
	}
}

func TestVerifyExistingHappy(t *testing.T) {
	hostname, _ := os.Hostname()
	hosts := "# spark-pair-begin\n192.168.55.10 " + hostname + "-mgmt\n192.168.55.20 " + hostname + "-cx0\n192.168.55.11 spark-2-mgmt\n192.168.55.21 spark-2-cx0\n# spark-pair-end\n"
	withSSHRun(t, map[string]string{"spark-2-mgmt": "spark-2\n", "spark-2-cx0": "spark-2\n"}, 1)
	f := &fakeRunner{}
	code, out, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		if err := PublishPairState(os.Getenv("HOME"), [][2]string{{"fabric_layout", "existing"}, {"management_iface", "eth0"}}); err != nil {
			t.Fatalf("state: %v", err)
		}
		return verifyExisting(r, func() string { return hosts }, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	if !strings.Contains(out, "  192.168.55.21 -> spark-2") {
		t.Errorf("stdout = %q", out)
	}
}

func TestVerifyExistingAuthFail(t *testing.T) {
	hostname, _ := os.Hostname()
	hosts := "# spark-pair-begin\n192.168.55.10 " + hostname + "-mgmt\n192.168.55.20 " + hostname + "-cx0\n192.168.55.11 spark-2-mgmt\n192.168.55.21 spark-2-cx0\n# spark-pair-end\n"
	withSSHRun(t, map[string]string{}, 1)
	f := &fakeRunner{}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		if err := PublishPairState(os.Getenv("HOME"), [][2]string{{"fabric_layout", "existing"}, {"management_iface", "eth0"}}); err != nil {
			t.Fatalf("state: %v", err)
		}
		return verifyExisting(r, func() string { return hosts }, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: cannot authenticate to spark-2-mgmt over management\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestVerifyExistingIdentityMismatch(t *testing.T) {
	hostname, _ := os.Hostname()
	hosts := "# spark-pair-begin\n192.168.55.10 " + hostname + "-mgmt\n192.168.55.20 " + hostname + "-cx0\n192.168.55.11 spark-2-mgmt\n192.168.55.21 spark-2-cx0\n# spark-pair-end\n"
	withSSHRun(t, map[string]string{"spark-2-mgmt": "evil\n"}, 1)
	f := &fakeRunner{}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		if err := PublishPairState(os.Getenv("HOME"), [][2]string{{"fabric_layout", "existing"}, {"management_iface", "eth0"}}); err != nil {
			t.Fatalf("state: %v", err)
		}
		return verifyExisting(r, func() string { return hosts }, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: unexpected host identity for spark-2-mgmt: evil\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestDockerGroupAlreadyMember(t *testing.T) {
	f := &fakeRunner{}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "id" {
			return "spark-test docker adm\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return dockerGroup(r, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	if len(f.callsTo("sudo")) != 0 {
		t.Errorf("sudo calls = %d, want none when already member", len(f.callsTo("sudo")))
	}
}

func TestDockerGroupAddsMember(t *testing.T) {
	f := &fakeRunner{}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		switch name {
		case "id":
			return "spark-test adm\n", "", 0, nil
		case "getent":
			return "", "", 2, nil
		case "sudo":
			return "", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return dockerGroup(r, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	if !strings.Contains(heldJournal(t), "remove_docker_membership") {
		t.Errorf("journal = %q", heldJournal(t))
	}
	assertArgv(t, f, "sudo", 0, "groupadd", "docker")
	assertArgv(t, f, "sudo", 1, "usermod", "-aG", "docker", "spark-test")
}

func TestRefreshEnvHappy(t *testing.T) {
	withScan(t, fabric.ParsedIfaces{Ifaces: []string{"enoAA", "enoBB"}, Devs: []string{"mlx5_0", "mlx5_1"}}, nil)
	f := &fakeRunner{look: map[string]bool{"show_gids": true}}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name == "show_gids" {
			return "mlx5_0 0 5 v2 0\nmlx5_1 0 5 v2 0\n", "", 0, nil
		}
		return "", "", 0, nil
	}
	code, out, serr, home, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		if err := os.WriteFile(filepath.Join(os.Getenv("HOME"), ".spark-fabric.env"), []byte("export SPARK_NODE_INDEX=2\n"), 0o600); err != nil {
			t.Fatalf("write env: %v", err)
		}
		return refreshEnv(r, func() string { return "" }, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	if !strings.Contains(out, "Detected 2 Up interface(s): enoAA enoBB") {
		t.Errorf("stdout = %q, want Detected line", out)
	}
	if !strings.Contains(out, "Wrote ") {
		t.Errorf("stdout = %q, want Wrote line", out)
	}
	var envWrite *writeRecord
	for i := range f.writes {
		if f.writes[i].Path == filepath.Join(home, ".spark-fabric.env") {
			envWrite = &f.writes[i]
			break
		}
	}
	if envWrite == nil {
		t.Fatalf("no env write; writes = %v", f.writes)
	}
	body := string(envWrite.Content)
	for _, want := range []string{
		"export SPARK_NODE_INDEX=2",
		"export SPARK_FABRIC_IP0=\"192.168.100.11\"",
		"export SPARK_FABRIC_IP1=\"192.168.101.11\"",
		"export NCCL_SOCKET_IFNAME=\"enoAA\"",
		"export NCCL_IB_HCA=\"=mlx5_0,mlx5_1\"",
		"export NCCL_IB_MERGE_NICS=1",
		"export NCCL_IB_GID_INDEX=5",
		"export UCX_NET_DEVICES=\"enoAA\"",
		"export VLLM_HOST_IP=\"192.168.100.11\"",
	} {
		if !strings.Contains(body, want) {
			t.Errorf("env missing %q\n%s", want, body)
		}
	}
}

func TestRefreshEnvUnknownNode(t *testing.T) {
	withScan(t, fabric.ParsedIfaces{Ifaces: []string{"enoAA"}, Devs: []string{"mlx5_0"}}, nil)
	f := &fakeRunner{}
	code, out, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return refreshEnv(r, func() string { return "" }, out, serr)
	})
	if code != 0 {
		t.Fatalf("code = %d, stderr %q", code, serr)
	}
	if !strings.Contains(out, "(node index unknown; run 'pair' first; skipping env file)") {
		t.Errorf("stdout = %q", out)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none", len(f.writes))
	}
}

func TestRefreshEnvEmptyScan(t *testing.T) {
	withScan(t, fabric.ParsedIfaces{}, fmt.Errorf("netlink: scan ibdev netdevs: no interfaces Up"))
	f := &fakeRunner{}
	code, _, serr, _, _ := runPeer(t, f, func(r runner, out, serr *bytes.Buffer) int {
		return refreshEnv(r, func() string { return "" }, out, serr)
	})
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: ibdev2netdev missing; run 'install-deps' on the DGX Spark.\n" {
		t.Errorf("stderr = %q", serr)
	}
}
