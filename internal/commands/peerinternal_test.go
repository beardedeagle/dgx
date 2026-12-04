// Tests for the transaction-context internal commands in peerinternal.go.
// Every test runs the unexported helpers against fakeRunner (plus the
// ifaceScan/sshRun seams) with a temporary HOME; no real ssh, sudo or
// network is touched.
package commands

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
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

func peerFixtureArgs(t *testing.T, command string) []string {
	t.Helper()
	if !strings.HasPrefix(command, "env LC_ALL=C ") {
		t.Fatalf("unexpected bootstrap command: %q", command)
	}
	raw, err := exec.Command("sh", "-c", "printf '%s\\0' "+command).Output()
	if err != nil {
		t.Fatal(err)
	}
	return strings.Split(strings.TrimSuffix(string(raw), "\x00"), "\x00")[2:]
}

// runPeerFixture emulates the Linux bootstrap executables against a
// temporary home so the stage fixtures also run on a Mac.
func runPeerFixture(t *testing.T, home string, args []string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
	t.Helper()
	path := func(value string) string {
		rel, err := filepath.Rel(home, value)
		if err != nil || rel == ".." || strings.HasPrefix(rel, "../") {
			t.Fatalf("bootstrap command escaped fixture home: %q", value)
		}
		return value
	}
	last := args[len(args)-1]
	var err error
	switch args[0] {
	case "printenv":
		_, err = fmt.Fprintln(stdout, home)
	case "id":
		_, err = fmt.Fprintln(stdout, os.Geteuid())
	case "stat":
		var info os.FileInfo
		info, err = os.Lstat(path(last))
		if err == nil {
			stat := info.Sys().(*syscall.Stat_t)
			_, err = fmt.Fprintf(stdout, "%x %d %d %d\n", stat.Mode, stat.Uid, stat.Size, stat.Nlink)
		}
	case "mkdir":
		err = os.Mkdir(path(last), 0o700)
	case "dd":
		if len(args) != 5 || args[4] != "conv=excl,fsync" {
			t.Fatalf("unsafe upload arguments: %q", args)
		}
		var output *os.File
		output, err = os.OpenFile(path(strings.TrimPrefix(args[1], "of=")), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
		if err == nil {
			_, err = io.Copy(output, stdin)
			if closeErr := output.Close(); err == nil {
				err = closeErr
			}
		}
	case "chmod":
		err = os.Chmod(path(last), 0o700)
	case "mv":
		if slices.Contains(args, "--no-clobber") {
			if _, err := os.Lstat(path(last)); err == nil {
				return 0, nil
			}
		}
		err = os.Rename(path(args[len(args)-2]), path(last))
	case "sha256sum":
		var data []byte
		data, err = os.ReadFile(path(last))
		if err == nil {
			_, err = fmt.Fprintf(stdout, "%s *%s\x00", sha256Hex(data), last)
		}
	case "rm":
		for _, item := range args[3:] {
			if err = os.Remove(path(item)); err != nil && !os.IsNotExist(err) {
				break
			}
			err = nil
		}
	case "rmdir":
		err = os.Remove(path(last))
	default:
		t.Fatalf("unexpected bootstrap executable: %q", args)
	}
	if err == nil {
		return 0, nil
	}
	switch {
	case os.IsNotExist(err):
		_, _ = fmt.Fprintf(stderr, "%s: No such file or directory\n", args[0])
	case os.IsExist(err):
		_, _ = fmt.Fprintf(stderr, "%s: File exists\n", args[0])
	default:
		_, _ = fmt.Fprintln(stderr, err)
	}
	return 1, nil
}

func TestPeerSSHTraceOmitsDestinationAndCommand(t *testing.T) {
	var trace bytes.Buffer
	restore := SetCommandContext(context.Background(), &trace)
	defer restore()
	// The SDK rejects the NUL before resolving or connecting to the peer.
	code, err := sshRun([]string{"private-user@private-peer.invalid", "private-command\x00"}, nil, io.Discard, io.Discard)
	if code != -1 || err == nil || !strings.Contains(err.Error(), "argument contains NUL byte") {
		t.Fatalf("invalid SSH invocation: exit %d, err %v", code, err)
	}
	if trace.String() != "+ exec ssh\n+ exec ssh: exit -1\n" {
		t.Error("SSH trace did not contain only the fixed label and exit code")
	}
}

func TestPreparePeerCoordinatorFromSSH(t *testing.T) {
	const hosts = "192.168.44.10 spark-1-mgmt\n"
	for _, tt := range []struct {
		name, source, want string
	}{
		{"recorded alias falls back to coordinator", "192.168.44.10", "10.0.0.1"},
		{"distinct SSH source is the recovery route", "192.168.44.11", "192.168.44.11"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("SSH_CONNECTION", tt.source+" 54321 192.168.44.20 22")
			code, _, serr, _, runDir := runPeer(t, &fakeRunner{}, func(r runner, out, serr *bytes.Buffer) int {
				return preparePeer(r, []string{"10.0.0.1", "/tmp/logs", "spark-1-mgmt"}, func() string { return hosts }, out, serr)
			})
			if code != 0 {
				t.Fatalf("code = %d, stderr %q", code, serr)
			}
			raw, err := os.ReadFile(filepath.Join(runDir, "coordinator"))
			if err != nil {
				t.Fatalf("read coordinator: %v", err)
			}
			if !strings.Contains(string(raw), "RUN_COORDINATOR="+tt.want+"\n") {
				t.Errorf("coordinator = %q, want %s", raw, tt.want)
			}
			if !strings.Contains(string(raw), "RUN_COORD_ALIAS=spark-1-mgmt") {
				t.Errorf("alias missing: %q", raw)
			}
			if !strings.Contains(heldJournal(t), "restore_snapshot") {
				t.Errorf("journal = %q, want restore inverses", heldJournal(t))
			}
		})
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
	if code := commitLocal(&out, &serr); code != 0 {
		t.Fatalf("retry after commit = %d, stderr %q", code, serr.String())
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
	if !strings.Contains(heldJournal(t), "restore_snapshot") {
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
	f := &fakeRunner{
		stats: map[string]statInfo{}, reads: map[string][]byte{}, files: map[string]bool{},
		linksFound: []netlink.Link{{Index: 2, Name: "eno1"}},
		addresses:  []netlink.Addr{{Index: 2, IPv4: "192.168.55.20", PrefixLen: 24}},
	}
	hostname, _ := os.Hostname()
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
func TestAcceptedPeerRetirementRetriesAfterPartialCleanup(t *testing.T) {
	releaseHeld(t)
	previousStaged, previousPrepared, previousRemove := peerStaged, peerPrepared, removePeerStage
	defer func() {
		peerStaged, peerPrepared, removePeerStage = previousStaged, previousPrepared, previousRemove
	}()
	peerStaged = map[string]string{
		"one": "/peer/.spark-pair-logs/peer.dgx0123456789abcdef0123456789abcdef/dgx",
		"two": "/peer/.spark-pair-logs/peer.dgxfedcba9876543210fedcba9876543210/dgx",
	}
	peerPrepared = map[string]bool{"one": true, "two": true}
	tr, err := tx.Arm(tx.LogDirFor(t.TempDir()), "")
	if err != nil {
		t.Fatal(err)
	}
	if err := saveStagedPeers(tr); err != nil {
		t.Fatal(err)
	}
	if err := tr.Accept(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tr.RunDir, "peer-retire-ready"), []byte(tr.RunID+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	var calls []string
	removePeerStage = func(target, _ string, _ io.Writer) error {
		calls = append(calls, target)
		if target == "two" && len(calls) == 2 {
			return fmt.Errorf("peer unavailable")
		}
		return nil
	}
	if code := ResumeAcceptedCleanup(tr, io.Discard); code != 1 {
		t.Fatalf("partial cleanup exit = %d", code)
	}
	// A fresh process has only the accepted run's records.
	clear(peerStaged)
	clear(peerPrepared)
	if code := ResumeAcceptedCleanup(tr, io.Discard); code != 0 {
		t.Fatalf("retry exit = %d", code)
	}
	if got := strings.Join(calls, " "); got != "one two two" {
		t.Fatalf("retirement calls = %q", got)
	}
}

func TestAcceptedDirectCommitStartsWithHeadAndStillAttemptsAllPeers(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USER", "spark-test")
	t.Setenv("SPARK_RUN_ID", "")
	tr, err := tx.Arm(tx.LogDirFor(home), "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(tr.Release)
	previousStaged, previousPrepared, previousSSH, previousRemove := peerStaged, peerPrepared, sshRun, removePeerStage
	t.Cleanup(func() {
		peerStaged, peerPrepared, sshRun, removePeerStage = previousStaged, previousPrepared, previousSSH, previousRemove
	})
	peerStaged = map[string]string{
		"one": "/peer/.spark-pair-logs/peer.dgx0123456789abcdef0123456789abcdef/dgx",
		"two": "/peer/.spark-pair-logs/peer.dgxfedcba9876543210fedcba9876543210/dgx",
	}
	peerPrepared = map[string]bool{"one": true, "two": true}
	if err := saveStagedPeers(tr); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(tr.RunDir, "mesh-netplan"), []byte(tr.RunID+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := tr.Accept(); err != nil {
		t.Fatal(err)
	}
	var committed, retired []string
	fail := true
	r := &fakeRunner{runFn: func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		if name != "sudo" || len(args) != 4 || strings.Join(args[1:3], " ") != "_mesh-guard commit" || args[3] != tr.RunID {
			t.Fatalf("unexpected head command: %s %q", name, args)
		}
		committed = append(committed, "head")
		if fail {
			return "", "fixture head guard failure", 1, nil
		}
		return "", "", 0, nil
	}}
	sshRun = func(args []string, _ io.Reader, _, _ io.Writer) (int, error) {
		target := strings.TrimPrefix(args[len(args)-2], "spark-test@")
		if args[len(args)-3] != "-t" || !strings.Contains(args[len(args)-1], " _commit-local ") {
			t.Fatalf("unexpected peer command: %q", args)
		}
		committed = append(committed, target)
		if fail && target == "one" {
			return 1, nil
		}
		return 0, nil
	}
	removePeerStage = func(target, _ string, _ io.Writer) error {
		retired = append(retired, target)
		return nil
	}
	var stderr bytes.Buffer
	if code := resumeAcceptedCleanup(r, tr, &stderr); code != 1 ||
		strings.Join(committed, " ") != "head one two" || len(retired) != 0 {
		t.Fatalf("failed round exit = %d, committed %q, retired %q, stderr %q", code, committed, retired, &stderr)
	}
	if !strings.Contains(stderr.String(), "fixture head guard failure") ||
		!strings.Contains(stderr.String(), "cleanup pending on one") {
		t.Fatalf("incomplete round errors: %s", &stderr)
	}
	marker := filepath.Join(tr.RunDir, "mesh-netplan")
	if err := os.WriteFile(marker, []byte("invalid\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	committed = nil
	stderr.Reset()
	if code := resumeAcceptedCleanup(r, tr, &stderr); code != 1 ||
		strings.Join(committed, " ") != "one two" || len(retired) != 0 ||
		!strings.Contains(stderr.String(), "invalid mesh marker") {
		t.Fatalf("invalid marker round exit = %d, committed %q, retired %q, stderr %q", code, committed, retired, &stderr)
	}
	if err := os.WriteFile(marker, []byte(tr.RunID+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	fail = false
	committed = nil
	if code := resumeAcceptedCleanup(r, tr, io.Discard); code != 0 ||
		strings.Join(committed, " ") != "head one two" || strings.Join(retired, " ") != "one two" {
		t.Fatalf("successful round exit = %d, committed %q, retired %q", code, committed, retired)
	}
}

func TestFailedPeerUploadCanBeCleanedUpFromJournal(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USER", "spark-test")
	t.Setenv("SPARK_RUN_ID", "")
	tr, err := tx.Arm(tx.LogDirFor(os.Getenv("HOME")), "")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(tr.Release)
	t.Setenv("RUN_DIR", tr.RunDir)
	remoteHome := t.TempDir()
	logRoot := filepath.Join(remoteHome, ".spark-pair-logs")
	const target = "worker-upload-fixture"
	var stage string
	previousSSH := sshRun
	t.Cleanup(func() { sshRun = previousSSH })
	cleanupAttempts := 0
	sshRun = func(args []string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
		command := peerFixtureArgs(t, args[len(args)-1])
		last := command[len(command)-1]
		switch {
		case command[0] == "mkdir" && filepath.Dir(last) == logRoot:
			stage = last
			journal, err := os.ReadFile(filepath.Join(tr.RunDir, "journal"))
			if err != nil {
				t.Fatal(err)
			}
			var records [][]string
			if err := json.Unmarshal(journal, &records); err != nil {
				t.Fatal(err)
			}
			executable := filepath.Join(stage, "dgx")
			if len(records) != 1 || !slices.Equal(records[0], []string{"cleanup_peer_stage", target, executable}) {
				t.Fatalf("stage creation lacks a durable cleanup record: %s", journal)
			}
		case command[0] == "dd":
			if err := os.WriteFile(filepath.Join(stage, "dgx.tmp"), []byte("truncated binary"), 0o600); err != nil {
				t.Fatal(err)
			}
			return 1, nil
		case command[0] == "rm":
			cleanupAttempts++
			if cleanupAttempts == 1 {
				return 1, nil
			}
		}
		return runPeerFixture(t, remoteHome, command, stdin, stdout, stderr)
	}
	if _, err := stageRunPeer(tr, target); err == nil || !strings.Contains(err.Error(), "cleanup") {
		t.Fatalf("stage error = %v, want upload and cleanup failures", err)
	}
	if _, err := os.Stat(stage + ".retiring"); err != nil {
		t.Fatalf("interrupted stage cleanup lost its ownership record: %v", err)
	}
	executable := filepath.Join(stage, "dgx")
	var stderr bytes.Buffer
	if code := Undo([]string{"cleanup_peer_stage", target, executable}, io.Discard, &stderr); code != 0 {
		t.Fatalf("retry cleanup = %d, stderr = %s", code, stderr.String())
	}
	if _, err := os.Stat(stage); !os.IsNotExist(err) {
		t.Errorf("stage remains after retry: %v", err)
	}
	if _, err := os.Stat(stage + ".retiring"); !os.IsNotExist(err) {
		t.Errorf("retirement marker remains after retry: %v", err)
	}
}

func TestCleanupPeerStageHandlesIncompleteDirectories(t *testing.T) {
	previousSSH := sshRun
	t.Cleanup(func() { sshRun = previousSSH })
	for _, tc := range []struct {
		name, stage string
		hasFile     bool
		wantFailure bool
	}{
		{"lost creation reply", "peer.dgx" + strings.Repeat("0", 32), false, false},
		{"unowned executable", "peer.dgx" + strings.Repeat("1", 32), true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			remoteHome := t.TempDir()
			logRoot := filepath.Join(remoteHome, ".spark-pair-logs")
			sshRun = func(args []string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
				return runPeerFixture(t, remoteHome, peerFixtureArgs(t, args[len(args)-1]), stdin, stdout, stderr)
			}
			stage := filepath.Join(logRoot, tc.stage)
			if err := os.MkdirAll(stage, 0o700); err != nil {
				t.Fatal(err)
			}
			executable := filepath.Join(stage, "dgx")
			if tc.hasFile {
				if err := os.WriteFile(executable, []byte("fixture"), 0o700); err != nil {
					t.Fatal(err)
				}
			}
			recoverDir := t.TempDir()
			err := cleanupRecordedPeerStage(recoverDir, "worker", executable, io.Discard)
			if tc.wantFailure {
				if err == nil {
					t.Fatal("retired an unmarked directory containing an executable")
				}
				raw, err := os.ReadFile(executable)
				if err != nil || string(raw) != "fixture" {
					t.Fatalf("unowned executable = %q, %v", raw, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(stage); !os.IsNotExist(err) {
				t.Fatalf("retired stage remains: %v", err)
			}
		})
	}
}

func TestPeerStageRetirementResumesAfterLostOwnershipMoveReply(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("USER", "spark-test")
	remoteHome := t.TempDir()
	stage := filepath.Join(remoteHome, ".spark-pair-logs", "peer.dgx"+strings.Repeat("a", 32))
	if err := os.MkdirAll(filepath.Join(stage, peerStageOwnership), 0o700); err != nil {
		t.Fatal(err)
	}
	binary := filepath.Join(stage, "dgx")
	if err := os.WriteFile(binary, []byte("fixture"), 0o700); err != nil {
		t.Fatal(err)
	}
	previousSSH := sshRun
	t.Cleanup(func() { sshRun = previousSSH })
	sshRun = func(args []string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
		command := peerFixtureArgs(t, args[len(args)-1])
		code, err := runPeerFixture(t, remoteHome, command, stdin, stdout, stderr)
		if command[0] == "mv" && slices.Contains(command, "--no-clobber") && code == 0 && err == nil {
			return -1, fmt.Errorf("lost move reply")
		}
		return code, err
	}
	recoverDir := t.TempDir()
	if err := cleanupRecordedPeerStage(recoverDir, "worker", binary, io.Discard); err == nil {
		t.Fatal("lost move reply was ignored")
	}
	if _, err := os.Stat(binary); err != nil {
		t.Fatalf("binary was removed before ownership was confirmed: %v", err)
	}
	if err := cleanupRecordedPeerStage(recoverDir, "worker", binary, io.Discard); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{stage, stage + ".retiring"} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Errorf("artifact remains after retry: %s, %v", path, err)
		}
	}
}

func TestPeerStageRefusesUnsafeDirectoryAndBadChecksum(t *testing.T) {
	for _, tc := range []struct {
		name, wantError string
	}{
		{"symlinked log directory", "unsafe log directory"},
		{"mismatched upload digest", "checksum mismatch"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			remoteHome := t.TempDir()
			t.Setenv("HOME", t.TempDir())
			t.Setenv("USER", "spark-test")
			logRoot := filepath.Join(remoteHome, ".spark-pair-logs")
			if tc.name == "symlinked log directory" {
				backing := filepath.Join(remoteHome, "other")
				if err := os.Mkdir(backing, 0o700); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(backing, logRoot); err != nil {
					t.Fatal(err)
				}
			}
			previousSSH := sshRun
			t.Cleanup(func() { sshRun = previousSSH })
			sshRun = func(args []string, stdin io.Reader, stdout, stderr io.Writer) (int, error) {
				command := peerFixtureArgs(t, args[len(args)-1])
				if command[0] == "sha256sum" {
					_, err := fmt.Fprintf(stdout, "%s *%s\x00", strings.Repeat("0", 64), command[len(command)-1])
					return 0, err
				}
				return runPeerFixture(t, remoteHome, command, stdin, stdout, stderr)
			}
			if staged, err := stagePeerBinary("worker"); staged != "" || err == nil || !strings.Contains(err.Error(), tc.wantError) {
				t.Fatalf("stage = %q, %v, want %s", staged, err, tc.wantError)
			}
			matches, err := filepath.Glob(filepath.Join(logRoot, "peer.*"))
			if err != nil || len(matches) != 0 {
				t.Fatalf("stage remains after failure: %v, %v", matches, err)
			}
		})
	}
}

func TestPeerRecoveryReconnectsWithOriginalCredentials(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USER", "spark-test")
	sharedKey, _ := SharedKeyPaths(home)
	if err := os.Mkdir(filepath.Dir(sharedKey), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(sharedKey, []byte("fixture key"), 0o600); err != nil {
		t.Fatal(err)
	}
	previousSSH := sshRun
	t.Cleanup(func() { sshRun = previousSSH })
	calls := 0
	sshRun = func(args []string, _ io.Reader, _, _ io.Writer) (int, error) {
		calls++
		options := strings.Join(args, " ")
		if !strings.Contains(options, "StrictHostKeyChecking=yes") ||
			!strings.HasSuffix(options, "spark-test@worker true") {
			t.Fatalf("recovery changed host trust or destination: %q", args)
		}
		if calls == 1 {
			if !strings.Contains(options, "-i "+sharedKey) {
				t.Fatalf("initial recovery did not try shared key: %q", args)
			}
			return -1, fmt.Errorf("shared key revoked by rollback")
		}
		if strings.Contains(options, sharedKey) || strings.Contains(options, "BatchMode=yes") {
			t.Fatalf("recovery did not allow original credentials: %q", args)
		}
		return 0, nil
	}
	if code, err := sshPeerRecovery("worker", false, "true", io.Discard); err != nil || code != 0 || calls != 2 {
		t.Fatalf("recover = %d, %v after %d attempts", code, err, calls)
	}
}

func TestPeerStageRecoveryDiscardsPartialOutputBeforeReconnect(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USER", "spark-test")
	sharedKey, _ := SharedKeyPaths(home)
	if err := os.Mkdir(filepath.Dir(sharedKey), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(sharedKey, []byte("fixture key"), 0o600); err != nil {
		t.Fatal(err)
	}
	previousSSH := sshRun
	t.Cleanup(func() { sshRun = previousSSH })
	sshRun = func(args []string, _ io.Reader, stdout, _ io.Writer) (int, error) {
		if slices.Contains(args, "-i") {
			_, _ = fmt.Fprint(stdout, "12")
			return -1, fmt.Errorf("connection lost")
		}
		_, err := fmt.Fprintln(stdout, "1000")
		return 0, err
	}
	peer := peerStageRemote{target: "worker", recovery: true}
	if uid, err := peer.uid(); err != nil || uid != 1000 {
		t.Fatalf("reconnected user ID = %d, %v", uid, err)
	}
}
