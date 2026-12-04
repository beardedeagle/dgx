package commands

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/sysctl"
	"github.com/beardedeagle/dgx/internal/tx"
)

const roceConfPath = "/etc/sysctl.d/91-spark-roce-ipv4.conf"

const roceEnv = `export SPARK_NODE_INDEX=1
export SPARK_FABRIC_IP1="192.168.10.1"
export SPARK_FABRIC_IP2="192.168.10.2"
`

const roceIPJSON = `[
 {"ifname":"lo","address":"00:00:00:00:00:00","addr_info":[{"family":"inet","local":"127.0.0.1","scope":"host"}]},
 {"ifname":"ens1","address":"a8:1e:1e:00:00:01","addr_info":[{"family":"inet","local":"192.168.10.1","scope":"global"}]},
 {"ifname":"ens2","address":"a8:1e:1e:00:00:02","addr_info":[{"family":"inet","local":"192.168.10.2","scope":"global"}]}
]`

const roceIbdev = "mlx5_0 port 1 ==> ens1 (\nmlx5_0 port 2 ==> ens2 (\n"

// runRoCE runs roceIPv4Only with the HOME roceFake set up, releasing the
// held transaction after (dispatch owns it in production). Peers are faked
// to one prepared peer that succeeds at both verbs.
func runRoCE(t *testing.T, f *fakeRunner) (code int, out, serr, runDir string) {
	t.Helper()
	t.Setenv("SPARK_RUN_ID", "")
	t.Setenv("SSH_CONNECTION", "")
	prevNames, prevPrepare, prevPlan, prevLocal := rocePeerNames, rocePeerPrepare, rocePeerRunPlan, rocePeerRunLocal
	rocePeerNames = func() []string { return []string{"peer1"} }
	rocePeerPrepare = func(tr *tx.Tx, target string) (string, error) { return "/staged/dgx", nil }
	rocePeerRunPlan = func(target, runID, base, dgxPath string) error { return nil }
	rocePeerRunLocal = func(target, runID, base, dgxPath string) error { return nil }
	// Existing fabric selects the peer target via clusterControlHost.
	if err := os.WriteFile(filepath.Join(os.Getenv("HOME"), ".spark-pair-state"), []byte("fabric_layout=existing\n"), 0o600); err != nil {
		t.Fatalf("write state: %v", err)
	}
	t.Cleanup(func() {
		rocePeerNames, rocePeerPrepare, rocePeerRunPlan, rocePeerRunLocal = prevNames, prevPrepare, prevPlan, prevLocal
	})
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code = roceIPv4Only(f, nil, &oBuf, &eBuf)
	if held := tx.HeldTx(); held != nil {
		runDir = held.RunDir
	}
	return code, oBuf.String(), eBuf.String(), runDir
}

// roceFake builds the happy-path fabric fake: two devices registered,
// both RoCE ports, no default routes, disable_ipv6 observable and 0,
// MACs matching /sys, one RoCEv2 GID each.
func roceFake(t *testing.T) *fakeRunner {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := &fakeRunner{
		reads: map[string][]byte{
			filepath.Join(home, ".spark-fabric.env"):                 []byte(roceEnv),
			"/proc/sys/net/ipv6/conf/ens1/disable_ipv6":              []byte("0\n"),
			"/proc/sys/net/ipv6/conf/ens2/disable_ipv6":              []byte("0\n"),
			"/sys/class/net/ens1/address":                            []byte("a8:1e:1e:00:00:01\n"),
			"/sys/class/net/ens2/address":                            []byte("a8:1e:1e:00:00:02\n"),
			"/sys/class/infiniband/mlx5_0/ports/1/gid_attrs/ndevs/0": []byte("ens1\n"),
			"/sys/class/infiniband/mlx5_0/ports/1/gid_attrs/types/0": []byte("RoCE v2\n"),
			"/sys/class/infiniband/mlx5_0/ports/1/gid_attrs/gids/0":  []byte("::ffff:192.168.10.1\n"),
			"/sys/class/infiniband/mlx5_0/ports/2/gid_attrs/ndevs/0": []byte("ens2\n"),
			"/sys/class/infiniband/mlx5_0/ports/2/gid_attrs/types/0": []byte("RoCE v2\n"),
			"/sys/class/infiniband/mlx5_0/ports/2/gid_attrs/gids/0":  []byte("::ffff:192.168.10.2\n"),
		},
	}
	f.runFn = func(name string, args []string, _ map[string]string, _ []byte) (string, string, int, error) {
		switch name {
		case "ip":
			if len(args) >= 2 && args[1] == "addr" {
				return roceIPJSON, "", 0, nil
			}
			return "[]", "", 0, nil
		case "ibdev2netdev":
			return roceIbdev, "", 0, nil
		case "find":
			if strings.Contains(args[0], "ports/1/") {
				return "/sys/class/infiniband/mlx5_0/ports/1/gid_attrs/ndevs/0\n", "", 0, nil
			}
			return "/sys/class/infiniband/mlx5_0/ports/2/gid_attrs/ndevs/0\n", "", 0, nil
		case "sysctl":
			// Read-back verify observes 1 once the set ran.
			return "1\n", "", 0, nil
		case "sudo":
			// sudo sysctl -q -w ...=1: flip the /proc fixture to 1 so the
			// final verify sees it, like a real kernel would.
			for _, a := range args {
				if strings.HasPrefix(a, "net/ipv6/conf/") && strings.HasSuffix(a, "=1") {
					dev := strings.TrimPrefix(strings.TrimSuffix(a, "=1"), "net/ipv6/conf/")
					dev = strings.TrimSuffix(dev, "/disable_ipv6")
					f.reads["/proc/sys/net/ipv6/conf/"+dev+"/disable_ipv6"] = []byte("1\n")
				}
			}
			return "", "", 0, nil
		}
		return "", "", 0, nil
	}
	return f
}

func TestRoCEHappy(t *testing.T) {
	f := roceFake(t)
	code, out, serr, runDir := runRoCE(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if !strings.Contains(out, " ens1 disable_ipv6=1\n") || !strings.Contains(out, " ens2 disable_ipv6=1\n") {
		t.Errorf("stdout = %q, want per-device lines", out)
	}
	if len(f.writes) != 1 || f.writes[0].Path != roceConfPath || !f.writes[0].Elevated {
		t.Fatalf("writes = %+v, want one elevated policy write", f.writes)
	}
	content, err := sysctl.RoCEIPv4Conf([]sysctl.RoCEIPv4Row{
		{Name: "ens1", MAC: "a8:1e:1e:00:00:01", Original: "0"},
		{Name: "ens2", MAC: "a8:1e:1e:00:00:02", Original: "0"},
	})
	if err != nil {
		t.Fatalf("RoCEIPv4Conf: %v", err)
	}
	if !bytes.Equal(f.writes[0].Content, content) {
		t.Errorf("policy = %q, want %q", f.writes[0].Content, content)
	}
	// Per-device: sudo sysctl -q -w then sysctl -n verify, in row order.
	var sets, reads int
	for _, c := range f.calls {
		if c.Name == "sudo" && len(c.Args) >= 2 && c.Args[0] == "sysctl" && c.Args[1] == "-q" {
			sets++
		}
		if c.Name == "sysctl" && len(c.Args) >= 2 && c.Args[0] == "-n" {
			reads++
		}
	}
	if sets != 2 || reads != 2 {
		t.Errorf("sets = %d reads = %d, want 2 each", sets, reads)
	}
	assertArgv(t, f, "sudo", 0, "sysctl", "-q", "-w", "net/ipv6/conf/ens1/disable_ipv6=1")
	assertArgv(t, f, "sudo", 1, "sysctl", "-q", "-w", "net/ipv6/conf/ens2/disable_ipv6=1")
	assertArgv(t, f, "sysctl", 0, "-n", "net/ipv6/conf/ens1/disable_ipv6")
	assertArgv(t, f, "sysctl", 1, "-n", "net/ipv6/conf/ens2/disable_ipv6")
	// Journal: file restore first, then the per-device live inverses.
	raw, err := os.ReadFile(filepath.Join(runDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	journal := string(raw)
	iFile := strings.Index(journal, "_restore-snapshot")
	iLive1 := strings.Index(journal, "sudo sysctl -q -w net/ipv6/conf/ens1/disable_ipv6=0")
	iLive2 := strings.Index(journal, "sudo sysctl -q -w net/ipv6/conf/ens2/disable_ipv6=0")
	if iFile < 0 || iLive1 < 0 || iLive2 < 0 || iFile > iLive1 || iLive1 > iLive2 {
		t.Errorf("journal order = %q, want file then ens1 then ens2 live inverses", journal)
	}
}

func TestRoCEHead(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	f := &fakeRunner{reads: map[string][]byte{
		filepath.Join(home, ".spark-fabric.env"): []byte("export SPARK_NODE_INDEX=2\n"),
	}}
	code, _, serr, _ := runRoCE(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if serr != "Error: run roce-ipv4-only from the paired head\n" {
		t.Errorf("stderr = %q", serr)
	}
}

func TestRoCESelectorRejects(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(f *fakeRunner)
		wantErr string
	}{
		{
			name: "missing endpoint",
			mutate: func(f *fakeRunner) {
				f.reads[filepath.Join(os.Getenv("HOME"), ".spark-fabric.env")] = []byte(roceEnv + "export SPARK_FABRIC_IP3=\"192.168.10.3\"\n")
			},
			wantErr: "Registered RoCE endpoints are missing, ambiguous or changed",
		},
		{
			name:    "not roce",
			mutate:  func(f *fakeRunner) { f.runFn = withIbdev(f.runFn, "mlx5_0 port 1 ==> ens1 (\n") },
			wantErr: "Refusing a non-RoCE or management interface",
		},
		{
			name: "default route",
			mutate: func(f *fakeRunner) {
				f.runFn = withRoutes(f.runFn, `[{"dev":"ens1"}]`)
			},
			wantErr: "A selected RoCE port carries a default route",
		},
		{
			name: "master",
			mutate: func(f *fakeRunner) {
				f.runFn = withIP(f.runFn, strings.Replace(roceIPJSON, `"ifname":"ens1"`, `"ifname":"ens1","master":"bond0"`, 1))
			},
			wantErr: "Refusing to change a shared or explicitly addressed interface: ens1",
		},
		{
			name: "inet6 global",
			mutate: func(f *fakeRunner) {
				f.runFn = withIP(f.runFn, strings.Replace(roceIPJSON,
					`{"family":"inet","local":"192.168.10.1","scope":"global"}`,
					`{"family":"inet","local":"192.168.10.1","scope":"global"},{"family":"inet6","local":"fe80::1","scope":"global"}`, 1))
			},
			wantErr: "Refusing to change a shared or explicitly addressed interface: ens1",
		},
		{
			name: "gid missing",
			mutate: func(f *fakeRunner) {
				f.runFn = withFind(f.runFn, "")
			},
			wantErr: "Missing IPv4 RoCEv2 GID on ens1",
		},
		{
			name: "mac identity",
			mutate: func(f *fakeRunner) {
				f.reads["/sys/class/net/ens1/address"] = []byte("a8:1e:1e:00:00:99\n")
			},
			wantErr: "RoCE interface identity or IPv6 state changed: ens1",
		},
		{
			name: "policy header",
			mutate: func(f *fakeRunner) {
				f.stats = map[string]statInfo{roceConfPath: {kind: "file", mode: 0o644, uid: 0, gid: 0}}
				f.reads[roceConfPath] = []byte("garbage\n")
			},
			wantErr: "Unrecognized IPv4 policy at",
		},
		{
			name: "policy untrusted",
			mutate: func(f *fakeRunner) {
				f.stats = map[string]statInfo{roceConfPath: {kind: "file", mode: 0o666, uid: 0, gid: 0}}
				f.reads[roceConfPath] = []byte("# dgx roce-ipv4-only v1\n# ens1 a8:1e:1e:00:00:01 0\nnet/ipv6/conf/ens1/disable_ipv6 = 1\n# ens2 a8:1e:1e:00:00:02 0\nnet/ipv6/conf/ens2/disable_ipv6 = 1\n")
			},
			wantErr: "Untrusted IPv4 policy at",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := roceFake(t)
			tc.mutate(f)
			code, _, serr, _ := runRoCE(t, f)
			if code != 1 {
				t.Fatalf("code = %d, want 1 (stderr %q)", code, serr)
			}
			if !strings.Contains(serr, tc.wantErr) {
				t.Errorf("stderr = %q, want %q", serr, tc.wantErr)
			}
		})
	}
}

func TestRoCEExistingPolicySkipsWrite(t *testing.T) {
	f := roceFake(t)
	f.stats = map[string]statInfo{roceConfPath: {kind: "file", mode: 0o644, uid: 0, gid: 0}}
	f.reads[roceConfPath] = []byte("# dgx roce-ipv4-only v1\n" +
		"# ens1 a8:1e:1e:00:00:01 1\nnet/ipv6/conf/ens1/disable_ipv6 = 1\n" +
		"# ens2 a8:1e:1e:00:00:02 0\nnet/ipv6/conf/ens2/disable_ipv6 = 1\n")
	f.reads["/proc/sys/net/ipv6/conf/ens1/disable_ipv6"] = []byte("1\n")
	code, out, serr, runDir := runRoCE(t, f)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, serr)
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %+v, want none (policy exists)", f.writes)
	}
	if !strings.Contains(out, "ens1 disable_ipv6=1") || !strings.Contains(out, "ens2 disable_ipv6=1") {
		t.Errorf("stdout = %q, want per-device lines", out)
	}
	// Already-1 device sets nothing; ens2 (0) sets once.
	var sets int
	for _, c := range f.calls {
		if c.Name == "sudo" && len(c.Args) >= 2 && c.Args[0] == "sysctl" && c.Args[1] == "-q" {
			sets++
		}
	}
	if sets != 1 {
		t.Errorf("sets = %d, want 1 (only ens2 was 0)", sets)
	}
	raw, err := os.ReadFile(filepath.Join(runDir, "journal"))
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	if strings.Contains(string(raw), "ens1/disable_ipv6=0") {
		t.Errorf("journal = %q, want no inverse for the already-1 device", raw)
	}
}

func TestRoCEExtraArgsRejected(t *testing.T) {
	f := roceFake(t)
	t.Setenv("SPARK_RUN_ID", "")
	t.Setenv("SSH_CONNECTION", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code := roceIPv4Only(f, []string{"extra"}, &oBuf, &eBuf)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if eBuf.String() != "Error: usage: roce-ipv4-only\n" {
		t.Errorf("stderr = %q, want usage die", eBuf.String())
	}
	if len(f.writes) != 0 {
		t.Errorf("writes = %d, want none after usage die", len(f.writes))
	}
}

func TestRoCERestore(t *testing.T) {
	f := roceFake(t)
	// Policy with original 0, live at 1: restore must set 0 back.
	f.stats = map[string]statInfo{roceConfPath: {kind: "file", mode: 0o644, uid: 0, gid: 0}}
	f.reads[roceConfPath] = []byte(rocePolicyOrig0())
	f.reads["/proc/sys/net/ipv6/conf/ens1/disable_ipv6"] = []byte("1\n")
	f.reads["/proc/sys/net/ipv6/conf/ens2/disable_ipv6"] = []byte("1\n")
	prev := f.runFn
	f.runFn = func(name string, args []string, env map[string]string, in []byte) (string, string, int, error) {
		if name == "sysctl" {
			// Read-back observes 0 after the restore set.
			return "0\n", "", 0, nil
		}
		if name == "sudo" {
			for _, a := range args {
				if strings.HasPrefix(a, "net/ipv6/conf/") && strings.HasSuffix(a, "=0") {
					dev := strings.TrimPrefix(strings.TrimSuffix(a, "=0"), "net/ipv6/conf/")
					dev = strings.TrimSuffix(dev, "/disable_ipv6")
					f.reads["/proc/sys/net/ipv6/conf/"+dev+"/disable_ipv6"] = []byte("0\n")
				}
			}
			return "", "", 0, nil
		}
		return prev(name, args, env, in)
	}
	t.Setenv("HOME", os.Getenv("HOME"))
	t.Setenv("SPARK_RUN_ID", "")
	defer func() {
		if held := tx.HeldTx(); held != nil {
			held.Release()
		}
	}()
	var oBuf, eBuf bytes.Buffer
	code := roceIPv4Restore(f, &oBuf, &eBuf)
	if code != 0 {
		t.Fatalf("code = %d stderr %q", code, eBuf.String())
	}
	if !strings.Contains(oBuf.String(), " disable_ipv6=0\n") {
		t.Errorf("stdout = %q, want restore lines", oBuf.String())
	}
	removed := false
	for _, c := range f.callsTo("sudo") {
		if len(c.Args) >= 2 && c.Args[0] == "rm" && c.Args[1] == "--" {
			removed = true
		}
	}
	if !removed {
		t.Errorf("policy not removed; calls=%v", f.calls)
	}
	setCount := 0
	for _, c := range f.callsTo("sudo") {
		if len(c.Args) >= 4 && c.Args[1] == "-q" {
			setCount++
		}
	}
	if setCount != 2 {
		t.Errorf("restore sets = %d, want 2", setCount)
	}
}

func rocePolicyOrig0() string {
	return "# dgx roce-ipv4-only v1\n" +
		"# ens1 a8:1e:1e:00:00:01 0\nnet/ipv6/conf/ens1/disable_ipv6 = 1\n" +
		"# ens2 a8:1e:1e:00:00:02 0\nnet/ipv6/conf/ens2/disable_ipv6 = 1\n"
}

func TestRoCESetVerifyFailure(t *testing.T) {
	f := roceFake(t)
	prev := f.runFn
	f.runFn = func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		if name == "sysctl" {
			return "0\n", "", 0, nil
		}
		return prev(name, args, env, stdin)
	}
	code, _, serr, _ := runRoCE(t, f)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	if !strings.Contains(serr, "verify") {
		t.Errorf("stderr = %q, want verify failure", serr)
	}
}

func withIbdev(fn func(string, []string, map[string]string, []byte) (string, string, int, error), out string) func(string, []string, map[string]string, []byte) (string, string, int, error) {
	return func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		if name == "ibdev2netdev" {
			return out, "", 0, nil
		}
		return fn(name, args, env, stdin)
	}
}

func withRoutes(fn func(string, []string, map[string]string, []byte) (string, string, int, error), out string) func(string, []string, map[string]string, []byte) (string, string, int, error) {
	return func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		if name == "ip" && len(args) >= 2 && args[1] != "addr" {
			return out, "", 0, nil
		}
		return fn(name, args, env, stdin)
	}
}

func withIP(fn func(string, []string, map[string]string, []byte) (string, string, int, error), out string) func(string, []string, map[string]string, []byte) (string, string, int, error) {
	return func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		if name == "ip" && len(args) >= 2 && args[1] == "addr" {
			return out, "", 0, nil
		}
		return fn(name, args, env, stdin)
	}
}

func withFind(fn func(string, []string, map[string]string, []byte) (string, string, int, error), out string) func(string, []string, map[string]string, []byte) (string, string, int, error) {
	return func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		if name == "find" {
			return out, "", 0, nil
		}
		return fn(name, args, env, stdin)
	}
}
