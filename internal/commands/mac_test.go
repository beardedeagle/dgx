package commands

import (
	"bytes"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/beardedeagle/dgx/internal/serving"
)

func testMacWorkspace(t *testing.T) macWorkspace {
	t.Helper()
	// Control sockets live under this root: keep it short so the unix
	// socket path stays within the OS sun_path limit (as /tmp does).
	root, err := os.MkdirTemp("/tmp", "dgx-mac-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(root) })
	return macWorkspace{
		runtimeDir: root + "/r",
		stateDir:   root + "/s",
	}
}

// fakeDaemon serves the control socket on the passed listeners, answering
// "?" with the TCP port and "X" with "closed".
type fakeDaemon struct {
	lastArgs []string
}

func (f *fakeDaemon) launch(tcp, ctl net.Listener, args []string) error {
	f.lastArgs = append([]string(nil), args...)
	tcpFD, ctlFD := tcpFile(tcp), ctlFile(ctl)
	defer func() { _ = tcpFD.Close(); _ = ctlFD.Close() }()
	tcpCopy, err := net.FileListener(tcpFD)
	if err != nil {
		return err
	}
	ctlCopy, err := net.FileListener(ctlFD)
	if err != nil {
		_ = tcpCopy.Close()
		return err
	}
	go f.serve(tcpCopy, ctlCopy)
	return nil
}

func (f *fakeDaemon) serve(tcp, ctl net.Listener) {
	for {
		conn, err := ctl.Accept()
		if err != nil {
			return
		}
		go f.handleControl(conn, tcp, ctl)
	}
}

func (f *fakeDaemon) handleControl(conn net.Conn, tcp, ctl net.Listener) {
	defer func() { _ = conn.Close() }()
	buf := make([]byte, 1)
	if _, err := conn.Read(buf); err != nil {
		return
	}
	switch string(buf) {
	case "?":
		port := tcp.Addr().(*net.TCPAddr).Port
		_, _ = fmt.Fprintf(conn, "%d", port)
	case "X":
		_ = tcp.Close()
		_ = ctl.Close()
		_ = os.Remove(ctl.Addr().String())
		_, _ = conn.Write([]byte("closed"))
	}
}

func installFakeDaemon(t *testing.T, upstream string) *fakeDaemon {
	t.Helper()
	prev := macDaemon
	fake := &fakeDaemon{}
	macDaemon = fake.launch
	t.Cleanup(func() { macDaemon = prev })
	return fake
}

func TestTunnelCloseWaitsForTeardown(t *testing.T) {
	ws := testMacWorkspace(t)
	if err := os.MkdirAll(ws.runtimeDir, 0o700); err != nil {
		t.Fatal(err)
	}
	bin := t.TempDir()
	entered, release := filepath.Join(bin, "entered"), filepath.Join(bin, "release")
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("DGX_TEST_MASTER_ENTERED", entered)
	t.Setenv("DGX_TEST_MASTER_RELEASE", release)
	program := "#!/bin/sh\n: > \"$DGX_TEST_MASTER_ENTERED\"\nwhile [ ! -f \"$DGX_TEST_MASTER_RELEASE\" ]; do sleep 0.01; done\n"
	if err := os.WriteFile(filepath.Join(bin, "ssh"), []byte(program), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.WriteFile(release, nil, 0o600) })

	args := serving.MacArgs{Head: "fixture", RemotePort: 8000}
	control, master := tunnelPaths(ws, args.Head, args.RemotePort)
	ctl, err := net.ListenUnix("unix", &net.UnixAddr{Name: control, Net: "unix"})
	if err != nil {
		t.Fatal(err)
	}
	ctl.SetUnlinkOnClose(false)
	tcp, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		_ = ctl.Close()
		t.Fatal(err)
	}
	address := tcp.Addr().String()
	done := make(chan error, 1)
	go func() { done <- runTunnel(t.Context(), args.Head, args.RemotePort, master, tcp, ctl) }()

	closed := make(chan error, 1)
	go func() { closed <- tunnelClose(nil, ws, args) }()
	deadline := time.Now().Add(5 * time.Second)
	for {
		if _, err := os.Stat(entered); err == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("SSH master shutdown never started")
		}
		time.Sleep(10 * time.Millisecond)
	}
	select {
	case err := <-closed:
		t.Fatalf("close returned before SSH master shutdown completed: %v", err)
	case <-time.After(100 * time.Millisecond):
	}
	if err := os.WriteFile(release, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := <-closed; err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(control); !os.IsNotExist(err) {
		t.Fatalf("control socket still present after acknowledgment: %v", err)
	}
	reopened, err := net.Listen("tcp", address)
	if err != nil {
		t.Fatalf("TCP port still held after acknowledgment: %v", err)
	}
	_ = reopened.Close()
}

func TestTunnelCloseRejectsMissingAcknowledgment(t *testing.T) {
	ws := testMacWorkspace(t)
	if err := os.MkdirAll(ws.runtimeDir, 0o700); err != nil {
		t.Fatal(err)
	}
	args := serving.MacArgs{Head: "fixture", RemotePort: 8000}
	control, _ := tunnelPaths(ws, args.Head, args.RemotePort)
	ctl, err := net.Listen("unix", control)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ctl.Close() }()
	go func() {
		if conn, err := ctl.Accept(); err == nil {
			var b [1]byte
			_, _ = conn.Read(b[:])
			_ = conn.Close()
		}
	}()
	if err := tunnelClose(nil, ws, args); err == nil {
		t.Fatal("close succeeded without an acknowledgment from the daemon")
	}
}

// fakeDeployProc is a scripted deployProc: lines are replayed, decisions
// recorded, the exit code is canned.
type fakeDeployProc struct {
	lines     []string
	idx       int
	decisions []string
	closed    bool
	rc        int
}

func (p *fakeDeployProc) readLine() (string, bool) {
	if p.idx >= len(p.lines) {
		return "", false
	}
	line := p.lines[p.idx]
	p.idx++
	return line, true
}
func (p *fakeDeployProc) writeDecision(s string) { p.decisions = append(p.decisions, s) }
func (p *fakeDeployProc) closeStdin()            { p.closed = true }
func (p *fakeDeployProc) wait() int              { return p.rc }

func TestMACArgGrid(t *testing.T) {
	for _, argv := range [][]string{
		nil, {}, {"bogus"},
		{"tunnel"}, {"tunnel", "spark-1"}, {"tunnel", "spark-1", "0"}, {"tunnel", "spark-1", "70000"},
		{"tunnel", "bad host!", "8000"},
		{"stop"}, {"stop", "spark-1", "--local-port", "1"},
		{"launch", "spark-1"}, {"launch", "spark-1", "m", "--candidates", "x"},
		{"tune", "spark-1", "m"},
		{"tune", "spark-1", "m", "--candidates", "c"},
		{"tune", "spark-1", "m", "--workload", "w"},
	} {
		ws := testMacWorkspace(t)
		f := &fakeRunner{look: map[string]bool{}}
		var out, serr bytes.Buffer
		code := mac(f, ws, argv, &out, &serr)
		if code != 2 {
			t.Errorf("%q: code %d, want 2 (stderr %q)", argv, code, serr.String())
		}
	}
	// Successful parses run operation paths; on a bare temp workspace the
	// tunnel ssh fails, which is still an operational 1, not a parse pass.
	var out, serr bytes.Buffer
	ws := testMacWorkspace(t)
	f := &fakeRunner{look: map[string]bool{}, runFn: func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		return "", "ssh: connect refused\n", 255, nil
	}}
	if code := mac(f, ws, []string{"tunnel", "spark-1", "8000"}, &out, &serr); code != 1 || !strings.Contains(serr.String(), "ssh: connect refused") {
		t.Errorf("tunnel operational: code %d stderr %q", code, serr.String())
	}
}

func TestMACSSHShapes(t *testing.T) {
	want := []string{
		"-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
		"-o", "UpdateHostKeys=no", "-o", "ClearAllForwardings=yes", "-o", "ForwardAgent=no",
		"-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
		"-S", "master", "-o", "ControlPersist=60", "-MNf", "spark-1",
	}
	if got := tunnelMasterArgs("spark-1", "master"); !reflect.DeepEqual(got, want) {
		t.Errorf("master argv\n got: %q\n want: %q", got, want)
	}
	want = []string{
		"-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
		"-o", "UpdateHostKeys=no", "-o", "ClearAllForwardings=yes", "-o", "ForwardAgent=no",
		"-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
		"-S", "master", "-O", "exit", "spark-1",
	}
	if got := masterExitArgs("spark-1", "master"); !reflect.DeepEqual(got, want) {
		t.Errorf("exit argv\n got: %q\n want: %q", got, want)
	}
	if got := stopRemote("vllm"); got != `exec $HOME/.local/bin/dgx vllm-down` {
		t.Errorf("stop = %q", got)
	}
	argv := deployArgv("tok", "vllm", "m", nil, serving.MacArgs{ServerConfig: "/c.yaml", APIName: "alias", APIRoot: "/api", RemotePort: 8001})
	joined := strings.Join(argv, " ")
	for _, wantArg := range []string{"_client-serve", "tok", "vllm", "m", "--config /c.yaml", "--served-model-name alias", "--root-path /api", "--host 127.0.0.1", "--port 8001"} {
		if !strings.Contains(joined, wantArg) {
			t.Errorf("deploy argv missing %q\n%s", wantArg, joined)
		}
	}
	remote := deployRemote(argv, "/cert", "/key")
	if !strings.Contains(remote, `exec env SPARK_API_CLIENT_CERT=/cert SPARK_API_CLIENT_KEY=/key `) || !strings.Contains(remote, `dgx`) {
		t.Errorf("remote = %q", remote)
	}
	remote = deployRemote(argv, "", "")
	if remote != `exec $HOME/.local/bin/dgx `+shellJoinWords(argv) {
		t.Errorf("remote no-certs = %q", remote)
	}
	t.Setenv("SPARK_MAC_API_KEY", "secret")
	t.Setenv("SPARK_MAC_FOO", "x")
	env := macSSHEnv()
	if _, ok := env["SPARK_MAC_API_KEY"]; ok {
		t.Error("SPARK_MAC_API_KEY leaked into ssh env")
	}
	if _, ok := env["SPARK_MAC_FOO"]; ok {
		t.Error("SPARK_MAC_FOO leaked into ssh env")
	}
}

func TestTunnelKeyAndPaths(t *testing.T) {
	firstKey := tunnelKey("a", "1")
	if firstKey != tunnelKey("a", "1") {
		t.Error("key not stable")
	}
	if tunnelKey("a", "1") == tunnelKey("a", "2") {
		t.Error("key collides across parts")
	}
	if len(tunnelKey("a")) != 24 {
		t.Errorf("key len %d", len(tunnelKey("a")))
	}
	control, master := tunnelPaths(macWorkspace{runtimeDir: "/tmp/r"}, "spark-1", 8000)
	if !strings.HasPrefix(control, "/tmp/r/") || !strings.HasSuffix(control, ".ctl") || !strings.HasSuffix(master, ".ssh") {
		t.Errorf("paths %q %q", control, master)
	}
	if got := operationLockPath(macWorkspace{runtimeDir: "/tmp/r"}, "spark-1"); !strings.HasSuffix(got, ".operation") {
		t.Errorf("lock %q", got)
	}
	if got := profilePath(macWorkspace{stateDir: "/st"}, "h", "vllm", "m", "/c"); !strings.HasSuffix(got, ".json") || !strings.HasPrefix(got, "/st/") {
		t.Errorf("profile %q", got)
	}
}

func TestTunnelOpenFreshAndReuse(t *testing.T) {
	ws := testMacWorkspace(t)
	_ = os.MkdirAll(ws.runtimeDir, 0o700)
	_ = os.MkdirAll(ws.stateDir, 0o700)
	fake := installFakeDaemon(t, "")
	f := &fakeRunner{runFn: func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		return "", "", 0, nil
	}}
	args := serving.MacArgs{Command: "tunnel", Head: "spark-1", RemotePort: 8000}
	port, created, err := tunnelOpen(f, ws, args)
	if err != nil || !created || port == 0 {
		t.Fatalf("fresh: port %d created %v err %v", port, created, err)
	}
	if len(fake.lastArgs) != 7 || fake.lastArgs[1] != "_forward" || fake.lastArgs[2] != "spark-1" || fake.lastArgs[5] != "3" || fake.lastArgs[6] != "4" {
		t.Errorf("daemon args = %q", fake.lastArgs)
	}
	// The control socket answers through the fake daemon.
	control, _ := tunnelPaths(ws, "spark-1", 8000)
	if got, err := controlRequest(control, "?"); err != nil || got != testItoa(port) {
		t.Errorf("control ? = %q, %v, want %d", got, err, port)
	}
	if got, err := controlRequest(control, "X"); err != nil || got != "closed" {
		t.Errorf("control X = %q, %v", got, err)
	}
	if err := tunnelClose(f, ws, args); err != nil {
		t.Errorf("close: %v", err)
	}
	// Reuse: a live control server answers the second open.
	control2, _ := tunnelPaths(ws, "spark-2", 8000)
	_ = os.Remove(control2)
	ln, err := net.ListenUnix("unix", &net.UnixAddr{Name: control2, Net: "unix"})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go func(conn net.Conn) {
				defer func() { _ = conn.Close() }()
				buf := make([]byte, 1)
				if _, err := conn.Read(buf); err == nil && string(buf) == "?" {
					_, _ = conn.Write([]byte("9000"))
				}
			}(conn)
		}
	}()
	reuseArgs := serving.MacArgs{Command: "tunnel", Head: "spark-2", RemotePort: 8000}
	port2, created2, err := tunnelOpen(f, ws, reuseArgs)
	if err != nil || created2 || port2 != 9000 {
		t.Fatalf("reuse: port %d created %v err %v", port2, created2, err)
	}
	reuseArgs.HasLocalPort, reuseArgs.LocalPort = true, 9001
	if _, _, err := tunnelOpen(f, ws, reuseArgs); err == nil || !strings.Contains(err.Error(), "tunnel already open on port 9000") {
		t.Errorf("mismatch err = %v", err)
	}
}

func TestTunnelMasterFailure(t *testing.T) {
	ws := testMacWorkspace(t)
	_ = os.MkdirAll(ws.runtimeDir, 0o700)
	f := &fakeRunner{runFn: func(name string, args []string, env map[string]string, stdin []byte) (string, string, int, error) {
		if name == "ssh" && strings.Contains(strings.Join(args, " "), "-MNf") {
			return "", "Permission denied\n", 255, nil
		}
		return "", "", 0, nil
	}}
	args := serving.MacArgs{Command: "tunnel", Head: "spark-1", RemotePort: 8000}
	_, _, err := tunnelOpen(f, ws, args)
	if err == nil || !strings.Contains(err.Error(), "Permission denied") {
		t.Errorf("err = %v", err)
	}
}

func TestEndpointVerifyAndInfer(t *testing.T) {
	server := http.NewServeMux()
	server.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer secret" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		_, _ = w.Write([]byte(`{"data": [{"id": "m1"}]}`))
	})
	server.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"model": "m1", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 5}}`))
	})
	server.HandleFunc("/v1/completions", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"model": "m1", "choices": [{"text": "hi", "finish_reason": "length"}], "usage": {"completion_tokens": 3}}`))
	})
	upstreamPort := newUpstream(t, server)
	client, err := endpointClient(false, "", "", "")
	if err != nil {
		t.Fatal(err)
	}
	base := upstreamPort
	// The tunneled port here is the upstream port itself (no daemon bridge
	// in this unit): endpoint goes straight at the real server.
	if err := verifyModel(client, false, base, "", "m1", "secret"); err != nil {
		t.Errorf("verify good: %v", err)
	}
	if err := verifyModel(client, false, base, "", "other", "secret"); err == nil {
		t.Error("wrong model accepted")
	}
	if err := verifyModel(client, false, base, "", "m1", "bad"); err == nil {
		t.Error("unauthorized accepted")
	}
	infer := makeInfer(client, false, base, "", "m1", "secret")
	chat, err := infer(map[string]any{"messages": []any{map[string]any{"role": "user", "content": "x"}}, "max_tokens": 10})
	if err != nil || chat.tokens != 5 {
		t.Errorf("chat infer: %+v %v", chat, err)
	}
	completion, err := infer(map[string]any{"prompt": "x", "max_tokens": 10})
	if err != nil || completion.tokens != 3 {
		t.Errorf("completion infer: %+v %v", completion, err)
	}
	bad := map[string]any{"model": "other", "choices": []any{}, "usage": map[string]any{"completion_tokens": 1}}
	if _, err := validateInfer("m1", map[string]any{"prompt": "x", "max_tokens": 10}, bad, time.Millisecond); err == nil {
		t.Error("wrong model accepted by validateInfer")
	}
}

func newUpstream(t *testing.T, handler http.Handler) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := &http.Server{Handler: handler}
	go func() { _ = srv.Serve(ln) }()
	t.Cleanup(func() { _ = srv.Close() })
	return ln.Addr().(*net.TCPAddr).Port
}

func TestMeasureAndWorkload(t *testing.T) {
	samples := []map[string]any{
		{"prompt": "a", "max_tokens": 4},
		{"messages": []any{map[string]any{"role": "user", "content": "x"}}, "max_tokens": 8},
	}
	calls := 0
	var mu sync.Mutex
	infer := func(sample map[string]any) (inferResult, error) {
		mu.Lock()
		calls++
		mu.Unlock()
		return inferResult{tokens: 10, elapsed: 100 * time.Millisecond}, nil
	}
	out, err := measure(infer, samples, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if calls != 1+3*2 {
		t.Errorf("infer calls %d, want 7", calls)
	}
	if out["requests"] != 6 || out["output_tokens"] != 60 {
		t.Errorf("summary = %v", out)
	}
	for _, line := range []string{
		`{"prompt": "x", "max_tokens": 3}`,
		`{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}`,
	} {
		if _, err := parseWorkload(line + "\n\n"); err != nil {
			t.Errorf("%q: %v", line, err)
		}
	}
	for _, tc := range []struct {
		text string
		want string
	}{
		{`{"prompt": "x"}`, "workload line 1 needs prompt or messages, and max_tokens"},
		{`{"prompt": "x", "max_tokens": 0}`, "invalid max_tokens on workload line 1"},
		{`{"prompt": "", "max_tokens": 2}`, "invalid input on workload line 1"},
		{"", "workload is empty"},
	} {
		if _, err := parseWorkload(tc.text); err == nil || err.Error() != tc.want {
			t.Errorf("%q: err %v, want %q", tc.text, err, tc.want)
		}
	}
}

func TestParseCandidates(t *testing.T) {
	if _, _, err := parseCandidates("vllm", `{"a": {}, "b": {}}`); err != nil {
		t.Errorf("good: %v", err)
	}
	if _, _, err := parseCandidates("vllm", `{"a": {}}`); err == nil || err.Error() != "supply at least two named candidate configurations" {
		t.Errorf("single: %v", err)
	}
	if _, _, err := parseCandidates("vllm", `{"a": {}, "bad label!": {}}`); err == nil {
		t.Error("bad label accepted")
	}
	if _, _, err := parseCandidates("vllm", `{"a": {"nope": 1}, "b": {}}`); err == nil {
		t.Error("bad setting accepted")
	}
	if _, _, err := parseCandidates("vllm", `{"a": 5, "b": {}}`); err == nil || err.Error() != "a configuration must be an object" {
		t.Errorf("non-object: %v", err)
	}
}

func TestRunDeploymentProtocol(t *testing.T) {
	for _, tc := range []struct {
		name      string
		lines     []string
		accept    bool
		verifyErr error
	}{
		{"accept", []string{"SPARK-READY tok\n"}, true, nil},
		{"restore-restored", []string{"SPARK-READY tok\n", "SPARK-RESTORED tok\n"}, false, nil},
		{"eof-before-ready", nil, false, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.accept {
				proc := &fakeDeployProc{lines: tc.lines, rc: 0}
				_, err := runDeployment(proc, "tok", true, func() error { return nil },
					func() (map[string]any, error) { return map[string]any{"x": 1}, nil }, &bytes.Buffer{})
				if err != nil {
					t.Errorf("accept err %v", err)
				}
				if !proc.closed || len(proc.decisions) != 1 || proc.decisions[0] != "accept tok" {
					t.Errorf("decisions %q closed %v", proc.decisions, proc.closed)
				}
				return
			}
			proc := &fakeDeployProc{lines: tc.lines, rc: 0}
			_, err := runDeployment(proc, "tok", false, func() error { return tc.verifyErr },
				nil, &bytes.Buffer{})
			if tc.name == "eof-before-ready" {
				if err == nil || !strings.Contains(err.Error(), "head did not report a provisional deployment") && !strings.Contains(err.Error(), "deployment unconfirmed") {
					t.Errorf("err = %v", err)
				}
				return
			}
			if err != nil {
				t.Errorf("restore err %v", err)
			}
		})
	}
	// Verify failure + restored => RejectedTrial.
	proc := &fakeDeployProc{lines: []string{"SPARK-READY tok\n", "SPARK-RESTORED tok\n"}}
	_, err := runDeployment(proc, "tok", false, func() error { return fmt.Errorf("model missing") }, nil, &bytes.Buffer{})
	var rejected *rejectedTrial
	if err == nil || !asRejected(err, &rejected) || rejected.msg != "model missing" {
		t.Errorf("err = %v, want rejectedTrial(model missing)", err)
	}
	// Non-restored restore is unconfirmed, not rejected.
	proc2 := &fakeDeployProc{lines: []string{"SPARK-READY tok\n"}, rc: 5}
	_, err = runDeployment(proc2, "tok", false, func() error { return fmt.Errorf("model missing") }, nil, &bytes.Buffer{})
	if err == nil || !strings.Contains(err.Error(), "deployment unconfirmed (SSH status 5)") {
		t.Errorf("err = %v", err)
	}
}

func asRejected(err error, target **rejectedTrial) bool {
	if rt, ok := err.(*rejectedTrial); ok {
		*target = rt
		return true
	}
	return false
}

func TestOperationLockBusy(t *testing.T) {
	ws := testMacWorkspace(t)
	_ = os.MkdirAll(ws.runtimeDir, 0o700)
	lockPath := operationLockPath(ws, "spark-1")
	other, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = other.Close() }()
	if err := syscall.Flock(int(other.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatal(err)
	}
	f := &fakeRunner{}
	var out, serr bytes.Buffer
	code := mac(f, ws, []string{"close", "spark-1", "8000"}, &out, &serr)
	if code != 1 || !strings.Contains(serr.String(), "another client operation is active for spark-1") {
		t.Errorf("code %d stderr %q", code, serr.String())
	}
}
