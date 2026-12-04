package ssh

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"errors"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	gossh "golang.org/x/crypto/ssh"
	"golang.org/x/crypto/ssh/knownhosts"
)

func TestConnectTimeoutIncludesHandshake(t *testing.T) {
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = listener.Close() }()
	accepted := make(chan net.Conn, 1)
	go func() {
		conn, _ := listener.Accept()
		accepted <- conn
	}()
	result := make(chan error, 1)
	go func() {
		port := listener.Addr().(*net.TCPAddr).Port
		_, err := dialClient(Config{ConnectTimeout: 80 * time.Millisecond}, "fixture", "127.0.0.1", port, nil, nil)
		result <- err
	}()
	select {
	case conn := <-accepted:
		if conn == nil {
			t.Fatal("fixture did not accept TCP")
		}
		defer func() { _ = conn.Close() }()
	case <-time.After(time.Second):
		t.Fatal("fixture did not establish TCP")
	}
	select {
	case err := <-result:
		var timeout net.Error
		if !errors.As(err, &timeout) || !timeout.Timeout() {
			t.Fatalf("stalled SSH handshake = %v, want timeout", err)
		}
	case <-time.After(time.Second):
		t.Fatal("SSH handshake did not honor ConnectTimeout")
	}
}

func TestFabricSSHChecksTheRecordedAliasOnABoundConnection(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	if err := os.Mkdir(filepath.Join(home, ".ssh"), 0o700); err != nil {
		t.Fatal(err)
	}
	_, private, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	hostKey, err := gossh.NewSignerFromKey(private)
	if err != nil {
		t.Fatal(err)
	}
	hostRecord := knownhosts.Line([]string{"fixture-mgmt"}, hostKey.PublicKey()) + "\n"
	if err := os.WriteFile(filepath.Join(home, ".ssh", "known_hosts"), []byte(hostRecord), 0o600); err != nil {
		t.Fatal(err)
	}
	hostCheck, err := hostKeyCallbackFor("yes")
	if err != nil {
		t.Fatal(err)
	}
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = listener.Close() })
	server := &gossh.ServerConfig{NoClientAuth: true}
	server.AddHostKey(hostKey)
	source := make(chan string, 2)
	go func() {
		for range 2 {
			conn, err := listener.Accept()
			if err != nil {
				return
			}
			source <- conn.RemoteAddr().(*net.TCPAddr).IP.String()
			connection, channels, requests, err := gossh.NewServerConn(conn, server)
			if err != nil {
				_ = conn.Close()
				continue
			}
			go gossh.DiscardRequests(requests)
			go func() {
				defer func() { _ = connection.Close() }()
				for channel := range channels {
					_ = channel.Reject(gossh.Prohibited, "handshake fixture")
				}
			}()
		}
	}()
	port := listener.Addr().(*net.TCPAddr).Port
	cfg := Config{LocalAddress: "127.0.0.1", HostKeyAlias: "fixture-mgmt", ConnectTimeout: time.Second}
	client, err := dialClient(cfg, "fixture", "127.0.0.1", port, nil, hostCheck)
	if err != nil {
		t.Fatal(err)
	}
	if err := client.Close(); err != nil {
		t.Fatal(err)
	}
	if address := <-source; address != cfg.LocalAddress {
		t.Fatalf("source address = %s, want %s", address, cfg.LocalAddress)
	}
	cfg.HostKeyAlias = "another-mgmt"
	if _, err := dialClient(cfg, "fixture", "127.0.0.1", port, nil, hostCheck); err == nil ||
		!strings.Contains(err.Error(), "key is unknown") {
		t.Fatalf("unrecorded alias = %v, want strict host-key failure", err)
	}
}

func TestRunHostname(t *testing.T) {
	// Live-host test: requires the user's ssh-config alias sync-spark-1.
	if os.Getenv("DGX_LIVE_SSH") != "1" {
		t.Skip("live ssh test (set DGX_LIVE_SSH=1 with a reachable alias)")
	}
	base, err := BaseArgs("", false)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	args := append(base, "sync-spark-1", "hostname")
	var stdout, stderr bytes.Buffer
	code, err := Run(args, nil, &stdout, &stderr)
	if err != nil {
		t.Fatalf("Run hostname: %v", err)
	}
	if code != 0 {
		t.Fatalf("Run hostname: exit %d, want 0 (stderr: %s)", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "spark-1") {
		t.Errorf("Run hostname stdout = %q, want substring spark-1", stdout.String())
	}
}

func TestRunFalseExit(t *testing.T) {
	// Live-host test: requires the user's ssh-config alias sync-spark-1.
	if os.Getenv("DGX_LIVE_SSH") != "1" {
		t.Skip("live ssh test (set DGX_LIVE_SSH=1 with a reachable alias)")
	}
	base, err := BaseArgs("", false)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	args := append(base, "sync-spark-1", "false")
	var stdout, stderr bytes.Buffer
	code, err := Run(args, nil, &stdout, &stderr)
	if err != nil {
		t.Fatalf("Run false: %v, want nil error for non-zero exit", err)
	}
	if code == 0 {
		t.Error("Run false: exit 0, want non-zero")
	}
}

func TestRunUnreachable(t *testing.T) {
	base, err := BaseArgs("", false)
	if err != nil {
		t.Fatalf("BaseArgs: %v", err)
	}
	// Explicit ConnectTimeout like the original implementation; .invalid never resolves so
	// ssh fails fast via DNS rather than hanging on a connection attempt.
	args := append(base, "-o", "ConnectTimeout=8", "no-such-spark.invalid", "hostname")
	var stdout, stderr bytes.Buffer
	code, err := Run(args, nil, &stdout, &stderr)
	if code == 0 && err == nil {
		t.Fatalf("Run unreachable: exit 0, want failure (stdout: %q)", stdout.String())
	}
	if err != nil && code != -1 {
		t.Errorf("Run unreachable: exit %d with error %v, want -1", code, err)
	}
}

func TestRunValidation(t *testing.T) {
	var stdout, stderr bytes.Buffer
	for _, args := range [][]string{nil, {}} {
		code, err := Run(args, nil, &stdout, &stderr)
		if err == nil {
			t.Errorf("Run(%v) = nil error, want rejection", args)
		} else if !strings.HasPrefix(err.Error(), "ssh: run: ") {
			t.Errorf("Run(%v) error = %v, want ssh: run: prefix", args, err)
		}
		if code == 0 {
			t.Errorf("Run(%v) exit 0, want non-zero on validation error", args)
		}
	}
	for _, args := range [][]string{{"\x00"}, {"sync-spark-1", "echo\x00bad"}} {
		code, err := Run(args, nil, &stdout, &stderr)
		if err == nil {
			t.Errorf("Run(%q) = nil error, want NUL rejection", args)
		} else if !strings.HasPrefix(err.Error(), "ssh: run: ") {
			t.Errorf("Run(%q) error = %v, want ssh: run: prefix", args, err)
		}
		if code == 0 {
			t.Errorf("Run(%q) exit 0, want non-zero on validation error", args)
		}
	}
}

// TestKeepAliveFailed pins the X2 keepalive rule: only a transport
// error counts as missed; a "no" reply (server answered) stays alive.
func TestKeepAliveFailed(t *testing.T) {
	if keepAliveFailed(nil) {
		t.Error("nil error reported as failed want alive")
	}
	if !keepAliveFailed(errors.New("connection reset")) {
		t.Error("transport error reported as alive want failed")
	}
}
