package equiv

import (
	"bytes"
	"crypto/ed25519"
	"encoding/pem"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/beardedeagle/dgx/internal/tx"
	"golang.org/x/crypto/ssh"
)

// TestOracleLocalGrantDiff compares successful public grants when there
// are no managed peers, including repeat grants and unrelated SSH config.
func TestOracleLocalGrantDiff(t *testing.T) {
	commands := compileOraclePair(t)
	hosts, err := os.ReadFile("/etc/hosts")
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(hosts, []byte("# spark-pair-begin")) {
		t.Fatal("local grant equivalence requires an isolated hosts file without managed peers")
	}
	key, _, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	public, err := ssh.NewPublicKey(key)
	if err != nil {
		t.Fatal(err)
	}
	base := strings.TrimSpace(string(ssh.MarshalAuthorizedKey(public)))
	const config = "Host personal-host\n    HostName 127.0.0.1\n"
	for _, entry := range commands {
		t.Run(entry.name, func(t *testing.T) {
			home := t.TempDir()
			dir := filepath.Join(home, ".ssh")
			if err := os.Mkdir(dir, 0o750); err != nil {
				t.Fatal(err)
			}
			authKeys := filepath.Join(dir, "authorized_keys")
			writeFixture(t, authKeys, base+" original", 0o640)
			sshConfig := filepath.Join(dir, "config")
			writeFixture(t, sshConfig, config, 0o640)
			literalKey := base + " client $(touch " + filepath.Join(home, "executed") + ")"
			for range 2 {
				entry.run(t, home, "", "", 0, "grant", literalKey)
				assertFileContents(t, authKeys, base+" original\n"+literalKey+"\n")
				assertMode(t, authKeys, 0o600)
				assertMode(t, dir, 0o700)
				assertFileContents(t, sshConfig, config)
				assertMode(t, sshConfig, 0o640)
				assertAbsent(t, filepath.Join(tx.LogDirFor(home), "active"))
				assertAbsent(t, filepath.Join(home, "executed"))
			}
			records, err := filepath.Glob(filepath.Join(tx.LogDirFor(home), "decision-*"))
			if err != nil || len(records) != 2 {
				t.Fatalf("grant decision records = %v, %v", records, err)
			}
			for _, record := range records {
				runID := strings.TrimPrefix(filepath.Base(record), "decision-")
				assertFileContents(t, record, runID+" accepted done\n")
			}
		})
	}
}

// TestOraclePreparedGrantRecoveryDiff exercises the peer-side grant and
// recovery dispatcher before and after the coordinator is reachable.
func TestOraclePreparedGrantRecoveryDiff(t *testing.T) {
	const runID = "d90daa027483b5d8c254936b8b167bec"
	for _, entry := range compileOraclePair(t) {
		t.Run(entry.name, func(t *testing.T) {
			home := t.TempDir()
			logDir := tx.LogDirFor(home)
			runDir := filepath.Join(logDir, "run-"+runID)
			coordDir := t.TempDir()
			decision := filepath.Join(coordDir, "decision-"+runID)
			publicKey := startCoordinator(t, home, decision)
			sshDir := filepath.Join(home, ".ssh")
			authKeys := filepath.Join(sshDir, "authorized_keys")
			active := filepath.Join(logDir, "active")
			localDecision := filepath.Join(logDir, "decision-"+runID)
			original := publicKey + " admin original"
			grant := publicKey + " client $(touch " + filepath.Join(home, "executed") + ")"
			provisional := original + "\n" + grant + "\n"
			writeFixture(t, authKeys, original, 0o640)

			entry.run(t, home, runID, "", 0, "_prepare-peer", "127.0.0.1", coordDir, "")
			entry.run(t, home, runID, grant+"\n", 0, "_grant-local")
			entry.run(t, home, runID, grant+"\n", 0, "_grant-local")
			assertFileContents(t, authKeys, provisional)
			assertMode(t, authKeys, 0o600)
			assertAbsent(t, filepath.Join(home, "executed"))
			entry.run(t, home, runID, "", 0, "_prepare-commit")
			assertFileContents(t, filepath.Join(runDir, "prepared"), runID+"\n")

			output := entry.run(t, home, "", "", 1, "_rollback-local", runID)
			if !strings.Contains(output, "decision pending") {
				t.Fatalf("coordinator loss did not report the pending decision\n%s", output)
			}
			assertFileContents(t, active, runID+"\n")
			assertFileContents(t, localDecision, runID+" pending\n")
			assertFileContents(t, authKeys, provisional)
			assertAbsent(t, filepath.Join(runDir, "rolled-back"))

			writeFixture(t, decision, runID+" abort\n", 0o600)
			entry.run(t, home, "", "", 0, "_rollback-local", runID)
			assertFileContents(t, authKeys, original)
			assertMode(t, authKeys, 0o640)
			assertFileContents(t, localDecision, runID+" abort\n")
			assertFileContents(t, active, runID+"\n")
			entry.run(t, home, "", "", 0, "_rollback-local", runID, "--coordinator")
			entry.run(t, home, "", "", 0, "_rollback-local", runID, "--coordinator")
			assertAbsent(t, active)
			assertFileContents(t, authKeys, original)
			assertAbsent(t, filepath.Join(home, "executed"))
		})
	}
}

func startCoordinator(t *testing.T, home, decision string) string {
	t.Helper()
	sshBinary, err := exec.LookPath("ssh")
	if err != nil {
		t.Fatal(err)
	}
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = listener.Close() })
	_, hostKey, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	hostSigner, err := ssh.NewSignerFromKey(hostKey)
	if err != nil {
		t.Fatal(err)
	}
	clientKey, clientPrivate, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	clientPublic, err := ssh.NewPublicKey(clientKey)
	if err != nil {
		t.Fatal(err)
	}
	privatePEM, err := ssh.MarshalPrivateKey(clientPrivate, "test coordinator client")
	if err != nil {
		t.Fatal(err)
	}
	sshDir := filepath.Join(home, ".ssh")
	bin := filepath.Join(home, "bin")
	for _, path := range []string{sshDir, bin} {
		if err := os.Mkdir(path, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	fingerprint := strings.TrimSpace(string(ssh.MarshalAuthorizedKey(hostSigner.PublicKey())))
	addr := listener.Addr().(*net.TCPAddr)
	writeFixture(t, filepath.Join(sshDir, "known_hosts"), fmt.Sprintf("[127.0.0.1]:%d %s\n", addr.Port, fingerprint), 0o600)
	writeFixture(t, filepath.Join(sshDir, "id_ed25519"), string(pem.EncodeToMemory(privatePEM)), 0o600)
	writeFixture(t, filepath.Join(sshDir, "config"), fmt.Sprintf("Host 127.0.0.1\n    Port %d\n    UserKnownHostsFile %s\n    IdentityFile %s\n",
		addr.Port, filepath.Join(sshDir, "known_hosts"), filepath.Join(sshDir, "id_ed25519")), 0o600)
	// OpenSSH resolves its default home through passwd. The SDK uses HOME.
	writeFixture(t, filepath.Join(bin, "ssh"), fmt.Sprintf("#!/bin/sh\nexec %q -F \"$HOME/.ssh/config\" \"$@\"\n", sshBinary), 0o700)

	config := &ssh.ServerConfig{
		PublicKeyCallback: func(conn ssh.ConnMetadata, key ssh.PublicKey) (*ssh.Permissions, error) {
			if conn.User() != "dgx-fixture" || !bytes.Equal(key.Marshal(), clientPublic.Marshal()) {
				return nil, fmt.Errorf("unexpected fixture client identity")
			}
			return nil, nil
		},
	}
	config.AddHostKey(hostSigner)
	go func() {
		for {
			conn, err := listener.Accept()
			if err != nil {
				return
			}
			payload, err := os.ReadFile(decision)
			if err != nil {
				// Drop the transport until the coordinator has a decision.
				_ = conn.Close()
				continue
			}
			go serveDecision(conn, config, "cat -- "+decision, payload)
		}
	}()
	return strings.TrimSpace(string(ssh.MarshalAuthorizedKey(clientPublic)))
}

func serveDecision(conn net.Conn, config *ssh.ServerConfig, command string, payload []byte) {
	defer func() { _ = conn.Close() }()
	if err := conn.SetDeadline(time.Now().Add(5 * time.Second)); err != nil {
		return
	}
	server, channels, requests, err := ssh.NewServerConn(conn, config)
	if err != nil {
		return
	}
	defer func() { _ = server.Close() }()
	go ssh.DiscardRequests(requests)
	for channel := range channels {
		if channel.ChannelType() != "session" {
			_ = channel.Reject(ssh.UnknownChannelType, "expected a session")
			continue
		}
		stream, requests, err := channel.Accept()
		if err != nil {
			return
		}
		defer func() { _ = stream.Close() }()
		for request := range requests {
			var execRequest struct{ Command string }
			if request.Type != "exec" || ssh.Unmarshal(request.Payload, &execRequest) != nil || execRequest.Command != command {
				_ = request.Reply(false, nil)
				continue
			}
			if err := request.Reply(true, nil); err != nil {
				return
			}
			if _, err := stream.Write(payload); err != nil {
				return
			}
			_, _ = stream.SendRequest("exit-status", false, ssh.Marshal(struct{ Status uint32 }{0}))
			return
		}
	}
}

func writeFixture(t *testing.T, path, content string, mode os.FileMode) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), mode); err != nil {
		t.Fatal(err)
	}
}

func assertMode(t *testing.T, path string, mode os.FileMode) {
	t.Helper()
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != mode {
		t.Fatalf("%s mode = %o, want %o", path, got, mode)
	}
}

func assertAbsent(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Lstat(path); !os.IsNotExist(err) {
		t.Fatalf("%s should be absent: %v", path, err)
	}
}
