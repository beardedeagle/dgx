// Tests for the pure-Go probes: ICMP encoding/parsing against fabricated
// datagrams, ping matching against an in-memory packet connection (no
// sockets, no loopback traffic), socket probes against local listeners,
// and the Docker client against a local unix-socket HTTP server. No
// test touches the external network.
package doctor

import (
	"context"
	"encoding/binary"
	"errors"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

// echoReplyBytes builds a wire-valid ICMP echo reply datagram (type 0,
// code 0, correct checksum) for id/seq with an optional payload, so
// tests assert against bytes rather than a re-implementation.
func echoReplyBytes(id, seq uint16, payload []byte) []byte {
	msg := make([]byte, icmpHeaderSize+len(payload))
	msg[0] = icmpEchoReplyType
	binary.BigEndian.PutUint16(msg[4:6], id)
	binary.BigEndian.PutUint16(msg[6:8], seq)
	copy(msg[icmpHeaderSize:], payload)
	binary.BigEndian.PutUint16(msg[2:4], icmpChecksum(msg))
	return msg
}

func TestEncodeICMPEcho(t *testing.T) {
	req := encodeICMPEcho(0x1234, 0x00aa, []byte{0x61, 0x62})
	if len(req) != 10 {
		t.Fatalf("encodeICMPEcho len = %d, want 10", len(req))
	}
	if req[0] != icmpEchoRequestType || req[1] != 0 {
		t.Errorf("type/code = %d/%d, want 8/0", req[0], req[1])
	}
	if got := binary.BigEndian.Uint16(req[4:6]); got != 0x1234 {
		t.Errorf("id = %#x, want 0x1234", got)
	}
	if got := binary.BigEndian.Uint16(req[6:8]); got != 0x00aa {
		t.Errorf("seq = %#x, want 0x00aa", got)
	}
	if string(req[8:]) != "ab" {
		t.Errorf("payload = %q, want %q", req[8:], "ab")
	}
	// A well-formed datagram with its checksum field included sums to
	// zero; validates the checksum bytes against the checksum code path.
	if sum := icmpChecksum(req); sum != 0 {
		t.Errorf("icmpChecksum(encoded) = %#x, want 0", sum)
	}
}

func TestICMPChecksumEmpty(t *testing.T) {
	if got := icmpChecksum(nil); got != 0xffff {
		t.Errorf("icmpChecksum(nil) = %#x, want 0xffff", got)
	}
}

func TestParseICMPEchoReply(t *testing.T) {
	reply := echoReplyBytes(0x2222, 0x0007, []byte("hello"))
	id, seq, ok := parseICMPEchoReply(reply)
	if !ok || id != 0x2222 || seq != 0x0007 {
		t.Errorf("parseICMPEchoReply = (%#x, %#x, %v), want (0x2222, 0x7, true)", id, seq, ok)
	}

	for n := 0; n < icmpHeaderSize; n++ {
		if _, _, ok := parseICMPEchoReply(make([]byte, n)); ok {
			t.Errorf("parseICMPEchoReply(%d bytes) ok = true, want false", n)
		}
	}

	// A request (type 8) is not a reply.
	if _, _, ok := parseICMPEchoReply(encodeICMPEcho(1, 1, nil)); ok {
		t.Error("parseICMPEchoReply(request) ok = true, want false")
	}
	// Nonzero code is not an echo reply.
	badCode := echoReplyBytes(1, 1, nil)
	badCode[1] = 1
	binary.BigEndian.PutUint16(badCode[2:4], 0)
	binary.BigEndian.PutUint16(badCode[2:4], icmpChecksum(badCode))
	if _, _, ok := parseICMPEchoReply(badCode); ok {
		t.Error("parseICMPEchoReply(code 1) ok = true, want false")
	}
	// Corrupt bytes fail the checksum and must not parse.
	badSum := echoReplyBytes(1, 1, []byte{0x00})
	badSum[8] ^= 0xff
	if _, _, ok := parseICMPEchoReply(append(badSum, 0x00)); ok {
		t.Error("parseICMPEchoReply(corrupt) ok = true, want false")
	}
}

func TestPingInvalidArgs(t *testing.T) {
	if _, err := Ping("", time.Second, 0, false); err == nil {
		t.Error("Ping(empty host) err = nil, want error")
	}
	if _, err := Ping("127.0.0.1", time.Second, -1, false); err == nil {
		t.Error("Ping(negative size) err = nil, want error")
	}
}

func TestPingUnresolvable(t *testing.T) {
	ok, err := Ping("this-host-does-not-exist.invalid", 500*time.Millisecond, 0, false)
	if err != nil {
		t.Fatalf("Ping(unresolvable) err = %v, want nil (unreachable shape)", err)
	}
	if ok {
		t.Error("Ping(unresolvable) = true, want false")
	}
}

// TestPingLoopback allows hosts whose kernels do not permit ICMP sockets.
func TestPingLoopback(t *testing.T) {
	ok, err := Ping("127.0.0.1", time.Second, 0, false)
	if err != nil {
		t.Fatalf("Ping(127.0.0.1) err = %v, want nil", err)
	}
	t.Logf("Ping(127.0.0.1) reachable = %v", ok)
	ok, err = Ping("127.0.0.1", time.Second, 0, true)
	if err != nil {
		t.Fatalf("Ping(127.0.0.1, jumbo) err = %v, want nil", err)
	}
	t.Logf("Ping(127.0.0.1, jumbo) reachable = %v", ok)
}

// fakeConn is an in-memory net.PacketConn replaying canned packets, so
// pingOnce's matching loop is testable without sockets.
type fakeConn struct {
	replies  [][]byte
	written  [][]byte
	writeErr error
	dst      net.Addr
	source   net.Addr
}

func (f *fakeConn) WriteTo(b []byte, dst net.Addr) (int, error) {
	if f.writeErr != nil {
		return 0, f.writeErr
	}
	f.written = append(f.written, append([]byte(nil), b...))
	f.dst = dst
	return len(b), nil
}

func (f *fakeConn) ReadFrom(b []byte) (int, net.Addr, error) {
	if len(f.replies) == 0 {
		return 0, nil, errors.New("fake: no more replies")
	}
	pkt := f.replies[0]
	f.replies = f.replies[1:]
	source := f.source
	if source == nil {
		source = f.dst
	}
	return copy(b, pkt), source, nil
}

func (f *fakeConn) Close() error                     { return nil }
func (f *fakeConn) LocalAddr() net.Addr              { return nil }
func (f *fakeConn) SetDeadline(time.Time) error      { return nil }
func (f *fakeConn) SetReadDeadline(time.Time) error  { return nil }
func (f *fakeConn) SetWriteDeadline(time.Time) error { return nil }

func TestPingOnceMatching(t *testing.T) {
	dst, err := net.ResolveIPAddr("ip4", "127.0.0.1")
	if err != nil {
		t.Fatalf("ResolveIPAddr: %v", err)
	}
	req := encodeICMPEcho(0x4242, 9, nil)
	conn := &fakeConn{replies: [][]byte{echoReplyBytes(0x4242, 9, nil)}}
	if got := pingOnce(conn, dst, 0x4242, 9, req, time.Second); !got {
		t.Error("pingOnce(matching reply) = false, want true")
	}
	if len(conn.written) != 1 {
		t.Fatalf("writes = %d, want 1", len(conn.written))
	}

	// Foreign ids are skipped; the matching reply still wins.
	conn = &fakeConn{replies: [][]byte{
		echoReplyBytes(0x1111, 9, nil),
		[]byte{1, 2, 3},
		echoReplyBytes(0x4242, 9, nil),
	}}
	if got := pingOnce(conn, dst, 0x4242, 9, req, time.Second); !got {
		t.Error("pingOnce(foreign then matching) = false, want true")
	}

	// No matching reply before the queue runs dry: false.
	conn = &fakeConn{replies: [][]byte{echoReplyBytes(0x1111, 9, nil)}}
	if got := pingOnce(conn, dst, 0x4242, 9, req, time.Second); got {
		t.Error("pingOnce(foreign only) = true, want false")
	}

	conn = &fakeConn{
		replies: [][]byte{echoReplyBytes(0x4242, 9, nil)},
		source:  &net.IPAddr{IP: net.IPv4(127, 0, 0, 2)},
	}
	if got := pingOnce(conn, dst, 0x4242, 9, req, time.Second); got {
		t.Error("pingOnce(other source) = true, want false")
	}

	jumbo := encodeICMPEcho(0x4242, 9, make([]byte, DefaultJumboPayload))
	conn = &fakeConn{replies: [][]byte{echoReplyBytes(0x4242, 9, nil)}}
	if got := pingOnce(conn, dst, 0x4242, 9, jumbo, time.Second); got {
		t.Error("pingOnce(short reply to jumbo probe) = true, want false")
	}

	// Write failure: false, no hang.
	conn = &fakeConn{writeErr: errors.New("fake: write failed")}
	if got := pingOnce(conn, dst, 0x4242, 9, req, time.Second); got {
		t.Error("pingOnce(write error) = true, want false")
	}
}

func TestSocketProbe(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("Listen: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port

	// Accept-then-close: the listener still accepts, so the dial
	// succeeds — the nc -z verdict.
	go func() {
		c, err := ln.Accept()
		if err == nil {
			_ = c.Close()
		}
	}()
	ok, err := SocketProbe("127.0.0.1", port, time.Second)
	if err != nil || !ok {
		t.Errorf("SocketProbe(open) = (%v, %v), want (true, nil)", ok, err)
	}
	_ = ln.Close()

	// Nothing listening now: refused reads as closed, no error.
	ok, err = SocketProbe("127.0.0.1", port, time.Second)
	if err != nil || ok {
		t.Errorf("SocketProbe(closed) = (%v, %v), want (false, nil)", ok, err)
	}

	// A second listener-style case: wrong (non-listening) address
	// reads as closed within the timeout.
	start := time.Now()
	ok, err = SocketProbe("192.0.2.1", 22, 300*time.Millisecond)
	if err != nil || ok {
		t.Errorf("SocketProbe(unroutable) = (%v, %v), want (false, nil)", ok, err)
	}
	t.Logf("SocketProbe(unroutable) took %s", time.Since(start))

	if _, err := SocketProbe("127.0.0.1", 0, time.Second); err == nil {
		t.Error("SocketProbe(port 0) err = nil, want error")
	}
	if _, err := SocketProbe("127.0.0.1", 70000, time.Second); err == nil {
		t.Error("SocketProbe(port 70000) err = nil, want error")
	}
	if _, err := SocketProbe("", 22, time.Second); err == nil {
		t.Error("SocketProbe(empty host) err = nil, want error")
	}
}

const fixtureDockerInfo = `{"LoggingDriver":"json-file","LiveRestoreEnabled":true,"ServerVersion":"26.0.2"}`

const fixtureDockerImages = `[
  {"Id":"sha256:aaa","RepoTags":["vllm/openai:latest","vllm/openai:v0.9"]},
  {"Id":"sha256:bbb","RepoTags":["nginx:1.25"]},
  {"Id":"sha256:ccc","RepoTags":null,"RepoDigests":["<none>@<none>"]}
]`

// startDockerSocket serves the given route bodies over a unix socket in
// a temp dir and returns the socket path plus a cleanup func. It is a
// real unix-socket HTTP server (no mocks), standing in for
// /var/run/docker.sock.
func startDockerSocket(t *testing.T, routes map[string]string) (string, func()) {
	t.Helper()
	sock := filepath.Join(t.TempDir(), "docker.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatalf("Listen(unix): %v", err)
	}
	base := http.NewServeMux()
	for path, body := range routes {
		base.HandleFunc(path, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(body))
		})
	}
	srv := &http.Server{Handler: base}
	go func() { _ = srv.Serve(ln) }()
	return sock, func() { _ = srv.Close() }
}

func TestDockerInfo(t *testing.T) {
	sock, cleanup := startDockerSocket(t, map[string]string{"/info": fixtureDockerInfo})
	defer cleanup()
	c := NewDockerClient(sock)
	if !c.Available() {
		t.Fatal("Available() = false, want true over a real unix socket")
	}
	ctx := context.Background()

	info, err := c.Info(ctx)
	if err != nil {
		t.Fatalf("Info: %v", err)
	}
	if info.LoggingDriver != "json-file" || !info.LiveRestoreEnabled {
		t.Errorf("Info = %+v, want {json-file true}", info)
	}
	if got, err := c.InfoField(ctx, "LoggingDriver"); err != nil || got != "json-file" {
		t.Errorf("InfoField(LoggingDriver) = (%q, %v), want (json-file, nil)", got, err)
	}
	if got, err := c.InfoField(ctx, "LiveRestoreEnabled"); err != nil || got != "true" {
		t.Errorf("InfoField(LiveRestoreEnabled) = (%q, %v), want (true, nil)", got, err)
	}
	if _, err := c.InfoField(ctx, "Nope"); err == nil {
		t.Error("InfoField(unknown) err = nil, want error")
	}
}

func TestDockerImages(t *testing.T) {
	sock, cleanup := startDockerSocket(t, map[string]string{"/images/json": fixtureDockerImages})
	defer cleanup()
	c := NewDockerClient(sock)
	ctx := context.Background()

	tags, err := c.Images(ctx)
	if err != nil {
		t.Fatalf("Images: %v", err)
	}
	want := []string{"vllm/openai:latest", "vllm/openai:v0.9", "nginx:1.25", "<none>:<none>"}
	if !slices.Equal(tags, want) {
		t.Errorf("Images = %v, want %v", tags, want)
	}
	if ok, err := c.HasVLLM(ctx); err != nil || !ok {
		t.Errorf("HasVLLM = (%v, %v), want (true, nil)", ok, err)
	}
	if ok, err := c.HasImage(ctx, "vllm"); err != nil || !ok {
		t.Errorf("HasImage(vllm) = (%v, %v), want (true, nil)", ok, err)
	}
	if ok, err := c.HasImage(ctx, "missing"); err != nil || ok {
		t.Errorf("HasImage(missing) = (%v, %v), want (false, nil)", ok, err)
	}
	// grep -q is case-sensitive; a capitalised needle must not match.
	if ok, err := c.HasImage(ctx, "VLLM"); err != nil || ok {
		t.Errorf("HasImage(VLLM) = (%v, %v), want (false, nil) (grep -q semantics)", ok, err)
	}
}

func TestDockerMissingSocket(t *testing.T) {
	c := NewDockerClient(filepath.Join(t.TempDir(), "absent.sock"))
	if c.Available() {
		t.Fatal("Available() = true for a missing socket, want false")
	}
	ctx := context.Background()
	if _, err := c.Info(ctx); !errors.Is(err, ErrDockerUnavailable) {
		t.Errorf("Info err = %v, want ErrDockerUnavailable", err)
	}
	if _, err := c.HasVLLM(ctx); !errors.Is(err, ErrDockerUnavailable) {
		t.Errorf("HasVLLM err = %v, want ErrDockerUnavailable", err)
	}

	// A regular file at the socket path is not a Docker socket.
	plain := filepath.Join(t.TempDir(), "plain.sock")
	if err := os.WriteFile(plain, []byte("{}"), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	reg := NewDockerClient(plain)
	if reg.Available() {
		t.Fatal("Available() = true for a regular file, want false")
	}
	if _, err := reg.Info(ctx); !errors.Is(err, ErrDockerUnavailable) {
		t.Errorf("Info(regular file) err = %v, want ErrDockerUnavailable", err)
	}
}

func TestDockerServerError(t *testing.T) {
	sock := filepath.Join(t.TempDir(), "docker.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatalf("Listen(unix): %v", err)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	})}
	go func() { _ = srv.Serve(ln) }()
	defer func() { _ = srv.Close() }()

	c := NewDockerClient(sock)
	_, err = c.Info(context.Background())
	if err == nil {
		t.Fatal("Info err = nil, want non-200 status error")
	}
	if errors.Is(err, ErrDockerUnavailable) {
		t.Errorf("Info err = %v, must not read as docker-missing", err)
	}
	if got := err.Error(); !strings.Contains(got, "500") {
		t.Errorf("Info err = %q, want the 500 status in it", got)
	}
}

func TestParseDockerImagesEdges(t *testing.T) {
	if _, err := parseDockerImages([]byte(`{`)); err == nil {
		t.Error("parseDockerImages(malformed) err = nil, want error")
	}
	got, err := parseDockerImages([]byte(`[]`))
	if err != nil || len(got) != 0 {
		t.Errorf("parseDockerImages(empty) = (%v, %v), want ([], nil)", got, err)
	}
	got, err = parseDockerImages([]byte(`[{"RepoTags":["a:vllm-1"]}]`))
	if err != nil || !slices.Equal(got, []string{"a:vllm-1"}) {
		t.Errorf("parseDockerImages(tag match) = (%v, %v)", got, err)
	}
	if _, err := parseDockerInfo([]byte(`nope`)); err == nil {
		t.Error("parseDockerInfo(malformed) err = nil, want error")
	}
}
