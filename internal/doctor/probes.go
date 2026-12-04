// Package doctor network probes and Docker client (pure-Go replacements
// for the ping, nc and docker binaries the original implementation
// executes). The helpers here mirror the original implementation's probe
// shapes: ICMP echo requests with iputils-compatible sizing, TCP
// existence checks, and Docker Engine HTTP calls over the local unix
// socket. No external process is spawned from this file; the command
// layer keeps its exec plumbing beside these calls and adopts them.
package doctor

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"
)

// Probes mirror the original implementation's ping timeouts and jumbo
// sizing: a 2 s wait per probe and an 8972-byte payload for the jumbo
// check (20-byte IPv4 header + 8-byte ICMP header + 8972 = a 9000-byte
// frame, one jumbo MTU end to end).
const (
	// DefaultPingTimeout is the per-probe wait when the caller does not
	// name one (-W 2).
	DefaultPingTimeout = 2 * time.Second
	// DefaultSocketTimeout is the per-probe wait for port probes (-w 2).
	DefaultSocketTimeout = 2 * time.Second
	// DefaultJumboPayload is the ping -s payload of the jumbo-frame check.
	DefaultJumboPayload = 8972
	// DefaultDockerSocket is the Docker Engine unix socket path.
	DefaultDockerSocket = "/var/run/docker.sock"
)

// icmpEchoRequestType and icmpEchoReplyType are the ICMPv4 echo message
// types; icmpHeaderSize is the fixed 8-byte header every echo message
// carries before its payload.
const (
	icmpEchoRequestType = 8
	icmpEchoReplyType   = 0
	icmpHeaderSize      = 8
)

// ErrDockerUnavailable reports a missing or unusable Docker Engine
// socket. It mirrors the original implementation's docker-missing
// verdict: the caller treats any error wrapping it as "docker missing".
var ErrDockerUnavailable = errors.New("docker: socket unavailable")

// encodeICMPEcho builds one ICMPv4 Echo Request datagram (type 8,
// code 0) with the given identifier, sequence and payload. The checksum
// is computed over the whole datagram. Payload zeroes are emitted
// verbatim; ping varies payload content on the wire but the original
// implementation only reads the exit status, so the bytes never affect
// the verdict. The returned message is what
// net.PacketConn("ip4:icmp") transmits: the kernel adds the IPv4 header.
func encodeICMPEcho(id, seq uint16, payload []byte) []byte {
	msg := make([]byte, icmpHeaderSize+len(payload))
	msg[0] = icmpEchoRequestType
	binary.BigEndian.PutUint16(msg[4:6], id)
	binary.BigEndian.PutUint16(msg[6:8], seq)
	copy(msg[icmpHeaderSize:], payload)
	binary.BigEndian.PutUint16(msg[2:4], icmpChecksum(msg))
	return msg
}

// parseICMPEchoReply validates one datagram read from an "ip4:icmp"
// socket and extracts the echo identifier and sequence. Only type-0
// code-0 replies with a valid checksum parse; anything else (echo
// requests, errors, truncated or corrupt bytes) reports ok=false, so the
// caller skips it and keeps waiting.
func parseICMPEchoReply(buf []byte) (id, seq uint16, ok bool) {
	if len(buf) < icmpHeaderSize {
		return 0, 0, false
	}
	if buf[0] != icmpEchoReplyType || buf[1] != 0 {
		return 0, 0, false
	}
	if icmpChecksum(buf) != 0 {
		return 0, 0, false
	}
	return binary.BigEndian.Uint16(buf[4:6]), binary.BigEndian.Uint16(buf[6:8]), true
}

// icmpChecksum computes the RFC 792 Internet checksum of data: the
// ones-complement sum of 16-bit big-endian words folded to 16 bits and
// complemented. A well-formed datagram with its checksum field included
// sums to zero, which is how the parser validates replies.
func icmpChecksum(data []byte) uint16 {
	var sum uint32
	for len(data) >= 2 {
		sum += uint32(binary.BigEndian.Uint16(data[:2]))
		data = data[2:]
	}
	if len(data) == 1 {
		sum += uint32(data[0]) << 8
	}
	for sum>>16 != 0 {
		sum = (sum & 0xffff) + (sum >> 16)
	}
	return ^uint16(sum)
}

// Ping sends one IPv4 ICMP echo request and reports whether host returns
// the corresponding reply. The timeout includes resolution. Size is the
// payload in bytes, or zero for the default (56 bytes, 8972 for jumbo).
// Jumbo probes require a socket that can prohibit IPv4 fragmentation.
// Invalid arguments return errors, and network failures return false.
func Ping(host string, timeout time.Duration, size int, jumbo bool) (bool, error) {
	if host == "" {
		return false, fmt.Errorf("doctor: ping: empty host")
	}
	if size < 0 || size > 65507 {
		return false, fmt.Errorf("doctor: ping: invalid payload size %d", size)
	}
	if timeout <= 0 {
		timeout = DefaultPingTimeout
	}
	if size == 0 {
		size = 56
		if jumbo {
			size = DefaultJumboPayload
		}
	}
	deadline := time.Now().Add(timeout)
	ctx, cancel := context.WithDeadline(context.Background(), deadline)
	defer cancel()
	ips, err := net.DefaultResolver.LookupIP(ctx, "ip4", host)
	if err != nil || len(ips) == 0 {
		return false, nil
	}
	conn, id, err := pingSocket(jumbo)
	if err != nil {
		return false, nil
	}
	defer func() { _ = conn.Close() }()
	dst := net.Addr(&net.IPAddr{IP: ips[0]})
	if _, datagram := conn.LocalAddr().(*net.UDPAddr); datagram {
		dst = &net.UDPAddr{IP: ips[0]}
	}
	payload := make([]byte, size)
	rand.Read(payload)
	return pingOnce(conn, dst, id, 1, encodeICMPEcho(id, 1, payload), time.Until(deadline)), nil
}

func pingAddressIP(addr net.Addr) net.IP {
	switch addr := addr.(type) {
	case *net.IPAddr:
		return addr.IP
	case *net.UDPAddr:
		return addr.IP
	}
	return nil
}

// The size, nonce and source also identify the request when several raw
// sockets in the process use the same ICMP identifier.
func pingOnce(conn net.PacketConn, dst net.Addr, id, seq uint16, req []byte, timeout time.Duration) bool {
	if timeout <= 0 || conn.SetDeadline(time.Now().Add(timeout)) != nil {
		return false
	}
	if _, err := conn.WriteTo(req, dst); err != nil {
		return false
	}
	buf := make([]byte, 65536)
	for {
		n, source, err := conn.ReadFrom(buf)
		if err != nil {
			return false
		}
		if rid, rseq, ok := parseICMPEchoReply(buf[:n]); ok && rid == id && rseq == seq &&
			pingAddressIP(source).Equal(pingAddressIP(dst)) && bytes.Equal(buf[icmpHeaderSize:n], req[icmpHeaderSize:]) {
			return true
		}
	}
}

// SocketProbe reports whether host accepts a TCP connection on port
// within the timeout. It replaces the original implementation's
// `nc -z -w 2 $host 22` existence check: nc's output carries no verdict
// beyond its exit status, so only the bool is kept. A refused
// connection, filtered port and dial timeout all read as (false, nil) —
// the original implementation's nc nonzero exit — and callers branch on
// the bool alone.
//
// Args: host is a hostname or IP literal; port must be 1-65535;
// timeout bounds the dial (<=0 uses DefaultSocketTimeout).
//
// Returns: (true, nil) on connect, (false, nil) on any dial failure,
// or (false, error) for invalid arguments (empty host, out-of-range
// port).
func SocketProbe(host string, port int, timeout time.Duration) (bool, error) {
	if host == "" {
		return false, fmt.Errorf("doctor: socket probe: empty host")
	}
	if port < 1 || port > 65535 {
		return false, fmt.Errorf("doctor: socket probe: invalid port %d", port)
	}
	if timeout <= 0 {
		timeout = DefaultSocketTimeout
	}
	conn, err := net.DialTimeout("tcp", net.JoinHostPort(host, strconv.Itoa(port)), timeout)
	if err != nil {
		return false, nil
	}
	_ = conn.Close()
	return true, nil
}

// DockerInfo is the subset of GET /info that cmd_doctor reads: the
// logging driver and the live-restore flag (docker info --format
// {{.LoggingDriver}} and {{.LiveRestoreEnabled}}).
type DockerInfo struct {
	LoggingDriver      string
	LiveRestoreEnabled bool
}

// DockerClient is a thin Docker Engine client over the local unix
// socket: GET /info and GET /images/json with no Docker SDK. Every
// operation fails closed with ErrDockerUnavailable when the socket is
// missing or unusable, which the caller maps to the original
// implementation's docker-missing verdict (command -v docker failing,
// tune-docker's Requires "docker"). The socket path defaults to
// DefaultDockerSocket, or to $DOCKER_HOST when it names a unix://
// endpoint, matching the docker CLI's own selection.
type DockerClient struct {
	socketPath string
	hc         *http.Client
}

// NewDockerClient returns a client for socketPath; an empty socketPath
// selects DOCKER_HOST (unix:// only) or DefaultDockerSocket.
func NewDockerClient(socketPath string) *DockerClient {
	if socketPath == "" {
		socketPath = defaultDockerSocketPath()
	}
	return &DockerClient{
		socketPath: socketPath,
		hc: &http.Client{
			Timeout: 15 * time.Second,
			Transport: &http.Transport{
				DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
					var d net.Dialer
					return d.DialContext(ctx, "unix", socketPath)
				},
			},
		},
	}
}

// defaultDockerSocketPath resolves the socket the docker CLI would use:
// $DOCKER_HOST in unix:// form, else DefaultDockerSocket.
func defaultDockerSocketPath() string {
	if host := os.Getenv("DOCKER_HOST"); strings.HasPrefix(host, "unix://") {
		return strings.TrimPrefix(host, "unix://")
	}
	return DefaultDockerSocket
}

// Available reports whether the socket exists as a socket file. It is
// the pure-Go form of the original implementation's docker presence
// probe: a false return means "docker missing" to the caller.
func (c *DockerClient) Available() bool {
	st, err := os.Stat(c.socketPath)
	return err == nil && st.Mode()&os.ModeSocket != 0
}

// getJSON GETs one Engine endpoint and returns its body. A missing
// socket, dial failure, or non-200 status is an error: the first two
// wrap ErrDockerUnavailable (docker-missing semantics); a non-200 from
// a live daemon is reported by status.
func (c *DockerClient) getJSON(ctx context.Context, path string) ([]byte, error) {
	if !c.Available() {
		return nil, fmt.Errorf("doctor: docker: %w: %s", ErrDockerUnavailable, c.socketPath)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://docker"+path, nil)
	if err != nil {
		return nil, fmt.Errorf("doctor: docker: %w: %v", ErrDockerUnavailable, err)
	}
	resp, err := c.hc.Do(req)
	if err != nil {
		return nil, fmt.Errorf("doctor: docker: %w: %v", ErrDockerUnavailable, err)
	}
	defer func() { _ = resp.Body.Close() }()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return nil, fmt.Errorf("doctor: docker: read %s: %w", path, err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("doctor: docker: GET %s: %s", path, resp.Status)
	}
	return data, nil
}

// parseDockerInfo extracts the doctor fields from GET /info JSON.
func parseDockerInfo(data []byte) (DockerInfo, error) {
	var raw struct {
		LoggingDriver      string `json:"LoggingDriver"`
		LiveRestoreEnabled bool   `json:"LiveRestoreEnabled"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return DockerInfo{}, fmt.Errorf("doctor: docker: parse /info: %w", err)
	}
	return DockerInfo{LoggingDriver: raw.LoggingDriver, LiveRestoreEnabled: raw.LiveRestoreEnabled}, nil
}

// Info returns GET /info's LoggingDriver and LiveRestoreEnabled fields.
func (c *DockerClient) Info(ctx context.Context) (DockerInfo, error) {
	data, err := c.getJSON(ctx, "/info")
	if err != nil {
		return DockerInfo{}, err
	}
	return parseDockerInfo(data)
}

// InfoField returns one doctor field in the original implementation's
// `docker info --format {{.X}}` spelling: the raw driver string, or
// "true"/"false" for the bool. Field must be "LoggingDriver" or
// "LiveRestoreEnabled".
func (c *DockerClient) InfoField(ctx context.Context, field string) (string, error) {
	info, err := c.Info(ctx)
	if err != nil {
		return "", err
	}
	switch field {
	case "LoggingDriver":
		return info.LoggingDriver, nil
	case "LiveRestoreEnabled":
		return strconv.FormatBool(info.LiveRestoreEnabled), nil
	default:
		return "", fmt.Errorf("doctor: docker: unknown info field %q", field)
	}
}

// parseDockerImages renders GET /images/json as the original
// implementation's `docker images --format {{.Repository}}:{{.Tag}}`
// lines: one repository:tag string per tag. Entries with no tags (the
// CLI's <none>:<none> lines) render as "<none>:<none>", so a
// containment check over the result matches `grep -q` exactly.
func parseDockerImages(data []byte) ([]string, error) {
	var entries []struct {
		RepoTags []string `json:"RepoTags"`
	}
	if err := json.Unmarshal(data, &entries); err != nil {
		return nil, fmt.Errorf("doctor: docker: parse /images/json: %w", err)
	}
	var tags []string
	for _, e := range entries {
		if len(e.RepoTags) == 0 {
			tags = append(tags, "<none>:<none>")
			continue
		}
		tags = append(tags, e.RepoTags...)
	}
	return tags, nil
}

// Images returns every image's repository:tag strings (the
// docker images --format output shape).
func (c *DockerClient) Images(ctx context.Context) ([]string, error) {
	data, err := c.getJSON(ctx, "/images/json")
	if err != nil {
		return nil, err
	}
	return parseDockerImages(data)
}

// HasImage reports whether any repository:tag string contains substr,
// mirroring `docker images ... | grep -q <substr>` (case-sensitive
// containment, exactly as the grep does).
func (c *DockerClient) HasImage(ctx context.Context, substr string) (bool, error) {
	tags, err := c.Images(ctx)
	if err != nil {
		return false, err
	}
	for _, tag := range tags {
		if strings.Contains(tag, substr) {
			return true, nil
		}
	}
	return false, nil
}

// HasVLLM reports whether a vllm image is present, mirroring
// `docker images --format {{.Repository}}:{{.Tag}} | grep -q vllm`.
func (c *DockerClient) HasVLLM(ctx context.Context) (bool, error) {
	return c.HasImage(ctx, "vllm")
}
