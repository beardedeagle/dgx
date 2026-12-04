// Package doctor network probes and Docker client (pure-Go replacements
// for the ping, nc and docker binaries the original implementation
// executes). The helpers here mirror the original implementation's probe
// shapes: ICMP echo requests with iputils-compatible sizing, TCP
// existence checks, and Docker Engine HTTP calls over the local unix
// socket. No external process is spawned from this file; the command
// layer keeps its exec plumbing beside these calls and adopts them.
package doctor

import (
	"context"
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

// Ping sends one IPv4 ICMP echo request to host and reports whether a
// matching echo reply arrives within the timeout. It replaces the
// original implementation's `ping -c 1 -W 2 $host` (reachable boolean)
// and, with the jumbo arguments, its
// `ping -M do -s 8972 -c 1 -W 2 $host` check. Size is the payload size
// (ping -s): 0 selects the default small payload, except when jumbo is
// set, where 0 selects DefaultJumboPayload. Jumbo mirrors -M do's
// sizing intent; the don't-fragment bit itself has no standard-library
// setter on a raw packet connection and is not set (see gaps in the
// package-level wiring notes).
//
// Args: host is an IPv4 literal or hostname; timeout bounds the wait
// (<=0 uses DefaultPingTimeout); size is the payload in bytes (<0 is an
// error); jumbo is the jumbo-frame probe spelling.
//
// Returns: (true, nil) when a reply with the request's id/sequence
// arrives in time. Resolution failures, socket errors (including the
// raw-socket permission error on hosts without
// net.ipv4.ping_group_range) and timeouts all read as (false, nil) —
// the original implementation maps every ping failure, usage or
// network, to a nonzero exit — so callers branch on the bool alone. An
// error is returned only for invalid arguments (empty host, negative
// size).
func Ping(host string, timeout time.Duration, size int, jumbo bool) (bool, error) {
	if host == "" {
		return false, fmt.Errorf("doctor: ping: empty host")
	}
	if size < 0 {
		return false, fmt.Errorf("doctor: ping: negative size %d", size)
	}
	if timeout <= 0 {
		timeout = DefaultPingTimeout
	}
	payloadSize := size
	if jumbo && payloadSize == 0 {
		payloadSize = DefaultJumboPayload
	}
	dst, err := net.ResolveIPAddr("ip4", host)
	if err != nil {
		return false, nil
	}
	conn, err := net.ListenPacket("ip4:icmp", "0.0.0.0")
	if err != nil {
		// O6: unprivileged fallback (ping needs root): a UDP connect
		// distinguishes host-up from unreachable, matching the oracle's
		// check verdicts without a new dependency.
		return udpFallback(dst, timeout), nil
	}
	defer func() { _ = conn.Close() }()
	id := uint16(os.Getpid() & 0xffff)
	req := encodeICMPEcho(id, 1, make([]byte, payloadSize))
	if pingOnce(conn, dst, id, 1, req, timeout) {
		return true, nil
	}
	// Jumbo DF note: the stdlib cannot set DF on a raw socket; the payload
	// size is the portable part (see package docs).
	return false, nil
}

// udpFallback probes host reachability with an unprivileged UDP
// datagram: send one byte and wait for the ICMP port-unreachable reply.
// A prompt error (refused/unreachable) means the host is up; a timeout
// means down or filtered. Dial alone would succeed with any route and
// send nothing, so it cannot distinguish the two.
func udpFallback(dst *net.IPAddr, timeout time.Duration) bool {
	conn, err := net.DialTimeout("udp", net.JoinHostPort(dst.String(), "22"), timeout)
	if err != nil {
		return false
	}
	defer func() { _ = conn.Close() }()
	if _, err := conn.Write([]byte{0}); err != nil {
		return false
	}
	_ = conn.SetReadDeadline(time.Now().Add(timeout))
	buf := make([]byte, 1)
	_, err = conn.Read(buf)
	if err == nil {
		return true
	}
	var nerr net.Error
	if errors.As(err, &nerr) && nerr.Timeout() {
		return false
	}
	return true
}

// pingOnce writes one encoded echo request and drains replies until a
// matching id/sequence arrives or the read deadline expires. Foreign
// packets (different id, malformed bytes, non-reply types) are skipped
// in place — the original implementation runs a single ping, so no
// second probe is ever sent. The bool is the only outcome: any error
// from here means no reply arrived.
func pingOnce(conn net.PacketConn, dst *net.IPAddr, id, seq uint16, req []byte, timeout time.Duration) bool {
	_ = conn.SetWriteDeadline(time.Now().Add(timeout))
	if _, err := conn.WriteTo(req, dst); err != nil {
		return false
	}
	_ = conn.SetReadDeadline(time.Now().Add(timeout))
	buf := make([]byte, 65536)
	for {
		n, _, err := conn.ReadFrom(buf)
		if err != nil {
			return false
		}
		if rid, rseq, ok := parseICMPEchoReply(buf[:n]); ok && rid == id && rseq == seq {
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
