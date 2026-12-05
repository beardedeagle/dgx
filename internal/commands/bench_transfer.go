package commands

import (
	"bytes"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/beardedeagle/dgx/internal/bench"
	"github.com/beardedeagle/dgx/internal/tx"
)

// benchTransfer runs one owned trial and formats the score. The server is
// a remote one-shot iperf3 under timeout ownership (the oracle's BENCH_SSH
// server line); the client is local unless clientHost names a remote source.
// A random free port and the requested duration are used; the JSON is
// parsed, never a stale file.
func benchTransfer(r runner, spec transferSpec, w *printer, stderr io.Writer) error {
	if spec.destination == "" || !ipv4Pattern.MatchString(spec.destination) {
		return fmt.Errorf("bench: invalid destination %q", spec.destination)
	}
	if spec.duration <= 0 {
		spec.duration = bench.DefaultDuration
	}
	port, err := freePort()
	if err != nil {
		return err
	}
	var serverWG sync.WaitGroup
	var serverErr error
	serverWG.Add(1)
	go func() {
		defer serverWG.Done()
		_, serrText, code, rerr := r.localRun("ssh", benchSSHArgs(spec.serverUser, spec.serverHost, benchServerCmd(spec.destination, port)), nil, nil)
		if rerr != nil {
			serrText = rerr.Error()
		}
		serr := strings.TrimSpace(serrText)
		_ = serr
		if code != 0 {
			serverErr = fmt.Errorf("bench: server failed %s: %s", spec.destination, serr)
		}
	}()
	time.Sleep(time.Second)
	clientArgs := []string{"--kill-after=5", "30", "iperf3", "-c", spec.destination, "-p", strconv.Itoa(port), "-P", "8", "-t", strconv.Itoa(spec.duration), "-J"}
	if spec.source != "" {
		clientArgs = append(clientArgs, "-B", spec.source)
	}
	if spec.mode == "bidir" {
		clientArgs = append(clientArgs, "--bidir")
	}
	var out, serr string
	var code int
	var runErr error
	if spec.clientHost != "" {
		out, serr, code, runErr = r.localRun("ssh", benchSSHArgs(peerUser(), spec.clientHost, "timeout "+strings.Join(clientArgs, " ")), nil, nil)
	} else {
		out, serr, code, runErr = r.localRun("timeout", clientArgs, nil, nil)
	}
	if runErr != nil || code != 0 {
		// Wait out the one-shot server timeout so no iperf3 listener lingers.
		serverWG.Wait()
		_, _ = fmt.Fprintf(stderr, "iperf3 client/startup failed: %s (status %d)\n", spec.destination, code)
		if serr != "" {
			_, _ = fmt.Fprint(stderr, serr)
		}
		return fmt.Errorf("bench: iperf3 client failed %s: status %d", spec.destination, code)
	}
	wait := make(chan struct{})
	go func() { serverWG.Wait(); close(wait) }()
	select {
	case <-wait:
	case <-time.After(45 * time.Second):
		return fmt.Errorf("bench: server timed out %s", spec.destination)
	}
	if serverErr != nil {
		_, _ = fmt.Fprintf(stderr, "iperf3 server failed: %s\n", spec.destination)
		return serverErr
	}
	captured, err := parseClientJSON(r, spec, out)
	if err != nil {
		return err
	}
	switch spec.output {
	case "report":
		rep, err := bench.ParseReport(captured, spec.duration)
		if err != nil {
			_, _ = fmt.Fprintf(stderr, "Invalid/incomplete iperf3 JSON\n")
			return err
		}
		for _, line := range rep.Lines() {
			w.Printf("%s\n", line)
		}
		return nil
	case "full":
		return nil
	default:
		_, err := bench.ParseScore(captured, spec.duration, spec.mode == "bidir")
		_, _ = stderr, w
		return err
	}
}

// benchCfg is the SSH destination for one bench hop.
type benchCfg struct {
	target string
	user   string
}

// transferSpec describes one bench_transfer trial.
type transferSpec struct {
	source      string
	destination string
	mode        string // "" or "bidir"
	duration    int
	output      string // report, full, or "" (score)
	serverHost  string
	serverUser  string
	clientHost  string // "" = local client
}

// benchSSHArgs builds the BENCH_TRANSPORT ssh argv head for one hop.
func benchTransportArgs() []string {
	return []string{
		"-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
		"-o", "UpdateHostKeys=no", "-o", "ClearAllForwardings=yes",
		"-o", "ForwardAgent=no", "-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
		"-o", "ControlMaster=no", "-o", "ControlPath=none",
	}
}

func benchSSHArgs(user, host, remote string) []string {
	args := benchTransportArgs()
	if priv, _ := SharedKeyPaths(os.Getenv("HOME")); priv != "" {
		if _, err := os.Stat(priv); err == nil {
			args = append(args, "-i", priv, "-o", "IdentitiesOnly=yes")
		}
	}
	if user == "" {
		user = peerUser()
	}
	args = append(args, user+"@"+host, remote)
	return args
}

// benchServerCmd is the remote one-shot server: timeout-owned, -1 (one).
func benchServerCmd(ip string, port int) string {
	return fmt.Sprintf("timeout --kill-after=5 40 iperf3 -s -1 -B %s -p %d -J", ip, port)
}

// parseClientJSON returns the iperf JSON bytes from a runner capture.
func parseClientJSON(r runner, spec transferSpec, out string) ([]byte, error) {
	if out != "" {
		return []byte(out), nil
	}
	_ = r
	_ = spec
	return nil, fmt.Errorf("bench: no iperf3 JSON")
}

// freePort picks a random free TCP port for one trial.
func freePort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, fmt.Errorf("bench: free port: %w", err)
	}
	defer func() { _ = ln.Close() }()
	return ln.Addr().(*net.TCPAddr).Port, nil
}

// ipv4Pattern validates a dotted quad.
var ipv4Pattern = regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$`)

// roceUpFor reports whether link is an Up RoCE interface.
func roceUpFor(link string) bool {
	parsed, err := ifaceScan()
	return err == nil && slices.Contains(parsed.Ifaces, link)
}

// trialReportPath is the per-trial report file used by non-full bench.
func trialReportPath(logDir string, duration int, source, destination string, bidir bool) string {
	suffix := ".json"
	if bidir {
		suffix = ".bidir.json"
	}
	name := fmt.Sprintf("report-%s-%s-%ds%s", safeName(source), safeName(destination), duration, suffix)
	return filepath.Join(logDir, "bench", name)
}

// safeName sanitizes a path fragment for a results directory name.
func safeName(s string) string {
	if s == "" {
		return "any"
	}
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '.' || r == '-' || r == '_' {
			b.WriteRune(r)
		} else {
			b.WriteRune('_')
		}
	}
	// Cap length to keep paths sane.
	out := b.String()
	if len(out) > 64 {
		out = out[:64]
	}
	return out
}

// benchPathScore runs one bench_peer path (local or via the peer transport)
// and returns the parsed scalar score.
func benchPathScore(r runner, tr *tx.Tx, path, mode string, duration int) (float64, error) {
	parts := strings.Split(path, "/")
	if len(parts) != 3 {
		return 0, fmt.Errorf("bench: invalid fabric path %q", path)
	}
	source, peer, index := parts[0], parts[1], parts[2]
	hosts := hostsFile()
	dst := hostsIP(hosts, peer+"-cx"+index)
	if !ipv4Pattern.MatchString(dst) {
		return 0, fmt.Errorf("bench: missing endpoint %s/cx%s", peer, index)
	}
	hostname, _ := os.Hostname()
	return measurePathScore(r, tr, source, peer, dst, mode, duration, hostname)
}

// measurePathScore executes one iperf3 trial for a sweep path.
func measurePathScore(r runner, tr *tx.Tx, source, peer, dst, mode string, duration int, hostname string) (float64, error) {
	port, err := freePort()
	if err != nil {
		return 0, err
	}
	cfg := benchCfgForPeer(peer)
	serverDone := make(chan struct{})
	var serverErr error
	go func() {
		defer close(serverDone)
		_, serrText, code, rerr := r.localRun("ssh", benchSSHArgs(cfg.user, cfg.target, benchServerCmd(dst, port)), nil, nil)
		if rerr != nil {
			serrText = rerr.Error()
		}
		serr := strings.TrimSpace(serrText)
		_ = serr
		if code != 0 {
			serverErr = fmt.Errorf("bench: server failed %s: %s", dst, serr)
		}
	}()
	time.Sleep(time.Second)
	clientArgs := []string{"--kill-after=5", "30", "iperf3", "-c", dst, "-p", strconv.Itoa(port), "-P", "8", "-t", strconv.Itoa(duration), "-J"}
	if mode == "bidir" {
		clientArgs = append(clientArgs, "--bidir")
	}
	var out string
	var code int
	var runErr error
	if source == hostname {
		out, _, code, runErr = r.localRun("timeout", clientArgs, nil, nil)
	} else if tr != nil {
		// Source peer: run the client under the peer lock via _run-command.
		target := benchPeerTarget(source)
		if lan := stateGet("mtu_lan_" + source); lan != "" {
			target = lan
		}
		dgxPath := peerStaged[target]
		if dgxPath == "" {
			return 0, fmt.Errorf("bench: peer %s not prepared", source)
		}
		var buf bytes.Buffer
		code, runErr = peerRunBinary(target, tr.RunID, ResolveBase(os.Getenv("DGX_BASE"), stateGet("base")),
			nil, &buf, io.Discard, dgxPath, "_run-command", "provisional", "bench_iperf",
			dst, strconv.Itoa(port), strconv.Itoa(duration), mode)
		out = buf.String()
	} else {
		sshArgs := benchSSHArgs(peerUser(), source, "timeout "+strings.Join(clientArgs, " "))
		if lan := stateGet("mtu_lan_" + source); lan != "" {
			sshArgs = mtuSSHArgs(source, lan)
			sshArgs = append(sshArgs, "timeout "+strings.Join(clientArgs, " "))
		}
		out, _, code, runErr = r.localRun("ssh", sshArgs, nil, nil)
	}
	if runErr != nil || code != 0 {
		return 0, fmt.Errorf("bench: iperf3 client failed %s: status %d", dst, code)
	}
	select {
	case <-serverDone:
	case <-time.After(45 * time.Second):
		return 0, fmt.Errorf("bench: server timed out %s", dst)
	}
	if serverErr != nil {
		return 0, serverErr
	}
	score, err := bench.ParseScore([]byte(out), duration, mode == "bidir")
	if err != nil {
		return 0, err
	}
	logDir := tx.LogDirFor(os.Getenv("HOME"))
	_ = writeTrialJSON(logDir, dst, mode, duration, []byte(out))
	return score.ScoreGbit, nil
}
