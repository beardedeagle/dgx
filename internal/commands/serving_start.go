package commands

import (
	"archive/tar"
	"bytes"
	"context"
	_ "embed"
	"errors"
	"fmt"
	"io"
	"net"
	"net/netip"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const servingStartPath = "/.dgx-serving-start"
const servingNCCLProbePath = "/.dgx-serving-nccl-probe.py"

//go:embed serving_ray_membership.py
var servingRayMembership []byte

func startServingRank(r runner, env serveEnv, target, host, name string, envArgs []string, hostIP, cacheMount, imageID string, command servingCommand) error {
	if len(command.argv) == 0 {
		return fmt.Errorf("missing serving command on %s", host)
	}
	archive, err := servingStartArchive(command.argv[0] == "sglang-ring")
	if err != nil {
		return fmt.Errorf("package serving rank launcher: %w", err)
	}
	args := buildDockerRankArgs([]string{"create"}, name, envArgs, hostIP, cacheMount, imageID, servingStartPath,
		append([]string{"_serving-start"}, command.argv...))
	return createServingContainer(r, env, target, host, args, archive, "/")
}

func createServingContainer(r runner, env serveEnv, target, host string, args []string, archive []byte, destination string) error {
	out, _, code, err := servingDocker(r, env, target, host, args...)
	if err != nil || code != 0 {
		return fmt.Errorf("create serving rank on %s (exit %d)", host, code)
	}
	id := strings.TrimSpace(out)
	if !validServingDigest(id) {
		return fmt.Errorf("create serving rank on %s: invalid container ID", host)
	}
	// The launcher needs to survive a later stop/start of a retained
	// container, after peer staging files may have been removed.
	if _, _, code, err := servingDockerInput(r, env, target, host, archive, "cp", "-", id+":"+destination); err != nil || code != 0 {
		return fmt.Errorf("attach serving container files on %s (exit %d)", host, code)
	}
	if _, _, code, err := servingDocker(r, env, target, host, "start", id); err != nil || code != 0 {
		return fmt.Errorf("start serving rank on %s (exit %d)", host, code)
	}
	return nil
}

func servingStartArchive(sglangRing bool) ([]byte, error) {
	path, err := os.Executable()
	if err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = file.Close() }()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	name := strings.TrimPrefix(servingStartPath, "/")
	if !sglangRing {
		return servingFileArchive(name, info.Size(), 0o755, file)
	}
	var archive bytes.Buffer
	writer := tar.NewWriter(&archive)
	if err := writeServingArchiveFile(writer, name, info.Size(), 0o755, file); err != nil {
		return nil, err
	}
	probe := bytes.NewReader(servingNCCLProbePayload)
	if err := writeServingArchiveFile(writer, strings.TrimPrefix(servingNCCLProbePath, "/"), probe.Size(), 0o644, probe); err != nil {
		return nil, err
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}
	return archive.Bytes(), nil
}

func servingFileArchive(name string, size, mode int64, file io.Reader) ([]byte, error) {
	var archive bytes.Buffer
	writer := tar.NewWriter(&archive)
	if err := writeServingArchiveFile(writer, name, size, mode, file); err != nil {
		return nil, err
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}
	return archive.Bytes(), nil
}

func writeServingArchiveFile(writer *tar.Writer, name string, size, mode int64, file io.Reader) error {
	if err := writer.WriteHeader(&tar.Header{Name: name, Mode: mode, Typeflag: tar.TypeReg, Size: size}); err != nil {
		return err
	}
	_, err := io.Copy(writer, file)
	return err
}

// ServingStart supervises the serving rank inside its container. Args carry
// the internal launch mode and arguments for that mode. It copies child
// output to stdout and the rank log, reports startup errors on stderr, and
// returns the rank's exit status.
func ServingStart(args []string, stdout, stderr io.Writer) int {
	rank, err := parseServingStart(args)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	log, err := os.OpenFile(startupLog, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o666)
	if err != nil {
		return requireFail(stderr, fmt.Sprintf("open serving log: %v", err))
	}
	defer func() { _ = log.Close() }()
	output := &servingRankLog{writer: io.MultiWriter(stdout, log)}
	ctx, cancel := context.WithCancelCause(context.Background())
	defer cancel(nil)
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(signals)
	go func() {
		select {
		case sig := <-signals:
			cancel(servingRankSignal{sig})
		case <-ctx.Done():
		}
	}()
	err = rank.run(ctx, output)
	if cause, ok := context.Cause(ctx).(servingRankSignal); ok {
		if cause.Signal == os.Interrupt {
			return 130
		}
		return 143
	}
	if err == nil {
		return 0
	}
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		if status, ok := exit.Sys().(syscall.WaitStatus); ok && status.Signaled() {
			return 128 + int(status.Signal())
		}
		return exit.ExitCode()
	}
	_, _ = fmt.Fprintln(output, err)
	return 1
}

type servingRankSignal struct{ os.Signal }

func (sig servingRankSignal) Error() string { return sig.String() }

type servingRankLog struct {
	mu     sync.Mutex
	writer io.Writer
}

func (l *servingRankLog) Write(data []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.writer.Write(data)
}

type servingRankStart struct {
	mode       string
	head, peer string
	nodes      int
	timeout    time.Duration
	serve      []string
}

func parseServingStart(args []string) (servingRankStart, error) {
	if len(args) < 2 {
		return servingRankStart{}, fmt.Errorf("missing serving launch plan")
	}
	rank := servingRankStart{mode: args[0]}
	switch rank.mode {
	case "native", "sglang-ring":
		rank.serve = args[1:]
	case "ray-head", "ray-worker":
		if len(args) < 4 {
			return servingRankStart{}, fmt.Errorf("missing Ray startup arguments")
		}
		seconds, err := strconv.Atoi(args[2])
		if err != nil || seconds <= 0 || int64(seconds) > int64(time.Duration(1<<63-1)/time.Second) {
			return servingRankStart{}, fmt.Errorf("invalid Ray startup timeout")
		}
		head, err := netip.ParseAddr(args[1])
		if err != nil {
			return servingRankStart{}, fmt.Errorf("invalid Ray head address")
		}
		rank.head = head.String()
		rank.timeout = time.Duration(seconds) * time.Second
		if rank.mode == "ray-worker" {
			peer, err := netip.ParseAddr(args[3])
			if err != nil || len(args) != 4 {
				return servingRankStart{}, fmt.Errorf("invalid Ray worker arguments")
			}
			rank.peer = peer.String()
			return rank, nil
		}
		rank.nodes, err = strconv.Atoi(args[3])
		if err != nil || rank.nodes <= 0 {
			return servingRankStart{}, fmt.Errorf("invalid Ray node count")
		}
		rank.serve = args[4:]
	default:
		return servingRankStart{}, fmt.Errorf("unknown serving launch mode")
	}
	if rank.mode != "sglang-ring" && len(rank.serve) >= 2 && rank.serve[0] == "vllm" && rank.serve[1] == "serve" {
		return rank, nil
	}
	if (rank.mode == "native" || rank.mode == "sglang-ring") && len(rank.serve) >= 3 && rank.serve[0] == "python3" &&
		rank.serve[1] == "-m" && rank.serve[2] == "sglang.launch_server" {
		if rank.mode == "sglang-ring" {
			rank.serve = append([]string{"python3", servingNCCLProbePath, "--sglang-ring"}, rank.serve[3:]...)
		}
		return rank, nil
	}
	return servingRankStart{}, fmt.Errorf("invalid serving engine arguments")
}

func servingRankProcess(ctx context.Context, output io.Writer, args ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, args[0], args[1:]...)
	cmd.Stdout, cmd.Stderr = output, output
	cmd.Cancel = func() error {
		if cause, ok := context.Cause(ctx).(servingRankSignal); ok {
			return cmd.Process.Signal(cause.Signal)
		}
		return cmd.Process.Signal(syscall.SIGTERM)
	}
	return cmd
}

func (rank servingRankStart) run(ctx context.Context, output io.Writer) error {
	switch rank.mode {
	case "native", "sglang-ring":
		return servingRankProcess(ctx, output, rank.serve...).Run()
	case "ray-head":
		return rank.runRayHead(ctx, output)
	default:
		address := net.JoinHostPort(rank.head, strconv.Itoa(rayPort))
		if err := waitRayStartup(ctx, rank.timeout, "Ray head startup timed out", func(ctx context.Context) bool {
			dialer := net.Dialer{Timeout: time.Second}
			conn, err := dialer.DialContext(ctx, "tcp", address)
			if err != nil {
				return false
			}
			_ = conn.Close()
			return true
		}); err != nil {
			return err
		}
		return servingRankProcess(ctx, output, "ray", "start", "--address="+address, "--node-ip-address="+rank.peer, "--block").Run()
	}
}

func startServingProcess(cmd *exec.Cmd) (<-chan error, error) {
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	return done, nil
}

func (rank servingRankStart) runRayHead(ctx context.Context, output io.Writer) error {
	ctx, cancel := context.WithCancel(ctx)
	ray := servingRankProcess(ctx, output, "ray", "start", "--head", "--node-ip-address="+rank.head,
		"--port=6379", "--dashboard-host=127.0.0.1", "--block")
	rayDone, err := startServingProcess(ray)
	if err != nil {
		cancel()
		return err
	}
	defer func() {
		cancel()
		if rayDone != nil {
			<-rayDone //nolint:errcheck // this exit follows our cancellation of the head
		}
	}()
	startup, stop := context.WithTimeout(ctx, rank.timeout)
	defer stop()
	probe := servingRankProcess(startup, output, "python3", "-", strconv.Itoa(rank.nodes))
	probe.Stdin = bytes.NewReader(servingRayMembership)
	probeDone, err := startServingProcess(probe)
	if err != nil {
		return err
	}
	select {
	case err := <-rayDone:
		rayDone = nil
		stop()
		<-probeDone //nolint:errcheck // the head exit is the startup failure
		return err
	case err := <-probeDone:
		if errors.Is(startup.Err(), context.DeadlineExceeded) {
			return errors.New("Ray cluster startup timed out") //nolint:staticcheck // command diagnostic
		}
		if err != nil {
			return err
		}
	}
	serveDone, err := startServingProcess(servingRankProcess(ctx, output, rank.serve...))
	if err != nil {
		return err
	}
	select {
	case err := <-rayDone:
		rayDone = nil
		cancel()
		<-serveDone //nolint:errcheck // the head exit is the serving failure
		return err
	case err := <-serveDone:
		return err
	}
}

func waitRayStartup(ctx context.Context, timeout time.Duration, diagnostic string, probe func(context.Context) bool) error {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for ctx.Err() == nil {
		if probe(ctx) && ctx.Err() == nil {
			return nil
		}
		select {
		case <-ticker.C:
		case <-ctx.Done():
		}
	}
	return fmt.Errorf("%s: %w", diagnostic, ctx.Err())
}
