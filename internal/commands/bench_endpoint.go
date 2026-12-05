package commands

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"golang.org/x/sys/unix"
	"io"
	"net/netip"
	"os"
	"os/exec"
	"regexp"
	"slices"
	"time"
)

// BenchEndpoint reports local fabric data or supervises a temporary benchmark process. It consumes
// the coordinator's start byte, stops the process when control is lost,
// and returns a nonzero status if the endpoint fails.
func BenchEndpoint(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if slices.Equal(args, []string{"inventory"}) {
		rows, err := readFullBenchInventory(realRunner{})
		if err == nil {
			err = json.NewEncoder(stdout).Encode(rows)
		}
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	}
	if len(args) == 4 && args[0] == "route" {
		destination, destErr := netip.ParseAddr(args[1])
		source, sourceErr := netip.ParseAddr(args[2])
		if destErr != nil || sourceErr != nil || !destination.Is4() || !source.Is4() {
			return requireFail(stderr, "invalid benchmark route addresses")
		}
		if err := requireDirectRoute(realRunner{}, destination, source, args[3]); err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	}
	if slices.Equal(args, []string{"nvcc-path"}) {
		path, err := exec.LookPath("nvcc")
		if err != nil {
			return 1
		}
		_, _ = fmt.Fprintln(stdout, path)
		return 0
	}
	if len(args) < 2 {
		return 1
	}
	role, program := args[0], args[1]
	tcpClient := role == "tcp-client"
	rdmaClient := role == "rdma-client"
	if role != "server" && !tcpClient && !rdmaClient {
		return 1
	}
	if !benchProbePath.MatchString(program) && program != "iperf3" && program != "stdbuf" {
		return 1
	}
	if program == "stdbuf" && (len(args) < 4 || args[2] != "-oL" || args[3] != "iperf3") {
		return 1
	}
	input := bufio.NewReader(stdin)
	if tcpClient {
		if _, err := fmt.Fprintln(stdout, "READY"); err != nil {
			return 1
		}
		if start, err := input.ReadByte(); err != nil || start != 'G' {
			return 1
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, program, args[2:]...)
	cmd.Stdout, cmd.Stderr = stdout, stderr
	cmd.Env = append(os.Environ(), "LC_ALL=C", "CUDA_CACHE_DISABLE=1")
	var childInput io.WriteCloser
	if rdmaClient {
		var err error
		childInput, err = cmd.StdinPipe()
		if err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
	}
	var start unix.Timespec
	if tcpClient {
		if err := unix.ClockGettime(unix.CLOCK_MONOTONIC, &start); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
	}
	if err := cmd.Start(); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	go func() {
		if childInput != nil {
			start, err := input.ReadByte()
			if err != nil || start != 'G' {
				cancel()
				return
			}
			if _, err := childInput.Write([]byte{start}); err != nil {
				cancel()
				return
			}
		}
		_, _ = io.Copy(io.Discard, input)
		cancel()
	}()
	if err := cmd.Wait(); err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 1
	}
	if tcpClient {
		var stop unix.Timespec
		if err := unix.ClockGettime(unix.CLOCK_MONOTONIC, &stop); err != nil {
			_, _ = fmt.Fprintln(stderr, err)
			return 1
		}
		if _, err := fmt.Fprintf(stdout, "\nTIMES %d.%09d %d.%09d\n", start.Sec, start.Nsec, stop.Sec, stop.Nsec); err != nil {
			return 1
		}
	}
	return 0
}

var benchProbePath = regexp.MustCompile(`^/tmp/spark-bench\.[a-zA-Z0-9]{8}/probe$`)
