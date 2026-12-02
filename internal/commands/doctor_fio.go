package commands

import (
	"bytes"
	"context"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
)

// fioReport renders the storage probe: a short direct-I/O read whose rate
// the original implementation prints as "~N MiB/s", or an unavailable line on any failure.
func fioReport(w *printer) {
	if _, err := exec.LookPath("fio"); err != nil {
		w.Printf("  storage: fio not installed (sudo apt install fio); skipping probe\n")
		return
	}
	probe, err := os.CreateTemp(os.Getenv("HOME"), ".spark-fio-probe.*")
	if err != nil {
		w.Printf("  storage: unavailable (fio probe failed or returned invalid output)\n")
		return
	}
	probePath := probe.Name()
	if err := probe.Close(); err != nil {
		w.Printf("  storage: unavailable (fio probe failed or returned invalid output)\n")
		return
	}
	// The original implementation installs EXIT/INT/TERM traps around the probe: the file is
	// always removed, signals cancel the probe, and execution continues.
	defer os.Remove(probePath) //nolint:errcheck // best-effort cleanup mirrors rm -f
	ctx, cancel := context.WithCancel(context.Background())
	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	go func() {
		select {
		case <-sigCh:
			cancel()
		case <-ctx.Done():
		}
	}()
	defer signal.Stop(sigCh)
	defer cancel()

	out, err := runFio(ctx, probePath)
	if err != nil {
		w.Printf("  storage: unavailable (fio probe failed or returned invalid output)\n")
		return
	}
	if rate, ok := fioRate(out); ok {
		w.Printf("  storage read: ~%d MiB/s (fio, direct I/O)\n", rate)
		return
	}
	w.Printf("  storage: unavailable (fio probe failed or returned invalid output)\n")
}

// runFio executes fio with the original implementation's fixed probe arguments.
func runFio(ctx context.Context, probePath string) (string, error) {
	args := []string{
		"--name=sparkprobe",
		"--filename=" + probePath,
		"--size=512M",
		"--bs=16M",
		"--rw=read",
		"--direct=1",
		"--iodepth=8",
		"--runtime=5",
		"--time_based",
		"--minimal",
	}
	var buf bytes.Buffer
	cmd := exec.CommandContext(ctx, "fio", args...)
	cmd.Stdout = &buf
	if err := cmd.Run(); err != nil {
		return "", err
	}
	return buf.String(), nil
}

// fioRate parses the fio --minimal record into the original implementation's MiB/s rate:
// non-record notices and bad rows invalidate the probe; exactly one
// semicolon record with all checks passing yields int(bandwidth/1024).
func fioRate(out string) (int64, bool) {
	records := 0
	bad := false
	var bandwidth string
	for _, line := range strings.Split(out, "\n") {
		fields := strings.Split(line, ";")
		if len(fields) == 1 {
			continue
		}
		if len(fields) < 7 || fields[0] != "3" || fields[4] != "0" || !isAllDigits(fields[6]) {
			bad = true
		}
		if len(fields) >= 7 {
			bandwidth = fields[6]
		}
		records++
	}
	if bad || records != 1 {
		return 0, false
	}
	rate, _ := strconv.ParseInt(bandwidth, 10, 64)
	return rate / 1024, true
}
