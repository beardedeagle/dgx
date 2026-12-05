//go:build linux && !cgo

package doctor

import (
	"context"
	"fmt"
	"os/exec"
	"time"
)

type smiGPUProvider struct{}

// NewGPUProvider returns a provider that queries the host's nvidia-smi.
func NewGPUProvider() GPUProvider { return smiGPUProvider{} }

func (smiGPUProvider) DriverVersion(ctx context.Context) (string, error) {
	out, err := queryNvidiaSMI(ctx, "driver_version")
	if err != nil {
		return "", err
	}
	return ParseDriverVersion(out)
}

func (smiGPUProvider) Telemetry(ctx context.Context) ([]GPUMetrics, error) {
	out, err := queryNvidiaSMI(ctx, "temperature.gpu,power.draw,clocks.current.sm,clocks_throttle_reasons.active")
	if err != nil {
		return nil, err
	}
	return ParseGPUMetrics(out)
}

func queryNvidiaSMI(ctx context.Context, fields string) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu="+fields, "--format=csv,noheader")
	cmd.Env = append(cmd.Environ(), "LC_ALL=C")
	cmd.WaitDelay = 100 * time.Millisecond
	out, err := cmd.Output()
	if ctx.Err() != nil {
		return "", fmt.Errorf("nvidia-smi query %s: %w", fields, ctx.Err())
	}
	if err != nil {
		return "", fmt.Errorf("nvidia-smi query %s: %w", fields, err)
	}
	return string(out), nil
}
