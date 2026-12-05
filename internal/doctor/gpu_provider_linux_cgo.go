//go:build linux && cgo

package doctor

import (
	"context"
	"fmt"
	"strings"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
)

type realtimeHost struct{}

// NewGPUProvider returns a provider that queries the host's NVML library.
func NewGPUProvider() GPUProvider { return realtimeHost{} }

func (realtimeHost) DriverVersion(ctx context.Context) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if ret := nvml.Init(); ret != nvml.SUCCESS {
		return "", fmt.Errorf("driver: %s", nvml.ErrorString(ret))
	}
	version, ret := nvml.SystemGetDriverVersion()
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("driver: %s", nvml.ErrorString(ret))
	}
	return strings.TrimSpace(version), nil
}

func (realtimeHost) Telemetry(ctx context.Context) ([]GPUMetrics, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if ret := nvml.Init(); ret != nvml.SUCCESS {
		return nil, fmt.Errorf("init: %s", nvml.ErrorString(ret))
	}
	count, ret := nvml.DeviceGetCount()
	if ret != nvml.SUCCESS {
		return nil, fmt.Errorf("device count: %s", nvml.ErrorString(ret))
	}
	if count < 1 {
		return nil, fmt.Errorf("device count: %d", count)
	}
	rows := make([]GPUMetrics, 0, count)
	for i := 0; i < count; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		handle, ret := nvml.DeviceGetHandleByIndex(i)
		if ret != nvml.SUCCESS {
			return nil, fmt.Errorf("handle %d: %s", i, nvml.ErrorString(ret))
		}
		row, err := telemetryRow(handle)
		if err != nil {
			return nil, err
		}
		rows = append(rows, row)
	}
	return rows, nil
}

func telemetryRow(handle nvml.Device) (GPUMetrics, error) {
	temp, ret := nvml.DeviceGetTemperature(handle, nvml.TEMPERATURE_GPU)
	if ret != nvml.SUCCESS {
		return GPUMetrics{}, fmt.Errorf("temperature: %s", nvml.ErrorString(ret))
	}
	powerMW, ret := nvml.DeviceGetPowerUsage(handle)
	if ret != nvml.SUCCESS {
		return GPUMetrics{}, fmt.Errorf("power: %s", nvml.ErrorString(ret))
	}
	clock, ret := nvml.DeviceGetClockInfo(handle, nvml.CLOCK_SM)
	if ret != nvml.SUCCESS {
		return GPUMetrics{}, fmt.Errorf("clock: %s", nvml.ErrorString(ret))
	}
	throttle, ret := nvml.DeviceGetCurrentClocksThrottleReasons(handle)
	if ret != nvml.SUCCESS {
		return GPUMetrics{}, fmt.Errorf("throttle: %s", nvml.ErrorString(ret))
	}
	return nvmlMetrics(temp, powerMW, clock, throttle), nil
}
