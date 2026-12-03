//go:build linux && cgo

package doctor

import (
	"fmt"
	"strings"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
)

// NVML-backed GPU telemetry (Linux + cgo). Every query goes through the
// libnvidia-ml handle; when the library or driver is unavailable each
// method reports an error and the caller falls back the way it did when
// nvidia-smi was missing.
type realtimeHost struct{}

// NewGPUProvider returns the NVML-backed provider.
func NewGPUProvider() GPUProvider { return realtimeHost{} }

func (r realtimeHost) DriverVersion() (string, error) {
	if ret := nvml.Init(); ret != nvml.SUCCESS {
		return "", fmt.Errorf("driver: %s", nvml.ErrorString(ret))
	}
	version, ret := nvml.SystemGetDriverVersion()
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("driver: %s", nvml.ErrorString(ret))
	}
	return strings.TrimSpace(version), nil
}

func (r realtimeHost) TelemetryRows() ([]string, error) {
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
	rows := make([]string, 0, count)
	for i := 0; i < count; i++ {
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

func (r realtimeHost) PersistenceMode(index int) (string, error) {
	if ret := nvml.Init(); ret != nvml.SUCCESS {
		return "", fmt.Errorf("init: %s", nvml.ErrorString(ret))
	}
	handle, ret := nvml.DeviceGetHandleByIndex(index)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("handle %d: %s", index, nvml.ErrorString(ret))
	}
	mode, ret := nvml.DeviceGetPersistenceMode(handle)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("persistence %d: %s", index, nvml.ErrorString(ret))
	}
	if mode == nvml.FEATURE_ENABLED {
		return "Enabled", nil
	}
	return "Disabled", nil
}

// telemetryRow formats one handle's telemetry using formatTelemetryRow.
func telemetryRow(handle nvml.Device) (string, error) {
	temp, ret := nvml.DeviceGetTemperature(handle, nvml.TEMPERATURE_GPU)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("temperature: %s", nvml.ErrorString(ret))
	}
	powerMW, ret := nvml.DeviceGetPowerUsage(handle)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("power: %s", nvml.ErrorString(ret))
	}
	clock, ret := nvml.DeviceGetClockInfo(handle, nvml.CLOCK_SM)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("clock: %s", nvml.ErrorString(ret))
	}
	throttle, ret := nvml.DeviceGetCurrentClocksThrottleReasons(handle)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("throttle: %s", nvml.ErrorString(ret))
	}
	return formatTelemetryRow(temp, powerMW, clock, throttle), nil
}
