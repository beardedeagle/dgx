//go:build linux && cgo

package doctor

import (
	"fmt"
	"strings"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
)

// NVML-backed GPU telemetry (Linux + cgo). Docker-style runtime loading
// happens inside go-nvml; a missing driver or library makes every call
// report an error and the caller reports the shell tool's unavailable
// verdict, exactly as a missing nvidia-smi would.
type realtimeHost struct{}

// NewGPUProvider returns the NVML-backed provider.
func NewGPUProvider() GPUProvider { return realtimeHost{} }

func (r realtimeHost) DriverVersion() (string, error) {
	lib := nvml.New()
	version, ret := lib.SystemGetDriverVersion()
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("driver: %s", nvml.ErrorString(ret))
	}
	return strings.TrimSpace(version), nil
}

func (r realtimeHost) TelemetryRows() ([]string, error) {
	lib := nvml.New()
	count, ret := lib.DeviceGetCount()
	if ret != nvml.SUCCESS {
		return nil, fmt.Errorf("device count: %s", nvml.ErrorString(ret))
	}
	if count < 1 {
		return nil, fmt.Errorf("device count: %d", count)
	}
	rows := make([]string, 0, count)
	for i := 0; i < count; i++ {
		handle, ret := lib.DeviceGetHandleByIndex(i)
		if ret != nvml.SUCCESS {
			return nil, fmt.Errorf("handle %d: %s", i, nvml.ErrorString(ret))
		}
		row, err := telemetryRow(lib, handle)
		if err != nil {
			return nil, err
		}
		rows = append(rows, row)
	}
	return rows, nil
}

func (r realtimeHost) PersistenceMode(index int) (string, error) {
	lib := nvml.New()
	handle, ret := lib.DeviceGetHandleByIndex(index)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("handle %d: %s", index, nvml.ErrorString(ret))
	}
	mode, ret := lib.DeviceGetPersistenceMode(handle)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("persistence %d: %s", index, nvml.ErrorString(ret))
	}
	if mode == nvml.FEATURE_ENABLED {
		return "Enabled", nil
	}
	return "Disabled", nil
}

// telemetryRow formats one handle's telemetry using formatTelemetryRow.
func telemetryRow(lib nvml.Interface, handle nvml.Device) (string, error) {
	temp, ret := lib.DeviceGetTemperature(handle, nvml.TEMPERATURE_GPU)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("temperature: %s", nvml.ErrorString(ret))
	}
	powerMW, ret := lib.DeviceGetPowerUsage(handle)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("power: %s", nvml.ErrorString(ret))
	}
	clock, ret := lib.DeviceGetClockInfo(handle, nvml.CLOCK_SM)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("clock: %s", nvml.ErrorString(ret))
	}
	throttle, ret := lib.DeviceGetCurrentClocksThrottleReasons(handle)
	if ret != nvml.SUCCESS {
		return "", fmt.Errorf("throttle: %s", nvml.ErrorString(ret))
	}
	return formatTelemetryRow(temp, powerMW, clock, throttle), nil
}
