package doctor

import "fmt"

// gpuHost is the GPU telemetry seam doctor uses: provider calls fail
// when the NVML library (or driver) is unavailable, and the doctor
// caller reproduces the shell tool's missing-tool verdicts. The actual
// NVML implementation lives in gpu_provider_linux_cgo.go (Linux + cgo);
// gpu_provider_stub.go carries it for every other build.

// GPUProvider supplies GPU telemetry for doctor: driver version and
// per-GPU telemetry rows in the shell tool's nvidia-smi CSV shape.
type GPUProvider interface {
	// driverVersion returns the driver version string (e.g. "580.95.05").
	DriverVersion() (string, error)
	// telemetryRows returns one telemetry CSV line per GPU.
	TelemetryRows() ([]string, error)
	// persistenceMode reports one GPU's persistence state ("Enabled" /
	// "Disabled", the shell tool's spelling).
	PersistenceMode(index int) (string, error)
}

// formatTelemetryRow renders telemetry in the nvidia-smi CSV shape the
// doctor prints: integer temperature, power with two decimals in watts,
// SM clock in MHz, throttle bitmask as 16-digit lowercase hex.
func formatTelemetryRow(temp uint32, powerMW uint32, clockMHz uint32, throttle uint64) string {
	return fmt.Sprintf("%d, %.2f W, %d MHz, 0x%016x", temp, float64(powerMW)/1000.0, clockMHz, throttle)
}
