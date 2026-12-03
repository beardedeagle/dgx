//go:build !linux || !cgo

package doctor

import "errors"

// gpuHostProvider for non-Linux or CGO-disabled builds: NVML is
// Linux-only, so every query reports its absence and doctor prints the
// shell tool's missing-tool verdicts.
type unavailableHost struct{}

// NewGPUProvider returns the unavailable provider for non-Linux or
// CGO-disabled builds.
func NewGPUProvider() GPUProvider { return unavailableHost{} }

func (unavailableHost) DriverVersion() (string, error) {
	return "", errors.New("NVML (go-nvml) requires Linux with cgo")
}

func (unavailableHost) TelemetryRows() ([]string, error) {
	return nil, errors.New("NVML (go-nvml) requires Linux with cgo")
}

func (unavailableHost) PersistenceMode(int) (string, error) {
	return "", errors.New("NVML (go-nvml) requires Linux with cgo")
}
