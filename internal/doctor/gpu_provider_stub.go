//go:build !linux

package doctor

import (
	"context"
	"errors"
)

type unavailableHost struct{}

var errGPUProviderUnavailable = errors.New("GPU diagnostics require Linux")

// NewGPUProvider returns a provider whose queries report that Linux is required.
func NewGPUProvider() GPUProvider { return unavailableHost{} }

func (unavailableHost) DriverVersion(context.Context) (string, error) {
	return "", errGPUProviderUnavailable
}

func (unavailableHost) Telemetry(context.Context) ([]GPUMetrics, error) {
	return nil, errGPUProviderUnavailable
}
