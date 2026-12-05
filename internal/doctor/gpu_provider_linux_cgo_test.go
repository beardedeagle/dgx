//go:build linux && cgo

package doctor

import (
	"path/filepath"
	"testing"

	"github.com/NVIDIA/go-nvml/pkg/nvml"
)

func TestGPUProviderHandlesMissingNVML(t *testing.T) {
	path := filepath.Join(t.TempDir(), "libnvidia-ml.so.1")
	if err := nvml.SetLibraryOptions(nvml.WithLibraryPath(path)); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := nvml.SetLibraryOptions(); err != nil {
			t.Error(err)
		}
	})

	provider := NewGPUProvider()
	if version, err := provider.DriverVersion(t.Context()); version != "" || err == nil {
		t.Errorf("driver version with missing NVML = %q, %v; want no version and an error", version, err)
	}
	if rows, err := provider.Telemetry(t.Context()); len(rows) != 0 || err == nil {
		t.Errorf("telemetry with missing NVML = %v, %v; want no rows and an error", rows, err)
	}
}
