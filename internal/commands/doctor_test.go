package commands

import (
	"strings"
	"testing"

	"github.com/beardedeagle/dgx/internal/doctor"
)

func TestDoctorGPUThrottleReporting(t *testing.T) {
	const (
		idle    = "47, 9.85 W, 2405 MHz, 0x0000000000000000"
		active  = "50, 12.00 W, 2350 MHz, 0x0000000000000040"
		warning = "  Warning: throttle reasons active; check thermals/power before trusting benchmarks.\n"
	)
	for _, tc := range []struct {
		name, input, want string
	}{
		{"idle GPU", idle, "  gpu: " + idle + "\n"},
		{"idle and throttled GPUs", idle + "\n" + active, "  gpu: " + idle + "\n" + active + "\n" + warning},
		{"unavailable telemetry", "47, N/A, 2405 MHz, 0x0", "  gpu: unavailable\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var output strings.Builder
			metrics, err := doctor.ParseGPUMetrics(tc.input)
			w := &printer{w: &output}
			w.doctorGPU("580.178.04", metrics, err)
			if got := output.String(); got != tc.want {
				t.Errorf("GPU report = %q, want %q", got, tc.want)
			}
		})
	}
}
