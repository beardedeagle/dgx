package doctor

import (
	"context"
	"fmt"
	"strconv"
	"strings"
)

// GPUProvider queries the NVIDIA driver version and per-GPU telemetry.
type GPUProvider interface {
	// DriverVersion returns the driver version or an error if the query fails.
	DriverVersion(context.Context) (string, error)
	// Telemetry returns one record per GPU or an error if the query fails.
	Telemetry(context.Context) ([]GPUMetrics, error)
}

// GPUMetrics holds the display fields and active throttle mask for one GPU.
// A zero mask means no throttle reason is active.
type GPUMetrics struct {
	Temperature  string
	Power        string
	SMClock      string
	Throttle     string
	ThrottleMask uint64
}

// String returns the telemetry row in nvidia-smi CSV format.
func (m GPUMetrics) String() string {
	return strings.Join([]string{m.Temperature, m.Power, m.SMClock, m.Throttle}, ", ")
}

func nvmlMetrics(temp, powerMW, clockMHz uint32, throttle uint64) GPUMetrics {
	return GPUMetrics{
		Temperature:  strconv.FormatUint(uint64(temp), 10),
		Power:        fmt.Sprintf("%.2f W", float64(powerMW)/1000),
		SMClock:      fmt.Sprintf("%d MHz", clockMHz),
		Throttle:     fmt.Sprintf("0x%016x", throttle),
		ThrottleMask: throttle,
	}
}
