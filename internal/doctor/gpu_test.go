package doctor

import "testing"

// These row shapes are the exact telemetry the doctor prints: integer
// temperature, power with two decimals in watts, SM clock in MHz, and the
// throttle bitmask as 16 lowercase hex digits (the nvidia-smi CSV fields).
func TestNVMLMetrics(t *testing.T) {
	for _, tc := range []struct {
		name                 string
		temp, powerMW, clock uint32
		throttle             uint64
		want                 string
	}{
		{"idle", 47, 10850, 2405, 0, "47, 10.85 W, 2405 MHz, 0x0000000000000000"},
		{"throttled", 50, 12000, 2405, 64, "50, 12.00 W, 2405 MHz, 0x0000000000000040"},
		{"zero clock skips nowhere", 51, 10000, 0, 0, "51, 10.00 W, 0 MHz, 0x0000000000000000"},
	} {
		got := nvmlMetrics(tc.temp, tc.powerMW, tc.clock, tc.throttle)
		if got.String() != tc.want || got.ThrottleMask != tc.throttle {
			t.Errorf("%s: got %q (mask %#x), want %q (mask %#x)", tc.name, got, got.ThrottleMask, tc.want, tc.throttle)
		}
	}
}
