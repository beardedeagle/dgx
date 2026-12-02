package doctor

import "testing"

// Fixtures below are real probe output captured read-only over ssh
// from sync-spark-1 (iface enp1s0f0np0, one of the four Up HCAs) on
// 2026-12-02 (driver 580.178.04, GB10). Expectations were verified by
// running the original implementation's cmd_doctor awk/grep pipeline textually against
// these exact bytes in a throwaway probe (not shipped): the -i filter
// prints driver/version/firmware-version, the -g filter prints
// "rx 1024->8192, tx 1024->8192", the -l filter prints "20->20",
// grep -c ': on' prints 33, the Speed awk prints "200000Mb/s", and the
// telemetry throttle grep matches (no warning). Test assertions below
// state the same values in parsed form. Telemetry power varies slightly
// run to run (9.80/9.84/9.85 W during capture); the fixture keeps one
// captured row. The plain-ethtool fixture is a verbatim excerpt (header,
// the single Speed line at capture line 111, and the link tail) of the
// full 118-line capture; the remaining link-mode lines contain no Speed
// text, as the throwaway probe confirmed.

const capturedDriverVersion = "580.178.04\n"

const capturedTelemetry = "47, 9.85 W, 2405 MHz, 0x0000000000000000\n"

func TestParseDriverVersion(t *testing.T) {
	got, err := ParseDriverVersion(capturedDriverVersion)
	if err != nil {
		t.Fatalf("ParseDriverVersion: %v", err)
	}
	if got != "580.178.04" {
		t.Errorf("ParseDriverVersion = %q, want %q", got, "580.178.04")
	}
	// head -1 semantics: later rows are discarded, as the original implementation does.
	got, err = ParseDriverVersion("580.178.04\n581.00.00\n")
	if err != nil {
		t.Fatalf("ParseDriverVersion multi-line: %v", err)
	}
	if got != "580.178.04" {
		t.Errorf("ParseDriverVersion multi-line = %q, want first line", got)
	}
}

func TestParseDriverVersionMalformed(t *testing.T) {
	for _, input := range []string{"", "\n", "not-a-version\n", "580\n", "NVIDIA-SMI has failed\n"} {
		if _, err := ParseDriverVersion(input); err == nil {
			t.Errorf("ParseDriverVersion(%q) = nil error, want rejection", input)
		}
	}
}

func TestDriverMajor(t *testing.T) {
	got, err := DriverMajor("580.178.04")
	if err != nil {
		t.Fatalf("DriverMajor: %v", err)
	}
	if got != "580" {
		t.Errorf("DriverMajor = %q, want %q", got, "580")
	}
}

func TestDriverMajorMalformed(t *testing.T) {
	if _, err := DriverMajor("unknown"); err == nil {
		t.Error("DriverMajor(unknown) = nil error, want rejection")
	}
}

func TestParseGPUMetrics(t *testing.T) {
	got, err := ParseGPUMetrics(capturedTelemetry)
	if err != nil {
		t.Fatalf("ParseGPUMetrics: %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("ParseGPUMetrics rows = %d, want 1", len(got))
	}
	want := GPUMetrics{Temperature: "47", Power: "9.85 W", SMClock: "2405 MHz", Throttle: "0x0000000000000000", ThrottleWarn: false}
	if got[0] != want {
		t.Errorf("ParseGPUMetrics = %+v, want %+v", got[0], want)
	}
}

func TestParseGPUMetricsThrottleWarnFollowsOriginalGrep(t *testing.T) {
	// The original implementation greps the row for 'not active|0x0' and warns only when
	// NEITHER pattern appears. A zero-padded non-zero hex still
	// contains "0x0", so the original implementation does not warn there either — the
	// port preserves that substring semantics rather than testing the
	// numeric value.
	rows, err := ParseGPUMetrics("50, 12.00 W, 2405 MHz, 0x0000000000000040\n")
	if err != nil {
		t.Fatalf("ParseGPUMetrics padded: %v", err)
	}
	if rows[0].ThrottleWarn {
		t.Error("padded non-zero hex must not warn (original implementation substring semantics)")
	}
	rows, err = ParseGPUMetrics("50, 12.00 W, 2405 MHz, Not Active\n")
	if err != nil {
		t.Fatalf("ParseGPUMetrics native: %v", err)
	}
	if rows[0].ThrottleWarn {
		t.Error("Not Active must not warn")
	}
	rows, err = ParseGPUMetrics("50, 12.00 W, 2405 MHz, 0x40\n")
	if err != nil {
		t.Fatalf("ParseGPUMetrics short hex: %v", err)
	}
	if !rows[0].ThrottleWarn {
		t.Error("short hex without 0x0 must warn (original implementation would print its warning)")
	}
	// The original implementation greps the whole block once: a "0x0" in any row
	// suppresses the warning for every row.
	rows, err = ParseGPUMetrics("50, 12.00 W, 2405 MHz, 0x40\n51, 12.00 W, 2405 MHz, 0x0000000000000000\n")
	if err != nil {
		t.Fatalf("ParseGPUMetrics multi-row: %v", err)
	}
	if rows[0].ThrottleWarn || rows[1].ThrottleWarn {
		t.Error("block containing 0x0 anywhere must not warn on any row")
	}
}

func TestParseGPUMetricsMalformed(t *testing.T) {
	for _, input := range []string{"", "47, 9.85 W\n", "47,,2405 MHz,0x0\n", "47,9.85 W,2405 MHz,0x0,extra\n"} {
		if _, err := ParseGPUMetrics(input); err == nil {
			t.Errorf("ParseGPUMetrics(%q) = nil error, want rejection", input)
		}
	}
}

const capturedEthtoolInfo = `driver: mlx5_core
version: 7.0.0-1025-nvidia
firmware-version: 28.50.1002 (NVD0000000087)
expansion-rom-version: 
bus-info: 0000:01:00.0
supports-statistics: yes
supports-test: yes
supports-eeprom-access: no
supports-register-dump: no
supports-priv-flags: yes
`

func TestParseEthtoolInfo(t *testing.T) {
	got, err := ParseEthtoolInfo(capturedEthtoolInfo)
	if err != nil {
		t.Fatalf("ParseEthtoolInfo: %v", err)
	}
	want := EthtoolInfo{Driver: "mlx5_core", Version: "7.0.0-1025-nvidia", FirmwareVersion: "28.50.1002 (NVD0000000087)"}
	if got != want {
		t.Errorf("ParseEthtoolInfo = %+v, want %+v", got, want)
	}
}

func TestParseEthtoolInfoMalformed(t *testing.T) {
	// Missing firmware-version, empty input, and a duplicate key are all
	// rejected rather than surfaced as blank fields.
	missing := "driver: mlx5_core\nversion: 7.0.0-1025-nvidia\n"
	for _, input := range []string{"", missing, capturedEthtoolInfo + "driver: other\n"} {
		if _, err := ParseEthtoolInfo(input); err == nil {
			t.Errorf("ParseEthtoolInfo malformed: nil error, want rejection")
		}
	}
}

const capturedEthtoolRings = "Ring parameters for enp1s0f0np0:\n" +
	"Pre-set maximums:\n" +
	"RX:\t\t\t8192\n" +
	"RX Mini:\t\tn/a\n" +
	"RX Jumbo:\t\tn/a\n" +
	"TX:\t\t\t8192\n" +
	"TX push buff len:\tn/a\n" +
	"Current hardware settings:\n" +
	"RX:\t\t\t1024\n" +
	"RX Mini:\t\tn/a\n" +
	"RX Jumbo:\t\tn/a\n" +
	"TX:\t\t\t1024\n" +
	"RX Buf Len:\t\tn/a\n" +
	"CQE Size:\t\tn/a\n" +
	"TX Push:\t\toff\n" +
	"RX Push:\t\toff\n" +
	"TX push buff len:\tn/a\n" +
	"TCP data split:\t\tn/a\n"

func TestParseEthtoolRings(t *testing.T) {
	// original implementation: rx 1024->8192, tx 1024->8192 (current->max, matching the
	// first=value-is-max, second=value-is-current ethtool layout).
	got, err := ParseEthtoolRings(capturedEthtoolRings)
	if err != nil {
		t.Fatalf("ParseEthtoolRings: %v", err)
	}
	want := EthtoolRings{RXCurrent: "1024", RXMax: "8192", TXCurrent: "1024", TXMax: "8192"}
	if got != want {
		t.Errorf("ParseEthtoolRings = %+v, want %+v", got, want)
	}
}

func TestParseEthtoolRingsMalformed(t *testing.T) {
	short := "Ring parameters for enp1s0f0np0:\nRX:\t8192\nTX:\t8192\n"
	if _, err := ParseEthtoolRings(short); err == nil {
		t.Error("ParseEthtoolRings single-value = nil error, want rejection")
	}
}

const capturedEthtoolChannels = "Channel parameters for enp1s0f0np0:\n" +
	"Pre-set maximums:\n" +
	"RX:\t\tn/a\n" +
	"TX:\t\tn/a\n" +
	"Other:\t\tn/a\n" +
	"Combined:\t20\n" +
	"Current hardware settings:\n" +
	"RX:\t\tn/a\n" +
	"TX:\t\tn/a\n" +
	"Other:\t\tn/a\n" +
	"Combined:\t20\n"

func TestParseEthtoolChannels(t *testing.T) {
	// original implementation: 20->20.
	got, err := ParseEthtoolChannels(capturedEthtoolChannels)
	if err != nil {
		t.Fatalf("ParseEthtoolChannels: %v", err)
	}
	want := EthtoolChannels{Current: "20", Max: "20"}
	if got != want {
		t.Errorf("ParseEthtoolChannels = %+v, want %+v", got, want)
	}
}

func TestParseEthtoolChannelsMalformed(t *testing.T) {
	short := "Channel parameters for enp1s0f0np0:\nCombined:\t20\n"
	if _, err := ParseEthtoolChannels(short); err == nil {
		t.Error("ParseEthtoolChannels single-value = nil error, want rejection")
	}
}

const capturedEthtoolOffloads = "Features for enp1s0f0np0:\n" +
	"rx-checksumming: on\n" +
	"tx-checksumming: on\n" +
	"\ttx-checksum-ipv4: off [fixed]\n" +
	"\ttx-checksum-ip-generic: on\n" +
	"\ttx-checksum-ipv6: off [fixed]\n" +
	"\ttx-checksum-fcoe-crc: off [fixed]\n" +
	"\ttx-checksum-sctp: off [fixed]\n" +
	"scatter-gather: on\n" +
	"\ttx-scatter-gather: on\n" +
	"\ttx-scatter-gather-fraglist: off [fixed]\n" +
	"tcp-segmentation-offload: on\n" +
	"\ttx-tcp-segmentation: on\n" +
	"\ttx-tcp-ecn-segmentation: off [fixed]\n" +
	"\ttx-tcp-mangleid-segmentation: off\n" +
	"\ttx-tcp6-segmentation: on\n" +
	"\ttx-tcp-accecn-segmentation: off [fixed]\n" +
	"generic-segmentation-offload: on\n" +
	"generic-receive-offload: on\n" +
	"large-receive-offload: off\n" +
	"rx-vlan-offload: on\n" +
	"tx-vlan-offload: on\n" +
	"ntuple-filters: off\n" +
	"receive-hashing: on\n" +
	"highdma: on [fixed]\n" +
	"rx-vlan-filter: on\n" +
	"vlan-challenged: off [fixed]\n" +
	"tx-gso-robust: off [fixed]\n" +
	"tx-fcoe-segmentation: off [fixed]\n" +
	"tx-gre-segmentation: on\n" +
	"tx-gre-csum-segmentation: on\n" +
	"tx-ipxip4-segmentation: on\n" +
	"tx-ipxip6-segmentation: on\n" +
	"tx-udp_tnl-segmentation: on\n" +
	"tx-udp_tnl-csum-segmentation: on\n" +
	"tx-gso-partial: on\n" +
	"tx-tunnel-remcsum-segmentation: off [fixed]\n" +
	"tx-sctp-segmentation: off [fixed]\n" +
	"tx-esp-segmentation: on\n" +
	"tx-udp-segmentation: on\n" +
	"tx-gso-list: off [fixed]\n" +
	"tx-nocache-copy: off\n" +
	"loopback: off [fixed]\n" +
	"rx-fcs: off\n" +
	"rx-all: on\n" +
	"tx-vlan-stag-hw-insert: on\n" +
	"rx-vlan-stag-hw-parse: off [fixed]\n" +
	"rx-vlan-stag-filter: on [fixed]\n" +
	"l2-fwd-offload: off [fixed]\n" +
	"hw-tc-offload: on\n" +
	"esp-hw-offload: on [fixed]\n" +
	"esp-tx-csum-hw-offload: on [fixed]\n" +
	"rx-udp_tunnel-port-offload: on\n" +
	"tls-hw-tx-offload: on\n" +
	"tls-hw-rx-offload: off\n" +
	"rx-gro-hw: off\n" +
	"tls-hw-record: off [fixed]\n" +
	"rx-gro-list: off\n" +
	"macsec-hw-offload: on\n" +
	"rx-udp-gro-forwarding: off\n" +
	"hsr-tag-ins-offload: off [fixed]\n" +
	"hsr-tag-rm-offload: off [fixed]\n" +
	"hsr-fwd-offload: off [fixed]\n" +
	"hsr-dup-offload: off [fixed]\n"

func TestParseEthtoolOffloads(t *testing.T) {
	// original implementation: grep -c ': on' prints 33 on this capture.
	got, err := ParseEthtoolOffloads(capturedEthtoolOffloads)
	if err != nil {
		t.Fatalf("ParseEthtoolOffloads: %v", err)
	}
	if got != 33 {
		t.Errorf("ParseEthtoolOffloads = %d, want 33 (original implementation grep -c ': on')", got)
	}
}

func TestParseEthtoolOffloadsMalformed(t *testing.T) {
	if _, err := ParseEthtoolOffloads(""); err == nil {
		t.Error("ParseEthtoolOffloads(empty) = nil error, want rejection")
	}
}

const capturedPlainEthtool = "Settings for enp1s0f0np0:\n" +
	"\tSupported ports: [ Backplane ]\n" +
	"\tSupported link modes:   1000baseT/Full\n" +
	"\tSpeed: 200000Mb/s\n" +
	"\tLanes: 2\n" +
	"\tDuplex: Full\n" +
	"\tAuto-negotiation: on\n" +
	"\tPort: Direct Attach Copper\n" +
	"\tPHYAD: 0\n" +
	"\tTransceiver: internal\n" +
	"\tLink detected: yes\n"

func TestParseEthtoolSpeed(t *testing.T) {
	// original implementation: awk '/Speed:/{print $2}' prints "200000Mb/s" on the full
	// 118-line capture; the fixture keeps the header, the Speed line,
	// and the link tail verbatim (tabs preserved).
	got, err := ParseEthtoolSpeed(capturedPlainEthtool)
	if err != nil {
		t.Fatalf("ParseEthtoolSpeed: %v", err)
	}
	if got != "200000Mb/s" {
		t.Errorf("ParseEthtoolSpeed = %q, want %q", got, "200000Mb/s")
	}
}

func TestParseEthtoolSpeedUsesFullCaptureShape(t *testing.T) {
	// The full 118-line capture has exactly one Speed line; a second
	// Speed line must be ambiguous, not silently first-wins.
	two := capturedPlainEthtool + "\tSpeed: 10000Mb/s\n"
	if _, err := ParseEthtoolSpeed(two); err == nil {
		t.Error("ParseEthtoolSpeed(two Speed lines) = nil error, want rejection")
	}
}

func TestParseEthtoolSpeedMalformed(t *testing.T) {
	if _, err := ParseEthtoolSpeed("Settings for eth0:\n\tsupported\n"); err == nil {
		t.Error("ParseEthtoolSpeed(no Speed line) = nil error, want rejection")
	}
}

func TestParseRootMountOptions(t *testing.T) {
	got, err := ParseRootMountOptions("rw,relatime,errors=remount-ro\n")
	if err != nil {
		t.Fatalf("ParseRootMountOptions: %v", err)
	}
	if got.Raw != "rw,relatime,errors=remount-ro" {
		t.Errorf("Raw = %q, want %q", got.Raw, "rw,relatime,errors=remount-ro")
	}
	want := []string{"rw", "relatime", "errors=remount-ro"}
	if len(got.Options) != len(want) {
		t.Fatalf("Options = %v, want %v", got.Options, want)
	}
	for i := range want {
		if got.Options[i] != want[i] {
			t.Errorf("Options[%d] = %q, want %q", i, got.Options[i], want[i])
		}
	}
}

func TestParseRootMountOptionsMalformed(t *testing.T) {
	for _, input := range []string{"", "rw,,relatime\n", "rw, rel atime\n"} {
		if _, err := ParseRootMountOptions(input); err == nil {
			t.Errorf("ParseRootMountOptions(%q) = nil error, want rejection", input)
		}
	}
}

func TestParseMemlockLimitUnlimited(t *testing.T) {
	// Captured: `ulimit -l` printed "unlimited" on spark-1.
	got, err := ParseMemlockLimit("unlimited\n")
	if err != nil {
		t.Fatalf("ParseMemlockLimit: %v", err)
	}
	if !got.Unlimited {
		t.Errorf("ParseMemlockLimit = %+v, want Unlimited", got)
	}
	if got.Raw != "unlimited" {
		t.Errorf("Raw = %q, want %q", got.Raw, "unlimited")
	}
}

func TestParseMemlockLimitNumeric(t *testing.T) {
	got, err := ParseMemlockLimit("102400\n")
	if err != nil {
		t.Fatalf("ParseMemlockLimit numeric: %v", err)
	}
	if got.Unlimited || got.KB != 102400 {
		t.Errorf("ParseMemlockLimit numeric = %+v, want KB 102400", got)
	}
}

func TestParseMemlockLimitMalformed(t *testing.T) {
	for _, input := range []string{"", "unlimited extra\n", "lots\n", "-1\n"} {
		if _, err := ParseMemlockLimit(input); err == nil {
			t.Errorf("ParseMemlockLimit(%q) = nil error, want rejection", input)
		}
	}
}
