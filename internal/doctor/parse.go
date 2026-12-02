// Package doctor implements the pure output parsers behind cmd_doctor
// (spark-pair-setup.sh): the device-probe text the original implementation extracts with
// awk/grep pipelines (nvidia-smi CSV, ethtool, findmnt, ulimit) becomes
// typed values here. Every function here is a pure function of its
// arguments (no exec, no filesystem, no hardware, no network) so the
// parsing can be tested against captured probe output. Execution of the
// probes themselves stays in the command layer.
package doctor

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// driverVersionPattern matches a driver version as printed by nvidia-smi
// (e.g. "580.178.04"): a dotted numeric version with at least a
// major.minor part, since the original implementation compares "${drv%%.*}" against "590".
var driverVersionPattern = regexp.MustCompile(`^[0-9]+(\.[0-9]+)+$`)

// ParseDriverVersion extracts the driver version from the stdout of
// nvidia-smi --query-gpu=driver_version --format=csv,noheader.
//
// The original implementation pipes that output through head -1, so only the first line is
// the version; later GPUs are discarded there and the port keeps that
// (a multi-GPU version mismatch is therefore undetectable here, by
// design). The version must be dotted numerics; empty or non-version
// output (probe failure, error text) is an error, never a silent "".
//
// Args: text is the raw nvidia-smi stdout.
//
// Returns: the first line's version ("580.178.04"), or an error naming
// the offending input.
func ParseDriverVersion(text string) (string, error) {
	first := firstLine(text)
	if first == "" {
		return "", fmt.Errorf("doctor: parse nvidia-smi driver_version: empty output")
	}
	version := strings.TrimSpace(first)
	if !driverVersionPattern.MatchString(version) {
		return "", fmt.Errorf("doctor: parse nvidia-smi driver_version: unexpected version %q", version)
	}
	return version, nil
}

// DriverMajor returns the major part of a driver version, mirroring the
// original implementation's "${drv%%.*}" comparison against "590".
//
// Args: version is a driver version as returned by ParseDriverVersion.
//
// Returns: the text before the first dot, or an error when version is not
// a dotted numeric version.
func DriverMajor(version string) (string, error) {
	version = strings.TrimSpace(version)
	if !driverVersionPattern.MatchString(version) {
		return "", fmt.Errorf("doctor: parse nvidia-smi driver_version: unexpected version %q", version)
	}
	major, _, _ := strings.Cut(version, ".")
	return major, nil
}

// GPUMetrics is one nvidia-smi telemetry row: the four CSV fields
// cmd_doctor prints (temperature, power, clock, throttle reason) plus
// whether the original implementation would warn about throttling for the telemetry block.
type GPUMetrics struct {
	Temperature string
	Power       string
	SMClock     string
	Throttle    string
	// ThrottleWarn reports whether the original implementation's
	// grep -qiE 'not active|0x0' check finds NEITHER pattern in the
	// whole telemetry block, i.e. whether cmd_doctor prints its
	// throttle warning. The original implementation greps the block once, so every row
	// carries the same verdict. It intentionally mirrors the original implementation's
	// substring semantics rather than a numeric zero test: any
	// zero-padded hex such as "0x0000000000000040" contains "0x0" and
	// therefore suppresses the warning exactly as the shell does.
	ThrottleWarn bool
}

// ParseGPUMetrics extracts the telemetry rows from the stdout of
// nvidia-smi
// --query-gpu=temperature.gpu,power.draw,clocks.current.sm,clocks_throttle_reasons.active
// --format=csv,noheader.
//
// The original implementation prints this output verbatim and greps the whole block for
// the throttle check, so the port keeps every non-empty row (one entry
// per GPU) instead of keeping only the first. Each row must carry
// exactly four non-empty comma-separated fields; anything else is an
// error.
//
// Args: text is the raw nvidia-smi stdout.
//
// Returns: one GPUMetrics per non-empty line, or an error naming the
// offending row.
func ParseGPUMetrics(text string) ([]GPUMetrics, error) {
	// The original implementation greps the whole telemetry block once for the throttle
	// check, so the verdict is computed here and shared by every row.
	warn := throttleWarns(text)
	var rows []GPUMetrics
	for _, line := range strings.Split(text, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		fields := strings.Split(trimmed, ",")
		if len(fields) != 4 {
			return nil, fmt.Errorf("doctor: parse nvidia-smi telemetry: want 4 CSV fields in %q", trimmed)
		}
		for i := range fields {
			fields[i] = strings.TrimSpace(fields[i])
			if fields[i] == "" {
				return nil, fmt.Errorf("doctor: parse nvidia-smi telemetry: empty field in %q", trimmed)
			}
		}
		rows = append(rows, GPUMetrics{
			Temperature:  fields[0],
			Power:        fields[1],
			SMClock:      fields[2],
			Throttle:     fields[3],
			ThrottleWarn: warn,
		})
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("doctor: parse nvidia-smi telemetry: empty output")
	}
	return rows, nil
}

// throttleWarns reports whether the original implementation would print its throttle
// warning for a telemetry block: true unless the block contains
// "not active" (case-insensitive) or "0x0".
func throttleWarns(row string) bool {
	if strings.Contains(strings.ToLower(row), "not active") {
		return false
	}
	if strings.Contains(row, "0x0") {
		return false
	}
	return true
}

// EthtoolInfo carries the three ethtool -i fields cmd_doctor prints
// under each interface (driver, version, firmware-version).
type EthtoolInfo struct {
	Driver          string
	Version         string
	FirmwareVersion string
}

// ParseEthtoolInfo extracts the driver, version, and firmware-version
// from the stdout of ethtool -i <iface>, mirroring the original implementation's
// awk '/^(driver|version|firmware-version):/' filter.
//
// The original implementation prints whatever lines match and silently omits the rest; the
// port requires the full detail set so doctor never displays blank
// driver/version fields. Matching is anchored at column 0 like the awk
// pattern (an indented key never matches there either), and duplicate
// keys are an error rather than a silent overwrite.
//
// Args: text is the raw ethtool -i stdout.
//
// Returns: the three detail values, or an error naming the missing or
// malformed key.
func ParseEthtoolInfo(text string) (EthtoolInfo, error) {
	var info EthtoolInfo
	seen := map[string]bool{}
	for _, line := range strings.Split(text, "\n") {
		var key string
		switch {
		case strings.HasPrefix(line, "driver:"):
			key = "driver"
		case strings.HasPrefix(line, "version:"):
			key = "version"
		case strings.HasPrefix(line, "firmware-version:"):
			key = "firmware-version"
		default:
			continue
		}
		_, value, _ := strings.Cut(line, ":")
		value = strings.TrimSpace(value)
		if value == "" {
			return EthtoolInfo{}, fmt.Errorf("doctor: parse ethtool -i: empty value for %q", key)
		}
		if seen[key] {
			return EthtoolInfo{}, fmt.Errorf("doctor: parse ethtool -i: duplicate %q", key)
		}
		seen[key] = true
		switch key {
		case "driver":
			info.Driver = value
		case "version":
			info.Version = value
		case "firmware-version":
			info.FirmwareVersion = value
		}
	}
	for _, want := range []string{"driver", "version", "firmware-version"} {
		if !seen[want] {
			return EthtoolInfo{}, fmt.Errorf("doctor: parse ethtool -i: missing %q", want)
		}
	}
	return info, nil
}

// ParseEthtoolSpeed extracts the link speed from the stdout of plain
// ethtool <iface>, mirroring the original implementation's
// awk '/Speed:/{print $2}' extraction.
//
// The awk pattern is unanchored (it matches "Speed:" anywhere in the
// line), so the port scans the same way. Exactly one speed line is
// expected; zero (probe failure) or several (ambiguous) is an error,
// which lets the caller fall back to its "unknown" display.
//
// Args: text is the raw plain ethtool stdout.
//
// Returns: the speed value ("200000Mb/s"), or an error describing the
// mismatch.
func ParseEthtoolSpeed(text string) (string, error) {
	var speeds []string
	for _, line := range strings.Split(text, "\n") {
		if !strings.Contains(line, "Speed:") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			return "", fmt.Errorf("doctor: parse ethtool speed: malformed Speed line %q", line)
		}
		speeds = append(speeds, fields[1])
	}
	if len(speeds) == 0 {
		return "", fmt.Errorf("doctor: parse ethtool speed: no Speed line in output")
	}
	if len(speeds) != 1 {
		return "", fmt.Errorf("doctor: parse ethtool speed: found %d Speed lines, want 1", len(speeds))
	}
	return speeds[0], nil
}

// EthtoolRings holds the RX/TX ring current->max values cmd_doctor
// prints. Values are kept verbatim (the original implementation prints them as text, and
// drivers may report non-numeric limits), ordered current then max.
type EthtoolRings struct {
	RXCurrent string
	RXMax     string
	TXCurrent string
	TXMax     string
}

// ParseEthtoolRings extracts the ring current->max values from the
// stdout of ethtool -g <iface>, mirroring the original implementation's
// awk '/^RX:/ {rx[++n]=$2} /^TX:/ {tx[++m]=$2}
// END {printf "rx %s->%s, tx %s->%s", rx[2], rx[1], tx[2], tx[1]}'.
//
// That awk realizes "current->max" by printing the second RX/TX value
// first: ethtool lists the pre-set maximum before the current setting,
// so the first value is the max and the second is the current. The port
// keeps that order; fewer than two values per direction (probe failure,
// unsupported interface) is an error, and any values past the first two
// are ignored, exactly as the awk END print ignores them.
//
// Args: text is the raw ethtool -g stdout.
//
// Returns: the ring values, or an error naming the short direction.
func ParseEthtoolRings(text string) (EthtoolRings, error) {
	rx, err := collectRingValues(text, "RX:")
	if err != nil {
		return EthtoolRings{}, err
	}
	tx, err := collectRingValues(text, "TX:")
	if err != nil {
		return EthtoolRings{}, err
	}
	return EthtoolRings{RXCurrent: rx[1], RXMax: rx[0], TXCurrent: tx[1], TXMax: tx[0]}, nil
}

// EthtoolChannels holds the Combined channel current->max values
// cmd_doctor prints. Values are kept verbatim, ordered current then max.
type EthtoolChannels struct {
	Current string
	Max     string
}

// ParseEthtoolChannels extracts the Combined channel current->max
// values from the stdout of ethtool -l <iface>, mirroring the original implementation's
// awk '/^Combined:/ {c[++n]=$2} END {printf "%s->%s", c[2], c[1]}'.
//
// As with the rings, the first Combined value is the max and the second
// is the current (pre-set maximums print before current settings).
// Fewer than two values is an error; extras past the second are ignored,
// matching the awk END print.
//
// Args: text is the raw ethtool -l stdout.
//
// Returns: the channel values, or an error when Combined is short.
func ParseEthtoolChannels(text string) (EthtoolChannels, error) {
	combined, err := collectRingValues(text, "Combined:")
	if err != nil {
		return EthtoolChannels{}, err
	}
	return EthtoolChannels{Current: combined[1], Max: combined[0]}, nil
}

// collectRingValues returns the first two values of the lines starting
// with prefix at column 0, where a value is the second whitespace field
// (awk's $2). It mirrors the original implementation's ^RX:/^TX:/^Combined: anchored
// filters; indented lines never match there either.
func collectRingValues(text, prefix string) ([]string, error) {
	var values []string
	for _, line := range strings.Split(text, "\n") {
		if !strings.HasPrefix(line, prefix) {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 || fields[0] != prefix {
			return nil, fmt.Errorf("doctor: parse ethtool %s: malformed %s line %q", strings.TrimSuffix(prefix, ":"), prefix, line)
		}
		values = append(values, fields[1])
		if len(values) == 2 {
			return values, nil
		}
	}
	return nil, fmt.Errorf("doctor: parse ethtool %s: found %d values, want current+max", strings.TrimSuffix(prefix, ":"), len(values))
}

// ParseEthtoolOffloads counts the offloads enabled in the stdout of
// ethtool -k <iface>, mirroring the original implementation's
// grep -c ': on' (lines containing the substring ": on").
//
// The original implementation appends "|| true" so a probe failure reads as 0 there;
// the port instead reports an empty probe as an error, because a failed
// ethtool run must not be presented as "no offloads on".
//
// Args: text is the raw ethtool -k stdout.
//
// Returns: the on-count (zero when no line matches), or an error on an
// empty probe.
func ParseEthtoolOffloads(text string) (int, error) {
	if strings.TrimSpace(text) == "" {
		return 0, fmt.Errorf("doctor: parse ethtool -k: empty output")
	}
	count := 0
	for _, line := range strings.Split(text, "\n") {
		if strings.Contains(line, ": on") {
			count++
		}
	}
	return count, nil
}

// MountOptions is the parsed root mount options from
// findmnt -no OPTIONS /: the verbatim line cmd_doctor prints plus its
// comma-separated tokens.
type MountOptions struct {
	Raw     string
	Options []string
}

// ParseRootMountOptions parses the stdout of findmnt -no OPTIONS /.
//
// cmd_doctor only prints this line, but the port keeps the tokens
// structured so callers (and the doctor display) never re-split a raw
// string. The probe prints a single line, so multi-line or empty output
// (probe failure) is an error, and each comma-separated token must be
// non-empty and space-free.
//
// Args: text is the raw findmnt stdout.
//
// Returns: the verbatim line and its tokens, or an error naming the
// malformed input.
func ParseRootMountOptions(text string) (MountOptions, error) {
	raw := strings.TrimSpace(text)
	if raw == "" {
		return MountOptions{}, fmt.Errorf("doctor: parse findmnt options: empty output")
	}
	if strings.Contains(raw, "\n") {
		return MountOptions{}, fmt.Errorf("doctor: parse findmnt options: want a single line, got %q", raw)
	}
	options := strings.Split(raw, ",")
	for _, opt := range options {
		if opt == "" || strings.Contains(opt, " ") || strings.Contains(opt, "\t") {
			return MountOptions{}, fmt.Errorf("doctor: parse findmnt options: malformed option in %q", raw)
		}
	}
	return MountOptions{Raw: raw, Options: options}, nil
}

// MemlockLimit is the parsed memlock value of ulimit -l: either
// unlimited, or a kibibyte count.
type MemlockLimit struct {
	Raw       string
	Unlimited bool
	KB        int64
}

// ParseMemlockLimit parses the stdout of ulimit -l.
//
// cmd_doctor prints this value verbatim with a "want: unlimited" note,
// so the port keeps the raw line alongside the parsed form. ulimit
// prints exactly "unlimited" or a decimal kibibyte count; anything
// else (probe failure, non-numeric text) is an error.
//
// Args: text is the raw ulimit stdout.
//
// Returns: the limit, or an error naming the offending input.
func ParseMemlockLimit(text string) (MemlockLimit, error) {
	raw := strings.TrimSpace(text)
	if raw == "" {
		return MemlockLimit{}, fmt.Errorf("doctor: parse ulimit -l: empty output")
	}
	if strings.Contains(raw, "\n") {
		return MemlockLimit{}, fmt.Errorf("doctor: parse ulimit -l: want a single line, got %q", raw)
	}
	if strings.ToLower(raw) == "unlimited" {
		return MemlockLimit{Raw: raw, Unlimited: true}, nil
	}
	kb, err := strconv.ParseInt(raw, 10, 64)
	if err != nil || kb < 0 {
		return MemlockLimit{}, fmt.Errorf("doctor: parse ulimit -l: unexpected value %q", raw)
	}
	return MemlockLimit{Raw: raw, KB: kb}, nil
}

func firstLine(text string) string {
	line, _, _ := strings.Cut(text, "\n")
	return strings.TrimSpace(line)
}
