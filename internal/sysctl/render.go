package sysctl

import (
	"fmt"
	"regexp"
	"strings"
)

// Static fragments below are byte-identical to the original implementation heredocs; a
// trailing newline is part of the file, terminated by the heredoc
// delimiter.

// Conf returns the tune-sysctl sysctl fragment: socket buffers and
// queue settings for the fabric links.
//
// Returns: the exact file bytes for SysctlConfPath.
func Conf() []byte {
	return []byte("# spark-pair-setup --tune-sysctl: buffers/queues for 200GbE direct links\n" +
		"net.core.rmem_max = 536870912\n" +
		"net.core.wmem_max = 536870912\n" +
		"net.ipv4.tcp_rmem = 4096 87380 536870912\n" +
		"net.ipv4.tcp_wmem = 4096 65536 536870912\n" +
		"net.core.netdev_max_backlog = 250000\n" +
		"net.core.default_qdisc = fq\n")
}

// LimitsConf returns the tune-limits limits fragment: pinned memory for
// RDMA and file-descriptor headroom.
//
// Returns: the exact file bytes for LimitsConfPath.
func LimitsConf() []byte {
	return []byte("# spark-pair-setup --tune-limits: RDMA pinned memory + file descriptors\n" +
		"* soft memlock unlimited\n" +
		"* hard memlock unlimited\n" +
		"* soft nofile 1048576\n" +
		"* hard nofile 1048576\n")
}

// GPUPersistenceUnit returns the tune-gpu systemd unit that reapplies
// GPU persistence mode at every boot.
//
// Returns: the exact unit file bytes for GPUPersistenceUnitPath.
func GPUPersistenceUnit() []byte {
	return []byte("[Unit]\n" +
		"Description=GPU persistence mode (installed by spark-pair-setup)\n" +
		"After=multi-user.target\n" +
		"\n" +
		"[Service]\n" +
		"Type=oneshot\n" +
		"ExecStart=/usr/bin/nvidia-smi -pm 1\n" +
		"RemainAfterExit=yes\n" +
		"\n" +
		"[Install]\n" +
		"WantedBy=multi-user.target\n")
}

// EarlyoomDefault returns the tune-oom environment file: memory
// thresholds and victim-preference regexes for earlyoom.
//
// Returns: the exact file bytes for EarlyoomDefaultPath.
func EarlyoomDefault() []byte {
	return []byte("# spark-pair-setup tune-oom: shared CPU/GPU memory policy.\n" +
		"# Send SIGTERM below 512 MiB available and SIGKILL below 100 MiB; ignore swap.\n" +
		"# Report memory every 60s. Process preferences influence victim selection.\n" +
		"EARLYOOM_ARGS=\"-M 524288,102400 -s 100,100 -r 60 --prefer '(vllm|python|llama|sglang|ray)' --avoid '(sshd|systemd|earlyoom|ollama)'\"\n")
}

// EarlyoomOverride returns the tune-oom systemd drop-in: the capability
// set earlyoom runs with and the command line that consumes the
// environment file.
//
// Returns: the exact file bytes for EarlyoomOverridePath.
func EarlyoomOverride() []byte {
	return []byte("# spark-pair-setup tune-oom\n" +
		"[Service]\n" +
		"CapabilityBoundingSet=CAP_KILL CAP_IPC_LOCK\n" +
		"AmbientCapabilities=CAP_KILL CAP_IPC_LOCK\n" +
		"ExecStart=\n" +
		"ExecStart=/usr/bin/earlyoom $EARLYOOM_ARGS\n")
}

// SwapConf returns the tune-swap sysctl fragment: reduced swapping and
// faster cache reclamation while swap stays enabled for model loading.
//
// Returns: the exact file bytes for SwapConfPath.
func SwapConf() []byte {
	return []byte("# spark-pair-setup tune-swap\n" +
		"# Reduce swapping and increase dentry/inode cache reclamation.\n" +
		"# Swap remains enabled for memory pressure during model loading.\n" +
		"vm.swappiness = 10\n" +
		"vm.vfs_cache_pressure = 150\n")
}

// CPUPerformanceUnit returns the tune-cpu systemd unit that sets every
// cpufreq governor to performance at boot.
//
// Returns: the exact unit file bytes for CPUPerformanceUnitPath.
func CPUPerformanceUnit() []byte {
	return []byte("[Unit]\n" +
		"Description=CPU performance governor (installed by spark-pair-setup)\n" +
		"After=multi-user.target\n" +
		"\n" +
		"[Service]\n" +
		"Type=oneshot\n" +
		"ExecStart=/bin/sh -c 'for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do [ -f \"$g\" ] || continue; echo performance > \"$g\" || exit 1; done'\n" +
		"RemainAfterExit=yes\n" +
		"\n" +
		"[Install]\n" +
		"WantedBy=multi-user.target\n")
}

// roceHeader is the first line of the RoCE IPv4 sysctl file; the
// remaining lines record per-device rollback metadata.
const roceHeader = "# spark-pair-setup roce-ipv4-only v1"

var (
	roceDevicePattern = regexp.MustCompile(`^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,14}$`)
	roceMACPattern    = regexp.MustCompile(`^(?:[0-9a-f]{2}:){5}[0-9a-f]{2}$`)
)

// RoCEIPv4Row is one device line of the RoCE IPv4 sysctl file: the
// kernel device name, its lowercase address, and the disable_ipv6 value
// observed before the change (retained for rollback).
type RoCEIPv4Row struct {
	Name     string
	MAC      string
	Original string
}

// RoCEIPv4Conf renders the roce-ipv4-only sysctl file from the device
// rows the original implementation planner prints, one comment line plus one setting
// line per row under the header.
//
// Args: rows are the selected devices in planner order.
//
// Returns: the exact file bytes for RoCEIPv4ConfPath, or an error
// naming the first invalid row.
func RoCEIPv4Conf(rows []RoCEIPv4Row) ([]byte, error) {
	seen := make(map[string]bool, len(rows))
	for _, row := range rows {
		if !roceDevicePattern.MatchString(row.Name) {
			return nil, fmt.Errorf("sysctl: roce-ipv4: invalid device %q", row.Name)
		}
		if row.Name == "all" || row.Name == "default" || row.Name == "lo" {
			return nil, fmt.Errorf("sysctl: roce-ipv4: refusing non-RoCE device %q", row.Name)
		}
		if !roceMACPattern.MatchString(row.MAC) {
			return nil, fmt.Errorf("sysctl: roce-ipv4: invalid MAC %q for %q", row.MAC, row.Name)
		}
		if row.Original != "0" && row.Original != "1" {
			return nil, fmt.Errorf("sysctl: roce-ipv4: invalid original disable_ipv6 %q for %q", row.Original, row.Name)
		}
		if seen[row.Name] {
			return nil, fmt.Errorf("sysctl: roce-ipv4: duplicate device %q", row.Name)
		}
		seen[row.Name] = true
	}
	var b strings.Builder
	b.WriteString(roceHeader)
	b.WriteByte('\n')
	for _, row := range rows {
		fmt.Fprintf(&b, "# %s %s %s\n", row.Name, row.MAC, row.Original)
		fmt.Fprintf(&b, "net/ipv6/conf/%s/disable_ipv6 = 1\n", row.Name)
	}
	return []byte(b.String()), nil
}
