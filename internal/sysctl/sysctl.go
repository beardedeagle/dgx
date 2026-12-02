// Package sysctl implements the pure file-content surface of the host
// tuning commands: static content builders plus the fstab and daemon.json
// transforms.
//
// Every function here is pure — data in, bytes or error out — so the
// exact bytes each tune command would install can be tested without
// touching the filesystem, running sysctl, or invoking systemd. The
// orchestration that journals, snapshots, applies and verifies these
// files stays in the command layer.
package sysctl

// SysctlConfPath is the destination of the tune-sysctl sysctl fragment.
const SysctlConfPath = "/etc/sysctl.d/90-spark-pair.conf"

// LimitsConfPath is the destination of the tune-limits limits fragment.
const LimitsConfPath = "/etc/security/limits.d/90-spark-pair.conf"

// GPUPersistenceUnitPath is the destination of the tune-gpu systemd unit.
const GPUPersistenceUnitPath = "/etc/systemd/system/spark-gpu-persistence.service"

// EarlyoomDefaultPath is the destination of the tune-oom environment file.
const EarlyoomDefaultPath = "/etc/default/earlyoom"

// EarlyoomOverridePath is the destination of the tune-oom systemd drop-in.
const EarlyoomOverridePath = "/etc/systemd/system/earlyoom.service.d/override.conf"

// RoCEIPv4ConfPath is the destination of the roce-ipv4-only sysctl file.
const RoCEIPv4ConfPath = "/etc/sysctl.d/91-spark-roce-ipv4.conf"

// SwapConfPath is the destination of the tune-swap sysctl fragment.
const SwapConfPath = "/etc/sysctl.d/91-spark-swap.conf"

// CPUPerformanceUnitPath is the destination of the tune-cpu systemd unit.
const CPUPerformanceUnitPath = "/etc/systemd/system/spark-cpu-performance.service"

// DockerDaemonPath is the destination of the tune-docker daemon config.
const DockerDaemonPath = "/etc/docker/daemon.json"
