package sysctl

import (
	"bytes"
	"testing"
)

func TestSysctlConfExact(t *testing.T) {
	want := []byte("# spark-pair-setup --tune-sysctl: buffers/queues for 200GbE direct links\n" +
		"net.core.rmem_max = 536870912\n" +
		"net.core.wmem_max = 536870912\n" +
		"net.ipv4.tcp_rmem = 4096 87380 536870912\n" +
		"net.ipv4.tcp_wmem = 4096 65536 536870912\n" +
		"net.core.netdev_max_backlog = 250000\n" +
		"net.core.default_qdisc = fq\n")
	if got := Conf(); !bytes.Equal(got, want) {
		t.Errorf("Conf()\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestLimitsConfExact(t *testing.T) {
	want := []byte("# spark-pair-setup --tune-limits: RDMA pinned memory + file descriptors\n" +
		"* soft memlock unlimited\n" +
		"* hard memlock unlimited\n" +
		"* soft nofile 1048576\n" +
		"* hard nofile 1048576\n")
	if got := LimitsConf(); !bytes.Equal(got, want) {
		t.Errorf("LimitsConf()\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestGPUPersistenceUnitExact(t *testing.T) {
	want := []byte("[Unit]\n" +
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
	if got := GPUPersistenceUnit(); !bytes.Equal(got, want) {
		t.Errorf("GPUPersistenceUnit()\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestEarlyoomDefaultExact(t *testing.T) {
	want := []byte("# spark-pair-setup tune-oom: shared CPU/GPU memory policy.\n" +
		"# Send SIGTERM below 512 MiB available and SIGKILL below 100 MiB; ignore swap.\n" +
		"# Report memory every 60s. Process preferences influence victim selection.\n" +
		"EARLYOOM_ARGS=\"-M 524288,102400 -s 100,100 -r 60 --prefer '(vllm|python|llama|sglang|ray)' --avoid '(sshd|systemd|earlyoom|ollama)'\"\n")
	if got := EarlyoomDefault(); !bytes.Equal(got, want) {
		t.Errorf("EarlyoomDefault()\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestEarlyoomOverrideExact(t *testing.T) {
	want := []byte("# spark-pair-setup tune-oom\n" +
		"[Service]\n" +
		"CapabilityBoundingSet=CAP_KILL CAP_IPC_LOCK\n" +
		"AmbientCapabilities=CAP_KILL CAP_IPC_LOCK\n" +
		"ExecStart=\n" +
		"ExecStart=/usr/bin/earlyoom $EARLYOOM_ARGS\n")
	if got := EarlyoomOverride(); !bytes.Equal(got, want) {
		t.Errorf("EarlyoomOverride()\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestSwapConfExact(t *testing.T) {
	want := []byte("# spark-pair-setup tune-swap\n" +
		"# Reduce swapping and increase dentry/inode cache reclamation.\n" +
		"# Swap remains enabled for memory pressure during model loading.\n" +
		"vm.swappiness = 10\n" +
		"vm.vfs_cache_pressure = 150\n")
	if got := SwapConf(); !bytes.Equal(got, want) {
		t.Errorf("SwapConf()\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestCPUPerformanceUnitExact(t *testing.T) {
	want := []byte("[Unit]\n" +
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
	if got := CPUPerformanceUnit(); !bytes.Equal(got, want) {
		t.Errorf("CPUPerformanceUnit()\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestRoCEIPv4ConfExact(t *testing.T) {
	got, err := RoCEIPv4Conf([]RoCEIPv4Row{
		{Name: "mlx5_0", MAC: "aa:bb:cc:dd:ee:ff", Original: "0"},
		{Name: "mlx5_1", MAC: "00:11:22:33:44:55", Original: "1"},
	})
	if err != nil {
		t.Fatalf("RoCEIPv4Conf: %v", err)
	}
	want := "# spark-pair-setup roce-ipv4-only v1\n" +
		"# mlx5_0 aa:bb:cc:dd:ee:ff 0\n" +
		"net/ipv6/conf/mlx5_0/disable_ipv6 = 1\n" +
		"# mlx5_1 00:11:22:33:44:55 1\n" +
		"net/ipv6/conf/mlx5_1/disable_ipv6 = 1\n"
	if string(got) != want {
		t.Errorf("RoCEIPv4Conf()\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestRoCEIPv4ConfEmpty(t *testing.T) {
	got, err := RoCEIPv4Conf(nil)
	if err != nil {
		t.Fatalf("RoCEIPv4Conf(nil): %v", err)
	}
	if want := "# spark-pair-setup roce-ipv4-only v1\n"; string(got) != want {
		t.Errorf("RoCEIPv4Conf(nil) = %q, want %q", got, want)
	}
}

func TestRoCEIPv4ConfInvalid(t *testing.T) {
	for _, rows := range [][]RoCEIPv4Row{
		{{Name: "bad/name", MAC: "aa:bb:cc:dd:ee:ff", Original: "0"}},
		{{Name: "mlx5_0", MAC: "AA:BB:CC:DD:EE:FF", Original: "0"}},
		{{Name: "mlx5_0", MAC: "not-a-mac", Original: "0"}},
		{{Name: "mlx5_0", MAC: "aa:bb:cc:dd:ee:ff", Original: "2"}},
		{{Name: "lo", MAC: "aa:bb:cc:dd:ee:ff", Original: "0"}},
		{{Name: "all", MAC: "aa:bb:cc:dd:ee:ff", Original: "0"}},
		{
			{Name: "mlx5_0", MAC: "aa:bb:cc:dd:ee:ff", Original: "0"},
			{Name: "mlx5_0", MAC: "00:11:22:33:44:55", Original: "1"},
		},
	} {
		if _, err := RoCEIPv4Conf(rows); err == nil {
			t.Errorf("RoCEIPv4Conf(%+v) = nil error, want rejection", rows)
		}
	}
}

func TestPathConstants(t *testing.T) {
	for path, want := range map[string]string{
		SysctlConfPath:         "/etc/sysctl.d/90-spark-pair.conf",
		LimitsConfPath:         "/etc/security/limits.d/90-spark-pair.conf",
		GPUPersistenceUnitPath: "/etc/systemd/system/spark-gpu-persistence.service",
		EarlyoomDefaultPath:    "/etc/default/earlyoom",
		EarlyoomOverridePath:   "/etc/systemd/system/earlyoom.service.d/override.conf",
		RoCEIPv4ConfPath:       "/etc/sysctl.d/91-spark-roce-ipv4.conf",
		SwapConfPath:           "/etc/sysctl.d/91-spark-swap.conf",
		CPUPerformanceUnitPath: "/etc/systemd/system/spark-cpu-performance.service",
		DockerDaemonPath:       "/etc/docker/daemon.json",
	} {
		if path != want {
			t.Errorf("path = %q, want %q", path, want)
		}
	}
}
