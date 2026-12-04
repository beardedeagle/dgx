package commands

import (
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/beardedeagle/dgx/internal/doctor"
	"github.com/beardedeagle/dgx/internal/netlink"
)

// Doctor implements cmd_doctor: read-only host and peer diagnostics.
//
// Args: stdout and stderr receive the identical bytes the original implementation prints.
//
// Returns: 0 on success; 1 after a die (root, no interfaces).
func Doctor(stdout, stderr io.Writer) int {
	w := &printer{w: stdout}
	if !requireNotRoot() {
		return requireFail(stderr, "run as your regular user, not root/sudo (sudo is used internally).")
	}
	ifaces, err := detectIfaces()
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	w.Printf("Detected %d Up interface(s): %s\n", len(ifaces), strings.Join(ifaces, " "))
	hostname, _ := os.Hostname()
	w.Printf("%s (this box)\n", hostname)

	provider := doctor.NewGPUProvider()
	drv := ""
	if version, err := provider.DriverVersion(); err == nil {
		drv = strings.TrimSpace(version)
	}
	// Telemetry is fetched once; the rows gate the section shape below.
	telemRows, telemErr := provider.TelemetryRows()
	providerWorks := drv != "" || len(telemRows) > 0
	shown := drv
	if shown == "" {
		shown = "unknown"
	}
	w.Printf("  driver:  %s\n", shown)
	if major, _, ok := strings.Cut(drv, "."); ok && major == "590" {
		w.Printf("  Warning: driver 590.x matches a community report of CUDAGraph capture failures on GB10.\n")
		w.Printf("           Check the driver guidance in eugr/spark-vllm-docker for your installed version.\n")
	}
	w.Printf("  memlock: %s   (want: unlimited; see --tune-limits)\n", memlockLimit())

	for _, iface := range ifaces {
		ip, err := netlink.AddressQuery(iface)
		if err != nil {
			ip = "NONE"
		}
		speed, err := netlink.Speed(iface)
		if err != nil {
			speed = "unknown"
		}
		w.Printf("  %s: ip=%s speed=%s\n", iface, ip, speed)
		if info, err := netlink.Info(iface); err == nil {
			w.Printf("    driver: %s\n", info.Driver)
			w.Printf("    version: %s\n", info.Version)
			w.Printf("    firmware-version: %s\n", info.FirmwareVersion)
		}
		rings, err1 := netlink.Rings(iface)
		chans, err2 := netlink.Channels(iface)
		if err1 == nil && err2 == nil {
			// Offloads have no byte-exact kernel equivalent on this
			// stack (netlink feature index space differs from the
			// userspace alias table), so they stay on the binary.
			offOut, _ := runLocal("ethtool", "-k", iface)
			off, err3 := doctor.ParseEthtoolOffloads(offOut)
			if err3 != nil {
				off = 0
			}
			w.Printf("    rings: rx %s->%s, tx %s->%s | channels: %s->%s | offloads on: %d\n",
				rings.RXCurrent, rings.RXMax, rings.TXCurrent, rings.TXMax,
				chans.Current, chans.Max, off)
		}
	}

	// Telemetry comes from NVML (typed values, never parsed text); the
	// rendered rows are byte-identical to the shell tool's nvidia-smi
	// lines, and the warning predicate reads the same block shape. The
	// whole section is omitted when the library is unavailable, matching
	// the shell tool's missing-tool gate.
	if providerWorks {
		telem := ""
		if telemErr == nil {
			telem = strings.Join(telemRows, "\n")
		}
		shown := telem
		if shown == "" {
			shown = "unavailable"
		}
		w.Printf("  gpu: %s\n", shown)
		if doctorTelemetryWarns(telem) {
			w.Printf("  Warning: throttle reasons active; check thermals/power before trusting benchmarks.\n")
		}
	}

	mountOpts, _ := mountRootOptions(mustRead("/proc/self/mountinfo"))
	if mountOpts == "" {
		// O11 fallback text: when mountinfo is unreadable, try findmnt.
		if out, _ := runLocal("findmnt", "-no", "OPTIONS", "/"); out != "" {
			mountOpts = strings.TrimSpace(out)
		}
	}
	w.Printf("  root mount opts: %s\n", mountOpts)

	if _, code := runLocal("systemctl", "is-active", "--quiet", "fstrim.timer"); code == 0 {
		w.Printf("  fstrim.timer: active\n")
	} else {
		w.Printf("  fstrim.timer: inactive; enable with: sudo systemctl enable --now fstrim.timer\n")
	}

	fioReport(w)

	w.doctorPeers(ifaces, drv)

	w.Printf("system (this box)\n")
	w.Printf("  cpu governor: %s (performance = tune-cpu)\n", readFileOr("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "n/a"))
	w.Printf("  swap: %s | swappiness=%s | zswap=%s\n", swapLine(), readFileOr("/proc/sys/vm/swappiness", ""), readFileOr("/sys/module/zswap/parameters/enabled", "n/a"))
	w.Printf("  systemd-oomd: %s (should be disabled once earlyoom is active)\n", isEnabledLine("systemd-oomd"))
	if probeHas("docker") {
		driver := dockerInfoField("LoggingDriver")
		live := dockerInfoField("LiveRestoreEnabled")
		w.Printf("  docker: log-driver=%s live-restore=%s\n", driver, live)
	}

	w.Printf("components on this box\n")
	if fileExists(filepath.Join(os.Getenv("HOME"), ".spark-fabric.env")) {
		w.Printf("  fabric env: present\n")
	} else {
		w.Printf("  fabric env: missing (run 'pair')\n")
	}
	if ncclBuildPresent() {
		w.Printf("  NCCL build: present\n")
	} else {
		w.Printf("  NCCL build: not built ('build-nccl')\n")
	}
	if probeHas("docker") && dockerHasVLLM() {
		w.Printf("  vLLM image: present\n")
	} else {
		w.Printf("  vLLM image: not pulled ('setup-vllm')\n")
	}
	if _, code := runLocal("systemctl", "is-active", "--quiet", "earlyoom"); code == 0 {
		w.Printf("  earlyoom: active\n")
	} else {
		w.Printf("  earlyoom: not configured ('tune-oom')\n")
	}
	if _, err := os.Stat(statePath()); err == nil {
		w.Printf("recorded state (%s)\n", statePath())
		for _, line := range outputLines(mustRead(statePath())) {
			w.Printf("  %s\n", line)
		}
	}
	return 0
}
