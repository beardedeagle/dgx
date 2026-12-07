package commands

import (
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"

	"github.com/beardedeagle/dgx/internal/doctor"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/ssh"
	"github.com/beardedeagle/dgx/internal/state"
)

// Check implements cmd_check: local preflight verdicts plus peer
// connectivity probes. The first FAIL sets the exit code; warnings do not.
//
// Args: peersArg is the peer name/IP list from dispatch (may be empty);
// stdout and stderr receive the command's output.
//
// Returns: 0 when every check passes, 1 when any FAIL fired.
func Check(peersArg []string, stdout, stderr io.Writer) int {
	w := &printer{w: stdout}
	rc := 0
	ok := func(format string, args ...any) { w.Printf("  ok    "+format+"\n", args...) }
	bad := func(format string, args ...any) { w.Printf("  FAIL  "+format+"\n", args...); rc = 1 }
	warn := func(format string, args ...any) { w.Printf("  warn  "+format+"\n", args...) }
	checkTool := func(tool, want, elseLine string) {
		if probeHas(tool) {
			ok("%s", want)
		} else {
			warn("%s", elseLine)
		}
	}

	w.Printf("this box\n")
	if requireNotRoot() {
		ok("regular user")
	} else {
		bad("run as a regular user, not root")
	}
	if probeHas("ibdev2netdev") {
		ok("ibdev2netdev present")
	} else {
		bad("ibdev2netdev missing; run 'install-deps' on the DGX Spark")
	}
	if nUp := countUpInterfaces(); nUp > 0 {
		ok("QSFP: %d interface(s) Up (cable seated)", nUp)
	} else {
		bad("no QSFP interfaces Up; reseat the cable")
	}
	if probeHas("nvidia-smi") {
		if _, code := runLocal("nvidia-smi"); code == 0 {
			ok("GPU visible")
		} else {
			warn("nvidia-smi problem")
		}
	} else {
		warn("nvidia-smi problem")
	}
	// No rsync probe: sync-models streams in pure Go (sync.go).
	checkTool("iperf3", "iperf3", "iperf3 missing; run 'install-deps' for bench/autotune")
	checkTool("mpirun", "Open MPI", "mpirun missing; run 'install-deps' for NCCL tests")
	checkTool("docker", "docker", "docker missing; needed by the vllm commands")
	if cudaHome() {
		ok("CUDA toolkit")
	} else {
		warn("nvcc missing; needed by build-nccl")
	}
	if avail := diskFreeGHome(); avail >= 80 {
		ok("disk: %dG free", avail)
	} else {
		warn("disk: %dG free; the vLLM image + models want 80G+", avail)
	}
	showTopology := func() {
		ledger, err := state.Load(statePath())
		if err != nil {
			return
		}
		summary, cycle := directTopologySummary(ledger)
		if summary != "" {
			ok("%s", summary)
		}
		if cycle {
			for _, service := range []string{"vllm", "sglang"} {
				path := ringServingEvidencePath(os.Getenv("HOME"), service)
				if info, err := os.Lstat(path); err == nil && info.Mode().IsRegular() {
					warn("last %s ring serving failure: %s", service, path)
				}
			}
		}
	}
	switch layout := fabricLayout(); {
	case fabric.ExistingFabric(layout):
		ok("existing fabric registered")
		showTopology()
	case fabric.DirectFabric(layout):
		if fileExists(directNetplan) {
			ok("direct fabric registered")
		}
		showTopology()
	case fileExists(netplanFile):
		ok("already paired (%s exists; re-running is idempotent)", netplanFile)
	}

	peers := peersArg
	hosts := hostsFile()
	hostname, _ := os.Hostname()
	if len(peers) == 0 {
		direct := fabric.DirectFabric(fabricLayout()) || registeredExistingCycle(os.Getenv("HOME"), hostname)
		for _, peer := range peerNames(hosts, hostname, direct) {
			peers = append(peers, clusterTransferHost(peer, hosts, direct))
		}
		if len(peers) > 0 {
			w.Printf("peers (from roster)\n")
		} else {
			w.Printf("no peers given, no roster yet (usage: check <peer-lan-host-or-ip> ...)\n")
		}
	} else {
		w.Printf("peers (over LAN)\n")
	}
	for _, peer := range peers {
		if peer == "" {
			continue
		}
		user := os.Getenv("USER")
		args := []string{"-o", "BatchMode=yes", "-o", "ConnectTimeout=5", user + "@" + peer, "hostname"}
		if code, err := ssh.Run(args, nil, io.Discard, io.Discard); err == nil && code == 0 {
			ok("%s: reachable, key auth works, remote user '%s'", peer, user)
			continue
		}
		if ok, _ := doctor.SocketProbe(peer, 22, doctor.DefaultSocketTimeout); ok {
			warn("%s: sshd reachable but no key auth yet; 'pair' will prompt for its password once (normal)", peer)
			continue
		}
		if ok, _ := doctor.Ping(peer, doctor.DefaultPingTimeout, 0, false); ok {
			warn("%s: host up but port 22 closed/filtered; is sshd running?", peer)
			continue
		}
		bad("%s: unreachable; check the name/IP; try its .local mDNS name or WiFi IP", peer)
	}

	w.Printf("\n")
	if rc == 0 {
		w.Printf("Preflight passed.\n")
	} else {
		w.Printf("Preflight found blockers (see FAIL lines).\n")
	}
	return rc
}

// countUpInterfaces reports the number of active RoCE interfaces.
func countUpInterfaces() int {
	parsed, err := ifaceScan()
	if err != nil {
		return 0
	}
	return len(parsed.Ifaces)
}

// cudaHome mirrors nccl_cuda_home: nvcc on PATH (or /usr/local/cuda) with
// an executable bin/nvcc under it.
func cudaHome() bool {
	root := "/usr/local/cuda"
	if path, err := exec.LookPath("nvcc"); err == nil {
		root = filepath.Dir(filepath.Dir(path))
	}
	info, err := os.Stat(filepath.Join(root, "bin", "nvcc"))
	if err != nil {
		return false
	}
	return !info.IsDir() && info.Mode().Perm()&0o111 != 0
}

// diskFreeGHome mirrors df -BG --output=avail "$HOME": the unprivileged
// avail bytes of the home filesystem as whole GiB (ceil, O11), 0 on error.
func diskFreeGHome() int {
	return diskFreeGOf(os.Getenv("HOME"))
}

// diskFreeGOf is the statfs avail of an explicit path in GiB (ceil), for tests.
func diskFreeGOf(path string) int {
	// df -BG rounds up; diskFreeG truncates, so ceil here.
	truncated := diskFreeG(path)
	// Detect a partial GiB by comparing truncated bytes; probe via the
	// same statfs the truncated path uses.
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return truncated
	}
	avail := st.Bavail * uint64(st.Bsize)
	if avail%(1<<30) == 0 {
		return truncated
	}
	return truncated + 1
}
