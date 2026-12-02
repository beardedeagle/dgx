package commands

import (
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/ssh"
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
	checkTool("rsync", "rsync", "rsync missing; run 'install-deps' for sync-models")
	checkTool("iperf3", "iperf3", "iperf3 missing; run 'install-deps' for bench/autotune")
	checkTool("mpirun", "Open MPI", "mpirun missing; run 'install-deps' for NCCL tests")
	checkTool("docker", "docker", "docker missing; needed by the vllm commands")
	if cudaHome() {
		ok("CUDA toolkit")
	} else {
		warn("nvcc missing; needed by build-nccl")
	}
	if avail := diskFreeG(); avail >= 80 {
		ok("disk: %dG free", avail)
	} else {
		warn("disk: %dG free; the vLLM image + models want 80G+", avail)
	}
	switch layout := fabricLayout(); {
	case fabric.ExistingFabric(layout):
		ok("existing fabric registered")
	case fabric.DirectFabric(layout):
		if fileExists(directNetplan) {
			ok("direct fabric registered")
		}
	case fileExists(netplanFile):
		ok("already paired (%s exists; re-running is idempotent)", netplanFile)
	}

	peers := peersArg
	hosts := hostsFile()
	hostname, _ := os.Hostname()
	if len(peers) == 0 {
		direct := fabric.DirectFabric(fabricLayout())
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
		if _, code := runLocal("nc", "-z", "-w", "2", peer, "22"); code == 0 {
			warn("%s: sshd reachable but no key auth yet; 'pair' will prompt for its password once (normal)", peer)
			continue
		}
		if _, code := runLocal("ping", "-c", "1", "-W", "2", peer); code == 0 {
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

// countUpInterfaces counts the ibdev2netdev Up lines the original implementation's
// grep -c 'Up)' tallies (probe failure counts as zero).
func countUpInterfaces() int {
	out, _ := runLocal("ibdev2netdev")
	n := 0
	for _, line := range strings.Split(out, "\n") {
		if strings.Contains(line, "Up)") {
			n++
		}
	}
	return n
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

// diskFreeG mirrors df -BG --output=avail "$HOME" | tail -1 | tr -dc '0-9'.
func diskFreeG() int {
	out, _ := runLocal("df", "-BG", "--output=avail", os.Getenv("HOME"))
	lines := outputLines(out)
	if len(lines) == 0 {
		return 0
	}
	var digits strings.Builder
	for _, r := range lines[len(lines)-1] {
		if r >= '0' && r <= '9' {
			digits.WriteRune(r)
		}
	}
	n, err := strconv.Atoi(digits.String())
	if err != nil {
		return 0
	}
	return n
}
