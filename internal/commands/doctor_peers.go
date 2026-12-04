package commands

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/doctor"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/ssh"
)

// doctorPeers renders the per-peer section of cmd_doctor: ssh probes into
// each peer (driver, memlock, interface count) plus fabric ping checks.
func (w *printer) doctorPeers(ifaces []string, localDrv string) {
	hosts := hostsFile()
	hostname, _ := os.Hostname()
	direct := fabric.DirectFabric(fabricLayout())
	management := fabric.ManagementFabric(fabricLayout())
	peers := peerNames(hosts, hostname, direct)
	if len(peers) == 0 {
		w.Printf("(no peers in /etc/hosts; run 'pair' first)\n")
	}
	for _, peer := range peers {
		target := clusterTransferHost(peer, hosts, direct)
		w.Printf("%s (via %s)\n", peer, target)
		out := peerProbe(target)
		if !out.ok {
			if target == peer+"-mgmt" {
				w.Printf("  Unreachable over management Ethernet.\n")
			} else {
				w.Printf("  Unreachable over the fabric.\n")
			}
			continue
		}
		for _, line := range strings.Split(out.text, "\n") {
			w.Printf("  %s\n", line)
		}
		if out.driver != "" && localDrv != "" && out.driver != localDrv {
			w.Printf("  Warning: driver mismatch (%s here vs %s on %s); check NCCL compatibility.\n", localDrv, out.driver, peer)
		}
		if !direct && out.ifaces != "" && out.ifaces != fmt.Sprint(len(ifaces)) {
			w.Printf("  Warning: interface-count mismatch (%s has %s Up vs %d here); cable both boxes identically.\n",
				peer, out.ifaces, len(ifaces))
		}
		for _, idx := range peerFabricIndices(hosts, peer, ifaces, management) {
			targetIP := hostsIP(hosts, peer+"-cx"+idx)
			if targetIP == "" {
				continue
			}
			if ok, _ := doctor.Ping(targetIP, doctor.DefaultPingTimeout, 0, false); !ok {
				w.Printf("  %s unreachable\n", targetIP)
				continue
			}
			w.Printf("  %s reachable\n", targetIP)
			if ok, _ := doctor.Ping(targetIP, doctor.DefaultPingTimeout, doctor.DefaultJumboPayload, true); ok {
				w.Printf("  %s jumbo-frame path OK (9000 MTU end to end)\n", targetIP)
			} else {
				w.Printf("  %s small-packet ping passed; jumbo-frame ping failed. Check the selected MTU.\n", targetIP)
			}
		}
	}
}

// peerProbeOut is one peer's probe result: the raw ssh stdout plus the
// fields cmd_doctor reads from it.
type peerProbeOut struct {
	ok     bool
	text   string
	driver string
	ifaces string
}

func peerProbe(target string) peerProbeOut {
	sshArgs := []string{"-o", "BatchMode=yes", "-o", "ConnectTimeout=8", os.Getenv("USER") + "@" + target}
	probe := func(argv ...string) (string, bool) {
		var buf bytes.Buffer
		code, err := ssh.Run(append(sshArgs, shellJoinWords(append([]string{"env", "LC_ALL=C"}, argv...))), nil, &buf, io.Discard)
		return strings.TrimSpace(buf.String()), err == nil && code == 0
	}
	memlock, ok := probe("prlimit", "--memlock", "--output", "SOFT", "--noheadings")
	if !ok {
		return peerProbeOut{}
	}
	if memlock != "unlimited" {
		limit, err := strconv.ParseUint(memlock, 10, 64)
		if err != nil {
			return peerProbeOut{}
		}
		memlock = strconv.FormatUint(limit/1024, 10)
	}
	driver, _ := probe("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
	driver, _, _ = strings.Cut(driver, "\n")
	interfaces, _ := probe("ibdev2netdev")
	count := strconv.Itoa(strings.Count(interfaces, "Up)"))
	return peerProbeOut{
		ok:     true,
		text:   fmt.Sprintf("driver: %s\nmemlock: %s\nifaces: %s", driver, memlock, count),
		driver: driver,
		ifaces: count,
	}
}
