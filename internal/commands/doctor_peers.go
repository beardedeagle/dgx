package commands

import (
	"bytes"
	"fmt"
	"os"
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

const peerProbeScript = `echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
echo "memlock: $(ulimit -l)"
echo "ifaces: $(ibdev2netdev 2>/dev/null | grep -c 'Up)' || echo 0)"
`

// peerProbe runs the doctor peer probe over ssh. The original implementation captures ssh
// stdout only and lets ssh stderr through; only a clean ssh exit counts.
func peerProbe(target string) peerProbeOut {
	args := []string{"-o", "BatchMode=yes", "-o", "ConnectTimeout=8", os.Getenv("USER") + "@" + target, "bash", "-s"}
	var buf bytes.Buffer
	code, err := ssh.Run(args, strings.NewReader(peerProbeScript), &buf, nil)
	if err != nil || code != 0 {
		return peerProbeOut{ok: false}
	}
	out := peerProbeOut{ok: true, text: strings.TrimSuffix(buf.String(), "\n")}
	out.driver = awkField(out.text, "driver:")
	out.ifaces = awkField(out.text, "ifaces:")
	return out
}

// awkField collects the second whitespace field of every line containing
// needle (the original implementation's awk '/needle/{print $2}'), in order.
func awkField(text, needle string) string {
	var values []string
	for _, line := range strings.Split(text, "\n") {
		if !strings.Contains(line, needle) {
			continue
		}
		if fields := strings.Fields(line); len(fields) >= 2 {
			values = append(values, fields[1])
		} else {
			values = append(values, "")
		}
	}
	return strings.Join(values, "\n")
}
