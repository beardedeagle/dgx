package commands

import (
	"bytes"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/doctor"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
	sshkit "github.com/beardedeagle/dgx/internal/ssh"
	"github.com/beardedeagle/dgx/internal/tx"
	"golang.org/x/sys/unix"
)

func stageMeshGuard(r runner, tr *tx.Tx, takeover, address string, rows []byte) error {
	if err := tr.Journal("mesh_guard_root", "abort", tr.RunID); err != nil {
		return err
	}
	if err := atomic.Publish(filepath.Join(tr.RunDir, "mesh-netplan"), []byte(tr.RunID+"\n"), ""); err != nil {
		return err
	}
	return meshGuardCall(r, rows, "stage", tr.RunID, takeover, address)
}

func meshNodeCommand(r runner, tr *tx.Tx, args []string, stdin io.Reader, stdout io.Writer) error {
	if tr == nil || len(args) == 0 || !tx.ValidRunID(tr.RunID) || tr.Decision != tx.DecisionPending {
		return fmt.Errorf("mesh operation requires a provisional transaction")
	}
	switch args[0] {
	case "mesh_wake":
		if len(args) == 2 {
			return meshWake(r, tr, args[1])
		}
	case "mesh_woke_count":
		if len(args) == 1 {
			raw, err := os.ReadFile(filepath.Join(tr.RunDir, "mesh-woke"))
			if err != nil {
				return err
			}
			_, err = fmt.Fprintln(stdout, len(strings.Fields(string(raw))))
			return err
		}
	case "mesh_inventory":
		if len(args) == 2 {
			return meshInventory(args[1], stdout)
		}
	case "mesh_probe_key":
		if len(args) == 1 {
			key, err := io.ReadAll(io.LimitReader(stdin, 64))
			if err != nil {
				return err
			}
			encoded := strings.TrimSpace(string(key))
			if len(encoded) != 32 {
				return fmt.Errorf("invalid direct-link discovery key")
			}
			if _, err := hex.DecodeString(encoded); err != nil {
				return fmt.Errorf("invalid direct-link discovery key")
			}
			return atomic.Publish(filepath.Join(tr.RunDir, "mesh-key"), []byte(encoded), "")
		}
	case "mesh_start_probe":
		if len(args) == 1 {
			return meshStartProbe(r, tr)
		}
	case "mesh_finish_probe":
		if len(args) == 1 {
			if err := atomic.Publish(filepath.Join(tr.RunDir, "mesh-stop"), nil, ""); err != nil {
				return err
			}
			raw, err := waitMeshProbeFile(tr.RunDir, "mesh-observed", 5*time.Second)
			if err != nil {
				return err
			}
			_, err = stdout.Write(raw)
			return err
		}
	case "mesh_restore_probe_ports":
		if len(args) == 1 {
			raw, err := os.ReadFile(filepath.Join(tr.RunDir, "mesh-woke"))
			if err != nil {
				return err
			}
			for _, port := range strings.Fields(string(raw)) {
				if err := restoreMeshProbePort(r, port, tr.RunID); err != nil {
					return err
				}
			}
			return nil
		}
	case "mesh_netplan_stage":
		if len(args) == 4 {
			return stageMeshGuard(r, tr, args[1], args[2], []byte(args[3]))
		}
	case "mesh_netplan_apply":
		if len(args) == 1 {
			return meshGuardPhase(r, tr, "apply")
		}
	case "mesh_verify_links":
		if len(args) == 2 {
			return verifyMeshLinks(args[1], stdout)
		}
	}
	return fmt.Errorf("invalid mesh operation or arguments: %s", args[0])
}

func meshWake(r runner, tr *tx.Tx, takeover string) error {
	if takeover != "0" && takeover != "1" {
		return fmt.Errorf("invalid Sync takeover flag")
	}
	for _, path := range []string{syncNetplanFile, netplanFile} {
		info, err := r.statPath(path, true)
		if err != nil {
			return err
		}
		if info.kind != "absent" && (path != syncNetplanFile || takeover != "1") {
			return fmt.Errorf("refusing to replace %s without fabric ownership", path)
		}
	}
	if _, err := probeMeshOwnership(r, meshStoreDir, directNetplan); err != nil {
		return err
	}
	ports, err := meshRoCEPorts(false)
	if err != nil {
		return err
	}
	links, err := netlink.Links()
	if err != nil {
		return err
	}
	byName := make(map[string]netlink.Link, len(links))
	for _, link := range links {
		byName[link.Name] = link
	}
	file := filepath.Join(tr.RunDir, "mesh-woke")
	var opened []string
	if err := atomic.Publish(file, nil, ""); err != nil {
		return err
	}
	for _, iface := range slices.Sorted(maps.Keys(ports)) {
		link := byName[iface]
		if link.Index == 0 || link.Master != 0 {
			return fmt.Errorf("invalid or enslaved RoCE interface: %s", iface)
		}
		if link.Flags&unix.IFF_UP != 0 {
			continue
		}
		if err := tr.Journal("mesh_restore_probe_port", iface, tr.RunID); err != nil {
			return err
		}
		opened = append(opened, iface)
		if err := atomic.Publish(file, []byte(strings.Join(opened, "\n")+"\n"), ""); err != nil {
			return err
		}
		if err := meshGuardCall(r, nil, "wake-start", tr.RunID, iface); err != nil {
			return err
		}
	}
	return nil
}

func restoreMeshProbePort(r runner, iface, id string) error {
	if !validMeshInterface(iface) || !tx.ValidRunID(id) {
		return fmt.Errorf("invalid mesh wake recovery record")
	}
	return meshGuardCall(r, nil, "wake-restore", id, iface)
}

func stopMeshUnit(r runner, unit string) error {
	if !validMeshUnit(unit) {
		return fmt.Errorf("invalid private mesh systemd unit")
	}
	return meshGuardCall(r, nil, "stop-unit", "", unit)
}

func meshInventory(address string, out io.Writer) error {
	management, err := netip.ParseAddr(address)
	if err != nil || !management.Is4() {
		return fmt.Errorf("invalid mesh management IPv4 address")
	}
	ports, err := meshRoCEPorts(true)
	if err != nil {
		return err
	}
	nics, err := meshDevices()
	if err != nil {
		return err
	}
	control, ok := meshManagementBinding(management.String(), nics)
	if !ok || ports[control.Interface] != "" {
		return fmt.Errorf("expected active RoCE ports and a distinct wired management interface")
	}
	routes, err := netlink.Routes(false)
	if err != nil {
		return err
	}
	name, err := os.Hostname()
	if err != nil {
		return err
	}
	inventory := fabric.DirectMeshInventory{
		Name: name, Control: control.Interface, Management: netip.PrefixFrom(management, control.Prefix).String(),
		Ports: make(map[string]fabric.DirectMeshPort), Routes: make([]map[string]any, 0, len(routes)),
	}
	names := make(map[int32]string, len(nics))
	for _, nic := range nics {
		names[nic.Index] = nic.Name
	}
	for _, route := range routes {
		row, err := meshInventoryRoute(route, names)
		if err != nil {
			return err
		}
		inventory.Routes = append(inventory.Routes, row)
	}
	for _, nic := range nics {
		addresses := []string{}
		for _, address := range nic.Addrs {
			ip, err := netip.ParseAddr(address.IPv4)
			if err != nil || !ip.Is4() || address.PrefixLen > 32 {
				return fmt.Errorf("invalid IPv4 address on %s", nic.Name)
			}
			prefix := netip.PrefixFrom(ip, int(address.PrefixLen))
			addresses = append(addresses, prefix.String())
			if ports[nic.Name] == "" {
				inventory.Routes = append(inventory.Routes, map[string]any{"dst": prefix.Masked().String(), "dev": nic.Name})
			}
		}
		hca := ports[nic.Name]
		if hca == "" {
			continue
		}
		if nic.Flags&unix.IFF_LOWER_UP == 0 || nic.Master != 0 {
			return fmt.Errorf("%s: enslaved or inactive RoCE port", nic.Name)
		}
		inventory.Ports[nic.Name] = fabric.DirectMeshPort{Mac: strings.ToLower(nic.MAC), HCA: hca,
			Addresses: addresses, MTU: nic.MTU, MinMTU: nic.MinMTU, MaxMTU: nic.MaxMTU}
	}
	if len(inventory.Ports) != len(ports) {
		return fmt.Errorf("a RoCE port disappeared during inventory")
	}
	return json.NewEncoder(out).Encode(inventory)
}

func meshInventoryRoute(route netlink.Route, names map[int32]string) (map[string]any, error) {
	row := map[string]any{"dst": route.Destination.String()}
	if route.Output != 0 {
		row["dev"] = names[route.Output]
	}
	if route.ViaGateway {
		if route.Destination.Bits() == 0 && route.Output == 0 && len(route.Nexthops) == 0 {
			return nil, fmt.Errorf("cannot resolve the default route's output interfaces")
		}
		row["gateway"] = true
	}
	if len(route.Nexthops) > 0 {
		hops := make([]any, 0, len(route.Nexthops))
		for _, index := range route.Nexthops {
			hops = append(hops, map[string]any{"dev": names[index]})
		}
		row["nexthops"] = hops
	}
	if route.Protocol == netlink.ProtocolKernel {
		row["protocol"] = "kernel"
	}
	switch route.Type {
	case netlink.RouteUnicast:
		row["type"] = "unicast"
	case netlink.RouteLocal:
		row["type"] = "local"
	case netlink.RouteBroadcast:
		row["type"] = "broadcast"
	default:
		row["type"] = "other"
	}
	return row, nil
}

func meshStartProbe(r runner, tr *tx.Tx) error {
	unit := "spark-mesh-probe-" + tr.RunID
	if err := tr.Journal("mesh_stop_unit", unit+".service"); err != nil {
		return err
	}
	if err := meshGuardCall(r, nil, "start-probe", tr.RunID, tr.RunDir); err != nil {
		return err
	}
	_, err := waitMeshProbeFile(tr.RunDir, "mesh-listening", 10*time.Second)
	return err
}

func waitMeshProbeFile(dir, name string, limit time.Duration) ([]byte, error) {
	deadline := time.Now().Add(limit)
	for time.Now().Before(deadline) {
		if err := commandContext().Err(); err != nil {
			return nil, err
		}
		if _, err := os.Stat(filepath.Join(dir, "mesh-probe-failed")); !errors.Is(err, os.ErrNotExist) {
			break
		}
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err == nil && len(data) > 0 {
			return data, nil
		}
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
		time.Sleep(100 * time.Millisecond)
	}
	return nil, fmt.Errorf("incomplete direct link discovery on this node: %s", name)
}

const meshEtherType = 0x88b5
const meshFrameTag = "SparkMesh1"

// MeshProbe observes authenticated frames on the selected RoCE interfaces
// until the coordinator closes the discovery window.
func MeshProbe(args []string, stderr io.Writer) int {
	if len(args) != 1 || !filepath.IsAbs(args[0]) || !strings.HasPrefix(filepath.Base(args[0]), "run-") ||
		!tx.ValidRunID(strings.TrimPrefix(filepath.Base(args[0]), "run-")) || os.Geteuid() == 0 {
		return requireFail(stderr, "invalid mesh discovery worker context")
	}
	dir := args[0]
	if err := observeMeshPackets(dir); err != nil {
		if writeErr := atomic.Publish(filepath.Join(dir, "mesh-probe-failed"), []byte(err.Error()+"\n"), ""); writeErr != nil {
			err = errors.Join(err, writeErr)
		}
		return requireFail(stderr, err.Error())
	}
	return 0
}

func meshFrameAuth(key, mac []byte) []byte {
	signer := hmac.New(sha256.New, key)
	_, _ = io.WriteString(signer, meshFrameTag)
	_, _ = signer.Write(mac)
	return signer.Sum(nil)
}

func meshFrame(key, mac []byte) []byte {
	frame := []byte{255, 255, 255, 255, 255, 255}
	frame = append(frame, mac...)
	frame = append(frame, byte(meshEtherType>>8), byte(meshEtherType&0xff))
	frame = append(frame, meshFrameTag...)
	return append(frame, meshFrameAuth(key, mac)...)
}

func readMeshFrame(frame, key []byte) (string, bool) {
	if len(frame) < 56 || !bytes.Equal(frame[:6], []byte{255, 255, 255, 255, 255, 255}) ||
		frame[12] != byte(meshEtherType>>8) || frame[13] != byte(meshEtherType&0xff) ||
		string(frame[14:24]) != meshFrameTag || !hmac.Equal(frame[24:56], meshFrameAuth(key, frame[6:12])) {
		return "", false
	}
	return net.HardwareAddr(frame[6:12]).String(), true
}

func observeMeshPackets(dir string) error {
	file := filepath.Join(dir, "mesh-key")
	raw, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	key, err := hex.DecodeString(strings.TrimSpace(string(raw)))
	if err != nil || len(key) != 16 {
		return fmt.Errorf("invalid direct-link discovery key")
	}
	if err := meshUnlink(file); err != nil {
		return err
	}
	stop := filepath.Join(dir, "mesh-stop")
	if _, err := os.Lstat(stop); !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("discovery window already closed or unreadable")
	}
	ports, err := meshRoCEPorts(true)
	if err != nil {
		return err
	}
	type link struct {
		iface string
		addr  *unix.SockaddrLinklayer
		frame []byte
		seen  map[string]bool
	}
	var polling []unix.PollFd
	var links []link
	protocol := uint16(meshEtherType&0xff)<<8 | uint16(meshEtherType>>8)
	for _, name := range slices.Sorted(maps.Keys(ports)) {
		device, err := net.InterfaceByName(name)
		if err != nil || len(device.HardwareAddr) != 6 {
			return fmt.Errorf("invalid live fabric interface %s: %v", name, err)
		}
		fd, err := unix.Socket(unix.AF_PACKET, unix.SOCK_RAW|unix.SOCK_NONBLOCK|unix.SOCK_CLOEXEC, int(protocol))
		if err != nil {
			return err
		}
		defer func() { _ = unix.Close(fd) }()
		if err := unix.Bind(fd, &unix.SockaddrLinklayer{Protocol: protocol, Ifindex: device.Index}); err != nil {
			return err
		}
		destination := &unix.SockaddrLinklayer{Protocol: protocol, Ifindex: device.Index, Halen: 6, Addr: [8]byte{255, 255, 255, 255, 255, 255}}
		polling = append(polling, unix.PollFd{Fd: int32(fd), Events: unix.POLLIN})
		links = append(links, link{iface: name, addr: destination, frame: meshFrame(key, device.HardwareAddr), seen: make(map[string]bool)})
	}
	if err := atomic.Publish(filepath.Join(dir, "mesh-listening"), []byte("{\n"), ""); err != nil {
		return err
	}
	deadline := time.Now().Add(10 * time.Minute)
	var next time.Time
	for time.Now().Before(deadline) {
		if _, err := os.Lstat(stop); err == nil {
			observed := make(map[string][]string)
			for _, link := range links {
				observed[link.iface] = append([]string{}, slices.Sorted(maps.Keys(link.seen))...)
			}
			return meshWriteJSON(filepath.Join(dir, "mesh-observed"), observed)
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		}
		if !time.Now().Before(next) {
			for i, link := range links {
				if err := unix.Sendto(int(polling[i].Fd), link.frame, 0, link.addr); err != nil {
					return err
				}
			}
			next = time.Now().Add(250 * time.Millisecond)
		}
		wait := max(1, int(time.Until(next).Milliseconds()))
		if _, err := unix.Poll(polling, wait); err != nil {
			if errors.Is(err, unix.EINTR) {
				continue
			}
			return err
		}
		for i, fd := range polling {
			if fd.Revents&(unix.POLLERR|unix.POLLHUP|unix.POLLNVAL) != 0 {
				return fmt.Errorf("direct link socket failed on %s", links[i].iface)
			}
			if fd.Revents&unix.POLLIN == 0 {
				continue
			}
			var data [128]byte
			n, address, err := unix.Recvfrom(int(fd.Fd), data[:], 0)
			if errors.Is(err, unix.EAGAIN) || errors.Is(err, unix.EINTR) {
				continue
			}
			if err != nil {
				return err
			}
			if peer, ok := address.(*unix.SockaddrLinklayer); ok && peer.Pkttype != unix.PACKET_OUTGOING {
				if mac, valid := readMeshFrame(data[:n], key); valid {
					links[i].seen[mac] = true
				}
			}
		}
	}
	return fmt.Errorf("coordinator did not close direct-link discovery before deadline")
}

func verifyMeshLinks(rows string, out io.Writer) error {
	hostname, err := os.Hostname()
	if err != nil {
		return err
	}
	links, err := netlink.Links()
	if err != nil {
		return err
	}
	indexes := make(map[string]int32, len(links))
	for _, link := range links {
		indexes[link.Name] = link.Index
	}
	for _, line := range strings.Split(strings.TrimSpace(rows), "\n") {
		row := strings.Split(line, "\t")
		if len(row) != 5 || !validMeshInterface(row[0]) {
			return fmt.Errorf("invalid mesh verification row")
		}
		iface, cidr, peer, ip, mac := row[0], row[1], row[2], row[3], row[4]
		source, srcErr := netip.ParsePrefix(cidr)
		destination, dstErr := netip.ParseAddr(ip)
		wantMAC, macErr := net.ParseMAC(mac)
		if _, err := fabric.ParseRoster(peer + "=1"); err != nil || srcErr != nil || dstErr != nil ||
			!source.Addr().Is4() || !destination.Is4() || macErr != nil {
			return fmt.Errorf("invalid mesh verification identity for %s", iface)
		}
		route, err := netlink.RouteTo(destination, source.Addr())
		if err != nil || route.Output == 0 || route.Output != indexes[iface] || route.ViaGateway || len(route.Nexthops) != 0 {
			return fmt.Errorf("unexpected route from %s to %s over %s: %v", source.Addr(), ip, iface, err)
		}
		if ok, err := doctor.PingInterface(iface, destination, 2*time.Second); err != nil || !ok {
			return fmt.Errorf("no echo reply from %s over %s: %v", ip, iface, err)
		}
		neighbor, err := netlink.NeighborMAC(indexes[iface], destination)
		if err != nil || !bytes.Equal(neighbor, wantMAC) {
			return fmt.Errorf("neighbor MAC differs on %s for %s: %v", iface, ip, err)
		}
		priv, _ := SharedKeyPaths(os.Getenv("HOME"))
		var actual bytes.Buffer
		cfg := sshkit.Config{Host: ip, User: peerUser(), LocalAddress: source.Addr().String(), HostKeyAlias: peer + "-mgmt",
			IgnoreConfig: true, IdentitiesOnly: true, BatchMode: true, StrictHostKeyChecking: "yes",
			ConnectTimeout: 8 * time.Second, ServerAliveInterval: 2 * time.Second, ServerAliveCountMax: 2,
			IdentityFiles: []string{priv}, RemoteCommand: []string{"hostname"}}
		code, err := sshkit.RunWithConfig(cfg, nil, &actual, nil)
		if err != nil || code != 0 || strings.TrimSpace(actual.String()) != peer {
			return fmt.Errorf("unexpected SSH peer at %s: %v", ip, err)
		}
		_, _ = fmt.Fprintf(out, "  %s/%s -> %s/%s verified\n", hostname, iface, peer, ip)
	}
	return nil
}
