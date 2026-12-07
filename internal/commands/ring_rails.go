package commands

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/netip"
	"slices"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
	sshkit "github.com/beardedeagle/dgx/internal/ssh"
)

func verifyRingRails(r runner, home, head, hosts string, topology fabric.DirectTopology, order []string) error {
	layout := stateValue(home, "fabric_layout")
	repair := func(reason string) error { return topologyRepair(layout, reason) }
	if len(order) == 0 || order[0] != head || len(order) != len(topology.Rails) {
		return repair("the rank order does not cover the recorded ring")
	}
	key, _ := SharedKeyPaths(home)
	base, err := sshkit.BaseArgs(key, r.fileExists(key))
	if err != nil {
		return repair(fmt.Sprintf("the ring probe cannot prepare SSH: %v", err))
	}
	seen := make(map[string]bool, len(order))
	for _, node := range order {
		rails := topology.Rails[node]
		if len(rails) == 0 || seen[node] {
			return repair(fmt.Sprintf("the rank order does not match the recorded rails on %s", node))
		}
		seen[node] = true
		run := func(args ...string) (string, error) {
			if err := commandContext().Err(); err != nil {
				return "", err
			}
			var output string
			var code int
			var err error
			if node == head {
				output, _, code, err = r.localRun(args[0], args[1:], nil, nil)
			} else {
				var buf bytes.Buffer
				code, err = sshRun(append(base, peerUser()+"@"+node+"-mgmt", shellJoinWords(args)), nil, &buf, io.Discard)
				output = buf.String()
			}
			if err != nil {
				return "", fmt.Errorf("%s on %s: %w", args[0], node, err)
			}
			if code != 0 {
				return "", fmt.Errorf("%s on %s exited %d", args[0], node, code)
			}
			return output, nil
		}
		nodeHosts := hosts
		if node != head {
			nodeHosts, err = run("cat", "/etc/hosts")
			if err != nil {
				return repair(fmt.Sprintf("managed hosts on %s could not be read: %v", node, err))
			}
		}
		output, err := run("ip", "-j", "-4", "addr", "show")
		if err != nil {
			return repair(fmt.Sprintf("the rail addresses on %s could not be read: %v", node, err))
		}
		var devices []ipv4InventoryDevice
		if err := json.Unmarshal([]byte(output), &devices); err != nil {
			return repair(fmt.Sprintf("%s returned an invalid IPv4 interface inventory", node))
		}
		managedHosts := fabric.ManagedHostsRegion(nodeHosts)
		for _, rail := range rails {
			if err := verifyRingRail(run, devices, managedHosts, rail); err != nil {
				return repair(fmt.Sprintf("the recorded rail %s/%s to %s failed verification: %v", node, rail.Interface, rail.Peer, err))
			}
		}
	}
	return nil
}

func verifyRingRail(run func(...string) (string, error), devices []ipv4InventoryDevice, managedHosts []string, rail fabric.DirectRail) error {
	var source netip.Prefix
	for _, device := range devices {
		if device.Name != rail.Interface {
			continue
		}
		if source.IsValid() || len(device.Addresses) != 1 {
			return fmt.Errorf("expected one IPv4 address on the interface")
		}
		addr := device.Addresses[0]
		ip, err := netip.ParseAddr(addr.Local)
		if err != nil || !ip.Is4() || ip.IsUnspecified() || ip.IsLoopback() || ip.IsMulticast() || addr.PrefixLen < 1 || addr.PrefixLen > 31 {
			return fmt.Errorf("the interface IPv4 address or prefix is invalid")
		}
		source = netip.PrefixFrom(ip, addr.PrefixLen)
	}
	if !source.IsValid() {
		return fmt.Errorf("the interface is missing from the IPv4 inventory")
	}
	var destination netip.Addr
	aliasPrefix := rail.Peer + "-cx"
	for _, line := range managedHosts {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		index, matches := strings.CutPrefix(fields[1], aliasPrefix)
		if !matches || !isAllDigits(index) {
			continue
		}
		ip, err := netip.ParseAddr(fields[0])
		if err != nil || !source.Contains(ip) || ip == source.Addr() {
			continue
		}
		if destination.IsValid() {
			return fmt.Errorf("multiple managed peer aliases match subnet %s", source.Masked())
		}
		destination = ip
	}
	if !destination.IsValid() {
		return fmt.Errorf("no managed peer alias matches subnet %s", source.Masked())
	}

	// Match the network path before sending any traffic to the alias.
	ip := destination.String()
	output, err := run("ip", "-j", "-4", "route", "get", ip, "from", source.Addr().String())
	if err != nil {
		return err
	}
	var routes []struct {
		Dst     string            `json:"dst"`
		Dev     string            `json:"dev"`
		Gateway string            `json:"gateway"`
		Via     json.RawMessage   `json:"via"`
		Hops    []json.RawMessage `json:"nexthops"`
	}
	if err := json.Unmarshal([]byte(output), &routes); err != nil {
		return fmt.Errorf("invalid route lookup for %s", ip)
	}
	if len(routes) != 1 || routes[0].Dst != ip || routes[0].Dev != rail.Interface || routes[0].Gateway != "" || len(routes[0].Via) != 0 || len(routes[0].Hops) != 0 {
		return fmt.Errorf("no direct route to %s on the interface", ip)
	}
	if _, err := run("ping", "-4", "-n", "-I", rail.Interface, "-c", "1", "-w", "3", ip); err != nil {
		return fmt.Errorf("no echo reply from %s on the interface: %w", ip, err)
	}
	output, err = run("ip", "-j", "-4", "neigh", "show", "to", ip)
	if err != nil {
		return err
	}
	var neighbors []struct {
		Dst   string   `json:"dst"`
		Dev   string   `json:"dev"`
		MAC   string   `json:"lladdr"`
		State []string `json:"state"`
	}
	if err := json.Unmarshal([]byte(output), &neighbors); err != nil {
		return fmt.Errorf("invalid neighbor lookup for %s", ip)
	}
	for _, neighbor := range neighbors {
		if neighbor.Dst == ip && neighbor.Dev == rail.Interface && strings.EqualFold(neighbor.MAC, rail.PeerMAC) &&
			len(neighbor.State) != 0 && !slices.Contains(neighbor.State, "FAILED") && !slices.Contains(neighbor.State, "INCOMPLETE") {
			return nil
		}
	}
	return fmt.Errorf("neighbor MAC for %s does not match the recorded %s on the interface", ip, rail.PeerMAC)
}
