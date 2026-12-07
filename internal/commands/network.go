package commands

import (
	"encoding/json"
	"fmt"
	"io"
	"net/netip"
	"os"

	"github.com/beardedeagle/dgx/internal/netlink"
)

type networkDevice struct {
	netlink.Link
	addresses []netlink.Addr
}

func networkDevices(r runner, ipv6 bool) ([]networkDevice, error) {
	links, err := r.networkLinks()
	if err != nil {
		return nil, err
	}
	addresses, err := r.networkAddresses(ipv6)
	if err != nil {
		return nil, err
	}
	byIndex := make(map[int32]int, len(links))
	devices := make([]networkDevice, len(links))
	for i, link := range links {
		byIndex[link.Index] = i
		devices[i].Link = link
	}
	for _, addr := range addresses {
		i, ok := byIndex[addr.Index]
		if !ok {
			return nil, fmt.Errorf("address on unknown interface %d", addr.Index)
		}
		devices[i].addresses = append(devices[i].addresses, addr)
	}
	return devices, nil
}

func globalIPv4(devices []networkDevice, iface string) (netip.Prefix, error) {
	for _, device := range devices {
		if device.Name != iface {
			continue
		}
		for _, addr := range device.addresses {
			if addr.Scope == netlink.ScopeUniverse && addr.IPv4 != "" {
				return netip.ParsePrefix(fmt.Sprintf("%s/%d", addr.IPv4, addr.PrefixLen))
			}
		}
		break
	}
	return netip.Prefix{}, fmt.Errorf("no global IPv4 address on %s", iface)
}

type ipv4Address struct {
	Local     string `json:"local"`
	PrefixLen int    `json:"prefixlen"`
	Scope     string `json:"scope,omitempty"`
}

type ipv4InventoryDevice struct {
	Name      string        `json:"ifname"`
	MAC       string        `json:"-"`
	Addresses []ipv4Address `json:"addr_info"`
}

func ipv4Inventory(r runner) ([]ipv4InventoryDevice, error) {
	devices, err := networkDevices(r, false)
	if err != nil {
		return nil, err
	}
	result := make([]ipv4InventoryDevice, 0, len(devices))
	for _, device := range devices {
		row := ipv4InventoryDevice{Name: device.Name, MAC: device.MAC}
		for _, addr := range device.addresses {
			scope := ""
			if addr.Scope == netlink.ScopeUniverse {
				scope = "global"
			}
			row.Addresses = append(row.Addresses, ipv4Address{addr.IPv4, int(addr.PrefixLen), scope})
		}
		result = append(result, row)
	}
	return result, nil
}

// ExistingInventory reports the peer connection and active fabric interfaces
// for planning adoption of an existing network.
func ExistingInventory(stdout, stderr io.Writer) int {
	data, err := captureExistingInventory(realRunner{}, os.Getenv("SSH_CONNECTION"))
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	if _, err := stdout.Write(data); err != nil {
		return requireFail(stderr, err.Error())
	}
	return 0
}

func networkInventoryJSON(r runner) ([]byte, error) {
	inventory, err := ipv4Inventory(r)
	if err != nil {
		return nil, err
	}
	return json.Marshal(inventory)
}

func routeOutput(r runner, destination, source netip.Addr) (netlink.Route, string, error) {
	route, err := netlink.RouteTo(destination, source)
	if err != nil {
		return netlink.Route{}, "", err
	}
	links, err := r.networkLinks()
	if err != nil {
		return netlink.Route{}, "", err
	}
	for _, link := range links {
		if link.Index == route.Output {
			return route, link.Name, nil
		}
	}
	return route, "", fmt.Errorf("route to %s has no known output interface", destination)
}

func requireDirectRoute(r runner, destination, source netip.Addr, iface string) error {
	route, output, err := routeOutput(r, destination, source)
	if err != nil {
		return err
	}
	if output != iface || route.Type != netlink.RouteUnicast || route.ViaGateway {
		return fmt.Errorf("no direct route from %s to %s on %s", source, destination, iface)
	}
	return nil
}
