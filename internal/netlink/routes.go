package netlink

import (
	"encoding/binary"
	"fmt"
	"net"
	"net/netip"
)

const (
	afinet6       = 10
	rtmNewRoute   = 24
	rtmGetRoute   = 26
	rtmNewNeigh   = 28
	rtmGetNeigh   = 30
	rtmDelAddr    = 21
	nlmFAck       = 4
	nlmFExcl      = 0x200
	nlmFCreate    = 0x400
	rtaDst        = 1
	rtaSrc        = 2
	rtaOIF        = 4
	rtaGateway    = 5
	rtaMultipath  = 9
	rtaPrefSrc    = 7
	rtaTable      = 15
	rtaVia        = 18
	rtaNexthopID  = 30
	rtmGetNexthop = 106
	rtmNewNexthop = 104
	nhaID         = 1
	nhaGroup      = 2
	nhaBlackhole  = 4
	nhaOIF        = 5
	ndaDst        = 1
	ndaLLAddr     = 2
)

const (
	// TableMain is the kernel's main route table.
	TableMain = 254
	// ProtocolKernel identifies routes installed by the kernel itself.
	ProtocolKernel = 2
	// RouteUnicast is a route to another endpoint.
	RouteUnicast = 1
	// RouteLocal is a route to this host.
	RouteLocal = 2
	// RouteBroadcast is a route to a link broadcast address.
	RouteBroadcast = 3
)

// Route contains the routing data used to identify a direct path and to
// reserve destinations already assigned to the management network.
type Route struct {
	Destination     netip.Prefix
	PreferredSource netip.Addr
	Output          int32
	Nexthops        []int32
	ViaGateway      bool
	Table           uint32
	Protocol        uint8
	Type            uint8
	nexthopID       uint32
}

// Routes returns every routing table for the selected IP version.
func Routes(ipv6 bool) ([]Route, error) {
	var header [12]byte
	header[0] = afInet
	if ipv6 {
		header[0] = afinet6
	}
	seq := nextSeq()
	raw, err := exchange(netlinkRoute, buildRequest(rtmGetRoute, seq, header[:]), seq)
	if err != nil {
		return nil, fmt.Errorf("netlink: dump routes: %w", err)
	}
	routes, err := parseRoutes(raw)
	if err != nil {
		return nil, err
	}
	for i, route := range routes {
		if route.nexthopID == 0 || route.Output != 0 {
			continue
		}
		devices, err := nexthopDevices(route.nexthopID, true)
		if err != nil {
			return nil, err
		}
		routes[i].Nexthops = devices
		if len(devices) == 0 {
			// An explicitly blackholed route has no output to protect.
			routes[i].ViaGateway = false
		}
	}
	return routes, nil
}

// RouteTo returns the kernel's route for destination from an explicit
// source address. A zero source asks the kernel to select it.
func RouteTo(destination, source netip.Addr) (Route, error) {
	if !destination.IsValid() || destination.Zone() != "" || source.Zone() != "" ||
		source.IsValid() && source.BitLen() != destination.BitLen() {
		return Route{}, fmt.Errorf("netlink: route lookup requires unscoped addresses of the same family")
	}
	message := make([]byte, 12)
	family, bits := byte(afInet), byte(32)
	if destination.Is6() {
		family, bits = afinet6, 128
	}
	message[0], message[1] = family, bits
	message = append(message, genlAttr(rtaDst, destination.AsSlice())...)
	if source.IsValid() {
		message[2] = bits
		message = append(message, genlAttr(rtaSrc, source.AsSlice())...)
	}
	seq := nextSeq()
	raw, err := exchange(netlinkRoute, buildRequestFlags(rtmGetRoute, nlmFRequest, seq, message), seq)
	if err != nil {
		return Route{}, fmt.Errorf("netlink: route to %s: %w", destination, err)
	}
	routes, err := parseRoutes(raw)
	if err != nil {
		return Route{}, err
	}
	if len(routes) != 1 {
		return Route{}, fmt.Errorf("netlink: unexpected route count to %s: %d", destination, len(routes))
	}
	return routes[0], nil
}

func parseRoutes(raw []byte) ([]Route, error) {
	messages, err := parseMessages(raw)
	if err != nil {
		return nil, err
	}
	routes := make([]Route, 0, len(messages))
	for _, m := range messages {
		if m.typ != rtmNewRoute {
			continue
		}
		if len(m.payload) < 12 {
			return nil, fmt.Errorf("netlink: truncated route")
		}
		destination := netip.IPv4Unspecified()
		switch m.payload[0] {
		case afInet:
		case afinet6:
			destination = netip.IPv6Unspecified()
		default:
			continue
		}
		attrs, err := parseAttrs(m.payload[12:])
		if err != nil {
			return nil, err
		}
		route := Route{Protocol: m.payload[5], Type: m.payload[7], Table: uint32(m.payload[4])}
		for _, a := range attrs {
			switch a.typ {
			case rtaDst:
				if address, ok := netip.AddrFromSlice(a.data); ok && address.BitLen() == destination.BitLen() {
					destination = address
				} else {
					return nil, fmt.Errorf("netlink: invalid route destination")
				}
			case rtaPrefSrc:
				address, ok := netip.AddrFromSlice(a.data)
				if !ok || address.BitLen() != destination.BitLen() {
					return nil, fmt.Errorf("netlink: invalid preferred route source")
				}
				route.PreferredSource = address
			case rtaOIF, rtaTable:
				if len(a.data) != 4 {
					return nil, fmt.Errorf("netlink: malformed route attribute %d", a.typ)
				}
				value := binary.LittleEndian.Uint32(a.data)
				if a.typ == rtaOIF {
					route.Output = int32(value)
				} else {
					route.Table = value
				}
			case rtaNexthopID:
				if len(a.data) != 4 {
					return nil, fmt.Errorf("netlink: malformed route nexthop ID")
				}
				route.nexthopID = binary.LittleEndian.Uint32(a.data)
				route.ViaGateway = true
			case rtaGateway, rtaVia:
				route.ViaGateway = true
			case rtaMultipath:
				for hops := a.data; len(hops) > 0; {
					if len(hops) < 8 {
						return nil, fmt.Errorf("netlink: truncated route nexthop")
					}
					size := int(binary.LittleEndian.Uint16(hops))
					if size < 8 || align4(size) > len(hops) {
						return nil, fmt.Errorf("netlink: invalid route nexthop length")
					}
					route.Nexthops = append(route.Nexthops, int32(binary.LittleEndian.Uint32(hops[4:])))
					hops = hops[align4(size):]
				}
			}
		}
		route.Destination = netip.PrefixFrom(destination, int(m.payload[1]))
		if !route.Destination.IsValid() {
			return nil, fmt.Errorf("netlink: invalid route prefix length")
		}
		routes = append(routes, route)
	}
	return routes, nil
}

func nexthopDevices(id uint32, allowGroup bool) ([]int32, error) {
	var header [8]byte // struct nhmsg, wildcard family
	message := append(header[:], genlAttr(nhaID, binary.LittleEndian.AppendUint32(nil, id))...)
	seq := nextSeq()
	raw, err := exchange(netlinkRoute, buildRequestFlags(rtmGetNexthop, nlmFRequest, seq, message), seq)
	if err != nil {
		return nil, fmt.Errorf("netlink: read route nexthop %d: %w", id, err)
	}
	messages, err := parseMessages(raw)
	if err != nil {
		return nil, err
	}
	if len(messages) != 1 || messages[0].typ != rtmNewNexthop || len(messages[0].payload) < 8 {
		return nil, fmt.Errorf("netlink: invalid route nexthop %d", id)
	}
	attrs, err := parseAttrs(messages[0].payload[8:])
	if err != nil {
		return nil, err
	}
	for _, a := range attrs {
		switch a.typ {
		case nhaBlackhole:
			return nil, nil
		case nhaOIF:
			if len(a.data) == 4 && binary.LittleEndian.Uint32(a.data) != 0 {
				return []int32{int32(binary.LittleEndian.Uint32(a.data))}, nil
			}
		case nhaGroup:
			if !allowGroup || len(a.data) == 0 || len(a.data)%8 != 0 {
				return nil, fmt.Errorf("netlink: invalid nexthop group %d", id)
			}
			var devices []int32
			for group := a.data; len(group) > 0; group = group[8:] {
				child, err := nexthopDevices(binary.LittleEndian.Uint32(group), false)
				if err != nil {
					return nil, err
				}
				devices = append(devices, child...)
			}
			return devices, nil
		}
	}
	return nil, fmt.Errorf("netlink: missing output interface for route nexthop %d", id)
}

// NeighborMAC returns the IPv4 neighbor's link-layer address on ifindex.
func NeighborMAC(ifindex int32, address netip.Addr) (net.HardwareAddr, error) {
	if ifindex <= 0 || !address.Is4() {
		return nil, fmt.Errorf("netlink: invalid IPv4 neighbor query")
	}
	var header [12]byte
	header[0] = afInet
	seq := nextSeq()
	raw, err := exchange(netlinkRoute, buildRequest(rtmGetNeigh, seq, header[:]), seq)
	if err != nil {
		return nil, fmt.Errorf("netlink: query neighbor %s: %w", address, err)
	}
	messages, err := parseMessages(raw)
	if err != nil {
		return nil, err
	}
	for _, m := range messages {
		if m.typ != rtmNewNeigh || len(m.payload) < 12 || m.payload[0] != afInet || int32(binary.LittleEndian.Uint32(m.payload[4:])) != ifindex {
			continue
		}
		attrs, err := parseAttrs(m.payload[12:])
		if err != nil {
			return nil, err
		}
		var ip netip.Addr
		var mac net.HardwareAddr
		for _, a := range attrs {
			switch a.typ {
			case ndaDst:
				ip, _ = netip.AddrFromSlice(a.data)
			case ndaLLAddr:
				mac = a.data
			}
		}
		if ip == address && len(mac) == 6 {
			return mac, nil
		}
	}
	return nil, fmt.Errorf("netlink: neighbor %s is missing on interface %d", address, ifindex)
}

// SetLinkUp changes only the IFF_UP flag on an interface.
func SetLinkUp(index int32, up bool) error {
	return setLink(index, 1, up, nil)
}

// SetMTU changes the interface MTU.
func SetMTU(index int32, mtu int) error {
	if mtu <= 0 || mtu > 65535 {
		return fmt.Errorf("netlink: invalid MTU %d", mtu)
	}
	return setLink(index, 0, false, genlAttr(iflaMTU, binary.LittleEndian.AppendUint32(nil, uint32(mtu))))
}

func setLink(index int32, mask uint32, up bool, attrs []byte) error {
	if index <= 0 {
		return fmt.Errorf("netlink: invalid interface %d", index)
	}
	message := make([]byte, 16)
	binary.LittleEndian.PutUint32(message[4:], uint32(index))
	if up {
		binary.LittleEndian.PutUint32(message[8:], mask)
	}
	binary.LittleEndian.PutUint32(message[12:], mask)
	if err := routeMutation(rtmNewLink, 0, append(message, attrs...)); err != nil {
		return fmt.Errorf("netlink: change interface %d: %w", index, err)
	}
	return nil
}

// ChangeAddress adds or deletes an exact global IPv4 interface address.
func ChangeAddress(index int32, prefix netip.Prefix, add bool) error {
	if index <= 0 || !prefix.IsValid() || !prefix.Addr().Is4() {
		return fmt.Errorf("netlink: invalid interface address %s on %d", prefix, index)
	}
	message := make([]byte, 8)
	message[0], message[1] = afInet, byte(prefix.Bits())
	binary.LittleEndian.PutUint32(message[4:], uint32(index))
	message = append(message, genlAttr(ifaLocal, prefix.Addr().AsSlice())...)
	message = append(message, genlAttr(ifaAddress, prefix.Addr().AsSlice())...)
	kind, flags := uint16(rtmDelAddr), uint16(0)
	if add {
		kind, flags = rtmNewAddr, nlmFCreate|nlmFExcl
	}
	if err := routeMutation(kind, flags, message); err != nil {
		return fmt.Errorf("netlink: change address %s on %d: %w", prefix, index, err)
	}
	return nil
}

func routeMutation(kind, flags uint16, payload []byte) error {
	seq := nextSeq()
	_, err := exchange(netlinkRoute, buildRequestFlags(kind, flags|nlmFRequest|nlmFAck, seq, payload), seq)
	return err
}
