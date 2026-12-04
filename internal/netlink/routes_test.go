package netlink

import (
	"encoding/binary"
	"net/netip"
	"slices"
	"testing"
)

func TestRoutesPreserveMultipathAndExtendedTable(t *testing.T) {
	header := make([]byte, 12)
	header[0], header[1], header[5], header[7] = afInet, 24, ProtocolKernel, RouteUnicast
	payload := append(header, genlAttr(rtaDst, []byte{192, 0, 2, 0})...)
	payload = append(payload, genlAttr(rtaTable, binary.LittleEndian.AppendUint32(nil, 1200))...)
	hops := make([]byte, 16)
	for n, index := range []uint32{7, 19} {
		binary.LittleEndian.PutUint16(hops[n*8:], 8)
		binary.LittleEndian.PutUint32(hops[n*8+4:], index)
	}
	payload = append(payload, genlAttr(rtaMultipath, hops)...)
	routes, err := parseRoutes(buildRequest(rtmNewRoute, 1, payload))
	if err != nil || len(routes) != 1 {
		t.Fatalf("parse routes = %v, %v", routes, err)
	}
	route := routes[0]
	if route.Destination != netip.MustParsePrefix("192.0.2.0/24") || route.Table != 1200 || route.Protocol != ProtocolKernel ||
		route.Type != RouteUnicast || !slices.Equal(route.Nexthops, []int32{7, 19}) {
		t.Fatalf("route = %+v", route)
	}
	malformed := append(header, genlAttr(rtaMultipath, []byte{100, 0, 0, 0, 0, 0, 0, 0})...)
	if _, err := parseRoutes(buildRequest(rtmNewRoute, 1, malformed)); err == nil {
		t.Fatal("accepted a truncated route nexthop")
	}
}

func TestParseRouteLookupPreservesSource(t *testing.T) {
	header := make([]byte, 12)
	header[0], header[1], header[7] = afInet, 32, RouteUnicast
	payload := append(header, genlAttr(rtaDst, []byte{192, 0, 2, 2})...)
	payload = append(payload, genlAttr(rtaPrefSrc, []byte{192, 0, 2, 1})...)
	payload = append(payload, genlAttr(rtaOIF, binary.LittleEndian.AppendUint32(nil, 3))...)
	routes, err := parseRoutes(buildRequest(rtmNewRoute, 1, payload))
	if err != nil || len(routes) != 1 || routes[0].PreferredSource != netip.MustParseAddr("192.0.2.1") ||
		routes[0].Output != 3 || routes[0].ViaGateway {
		t.Fatalf("parse direct route lookup = %v, %v", routes, err)
	}
}
