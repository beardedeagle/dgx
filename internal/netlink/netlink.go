// Package netlink replaces three external commands the original
// implementation shells out to — `ip`, `ethtool`, and `ibdev2netdev` (plus
// the `sort` pipeline feeding detect_ifaces) — with raw syscalls: rtnetlink
// for addresses, SIOCETHTOOL ioctls plus the ethtool generic-netlink family
// for ethtool data, and /sys reads for the ibdev2netdev mapping. The goal is
// that commands/doctor.go can drop its external-command probes with no
// change in printed output.
//
// Nothing in this package is wired into commands yet; the callers still use
// the CLI text parsers (doctor.ParseEthtool*, fabric.ParseIdev2Netdev). The
// wiring notes and parity gaps are documented per function.
//
// Wire constants and syscall trap numbers are anchored to the DGX Spark
// (linux kernel 7.0.0-1025-nvidia) under /usr/include/linux and captured
// traffic; each constant cites its evidence. Corrections to the draft brief
// that the probes settled:
//
//   - Driver info is ETHTOOL_GDRVINFO = 3 (struct ethtool_drvinfo), not
//     "GSET_INFO = 37" — 37 is ETHTOOL_GSSET_INFO (string set info).
//   - SIOCETHTOOL is 0x8946 (linux/sockios.h), not 0x89EC.
//   - Rings are ETHTOOL_GRINGPARAM = 0x10, not 29/31.
//   - Speed is not in ETHTOOL_GLINKSETTINGS (stays 0 on this driver); it is
//     ETHTOOL_MSG_LINKMODES_GET's ETHTOOL_A_LINKMODES_SPEED attr.
//   - Offloads have no byte-exact raw equivalent: ETHTOOL_GFEATURES is a
//     stub on this kernel (garbage return blocks), and ETHTOOL_MSG_FEATURES_GET
//     returns a legacy/modern mixed feature index space that only ethtool's
//     userspace alias table renders as `ethtool -k` text. Offloads reports
//     that as an error instead of an invented count.
package netlink

import (
	"encoding/binary"
	"errors"
	"fmt"
	"net/netip"
	"runtime"
	"sync/atomic"
	"syscall"
	"unsafe"
)

// ErrUnsupported is returned for runtime operations on a non-Linux host.
// Parsing and formatting helpers are platform-independent and fully tested
// on any host; only the socket exchanges are Linux-only.
var ErrUnsupported = errors.New("netlink: raw netlink requires Linux")

// Linux netlink protocol constants. One-word evidence is cited per group;
// all group values were read from the headers on sync-spark-1.
const (
	afNetlink      = 16 // AF_NETLINK, linux/socket.h
	netlinkRoute   = 0  // NETLINK_ROUTE
	netlinkGeneric = 16 // NETLINK_GENERIC, linux/netlink.h
	sockRaw        = 1  // SOCK_RAW

	nlmsgDone  = 3 // NLMSG_DONE, linux/netlink.h
	nlmsgError = 2 // NLMSG_ERROR

	nlmFRequest = 0x001 // NLM_F_REQUEST
	nlmFMulti   = 0x002 // NLM_F_MULTI (multipart reply in progress)
	nlmFDump    = nlmFRoot | nlmFMatch
	nlmFRoot    = 0x100 // NLM_F_ROOT
	nlmFMatch   = 0x200 // NLM_F_MATCH
)

// rtnetlink message types (linux/rtnetlink.h).
const (
	rtmNewLink = 16 // RTM_NEWLINK
	rtmGetLink = 18 // RTM_GETLINK
	rtmNewAddr = 20 // RTM_NEWADDR
	rtmGetAddr = 22 // RTM_GETADDR
)

// rtnetlink address families (linux/in.h).
const (
	afInet   = 2 // AF_INET (IPv4)
	afUnspec = 0 // AF_UNSPEC: dump all families
)

// ifinfomsg/ifaddrmsg and attribute types (linux/if_link.h, linux/if_addr.h).
const (
	iflaAddress   = 1  // IFLA_ADDRESS (MAC, 6 bytes)
	iflaIfname    = 3  // IFLA_IFNAME (string)
	iflaOperstate = 16 // IFLA_OPERSTATE (1 byte, IF_OPER_* below)
	iflaLinkInfo  = 18 // IFLA_LINKINFO (nested, holds IFLA_INFO_KIND)
	iflaInfoKind  = 1  // IFLA_INFO_KIND inside IFLA_LINKINFO (string)

	ifaAddress = 1 // IFA_ADDRESS (deprecated prefix attr, IPv4)
	ifaLocal   = 2 // IFA_LOCAL (interface address, IPv4)
)

// Link operstate values (IF_OPER_* in linux/if.h, the enum the kernel
// fills IFLA_OPERSTATE from: UNKNOWN=0, NOTPRESENT=1, DOWN=2,
// LOWERLAYERDOWN=3, TESTING=4, DORMANT=5, UP=6 — verified on
// sync-spark-1: the UP enp1s0f0np0 link carries 6, and `ip -j` shows
// operstate UP. This differs from the net/if.h internal ordering).
const (
	IfOperUnknown        byte = 0
	IfOperNotPresent     byte = 1
	IfOperDown           byte = 2
	IfOperLowerLayerDown byte = 3
	IfOperTesting        byte = 4
	IfOperDormant        byte = 5
	IfOperUp             byte = 6
)

// Scope values (RT_SCOPE_* in linux/rtnetlink.h) for Addr.Scope.
const (
	ScopeUniverse byte = 0
	ScopeHost     byte = 254
)

// Link is one RTM_GETLINK reply: the interface identity and state fields
// doctor wiring needs. Kind is the IFLA_INFO_KIND string ("" when the
// driver publishes no LINKINFO, e.g. plain mlx5 netdevs).
type Link struct {
	Index     int32
	Name      string
	OperState byte
	Kind      string
}

// Addr is one RTM_GETADDR reply for an AF_INET address: the interface
// index, the IFA_LOCAL value (IFA_ADDRESS when no IFA_LOCAL exists, e.g.
// point-to-point), and the fixed ifaddrmsg fields.
type Addr struct {
	Index     int32
	PrefixLen byte
	Scope     byte
	IPv4      string
}

// seqCounter stamps requests so replies (and multipart DONE) can be
// attributed. Kernel copies the request seq into every reply.
var seqCounter atomic.Uint32

func nextSeq() uint32 { return seqCounter.Add(1) }

// traps holds the bind/sendto/recvfrom syscall numbers for Linux kernel
// syscall tables that differ per architecture (they are compile-time
// constants in the real kernel headers, resolved here by GOARCH).
func traps() (bindTrap, sendTrap, recvTrap uintptr, err error) {
	switch runtime.GOARCH {
	case "amd64":
		return 49, 44, 45, nil
	case "arm64":
		return 200, 206, 207, nil
	default:
		return 0, 0, 0, fmt.Errorf("netlink: unsupported architecture %q", runtime.GOARCH)
	}
}

// sockaddr_nl is {nl_family(2), nl_pad(2), nl_pid(4), nl_groups(4)} = 16
// bytes (linux/netlink.h). pid 0 lets the kernel assign a port ID on bind
// and addresses the kernel itself on send; replies come back to the bound
// port ID regardless of the pid stamped in our request header.
func sockaddrNl(pid uint32) [16]byte {
	var a [16]byte
	binary.LittleEndian.PutUint16(a[0:], afNetlink)
	binary.LittleEndian.PutUint32(a[4:], pid)
	return a
}

func align4(n int) int { return (n + 3) &^ 3 }

// buildRequest stamps the nlmsghdr for one request. The pid is left 0:
// the kernel addresses replies to the bound port ID, and captured probes
// confirm it answers pid-0 requests (see test fixtures). Payloads are
// always 4-aligned, so nlmsg_len needs no trailing padding.
func buildRequest(msgType uint16, seq uint32, payload []byte) []byte {
	hdrLen := 16
	b := make([]byte, align4(hdrLen+len(payload)))
	binary.LittleEndian.PutUint32(b[0:], uint32(hdrLen+len(payload)))
	binary.LittleEndian.PutUint16(b[4:], msgType)
	binary.LittleEndian.PutUint16(b[6:], nlmFDump|nlmFRequest)
	binary.LittleEndian.PutUint32(b[8:], seq)
	copy(b[hdrLen:], payload)
	return b
}

// buildGetLinkRequest is an RTM_GETLINK dump (family AF_UNSPEC, index 0,
// dump-all). The request payload ifinfomsg is 16 bytes (linux/rtnetlink.h).
func buildGetLinkRequest(seq uint32) []byte {
	var ifinfomsg [16]byte // family 0, all wildcards
	return buildRequest(rtmGetLink, seq, ifinfomsg[:])
}

// buildGetAddrRequest is an RTM_GETADDR dump for all families; the caller
// filters AF_INET. The request payload ifaddrmsg is 8 bytes.
func buildGetAddrRequest(seq uint32) []byte {
	var ifaddrmsg [8]byte // family 0 (AF_UNSPEC), all wildcards
	return buildRequest(rtmGetAddr, seq, ifaddrmsg[:])
}

// message is one parsed nlmsghdr with its raw bytes kept so dump callers
// can concatenate multi-datagram replies without re-encoding.
type message struct {
	typ     uint16
	flags   uint16
	seq     uint32
	raw     []byte
	payload []byte
}

// parseMessages walks a datagram buffer by NLMSG_ALIGN boundaries. Any
// truncation or impossible length is an error: silently accepting half a
// kernel message would under-report interfaces.
func parseMessages(buf []byte) ([]message, error) {
	var msgs []message
	for off := 0; off < len(buf); {
		if len(buf)-off < 16 {
			return nil, fmt.Errorf("netlink: truncated nlmsghdr at offset %d", off)
		}
		ln := binary.LittleEndian.Uint32(buf[off:])
		if ln < 16 || int(ln) > len(buf)-off {
			return nil, fmt.Errorf("netlink: bad nlmsg_len %d at offset %d", ln, off)
		}
		m := message{
			typ:   binary.LittleEndian.Uint16(buf[off+4:]),
			flags: binary.LittleEndian.Uint16(buf[off+6:]),
			seq:   binary.LittleEndian.Uint32(buf[off+8:]),
			raw:   buf[off : off+int(ln)],
		}
		m.payload = buf[off+16 : off+int(ln)]
		msgs = append(msgs, m)
		off += align4(int(ln))
	}
	return msgs, nil
}

// nlmsgErr extracts the kernel errno from an NLMSG_ERROR payload
// (struct nlmsgerr: negative errno int32 followed by the acked header).
// A zero code is an ACK, not an error: callers that never ask for one
// still tolerate it.
func nlmsgErr(m message) (errno syscall.Errno, ack bool) {
	if len(m.payload) < 4 {
		return syscall.Errno(0), false
	}
	code := int32(binary.LittleEndian.Uint32(m.payload))
	if code == 0 {
		return 0, true
	}
	if code < 0 {
		return syscall.Errno(-code), false
	}
	return syscall.Errno(code), false
}

// exchange sends one request on the given netlink port and collects raw
// reply messages until the single reply arrives (non-multipart GETs,
// e.g. generic-netlink) or the multipart DONE with our seq. It is the only
// socket-touching function; everything above it parses bytes.
func exchange(port uint32, req []byte, seq uint32) ([]byte, error) {
	if runtime.GOOS != "linux" {
		return nil, ErrUnsupported
	}
	bindTrap, sendTrap, recvTrap, err := traps()
	if err != nil {
		return nil, err
	}
	fd, err := syscall.Socket(afNetlink, sockRaw, int(port))
	if err != nil {
		return nil, fmt.Errorf("netlink: open socket: %w", err)
	}
	defer func() { _ = syscall.Close(fd) }()

	do := func(trap, a1, a2, a3, a4, a5, a6 uintptr) (uintptr, error) {
		r1, _, errno := syscall.Syscall6(trap, a1, a2, a3, a4, a5, a6)
		if errno != 0 {
			return 0, errno
		}
		return r1, nil
	}
	bindAddr := sockaddrNl(0)
	if _, err := do(bindTrap, uintptr(fd), uintptr(unsafe.Pointer(&bindAddr[0])), 16, 0, 0, 0); err != nil {
		return nil, fmt.Errorf("netlink: bind: %w", err)
	}
	kernelAddr := sockaddrNl(0)
	if _, err := do(sendTrap, uintptr(fd), uintptr(unsafe.Pointer(&req[0])), uintptr(len(req)),
		uintptr(unsafe.Pointer(&kernelAddr[0])), 16, 0); err != nil {
		return nil, fmt.Errorf("netlink: send: %w", err)
	}
	var out []byte
	total := 0
	for {
		buf := make([]byte, 1<<20) // generous: whole GETADDR dumps fit easily
		n, err := do(recvTrap, uintptr(fd), uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)), 0, 0, 0)
		if err != nil {
			return nil, fmt.Errorf("netlink: recv: %w", err)
		}
		total += int(n)
		if total > 64<<20 {
			return nil, errors.New("netlink: reply exceeds 64 MiB")
		}
		msgs, err := parseMessages(buf[:n])
		if err != nil {
			return nil, err
		}
		done := false
		for _, m := range msgs {
			if m.seq != seq {
				continue // not ours (should not happen on a dedicated port)
			}
			switch m.typ {
			case nlmsgDone:
				done = true
			case nlmsgError:
				errno, ack := nlmsgErr(m)
				if ack {
					continue
				}
				return nil, fmt.Errorf("netlink: kernel error %v", errno)
			default:
				out = append(out, m.raw...)
				if m.flags&nlmFMulti == 0 {
					done = true // single-response GET: no DONE follows
				}
			}
		}
		if done {
			return out, nil
		}
	}
}

// attr is one parsed rtattr: type plus the length-4 payload bytes.
type attr struct {
	typ  uint16
	data []byte
}

// parseAttrs walks a length-prefixed attribute area (NLA_ALIGN stride).
// Both the outer walker and the nested LINKINFO descent share it.
func parseAttrs(b []byte) ([]attr, error) {
	var out []attr
	for off := 0; off < len(b); {
		if len(b)-off < 4 {
			return nil, fmt.Errorf("netlink: truncated rtattr header at offset %d", off)
		}
		ln := int(binary.LittleEndian.Uint16(b[off:]))
		if ln < 4 || ln > len(b)-off {
			return nil, fmt.Errorf("netlink: bad rtattr len %d at offset %d", ln, off)
		}
		out = append(out, attr{typ: binary.LittleEndian.Uint16(b[off+2:]), data: b[off+4 : off+ln]})
		off += align4(ln)
	}
	return out, nil
}

// cstring trims a NUL-terminated kernel string (IFLA_IFNAME, INFO_KIND).
func cstring(b []byte) string {
	for i := range b {
		if b[i] == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}

// rtattrString returns the string value of the first attribute of type t,
// or "" when absent. Malformed attribute areas error.
func rtattrString(attrs []attr, t uint16) (string, error) {
	for _, a := range attrs {
		if a.typ == t {
			return cstring(a.data), nil
		}
	}
	return "", nil
}

// parseLink parses one RTM_NEWLINK payload (ifinfomsg + rtattrs).
func parseLink(payload []byte) (Link, error) {
	if len(payload) < 16 {
		return Link{}, fmt.Errorf("netlink: truncated ifinfomsg (%d bytes)", len(payload))
	}
	link := Link{Index: int32(binary.LittleEndian.Uint32(payload[4:]))}
	attrs, err := parseAttrs(payload[16:])
	if err != nil {
		return Link{}, err
	}
	for _, a := range attrs {
		switch a.typ {
		case iflaIfname:
			link.Name = cstring(a.data)
		case iflaOperstate:
			if len(a.data) >= 1 {
				link.OperState = a.data[0]
			}
		case iflaLinkInfo:
			inner, err := parseAttrs(a.data)
			if err != nil {
				return Link{}, err
			}
			link.Kind, err = rtattrString(inner, iflaInfoKind)
			if err != nil {
				return Link{}, err
			}
		}
	}
	return link, nil
}

// parseLinks extracts every RTM_NEWLINK message from a dump buffer.
// NLMSG_ERROR codes and DONE are handled as in the parser contract.
func parseLinks(buf []byte) ([]Link, error) {
	msgs, err := parseMessages(buf)
	if err != nil {
		return nil, err
	}
	var links []Link
	for _, m := range msgs {
		switch m.typ {
		case rtmNewLink:
			link, err := parseLink(m.payload)
			if err != nil {
				return nil, err
			}
			links = append(links, link)
		case nlmsgDone:
			// dump terminator, no data
		case nlmsgError:
			errno, ack := nlmsgErr(m)
			if !ack {
				return nil, fmt.Errorf("netlink: kernel error %v", errno)
			}
		}
	}
	return links, nil
}

// parseAddr parses one RTM_NEWADDR payload (ifaddrmsg + rtattrs). Only the
// fixed ifaddrmsg prefix field offsets used here (family @0, index @4) are
// load-bearing; prefixlen/scope at @1/@3 are read for completeness. The
// middle-byte layout was verified against linux/if_addr.h and captured
// kernel bytes: {family, prefixlen, flags, scope, index}.
func parseAddr(payload []byte) (Addr, error) {
	if len(payload) < 8 {
		return Addr{}, fmt.Errorf("netlink: truncated ifaddrmsg (%d bytes)", len(payload))
	}
	addr := Addr{
		PrefixLen: payload[1],
		Scope:     payload[3],
		Index:     int32(binary.LittleEndian.Uint32(payload[4:])),
	}
	attrs, err := parseAttrs(payload[8:])
	if err != nil {
		return Addr{}, err
	}
	var local, secondary string
	for _, a := range attrs {
		if len(a.data) != 4 {
			continue
		}
		ip := netip.AddrFrom4([4]byte{a.data[0], a.data[1], a.data[2], a.data[3]}).String()
		switch a.typ {
		case ifaLocal:
			if local == "" {
				local = ip
			}
		case ifaAddress:
			if secondary == "" {
				secondary = ip
			}
		}
	}
	addr.IPv4 = local
	if addr.IPv4 == "" {
		addr.IPv4 = secondary
	}
	return addr, nil
}

// parseAddrs extracts every RTM_NEWADDR message from a dump buffer,
// keeping only AF_INET addresses (the `ip -4` parity filter).
func parseAddrs(buf []byte) ([]Addr, error) {
	msgs, err := parseMessages(buf)
	if err != nil {
		return nil, err
	}
	var addrs []Addr
	for _, m := range msgs {
		switch m.typ {
		case rtmNewAddr:
			if len(m.payload) < 1 || m.payload[0] != afInet {
				continue
			}
			addr, err := parseAddr(m.payload)
			if err != nil {
				return nil, err
			}
			addrs = append(addrs, addr)
		case nlmsgDone:
		case nlmsgError:
			errno, ack := nlmsgErr(m)
			if !ack {
				return nil, fmt.Errorf("netlink: kernel error %v", errno)
			}
		}
	}
	return addrs, nil
}

// dumpLinks runs one RTM_GETLINK dump. Reply order is kernel registration
// order, the same order `ip -j link` prints.
func dumpLinks() ([]Link, error) {
	seq := nextSeq()
	buf, err := exchange(netlinkRoute, buildGetLinkRequest(seq), seq)
	if err != nil {
		return nil, fmt.Errorf("netlink: dump links: %w", err)
	}
	links, err := parseLinks(buf)
	if err != nil {
		return nil, fmt.Errorf("netlink: parse links: %w", err)
	}
	return links, nil
}

// dumpAddrs runs one RTM_GETADDR dump (all families, filtered AF_INET).
func dumpAddrs() ([]Addr, error) {
	seq := nextSeq()
	buf, err := exchange(netlinkRoute, buildGetAddrRequest(seq), seq)
	if err != nil {
		return nil, fmt.Errorf("netlink: dump addresses: %w", err)
	}
	addrs, err := parseAddrs(buf)
	if err != nil {
		return nil, fmt.Errorf("netlink: parse addresses: %w", err)
	}
	return addrs, nil
}

// firstIPv4 returns the first IPv4 address (dump order, which is the order
// `ip -4 -o addr` prints) for ifindex. The boolean is false when the
// interface has no IPv4 address.
func firstIPv4(addrs []Addr, ifindex int32) (string, bool) {
	for _, a := range addrs {
		if a.Index == ifindex && a.IPv4 != "" {
			return a.IPv4, true
		}
	}
	return "", false
}

// Links lists every interface via an RTM_GETLINK dump, in kernel order.
// Intended for wiring that needs operstate/LOWER_UP visibility; doctor's
// address display uses AddressQuery instead.
func Links() ([]Link, error) {
	return dumpLinks()
}

// AddressQuery returns the bare IPv4 address `ip -4 -o addr show dev
// <iface>` prints first (its awk `split($4,a,"/"); print a[1]; exit`
// semantics): the first AF_INET IFA_LOCAL (IFA_ADDRESS if no IFA_LOCAL)
// in kernel dump order, with no scope/secondary filtering — exactly as the
// original implementation extracts it via firstAddr, so callers map its
// error to the same "NONE" display.
//
// Errors name the operation and interface; an unknown interface and an
// interface with no IPv4 address are both errors (never a fake "0.0.0.0"),
// so the caller can fall back to NONE as cmd_doctor does today.
func AddressQuery(iface string) (string, error) {
	links, err := dumpLinks()
	if err != nil {
		return "", fmt.Errorf("netlink: address query %q: %w", iface, err)
	}
	var ifindex int32
	for _, l := range links {
		if l.Name == iface {
			ifindex = l.Index
			break
		}
	}
	if ifindex == 0 {
		return "", fmt.Errorf("netlink: address query %q: no such interface", iface)
	}
	addrs, err := dumpAddrs()
	if err != nil {
		return "", fmt.Errorf("netlink: address query %q: %w", iface, err)
	}
	if v4, ok := firstIPv4(addrs, ifindex); ok {
		return v4, nil
	}
	return "", fmt.Errorf("netlink: address query %q: no IPv4 address", iface)
}
