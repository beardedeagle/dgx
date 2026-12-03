// This file implements the ethtool replacement: the original
// implementation runs `ethtool` (plain, -i, -g, -l, -k) and parses the
// text with doctor.ParseEthtool*. Here each query is a raw syscall and
// returns the same typed shapes the existing parsers produce, so
// commands/doctor.go can swap the probes without display changes.
//
// Split research finding (probed live on sync-spark-1, kernel
// 7.0.0-1025-nvidia, ethtool 6.7): driver info, rings, and channels come
// from SIOCETHTOOL ioctls (ETHTOOL_GDRVINFO/GRINGPARAM/GCHANNELS) and
// match the captured parser fixtures byte-for-byte ("mlx5_core",
// "7.0.0-1025-nvidia", 8192->1024, 20->20). Speed does NOT come from
// ETHTOOL_GLINKSETTINGS — that ioctl leaves speed 0 on this driver (and
// the deprecated ETHTOOL_GSET returns uninitialised memory) — it comes
// from the ethtool generic-netlink family (ETHTOOL_MSG_LINKMODES_GET),
// which returned 200000 Mb/s live. Offloads have no byte-exact raw
// equivalent (see Offloads) and report an error.
package netlink

import (
	"encoding/binary"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"syscall"
	"unsafe"

	"github.com/beardedeagle/dgx/internal/doctor"
)

// ioctl numbers and struct layouts (linux/ethtool.h, linux/sockios.h,
// verified against /usr/include on sync-spark-1).
const (
	siocEthtool = 0x8946 // SIOCETHTOOL, linux/sockios.h

	ethtoolGDrvInfo   = 0x03 // ETHTOOL_GDRVINFO (struct ethtool_drvinfo)
	ethtoolGRingParam = 0x10 // ETHTOOL_GRINGPARAM (struct ethtool_ringparam)
	ethtoolGChannels  = 0x3c // ETHTOOL_GCHANNELS (struct ethtool_channels)

	afInetSocket = 2 // AF_INET for the ioctl socket (any UDP socket works)
	sockDgram    = 2 // SOCK_DGRAM
)

// ethtool generic-netlink family constants (linux/ethtool_netlink.h,
// linux/genetlink.h). Requests use nlmsg_type = the resolved family ID
// with the operation in genlmsghdr.cmd, exactly like the ethtool binary
// (strace-observed). Nests carry NLA_F_NESTED (0x8000), also strace-observed.
const (
	nlaFNested      = 0x8000 // NLA_F_NESTED on nest attribute types
	genlMinID       = 16     // NLMSG_MIN_TYPE (control family)
	ctrlCmdGetFam   = 3      // CTRL_CMD_GETFAMILY
	ctrlAttrFamID   = 1      // CTRL_ATTR_FAMILY_ID (u16)
	ctrlAttrFamName = 2      // CTRL_ATTR_FAMILY_NAME (string)

	ethtoolGenlVersion = 1 // ETHTOOL_GENL_VERSION

	ethtoolMsgLinkmodesGet = 4  // ETHTOOL_MSG_LINKMODES_GET
	ethtoolMsgFeaturesGet  = 11 // ETHTOOL_MSG_FEATURES_GET

	ethAHeader     = 1 // ETHTOOL_A_HEADER (nest: _A_HEADER_*)
	ethAHeaderName = 2 // ETHTOOL_A_HEADER_DEV_NAME

	ethALinkmodesHeader = 1 // ETHTOOL_A_LINKMODES_HEADER (nest)
	ethAFeaturesHeader  = 1 // ETHTOOL_A_FEATURES_HEADER (nest)
	ethALinkmodesSpeed  = 5 // ETHTOOL_A_LINKMODES_SPEED (u32, Mb/s)
)

// ethtool_drvinfo (ETHTOOL_GDRVINFO): cmd, then 32-byte strings. Natural
// Go struct layout matches the C struct exactly (no padding gaps).
type ethDrvInfo struct {
	Cmd         uint32
	Driver      [32]byte
	Version     [32]byte
	FwVersion   [32]byte
	BusInfo     [32]byte
	EromVersion [32]byte
	Reserved2   [12]byte
	NPrivFlags  uint32
	NStats      uint32
	TestinfoLen uint32
	EedumpLen   uint32
	RegdumpLen  uint32
}

// ethtool_ringparam (ETHTOOL_GRINGPARAM).
type ethRingParam struct {
	Cmd               uint32
	RxMaxPending      uint32
	RxMiniMaxPending  uint32
	RxJumboMaxPending uint32
	TxMaxPending      uint32
	RxPending         uint32
	RxMiniPending     uint32
	RxJumboPending    uint32
	TxPending         uint32
}

// ethtool_channels (ETHTOOL_GCHANNELS).
type ethChannels struct {
	Cmd           uint32
	MaxRx         uint32
	MaxTx         uint32
	MaxOther      uint32
	MaxCombined   uint32
	RxCount       uint32
	TxCount       uint32
	OtherCount    uint32
	CombinedCount uint32
}

// ifreq is the syscall argument for SIOCETHTOOL: ifr_name[16] plus the
// ifr_data pointer at offset 16, padded to the kernel struct ifreq's 40
// bytes (the dev ioctl copies sizeof(struct ifreq) bytes from userspace).
type ifreq struct {
	Name [16]byte
	Data unsafe.Pointer
	Pad  [16]byte
}

// ioctlEthtool runs one SIOCETHTOOL ioctl for iface, with req pointing at
// the ethtool request struct (cmd field already set). The socket is
// AF_INET/SOCK_DGRAM — the same the ethtool userspace uses — and exists
// only for the syscall; it carries no payload traffic.
func ioctlEthtool(iface string, req unsafe.Pointer) error {
	if runtime.GOOS != "linux" {
		return ErrUnsupported
	}
	fd, err := syscall.Socket(afInetSocket, sockDgram, 0)
	if err != nil {
		return fmt.Errorf("netlink: ethtool socket: %w", err)
	}
	defer func() { _ = syscall.Close(fd) }()
	var ifr ifreq
	if len(iface) >= len(ifr.Name) {
		return fmt.Errorf("netlink: ethtool %q: interface name too long", iface)
	}
	copy(ifr.Name[:], iface)
	ifr.Data = req
	if _, _, errno := syscall.Syscall(syscall.SYS_IOCTL, uintptr(fd), siocEthtool, uintptr(unsafe.Pointer(&ifr))); errno != 0 {
		return fmt.Errorf("netlink: ethtool %q: %v", iface, errno)
	}
	return nil
}

// cstr trims a fixed-size kernel string at the first NUL (a full 32 bytes
// with no NUL is used whole).
func cstr(b []byte) string {
	for i := range b {
		if b[i] == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}

// ringValue formats one ring/channel number the way ethtool prints it:
// zero renders "n/a" (observed in the captured `ethtool -g`/`-l` fixtures:
// "RX Mini: n/a" for zero fields), anything else decimal.
func ringValue(v uint32) string {
	if v == 0 {
		return "n/a"
	}
	return fmt.Sprintf("%d", v)
}

// Info returns the driver/version/firmware-version triple cmd_doctor
// prints (the values doctor.ParseEthtoolInfo extracts from `ethtool -i`).
// It is ETHTOOL_GDRVINFO (ioctl 3): verified live to return ("mlx5_core",
// "7.0.0-1025-nvidia", "28.50.1002 (NVD0000000087)") on sync-spark-1,
// byte-matching the parser fixture.
//
// Any empty field is an error, mirroring ParseEthtoolInfo: a driver that
// omits firmware-version must not surface as a blank field.
func Info(iface string) (doctor.EthtoolInfo, error) {
	var info ethDrvInfo
	info.Cmd = ethtoolGDrvInfo
	if err := ioctlEthtool(iface, unsafe.Pointer(&info)); err != nil {
		return doctor.EthtoolInfo{}, fmt.Errorf("netlink: ethtool info %q: %w", iface, err)
	}
	got := doctor.EthtoolInfo{
		Driver:          cstr(info.Driver[:]),
		Version:         cstr(info.Version[:]),
		FirmwareVersion: cstr(info.FwVersion[:]),
	}
	if got.Driver == "" || got.Version == "" || got.FirmwareVersion == "" {
		return doctor.EthtoolInfo{}, fmt.Errorf("netlink: ethtool info %q: incomplete driver info (driver %q, version %q, firmware %q)",
			iface, got.Driver, got.Version, got.FirmwareVersion)
	}
	return got, nil
}

// Rings returns the RX/TX ring current->max pairs cmd_doctor prints (the
// values doctor.ParseEthtoolRings extracts from `ethtool -g`), via
// ETHTOOL_GRINGPARAM (ioctl 0x10). Verified live: rx_max_pending/tx_max
// 8192, rx_pending/tx_pending 1024, matching the fixture "rx 1024->8192".
func Rings(iface string) (doctor.EthtoolRings, error) {
	var p ethRingParam
	p.Cmd = ethtoolGRingParam
	if err := ioctlEthtool(iface, unsafe.Pointer(&p)); err != nil {
		return doctor.EthtoolRings{}, fmt.Errorf("netlink: ethtool rings %q: %w", iface, err)
	}
	return doctor.EthtoolRings{
		RXCurrent: ringValue(p.RxPending),
		RXMax:     ringValue(p.RxMaxPending),
		TXCurrent: ringValue(p.TxPending),
		TXMax:     ringValue(p.TxMaxPending),
	}, nil
}

// Channels returns the Combined channel current->max pair (the values
// doctor.ParseEthtoolChannels extracts from `ethtool -l`), via
// ETHTOOL_GCHANNELS (ioctl 0x3c). Verified live: combined_count/max 20.
func Channels(iface string) (doctor.EthtoolChannels, error) {
	var c ethChannels
	c.Cmd = ethtoolGChannels
	if err := ioctlEthtool(iface, unsafe.Pointer(&c)); err != nil {
		return doctor.EthtoolChannels{}, fmt.Errorf("netlink: ethtool channels %q: %w", iface, err)
	}
	return doctor.EthtoolChannels{
		Current: ringValue(c.CombinedCount),
		Max:     ringValue(c.MaxCombined),
	}, nil
}

// genlAttr appends one nlattr (length includes header, padded NLA_ALIGN).
func genlAttr(t uint16, payload []byte) []byte {
	ln := 4 + len(payload)
	b := make([]byte, align4(ln))
	binary.LittleEndian.PutUint16(b[0:], uint16(ln))
	binary.LittleEndian.PutUint16(b[2:], t)
	copy(b[4:], payload)
	return b
}

// genlNest appends one nested nlattr (NLA_F_NESTED set, as the ethtool
// binary sends them).
func genlNest(t uint16, inner []byte) []byte {
	return genlAttr(t|nlaFNested, inner)
}

// buildEthtoolRequest assembles one ethtool genl GET: nlmsghdr(type =
// family ID, REQUEST, seq) + genlmsghdr(cmd, version) + HEADER nest
// {DEV_NAME}. Byte shape matches the strace-observed ethtool request
// except for NLM_F_ACK, which we do not send (we only need the reply).
func buildEthtoolRequest(family uint16, cmd uint8, seq uint32, iface string) []byte {
	devname := append([]byte(iface), 0)
	header := genlNest(ethAHeader, genlAttr(ethAHeaderName, devname))
	ln := 16 + 4 + len(header)
	b := make([]byte, align4(ln))
	binary.LittleEndian.PutUint32(b[0:], uint32(ln))
	binary.LittleEndian.PutUint16(b[4:], family)
	binary.LittleEndian.PutUint16(b[6:], nlmFRequest)
	binary.LittleEndian.PutUint32(b[8:], seq)
	b[16] = cmd // genlmsghdr.cmd
	b[17] = ethtoolGenlVersion
	copy(b[20:], header)
	return b
}

// family cache: the ethtool family ID is fixed for a boot, so resolve it
// once and reuse it across queries.
var (
	familyOnce sync.Once
	familyID   uint16
	familyErr  error
)

// ethtoolFamily resolves the dynamic "ethtool" generic-netlink family ID
// once per process (CTRL_CMD_GETFAMILY). The strace-observed value on
// sync-spark-1 was 23; it is not assumed, it is resolved.
func ethtoolFamily() (uint16, error) {
	familyOnce.Do(func() {
		familyID, familyErr = resolveFamily("ethtool")
	})
	return familyID, familyErr
}

// resolveFamily runs one CTRL_CMD_GETFAMILY request for name over
// NETLINK_GENERIC and returns CTRL_ATTR_FAMILY_ID from the NEWFAMILY
// reply.
func resolveFamily(name string) (uint16, error) {
	seq := nextSeq()
	payload := genlAttr(ctrlAttrFamName, append([]byte(name), 0))
	ln := 16 + 4 + len(payload)
	req := make([]byte, align4(ln))
	binary.LittleEndian.PutUint32(req[0:], uint32(ln))
	binary.LittleEndian.PutUint16(req[4:], genlMinID)
	binary.LittleEndian.PutUint16(req[6:], nlmFRequest)
	binary.LittleEndian.PutUint32(req[8:], seq)
	req[16] = ctrlCmdGetFam
	req[17] = 1 // CTRL_VERSION
	copy(req[20:], payload)
	buf, err := exchange(netlinkGeneric, req, seq)
	if err != nil {
		return 0, fmt.Errorf("netlink: resolve family %q: %w", name, err)
	}
	msgs, err := parseMessages(buf)
	if err != nil {
		return 0, fmt.Errorf("netlink: resolve family %q: %w", name, err)
	}
	for _, m := range msgs {
		if len(m.payload) < 4 {
			continue
		}
		attrs, err := parseAttrs(m.payload[4:])
		if err != nil {
			return 0, fmt.Errorf("netlink: resolve family %q: %w", name, err)
		}
		for _, a := range attrs {
			if a.typ == ctrlAttrFamID && len(a.data) >= 2 {
				return binary.LittleEndian.Uint16(a.data), nil
			}
		}
	}
	return 0, fmt.Errorf("netlink: resolve family %q: no family id in reply", name)
}

// genlGet runs one ethtool GET for iface and returns the candidate reply
// messages (usually one). The ethtool family answers with nlmsg_type ==
// family ID and discriminates operations by genlmsghdr.cmd.
func genlGet(iface string, cmd uint8) ([]message, error) {
	family, err := ethtoolFamily()
	if err != nil {
		return nil, fmt.Errorf("netlink: ethtool %q: %w", iface, err)
	}
	seq := nextSeq()
	buf, err := exchange(netlinkGeneric, buildEthtoolRequest(family, cmd, seq, iface), seq)
	if err != nil {
		return nil, fmt.Errorf("netlink: ethtool %q: %w", iface, err)
	}
	msgs, err := parseMessages(buf)
	if err != nil {
		return nil, fmt.Errorf("netlink: ethtool %q: %w", iface, err)
	}
	return msgs, nil
}

// parseSpeed scans a LINKMODES_GET reply for ETHTOOL_A_LINKMODES_SPEED.
func parseSpeed(msgs []message) (uint32, bool) {
	for _, m := range msgs {
		if len(m.payload) < 4 {
			continue
		}
		attrs, err := parseAttrs(m.payload[4:])
		if err != nil {
			continue
		}
		for _, a := range attrs {
			if a.typ == ethALinkmodesSpeed && len(a.data) >= 4 {
				return binary.LittleEndian.Uint32(a.data), true
			}
		}
	}
	return 0, false
}

// Speed returns the link speed string cmd_doctor prints (the value
// doctor.ParseEthtoolSpeed extracts from plain `ethtool`), via
// ETHTOOL_MSG_LINKMODES_GET on the ethtool netlink family. Verified live
// on sync-spark-1: SPEED attr 200000, rendered "200000Mb/s" like the CLI.
//
// Deliberately NOT ETHTOOL_GLINKSETTINGS (ioctl 0x4c): on this driver that
// ioctl returns speed 0 while ethtool closes with 200000Mb/s (the
// deprecated ETHTOOL_GSET returns uninitialised memory). A missing SPEED
// attr is an error — the caller falls back to "unknown", matching the
// doctor display's unknown-speed path.
func Speed(iface string) (string, error) {
	msgs, err := genlGet(iface, ethtoolMsgLinkmodesGet)
	if err != nil {
		return "", fmt.Errorf("netlink: ethtool speed %q: %w", iface, err)
	}
	speed, ok := parseSpeed(msgs)
	if !ok {
		return "", fmt.Errorf("netlink: ethtool speed %q: no speed in linkmodes reply", iface)
	}
	return fmt.Sprintf("%dMb/s", speed), nil
}

// ErrOffloadsUnsupported documents the one doctor probe with no
// byte-exact raw equivalent. ETHTOOL_GFEATURES (ioctl 0x3a) is a stub on
// this kernel (returns garbage feature blocks), so an ioctl count is
// meaningless. The netlink ETHTOOL_MSG_FEATURES_GET equivalent exists and
// round-trips, but its bitsets index a legacy/modern mixed feature space:
// counting "on" the way `ethtool -k | grep -c ': on'` does requires
// ethtool userspace's string-set alias table (kernel BIT names like
// "rx-checksum" map to printed "rx-checksumming", and the live counts
// 30/26/35 across the four bitsets match neither the text count 33 nor
// each other under any simple rule). Inventing a count here would print a
// wrong "offloads on" number; returning an error keeps the display honest
// and lets the caller keep the `ethtool -k` fallback for this one field.
var ErrOffloadsUnsupported = errors.New("netlink: offloads: no byte-exact raw equivalent (see package docs)")

// Offloads reports why the ethtool -k on-count cannot be reproduced with
// raw syscalls without reimplementing ethtool's userspace table. It always
// returns (0, ErrOffloadsUnsupported); the value is never a guess.
func Offloads(iface string) (int, error) {
	return 0, fmt.Errorf("netlink: ethtool offloads %q: %w", iface, ErrOffloadsUnsupported)
}
