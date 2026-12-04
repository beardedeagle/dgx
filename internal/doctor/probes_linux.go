package doctor

import (
	"crypto/rand"
	"fmt"
	"net"
	"net/netip"
	"os"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

// PingInterface sends an IPv4 echo through exactly the named interface.
func PingInterface(iface string, destination netip.Addr, timeout time.Duration) (bool, error) {
	if iface == "" || !destination.Is4() || timeout <= 0 {
		return false, fmt.Errorf("doctor: invalid interface echo request")
	}
	conn, id, err := pingSocket(false)
	if err != nil {
		return false, err
	}
	defer func() { _ = conn.Close() }()
	fd, err := conn.(syscall.Conn).SyscallConn()
	if err != nil {
		return false, err
	}
	var bindErr error
	if err := fd.Control(func(fd uintptr) {
		bindErr = unix.SetsockoptString(int(fd), unix.SOL_SOCKET, unix.SO_BINDTODEVICE, iface)
	}); err != nil {
		return false, err
	}
	if bindErr != nil {
		return false, bindErr
	}
	ip := net.IP(destination.AsSlice())
	dst := net.Addr(&net.IPAddr{IP: ip})
	if _, datagram := conn.LocalAddr().(*net.UDPAddr); datagram {
		dst = &net.UDPAddr{IP: ip}
	}
	payload := make([]byte, 56)
	if _, err := rand.Read(payload); err != nil {
		return false, err
	}
	return pingOnce(conn, dst, id, 1, encodeICMPEcho(id, 1, payload), timeout), nil
}

func pingSocket(jumbo bool) (net.PacketConn, uint16, error) {
	conn, id, err := datagramEchoSocket(jumbo)
	if err == nil {
		return conn, id, nil
	}
	// A process with CAP_NET_RAW may still be outside ping_group_range.
	raw, err := net.ListenIP("ip4:icmp", &net.IPAddr{IP: net.IPv4zero})
	if err != nil {
		return nil, 0, err
	}
	if jumbo {
		fd, err := raw.SyscallConn()
		if err == nil {
			var sockErr error
			err = fd.Control(func(fd uintptr) {
				sockErr = unix.SetsockoptInt(int(fd), unix.IPPROTO_IP, unix.IP_MTU_DISCOVER, unix.IP_PMTUDISC_DO)
			})
			if err == nil {
				err = sockErr
			}
		}
		if err != nil {
			_ = raw.Close()
			return nil, 0, err
		}
	}
	return raw, uint16(os.Getpid() & 0xffff), nil
}

func datagramEchoSocket(jumbo bool) (net.PacketConn, uint16, error) {
	fd, err := unix.Socket(unix.AF_INET, unix.SOCK_DGRAM|unix.SOCK_CLOEXEC|unix.SOCK_NONBLOCK, unix.IPPROTO_ICMP)
	if err != nil {
		return nil, 0, err
	}
	file := os.NewFile(uintptr(fd), "icmp")
	defer func() { _ = file.Close() }()
	if jumbo {
		if err := unix.SetsockoptInt(fd, unix.IPPROTO_IP, unix.IP_MTU_DISCOVER, unix.IP_PMTUDISC_DO); err != nil {
			return nil, 0, err
		}
	}
	if err := unix.Bind(fd, &unix.SockaddrInet4{}); err != nil {
		return nil, 0, err
	}
	addr, err := unix.Getsockname(fd)
	if err != nil {
		return nil, 0, err
	}
	// The kernel writes the ping socket's assigned port into each echo ID.
	id := uint16(addr.(*unix.SockaddrInet4).Port)
	conn, err := net.FilePacketConn(file)
	return conn, id, err
}
