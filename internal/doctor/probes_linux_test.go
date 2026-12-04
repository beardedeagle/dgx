package doctor

import (
	"errors"
	"net"
	"syscall"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

func TestDatagramEchoDontFragment(t *testing.T) {
	conn, id, err := datagramEchoSocket(true)
	if errors.Is(err, unix.EACCES) || errors.Is(err, unix.EPERM) {
		t.Skip("kernel ping_group_range excludes this test process")
	}
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = conn.Close() }()
	raw, err := conn.(syscall.Conn).SyscallConn()
	if err != nil {
		t.Fatal(err)
	}
	var mode int
	var sockErr error
	if err := raw.Control(func(fd uintptr) {
		mode, sockErr = unix.GetsockoptInt(int(fd), unix.IPPROTO_IP, unix.IP_MTU_DISCOVER)
	}); err != nil {
		t.Fatal(err)
	}
	if sockErr != nil || mode != unix.IP_PMTUDISC_DO {
		t.Fatalf("jumbo socket permits fragmentation: mode=%d, error=%v", mode, sockErr)
	}
	dst := &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)}
	req := encodeICMPEcho(id, 1, make([]byte, DefaultJumboPayload))
	if !pingOnce(conn, dst, id, 1, req, time.Second) {
		t.Fatal("no matching ICMP echo from loopback")
	}
}
