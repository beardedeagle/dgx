//go:build !linux

package doctor

import (
	"fmt"
	"net"
	"os"
)

func pingSocket(jumbo bool) (net.PacketConn, uint16, error) {
	if jumbo {
		return nil, 0, fmt.Errorf("fragmentation-controlled IPv4 echo requires Linux")
	}
	conn, err := net.ListenPacket("ip4:icmp", "0.0.0.0")
	return conn, uint16(os.Getpid() & 0xffff), err
}
