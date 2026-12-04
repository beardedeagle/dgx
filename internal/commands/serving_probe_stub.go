//go:build !linux

package commands

import (
	"fmt"
	"net"
)

func checkUnixProbePeer(*net.UnixConn) error {
	return fmt.Errorf("serving probe requires Linux")
}
