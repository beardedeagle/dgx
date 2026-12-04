package commands

import (
	"context"
	"fmt"
	"time"

	"github.com/godbus/dbus/v5"
)

const (
	netplanBusName   = "io.netplan.Netplan"
	systemBusAddress = "unix:path=/run/dbus/system_bus_socket"
)

func applyNetplan(r runner) error {
	return meshGuardCall(r, nil, "apply-netplan", "")
}

func applyNetplanDBus() error {
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	bus, err := dbus.Connect(systemBusAddress, dbus.WithContext(ctx))
	if err != nil {
		return fmt.Errorf("netplan: system bus: %w", err)
	}
	defer func() { _ = bus.Close() }()
	var applied bool
	call := bus.Object(netplanBusName, "/io/netplan/Netplan").CallWithContext(ctx, netplanBusName+".Apply", 0)
	if err := call.Store(&applied); err != nil {
		return fmt.Errorf("netplan: Apply: %w", err)
	}
	if !applied {
		return fmt.Errorf("netplan: Apply reported failure")
	}
	return nil
}
