package commands

import (
	"context"
	"fmt"
	"time"

	"github.com/godbus/dbus/v5"
)

// activeNetworkProfiles indexes every active connection UUID by interface.
func activeNetworkProfiles() (map[string][]string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	bus, err := dbus.Connect(systemBusAddress, dbus.WithContext(ctx))
	if err != nil {
		return nil, fmt.Errorf("NetworkManager system bus: %w", err)
	}
	defer func() { _ = bus.Close() }()
	const name = "org.freedesktop.NetworkManager"
	query := func(path dbus.ObjectPath, iface, property string, target any) error {
		var value dbus.Variant
		call := bus.Object(name, path).CallWithContext(ctx, "org.freedesktop.DBus.Properties.Get", 0, iface, property)
		if err := call.Store(&value); err != nil {
			return fmt.Errorf("NetworkManager %s: %w", property, err)
		}
		return value.Store(target)
	}
	var connections []dbus.ObjectPath
	if err := query("/org/freedesktop/NetworkManager", name, "ActiveConnections", &connections); err != nil {
		return nil, err
	}
	active := make(map[string][]string)
	for _, connection := range connections {
		var uuid string
		var devices []dbus.ObjectPath
		const iface = name + ".Connection.Active"
		if err := query(connection, iface, "Uuid", &uuid); err != nil {
			return nil, err
		}
		if err := query(connection, iface, "Devices", &devices); err != nil {
			return nil, err
		}
		for _, device := range devices {
			var ifname string
			if err := query(device, name+".Device", "Interface", &ifname); err != nil {
				return nil, err
			}
			active[ifname] = append(active[ifname], uuid)
		}
	}
	return active, nil
}
