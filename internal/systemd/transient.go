package systemd

import (
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/godbus/dbus/v5"
)

type property struct {
	Name  string
	Value dbus.Variant
}

type transientUnit struct {
	Name       string
	Properties []property
}

type execStart struct {
	Path  string
	Args  []string
	Flags []string
}

type monotonicTimer struct {
	Kind string
	USec uint64
}

func prop(name string, value any) property { return property{name, dbus.MakeVariant(value)} }

func serviceExec(command []string, serviceType string) ([]property, error) {
	if len(command) == 0 || !filepath.IsAbs(command[0]) {
		return nil, fmt.Errorf("systemd: transient service requires an absolute executable")
	}
	for _, arg := range command {
		if strings.ContainsRune(arg, 0) {
			return nil, fmt.Errorf("systemd: invalid transient service argument")
		}
	}
	return []property{
		prop("Type", serviceType),
		prop("ExecStartEx", []execStart{{Path: command[0], Args: command, Flags: []string{"no-env-expand"}}}),
		prop("CollectMode", "inactive-or-failed"),
	}, nil
}

// StartTransientService starts a bounded exec service with the given
// credentials and capability mask, and waits for the executable to start.
func (c Client) StartTransientService(name string, command []string, user, group string, capabilities uint64, runtimeMax time.Duration) error {
	if err := validateUnit(name); err != nil || !strings.HasSuffix(name, ".service") || user == "" || group == "" || runtimeMax < time.Microsecond {
		return fmt.Errorf("systemd: invalid transient service %q", name)
	}
	properties, err := serviceExec(command, "exec")
	if err != nil {
		return err
	}
	properties = append(properties,
		prop("User", user), prop("Group", group), prop("NoNewPrivileges", true),
		prop("CapabilityBoundingSet", capabilities), prop("AmbientCapabilities", capabilities),
		prop("RuntimeMaxUSec", uint64(runtimeMax.Microseconds())))
	return c.runJobArgs("StartTransientUnit", name, false, name, "fail", properties, []transientUnit{})
}

// StartTransientTimer starts a one-shot timer and its matching service,
// and waits for the timer to become active.
func (c Client) StartTransientTimer(name string, command []string, delay, accuracy time.Duration) error {
	if err := validateUnit(name); err != nil || !strings.HasSuffix(name, ".timer") || delay < time.Microsecond || accuracy < time.Microsecond {
		return fmt.Errorf("systemd: invalid transient timer %q", name)
	}
	service, err := serviceExec(command, "oneshot")
	if err != nil {
		return err
	}
	properties := []property{
		prop("TimersMonotonic", []monotonicTimer{{"OnActiveSec", uint64(delay.Microseconds())}}),
		prop("AccuracyUSec", uint64(accuracy.Microseconds())),
		prop("CollectMode", "inactive-or-failed"),
	}
	aux := []transientUnit{{strings.TrimSuffix(name, ".timer") + ".service", service}}
	return c.runJobArgs("StartTransientUnit", name, false, name, "fail", properties, aux)
}
