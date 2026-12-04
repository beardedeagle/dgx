// Service queries and journal entries share the systemd manager client.
package commands

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/beardedeagle/dgx/internal/systemd"
	"github.com/beardedeagle/dgx/internal/tune"
	"github.com/beardedeagle/dgx/internal/tx"
)

// capturer is the systemd cut of captureService; tests override
// newCapturer with a fake client.
type capturer interface {
	Capture(unit string) (enabled string, active string, err error)
	Release() error
}

// newCapturer constructs the capturer for capture. Tests override it;
// production uses systemd.New (the system bus).
var newCapturer = func() (capturer, error) {
	return systemd.NewContext(commandContext())
}

// captureService records one unit's enablement and activity verdicts
// (unprivileged DBus queries) and journals the restore inverse via
// tr.Journal.
//
// Returns the observed verdicts, or an error naming the failure (bus
// failure, empty output, invalid verdict, or journal failure); nothing
// is journaled when capture fails.
func captureService(tr *tx.Tx, unit string) (enabled, active string, err error) {
	return captureServiceWith(realRunner{}, tr, unit)
}

func captureServiceWith(r runner, tr *tx.Tx, unit string) (enabled, active string, err error) {
	enabled, active, err = r.serviceState(unit)
	if err != nil {
		return "", "", fmt.Errorf("commands: capture service %s: %w", unit, err)
	}
	// Errors (bus failure, invalid name) journal nothing; missing units
	// capture as not-found/inactive and journal normally.
	if enabled == "" || active == "" {
		return "", "", fmt.Errorf("commands: capture service %s: no output", unit)
	}
	if err := tune.ValidateServiceState(unit, enabled, active); err != nil {
		return "", "", fmt.Errorf("commands: capture service %s: %w", unit, err)
	}
	if err := tr.Journal("restore_service", unit, enabled, active); err != nil {
		return "", "", fmt.Errorf("commands: capture service %s: journal: %w", unit, err)
	}
	return enabled, active, nil
}

// ServiceControl runs the systemd operations used by DGX's sudo paths.
func ServiceControl(args []string, stderr io.Writer) int {
	if os.Geteuid() != 0 || len(args) == 0 {
		return requireFail(stderr, "service control requires sudo and an operation")
	}
	action := args[0]
	runtime, now := false, false
	var unit string
	if action == "daemon-reload" {
		if len(args) != 1 {
			return requireFail(stderr, "invalid systemd reload arguments")
		}
	} else {
		switch action {
		case "enable", "disable", "mask", "unmask", "start", "stop", "restart", "reload":
		default:
			return requireFail(stderr, "invalid systemd operation")
		}
		args = args[1:]
		if len(args) == 2 {
			switch args[0] {
			case "--runtime":
				runtime = action == "enable" || action == "disable" || action == "mask" || action == "unmask"
			case "--now":
				now = action == "enable" || action == "disable"
			}
			if !runtime && !now {
				return requireFail(stderr, "invalid systemd operation flag")
			}
			args = args[1:]
		}
		if len(args) != 1 || !managedService(args[0]) {
			return requireFail(stderr, "invalid managed systemd unit")
		}
		unit = args[0]
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	client, err := systemd.NewContext(ctx)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	defer func() { _ = client.Release() }()
	if err := changeSystemd(client, action, unit, runtime, now); err != nil {
		return requireFail(stderr, err.Error())
	}
	return 0
}

func managedService(unit string) bool {
	if unit == "systemd-oomd.socket" {
		return true
	}
	switch strings.TrimSuffix(unit, ".service") {
	case "docker", "earlyoom", "ollama", "ssh", "sshd", "systemd-oomd",
		"spark-gpu-persistence", "spark-cpu-performance":
		return true
	default:
		return false
	}
}

func changeSystemd(client systemd.Client, action, unit string, runtime, now bool) error {
	switch action {
	case "daemon-reload":
		return client.Reload()
	case "reload":
		return client.ReloadUnit(unit)
	case "start":
		return client.Start(unit)
	case "stop":
		return client.Stop(unit)
	case "restart":
		return client.Restart(unit)
	}
	if err := client.ChangeUnitFile(unit, action, runtime); err != nil {
		return err
	}
	// systemctl reloads the manager after changing unit files, before
	// issuing the optional start or stop job.
	if err := client.Reload(); err != nil || !now {
		return err
	}
	if action == "enable" {
		return client.Start(unit)
	}
	return client.Stop(unit)
}

func systemdChange(r runner, args ...string) error {
	executable, err := os.Executable()
	if err != nil {
		return err
	}
	_, stderr, code, err := r.localRun("sudo", append([]string{executable, "_service-control"}, args...), nil, nil)
	if err != nil {
		return fmt.Errorf("systemd %s: %w", strings.Join(args, " "), err)
	}
	if code != 0 {
		return fmt.Errorf("systemd %s (exit %d): %s", strings.Join(args, " "), code, trimmedErr(stderr))
	}
	return nil
}

func (realRunner) serviceState(unit string) (string, string, error) {
	client, err := newCapturer()
	if err != nil {
		return "", "", err
	}
	defer func() { _ = client.Release() }()
	return client.Capture(unit)
}

func (realRunner) unitFileExists(unit string) (bool, error) {
	client, err := systemd.NewContext(commandContext())
	if err != nil {
		return false, err
	}
	defer func() { _ = client.Release() }()
	return client.HasUnitFile(unit)
}

func (realRunner) serviceActive(unit string) (bool, error) {
	client, err := systemd.NewContext(commandContext())
	if err != nil {
		return false, err
	}
	defer func() { _ = client.Release() }()
	state, err := client.ActiveState(unit)
	return state == "active" || state == "reloading" || state == "refreshing", err
}

func serviceRunning(r runner, unit string) bool {
	active, err := r.serviceActive(unit)
	return err == nil && active
}
