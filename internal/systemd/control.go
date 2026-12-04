// Package systemd queries and controls the systemd manager over D-Bus.
// The client uses the caller's credentials and waits for unit jobs to finish.
package systemd

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"
	"unicode"

	"github.com/godbus/dbus/v5"
)

const (
	managerDest = "org.freedesktop.systemd1"
	managerPath = dbus.ObjectPath("/org/freedesktop/systemd1")

	managerInterface = "org.freedesktop.systemd1.Manager"
	propertiesIface  = "org.freedesktop.DBus.Properties"

	jobRemovedName = "org.freedesktop.systemd1.Manager.JobRemoved"
	modeReplace    = "replace"
)

// bus is the D-Bus connection surface Client needs. *dbus.Conn
// satisfies it. Tests supply an in-process fake; production Client
// values come from New.
type bus interface {
	Object(dest string, path dbus.ObjectPath) dbus.BusObject
	AddMatchSignal(options ...dbus.MatchOption) error
	RemoveMatchSignal(options ...dbus.MatchOption) error
	Signal(ch chan<- *dbus.Signal)
	RemoveSignal(ch chan<- *dbus.Signal)
	Close() error
}

// Compile-time check: *dbus.Conn is the production bus.
var _ bus = (*dbus.Conn)(nil)

// Client is a systemd manager client bound to one D-Bus system-bus
// connection. Create it once per process with New and release it
// with Release. A Client must come from New or from a test fake;
// the zero value has no connection.
type Client struct {
	b   bus
	ctx context.Context
}

// New connects to the system bus. The returned Client owns the
// connection until Release is called.
//
// It returns an error when the system bus cannot be reached (for
// example, no systemd manager is running). Mutations on a Client
// still need polkit authority; see the package doc.
func New() (Client, error) {
	return NewContext(context.Background())
}

// NewContext connects to the system bus and bounds calls by ctx.
func NewContext(ctx context.Context) (Client, error) {
	conn, err := dbus.ConnectSystemBus(dbus.WithContext(ctx))
	if err != nil {
		return Client{}, fmt.Errorf("systemd: system bus: %w", err)
	}
	return Client{b: conn, ctx: ctx}, nil
}

// Release closes the client's D-Bus connection.
func (c Client) Release() error {
	if c.b == nil {
		return nil
	}
	return c.b.Close()
}

// manager returns the Manager object on the system bus.
func (c Client) manager() dbus.BusObject {
	return c.b.Object(managerDest, managerPath)
}

// validateUnit rejects names that could be injected into a D-Bus
// call. It allows letters, digits and @ _ . : -, which covers
// service, socket, timer and template-instance units. It rejects
// empty names, names longer than 256 and any whitespace, control
// character or slash.
func validateUnit(unit string) error {
	if unit == "" || len(unit) > 256 {
		return fmt.Errorf("systemd: invalid unit %q", unit)
	}
	for _, r := range unit {
		if r == '/' || unicode.IsSpace(r) || unicode.IsControl(r) {
			return fmt.Errorf("systemd: invalid unit %q", unit)
		}
	}
	return nil
}

// normalizeUnit appends ".service" when the name carries no type
// suffix, matching systemctl (earlyoom -> earlyoom.service,
// docker -> docker.service). Names with any dot (including .socket
// and .timer) pass through unchanged.
func normalizeUnit(unit string) string {
	if strings.Contains(unit, ".") {
		return unit
	}
	return unit + ".service"
}

// isNoSuchUnit reports whether err is a systemd NoSuchUnit D-Bus
// error (missing unit file).
func isNoSuchUnit(err error) bool {
	var name string
	var derr *dbus.Error
	var value dbus.Error
	switch {
	case errors.As(err, &derr):
		name = derr.Name
	case errors.As(err, &value):
		name = value.Name
	}
	return name == "org.freedesktop.systemd1.NoSuchUnit" || name == "org.freedesktop.DBus.Error.FileNotFound"
}

// IsEnabled returns the systemctl is-enabled output for unit: the
// enablement state string (enabled, enabled-runtime, disabled,
// masked, masked-runtime, static, indirect, generated, transient,
// alias, linked, linked-runtime or not-found).
//
// It returns no error for any well-formed state, including disabled
// and not-found, because systemctl prints the state even for those;
// only a D-Bus failure or an invalid unit name is an error. Callers
// that need systemctl's exit-code distinction must compare the
// returned string themselves.
//
// Implementation: Manager.GetUnitFileState. A NoSuchUnit reply (on
// systemd builds that reply with an error instead of "not-found")
// is mapped to "not-found".
func (c Client) IsEnabled(unit string) (string, error) {
	if err := validateUnit(unit); err != nil {
		return "", err
	}
	name := normalizeUnit(unit)
	var state string
	call := c.manager().Call(managerInterface+".GetUnitFileState", 0, name)
	if err := call.Store(&state); err != nil {
		if isNoSuchUnit(err) {
			return "not-found", nil
		}
		return "", fmt.Errorf("systemd: is-enabled %s: %w", name, err)
	}
	if state == "" {
		return "", fmt.Errorf("systemd: is-enabled %s: empty state", name)
	}
	return state, nil
}

// ActiveState returns the Unit ActiveState string for unit, exactly
// as systemctl is-active prints it (active, inactive, failed,
// unknown, or a transitional state such as activating). A missing
// unit reads as "inactive", matching systemctl's output for a
// not-found unit.
func (c Client) ActiveState(unit string) (string, error) {
	if err := validateUnit(unit); err != nil {
		return "", err
	}
	name := normalizeUnit(unit)
	var path dbus.ObjectPath
	call := c.manager().Call(managerInterface+".GetUnit", 0, name)
	if err := call.Store(&path); err != nil {
		if isNoSuchUnit(err) {
			return "inactive", nil
		}
		return "", fmt.Errorf("systemd: is-active %s: get unit: %w", name, err)
	}
	v, err := c.b.Object(managerDest, path).GetProperty("org.freedesktop.systemd1.Unit.ActiveState")
	if err != nil {
		if isNoSuchUnit(err) {
			return "inactive", nil
		}
		return "", fmt.Errorf("systemd: is-active %s: active state: %w", name, err)
	}
	s, ok := v.Value().(string)
	if !ok {
		return "", fmt.Errorf("systemd: is-active %s: unexpected active-state type %T", name, v.Value())
	}
	if s == "" {
		return "unknown", nil
	}
	return s, nil
}

// IsActive reports whether the unit is in the active state.
func (c Client) IsActive(unit string) (bool, error) {
	s, err := c.ActiveState(unit)
	if err != nil {
		return false, err
	}
	return s == "active", nil
}

// Capture returns the is-enabled and is-active verdicts for unit in
// systemctl output form, in that order. It mirrors the service
// capture in commands: both verdicts as strings, error on a failed
// query (nothing usable was observed). Verdicts are not validated
// here; callers allowlist them (for example via tune.ServiceInverse)
// exactly as the systemctl capture path does. Transitional active
// states pass through verbatim and will fail that allowlist, same as
// with systemctl today.
func (c Client) Capture(unit string) (enabled string, active string, err error) {
	if err := validateUnit(unit); err != nil {
		return "", "", err
	}
	enabled, err = c.IsEnabled(unit)
	if err != nil {
		return "", "", err
	}
	active, err = c.ActiveState(unit)
	if err != nil {
		return "", "", err
	}
	return enabled, active, nil
}

// fileChange is one EnableUnitFiles/DisableUnitFiles change triple
// (type, filename, destination). Type is "symlink" or "unlink" for
// a successful change; the third field is the symlink target. A
// "error" type, if a manager version emits one, carries its error
// text in the third field instead.
type fileChange struct {
	Type    string
	Path    string
	Message string
}

// checkChanges treats a change triple of type "error" as failure.
// Successful symlink/unlink triples are ignored (their destination
// field is not an error message).
func checkChanges(op, name string, changes []fileChange) error {
	for _, ch := range changes {
		if ch.Type == "error" {
			msg := ch.Message
			if msg == "" {
				msg = "unit file error"
			}
			return fmt.Errorf("systemd: %s %s: %s", op, name, msg)
		}
	}
	return nil
}

// Enable runs the `systemctl enable` effect for unit. The files are
// enabled persistently (EnableUnitFiles runtime=false, force=false),
// matching plain `systemctl enable`. When now is true the unit is
// then started (with replace, with job-wait), matching enable --now.
func (c Client) Enable(unit string, now bool) error {
	if err := c.ChangeUnitFile(unit, "enable", false); err != nil || !now {
		return err
	}
	return c.Start(unit)
}

// Disable removes persistent enablement and optionally stops the unit.
func (c Client) Disable(unit string, now bool) error {
	if err := c.ChangeUnitFile(unit, "disable", false); err != nil || !now {
		return err
	}
	return c.Stop(unit)
}

// ChangeUnitFile enables, disables, masks, or unmasks one unit in the
// runtime or persistent configuration. Call Reload to activate the changes.
func (c Client) ChangeUnitFile(unit, action string, runtime bool) error {
	if err := validateUnit(unit); err != nil {
		return err
	}
	name := normalizeUnit(unit)
	args := []any{[]string{name}, runtime}
	var changes []fileChange
	results := []any{&changes}
	var carries bool
	var method string
	switch action {
	case "enable":
		method = "EnableUnitFiles"
		args = append(args, false)
		results = []any{&carries, &changes}
	case "disable":
		method = "DisableUnitFiles"
	case "mask":
		method = "MaskUnitFiles"
		args = append(args, false)
	case "unmask":
		method = "UnmaskUnitFiles"
	default:
		return fmt.Errorf("systemd: invalid unit file operation %q", action)
	}
	if err := c.manager().Call(managerInterface+"."+method, 0, args...).Store(results...); err != nil {
		return fmt.Errorf("systemd: %s %s: %w", action, name, err)
	}
	return checkChanges(action, name, changes)
}

// Start starts the unit and waits for the resulting job to complete.
func (c Client) Start(unit string) error {
	if err := validateUnit(unit); err != nil {
		return err
	}
	return c.runJob("StartUnit", normalizeUnit(unit), true)
}

// ReloadUnit reloads the service's configuration and waits for completion.
func (c Client) ReloadUnit(unit string) error {
	if err := validateUnit(unit); err != nil {
		return err
	}
	return c.runJob("ReloadUnit", normalizeUnit(unit), false)
}

// HasUnitFile reports whether a unit has a file on disk.
func (c Client) HasUnitFile(unit string) (bool, error) {
	enabled, err := c.IsEnabled(unit)
	return enabled != "not-found" && enabled != "transient" && err == nil, err
}

// Restart runs the `systemctl restart` effect for unit: the manager
// restarts the unit, or starts it when it is not running, and the
// call blocks until the restart job completes.
func (c Client) Restart(unit string) error {
	if err := validateUnit(unit); err != nil {
		return err
	}
	return c.runJob("RestartUnit", normalizeUnit(unit), false)
}

// Stop stops a unit, succeeding when it is already absent or inactive.
func (c Client) Stop(unit string) error {
	if err := validateUnit(unit); err != nil {
		return err
	}
	err := c.runJob("StopUnit", normalizeUnit(unit), true)
	if isNoSuchUnit(err) {
		return nil
	}
	return err
}

// Reload runs `systemctl daemon-reload`. It returns an error when
// the manager reports a reload failure.
func (c Client) Reload() error {
	call := c.manager().Call(managerInterface+".Reload", 0)
	if err := call.Store(); err != nil {
		return fmt.Errorf("systemd: daemon-reload: %w", err)
	}
	return nil
}

// DaemonReload is the same as Reload, named after the systemctl
// verb it implements.
func (c Client) DaemonReload() error {
	return c.Reload()
}

// runJob starts the manager method (StartUnit, StopUnit or
// RestartUnit) for name with mode "replace", then waits for the
// job's JobRemoved signal. skippedOK treats job result "skipped"
// (already in the desired state) as success; Start/Stop use it,
// Restart does not. The match and signal channel are registered
// before the start call so a fast job cannot be missed.
func (c Client) runJob(method, name string, skippedOK bool) error {
	return c.runJobArgs(method, name, skippedOK, name, modeReplace)
}

func (c Client) runJobArgs(method, name string, skippedOK bool, args ...any) error {
	ctx := c.ctx
	if ctx == nil {
		ctx = context.Background()
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	sigCh := make(chan *dbus.Signal, 32)
	c.b.Signal(sigCh)
	defer c.b.RemoveSignal(sigCh)
	match := []dbus.MatchOption{
		dbus.WithMatchSender(managerDest),
		dbus.WithMatchObjectPath(managerPath),
		dbus.WithMatchInterface(managerInterface),
		dbus.WithMatchMember("JobRemoved"),
	}
	if err := c.b.AddMatchSignal(match...); err != nil {
		return fmt.Errorf("systemd: %s %s: add match: %w", method, name, err)
	}
	defer func() {
		_ = c.b.RemoveMatchSignal(match...)
	}()
	if err := c.manager().CallWithContext(ctx, managerInterface+".Subscribe", 0).Store(); err != nil {
		return fmt.Errorf("systemd: %s %s: subscribe: %w", method, name, err)
	}
	defer func() { _ = c.manager().CallWithContext(ctx, managerInterface+".Unsubscribe", 0).Store() }()
	var job dbus.ObjectPath
	call := c.manager().CallWithContext(ctx, managerInterface+"."+method, 0, args...)
	if err := call.Store(&job); err != nil {
		return fmt.Errorf("systemd: %s %s: %w", method, name, err)
	}
	return waitJobContext(ctx, sigCh, job, method, name, skippedOK)
}

// waitJob blocks until the JobRemoved signal for job arrives on
// sigCh. Signals for other jobs and other members are ignored.
// A closed channel (bus connection lost) is an error.
func waitJob(sigCh <-chan *dbus.Signal, job dbus.ObjectPath, method, name string, skippedOK bool) error {
	return waitJobContext(context.Background(), sigCh, job, method, name, skippedOK)
}

func waitJobContext(ctx context.Context, sigCh <-chan *dbus.Signal, job dbus.ObjectPath, method, name string, skippedOK bool) error {
	for {
		var sig *dbus.Signal
		select {
		case <-ctx.Done():
			return fmt.Errorf("systemd: %s %s: wait for job %s: %w", method, name, job, ctx.Err())
		case received, ok := <-sigCh:
			if !ok {
				return fmt.Errorf("systemd: %s %s: signal channel closed before job %s completed", method, name, job)
			}
			sig = received
		}
		if sig == nil {
			continue
		}
		if sig.Name != jobRemovedName {
			continue
		}
		if string(sig.Path) != string(managerPath) {
			continue
		}
		if len(sig.Body) != 4 {
			continue
		}
		sigJob, ok := sig.Body[1].(dbus.ObjectPath)
		if !ok || sigJob != job {
			continue
		}
		result, ok := sig.Body[3].(string)
		if !ok {
			return fmt.Errorf("systemd: %s %s: unexpected job result type %T", method, name, sig.Body[3])
		}
		switch result {
		case "done":
			return nil
		case "skipped":
			if skippedOK {
				return nil
			}
			return fmt.Errorf("systemd: %s %s: job %s skipped", method, name, job)
		default:
			return fmt.Errorf("systemd: %s %s: job %s %s", method, name, job, result)
		}
	}
}
