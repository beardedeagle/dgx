// Package systemd replaces shell systemctl calls with D-Bus calls to the
// systemd manager. It implements only the verbs the Go port uses today:
//
//	systemctl is-enabled <unit>   -> Client.IsEnabled / Client.Capture
//	systemctl is-active [--quiet] -> Client.IsActive / Client.Capture
//	systemctl enable <unit>       -> Client.Enable (persistent, runtime=false)
//	systemctl disable <unit>      -> Client.Disable (persistent, runtime=false)
//	systemctl restart <unit>      -> Client.Restart
//	systemctl daemon-reload       -> Client.Reload / Client.DaemonReload
//
// enable --now and disable --now are supported as the now flag on
// Enable/Disable; the --runtime variants are not exposed (no Go caller
// uses them — see package doc). Other oracle verbs (stop, mask, unmask,
// reload for sshd, cat, list-unit-files, show) appear only in the
// shell journal string restore_service and in purge/ssh paths that
// are not ported yet, so they are deliberately not implemented here.
//
// Read-only queries (is-enabled/is-active) work unprivileged over the
// system bus, exactly like the current systemctl calls. Mutations
// (enable/disable/restart/reload) need the same privilege the current
// `sudo systemctl` paths have: the process must run with polkit
// authority (typically as root). This package does not elevate; the
// caller wiring must invoke it with that authority, for example via
// a privileged helper, to preserve `sudo systemctl` semantics.
//
// Fidelity notes:
//
//   - IsEnabled returns the systemctl is-enabled output string
//     verbatim (enabled, enabled-runtime, disabled, masked,
//     masked-runtime, static, indirect, generated, transient, alias,
//     linked, linked-runtime, not-found). systemctl's exit codes
//     (0 for enabled/static/indirect/generated/transient/alias,
//     non-zero for disabled/masked/linked and 4 for not-found) are
//     not surfaced: callers, like service capture today, distinguish
//     only the output string and treat any state as capturable.
//     Only a D-Bus failure or an invalid unit name is an error.
//   - A missing unit file reads as "not-found" from GetUnitFileState.
//     Defensively, a NoSuchUnit D-Bus error from GetUnitFileState or
//     GetUnit is mapped to "not-found" / "inactive", matching what
//     systemctl prints for a missing unit.
//   - IsActive is true only when the Unit ActiveState is exactly
//     "active" (systemctl is-active exit 0). Every other state
//     (inactive, failed, unknown, activating, deactivating,
//     reloading, maintenance) is false, collapsing exit 3 and 4 the
//     way the callers (doctor, tune-oom verify) use them.
//   - Capture returns the raw ActiveState string, exactly as
//     systemctl is-active prints it. Transitional states
//     (activating, deactivating, reloading, maintenance) are passed
//     through verbatim and will be rejected downstream by
//     tune.ServiceInverse, which only accepts active/inactive/
//     failed/unknown — the same failure the systemctl capture path
//     has today.
//   - Enable/Disable use EnableUnitFiles/DisableUnitFiles with
//     runtime=false and force=false, matching plain `systemctl
//     enable/disable`. The --runtime forms (runtime=true) are not
//     exposed; no Go caller uses them.
//   - Restart uses Manager.RestartUnit(name, "replace"), the D-Bus
//     equivalent of `systemctl restart`. StartUnit(name, "replace")
//     on an already-active unit is a no-op (job result "skipped"),
//     not a restart, so it cannot faithfully implement restart for
//     the already-active case callers exercise.
//   - Job waits block until the JobRemoved signal for the returned
//     job path, like systemctl's blocking behavior. Start/Stop treat
//     job result "skipped" (already in the desired state) as success;
//     Restart treats only "done" as success.
//   - Unit names without a type suffix are normalized by appending
//     ".service" (earlyoom -> earlyoom.service), matching systemctl.
//     Suffixes .service, .socket, .timer and others pass through
//     unchanged.
//
// Limitations: the in-process fake in control_test.go intercepts at
// the method-call layer (method name plus Go arguments), not raw
// D-Bus bytes, so it does not verify wire encoding, authentication,
// polkit decisions, or systemd-version differences in reply shapes.
// Reply-shape correctness (argument order, change triples) follows
// the org.freedesktop.systemd1 documentation; see each method.
package systemd

import (
	"errors"
	"fmt"
	"strings"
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
	b bus
}

// New connects to the system bus. The returned Client owns the
// connection until Release is called.
//
// It returns an error when the system bus cannot be reached (for
// example, no systemd manager is running). Mutations on a Client
// still need polkit authority; see the package doc.
func New() (Client, error) {
	conn, err := dbus.SystemBus()
	if err != nil {
		return Client{}, fmt.Errorf("systemd: system bus: %w", err)
	}
	return Client{b: conn}, nil
}

// Release closes the underlying D-Bus connection. It must be called
// once, at process teardown. Note that dbus.SystemBus returns the
// shared singleton; dgx is a short-lived command binary that creates
// one Client per process, so closing it here is safe. A later
// SystemBus call in the same process will reconnect.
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
	var derr *dbus.Error
	if errors.As(err, &derr) {
		return derr.Name == "org.freedesktop.systemd1.NoSuchUnit"
	}
	return false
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

// activeString returns the Unit ActiveState string for unit, exactly
// as systemctl is-active prints it (active, inactive, failed,
// unknown, or a transitional state such as activating). A missing
// unit reads as "inactive", matching systemctl's output for a
// not-found unit.
func (c Client) activeString(unit string) (string, error) {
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

// IsActive reports whether systemctl is-active would exit 0 for
// unit: true only when the ActiveState is exactly "active". Every
// other state (inactive, failed, unknown, activating, deactivating,
// reloading, maintenance) returns false, collapsing exit 3 and 4 the
// way current callers use them.
func (c Client) IsActive(unit string) (bool, error) {
	if err := validateUnit(unit); err != nil {
		return false, err
	}
	s, err := c.activeString(unit)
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
	active, err = c.activeString(unit)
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
	if err := validateUnit(unit); err != nil {
		return err
	}
	name := normalizeUnit(unit)
	var carries bool
	var changes []fileChange
	call := c.manager().Call(managerInterface+".EnableUnitFiles", 0, []string{name}, false, false)
	if err := call.Store(&carries, &changes); err != nil {
		return fmt.Errorf("systemd: enable %s: %w", name, err)
	}
	if err := checkChanges("enable", name, changes); err != nil {
		return err
	}
	if !now {
		return nil
	}
	return c.runJob("StartUnit", name, true)
}

// Disable runs the `systemctl disable` effect for unit. The files
// are disabled persistently (DisableUnitFiles runtime=false),
// matching plain `systemctl disable`. When now is true the unit is
// then stopped (with replace, with job-wait), matching disable --now.
func (c Client) Disable(unit string, now bool) error {
	if err := validateUnit(unit); err != nil {
		return err
	}
	name := normalizeUnit(unit)
	var changes []fileChange
	call := c.manager().Call(managerInterface+".DisableUnitFiles", 0, []string{name}, false)
	if err := call.Store(&changes); err != nil {
		return fmt.Errorf("systemd: disable %s: %w", name, err)
	}
	if err := checkChanges("disable", name, changes); err != nil {
		return err
	}
	if !now {
		return nil
	}
	return c.runJob("StopUnit", name, true)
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
	sigCh := make(chan *dbus.Signal, 32)
	c.b.Signal(sigCh)
	defer c.b.RemoveSignal(sigCh)
	const matchIface = "org.freedesktop.systemd1.Manager"
	if err := c.b.AddMatchSignal(
		dbus.WithMatchInterface(matchIface),
		dbus.WithMatchMember("JobRemoved"),
	); err != nil {
		return fmt.Errorf("systemd: %s %s: add match: %w", method, name, err)
	}
	defer func() {
		_ = c.b.RemoveMatchSignal(
			dbus.WithMatchInterface(matchIface),
			dbus.WithMatchMember("JobRemoved"),
		)
	}()
	if err := c.manager().Call(managerInterface+".Subscribe", 0).Store(); err != nil {
		return fmt.Errorf("systemd: %s %s: subscribe: %w", method, name, err)
	}
	var job dbus.ObjectPath
	call := c.manager().Call(managerInterface+"."+method, 0, name, modeReplace)
	if err := call.Store(&job); err != nil {
		return fmt.Errorf("systemd: %s %s: %w", method, name, err)
	}
	return waitJob(sigCh, job, method, name, skippedOK)
}

// waitJob blocks until the JobRemoved signal for job arrives on
// sigCh. Signals for other jobs and other members are ignored.
// A closed channel (bus connection lost) is an error.
func waitJob(sigCh <-chan *dbus.Signal, job dbus.ObjectPath, method, name string, skippedOK bool) error {
	for sig := range sigCh {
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
	return fmt.Errorf("systemd: %s %s: signal channel closed before job %s completed", method, name, job)
}
