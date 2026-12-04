// control_test.go exercises Client against an in-process fake manager.
//
// The fake intercepts at the method-call layer (method name plus Go
// arguments and a JobRemoved signal channel), not raw D-Bus bytes.
// It runs as plain Go structs with a buffered channel: no socket, no
// daemon, no systemctl, no polkit. Overhead per call is one map
// lookup and, for jobs, one buffered send — microseconds, versus
// real system-bus IPC plus a systemd lookup. It does not verify
// wire encoding, authentication, authorization, or version skew.
package systemd

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/godbus/dbus/v5"
)

type fakeCall struct {
	method string
	args   []any
}

type fakeBus struct {
	mu           sync.Mutex
	enabled      map[string]string
	active       map[string]string
	calls        []fakeCall
	matchAdds    int
	matchRemoves int
	sigChans     []chan<- *dbus.Signal
	closed       bool

	reloadErr          error
	enableErr          error
	disableErr         error
	unitStateErr       error
	getUnitErr         error
	jobResult          string
	enableChangeError  bool
	disableChangeError bool
	extraJobs          int
	nextJob            uint32
}

func newFakeBus() (*fakeBus, Client) {
	f := &fakeBus{
		enabled: map[string]string{},
		active:  map[string]string{},
	}
	return f, Client{b: f}
}

func fakeUnitPath(unit string) dbus.ObjectPath {
	return dbus.ObjectPath("/org/freedesktop/systemd1/unit/" + strings.ReplaceAll(unit, ".", "_2e"))
}

func fakeUnitFromPath(p dbus.ObjectPath) (string, bool) {
	s := string(p)
	const prefix = "/org/freedesktop/systemd1/unit/"
	if !strings.HasPrefix(s, prefix) {
		return "", false
	}
	return strings.ReplaceAll(strings.TrimPrefix(s, prefix), "_2e", "."), true
}

func (f *fakeBus) Object(dest string, path dbus.ObjectPath) dbus.BusObject {
	return &fakeObject{bus: f, dest: dest, path: path}
}

func (f *fakeBus) AddMatchSignal(...dbus.MatchOption) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return errors.New("fake: closed")
	}
	f.matchAdds++
	return nil
}

func (f *fakeBus) RemoveMatchSignal(...dbus.MatchOption) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.matchRemoves++
	return nil
}

func (f *fakeBus) Signal(ch chan<- *dbus.Signal) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.sigChans = append(f.sigChans, ch)
}

func (f *fakeBus) RemoveSignal(ch chan<- *dbus.Signal) {
	f.mu.Lock()
	defer f.mu.Unlock()
	for i, c := range f.sigChans {
		if c == ch {
			f.sigChans = append(f.sigChans[:i], f.sigChans[i+1:]...)
			return
		}
	}
}

func (f *fakeBus) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return nil
	}
	f.closed = true
	for _, ch := range f.sigChans {
		close(ch)
	}
	f.sigChans = nil
	return nil
}

func (f *fakeBus) record(method string, args []any) {
	cp := make([]any, len(args))
	copy(cp, args)
	f.calls = append(f.calls, fakeCall{method: method, args: cp})
}

func (f *fakeBus) findCalls(method string) []fakeCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []fakeCall
	for _, c := range f.calls {
		if c.method == method {
			out = append(out, c)
		}
	}
	return out
}

// nextJobPath allocates a job id and path. Caller must hold mu.
func (f *fakeBus) nextJobPath() (uint32, dbus.ObjectPath) {
	f.nextJob++
	id := f.nextJob
	return id, dbus.ObjectPath(fmt.Sprintf("/org/freedesktop/systemd1/job/%d", id))
}

// emitJob delivers one JobRemoved signal to every registered
// channel. Caller must hold mu; channels are buffered so sends do
// not block.
func (f *fakeBus) emitJob(id uint32, unit string, job dbus.ObjectPath, result string) {
	sig := &dbus.Signal{
		Sender: managerDest,
		Path:   managerPath,
		Name:   jobRemovedName,
		Body:   []any{uint32(id), job, unit, result},
	}
	for _, ch := range f.sigChans {
		ch <- sig
	}
}

type fakeObject struct {
	bus  *fakeBus
	dest string
	path dbus.ObjectPath
}

var _ dbus.BusObject = (*fakeObject)(nil)

func (o *fakeObject) Destination() string { return o.dest }

func (o *fakeObject) Path() dbus.ObjectPath { return o.path }

func (o *fakeObject) Call(method string, _ dbus.Flags, args ...any) *dbus.Call {
	f := o.bus
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return &dbus.Call{Err: errors.New("fake: closed")}
	}
	f.record(method, args)
	reply, jerr := f.dispatch(method, o.path, args)
	if jerr != nil {
		return &dbus.Call{Err: jerr}
	}
	return &dbus.Call{Body: reply}
}

func (o *fakeObject) CallWithContext(ctx context.Context, method string, flags dbus.Flags, args ...any) *dbus.Call {
	if err := ctx.Err(); err != nil {
		return &dbus.Call{Err: err}
	}
	return o.Call(method, flags, args...)
}

func (o *fakeObject) Go(method string, flags dbus.Flags, ch chan *dbus.Call, args ...any) *dbus.Call {
	if ch == nil {
		ch = make(chan *dbus.Call, 1)
	}
	c := o.Call(method, flags, args...)
	c.Done = ch
	ch <- c
	return c
}

func (o *fakeObject) GoWithContext(ctx context.Context, method string, flags dbus.Flags, ch chan *dbus.Call, args ...any) *dbus.Call {
	if ch == nil {
		ch = make(chan *dbus.Call, 1)
	}
	c := o.CallWithContext(ctx, method, flags, args...)
	c.Done = ch
	ch <- c
	return c
}

func (o *fakeObject) AddMatchSignal(string, string, ...dbus.MatchOption) *dbus.Call {
	return &dbus.Call{}
}

func (o *fakeObject) RemoveMatchSignal(string, string, ...dbus.MatchOption) *dbus.Call {
	return &dbus.Call{}
}

func (o *fakeObject) StoreProperty(string, any) error {
	return errors.New("fake: StoreProperty unsupported")
}

func (o *fakeObject) SetProperty(string, any) error {
	return errors.New("fake: SetProperty unsupported")
}

func (o *fakeObject) GetProperty(p string) (dbus.Variant, error) {
	f := o.bus
	f.mu.Lock()
	defer f.mu.Unlock()
	if p != "org.freedesktop.systemd1.Unit.ActiveState" {
		return dbus.Variant{}, dbus.NewError("org.freedesktop.DBus.Error.UnknownProperty", []any{p})
	}
	unit, ok := fakeUnitFromPath(o.path)
	if !ok {
		return dbus.Variant{}, dbus.NewError("org.freedesktop.systemd1.NoSuchUnit", []any{string(o.path)})
	}
	s, ok2 := f.active[unit]
	if !ok2 {
		s = "inactive"
	}
	return dbus.MakeVariant(s), nil
}

func (f *fakeBus) dispatch(method string, _ dbus.ObjectPath, args []any) ([]any, error) {
	switch method {
	case managerInterface + ".GetUnitFileState":
		if f.unitStateErr != nil {
			return nil, f.unitStateErr
		}
		unit, _ := args[0].(string)
		s, ok := f.enabled[unit]
		if !ok {
			s = "not-found"
		}
		return []any{s}, nil
	case managerInterface + ".GetUnit":
		if f.getUnitErr != nil {
			return nil, f.getUnitErr
		}
		unit, _ := args[0].(string)
		return []any{fakeUnitPath(unit)}, nil
	case propertiesIface + ".Get":
		iface, _ := args[0].(string)
		prop, _ := args[1].(string)
		if iface != "org.freedesktop.systemd1.Unit" || prop != "ActiveState" {
			return nil, dbus.NewError("org.freedesktop.DBus.Error.UnknownProperty", []any{prop})
		}
		return []any{dbus.MakeVariant("inactive")}, nil
	case managerInterface + ".Subscribe", managerInterface + ".Unsubscribe":
		return []any{}, nil
	case managerInterface + ".Reload":
		if f.reloadErr != nil {
			return nil, f.reloadErr
		}
		return []any{}, nil
	case managerInterface + ".EnableUnitFiles":
		files, _ := args[0].([]string)
		runtime, _ := args[1].(bool)
		if f.enableErr != nil {
			return nil, f.enableErr
		}
		if f.enableChangeError {
			return []any{false, []fileChange{{Type: "error", Path: "fake", Message: "fake enable failure"}}}, nil
		}
		var changes []fileChange
		for _, unit := range files {
			if runtime {
				f.enabled[unit] = "enabled-runtime"
			} else {
				f.enabled[unit] = "enabled"
			}
			changes = append(changes, fileChange{
				Type:    "symlink",
				Path:    "/etc/systemd/system/" + unit,
				Message: "/lib/systemd/system/" + unit,
			})
		}
		return []any{true, changes}, nil
	case managerInterface + ".DisableUnitFiles":
		files, _ := args[0].([]string)
		if f.disableErr != nil {
			return nil, f.disableErr
		}
		if f.disableChangeError {
			return []any{[]fileChange{{Type: "error", Path: "fake", Message: "fake disable failure"}}}, nil
		}
		var changes []fileChange
		for _, unit := range files {
			f.enabled[unit] = "disabled"
			changes = append(changes, fileChange{
				Type:    "unlink",
				Path:    "/etc/systemd/system/" + unit,
				Message: "/lib/systemd/system/" + unit,
			})
		}
		return []any{changes}, nil
	case managerInterface + ".MaskUnitFiles", managerInterface + ".UnmaskUnitFiles":
		files, _ := args[0].([]string)
		runtime, _ := args[1].(bool)
		for _, unit := range files {
			if method == managerInterface+".UnmaskUnitFiles" {
				f.enabled[unit] = "disabled"
			} else if runtime {
				f.enabled[unit] = "masked-runtime"
			} else {
				f.enabled[unit] = "masked"
			}
		}
		return []any{[]fileChange{}}, nil
	case managerInterface + ".StartUnit", managerInterface + ".StartTransientUnit":
		name, _ := args[0].(string)
		result := f.jobFor("start", name)
		id, job := f.nextJobPath()
		f.emitExtras()
		f.emitJob(id, name, job, result)
		return []any{job}, nil
	case managerInterface + ".StopUnit":
		name, _ := args[0].(string)
		result := f.jobFor("stop", name)
		id, job := f.nextJobPath()
		f.emitExtras()
		f.emitJob(id, name, job, result)
		return []any{job}, nil
	case managerInterface + ".ReloadUnit":
		name, _ := args[0].(string)
		result := f.jobResult
		if result == "" && f.active[name] == "active" {
			result = "done"
		}
		id, job := f.nextJobPath()
		f.emitExtras()
		f.emitJob(id, name, job, result)
		return []any{job}, nil
	case managerInterface + ".RestartUnit":
		name, _ := args[0].(string)
		result := f.jobFor("restart", name)
		id, job := f.nextJobPath()
		f.emitExtras()
		f.emitJob(id, name, job, result)
		return []any{job}, nil
	}
	return nil, dbus.NewError("org.freedesktop.DBus.Error.UnknownMethod", []any{method})
}

func (f *fakeBus) emitExtras() {
	for i := 0; i < f.extraJobs; i++ {
		id, job := f.nextJobPath()
		f.emitJob(id, "unrelated.service", job, "done")
	}
	f.extraJobs = 0
}

// jobFor computes the job result and applies the state change,
// unless a test override (jobResult) is set, in which case no
// state changes and the override is the result.
func (f *fakeBus) jobFor(op, unit string) string {
	if f.jobResult != "" {
		return f.jobResult
	}
	cur := f.active[unit]
	switch op {
	case "start":
		if cur == "active" {
			return "skipped"
		}
		f.active[unit] = "active"
		return "done"
	case "stop":
		if cur != "active" {
			return "skipped"
		}
		f.active[unit] = "inactive"
		return "done"
	case "restart":
		f.active[unit] = "active"
		return "done"
	}
	return "failed"
}

func TestNormalizeUnit(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"earlyoom", "earlyoom.service"},
		{"docker", "docker.service"},
		{"systemd-oomd", "systemd-oomd.service"},
		{"spark-gpu-persistence.service", "spark-gpu-persistence.service"},
		{"spark-cpu-performance.service", "spark-cpu-performance.service"},
		{"fstrim.timer", "fstrim.timer"},
		{"systemd-oomd.socket", "systemd-oomd.socket"},
		{"foo@bar.service", "foo@bar.service"},
	} {
		if got := normalizeUnit(tc.in); got != tc.want {
			t.Errorf("normalizeUnit(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestIsEnabledStates(t *testing.T) {
	states := []string{
		"enabled", "enabled-runtime", "disabled", "masked", "masked-runtime",
		"static", "indirect", "generated", "transient", "alias",
		"not-found", "linked", "linked-runtime",
	}
	for _, st := range states {
		f, c := newFakeBus()
		f.enabled["earlyoom.service"] = st
		got, err := c.IsEnabled("earlyoom")
		if err != nil {
			t.Errorf("IsEnabled(%q) error: %v", st, err)
			continue
		}
		if got != st {
			t.Errorf("IsEnabled = %q, want %q", got, st)
		}
	}
}

func TestIsEnabledMissingAndNoSuchUnit(t *testing.T) {
	f, c := newFakeBus()
	got, err := c.IsEnabled("missing.service")
	if err != nil {
		t.Fatalf("IsEnabled(missing) error: %v", err)
	}
	if got != "not-found" {
		t.Errorf("IsEnabled(missing) = %q, want not-found", got)
	}
	f.unitStateErr = dbus.NewError("org.freedesktop.systemd1.NoSuchUnit", []any{"fake"})
	got, err = c.IsEnabled("missing.service")
	if err != nil {
		t.Fatalf("IsEnabled(NoSuchUnit) error: %v", err)
	}
	if got != "not-found" {
		t.Errorf("IsEnabled(NoSuchUnit) = %q, want not-found", got)
	}
	f.unitStateErr = errors.New("fake bus failure")
	if _, err := c.IsEnabled("missing.service"); err == nil {
		t.Error("IsEnabled(generic bus error) = nil, want error")
	}
}

func TestIsActive(t *testing.T) {
	for _, tc := range []struct {
		state string
		want  bool
	}{
		{"active", true}, {"inactive", false}, {"failed", false},
		{"unknown", false}, {"activating", false}, {"deactivating", false},
		{"reloading", false}, {"maintenance", false},
	} {
		f, c := newFakeBus()
		f.active["earlyoom.service"] = tc.state
		got, err := c.IsActive("earlyoom")
		if err != nil {
			t.Errorf("IsActive(%q) error: %v", tc.state, err)
			continue
		}
		if got != tc.want {
			t.Errorf("IsActive(state=%q) = %v, want %v", tc.state, got, tc.want)
		}
	}
}

func TestIsActiveMissing(t *testing.T) {
	_, c := newFakeBus()
	got, err := c.IsActive("gone.service")
	if err != nil {
		t.Fatalf("IsActive(missing) error: %v", err)
	}
	if got {
		t.Error("IsActive(missing) = true, want false")
	}
}

func TestCapture(t *testing.T) {
	f, c := newFakeBus()
	f.enabled["earlyoom.service"] = "enabled"
	f.active["earlyoom.service"] = "active"
	enabled, active, err := c.Capture("earlyoom")
	if err != nil {
		t.Fatalf("Capture error: %v", err)
	}
	if enabled != "enabled" || active != "active" {
		t.Errorf("Capture = (%q, %q), want (enabled, active)", enabled, active)
	}
	enabled, active, err = c.Capture("missing.service")
	if err != nil {
		t.Fatalf("Capture(missing) error: %v", err)
	}
	if enabled != "not-found" || active != "inactive" {
		t.Errorf("Capture(missing) = (%q, %q), want (not-found, inactive)", enabled, active)
	}
	f.active["earlyoom.service"] = "activating"
	_, active, err = c.Capture("earlyoom")
	if err != nil {
		t.Fatalf("Capture(activating) error: %v", err)
	}
	if active != "activating" {
		t.Errorf("Capture(activating) active = %q, want activating (verbatim)", active)
	}
}

func TestEnablePersistentFlags(t *testing.T) {
	f, c := newFakeBus()
	if err := c.Enable("spark-gpu-persistence.service", false); err != nil {
		t.Fatalf("Enable error: %v", err)
	}
	calls := f.findCalls(managerInterface + ".EnableUnitFiles")
	if len(calls) != 1 {
		t.Fatalf("EnableUnitFiles calls = %d, want 1", len(calls))
	}
	files, _ := calls[0].args[0].([]string)
	runtime, _ := calls[0].args[1].(bool)
	force, _ := calls[0].args[2].(bool)
	if len(files) != 1 || files[0] != "spark-gpu-persistence.service" {
		t.Errorf("Enable files = %v, want [spark-gpu-persistence.service]", files)
	}
	if runtime || force {
		t.Errorf("Enable runtime=%v force=%v, want false/false", runtime, force)
	}
	if got := f.enabled["spark-gpu-persistence.service"]; got != "enabled" {
		t.Errorf("enabled after Enable = %q, want enabled", got)
	}
	if n := len(f.findCalls(managerInterface + ".StartUnit")); n != 0 {
		t.Errorf("StartUnit calls = %d after Enable(now=false), want 0", n)
	}
}

func TestDisablePersistentFlags(t *testing.T) {
	f, c := newFakeBus()
	f.enabled["earlyoom.service"] = "enabled"
	if err := c.Disable("earlyoom", false); err != nil {
		t.Fatalf("Disable error: %v", err)
	}
	calls := f.findCalls(managerInterface + ".DisableUnitFiles")
	if len(calls) != 1 {
		t.Fatalf("DisableUnitFiles calls = %d, want 1", len(calls))
	}
	files, _ := calls[0].args[0].([]string)
	runtime, _ := calls[0].args[1].(bool)
	if len(files) != 1 || files[0] != "earlyoom.service" {
		t.Errorf("Disable files = %v, want [earlyoom.service]", files)
	}
	if runtime {
		t.Error("Disable runtime = true, want false")
	}
	if got := f.enabled["earlyoom.service"]; got != "disabled" {
		t.Errorf("enabled after Disable = %q, want disabled", got)
	}
}

func TestEnableNow(t *testing.T) {
	f, c := newFakeBus()
	if err := c.Enable("spark-cpu-performance.service", true); err != nil {
		t.Fatalf("Enable(now) error: %v", err)
	}
	starts := f.findCalls(managerInterface + ".StartUnit")
	if len(starts) != 1 {
		t.Fatalf("StartUnit calls = %d, want 1", len(starts))
	}
	name, _ := starts[0].args[0].(string)
	mode, _ := starts[0].args[1].(string)
	if name != "spark-cpu-performance.service" || mode != "replace" {
		t.Errorf("StartUnit args = (%q, %q), want (spark-cpu-performance.service, replace)", name, mode)
	}
	if got := f.active["spark-cpu-performance.service"]; got != "active" {
		t.Errorf("active after Enable(now) = %q, want active", got)
	}
}

func TestEnableNowAlreadyActive(t *testing.T) {
	f, c := newFakeBus()
	f.active["earlyoom.service"] = "active"
	if err := c.Enable("earlyoom", true); err != nil {
		t.Fatalf("Enable(now, already active) error: %v", err)
	}
	if got := f.active["earlyoom.service"]; got != "active" {
		t.Errorf("active = %q, want active", got)
	}
}

func TestDisableNow(t *testing.T) {
	f, c := newFakeBus()
	f.active["earlyoom.service"] = "active"
	if err := c.Disable("earlyoom", true); err != nil {
		t.Fatalf("Disable(now) error: %v", err)
	}
	stops := f.findCalls(managerInterface + ".StopUnit")
	if len(stops) != 1 {
		t.Fatalf("StopUnit calls = %d, want 1", len(stops))
	}
	mode, _ := stops[0].args[1].(string)
	if mode != "replace" {
		t.Errorf("StopUnit mode = %q, want replace", mode)
	}
	if got := f.active["earlyoom.service"]; got != "inactive" {
		t.Errorf("active after Disable(now) = %q, want inactive", got)
	}
}

func TestRestartActiveAndInactive(t *testing.T) {
	f, c := newFakeBus()
	f.active["spark-gpu-persistence.service"] = "active"
	if err := c.Restart("spark-gpu-persistence.service"); err != nil {
		t.Fatalf("Restart(active) error: %v", err)
	}
	restarts := f.findCalls(managerInterface + ".RestartUnit")
	if len(restarts) != 1 {
		t.Fatalf("RestartUnit calls = %d, want 1", len(restarts))
	}
	if n := len(f.findCalls(managerInterface + ".StartUnit")); n != 0 {
		t.Errorf("StartUnit calls = %d, want 0 (Restart must not degrade to StartUnit)", n)
	}
	mode, _ := restarts[0].args[1].(string)
	if mode != "replace" {
		t.Errorf("RestartUnit mode = %q, want replace", mode)
	}
	if got := f.active["spark-gpu-persistence.service"]; got != "active" {
		t.Errorf("active after Restart = %q, want active", got)
	}

	f2, c2 := newFakeBus()
	if err := c2.Restart("earlyoom"); err != nil {
		t.Fatalf("Restart(inactive) error: %v", err)
	}
	if f2.active["earlyoom.service"] != "active" {
		t.Error("Restart(inactive) did not start the unit")
	}
}

func TestJobFailure(t *testing.T) {
	f, c := newFakeBus()
	f.jobResult = "failed"
	if err := c.Restart("docker"); err == nil {
		t.Error("Restart with job failed = nil, want error")
	}
	f2, c2 := newFakeBus()
	f2.jobResult = "dependency"
	if err := c2.Restart("docker"); err == nil {
		t.Error("Restart with job dependency = nil, want error")
	}
	f3, c3 := newFakeBus()
	f3.jobResult = "skipped"
	if err := c3.Restart("docker"); err == nil {
		t.Error("Restart with job skipped = nil, want error")
	}
}

func TestJobWaitIgnoresUnrelated(t *testing.T) {
	f, c := newFakeBus()
	f.extraJobs = 2
	if err := c.Restart("docker"); err != nil {
		t.Fatalf("Restart with unrelated jobs error: %v", err)
	}
	if f.active["docker.service"] != "active" {
		t.Error("Restart did not start docker")
	}
}

func TestReload(t *testing.T) {
	f, c := newFakeBus()
	if err := c.Reload(); err != nil {
		t.Fatalf("Reload error: %v", err)
	}
	if err := c.DaemonReload(); err != nil {
		t.Fatalf("DaemonReload error: %v", err)
	}
	if n := len(f.findCalls(managerInterface + ".Reload")); n != 2 {
		t.Errorf("Reload calls = %d, want 2", n)
	}
	f.reloadErr = dbus.NewError("org.freedesktop.systemd1.ReloadFailed", []any{"fake"})
	if err := c.Reload(); err == nil {
		t.Error("Reload with manager error = nil, want error")
	}
}

func TestEnableDisableErrors(t *testing.T) {
	f, c := newFakeBus()
	f.enableErr = errors.New("fake enable failure")
	if err := c.Enable("docker", false); err == nil {
		t.Error("Enable with bus error = nil, want error")
	}
	f.enableErr = nil
	f.enableChangeError = true
	if err := c.Enable("docker", false); err == nil {
		t.Error("Enable with error change = nil, want error")
	}
	f.enableChangeError = false
	f.disableErr = errors.New("fake disable failure")
	if err := c.Disable("docker", false); err == nil {
		t.Error("Disable with bus error = nil, want error")
	}
}

func TestInvalidUnits(t *testing.T) {
	f, c := newFakeBus()
	for _, unit := range []string{"", "a b", "foo/bar", "foo\nbar", "foo\tbar"} {
		if _, err := c.IsEnabled(unit); err == nil {
			t.Errorf("IsEnabled(%q) = nil, want error", unit)
		}
		if _, err := c.IsActive(unit); err == nil {
			t.Errorf("IsActive(%q) = nil, want error", unit)
		}
		if _, _, err := c.Capture(unit); err == nil {
			t.Errorf("Capture(%q) = nil, want error", unit)
		}
		if err := c.Enable(unit, false); err == nil {
			t.Errorf("Enable(%q) = nil, want error", unit)
		}
		if err := c.Disable(unit, false); err == nil {
			t.Errorf("Disable(%q) = nil, want error", unit)
		}
		if err := c.Restart(unit); err == nil {
			t.Errorf("Restart(%q) = nil, want error", unit)
		}
	}
	if len(f.calls) != 0 {
		t.Errorf("invalid units caused %d D-Bus calls, want 0", len(f.calls))
	}
}

func TestSocketTimerUnits(t *testing.T) {
	f, c := newFakeBus()
	f.enabled["systemd-oomd.socket"] = "enabled"
	f.active["fstrim.timer"] = "active"
	got, err := c.IsEnabled("systemd-oomd.socket")
	if err != nil || got != "enabled" {
		t.Errorf("IsEnabled(socket) = (%q, %v), want (enabled, nil)", got, err)
	}
	ok, err := c.IsActive("fstrim.timer")
	if err != nil || !ok {
		t.Errorf("IsActive(timer) = (%v, %v), want (true, nil)", ok, err)
	}
}

func TestWaitJobClosedChannel(t *testing.T) {
	ch := make(chan *dbus.Signal)
	close(ch)
	err := waitJob(ch, "/org/freedesktop/systemd1/job/1", "RestartUnit", "docker.service", false)
	if err == nil {
		t.Error("waitJob(closed) = nil, want error")
	}
}

func TestRelease(t *testing.T) {
	f, c := newFakeBus()
	if err := c.Release(); err != nil {
		t.Fatalf("Release error: %v", err)
	}
	if !f.closed {
		t.Error("Release did not close the fake bus")
	}
	var zero Client
	if err := zero.Release(); err != nil {
		t.Errorf("zero Client Release error: %v", err)
	}
}

func TestRuntimeMaskAndUnitReload(t *testing.T) {
	f, client := newFakeBus()
	f.enabled["ssh.service"] = "enabled"
	f.active["ssh.service"] = "active"
	if err := client.ChangeUnitFile("ssh", "mask", true); err != nil {
		t.Fatal(err)
	}
	got, err := client.IsEnabled("ssh")
	if err != nil || got != "masked-runtime" {
		t.Fatalf("enablement = %q, %v", got, err)
	}
	if err := client.ChangeUnitFile("ssh", "unmask", true); err != nil {
		t.Fatal(err)
	}
	if err := client.ReloadUnit("ssh"); err != nil {
		t.Fatal(err)
	}
	f.jobResult = "failed"
	if err := client.ReloadUnit("ssh"); err == nil {
		t.Fatal("a failed reload job reported success")
	}
}
