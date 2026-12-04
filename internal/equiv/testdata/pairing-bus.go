// Private pairing fixture for systemd and Netplan D-Bus methods. The
// fixture checks these calls against the same namespace as the Bash tools.
package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync/atomic"

	"github.com/godbus/dbus/v5"
	"github.com/godbus/dbus/v5/prop"
)

const (
	systemd = "org.freedesktop.systemd1"
	manager = systemd + ".Manager"
	path    = dbus.ObjectPath("/org/freedesktop/systemd1")
	unit    = dbus.ObjectPath("/org/freedesktop/systemd1/unit/fixture")
	netplan = "io.netplan.Netplan"
	state   = "/run/dgx-fixture"
)

var fixtureUnit = regexp.MustCompile(`^spark-(pair-mesh|mesh-probe)-[a-f0-9]{32}\.(timer|service)$`)

type busFixture struct {
	conn *dbus.Conn
	job  atomic.Uint32
}

type property struct {
	Name  string
	Value dbus.Variant
}

type auxiliary struct {
	Name       string
	Properties []property
}

type fileChange struct {
	Kind, File, Target string
}

func (b *busFixture) Subscribe() *dbus.Error   { return nil }
func (b *busFixture) Unsubscribe() *dbus.Error { return nil }
func (b *busFixture) Reload() *dbus.Error      { return nil }

func failed(err error) *dbus.Error {
	if err == nil {
		return nil
	}
	fmt.Fprintln(os.Stderr, err)
	return dbus.MakeFailedError(err)
}

func (b *busFixture) EnableUnitFiles(names []string, runtime, force bool) (bool, []fileChange, *dbus.Error) {
	if runtime || force || len(names) != 1 || !fixtureUnit.MatchString(names[0]) {
		return false, nil, failed(fmt.Errorf("invalid fixture enable request: %v", names))
	}
	file := filepath.Join("/etc/systemd/system", names[0])
	link := filepath.Join("/etc/systemd/system/timers.target.wants", names[0])
	if _, err := os.Stat(file); err != nil {
		return false, nil, failed(err)
	}
	if err := os.Symlink(file, link); err != nil && !os.IsExist(err) {
		return false, nil, failed(err)
	}
	return true, []fileChange{{"symlink", link, file}}, nil
}

func (b *busFixture) DisableUnitFiles(names []string, runtime bool) ([]fileChange, *dbus.Error) {
	if runtime || len(names) != 1 || !fixtureUnit.MatchString(names[0]) {
		return nil, failed(fmt.Errorf("invalid fixture disable request: %v", names))
	}
	link := filepath.Join("/etc/systemd/system/timers.target.wants", names[0])
	if err := os.Remove(link); err != nil && !os.IsNotExist(err) {
		return nil, failed(err)
	}
	return []fileChange{{"unlink", link, ""}}, nil
}

func (b *busFixture) jobDone(name string) (dbus.ObjectPath, *dbus.Error) {
	id := b.job.Add(1)
	job := dbus.ObjectPath(fmt.Sprintf("/org/freedesktop/systemd1/job/%d", id))
	return job, failed(b.conn.Emit(path, manager+".JobRemoved", id, job, name, "done"))
}

func (b *busFixture) StartUnit(name, mode string) (dbus.ObjectPath, *dbus.Error) {
	if !fixtureUnit.MatchString(name) || mode != "replace" || !strings.HasSuffix(name, ".timer") {
		return "", failed(fmt.Errorf("invalid fixture timer start %s", name))
	}
	if err := exec.Command("systemctl", "enable", "--now", name).Run(); err != nil {
		return "", failed(err)
	}
	return b.jobDone(name)
}

func (b *busFixture) StopUnit(name, mode string) (dbus.ObjectPath, *dbus.Error) {
	if !fixtureUnit.MatchString(name) || mode != "replace" {
		return "", failed(fmt.Errorf("invalid fixture stop %s", name))
	}
	if _, err := os.Stat(filepath.Join(state, name)); os.IsNotExist(err) {
		return "", dbus.NewError(systemd+".NoSuchUnit", []any{name})
	} else if err != nil {
		return "", failed(err)
	}
	args := []string{"stop", name}
	if strings.HasSuffix(name, ".timer") {
		args = []string{"disable", "--now", name}
	}
	if err := exec.Command("systemctl", args...).Run(); err != nil {
		return "", failed(err)
	}
	return b.jobDone(name)
}

func (b *busFixture) GetUnit(name string) (dbus.ObjectPath, *dbus.Error) {
	if !fixtureUnit.MatchString(name) {
		return "", failed(fmt.Errorf("invalid fixture unit request %s", name))
	}
	if _, err := os.Stat(filepath.Join(state, name)); os.IsNotExist(err) {
		return "", dbus.NewError(systemd+".NoSuchUnit", []any{name})
	} else if err != nil {
		return "", failed(err)
	}
	return unit, nil
}

func (b *busFixture) StartTransientUnit(name, mode string, properties []property, aux []auxiliary) (dbus.ObjectPath, *dbus.Error) {
	if !fixtureUnit.MatchString(name) || mode != "fail" || !strings.HasPrefix(name, "spark-mesh-probe-") || len(aux) != 0 {
		return "", failed(fmt.Errorf("unexpected fixture transient unit %s", name))
	}
	values := map[string]dbus.Variant{}
	for _, p := range properties {
		values[p.Name] = p.Value
	}
	execValue, ok := values["ExecStartEx"]
	if !ok {
		execValue = values["ExecStart"]
	}
	rows, ok := execValue.Value().([][]any)
	if !ok || len(rows) != 1 || len(rows[0]) != 3 {
		return "", failed(fmt.Errorf("invalid fixture ExecStart for %s", name))
	}
	argv, ok := rows[0][1].([]string)
	const raw = uint64(1) << 13
	if !ok || len(argv) != 3 || argv[1] != "_mesh-probe" || values["Type"].Value() != "exec" ||
		values["User"].Value() != "1000" || values["Group"].Value() != "1000" ||
		values["NoNewPrivileges"].Value() != true || values["CapabilityBoundingSet"].Value() != raw ||
		values["AmbientCapabilities"].Value() != raw || values["RuntimeMaxUSec"].Value() != uint64(630000000) {
		return "", failed(fmt.Errorf("unexpected fixture probe authority or arguments: %v", values))
	}
	args := append([]string{"--unit=" + strings.TrimSuffix(name, ".service"), "--uid=1000", "--gid=1000", "--"}, argv...)
	if err := exec.Command("systemd-run", args...).Run(); err != nil {
		return "", failed(err)
	}
	return b.jobDone(name)
}

func (b *busFixture) Apply() (bool, *dbus.Error) {
	data, err := exec.Command("netplan", "apply").CombinedOutput()
	if err != nil {
		return false, failed(fmt.Errorf("fixture Netplan apply: %w: %s", err, data))
	}
	return true, nil
}

func run() error {
	conn, err := dbus.ConnectSystemBus()
	if err != nil {
		return err
	}
	defer conn.Close()
	b := &busFixture{conn: conn}
	if err := conn.Export(b, path, manager); err != nil {
		return err
	}
	if err := conn.Export(b, "/io/netplan/Netplan", netplan); err != nil {
		return err
	}
	if _, err := prop.Export(conn, unit, prop.Map{systemd + ".Unit": {"ActiveState": {Value: "active"}}}); err != nil {
		return err
	}
	for _, name := range []string{systemd, netplan} {
		reply, err := conn.RequestName(name, dbus.NameFlagDoNotQueue)
		if err != nil || reply != dbus.RequestNameReplyPrimaryOwner {
			return fmt.Errorf("claim %s: %d %v", name, reply, err)
		}
	}
	if err := os.WriteFile(filepath.Join(state, "bus-ready"), nil, 0o600); err != nil {
		return err
	}
	<-conn.Context().Done()
	return conn.Context().Err()
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
