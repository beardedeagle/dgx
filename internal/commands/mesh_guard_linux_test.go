package commands

import (
	"errors"
	"net/netip"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/beardedeagle/dgx/internal/netlink"
	"golang.org/x/sys/unix"
)

const meshFixtureSync = "network:\n  version: 2\n  renderer: networkd\n  ethernets:\n    lo:\n      dhcp4: no\n      mtu: 1500\n      addresses: [10.160.0.1/30]\n"

type meshFixtureSystemd struct{ active bool }

func (s *meshFixtureSystemd) IsActive(string) (bool, error) { return s.active, nil }
func (s *meshFixtureSystemd) Enable(string, bool) error     { s.active = true; return nil }
func (s *meshFixtureSystemd) Disable(string, bool) error    { s.active = false; return nil }
func (*meshFixtureSystemd) Reload() error                   { return nil }

func meshGuardFixture(t *testing.T) (meshGuard, func() bool) {
	t.Helper()
	root := t.TempDir()
	g := meshGuard{
		store: filepath.Join(root, "store"), sourceRoot: root, executable: "/proc/self/exe",
		direct:   filepath.Join(root, "etc/netplan/40-spark-direct.yaml"),
		syncFile: filepath.Join(root, "etc/netplan/99-nvidia-sync-cluster.yaml"),
		units:    filepath.Join(root, "systemd"), wait: 0,
	}
	for _, dir := range []string{g.store, filepath.Dir(g.direct), filepath.Join(g.units, "timers.target.wants")} {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(g.syncFile, []byte(meshFixtureSync), 0o640); err != nil {
		t.Fatal(err)
	}
	services := &meshFixtureSystemd{}
	g.withSystemd = func(action func(meshServiceControl) error) error { return action(services) }
	g.ports = func(bool) (map[string]string, error) { return map[string]string{"lo": "mlx5_0"}, nil }
	g.routes = func(bool) ([]netlink.Route, error) {
		return []netlink.Route{{Destination: netip.MustParsePrefix("0.0.0.0/0"), Output: 1, Table: netlink.TableMain}}, nil
	}
	g.devices = func() ([]meshNIC, error) {
		direct, sync, err := g.currentFiles()
		if err != nil {
			return nil, err
		}
		if direct == nil {
			direct = sync
		}
		rails, err := meshConfiguredRails(direct)
		if err != nil {
			return nil, err
		}
		const flags = unix.IFF_UP | unix.IFF_LOWER_UP
		lo := rails["lo"]
		var addrs []netlink.Addr
		for _, addr := range lo.Addresses {
			prefix := netip.MustParsePrefix(addr)
			addrs = append(addrs, netlink.Addr{Index: 2, IPv4: prefix.Addr().String(), PrefixLen: uint8(prefix.Bits())})
		}
		return []meshNIC{
			{Link: netlink.Link{Index: 1, Name: "mgmt0", Type: unix.ARPHRD_ETHER, Flags: flags}, Addrs: []netlink.Addr{{Index: 1, IPv4: "192.0.2.1", PrefixLen: 24}}},
			{Link: netlink.Link{Index: 2, Name: "lo", Flags: flags, MTU: lo.MTU}, Addrs: addrs},
		}, nil
	}
	g.applyNetplan = func() error {
		if actual, err := meshRead(g.direct); err != nil || actual != nil && !services.active {
			t.Fatal("Netplan candidate applied without an armed watchdog")
		}
		return nil
	}
	g.run = func(_ time.Duration, name string, args ...string) ([]byte, error) {
		switch {
		case name == "netplan" && args[0] == "get":
			scratch := strings.TrimPrefix(args[1], "--root-dir=")
			for _, path := range []string{g.direct, g.syncFile} {
				raw, err := os.ReadFile(filepath.Join(scratch, "etc/netplan", filepath.Base(path)))
				if err == nil {
					return raw, nil
				}
				if !errors.Is(err, os.ErrNotExist) {
					return nil, err
				}
			}
			return []byte("{}"), nil
		case name == "netplan" && args[0] == "generate":
			return nil, nil
		default:
			t.Fatalf("unexpected tool invocation %s %v", name, args)
			return nil, nil
		}
	}
	return g, func() bool { return services.active }
}

func TestMeshGuardRestoresExpiredPreparedRunAndAcceptsLateDecision(t *testing.T) {
	g, armed := meshGuardFixture(t)
	if err := unix.Setxattr(g.syncFile, "user.dgx-fixture", []byte("preimage"), 0); err != nil {
		t.Fatal(err)
	}
	id := strings.Repeat("a", 32)
	run := func(action string) {
		t.Helper()
		if err := g.locked(action, id, nil, nil); err != nil {
			t.Fatalf("%s: %v", action, err)
		}
	}
	stage := strings.NewReader("lo\t10.160.0.1/30\t9000")
	if err := g.locked("stage", id, []string{"1", "192.0.2.1"}, stage); err != nil {
		t.Fatal(err)
	}
	run("apply")
	if !armed() {
		t.Fatal("direct candidate lacks its watchdog")
	}
	if raw, err := meshRead(g.syncFile); err != nil || raw != nil {
		t.Fatalf("Sync remained active during handoff: %s %v", raw, err)
	}
	run("prepare")
	boot, _, err := meshBootTime()
	if err != nil {
		t.Fatal(err)
	}
	if err := meshWriteJSON(filepath.Join(g.store, id, "state"), meshPhase{Phase: "prepared", Boot: boot}); err != nil {
		t.Fatal(err)
	}
	run("expire")
	if raw, err := meshRead(g.syncFile); err != nil || string(raw) != meshFixtureSync {
		t.Fatalf("watchdog did not restore Sync bytes: %s %v", raw, err)
	}
	if raw, err := meshRead(g.direct); err != nil || raw != nil {
		t.Fatalf("watchdog left its candidate live: %s %v", raw, err)
	}
	run("commit")
	run("commit")
	if armed() {
		t.Fatal("watchdog remained active after acceptance")
	}
	if err := g.locked("remove", "", nil, nil); err != nil {
		t.Fatal(err)
	}
	if raw, err := meshRead(g.syncFile); err != nil || string(raw) != meshFixtureSync {
		t.Fatalf("removal lost the Sync snapshot: %s %v", raw, err)
	}
	info, err := os.Stat(g.syncFile)
	if err != nil || info.Mode().Perm() != 0o640 {
		t.Fatalf("Sync file attributes not restored: %v %v", info, err)
	}
	attribute := make([]byte, 32)
	if n, err := unix.Getxattr(g.syncFile, "user.dgx-fixture", attribute); err != nil || string(attribute[:n]) != "preimage" {
		t.Fatalf("Sync extended attribute not restored: %v", err)
	}
	if _, err := os.Stat(g.direct); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("direct file still exists after removal: %v", err)
	}
}

func TestMeshGuardPreservesExternallyEditedNetplan(t *testing.T) {
	g, armed := meshGuardFixture(t)
	id := strings.Repeat("b", 32)
	if err := g.locked("stage", id, []string{"1", "192.0.2.1"}, strings.NewReader("lo\t10.160.0.1/30\t9000")); err != nil {
		t.Fatal(err)
	}
	if err := g.locked("apply", id, nil, nil); err != nil {
		t.Fatal(err)
	}
	const edited = "network: {version: 2}\n"
	if err := os.WriteFile(g.direct, []byte(edited), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := g.locked("abort", id, nil, nil); err == nil {
		t.Fatal("abort overwrote an administrator's edit")
	}
	if raw, err := meshRead(g.direct); err != nil || string(raw) != edited || !armed() {
		t.Fatalf("admin bytes or recovery changed after refused abort: %q %v", raw, err)
	}
	active, err := meshRead(filepath.Join(g.store, "active"))
	if err != nil || string(active) != id {
		t.Fatalf("refused abort lost its recovery owner: %q %v", active, err)
	}
}

func TestMeshProbeDoesNotAcceptAnUnauthenticatedNeighbor(t *testing.T) {
	key := []byte("1234567812345678")
	mac := []byte{2, 0, 0, 0, 0, 1}
	frame := meshFrame(key, mac)
	if name, ok := readMeshFrame(frame, key); !ok || name != "02:00:00:00:00:01" {
		t.Fatalf("authenticated neighbor = %q, %v", name, ok)
	}
	frame[10]++
	if _, ok := readMeshFrame(frame, key); ok {
		t.Fatal("accepted a frame with a forged source MAC")
	}
}
