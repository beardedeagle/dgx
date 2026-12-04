package commands

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/netip"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/systemd"
	"github.com/beardedeagle/dgx/internal/tx"
	"go.yaml.in/yaml/v3"
	"golang.org/x/sys/unix"
)

const meshLease = 15 * time.Minute

type meshGuard struct {
	store, direct, syncFile, units string
	executable                     string
	sourceRoot                     string
	run                            func(time.Duration, string, ...string) ([]byte, error)
	wait                           time.Duration
	devices                        func() ([]meshNIC, error)
	routes                         func(bool) ([]netlink.Route, error)
	ports                          func(bool) (map[string]string, error)
	applyNetplan                   func() error
	withSystemd                    func(func(meshServiceControl) error) error
}

type meshServiceControl interface {
	IsActive(string) (bool, error)
	Enable(string, bool) error
	Disable(string, bool) error
	Reload() error
}

func withMeshSystemd(action func(systemd.Client) error) error {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	client, err := systemd.NewContext(ctx)
	if err != nil {
		return err
	}
	defer func() { _ = client.Release() }()
	return action(client)
}

type meshBinding struct {
	Interface string `json:"interface"`
	Address   string `json:"address"`
	Prefix    int    `json:"prefix"`
}

type meshRail struct {
	Addresses []string `json:"addresses"`
	MTU       int      `json:"mtu"`
	Up        bool     `json:"up"`
}

type meshOwner struct {
	Run        string              `json:"run"`
	Candidate  string              `json:"candidate"`
	Original   map[string]meshRail `json:"original"`
	SyncSHA256 *string             `json:"sync_sha256"`
	Management meshBinding         `json:"management"`
}

type meshPhase struct {
	Phase    string  `json:"phase"`
	Deadline float64 `json:"deadline"`
	Expires  float64 `json:"expires"`
	Boot     string  `json:"boot"`
}

type meshNIC struct {
	netlink.Link
	Addrs []netlink.Addr
}

// MeshGuard applies a root-owned local fabric action. The stage action
// reads tab-separated rows on stdin. All other actions use persisted state.
func MeshGuard(args []string, stdin io.Reader, stderr io.Writer) int {
	if os.Geteuid() != 0 {
		return requireFail(stderr, "mesh Netplan requires root")
	}
	if len(args) < 2 {
		return requireFail(stderr, "mesh Netplan requires an action and transaction ID")
	}
	action, id := args[0], args[1]
	if err := os.Setenv("PATH", "/usr/sbin:/usr/bin:/sbin:/bin"); err != nil {
		return requireFail(stderr, err.Error())
	}
	if err := os.Unsetenv("DBUS_SYSTEM_BUS_ADDRESS"); err != nil {
		return requireFail(stderr, err.Error())
	}
	unix.Umask(0o077)
	if err, handled := meshRootAction(action, id, args[2:]); handled {
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		return 0
	}
	switch action {
	case "stage":
		if len(args) != 4 {
			return requireFail(stderr, "mesh stage requires takeover flag and management address")
		}
	case "remove", "apply", "prepare", "expire", "commit", "abort":
		if len(args) != 2 {
			return requireFail(stderr, "unexpected mesh Netplan arguments")
		}
	default:
		return requireFail(stderr, "unknown mesh Netplan action")
	}
	if (action != "remove" && !tx.ValidRunID(id)) || (action == "remove" && id != "") {
		return requireFail(stderr, "invalid mesh transaction ID")
	}
	guard := meshGuard{
		store: meshStoreDir, direct: directNetplan, syncFile: syncNetplanFile, units: "/etc/systemd/system",
		executable: "/proc/self/exe", wait: 30 * time.Second,
		devices: meshDevices, routes: netlink.Routes, ports: meshRoCEPorts, applyNetplan: applyNetplanDBus,
		withSystemd: func(action func(meshServiceControl) error) error {
			return withMeshSystemd(func(client systemd.Client) error { return action(client) })
		},
		run: func(limit time.Duration, name string, args ...string) ([]byte, error) {
			ctx, cancel := context.WithTimeout(context.Background(), limit)
			defer cancel()
			out, serr, code, err := (realRunner{probeContext: ctx}).localRun(name, args, nil, nil)
			if err != nil || code != 0 {
				return nil, fmt.Errorf("%s (exit %d): %s %v", name, code, trimmedErr(serr), err)
			}
			return []byte(out), nil
		},
	}
	if err := guard.locked(action, id, args[2:], stdin); err != nil {
		return requireFail(stderr, "mesh Netplan: "+err.Error())
	}
	return 0
}

func (g meshGuard) locked(action, id string, args []string, stdin io.Reader) error {
	if err := os.Mkdir(g.store, 0o700); err != nil && !errors.Is(err, os.ErrExist) {
		return err
	}
	info, err := os.Lstat(g.store)
	if err != nil {
		return err
	}
	if !info.IsDir() || info.Mode().Perm()&0o077 != 0 || int(info.Sys().(*syscall.Stat_t).Uid) != os.Geteuid() {
		return fmt.Errorf("untrusted mesh recovery directory")
	}
	fd, err := unix.Open(filepath.Join(g.store, "lock"), unix.O_RDWR|unix.O_CREAT|unix.O_NOFOLLOW|unix.O_CLOEXEC, 0o600)
	if err != nil {
		return err
	}
	defer func() { _ = unix.Close(fd) }()
	if err := unix.Flock(fd, unix.LOCK_EX); err != nil {
		return err
	}
	return g.operate(action, id, args, stdin)
}

func meshRead(path string) ([]byte, error) {
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Mode().Perm()&0o022 != 0 || int(info.Sys().(*syscall.Stat_t).Uid) != os.Geteuid() {
		return nil, fmt.Errorf("untrusted configuration file: %s", path)
	}
	return os.ReadFile(path)
}

func meshDigest(raw []byte) *string {
	if raw == nil {
		return nil
	}
	digest := sha256Hex(raw)
	return &digest
}

func meshSameFile(a, b []byte) bool {
	return (a == nil) == (b == nil) && bytes.Equal(a, b)
}

func meshSyncDir(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()
	return f.Sync()
}

func meshUnlink(path string) error {
	if err := os.Remove(path); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	return meshSyncDir(filepath.Dir(path))
}

func meshWriteJSON(path string, value any) error {
	raw, err := json.Marshal(value)
	if err != nil {
		return err
	}
	return atomic.Publish(path, raw, "")
}

func meshDecode(raw []byte, target any) error {
	if len(raw) == 0 {
		return fmt.Errorf("missing recovery data")
	}
	return json.Unmarshal(raw, target)
}

func (g meshGuard) copyFile(dst, src string) error {
	source, err := openMeshCopy(src)
	if errors.Is(err, os.ErrNotExist) {
		return meshUnlink(dst)
	}
	if err != nil {
		return err
	}
	defer func() { _ = source.Close() }()
	info, err := source.Stat()
	if err != nil {
		return err
	}
	stat := info.Sys().(*syscall.Stat_t)
	if !info.Mode().IsRegular() || info.Mode().Perm()&0o022 != 0 || int(stat.Uid) != os.Geteuid() {
		return fmt.Errorf("untrusted configuration file: %s", src)
	}
	data, err := io.ReadAll(source)
	if err != nil {
		return err
	}
	dir := filepath.Dir(dst)
	tmp, err := os.CreateTemp(dir, ".mesh-copy-*")
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(tmp.Name()) }()
	defer func() { _ = tmp.Close() }()
	if _, err := tmp.Write(data); err != nil {
		return err
	}
	if err := tmp.Chown(int(stat.Uid), int(stat.Gid)); err != nil {
		return err
	}
	if err := unix.Fchmod(int(tmp.Fd()), stat.Mode&0o7777); err != nil {
		return err
	}
	if err := copyMeshXattrs(int(tmp.Fd()), int(source.Fd())); err != nil {
		return err
	}
	if err := unix.UtimesNano(tmp.Name(), []unix.Timespec{
		unix.NsecToTimespec(stat.Atim.Nano()), unix.NsecToTimespec(stat.Mtim.Nano()),
	}); err != nil {
		return err
	}
	if err := tmp.Sync(); err != nil {
		return err
	}
	if err := os.Rename(tmp.Name(), dst); err != nil {
		return err
	}
	if err := meshSyncDir(dir); err != nil {
		return err
	}
	verify, err := openMeshCopy(dst)
	if err != nil {
		return fmt.Errorf("verify restored %s: %w", dst, err)
	}
	defer func() { _ = verify.Close() }()
	actual, err := io.ReadAll(verify)
	if err != nil || !bytes.Equal(actual, data) {
		return fmt.Errorf("verify restored %s: %v", dst, err)
	}
	return nil
}

func openMeshCopy(path string) (*os.File, error) {
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_CLOEXEC|unix.O_NOFOLLOW|unix.O_NOATIME|unix.O_NONBLOCK, 0)
	if err != nil {
		return nil, fmt.Errorf("open Netplan preimage %s: %w", path, err)
	}
	return os.NewFile(uintptr(fd), path), nil
}

func copyMeshXattrs(dst, src int) error {
	n, err := unix.Flistxattr(src, nil)
	if errors.Is(err, unix.ENOTSUP) || err == nil && n == 0 {
		return nil
	}
	if err != nil {
		return err
	}
	names := make([]byte, n)
	n, err = unix.Flistxattr(src, names)
	if err != nil {
		return err
	}
	for name := range strings.SplitSeq(string(names[:n]), "\x00") {
		if name == "" {
			continue
		}
		n, err := unix.Fgetxattr(src, name, nil)
		if err != nil {
			return err
		}
		data := make([]byte, n)
		n, err = unix.Fgetxattr(src, name, data)
		if err != nil {
			return err
		}
		if n > len(data) {
			return fmt.Errorf("netplan: preimage attribute changed: %s", name)
		}
		if err := unix.Fsetxattr(dst, name, data[:n], 0); err != nil {
			return err
		}
	}
	return nil
}

func (g meshGuard) operate(action, id string, args []string, stdin io.Reader) error {
	ownerPath := filepath.Join(g.store, "owner.json")
	baseline := filepath.Join(g.store, "original-sync.yaml")
	activePath := filepath.Join(g.store, "active")
	record, err := meshRead(ownerPath)
	if err != nil {
		return err
	}
	var owner meshOwner
	if record != nil {
		if err := meshDecode(record, &owner); err != nil {
			return fmt.Errorf("invalid mesh owner: %w", err)
		}
		if !tx.ValidRunID(owner.Run) || owner.Candidate == "" || owner.Original == nil {
			return fmt.Errorf("invalid direct mesh ownership record")
		}
		saved, err := meshRead(baseline)
		if err != nil || !reflect.DeepEqual(meshDigest(saved), owner.SyncSHA256) {
			return fmt.Errorf("original Sync snapshot is missing or changed: %v", err)
		}
	}
	reservation, err := meshRead(activePath)
	if err != nil {
		return err
	}
	active := string(reservation)
	if reservation != nil && !tx.ValidRunID(active) {
		return fmt.Errorf("invalid direct mesh transaction record")
	}
	if action == "remove" {
		if active != "" {
			return fmt.Errorf("mesh transaction %s requires recovery", active)
		}
		return g.remove(owner)
	}
	dir := filepath.Join(g.store, id)
	info, err := os.Lstat(dir)
	hasDir := err == nil
	if hasDir && (!info.IsDir() || info.Mode().Perm()&0o077 != 0 || int(info.Sys().(*syscall.Stat_t).Uid) != os.Geteuid()) {
		return fmt.Errorf("untrusted mesh snapshot directory")
	}
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	receipt := filepath.Join(g.store, "accepted-"+id)
	committed, err := meshRead(receipt)
	if err != nil {
		return err
	}
	if active != "" && active != id {
		if action == "expire" || action == "abort" && !hasDir || action == "commit" && committed != nil {
			return nil
		}
		return fmt.Errorf("another mesh transaction owns this node: %s", active)
	}
	if action == "stage" && !hasDir && active == "" && committed == nil {
		return g.stage(id, args[0], args[1], stdin, owner)
	}
	if !hasDir {
		switch {
		case action == "abort" && active == id:
			return meshUnlink(activePath)
		case action == "abort" || action == "expire":
			return nil
		case action == "commit" && committed != nil:
			if owner.Run == id {
				return g.waitForManagement(owner.Management)
			}
			return nil
		}
	}
	if !hasDir || (active != id && (active != "" || action != "abort" && action != "commit")) {
		return fmt.Errorf("missing mesh guard for %s", id)
	}
	return g.recoverPhase(action, id, dir, owner, committed != nil)
}

func (g meshGuard) currentFiles() (direct, sync []byte, err error) {
	direct, err = meshRead(g.direct)
	if err != nil {
		return nil, nil, err
	}
	sync, err = meshRead(g.syncFile)
	return direct, sync, err
}

func (g meshGuard) stage(id, flag, address string, input io.Reader, owner meshOwner) error {
	old, sync, err := g.currentFiles()
	if err != nil {
		return err
	}
	if old != nil && (owner.Run == "" || !fabric.DirectNetplanSameOwned(old, []byte(owner.Candidate))) ||
		owner.Run != "" && (old == nil || sync != nil) {
		return fmt.Errorf("existing Netplan is outside mesh ownership")
	}
	if (flag != "0" && flag != "1") || (sync != nil && flag != "1") {
		return fmt.Errorf("NVIDIA Sync owns this fabric; explicit takeover required")
	}
	priorBytes := old
	if sync != nil {
		priorBytes = sync
	}
	prior, err := fabric.ParseDirectPrior(priorBytes)
	if err != nil {
		return err
	}
	managementIP, err := netip.ParseAddr(address)
	if err != nil || !managementIP.Is4() {
		return fmt.Errorf("invalid mesh management IPv4 address")
	}
	rows, err := io.ReadAll(io.LimitReader(input, 1<<20))
	if err != nil || len(rows) == 1<<20 {
		return fmt.Errorf("invalid mesh interface plan: %v", err)
	}
	links, err := fabric.ParseDirectRows(string(rows))
	if err != nil {
		return err
	}
	ports, err := g.ports(false)
	if err != nil {
		return err
	}
	deviceSet := make(map[string]bool)
	for name := range ports {
		deviceSet[name] = true
	}
	defaults, err := g.defaultDevices()
	if err != nil {
		return err
	}
	rendered, err := fabric.RenderDirectNetplan(links, prior, sync != nil, deviceSet, defaults)
	if err != nil {
		return err
	}
	candidate := []byte(rendered)
	wanted, err := meshConfiguredRails(candidate)
	if err != nil {
		return err
	}
	if len(wanted) != len(links) {
		return fmt.Errorf("rendered Netplan does not contain every selected fabric interface")
	}
	if err := g.preview(candidate, wanted); err != nil {
		return err
	}
	nics, err := g.devices()
	if err != nil {
		return err
	}
	control, ok := meshManagementBinding(managementIP.String(), nics)
	if !ok || deviceSet[control.Interface] {
		return fmt.Errorf("expected a distinct, active wired management IPv4 address")
	}
	kernel := meshRails(wanted, nics)
	if len(kernel) != len(wanted) {
		return fmt.Errorf("a selected fabric port disappeared during staging")
	}
	previous, err := meshConfiguredRails(priorBytes)
	if err != nil {
		return err
	}
	for name, config := range kernel {
		if !slices.Equal(config.Addresses, previous[name].Addresses) {
			return fmt.Errorf("live addresses on %s have no matching owned Netplan preimage", name)
		}
	}
	tmp, err := os.MkdirTemp(g.store, ".mesh-stage-")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(tmp) }()
	paths := map[string]string{"before": g.direct, "sync": g.syncFile}
	for snapshot, path := range paths {
		if err := g.copyFile(filepath.Join(tmp, snapshot), path); err != nil {
			return err
		}
	}
	if err := meshWriteJSON(filepath.Join(tmp, "management"), control); err != nil {
		return err
	}
	if err := meshWriteJSON(filepath.Join(tmp, "kernel"), kernel); err != nil {
		return err
	}
	if err := atomic.Publish(filepath.Join(tmp, "candidate"), candidate, ""); err != nil {
		return err
	}
	checksums := make(map[string]*string)
	for _, name := range []string{"before", "sync", "candidate", "kernel", "management"} {
		raw, err := meshRead(filepath.Join(tmp, name))
		if err != nil {
			return err
		}
		checksums[name] = meshDigest(raw)
	}
	if err := meshWriteJSON(filepath.Join(tmp, "checksums"), checksums); err != nil {
		return err
	}
	file, err := os.ReadFile(g.executable)
	if err != nil {
		return err
	}
	executable := filepath.Join(tmp, "guard")
	if err := atomic.Publish(executable, file, ""); err != nil {
		return err
	}
	if err := os.Chmod(executable, 0o700); err != nil {
		return err
	}
	guard, err := os.Open(executable)
	if err != nil {
		return err
	}
	defer func() { _ = guard.Close() }()
	if err := guard.Sync(); err != nil {
		return err
	}
	if err := meshWriteJSON(filepath.Join(tmp, "state"), meshPhase{Phase: "staged"}); err != nil {
		return err
	}
	if err := atomic.Publish(filepath.Join(g.store, "active"), []byte(id), ""); err != nil {
		return err
	}
	return atomic.PublishDir(tmp, filepath.Join(g.store, id))
}

type meshSnapshot struct {
	before, sync, candidate []byte
	kernel, wanted          map[string]meshRail
	management              meshBinding
}

func readMeshSnapshot(dir string) (meshSnapshot, error) {
	var snapshot meshSnapshot
	checkRaw, err := meshRead(filepath.Join(dir, "checksums"))
	if err != nil {
		return snapshot, err
	}
	var checks map[string]*string
	if err := meshDecode(checkRaw, &checks); err != nil {
		return snapshot, err
	}
	var kernel, management []byte
	for _, item := range []struct {
		name    string
		data    *[]byte
		present bool
	}{
		{"before", &snapshot.before, false}, {"sync", &snapshot.sync, false},
		{"candidate", &snapshot.candidate, true}, {"kernel", &kernel, true}, {"management", &management, true},
	} {
		raw, err := meshRead(filepath.Join(dir, item.name))
		want, declared := checks[item.name]
		if err != nil || !declared || !reflect.DeepEqual(want, meshDigest(raw)) || item.present && raw == nil {
			return snapshot, fmt.Errorf("required mesh snapshot is missing or changed: %s: %v", item.name, err)
		}
		*item.data = raw
	}
	if err := meshDecode(kernel, &snapshot.kernel); err != nil {
		return snapshot, err
	}
	if err := meshDecode(management, &snapshot.management); err != nil {
		return snapshot, err
	}
	snapshot.wanted, err = meshConfiguredRails(snapshot.candidate)
	if err == nil && (len(snapshot.wanted) == 0 || !slices.Equal(slices.Sorted(maps.Keys(snapshot.wanted)), slices.Sorted(maps.Keys(snapshot.kernel)))) {
		err = fmt.Errorf("invalid mesh rail snapshots")
	}
	return snapshot, err
}

func meshBootTime() (string, float64, error) {
	boot, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	if err != nil {
		return "", 0, err
	}
	var elapsed unix.Timespec
	if err := unix.ClockGettime(unix.CLOCK_BOOTTIME, &elapsed); err != nil {
		return "", 0, err
	}
	return strings.TrimSpace(string(boot)), float64(elapsed.Sec) + float64(elapsed.Nsec)/1e9, nil
}

func (g meshGuard) recoverPhase(action, id, dir string, owner meshOwner, accepted bool) error {
	phasePath := filepath.Join(dir, "state")
	raw, err := meshRead(phasePath)
	if err != nil {
		return err
	}
	var phase meshPhase
	if err := meshDecode(raw, &phase); err != nil {
		return err
	}
	snap, err := readMeshSnapshot(dir)
	if err != nil {
		return err
	}
	boot, uptime, err := meshBootTime()
	if err != nil {
		return err
	}
	now := float64(time.Now().Unix())
	expired := false
	switch phase.Phase {
	case "applying", "applied", "prepared":
		expired = phase.Boot == boot && uptime >= phase.Deadline ||
			phase.Boot != boot && (phase.Phase != "prepared" || now >= phase.Expires || uptime >= meshLease.Seconds())
	case "staged", "restored", "restored-prepared", "committing", "committed":
	default:
		return fmt.Errorf("invalid mesh phase %q", phase.Phase)
	}
	save := func(next string) error {
		return meshWriteJSON(phasePath, meshPhase{
			Phase: next, Boot: boot, Deadline: uptime + meshLease.Seconds(), Expires: now + meshLease.Seconds(),
		})
	}
	switch {
	case action == "apply" && phase.Phase == "staged":
		a, b, err := g.currentFiles()
		if err != nil || !meshSameFile(a, snap.before) || !meshSameFile(b, snap.sync) {
			return fmt.Errorf("Netplan changed since staging: %v", err) //nolint:staticcheck // command diagnostic
		}
		if err := g.preview(snap.candidate, snap.wanted); err != nil {
			return err
		}
		if err := g.waitForRails(snap.kernel, snap.management); err != nil {
			return err
		}
		if err := g.manageUnits(id, true); err != nil {
			return err
		}
		if err := save("applying"); err != nil {
			return err
		}
		if err := g.apply(dir, snap, true); err != nil {
			return err
		}
		return save("applied")
	case action == "expire":
		if !expired {
			return nil
		}
		if err := g.apply(dir, snap, false); err != nil {
			return err
		}
		if phase.Phase == "prepared" {
			return save("restored-prepared")
		}
		return save("restored")
	case action == "prepare" && (phase.Phase == "applied" || phase.Phase == "prepared") && !expired:
		a, b, err := g.currentFiles()
		if err != nil || !meshSameFile(a, snap.candidate) || b != nil {
			return fmt.Errorf("direct Netplan changed during verification: %v", err)
		}
		if err := g.withSystemd(func(client meshServiceControl) error { return meshTimerActive(client, "spark-pair-mesh-"+id+".timer") }); err != nil {
			return err
		}
		if err := g.waitForRails(snap.wanted, snap.management); err != nil {
			return err
		}
		return save("prepared")
	case action == "commit" && slices.Contains([]string{"prepared", "restored-prepared", "committing", "committed"}, phase.Phase):
		if phase.Phase != "committed" {
			if err := save("committing"); err != nil {
				return err
			}
			if err := g.apply(dir, snap, true); err != nil {
				return err
			}
			baseline := filepath.Join(g.store, "original-sync.yaml")
			if owner.Run == "" {
				if err := g.copyFile(baseline, filepath.Join(dir, "sync")); err != nil {
					return err
				}
			}
			sync, err := meshRead(baseline)
			if err != nil {
				return err
			}
			maps.Copy(snap.kernel, owner.Original)
			next := meshOwner{Run: id, Candidate: string(snap.candidate), Original: snap.kernel,
				SyncSHA256: meshDigest(sync), Management: snap.management}
			if err := meshWriteJSON(filepath.Join(g.store, "owner.json"), next); err != nil {
				return err
			}
			if err := save("committed"); err != nil {
				return err
			}
		} else if err := g.waitForManagement(snap.management); err != nil {
			return err
		}
		if err := atomic.Publish(filepath.Join(g.store, "accepted-"+id), nil, ""); err != nil {
			return err
		}
	case action == "abort" && !accepted && phase.Phase != "committing" && phase.Phase != "committed":
		if phase.Phase != "staged" && phase.Phase != "restored" && phase.Phase != "restored-prepared" {
			if err := g.apply(dir, snap, false); err != nil {
				return err
			}
			if err := save("restored"); err != nil {
				return err
			}
		} else if err := g.waitForManagement(snap.management); err != nil {
			return err
		}
	default:
		return fmt.Errorf("mesh %s refused in %s phase (deadline expired: %t)", action, phase.Phase, expired)
	}
	if err := g.manageUnits(id, false); err != nil {
		return err
	}
	if err := meshUnlink(filepath.Join(g.store, "active")); err != nil {
		return err
	}
	if err := os.RemoveAll(dir); err != nil {
		return err
	}
	return meshSyncDir(g.store)
}

func (g meshGuard) apply(dir string, snap meshSnapshot, forward bool) error {
	actual, sync, err := g.currentFiles()
	if err != nil {
		return err
	}
	if (!meshSameFile(actual, snap.before) && !meshSameFile(actual, snap.candidate)) ||
		(!meshSameFile(sync, snap.sync) && sync != nil) {
		return fmt.Errorf("Netplan changed since staging; snapshots retained for manual recovery") //nolint:staticcheck // command diagnostic
	}
	direction, directPath, syncPath := "original", "before", "sync"
	expectedDirect, expectedSync := snap.before, snap.sync
	if forward {
		direction, directPath, syncPath = "candidate", "candidate", "absent"
		expectedDirect, expectedSync = snap.candidate, nil
	}
	marker := filepath.Join(dir, "reloaded")
	reloaded, err := meshRead(marker)
	if err != nil {
		return err
	}
	if string(reloaded) != direction || !meshSameFile(actual, expectedDirect) || !meshSameFile(sync, expectedSync) {
		paths := [][2]string{{g.syncFile, syncPath}, {g.direct, directPath}}
		if forward {
			slices.Reverse(paths)
		}
		for _, pair := range paths {
			if err := g.copyFile(pair[0], filepath.Join(dir, pair[1])); err != nil {
				return err
			}
		}
		if err := g.applyNetplan(); err != nil {
			return err
		}
		if err := atomic.Publish(marker, []byte(direction), ""); err != nil {
			return err
		}
	}
	if forward {
		return g.waitForRails(snap.wanted, snap.management)
	}
	return g.restoreRuntime(snap.kernel, snap.wanted, snap.management)
}

func (g meshGuard) remove(owner meshOwner) error {
	actual, sync, err := g.currentFiles()
	if err != nil {
		return err
	}
	if owner.Run == "" {
		if actual != nil {
			return fmt.Errorf("missing ownership record for direct mesh")
		}
		return nil
	}
	baseline := filepath.Join(g.store, "original-sync.yaml")
	prior, err := meshRead(baseline)
	if err != nil {
		return err
	}
	if (sync != nil && !meshSameFile(sync, prior)) ||
		(actual != nil && !fabric.DirectNetplanSameOwned(actual, []byte(owner.Candidate))) {
		return fmt.Errorf("Netplan changed outside direct mesh management; retaining administrator changes") //nolint:staticcheck // command diagnostic
	}
	reloaded := filepath.Join(g.store, "remove-reloaded")
	saved, err := meshRead(reloaded)
	if err != nil {
		return err
	}
	if string(saved) != owner.Run || actual != nil || !meshSameFile(sync, prior) {
		if err := g.copyFile(g.syncFile, baseline); err != nil {
			return err
		}
		if err := meshUnlink(g.direct); err != nil {
			return err
		}
		if err := g.applyNetplan(); err != nil {
			return err
		}
		if err := atomic.Publish(reloaded, []byte(owner.Run), ""); err != nil {
			return err
		}
	}
	candidate, err := meshConfiguredRails([]byte(owner.Candidate))
	if err != nil {
		return err
	}
	if err := g.restoreRuntime(owner.Original, candidate, owner.Management); err != nil {
		return err
	}
	if err := meshUnlink(filepath.Join(g.store, "owner.json")); err != nil {
		return err
	}
	return errors.Join(meshUnlink(baseline), meshUnlink(reloaded))
}

func meshRoCEPorts(up bool) (map[string]string, error) {
	links, err := netlink.RoCEPorts(up)
	if err != nil {
		return nil, err
	}
	ports := make(map[string]string)
	for _, link := range links {
		if !validMeshInterface(link.Iface) || !reExistingIface.MatchString(link.Dev) || ports[link.Iface] != "" {
			return nil, fmt.Errorf("invalid or duplicate RoCE port: %s", link.Iface)
		}
		ports[link.Iface] = link.Dev
	}
	if len(ports) == 0 {
		return nil, fmt.Errorf("no RoCE ports found")
	}
	return ports, nil
}

func validMeshInterface(name string) bool {
	return len(name) <= 15 && name != "." && name != ".." && reExistingIface.MatchString(name)
}

func (g meshGuard) defaultDevices() (map[string]bool, error) {
	nics, err := g.devices()
	if err != nil {
		return nil, err
	}
	names := make(map[int32]string, len(nics))
	for _, nic := range nics {
		names[nic.Index] = nic.Name
	}
	devices := make(map[string]bool)
	for _, ipv6 := range []bool{false, true} {
		routes, err := g.routes(ipv6)
		if err != nil {
			return nil, err
		}
		for _, route := range routes {
			if route.Table != netlink.TableMain || route.Destination.Bits() != 0 {
				continue
			}
			if route.ViaGateway && route.Output == 0 && len(route.Nexthops) == 0 {
				return nil, fmt.Errorf("cannot resolve the default route's output interfaces")
			}
			devices[names[route.Output]] = true
			for _, hop := range route.Nexthops {
				devices[names[hop]] = true
			}
		}
	}
	return devices, nil
}

func meshDevices() ([]meshNIC, error) {
	links, err := netlink.Links()
	if err != nil {
		return nil, err
	}
	addrs, err := netlink.Addresses()
	if err != nil {
		return nil, err
	}
	byIndex := make(map[int32][]netlink.Addr)
	for _, addr := range addrs {
		if addr.IPv4 == "" {
			return nil, fmt.Errorf("missing IPv4 address on interface %d", addr.Index)
		}
		byIndex[addr.Index] = append(byIndex[addr.Index], addr)
	}
	nics := make([]meshNIC, 0, len(links))
	for _, link := range links {
		nics = append(nics, meshNIC{Link: link, Addrs: byIndex[link.Index]})
	}
	return nics, nil
}

func meshManagementBinding(address string, nics []meshNIC) (meshBinding, bool) {
	var binding meshBinding
	for _, nic := range nics {
		for _, addr := range nic.Addrs {
			if addr.IPv4 != address {
				continue
			}
			const ready = unix.IFF_UP | unix.IFF_LOWER_UP
			if binding.Interface != "" || !validMeshInterface(nic.Name) || nic.Type != unix.ARPHRD_ETHER || nic.Flags&ready != ready {
				return meshBinding{}, false
			}
			for _, sub := range []string{"wireless", "phy80211"} {
				if _, err := os.Stat(filepath.Join("/sys/class/net", nic.Name, sub)); !errors.Is(err, os.ErrNotExist) {
					return meshBinding{}, false
				}
			}
			binding = meshBinding{Interface: nic.Name, Address: address, Prefix: int(addr.PrefixLen)}
		}
	}
	return binding, binding.Interface != ""
}

func meshRails(wanted map[string]meshRail, nics []meshNIC) map[string]meshRail {
	found := make(map[string]meshRail)
	for _, nic := range nics {
		if _, relevant := wanted[nic.Name]; !relevant {
			continue
		}
		value := meshRail{Addresses: []string{}, MTU: nic.MTU, Up: nic.Flags&unix.IFF_UP != 0}
		for _, address := range nic.Addrs {
			if address.Scope == netlink.ScopeUniverse {
				value.Addresses = append(value.Addresses, address.IPv4+"/"+strconv.Itoa(int(address.PrefixLen)))
			}
		}
		slices.Sort(value.Addresses)
		found[nic.Name] = value
	}
	return found
}

func meshConfiguredRails(config []byte) (map[string]meshRail, error) {
	if config == nil {
		return nil, nil
	}
	var values struct {
		Network struct {
			Ethenets map[string]struct {
				Addresses []string
				MTU       int
			} `yaml:"ethernets"`
		}
	}
	if err := yaml.Unmarshal(config, &values); err != nil {
		return nil, fmt.Errorf("invalid managed Netplan addresses or MTU")
	}
	rails := make(map[string]meshRail, len(values.Network.Ethenets))
	for name, cfg := range values.Network.Ethenets {
		if !validMeshInterface(name) {
			return nil, fmt.Errorf("invalid Netplan interface %q", name)
		}
		for _, address := range cfg.Addresses {
			addr, err := netip.ParsePrefix(address)
			if err != nil || !addr.Addr().Is4() {
				return nil, fmt.Errorf("invalid managed IPv4 address on %s", name)
			}
		}
		slices.Sort(cfg.Addresses)
		rails[name] = meshRail{Addresses: cfg.Addresses, MTU: cfg.MTU, Up: true}
	}
	return rails, nil
}

func (g meshGuard) observe(want map[string]meshRail, management meshBinding) (map[string]meshRail, bool, error) {
	deadline := time.Now().Add(g.wait)
	for {
		nics, err := g.devices()
		if err != nil {
			return nil, false, err
		}
		current := meshRails(want, nics)
		binding, found := meshManagementBinding(management.Address, nics)
		available := found && binding == management
		if available && reflect.DeepEqual(current, want) || time.Now().After(deadline) {
			return current, available, nil
		}
		time.Sleep(min(500*time.Millisecond, time.Until(deadline)))
	}
}

func (g meshGuard) waitForManagement(management meshBinding) error {
	return g.waitForRails(map[string]meshRail{}, management)
}

func (g meshGuard) waitForRails(wanted map[string]meshRail, management meshBinding) error {
	current, available, err := g.observe(wanted, management)
	if err != nil {
		return err
	}
	if !available {
		return fmt.Errorf("management address %s has not returned on %s", management.Address, management.Interface)
	}
	if !reflect.DeepEqual(current, wanted) {
		return fmt.Errorf("kernel addresses or MTUs differ from the verified direct plan")
	}
	return nil
}

func (g meshGuard) restoreRuntime(saved, candidate map[string]meshRail, management meshBinding) error {
	current, available, err := g.observe(saved, management)
	if err != nil {
		return err
	}
	if reflect.DeepEqual(current, saved) && available {
		return nil
	}
	if len(current) != len(saved) {
		return fmt.Errorf("a selected fabric port is missing")
	}
	nics, err := g.devices()
	if err != nil {
		return err
	}
	indexes := make(map[string]int32, len(nics))
	for _, nic := range nics {
		indexes[nic.Name] = nic.Index
	}
	// Validate every rail before changing any interface.
	for name, prior := range saved {
		if !validMeshInterface(name) || name == management.Interface || indexes[name] == 0 {
			return fmt.Errorf("invalid saved mesh interface %q", name)
		}
		for _, cidr := range prior.Addresses {
			if prefix, err := netip.ParsePrefix(cidr); err != nil || !prefix.Addr().Is4() {
				return fmt.Errorf("invalid saved IPv4 address on %s", name)
			}
		}
		for _, cidr := range current[name].Addresses {
			if !slices.Contains(prior.Addresses, cidr) && !slices.Contains(candidate[name].Addresses, cidr) {
				return fmt.Errorf("unmanaged live address on %s; retaining it", name)
			}
		}
	}
	for name, before := range saved {
		observed := current[name]
		for _, cidr := range observed.Addresses {
			if !slices.Contains(before.Addresses, cidr) {
				prefix, err := netip.ParsePrefix(cidr)
				if err != nil {
					return err
				}
				if err := netlink.ChangeAddress(indexes[name], prefix, false); err != nil {
					return err
				}
			}
		}
		for _, cidr := range before.Addresses {
			if !slices.Contains(observed.Addresses, cidr) {
				prefix, _ := netip.ParsePrefix(cidr)
				if err := netlink.ChangeAddress(indexes[name], prefix, true); err != nil {
					return err
				}
			}
		}
		if observed.MTU != before.MTU {
			if err := netlink.SetMTU(indexes[name], before.MTU); err != nil {
				return err
			}
		}
		if observed.Up != before.Up {
			if err := netlink.SetLinkUp(indexes[name], before.Up); err != nil {
				return err
			}
		}
	}
	return g.waitForRails(saved, management)
}

func (g meshGuard) manageUnits(id string, install bool) error {
	name := "spark-pair-mesh-" + id
	service := filepath.Join(g.units, name+".service")
	timer := filepath.Join(g.units, name+".timer")
	if install {
		body := fmt.Sprintf("[Unit]\nDescription=Restore pending Spark fabric %s\n[Service]\nType=oneshot\nTimeoutStartSec=5min\nExecStart=%s/%s/guard _mesh-guard expire %s\n",
			id, g.store, id, id)
		if err := atomic.Publish(service, []byte(body), ""); err != nil {
			return err
		}
		body = fmt.Sprintf("[Unit]\nDescription=Guard pending Spark fabric %s\n[Timer]\nOnActiveSec=10s\nOnBootSec=10s\nOnUnitActiveSec=20s\nAccuracySec=1s\n[Install]\nWantedBy=timers.target\n", id)
		if err := atomic.Publish(timer, []byte(body), ""); err != nil {
			return err
		}
		return g.withSystemd(func(client meshServiceControl) error {
			if err := client.Reload(); err != nil {
				return err
			}
			if err := client.Enable(name+".timer", true); err != nil {
				return err
			}
			if err := meshSyncDir(filepath.Join(g.units, "timers.target.wants")); err != nil {
				return err
			}
			return meshTimerActive(client, name+".timer")
		})
	}
	present, err := meshRead(timer)
	if err != nil {
		return err
	}
	return g.withSystemd(func(client meshServiceControl) error {
		if present != nil {
			if err := client.Disable(name+".timer", true); err != nil {
				return err
			}
		}
		if err := errors.Join(meshUnlink(timer), meshUnlink(service)); err != nil {
			return err
		}
		return client.Reload()
	})
}

func meshTimerActive(client meshServiceControl, name string) error {
	active, err := client.IsActive(name)
	if err != nil {
		return err
	}
	if !active {
		return fmt.Errorf("mesh watchdog %s is inactive", name)
	}
	return nil
}

func (g meshGuard) preview(candidate []byte, wanted map[string]meshRail) error {
	scratch, err := os.MkdirTemp(g.store, ".mesh-preview-")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(scratch) }()
	for _, directory := range []string{"/lib/netplan", "/etc/netplan", "/run/netplan"} {
		target := filepath.Join(scratch, directory)
		if err := os.MkdirAll(target, 0o700); err != nil {
			return err
		}
		sources, err := filepath.Glob(filepath.Join(g.sourceRoot, directory, "*.yaml"))
		if err != nil {
			return err
		}
		for _, f := range sources {
			if err := g.copyFile(filepath.Join(target, filepath.Base(f)), f); err != nil {
				return err
			}
		}
	}
	root := "--root-dir=" + scratch
	merged := func() (map[string]any, error) {
		raw, err := g.run(30*time.Second, "netplan", "get", root)
		if err != nil {
			return nil, err
		}
		var doc map[string]map[string]any
		if err := yaml.Unmarshal(raw, &doc); err != nil {
			return nil, fmt.Errorf("invalid effective Netplan mapping")
		}
		return doc["network"], nil
	}
	original, err := merged()
	if err != nil {
		return err
	}
	direct := filepath.Join(scratch, "/etc/netplan", filepath.Base(g.direct))
	syncFile := filepath.Join(scratch, "/etc/netplan", filepath.Base(g.syncFile))
	if err := errors.Join(meshUnlink(direct), meshUnlink(syncFile)); err != nil {
		return err
	}
	remainder, err := merged()
	if err != nil {
		return err
	}
	for name := range wanted {
		if _, shadowed := netplanMapping(remainder["ethernets"])[name]; shadowed {
			return fmt.Errorf("another Netplan file defines selected fabric interface %s", name)
		}
	}
	if err := atomic.Publish(direct, candidate, ""); err != nil {
		return err
	}
	if _, err := g.run(30*time.Second, "netplan", "generate", root); err != nil {
		return err
	}
	proposed, err := merged()
	if err != nil {
		return err
	}
	if err := g.verifyPreview(proposed, wanted); err != nil {
		return err
	}
	for _, network := range []map[string]any{original, proposed} {
		ports := netplanMapping(network["ethernets"])
		for name := range wanted {
			delete(ports, name)
		}
		if len(ports) == 0 {
			delete(network, "ethernets")
		}
	}
	if len(original) == 0 && len(proposed) == 1 && proposed["version"] == 2 {
		return nil
	}
	if !maps.EqualFunc(original, proposed, reflect.DeepEqual) {
		return fmt.Errorf("candidate changes effective Netplan outside the selected interfaces (%v -> %v)",
			slices.Sorted(maps.Keys(original)), slices.Sorted(maps.Keys(proposed)))
	}
	return nil
}

func netplanMapping(value any) map[string]any {
	object, _ := value.(map[string]any)
	return object
}

func flagEnabled(value any) bool {
	return value != nil && value != false && value != "no"
}

func (g meshGuard) verifyPreview(proposed map[string]any, wanted map[string]meshRail) error {
	definitions := netplanMapping(proposed["ethernets"])
	for name, expected := range wanted {
		actual := netplanMapping(definitions[name])
		if len(expected.Addresses) != 1 || !reflect.DeepEqual(actual["addresses"], []any{expected.Addresses[0]}) ||
			actual["mtu"] != expected.MTU || flagEnabled(actual["dhcp4"]) {
			return fmt.Errorf("merged Netplan conflicts with the direct plan on %s", name)
		}
		for key := range actual {
			if !slices.Contains([]string{"addresses", "mtu", "dhcp4", "networkmanager", "renderer"}, key) {
				return fmt.Errorf("merged Netplan adds %s to fabric interface %s", key, name)
			}
		}
	}
	macs := make(map[string]string)
	for name := range wanted {
		value, err := os.ReadFile(filepath.Join("/sys/class/net", name, "address"))
		if err != nil {
			return err
		}
		macs[name] = strings.ToLower(strings.TrimSpace(string(value)))
	}
	var active map[string][]string
	for key, raw := range definitions {
		if _, managed := wanted[key]; managed {
			continue
		}
		definition := netplanMapping(raw)
		match := netplanMapping(definition["match"])
		manager := netplanMapping(definition["networkmanager"])
		pass := netplanMapping(manager["passthrough"])
		pattern, named := match["name"].(string)
		if !named {
			pattern = key
		}
		for name := range wanted {
			matched, err := filepath.Match(pattern, name)
			if err != nil {
				return fmt.Errorf("invalid Netplan match pattern %q", pattern)
			}
			if !matched && definition["set-name"] != name && pass["connection.interface-name"] != name &&
				!strings.EqualFold(fmt.Sprint(match["macaddress"]), macs[name]) && (match["driver"] == nil || named) {
				continue
			}
			renderer := definition["renderer"]
			if renderer == nil {
				renderer = proposed["renderer"]
			}
			autoconnect := strings.ToLower(fmt.Sprint(pass["connection.autoconnect"]))
			if renderer != "NetworkManager" || !slices.Contains([]string{"false", "no", "0"}, autoconnect) {
				return fmt.Errorf("another enabled Netplan profile matches fabric interface %s: %s", name, key)
			}
			if active == nil {
				active, err = activeNetworkProfiles()
				if err != nil {
					return err
				}
			}
			for _, uuid := range active[name] {
				activeUUID := netplanMapping(netplanMapping(definitions[name])["networkmanager"])["uuid"]
				if manager["uuid"] == uuid || manager["uuid"] == nil && activeUUID != uuid {
					return fmt.Errorf("another NetworkManager profile is active on %s: %s", name, key)
				}
			}
		}
	}
	for _, section := range []string{"bridges", "bonds", "vlans", "vrfs"} {
		for _, raw := range netplanMapping(proposed[section]) {
			definition := netplanMapping(raw)
			members, _ := definition["interfaces"].([]any)
			members = append(slices.Clone(members), definition["link"])
			for _, member := range members {
				if name, ok := member.(string); ok {
					if _, managed := wanted[name]; managed {
						return fmt.Errorf("fabric interface %s belongs to a %s definition", name, section)
					}
				}
			}
		}
	}
	return nil
}
