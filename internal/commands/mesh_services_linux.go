package commands

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/systemd"
	"github.com/beardedeagle/dgx/internal/tx"
	"golang.org/x/sys/unix"
)

func meshRootAction(action, id string, args []string) (error, bool) {
	invalid := fmt.Errorf("invalid mesh %s arguments", action)
	switch action {
	case "apply-netplan":
		if id != "" || len(args) != 0 {
			return invalid, true
		}
		return applyNetplanDBus(), true
	case "start-probe":
		if !tx.ValidRunID(id) || len(args) != 1 {
			return invalid, true
		}
		return meshRootStartProbe(id, args[0]), true
	case "stop-unit":
		if id != "" || len(args) != 1 || !validMeshUnit(args[0]) {
			return invalid, true
		}
		return withMeshSystemd(func(client systemd.Client) error { return client.Stop(args[0]) }), true
	case "wake-start", "wake-restore", "wake-expire":
		if !tx.ValidRunID(id) || len(args) != 1 || !validMeshInterface(args[0]) {
			return invalid, true
		}
		return meshRootWake(action, id, args[0]), true
	}
	return nil, false
}

func validMeshUnit(unit string) bool {
	name, suffix, ok := strings.Cut(unit, ".")
	if !ok {
		return false
	}
	if id, ok := strings.CutPrefix(name, "spark-mesh-probe-"); ok {
		return suffix == "service" && tx.ValidRunID(id)
	}
	for _, suffix := range []string{".service", ".timer"} {
		name, ok := strings.CutSuffix(unit, suffix)
		if !ok {
			continue
		}
		token, ok := strings.CutPrefix(name, "spark-mesh-wake-")
		if !ok {
			return false
		}
		id, iface, _ := strings.Cut(token, "-")
		return tx.ValidRunID(id) && validMeshInterface(iface)
	}
	return false
}

func meshRootStartProbe(id, dir string) error {
	uid, uidErr := strconv.ParseUint(os.Getenv("SUDO_UID"), 10, 32)
	gid, gidErr := strconv.ParseUint(os.Getenv("SUDO_GID"), 10, 32)
	if uidErr != nil || gidErr != nil || uid == 0 || !filepath.IsAbs(dir) || dir != filepath.Clean(dir) ||
		filepath.Base(dir) != "run-"+id || filepath.Base(filepath.Dir(dir)) != ".spark-pair-logs" {
		return fmt.Errorf("invalid mesh probe owner or run directory")
	}
	for _, path := range []string{filepath.Dir(dir), dir} {
		if err := trustedMeshDirectory(path, uint32(uid)); err != nil {
			return err
		}
	}
	executable, err := os.Executable()
	if err != nil {
		return err
	}
	return withMeshSystemd(func(client systemd.Client) error {
		return client.StartTransientService("spark-mesh-probe-"+id+".service", []string{executable, "_mesh-probe", dir},
			strconv.FormatUint(uid, 10), strconv.FormatUint(gid, 10), uint64(1)<<unix.CAP_NET_RAW, 630*time.Second)
	})
}

func trustedMeshDirectory(path string, uid uint32) error {
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if !info.IsDir() || info.Mode().Perm()&0o022 != 0 || info.Sys().(*syscall.Stat_t).Uid != uid {
		return fmt.Errorf("untrusted mesh directory: %s", path)
	}
	return nil
}

func meshRootWake(action, id, iface string) error {
	ports, err := meshRoCEPorts(false)
	if err != nil {
		return err
	}
	links, err := netlink.Links()
	if err != nil {
		return err
	}
	var index int32
	for _, link := range links {
		if link.Name == iface && link.Master == 0 && ports[iface] != "" {
			index = link.Index
			break
		}
	}
	if index == 0 {
		return fmt.Errorf("invalid or enslaved RoCE interface: %s", iface)
	}
	unit := "spark-mesh-wake-" + id + "-" + iface
	dir := filepath.Join(meshStoreDir, "wake-"+id+"-"+iface)
	if action == "wake-start" {
		if err := os.Mkdir(meshStoreDir, 0o700); err != nil && !errors.Is(err, os.ErrExist) {
			return err
		}
		if err := trustedMeshDirectory(meshStoreDir, 0); err != nil {
			return err
		}
		if err := os.Mkdir(dir, 0o700); err != nil {
			return err
		}
		binary, err := os.ReadFile("/proc/self/exe")
		if err != nil {
			return err
		}
		guard := filepath.Join(dir, "guard")
		if err := atomic.Publish(guard, binary, ""); err != nil {
			return err
		}
		if err := os.Chmod(guard, 0o700); err != nil {
			return err
		}
		if err := withMeshSystemd(func(client systemd.Client) error {
			return client.StartTransientTimer(unit+".timer", []string{guard, "_mesh-guard", "wake-expire", id, iface}, 10*time.Minute, time.Second)
		}); err != nil {
			return err
		}
		return netlink.SetLinkUp(index, true)
	}
	if err := netlink.SetLinkUp(index, false); err != nil {
		return err
	}
	if action == "wake-restore" {
		if err := withMeshSystemd(func(client systemd.Client) error {
			return errors.Join(client.Stop(unit+".timer"), client.Stop(unit+".service"))
		}); err != nil {
			return err
		}
	}
	if err := trustedMeshDirectory(dir, 0); errors.Is(err, os.ErrNotExist) {
		return nil
	} else if err != nil {
		return err
	}
	if err := meshUnlink(filepath.Join(dir, "guard")); err != nil {
		return err
	}
	return meshUnlink(dir)
}
