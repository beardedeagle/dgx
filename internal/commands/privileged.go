package commands

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/beardedeagle/dgx/internal/atomic"
	"github.com/beardedeagle/dgx/internal/fabric"
	"github.com/beardedeagle/dgx/internal/netlink"
	"github.com/beardedeagle/dgx/internal/tx"
	"go.yaml.in/yaml/v3"
)

const (
	installedDGXPath = "/usr/local/bin/dgx"
	netResetCommand  = "_net-reset"
	mtuCommand       = "_apply-mtu"
	mtuRoot          = "/var/lib/spark-pair-mtu"
	directMTUVersion = "4"
)

// RunPrivilegedCommand handles the internal network reset and MTU subcommands
// before regular CLI dispatch. It returns their exit status and whether the
// arguments selected a privileged command.
func RunPrivilegedCommand(args []string, stdout, stderr io.Writer) (int, bool) {
	if len(args) == 0 {
		return 0, false
	}
	command := args[0]
	if command != netResetCommand && command != mtuCommand {
		return 0, false
	}
	uid, err := strconv.ParseUint(os.Getenv("SUDO_UID"), 10, 32)
	if os.Geteuid() != 0 || err != nil {
		return requireFail(stderr, "DGX helper requires sudo"), true
	}
	switch command {
	case netResetCommand:
		return runNetReset(args[1:], stdout, stderr), true
	default:
		ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
		defer cancel()
		if err := runMTUHelper(ctx, strconv.FormatUint(uid, 10), args[1:], stdout); err != nil {
			code := requireFail(stderr, err.Error())
			if ctx.Err() != nil {
				return 130, true
			}
			return code, true
		}
		return 0, true
	}
}

func mtuSudoArgs(args ...string) []string {
	return append([]string{"-n", installedDGXPath, mtuCommand}, args...)
}

// The sudo policy trusts the installed name, so ordinary users must be unable
// to replace any ancestor of the executable.
func checkDGXInstallDirectory(r runner) error {
	for path := filepath.Dir(installedDGXPath); path != "/"; path = filepath.Dir(path) {
		info, err := r.statPath(path, false)
		if err != nil {
			return fmt.Errorf("check install directory %s: %w", path, err)
		}
		if info.kind != "directory" || info.uid != 0 || info.mode&0o022 != 0 {
			return fmt.Errorf("install directory %s must be root-owned and protected from user writes", path)
		}
	}
	return nil
}

func installedDGX(r runner) (bool, error) {
	info, err := r.statPath(installedDGXPath, false)
	if err != nil {
		return false, fmt.Errorf("check installed DGX: %w", err)
	}
	if info.kind == "absent" {
		return false, nil
	}
	if info.kind != "file" || info.uid != 0 || info.mode&0o111 == 0 || info.mode&0o7022 != 0 {
		return false, fmt.Errorf("%s must be a root-owned executable protected from user writes", installedDGXPath)
	}
	if err := checkDGXInstallDirectory(r); err != nil {
		return false, err
	}
	return true, nil
}

func runNetReset(args []string, stdout, stderr io.Writer) int {
	if len(args) > 1 || len(args) == 1 && args[0] != "--ownership" {
		return 2
	}
	owner, err := probeMeshOwnership(realRunner{}, meshStoreDir, directNetplan)
	if err != nil {
		_, _ = fmt.Fprintln(stderr, err)
		return 2
	}
	if len(args) == 1 {
		_, _ = fmt.Fprintln(stdout, owner)
		return 0
	}
	if owner == "direct" {
		return requireFail(stderr, "Use dgx self --rollback to restore this direct mesh.")
	}
	if err := os.Remove(netplanFile); err != nil && !errors.Is(err, os.ErrNotExist) {
		return requireFail(stderr, err.Error())
	}
	if err := applyNetplanDBus(); err != nil {
		return requireFail(stderr, err.Error())
	}
	return 0
}

type mtuSnapshot struct {
	Token  string
	Status string
	Direct bool
	Links  []mtuLink
}

type mtuLink struct {
	Name string
	MAC  string
	MTU  int
}

var mtuValuePattern = regexp.MustCompile(`^[0-9]{1,5}$`)

func parseMTUHelper(args []string) (op, token string, mtu int, persist bool, err error) {
	if len(args) < 2 || !sweepTokenPattern.MatchString(args[1]) {
		err = errors.New("invalid MTU operation or snapshot token")
		return
	}
	op, token = args[0], args[1]
	switch op {
	case "begin", "commit", "restore":
		if len(args) != 2 {
			err = fmt.Errorf("invalid MTU %s arguments", op)
		}
	case "apply":
		if len(args) < 3 || len(args) > 4 || len(args) == 4 && args[3] != "persist" {
			err = errors.New("invalid MTU apply arguments")
			return
		}
		mtu, _ = strconv.Atoi(args[2])
		if !mtuValuePattern.MatchString(args[2]) || mtu <= 0 || mtu > 65535 {
			err = fmt.Errorf("invalid MTU %q", args[2])
		}
		persist = len(args) == 4
	default:
		err = fmt.Errorf("unknown MTU operation %q", op)
	}
	return
}

func runMTUHelper(ctx context.Context, uid string, args []string, stdout io.Writer) error {
	if slices.Equal(args, []string{"version"}) {
		_, err := fmt.Fprintln(stdout, "2")
		return err
	}
	if slices.Equal(args, []string{"version", "direct"}) {
		prior, err := readDirectMTUPrior()
		if err != nil {
			return err
		}
		if !prior.Present {
			return fmt.Errorf("missing managed direct Netplan %s", directNetplan)
		}
		_, err = fmt.Fprintln(stdout, directMTUVersion)
		return err
	}
	op, token, mtu, persist, err := parseMTUHelper(args)
	if err != nil {
		return err
	}
	if err := ensureMTUDir(mtuRoot); err != nil {
		return err
	}
	lock, err := lockMTU(ctx)
	if err != nil {
		return err
	}
	defer func() { _ = lock.Close() }()
	dir := filepath.Join(mtuRoot, uid)
	if err := ensureMTUDir(dir); err != nil {
		return err
	}
	snapshotPath := filepath.Join(dir, "snapshot")
	record, err := loadMTUSnapshot(snapshotPath)
	if err != nil {
		return err
	}
	if op == "begin" {
		if record.Token == token && record.Status == "active" {
			return nil
		}
		if record.Token == token || record.Status == "active" {
			return fmt.Errorf("MTU recovery pending: %s", record.Token)
		}
		return captureMTUSnapshot(dir, snapshotPath, token)
	}
	if record.Token != token {
		return errors.New("unknown or stale MTU snapshot; no changes made")
	}
	switch op {
	case "restore":
		return restoreMTUSnapshot(snapshotPath, record)
	case "commit":
		record.Status = "committed"
		return saveMTUSnapshot(snapshotPath, record)
	case "apply":
		if record.Status != "active" {
			return fmt.Errorf("cannot apply MTU against %s snapshot", record.Status)
		}
		if err := applyMTUSnapshot(ctx, record.config(), record.Links, mtu, persist); err != nil {
			return errors.Join(err, restoreMTUSnapshot(snapshotPath, record))
		}
		if persist {
			_, err = fmt.Fprintf(stdout, "mtu %d applied (live + persistent)\n", mtu)
		} else {
			_, err = fmt.Fprintf(stdout, "mtu %d applied\n", mtu)
		}
		return err
	}
	return errors.New("invalid MTU operation")
}

func ensureMTUDir(path string) error {
	if err := os.Mkdir(path, 0o700); err != nil && !errors.Is(err, os.ErrExist) {
		return err
	}
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if !info.IsDir() || info.Mode().Perm() != 0o700 || info.Sys().(*syscall.Stat_t).Uid != 0 {
		return fmt.Errorf("invalid root-owned MTU directory %s", path)
	}
	return nil
}

func lockMTU(ctx context.Context) (*os.File, error) {
	ctx, cancel := context.WithTimeout(ctx, 120*time.Second)
	defer cancel()
	path := filepath.Join(mtuRoot, "lock")
	file, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR|syscall.O_NOFOLLOW, 0o600)
	if err != nil {
		return nil, err
	}
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()
	for {
		err = syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return file, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) {
			_ = file.Close()
			return nil, err
		}
		select {
		case <-ctx.Done():
			_ = file.Close()
			return nil, fmt.Errorf("MTU snapshot lock: %w", ctx.Err())
		case <-ticker.C:
		}
	}
}

func loadMTUSnapshot(path string) (mtuSnapshot, error) {
	var record mtuSnapshot
	raw, err := os.ReadFile(filepath.Join(path, "record.json"))
	if errors.Is(err, os.ErrNotExist) {
		if _, err := os.Lstat(path); errors.Is(err, os.ErrNotExist) {
			return record, nil
		}
	}
	if err != nil {
		return record, err
	}
	if err := json.Unmarshal(raw, &record); err != nil {
		return record, err
	}
	if !sweepTokenPattern.MatchString(record.Token) || len(record.Links) == 0 ||
		(record.Status != "active" && record.Status != "restored" && record.Status != "committed") {
		return record, fmt.Errorf("invalid MTU snapshot %s", path)
	}
	for _, link := range record.Links {
		if !reExistingIface.MatchString(link.Name) || link.MAC == "" || link.MTU <= 0 || link.MTU > 65535 {
			return record, fmt.Errorf("invalid MTU snapshot interface %q", link.Name)
		}
	}
	return record, nil
}

func saveMTUSnapshot(path string, record mtuSnapshot) error {
	raw, err := json.Marshal(record)
	if err != nil {
		return err
	}
	return atomic.Publish(filepath.Join(path, "record.json"), raw, "")
}

func captureMTUSnapshot(dir, destination, token string) error {
	prior, err := readDirectMTUPrior()
	if err != nil {
		return err
	}
	direct := prior.Present
	config := netplanFile
	names := map[string]bool{}
	if direct {
		for name := range prior.Ethenets {
			names[name] = true
		}
		config = directNetplan
	} else if _, _, err := readMTUNetplan(config); err != nil {
		return err
	}
	ports, err := netlink.RoCEPorts(true)
	if err != nil {
		return err
	}
	up := map[string]bool{}
	for _, port := range ports {
		up[port.Iface] = true
	}
	if !direct {
		names = up
	}
	links, err := netlink.Links()
	if err != nil {
		return err
	}
	record := mtuSnapshot{Token: token, Status: "active", Direct: direct}
	for _, link := range links {
		if names[link.Name] && up[link.Name] && reExistingIface.MatchString(link.Name) && link.MAC != "" && link.MTU > 0 {
			record.Links = append(record.Links, mtuLink{Name: link.Name, MAC: link.MAC, MTU: link.MTU})
		}
	}
	if len(record.Links) == 0 || len(record.Links) != len(names) {
		return errors.New("cannot snapshot every managed RoCE interface")
	}
	staged, err := os.MkdirTemp(dir, "preparing.")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(staged) }()
	tr := &tx.Tx{RunDir: staged}
	if err := tr.Capture(config, false); err != nil {
		return err
	}
	if err := saveMTUSnapshot(staged, record); err != nil {
		return err
	}
	// Only a completed snapshot can be retired here, under the root lock.
	if err := os.RemoveAll(destination); err != nil {
		return err
	}
	return atomic.PublishDir(staged, destination)
}

func readDirectMTUPrior() (fabric.DirectPrior, error) {
	data, present, err := readMTUNetplan(directNetplan)
	if err != nil || !present {
		return fabric.DirectPrior{}, err
	}
	if _, present, err := readMTUNetplan(netplanFile); err != nil {
		return fabric.DirectPrior{}, err
	} else if present {
		return fabric.DirectPrior{}, fmt.Errorf("conflicting switched and direct Netplan: %s and %s", netplanFile, directNetplan)
	}
	if !slices.Contains(strings.Split(string(data), "\n"), "# Managed by dgx direct mesh") {
		return fabric.DirectPrior{}, fmt.Errorf("unmanaged direct Netplan %s", directNetplan)
	}
	return fabric.ParseDirectPrior(data)
}

func readMTUNetplan(path string) ([]byte, bool, error) {
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	if !info.Mode().IsRegular() || info.Sys().(*syscall.Stat_t).Uid != 0 || info.Mode().Perm()&0o022 != 0 {
		return nil, false, fmt.Errorf("unsafe MTU Netplan file %s", path)
	}
	data, err := os.ReadFile(path)
	return data, true, err
}

func (record mtuSnapshot) config() string {
	if record.Direct {
		return directNetplan
	}
	return netplanFile
}

func applyMTUSnapshot(ctx context.Context, path string, links []mtuLink, mtu int, persist bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if persist {
		data, exists, err := readMTUNetplan(path)
		if err != nil {
			return err
		}
		if !exists {
			return fmt.Errorf("persist MTU in managed Netplan %s: %w", path, os.ErrNotExist)
		}
		updated, err := mtuNetplan(data, links, mtu)
		if err != nil {
			return fmt.Errorf("persist MTU in managed Netplan %s: %w", path, err)
		}
		if err := atomic.Publish(path, updated, ""); err != nil {
			return err
		}
		if err := applyNetplanDBus(); err != nil {
			return err
		}
	}
	for _, link := range links {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := setCapturedMTU(link, mtu); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// mtuNetplan preserves Netplan settings while replacing the MTU on captured links.
func mtuNetplan(data []byte, links []mtuLink, mtu int) ([]byte, error) {
	if len(links) == 0 {
		return nil, errors.New("no captured interfaces")
	}
	decoder := yaml.NewDecoder(bytes.NewReader(data))
	var doc yaml.Node
	if err := decoder.Decode(&doc); err != nil {
		return nil, fmt.Errorf("decode Netplan: %w", err)
	}
	if len(doc.Content) != 1 || decoder.Decode(&yaml.Node{}) != io.EOF {
		return nil, errors.New("expected one Netplan YAML document")
	}
	var expected, candidate struct {
		Network struct {
			Ethernets map[string]map[string]any
			Other     map[string]any `yaml:",inline"`
		}
		Other map[string]any `yaml:",inline"`
	}
	if err := doc.Decode(&expected); err != nil {
		return nil, fmt.Errorf("decode Netplan settings: %w", err)
	}
	ethernets := yamlMappingValue(yamlMappingValue(doc.Content[0], "network"), "ethernets")
	for _, link := range links {
		settings := yamlMapping(yamlMappingValue(ethernets, link.Name))
		target := expected.Network.Ethernets[link.Name]
		if settings == nil || target == nil {
			return nil, fmt.Errorf("missing or invalid Netplan ethernet mapping for %s", link.Name)
		}
		target["mtu"] = mtu
		value := yamlMappingValue(settings, "mtu")
		if value == nil {
			value = &yaml.Node{}
			settings.Content = append(settings.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "mtu"}, value)
		} else if value.Kind != yaml.ScalarNode && value.Kind != yaml.AliasNode {
			return nil, fmt.Errorf("invalid Netplan MTU for %s", link.Name)
		}
		value.Kind, value.Tag, value.Value = yaml.ScalarNode, "!!int", strconv.Itoa(mtu)
		value.Style, value.Alias = 0, nil
	}

	updated, err := yaml.Marshal(&doc)
	if err != nil {
		return nil, err
	}
	if err := yaml.Unmarshal(updated, &candidate); err != nil {
		return nil, fmt.Errorf("verify rewritten Netplan: %w", err)
	}
	// A YAML alias can share a mapping with interfaces outside the sweep.
	if !reflect.DeepEqual(candidate, expected) {
		return nil, errors.New("rewritten Netplan differs from the requested interface MTU updates")
	}
	return updated, nil
}

func yamlMappingValue(mapping *yaml.Node, key string) *yaml.Node {
	if mapping := yamlMapping(mapping); mapping != nil {
		for i := 0; i < len(mapping.Content); i += 2 {
			name := mapping.Content[i]
			if name.Kind == yaml.AliasNode {
				name = name.Alias
			}
			if name.Kind == yaml.ScalarNode && name.ShortTag() == "!!str" && name.Value == key {
				return mapping.Content[i+1]
			}
		}
	}
	return nil
}

func yamlMapping(node *yaml.Node) *yaml.Node {
	if node != nil && node.Kind == yaml.AliasNode {
		node = node.Alias
	}
	if node != nil && node.Kind == yaml.MappingNode {
		return node
	}
	return nil
}

func restoreMTUSnapshot(path string, record mtuSnapshot) error {
	if record.Status == "restored" {
		return nil
	}
	tr := &tx.Tx{RunDir: path}
	result := tr.Restore(record.config())
	result = errors.Join(result, applyNetplanDBus())
	for _, link := range record.Links {
		result = errors.Join(result, setCapturedMTU(link, link.MTU))
	}
	if result != nil {
		return fmt.Errorf("MTU recovery pending for %s: %w", record.Token, result)
	}
	record.Status = "restored"
	return saveMTUSnapshot(path, record)
}

func setCapturedMTU(saved mtuLink, mtu int) error {
	find := func() (netlink.Link, error) {
		links, err := netlink.Links()
		if err != nil {
			return netlink.Link{}, err
		}
		for _, link := range links {
			if link.Name == saved.Name && link.MAC == saved.MAC {
				return link, nil
			}
		}
		return netlink.Link{}, fmt.Errorf("MTU interface identity changed: %s", saved.Name)
	}
	link, err := find()
	if err != nil {
		return err
	}
	if err := netlink.SetMTU(link.Index, mtu); err != nil {
		return err
	}
	link, err = find()
	if err != nil {
		return err
	}
	if link.MTU != mtu {
		return fmt.Errorf("MTU verification failed on %s: got %d, want %d", saved.Name, link.MTU, mtu)
	}
	return nil
}
