package commands

import (
	"context"
	"encoding/json"
	"fmt"
	"net/netip"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/beardedeagle/dgx/internal/bench"
	"github.com/beardedeagle/dgx/internal/fabric"
)

type fullBenchNode struct {
	alias, name, key string
	scratch, helper  string
	links            map[netip.Prefix]fullBenchLink
	rdmaErr          error
}

type fullBenchLink struct {
	device, hca, port string
	address           netip.Addr
}

type fullBenchLane struct {
	source, destination fullBenchLink
}

type fullBenchGroup struct {
	source, destination string
	lanes               []fullBenchLane
}

var benchScratchPattern = regexp.MustCompile(`^/tmp/spark-bench\.[a-zA-Z0-9]{8}$`)

var benchLinkName = regexp.MustCompile(`^[A-Za-z0-9_.-]+$`)

func fullBenchInvocation(node *fullBenchNode, command []string) []string {
	if node.alias == "" {
		return command
	}
	args := benchTransportArgs()
	if node.key != "" {
		args = append(args, "-i", node.key, "-o", "IdentitiesOnly=yes")
	}
	args = append(args, node.alias, shellJoinWords(command))
	return append([]string{"ssh"}, args...)
}

func (node *fullBenchNode) run(r runner, duration int, stdin []byte, args ...string) (string, error) {
	argv := []string{"--kill-after=3", strconv.Itoa(duration)}
	argv = append(argv, fullBenchInvocation(node, args)...)
	out, stderr, code, err := r.localRun("timeout", argv, nil, stdin)
	if err != nil || code != 0 {
		return "", fmt.Errorf("%s on %s (exit %d): %s %v", args[0], node.name, code, trimmedErr(stderr), err)
	}
	return out, nil
}

type fullBenchInventory struct {
	Ports         []fabric.IfaceLink
	Addresses     []ipv4InventoryDevice
	PhysicalPorts map[string]string
}

func (node *fullBenchNode) identify(r runner) error {
	name, err := node.run(r, 30, nil, "hostname")
	if err != nil {
		return err
	}
	name = strings.TrimSpace(name)
	if !benchPeerPattern.MatchString(name) || strings.HasPrefix(name, "_") {
		return fmt.Errorf("invalid hostname %q", name)
	}
	node.name = name
	return nil
}

func readFullBenchInventory(r runner) (fullBenchInventory, error) {
	var result fullBenchInventory
	ports, err := ifaceScan()
	if err != nil {
		return result, err
	}
	result.Ports = ports.Links
	result.Addresses, err = ipv4Inventory(r)
	if err != nil {
		return result, err
	}
	result.PhysicalPorts = make(map[string]string, len(ports.Links))
	for _, port := range ports.Links {
		if !benchLinkName.MatchString(port.Iface) || port.Iface == "." || port.Iface == ".." {
			return result, fmt.Errorf("invalid RoCE link %q", port.Iface)
		}
		raw, err := r.readPath("/sys/class/net/"+port.Iface+"/phys_port_name", false)
		if err == nil {
			result.PhysicalPorts[port.Iface] = strings.TrimSpace(string(raw))
		}
	}
	return result, nil
}

func (node *fullBenchNode) inventory(r runner) error {
	var inventory fullBenchInventory
	var err error
	if node.alias == "" {
		inventory, err = readFullBenchInventory(r)
	} else {
		var raw string
		raw, err = node.run(r, 30, nil, node.helper, "_bench-endpoint", "inventory")
		if err == nil {
			err = json.Unmarshal([]byte(raw), &inventory)
		}
	}
	if err != nil {
		return err
	}
	node.links, err = fullBenchLinks(inventory)
	return err
}

func fullBenchLinks(inventory fullBenchInventory) (map[netip.Prefix]fullBenchLink, error) {
	devices := make(map[string]string)
	for _, port := range inventory.Ports {
		dev, hca := port.Iface, port.Dev
		if !benchLinkName.MatchString(dev) || dev == "." || dev == ".." || !benchLinkName.MatchString(hca) {
			return nil, fmt.Errorf("invalid RoCE link %q on HCA %q", dev, hca)
		}
		if previous, ok := devices[dev]; ok && previous != hca {
			return nil, fmt.Errorf("ambiguous HCA for RoCE interface %s", dev)
		}
		devices[dev] = hca
	}
	if inventory.Addresses == nil {
		return nil, fmt.Errorf("missing IPv4 inventory")
	}
	out := make(map[netip.Prefix]fullBenchLink)
	for _, iface := range inventory.Addresses {
		hca, found := devices[iface.Name]
		if !found {
			continue
		}
		for _, row := range iface.Addresses {
			if row.Scope != "global" {
				continue
			}
			address, err := netip.ParseAddr(row.Local)
			if err != nil || !address.Is4() || row.PrefixLen < 0 || row.PrefixLen > 32 {
				return nil, fmt.Errorf("invalid RoCE address %s/%d on %s", row.Local, row.PrefixLen, iface.Name)
			}
			network := netip.PrefixFrom(address, row.PrefixLen).Masked()
			if _, duplicate := out[network]; duplicate {
				return nil, fmt.Errorf("ambiguous RoCE addresses on %s", network)
			}
			port := inventory.PhysicalPorts[iface.Name]
			if port == "" {
				port = iface.Name
			}
			out[network] = fullBenchLink{iface.Name, hca, port, address}
		}
	}
	return out, nil
}

func fullBenchGroups(a, b *fullBenchNode) ([]fullBenchGroup, error) {
	var networks []netip.Prefix
	for network := range a.links {
		if _, ok := b.links[network]; ok {
			networks = append(networks, network)
		}
	}
	slices.SortFunc(networks, func(a, b netip.Prefix) int {
		if order := a.Addr().Compare(b.Addr()); order != 0 {
			return order
		}
		return a.Bits() - b.Bits()
	})
	var groups []fullBenchGroup
	groupIndices := make(map[[2]string]int)
	for _, network := range networks {
		left, right := a.links[network], b.links[network]
		if left.address == right.address {
			return nil, fmt.Errorf("duplicate fabric address %s", left.address)
		}
		ports := [2]string{left.port, right.port}
		index, ok := groupIndices[ports]
		if !ok {
			index = len(groups)
			groupIndices[ports] = index
			groups = append(groups, fullBenchGroup{source: left.port, destination: right.port})
		}
		group := &groups[index]
		matched := false
		for _, other := range group.lanes {
			sameLeft, sameRight := other.source.device == left.device, other.destination.device == right.device
			if sameLeft != sameRight {
				return nil, fmt.Errorf("ambiguous mapping between fabric interfaces on %s -> %s", left.port, right.port)
			}
			matched = matched || sameLeft
		}
		if !matched {
			group.lanes = append(group.lanes, fullBenchLane{source: left, destination: right})
		}
	}
	return groups, nil
}

func (node *fullBenchNode) route(r runner, source, destination fullBenchLink) error {
	if node.alias == "" {
		return requireDirectRoute(r, destination.address, source.address, source.device)
	}
	_, err := node.run(r, 30, nil, node.helper, "_bench-endpoint", "route", destination.address.String(), source.address.String(), source.device)
	return err
}

func (node *fullBenchNode) stage(r runner, self string, binary []byte) error {
	node.helper = self
	dir, err := node.run(r, 30, nil, "mktemp", "-d", "/tmp/spark-bench.XXXXXXXX")
	if err != nil {
		return err
	}
	dir = strings.TrimSpace(dir)
	if !benchScratchPattern.MatchString(dir) {
		return fmt.Errorf("invalid benchmark temporary directory %q", dir)
	}
	node.scratch = dir
	if node.alias == "" {
		return nil
	}
	helper := filepath.Join(dir, "dgx")
	if _, err := node.run(r, 60, binary, "dd", "of="+helper, "conv=excl,fsync", "status=none"); err != nil {
		return err
	}
	digest, err := node.run(r, 30, nil, "sha256sum", "--", helper)
	if err != nil {
		return err
	}
	if strings.TrimSpace(digest) != sha256Hex(binary)+"  "+helper {
		return fmt.Errorf("benchmark helper checksum mismatch")
	}
	if _, err := node.run(r, 30, nil, "chmod", "700", "--", helper); err != nil {
		return err
	}
	node.helper = helper
	return nil
}

func (node *fullBenchNode) buildProbe(r runner) error {
	source := filepath.Join(node.scratch, "probe.cu")
	program := filepath.Join(node.scratch, "probe")
	if _, err := node.run(r, 30, []byte(bench.CUDAProbe), "dd", "of="+source, "conv=excl,fsync", "status=none"); err != nil {
		return err
	}
	path, _ := node.run(r, 30, nil, node.helper, "_bench-endpoint", "nvcc-path")
	cuda := NCCLCUDAHome(strings.TrimSpace(path), func(path string) bool {
		_, err := node.run(r, 30, nil, "test", "-x", path)
		return err == nil
	})
	if cuda == "" {
		return fmt.Errorf("CUDA toolkit (nvcc) missing")
	}
	_, err := node.run(r, 95, nil, "env", "CUDA_CACHE_DISABLE=1", "TMPDIR="+node.scratch,
		filepath.Join(cuda, "bin", "nvcc"), "-O2", "-arch=native", "-o", program, source, "-lrdmacm", "-libverbs")
	return err
}

func (node *fullBenchNode) cleanup() error {
	if node.scratch == "" {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	for _, command := range [][]string{
		{"rm", "-f", "--", filepath.Join(node.scratch, "dgx"), filepath.Join(node.scratch, "probe"), filepath.Join(node.scratch, "probe.cu")},
		{"rmdir", "--", node.scratch},
	} {
		argv := fullBenchInvocation(node, command)
		out, err := exec.CommandContext(ctx, argv[0], argv[1:]...).CombinedOutput()
		if err != nil {
			return fmt.Errorf("cleanup on %s for %s: %w: %s", node.name, node.scratch, err, strings.TrimSpace(string(out)))
		}
	}
	return nil
}
