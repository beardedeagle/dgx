// This file replaces `ibdev2netdev` + the `sort` pipeline in
// detect_ifaces/mesh_inventory_ports. Instead of parsing the tool's text,
// it reads the same /sys evidence the tool combines: /sys/class/net/* in
// readdir order, each netdev's device/infiniband/<dev> directory (the
// mlx5-created backing), and /sys/class/net/<netdev>/carrier for the
// (Up)/(Down) verdict — the exact files strace shows ibdev2netdev
// opening (device/resource, dev_port, dev_id are the same mapping seen
// from the PCI side; carrier is the only state file it reads).
//
// The result is a fabric.ParsedIfaces byte-identical to what
// fabric.ParseIdev2Netdev produces from the tool's text: Ifaces (netdev
// names, en_US-sorted), Devs (ibdev names, en_US-sorted), Links in the
// tool's print order (netdev readdir order). iface/Links derivation was
// verified live on sync-spark-1 (four Up ports; phys_state "5: LinkUp"
// and state "4: ACTIVE" confirm the carrier==1 signal there).
package netlink

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
)

// lessName and caseRank compare interface names the same way `sort`
// orders them under the original implementation's en_US locale:
// case-insensitive first, then a lowercase-first case tie-break (so
// "enp1..." precedes "enP2..." — byte order reverses them, putting 'P'
// first). Digits and punctuation can never differ at a tie-break position
// (case-folding would already have compared them equal), so they keep byte
// order.
//
// These are byte-identical replicas of fabric.lessName/fabric.caseRank.
// They live here instead of importing fabric (unexported there) so this
// package can sort ParsedIfaces without touching fabric.go; any drift
// between the two breaks detect_ifaces ordering and must be caught by the
// equivalence test against fabric.ParseIdev2Netdev in this package.
func lessName(a, b string) bool {
	la, lb := strings.ToLower(a), strings.ToLower(b)
	if la != lb {
		return la < lb
	}
	for i := 0; i < len(a) && i < len(b); i++ {
		if a[i] == b[i] {
			continue
		}
		return caseRank(a[i]) < caseRank(b[i])
	}
	return len(a) < len(b)
}

func caseRank(c byte) int {
	switch {
	case c >= 'a' && c <= 'z':
		return int(c-'a')*2 + 0
	case c >= 'A' && c <= 'Z':
		return int(c-'A')*2 + 1
	default:
		return int(c)
	}
}

// Scan reads <root>/class/net (default /sys) and returns the Up HCA
// mapping as fabric.ParsedIfaces: Ifaces (netdev) and Devs (ibdev) sorted
// with the replica en_US comparator, Links in /sys/class/net readdir
// order (matching ibdev2netdev's netdev-iteration print order).
//
// A netdev counts as Up iff it has a device/infiniband/<dev> entry for
// some HCA and its carrier file reads "1" — the (Up) criterion strace
// attributes to ibdev2netdev. Netdevs without an infiniband device dir
// (lo, docker0, enP7s7, wifi) and down/unbound ports are skipped, as the
// tool's Down/Disabled lines are skipped by the oracle.
func Scan(root string) (fabric.ParsedIfaces, error) {
	netDir := filepath.Join(root, "class", "net")
	dir, err := os.Open(netDir)
	if err != nil {
		return fabric.ParsedIfaces{}, fmt.Errorf("netlink: scan ibdev netdevs: %w", err)
	}
	defer func() { _ = dir.Close() }()
	// Readdirnames preserves kernel readdir order (creation order), not
	// alphabetical — the order ibdev2netdev prints its lines in. Do NOT
	// replace with os.ReadDir, which sorts.
	netdevs, err := dir.Readdirnames(-1)
	if err != nil {
		return fabric.ParsedIfaces{}, fmt.Errorf("netlink: scan ibdev netdevs: %w", err)
	}
	var parsed fabric.ParsedIfaces
	for _, netdev := range netdevs {
		ibdir := filepath.Join(netDir, netdev, "device", "infiniband")
		entries, err := os.ReadDir(ibdir)
		if err != nil || len(entries) == 0 {
			continue // not an IB-backed netdev (lo, docker0, enP7s7, wifi)
		}
		// An IB-backed netdev maps to exactly one HCA on mlx5; iterate
		// all entries anyway so multi-entry setups stay complete.
		// Only Up pairs record a Link (mirroring the $6 == "(Up)" filter
		// fabric.ParseIdev2Netdev applies for Links).
		carrier := readCarrier(filepath.Join(netDir, netdev, "carrier"))
		if carrier != "1" {
			continue
		}
		for _, e := range entries {
			dev := e.Name()
			parsed.Links = append(parsed.Links, fabric.IfaceLink{Dev: dev, Iface: netdev})
			parsed.Ifaces = append(parsed.Ifaces, netdev)
			parsed.Devs = append(parsed.Devs, dev)
		}
	}
	sort.Slice(parsed.Ifaces, func(i, j int) bool { return fabric.Less(parsed.Ifaces[i], parsed.Ifaces[j]) })
	sort.Slice(parsed.Devs, func(i, j int) bool { return fabric.Less(parsed.Devs[i], parsed.Devs[j]) })
	if len(parsed.Ifaces) == 0 {
		return fabric.ParsedIfaces{}, fmt.Errorf("netlink: scan ibdev netdevs: no interfaces Up")
	}
	return parsed, nil
}

// ScanSys is Scan rooted at /sys (the installed DGX Spark layout).
func ScanSys() (fabric.ParsedIfaces, error) {
	return Scan("/sys")
}

// readCarrier reads a sysfs carrier file ("1"/"0"); any failure reads as
// not-Up, matching a missing carrier (unbound or virtual netdev).
func readCarrier(path string) string {
	raw, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(raw))
}
