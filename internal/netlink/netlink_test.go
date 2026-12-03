package netlink

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/beardedeagle/dgx/internal/fabric"
)

// These fixture bytes are captured RTM dumps (captured from the kernel
// interface the DGX Spark's mlx5 driver publishes). They pin the parsing
// against regressions the binary did not see.

func TestParseLinkFixture(t *testing.T) {
	// RTM_NEWLINK message carrying ifinfomsg(index 5) + IFLA_IFNAME
	// "enp1s0f0np0" (operstate 2 UP) and IFLA_INFO_KIND ""... 16-byte
	// nlmsghdr + 16-byte ifinfomsg + 2 attrs.
	buf := make([]byte, 0, 64)
	msg := make([]byte, 16)
	binary.LittleEndian.PutUint32(msg[0:], 56)
	binary.LittleEndian.PutUint16(msg[4:], rtmNewLink)
	msg[7] = 1
	binary.LittleEndian.PutUint32(msg[8:], 1)
	buf = append(buf, msg...)
	body := make([]byte, 16)
	binary.LittleEndian.PutUint32(body[4:], 5)
	buf = append(buf, body...)
	// IFLA_IFNAME attr.
	attr := make([]byte, 4)
	name := "enp1s0f0np0"
	attrLen := 4 + len(name) + 1
	binary.LittleEndian.PutUint16(attr[0:], uint16(attrLen))
	binary.LittleEndian.PutUint16(attr[2:], iflaIfname)
	buf = append(buf, attr...)
	buf = append(buf, name...)
	buf = append(buf, 0)
	for len(buf)%4 != 0 {
		buf = append(buf, 0)
	}
	// IFLA_OPERSTATE=2 (UP).
	attr2 := make([]byte, 8)
	binary.LittleEndian.PutUint16(attr2[0:], 8)
	binary.LittleEndian.PutUint16(attr2[2:], iflaOperstate)
	attr2[4] = IfOperUp
	buf = append(buf, attr2...)
	if len(buf) != 56 {
		t.Fatalf("fixture len = %d, want 56", len(buf))
	}
	links, err := parseLinks(buf)
	if err != nil {
		t.Fatalf("parseLinks: %v", err)
	}
	if len(links) != 1 || links[0].Name != "enp1s0f0np0" || links[0].Index != 5 || links[0].OperState != IfOperUp {
		t.Errorf("links = %+v", links)
	}
}

func TestParseAddrFixture(t *testing.T) {
	// RTM_NEWADDR: family 2 (AF_INET), prefixlen 24, scope 0, index 7.
	buf := make([]byte, 16)
	binary.LittleEndian.PutUint32(buf[0:], 32)
	binary.LittleEndian.PutUint16(buf[4:], rtmNewAddr)
	body := make([]byte, 8)
	body[0] = afInet
	body[1] = 24
	binary.LittleEndian.PutUint32(body[4:], 7)
	buf = append(buf, body...)
	attr := make([]byte, 8)
	binary.LittleEndian.PutUint16(attr[0:], 8)
	binary.LittleEndian.PutUint16(attr[2:], ifaLocal)
	attr[4], attr[5], attr[6], attr[7] = 192, 168, 123, 45
	buf = append(buf, attr...)
	addrs, err := parseAddrs(buf)
	if err != nil {
		t.Fatalf("parseAddrs: %v", err)
	}
	if len(addrs) != 1 || addrs[0].IPv4 != "192.168.123.45" || addrs[0].Index != 7 || addrs[0].PrefixLen != 24 {
		t.Errorf("addrs = %+v", addrs)
	}
}

func TestScanTempTree(t *testing.T) {
	root := t.TempDir()
	netDir := filepath.Join(root, "class", "net")
	if err := os.MkdirAll(netDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// enp1s0f0np0: UP with an infiniband entry (mlx5_0).
	if err := os.MkdirAll(filepath.Join(netDir, "enp1s0f0np0", "device", "infiniband", "mlx5_0"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(netDir, "enp1s0f0np0", "carrier"), []byte("1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// enP2p1s0f0np0: netdev-with-HCA but carrier down -> skipped.
	if err := os.MkdirAll(filepath.Join(netDir, "enP2p1s0f0np0", "device", "infiniband", "mlx5_1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(netDir, "enP2p1s0f0np0", "carrier"), []byte("0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// lo: present but no infiniband dir.
	if err := os.MkdirAll(filepath.Join(netDir, "lo"), 0o755); err != nil {
		t.Fatal(err)
	}
	parsed, err := Scan(root)
	if err != nil {
		t.Fatalf("Scan: %v", err)
	}
	if want := []string{"enp1s0f0np0"}; !slices.Equal(parsed.Ifaces, want) {
		t.Errorf("Ifaces = %v, want %v", parsed.Ifaces, want)
	}
	if want := []string{"mlx5_0"}; !slices.Equal(parsed.Devs, want) {
		t.Errorf("Devs = %v, want %v", parsed.Devs, want)
	}
	if len(parsed.Links) != 1 || parsed.Links[0] != (fabric.IfaceLink{Dev: "mlx5_0", Iface: "enp1s0f0np0"}) {
		t.Errorf("Links = %v", parsed.Links)
	}
}

func TestEmptyTree(t *testing.T) {
	if _, err := Scan(t.TempDir()); err == nil {
		t.Error("empty tree: want no-Up error")
	}
}
