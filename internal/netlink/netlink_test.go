package netlink

import (
	"bytes"
	_ "embed"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"unsafe"

	"github.com/beardedeagle/dgx/internal/fabric"
)

// Fixtures: raw RTM_GETADDR/RTM_GETLINK dump dumps captured live from
// sync-spark-1 (kernel 7.0.0-1025-nvidia) — unfiltered, full multipart
// replies including NLMSG_DONE, exactly as exchange() assembles them.
// Expected values below (10.100.224.1 for enp1s0f0np0, enP7s7, lo 127.0.0.1)
// are the same addresses `ip -4 -o addr show` prints on that box, so the
// parser is verified against an independent oracle, not the builders.
//
//go:embed testdata/addr.bin
var capturedAddrDump []byte

//go:embed testdata/link.bin
var capturedLinkDump []byte

func mustHex(t *testing.T, s string) []byte {
	t.Helper()
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Fatalf("hex decode: %v", err)
	}
	return b
}

func TestBuildGetAddrRequest(t *testing.T) {
	// len=24, type=22 (GETADDR), flags REQUEST|ROOT|MATCH=0x301, seq=7,
	// pid 0, zero ifaddrmsg.
	want := mustHex(t, "180000001600010307000000000000000000000000000000")
	if got := buildGetAddrRequest(7); !bytes.Equal(got, want) {
		t.Errorf("buildGetAddrRequest = %x, want %x", got, want)
	}
}

func TestBuildGetLinkRequest(t *testing.T) {
	// len=32, type=18 (GETLINK), flags 0x301, seq=7, zero ifinfomsg.
	want := mustHex(t, "2000000012000103070000000000000000000000000000000000000000000000")
	if got := buildGetLinkRequest(7); !bytes.Equal(got, want) {
		t.Errorf("buildGetLinkRequest = %x, want %x", got, want)
	}
}

func TestParseCapturedAddrs(t *testing.T) {
	addrs, err := parseAddrs(capturedAddrDump, false)
	if err != nil {
		t.Fatalf("parseAddrs(captured): %v", err)
	}
	byIndex := map[int32]string{}
	for _, a := range addrs {
		if byIndex[a.Index] == "" {
			byIndex[a.Index] = a.IPv4
		}
	}
	// enp1s0f0np0 is ifindex 3 with 10.100.224.1/24 on the capture box.
	if byIndex[3] != "10.100.224.1" {
		t.Errorf("addr idx 3 = %q, want 10.100.224.1 (all: %v)", byIndex[3], byIndex)
	}
	// lo is index 1 with 127.0.0.1/8 scope host (prefixlen 8, scope 254).
	if byIndex[1] != "127.0.0.1" {
		t.Errorf("addr idx 1 (lo) = %q, want 127.0.0.1", byIndex[1])
	}
	if v4, ok := firstIPv4(addrs, 3); !ok || v4 != "10.100.224.1" {
		t.Errorf("firstIPv4(idx 3) = %q, %v; want 10.100.224.1", v4, ok)
	}
	if _, ok := firstIPv4(addrs, 999); ok {
		t.Error("firstIPv4(idx 999) = found, want not found")
	}
	// Every entry must carry a valid dotted IPv4 (IGA_LOCAL or IGA_ADDRESS).
	for _, a := range addrs {
		if a.IPv4 == "" {
			t.Error("empty IPv4 in captured dump")
		}
	}
}

func TestParseCapturedLinks(t *testing.T) {
	links, err := parseLinks(capturedLinkDump)
	if err != nil {
		t.Fatalf("parseLinks(captured): %v", err)
	}
	var found Link
	for _, l := range links {
		if l.Name == "enp1s0f0np0" {
			found = l
			break
		}
	}
	// Cross-checked with `ip -j link show dev enp1s0f0np0`: operstate UP,
	// no linkinfo (plain mlx5 netdev).
	if found.Index != 3 {
		t.Errorf("enp1s0f0np0 index = %d, want 3", found.Index)
	}
	if found.OperState != IfOperUp {
		t.Errorf("enp1s0f0np0 operstate = %d, want IfOperUp (%d)", found.OperState, IfOperUp)
	}
	if found.Kind != "" {
		t.Errorf("enp1s0f0np0 kind = %q, want empty", found.Kind)
	}
	if len(links) < 4 {
		t.Errorf("parsed %d links, want >= 4", len(links))
	}
}

func TestParseMessagesMalformed(t *testing.T) {
	shortLen := make([]byte, 16) // nlmsg_len = 8 (< 16)
	shortLen[0] = 8
	pastEnd := make([]byte, 16) // nlmsg_len = 255 (> buffer)
	pastEnd[0] = 0xff
	for _, buf := range [][]byte{
		{0x01, 0x02}, // shorter than a header
		shortLen,     // nlmsg_len below minimum
		pastEnd,      // nlmsg_len beyond buffer
		append(mustHex(t, "10000000140000000100000000000000"), 0x01), // trailing garbage
	} {
		if _, err := parseMessages(buf); err == nil {
			t.Errorf("parseMessages(%x) = nil error, want rejection", buf)
		}
	}
}

func TestParseAddrLiteral(t *testing.T) {
	// Hand-built NEWADDR for eth0 (idx 5) with IFA_LOCAL 192.168.1.50/24.
	buf := mustHex(t, "20000000140000000100000000000000021800000500000008000200c0a80132")
	got, err := parseAddrs(buf, false)
	if err != nil {
		t.Fatalf("parseAddrs(literal): %v", err)
	}
	if len(got) != 1 || got[0].Index != 5 || got[0].IPv4 != "192.168.1.50" {
		t.Errorf("parseAddrs(literal) = %+v, want [{5 192.168.1.50}]", got)
	}
	if got[0].PrefixLen != 24 {
		t.Errorf("prefixlen = %d, want 24", got[0].PrefixLen)
	}
}

func TestParseAddrLocalWinsOverAddress(t *testing.T) {
	// p2p style: IFA_ADDRESS (dest 10.0.0.2) present before IFA_LOCAL
	// (local 10.0.0.1) — IFA_LOCAL must win like `ip` shows.
	buf := mustHex(t, "28000000140000000100000000000000"+
		"0218000006000000"+
		"080001000a000002"+ // IFA_ADDRESS 10.0.0.2
		"080002000a000001") // IFA_LOCAL 10.0.0.1
	got, err := parseAddrs(buf, false)
	if err != nil {
		t.Fatalf("parseAddrs(p2p): %v", err)
	}
	if len(got) != 1 || got[0].IPv4 != "10.0.0.1" {
		t.Errorf("parseAddrs(p2p) = %+v, want local 10.0.0.1", got)
	}
}

func TestGenlAttr(t *testing.T) {
	// "eth0\0" is 5 bytes: attr len 4+5=9, padded to 12.
	want := mustHex(t, "090002006574683000000000")
	if got := genlAttr(2, []byte("eth0\x00")); !bytes.Equal(got, want) {
		t.Errorf("genlAttr = %x, want %x", got, want)
	}
}

func TestBuildEthtoolRequestMatchesStraceShape(t *testing.T) {
	// strace-observed ethtool LINKMODES_GET for enp1s0f0np0 (family 23,
	// seq 2): genl cmd 4/version 1, nest 0x14/0x8001, devname attr
	// 0x10/2. Ours differs only in nlmsg_flags: ethtool adds NLM_F_ACK
	// (0x0500), we send NLM_F_REQUEST alone (0x0100).
	got := buildEthtoolRequest(23, 4, 2, "enp1s0f0np0")
	want := mustHex(t, "28000000170001000200000000000000040100001400018010000200656e7031733066306e703000")
	if !bytes.Equal(got, want) {
		t.Errorf("buildEthtoolRequest = %x, want %x", got, want)
	}
	// Second oracle: the devname bytes really spell the interface.
	if !bytes.Contains(got, []byte("enp1s0f0np0\x00")) {
		t.Error("buildEthtoolRequest missing devname")
	}
}

func TestParseSpeedLiteral(t *testing.T) {
	// Hand-built LINKMODES_GET_REPLY: family 23, cmd 4, SPEED attr
	// (type 5, u32 200000 = 0x30d40) — the live probe's exact value.
	buf := mustHex(t, "1c0000001700000003000000000000000401000008000500400d0300")
	msgs, err := parseMessages(buf)
	if err != nil {
		t.Fatalf("parseMessages(speed): %v", err)
	}
	speed, ok := parseSpeed(msgs)
	if !ok || speed != 200000 {
		t.Errorf("parseSpeed = %d, %v; want 200000", speed, ok)
	}
	// no-SPEED message must report not-found (caller falls back to unknown).
	bare := mustHex(t, "1400000017000000030000000000000004010000")
	msgs, err = parseMessages(bare)
	if err != nil {
		t.Fatalf("parseMessages(bare): %v", err)
	}
	if _, ok := parseSpeed(msgs); ok {
		t.Error("parseSpeed(bare) = found, want not found")
	}
}

func TestEthtoolStructSizes(t *testing.T) {
	// Must match the C structs in linux/ethtool.h (checked on spark-1).
	if got := unsafe.Sizeof(ethDrvInfo{}); got != 196 {
		t.Errorf("ethDrvInfo size = %d, want 196", got)
	}
	if got := unsafe.Sizeof(ethRingParam{}); got != 36 {
		t.Errorf("ethRingParam size = %d, want 36", got)
	}
	if got := unsafe.Sizeof(ethChannels{}); got != 36 {
		t.Errorf("ethChannels size = %d, want 36", got)
	}
	if got := unsafe.Sizeof(ifreq{}); got != 40 {
		t.Errorf("ifreq size = %d, want 40", got)
	}
}

func TestCstrAndRingValue(t *testing.T) {
	if got := cstr([]byte("mlx5_core\x00garbage")); got != "mlx5_core" {
		t.Errorf("cstr = %q, want mlx5_core", got)
	}
	if got := cstr(bytes.Repeat([]byte("x"), 32)); len(got) != 32 {
		t.Errorf("cstr (no NUL) len = %d, want 32", len(got))
	}
	if got := ringValue(1024); got != "1024" {
		t.Errorf("ringValue(1024) = %q", got)
	}
	// ethtool prints zero fields as n/a (fixture: "RX Mini: n/a").
	if got := ringValue(0); got != "n/a" {
		t.Errorf("ringValue(0) = %q, want n/a", got)
	}
}

func TestOffloadsError(t *testing.T) {
	if _, err := Offloads("enp1s0f0np0"); !errors.Is(err, ErrOffloadsUnsupported) {
		t.Errorf("Offloads err = %v, want ErrOffloadsUnsupported", err)
	}
}

func TestLessNameEnUS(t *testing.T) {
	// The distinction fabric.fabric.Less exists for: en_US puts enp1 before
	// enP2 (case-insensitive first); byte order reverses them.
	if !fabric.Less("enp1s0f0np0", "enP2p1s0f0np0") {
		t.Error("fabric.Less(enp1, enP2) = false, want true (en_US)")
	}
	if fabric.Less("enP2p1s0f0np0", "enp1s0f0np0") {
		t.Error("fabric.Less(enP2, enp1) = true, want false (en_US)")
	}
}

// writeFakeSysfs builds a class/net tree: up netdev->dev pairs, one down
// pair, and non-IB netdevs. netdevs/dir order is creation order on tmpfs.
func writeFakeSysfs(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	up := [][2]string{
		{"enp1s0f0np0", "rocep1s0f0"},
		{"enp1s0f1np1", "rocep1s0f1"},
		{"enP2p1s0f0np0", "roceP2p1s0f0"},
		{"enP2p1s0f1np1", "roceP2p1s0f1"},
	}
	for _, p := range up {
		dir := filepath.Join(root, "class", "net", p[0], "device", "infiniband", p[1])
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, "class", "net", p[0], "carrier"), []byte("1\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// A down port: backing + carrier 0 -> excluded everywhere.
	dir := filepath.Join(root, "class", "net", "enp9s9", "device", "infiniband", "gonep9s9")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "class", "net", "enp9s9", "carrier"), []byte("0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Non-IB netdevs: no device/infiniband (lo, docker0, enP7s7).
	for _, nd := range []string{"lo", "docker0", "enP7s7"} {
		if err := os.MkdirAll(filepath.Join(root, "class", "net", nd), 0o755); err != nil {
			t.Fatal(err)
		}
		_ = os.WriteFile(filepath.Join(root, "class", "net", nd, "carrier"), []byte("1\n"), 0o644)
	}
	return root
}

func TestScanMatchesFabricParser(t *testing.T) {
	// Equivalence: Scan over the fake sysfs must equal
	// fabric.ParseIdev2Netdev over the equivalent ibdev2netdev text —
	// the exact substitution commands/doctor_helpers.detectIfaces makes.
	root := writeFakeSysfs(t)
	got, err := Scan(root)
	if err != nil {
		t.Fatalf("Scan: %v", err)
	}
	text := "rocep1s0f0 port 1 ==> enp1s0f0np0 (Up)\n" +
		"rocep1s0f1 port 1 ==> enp1s0f1np1 (Up)\n" +
		"roceP2p1s0f0 port 1 ==> enP2p1s0f0np0 (Up)\n" +
		"roceP2p1s0f1 port 1 ==> enP2p1s0f1np1 (Up)\n" +
		"gonep9s9 port 1 ==> enp9s9 (Down)\n"
	want, err := fabric.ParseIdev2Netdev(text)
	if err != nil {
		t.Fatalf("fabric.ParseIdev2Netdev: %v", err)
	}
	if !slices.Equal(got.Ifaces, want.Ifaces) {
		t.Errorf("Ifaces = %v, want %v", got.Ifaces, want.Ifaces)
	}
	if !slices.Equal(got.Devs, want.Devs) {
		t.Errorf("Devs = %v, want %v", got.Devs, want.Devs)
	}
	if len(got.Links) != len(want.Links) {
		t.Fatalf("Links = %v, want %v", got.Links, want.Links)
	}
	// Links keep per-netdev readdir order on both sides (ibdev2netdev
	// print order vs. Scan readdir order), so compare as a set.
	gotLinks := append([]fabric.IfaceLink(nil), got.Links...)
	wantLinks := append([]fabric.IfaceLink(nil), want.Links...)
	lessLink := func(a, b fabric.IfaceLink) int {
		if a.Dev < b.Dev {
			return -1
		} else if a.Dev > b.Dev {
			return 1
		}
		return 0
	}
	slices.SortFunc(gotLinks, lessLink)
	slices.SortFunc(wantLinks, lessLink)
	if len(gotLinks) != len(wantLinks) {
		t.Fatalf("Links mismatch: %v vs %v", gotLinks, wantLinks)
	}
	for i := range gotLinks {
		if gotLinks[i] != wantLinks[i] {
			t.Errorf("Links[%d] = %+v, want %+v", i, gotLinks[i], wantLinks[i])
		}
	}
	// The en_US sort puts lowercase-first enp1/enP2 order exactly as
	// fabric's sort does — asserted verbatim (not set-equal).
	wantIfaces := []string{"enp1s0f0np0", "enp1s0f1np1", "enP2p1s0f0np0", "enP2p1s0f1np1"}
	if !slices.Equal(got.Ifaces, wantIfaces) {
		t.Errorf("Ifaces order = %v, want %v", got.Ifaces, wantIfaces)
	}
}

func TestScanNoUpAndMissingRoot(t *testing.T) {
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "class", "net", "enp1s0f0np0", "device", "infiniband", "rocep1s0f0"), 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(root, "class", "net", "enp1s0f0np0", "carrier"), []byte("0\n"), 0o644)
	if _, err := Scan(root); err == nil {
		t.Error("Scan(all down) = nil error, want fail-closed")
	}
	if _, err := Scan(filepath.Join(root, "nonexistent")); err == nil {
		t.Error("Scan(missing root) = nil error, want failure")
	}
}

func TestNonLinuxQueriesUnsupported(t *testing.T) {
	if runtime.GOOS == "linux" {
		t.Skip("Linux-only exclusion")
	}
	if _, err := AddressQuery("enp1s0f0np0"); !errors.Is(err, ErrUnsupported) {
		t.Errorf("AddressQuery err = %v, want ErrUnsupported", err)
	}
	if _, err := Speed("enp1s0f0np0"); !errors.Is(err, ErrUnsupported) {
		t.Errorf("Speed err = %v, want ErrUnsupported", err)
	}
	if _, err := Info("enp1s0f0np0"); !errors.Is(err, ErrUnsupported) {
		t.Errorf("Info err = %v, want ErrUnsupported", err)
	}
}

func TestRoCEv2IPv4ReadsGIDsFromMatchingPorts(t *testing.T) {
	root := t.TempDir()
	install := func(path, value string) {
		t.Helper()
		path = filepath.Join(root, "class", "infiniband", "mlx5_0", "ports", path)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(value+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, row := range []struct{ port, iface, gidType, address string }{
		{"1", "other", "RoCE v2", "::ffff:192.0.2.1"},
		{"2", "rail0", "RoCE v2", "::ffff:192.0.2.2"},
		{"3", "rail0", "IB/RoCE v1", "::ffff:192.0.2.3"},
		{"4", "rail0", "RoCE v2", "2001:db8::4"},
	} {
		install(row.port+"/gid_attrs/ndevs/0", row.iface)
		install(row.port+"/gid_attrs/types/0", row.gidType)
		install(row.port+"/gids/0", row.address)
	}
	got, err := RoCEv2IPv4(root, "mlx5_0", "rail0")
	if err != nil || len(got) != 1 || !got["192.0.2.2"] {
		t.Fatalf("RoCEv2 IPv4 addresses = %v, %v", got, err)
	}
}
