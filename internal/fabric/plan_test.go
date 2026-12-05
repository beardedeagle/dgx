package fabric

import (
	"slices"
	"testing"
)

func TestRenderNetplan(t *testing.T) {
	for _, tc := range []struct {
		name   string
		base   string
		node   int
		ifaces []string
		mtu    string
		want   string
	}{
		{
			name:   "single iface with mtu",
			base:   "192.168",
			node:   1,
			ifaces: []string{"cx0"},
			mtu:    "9000",
			want: "network:\n" +
				"  version: 2\n" +
				"  ethernets:\n" +
				"    cx0:\n" +
				"      addresses:\n" +
				"        - 192.168.100.10/24\n" +
				"      dhcp4: no\n" +
				"      mtu: 9000\n",
		},
		{
			name:   "multiple ifaces with mtu",
			base:   "10.200",
			node:   1,
			ifaces: []string{"cx0", "cx1"},
			mtu:    "9000",
			want: "network:\n" +
				"  version: 2\n" +
				"  ethernets:\n" +
				"    cx0:\n" +
				"      addresses:\n" +
				"        - 10.200.100.10/24\n" +
				"      dhcp4: no\n" +
				"      mtu: 9000\n" +
				"    cx1:\n" +
				"      addresses:\n" +
				"        - 10.200.101.10/24\n" +
				"      dhcp4: no\n" +
				"      mtu: 9000\n",
		},
		{
			name:   "single iface without mtu",
			base:   "10.200",
			node:   1,
			ifaces: []string{"cx0"},
			want: "network:\n" +
				"  version: 2\n" +
				"  ethernets:\n" +
				"    cx0:\n" +
				"      addresses:\n" +
				"        - 10.200.100.10/24\n" +
				"      dhcp4: no\n",
		},
		{
			name:   "multiple ifaces without mtu",
			base:   "192.168",
			node:   2,
			ifaces: []string{"cx0", "cx1"},
			mtu:    "",
			want: "network:\n" +
				"  version: 2\n" +
				"  ethernets:\n" +
				"    cx0:\n" +
				"      addresses:\n" +
				"        - 192.168.100.11/24\n" +
				"      dhcp4: no\n" +
				"    cx1:\n" +
				"      addresses:\n" +
				"        - 192.168.101.11/24\n" +
				"      dhcp4: no\n",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := RenderNetplan(tc.base, tc.node, tc.ifaces, tc.mtu)
			if err != nil {
				t.Fatalf("RenderNetplan: %v", err)
			}
			if got != tc.want {
				t.Errorf("RenderNetplan\ngot:\n%s\nwant:\n%s", got, tc.want)
			}
		})
	}
}

func TestRenderNetplanInvalid(t *testing.T) {
	for _, tc := range []struct {
		name   string
		base   string
		node   int
		ifaces []string
		mtu    string
	}{
		{"no interfaces", "192.168", 1, nil, "9000"},
		{"bad mtu", "192.168", 1, []string{"cx0"}, "fast"},
		{"zero mtu", "192.168", 1, []string{"cx0"}, "0"},
		{"empty base", "", 1, []string{"cx0"}, ""},
		{"node zero", "192.168", 0, []string{"cx0"}, ""},
		{"empty iface", "192.168", 1, []string{""}, ""},
		{"iface with space", "192.168", 1, []string{"cx 0"}, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := RenderNetplan(tc.base, tc.node, tc.ifaces, tc.mtu); err == nil {
				t.Errorf("RenderNetplan(%q, %d, %v, %q) = nil error, want rejection",
					tc.base, tc.node, tc.ifaces, tc.mtu)
			}
		})
	}
}

func TestParseIdev2Netdev(t *testing.T) {
	output := "mlx5_1 port 1 ==> cx1 (Up)\n" +
		"mlx5_0 port 2 ==> cx0 (Down)\n" +
		"mlx5_2 port 1 ==> cx2 (Up)\n" +
		"mlx5_3 port 1 ==> eth7 (Up)extra\n" +
		"mlx5_4 port 1 ==> cx10 (Up)\n"
	got, err := ParseIdev2Netdev(output)
	if err != nil {
		t.Fatalf("ParseIdev2Netdev: %v", err)
	}
	// cx10 sorts before cx2; eth7 counts as a Up line even though
	// its $6 is "(Up)extra", not exactly "(Up)".
	if want := []string{"cx1", "cx10", "cx2", "eth7"}; !slices.Equal(got.Ifaces, want) {
		t.Errorf("Ifaces = %v, want %v", got.Ifaces, want)
	}
	if want := []string{"mlx5_1", "mlx5_2", "mlx5_3", "mlx5_4"}; !slices.Equal(got.Devs, want) {
		t.Errorf("Devs = %v, want %v", got.Devs, want)
	}
	wantLinks := []IfaceLink{
		{Dev: "mlx5_1", Iface: "cx1"},
		{Dev: "mlx5_2", Iface: "cx2"},
		{Dev: "mlx5_4", Iface: "cx10"},
	}
	if len(got.Links) != len(wantLinks) {
		t.Fatalf("Links = %v, want %v", got.Links, wantLinks)
	}
	for i, link := range wantLinks {
		if got.Links[i] != link {
			t.Errorf("Links[%d] = %+v, want %+v", i, got.Links[i], link)
		}
	}
}

func TestParseIdev2NetdevLocaleSort(t *testing.T) {
	// Under the original implementation's en_US locale, "enp11" sorts before "enP9"
	// (digit 1 precedes 9 once cases fold); byte order reverses that.
	output := "mlxA port 1 ==> enP9 (Up)\n" +
		"mlxB port 1 ==> enp11 (Up)\n"
	got, err := ParseIdev2Netdev(output)
	if err != nil {
		t.Fatalf("ParseIdev2Netdev: %v", err)
	}
	if want := []string{"enp11", "enP9"}; !slices.Equal(got.Ifaces, want) {
		t.Errorf("Ifaces = %v, want %v", got.Ifaces, want)
	}
}

func TestParseIdev2NetdevNoUp(t *testing.T) {
	for _, output := range []string{
		"",
		"\n\n",
		"mlx5_0 port 1 ==> cx0 (Down)\nmlx5_0 port 2 ==> cx1 (Down)\n",
	} {
		if _, err := ParseIdev2Netdev(output); err == nil {
			t.Errorf("ParseIdev2Netdev(%q) = nil error, want rejection", output)
		}
	}
}

func TestInterfaceAddress(t *testing.T) {
	for _, tc := range []struct {
		name  string
		base  string
		index int
		node  int
		want  string
	}{
		{"first iface node one", "192.168", 0, 1, "192.168.100.10/24"},
		{"second iface node two", "192.168", 1, 2, "192.168.101.11/24"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := InterfaceAddress(tc.base, tc.index, tc.node)
			if err != nil {
				t.Fatalf("InterfaceAddress: %v", err)
			}
			if got != tc.want {
				t.Errorf("InterfaceAddress = %q, want %q", got, tc.want)
			}
		})
	}
	for _, tc := range []struct {
		name  string
		base  string
		index int
		node  int
	}{
		{"empty base", "", 0, 1},
		{"negative index", "192.168", -1, 1},
		{"node zero", "192.168", 0, 0},
		{"node too large", "192.168", 0, 246},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := InterfaceAddress(tc.base, tc.index, tc.node); err == nil {
				t.Errorf("InterfaceAddress(%q, %d, %d) = nil error, want rejection",
					tc.base, tc.index, tc.node)
			}
		})
	}
}
