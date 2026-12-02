package nccl

import (
	"reflect"
	"strings"
	"testing"
)

func TestSelectRoute(t *testing.T) {
	for _, tc := range []struct{ name, in, want string }{
		{"sync-shared-switch", "10.0.1.1/24 10.0.2.1/24\n10.0.1.2/24 10.0.3.1/24\n10.0.2.2/24 10.0.3.2/24", "24"},
		{"fresh-pair", "10.0.0.1/30 10.0.0.5/30\n10.0.0.2/30 10.0.0.9/30\n10.0.0.6/30 10.0.0.10/30", "30"},
		{"mixed-rails", "10.1.0.1/24 10.0.0.5/30\n10.1.0.2/24 10.0.0.9/30\n10.0.0.6/30 10.0.0.10/30", "30"},
		{"partial-coverage", "10.0.1.1/24 10.0.2.1/24\n10.0.1.2/24 10.0.3.2/24\n10.0.2.2/24 10.0.3.1/24", "24"},
		{"three-rails", "10.0.1.1/24 10.0.2.1/24 10.0.3.1/24\n10.0.1.2/24 10.0.3.2/24 10.0.4.1/24\n10.0.2.2/24 10.0.4.2/24 10.0.3.3/24", "24"},
		{"incompatible", "10.1.0.1/24 10.0.0.5/30\n10.1.0.200/24 10.0.0.9/30\n10.0.0.6/30 10.0.0.10/30", "incompatible"},
		{"two-ranks-off", "10.0.1.1/24\n10.0.1.2/24", "off"},
		{"three-shared-off", "10.0.1.1/24\n10.0.1.2/24\n10.0.1.3/24", "off"},
		{"trailing-newline", "10.0.1.1/24\n10.0.1.2/24\n", "off"},
		{"within-rail-spread", "10.0.1.1/24 10.0.2.1/24\n10.0.1.129/24 10.0.2.128/24\n10.0.1.130/24 10.0.2.129/24", "off"},
		{"slash25-full", "10.0.1.1/25 10.0.2.1/25\n10.0.1.2/25 10.0.2.2/25\n10.0.1.100/25 10.0.2.100/25", "off"},
		{"leading-zero-mask", "10.0.1.1/024\n10.0.1.2/024", "off"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := SelectRoute(tc.in)
			if err != nil {
				t.Fatalf("SelectRoute: %v", err)
			}
			if got != tc.want {
				t.Errorf("SelectRoute = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestSelectRouteInvalid(t *testing.T) {
	for _, tc := range []struct{ name, in string }{
		{"empty", ""},
		{"blank-line", "10.0.1.1/24\n\n10.0.1.2/24"},
		{"single-row", "10.0.1.1/24 10.0.2.1/24"},
		{"duplicate-in-rail", "10.0.1.1/24 10.0.2.1/24\n10.0.1.1/24 10.0.2.2/24\n10.0.1.2/24 10.0.2.3/24"},
		{"two-ports-one-subnet", "10.0.1.1/24 10.0.1.2/24\n10.0.1.3/24 10.0.2.1/24\n10.0.1.4/24 10.0.2.2/24"},
		{"bad-address", "10.0.1.1/24\nnope/24"},
		{"leading-zero-octet", "010.0.1.1/24\n10.0.1.2/24"},
		{"bad-prefix", "10.0.1.1/33\n10.0.1.2/24"},
		{"bare-addresses", "10.0.1.1\n10.0.1.2"},
		{"differing-masks", "10.0.1.1/24\n10.0.1.1/25"},
		{"lone-rail-addresses", "10.0.1.1/24\n10.0.1.2/24\n10.0.1.3/24\n10.0.2.1/24"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := SelectRoute(tc.in)
			if err == nil {
				t.Fatalf("SelectRoute = %q, want rejection", got)
			}
			if !strings.Contains(err.Error(), "Cannot determine NCCL subnet routing") {
				t.Errorf("error = %q, want the original implementation exit sentence", err)
			}
		})
	}
}

func TestRankCIDRs(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   RankCIDRInput
		want string
		fail bool
	}{
		{"two-hcas",
			RankCIDRInput{
				IBDev2Netdev: "mlx5_0 port 1 ==> cx0 (Up)\nmlx5_1 port 1 ==> cx1 (Up)",
				AddrOutputs: map[string]string{
					"cx0": "2: cx0    inet 10.0.1.1/24 brd 10.0.1.255 scope global cx0",
					"cx1": "3: cx1    inet 10.0.2.1/24 brd 10.0.2.255 scope global cx1",
				}},
			"10.0.1.1/24 10.0.2.1/24", false},
		{"down-filtered",
			RankCIDRInput{
				IBDev2Netdev: "mlx5_0 port 1 ==> cx0 (Down)\nmlx5_1 port 1 ==> cx1 (Up)",
				AddrOutputs: map[string]string{
					"cx1": "3: cx1    inet 10.0.2.1/24 brd 10.0.2.255 scope global cx1",
				}},
			"10.0.2.1/24", false},
		{"loose-inventory-format",
			RankCIDRInput{
				IBDev2Netdev: "mlx5_0 port 1 ==> cx0 (Up) extra fields here",
				AddrOutputs: map[string]string{
					"cx0": "2: cx0    inet 10.0.1.1/24 brd 10.0.1.255 scope global cx0",
				}},
			"10.0.1.1/24", false},
		{"dotted-cheat", // the original implementation checks shape here, strictness later
			RankCIDRInput{
				IBDev2Netdev: "mlx5_0 port 1 ==> cx0 (Up)",
				AddrOutputs: map[string]string{
					"cx0": "2: cx0    inet 999.1.1.1/24 brd 10.0.1.255 scope global cx0",
				}},
			"999.1.1.1/24", false},
		{"duplicate-interface",
			RankCIDRInput{
				IBDev2Netdev: "mlx5_0 port 1 ==> cx0 (Up)\nmlx5_0 port 2 ==> cx0 (Up)",
				AddrOutputs: map[string]string{
					"cx0": "2: cx0    inet 10.0.1.1/24 brd 10.0.1.255 scope global cx0",
				}},
			"10.0.1.1/24 10.0.1.1/24", false},
		{"none-up",
			RankCIDRInput{
				IBDev2Netdev: "mlx5_0 port 1 ==> cx0 (Down)",
				AddrOutputs: map[string]string{
					"cx0": "2: cx0    inet 10.0.1.1/24 brd 10.0.1.255 scope global cx0",
				}},
			"", true},
		{"empty-inventory", RankCIDRInput{IBDev2Netdev: ""}, "", true},
		{"bad-interface-name",
			RankCIDRInput{
				IBDev2Netdev: "mlx5_0 port 1 ==> cx0:x (Up)",
				AddrOutputs: map[string]string{
					"cx0:x": "2: cx0:x    inet 10.0.1.1/24 brd 10.0.1.255 scope global cx0:x",
				}},
			"", true},
		{"missing-output",
			RankCIDRInput{
				IBDev2Netdev: "mlx5_0 port 1 ==> cx0 (Up)",
				AddrOutputs:  map[string]string{},
			}, "", true},
		{"empty-output",
			RankCIDRInput{
				IBDev2Netdev: "mlx5_0 port 1 ==> cx0 (Up)",
				AddrOutputs:  map[string]string{"cx0": ""},
			}, "", true},
		{"multi-line-output",
			RankCIDRInput{
				IBDev2Netdev: "mlx5_0 port 1 ==> cx0 (Up)",
				AddrOutputs: map[string]string{
					"cx0": "2: cx0    inet 10.0.1.1/24 brd 10.0.1.255 scope global cx0\n" +
						"3: cx0    inet 10.0.2.1/24 brd 10.0.2.255 scope global cx0",
				}},
			"", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := RankCIDRs(tc.in)
			if tc.fail {
				if err == nil {
					t.Fatalf("RankCIDRs = %q, want rejection", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("RankCIDRs: %v", err)
			}
			if got != tc.want {
				t.Errorf("RankCIDRs = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestRouteEnv(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   RouteEnvInput
		want []EnvAssignment
	}{
		{"switched-fabric", RouteEnvInput{ManagementFabric: false, StoredPrefix: "24"}, nil},
		{"existing-fabric", RouteEnvInput{ManagementFabric: true, StoredPrefix: "24"}, []EnvAssignment{
			{Name: "NCCL_IB_SUBNET_AWARE_ROUTING", Value: "1"},
			{Name: "NCCL_IB_SUBNET_PREFIX_LEN", Value: "24"},
			{Name: "NCCL_IB_ADDR_FAMILY", Value: "AF_INET"},
			{Name: "NCCL_NET_PLUGIN", Value: "none"},
		}},
		{"direct-fabric-stored-off", RouteEnvInput{ManagementFabric: true, StoredPrefix: "off"}, nil},
		{"older-registration-live", RouteEnvInput{ManagementFabric: true, LivePrefix: "30", LiveOK: true}, []EnvAssignment{
			{Name: "NCCL_IB_SUBNET_AWARE_ROUTING", Value: "1"},
			{Name: "NCCL_IB_SUBNET_PREFIX_LEN", Value: "30"},
			{Name: "NCCL_IB_ADDR_FAMILY", Value: "AF_INET"},
			{Name: "NCCL_NET_PLUGIN", Value: "none"},
		}},
		{"stored-wins-over-live", RouteEnvInput{ManagementFabric: true, StoredPrefix: "24", LivePrefix: "30", LiveOK: true}, []EnvAssignment{
			{Name: "NCCL_IB_SUBNET_AWARE_ROUTING", Value: "1"},
			{Name: "NCCL_IB_SUBNET_PREFIX_LEN", Value: "24"},
			{Name: "NCCL_IB_ADDR_FAMILY", Value: "AF_INET"},
			{Name: "NCCL_NET_PLUGIN", Value: "none"},
		}},
		{"switched-never-needs-live", RouteEnvInput{}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := RouteEnv(tc.in)
			if err != nil {
				t.Fatalf("RouteEnv: %v", err)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("RouteEnv = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestRouteEnvErrors(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   RouteEnvInput
	}{
		{"no-prefix-no-live", RouteEnvInput{ManagementFabric: true}},
		{"live-failed", RouteEnvInput{ManagementFabric: true, LiveOK: false}},
		{"stored-incompatible", RouteEnvInput{ManagementFabric: true, StoredPrefix: "incompatible"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := RouteEnv(tc.in); err == nil {
				t.Fatal("RouteEnv = nil error, want rejection")
			}
		})
	}
}

func TestRouteAssignments(t *testing.T) {
	if got, err := RouteAssignments(""); err != nil || got != nil {
		t.Errorf("RouteAssignments(\"\") = %v, %v, want nil, nil", got, err)
	}
	if got, err := RouteAssignments("off"); err != nil || got != nil {
		t.Errorf("RouteAssignments(off) = %v, %v, want nil, nil", got, err)
	}
	for _, prefix := range []string{"1", "9", "10", "19", "20", "29", "30", "31", "32"} {
		got, err := RouteAssignments(prefix)
		if err != nil {
			t.Errorf("RouteAssignments(%q): %v", prefix, err)
			continue
		}
		if len(got) != 4 || got[1].String() != "NCCL_IB_SUBNET_PREFIX_LEN="+prefix {
			t.Errorf("RouteAssignments(%q) = %v", prefix, got)
		}
	}
	for _, prefix := range []string{"0", "33", "024", "x", "incompatible", "-1"} {
		if _, err := RouteAssignments(prefix); err == nil {
			t.Errorf("RouteAssignments(%q) = nil error, want rejection", prefix)
		}
	}
	if _, err := RouteAssignments("incompatible"); err == nil ||
		!strings.Contains(err.Error(), "No single NCCL IPv4 prefix distinguishes") {
		t.Errorf("RouteAssignments(incompatible) error = %v", err)
	}
	// Each call returns a fresh slice: mutating one must not leak into the next.
	first, err := RouteAssignments("24")
	if err != nil {
		t.Fatalf("RouteAssignments: %v", err)
	}
	first[0].Value = "mutated"
	second, err := RouteAssignments("24")
	if err != nil {
		t.Fatalf("RouteAssignments: %v", err)
	}
	if second[0].Value != "1" {
		t.Errorf("shared backing array: second call sees %q", second[0].Value)
	}
}
