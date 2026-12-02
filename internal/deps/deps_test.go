package deps

import (
	"slices"
	"testing"
)

// The expected sets below are pinned from the original implementation, read directly:
// cmd_install_deps (spark-pair-setup.sh:7909-7915) lists python3..openssl
// plus "${NCCL_BUILD_PACKAGES[@]}", where NCCL_BUILD_PACKAGES is defined at
// spark-pair-setup.sh:2126 as (build-essential git libopenmpi-dev
// openmpi-bin). On a DGX host (/etc/dgx-release) it appends libibverbs-dev
// librdmacm-dev, then nvidia-mlnx-tools only when ibdev2netdev is not found.
var wantDGXWithMlnx = []string{
	"python3",
	"openssh-client",
	"openssh-server",
	"netplan.io",
	"iproute2",
	"iputils-ping",
	"netcat-openbsd",
	"ethtool",
	"rsync",
	"iperf3",
	"fio",
	"openssl",
	"build-essential",
	"git",
	"libopenmpi-dev",
	"openmpi-bin",
	"libibverbs-dev",
	"librdmacm-dev",
	"nvidia-mlnx-tools",
}

var wantDGXWithoutMlnx = []string{
	"python3",
	"openssh-client",
	"openssh-server",
	"netplan.io",
	"iproute2",
	"iputils-ping",
	"netcat-openbsd",
	"ethtool",
	"rsync",
	"iperf3",
	"fio",
	"openssl",
	"build-essential",
	"git",
	"libopenmpi-dev",
	"openmpi-bin",
	"libibverbs-dev",
	"librdmacm-dev",
}

var wantNonDGX = []string{
	"python3",
	"openssh-client",
	"openssh-server",
	"netplan.io",
	"iproute2",
	"iputils-ping",
	"netcat-openbsd",
	"ethtool",
	"rsync",
	"iperf3",
	"fio",
	"openssl",
	"build-essential",
	"git",
	"libopenmpi-dev",
	"openmpi-bin",
}

func TestPackagesDGXWithMlnx(t *testing.T) {
	if got := Packages(Host{DGX: true, Ibdev2netdev: false}); !slices.Equal(got, wantDGXWithMlnx) {
		t.Errorf("Packages(DGX, no ibdev2netdev) = %v, want %v", got, wantDGXWithMlnx)
	}
}

func TestPackagesDGXWithoutMlnx(t *testing.T) {
	if got := Packages(Host{DGX: true, Ibdev2netdev: true}); !slices.Equal(got, wantDGXWithoutMlnx) {
		t.Errorf("Packages(DGX, ibdev2netdev) = %v, want %v", got, wantDGXWithoutMlnx)
	}
}

func TestPackagesNonDGX(t *testing.T) {
	// Ibdev2netdev must not matter off DGX: the original implementation's conditional
	// appends live entirely inside the /etc/dgx-release guard.
	got := Packages(Host{DGX: false, Ibdev2netdev: false})
	if !slices.Equal(got, wantNonDGX) {
		t.Errorf("Packages(non-DGX) = %v, want %v", got, wantNonDGX)
	}
}

func TestMissingNone(t *testing.T) {
	installed := map[string]bool{}
	for _, pkg := range wantDGXWithMlnx {
		installed[pkg] = true
	}
	if got := Missing(Host{DGX: true, Ibdev2netdev: false}, installed); len(got) != 0 {
		t.Errorf("Missing(all installed) = %v, want empty", got)
	}
}

func TestMissingSome(t *testing.T) {
	installed := map[string]bool{}
	for _, pkg := range wantDGXWithMlnx {
		installed[pkg] = true
	}
	delete(installed, "ethtool")
	delete(installed, "nvidia-mlnx-tools")
	want := []string{"ethtool", "nvidia-mlnx-tools"}
	got := Missing(Host{DGX: true, Ibdev2netdev: false}, installed)
	if !slices.Equal(got, want) {
		t.Errorf("Missing(some) = %v, want %v", got, want)
	}
}

func TestMissingEmptyAndNil(t *testing.T) {
	got := Missing(Host{DGX: true, Ibdev2netdev: true}, nil)
	if !slices.Equal(got, wantDGXWithoutMlnx) {
		t.Errorf("Missing(nil) = %v, want %v", got, wantDGXWithoutMlnx)
	}
	got = Missing(Host{DGX: false}, map[string]bool{})
	if !slices.Equal(got, wantNonDGX) {
		t.Errorf("Missing(empty) = %v, want %v", got, wantNonDGX)
	}
}

func TestMissingIgnoresUnrelatedKeys(t *testing.T) {
	installed := map[string]bool{"not-a-real-package": true}
	for _, pkg := range wantNonDGX {
		installed[pkg] = true
	}
	if got := Missing(Host{DGX: false}, installed); len(got) != 0 {
		t.Errorf("Missing(extra keys) = %v, want empty", got)
	}
}
