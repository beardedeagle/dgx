// Package deps is the package-set data for the install-deps command.
//
// The original implementation (cmd_install_deps, spark-pair-setup.sh:7901) installs a fixed
// list of apt packages on the local host. This package is the decision
// surface only: the ordered set, and which of it dpkg reports missing. It
// never executes apt, dpkg, or any other command; callers run those and
// pass the results in as data.
package deps

// Host captures the two original implementation preconditions that change the package set.
//
// DGX reports whether /etc/dgx-release exists (the original implementation's DGX OS check,
// spark-pair-setup.sh:7913). Ibdev2netdev reports whether `command -v
// ibdev2netdev` finds the tool (spark-pair-setup.sh:7915); it is only
// consulted on a DGX host.
type Host struct {
	DGX          bool
	Ibdev2netdev bool
}

// BasePackages is the unconditional prefix of the install-deps set:
// python3 through openssl (spark-pair-setup.sh:7909-7910).
var BasePackages = []string{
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
}

// NCCLBuildPackages is the NCCL build dependency set that install-deps
// expands into its own list (spark-pair-setup.sh:2126, expanded at :7910).
var NCCLBuildPackages = []string{
	"build-essential",
	"git",
	"libopenmpi-dev",
	"openmpi-bin",
}

// DGXPackages is appended on DGX OS hosts before the ibdev2netdev
// conditional package (spark-pair-setup.sh:7914): the RDMA development
// headers the original implementation adds only when /etc/dgx-release exists.
var DGXPackages = []string{
	"libibverbs-dev",
	"librdmacm-dev",
}

// MlnxToolsPackage is the conditional DGX package: the original implementation appends it
// only when ibdev2netdev is not found on PATH (spark-pair-setup.sh:7915).
// It is not part of the unconditional set.
const MlnxToolsPackage = "nvidia-mlnx-tools"

// Packages returns the full install-deps set for h, in original implementation order: the
// base list, then the NCCL build packages, then on a DGX host the RDMA
// headers and, when ibdev2netdev is absent, nvidia-mlnx-tools.
//
// Args: h describes the host preconditions (DGX OS, ibdev2netdev presence).
//
// Returns: a fresh slice; the module-level sets are never aliased.
func Packages(h Host) []string {
	pkgs := make([]string, 0, len(BasePackages)+len(NCCLBuildPackages)+len(DGXPackages)+1)
	pkgs = append(pkgs, BasePackages...)
	pkgs = append(pkgs, NCCLBuildPackages...)
	if h.DGX {
		pkgs = append(pkgs, DGXPackages...)
		if !h.Ibdev2netdev {
			pkgs = append(pkgs, MlnxToolsPackage)
		}
	}
	return pkgs
}

// Missing reports which packages of the install-deps set for h are not
// installed, in original implementation order.
//
// The original implementation decides presence per package with `dpkg-query -W
// -f='${db:Status-Status}'` and treats exactly "installed" as present
// (spark-pair-setup.sh:7917-7919); a package dpkg does not know yields an
// empty status and counts as missing. The installed map encodes that
// verdict: true means dpkg reported "installed". Keys absent from the map
// count as missing, and keys not in the set are ignored.
//
// Args: h describes the host preconditions; installed maps package names to
// the original implementation's dpkg verdict for each.
//
// Returns: the missing packages in original implementation order; empty when nothing is
// missing.
func Missing(h Host, installed map[string]bool) []string {
	var missing []string
	for _, pkg := range Packages(h) {
		if !installed[pkg] {
			missing = append(missing, pkg)
		}
	}
	return missing
}
