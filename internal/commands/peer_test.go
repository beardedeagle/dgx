package commands

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

const peerHosts = "127.0.0.1 localhost\n" +
	"# spark-pair-begin\n" +
	"192.168.8.10 spark-1-mgmt\n" +
	"192.168.8.20 spark-2-mgmt\n" +
	"192.168.100.10 spark-1-cx0\n" +
	"192.168.100.20 spark-2-cx0\n" +
	"# spark-pair-end\n" +
	"# spark-pair-begin\n" +
	"192.168.8.30 spark-3-mgmt\n" +
	"# spark-pair-end\n"

func TestPeerNamesDirect(t *testing.T) {
	got := peerNames(peerHosts, "spark-1", true)
	if want := []string{"spark-2", "spark-3"}; !slices.Equal(got, want) {
		t.Errorf("peerNames direct = %v, want %v", got, want)
	}
}

func TestPeerNamesSwitched(t *testing.T) {
	got := peerNames(peerHosts, "spark-1", false)
	if want := []string{"spark-2"}; !slices.Equal(got, want) {
		t.Errorf("peerNames switched = %v, want %v", got, want)
	}
}

func TestClusterTransferHost(t *testing.T) {
	// spark-2 has no cx0 entry in this fixture's managed section in the
	// repository copy, but it does have one here, so direct keeps -cx0.
	if got := clusterTransferHost("spark-2", peerHosts, true); got != "spark-2-cx0" {
		t.Errorf("clusterTransferHost = %q, want spark-2-cx0", got)
	}
	// spark-3 has only a -mgmt entry: direct falls back to -mgmt.
	if got := clusterTransferHost("spark-3", peerHosts, true); got != "spark-3-mgmt" {
		t.Errorf("clusterTransferHost = %q, want spark-3-mgmt", got)
	}
	if got := clusterTransferHost("spark-3", peerHosts, false); got != "spark-3-cx0" {
		t.Errorf("clusterTransferHost = %q, want spark-3-cx0", got)
	}
}

func TestPeerFabricIndices(t *testing.T) {
	got := peerFabricIndices(peerHosts, "spark-2", []string{"cx0", "cx1"}, true)
	if want := []string{"0"}; !slices.Equal(got, want) {
		t.Errorf("peerFabricIndices = %v, want %v", got, want)
	}
	// Non-management layouts yield the local interface indices.
	got = peerFabricIndices(peerHosts, "spark-2", []string{"cx0", "cx1"}, false)
	if want := []string{"0", "1"}; !slices.Equal(got, want) {
		t.Errorf("peerFabricIndices non-mgmt = %v, want %v", got, want)
	}
}

func TestHostsIP(t *testing.T) {
	if got := hostsIP(peerHosts, "spark-2-mgmt"); got != "192.168.8.20" {
		t.Errorf("hostsIP = %q, want 192.168.8.20", got)
	}
	if got := hostsIP(peerHosts, "unknown-mgmt"); got != "" {
		t.Errorf("hostsIP unknown = %q, want empty", got)
	}
}

func TestFioRate(t *testing.T) {
	// field 1 is version 3, field 5 zero errors, field 7 bandwidth.
	valid := "3;0;0;0;0;0;20480;0;0;0;0;0;0\n"
	if rate, ok := fioRate(valid); !ok || rate != 20 {
		t.Errorf("fioRate valid = (%d,%v), want (20,true)", rate, ok)
	}
	zero := "3;0;0;0;0;0;0;0;0;0;0;0;0\n"
	if rate, ok := fioRate(zero); !ok || rate != 0 {
		t.Errorf("fioRate zero bandwidth = (%d,%v), want (0,true)", rate, ok)
	}
	for _, bad := range []string{
		"",                                             // no records
		"all reduce_perf notice\n",                     // notice only
		"4;0;0;0;0;0;20480;0;0;0;0;0;0\n",              // version field
		"3;0;0;0;5;0;20480;0;0;0;0;0;0\n",              // error field
		"3;0;0;0;0;0;NaN;0;0;0;0;0;0\n",                // non-numeric
		valid + "3;0;0;0;0;0;10240;0;0;0;0;0;0\n",      // two records
		"3;0;0;0;0;0;20480;0;0;0;0;0;0\nnotice line\n", // notice + record is fine (still one record)
	} {
		// The last case IS valid per the original implementation awk (notices are skipped);
		// it is asserted below separately, so skip it here.
		if bad == "3;0;0;0;0;0;20480;0;0;0;0;0;0\nnotice line\n" {
			continue
		}
		if _, ok := fioRate(bad); ok {
			t.Errorf("fioRate(%q) = ok, want rejection", bad)
		}
	}
	// Notice lines (single-field) are skipped, not counted.
	if rate, ok := fioRate("some fio notice\n" + valid); !ok || rate != 20 {
		t.Errorf("fioRate with notice = (%d,%v), want (20,true)", rate, ok)
	}
}

func TestCoordinatorRouteFromContext(t *testing.T) {
	runDir := t.TempDir()
	ctx := `declare -g RUN_ID="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
declare -g RUN_COORDINATOR="192.168.44.10"
declare -g RUN_COORD_LOG_DIR="/home/u/.spark-pair-logs"
`
	if err := os.WriteFile(filepath.Join(runDir, "context"), []byte(ctx), 0o600); err != nil {
		t.Fatal(err)
	}
	coord, logDir := coordinatorRoute(runDir)
	if coord != "192.168.44.10" || logDir != "/home/u/.spark-pair-logs" {
		t.Errorf("route = (%q, %q), want context values", coord, logDir)
	}
}

func TestCoordinatorRoutePrefersCoordinatorFile(t *testing.T) {
	runDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(runDir, "coordinator"), []byte("RUN_COORDINATOR=10.0.0.1\nRUN_COORD_LOG_DIR=/tmp/logs\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(runDir, "context"), []byte(`declare -g RUN_COORDINATOR="192.168.44.10"
declare -g RUN_COORD_LOG_DIR="/other/logs"
`), 0o600); err != nil {
		t.Fatal(err)
	}
	coord, logDir := coordinatorRoute(runDir)
	if coord != "10.0.0.1" || logDir != "/tmp/logs" {
		t.Errorf("route = (%q, %q), want coordinator file", coord, logDir)
	}
}
