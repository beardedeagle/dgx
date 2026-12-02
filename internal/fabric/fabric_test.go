package fabric

import (
	"strings"
	"testing"
)

func TestParseRosterValid(t *testing.T) {
	entries, err := ParseRoster("spark-1=1 spark-2=2")
	if err != nil {
		t.Fatalf("ParseRoster: %v", err)
	}
	if len(entries) != 2 {
		t.Fatalf("entries = %v, want 2", entries)
	}
	if entries[0].Name != "spark-1" || entries[0].Node != 1 {
		t.Errorf("entry[0] = %+v", entries[0])
	}
	if entries[1].Name != "spark-2" || entries[1].Node != 2 {
		t.Errorf("entry[1] = %+v", entries[1])
	}
}

func TestParseRosterInvalidNames(t *testing.T) {
	for _, roster := range []string{
		"spark-1",             // missing '='
		"=1",                  // missing name
		"bad!=1",              // invalid name characters
		"bad name=1",          // name with space
		"spark-1=0",           // node out of range
		"spark-1=246",         // node out of range
		"spark-1=abc",         // node not numeric
		"spark-1=1 spark-1=2", // duplicate name
		"spark-1=1 spark-2=1", // duplicate node
	} {
		if _, err := ParseRoster(roster); err == nil {
			t.Errorf("ParseRoster(%q) = nil error, want rejection", roster)
		}
	}
}

func TestParseRosterDuplicateNamesCaseInsensitive(t *testing.T) {
	if _, err := ParseRoster("Spark-1=1 spark-1=2"); err == nil {
		t.Error("duplicate name (case-insensitive) must be rejected")
	}
}

func TestBuildHostsBlockExact(t *testing.T) {
	got, err := BuildHostsBlock("192.168", 2, "spark-1=1 spark-2=2")
	if err != nil {
		t.Fatalf("BuildHostsBlock: %v", err)
	}
	want := "# spark-pair-begin\n" +
		"192.168.100.10 spark-1-cx0\n" +
		"192.168.101.10 spark-1-cx1\n" +
		"192.168.100.11 spark-2-cx0\n" +
		"192.168.101.11 spark-2-cx1\n" +
		"# spark-pair-end\n"
	if got != want {
		t.Errorf("BuildHostsBlock\ngot:\n%s\nwant:\n%s", got, want)
	}
}

func TestReplaceHostsBlock(t *testing.T) {
	existing := "127.0.0.1 localhost\n" +
		"# spark-pair-begin\n" +
		"192.168.100.10 spark-1-cx0\n" +
		"# spark-pair-end\n" +
		"192.168.100.20 old-peer-cx0\n"
	newBlock := "# spark-pair-begin\n" +
		"192.168.100.9 spark-1-cx0\n" +
		"# spark-pair-end\n"
	got := ReplaceHostsBlock(existing, newBlock)
	want := "127.0.0.1 localhost\n" +
		"192.168.100.20 old-peer-cx0\n" +
		"# spark-pair-begin\n" +
		"192.168.100.9 spark-1-cx0\n" +
		"# spark-pair-end\n"
	if got != want {
		t.Errorf("ReplaceHostsBlock\ngot:\n%s\nwant:\n%s", got, want)
	}
}

func TestReplaceHostsBlockEnsuresTrailingNewline(t *testing.T) {
	// The hosts file without a trailing newline must get one before the
	// appended block (the original implementation's python "add newline" compensates).
	existing := "127.0.0.1 localhost" // no trailing newline
	newBlock := "# spark-pair-begin\n192.168.100.9 spark-1-cx0\n# spark-pair-end\n"
	got := ReplaceHostsBlock(existing, newBlock)
	if !strings.Contains(got, "localhost\n# spark-pair-begin\n") {
		t.Errorf("got = %q, want localhost line then newline-terminated block", got)
	}
}

func TestManagedHostsRegion(t *testing.T) {
	hosts := "127.0.0.1 localhost\n" +
		"# spark-pair-begin\n" +
		"192.168.100.9 spark-1-cx0\n" +
		"192.168.100.10 spark-2-cx0\n" +
		"# spark-pair-end\n"
	block := ManagedHostsRegion(hosts)
	if len(block) != 2 {
		t.Fatalf("block = %v, want 2 lines", block)
	}
	if block[0] != "192.168.100.9 spark-1-cx0" {
		t.Errorf("block[0] = %q", block[0])
	}
	// No managed block returns nil.
	if ManagedHostsRegion("127.0.0.1 localhost\n") != nil {
		t.Error("expected nil for hosts without a managed block")
	}
}

func TestPeerNamesFromHostsSwitched(t *testing.T) {
	hosts := "# spark-pair-begin\n" +
		"192.168.100.9 spark-1-cx0\n" +
		"192.168.100.10 spark-2-cx0\n" +
		"192.168.100.11 spark-1-cx1\n" +
		"# spark-pair-end\n"
	got := peerNamesFromHosts(hosts, "spark-1", false)
	if len(got) != 1 || got[0] != "spark-2" {
		t.Errorf("peers = %v, want [spark-2]", got)
	}
}

func TestPeerNamesFromHostsDirect(t *testing.T) {
	hosts := "# spark-pair-begin\n" +
		"192.168.100.9 spark-1-mgmt\n" +
		"192.168.100.10 spark-2-mgmt\n" +
		"192.168.100.11 spark-1-cx0\n" + // unexpected suffix in direct mode
		"# spark-pair-end\n"
	got := peerNamesFromHosts(hosts, "spark-1", true)
	if len(got) != 1 || got[0] != "spark-2" {
		t.Errorf("peers = %v, want [spark-2]", got)
	}
}

func TestFabricPeerIndices(t *testing.T) {
	hosts := "# spark-pair-begin\n" +
		"192.168.100.9 spark-1-cx0\n" +
		"192.168.100.10 spark-2-cx0\n" +
		"192.168.100.11 spark-2-cx1\n" +
		"192.168.100.12 spark-2-cx0\n" + // duplicate cx index (hosts is the original implementation's source of truth)
		"# spark-pair-end\n"
	got := fabricPeerIndices(hosts, "spark-2")
	if len(got) != 3 {
		t.Errorf("indices = %v, want 3 entries (0,1,0)", got)
	}
	// Names matching the peer prefix only.
	got = fabricPeerIndices(hosts, "spark-1")
	if len(got) != 1 || got[0] != 0 {
		t.Errorf("indices for spark-1 = %v, want [0]", got)
	}
}

func TestFabricLayoutDetection(t *testing.T) {
	if !ExistingFabric("existing") || DirectFabric("existing") {
		t.Error("existing fabric detection wrong")
	}
	if !DirectFabric("direct") || ExistingFabric("direct") {
		t.Error("direct fabric detection wrong")
	}
	if !ManagementFabric("existing") || !ManagementFabric("direct") || ManagementFabric("switched") {
		t.Error("management fabric detection wrong")
	}
}

func TestReplaceHostsBlockKeepsStrayEndMarker(t *testing.T) {
	// original implementation install_hosts_block uses sed '/begin/,/end/d', which only deletes
	// from a begin line: a stray end marker outside any block is preserved.
	existing := "# spark-pair-end\n127.0.0.1 localhost\n"
	newBlock := "# spark-pair-begin\n192.168.100.9 spark-1-cx0\n# spark-pair-end\n"
	got := ReplaceHostsBlock(existing, newBlock)
	want := "# spark-pair-end\n127.0.0.1 localhost\n# spark-pair-begin\n192.168.100.9 spark-1-cx0\n# spark-pair-end\n"
	if got != want {
		t.Errorf("ReplaceHostsBlock stray end\ngot:\n%q\nwant:\n%q", got, want)
	}
}

func TestPeerNamesDeduplicatesCorruptBlock(t *testing.T) {
	// The port collapses duplicate peer names from a corrupt managed block;
	// on a well-formed block (one cx0 line per peer) output is identical to
	// the original implementation's peer_names.
	hosts := "# spark-pair-begin\n" +
		"192.168.100.9 spark-1-cx0\n" +
		"192.168.100.10 spark-2-cx0\n" +
		"192.168.100.10 spark-2-cx0\n" +
		"# spark-pair-end\n"
	got := peerNamesFromHosts(hosts, "spark-1", false)
	if len(got) != 1 || got[0] != "spark-2" {
		t.Errorf("peers = %v, want [spark-2]", got)
	}
}
