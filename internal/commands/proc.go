package commands

import (
	"fmt"
	"os"
	"strings"
	"syscall"
)

// This file replaces four formerly-binary probes with stdlib reads, so the
// doctor and tune commands stop spawning findmnt, df, swapon, and the
// sysctl reader for the standard /proc content:
//
//   - findmnt -no OPTIONS /          -> /proc/self/mountinfo (root mount)
//   - df -BG --output=avail "$HOME"  -> syscall.Statfs (avail, GiB)
//   - swapon --show=NAME,SIZE        -> /proc/swaps
//   - sysctl -n <key>                 -> /proc/sys/<key dotted-as-path>
//
// Every function mirrors the binary's output shape including its fallbacks.

// mountRootOptions parses /proc/self/mountinfo for the root mount and
// returns its mount options the way findmnt -no OPTIONS shows them: VFS
// mount options first, then the superblock options, deduplicated in order.
//
// Args: data is the /proc/self/mountinfo content.
//
// Returns: the merged option string, or an error when no "/" mount exists.
func mountRootOptions(data string) (string, error) {
	for _, line := range strings.Split(data, "\n") {
		if line == "" {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 11 || fields[4] != "/" {
			continue
		}
		merged := mergeOptions(fields[5], fields[10])
		return merged, nil
	}
	return "", fmt.Errorf("commands: mountinfo: no root mount found")
}

// mergeOptions merges two comma option lists, keeping every token once in
// first-seen order (findmnt's combined OPTIONS view).
func mergeOptions(vfs, super string) string {
	var out []string
	seen := map[string]bool{}
	for _, part := range []string{vfs, super} {
		if part == "" {
			continue
		}
		for _, tok := range strings.Split(part, ",") {
			if tok == "" || seen[tok] {
				continue
			}
			seen[tok] = true
			out = append(out, tok)
		}
	}
	return strings.Join(out, ",")
}

// procSysPath maps a dotted sysctl key to its /proc/sys path.
func procSysPath(key string) string { return "/proc/sys/" + strings.ReplaceAll(key, ".", "/") }

// liveSysctlValue reads one live sysctl value from /proc, returning false
// when the node is absent (the oracle's `sysctl -n` failure is skipped).
// key applies to any dot-separated sysctl key (including the swap and RoCE
// namespaces).
func readLiveSysctl(r runner, key string) (string, bool) {
	raw, err := r.readPath(procSysPath(key), false)
	if err != nil {
		return "", false
	}
	return strings.TrimRight(string(raw), "\n"), true
}

// writeSysctlValue applies one sysctl assignment by writing the value at its
// /proc node (the way `sysctl -w` would live-apply a string value).
func writeSysctlValue(r runner, key, value string) error {
	if _, stderr, code, err := r.localRun("sudo", []string{"tee", procSysPath(key)}, nil, []byte(value+"\n")); err != nil {
		return fmt.Errorf("commands: write sysctl %s: %w", key, err)
	} else if code != 0 {
		return fmt.Errorf("commands: write sysctl %s: exit %d: %s", key, code, trimmedErr(stderr))
	}
	return nil
}

// diskFreeG mirrors df -BG --output=avail: the unprivileged avail bytes of
// path's filesystem, as whole GiB (truncated).
func diskFreeG(path string) int {
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil {
		return 0
	}
	return int(st.Bavail * uint64(st.Bsize) / (1 << 30))
}

// swapData is one /proc/swaps row.
type swapData struct {
	name string
	kib  int64
}

// parseSwapsSpec parses /proc/swaps content into rows in file order.
func parseSwapsSpec(data string) []swapData {
	var rows []swapData
	for _, line := range strings.Split(strings.TrimSuffix(data, "\n"), "\n") {
		if line == "" || strings.HasPrefix(line, "Filename") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 3 {
			continue
		}
		var kib int64
		if _, err := fmt.Sscanf(fields[2], "%d", &kib); err != nil {
			continue
		}
		rows = append(rows, swapData{name: fields[0], kib: kib})
	}
	return rows
}

// formatSwaponSize renders a KiB quantity the way swapon --show=SIZE prints
// its sizes: binary units, one fractional digit under ten units, nearest
// integer above (util-linux's nearest-integer above the decade boundary).
func formatSwaponSize(kib int64) string {
	byts := kib * 1024
	units := []struct {
		suf string
		b   int64
	}{
		{"T", 1 << 40}, {"G", 1 << 30}, {"M", 1 << 20}, {"K", 1 << 10}, {"B", 1},
	}
	for _, u := range units {
		if byts >= u.b {
			scaled := float64(byts) / float64(u.b)
			if scaled < 10 {
				return fmt.Sprintf("%.1f%s", scaled, u.suf)
			}
			return fmt.Sprintf("%d%s", int64(scaled+0.5), u.suf)
		}
	}
	return "0B"
}

// swapLine renders /proc/swaps rows as "NAME  SIZE" pairs (the swapon
// display column spacing) joined by single spaces,
// in file order (the same shape swapon --show=NAME,SIZE --noheadings gives
// doctor). A missing or unreadable file yields the empty line, matching the
// command substitution's silent empty verdict.
func swapLine() string {
	raw, err := os.ReadFile("/proc/swaps")
	if err != nil {
		return ""
	}
	rows := parseSwapsSpec(string(raw))
	parts := make([]string, 0, len(rows))
	for _, row := range rows {
		parts = append(parts, row.name+"  "+formatSwaponSize(row.kib))
	}
	return strings.Join(parts, " ")
}
