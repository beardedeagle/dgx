package sysctl

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// FstabNoatime returns existing with noatime added to the root ("/")
// entry's options, mirroring the original implementation's awk checks and rewrite.
//
// A line is the root entry when its second whitespace-separated field is
// "/" and its first field is not a comment ("#..." — the original implementation refuses
// comment lines). When no such line exists the transform fails, as the
// original implementation does. When the root options already carry a comma-separated
// "noatime" token the file is returned unchanged, matching the original implementation's
// skip of the rewrite. Otherwise every root line gains ",noatime" on
// its fourth field, rebuilt with single spaces exactly as awk's print
// does; all other lines are preserved byte-for-byte, and the output is
// newline-terminated like awk.
//
// Args: existing is the current fstab content.
//
// Returns: the rewritten fstab, or an error when there is no root entry.
func FstabNoatime(existing string) (string, error) {
	if existing == "" {
		return "", fmt.Errorf("sysctl: fstab noatime: no root filesystem entry found in fstab")
	}
	lines := strings.Split(existing, "\n")
	if strings.HasSuffix(existing, "\n") {
		lines = lines[:len(lines)-1]
	}
	fields := make([][]string, len(lines))
	found := false
	persistent := false
	for i, line := range lines {
		f := strings.Fields(line)
		fields[i] = f
		if !isRootEntry(f) {
			continue
		}
		found = true
		if hasNoatime(f) {
			persistent = true
		}
	}
	if !found {
		return "", fmt.Errorf("sysctl: fstab noatime: no root filesystem entry found in fstab")
	}
	if persistent {
		return existing, nil
	}
	out := make([]string, len(lines))
	for i, line := range lines {
		if !isRootEntry(fields[i]) {
			out[i] = line
			continue
		}
		f := append([]string(nil), fields[i]...)
		for len(f) < 4 {
			f = append(f, "")
		}
		f[3] += ",noatime"
		out[i] = strings.Join(f, " ")
	}
	return strings.Join(out, "\n") + "\n", nil
}

// isRootEntry reports whether fields form a root fstab entry: at least
// two fields, second field "/", first field not a comment.
func isRootEntry(fields []string) bool {
	if len(fields) < 2 || fields[1] != "/" {
		return false
	}
	return !strings.HasPrefix(fields[0], "#")
}

// hasNoatime reports whether the fourth field carries a comma-separated
// noatime token, matching the original implementation's $4 ~ /(^|,)noatime(,|$)/ check.
func hasNoatime(fields []string) bool {
	if len(fields) < 4 {
		return false
	}
	for _, opt := range strings.Split(fields[3], ",") {
		if opt == "noatime" {
			return true
		}
	}
	return false
}

// DockerDaemonJSON merges the tune-docker settings into existing,
// mirroring the original implementation's Python setdefault semantics.
//
// A JSON object at the top level is required; an empty input stands in
// for the missing file the original implementation seeds with "{}". Missing
// log-driver/live-restore/userland-proxy/max-concurrent-downloads take
// the tuned defaults while present values are kept. For the json-file
// and local drivers, missing max-size/max-file under log-opts take
// "50m"/"3" while present ones are kept; other drivers leave log-opts
// untouched. The nofile and memlock ulimits are always replaced.
//
// Args: existing is the current daemon.json content (nil or empty for a
// missing file).
//
// Returns: the merged JSON with two-space indent and no trailing
// newline, or an error describing the malformed configuration.
func DockerDaemonJSON(existing []byte) ([]byte, error) {
	trimmed := bytes.TrimSpace(existing)
	var cur map[string]any
	if len(existing) == 0 {
		cur = map[string]any{}
	} else {
		if len(trimmed) == 0 {
			return nil, fmt.Errorf("sysctl: docker daemon.json: invalid JSON")
		}
		if trimmed[0] != '{' {
			return nil, fmt.Errorf("sysctl: docker daemon.json: top-level must be an object")
		}
		if err := json.Unmarshal(trimmed, &cur); err != nil {
			return nil, fmt.Errorf("sysctl: docker daemon.json: invalid JSON: %v", err)
		}
		if cur == nil {
			cur = map[string]any{}
		}
	}
	if raw, ok := cur["log-opts"]; ok {
		if _, ok := raw.(map[string]any); !ok {
			return nil, fmt.Errorf("sysctl: docker daemon.json: log-opts must be an object")
		}
	}
	driver, ok := cur["log-driver"]
	if !ok {
		cur["log-driver"] = "json-file"
		driver = "json-file"
	}
	if s, ok := driver.(string); ok && (s == "json-file" || s == "local") {
		lo, ok := cur["log-opts"].(map[string]any)
		if !ok {
			lo = map[string]any{}
			cur["log-opts"] = lo
		}
		if _, ok := lo["max-size"]; !ok {
			lo["max-size"] = "50m"
		}
		if _, ok := lo["max-file"]; !ok {
			lo["max-file"] = "3"
		}
	}
	if _, ok := cur["live-restore"]; !ok {
		cur["live-restore"] = true
	}
	if _, ok := cur["userland-proxy"]; !ok {
		cur["userland-proxy"] = false
	}
	if _, ok := cur["max-concurrent-downloads"]; !ok {
		cur["max-concurrent-downloads"] = 6
	}
	duRaw, ok := cur["default-ulimits"]
	if !ok {
		cur["default-ulimits"] = map[string]any{
			"nofile":  map[string]any{"Name": "nofile", "Hard": 1048576, "Soft": 1048576},
			"memlock": map[string]any{"Name": "memlock", "Hard": -1, "Soft": -1},
		}
	} else {
		du, ok := duRaw.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("sysctl: docker daemon.json: default-ulimits must be an object")
		}
		du["nofile"] = map[string]any{"Name": "nofile", "Hard": 1048576, "Soft": 1048576}
		du["memlock"] = map[string]any{"Name": "memlock", "Hard": -1, "Soft": -1}
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(cur); err != nil {
		return nil, fmt.Errorf("sysctl: docker daemon.json: render merged config: %v", err)
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}
