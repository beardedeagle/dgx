package commands

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"sort"
	"strings"
)

// sshdMarker is the managed Include block the oracle inserts ahead of every
// conflict (and at the head of the main config).
const sshdMarker = "# spark-pair-sshd-begin\n" +
	"Include \"/etc/ssh/sshd_config.d/60-spark-pair.conf\"\n" +
	"# spark-pair-sshd-end\n"

// sshdListChildren lists Include matches in lexical order. It is a variable
// so unit tests substitute canned listings without touching the filesystem.
var sshdListChildren = func(pattern string) []string {
	matches, _ := filepath.Glob(pattern)
	sort.Strings(matches)
	return matches
}

// sshdPlanResult is one sshd_config_edit plan: the rewritten file bytes per
// resolved path (including the drop-in and record) plus the snapshot set.
type sshdPlanResult struct {
	changes       map[string][]byte
	snapshotPaths []string
	insertions    []string
}

// sshdConfigEditPlan walks the sshd_config Include graph and plans the
// marker insertions, mirroring sshd_config_edit plan. It reads the existing
// record, follows includes in lexical order, and records a marker Include
// before each conditional PasswordAuthentication/KbdInteractiveAuthentication
// yes (including the ChallengeResponseAuthentication alias). The main config
// always gets a marker at line 0.
func sshdConfigEditPlan(r runner) (*sshdPlanResult, error) {
	old, err := readSSHDRecord(r)
	if err != nil {
		return nil, err
	}
	oldSet := make(map[string]bool, len(old))
	for _, p := range old {
		oldSet[p] = true
	}
	pl := &sshdPlanner{
		r:          r,
		oldSet:     oldSet,
		contents:   map[string]string{},
		originals:  map[string]string{},
		aliases:    map[string]bool{},
		insertions: map[string]map[int]bool{},
	}
	if err := pl.visit(sparkSSHDCfgPath, false, nil, nil); err != nil {
		return nil, err
	}
	mainResolved, err := pl.readConfig(sparkSSHDCfgPath)
	if err != nil {
		return nil, err
	}
	pl.mark(mainResolved, 0)
	pl.render()
	changes := map[string][]byte{}
	for target, text := range pl.contents {
		if text != pl.originals[target] {
			changes[target] = []byte(text)
		}
	}
	var insertionKeys []string
	for target := range pl.insertions {
		insertionKeys = append(insertionKeys, target)
	}
	sort.Strings(insertionKeys)
	changes[sparkSSHDDropinPath] = sshdDropinContent()
	changes[sparkSSHRecordPath] = sshdRecordContent(insertionKeys)
	snapSet := map[string]bool{}
	for a := range pl.aliases {
		snapSet[a] = true
	}
	for c := range changes {
		snapSet[c] = true
	}
	var snaps []string
	for s := range snapSet {
		snaps = append(snaps, s)
	}
	sort.Strings(snaps)
	return &sshdPlanResult{changes: changes, snapshotPaths: snaps, insertions: insertionKeys}, nil
}

// readSSHDRecord reads the managed-path record ([] records nothing yet).
func readSSHDRecord(r runner) ([]string, error) {
	raw, err := r.readPath(sparkSSHRecordPath, true)
	if err != nil {
		return nil, nil
	}
	var old []string
	if err := json.Unmarshal(raw, &old); err != nil {
		return nil, fmt.Errorf("commands: sshd: invalid managed sshd path record")
	}
	for _, p := range old {
		if p == "" || !filepath.IsAbs(p) {
			return nil, fmt.Errorf("commands: sshd: invalid managed sshd path record")
		}
	}
	if old == nil {
		return []string{}, nil
	}
	return old, nil
}

// sshdPlanner holds the planning walk state.
type sshdPlanner struct {
	r          runner
	oldSet     map[string]bool
	contents   map[string]string
	originals  map[string]string
	aliases    map[string]bool
	insertions map[string]map[int]bool
}

// readConfig reads one config once, retaining its link path for snapshots,
// and returns its resolved path. Previously managed paths have their marker
// stripped so re-planning is idempotent.
func (p *sshdPlanner) readConfig(path string) (string, error) {
	p.aliases[path] = true
	resolved, err := p.r.resolveLink(path, true)
	if err != nil {
		return "", fmt.Errorf("commands: sshd: resolve %s: %w", path, err)
	}
	if _, ok := p.contents[resolved]; ok {
		return resolved, nil
	}
	raw, err := p.r.readPath(path, true)
	if err != nil {
		return "", fmt.Errorf("commands: sshd: read %s: %w", path, err)
	}
	text := string(raw)
	p.originals[resolved] = text
	if p.oldSet[resolved] {
		text = strings.ReplaceAll(text, sshdMarker, "")
	}
	p.contents[resolved] = text
	return resolved, nil
}

// mark records one marker insertion.
func (p *sshdPlanner) mark(target string, index int) {
	if p.insertions[target] == nil {
		p.insertions[target] = map[int]bool{}
	}
	p.insertions[target][index] = true
}

// render materializes the marker insertions into contents.
func (p *sshdPlanner) render() {
	for target, indices := range p.insertions {
		lines := splitKeepEnds(p.contents[target])
		sortedIdx := make([]int, 0, len(indices))
		for i := range indices {
			sortedIdx = append(sortedIdx, i)
		}
		sort.Sort(sort.Reverse(sort.IntSlice(sortedIdx)))
		for _, i := range sortedIdx {
			lines = append(lines[:i], append([]string{sshdMarker}, lines[i:]...)...)
		}
		p.contents[target] = strings.Join(lines, "")
	}
}

// visit walks one config, following includes in lexical order and recording
// conditional password-auth conflicts.
func (p *sshdPlanner) visit(path string, conditional bool, seen map[string]bool, stack []string) error {
	// Skip the managed drop-in itself.
	if path == sparkSSHDDropinPath {
		return nil
	}
	// Resolve the drop-in alias too (a symlink spelling of it).
	if resolved, err := p.r.resolveLink(path, true); err == nil && resolved == sparkSSHDDropinPath {
		return nil
	}
	target, err := p.readConfig(path)
	if err != nil {
		return err
	}
	for _, s := range stack {
		if s == target {
			return fmt.Errorf("commands: sshd: cyclic or excessive sshd includes")
		}
	}
	if len(stack) > 16 {
		return fmt.Errorf("commands: sshd: cyclic or excessive sshd includes")
	}
	innerSeen := seen
	if innerSeen == nil {
		innerSeen = map[string]bool{}
	}
	innerConditional := conditional
	for index, line := range splitKeepEnds(p.contents[target]) {
		keyword, rest, ok := parseSSHDLine(line)
		if !ok {
			continue
		}
		switch keyword {
		case "match":
			innerConditional = true
			innerSeen = map[string]bool{}
		case "include":
			patterns, perr := sshdArguments(strings.TrimRight(rest, "\r\n"))
			if perr != nil {
				return fmt.Errorf("commands: sshd: %w", perr)
			}
			for _, pattern := range patterns {
				resolved := pattern
				if !strings.HasPrefix(resolved, "/") && !strings.HasPrefix(resolved, "~") {
					resolved = filepath.Join("/etc/ssh", resolved)
				}
				resolved = escapeIncludePattern(resolved)
				for _, child := range sshdListChildren(resolved) {
					if err := p.visit(child, innerConditional, innerSeen, append(append([]string(nil), stack...), target)); err != nil {
						return err
					}
				}
			}
		case "passwordauthentication", "kbdinteractiveauthentication", "challengeresponseauthentication":
			if !innerConditional {
				continue
			}
			values, perr := sshdArguments(strings.TrimRight(rest, "\r\n"))
			if perr != nil {
				return fmt.Errorf("commands: sshd: %w", perr)
			}
			canonical := keyword
			if canonical == "challengeresponseauthentication" {
				canonical = "kbdinteractiveauthentication"
			}
			if !innerSeen[canonical] && isYes(values) {
				p.mark(target, index)
				innerSeen["passwordauthentication"] = true
				innerSeen["kbdinteractiveauthentication"] = true
			}
			innerSeen[canonical] = true
		}
	}
	return nil
}

func parseSSHDLine(line string) (keyword, rest string, ok bool) {
	trimmed := strings.TrimLeft(line, " \t")
	if trimmed == "" || strings.HasPrefix(trimmed, "#") {
		return "", "", false
	}
	i := 0
	for i < len(trimmed) && ((trimmed[i] >= 'A' && trimmed[i] <= 'Z') || (trimmed[i] >= 'a' && trimmed[i] <= 'z')) {
		i++
	}
	if i == 0 {
		return "", "", false
	}
	keyword = strings.ToLower(trimmed[:i])
	rest = trimmed[i:]
	if rest == "" {
		return "", "", false
	}
	switch rest[0] {
	case '=':
		rest = strings.TrimLeft(rest[1:], " \t")
	case ' ', '\t', '\r', '\n':
		rest = strings.TrimLeft(rest, " \t")
		// sshd allows "Keyword = value" with spaces around "=".
		if strings.HasPrefix(rest, "=") {
			rest = strings.TrimLeft(rest[1:], " \t")
		}
	default:
		return "", "", false
	}
	return keyword, rest, true
}

func isYes(values []string) bool {
	if len(values) != 1 {
		return false
	}
	return strings.EqualFold(values[0], "yes")
}

// sshdArguments tokenizes OpenSSH quotes, comments and limited escapes.
func sshdArguments(line string) ([]string, error) {
	var tokens []string
	var token strings.Builder
	quote := byte(0)
	started := false
	for i := 0; i < len(line); i++ {
		c := line[i]
		switch {
		case quote == 0 && (c == ' ' || c == '\t' || c == '\r' || c == '\n'):
			if started {
				tokens = append(tokens, token.String())
				token.Reset()
				started = false
			}
		case quote == 0 && c == '#' && !started:
			return tokens, nil
		case c == '\\' && i+1 < len(line) && (line[i+1] == '\\' || line[i+1] == '"' || line[i+1] == '\'' || (quote == 0 && line[i+1] == ' ')):
			i++
			token.WriteByte(line[i])
			started = true
		case (c == '"' || c == '\'') && (quote == 0 || quote == c):
			if quote != 0 {
				quote = 0
			} else {
				quote = c
			}
			started = true
		default:
			token.WriteByte(c)
			started = true
		}
	}
	if quote != 0 {
		return nil, fmt.Errorf("unterminated sshd argument quote")
	}
	if started {
		tokens = append(tokens, token.String())
	}
	return tokens, nil
}

func escapeIncludePattern(pattern string) string {
	var b strings.Builder
	for i := 0; i < len(pattern); i++ {
		if pattern[i] == '\\' && i+1 < len(pattern) {
			b.WriteByte('\\')
			i++
			b.WriteByte(pattern[i])
			continue
		}
		b.WriteByte(pattern[i])
	}
	return b.String()
}

func splitKeepEnds(s string) []string {
	if s == "" {
		return nil
	}
	parts := strings.SplitAfter(s, "\n")
	// SplitAfter leaves a trailing "" when s ends with \n; drop it.
	if parts[len(parts)-1] == "" {
		parts = parts[:len(parts)-1]
	}
	return parts
}
