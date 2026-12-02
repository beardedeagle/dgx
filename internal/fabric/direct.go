package fabric

import (
	"bytes"
	"fmt"
	"net"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// Direct-netplan and direct-fabric planning helpers. Every function is pure
// (no filesystem, no hardware, no network) so it can be tested exactly as
// the original shell tool computes it. The live RoCE discovery the guard
// performed (ibdev2netdev scans, default-route scans, route-table sweeps)
// stays out: the caller supplies the sets and the planned rows, which keeps
// this package deterministic.

var (
	reDirectIface = regexp.MustCompile(`^[A-Za-z0-9_.-]{1,15}$`)
	reUUID        = regexp.MustCompile(`^[a-fA-F0-9]{8}(-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}$`)
	reNodeNum     = regexp.MustCompile(`^[1-9][0-9]*$`)
	reMgmtIface   = regexp.MustCompile(`^[a-zA-Z0-9_.-]+$`)
	reAliasList   = regexp.MustCompile(`^([a-zA-Z0-9][a-zA-Z0-9.-]*-mgmt)( [a-zA-Z0-9][a-zA-Z0-9.-]*-mgmt)*$`)
	reHostsIP     = regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$`)
	reHostsName   = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9.-]*-(mgmt|cx[0-9]+)$`)
	reMtuLine     = regexp.MustCompile(`(?m)^      mtu: [0-9]+$`)
)

// DirectLink is one row of the direct plan: the fabric interface, the
// IPv4 CIDR to assign, and the MTU. Row order in the slice is the order
// the original tool emitted; the renderer preserves it exactly.
//
// The CIDR carries the desired address (for example "10.160.0.1/30"). The
// renderer validates the prefix is 1..31 and the address is neither
// multicast, unspecified nor loopback, matching the guard's checks.
type DirectLink struct {
	Iface string
	CIDR  string
	MTU   int
}

// PriorEth describes the per-interface preimage the guard preserved when
// rendering: whether the prior stanza carried unknown keys or a dhcp4 value
// other than false, whether a NetworkManager UUID was present, and whether
// that UUID stanza had extra keys.
type PriorEth struct {
	HasUnknown    bool
	DHCP4Present  bool
	DHCP4IsFalse  bool
	HasNM         bool
	NMUUID        string
	NMHasExtra    bool
}

// DirectPrior is the parsed view of the prior direct or Sync netplan the
// renderer preserved. Present is false when no file exists; the renderer
// then behaves as if the prior were {"network": {"version": 2}}.
//
// The fields mark the split between parsed YAML and rendering: the caller
// supplies this via ParseDirectPrior or a hand-built value; the renderer
// only inspects the fields and never touches the live host.
//
// Args: see ParseDirectPrior and RenderDirectNetplan.
type DirectPrior struct {
	Present         bool
	Malformed       bool
	Renderer        string
	RendererPresent bool
	Ethenets        map[string]PriorEth
}

// unquote removes one layer of matching quotes from a YAML scalar.
func unquote(s string) string {
	if len(s) >= 2 {
		if (s[0] == '"' && s[len(s)-1] == '"') || (s[0] == '\'' && s[len(s)-1] == '\'') {
			return s[1 : len(s)-1]
		}
	}
	return s
}

// ParseDirectPrior parses the minimal YAML subset the guard accepted for the
// prior netplan: a top-level network mapping with version, renderer and
// ethernets. It extracts the renderer and the per-interface NetworkManager
// UUIDs and flags the outside-fabric and per-interface violations the guard
// reported as ValueError, so the renderer can fail closed on the same
// inputs. Anything the parser cannot classify as inside that subset is
// flagged as Malformed rather than silently defaulted.
//
// Args: data is the prior file bytes, or nil when no file exists.
//
// Returns: the structured preimage, or an error naming the first construct
// outside the direct-fabric subset.
func ParseDirectPrior(data []byte) (DirectPrior, error) {
	if data == nil {
		return DirectPrior{Present: false, Ethenets: map[string]PriorEth{}}, nil
	}
	prior := DirectPrior{Present: true, Ethenets: map[string]PriorEth{}}
	lines := strings.Split(string(data), "\n")
	var cur string
	var lastKey string
	hasVersion := false
	for _, raw := range lines {
		trimmedRight := strings.TrimRight(raw, " \t\r")
		if trimmedRight == "" {
			continue
		}
		trimLeft := strings.TrimLeft(trimmedRight, " ")
		if strings.HasPrefix(trimLeft, "#") {
			continue
		}
		indent := len(trimmedRight) - len(trimLeft)
		content := strings.TrimRight(trimLeft, " \t")
		switch indent {
		case 0:
			if !strings.HasPrefix(content, "network:") {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			rest := strings.TrimSpace(content[len("network:"):])
			if rest != "" && rest != "{}" {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			lastKey = ""
		case 2:
			if strings.HasPrefix(content, "version:") {
				val := strings.TrimSpace(content[len("version:"):])
				hasVersion = true
				if val != "2" {
					prior.Malformed = true
					return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
				}
				lastKey = "version"
			} else if strings.HasPrefix(content, "renderer:") {
				val := strings.TrimSpace(content[len("renderer:"):])
				if val == "" {
					prior.RendererPresent = true
					prior.Renderer = ""
				} else {
					prior.RendererPresent = true
					prior.Renderer = unquote(val)
				}
				lastKey = "renderer"
			} else if strings.HasPrefix(content, "ethernets:") {
				rest := strings.TrimSpace(content[len("ethernets:"):])
				if rest != "" && rest != "{}" {
					prior.Malformed = true
					return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
				}
				lastKey = "ethernets"
			} else {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
		case 4:
			name := strings.TrimSpace(content)
			if !strings.HasSuffix(name, ":") {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			name = strings.TrimSpace(name[:len(name)-1])
			if name == "" {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			cur = name
			if _, ok := prior.Ethenets[cur]; !ok {
				prior.Ethenets[cur] = PriorEth{}
			}
			lastKey = ""
		case 6:
			if cur == "" {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			eth := prior.Ethenets[cur]
			switch {
			case strings.HasPrefix(content, "dhcp4:"):
				val := strings.TrimSpace(content[len("dhcp4:"):])
				// YAML booleans false/no cover the guard's false test.
				lower := strings.ToLower(val)
				eth.DHCP4Present = true
				eth.DHCP4IsFalse = (lower == "false" || lower == "no")
				// dhcp4 with a comment after the value still resolves to the value token.
				// Keep the simple token comparison the guard's yaml load would give.
				prior.Ethenets[cur] = eth
				lastKey = "dhcp4"
			case strings.HasPrefix(content, "mtu:"):
				lastKey = "mtu"
			case strings.HasPrefix(content, "addresses:"):
				lastKey = "addresses"
			case strings.HasPrefix(content, "networkmanager:"):
				eth.HasNM = true
				prior.Ethenets[cur] = eth
				lastKey = "networkmanager"
			default:
				eth.HasUnknown = true
				prior.Ethenets[cur] = eth
				lastKey = ""
			}
		case 8:
			if cur == "" {
				prior.Malformed = true
				return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
			}
			if lastKey == "networkmanager" {
				eth := prior.Ethenets[cur]
				if strings.HasPrefix(content, "uuid:") {
					val := strings.TrimSpace(content[len("uuid:"):])
					eth.NMUUID = unquote(val)
				} else {
					eth.NMHasExtra = true
				}
				prior.Ethenets[cur] = eth
			} else if lastKey == "addresses" {
				// List items under addresses are expected and ignored.
				continue
			} else {
				// An 8-space key under an unrecognized parent is still unknown at the
				// parent level; keep it visible as unknown on the interface.
				eth := prior.Ethenets[cur]
				eth.HasUnknown = true
				prior.Ethenets[cur] = eth
			}
		default:
			if indent > 8 {
				// Nested passthrough content under networkmanager.* is an extra key.
				if lastKey == "networkmanager" {
					eth := prior.Ethenets[cur]
					eth.NMHasExtra = true
					prior.Ethenets[cur] = eth
					continue
				}
				if lastKey == "addresses" {
					continue
				}
			}
			prior.Malformed = true
			return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
		}
	}
	if !hasVersion {
		prior.Malformed = true
		return prior, fmt.Errorf("fabric: parse direct prior: existing file includes settings outside the direct fabric")
	}
	// A prior that loaded cleanly still reports unknown/dhcp state via the
	// per-interface record; RenderDirectNetplan is the fail-closed gate.
	return prior, nil
}
