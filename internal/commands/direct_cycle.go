package commands

import (
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
)

type directCycle struct {
	topology  fabric.DirectTopology
	order     []string
	reordered bool
	policy    ncclFabricPolicy
}

func planDirectCycle(topology fabric.DirectTopology, roster []fabric.RosterEntry, self, hosts string, order []string) (*directCycle, error) {
	head := slices.IndexFunc(roster, func(entry fabric.RosterEntry) bool { return entry.Node == 1 })
	if head < 0 {
		return nil, directTopologyRepair("the direct pairing roster has no node 1")
	}
	if roster[head].Name != self {
		return nil, fmt.Errorf("run the ring workload on node 1 (%s)", roster[head].Name)
	}
	// The roster check already proved that every participant occurs once.
	requested := append([]string{self}, peerNames(hosts, self, true)...)
	for i, host := range requested {
		next := requested[(i+1)%len(requested)]
		if !slices.ContainsFunc(topology.Rails[host], func(rail fabric.DirectRail) bool { return rail.Peer == next }) {
			return &directCycle{topology: topology, order: order, reordered: true, policy: ncclPolicyForClass("cycle")}, nil
		}
	}
	return &directCycle{topology: topology, order: requested, policy: ncclPolicyForClass("cycle")}, nil
}

func (c *directCycle) reportReorder(stdout io.Writer) {
	if c.reordered {
		_, _ = fmt.Fprintf(stdout, "Reordered ring ranks to follow the cables (%s).\n", strings.Join(c.order, " -> "))
	}
}

func prepareRingServing(r runner, h *serveHost, backend servingBackend, request servingRankRequest, stdout io.Writer) error {
	cycle := h.cycle
	for rank := range cycle.order {
		request.rank = rank
		command, err := backend.command(request)
		if err != nil {
			return err
		}
		if err := validateRingParallel(command.argv, cycle.order, cycle.topology); err != nil {
			return err
		}
	}
	if err := verifyRingRails(r, h.home, h.hostname, h.hosts, cycle.topology, cycle.order); err != nil {
		return err
	}
	h.peers = cycle.order[1:]
	prefix, err := ncclPrefixResolve(r, *h)
	if err != nil {
		return err
	}
	if _, err := ncclRouteAssignments(prefix); err != nil {
		return err
	}
	h.ringPrefix = prefix
	cycle.reportReorder(stdout)
	return nil
}
