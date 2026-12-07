package commands

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/beardedeagle/dgx/internal/fabric"
)

const ringDebugSubsystems = "INIT,ENV,NET,GRAPH"

var (
	ringLogPrefix   = regexp.MustCompile(`(?:^|\s)([\w.-]+):([0-9]+):([0-9]+) \[(?:-?[0-9]+)\] NCCL (?:INFO|WARN) (.*)$`)
	ringInitLine    = regexp.MustCompile(`\bcomm (\S+) rank ([0-9]+) nranks ([0-9]+) .*\bcommId (0x[0-9a-fA-F]+)(?: .*?)? - Init (START|COMPLETE)$`)
	ringChannelLine = regexp.MustCompile(`^Channel ([0-9]+)/([0-9]+)\s*:\s*(.*)$`)
	ringEdgeLine    = regexp.MustCompile(`^([0-9]+)\[[0-9]+\]\s*->\s*([0-9]+)\[[0-9]+\]`)
	ringEnvLine     = regexp.MustCompile(`^(NCCL_\w+) set by environment to (\S+)\.$`)
)

type ringProcess struct{ host, pid string }
type ringThread struct {
	ringProcess
	tid string
}

type ringInit struct {
	id, address string
	rank, size  int
}

type ringCommunicator struct {
	ranks       []ringThread
	completed   map[int]bool
	channels    map[int][]int
	channelSize int
}

type ringConnection struct {
	thread        ringThread
	commID        string
	from, to      int
	send, receive bool
}

// source is empty for MPI's combined rank capture. Docker logs carry a host
// assigned by the collector, whose expected NCCL hostname can differ.
type ringLog struct{ source, hostname, text string }

func validateRingEvidence(cycle *directCycle, prefix string, logs ...ringLog) ([]string, error) {
	wanted := map[string]string{
		"NCCL_IB_SUBNET_PREFIX_LEN": prefix, "NCCL_CUMEM_ENABLE": "1", "NCCL_RUNTIME_CONNECT": "1",
	}
	if n, err := strconv.Atoi(prefix); err != nil || n < 1 || n > 32 {
		return nil, fmt.Errorf("missing or invalid planned NCCL subnet prefix")
	}
	var overrides []string
	comms := make(map[string]*ringCommunicator)
	inits := make(map[ringThread]ringInit)
	settings := make(map[ringProcess]map[string]bool)
	var edges []ringConnection
	hostnames := make(map[string]string, len(cycle.order))
	for _, host := range cycle.order {
		short, _, _ := strings.Cut(host, ".")
		if _, exists := hostnames[short]; exists {
			hostnames[short] = ""
		} else {
			hostnames[short] = host
		}
	}
	for _, log := range logs {
		for line := range strings.SplitSeq(log.text, "\n") {
			if strings.Contains(line, "Subnet-aware routing: overriding dev") {
				overrides = append(overrides, line)
			}
		}
	}
	for _, log := range logs {
		for raw := range strings.SplitSeq(log.text, "\n") {
			line := strings.TrimSpace(raw)
			switch {
			case strings.Contains(line, "NET/Socket"), strings.Contains(line, "NCCL INFO Using network Socket"):
				return overrides, fmt.Errorf("NCCL reported the Socket transport")
			case strings.Contains(line, "ibv_modify_qp"):
				return overrides, fmt.Errorf("NCCL reported an ibv_modify_qp failure")
			}
			match := ringLogPrefix.FindStringSubmatch(line)
			if match == nil {
				if strings.Contains(line, "NCCL INFO Channel ") || strings.Contains(line, "NCCL INFO ") &&
					(strings.HasSuffix(line, " - Init START") || strings.HasSuffix(line, " - Init COMPLETE")) {
					return overrides, fmt.Errorf("unrecognized NCCL evidence log prefix")
				}
				continue
			}
			host, body := match[1], match[4]
			if log.source != "" {
				short, _, _ := strings.Cut(log.hostname, ".")
				if host != short {
					return overrides, fmt.Errorf("unexpected NCCL hostname %q in logs from %s", host, log.source)
				}
				host = log.source
			} else if paired, exists := hostnames[host]; exists {
				if paired == "" {
					return overrides, fmt.Errorf("NCCL hostname %q abbreviates more than one paired host", host)
				}
				host = paired
			}
			thread := ringThread{ringProcess{host, match[2]}, match[3]}
			if v := ringEnvLine.FindStringSubmatch(body); v != nil && wanted[v[1]] != "" {
				if v[2] != wanted[v[1]] {
					return overrides, fmt.Errorf("%s read %s=%s, expected %s", host, v[1], v[2], wanted[v[1]])
				}
				if settings[thread.ringProcess] == nil {
					settings[thread.ringProcess] = make(map[string]bool)
				}
				settings[thread.ringProcess][v[1]] = true
				continue
			}
			if v := ringInitLine.FindStringSubmatch(body); v != nil {
				rank, rankErr := strconv.Atoi(v[2])
				size, sizeErr := strconv.Atoi(v[3])
				if rankErr != nil || sizeErr != nil || size < 1 || size > len(cycle.order) || rank >= size || !slices.Contains(cycle.order, host) {
					return overrides, fmt.Errorf("invalid NCCL communicator rank or host on %s", host)
				}
				init := ringInit{v[4], v[1], rank, size}
				comm := comms[init.id]
				if v[5] == "START" {
					if comm == nil {
						comm = &ringCommunicator{ranks: make([]ringThread, size), completed: make(map[int]bool), channels: make(map[int][]int)}
						comms[init.id] = comm
					}
					if _, busy := inits[thread]; busy || len(comm.ranks) != size || comm.ranks[rank].host != "" {
						return overrides, fmt.Errorf("ambiguous NCCL initialization of %s rank %d on %s", init.id, rank, host)
					}
					comm.ranks[rank], inits[thread] = thread, init
				} else {
					if inits[thread] != init {
						return overrides, fmt.Errorf("unmatched NCCL Init COMPLETE for %s rank %d on %s", init.id, rank, host)
					}
					comm.completed[rank] = true
					delete(inits, thread)
				}
				continue
			}
			if strings.HasSuffix(body, " - Init START") || strings.HasSuffix(body, " - Init COMPLETE") {
				return overrides, fmt.Errorf("unrecognized NCCL communicator initialization on %s", host)
			}
			v := ringChannelLine.FindStringSubmatch(body)
			if v == nil {
				continue
			}
			init, inInit := inits[thread]
			if edge := ringEdgeLine.FindStringSubmatch(v[3]); edge != nil {
				from, fromErr := strconv.Atoi(edge[1])
				to, toErr := strconv.Atoi(edge[2])
				if fromErr != nil || toErr != nil {
					return overrides, fmt.Errorf("invalid NCCL connection ranks on %s", host)
				}
				edges = append(edges, ringConnection{thread, init.id, from, to, strings.Contains(v[3], "[send]"), strings.Contains(v[3], "[receive]")})
				continue
			}
			if !inInit || init.rank != 0 {
				return overrides, fmt.Errorf("cannot attribute NCCL channel %s on %s to a communicator", v[1], host)
			}
			if err := comms[init.id].addChannel(v[1], v[2], v[3]); err != nil {
				return overrides, err
			}
		}
	}

	full := false
	for id, comm := range comms {
		if err := comm.validate(cycle, id, settings, wanted); err != nil {
			return overrides, err
		}
		full = full || len(comm.ranks) == len(cycle.order)
	}
	if !full {
		return overrides, fmt.Errorf("missing NCCL communicator for all %d ranks", len(cycle.order))
	}
	for _, edge := range edges {
		if err := edge.validate(cycle, comms); err != nil {
			return overrides, err
		}
	}
	return overrides, nil
}

func (c *ringCommunicator) addChannel(number, count, row string) error {
	index, indexErr := strconv.Atoi(number)
	total, totalErr := strconv.Atoi(count)
	if indexErr != nil || totalErr != nil || index >= total || (c.channelSize != 0 && c.channelSize != total) || c.channels[index] != nil {
		return fmt.Errorf("invalid or duplicate NCCL channel %s/%s", number, count)
	}
	fields := strings.Fields(row)
	if len(fields) != len(c.ranks) {
		return fmt.Errorf("incomplete NCCL channel %s/%s: expected %d distinct ranks", number, count, len(c.ranks))
	}
	seen := make([]bool, len(c.ranks))
	ranks := make([]int, 0, len(fields))
	for _, field := range fields {
		rank, err := strconv.Atoi(field)
		if err != nil || rank < 0 || rank >= len(seen) || seen[rank] {
			return fmt.Errorf("invalid or incomplete NCCL channel %s/%s: expected %d distinct ranks", number, count, len(c.ranks))
		}
		seen[rank] = true
		ranks = append(ranks, rank)
	}
	c.channels[index], c.channelSize = ranks, total
	return nil
}

func (c *ringCommunicator) validate(cycle *directCycle, id string, settings map[ringProcess]map[string]bool, wanted map[string]string) error {
	if len(c.completed) != len(c.ranks) {
		return fmt.Errorf("incomplete NCCL Init COMPLETE records for communicator %s", id)
	}
	hosts := make(map[string]bool, len(c.ranks))
	for rank, thread := range c.ranks {
		if hosts[thread.host] || (len(c.ranks) == len(cycle.order) && cycle.order[rank] != thread.host) {
			return fmt.Errorf("unexpected NCCL rank-to-host mapping for communicator %s rank %d on %s", id, rank, thread.host)
		}
		hosts[thread.host] = true
		if len(c.ranks) > 1 {
			for key := range wanted {
				if !settings[thread.ringProcess][key] {
					return fmt.Errorf("missing %s evidence on %s rank %d", key, thread.host, rank)
				}
			}
		}
	}
	if len(c.ranks) == 1 {
		return nil
	}
	if c.channelSize == 0 || len(c.channels) != c.channelSize {
		return fmt.Errorf("incomplete NCCL channel listings for communicator %s: got %d of %d", id, len(c.channels), c.channelSize)
	}
	for index, order := range c.channels {
		for i, rank := range order {
			from := c.ranks[rank].host
			to := c.ranks[order[(i+1)%len(order)]].host
			if !ringEvidenceNeighbors(cycle.topology, from, to) {
				return fmt.Errorf("NCCL channel %d connects uncabled hosts %s and %s", index, from, to)
			}
		}
	}
	return nil
}

func (e ringConnection) validate(cycle *directCycle, comms map[string]*ringCommunicator) error {
	var pair [2]string
	for id, comm := range comms {
		if (e.commID != "" && e.commID != id) || e.from >= len(comm.ranks) || e.to >= len(comm.ranks) {
			continue
		}
		from, to := comm.ranks[e.from], comm.ranks[e.to]
		localFrom := e.thread.ringProcess == from.ringProcess && !e.receive
		localTo := e.thread.ringProcess == to.ringProcess && !e.send
		if !localFrom && !localTo {
			continue
		}
		if !ringEvidenceNeighbors(cycle.topology, from.host, to.host) {
			return fmt.Errorf("NCCL connection uses uncabled hosts %s and %s", from.host, to.host)
		}
		mapped := [2]string{from.host, to.host}
		// After Init COMPLETE the transport lines carry no communicator ID.
		if pair[0] != "" && pair != mapped {
			return fmt.Errorf("ambiguous NCCL connection %d -> %d on %s", e.from, e.to, e.thread.host)
		}
		pair = mapped
	}
	if pair[0] == "" {
		return fmt.Errorf("cannot attribute NCCL connection %d -> %d on %s", e.from, e.to, e.thread.host)
	}
	return nil
}

func ringEvidenceNeighbors(topology fabric.DirectTopology, from, to string) bool {
	return slices.ContainsFunc(topology.Rails[from], func(rail fabric.DirectRail) bool { return rail.Peer == to })
}
