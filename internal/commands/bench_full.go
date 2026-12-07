package commands

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"fmt"
	"io"
	"math/big"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/beardedeagle/dgx/internal/bench"
	"github.com/beardedeagle/dgx/internal/fabric"
)

func benchFull(r runner, opts benchArgs, stderr io.Writer, w *printer) int {
	nodes := []*fullBenchNode{{name: "local"}}
	if len(opts.Peers) == 0 {
		host, err := os.Hostname()
		if err != nil {
			return requireFail(stderr, err.Error())
		}
		layout := fabricLayout()
		home := os.Getenv("HOME")
		key, _ := SharedKeyPaths(home)
		managementRoster := fabric.DirectFabric(layout) || registeredExistingCycle(home, host)
		for _, p := range peerNames(hostsFile(), host, managementRoster) {
			alias := clusterControlHost(p, layout)
			if !benchPeerPattern.MatchString(alias) {
				return requireFail(stderr, fmt.Sprintf("invalid SSH peer '%s'", alias))
			}
			nodes = append(nodes, &fullBenchNode{alias: alias, name: alias, key: key})
		}
	} else {
		for _, alias := range opts.Peers {
			nodes = append(nodes, &fullBenchNode{alias: alias, name: alias})
		}
	}
	if len(nodes) == 1 {
		return requireFail(stderr, "no paired peers; use 'bench --full <ssh-peer> ...'.")
	}
	self, err := os.Executable()
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	binary, err := os.ReadFile(self)
	if err != nil {
		return requireFail(stderr, err.Error())
	}
	return fullBenchRun(r, nodes, self, binary, stderr, w)
}

func fullBenchRun(r runner, nodes []*fullBenchNode, self string, binary []byte, stderr io.Writer, w *printer) (status int) {
	var table []string
	record := func(pair, test, paths, result string) {
		row := fmt.Sprintf("%-32s %-14s %-40s %s", pair, test, paths, result)
		w.Printf("%s\n", row)
		table = append(table, row)
	}
	defer func() {
		for _, node := range nodes {
			if err := node.cleanup(); err != nil {
				_, _ = fmt.Fprintln(stderr, err)
				status = 1
			}
		}
		w.Printf("\nBenchmark summary (Gbit/s)\n%-32s %-14s %-40s Result\n", "Direction", "Test", "Source fabric IPs")
		for _, row := range table {
			w.Printf("%s\n", row)
		}
	}()
	available := make([]*fullBenchNode, 0, len(nodes))
	seen := make(map[string]bool)
	for _, node := range nodes {
		if err := node.identify(r); err != nil {
			record(node.name, "INVENTORY", "-", "FAILED "+err.Error())
			status = 1
			continue
		}
		if seen[node.name] {
			return requireFail(stderr, fmt.Sprintf("duplicate Spark hostname %s; supply each node once", node.name))
		}
		seen[node.name] = true
		if err := node.stage(r, self, binary); err != nil {
			record(node.name, "SETUP", "-", "FAILED "+err.Error())
			status = 1
			continue
		}
		if err := node.inventory(r); err != nil {
			record(node.name, "INVENTORY", "-", "FAILED "+err.Error())
			status = 1
			continue
		}
		available = append(available, node)
		node.rdmaErr = node.buildProbe(r)
		if node.rdmaErr != nil {
			record(node.name, "RDMA setup", "-", "FAILED "+node.rdmaErr.Error())
			status = 1
		}
	}
	trial := func(src, dst *fullBenchNode, rails []fullBenchLane, test string, duration int) {
		direction := src.name + " -> " + dst.name
		addresses := make([]string, 0, len(rails))
		for _, rail := range rails {
			addresses = append(addresses, rail.source.address.String())
		}
		ips := strings.Join(addresses, ",")
		rdma := test == "RDMA write"
		if rdma && (src.rdmaErr != nil || dst.rdmaErr != nil) {
			record(direction, test, ips, "unavailable (RDMA setup failed)")
			return
		}
		results, combined, err := runFullBenchTrial(src, dst, rails, rdma, duration)
		if err != nil {
			record(direction, test, ips, "FAILED "+err.Error())
			status = 1
			return
		}
		rates := make([]string, 0, len(results))
		for _, result := range results {
			rates = append(rates, fmt.Sprintf("%.2f", result.RateGbit))
		}
		detail := strings.Join(rates, ", ")
		if test != "TCP baseline" {
			detail = fmt.Sprintf("%.2f (rails %s)", combined, detail)
		}
		if rdma {
			detail += " GPU verified"
		}
		record(direction, test, ips, detail)
	}
	connected := make(map[*fullBenchNode]bool)
	for i, a := range available {
		for _, b := range available[i+1:] {
			pair := a.name + " -> " + b.name
			groups, err := fullBenchGroups(a, b)
			if err != nil {
				record(pair, "DISCOVERY", "-", "FAILED "+err.Error())
				status = 1
				continue
			}
			if len(groups) == 0 {
				record(pair, "TOPOLOGY", "-", "no shared active RoCE subnet")
			}
			for _, group := range groups {
				w.Printf("\n%s (%s -> %s)\n", pair, group.source, group.destination)
				var lanes, reverse []fullBenchLane
				for _, lane := range group.lanes {
					if err := a.route(r, lane.source, lane.destination); err != nil {
						record(pair, "ROUTE", lane.source.address.String(), "FAILED "+err.Error())
						status = 1
						continue
					}
					if err := b.route(r, lane.destination, lane.source); err != nil {
						record(pair, "ROUTE", lane.destination.address.String(), "FAILED "+err.Error())
						status = 1
						continue
					}
					lanes = append(lanes, lane)
					reverse = append(reverse, fullBenchLane{lane.destination, lane.source})
				}
				if len(lanes) == 0 {
					continue
				}
				connected[a], connected[b] = true, true
				for _, lane := range lanes {
					trial(a, b, []fullBenchLane{lane}, "TCP baseline", 10)
				}
				if len(lanes) != len(group.lanes) {
					record(pair, group.source+"/"+group.destination, "-", "incomplete port; combined tests skipped")
					continue
				}
				trial(a, b, lanes, "TCP combined", 20)
				trial(a, b, lanes, "RDMA write", 12)
				trial(b, a, reverse, "TCP combined", 20)
				trial(b, a, reverse, "RDMA write", 12)
			}
		}
	}
	for _, node := range available {
		if !connected[node] {
			record(node.name, "TOPOLOGY", "-", "no testable fabric peer")
			status = 1
		}
	}
	return status
}

type fullBenchProcess struct {
	command *exec.Cmd
	input   io.WriteCloser
	output  *bufio.Reader
	stderr  bytes.Buffer
	waited  bool
}

func startFullBenchProcess(ctx context.Context, node *fullBenchNode, role string, argv []string) (*fullBenchProcess, error) {
	child := append([]string{node.helper, "_bench-endpoint", role}, argv...)
	full := fullBenchInvocation(node, child)
	cmd := exec.CommandContext(ctx, full[0], full[1:]...)
	cmd.WaitDelay = 2 * time.Second
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		_ = in.Close()
		return nil, err
	}
	proc := &fullBenchProcess{command: cmd, input: in, output: bufio.NewReader(out)}
	cmd.Stderr = &proc.stderr
	if err := cmd.Start(); err != nil {
		_ = in.Close()
		_ = out.Close()
		return nil, err
	}
	return proc, nil
}

func (p *fullBenchProcess) ready(prefix string) error {
	for {
		line, err := p.output.ReadSlice('\n')
		if err != nil {
			return fmt.Errorf("endpoint exited before %s: %w", prefix, err)
		}
		if strings.HasPrefix(strings.TrimSpace(string(line)), prefix) {
			return nil
		}
	}
}

func runFullBenchTrial(a, b *fullBenchNode, lanes []fullBenchLane, rdma bool, duration int) ([]bench.Lane, float64, error) {
	ctx, cancel := context.WithTimeout(commandContext(), 65*time.Second)
	var processes, clients, servers []*fullBenchProcess
	defer func() {
		for _, p := range processes {
			_ = p.input.Close()
		}
		cancel()
		for _, p := range processes {
			if !p.waited {
				_ = p.command.Wait()
			}
		}
	}()
	for _, lane := range lanes {
		n, err := rand.Int(rand.Reader, big.NewInt(40001))
		if err != nil {
			return nil, 0, err
		}
		port := strconv.FormatInt(20000+n.Int64(), 10)
		source, destination := lane.source.address.String(), lane.destination.address.String()
		server := []string{"stdbuf", "-oL", "iperf3", "-s", "-1", "-B", destination, "-p", port, "-i", "0"}
		client := []string{"iperf3", "-c", destination, "-B", source, "-p", port, "-P", "8", "-t", strconv.Itoa(duration), "-i", "0", "-J"}
		role, ready := "tcp-client", "Server listening on "+port
		if rdma {
			n, err := rand.Int(rand.Reader, big.NewInt(1<<31-1))
			if err != nil {
				return nil, 0, err
			}
			seed := strconv.FormatInt(1+n.Int64(), 10)
			server = []string{filepath.Join(b.scratch, "probe"), "recv", destination, source, port, seed}
			client = []string{filepath.Join(a.scratch, "probe"), "send", source, destination, port, seed}
			role, ready = "rdma-client", "LISTEN "+destination
		}
		p, err := startFullBenchProcess(ctx, b, "server", server)
		if err != nil {
			return nil, 0, err
		}
		processes, servers = append(processes, p), append(servers, p)
		if err := p.ready(ready); err != nil {
			return nil, 0, err
		}
		p, err = startFullBenchProcess(ctx, a, role, client)
		if err != nil {
			return nil, 0, err
		}
		processes, clients = append(processes, p), append(clients, p)
	}
	for _, client := range clients {
		if err := client.ready("READY"); err != nil {
			return nil, 0, err
		}
	}
	for _, client := range clients {
		if _, err := io.WriteString(client.input, "G"); err != nil {
			return nil, 0, err
		}
	}
	ordered := append(clients, servers...)
	outputs := make([][]byte, len(ordered))
	errs := make([]error, len(ordered))
	var wg sync.WaitGroup
	for i, proc := range ordered {
		wg.Go(func() {
			const maxCapture = 16 << 20
			data, err := io.ReadAll(io.LimitReader(proc.output, maxCapture+1))
			if len(data) > maxCapture {
				err = fmt.Errorf("benchmark output exceeds %d bytes", maxCapture)
			}
			if err != nil {
				cancel()
			}
			waitErr := proc.command.Wait()
			proc.waited = true
			if err != nil || waitErr != nil {
				errs[i] = fmt.Errorf("endpoint failed: %v %v: %s", err, waitErr, trimmedErr(proc.stderr.String()))
				return
			}
			outputs[i] = data
		})
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, 0, err
		}
	}
	measured := make([]bench.Lane, 0, len(lanes))
	for i, lane := range lanes {
		result, err := parseFullBenchLane(lane, rdma, duration, outputs[i], outputs[i+len(lanes)])
		if err != nil {
			return nil, 0, err
		}
		measured = append(measured, result)
	}
	combined, err := bench.CombinedRate(measured, duration)
	return measured, combined, err
}

func parseFullBenchLane(lane fullBenchLane, rdma bool, duration int, client, server []byte) (bench.Lane, error) {
	var measured bench.Lane
	fields := strings.Fields(strings.TrimSpace(string(client)))
	if rdma {
		check := fmt.Sprintf("CHECK %s %s words=8388608 mismatches=0", lane.destination.address, lane.destination.hca)
		if !slices.Contains(strings.Split(string(server), "\n"), check) {
			return measured, fmt.Errorf("receiving GPU did not verify its final buffer")
		}
		if len(fields) != 6 || fields[0] != "RESULT" || fields[1] != lane.source.address.String() || fields[2] != lane.source.hca {
			return measured, fmt.Errorf("unexpected RDMA endpoint")
		}
		var err error
		measured.Bytes, err = strconv.ParseInt(fields[3], 10, 64)
		if err != nil {
			return measured, fmt.Errorf("invalid RDMA byte count: %w", err)
		}
		fields = fields[4:]
	} else {
		output := strings.TrimSpace(string(client))
		end := strings.LastIndexByte(output, '\n')
		if end < 0 {
			return measured, fmt.Errorf("missing client timestamps")
		}
		fields = strings.Fields(output[end+1:])
		if len(fields) != 3 || fields[0] != "TIMES" {
			return measured, fmt.Errorf("missing client timestamps")
		}
		score, err := bench.ParseFull([]byte(output[:end]), duration, lane.source.address.String(), lane.destination.address.String())
		if err != nil {
			return measured, err
		}
		measured.Bytes, measured.RateGbit = score.Bytes, score.ScoreGbit
		fields = fields[1:]
	}
	var err error
	measured.Start, err = strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return measured, err
	}
	measured.Stop, err = strconv.ParseFloat(fields[1], 64)
	if err != nil {
		return measured, err
	}
	if rdma {
		measured.RateGbit = float64(measured.Bytes) * 8 / (measured.Stop - measured.Start) / 1e9
	}
	return measured, bench.ValidateLane(measured, duration)
}
