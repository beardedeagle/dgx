package commands

import (
	"fmt"
	"maps"
	"slices"
	"strings"
)

// serveQuote keeps an argument literal in the SSH exec request, which
// carries a string rather than a native remote argument vector.
func serveQuote(s string) string {
	if s == "" {
		return "''"
	}
	safe := true
	for _, r := range s {
		if r == ' ' || r == '\'' || r == '"' || r == '\\' || r == '$' || r == '`' || r == '!' ||
			r == '#' || r == '~' || r == '%' || r == '&' || r == '*' || r == '(' || r == ')' ||
			r == '[' || r == ']' || r == '{' || r == '}' || r == '|' || r == '<' || r == '>' ||
			r == '?' || r == ';' || r == '\n' || r == '\t' || r == '\r' || r < 0x20 {
			safe = false
			break
		}
	}
	if safe {
		return s
	}
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// shellJoinWords encodes the command and arguments for an SSH exec request.
func shellJoinWords(args []string) string {
	quoted := make([]string, len(args))
	for i, a := range args {
		quoted[i] = serveQuote(a)
	}
	return strings.Join(quoted, " ")
}

// dockerInGroup checks whether this process already has Docker's group.
func dockerInGroup(r runner) bool {
	out, _, code, err := r.localRun("id", []string{"-nG"}, nil, nil)
	if err != nil || code != 0 {
		return false
	}
	for _, tok := range strings.Fields(out) {
		if tok == "docker" {
			return true
		}
	}
	return false
}

// buildDockerRankArgs keeps the same host network, mounts, runtime devices,
// and per-rank environment settings for every serving backend.
func buildDockerRankArgs(args []string, name string, envArgs []string, hostIP, cacheMount, imageID, entrypoint string, argv []string) []string {
	args = append(args, "--name", name, "--privileged", "--gpus", "all", "--network", "host", "--ipc=host",
		"--ulimit", "nofile=1048576:1048576")
	args = append(args, envArgs...)
	if hostIP != "" {
		args = append(args, "-e", "VLLM_HOST_IP="+hostIP)
	}
	args = append(args, "-v", cacheMount, "--entrypoint", entrypoint, imageID)
	args = append(args, argv...)
	return args
}

// servingRankEnv renders the docker options for one serving rank, mirroring
// serving_rank_env exactly: the four NCCL/PyTorch -e pairs, the management
// GLOO/TP pair, the optional GID/proto/algo pairs, the NCCL mount, then
// the caller's extra env and labels. Direct fabrics derive both the socket
// and the HCA list from per-host state and fail when either is empty.
func servingRankEnv(h serveHost, env serveEnv, host string, extra, labels []string) ([]string, error) {
	// Peer ranks resolve the socket from their own control interface;
	// the head environment is not assumed to match a peer's layout.
	socket := env.ncclSocket
	if host != "local" {
		if iface := clusterControlIface(h, host); iface != "" {
			socket = iface
		}
	}
	if socket == "" {
		if len(h.ifaces) == 0 {
			return nil, fmt.Errorf("serving: no Up interfaces for NCCL socket")
		}
		socket = h.ifaces[0]
	}
	hca := env.ncclHCA
	if host != "local" {
		if peerHCAs := stateValue(h.home, "fabric_hcas_"+host); peerHCAs != "" {
			hca = "=" + peerHCAs
		}
	}
	if h.direct {
		if iface := clusterControlIface(h, host); iface != "" {
			socket = iface
		}
		hcas := stateValue(h.home, "fabric_hcas_"+host)
		if socket == "" || hcas == "" {
			return nil, fmt.Errorf("serving: rank env for %s: missing direct fabric interfaces", host)
		}
		hca = "=" + hcas
	}
	merge := env.ncclMerge
	if merge == "" {
		merge = "1"
	}
	opts := []string{
		"-e", "NCCL_SOCKET_IFNAME=" + socket,
		"-e", "NCCL_IB_HCA=" + hca,
		"-e", "NCCL_IB_MERGE_NICS=" + merge,
		"-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
	}
	if h.management {
		iface := clusterControlIface(h, host)
		if iface == "" {
			return nil, fmt.Errorf("serving: rank env for %s: missing control interface", host)
		}
		opts = append(opts, "-e", "GLOO_SOCKET_IFNAME="+iface, "-e", "TP_SOCKET_IFNAME="+iface)
	}
	if env.ncclGID != "" {
		opts = append(opts, "-e", "NCCL_IB_GID_INDEX="+env.ncclGID)
	}
	if env.ncclProto != "" {
		opts = append(opts, "-e", "NCCL_PROTO="+env.ncclProto)
	}
	if h.cycle != nil {
		var err error
		extra, err = h.cycle.policy.servingEnvironment(extra)
		if err != nil {
			return nil, err
		}
	} else if env.ncclAlgo != "" {
		opts = append(opts, "-e", "NCCL_ALGO="+env.ncclAlgo)
	}
	opts = append(opts, extra...)
	opts = append(opts, labels...)
	return opts, nil
}

// serveSSH builds the peer ssh argv for one serving remote call: the
// oracle's BatchMode/ConnectTimeout/keepalive options, then the destination
// and the single remote command string. Peer docker ships under the same
// dkr group spelling, so the remote command is the docker argv joined with
// serving quoting.
func serveSSH(user, target, remote string) []string {
	return []string{
		"-o", "BatchMode=yes",
		"-o", "ConnectTimeout=8",
		"-o", "ServerAliveInterval=5",
		"-o", "ServerAliveCountMax=3",
		user + "@" + target, remote,
	}
}

// servePeerDocker runs one Docker argv in the peer Docker CLI's context.
func servePeerDocker(r runner, env serveEnv, target string, args ...string) (string, string, int, error) {
	return servePeerDockerInput(r, env, target, nil, args...)
}

func servePeerDockerInput(r runner, env serveEnv, target string, input []byte, args ...string) (string, string, int, error) {
	settings, ok := env.peerDockerEnv[target]
	if !ok {
		var err error
		settings, err = readServingPeerEnvironment(r, env.user, target)
		if err != nil {
			return "", "", -1, err
		}
		if env.peerDockerEnv != nil {
			env.peerDockerEnv[target] = settings
		}
	}
	remote := servingPeerDockerCommand(settings, args...)
	return r.localRun("ssh", serveSSH(env.user, target, remote), nil, input)
}

func servingPeerDockerCommand(settings []string, args ...string) string {
	words := append(slices.Clone(settings), "docker")
	return shellJoinWords(append(words, args...))
}

func readServingPeerEnvironment(r runner, user, target string) ([]string, error) {
	read := func(command string) (string, error) {
		out, _, code, err := r.localRun("ssh", serveSSH(user, target, command), nil, nil)
		if err != nil || (code != 0 && code != 1) {
			return "", fmt.Errorf("read serving peer environment on %s (exit %d)", target, code)
		}
		if code == 1 {
			return "", nil
		}
		return strings.TrimSuffix(out, "\n"), nil
	}
	raw, err := read("cat .spark-fabric.env")
	if err != nil || raw == "" {
		return nil, err
	}
	const inheritedLibraryPath = "${LD_LIBRARY_PATH:-}"
	exports := map[string]string{}
	unsets := map[string]bool{}
	for i, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if name, ok := strings.CutPrefix(line, "unset "); ok && ncclEnvName.MatchString(name) {
			unsets[name] = true
			delete(exports, name)
			continue
		}
		assignment, exported := strings.CutPrefix(line, "export ")
		name, text, assigned := strings.Cut(assignment, "=")
		value, valid := ncclRankValue(text)
		if !exported || !assigned || !valid || !ncclEnvName.MatchString(name) {
			return nil, fmt.Errorf("invalid serving peer environment on %s at line %d", target, i+1)
		}
		if name == "LD_LIBRARY_PATH" && strings.HasPrefix(text, `"`) && strings.Contains(value, inheritedLibraryPath) {
			previous, found := exports[name]
			if !found && !unsets[name] {
				previous, err = read("printenv LD_LIBRARY_PATH")
				if err != nil {
					return nil, err
				}
			}
			value = strings.ReplaceAll(value, inheritedLibraryPath, previous)
		}
		if strings.ContainsAny(value, "\r\n\x00") {
			return nil, fmt.Errorf("invalid serving peer environment on %s at line %d", target, i+1)
		}
		exports[name] = value
		delete(unsets, name)
	}
	if len(exports) == 0 && len(unsets) == 0 {
		return nil, nil
	}
	args := []string{"env"}
	for _, name := range slices.Sorted(maps.Keys(unsets)) {
		args = append(args, "-u", name)
	}
	for _, name := range slices.Sorted(maps.Keys(exports)) {
		args = append(args, name+"="+exports[name])
	}
	return args, nil
}

// transferTarget resolves the ssh destination for a peer, mirroring the
// callers' ${MTU_LAN[$p]:-$(cluster_transfer_host $p)}: state mtu_lan_<p>
// wins, else the transfer host from the hosts block.
func transferTarget(h serveHost, peer string) string {
	if v := stateValue(h.home, "mtu_lan_"+peer); v != "" {
		return v
	}
	return clusterTransferHost(peer, h.hosts, h.direct)
}
