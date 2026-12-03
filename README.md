# dgx

One Go binary for bringing up and operating a cluster of NVIDIA DGX
Sparks (GB10) linked over a 200GbE QSFP fabric. It configures the fabric
networking, host tuning, NCCL builds, model serving (vLLM / SGLang), and
Mac-side access tunnels, and it does so transactionally: every change is
snapshotted and journaled first, so a failed run rolls back cleanly.

```
go build -o dgx ./cmd/dgx
./dgx install-deps        # on each Spark
./dgx pair spark-2.local --recommended
```

Run as a regular user with sudo access — privilege escalation happens
through scoped sudo helpers, never by running the binary as root. Nodes
need distinct hostnames, the same username on every node, and LAN
connectivity. Two nodes are cabled into the same physical QSFP port;
three or more nodes go through a QSFP switch.

## What it sets up

- **Fabric networking** (`pair`, `self`): addresses and MTUs on the QSFP
  interfaces, `/etc/hosts` naming for every node, a shared SSH key, and
  the `~/.spark-fabric.env` variables NCCL/MPI read. Three modes:
  switched (default, via switch), `--direct` (point-to-point cabling),
  and `--existing-fabric` (register a fabric somebody else configured —
  this tool keeps its addresses and MTUs).
- **Host tuning** (`tune-*`, `roce-ipv4-only`, `harden-*`): sysctls,
  memlock/file limits, GPU persistence, OOM handling, swap, CPU governor,
  fstab `noatime`, Docker daemon settings, IPv6 on RoCE ports, and
  scoped passwordless sudo / SSH-key-only sshd hardening.
- **Benchmarks** (`bench`, `autotune`): per-path and aggregate TCP plus
  GPU-verified RDMA scoring, and MTU candidate sweep with winner apply.
- **NCCL** (`build-nccl`, `test-nccl`, `tune-nccl`, `clean-nccl`): staged
  builds and nccl-tests on every node, all-reduce validation, NIC
  merging-mode and algorithm/protocol sweeps.
- **Serving** (`setup-vllm`, `vllm-up`, `vllm-down`, `sglang-up`,
  `sglang-down`): builds and distributes serving images, starts
  distributed inference from node 1, stops managed containers cluster-wide.
- **Mac access** (`mac`): SSH tunnels to the head node, model launch with
  a live accept/restore handshake, and workload tuning from your Mac.
- **Utilities**: `grant` (add a client SSH key everywhere), `sync-models`
  (copy a model directory to all peers), `doctor` / `check` (diagnostics
  and preflight), `tune-inference` (Ollama drop-in + llama.cpp guidance),
  `purge` (remove everything this tool managed, keep models/builds/images).

`dgx --help` lists every command and flag; `dgx --version` prints the
version. Run `dgx check` before `pair` to catch missing prerequisites.

## Safety

State lives in `~/.spark-pair-state`; transaction logs, journals, and
snapshots live under `~/.spark-pair-logs/`. Before any mutation the tool
records undo information, publishes through a synced temp file + atomic
rename + read-back, and only accepts the run after every participant
succeeds. If a run fails partway, it rolls back newest-first and keeps
the snapshots needed to retry. To finish an interrupted recovery by hand:

```
dgx _rollback-local <run-id>
```

## Environment

| Variable | Purpose | Default |
|---|---|---|
| `SPARK_BASE` | First two subnet octets | `192.168` |
| `SPARK_MTU_CANDIDATES` / `SPARK_MTU_TRIALS` | Autotune sweep | `1500 9000` / `2` |
| `SPARK_VLLM_IMAGE` / `SPARK_SGLANG_IMAGE` | Serving images | see `dgx --help` |
| `SPARK_STARTUP_TIMEOUT` | Server startup deadline (s) | `900` |
| `SPARK_DEBUG=1` | Verbose diagnostics | off |

## Development

```sh
go build ./...          # compile
go test ./...           # unit tests (incl. an equivalence harness)
go vet ./...
golangci-lint run ./...
govulncheck ./...
gofmt -l .
```

Peer SSH goes through the Go ssh SDK (no `ssh` binary), GPU telemetry
through NVML, and Linux queries through netlink — the binary has no
external tool dependencies at runtime beyond the host OS tools it
configures (apt, netplan, docker, systemctl).

## Status

Switched-fabric pairing, all tuning/benchmark/NCCL/serving commands, Mac
commands, grant/purge, and model sync are implemented and unit-tested.
Direct-mesh provisioning and existing-fabric registration validate and
discover peers but stop before applying, pending hardware verification.
