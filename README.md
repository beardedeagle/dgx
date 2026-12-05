# dgx

One Go binary for bringing up and operating a cluster of NVIDIA DGX
Sparks (GB10) linked over a 200GbE QSFP fabric. It configures the fabric
networking, host tuning, NCCL builds, model serving (vLLM / SGLang), and
Mac-side access tunnels, and it does so transactionally: every change is
snapshotted and journaled first, so a failed run rolls back cleanly.

```
go build -o dgx ./cmd/dgx
sudo install -m 0755 -o root -g root dgx /usr/local/bin/dgx
dgx install-deps        # on each Spark
dgx pair spark-2.local --recommended
```

Building requires Go 1.27 or later. Build on Linux ARM64 with
`CGO_ENABLED=1` to include NVML telemetry.
`dgx doctor` uses the NVIDIA driver library provided by Spark OS.

Run normal DGX commands as a regular user with sudo access. Nodes need
distinct hostnames, the same username on every node, and LAN
connectivity. Use a QSFP switch, direct-connected links, or an already
configured fabric.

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
  On a fabric that requires subnet-aware routing, the preflight checks
  which NCCL library PyTorch and the serving backend load on each rank
  before replacing a running deployment. For an image with an older
  NCCL runtime, use `test-nccl` to validate a host library for the
  read-only mount fallback.
- **Mac access** (`mac`): SSH tunnels to the head node, model launch with
  a live accept/restore handshake, and workload tuning from your Mac.
- **Utilities**: `grant` (add a client SSH key everywhere), `sync-models`
  (copy a model directory to all peers), `doctor` / `check` (diagnostics
  and preflight), `tune-inference` (Ollama drop-in + llama.cpp guidance),
  `purge` (remove everything this tool managed, keep models/builds/images).

`dgx --help` lists every command and flag; `dgx --version` prints the
version. Run `dgx check` before `pair` to catch missing prerequisites.

## Ray gateway certificate reload

The optional Ray mTLS gateway runs as `spark-ray-gateway` on the head node.
For renewal, replace `server.crt`, `server.key`, and `client-ca.crt` as needed
using atomic file replacements inside the existing `SPARK_RAY_MTLS_DIR`.
Keep the directory itself in place so the container's bind mount sees the
new files. Confirm the renewed certificate covers `SPARK_RAY_MTLS_NAME` and
the administrator's client certificate chains to the renewed client CA.

Use the gateway's Docker context on the head node to validate and reload
the configuration.

```sh
docker exec spark-ray-gateway caddy validate --config /dgx-caddy-config/caddy.json &&
docker exec spark-ray-gateway caddy reload --force \
  --address unix//tmp/caddy-admin.sock --config /dgx-caddy-config/caddy.json
```

A successful reload picks up the certificate files while Ray and inference
keep running.

## Safety

State lives in `~/.spark-pair-state`; transaction logs, journals, and
snapshots live under `~/.spark-pair-logs/`. Before any mutation the tool
records undo information, publishes through a synced temp file + atomic
rename + read-back, and only accepts the run after every participant
succeeds. If a run fails partway, it rolls back newest-first and keeps
the snapshots needed to retry. To finish an interrupted recovery by hand:

```
dgx recover <run-id>
```

Recovery uses DGX's own transaction records. A resumed run retries any
unfinished undo operations or accepted peer cleanup.

`dgx harden-sudo` uses the root-owned `/usr/local/bin/dgx` for both the
regular CLI and privileged operations. Running hardening from a build
or staged peer binary installs it when needed. The sudoers rule permits
passwordless access only to the internal network reset and MTU
subcommands. `dgx purge` revokes that rule and leaves the executable
installed.

The first fstab rewrite saves its preimage under
`~/.spark-pair-logs/baseline-fstab/` for recovery by `dgx purge`.

## Environment

| Variable | Purpose | Default |
|---|---|---|
| `SPARK_BASE` | First two subnet octets | `192.168` |
| `SPARK_MTU_CANDIDATES` / `SPARK_MTU_TRIALS` | Autotune sweep | `1500 9000` / `2` |
| `SPARK_VLLM_IMAGE` / `SPARK_SGLANG_IMAGE` | Serving images | see `dgx --help` |
| `SPARK_STARTUP_TIMEOUT` | Server startup deadline (s) | `900` |
| `SPARK_DEBUG=1` | Redacted command and subprocess tracing on stderr | off |

## Development

```sh
go build ./...          # compile
go test ./...           # unit tests (incl. an equivalence harness)
go vet ./...
golangci-lint run ./...
govulncheck ./...
gofmt -l .
```

Set `DGX_ORACLE` to the absolute path to `spark-pair-setup.sh` to run the
Bash comparisons on Linux. The full pairing comparison also requires
`DGX_EQUIV_PAIRING=1` and a disposable privileged Linux container started
with `--network none`. Run `go test ./internal/equiv -run TestOraclePairingDiff`
as root in that container. The fixture uses a `dgx-test` user and group
(UID and GID 1000), OpenSSH, iproute2, iputils, sudo, Netplan, D-Bus, and Python
with PyYAML. Both CLIs run as the unprivileged fixture user in two virtual
nodes with separate management and fabric links.

Pairing uses the Go SSH SDK, Linux netlink, and the kernel's RDMA inventory.
Existing-fabric registration reads the peer inventory through the staged DGX
binary. Local host tuning and recovery control systemd over D-Bus, using sudo
for service mutations. Netplan applies network changes over the system bus. The Netplan CLI validates staged
configurations in an isolated directory. Serving checks run the NCCL
probe with the serving image's Python runtime, where PyTorch and the
inference engine load their libraries. Ray startup also uses the
image's Ray API to count live nodes. When the current login has a stale
Docker group, serving can use sudo to start a Docker client as the same
user with the Docker group.

## Status

Switched, direct-mesh, and existing-fabric pairing are covered by the
offline Bash/Go comparison, including rejected votes and commit retries.
The tuning, benchmark, NCCL, serving, Mac, grant, purge, and model sync
commands are implemented and unit-tested. Spark hardware verification
remains pending.
