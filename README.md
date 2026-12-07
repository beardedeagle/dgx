# DGX

DGX sets up and operates a cluster of NVIDIA DGX Spark systems over their
ConnectX-7 QSFP fabric. It configures the links and inter-node SSH, checks
TCP and RDMA performance, builds and tests NCCL, and launches distributed
vLLM or SGLang on the cluster. DGX ships as one Go executable per platform.
From a Mac, the same CLI can start a model, verify it over an SSH tunnel,
and tune it against your workload.

Use your existing LAN for management and SSH access from the Mac. The
QSFP links carry traffic between the Sparks. DGX can configure those links
or register a fabric another tool already manages.

## Requirements

- Two or more DGX Sparks on DGX OS with distinct hostnames and the same
  regular username on every node. That user needs sudo access on each
  Spark. Run `dgx` as that user so state and SSH configuration go into the
  right home directory.
- A management path to every peer, with SSH login available before pairing.
  Verify the peers' SSH host keys. Keep this path separate from the QSFP
  interfaces DGX will configure.
- An active QSFP link on each Spark. For two Sparks in the default mode,
  connect matching physical ports. The default mode for three or more
  uses a QSFP switch. For point-to-point cabling across multiple nodes, use
  direct mode.

Model serving also needs Docker with working NVIDIA GPU access on every node,
access to the image registry and model files, and disk space for both. Building
NCCL and running the GPU RDMA benchmark require the CUDA toolkit on the Sparks.

## Build and install

From the directory containing `go.mod`, use Go 1.27 or later to build a
static Linux ARM64 executable. For GPU diagnostics, this build uses the Spark's
`nvidia-smi` from the NVIDIA driver installation.

```sh
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -o dgx ./cmd/dgx
```

If you prefer in-process NVML diagnostics, build on a Spark with a C compiler
using `CGO_ENABLED=1 go build -o dgx ./cmd/dgx`. This build loads the host's
NVIDIA driver library.

Copy the Linux executable to the Spark if you built it on another machine.
Install it there as follows.

```sh
sudo install -o root -g root -m 0755 dgx /usr/local/bin/dgx
dgx --version
```

Install the same Linux ARM64 build on your Sparks for local commands such as
`install-deps`, `check`, and `recover`. During cluster operations, the
coordinator stages its executable on peers as needed. See
[Mac access](#mac-access) for the macOS build.

## Pair your Sparks

1. Run `dgx install-deps` on each Spark. It installs missing APT packages
   for SSH, Netplan, benchmarking, and NCCL builds, including RoCE tooling
   on DGX OS.
2. Choose the Spark that will be node 1. From that node, run
   `dgx check spark-2.local` with each peer's management address. Resolve
   unreachable peers, closed SSH ports, and inactive fabric links before
   pairing. DGX can prompt for a peer's login password during bootstrap if
   key authentication is unavailable.
3. Run one pairing command from node 1. Replace the example hostnames and
   IPs with your peers' management addresses. List every peer once, in the
   order you want them numbered starting at node 2.

| Fabric | When to use it | Example from node 1 |
| --- | --- | --- |
| Default | Two Sparks on matching QSFP ports, or a cluster connected through a QSFP switch. Pass peer LAN names or addresses. | `dgx pair spark-2.local --safe` |
| Direct | Point-to-point QSFP links, including a sparse mesh. Pass each peer's wired management IPv4 address. DGX discovers the links and configures per-link addresses. | `dgx pair --direct 192.0.2.12 192.0.2.13` |
| Existing | The RoCE fabric already has working addresses and routes. Pass each peer's wired management address. The existing owner retains the fabric addresses and MTUs. | `dgx pair --existing-fabric 192.0.2.12 192.0.2.13` |

In the default mode, `--safe` selects a private 10.x base using local route
checks and installs scoped sudo access. `--recommended` also applies network
sysctls, memlock and file descriptor limits, GPU persistence, and an MTU sweep.
Pass `--mtu N` to set the MTU explicitly. An explicit `DGX_BASE` overrides
automatic base selection. For direct and existing-fabric modes, run optional
host tuning separately. If NVIDIA Sync owns the direct fabric, use
`--direct --takeover-sync` only when you intend to transfer that Netplan
configuration to DGX.

To register a working sparse cycle and leave NVIDIA Sync in control, use
`pair --existing-fabric` with every peer's management address. Each rail
must already have a unique point-to-point IPv4 subnet. DGX verifies the
interface, peer MAC, and SSH identity before recording the topology. The
existing owner keeps the Netplan configuration, addresses, and MTU.

Each new direct pairing records the verified neighbor and peer MAC for every
rail. `dgx check` shows the class of sparse direct fabrics and the node order
when the wiring contains a cycle through every node. Multi-node NCCL tests
can use a verified cycle. For an older direct
pairing without a current topology record, DGX reads each node's managed
`/etc/hosts` block and requires a fabric alias for every other node. If that
check fails, DGX asks for a fresh direct pairing.

On a direct cycle, the workload preflight keeps rank order if it follows the
cables and reports any reorder. It verifies the peer MAC on every recorded
rail. A failed rail check requires re-pairing. For vLLM, pass `--no-ray` to
select native ranks. For a cycle of N nodes, the serving preflight accepts
TP=N with PP=1 or TP=1 with PP=N and rejects data or expert parallel flags.
Verified sparse cycles require `NCCL_ALGO=Ring`, `NCCL_RUNTIME_CONNECT=1`,
and `NCCL_CUMEM_ENABLE=1` in generated fabric settings and rank environments.
DGX rejects conflicting overrides. Native serving on a cycle checks NCCL logs
from the new containers before accepting a deployment. It rolls back when
the evidence fails and shows the diagnostic path in `dgx check`. On a cycle,
SGLang also requires image support for checking the resolved model parallelism
before its workers start.

Cycle tuning uses the default protocol, LL128, LL, and Simple with Ring.
An explicit `tune-nccl --retry Tree` on a verified cycle is rejected.
The first trial for each configuration checks NCCL's rank placement, complete
channel lists, cable neighbors and routing settings. A trial with missing or
truncated evidence, socket fallback, or a failed QP cannot qualify the
configuration. The command prints the path to the full capture and reports
subnet-aware device overrides.

Pairing installs a shared inter-node SSH key and prints the roster and fabric
addresses. Use those addresses for inter-node traffic and the management
addresses for client access and recovery. After pairing, `dgx check` discovers
the peers from the roster. Run `dgx doctor` to inspect links, the GPU driver,
runtime limits, and installed components, then `dgx bench` to measure TCP over
the fabric. `doctor` warns when any GPU reports an active throttle reason.
If the telemetry query fails, check the driver and the selected provider
before using the benchmark scores to diagnose GPU performance.

DGX writes fabric settings to `~/.spark-fabric.env` on each node. Source it
in a shell when running NCCL or MPI manually. For a systemd service, use the
absolute path to `~/.spark-fabric.systemd.env` as its `EnvironmentFile` and set
`LimitMEMLOCK=infinity` in the unit.

## Serve a model

For a single Spark, use `dgx vllm-up <model> --standalone` or
`dgx sglang-up <model> --standalone`. Standalone starts one local server
using Docker and the GPU, with the API on `127.0.0.1:8000` by default. It
works without pairing, active RoCE links, or `setup-vllm`. Use the
corresponding `-down` command to stop it. A Spark
registered with DGX peers must use the cluster workflow.

Run the serving commands on node 1 of a paired cluster. Choose a model
supported by the serving engine and accessible to all ranks. For both engines,
make sure the cache directory exists at the same host path on every Spark.
DGX mounts `~/.cache/huggingface` by default, or the absolute path you set in
`DGX_VLLM_MODELS`, at `/root/.cache/huggingface` inside each container.
`dgx sync-models <dir>` copies a local directory over the fabric to the same
destination path on each peer. If you pass a local model path to the server,
use its path inside the container.

For vLLM with Ray, build and distribute the Ray-enabled image once, then start
the model. This example binds the API to the head's loopback address.

```sh
dgx setup-vllm
dgx vllm-up Qwen/Qwen2.5-7B-Instruct --host 127.0.0.1
curl --fail http://127.0.0.1:8000/v1/models
```

Use `dgx vllm-up <model> --no-ray` for native distributed vLLM, or
`dgx sglang-up <model>` for native distributed SGLang. Those modes prepare
their serving images during startup. Both launchers accept engine flags after
the model argument. SGLang enables model-provided code by default, so use a
model source you trust.

The default API bind is `0.0.0.0:8000`. Keep `--host 127.0.0.1` and use
an SSH tunnel for private access. If you publish the API on the network,
configure authentication, TLS, and network access for that endpoint. The
[Ray gateway](#ray-dashboard-access) controls access to the Ray dashboard.

On fabrics that require subnet-aware routing, startup checks the NCCL library
loaded by PyTorch and the inference engine on each rank before replacing an
existing deployment. If the image's NCCL is too old, validate a host build
with `dgx test-nccl` so DGX can use the verified library as a read-only mount.
Use `dgx vllm-down` or `dgx sglang-down` on node 1 to stop the corresponding
managed deployment across the cluster.

## Mac access

Build on the Mac from the same checkout, and put `dgx` on your `PATH`.

```sh
CGO_ENABLED=0 go build -o dgx ./cmd/dgx
mkdir -p "$HOME/.local/bin"
install -m 0755 dgx "$HOME/.local/bin/dgx"
export PATH="$HOME/.local/bin:$PATH"
```

Use a management hostname or SSH alias for node 1. The Mac client requires
key-based login and a trusted host key in `known_hosts`. To authorize your
Mac key across the cluster, run `dgx grant '<public-key-line>'` on node 1
with the full contents of the Mac's public key file. Keep the private key
on the Mac.

To reach a model already running on the head, forward its loopback port.
`close` removes the tunnel and leaves the model running.

```sh
dgx mac tunnel spark-1.local 8000 --local-port 18000
curl --fail http://127.0.0.1:18000/v1/models
dgx mac close spark-1.local 8000
```

`launch`, `tune`, and `stop` run the head's DGX binary through
`$HOME/.local/bin/dgx`. If you installed DGX at `/usr/local/bin/dgx`, create
a symlink to it on node 1 as the Spark user. Then run the launch command
from your Mac.

```sh
# On node 1, if ~/.local/bin/dgx does not exist
mkdir -p "$HOME/.local/bin"
ln -s /usr/local/bin/dgx "$HOME/.local/bin/dgx"
```

```sh
# On the Mac, after setup-vllm on node 1
dgx mac launch spark-1.local Qwen/Qwen2.5-7B-Instruct --local-port 18000
```

`launch` opens the tunnel, starts a loopback-bound server on node 1, and
accepts the deployment after the expected model answers through the tunnel.
When finished, `dgx mac stop spark-1.local` shuts down the managed deployment
and closes its tunnel. For SGLang, pass `--engine sglang` to both commands.
Match `--remote-port` on both if you change it from 8000.

To compare serving settings, give `dgx mac tune` a JSON object with at least
two named configurations and a JSON Lines workload. For example, save these
as `candidates.json` and `workload.jsonl`, respectively.

```json
{
  "baseline": {"memory": 0.7},
  "higher-memory": {"memory": 0.8}
}
```

```jsonl
{"messages":[{"role":"user","content":"Explain how Ethernet switches learn MAC addresses."}],"max_tokens":128}
```

```sh
dgx mac tune spark-1.local Qwen/Qwen2.5-7B-Instruct \
  --candidates candidates.json --workload workload.jsonl
```

Use representative prompts and token budgets for your own measurements.
Workload lines take `messages` for chat or `prompt` for text completion.
DGX measures output tokens per second and latency, deploys the fastest
successful configuration, and saves it locally for subsequent launches
with the same head, engine, model, and server config. `launch --settings FILE`
takes a single configuration object to override the saved settings.

## Ray dashboard access

The Ray dashboard listens on port 8265 on the head's loopback interface. Use
`dgx mac tunnel spark-1.local 8265` and open the reported local address.

For network access to the dashboard, DGX can run a Caddy gateway that requires
client certificates. Before launching vLLM with Ray, set these variables on
node 1.

| Variable | Value |
| --- | --- |
| `DGX_RAY_MTLS` | `1` enables the gateway. The default is SSH access to the dashboard. |
| `DGX_RAY_MTLS_DIR` | Dedicated absolute directory, mode `0700`, containing exactly `server.crt`, `server.key`, and `client-ca.crt`. Use PEM files, with mode `0600` on the private key. |
| `DGX_RAY_MTLS_NAME` | DNS name or IP from the server certificate's subject alternative names. |
| `DGX_RAY_MTLS_LISTEN` | Gateway bind address and port, default `0.0.0.0:8443`. Bracket IPv6 addresses. |
| `DGX_RAY_CLIENT_CERT`, `DGX_RAY_CLIENT_KEY` | Local PEM paths for DGX's readiness probe. The client certificate must chain to `client-ca.crt`. Keep the key private. |

Put the server leaf first in `server.crt`, followed by any certificates needed
to reach its trust anchor. DGX uses the final certificate in that bundle as
the server trust anchor for preflight. Clients connecting to the gateway need
to trust the server certificate and present their own valid client certificate.
Keep the probe credentials outside the mounted gateway directory.

### Ray gateway certificate reload

On the head, replace `server.crt`, `server.key`, and `client-ca.crt` as needed
using atomic file replacements inside the existing `DGX_RAY_MTLS_DIR`.
Keep the directory in place so the container's bind mount sees the new files.
Check that the renewed server certificate covers `DGX_RAY_MTLS_NAME` and that
client certificates chain to the configured client CA.

Use the gateway's Docker context on the head to validate and reload the Caddy
configuration.

```sh
docker exec spark-ray-gateway caddy validate --config /dgx-caddy-config/caddy.json &&
docker exec spark-ray-gateway caddy reload --force \
  --address unix//tmp/caddy-admin.sock --config /dgx-caddy-config/caddy.json
```

A successful reload picks up the new credentials while Ray and inference keep
running.

## Benchmarks and tuning

| Command | Use it to |
| --- | --- |
| `dgx bench` | Measure TCP from the current Spark to each peer over each fabric path. |
| `dgx bench --full` | Run all-pairs tests for per-path TCP, aggregate TCP, and GPU-verified RDMA. |
| `dgx autotune` | Compare MTU candidates and apply the winner on a DGX-managed fabric. Run `dgx harden-sudo` on each node first if scoped sudo is missing. Use `bench` to measure an externally managed fabric. |
| `dgx build-nccl` | Build NCCL and nccl-tests on all nodes and validate the result. |
| `dgx test-nccl` | Validate all-reduce and compare NIC merging modes. |
| `dgx tune-nccl` | Compare NCCL algorithm and protocol settings. |
| `dgx clean-nccl --dry-run` | Preview pruning of inactive DGX-managed builds and detailed NCCL logs. |

Host tuning is available separately through the `tune-*` commands. Use
`dgx --help` for the settings each command changes. `dgx tune-inference`
configures the local Ollama service when present and prints llama.cpp
guidance. `--lan` exposes Ollama without authentication. Before changing
SSHD to key-only login with `dgx harden-sshd`, verify that each administrator
can open a new session with their key.

Before sweeping MTUs on a direct fabric, `dgx autotune` checks for
DGX-managed direct Netplan on each participating Spark. Keep the installed
DGX executable current on every node so the scoped helper can perform this
check.

## Recovery and removal

DGX records cluster state in `~/.spark-pair-state` and keeps run logs,
transaction journals, and snapshots under `~/.dgx-logs/`. For transactional
operations, DGX records undo information for tracked changes before applying
them. Failed runs attempt rollback. A run that has already been accepted
keeps its decision even if cleanup needs a retry.

- **An interrupted or incomplete run.** Re-establish management access
  to the affected nodes. Run `dgx recover <run-id>` using the account and
  node indicated by the error. Start with the coordinator for a failed
  cluster run. Keep the transaction records until recovery succeeds. The
  command retries outstanding undo steps or finishes cleanup for an accepted
  run.
- **Remove fabric configuration.** Run `dgx pair <peer...> --rollback`
  with the original management addresses, or `dgx self --rollback` for the
  current node only. This removes DGX's fabric configuration or registration
  and keeps SSH keys, scoped sudo, and host tuning in place.
- **Decommission the cluster.** Run `dgx purge` and review the confirmation
  prompt. It removes DGX-managed configuration and revokes inter-node SSH
  access after configuration cleanup. It removes the managed Ray gateway
  and its anonymous config volume. Model files, builds, images, and the
  installed executable stay in place.

Package installs and manual teardown have separate side effects from run
recovery. For example, `recover` does not uninstall packages installed by
`install-deps`. `tune-fstab` saves the original fstab before the first managed
rewrite under `~/.dgx-logs/baseline-fstab/` so `purge` can restore it.
`tune-docker` saves the original Docker daemon configuration under
`~/.dgx-logs/baseline-docker/` before the first managed rewrite. If tuning
created `daemon.json`, `purge` removes it. DGX retains the baseline until
the configuration is restored and Docker restarts successfully.

`dgx harden-sudo` uses the root-owned `/usr/local/bin/dgx` for the operator
CLI and the privileged network reset and MTU operations. It installs that
executable if needed. The passwordless sudo rule permits only those scoped
operations. `dgx purge` removes the rule.

## Environment and command help

`dgx --help` lists cluster commands and overrides, `dgx mac --help` lists
client options, and `dgx --version` prints the installed version.

| Variable | Use |
| --- | --- |
| `DGX_BASE` | First two octets for a DGX-managed fabric. Defaults to `192.168` for an unconfigured default-mode cluster. |
| `DGX_MTU_CANDIDATES`, `DGX_MTU_TRIALS` | Space-separated MTUs and forward trials per candidate. Default `1500 9000` and `2`. |
| `DGX_NCCL_REF`, `DGX_NCCL_TESTS_REF` | Override the source refs for NCCL builds. A subsequent build can reuse recorded refs. |
| `DGX_VLLM_IMAGE`, `DGX_SGLANG_IMAGE` | Override the respective container image. See `dgx --help` for the current defaults. |
| `DGX_VLLM_MODELS` | Host model cache path for both serving engines. Default `~/.cache/huggingface`. |
| `DGX_STARTUP_TIMEOUT` | Time allowed for serving startup in seconds. Default `900`. |
| `DGX_MAC_API_KEY` | Bearer token used by Mac launch and tuning requests when the serving API requires it. |
| `DGX_DEBUG=1` | Enable redacted execution tracing on stderr. |

## Development

Run from the directory containing `go.mod`.

```sh
go build ./...
go test ./...
go vet ./...
golangci-lint run ./...
govulncheck ./...
gofmt -l .
```

On Linux ARM64, run the build and tests with both `CGO_ENABLED=0` and
`CGO_ENABLED=1` to exercise the two GPU providers. The optional
[virtual pairing test](internal/equiv/pairing_test.go) covers all three
fabric modes, rejected peer votes, and commit retries. With a copy of the
reference script, run it as root in a disposable privileged Linux container
started with `--network none`. The fixture requires a `dgx-test` user and
group (UID and GID 1000), OpenSSH, iproute2, iputils, sudo, Netplan, D-Bus,
and Python with PyYAML.

```sh
DGX_ORACLE=/path/to/spark-pair-setup.sh DGX_EQUIV_PAIRING=1 \
  go test ./internal/equiv -run '^TestOraclePairingDiff$' -count=1
```

Live DGX Spark hardware validation is pending.

DGX is licensed under the [Apache License 2.0](LICENSE).
