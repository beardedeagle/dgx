# dgx

Single-binary CLI for configuring DGX Spark clusters over QSFP, written in
Go. It replaces the `spark-pair-setup.sh` and `spark-mac` shell/Python
tools with one statically linked binary covering the same command surface:
fabric setup (switched, direct mesh, and existing-fabric registration),
host tuning, NCCL workflows, serving setup, and the Mac client commands.

State is recorded in `~/.spark-pair-state`; transaction logs and recovery
snapshots live under `~/.spark-pair-logs/`. Failed transactions attempt to
restore tracked configuration; incomplete recovery retains its snapshots.
Retry with `_rollback-local <run-id>` (see `dgx --help`).

## Current state

Implemented: dispatch, help/version, state publishing with checksum
validation, the transaction journal with `_rollback-local` recovery, netplan
and `ibdev2netdev` parsing, `doctor`, `check`, host tuning, `install-deps`,
`bench`/`autotune`, the NCCL workflow, serving setup (`setup-vllm`,
`vllm-up`/`vllm-down`, `sglang-up`/`sglang-down`, `_client-serve`), the
`mac` client commands, `grant`/`purge` with peer staging over the ssh SDK,
`sync-models` (pure-Go tree stream over the ssh SDK, no rsync binary),
`tune-inference`, first-pair password prompting over /dev/tty
(keyboard-interactive auth, no ssh binary), and the transaction-context internal
commands (`_prepare-peer`, `_prepare-commit`, `_commit-local`,
`_trust-local`, `_check-pair-network`, `_register-existing`,
`_verify-existing`, `_docker-group`, `_refresh-env`). `pair`/`self` fully
validate flags, arm the transaction, and detect interfaces; live mesh
orchestration (peer bootstrap, netplan/hosts application, direct-mesh
ownership, existing-fabric registration) is still pending hardware
verification. Anything without an implementation prints a
"not yet implemented" diagnostic naming the area that owns it.

## Build and test

```sh
go -C . build -o dgx ./cmd/dgx
go test ./...
go vet ./...
gofmt -l .
```

Lint and vulnerability gates run with golangci-lint and govulncheck:

```sh
golangci-lint run ./...
govulncheck ./...
```

## Runtime

Single binary, Linux/DGX Spark only, run as a regular user with sudo
access (privileged operations go through the scoped sudo helpers). To
reproduce the original `--help` output exactly, visit `dgx --help` and
`dgx --version` and compare exit codes (0 for `--help`/`--version`, 1 for
missing or unknown commands).

State and log paths are `~/.spark-pair-state` and `~/.spark-pair-logs/` as
in the original tools; see `dgx --help` for the full command and flag
reference.
