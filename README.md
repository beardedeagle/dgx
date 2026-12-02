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
and `ibdev2netdev` parsing, `doctor`, `check`, and the pure layers behind
the remaining commands (host-tuning contents, NCCL routing and
verification, SSH transport). Commands without an implementation yet print
a "not yet implemented" diagnostic naming the area that owns them.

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
