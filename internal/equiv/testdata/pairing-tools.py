#!/usr/bin/python3
"""Supply hardware and service-manager operations to the private pair fixture."""

import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import yaml

RUNTIME = Path("/run/dgx-fixture")
RAIL = "fixture-rail"
GENERATED = (Path("/etc/netplan/40-spark-direct.yaml"), Path("/etc/netplan/40-cx7.yaml"))
UNIT = re.compile(r"spark-(?:pair-mesh|mesh-probe)-[a-f0-9]{32}\.(?:service|timer)")


def run(*args):
    return subprocess.run(args, check=True)


def netplan(args):
    real = Path("/usr/share/netplan/dgx-fixture-netplan")
    if args != ["apply"]:
        os.execv(real, [str(real), *args])
    run(str(real), "generate")
    configs = [path for path in GENERATED if path.is_file()]
    if len(configs) > 1:
        raise ValueError("unexpected mixed pairing Netplan files")
    network = yaml.safe_load(configs[0].read_text()) if configs else {}
    ports = network.get("network", {}).get("ethernets", {})
    if set(ports) - {RAIL}:
        raise ValueError("unexpected fixture Netplan interface")
    run("ip", "-4", "addr", "flush", "dev", RAIL)
    rail = ports.get(RAIL, {})
    run("ip", "link", "set", "dev", RAIL, "mtu", str(rail.get("mtu", 1500)))
    for address in rail.get("addresses", []):
        run("ip", "addr", "add", str(address), "dev", RAIL)


def unit_file(name):
    if not UNIT.fullmatch(name):
        raise ValueError(f"unexpected fixture unit {name!r}")
    return RUNTIME / name


def systemctl(args):
    args = [argument for argument in args if argument != "--no-ask-password"]
    if args == ["daemon-reload"]:
        return 0
    action, *options, unit = args
    file = unit_file(unit)
    if action == "show" and options == ["-p", "LoadState", "--value"]:
        print("loaded" if file.exists() else "not-found")
    elif action == "enable" and options == ["--now"] and unit.endswith(".timer"):
        if not (Path("/etc/systemd/system") / unit).is_file():
            return 1
        file.touch()
    elif action == "disable" and options == ["--now"] and unit.endswith(".timer"):
        file.unlink(missing_ok=True)
    elif action == "is-active" and options == ["--quiet"]:
        return 0 if file.exists() else 3
    elif action == "stop" and not options and unit.endswith(".service"):
        try:
            os.kill(int(file.read_text()), signal.SIGTERM)
        except ProcessLookupError:
            pass
        file.unlink()
    else:
        raise ValueError(f"unexpected fixture systemctl operation {args!r}")
    return 0


def start_probe(args):
    separator = args.index("--")
    options, command = args[:separator], args[separator + 1 :]
    values = dict(
        option[2:].split("=", 1)
        for option in options
        if option.startswith("--") and "=" in option
    )
    file = unit_file(values["unit"] + ".service")
    if values["uid"] != "1000" or values["gid"] != "1000":
        raise ValueError("expected the discovery worker to run as the fixture user")
    with file.with_suffix(".log").open("wb") as output:
        probe = subprocess.Popen(
            [
                "setpriv",
                "--reuid=1000",
                "--regid=1000",
                "--clear-groups",
                "--no-new-privs",
                "--bounding-set=-all,+net_raw",
                "--inh-caps=-all,+net_raw",
                "--ambient-caps=-all,+net_raw",
                "--",
                *command,
            ],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=output,
            start_new_session=True,
        )
    file.write_text(str(probe.pid))


def peer_command():
    command = os.environ["SSH_ORIGINAL_COMMAND"]
    if "_commit-local" in command and (RUNTIME / "reject-commit").exists():
        print("Fixture peer unavailable for commit", file=sys.stderr)
        return 1
    if "_prepare-commit" in command and (RUNTIME / "reject-vote").exists():
        home = Path.home()
        (home / "rejected-vote-state").write_bytes(
            (home / ".spark-pair-state").read_bytes()
        )
        print("Fixture peer rejected its prepare vote", file=sys.stderr)
        return 1
    os.execv("/bin/bash", ["bash", "-c", command])


if __name__ == "__main__":
    tool = Path(sys.argv[0]).name
    if tool == "ibdev2netdev":
        print(f"mlx5_0 port 1 ==> {RAIL} (Up)")
    elif tool in {"netplan", "netplan.script"}:
        netplan(sys.argv[1:])
    elif tool == "systemctl":
        sys.exit(systemctl(sys.argv[1:]))
    elif tool == "systemd-run":
        start_probe(sys.argv[1:])
    elif tool == "peer-command":
        sys.exit(peer_command())
    else:
        sys.exit(f"unexpected fixture tool {tool!r}")
