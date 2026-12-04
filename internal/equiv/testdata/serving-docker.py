#!/usr/bin/env python3
"""Keep the serving fixture's container names, ownership and running states."""

import json
import os
import re
import sys
import tarfile
from pathlib import Path


def main():
    """Apply the Docker invocation to one fixture node's container records."""
    command, *args = sys.argv[1:]
    node = os.environ.get("DGX_FIXTURE_NODE", "local")
    assert node in ("local", "peer")
    path = Path(os.environ["HOME"]) / f"{node}.json"
    containers = json.loads(path.read_text())

    if command == "image":
        assert args[0] == "inspect"
        print("sha256:" + "a" * 64)
        return
    if command == "ps":
        filters = [args[i + 1] for i, value in enumerate(args) if value == "--filter"]
        for ident, container in containers.items():
            name = container["name"]
            labels = container["labels"]
            for record in filters:
                key, value = record.split("=", 1)
                if key == "name" and not re.search(value, "/" + name):
                    break
                if key == "id" and value != ident:
                    break
                if key == "label":
                    label, _, expected = value.partition("=")
                    if labels.get(label) != expected:
                        break
            else:
                print(name if args[-1] == "{{.Names}}" else ident)
        return
    if command == "inspect":
        container = containers[args[-1]]
        output = args[1]
        if output == "{{.State.Running}}":
            print(str(container["running"]).lower())
        elif output == "{{.Name}}":
            print("/" + container["name"])
        else:
            print(" ".join(container["labels"].get(key, "") for key in re.findall(r'Labels "([^"]+)"', output)))
        return
    if command == "exec":
        assert node == "local" and args[0] == "-i"
        if args[1:3] == ["-e", "SPARK_PROBE_SERVICE=vllm"]:
            assert args[3] in containers and args[4:7] == ["python3", "-I", "-c"]
            os.environ["SPARK_PROBE_SERVICE"] = "vllm"
            os.execvp("python3", args[4:])
        assert args[2:] == ["/run/dgx-serving-probe", "_serving-probe"]
        probe = containers[args[1]]["probe"]
        os.execv(probe, [probe, "_serving-probe"])
    if command in ("run", "create"):
        name = args[args.index("--name") + 1]
        assert name == "spark-vllm"
        labels = dict(args[i + 1].split("=", 1) for i, value in enumerate(args) if value == "--label")
        probe = next((value.removesuffix(":/run/dgx-serving-probe:ro")
                      for value in args if value.endswith(":/run/dgx-serving-probe:ro")), "")
        ident = ("e" if node == "local" else "f") * 64
        containers[ident] = {"name": name, "running": command == "run", "labels": labels, "probe": probe}
        if command == "create":
            entrypoint = args.index("--entrypoint")
            assert args[entrypoint + 1] == "/.dgx-serving-start"
            assert args[entrypoint + 3:entrypoint + 5] == ["_serving-start", "native"]
            containers[ident]["launcher_copied"] = False
        print(ident)
    elif command == "cp":
        assert args[0] == "-"
        ident, _, destination = args[1].partition(":")
        assert destination == "/" and not containers[ident]["running"]
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
            entry = archive.next()
            assert entry.name == ".dgx-serving-start" and entry.mode == 0o755
            assert archive.extractfile(entry).read(4) == b"\x7fELF"
            assert archive.next() is None
        containers[ident]["launcher_copied"] = True
    elif command == "rename":
        containers[args[0]]["name"] = args[1]
    elif command in ("start", "stop"):
        if command == "start" and "launcher_copied" in containers[args[-1]]:
            assert containers[args[-1]]["launcher_copied"]
        containers[args[-1]]["running"] = command == "start"
    elif command == "rm":
        del containers[args[-1]]
    else:
        raise ValueError(f"unexpected Docker fixture command: {command}")
    path.write_text(json.dumps(containers))


if __name__ == "__main__":
    main()
