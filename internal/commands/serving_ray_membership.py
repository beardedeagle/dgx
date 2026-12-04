"""Wait for the serving image's Ray SDK to see all live ranks."""

import sys
import time

import ray

expected = int(sys.argv[1])
while True:
    try:
        if not ray.is_initialized():
            ray.init(address="127.0.0.1:6379")
        if sum(bool(node["Alive"]) for node in ray.nodes()) == expected:
            break
    except Exception:  # noqa: BLE001 - Ray startup failures vary by SDK version.
        time.sleep(1)
        continue
    time.sleep(1)
