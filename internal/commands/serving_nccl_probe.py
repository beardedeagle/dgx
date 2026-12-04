"""Report the NCCL runtime selected by Torch and the serving engine."""

import ctypes
import hashlib
import importlib
import json
import mmap
import os
import re
import signal
import stat
import sys
from pathlib import Path

NCCL_PATH = re.compile(r"/[^,\r\t\n]+/libnccl\.so(?:\.[0-9]+)*")
BACKENDS = {
    "vllm": "vllm.distributed.device_communicators.pynccl_wrapper",
    "sglang": "sglang.srt.distributed.device_communicators.pynccl_wrapper",
}


def _mapped_identity(record):
    path = Path(record[5]).resolve(strict=True)
    major, minor = (int(part, 16) for part in record[3].split(":"))
    return path, os.makedev(major, minor), int(record[4])


def _process_maps():
    return [
        record
        for line in Path("/proc/self/maps").read_text().splitlines()
        if len(record := line.split(None, 5)) == 6
    ]


def _torch_binding(records):
    bindings = {
        _mapped_identity(record) for record in records if NCCL_PATH.fullmatch(record[5])
    }
    if len(bindings) != 1:
        raise RuntimeError("expected exactly one mapped PyTorch NCCL library")
    return bindings.pop()


def _backend_binding(records, symbol):
    address = ctypes.cast(symbol, ctypes.c_void_p).value
    for record in records:
        start, end = (int(bound, 16) for bound in record[0].split("-"))
        if start <= address < end and NCCL_PATH.fullmatch(record[5]):
            return _mapped_identity(record)
    raise RuntimeError("engine ncclGetVersion does not bind to a mapped NCCL library")


def _evidence(engine):
    backend = BACKENDS.get(engine)
    if backend is None:
        raise ValueError("unknown serving engine")
    if (
        os.environ.get("NCCL_IB_SUBNET_AWARE_ROUTING") == "0"
        or os.environ.get("NCCL_IB_DISABLE") == "1"
        or os.environ.get("NCCL_NET_PLUGIN", "none").lower() != "none"
        or os.environ.get("NCCL_NET", "IB").lower() != "ib"
    ):
        return {"mode": "custom"}

    import torch

    torch.cuda.nccl.version()
    expected = _torch_binding(_process_maps())
    library = ctypes.CDLL(importlib.import_module(backend).find_nccl_library())
    get_version = library.ncclGetVersion
    get_version.argtypes = (ctypes.POINTER(ctypes.c_int),)
    get_version.restype = ctypes.c_int
    version = ctypes.c_int()
    if get_version(ctypes.byref(version)) != 0 or version.value <= 0:
        raise RuntimeError("engine ncclGetVersion failed")
    records = _process_maps()
    engine_library = _backend_binding(records, get_version)
    if engine_library != expected or _torch_binding(records) != expected:
        raise RuntimeError("Engine and PyTorch did not load the same NCCL runtime")

    path, device, inode = expected
    if not NCCL_PATH.fullmatch(str(path)):
        raise RuntimeError("mapped NCCL library has an invalid canonical path")
    with path.open("rb") as library_file:
        info = os.fstat(library_file.fileno())
        if not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) != (
            device,
            inode,
        ):
            raise RuntimeError("mapped NCCL library changed before fingerprinting")
        with mmap.mmap(library_file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            routing = all(
                data.find(marker + b"\0") >= 0
                for marker in (
                    b"NCCL_IB_SUBNET_AWARE_ROUTING",
                    b"NCCL_IB_SUBNET_PREFIX_LEN",
                )
            )
            return {
                "mode": "ready" if routing else "older",
                "torch_path": str(path),
                "backend_path": str(engine_library[0]),
                "version": version.value,
                "sha256": hashlib.sha256(data).hexdigest(),
                "routing": routing,
            }


def _probe():
    # Torch and its native loader may print during import or initialization.
    with os.fdopen(os.dup(1), "w", encoding="utf-8", errors="strict") as reply:
        os.dup2(2, 1)
        if len(sys.argv) != 2:
            sys.exit("serving NCCL probe requires a serving engine")
        try:
            result = _evidence(sys.argv[1])
            reply.write("SPARK_NCCL\t" + json.dumps(result, ensure_ascii=False) + "\n")
        except (
            AttributeError,
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            sys.exit(f"serving NCCL probe: {error}")


def _deadline(_signum, _frame):
    raise TimeoutError("serving NCCL probe timed out")


# Keep the watchdog outside the worker so a hung native call can be killed.
worker = os.fork()
if worker == 0:
    _probe()
else:
    signal.signal(signal.SIGALRM, _deadline)
    signal.alarm(60)
    try:
        _, status = os.waitpid(worker, 0)
    except TimeoutError as error:
        os.kill(worker, signal.SIGKILL)
        os.waitpid(worker, 0)
        sys.exit(str(error))
    finally:
        signal.alarm(0)
    if os.WIFSIGNALED(status):
        sys.exit(128 + os.WTERMSIG(status))
    sys.exit(os.WEXITSTATUS(status))
