"""Fail-closed CUDA hardware probe for serious IMC training launches."""
from __future__ import annotations

import argparse
import json

import torch

GPU_PREFLIGHT_FORMAT = "imc-gpu-preflight-v1"


def probe_torch_cuda() -> dict:
    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            major, minor = torch.cuda.get_device_capability(index)
            devices.append(
                {
                    "index": index,
                    "name": props.name,
                    "total_memory_bytes": int(props.total_memory),
                    "compute_capability": [int(major), int(minor)],
                    "bf16_native": int(major) >= 8,
                }
            )
    hip_runtime = getattr(torch.version, "hip", None)
    cuda_runtime = (
        str(torch.version.cuda)
        if torch.version.cuda
        else (f"rocm-{hip_runtime}" if hip_runtime else None)
    )
    return {
        "format": GPU_PREFLIGHT_FORMAT,
        "torch_version": str(torch.__version__),
        "cuda_runtime": cuda_runtime,
        "hip_runtime": str(hip_runtime) if hip_runtime else None,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": len(devices),
        "devices": devices,
    }


def _nvidia_smi(fields: str, run=None) -> list[list[str]] | None:
    """Query nvidia-smi CSV; None when unavailable (never raises)."""
    import subprocess

    run = run or subprocess.run
    try:
        result = run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                     capture_output=True, text=True, timeout=30, check=False)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return [[cell.strip() for cell in line.split(",")] for line in result.stdout.splitlines() if line.strip()]


def probe_infiniband(sys_root: str = "/sys/class/infiniband") -> list[dict]:
    """InfiniBand HCAs and port state/rate from sysfs (Linux); empty elsewhere."""
    import os

    devices = []
    if not os.path.isdir(sys_root):
        return devices
    for name in sorted(os.listdir(sys_root)):
        ports_dir = os.path.join(sys_root, name, "ports")
        ports = []
        if os.path.isdir(ports_dir):
            for port in sorted(os.listdir(ports_dir)):
                record = {"port": port}
                for field in ("state", "rate", "phys_state", "link_layer"):
                    try:
                        with open(os.path.join(ports_dir, port, field), encoding="utf-8") as stream:
                            record[field] = stream.read().strip()[:128]
                    except OSError:
                        record[field] = None
                ports.append(record)
        devices.append({"name": name, "ports": ports})
    return devices


def probe_filesystems(paths: list[str]) -> list[dict]:
    import shutil

    result = []
    for path in paths:
        try:
            usage = shutil.disk_usage(path)
            result.append({"path": path, "total_bytes": int(usage.total), "free_bytes": int(usage.free)})
        except OSError as exc:
            result.append({"path": path, "error": type(exc).__name__})
    return result


def probe_internet(targets=(("pypi.org", 443), ("huggingface.co", 443)), timeout: float = 3.0,
                   connect=None) -> dict:
    """TCP connect attempt only (no data sent). MN5 compute nodes are expected
    to have NO internet route; reachability is recorded, never required."""
    import socket

    connect = connect or socket.create_connection
    attempts = []
    for host, port in targets:
        try:
            with connect((host, port), timeout):
                attempts.append({"target": f"{host}:{port}", "reachable": True})
        except OSError as exc:
            attempts.append({"target": f"{host}:{port}", "reachable": False, "error": type(exc).__name__})
    return {"reachable": any(a["reachable"] for a in attempts), "attempts": attempts}


def probe_platform(paths: list[str] | None = None, *, internet: bool = True, run=None,
                   ib_root: str = "/sys/class/infiniband", connect=None) -> dict:
    """Driver/NCCL/IB/filesystem/internet facts complementing probe_torch_cuda."""
    import os
    import platform

    nccl = None
    try:
        if torch.cuda.is_available():
            version = torch.cuda.nccl.version()
            nccl = ".".join(str(v) for v in version) if isinstance(version, tuple) else str(version)
    except (AttributeError, RuntimeError):
        nccl = None
    smi = _nvidia_smi("index,name,uuid,memory.total,driver_version,pci.bus_id", run=run)
    driver_ver = smi[0][4] if smi and len(smi[0]) > 4 else None
    if driver_ver is None:
        try:
            with open("/sys/module/amdgpu/version", encoding="utf-8") as stream:
                driver_ver = stream.read().strip()[:64] or None
        except OSError:
            driver_ver = None
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count()
    return {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "kernel": platform.release(),
        "cpus_available": cpus,
        "nccl_version": nccl,
        "driver_version": driver_ver,
        "nvidia_smi": ([{"index": r[0], "name": r[1], "uuid": r[2], "memory_total_mib": r[3],
                         "pci_bus_id": r[5] if len(r) > 5 else None} for r in smi] if smi else None),
        "infiniband": probe_infiniband(ib_root),
        "filesystems": probe_filesystems(paths or []),
        "internet": probe_internet(connect=connect) if internet else {"reachable": None, "attempts": []},
        "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_QOS",
                                                 "SLURM_JOB_ACCOUNT", "SLURM_NODEID", "SLURM_JOB_NODELIST",
                                                 "SLURM_CPUS_ON_NODE", "SLURM_GPUS_ON_NODE", "TMPDIR")},
    }


def assess_gpu_report(
    report: dict,
    *,
    world_size: int,
    min_vram_gib: float = 24.0,
    min_compute_major: int = 7,
    require_bf16: bool = False,
    require_name_contains: str = "",
) -> dict:
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if not isinstance(min_vram_gib, (int, float)) or min_vram_gib <= 0:
        raise ValueError("min_vram_gib must be positive")
    if type(min_compute_major) is not int or min_compute_major < 1:
        raise ValueError("min_compute_major must be a positive integer")
    if type(require_bf16) is not bool:
        raise ValueError("require_bf16 must be boolean")
    if not isinstance(require_name_contains, str):
        raise ValueError("require_name_contains must be a string")

    blockers: list[str] = []
    devices = report.get("devices") if isinstance(report, dict) else None
    if report.get("cuda_available") is not True:
        blockers.append("cuda_unavailable")
        devices = []
    if not isinstance(devices, list):
        blockers.append("invalid_device_inventory")
        devices = []
    if len(devices) < world_size:
        blockers.append(f"gpu_count:{len(devices)}<{world_size}")

    minimum_bytes = int(float(min_vram_gib) * 1024**3)
    for device in devices[:world_size]:
        index = device.get("index", "?")
        memory = device.get("total_memory_bytes")
        if type(memory) is not int or memory < minimum_bytes:
            blockers.append(f"gpu{index}:vram_below_{min_vram_gib:g}GiB")
        capability = device.get("compute_capability")
        if (
            not isinstance(capability, list)
            or len(capability) != 2
            or type(capability[0]) is not int
            or capability[0] < min_compute_major
        ):
            blockers.append(f"gpu{index}:compute_capability_below_{min_compute_major}.0")
        if require_bf16 and device.get("bf16_native") is not True:
            blockers.append(f"gpu{index}:bf16_not_native")
        if require_name_contains:
            name = device.get("name")
            if not isinstance(name, str) or require_name_contains.casefold() not in name.casefold():
                blockers.append(f"gpu{index}:name_missing={require_name_contains}")

    return {
        **report,
        "ready": not blockers,
        "requirements": {
            "world_size": world_size,
            "min_vram_gib": float(min_vram_gib),
            "min_compute_major": min_compute_major,
            "require_bf16": require_bf16,
            "require_name_contains": require_name_contains,
        },
        "blockers": blockers,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--min-vram-gib", type=float, default=24.0)
    parser.add_argument("--min-compute-major", type=int, default=7)
    parser.add_argument("--require-bf16", action="store_true")
    parser.add_argument("--require-name-contains", default="")
    args = parser.parse_args()
    report = assess_gpu_report(
        probe_torch_cuda(),
        world_size=args.world_size,
        min_vram_gib=args.min_vram_gib,
        min_compute_major=args.min_compute_major,
        require_bf16=args.require_bf16,
        require_name_contains=args.require_name_contains,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
