"""MN5 node hardware/software receipt (``ilaria-mn5-preflight-v1``).

Run on an allocated ACC node (inside the training container, so the observed
torch/CUDA/NCCL are the ones training will use)::

    srun --ntasks-per-node=1 singularity exec --nv IMAGE \
        python -m eurohpc.preflight node --out-dir RUN/qual/preflight \
        --path /gpfs/projects/GROUP --path /gpfs/scratch/GROUP --path "$TMPDIR"
    python -m eurohpc.preflight merge --dir RUN/qual/preflight --out RUN/qual/mn5-preflight.json

The merged receipt records GPU model/memory/count, driver, CUDA runtime, NCCL,
InfiniBand ports, filesystem free space and internet reachability (expected:
none), plus ``suggested_config`` values for ``mn5.example.json`` and
``mn5.launch.example.json``. It is evidence for the launch gate, never an
allocation or authorisation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

_FORGE = str(Path(__file__).resolve().parents[1])
if _FORGE not in sys.path:  # forge modules (gpu_preflight, atomic_io) are top-level imports
    sys.path.insert(0, _FORGE)

from atomic_io import atomic_binary_writer  # noqa: E402

PREFLIGHT_FORMAT = "ilaria-mn5-preflight-v1"
MERGED_FORMAT = "ilaria-mn5-preflight-merged-v1"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def node_receipt(*, paths: list[str], expect_gpus: int, expect_name: str, min_vram_gib: float,
                 min_compute_major: int = 9, internet: bool = True, probe_cuda=None, probe_platform=None) -> dict:
    import gpu_preflight

    probe_cuda = probe_cuda or gpu_preflight.probe_torch_cuda
    probe_platform = probe_platform or gpu_preflight.probe_platform
    gpu = gpu_preflight.assess_gpu_report(
        probe_cuda(), world_size=expect_gpus, min_vram_gib=min_vram_gib, min_compute_major=min_compute_major,
        require_bf16=True, require_name_contains=expect_name)
    platform = probe_platform(paths, internet=internet)
    blockers = list(gpu["blockers"])
    if gpu.get("device_count") != expect_gpus:
        blockers.append(f"visible_gpus:{gpu.get('device_count')}!={expect_gpus}")
    warnings = []
    if platform["internet"].get("reachable"):
        warnings.append("internet reachable from the compute node (MN5 documentation says it is not)")
    if not platform["infiniband"]:
        warnings.append("no InfiniBand HCA visible in /sys/class/infiniband")
    if not platform["nccl_version"]:
        blockers.append("nccl_version_unavailable")
    for fs in platform["filesystems"]:
        if "error" in fs:
            blockers.append(f"filesystem_unreadable:{fs['path']}")
    memories = [d["total_memory_bytes"] for d in gpu.get("devices", []) if isinstance(d.get("total_memory_bytes"), int)]
    return {
        "format": PREFLIGHT_FORMAT, "created_utc": _now(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "ready": not blockers, "blockers": blockers, "warnings": warnings,
        "expected": {"gpus": expect_gpus, "name": expect_name, "min_vram_gib": min_vram_gib,
                     "min_compute_major": min_compute_major},
        "gpu": gpu, "platform": platform,
        "suggested_config": {
            "gpus_per_node": gpu.get("device_count"),
            "gpu_name": gpu["devices"][0]["name"] if gpu.get("devices") else None,
            "min_vram_gib": (math.floor(min(memories) / 1024**3) if memories else None),
            "python": platform["python"], "pytorch": gpu.get("torch_version"),
            "cuda": gpu.get("cuda_runtime"), "nccl": platform["nccl_version"],
            "driver": platform["driver_version"], "full_node_cpu_cores": platform["cpus_available"],
            "infiniband_hcas": [d["name"] for d in platform["infiniband"]],
        },
    }


def merge_receipts(receipts: list[dict], *, expected_nodes: int | None = None) -> dict:
    if not receipts:
        raise ValueError("no node preflight receipts to merge")
    blockers, nodes = [], []
    for receipt in receipts:
        if not isinstance(receipt, dict) or receipt.get("format") != PREFLIGHT_FORMAT:
            raise ValueError("unsupported node preflight receipt")
        host = receipt["platform"].get("hostname")
        nodes.append(host)
        blockers.extend(f"{host}:{b}" for b in receipt["blockers"])
    if expected_nodes is not None and len(receipts) != expected_nodes:
        blockers.append(f"node_count:{len(receipts)}!={expected_nodes}")
    if len(set(nodes)) != len(nodes):
        blockers.append("duplicate node receipts")
    suggested = receipts[0]["suggested_config"]
    for key in ("gpus_per_node", "gpu_name", "python", "pytorch", "cuda", "nccl", "driver"):
        values = {json.dumps(r["suggested_config"].get(key)) for r in receipts}
        if len(values) != 1:
            blockers.append(f"inconsistent_across_nodes:{key}")
    merged_suggested = dict(suggested)
    vram = [r["suggested_config"]["min_vram_gib"] for r in receipts
            if r["suggested_config"].get("min_vram_gib") is not None]
    merged_suggested["min_vram_gib"] = min(vram) if vram else None
    job_ids = {r.get("slurm_job_id") for r in receipts if r.get("slurm_job_id") is not None}
    if len(job_ids) > 1:
        blockers.append("inconsistent_across_nodes:slurm_job_id")
    cur_job = os.environ.get("SLURM_JOB_ID")
    if cur_job and job_ids and job_ids != {cur_job}:
        blockers.append(f"slurm_job_id_mismatch:{sorted(job_ids)}!={cur_job}")
    return {"format": MERGED_FORMAT, "created_utc": _now(),
            "slurm_job_id": cur_job or (next(iter(job_ids)) if len(job_ids) == 1 else None),
            "ready": not blockers, "blockers": blockers,
            "nodes": sorted(nodes), "node_count": len(receipts),
            "warnings": sorted({w for r in receipts for w in r["warnings"]}),
            "internet_reachable": any(r["platform"]["internet"].get("reachable") for r in receipts),
            "suggested_config": merged_suggested, "receipts": receipts}


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_binary_writer(path) as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True).encode("utf-8") + b"\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    node = sub.add_parser("node")
    node.add_argument("--out-dir", required=True)
    node.add_argument("--path", action="append", default=[], help="filesystem to record free space for")
    node.add_argument("--expect-gpus", type=int, default=4)
    node.add_argument("--expect-name", default="H100")
    node.add_argument("--min-vram-gib", type=float, default=60.0)
    node.add_argument("--min-compute-major", type=int, default=9,
                      help="CUDA compute capability major (MN5 H100: 9; MeluXina A100: 8)")
    node.add_argument("--no-internet-probe", action="store_true")
    merge = sub.add_parser("merge")
    merge.add_argument("--dir", required=True)
    merge.add_argument("--out", required=True)
    merge.add_argument("--expected-nodes", type=int)
    args = parser.parse_args(argv)
    if args.command == "node":
        receipt = node_receipt(paths=[os.path.expandvars(p) for p in args.path], expect_gpus=args.expect_gpus,
                               expect_name=args.expect_name, min_vram_gib=args.min_vram_gib,
                               min_compute_major=args.min_compute_major, internet=not args.no_internet_probe)
        name = os.environ.get("SLURM_NODEID") or receipt["platform"]["hostname"] or "node"
        target = Path(args.out_dir) / f"preflight-node{name}.json"
        _write(target, receipt)
        print(json.dumps({"receipt": str(target), "ready": receipt["ready"], "blockers": receipt["blockers"]}))
        return 0 if receipt["ready"] else 2
    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(args.dir).glob("preflight-node*.json"))]
    merged = merge_receipts(receipts, expected_nodes=args.expected_nodes)
    _write(Path(args.out), merged)
    print(json.dumps({"receipt": args.out, "ready": merged["ready"], "blockers": merged["blockers"],
                      "suggested_config": merged["suggested_config"]}, indent=2))
    return 0 if merged["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
