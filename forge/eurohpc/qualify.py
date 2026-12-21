"""MN5 qualification ladder helpers (run inside the acc_debug job rendered by
``eurohpc.launch`` with ``kind: "qualify"``).

    synth      synthetic shard dataset (no corpus bytes) for the smoke/resume rungs
    allreduce  NCCL all-reduce bandwidth/correctness across every rank of the job
    report     combine the rungs into ``ilaria-mn5-qualification-v1`` (PASS/FAIL)

The receipt is evidence for the production launch gate: it binds the node
count, GPUs per node, container image, the SHA-256 of every launch-pinned code
file and the training shape (preset, flags, DDP graph split/buckets/reduction,
accumulation) that were qualified. The smoke and resume rungs run the production
DDP flags at accumulation >= 2; the parity rung compares the step-0 loss and
gradient norm with the same global batch without graph cuts and on one GPU, and
the resume rung compares the resumed trajectory with an uninterrupted run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_FORGE = str(Path(__file__).resolve().parents[1])
if _FORGE not in sys.path:
    sys.path.insert(0, _FORGE)

from atomic_io import atomic_binary_writer  # noqa: E402

QUALIFICATION_FORMAT = "ilaria-mn5-qualification-v1"
ALLREDUCE_FORMAT = "ilaria-mn5-allreduce-v1"
SYNTH_TOKENIZER = b'{"fixture":"synthetic-qualification-only","promotable":false}\n'


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_binary_writer(path) as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True).encode("utf-8") + b"\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------ synthetic data

def synth(out: str, *, shards: int = 4, tokens_per_shard: int = 4_000_000, val_tokens: int = 1_000_000,
          vocab: int = 65536, eos: int = 0, seed: int = 0, doc_tokens: int = 1024) -> dict:
    """Learnable synthetic shards: documents of a noisy arithmetic progression."""
    import numpy as np

    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = root / "tokenizer.json"
    tokenizer.write_bytes(SYNTH_TOKENIZER)
    dtype, np_dtype = ("uint16", "<u2") if vocab <= 65536 else ("uint32", "<u4")
    rng = np.random.default_rng(seed)
    indexes = {}
    for split, count, sizes in (("train", shards, [tokens_per_shard] * shards), ("validation", 1, [val_tokens])):
        entries = []
        for i, size in enumerate(sizes):
            starts = rng.integers(1, vocab - 1, size=size // doc_tokens + 1)
            steps = np.arange(size) % doc_tokens
            tokens = (starts[np.arange(size) // doc_tokens] + 7 * steps) % (vocab - 1) + 1
            tokens = np.where(rng.random(size) < 0.05, rng.integers(1, vocab, size), tokens)
            tokens[doc_tokens - 1::doc_tokens] = eos
            tokens[-1] = eos
            rel = f"{split}/{split}-{i:05d}.bin"
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            tokens.astype(np_dtype).tofile(path)
            entries.append({"path": rel, "tokens": int(size), "bytes": path.stat().st_size, "sha256": _sha256(path)})
        index = {"schema": "ilaria-shard-index-v1", "split": split, "dtype": dtype, "vocab_size": vocab,
                 "eos_id": eos, "tokenizer_sha256": _sha256(tokenizer), "tokenizer_freeze_sha256": None,
                 "dataset_manifest_sha256": None, "total_tokens": int(sum(sizes)), "shards": entries}
        _write_json(root / f"{split}.shards.json", index)
        indexes[split] = str(root / f"{split}.shards.json")
    return {"format": "ilaria-mn5-synthetic-v1", "indexes": indexes, "promotable": False}


# ------------------------------------------------------------------ all-reduce

def bus_bandwidth(nbytes: int, seconds: float, world: int, op: str = "all_reduce") -> tuple[float, float]:
    """(algbw, busbw) in GB/s using the nccl-tests convention.

    - ``all_reduce``:     ``busbw = algbw * 2 * (n - 1) / n``
    - ``all_gather``:     ``busbw = algbw * (n - 1) / n`` (where ``nbytes`` is total gathered size)
    - ``reduce_scatter``: ``busbw = algbw * (n - 1) / n`` (where ``nbytes`` is total input size)
    """
    if op not in ("all_reduce", "all_gather", "reduce_scatter"):
        raise ValueError(f"unsupported collective op: {op!r}")
    algbw = nbytes / max(seconds, 1e-12) / 1e9
    if world <= 1:
        return algbw, algbw
    factor = (2 * (world - 1) / world) if op == "all_reduce" else ((world - 1) / world)
    return algbw, algbw * factor


def _bench_collective(op: str, sizes_mb, *, iters: int, warmup: int, world: int, rank: int,
                      device: str, cuda: bool) -> tuple[bool, list[dict]]:
    import torch
    import torch.distributed as dist

    if op == "all_reduce":
        probe = torch.full((1024,), float(rank + 1), device=device)
        dist.all_reduce(probe)
        correct = bool(torch.all(probe == world * (world + 1) / 2).item())
    elif op == "all_gather":
        shard = torch.full((256,), float(rank + 1), device=device)
        full = torch.empty((256 * world,), dtype=torch.float32, device=device)
        dist.all_gather_into_tensor(full, shard)
        expected = torch.arange(1, world + 1, dtype=torch.float32, device=device).repeat_interleave(256)
        correct = bool(torch.equal(full, expected))
    elif op == "reduce_scatter":
        full = torch.arange(1, world + 1, dtype=torch.float32, device=device).repeat_interleave(256)
        shard = torch.empty((256,), dtype=torch.float32, device=device)
        dist.reduce_scatter_tensor(shard, full)
        correct = bool(torch.all(shard == float((rank + 1) * world)).item())
    else:
        raise ValueError(f"unsupported collective op: {op!r}")

    results = []
    for size in sizes_mb:
        if op == "all_reduce":
            numel = max(1, int(size * (1 << 20)) // 4)
            tensor = torch.ones(numel, dtype=torch.float32, device=device)
            nbytes = numel * 4

            def _run():
                dist.all_reduce(tensor)
        elif op == "all_gather":
            chunk = max(1, (int(size * (1 << 20)) // 4) // world)
            shard_in = torch.ones(chunk, dtype=torch.float32, device=device)
            full_out = torch.empty(chunk * world, dtype=torch.float32, device=device)
            nbytes = chunk * world * 4

            def _run():
                dist.all_gather_into_tensor(full_out, shard_in)
        else:
            chunk = max(1, (int(size * (1 << 20)) // 4) // world)
            full_in = torch.ones(chunk * world, dtype=torch.float32, device=device)
            shard_out = torch.empty(chunk, dtype=torch.float32, device=device)
            nbytes = chunk * world * 4

            def _run():
                dist.reduce_scatter_tensor(shard_out, full_in)

        for _ in range(warmup):
            _run()
        if cuda:
            torch.cuda.synchronize()
        dist.barrier()
        start = time.perf_counter()
        for _ in range(iters):
            _run()
        if cuda:
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / iters
        slowest = torch.tensor([elapsed], dtype=torch.float64, device=device)
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
        algbw, busbw = bus_bandwidth(nbytes, float(slowest.item()), world, op=op)
        results.append({"bytes": nbytes, "seconds": float(slowest.item()),
                        "algbw_gbps": round(algbw, 3), "busbw_gbps": round(busbw, 3)})
    return correct, results


def _fallback_slurm_distributed_env() -> tuple[int, int, int]:
    try:
        world = int(os.environ["SLURM_NTASKS"])
        rank = int(os.environ["SLURM_PROCID"])
        local_rank = int(os.environ.get("SLURM_LOCALID", "0"))
    except (KeyError, ValueError) as exc:
        raise RuntimeError("Slurm distributed mode requires integer SLURM_NTASKS and SLURM_PROCID") from exc
    return world, rank, local_rank


def _fallback_distributed_env() -> tuple[int, int, int]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return world, rank, local_rank


def allreduce(out: str, *, sizes_mb=(1, 8, 64, 256, 1024), iters: int = 20, warmup: int = 5,
              dist_env: str = "slurm", collectives: tuple[str, ...] = ("all_reduce",)) -> dict | None:
    import torch
    import torch.distributed as dist
    try:
        from train_ilaria import distributed_env, slurm_distributed_env
    except ImportError:
        distributed_env, slurm_distributed_env = _fallback_distributed_env, _fallback_slurm_distributed_env

    ops = tuple(dict.fromkeys(collectives))
    if "all_reduce" not in ops:
        ops = ("all_reduce", *ops)
    for op in ops:
        if op not in ("all_reduce", "all_gather", "reduce_scatter"):
            raise ValueError(f"unsupported collective: {op!r}")

    if dist_env == "slurm":
        world, rank, local_rank = slurm_distributed_env()
        os.environ.update(WORLD_SIZE=str(world), RANK=str(rank), LOCAL_RANK=str(local_rank))
    else:
        world, rank, local_rank = distributed_env()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local_rank if local_rank < torch.cuda.device_count() else 0)
    backend = "nccl" if cuda and os.name != "nt" else "gloo"
    dist.init_process_group(backend)
    device = "cuda" if cuda else "cpu"
    per_op: dict[str, dict] = {}
    try:
        for op in ops:
            ok, rows = _bench_collective(op, sizes_mb, iters=iters, warmup=warmup,
                                         world=world, rank=rank, device=device, cuda=cuda)
            per_op[op] = {"correct": ok, "results": rows,
                          "max_busbw_gbps": max((r["busbw_gbps"] for r in rows), default=0.0)}
    finally:
        dist.destroy_process_group()
    if rank != 0:
        return None
    nodes = int(os.environ.get("SLURM_NNODES", os.environ.get("SLURM_JOB_NUM_NODES", "1")))
    ar = per_op["all_reduce"]
    record = {"format": ALLREDUCE_FORMAT, "created_utc": _now(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "backend": backend, "world_size": world,
              "nodes": nodes, "correct": all(v["correct"] for v in per_op.values()),
              "results": ar["results"], "max_busbw_gbps": ar["max_busbw_gbps"]}
    if len(per_op) > 1:
        record["collectives"] = per_op
        if "all_gather" in per_op:
            record["all_gather_max_busbw_gbps"] = per_op["all_gather"]["max_busbw_gbps"]
        if "reduce_scatter" in per_op:
            record["reduce_scatter_max_busbw_gbps"] = per_op["reduce_scatter"]["max_busbw_gbps"]
    _write_json(Path(out), record)
    return record


# ------------------------------------------------------------------ report

_THROUGHPUT = re.compile(r"\|\s*([\d,]+) tok/s/gpu \| MFU (n/a|[\d.]+%)")


def parse_throughput(log_text: str) -> dict | None:
    matches = _THROUGHPUT.findall(log_text)
    if not matches:
        return None
    rate, mfu = matches[-1]
    return {"tokens_per_second_per_gpu": int(rate.replace(",", "")),
            "mfu": None if mfu == "n/a" else float(mfu.rstrip("%")) / 100}


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_STEP = re.compile(r"^step +(\d+) \| loss ([-+\d.eEnaif]+) \| lr \S+ \| gn ([-+\d.eEnaif]+) \|", re.M)
PARITY_STEPS = (0, 5, 10)
PARITY_LOSS_RTOL = 1e-3       # step-0 loss within 0.1% of the references (REPORT 12.1 safety rule)
PARITY_GN_RTOL = 0.02         # step-0 gradient norm within 2%
PARITY_LATER_LOSS_RTOL = 1e-2  # steps 5 and 10: the trajectories may drift by bf16 rounding only
# Resume rung (both legs --deterministic): every logged step before the pause must match exactly, the first
# logged step after it within RESUME_LOSS_RTOL (a lost optimizer/data/RNG state shows up there at once).
# Later steps only need to stay on the trajectory: a compiled deterministic resume is not bitwise (REPORT
# section 6, max |d| 3e-3 after 2,500 steps), and early training amplifies any difference; without
# --deterministic two uninterrupted runs already drifted 1.3% apart by step 35 (job 47061405).
RESUME_LOSS_RTOL = 1e-3
RESUME_GN_RTOL = 0.02
RESUME_LATER_LOSS_RTOL = 3e-2


def parse_steps(log_text: str) -> dict[int, dict]:
    """``step N | loss L | lr .. | gn G |`` trainer lines -> {N: {loss, gn}}; the last line per step wins."""
    out = {}
    for step, loss, gn in _STEP.findall(log_text):
        try:
            out[int(step)] = {"loss": float(loss), "gn": float(gn)}
        except ValueError:
            continue
    return out


def _log_steps(log_dir: Path, name: str) -> dict[int, dict]:
    path = log_dir / name
    return parse_steps(path.read_text(encoding="utf-8", errors="replace")) if path.is_file() else {}


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


def check_parity(log_dir: Path) -> dict:
    """Production DDP path vs the same global batch without graph cuts and on one GPU.

    All three runs read the same global samples per optimizer step and start from the same
    initialization, so the step-0 loss and the (all-reduced) gradient norm must agree; the
    wrong-gradient defect of REPORT 12.3 showed up as a 25x larger step-0 norm."""
    runs = {"production": _log_steps(log_dir, "qualification-smoke.log"),
            "unsplit": _log_steps(log_dir, "qualification-ref-unsplit.log"),
            "one_gpu": _log_steps(log_dir, "qualification-ref-1gpu.log")}
    failures, table = [], {}
    for name, steps in runs.items():
        missing = [s for s in PARITY_STEPS if s not in steps]
        if missing:
            failures.append(f"{name}: no trainer log line for steps {missing}")
        table[name] = {str(s): steps.get(s) for s in PARITY_STEPS}
    if not failures:
        prod = runs["production"]
        for ref in ("unsplit", "one_gpu"):
            other = runs[ref]
            for step in PARITY_STEPS:
                a, b = prod[step], other[step]
                if not all(math.isfinite(v) for v in (a["loss"], a["gn"], b["loss"], b["gn"])):
                    failures.append(f"step {step}: non-finite loss or gradient norm")
                    continue
                loss_tol = PARITY_LOSS_RTOL if step == 0 else PARITY_LATER_LOSS_RTOL
                if _rel(a["loss"], b["loss"]) > loss_tol:
                    failures.append(f"step {step} loss {a['loss']} vs {ref} {b['loss']} (> {loss_tol:.1%})")
                if step == 0 and _rel(a["gn"], b["gn"]) > PARITY_GN_RTOL:
                    failures.append(f"step 0 gradient norm {a['gn']} vs {ref} {b['gn']} (> {PARITY_GN_RTOL:.0%})")
    return {"passed": not failures, "failures": failures, "steps": table,
            "tolerances": {"step0_loss": PARITY_LOSS_RTOL, "step0_gn": PARITY_GN_RTOL,
                           "later_loss": PARITY_LATER_LOSS_RTOL}}


def check_resume(qdir: Path, log_dir: Path | None = None) -> dict:
    paused = _read(qdir / "resume-paused.state.json")
    final = _read(qdir / "resume" / "run.state.json")
    reference = _read(qdir / "resume-ref" / "run.state.json")
    publication = _read(qdir / "resume" / "checkpoint.publish.json")
    failures = []
    if not paused or paused.get("status") != "PAUSED_SIGNAL":
        failures.append("signal did not produce a PAUSED_SIGNAL checkpoint")
    if not final or final.get("status") != "DONE":
        failures.append("auto-resumed run did not finish")
    elif paused and not 0 < paused.get("step", 0) < final.get("step", 0):
        failures.append("paused step is not strictly before the final step")
    checkpoint = qdir / "resume" / "checkpoint.pt"
    if not publication or not checkpoint.is_file() or publication.get("checkpoint", {}).get("sha256") != _sha256(checkpoint):
        failures.append("final checkpoint does not match its publication record")
    # Exactness: the resumed trajectory must be the uninterrupted one (same tokens, same losses).
    compared = []
    if not reference or reference.get("status") != "DONE":
        failures.append("uninterrupted reference run did not finish")
    elif final:
        for key in ("step", "tokens_seen"):
            if final.get(key) != reference.get(key):
                failures.append(f"resumed {key} {final.get(key)} != uninterrupted {reference.get(key)}")
    if log_dir is None:
        failures.append("no trainer logs to compare the resumed and uninterrupted trajectories")
    elif paused and reference:
        resumed = _log_steps(log_dir, "qualification-resume.log")
        uninterrupted = _log_steps(log_dir, "qualification-resume-ref.log")
        pause = paused.get("step", 0)
        before = sorted(s for s in uninterrupted if s < pause and s in resumed)
        after = sorted(s for s in uninterrupted if s >= pause and s in resumed)
        # The premise: deterministic legs share every state up to the pause, so any later gap is the resume's.
        if not before:
            failures.append("no logged step before the pause to show that the two legs ran identically")
        for step in before:
            if resumed[step] != uninterrupted[step]:
                failures.append(f"step {step} before the pause: {resumed[step]} != uninterrupted "
                                f"{uninterrupted[step]} (deterministic legs differ; the resume cannot be isolated)")
        if not after:
            failures.append("no logged step after the pause to compare with the uninterrupted run")
        for i, step in enumerate(after):
            a, b = resumed[step], uninterrupted[step]
            compared.append({"step": step, "resumed_loss": a["loss"], "reference_loss": b["loss"],
                             "resumed_gn": a["gn"], "reference_gn": b["gn"]})
            if not all(math.isfinite(v) for v in (a["loss"], a["gn"], b["loss"], b["gn"])):
                failures.append(f"step {step}: non-finite loss or gradient norm after the resume")
                continue
            loss_tol = RESUME_LOSS_RTOL if i == 0 else RESUME_LATER_LOSS_RTOL
            if _rel(a["loss"], b["loss"]) > loss_tol:
                failures.append(f"step {step}: resumed loss {a['loss']} != uninterrupted {b['loss']} "
                                f"(> {loss_tol:g} rel)")
            if i == 0 and _rel(a["gn"], b["gn"]) > RESUME_GN_RTOL:
                failures.append(f"step {step}: resumed gradient norm {a['gn']} != uninterrupted {b['gn']} "
                                f"(> {RESUME_GN_RTOL:.0%})")
    return {"passed": not failures, "failures": failures,
            "paused_step": (paused or {}).get("step"), "final_step": (final or {}).get("step"),
            "reference_compared": bool(compared) and not failures, "compared_steps": compared,
            "tolerances": {"before_pause": "exact", "first_after_loss": RESUME_LOSS_RTOL,
                           "first_after_gn": RESUME_GN_RTOL, "later_loss": RESUME_LATER_LOSS_RTOL}}


def code_sha256(code_dir: Path) -> dict:
    """SHA-256 of every launch-pinned forge file (``eurohpc.launch.REQUIRED_CODE``) as qualified."""
    from eurohpc.launch import REQUIRED_CODE

    return {name: (_sha256(code_dir / name) if (code_dir / name).is_file() else None) for name in REQUIRED_CODE}


MAX_RUNG_ARTIFACT_AGE_SECONDS = 86400


def _check_artifact_freshness(artifact: dict | None, *, started_utc: str | None,
                              slurm_job_id: str | None, now_utc: str) -> list[str]:
    if not artifact:
        return ["missing"]
    issues: list[str] = []
    created = artifact.get("created_utc")
    if started_utc is not None:
        if not isinstance(created, str) or not created:
            issues.append("missing_created_utc")
        elif created < started_utc:
            issues.append(f"stale_before_ladder_start:{created}<{started_utc}")
    elif isinstance(created, str) and created:
        try:
            t_art = datetime.strptime(created, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            t_now = datetime.strptime(now_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if (t_now - t_art).total_seconds() > MAX_RUNG_ARTIFACT_AGE_SECONDS:
                issues.append(f"stale_artifact_older_than_24h:{created}")
        except ValueError:
            issues.append(f"invalid_created_utc:{created!r}")
    art_job = artifact.get("slurm_job_id")
    if slurm_job_id:
        if art_job != slurm_job_id:
            issues.append(f"slurm_job_id_mismatch:{art_job!r}!={slurm_job_id!r}")
    return issues


def report(qdir: str, config_path: str, out: str, *, started_utc: str | None = None) -> dict:
    from eurohpc.contract import loads
    from eurohpc.launch import qualified_training_shape, qualify_accum

    q = Path(qdir)
    config = loads(Path(config_path).read_bytes())
    s, sw, p = config["scheduler"], config["software"], config["paths"]
    log_dir = Path(p["log_dir"])
    now_utc = _now()
    cur_job_id = os.environ.get("SLURM_JOB_ID")
    rungs, failures = {}, []
    preflight = _read(q / "mn5-preflight.json")
    pf_fresh_issues = _check_artifact_freshness(preflight, started_utc=started_utc,
                                                slurm_job_id=cur_job_id, now_utc=now_utc)
    pf_blockers = list((preflight or {}).get("blockers", ["missing"])) + [i for i in pf_fresh_issues if i != "missing"]
    rungs["preflight"] = {"passed": bool(preflight and preflight.get("ready") and not pf_fresh_issues),
                          "blockers": pf_blockers,
                          "internet_reachable": (preflight or {}).get("internet_reachable")}
    smoke_state = _read(q / "smoke" / "run.state.json")
    log = log_dir / "qualification-smoke.log"
    throughput = parse_throughput(log.read_text(encoding="utf-8", errors="replace")) if log.is_file() else None
    rungs["smoke"] = {"passed": bool(smoke_state and smoke_state.get("status") == "DONE"),
                      **(throughput or {"tokens_per_second_per_gpu": None, "mfu": None})}
    rungs["parity"] = check_parity(log_dir)
    ar = _read(q / "allreduce.json")
    ar_fresh_issues = _check_artifact_freshness(ar, started_utc=started_utc,
                                                slurm_job_id=cur_job_id, now_utc=now_utc)
    ar_ok = bool(ar and not ar_fresh_issues and ar.get("correct") and ar.get("nodes", 0) >= 2
                 and ar.get("world_size") == ar.get("nodes", 0) * s["gpus_per_node"])
    rungs["allreduce"] = {"passed": ar_ok,
                          "max_busbw_gbps": (ar or {}).get("max_busbw_gbps"),
                          "nodes": (ar or {}).get("nodes"), "world_size": (ar or {}).get("world_size"),
                          **({"failures": ar_fresh_issues} if ar_fresh_issues else {})}
    if not cur_job_id and preflight and ar:
        pf_j, ar_j = preflight.get("slurm_job_id"), ar.get("slurm_job_id")
        if pf_j and ar_j and pf_j != ar_j:
            rungs["preflight"]["passed"] = False
            rungs["allreduce"]["passed"] = False
    rungs["resume"] = check_resume(q, log_dir)
    for name, rung in rungs.items():
        if not rung["passed"]:
            failures.append(name)
    code = code_sha256(Path(p["code_dir"]))
    image = Path(sw["image"])
    record = {"format": QUALIFICATION_FORMAT, "created_utc": now_utc,
              "started_utc": started_utc,
              "status": "PASS" if not failures else "FAIL", "failed_rungs": failures,
              "nodes": (ar or {}).get("nodes"), "gpus_per_node": s["gpus_per_node"],
              "image_sha256": _sha256(image) if image.is_file() else None,
              "trainer_sha256": code.get("train_ilaria.py"), "code_sha256": code,
              "training": qualified_training_shape(config, accum=qualify_accum(config)),
              "slurm_job_id": cur_job_id,
              "smoke": rungs["smoke"], "parity": rungs["parity"], "allreduce": rungs["allreduce"],
              "resume": rungs["resume"], "preflight": rungs["preflight"], "promotable": False,
              "allocation_authorized": False}
    _write_json(Path(out), record)
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    sy = sub.add_parser("synth")
    sy.add_argument("--out", required=True)
    sy.add_argument("--shards", type=int, default=4)
    sy.add_argument("--tokens-per-shard", type=int, default=4_000_000)
    sy.add_argument("--val-tokens", type=int, default=1_000_000)
    sy.add_argument("--vocab", type=int, default=65536)
    sy.add_argument("--ctx", type=int, default=2048, help="documents are sized to several contexts")
    sy.add_argument("--seed", type=int, default=0)
    ar = sub.add_parser("allreduce")
    ar.add_argument("--out", required=True)
    ar.add_argument("--sizes-mb", default="1,8,64,256,1024")
    ar.add_argument("--iters", type=int, default=20)
    ar.add_argument("--warmup", type=int, default=5)
    ar.add_argument("--collectives", default="all_reduce",
                    help="comma-separated subset of all_reduce,all_gather,reduce_scatter")
    ar.add_argument("--dist-env", choices=["slurm", "torchrun"], default="slurm")
    rp = sub.add_parser("report")
    rp.add_argument("--dir", required=True)
    rp.add_argument("--config", required=True)
    rp.add_argument("--out", required=True)
    rp.add_argument("--started-utc", default=None, help="ISO-8601 UTC timestamp recorded before rung Q0")
    args = parser.parse_args(argv)
    if args.command == "synth":
        print(json.dumps(synth(args.out, shards=args.shards, tokens_per_shard=args.tokens_per_shard,
                               val_tokens=args.val_tokens, vocab=args.vocab, seed=args.seed,
                               doc_tokens=max(64, 4 * args.ctx))))
        return 0
    if args.command == "allreduce":
        sizes = tuple(float(v) for v in args.sizes_mb.split(","))
        collectives = tuple(v.strip() for v in args.collectives.split(",") if v.strip())
        result = allreduce(args.out, sizes_mb=sizes, iters=args.iters, warmup=args.warmup,
                           dist_env=args.dist_env, collectives=collectives)
        if result is not None:
            print(json.dumps(result))
        return 0
    record = report(args.dir, args.config, args.out, started_utc=args.started_utc)
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0 if record["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
