"""Gated MareNostrum 5 launch path (``ilaria-mn5-launch-v1``).

Four commands, all driven by one JSON config whose site values (account, QoS,
partition, modules, container image, GPFS paths, budget evidence) are supplied
by the owner after the first MN5 login. Any ``UNRESOLVED`` value, null budget
number, missing evidence file or failed gate keeps the launch closed.

    python -m eurohpc.launch check  --config C.json            # gate report, exit 2 if closed
    python -m eurohpc.launch render --config C.json --out J.sbatch
    python -m eurohpc.launch submit --config C.json --script J.sbatch [--dry-run]
    python -m eurohpc.launch status --jobs J1[,J2]             # one sacct read, exit 3 on a failed link

``kind: "qualify"`` renders the acc_debug qualification ladder (preflight
receipts; a 1-node synthetic smoke on the production DDP flags at accumulation
>= 2; step-0 loss/gradient-norm parity against the same global batch without
DDPOptimizer graph cuts and on one GPU; multi-node NCCL all-reduce bandwidth;
resume after a Slurm SIGTERM to the job steps, compared with an uninterrupted
reference run); its gates are config resolution + budget only, and it produces
the qualification receipt that ``kind: "train"`` requires. The receipt binds the
SHA-256 of every ``REQUIRED_CODE`` file and the training shape
(``QUALIFIED_TRAINING_KEYS`` + accumulation); the train gate compares both.

``kind: "train"`` gates: resolved config, pinned code bytes, container image
SHA-256, node preflight receipt (GPU count/model/versions), qualification
receipt, a production shard-layout dataset manifest that
``dataset_manifest.validate_shard_dataset_manifest`` rebuilds from its evidence
(the same validator the trainer runs), shard indexes / tokenizer / tokenizer
freeze file that are exactly the ones it binds, only sources the config's export
policy admits (optional ``data_policy`` = ``{export_tiers, owner_decision}``,
``dataset_manifest.resolve_export_policy``: absent means rights tiers A/B; a tier
beyond A/B needs an explicit site-scoped dataset policy authorization; an MN5
training config names the EuroHPC ``allocation`` it charges, and an allocation in
``TIER_AB_ONLY_ALLOCATIONS`` admits rights tiers A/B only, whatever the policy says),
a bound train exposure ledger, a token target of exactly one
pass of the packed shards (it must reach through the main and anneal phases and
must not exceed one pass + one step: the exposure ledger counts one pass),
independent contamination clearance bound to the same identities (its train and
validation stream digests are the shard-index content digests), for a ``wsd``
optimizer schedule (``SCHEDULE_KEYS``) a learning-rate decay that starts no
later than the optimizer step where the sampler serves the first anneal window,
and a conservative GPU-hour budget for the job chain. The job re-runs
``check --in-job`` inside the container before ``srun``. Training keeps rollback
points (``training.retention``: ``previous/`` before every save and hard-linked
``snapshots/step-N/`` every few hours), because each save replaces checkpoint.pt.

Wall time: ``#SBATCH --signal=TERM@<lead>`` (no ``B:``) makes Slurm send SIGTERM
straight to every task of the running job step <lead> seconds before the limit;
the trainer finishes its optimizer step, checkpoints and exits 0. This is the
path proven on MN5 (qualification job 47037631). The earlier ``B:USR1`` + trap
design, which forwarded SIGUSR1 to srun, never stopped the trainer there, and
SIGTERM sent to srun itself kills the step without a checkpoint; the batch shell
therefore installs no traps and never signals srun. Periodic checkpoints
(``training.checkpoint_every_minutes``, at most 30 for training) bound the work a
hard failure can lose.

Submission is the only side effect (``sbatch`` on the login node, chained with
``--dependency=afterok`` and ``--kill-on-invalid-dep=yes``): a signal pause exits 0
(job COMPLETED), so the next link auto-resumes; a real failure, a TIMEOUT (the
trainer missed the signal) or a node failure ends non-zero, so the remaining links
are cancelled instead of resuming into a broken run or burning allocation on a
hang. ``afterany`` is deliberately not used: it would restart after every failure.
After triage the operator resubmits; ``--auto-resume`` picks up the newest
published checkpoint. A failed link must reach a human: ``scheduler.notify_email``
renders ``--mail-type=END,FAIL,TIME_LIMIT`` (when MN5 delivers Slurm mail), and
``status`` is the one-shot sacct check for a login-node scrontab/cron watcher
(e.g. every 15 min: ``python -m eurohpc.launch status --jobs J1 || <alert>``).
The recipe is one link sized to the run (54 h for Genesis-1B: 48 h of compute plus
verification and compile); a second link is rendered only when measured throughput
needs it. Nothing here runs as root or changes site settings.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path, PurePosixPath

_FORGE = str(Path(__file__).resolve().parents[1])
if _FORGE not in sys.path:
    sys.path.insert(0, _FORGE)

from eurohpc.contract import exact, identity, integer, loads, posix_path, sha, token, utc  # noqa: E402

LAUNCH_FORMAT = "ilaria-mn5-launch-v1"
QUALIFICATION_FORMAT = "ilaria-mn5-qualification-v1"
CLEARANCE_FORMAT = "ilaria-production-contamination-clearance-v1"
MERGED_PREFLIGHT_FORMAT = "ilaria-mn5-preflight-merged-v1"
UNRESOLVED_MARKERS = ("UNRESOLVED", "PLACEHOLDER")
REQUIRED_CODE = ("train_ilaria.py", "imc_model.py", "training_state.py", "shard_data.py", "shard_index.py",
                 "dataset_manifest.py", "tokenizer_freeze.py", "atomic_io.py", "data_contract.py", "model_lineage.py",
                 "eurohpc/launch.py", "eurohpc/qualify.py", "eurohpc/stage.py", "eurohpc/preflight.py",
                 "eurohpc/bounded_log.py")
PRESETS = ("imc-125m", "imc-250m", "imc-500m", "imc-1b", "imc-3b", "imc-7b")
MN5_ACC_GPUS_PER_NODE = 4  # MN5 ACC node: 4x H100 64 GB

# Optional config key ``site``; absent means MN5 ACC, so earlier configs keep their identity.
# Both sites bill --exclusive jobs as whole 4-GPU nodes.
# The hardware minimums are what the Q0 preflight of the rendered ladder enforces on every node:
# ``gpu_name`` must match ``software.gpu_name``; ``min_vram_gib`` sits just below the card's observed
# total (an H100 64 GB reports ~63.4 GiB, an A100 40 GB ~39.4 GiB); ``min_compute_major`` is the
# card's architecture (Hopper 9, Ampere 8). bf16 is required on both.
SITES = {
    "mn5-acc": {"gpus_per_node": MN5_ACC_GPUS_PER_NODE, "max_cpus_per_gpu": 20, "container": "singularity",
                "gpu_name": "H100", "min_vram_gib": 60, "min_compute_major": 9,
                "login_shell": False, "lmod_init": None, "local_tmp": "TMPDIR", "qualify_signal": "TERM",
                "accounting": "MN5 accounting (bsc_acct) is the authority"},
    # MeluXina GPU node: 4x A100 40 GB, 2x AMD EPYC 7452 (64 cores); Apptainer replaces Singularity.
    # Login nodes have no Lmod, so batch jobs run as a login shell (`#!/bin/bash -l`) and guard Lmod
    # initialization; node-local NVMe SSD is exposed via $LOCALSCRATCH.
    # MeluXina sets KillWait=30s, so `scancel --signal=TERM` sends SIGKILL 30s later and races 12 GB
    # Lustre Tier-2 HDD checkpoints during Q3; `scancel --signal=USR1` delivers SIGUSR1 across all nodes
    # via slurmstepd without cancelling the step or arming KillWait (production #SBATCH --signal=TERM@600
    # delivers SIGTERM 600s before TimeLimit, well outside KillWait).
    "meluxina-gpu": {"gpus_per_node": 4, "max_cpus_per_gpu": 16, "container": "apptainer",
                     "gpu_flag": "--nv", "gpu_name": "A100", "min_vram_gib": 39, "min_compute_major": 8,
                     "login_shell": True, "lmod_init": "/etc/profile.d/z01_lxp-user-sw-env.sh",
                     "local_tmp": "LOCALSCRATCH", "qualify_signal": "USR1",
                     "accounting": "MeluXina accounting (EFP Allocations node-hours, myquota) is the authority"},
    # LUMI-G node (CSC): 4x AMD Instinct MI250X OAM = 8 ROCm GCDs (64 GB HBM2e per GCD), 64-core AMD
    # EPYC 7A53 "Trento" (Low-Noise Mode reserves 1 core per 8-core CCD -> 56 worker cores = 7/GCD),
    # 4x HPE Slingshot-11 200 Gb/s NICs (aws-ofi-rccl / Libfabric CXI), Singularity with --rocm.
    "lumi-g": {"gpus_per_node": 8, "max_cpus_per_gpu": 7, "container": "singularity",
               "gpu_flag": "--rocm", "gpu_name": "MI250X", "min_vram_gib": 60, "min_compute_major": 9,
               "login_shell": False, "lmod_init": None, "local_tmp": "TMPDIR", "qualify_signal": "TERM",
               "qos_optional": True,
               "nccl_defaults": {"NCCL_DEBUG": "WARN", "NCCL_NET_GDR_LEVEL": "PHB",
                                 "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1", "TORCH_NCCL_DUMP_ON_TIMEOUT": "0",
                                 "FI_CXI_ATS": "0"},
               "accounting": "LUMI accounting (lumi-workspaces GPU-hours, 8 GCDs/node) is the authority"},
}
DEFAULT_SITE = "mn5-acc"
# A EuroHPC allocation id as the access portal writes it. Two allocations share MareNostrum 5 ACC
# (EHPC-AIF-2026FL01-1157 until 2027-01-02, EHPC-AIF-2026LS21-082 from 2026-12-27), so a training config for
# that site names the allocation it charges (``allocation``); elsewhere the key is optional.
ALLOCATION_ID = r"EHPC-[A-Z]{2,4}-\d{4}[A-Z]{2}\d{2}-\d{2,4}"
# Allocations whose runs train on rights tiers A/B only, whatever ``data_policy`` says, with the site each one
# is on (review finding I4-04). LS21-082 trains the base model planned for a public release on Tier-A/B
# Corpus v4 only (section 3, ER-01b, of the 2026-12-21 EuroHPC alignment record, still PENDING the owner's
# confirmation). A tier beyond A/B there needs the owner's recorded decision and a change of this table.
TIER_AB_ONLY_ALLOCATIONS = {"EHPC-AIF-2026LS21-082": "mn5-acc"}


def site_of(config: dict) -> dict:
    name = config.get("site", DEFAULT_SITE)
    if name not in SITES:
        raise ValueError(f"site must be one of {sorted(SITES)}")
    return SITES[name]

# NCCL / PyTorch environment defaults for MN5 ACC (4x NDR200 InfiniBand per node).
# Each is exported by the job script; site-specific values (HCA list, socket
# interface) stay explicit config entries filled from the preflight receipt.
NCCL_DEFAULTS = {
    "NCCL_DEBUG": "WARN",                      # bounded logs; INFO only when diagnosing
    "NCCL_IB_DISABLE": "0",                    # use InfiniBand verbs, never fall back to TCP silently
    "NCCL_NET_GDR_LEVEL": "PHB",               # GPUDirect RDMA when GPU and HCA share a PCIe host bridge
    "NCCL_CROSS_NIC": "0",                     # keep each ring on the same NIC index across nodes (rail-aligned)
    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",    # abort the communicator on a failed peer instead of hanging
    "TORCH_NCCL_DUMP_ON_TIMEOUT": "0",         # no large flight-recorder dumps into GPFS log dirs
}
NCCL_KEY = r"((NCCL|TORCH_NCCL|RCCL|FI_CXI)_[A-Z0-9_]{1,64}|FI_PROVIDER|FI_HMEM)"
MAX_TRAIN_CHECKPOINT_MINUTES = 30   # production cadence ceiling: a hard failure loses <= 30 min
DDP_KEYS = {"bucket_mb", "static_graph", "graph_split", "compile_scope", "grad_reduce"}
RETENTION_KEYS = {"keep_previous", "snapshot_every_hours", "snapshot_keep"}
# Training settings a qualification receipt must share with the production config: the
# DDP graph and accumulation decide where DDPOptimizer cuts fall (REPORT 12.3), so a
# receipt qualifies exactly this shape on exactly the pinned code.
QUALIFIED_TRAINING_KEYS = ("preset", "ternary", "ffn_act", "ctx", "micro_batch", "compile", "grad_checkpoint",
                           "chunked_loss", "fused_adamw", "ddp")
QUALIFY_MIN_ACCUM = 2           # the no_sync/_NoSyncForward path only runs with accum >= 2
# Optional optimizer-schedule keys of ``training`` (absent: the trainer defaults, cosine and --wd 0.1).
# They change optimizer hyperparameters, not the DDP graph, so they are deliberately NOT qualified-shape
# keys: changing them keeps a qualification receipt valid. ``wsd`` (train_ilaria.lr_at) holds lr after
# the warmup and decays to min_lr over [``decay_start_frac``, ``decay_end_frac``] of the run (end absent:
# 1.0), where the run ends; the matrices' weight decay is 0 from ``wd_zero_frac`` (never later than the
# decay start). Budget hedge (training_state.resume_signature): while the decay has not begun, edit
# ``decay_end_frac`` (and optionally ``decay_start_frac``) earlier, set ``wd_zero_frac`` to
# min(its value, the new start), re-render and resubmit; the resumed run is DONE at the new end with a
# complete cooldown. Moving the start alone lengthens the cooldown and saves no compute.
SCHEDULE_KEYS = ("lr_schedule", "decay_start_frac", "decay_end_frac", "wd_zero_frac", "weight_decay")
OPTIONAL_PATH_KEYS = ("init_from", "init_data_manifest", "kd_teacher")
OPTIONAL_TRAINING_KEYS = ("attn_ternary", "init_from_sha256", "rope_theta", "extend_context",
                          "allow_context_ext_parent_ledger", "sharding", "hsdp_shard_size", "moe", "kd")
QUALIFIED_OPTIONAL_KEYS = ("attn_ternary", "sharding", "hsdp_shard_size", "moe")
SHARDING_MODES = ("ddp", "hsdp")
DEFAULT_DDP = {"bucket_mb": 0, "static_graph": False, "graph_split": "buckets",
               "compile_scope": "ddp", "grad_reduce": "fp32"}
MOE_KEYS = {"experts", "top_k", "gate", "aux_loss_coef"}
KD_REQUIRED_KEYS = {"teacher_sha256", "alpha", "k", "temp", "tail_bucket", "chunk_tokens", "packed_u32"}
KD_OPTIONAL_KEYS = ("attn_alpha", "attn_heads", "attn_window", "attn_layers")
LR_SCHEDULES = ("cosine", "wsd")
MAIL_TYPES = "END,FAIL,TIME_LIMIT"


# ----------------------------------------------------------------------- config

def unresolved_fields(value, path="config") -> list[str]:
    """Every string containing an UNRESOLVED/PLACEHOLDER marker, plus null budget numbers."""
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            found.extend(unresolved_fields(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            found.extend(unresolved_fields(item, f"{path}[{i}]"))
    elif isinstance(value, str) and any(m in value.upper() for m in UNRESOLVED_MARKERS):
        found.append(path)
    return found


def _bool(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name}: boolean required")
    return value


def _number(value, name, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name}: finite {'positive' if positive else 'non-negative'} number required")
    return Decimal(str(value))


def _optional_path(value, name):
    if value is None:
        return None
    try:
        return posix_path(value)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc


def _fraction(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError(f"{name}: number in (0, 1) required")
    return value


def training_steps(t: dict) -> int:
    """Optimizer steps the trainer resolves from the token target (train_ilaria.steps_for_target_tokens)."""
    return -(-t["target_tokens"] // t["global_batch_tokens"])


def validate_schedule(t: dict, *, train: bool = True) -> dict:
    """``training`` schedule keys (``SCHEDULE_KEYS``); returns the effective schedule.

    ``lr_schedule`` cosine|wsd (absent: cosine). wsd requires ``decay_start_frac`` in (0, 1),
    admits ``decay_end_frac`` in (decay_start_frac, 1] (absent: 1.0; for a ``train`` launch the
    decay window lands at or after the warmup and spans at least one step) and ``wd_zero_frac``
    in (0, decay_start_frac] (absent or null: the weight decay never drops); cosine admits none of
    them. ``weight_decay`` lies in [0, 1] (absent: the trainer's 0.1)."""
    schedule = t.get("lr_schedule", "cosine")
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"training.lr_schedule must be one of {LR_SCHEDULES}")
    start, end, wd_zero = t.get("decay_start_frac"), t.get("decay_end_frac", 1.0), t.get("wd_zero_frac")
    if schedule == "wsd":
        _fraction(start, "training.decay_start_frac")
        if type(end) not in (int, float) or not math.isfinite(end) or not start < end <= 1:
            raise ValueError("training.decay_end_frac: number in (decay_start_frac, 1] required")
        if wd_zero is not None and _fraction(wd_zero, "training.wd_zero_frac") > start:
            raise ValueError("training.wd_zero_frac must not exceed training.decay_start_frac: the weight decay "
                             "stops no later than the learning-rate decay starts")
        steps = training_steps(t)
        decay_step, end_step = int(round(start * steps)), int(round(end * steps))   # training_state.schedule_step
        if train and not t["warmup"] <= decay_step < end_step <= steps:   # the trainer refuses it too
            raise ValueError(f"training.decay_start_frac/decay_end_frac put the decay window at steps "
                             f"[{decay_step}, {end_step}], empty or outside [warmup {t['warmup']}, {steps} steps]")
    elif start is not None or wd_zero is not None or "decay_end_frac" in t:
        raise ValueError("training.decay_start_frac/decay_end_frac/wd_zero_frac apply only to lr_schedule wsd")
    if "weight_decay" in t and (_number(t["weight_decay"], "training.weight_decay") > 1):
        raise ValueError("training.weight_decay must lie in [0, 1]")
    return {"lr_schedule": schedule, "decay_start_frac": start, "decay_end_frac": end if schedule == "wsd" else None,
            "wd_zero_frac": wd_zero, "weight_decay": t.get("weight_decay")}


def validate_launch_config(config: dict) -> dict:
    """Strict structure; raises on the first structural error (after resolution)."""
    # ``data_policy`` is optional: absent, the export policy is the default (rights tiers A/B).
    site = site_of(config)
    exact({k: v for k, v in config.items() if k not in ("data_policy", "site", "allocation")},
          {"format", "run_id", "kind", "scheduler", "software", "paths", "code_pins", "staging",
           "network", "training", "gates", "budget", "limits"}, "config")
    if config["format"] != LAUNCH_FORMAT:
        raise ValueError("unsupported launch config format")
    token(config["run_id"], "run_id")
    if config["kind"] not in ("train", "qualify"):
        raise ValueError("kind must be train or qualify")
    train = config["kind"] == "train"

    s = exact(config["scheduler"], {"account", "qos", "partition", "nodes", "gpus_per_node", "cpus_per_gpu",
                                    "wall_seconds", "signal_lead_seconds", "chain_jobs", "requeue",
                                    "notify_email"}, "scheduler")
    token(s["account"], "account")
    if s["notify_email"] is not None:
        import re
        if not isinstance(s["notify_email"], str) or not re.fullmatch(
                r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,190}\.[A-Za-z]{2,24}", s["notify_email"]):
            raise ValueError("scheduler.notify_email must be null or one plain e-mail address")
    if s["qos"] is not None or not site.get("qos_optional"):
        token(s["qos"], "qos")
    if s["partition"] is not None:
        token(s["partition"], "partition")
    integer(s["nodes"], 2 if not train else 1, 1024, "nodes")
    integer(s["gpus_per_node"], 1, site["gpus_per_node"], "gpus_per_node")
    integer(s["cpus_per_gpu"], 1, site["max_cpus_per_gpu"], "cpus_per_gpu")
    integer(s["wall_seconds"], 600, 7 * 86400, "wall_seconds")
    integer(s["signal_lead_seconds"], 60, 3600, "signal_lead_seconds")
    if s["signal_lead_seconds"] >= s["wall_seconds"] // 2:
        raise ValueError("signal_lead_seconds must be well inside the wall time")
    integer(s["chain_jobs"], 1, 64, "chain_jobs")
    _bool(s["requeue"], "requeue")
    if not train and (s["chain_jobs"] != 1 or s["requeue"]):
        raise ValueError("qualification jobs are single, non-requeued jobs")

    sw = exact(config["software"], {"container_module", "modules", "image", "image_sha256", "gpu_name",
                                    "python", "pytorch", "cuda", "nccl", "binds"}, "software")
    for key in ("container_module",):
        if not isinstance(sw[key], str) or sw[key].count("/") > 1:
            raise ValueError("container_module must be name or name/version")
        for part in sw[key].split("/"):
            token(part, "container module")
    if not isinstance(sw["modules"], list) or len(sw["modules"]) > 16 or len(set(sw["modules"])) != len(sw["modules"]):
        raise ValueError("modules: bounded list of distinct module names required")
    for module in sw["modules"]:
        if not isinstance(module, str) or module.count("/") > 2:
            raise ValueError("module must be name, name/version or category/name/version")
        for part in module.split("/"):
            token(part, "module")
    posix_path(sw["image"])
    if not sw["image"].endswith(".sif"):
        raise ValueError("container image must be a converted .sif file")
    sha(sw["image_sha256"])
    token(sw["gpu_name"], "gpu_name")
    if sw["gpu_name"] != site["gpu_name"]:
        raise ValueError(f"software.gpu_name must be {site['gpu_name']!r} on this site")
    for key in ("python", "pytorch", "cuda", "nccl"):
        token(sw[key], key)
    if not isinstance(sw["binds"], list) or not sw["binds"] or len(sw["binds"]) > 16:
        raise ValueError("binds: non-empty bounded list of absolute paths required")
    for bind in sw["binds"]:
        posix_path(bind)

    p = config["paths"]
    exact({k: v for k, v in p.items() if k not in OPTIONAL_PATH_KEYS} if isinstance(p, dict) else p,
          {"project_root", "config", "code_dir", "run_dir", "log_dir", "hf_home", "data_index", "val_index",
           "tokenizer", "dataset_manifest", "tokenizer_freeze", "first_party_root"}, "paths")
    for key in ("project_root", "config", "code_dir", "run_dir", "log_dir", "hf_home"):
        posix_path(p[key])
    root = PurePosixPath(p["project_root"])
    for key in ("config", "code_dir", "run_dir", "log_dir", "hf_home"):
        if not PurePosixPath(p[key]).is_relative_to(root) or p[key] == p["project_root"]:
            raise ValueError(f"paths.{key} must lie below project_root")
    data_keys = ("data_index", "val_index", "tokenizer", "dataset_manifest", "tokenizer_freeze")
    for key in data_keys + ("first_party_root",) + tuple(k for k in OPTIONAL_PATH_KEYS if k in p):
        _optional_path(p[key], f"paths.{key}")
    if train and any(p[key] is None for key in data_keys):
        raise ValueError("train launches require data_index, val_index, tokenizer, dataset_manifest and "
                         "tokenizer_freeze paths")
    if p.get("init_data_manifest") is not None and p.get("init_from") is None:
        raise ValueError("paths.init_data_manifest requires paths.init_from")
    if not p["config"].endswith(".json"):
        raise ValueError("paths.config must be the JSON config file staged on GPFS")
    opt_targets = [p[k] for k in OPTIONAL_PATH_KEYS if p.get(k)]
    for bind_target in [p["project_root"]] + [p[k] for k in data_keys if p[k]] + opt_targets:
        if not any(PurePosixPath(bind_target).is_relative_to(b) for b in sw["binds"]):
            raise ValueError(f"{bind_target} is not inside any container bind")

    pins = config["code_pins"]
    if not isinstance(pins, dict) or (train and set(REQUIRED_CODE) - set(pins)):
        raise ValueError(f"code_pins must pin at least {list(REQUIRED_CODE)} for training")
    for name, digest in pins.items():
        if not isinstance(name, str) or not name.endswith(".py") or ".." in name.split("/") or name.startswith("/"):
            raise ValueError("code pin names are forge-relative .py paths")
        sha(digest)

    st = exact(config["staging"], {"enabled", "min_free_fraction"}, "staging")
    _bool(st["enabled"], "staging.enabled")
    if type(st["min_free_fraction"]) not in (int, float) or not 0 <= st["min_free_fraction"] < 1:
        raise ValueError("staging.min_free_fraction must lie in [0, 1)")

    n = exact(config["network"], {"master_port", "nccl_env"}, "network")
    integer(n["master_port"], 1024, 65000, "master_port")
    if not isinstance(n["nccl_env"], dict) or len(n["nccl_env"]) > 32:
        raise ValueError("network.nccl_env must be a bounded object")
    import re
    for key, value in n["nccl_env"].items():
        if not re.fullmatch(NCCL_KEY, key):
            raise ValueError(f"nccl_env key {key!r} must be an NCCL_/TORCH_NCCL_ variable")
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.,:=+-]{1,128}", value):
            raise ValueError(f"nccl_env {key} has an unsafe value")

    t = config["training"]
    allowed_opt = set(SCHEDULE_KEYS) | set(OPTIONAL_TRAINING_KEYS)
    exact({k: v for k, v in t.items() if k not in allowed_opt} if isinstance(t, dict) else t,
          {"preset", "ternary", "ffn_act", "seed", "ctx", "micro_batch",
           "global_batch_tokens", "target_tokens", "lr", "min_lr", "warmup",
           "eval_every", "eval_iters", "checkpoint_every_minutes", "compile",
           "grad_checkpoint", "chunked_loss", "fused_adamw", "shard_verify",
           "log_every", "omp_threads", "dist_timeout_minutes", "ddp", "retention",
           "first_party_attestations"}, "training")
    if t["preset"] not in PRESETS:
        raise ValueError(f"training.preset must be one of {PRESETS}")
    for key in ("ternary", "compile", "grad_checkpoint", "chunked_loss", "fused_adamw"):
        _bool(t[key], f"training.{key}")
    if t["ffn_act"] not in ("silu", "relu2"):
        raise ValueError("training.ffn_act must be silu or relu2")
    integer(t["seed"], 0, 2**31 - 1, "seed")
    integer(t["ctx"], 16, 65536, "ctx")
    integer(t["micro_batch"], 1, 4096, "micro_batch")
    integer(t["global_batch_tokens"], 1, 1 << 34, "global_batch_tokens")
    integer(t["target_tokens"], 1, 10**15, "target_tokens")
    integer(t["warmup"], 0, 10**9, "warmup")
    integer(t["eval_every"], 1, 10**9, "eval_every")
    integer(t["eval_iters"], 1, 10**6, "eval_iters")
    integer(t["log_every"], 1, 10**6, "log_every")
    integer(t["omp_threads"], 1, s["cpus_per_gpu"], "omp_threads")
    _number(t["lr"], "lr", positive=True)
    _number(t["min_lr"], "min_lr")
    if t["min_lr"] > t["lr"]:
        raise ValueError("min_lr must not exceed lr")
    validate_schedule(t, train=train)
    _number(t["checkpoint_every_minutes"], "checkpoint_every_minutes")
    if train and not 0 < t["checkpoint_every_minutes"] <= MAX_TRAIN_CHECKPOINT_MINUTES:
        raise ValueError(f"training.checkpoint_every_minutes must lie in (0, {MAX_TRAIN_CHECKPOINT_MINUTES}] "
                         "for training: periodic checkpoints bound the work a hard failure loses")
    ddp = exact(t["ddp"], DDP_KEYS, "training.ddp")
    integer(ddp["bucket_mb"], 0, 1024, "training.ddp.bucket_mb")
    _bool(ddp["static_graph"], "training.ddp.static_graph")
    if ddp["graph_split"] not in ("buckets", "none", "sync") or ddp["compile_scope"] not in ("ddp", "model"):
        raise ValueError("training.ddp.graph_split must be buckets|none|sync and compile_scope ddp|model")
    if ddp["graph_split"] == "sync" and (ddp["static_graph"] or ddp["compile_scope"] != "ddp"):
        raise ValueError("training.ddp.graph_split sync needs compile_scope ddp and no static_graph")
    if ddp["grad_reduce"] not in ("fp32", "bf16"):
        raise ValueError("training.ddp.grad_reduce must be fp32 or bf16")
    if (ddp["graph_split"], ddp["compile_scope"]) != ("buckets", "ddp") and not t["compile"]:
        raise ValueError("training.ddp.graph_split/compile_scope apply only with training.compile")
    _number(t["dist_timeout_minutes"], "dist_timeout_minutes", positive=True)
    ret = exact(t["retention"], RETENTION_KEYS, "training.retention")
    _bool(ret["keep_previous"], "training.retention.keep_previous")
    _number(ret["snapshot_every_hours"], "training.retention.snapshot_every_hours")
    integer(ret["snapshot_keep"], 1, 64, "training.retention.snapshot_keep")
    if train and not (ret["keep_previous"] and ret["snapshot_every_hours"] > 0):
        raise ValueError("training.retention: training keeps previous/ and periodic snapshots "
                         "(a diverged state must never overwrite the only rollback point)")
    if t["shard_verify"] not in ("auto", "full", "fast"):
        raise ValueError("training.shard_verify must be auto, full or fast")
    per_micro = t["ctx"] * t["micro_batch"] * s["nodes"] * s["gpus_per_node"]
    if t["global_batch_tokens"] % per_micro:
        raise ValueError(f"global_batch_tokens must be a multiple of ctx*micro_batch*world = {per_micro}")
    fpa = t["first_party_attestations"]
    if not isinstance(fpa, dict) or len(fpa) > 64 or bool(fpa) != (p["first_party_root"] is not None):
        raise ValueError("first_party_attestations {source: path} and paths.first_party_root go together")
    for source, path in fpa.items():
        token(source, "first-party source")
        posix_path(path)
    if t.get("attn_ternary") is not None:
        _bool(t["attn_ternary"], "training.attn_ternary")
    init_sha = t.get("init_from_sha256")
    if init_sha is not None:
        sha(init_sha)
    if train and bool(p.get("init_from")) != (init_sha is not None):
        raise ValueError("paths.init_from and training.init_from_sha256 must be set together for train launches")
    if not train and init_sha is not None and p.get("init_from") is None:
        raise ValueError("training.init_from_sha256 requires paths.init_from")
    if t.get("rope_theta") is not None:
        _number(t["rope_theta"], "training.rope_theta", positive=True)
    ext_ctx = t.get("extend_context", False)
    if "extend_context" in t:
        _bool(ext_ctx, "training.extend_context")
    if ext_ctx and p.get("init_from") is None:
        raise ValueError("training.extend_context requires paths.init_from")
    allow_ext_ledger = t.get("allow_context_ext_parent_ledger", False)
    if "allow_context_ext_parent_ledger" in t:
        _bool(allow_ext_ledger, "training.allow_context_ext_parent_ledger")
    if allow_ext_ledger and not ext_ctx:
        raise ValueError("training.allow_context_ext_parent_ledger requires training.extend_context")
    sharding = t.get("sharding", "ddp")
    if sharding not in SHARDING_MODES:
        raise ValueError(f"training.sharding must be one of {SHARDING_MODES}")
    hsdp_shard = t.get("hsdp_shard_size", 0)
    integer(hsdp_shard, 0, 1024, "training.hsdp_shard_size")
    if sharding != "hsdp" and hsdp_shard:
        raise ValueError("training.hsdp_shard_size requires training.sharding == 'hsdp'")
    if sharding == "hsdp":
        world = s["nodes"] * s["gpus_per_node"]
        eff_shard = hsdp_shard or s["gpus_per_node"]
        if world < 2 or world % eff_shard:
            raise ValueError(f"training.sharding 'hsdp' requires world={world} >= 2 divisible by shard={eff_shard}")
        if ddp != DEFAULT_DDP:
            raise ValueError("training.sharding 'hsdp' requires default training.ddp "
                             "(bucket_mb=0, static_graph=false, graph_split='buckets', "
                             "compile_scope='ddp', grad_reduce='fp32')")
    if t.get("moe") is not None:
        moe = exact(t["moe"], MOE_KEYS, "training.moe")
        integer(moe["experts"], 2, 256, "training.moe.experts")
        integer(moe["top_k"], 1, moe["experts"], "training.moe.top_k")
        if moe["gate"] not in ("renormalized", "softmax"):
            raise ValueError("training.moe.gate must be renormalized or softmax")
        _number(moe["aux_loss_coef"], "training.moe.aux_loss_coef")
    kd_cfg = t.get("kd")
    if bool(p.get("kd_teacher")) != (kd_cfg is not None):
        raise ValueError("paths.kd_teacher and training.kd must be set together")
    if kd_cfg is not None:
        if not isinstance(kd_cfg, dict):
            raise ValueError("training.kd must be an object")
        exact({k: v for k, v in kd_cfg.items() if k not in KD_OPTIONAL_KEYS}, KD_REQUIRED_KEYS, "training.kd")
        sha(kd_cfg["teacher_sha256"])
        attn_alpha = float(_number(kd_cfg.get("attn_alpha", 0.0), "training.kd.attn_alpha"))
        if attn_alpha > 10.0:
            raise ValueError("training.kd.attn_alpha must lie in [0, 10]")
        alpha = float(_number(kd_cfg["alpha"], "training.kd.alpha", positive=(attn_alpha == 0.0)))
        if alpha > 1.0:
            raise ValueError("training.kd.alpha must lie in (0, 1] (or [0, 1] when attn_alpha > 0)")
        integer(kd_cfg["k"], 1, 65536, "training.kd.k")
        _number(kd_cfg["temp"], "training.kd.temp", positive=True)
        _bool(kd_cfg["tail_bucket"], "training.kd.tail_bucket")
        integer(kd_cfg["chunk_tokens"], 1, 65536, "training.kd.chunk_tokens")
        _bool(kd_cfg["packed_u32"], "training.kd.packed_u32")
        if attn_alpha > 0.0 and kd_cfg["packed_u32"]:
            raise ValueError("training.kd.attn_alpha > 0 requires packed_u32=false (full IMC teacher blocks)")
        if "attn_heads" in kd_cfg:
            integer(kd_cfg["attn_heads"], 1, 64, "training.kd.attn_heads")
        if "attn_window" in kd_cfg:
            integer(kd_cfg["attn_window"], 16, 65536, "training.kd.attn_window")
        if "attn_layers" in kd_cfg:
            integer(kd_cfg["attn_layers"], 1, 64, "training.kd.attn_layers")
        if train and attn_alpha > 0.0 and "kd_attention.py" not in pins:
            raise ValueError("training.kd.attn_alpha > 0 requires 'kd_attention.py' in code_pins")

    g = exact(config["gates"], {"preflight_receipt", "qualification_receipt", "contamination_clearance",
                                "max_evidence_age_seconds", "min_allreduce_busbw_gbps"}, "gates")
    for key in ("preflight_receipt", "qualification_receipt", "contamination_clearance"):
        _optional_path(g[key], f"gates.{key}")
        if train and g[key] is None:
            raise ValueError(f"train launches require gates.{key}")
    integer(g["max_evidence_age_seconds"], 60, 90 * 86400, "max_evidence_age_seconds")
    _number(g["min_allreduce_busbw_gbps"], "min_allreduce_busbw_gbps")

    b = exact(config["budget"], {"remaining_gpu_h", "reserved_gpu_h", "per_job_gpu_h", "per_chain_gpu_h",
                                 "balance_evidence", "balance_reviewed_utc"}, "budget")
    for key in ("remaining_gpu_h", "reserved_gpu_h"):
        _number(b[key], f"budget.{key}")
    for key in ("per_job_gpu_h", "per_chain_gpu_h"):
        _number(b[key], f"budget.{key}", positive=True)
    token(b["balance_evidence"], "balance_evidence")
    utc(b["balance_reviewed_utc"])

    lim = exact(config["limits"], {"max_log_bytes"}, "limits")
    integer(lim["max_log_bytes"], 1 << 20, 1 << 32, "max_log_bytes")
    if "data_policy" in config:
        from dataset_manifest import resolve_export_policy
        try:
            resolve_export_policy(config["data_policy"])
        except ValueError as exc:
            raise ValueError(f"data_policy: {exc}") from exc
    _validate_allocation(config, train)
    _validate_parent_models(config)
    return config


def _validate_allocation(config: dict, train: bool) -> None:
    """``allocation`` (the EuroHPC allocation id): required for MN5 training, and an allocation in
    ``TIER_AB_ONLY_ALLOCATIONS`` admits only its site and rights tiers A/B (review finding I4-04)."""
    import re
    from dataset_manifest import DEFAULT_EXPORT_TIERS

    site = config.get("site", DEFAULT_SITE)
    allocation = config.get("allocation")
    if allocation is None:
        if train and site == "mn5-acc":
            raise ValueError("allocation: an MN5 training config names the EuroHPC allocation it charges "
                             "(two allocations share MareNostrum 5 ACC)")
        return
    token(allocation, "allocation")
    if not re.fullmatch(ALLOCATION_ID, allocation):
        raise ValueError("allocation: a EuroHPC allocation id such as EHPC-AIF-2026LS21-082 required")
    if allocation not in TIER_AB_ONLY_ALLOCATIONS:
        return
    if site != TIER_AB_ONLY_ALLOCATIONS[allocation]:
        raise ValueError(f"allocation: {allocation} is on site {TIER_AB_ONLY_ALLOCATIONS[allocation]}, not {site}")
    tiers = (config.get("data_policy") or {}).get("export_tiers") or list(DEFAULT_EXPORT_TIERS)
    beyond = sorted(set(tiers) - set(DEFAULT_EXPORT_TIERS))
    if beyond:
        raise ValueError(f"data_policy: allocation {allocation} trains on rights tiers "
                         f"{'/'.join(DEFAULT_EXPORT_TIERS)} only (review finding I4-04); tiers {beyond} are refused "
                         "until the owner records a decision for this allocation and the launcher's table changes")


MODEL_STATUS = Path(_FORGE) / "config" / "model_status_v1.json"
MODEL_STATUS_FORMAT = "ilaria-model-status-v1"


def pending_models(path: Path | None = None) -> list[dict]:
    """The checkpoints of ``config/model_status_v1.json`` whose use is blocked (``PENDING`` or ``REJECTED``)."""
    import re

    doc = loads((path or MODEL_STATUS).read_bytes())
    if doc.get("format") != MODEL_STATUS_FORMAT or not isinstance(doc.get("models"), list):
        raise ValueError(f"model status: expected {MODEL_STATUS_FORMAT} with a list of models")
    blocked = []
    for model in doc["models"]:
        if model.get("status") not in ("PENDING", "DECIDED", "REJECTED"):
            raise ValueError(f"model status: {model.get('name')!r} must be PENDING, DECIDED or REJECTED")
        digest, names = model.get("sha256"), model.get("path_names")
        if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
            raise ValueError(f"model status: {model.get('name')!r} sha256 must be 64 lowercase hex digits or null")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
            raise ValueError(f"model status: {model.get('name')!r} needs the directory names it is refused by")
        if model["status"] in ("PENDING", "REJECTED"):
            blocked.append(model)
    return blocked


def _validate_parent_models(config: dict) -> None:
    """No launch starts from, or distils from, a checkpoint that is PENDING or REJECTED
    (``config/model_status_v1.json``): refused by SHA-256 and by the directory names of its run."""
    paths, training = config.get("paths") or {}, config.get("training") or {}
    kd = training.get("kd") if isinstance(training.get("kd"), dict) else {}
    digests = {"training.init_from_sha256": training.get("init_from_sha256"),
               "training.kd.teacher_sha256": kd.get("teacher_sha256")}
    files = {"paths.init_from": paths.get("init_from"), "paths.kd_teacher": paths.get("kd_teacher")}
    for model in pending_models():
        if model["status"] == "REJECTED":
            why = (f"is {model['name']} (job {model['job']}), REJECTED as a parent or teacher under "
                   f"{model.get('decision') or model['question']}")
        else:
            why = (f"is {model['name']} (job {model['job']}), whose use waits for the owner's answer to "
                   f"{model['question']}")
        for key, value in digests.items():
            if value and model.get("sha256") and value == model["sha256"]:
                raise ValueError(f"{key} {why}")
        for key, value in files.items():
            if value and set(PurePosixPath(str(value).replace("\\", "/")).parts) & set(model["path_names"]):
                raise ValueError(f"{key} {why}")


# ----------------------------------------------------------------------- gates

def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path) -> dict:
    return loads(Path(path).read_bytes())


def _age_ok(stamp, now, max_age) -> bool:
    try:
        when = utc(stamp)
    except ValueError:
        return False
    return 0 <= (now - when.replace(tzinfo=timezone.utc)).total_seconds() <= max_age


def budget_report(config: dict, *, now=None, check_freshness=True) -> dict:
    s, b = config["scheduler"], config["budget"]
    minutes = (s["wall_seconds"] + 59) // 60
    hours = Decimal(minutes) / Decimal(60)
    # Every rendered job requests --exclusive, so the site bills whole nodes whatever
    # gpus_per_node asks for (conservative: never under-count).
    site = site_of(config)
    gpus = s["nodes"] * site["gpus_per_node"]
    per_job = hours * gpus
    chain = per_job * s["chain_jobs"]
    remaining, reserved = Decimal(str(b["remaining_gpu_h"])), Decimal(str(b["reserved_gpu_h"]))
    blockers = []
    if per_job > Decimal(str(b["per_job_gpu_h"])):
        blockers.append("budget:per-job GPU-hour ceiling exceeded")
    if chain > Decimal(str(b["per_chain_gpu_h"])):
        blockers.append("budget:job-chain GPU-hour ceiling exceeded")
    if reserved > remaining or chain > remaining - reserved:
        blockers.append("budget:insufficient unreserved GPU-hours for the whole chain")
    if check_freshness and not _age_ok(b["balance_reviewed_utc"], now or datetime.now(timezone.utc),
                                       config["gates"]["max_evidence_age_seconds"]):
        blockers.append("budget:balance evidence stale or future-dated")

    def up(value):
        return str(value.quantize(Decimal("0.01"), rounding=ROUND_CEILING))
    return {"charged_gpus_per_job": gpus, "slurm_minutes": minutes, "per_job_gpu_h": up(per_job),
            "chain_gpu_h": up(chain), "chain_jobs": s["chain_jobs"], "blockers": blockers,
            "limitations": [f"operator-declared balance; {site['accounting']}",
                            f"--exclusive jobs are charged as full {site['gpus_per_node']}-GPU nodes"]}


def _gate_preflight(config, now, in_job, blockers, checks):
    path = config["gates"]["preflight_receipt"]
    try:
        receipt = _read_json(path)
    except (OSError, ValueError) as exc:
        blockers.append(f"preflight:unreadable:{type(exc).__name__}")
        return
    sw, s = config["software"], config["scheduler"]
    if receipt.get("format") != MERGED_PREFLIGHT_FORMAT or receipt.get("ready") is not True:
        blockers.append("preflight:receipt not ready or wrong format")
    suggested = receipt.get("suggested_config", {})
    if suggested.get("gpus_per_node") != s["gpus_per_node"]:
        blockers.append(f"preflight:observed {suggested.get('gpus_per_node')} GPUs/node, config {s['gpus_per_node']}")
    if sw["gpu_name"] not in str(suggested.get("gpu_name")):
        blockers.append("preflight:GPU model differs from software.gpu_name")
    for key in ("python", "pytorch", "cuda", "nccl"):
        if str(suggested.get(key)) != sw[key]:
            blockers.append(f"preflight:observed {key} {suggested.get(key)!r} != pinned {sw[key]!r}")
    if not in_job and not _age_ok(receipt.get("created_utc"), now, config["gates"]["max_evidence_age_seconds"]):
        blockers.append("preflight:receipt stale")
    checks["preflight"] = {"nodes": receipt.get("node_count"), "internet_reachable": receipt.get("internet_reachable")}


def _gate_qualification(config, now, in_job, blockers, checks, *, shape_config=None):
    try:
        receipt = _read_json(config["gates"]["qualification_receipt"])
    except (OSError, ValueError) as exc:
        blockers.append(f"qualification:unreadable:{type(exc).__name__}")
        return
    s, sw = config["scheduler"], config["software"]
    if receipt.get("format") != QUALIFICATION_FORMAT or receipt.get("status") != "PASS":
        blockers.append("qualification:receipt missing PASS")
    if type(receipt.get("nodes")) is not int or receipt["nodes"] < 2:
        blockers.append("qualification:multi-node NCCL not qualified (needs >= 2 nodes)")
    if receipt.get("gpus_per_node") != s["gpus_per_node"]:
        blockers.append("qualification:GPUs/node differ from config")
    if receipt.get("image_sha256") != sw["image_sha256"]:
        blockers.append("qualification:qualified container image differs")
    if receipt.get("trainer_sha256") != config["code_pins"].get("train_ilaria.py"):
        blockers.append("qualification:qualified trainer source differs from code pin")
    # Every pinned file, not only the trainer: the P1 one-read STE lives in imc_model.py.
    qualified_code = receipt.get("code_sha256")
    qualified_code = qualified_code if isinstance(qualified_code, dict) else {}
    differing = sorted(name for name in REQUIRED_CODE if qualified_code.get(name) != config["code_pins"].get(name))
    if differing:
        blockers.append(f"qualification:qualified code differs from the code pins: {differing}")
    # The exact production training shape (DDP/HSDP graph, buckets, accumulation, flags).
    shape = qualified_training_shape(shape_config or config)
    qualified_shape = receipt.get("training") if isinstance(receipt.get("training"), dict) else {}
    compare_keys = set(shape) | (set(qualified_shape) & set(QUALIFIED_OPTIONAL_KEYS))
    differing = sorted(key for key in compare_keys if qualified_shape.get(key) != shape.get(key))
    if differing:
        blockers.append(f"qualification:qualified training shape differs from the config: {differing}")
    if not (receipt.get("parity") or {}).get("passed"):
        blockers.append("qualification:no passing gradient/loss parity rung against the unsplit and 1-GPU references")
    if not (receipt.get("resume") or {}).get("reference_compared"):
        blockers.append("qualification:resume was not compared with an uninterrupted reference run")
    busbw = receipt.get("allreduce", {}).get("max_busbw_gbps")
    if type(busbw) not in (int, float) or busbw < config["gates"]["min_allreduce_busbw_gbps"]:
        blockers.append("qualification:all-reduce bus bandwidth below gate")
    if not in_job and not _age_ok(receipt.get("created_utc"), now, config["gates"]["max_evidence_age_seconds"]):
        blockers.append("qualification:receipt stale")
    checks["qualification"] = {"nodes": receipt.get("nodes"), "max_busbw_gbps": busbw,
                               "smoke_tokens_per_second_per_gpu": receipt.get("smoke", {}).get("tokens_per_second_per_gpu")}


def production_accum(config: dict) -> int:
    """Micro-batches per optimizer step of the configured job (world = nodes x GPUs/node)."""
    s, t = config["scheduler"], config["training"]
    return t["global_batch_tokens"] // (t["ctx"] * t["micro_batch"] * s["nodes"] * s["gpus_per_node"])


def qualify_accum(config: dict) -> int:
    return max(QUALIFY_MIN_ACCUM, production_accum(config))


def qualified_training_shape(config: dict, *, accum: int | None = None) -> dict:
    """The settings a qualification receipt binds (``qualify.report`` writes the same dict)."""
    t = config["training"]
    shape = {key: copy.deepcopy(t[key]) for key in QUALIFIED_TRAINING_KEYS}
    shape["accum"] = production_accum(config) if accum is None else accum
    if t.get("attn_ternary") is not None:
        shape["attn_ternary"] = t["attn_ternary"]
    if t.get("sharding", "ddp") != "ddp":
        shape["sharding"] = t["sharding"]
        if t.get("hsdp_shard_size", 0):
            shape["hsdp_shard_size"] = t["hsdp_shard_size"]
    if t.get("moe") is not None:
        shape["moe"] = copy.deepcopy(t["moe"])
    return shape


class _IndexShards:
    """A loaded shard index as the two ``ShardSet`` fields the ``GlobalWindowSampler`` plan reads
    (shard records and token counts): planning never opens a shard file."""

    def __init__(self, index: dict):
        import numpy as np

        self.shards = index["shards"]
        self.tokens = np.array([shard["tokens"] for shard in self.shards], dtype=np.int64)


def anneal_alignment(index: dict, t: dict) -> dict | None:
    """A ``wsd`` decay window against the anneal data of the train shard ``index``, in optimizer steps
    of the trainer's plan (None: the index has no anneal phase). ``anneal_start_step`` is the step whose
    global batch holds the sampler's first anneal window (train_ilaria logs the same step): a pure
    function of the index, ctx, seed and plan. A decay that ends before ``steps`` (budget hedge) trains
    ``anneal_steps_trained`` of the ``anneal_steps_planned``."""
    from shard_data import GlobalWindowSampler

    steps, per_step = training_steps(t), t["global_batch_tokens"] // t["ctx"]
    sampler = GlobalWindowSampler(_IndexShards(index), t["ctx"], t["seed"], plan_samples=steps * per_step)
    if not sampler.phase_aware:
        return None
    anneal = sampler.anneal_start // per_step
    start, end = (int(round(fraction * steps)) for fraction in (t["decay_start_frac"], t.get("decay_end_frac", 1.0)))
    return {"steps": steps, "decay_start_step": start, "decay_end_step": end, "anneal_start_step": anneal,
            "anneal_start_frac": round(anneal / steps, 6), "anneal_steps_trained": max(0, end - anneal),
            "anneal_steps_planned": steps - anneal}


def _validate_shard_manifest(path) -> dict:
    """The single shard-layout manifest validator (full rebuild of every binding).
    Shard bytes are not re-hashed here: the trainer verifies them in the job."""
    from dataset_manifest import validate_shard_dataset_manifest

    return validate_shard_dataset_manifest(path, verify_shard_sha256=False)


def _gate_data(config, blockers, checks, *, proxy=False):
    """Same identities the trainer binds (train_ilaria.validate_sharded_lineage):
    indexes bound to the manifest, tokenizer and freeze bound by the manifest,
    contamination clearance bound to the same manifest/tokenizer/freeze, a
    token budget that reaches the anneal phase and a wsd decay that begins no
    later than the anneal data (``anneal_alignment``)."""
    from dataset_manifest import describe_export_policy, export_violations, index_content_sha256,         resolve_export_policy
    from data_contract import canonical_json_sha256
    from shard_index import load_index

    p = config["paths"]
    try:
        train = load_index(p["data_index"], check_files=False)
        val = load_index(p["val_index"], check_files=False)
    except (OSError, ValueError) as exc:
        blockers.append(f"data:shard index invalid: {exc}")
        return
    for key in ("tokenizer_sha256", "tokenizer_freeze_sha256", "dataset_manifest_sha256", "vocab_size", "eos_id"):
        if train[key] != val[key]:
            blockers.append(f"data:train/validation index mismatch: {key}")
    try:
        tokenizer_sha = _file_sha256(Path(p["tokenizer"]))
        freeze_file_sha = _file_sha256(Path(p["tokenizer_freeze"]))
        clearance = _read_json(config["gates"]["contamination_clearance"])
    except (OSError, ValueError) as exc:
        blockers.append(f"data:evidence unreadable: {type(exc).__name__}: {exc}")
        return
    try:
        manifest = _validate_shard_manifest(p["dataset_manifest"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        blockers.append(f"data:dataset manifest invalid: {exc}")
        return
    declared = manifest["dataset_manifest_sha256"]
    if manifest["smoke"]:
        blockers.append("data:dataset manifest is smoke-grade: " + "; ".join(manifest["blockers"]))
    # Export policy (config ``data_policy``; default tiers A/B): a tier beyond A/B only under the
    # recorded owner decision the config names, and only for the source patterns it authorizes.
    try:
        policy = resolve_export_policy(config.get("data_policy"))
    except (OSError, ValueError) as exc:
        blockers.append(f"rights:export policy invalid: {exc}")
        return
    checks["export_policy"] = policy
    checks["allocation"] = config.get("allocation")
    sources = manifest.get("sources")
    if not isinstance(sources, dict) or not sources:
        blockers.append("rights:dataset manifest names no sources")
    else:
        outside = export_violations({name: record.get("rights_tier") if isinstance(record, dict) else None
                                     for name, record in sources.items()}, policy)
        if outside:
            blockers.append(f"rights:sources outside the export policy {describe_export_policy(policy)} must not "
                            f"leave Azure: {outside}")
    if not proxy and not isinstance(manifest.get("evidence", {}).get("exposures"), dict):
        blockers.append("data:dataset manifest binds no train exposure ledger (children could not prove their "
                        "per-lineage repeat cap against this run's data)")
    for split, index in (("train", train), ("validation", val)):
        if index["dataset_manifest_sha256"] is None or index["dataset_manifest_sha256"] != declared:
            blockers.append(f"data:{split} shard index not bound to the dataset manifest")
        elif index_content_sha256(index) != manifest["shard_indexes"][split]["content_sha256"]:
            blockers.append(f"data:{split} shard index is not the index the dataset manifest binds")
    if tokenizer_sha != train["tokenizer_sha256"]:
        blockers.append("data:tokenizer bytes differ from shard index")
    if manifest["evidence"]["tokenizer"]["sha256"] != tokenizer_sha:
        blockers.append("data:tokenizer bytes differ from the dataset manifest")
    freeze = manifest["evidence"]["tokenizer_freeze"]
    freeze_declared = freeze["freeze_sha256"] if freeze else None
    if freeze is None:
        blockers.append("data:dataset manifest binds no tokenizer freeze")
    elif freeze_file_sha != freeze["sha256"]:
        blockers.append("data:tokenizer freeze file is not the one the dataset manifest binds")
    if train["tokenizer_freeze_sha256"] is None or train["tokenizer_freeze_sha256"] != freeze_declared:
        blockers.append("data:shard index not bound to the tokenizer freeze")
    # Contamination clearance from benchmarks/production_contamination_clearance/verify.py
    c_declared = clearance.get("clearance_sha256")
    c_unhashed = {k: v for k, v in clearance.items() if k != "clearance_sha256"}
    if (clearance.get("format") != CLEARANCE_FORMAT or clearance.get("state") != "VERIFIED_INDEPENDENT"
            or canonical_json_sha256(c_unhashed) != c_declared):
        blockers.append("contamination:no valid independent clearance")
    checks_zero = clearance.get("checks")
    if not isinstance(checks_zero, dict) or not checks_zero or any(v != 0 for v in checks_zero.values()):
        blockers.append("contamination:clearance checks are not all zero")
    binding = clearance.get("binding", {}) if isinstance(clearance.get("binding"), dict) else {}
    dataset_binding = binding.get("dataset") if isinstance(binding.get("dataset"), dict) else {}
    if dataset_binding.get("identity_sha256") != declared:
        blockers.append("contamination:clearance bound to a different dataset manifest")
    # Shard layout: the clearance's train/validation "stream" digests are the shard-index
    # content digests the dataset manifest binds (dataset_manifest.index_content_sha256).
    for split, field in (("train", "train_stream_sha256"), ("validation", "validation_stream_sha256")):
        if dataset_binding.get(field) != manifest["shard_indexes"][split]["content_sha256"]:
            blockers.append(f"contamination:clearance {field} is not the {split} shard-index content digest")
    tok = binding.get("tokenizer", {})
    if tok.get("sha256") != tokenizer_sha or freeze_declared is None or tok.get("freeze_sha256") != freeze_declared:
        blockers.append("contamination:clearance bound to a different tokenizer/freeze")
    # Phase-aware budget: the trainer consumes every main-phase window before the
    # anneal shards, so the token target must reach through one full pass of both.
    phase_tokens = manifest["shard_indexes"]["train"].get("phase_tokens", {})
    target = config["training"]["target_tokens"]
    if phase_tokens.get("anneal") and target < train["total_tokens"]:
        blockers.append(f"data:target_tokens {target:,} does not cover one main pass plus the anneal pass "
                        f"({train['total_tokens']:,} train tokens)")
    # A wsd learning-rate decay begins no later than the anneal (high-quality) data, compared in optimizer
    # steps with the sampler's exact plan (the packed phase tokens only bound where the anneal begins).
    t = config["training"]
    if t.get("lr_schedule") == "wsd":
        try:
            alignment = anneal_alignment(train, t)
        except (KeyError, TypeError, ValueError) as exc:
            alignment = None
            blockers.append(f"schedule:the anneal data step of the train shard index is unresolved: {exc}")
        if alignment is not None:
            checks["schedule"] = alignment
            if alignment["decay_start_step"] > alignment["anneal_start_step"]:
                blockers.append(
                    f"schedule:training.decay_start_frac {t['decay_start_frac']} starts the lr decay at step "
                    f"{alignment['decay_start_step']:,}, after the anneal data begins (step "
                    f"{alignment['anneal_start_step']:,} of {alignment['steps']:,}); set it to at most "
                    f"{math.floor(alignment['anneal_start_step'] / alignment['steps'] * 10**6) / 10**6}")
    # The exposure ledger (pretrain_shards, <= max_repeats per document across a lineage)
    # assumes exactly one pass of the packed shards: the trainer must not cycle them again.
    if not proxy and target > train["total_tokens"] + config["training"]["global_batch_tokens"]:
        blockers.append(f"data:target_tokens {target:,} exceeds one pass of the packed dataset "
                        f"({train['total_tokens']:,} train tokens + one step); the exposure ledger assumes "
                        "exactly one pass: set training.target_tokens to shard_indexes.train.total_tokens")
    checks["data"] = {"train_tokens": train["total_tokens"], "train_shards": len(train["shards"]),
                      "validation_tokens": val["total_tokens"], "dataset_manifest_sha256": declared,
                      "tokenizer_freeze_sha256": freeze_declared, "phase_tokens": phase_tokens,
                      "target_epochs": round(target / train["total_tokens"], 3)}
    if p.get("init_from"):
        try:
            actual_init = _file_sha256(Path(p["init_from"]))
            if actual_init != t.get("init_from_sha256"):
                blockers.append("init:paths.init_from SHA-256 differs from training.init_from_sha256")
            else:
                checks["init_from"] = {"path": p["init_from"], "sha256": actual_init}
        except OSError as exc:
            blockers.append(f"init:paths.init_from unreadable:{type(exc).__name__}")
    if p.get("init_data_manifest"):
        try:
            _read_json(p["init_data_manifest"])
        except (OSError, ValueError) as exc:
            blockers.append(f"init:paths.init_data_manifest unreadable:{type(exc).__name__}")
    if p.get("kd_teacher") and isinstance(t.get("kd"), dict):
        try:
            actual_teacher = _file_sha256(Path(p["kd_teacher"]))
            if actual_teacher != t["kd"]["teacher_sha256"]:
                blockers.append("kd:paths.kd_teacher SHA-256 differs from training.kd.teacher_sha256")
            else:
                checks["kd_teacher"] = {"path": p["kd_teacher"], "sha256": actual_teacher}
        except OSError as exc:
            blockers.append(f"kd:paths.kd_teacher unreadable:{type(exc).__name__}")


def evaluate_gates(config: dict, *, now=None, in_job=False, proxy_of: dict | None = None) -> dict:
    """Return {ready, blockers, checks}; never raises for gate failures.

    ``proxy_of`` (``eurohpc.mix_array``): ``config`` is a small RegMix proxy derived from this
    production config. The qualification receipt must still match every code pin and the
    production training shape of ``proxy_of``; the proxies train on a domain-pure pool with
    mixture plans, so the one-pass target and exposure-ledger rules (Genesis lineage) do not apply."""
    now = now or datetime.now(timezone.utc)
    unresolved = unresolved_fields(config)
    if unresolved:
        return {"ready": False, "blockers": [f"unresolved:{f}" for f in unresolved], "checks": {}}
    try:
        validate_launch_config(config)
    except (ValueError, TypeError, KeyError) as exc:
        return {"ready": False, "blockers": [f"config:{exc}"], "checks": {}}
    blockers: list[str] = []
    checks: dict = {"config_sha256": identity(config)}
    budget = budget_report(config, now=now, check_freshness=not in_job)
    checks["budget"] = budget
    blockers.extend(budget["blockers"])
    code_dir = Path(config["paths"]["code_dir"])
    for name, digest in sorted(config["code_pins"].items()):
        try:
            if _file_sha256(code_dir / name) != digest:
                blockers.append(f"code:{name} differs from its pin")
        except OSError:
            blockers.append(f"code:{name} unreadable at {code_dir}")
    if config["kind"] == "train":
        try:
            if _file_sha256(Path(config["software"]["image"])) != config["software"]["image_sha256"]:
                blockers.append("container:image SHA-256 differs from its pin")
        except OSError:
            blockers.append("container:image unreadable")
        _gate_preflight(config, now, in_job, blockers, checks)
        _gate_qualification(config, now, in_job, blockers, checks, shape_config=proxy_of)
        _gate_data(config, blockers, checks, proxy=proxy_of is not None)
    return {"ready": not blockers, "blockers": blockers, "checks": checks}


# ----------------------------------------------------------------------- render

def slurm_time(seconds: int) -> str:
    minutes = (seconds + 59) // 60
    days, rem = divmod(minutes, 1440)
    return f"{days}-{rem // 60:02d}:{rem % 60:02d}:00"


def _q(value) -> str:
    return shlex.quote(str(value))


def ddp_argv(ddp: dict) -> list[str]:
    """DDP flags of ``training.ddp`` (defaults render nothing: the trainer's defaults are the same).
    Shared by the training job and the qualification rungs, so both run the same graph."""
    argv = []
    if ddp["bucket_mb"]:
        argv += ["--ddp-bucket-mb", str(ddp["bucket_mb"])]
    if ddp["static_graph"]:
        argv.append("--ddp-static-graph")
    for flag, key, default in (("--ddp-graph-split", "graph_split", "buckets"),
                               ("--ddp-compile-scope", "compile_scope", "ddp"),
                               ("--ddp-grad-reduce", "grad_reduce", "fp32")):
        if ddp[key] != default:
            argv += [flag, ddp[key]]
    return argv


def retention_argv(retention: dict) -> list[str]:
    argv = ["--keep-previous-checkpoint"] if retention["keep_previous"] else []
    if retention["snapshot_every_hours"]:
        argv += ["--snapshot-every-hours", repr(float(retention["snapshot_every_hours"])),
                 "--snapshot-keep", str(retention["snapshot_keep"])]
    return argv


def schedule_argv(t: dict) -> list[str]:
    """Optimizer-schedule flags of ``training`` (absent keys render nothing: the trainer defaults)."""
    argv = []
    if t.get("lr_schedule", "cosine") != "cosine":
        argv += ["--lr-schedule", t["lr_schedule"], "--decay-start-frac", repr(float(t["decay_start_frac"]))]
        if "decay_end_frac" in t:
            argv += ["--decay-end-frac", repr(float(t["decay_end_frac"]))]
        if t.get("wd_zero_frac") is not None:
            argv += ["--wd-zero-frac", repr(float(t["wd_zero_frac"]))]
    if "weight_decay" in t:
        argv += ["--wd", repr(float(t["weight_decay"]))]
    return argv


def sharding_argv(t: dict) -> list[str]:
    if t.get("sharding", "ddp") == "ddp":
        return []
    argv = ["--sharding", t["sharding"]]
    if t.get("hsdp_shard_size", 0):
        argv += ["--hsdp-shard-size", str(t["hsdp_shard_size"])]
    return argv


def model_variant_argv(t: dict) -> list[str]:
    """Optional hybrid-precision and MoE flags shared by training and qualification."""
    argv = []
    if t.get("attn_ternary") is not None:
        argv.append("--attn-ternary" if t["attn_ternary"] else "--no-attn-ternary")
    moe = t.get("moe")
    if isinstance(moe, dict):
        argv += ["--moe-experts", str(moe["experts"]), "--moe-top-k", str(moe["top_k"]),
                 "--moe-gate", moe["gate"], "--moe-aux-loss-coef", repr(float(moe["aux_loss_coef"]))]
    return argv


def kd_argv(p: dict, t: dict) -> list[str]:
    kd = t.get("kd")
    if not p.get("kd_teacher") or not isinstance(kd, dict):
        return []
    argv = ["--kd-teacher", p["kd_teacher"], "--kd-alpha", repr(float(kd["alpha"])),
            "--kd-k", str(kd["k"]), "--kd-temp", repr(float(kd["temp"])),
            "--kd-tail-bucket" if kd["tail_bucket"] else "--no-kd-tail-bucket",
            "--kd-chunk-tokens", str(kd["chunk_tokens"]),
            "--kd-packed-u32" if kd["packed_u32"] else "--no-kd-packed-u32"]
    attn_alpha = float(kd.get("attn_alpha", 0.0))
    if attn_alpha > 0.0:
        argv += ["--kd-attn-alpha", repr(attn_alpha),
                 "--kd-attn-heads", str(kd.get("attn_heads", 8)),
                 "--kd-attn-window", str(kd.get("attn_window", 256)),
                 "--kd-attn-layers", str(kd.get("attn_layers", 4))]
    return argv


def trainer_argv(config: dict, *, data_root: str | None = None) -> list[str]:
    t, p = config["training"], config["paths"]
    argv = ["python", f"{p['code_dir']}/train_ilaria.py", "--dist-env", "slurm",
            "--data-index", p["data_index"], "--val-index", p["val_index"], "--tokenizer", p["tokenizer"],
            "--dataset-manifest", p["dataset_manifest"], "--tokenizer-freeze", p["tokenizer_freeze"],
            "--out", p["run_dir"], "--preset", t["preset"], "--ffn-act", t["ffn_act"],
            "--ctx", str(t["ctx"]), "--max-seq-len", str(t["ctx"]), "--batch", str(t["micro_batch"]),
            "--global-batch-tokens", str(t["global_batch_tokens"]), "--target-tokens", str(t["target_tokens"]),
            "--lr", repr(float(t["lr"])), "--min-lr", repr(float(t["min_lr"])), "--warmup", str(t["warmup"]),
            "--eval-every", str(t["eval_every"]), "--eval-iters", str(t["eval_iters"]), "--seed", str(t["seed"]),
            "--precision", "bf16", "--shard-verify", t["shard_verify"], "--log-every", str(t["log_every"]),
            "--checkpoint-on-signal", "--auto-resume", "--sample-tokens", "0",
            "--dist-timeout-minutes", repr(float(t["dist_timeout_minutes"]))]
    if t["checkpoint_every_minutes"]:
        argv += ["--checkpoint-every-minutes", repr(float(t["checkpoint_every_minutes"]))]
    argv += schedule_argv(t)
    for flag, enabled in (("--ternary", t["ternary"]), ("--compile", t["compile"]),
                          ("--grad-checkpoint", t["grad_checkpoint"]), ("--chunked-loss", t["chunked_loss"]),
                          ("--fused-adamw", t["fused_adamw"])):
        if enabled:
            argv.append(flag)
    argv += model_variant_argv(t)
    if t.get("rope_theta") is not None:
        argv += ["--rope-theta", repr(float(t["rope_theta"]))]
    if p.get("init_from"):
        argv += ["--init-from", p["init_from"]]
    if p.get("init_data_manifest"):
        argv += ["--init-data-manifest", p["init_data_manifest"]]
    if t.get("extend_context"):
        argv.append("--extend-context")
    if t.get("allow_context_ext_parent_ledger"):
        argv.append("--allow-context-ext-parent-ledger")
    if t.get("sharding", "ddp") == "hsdp":
        argv += sharding_argv(t)
    else:
        argv += ddp_argv(t["ddp"])
    argv += kd_argv(p, t)
    argv += retention_argv(t["retention"])
    for source, path in sorted(t["first_party_attestations"].items()):
        argv += ["--first-party-attestation", f"{source}={path}"]
    if p["first_party_root"]:
        argv += ["--first-party-root", p["first_party_root"]]
    if data_root:
        argv += ["--data-root", data_root]
    return argv


def _header(config: dict, *, job_name: str, nodes: int, wall_seconds: int) -> list[str]:
    s, p = config["scheduler"], config["paths"]
    shebang = "#!/bin/bash -l" if site_of(config).get("login_shell") else "#!/bin/bash"
    lines = [shebang,
             f"#SBATCH --job-name={job_name}",
             f"#SBATCH --account={s['account']}"]
    if s["qos"] is not None:
        lines.append(f"#SBATCH --qos={s['qos']}")
    if s["partition"]:
        lines.append(f"#SBATCH --partition={s['partition']}")
    lines += [f"#SBATCH --nodes={nodes}",
              f"#SBATCH --ntasks-per-node={s['gpus_per_node']}",
              f"#SBATCH --gres=gpu:{s['gpus_per_node']}",
              f"#SBATCH --cpus-per-task={s['cpus_per_gpu']}",
              "#SBATCH --exclusive",
              f"#SBATCH --time={slurm_time(wall_seconds)}",
              # No B: Slurm sends SIGTERM to every task of the job steps (not the batch shell)
              # <lead> s before the limit: the trainer checkpoints at the step boundary and exits 0.
              f"#SBATCH --signal=TERM@{s['signal_lead_seconds']}",
              f"#SBATCH --output={p['log_dir']}/%x-%j.batch.log",
              "#SBATCH --open-mode=append"]
    if s["requeue"]:
        lines.append("#SBATCH --requeue")
    else:
        lines.append("#SBATCH --no-requeue")
    if s["notify_email"]:
        # A failed link cancels the rest of the chain (afterok); the operator must hear about it.
        lines += [f"#SBATCH --mail-type={MAIL_TYPES}", f"#SBATCH --mail-user={s['notify_email']}"]
    return lines


def _environment(config: dict) -> list[str]:
    sw, p, t, n = config["software"], config["paths"], config["training"], config["network"]
    site = site_of(config)
    env = dict(site.get("nccl_defaults", NCCL_DEFAULTS))
    env.update(n["nccl_env"])
    lines = ["set -euo pipefail", "umask 0027",
             f"CONFIG={_q(p['config'])}", f"CONFIG_SHA256={identity(config)}",
             f"IMAGE={_q(sw['image'])}", f"CODE_DIR={_q(p['code_dir'])}", f"RUN_DIR={_q(p['run_dir'])}",
             f"LOG_DIR={_q(p['log_dir'])}", f"MAX_LOG_BYTES={config['limits']['max_log_bytes']}",
             "mkdir -p \"$RUN_DIR\" \"$LOG_DIR\""]
    if site.get("lmod_init"):
        lines.append(f"type module >/dev/null 2>&1 || source {_q(site['lmod_init'])} 2>/dev/null || true")
    lines.append("module purge")
    for module in sw["modules"]:
        lines.append(f"module load {_q(module)}")
    lines.append(f"module load {_q(sw['container_module'])}")
    binds = ",".join(sw["binds"])
    lines.append(f"BINDS={_q(binds)}")
    if site.get("local_tmp") == "TMPDIR":
        lines += ['if [ -n "${TMPDIR:-}" ]; then BINDS="$BINDS,$TMPDIR"; fi',
                  # Compile caches on node-local NVMe (as qualified), not the container's /tmp.
                  'if [ -n "${TMPDIR:-}" ]; then export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" '
                  'TRITON_CACHE_DIR="$TMPDIR/triton"; fi']
    else:
        lines += ['LOCAL_TMP="${LOCALSCRATCH:-${TMPDIR:-}}"',
                  'if [ -n "$LOCAL_TMP" ]; then BINDS="$BINDS,$LOCAL_TMP"; fi',
                  # Compile caches on node-local NVMe ($LOCALSCRATCH on MeluXina), not the container's /tmp.
                  'if [ -n "$LOCAL_TMP" ]; then export TORCHINDUCTOR_CACHE_DIR="$LOCAL_TMP/inductor" '
                  'TRITON_CACHE_DIR="$LOCAL_TMP/triton"; fi']
    lines += [# Compute nodes have no internet: everything is pre-cached, never fetched.
              "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1",
              f"export HF_HOME={_q(p['hf_home'])}",
              "export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=\"$CODE_DIR\"",
              f"export OMP_NUM_THREADS={t['omp_threads']} MKL_NUM_THREADS={t['omp_threads']}"]
    for key in sorted(env):
        lines.append(f"export {key}={_q(env[key])}")
    gpu_flag = site.get("gpu_flag", "--nv")
    lines += ['export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"',
              f"CONTAINER=({site['container']} exec {gpu_flag} --bind \"$BINDS\" \"$IMAGE\")",
              # bounded logs: a size-capped two-file ring on GPFS, never an unbounded stream
              "blog() { \"${CONTAINER[@]}\" python -m eurohpc.bounded_log --path \"$LOG_DIR/$1\" "
              "--max-bytes \"$MAX_LOG_BYTES\"; }",
              # The staged GPFS config must be the one this script was rendered from.
              "\"${CONTAINER[@]}\" python - \"$CONFIG\" \"$CONFIG_SHA256\" <<'PY'",
              "import sys",
              "from eurohpc.contract import identity, loads",
              "if identity(loads(open(sys.argv[1], 'rb').read())) != sys.argv[2]:",
              "    sys.exit('launch config changed after rendering; re-render and resubmit')",
              "PY"]
    return lines


def render_train(config: dict) -> str:
    s, p = config["scheduler"], config["paths"]
    lines = _header(config, job_name=config["run_id"], nodes=s["nodes"], wall_seconds=s["wall_seconds"])
    lines.append("# Rendered by eurohpc.launch (ilaria-mn5-launch-v1). Re-render after any config change.")
    lines += _environment(config)
    lines += ["export MASTER_PORT=" + str(config["network"]["master_port"]),
              # A chain link that starts after the run finished exits at once (before the gate hashing).
              "STATE=\"$RUN_DIR/run.state.json\"",
              "if [ -f \"$STATE\" ] && grep -q '\"status\": \"DONE\"' \"$STATE\"; then",
              "  echo \"[job] run already DONE; nothing to do\"; exit 0",
              "fi",
              # Gate re-check inside the job (code pins, image, data bindings, evidence presence).
              "\"${CONTAINER[@]}\" python -m eurohpc.launch check --config \"$CONFIG\" --in-job "
              "> \"$LOG_DIR/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.gates.json\""]
    data_root = None
    tmp_var = "$TMPDIR" if site_of(config).get("local_tmp") == "TMPDIR" else "$LOCAL_TMP"
    if config["staging"]["enabled"]:
        data_root = f"{tmp_var}/ilaria-stage"
        lines += ["# Stage shards to node-local NVMe once per node, hashing while copying.",
                  f"srun --ntasks={s['nodes']} --ntasks-per-node=1 --cpus-per-task={s['cpus_per_gpu'] * s['gpus_per_node']} "
                  "\"${CONTAINER[@]}\" python -m eurohpc.stage "
                  f"--index {_q(p['data_index'])} --dest \"{tmp_var}/ilaria-stage\" "
                  f"--min-free-fraction {config['staging']['min_free_fraction']} "
                  "2>&1 | blog \"${SLURM_JOB_NAME}-${SLURM_JOB_ID}.stage.log\""]
    argv = " ".join(_q(a) if not a.startswith(("$TMPDIR", "$LOCAL_TMP")) else f"\"{a}\"" for a in trainer_argv(config, data_root=data_root))
    lines += ["# Foreground step, no traps: --signal=TERM@lead reaches the trainer tasks directly; never signal srun.",
              "RC=0",
              # --cpus-per-task explicitly: every qualified number ran with 20 cores per task, and
              # whether srun inherits the batch value has changed across Slurm releases.
              f"srun --kill-on-bad-exit=1 --cpus-per-task=\"$SLURM_CPUS_PER_TASK\" --cpu-bind=cores "
              f"\"${{CONTAINER[@]}}\" {argv} "
              "> >(blog \"${SLURM_JOB_NAME}-${SLURM_JOB_ID}.train.log\") 2>&1 || RC=$?",
              "echo \"[job] training step exited with $RC\"",
              "if [ -f \"$STATE\" ]; then cat \"$STATE\"; fi",
              "exit \"$RC\"", ""]
    return "\n".join(lines)


def render_qualify(config: dict) -> str:
    s, p, t = config["scheduler"], config["paths"], config["training"]
    nodes, gpn = s["nodes"], s["gpus_per_node"]
    qdir = f"{p['run_dir']}/qualification"
    port = config["network"]["master_port"]
    # Production DDP path (QUALIFIED_TRAINING_KEYS): the configured graph split, buckets and
    # gradient reduction, at an accumulation >= 2 so no_sync/_NoSyncForward actually run.
    per_rank_step = t["ctx"] * t["micro_batch"] * qualify_accum(config)
    smoke = ["python", f"{p['code_dir']}/train_ilaria.py", "--dist-env", "slurm", "--allow-unmanifested-data",
             "--data-index", f"{qdir}/synth/train.shards.json", "--val-index", f"{qdir}/synth/validation.shards.json",
             "--tokenizer", f"{qdir}/synth/tokenizer.json", "--preset", t["preset"], "--ffn-act", t["ffn_act"],
             "--ctx", str(t["ctx"]), "--max-seq-len", str(t["ctx"]), "--batch", str(t["micro_batch"]),
             "--precision", "bf16", "--warmup", "10", "--eval-every", "1000", "--eval-iters", "2",
             "--sample-tokens", "0", "--log-every", "5", "--shard-verify", "full"]
    for flag, enabled in (("--ternary", t["ternary"]), ("--compile", t["compile"]),
                          ("--grad-checkpoint", t["grad_checkpoint"]), ("--chunked-loss", t["chunked_loss"]),
                          ("--fused-adamw", t["fused_adamw"])):
        if enabled:
            smoke.append(flag)
    smoke += model_variant_argv(t)
    base = " ".join(_q(a) for a in smoke)
    is_hsdp = t.get("sharding", "ddp") == "hsdp"
    if is_hsdp:
        ddp = " ".join(_q(a) for a in sharding_argv(t))
        unsplit_base = " ".join(_q(a) for a in smoke if a != "--compile")
        unsplit = ddp
        collectives_arg = " --collectives all_reduce,all_gather,reduce_scatter"
    else:
        unsplit_base = base
        ddp = " ".join(_q(a) for a in ddp_argv(t["ddp"]))
        # Reference without DDPOptimizer graph cuts (REPORT 12.3: the wrong-gradient defect
        # depended on where the cuts fell); without --compile there are no cuts to remove.
        unsplit = (" ".join(_q(a) for a in ddp_argv({**t["ddp"], "graph_split": "none", "static_graph": False}))
                   if t["compile"] else ddp)
        collectives_arg = ""
    node_batch = f"--global-batch-tokens {per_rank_step * gpn}"
    job_batch = f"--global-batch-tokens {per_rank_step * gpn * nodes}"
    # Q3 runs both legs with deterministic kernels (REPORT section 6: compiled run-to-run is then
    # bitwise), so the paused state equals the reference's and the first step after the pause
    # isolates the resume path; the production nondeterminism alone drifts ~1% (job 47061405).
    resume_cmd = f"{base} {job_batch} {ddp} --deterministic --steps 120 --checkpoint-every 20"
    # One-node steps run on the rendezvous node: an unpinned step may land on another node while
    # MASTER_ADDR names the first one, and the ranks then wait for a master that never listens.
    pin = "--nodelist=\"$MASTER_ADDR\""
    one_node = f"srun --nodes=1 --ntasks={gpn} --ntasks-per-node={gpn} {pin} --kill-on-bad-exit=1 \"${{CONTAINER[@]}}\""
    lines = _header(config, job_name=config["run_id"], nodes=nodes, wall_seconds=s["wall_seconds"])
    lines.append("# MN5 qualification ladder (acc_debug): preflight -> 1-node smoke on the production DDP path"
                 " -> gradient/loss parity -> multi-node all-reduce -> resume after SIGTERM vs an uninterrupted"
                 " reference -> receipt.")
    lines += _environment(config)
    lines += [f"QDIR={_q(qdir)}", "mkdir -p \"$QDIR\"",
              "rm -rf \"$QDIR/preflight\" \"$QDIR/smoke\" \"$QDIR/resume\" \"$QDIR/resume-ref\" \"$QDIR/ref-unsplit\" \"$QDIR/ref-1gpu\"",
              "rm -f \"$QDIR/mn5-preflight.json\" \"$QDIR/allreduce.json\" \"$QDIR/resume-paused.state.json\" \"$QDIR/mn5-qualification.json\"",
              # The report parses these logs: never let a previous ladder's lines stand in for this one's.
              "rm -f \"$LOG_DIR\"/qualification-*.log \"$LOG_DIR\"/qualification-*.log.1",
              "LADDER_STARTED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)",
              "# Q0: per-node hardware/software receipt (inside the container) and merge.",
              f"srun --ntasks={nodes} --ntasks-per-node=1 \"${{CONTAINER[@]}}\" python -m eurohpc.preflight node --out-dir \"$QDIR/preflight\" "
              f"--expect-gpus {gpn} --expect-name {_q(config['software']['gpu_name'])} "
              f"--min-vram-gib {site_of(config)['min_vram_gib']} "
              f"--min-compute-major {site_of(config)['min_compute_major']} "
              + (f"--path {_q(p['project_root'])} --path \"$TMPDIR\" || true"
                 if site_of(config).get("local_tmp") == "TMPDIR"
                 else f"--path {_q(p['project_root'])} --path \"${{LOCAL_TMP:-/tmp}}\" || true"),
              f"\"${{CONTAINER[@]}}\" python -m eurohpc.preflight merge --dir \"$QDIR/preflight\" --expected-nodes {nodes} "
              "--out \"$QDIR/mn5-preflight.json\" || true",
              "# Q1: 1-node smoke on synthetic shards (no corpus bytes), production DDP flags and accumulation.",
              "\"${CONTAINER[@]}\" python -m eurohpc.qualify synth --out \"$QDIR/synth\" --ctx "
              f"{t['ctx']} --tokens-per-shard 4000000 --shards 4",
              f"export MASTER_PORT={port}",
              f"{one_node} {base} {node_batch} {ddp} --steps 40 --out \"$QDIR/smoke\" "
              "> >(blog qualification-smoke.log) 2>&1 || true",
              "# Q1b: same global batch without graph cuts, and on one GPU: step-0 loss/gradient-norm parity.",
              f"export MASTER_PORT={port + 5}",
              f"{one_node} {unsplit_base} {node_batch} {unsplit} --steps 12 --out \"$QDIR/ref-unsplit\" "
              "> >(blog qualification-ref-unsplit.log) 2>&1 || true",
              f"export MASTER_PORT={port + 6}",
              f"srun --nodes=1 --ntasks=1 --ntasks-per-node=1 {pin} --kill-on-bad-exit=1 \"${{CONTAINER[@]}}\" "
              f"{base} {node_batch} --steps 12 --out \"$QDIR/ref-1gpu\" "
              "> >(blog qualification-ref-1gpu.log) 2>&1 || true",
              "# Q2: all-reduce bus bandwidth across every node (NCCL over InfiniBand).",
              f"export MASTER_PORT={port + 1}",
              "srun --kill-on-bad-exit=1 \"${CONTAINER[@]}\" python -m eurohpc.qualify allreduce"
              f"{collectives_arg} "
              "--out \"$QDIR/allreduce.json\" > >(blog qualification-allreduce.log) 2>&1 || true",
              "# Q3: uninterrupted reference, then the same run paused by SIGTERM on every node and auto-resumed to",
              "# completion; the report compares the two trajectories. scancel without --batch/--full signals the",
              "# job steps' tasks only (not this shell): the same slurmstepd delivery as the production",
              "# --signal=TERM@lead. Never signal srun itself: TERM to srun kills the step uncheckpointed.",
              f"export MASTER_PORT={port + 2}",
              f"srun --kill-on-bad-exit=1 \"${{CONTAINER[@]}}\" {resume_cmd} --out \"$QDIR/resume-ref\" "
              "> >(blog qualification-resume-ref.log) 2>&1 || true",
              f"export MASTER_PORT={port + 3}",
              f"srun --kill-on-bad-exit=1 \"${{CONTAINER[@]}}\" {resume_cmd} "
              "--checkpoint-on-signal --auto-resume --out \"$QDIR/resume\" > >(blog qualification-resume.log) 2>&1 &",
              "SRUN_PID=$!",
              "for _ in $(seq 1 600); do [ -f \"$QDIR/resume/checkpoint.publish.json\" ] && break; sleep 1; done",
              f"scancel --signal={site_of(config)['qualify_signal']} \"$SLURM_JOB_ID\" || true",
              "wait \"$SRUN_PID\" || true",
              "cp \"$QDIR/resume/run.state.json\" \"$QDIR/resume-paused.state.json\" 2>/dev/null || true",
              f"export MASTER_PORT={port + 4}",
              f"srun --kill-on-bad-exit=1 \"${{CONTAINER[@]}}\" {resume_cmd} "
              "--checkpoint-on-signal --auto-resume --out \"$QDIR/resume\" > >(blog qualification-resume.log) 2>&1 || true",
              "# Receipt: PASS only if every rung passed.",
              "\"${CONTAINER[@]}\" python -m eurohpc.qualify report --dir \"$QDIR\" --config \"$CONFIG\" "
              "--started-utc \"$LADDER_STARTED_UTC\" --out \"$QDIR/mn5-qualification.json\"", ""]
    return "\n".join(lines)


def render(config: dict) -> str:
    return render_train(config) if config["kind"] == "train" else render_qualify(config)


# ----------------------------------------------------------------------- submit

def submit(config: dict, script_path: Path, *, run=subprocess.run, dry_run=False, now=None) -> dict:
    report = evaluate_gates(config, now=now)
    if not report["ready"]:
        raise ValueError("launch gates closed: " + "; ".join(report["blockers"][:20]))
    script = script_path.read_text(encoding="utf-8")
    if script != render(config):
        raise ValueError("job script differs from a fresh render of this config; re-render it")
    commands, job_ids, previous = [], [], None
    for _ in range(config["scheduler"]["chain_jobs"]):
        argv = ["sbatch", "--parsable"]
        if previous:
            argv += [f"--dependency=afterok:{previous}", "--kill-on-invalid-dep=yes"]
        argv.append(str(script_path))
        commands.append(argv)
        if dry_run:
            previous = f"<job{len(commands)}>"
            continue
        result = run(argv, capture_output=True, text=True, timeout=120, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"sbatch failed ({result.returncode}): {result.stderr.strip()[:500]}")
        previous = result.stdout.strip().split(";")[0]
        if not previous.isdecimal():
            raise RuntimeError(f"unexpected sbatch output {result.stdout!r}")
        job_ids.append(previous)
    return {"format": "ilaria-mn5-submission-v1", "run_id": config["run_id"], "dry_run": dry_run,
            "config_sha256": identity(config), "script_sha256": hashlib.sha256(script.encode()).hexdigest(),
            "commands": commands, "job_ids": job_ids, "gates": report["checks"]}


# Terminal Slurm states that stop an afterok chain (the remaining links are cancelled).
ALERT_STATES = ("FAILED", "NODE_FAIL", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "BOOT_FAIL", "DEADLINE",
                "PREEMPTED")


def chain_status(job_ids: list[str], *, run=subprocess.run) -> dict:
    """One ``sacct`` read of the chain (no polling loop): for a login-node scrontab/cron
    watcher, e.g. every 15 min ``python -m eurohpc.launch status --jobs J1,J2 || <alert>``.
    Exit 3 (alert) when any link ended FAILED/NODE_FAIL/TIMEOUT/... or was cancelled."""
    if not job_ids or any(not j.isdecimal() for j in job_ids):
        raise ValueError("job ids must be decimal Slurm job ids")
    result = run(["sacct", "-X", "-n", "-P", "-j", ",".join(job_ids), "-o", "JobID,State,ExitCode"],
                 capture_output=True, text=True, timeout=120, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"sacct failed ({result.returncode}): {result.stderr.strip()[:500]}")
    jobs = {}
    for line in result.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 3 and parts[0]:
            jobs[parts[0]] = {"state": (parts[1].split() or [""])[0], "exit_code": parts[2]}
    alert = sorted(job for job, record in jobs.items() if record["state"] in ALERT_STATES)
    missing = sorted(set(job_ids) - set(jobs))
    return {"format": "ilaria-mn5-chain-status-v1", "jobs": jobs, "alert": alert, "missing": missing,
            "done": bool(jobs) and all(r["state"] == "COMPLETED" for r in jobs.values()) and not missing}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False, description="Gated MN5 launch path")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("--config", required=True)
    check.add_argument("--in-job", action="store_true", help="inside the allocation: skip evidence freshness")
    check.add_argument("--proxy-of", default=None,
                       help="production launch config this RegMix proxy config was derived from (eurohpc.mix_array)")
    rend = sub.add_parser("render")
    rend.add_argument("--config", required=True)
    rend.add_argument("--out", required=True)
    rend.add_argument("--allow-closed-gates", action="store_true",
                      help="write the script for review even though gates are closed (submit still refuses)")
    sb = sub.add_parser("submit")
    sb.add_argument("--config", required=True)
    sb.add_argument("--script", required=True)
    sb.add_argument("--dry-run", action="store_true")
    st = sub.add_parser("status", help="one sacct read of a submitted chain; exit 3 when a link failed")
    st.add_argument("--jobs", required=True, help="comma-separated job ids from submit")
    args = parser.parse_args(argv)
    if args.command == "status":
        status = chain_status([j.strip() for j in args.jobs.split(",") if j.strip()])
        print(json.dumps(status, indent=2, sort_keys=True))
        return 3 if status["alert"] or status["missing"] else 0
    config = loads(Path(args.config).read_bytes())
    if args.command == "check":
        proxy_of = loads(Path(args.proxy_of).read_bytes()) if args.proxy_of else None
        report = evaluate_gates(config, in_job=args.in_job, proxy_of=proxy_of)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["ready"] else 2
    if args.command == "render":
        report = evaluate_gates(config)
        if unresolved_fields(config):
            print(json.dumps(report, indent=2), file=sys.stderr)
            raise SystemExit("refusing to render: unresolved site values")
        validate_launch_config(config)
        if not report["ready"] and not args.allow_closed_gates:
            print(json.dumps(report, indent=2), file=sys.stderr)
            raise SystemExit("gates closed; pass --allow-closed-gates to write a review copy")
        Path(args.out).write_text(render(config), encoding="utf-8", newline="\n")
        print(json.dumps({"script": args.out, "gates_ready": report["ready"], "blockers": report["blockers"]}))
        return 0
    record = submit(config, Path(args.script), dry_run=args.dry_run)
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
