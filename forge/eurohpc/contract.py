"""Strict MN5 preparation inputs and conservative, evidence-bound accounting."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import subprocess
import unicodedata
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path, PurePosixPath

from . import FORMAT

MAX_JSON_BYTES = 2 * 1024 * 1024
ROLES = {
    "recipe", "curriculum", "preflight", "launch", "dataset", "freeze",
    "train_metadata", "validation_metadata", "sealed_metadata", "rights",
    "evidence", "source_lock", "git_lock", "qualification", "decision",
    "assignment", "validation_receipt", "readiness", "independent_replay",
    "contamination_clearance", "tokenizer_contract",
}


def exact(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{name}: exact keys required: {sorted(keys)}")
    return value


def integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name}: integer in {low}..{high} required")
    return value


def number(value, name, *, positive=False):
    if (type(value) not in (int, float) or not 0 <= value <= 1_000_000_000_000
            or not math.isfinite(value) or (positive and value == 0)):
        raise ValueError(f"{name}: finite {'positive' if positive else 'nonnegative'} number required")
    return Decimal(str(value))


def token(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}", value):
        raise ValueError(f"{name}: unsafe or empty token")
    if any(marker in value.upper() for marker in ("UNRESOLVED", "REQUIRED", "PLACEHOLDER")):
        raise ValueError(f"{name}: unresolved input")
    return value


def relative(value):
    if not isinstance(value, str) or len(value) > 1024 or not re.fullmatch(r"[A-Za-z0-9_./-]+", value):
        raise ValueError("unsafe relative path")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}
    if any(p in ("", ".", "..") or p.startswith((".", "-")) or p.endswith(".")
           or p.split(".")[0].upper() in reserved for p in value.split("/")):
        raise ValueError("unsafe relative path component")
    if PurePosixPath(value).is_absolute():
        raise ValueError("relative path required")
    return value


def posix_path(value):
    if not isinstance(value, str) or not value.startswith("/"):
        raise ValueError("explicit absolute POSIX path required")
    relative(value[1:])
    if any(marker in value.upper() for marker in ("UNRESOLVED", "REQUIRED", "PLACEHOLDER")):
        raise ValueError("unresolved storage/executable path")
    return value


def sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("lowercase SHA256 required")
    return value


def utc(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z", value):
        raise ValueError("explicit UTC timestamp ending in Z required")
    try:
        result = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError("invalid UTC timestamp") from exc
    return result


def _clean(value):
    if isinstance(value, str):
        if any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in value):
            raise ValueError("control characters or surrogate code points refused")
    elif isinstance(value, dict):
        for key, item in value.items():
            _clean(key)
            _clean(item)
    elif isinstance(value, list):
        for item in value:
            _clean(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite JSON refused")


def loads(raw):
    if len(raw.encode("utf-8") if isinstance(raw, str) else raw) > MAX_JSON_BYTES:
        raise ValueError("JSON exceeds bounded metadata size")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError("nonfinite JSON: " + value)

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    _clean(value)
    return value


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def regular(root, name):
    """Inspect path components without following links, junctions or hard links."""
    root = Path(root).absolute()
    relative(name)
    current = root.anchor and Path(root.anchor)
    for part in root.parts[1:]:
        current /= part
        info = current.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("linked root refused")
    path = root
    for part in name.split("/"):
        path /= part
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("linked input refused")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("single-link regular file required")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("input escapes approved root")
    return path


def read_approved(root, name, approved, *, json_only=True):
    """Read only individually approved, nonignored source/metadata; never payloads."""
    if name not in approved:
        raise ValueError("input not explicitly approved: " + name)
    public_path(relative(name))
    suffixes = (".json",) if json_only else (".py", ".json", ".md")
    if not name.endswith(suffixes):
        raise ValueError("only public text source/metadata inputs supported; no corpus or weights")
    ignored = subprocess.run(["git", "check-ignore", "--no-index", "--", name], cwd=root,
                             capture_output=True, check=False, timeout=10)
    if ignored.returncode == 0:
        raise ValueError("ignored input refused: " + name)
    if ignored.returncode != 1:
        raise ValueError("cannot establish nonignored input")
    raw = read_regular(root, name)
    # Reject binary inputs even when a misleading suffix was supplied.
    text = raw.decode("utf-8")
    if "\0" in text:
        raise ValueError("binary input refused")
    return raw


def read_regular(root, name):
    """Bounded read, verifying the opened file identity before inspecting bytes."""
    public_path(str(Path(root).absolute()).replace("\\", "/"))
    public_path(name)
    path = regular(root, name)
    expected = path.lstat()
    if expected.st_size > MAX_JSON_BYTES:
        raise ValueError("source/metadata input too large")
    with path.open("rb") as stream:
        actual = os.fstat(stream.fileno())
        if (not stat.S_ISREG(actual.st_mode) or actual.st_nlink != 1 or
                (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino)):
            raise ValueError("input identity changed before read")
        raw = stream.read(MAX_JSON_BYTES + 1)
        after = os.fstat(stream.fileno())
    current = regular(root, name).lstat()
    if (len(raw) > MAX_JSON_BYTES or
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) !=
            (expected.st_dev, expected.st_ino, expected.st_size, expected.st_mtime_ns) or
            (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino)):
        raise ValueError("input changed during bounded read")
    return raw


def public_path(value):
    forbidden = {"private", "secrets", "credentials", "profiles", "local", "weights", "corpus", "user_data", "userdata"}
    if any(part.casefold().split(".")[0] in forbidden or part.casefold().startswith(("secret", "private"))
           for part in value.split("/")):
        raise ValueError("private/data path refused")


def validate_config(config):
    _clean(config)
    exact(config, {"format", "run_id", "scope", "scheduler", "storage", "environment",
                   "budget", "rendezvous", "training", "limits", "inputs"}, "config")
    if config["format"] != FORMAT:
        raise ValueError("unsupported preparation version")
    token(config["run_id"], "run_id")
    if config["scope"] not in ("production", "code-only-pilot"):
        raise ValueError("explicit metadata scope required")
    s = exact(config["scheduler"], {"account", "qos", "partition", "nodes", "gpus_per_node",
                                    "exclusive", "wall_seconds"}, "scheduler")
    for key in ("account", "qos", "partition"):
        token(s[key], key)
    integer(s["nodes"], 1, 1024, "nodes")
    integer(s["gpus_per_node"], 1, 4, "gpus_per_node")
    integer(s["wall_seconds"], 60, 31 * 86400, "wall_seconds")
    if type(s["exclusive"]) is not bool or (s["nodes"] > 1 and not s["exclusive"]):
        raise ValueError("multi-node MN5 requires explicit full-node exclusivity")
    storage = exact(config["storage"], {"shared_root", "stage_dir", "run_dir", "config_path",
                                         "persistence_evidence"}, "storage")
    for key in ("shared_root", "stage_dir", "run_dir", "config_path"):
        posix_path(storage[key])
    base = PurePosixPath(storage["shared_root"])
    for key in ("stage_dir", "run_dir", "config_path"):
        if not PurePosixPath(storage[key]).is_relative_to(base) or storage[key] == str(base):
            raise ValueError("storage path must lie below explicit shared root")
    if (PurePosixPath(storage["stage_dir"]).is_relative_to(storage["run_dir"]) or
            PurePosixPath(storage["run_dir"]).is_relative_to(storage["stage_dir"])):
        raise ValueError("staging and persistent run directories must be disjoint")
    token(storage["persistence_evidence"], "persistence_evidence")
    env = exact(config["environment"], {"python_executable", "python", "pytorch", "cuda", "nccl",
                                         "modules", "min_vram_gib", "omp_threads"}, "environment")
    posix_path(env["python_executable"])
    for key in ("python", "pytorch", "cuda", "nccl"):
        token(env[key], key)
    if not isinstance(env["modules"], list) or not env["modules"]:
        raise ValueError("explicit pinned software modules required")
    for module in env["modules"]:
        if not isinstance(module, str) or module.count("/") != 1:
            raise ValueError("module/name version required")
        for part in module.split("/"):
            token(part, "module version")
    if len(env["modules"]) != len(set(env["modules"])):
        raise ValueError("duplicate modules refused")
    number(env["min_vram_gib"], "operator-specified memory requirement", positive=True)
    integer(env["omp_threads"], 1, 20 * s["gpus_per_node"], "omp_threads")
    rv = exact(config["rendezvous"], {"host", "port", "id"}, "rendezvous")
    token(rv["host"], "rendezvous host")
    integer(rv["port"], 1024, 65535, "rendezvous port")
    token(rv["id"], "rendezvous id")
    if rv["id"] != config["run_id"]:
        raise ValueError("stable rendezvous id must equal run identity")
    training_keys = {"experiment", "seed", "micro_batch", "eval_every", "eval_iters",
                     "stop_after", "sample_tokens", "paths", "resume"}
    t = config["training"]
    if isinstance(t, dict) and ({"first_party_attestations", "first_party_root"} & t.keys()):
        training_keys |= {"first_party_attestations", "first_party_root"}
    exact(t, training_keys, "training")
    if t["experiment"] not in ("ternary_candidate", "full_precision_control") or type(t["seed"]) is not int or t["seed"] not in (7, 11, 19):
        raise ValueError("locked ternary/control x seeds 7/11/19 required")
    for key in ("micro_batch", "eval_every", "eval_iters", "stop_after"):
        integer(t[key], 1, 1_000_000, key)
    if type(t["sample_tokens"]) is not int or t["sample_tokens"] != 0:
        raise ValueError("preparation disables sampling")
    exact(t["paths"], {"train_data", "validation_data", "dataset_manifest", "tokenizer_freeze",
                        "tokenizer", "output_dir"}, "trainer paths")
    for path in t["paths"].values():
        posix_path(path)
        if not PurePosixPath(path).is_relative_to(base):
            raise ValueError("trainer paths must lie below shared root")
    if t["paths"]["output_dir"] != storage["run_dir"]:
        raise ValueError("trainer output must equal persistent run directory")
    if len(set(t["paths"].values())) != len(t["paths"]):
        raise ValueError("trainer paths must be distinct")
    if t["resume"] is not None:
        exact(t["resume"], {"path", "sha256"}, "resume")
        posix_path(t["resume"]["path"])
        sha(t["resume"]["sha256"])
        if not PurePosixPath(t["resume"]["path"]).is_relative_to(base):
            raise ValueError("resume must lie below shared root")
        if t["resume"]["path"] in t["paths"].values():
            raise ValueError("resume conflicts with trainer paths")
    attestations = t.get("first_party_attestations", [])
    root = t.get("first_party_root")
    if not isinstance(attestations, list) or len(attestations) > 128:
        raise ValueError("bounded first-party attestation list required")
    if bool(attestations) != (root is not None):
        raise ValueError("first-party attestations and root required together")
    if root is not None:
        posix_path(root)
        if not PurePosixPath(root).is_relative_to(base) or root == str(base):
            raise ValueError("first-party root must lie below shared root")
        for path in (storage["stage_dir"], storage["run_dir"], *t["paths"].values()):
            if (PurePosixPath(path).is_relative_to(root) or PurePosixPath(root).is_relative_to(path)):
                raise ValueError("first-party root conflicts with staging/trainer paths")
    sources, attestation_paths = set(), set()
    for entry in attestations:
        exact(entry, {"source", "path", "sha256"}, "first-party attestation")
        source = token(entry["source"], "first-party source")
        path = posix_path(entry["path"])
        sha(entry["sha256"])
        if (not path.endswith(".json") or not PurePosixPath(path).is_relative_to(base)
                or PurePosixPath(path).is_relative_to(root)
                or path in t["paths"].values()
                or (t["resume"] is not None and path == t["resume"]["path"])):
            raise ValueError("first-party attestation requires separate shared metadata path")
        if source.casefold() in sources or path.casefold() in attestation_paths:
            raise ValueError("duplicate first-party source/path")
        sources.add(source.casefold())
        attestation_paths.add(path.casefold())
    lim = exact(config["limits"], {"sigterm_grace_seconds", "max_log_bytes", "max_metadata_age_seconds"}, "limits")
    integer(lim["sigterm_grace_seconds"], 1, s["wall_seconds"] - 1, "grace")
    integer(lim["max_log_bytes"], 1024, 64 * 1024 * 1024, "max_log_bytes")
    integer(lim["max_metadata_age_seconds"], 1, 30 * 86400, "metadata age")
    if not isinstance(config["inputs"], list) or len(config["inputs"]) > 128:
        raise ValueError("explicit input list required")
    roles, paths, targets = set(), set(), set()
    for entry in config["inputs"]:
        exact(entry, {"role", "path", "destination", "sha256", "reviewed_utc"}, "input")
        if not isinstance(entry["role"], str):
            raise ValueError("unsupported input role")
        if entry["role"].startswith("first_party:"):
            token(entry["role"][12:], "first-party input source")
            if not entry["path"].endswith(".json") or not entry["destination"].endswith(".json"):
                raise ValueError("first-party input must be public JSON metadata")
        elif entry["role"] not in ROLES and not entry["role"].startswith("source:"):
            raise ValueError("unsupported input role; no payload staging")
        if entry["role"].startswith("source:"):
            source = relative(entry["role"][7:])
            if (not source.endswith(".py") or entry["path"] != "forge/" + source
                    or entry["destination"] != entry["path"]):
                raise ValueError("source pins must preserve canonical forge/ Python paths")
        relative(entry["path"])
        relative(entry["destination"])
        sha(entry["sha256"])
        utc(entry["reviewed_utc"])
        target = entry["destination"].casefold()
        if (entry["role"] in roles or entry["path"].casefold() in paths or target in targets or
                any(target.startswith(old + "/") or old.startswith(target + "/") for old in targets)):
            raise ValueError("duplicate input role/path/destination")
        roles.add(entry["role"])
        paths.add(entry["path"].casefold())
        targets.add(target)
    attestation_inputs = {entry["role"][12:]: entry for entry in config["inputs"]
                          if entry["role"].startswith("first_party:")}
    if set(attestation_inputs) != {entry["source"] for entry in attestations}:
        raise ValueError("first-party input/source mapping mismatch")
    for entry in attestations:
        pin = attestation_inputs[entry["source"]]
        remote = str(PurePosixPath(storage["stage_dir"]) / pin["destination"])
        if remote != entry["path"] or pin["sha256"] != entry["sha256"]:
            raise ValueError("first-party input path/hash mismatch")
    # Validate budget shape even when evidence is missing/stale (reported in the plan).
    budget_estimate(config, check_freshness=False)
    return config


def budget_estimate(config, *, now=None, check_freshness=True):
    s, b = config["scheduler"], config["budget"]
    exact(b, {"framework", "remaining_gpu_h", "reserved_gpu_h", "per_job_gpu_h",
              "cpu_h_per_gpu_h", "full_node_cpu_cores", "billing_quantum_seconds",
              "balance_evidence", "balance_reviewed_utc"}, "budget")
    if b["framework"] != "mn5-cpuh-conservative-v1":
        raise ValueError("explicit MN5 CPUh accounting framework required")
    remaining = number(b["remaining_gpu_h"], "remaining GPUh")
    reserved = number(b["reserved_gpu_h"], "reserved GPUh")
    cap = number(b["per_job_gpu_h"], "per-job GPUh", positive=True)
    conversion = number(b["cpu_h_per_gpu_h"], "verified CPUh/GPUh conversion", positive=True)
    cores = integer(b["full_node_cpu_cores"], 80, 65536, "full-node CPU cores")
    quantum = integer(b["billing_quantum_seconds"], 60, 86400, "billing quantum")
    token(b["balance_evidence"], "balance evidence")
    reviewed = utc(b["balance_reviewed_utc"])
    # Slurm --time is rounded UP to minutes; accounting also rounds up to the operator's quantum.
    seconds = ((s["wall_seconds"] + 59) // 60) * 60
    billed = ((seconds + quantum - 1) // quantum) * quantum
    hours = Decimal(billed) / Decimal(3600)
    full = s["nodes"] > 1 or s["exclusive"]
    gpus = s["nodes"] * (4 if full else s["gpus_per_node"])
    cpus = s["nodes"] * (cores if full else 20 * s["gpus_per_node"])
    gpuh, cpuh = hours * gpus, hours * cpus
    charged = max(gpuh, cpuh / conversion)
    blockers = []
    if reserved > remaining or charged > remaining - reserved:
        blockers.append("budget:insufficient unreserved verified GPUh")
    if charged > cap:
        blockers.append("budget:per-job GPUh ceiling exceeded")
    now = now or datetime.now(timezone.utc)
    age = (now - reviewed).total_seconds()
    if check_freshness and not 0 <= age <= config["limits"]["max_metadata_age_seconds"]:
        blockers.append("budget:balance evidence stale or future-dated")
    def upper(value):
        return str(value.quantize(Decimal("0.000000001"), rounding=ROUND_CEILING))
    return {"framework": b["framework"], "allocated_gpu_h_upper": upper(gpuh),
            "cpu_h_upper": upper(cpuh), "budget_gpu_h_upper": upper(charged),
            "charged_gpus": gpus, "charged_cpus": cpus, "billed_seconds": billed,
            "slurm_minutes": seconds // 60, "remaining_gpu_h": str(remaining),
            "reserved_gpu_h": str(reserved), "per_job_gpu_h": str(cap),
            "balance_evidence": b["balance_evidence"], "blockers": blockers,
            "limitations": ["operator-declared balance/conversion, not account verification",
                            "12000 GPUh award is not a remaining balance or spend authorization",
                            "Leonardo 64000 GPUh under evaluation is unusable",
                            "historic Brev USD100 is not current total; API budget is independent"]}
