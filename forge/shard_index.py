"""Shared contract for packed MN5 token shards: ``ilaria-shard-index-v1``.

This module is the single implementation of the shard index schema. The
pretraining data pipeline writes it; the MareNostrum 5 trainer-side loader
imports it. It depends only on the Python standard library so it can also be
copied next to the shards and run on a cluster login node::

    python3 shard_index.py verify /gpfs/projects/<group>/imc/imc-pretrain-v2-train.shards.json

Index file ``<dataset>.shards.json``::

    {"schema": "ilaria-shard-index-v1", "split": "train" | "validation",
     "dtype": "uint16" | "uint32", "vocab_size": int, "eos_id": int,
     "tokenizer_sha256": hex, "tokenizer_freeze_sha256": hex | null,
     "dataset_manifest_sha256": hex | null, "total_tokens": int,
     "shards": [{"path": "<relative .bin>", "tokens": int, "bytes": int,
                 "sha256": hex, "languages": {"en": int, ...} (optional),
                 "lanes": {...} (optional),
                 "phase": "main" | "anneal" (optional),
                 "domain": "<source>.<bucket>" (optional)}]}

Each shard is a raw little-endian token array ``<name>-<NNNNN>.bin`` with no
header. Documents are separated by ``eos_id`` and every shard ends on a
document boundary (its last token is ``eos_id``). Paths are relative to the
directory holding the index file. Shards are listed in training order; when
``phase`` is present, every ``anneal`` (final learning-rate decay) shard comes
after every ``main`` shard and loaders must consume them last, in order.
``domain`` marks a domain-pure shard (every document of one mixture domain,
``mix_spec``); the RegMix domain pool sets it on every shard and the
``shard_data.DomainWeightedSampler`` draws from shards by domain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath

SCHEMA = "ilaria-shard-index-v1"
INDEX_SUFFIX = ".shards.json"
DEFAULT_TARGET_SHARD_BYTES = 2 * 1024 ** 3
DTYPE_ITEMSIZE = {"uint16": 2, "uint32": 4}
SPLITS = ("train", "validation")
MAX_INDEX_BYTES = 64 * 1024 * 1024
_HEX = re.compile(r"^[0-9a-f]{64}$")
_DOMAIN = re.compile(r"^[a-z0-9_]{1,64}\.[a-z0-9_]{1,32}$")
_SHARD_NAME = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)-(?P<number>\d{5})\.bin$")

_TOP_REQUIRED = {
    "schema", "split", "dtype", "vocab_size", "eos_id", "tokenizer_sha256",
    "tokenizer_freeze_sha256", "dataset_manifest_sha256", "total_tokens", "shards",
}
_SHARD_REQUIRED = {"path", "tokens", "bytes", "sha256"}
_SHARD_OPTIONAL = {"languages", "lanes", "phase", "domain"}
PHASES = ("main", "anneal")

JSON_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": SCHEMA,
    "type": "object",
    "additionalProperties": False,
    "required": sorted(_TOP_REQUIRED),
    "properties": {
        "schema": {"const": SCHEMA},
        "split": {"enum": list(SPLITS)},
        "dtype": {"enum": sorted(DTYPE_ITEMSIZE)},
        "vocab_size": {"type": "integer", "minimum": 1, "maximum": 2 ** 32},
        "eos_id": {"type": "integer", "minimum": 0},
        "tokenizer_sha256": {"type": "string", "pattern": _HEX.pattern},
        "tokenizer_freeze_sha256": {"type": ["string", "null"], "pattern": _HEX.pattern},
        "dataset_manifest_sha256": {"type": ["string", "null"], "pattern": _HEX.pattern},
        "total_tokens": {"type": "integer", "minimum": 1},
        "shards": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": sorted(_SHARD_REQUIRED),
                "properties": {
                    "path": {"type": "string", "pattern": r"^[^/\\].*-\d{5}\.bin$"},
                    "tokens": {"type": "integer", "minimum": 1},
                    "bytes": {"type": "integer", "minimum": 1},
                    "sha256": {"type": "string", "pattern": _HEX.pattern},
                    "languages": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}},
                    "lanes": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}},
                    "phase": {"enum": list(PHASES)},
                    "domain": {"type": "string", "pattern": _DOMAIN.pattern},
                },
            },
        },
    },
}


def _int(value: object) -> bool:
    return type(value) is int


def _hex(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX.fullmatch(value))


def _safe_relative(path: object) -> str:
    if not isinstance(path, str) or not path or "\\" in path:
        raise ValueError(f"shard path must be a relative POSIX path: {path!r}")
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or pure.parts[0] in {"", "."}:
        raise ValueError(f"shard path escapes the index directory: {path!r}")
    if not _SHARD_NAME.fullmatch(pure.name):
        raise ValueError(f"shard file name must be <name>-<NNNNN>.bin: {path!r}")
    return path


def _counts(value: object, field: str, path: str) -> None:
    if not isinstance(value, dict) or not all(
            isinstance(k, str) and k and _int(v) and v >= 0 for k, v in value.items()):
        raise ValueError(f"shard {path!r} {field} must map names to non-negative token counts")


def validate_index(index: object) -> dict:
    """Structural validation of an index object (no file access)."""
    if not isinstance(index, dict):
        raise ValueError("shard index must be a JSON object")
    missing = _TOP_REQUIRED - set(index)
    extra = set(index) - _TOP_REQUIRED
    if missing or extra:
        raise ValueError(f"shard index keys invalid: missing={sorted(missing)} unexpected={sorted(extra)}")
    if index["schema"] != SCHEMA:
        raise ValueError(f"unsupported shard index schema {index['schema']!r}")
    if index["split"] not in SPLITS:
        raise ValueError("shard index split must be train or validation")
    if index["dtype"] not in DTYPE_ITEMSIZE:
        raise ValueError("shard index dtype must be uint16 or uint32")
    vocab, eos = index["vocab_size"], index["eos_id"]
    if not _int(vocab) or not 1 <= vocab <= 2 ** 32 or not _int(eos) or not 0 <= eos < vocab:
        raise ValueError("shard index vocab_size/eos_id are invalid")
    if index["dtype"] == "uint16" and vocab > 65_536:
        raise ValueError("uint16 shards cannot hold a vocabulary above 65536")
    if not _hex(index["tokenizer_sha256"]):
        raise ValueError("tokenizer_sha256 must be a lowercase SHA-256")
    for field in ("tokenizer_freeze_sha256", "dataset_manifest_sha256"):
        if index[field] is not None and not _hex(index[field]):
            raise ValueError(f"{field} must be null or a lowercase SHA-256")
    shards = index["shards"]
    if not isinstance(shards, list) or not shards:
        raise ValueError("shard index has no shards")
    itemsize = DTYPE_ITEMSIZE[index["dtype"]]
    seen: set[str] = set()
    total = 0
    in_anneal = False
    for shard in shards:
        if not isinstance(shard, dict):
            raise ValueError("shard entry must be an object")
        keys = set(shard)
        if _SHARD_REQUIRED - keys or keys - _SHARD_REQUIRED - _SHARD_OPTIONAL:
            raise ValueError(f"shard entry keys invalid: {sorted(keys)}")
        path = _safe_relative(shard["path"])
        if path.casefold() in seen:  # case-insensitive staging targets must not collide either
            raise ValueError(f"duplicate shard path {path!r}")
        seen.add(path.casefold())
        tokens, size = shard["tokens"], shard["bytes"]
        if not _int(tokens) or tokens < 1 or not _int(size) or size != tokens * itemsize:
            raise ValueError(f"shard {path!r} tokens/bytes disagree with dtype {index['dtype']}")
        if not _hex(shard["sha256"]):
            raise ValueError(f"shard {path!r} sha256 must be a lowercase SHA-256")
        if "phase" in keys and shard["phase"] not in PHASES:
            raise ValueError(f"shard {path!r} phase must be main or anneal")
        if "domain" in keys and not (isinstance(shard["domain"], str) and _DOMAIN.fullmatch(shard["domain"])):
            raise ValueError(f"shard {path!r} domain must be <source>.<bucket> (lowercase)")
        # A shard without ``phase`` is a main-phase shard (``phase_of``).
        if phase_of(shard) == "main" and in_anneal:
            raise ValueError(f"shard {path!r}: main-phase shards must precede anneal shards")
        in_anneal = in_anneal or phase_of(shard) == "anneal"
        for field in {"languages", "lanes"} & keys:
            _counts(shard[field], field, path)
            if sum(shard[field].values()) > tokens:
                raise ValueError(f"shard {path!r} {field} counts exceed its tokens")
        total += tokens
    if not _int(index["total_tokens"]) or index["total_tokens"] != total:
        raise ValueError("shard index total_tokens differs from the sum of shard tokens")
    return index


def sha256_path(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _last_token(path: Path, itemsize: int) -> int:
    with path.open("rb") as stream:
        stream.seek(-itemsize, os.SEEK_END)
        return int.from_bytes(stream.read(itemsize), "little")


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r} in shard index")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON number {value} in shard index")


def read_index_json(path: str | os.PathLike[str]) -> dict:
    """Bounded, strict JSON read (no duplicate keys, no NaN/Infinity); no validation."""
    path = Path(path)
    if path.stat().st_size > MAX_INDEX_BYTES:
        raise ValueError("shard index exceeds the bounded metadata size")
    return json.loads(path.read_bytes().decode("utf-8"), object_pairs_hook=_reject_duplicate_keys,
                      parse_constant=_reject_constant)


def load_index(path: str | os.PathLike[str], *, check_files: bool = True, verify_sha256: bool = False) -> dict:
    """Load an index; optionally check shard sizes/boundaries and recompute hashes."""
    path = Path(path)
    if not path.name.endswith(INDEX_SUFFIX):
        raise ValueError(f"shard index file name must end with {INDEX_SUFFIX}")
    index = validate_index(read_index_json(path))
    if check_files or verify_sha256:
        itemsize = DTYPE_ITEMSIZE[index["dtype"]]
        for shard in index["shards"]:
            shard_path = path.parent / shard["path"]
            if not shard_path.is_file():
                raise ValueError(f"shard file missing: {shard_path}")
            if shard_path.stat().st_size != shard["bytes"]:
                raise ValueError(f"shard file size differs from index: {shard_path}")
            if _last_token(shard_path, itemsize) != index["eos_id"]:
                raise ValueError(f"shard does not end on a document boundary: {shard_path}")
            if verify_sha256 and sha256_path(shard_path) != shard["sha256"]:
                raise ValueError(f"shard sha256 differs from index: {shard_path}")
    return index


def phase_of(shard: dict) -> str:
    return shard.get("phase", "main")


def resolve_shard_paths(index_path: str | os.PathLike[str], index: dict) -> list[Path]:
    root = Path(index_path).parent
    return [root / shard["path"] for shard in index["shards"]]


def write_index(path: str | os.PathLike[str], index: dict) -> None:
    """Validate and atomically publish an index (sorted keys, LF endings)."""
    validate_index(index)
    path = Path(path)
    if not path.name.endswith(INDEX_SUFFIX):
        raise ValueError(f"shard index file name must end with {INDEX_SUFFIX}")
    payload = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode("utf-8")
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate ilaria-shard-index-v1 files.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    verify = sub.add_parser("verify", help="check structure, sizes, boundaries and recompute SHA-256")
    verify.add_argument("index", nargs="+")
    verify.add_argument("--no-sha", action="store_true", help="skip SHA-256 recomputation")
    sub.add_parser("schema", help="print the JSON Schema")
    args = parser.parse_args(argv)
    if args.cmd == "schema":
        print(json.dumps(JSON_SCHEMA, indent=2, sort_keys=True))
        return 0
    failures = 0
    for item in args.index:
        try:
            index = load_index(item, check_files=True, verify_sha256=not args.no_sha)
        except (OSError, ValueError) as exc:
            failures += 1
            print(f"FAIL {item}: {exc}", file=sys.stderr)
            continue
        print(f"OK   {item}: split={index['split']} shards={len(index['shards'])} tokens={index['total_tokens']}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
