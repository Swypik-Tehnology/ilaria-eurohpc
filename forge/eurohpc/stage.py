"""Stage shards to node-local NVMe (``$TMPDIR`` on MN5 ACC, 480 GB per node).

Copies every shard of an ``ilaria-shard-index-v1`` index to ``--dest`` keeping
relative paths, computing SHA-256 while copying (one GPFS read per byte), and
refuses when the copy would leave less than ``--min-free-fraction`` of the
local disk free. The trainer then reads ``--data-root DEST`` while the index
(and its verification receipt) stay on GPFS. Run once per node:
``srun --ntasks-per-node=1 ... python -m eurohpc.stage --index I --dest "$TMPDIR/ilaria-stage"``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_FORGE = str(Path(__file__).resolve().parents[1])
if _FORGE not in sys.path:
    sys.path.insert(0, _FORGE)

from shard_index import load_index  # noqa: E402

BLOCK = 16 << 20


def copy_and_hash(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    digest = hashlib.sha256()
    with open(source, "rb") as src, open(partial, "wb") as dst:
        for block in iter(lambda: src.read(BLOCK), b""):
            digest.update(block)
            dst.write(block)
    os.replace(partial, target)
    return digest.hexdigest()


def stage(index_path: str, dest: str, *, min_free_fraction: float = 0.1, workers: int = 8,
          disk_usage=shutil.disk_usage) -> dict:
    index = load_index(index_path, check_files=False)
    source_root = Path(index_path).parent
    target_root = Path(dest)
    target_root.mkdir(parents=True, exist_ok=True)
    needed = sum(s["bytes"] for s in index["shards"])
    usage = disk_usage(target_root)
    if usage.free - needed < min_free_fraction * usage.total:
        raise ValueError(f"staging needs {needed:,} bytes; {usage.free:,} free of {usage.total:,} would leave "
                         f"less than {min_free_fraction:.0%} free — disable staging or use fewer shards")

    resolved_root = target_root.resolve()
    abs_root = Path(os.path.abspath(target_root))
    for shard in index["shards"]:
        candidate = target_root / shard["path"]
        if not Path(os.path.abspath(candidate)).is_relative_to(abs_root):
            raise ValueError("shard path escapes the staging root")
        candidate.parent.mkdir(parents=True, exist_ok=True)
        if candidate.is_symlink() or not candidate.parent.resolve().is_relative_to(resolved_root):
            raise ValueError("shard path escapes the staging root")

    def one(shard):
        source = source_root / shard["path"]
        target = target_root / shard["path"]
        if target.is_symlink() or not target.resolve().is_relative_to(resolved_root):
            raise ValueError("shard path escapes the staging root")
        digest = copy_and_hash(source, target)
        if digest != shard["sha256"] or target.stat().st_size != shard["bytes"]:
            target.unlink(missing_ok=True)
            raise ValueError(f"staged shard {shard['path']!r} differs from the index SHA-256")
        return shard["path"]

    with ThreadPoolExecutor(max(1, workers)) as pool:
        staged = list(pool.map(one, index["shards"]))
    return {"format": "ilaria-shard-stage-v1", "index": str(index_path), "dest": str(target_root),
            "shards": len(staged), "bytes": needed, "verified": "sha256-while-copying"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--index", required=True)
    parser.add_argument("--dest", required=True)
    parser.add_argument("--min-free-fraction", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    result = stage(args.index, os.path.expandvars(args.dest), min_free_fraction=args.min_free_fraction,
                   workers=args.workers)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
