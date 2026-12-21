"""Export the ternary projections of an imc-v1 checkpoint as TritPack20 v1 snapshots.

Each projection matrix of a ternary IMC (attention WQ/WK/WV/WO and FFN W1/W3/W2,
including every MoE expert) is quantized as ``imc_model._ternarize`` does at
load time and written as one snapshot in the format of
docs/architecture/TRITPACK20_V1.md. Embeddings, norms and MoE routers are not
ternary and are not exported here.

The abs-mean scale is the correctly rounded sum (``math.fsum``) of the float32
|w| divided by their count, rounded once to float32, so an export is
byte-identical on every host. PyTorch's float32 ``mean`` depends on the thread
count and device and can differ from it by an ulp, flipping the rare trit that
sits on a rounding boundary.

The output directory holds one ``<projection>.tp20`` file per matrix and a
``manifest.json`` binding every file to its source checkpoint by SHA-256.

    python forge/export_tritpack20.py --checkpoint imc.pt --out <new directory>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

try:
    from .atomic_io import atomic_binary_writer
except ImportError:
    from atomic_io import atomic_binary_writer

if TYPE_CHECKING:
    from imc_model import ImcTransformer

MANIFEST_FORMAT = "ilaria.tritpack20.export.v1"
MAGIC = b"TRITPK20"
VERSION = 1
HEADER_BYTES = 88
LAYOUT_ROW_MAJOR = 1
TRITS_PER_WORD = 20
HASH_DOMAIN = b"ilaria.tritpack20.snapshot.v1\0"
SNAPSHOT_SUFFIX = ".tp20"

_POWERS = (3 ** np.arange(TRITS_PER_WORD, dtype=np.uint64)).astype(np.uint64)


def abs_mean_scale(wf: torch.Tensor) -> np.float32:
    """Host-independent float32 abs-mean of ``wf``, clamped as ``_ternarize`` clamps it."""
    values = wf.abs().contiguous().view(-1).double().numpy()
    # Pass memoryview directly to CPython's Shewchuk math.fsum: bit-identical to values.tolist()
    # with zero boxed Python float list allocation (~1.8 GB saved per 56M-element matrix).
    return max(np.float32(math.fsum(memoryview(values)) / values.size), np.float32(1e-5))


class ExportQuantizer:
    """Drop-in for ``imc_model._ternarize`` that quantizes with the export's scale.

    PyTorch references for TritPack20 parity patch ``imc_model._ternarize`` with
    an instance, so the reference model uses the exported trits on any host.
    Scales are cached per tensor storage and version: a forward pass reuses them.
    """

    def __init__(self):
        self._scales: dict[tuple, np.float32] = {}

    def __call__(self, w: torch.Tensor) -> torch.Tensor:
        wf = w.float() if w.dtype in (torch.float16, torch.bfloat16) else w
        key = (w.data_ptr(), w._version, tuple(w.shape), w.dtype)
        if key not in self._scales:
            self._scales[key] = abs_mean_scale(w.detach().float())
        scale = self._scales[key]
        trits = (w.detach().float() / torch.tensor(scale)).round().clamp(-1, 1)
        return (trits.to(wf.dtype) * float(scale)).to(w.dtype)


def ternarize(w: torch.Tensor) -> tuple[np.ndarray, np.float32]:
    """Trits in row-major [in,out] order and the abs-mean weight scale of ``_ternarize``."""
    wf = w.detach().float()
    scale = abs_mean_scale(wf)
    trits = (wf / torch.tensor(scale)).round().clamp(-1, 1).to(torch.int8)
    return trits.contiguous().view(-1).numpy().copy(), scale


def pack_trits(trits: np.ndarray) -> bytes:
    trits = np.asarray(trits)
    if trits.ndim != 1:
        raise ValueError("trits must be a flat array")
    if trits.size and (trits.min() < -1 or trits.max() > 1):
        raise ValueError("trits must be -1, 0 or +1")
    words = -(-trits.size // TRITS_PER_WORD)
    digits = np.zeros(words * TRITS_PER_WORD, dtype=np.uint64)
    digits[:trits.size] = trits.astype(np.int64) + 1
    packed = digits.reshape(words, TRITS_PER_WORD) @ _POWERS
    return packed.astype("<u4").tobytes()


def encode_snapshot(in_dim: int, out_dim: int, weight_scale: np.float32, payload: bytes) -> bytes:
    if in_dim < 1 or out_dim < 1:
        raise ValueError("dimensions must be positive")
    scale = np.float32(weight_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("weight scale must be finite and positive")
    trit_count = in_dim * out_dim
    if len(payload) != 4 * -(-trit_count // TRITS_PER_WORD):
        raise ValueError("payload length does not match the shape")
    prefix = (MAGIC + struct.pack("<HHB3xQQQQ", VERSION, HEADER_BYTES, LAYOUT_ROW_MAJOR,
                                  in_dim, out_dim, trit_count, len(payload))
              + scale.tobytes() + bytes(4))
    digest = hashlib.sha256(HASH_DOMAIN + prefix + payload).digest()
    return prefix + digest + payload


def _require_imc_model():
    try:
        from .imc_model import Attention, FeedForward, ImcConfig, ImcTransformer
    except ImportError:
        try:
            from imc_model import Attention, FeedForward, ImcConfig, ImcTransformer
        except ImportError as exc:
            raise RuntimeError(
                "checkpoint loading requires internal module 'imc_model' from Swypik-Tehnology/ilaria; "
                "standalone mode supports TritPack20 quantization, bit-packing, and snapshot verification"
            ) from exc
    return Attention, FeedForward, ImcConfig, ImcTransformer


def projections(model: ImcTransformer) -> dict[str, torch.Tensor]:
    Attention, FeedForward, _, _ = _require_imc_model()
    out = {}
    for prefix, module in model.named_modules():
        if isinstance(module, (Attention, FeedForward)):
            for name, param in module.named_parameters(recurse=False):
                if name.startswith("W"):
                    out[f"{prefix}.{name}"] = param
    return out


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint(path: Path) -> ImcTransformer:
    _, _, ImcConfig, ImcTransformer = _require_imc_model()
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(data, dict) or data.get("format") != "imc-v1":
        raise ValueError("not an imc-v1 file")
    cfg = ImcConfig.from_json(json.loads(data["config"]))
    if not cfg.ternary:
        raise ValueError("checkpoint is not a ternary IMC; its projections have no TritPack20 form")
    with torch.device("meta"):
        model = ImcTransformer(cfg)
    model.load_state_dict(data["model"], strict=True, assign=True)
    return model


def export(checkpoint: Path, out_dir: Path, only: list[str] | None = None) -> dict:
    model = load_checkpoint(checkpoint)
    mats = projections(model)
    names = list(mats) if not only else only
    unknown = sorted(set(names) - set(mats))
    if unknown:
        raise ValueError(f"unknown projections: {unknown}")
    out_dir.mkdir(parents=True, exist_ok=False)
    entries = []
    for name in names:
        w = mats[name]
        in_dim, out_dim = w.shape
        trits, scale = ternarize(w)
        snapshot = encode_snapshot(in_dim, out_dim, scale, pack_trits(trits))
        path = out_dir / f"{name}{SNAPSHOT_SUFFIX}"
        with atomic_binary_writer(str(path)) as f:
            f.write(snapshot)
        entries.append({"name": name, "file": path.name, "in": in_dim, "out": out_dim,
                        "weight_scale_bits": f"{scale.view(np.uint32):08x}",
                        "snapshot_sha256": snapshot[56:88].hex(),
                        "file_sha256": hashlib.sha256(snapshot).hexdigest(), "bytes": len(snapshot)})
    manifest = {"format": MANIFEST_FORMAT, "snapshot_version": VERSION,
                "source": {"file": checkpoint.name, "sha256": file_sha256(checkpoint)},
                "config": model.cfg.to_json(), "projections": entries}
    with atomic_binary_writer(str(out_dir / "manifest.json")) as f:
        f.write((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="new output directory (must not exist)")
    ap.add_argument("--only", action="append", help="export only this projection (repeatable)")
    args = ap.parse_args(argv)
    manifest = export(args.checkpoint, args.out, args.only)
    total = sum(p["bytes"] for p in manifest["projections"])
    print(f"exported {len(manifest['projections'])} projections, {total} bytes -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
