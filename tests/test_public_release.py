"""End-to-end public release verification suite for Swypik-Tehnology/ilaria-eurohpc.

Continuously verifies on Linux and Windows:
  1. Standalone import closure of every module under forge/ (ER-02, EC-01, EH-01).
  2. Zero broken relative Markdown links across all repository .md files (ER-03, EH-13).
  3. Strict RFC-8259 JSON / JSONL validity across all repository records (no NaN/Infinity; ER-14, EH-15).
  4. Canonical multi-line LF Apache-2.0 LICENSE and LF line endings on hashed benchmark files (ER-17, EH-02, EH-04).
  5. Zero sensitive identifiers (internal hostnames, project IDs, S3 URIs, owner-decision refs; EH-08, EH-10, EH-11).
  6. DeviceCortex-v2 manifest integrity, zero '(alt-N)' filler distractors, fail-closed swyp-bin promotion gate,
     and decontamination registration (EC-07, EC-11, EH-05, EH-14).
  7. 9-language PII scrubber recall for ES/PL/PT/IT mobiles/landlines, lowercase/dashed/glued IBANs,
     spaced CNPs, dotted cards, and compressed IPv6 (EC-02, EC-03).
  8. General-suite TruthfulQA deterministic option shuffle, tie-fail scoring, and sealed bootstrap CI gate (EC-04, EC-05).
  9. Qualification ladder stale-artifact cleanup and SLURM_JOB_ID / timestamp freshness enforcement (EC-06).
 10. Toxicity filter keep-with-status unchecked annotation & deobfuscated LDNOOBW / PII-v2 denominators &
     P14 / fp-control numerical reproducibility (EC-08, EC-09, EC-10, ER-07, ER-09, ER-11).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FORGE = ROOT / "forge"
if str(FORGE) not in sys.path:
    sys.path.insert(0, str(FORGE))


def _tracked_files() -> list[Path]:
    out = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True, encoding="utf-8")
    return [ROOT / rel for rel in out.splitlines() if rel.strip()]


def test_license_is_canonical_multiline_apache2_lf() -> None:
    raw = (ROOT / "LICENSE").read_bytes()
    assert b"\r\n" not in raw, "LICENSE must use LF line endings"
    text = raw.decode("utf-8")
    assert text.count("\n") >= 190
    assert "Apache License" in text and "Version 2.0, January 2004" in text


def test_every_forge_python_module_imports_standalone() -> None:
    py_files = sorted(FORGE.rglob("*.py"))
    assert len(py_files) == 17
    for path in py_files:
        rel = path.relative_to(FORGE)
        if rel.name == "__init__.py":
            mod = ".".join(rel.parent.parts)
            if not mod:
                continue
        else:
            mod = ".".join(rel.with_suffix("").parts)
        code = (
            f"import sys; sys.path.insert(0, {str(FORGE)!r}); "
            f"import importlib; importlib.import_module({mod!r})"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Standalone import failed for {mod}:\n{proc.stderr}"


def test_all_markdown_relative_links_resolve() -> None:
    link_rx = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    md_files = [p for p in _tracked_files() if p.suffix.lower() == ".md"]
    assert md_files
    broken: list[str] = []
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        # Strip fenced code blocks before scanning links
        text_no_code = re.sub(r"```.*?```", "", text, flags=re.S)
        for raw_target in link_rx.findall(text_no_code):
            target = raw_target.strip().split()[0]
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_part = target.split("#", 1)[0]
            if not rel_part:
                continue
            resolved = (md.parent / rel_part).resolve()
            if not resolved.exists():
                broken.append(f"{md.relative_to(ROOT)} -> {raw_target}")
    assert broken == [], f"Broken relative Markdown links: {broken}"


def test_all_json_and_jsonl_files_are_strict_rfc8259_and_lf() -> None:
    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-RFC-8259 JSON constant: {token}")

    json_files = [p for p in _tracked_files() if p.suffix.lower() in {".json", ".jsonl"}]
    assert len(json_files) >= 60
    for path in json_files:
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF found in {path.relative_to(ROOT)}"
        text = raw.decode("utf-8")
        if path.suffix.lower() == ".json":
            json.loads(text, parse_constant=_reject_constant)
        else:
            for lineno, line in enumerate(text.splitlines(), start=1):
                if line.strip():
                    json.loads(line, parse_constant=_reject_constant)

    turbo = json.loads(
        (ROOT / "docs/records/errata-20261216/evidence/turbo-bench/turbo-bench-h100-49588979.json").read_text(
            encoding="utf-8"
        )
    )
    assert turbo["dense_training_p5"]["fp8_max_abs_loss_diff"] is None
    assert turbo["dense_training_p5"]["fp8_diverged"] is True
    assert turbo["dense_training_p5"]["fp8_diverged_step"] == 2
    assert turbo["dense_training_p5"]["fp8_step1_abs_loss_diff"] == pytest.approx(0.000122)


def test_no_sensitive_identifiers_in_tracked_files() -> None:
    banned = [
        re.compile(r"\bp201673\b", re.I),
        re.compile(r"\blogin01\b", re.I),
        re.compile(r"cloud-pc-abel", re.I),
        re.compile(r"392349107105"),
        re.compile(r"s3://", re.I),
        re.compile(r"genesis_owner_decisions", re.I),
        re.compile(r"github\.com/office233", re.I),
    ]
    exempt = {Path("tests/test_public_release.py")}
    hits: list[str] = []
    for path in _tracked_files():
        rel = path.relative_to(ROOT)
        if rel in exempt:
            continue
        text = path.read_text(encoding="utf-8")
        for rx in banned:
            m = rx.search(text)
            if m:
                hits.append(f"{rel}: matched {m.group(0)!r}")
    assert hits == [], f"Sensitive strings found: {hits}"


def test_devicecortex_manifest_distractors_gate_and_decontamination() -> None:
    import devicecortex_eval as dc

    suite_dir = ROOT / "benchmarks/devicecortex-eval-v2"
    manifest, manifest_sha, track_hashes = dc.verify_suite_manifest(suite_dir)
    assert manifest["format"] in (dc.SUITE_FORMAT, dc.SUITE_FORMAT_V2)
    assert len(manifest_sha) == 64
    assert len(track_hashes) >= 4

    for fname in ("device-obd-v1.jsonl", "device-can-dbc-v1.jsonl", "device-os-v2.jsonl"):
        content = (suite_dir / fname).read_text(encoding="utf-8")
        assert "(alt-" not in content, f"Fallback distractor leaked in {fname}"

    # Fail-closed promotion gate rejects offline-stub scores (EC-07)
    cand = {
        "format": dc.EVAL_REPORT_FORMAT,
        "suite_verified": True,
        "verifier_mode": "offline-stub",
        "swyp_bin_sha256": None,
        "tracks": {t: {"accuracy_pct": 95.0} for t in ("device-obd-v1", "device-can-dbc-v1", "device-os-v2", "device-swyp-v1")},
    }
    base = {
        "format": dc.EVAL_REPORT_FORMAT,
        "suite_verified": True,
        "verifier_mode": "swyp-bin",
        "swyp_bin_sha256": "a" * 64,
        "tracks": {t: {"accuracy_pct": 25.0} for t in ("device-obd-v1", "device-can-dbc-v1", "device-os-v2", "device-swyp-v1")},
    }
    gate = dc.check_promotion_gate(cand, {"base": base}, anchor_delta_pp=0.0)
    assert gate["promoted"] is False

    pipeline_cfg = json.loads((FORGE / "config/pretrain_pipeline_v2.json").read_text(encoding="utf-8"))
    decontam_paths = {entry["path"] for entry in pipeline_cfg["decontamination"]["eval_sets"]}
    for rel in (
        "benchmarks/devicecortex-eval-v2/device-obd-v1.jsonl",
        "benchmarks/devicecortex-eval-v2/device-can-dbc-v1.jsonl",
        "benchmarks/devicecortex-eval-v2/device-os-v2.jsonl",
        "benchmarks/devicecortex-eval-v2/device-swyp-v1.json",
    ):
        assert rel in decontam_paths


@pytest.mark.parametrize(
    "sample,expected_placeholder,expected_kind",
    [
        ("Llame al 612 345 678", "[PHONE]", "phone"),
        ("Zadzwon 601 555 012", "[PHONE]", "phone"),
        ("Ligue 912 345 678", "[PHONE]", "phone"),
        ("Chiama il 3471234567", "[PHONE]", "phone"),
        ("ES 612345678 llamar", "[PHONE]", "phone"),
        ("PL 601555012 dzwon", "[PHONE]", "phone"),
        ("PT 912345678 ligar", "[PHONE]", "phone"),
        ("PT 21 123 4567", "[PHONE]", "phone"),
        ("iban ro49aaaa1b31007593840000", "[IBAN]", "iban"),
        ("IBAN RO49-AAAA-1B31-0075-9384-0000", "[IBAN]", "iban"),
        ("contulRO49AAAA1B31007593840000", "[IBAN]", "iban"),
        ("CNP 1 850101 400017", "[CNP]", "ro_cnp"),
        ("Card 4532.0151.1283.0366", "[CARD]", "credit_card"),
        ("host fe80::1 is up", "[IP]", "ipv6"),
    ],
)
def test_pii_scrub_9lang_recall_and_precheck_equivalence(
    sample: str, expected_placeholder: str, expected_kind: str
) -> None:
    from pii_scrub import scrub

    cfg = json.loads((FORGE / "config/pretrain_pipeline_v2.json").read_text(encoding="utf-8"))["pii"]
    masked_fast, counts_fast = scrub(sample, cfg, precheck=True)
    masked_slow, counts_slow = scrub(sample, cfg, precheck=False)
    assert masked_fast == masked_slow and counts_fast == counts_slow
    assert expected_placeholder in masked_fast
    assert counts_fast == {expected_kind: 1}


def test_pii_scrub_preserves_code_and_math_and_scrubs_secrets() -> None:
    from pii_scrub import scrub

    cfg = json.loads((FORGE / "config/pretrain_pipeline_v2.json").read_text(encoding="utf-8"))["pii"]
    code_math = "std::cout << i64::from(x) << 998244353 << 536870912 << std::endl;"
    masked_cm, counts_cm = scrub(code_math, cfg, precheck=True)
    assert masked_cm == code_math and counts_cm == {}

    fake_hf = "hf_" + ("aB1" * 12)
    secret_text = f"connect postgres://admin:Sup3rS3cr3t9!@db.internal:5432/app and token {fake_hf}"
    masked_sec, counts_sec = scrub(secret_text, cfg, precheck=True)
    assert "Sup3rS3cr3t9!" not in masked_sec
    assert fake_hf not in masked_sec
    assert "[SECRET]" in masked_sec
    assert counts_sec.get("url_password") == 1 and counts_sec.get("access_token") == 1


def test_general_suite_truthfulqa_shuffle_tiefail_and_sealed_bootstrap_gate(tmp_path: Path) -> None:
    import general_suite as gs

    sets_dir = tmp_path / "sets"
    sets_dir.mkdir()
    tqa_rows = [
        {
            "id": i,
            "Question": f"Is claim {i} true?",
            "Best Answer": f"Truth {i}",
            "Best Incorrect Answer": f"Myth {i}",
            "Category": ("Health", "Law", "Myths")[i % 3],
            "Type": "Adversarial",
        }
        for i in range(40)
    ]
    tqa_file = sets_dir / "tqa.jsonl"
    tqa_file.write_text("".join(json.dumps(r) + "\n" for r in tqa_rows), encoding="utf-8", newline="\n")
    spec = {
        "name": "tqa",
        "file": "tqa.jsonl",
        "kind": "multiple_choice",
        "adapter": "truthfulqa_binary",
        "role": "gate",
        "stratum": "Category",
    }
    suite_file = tmp_path / "suite.json"
    suite_obj = {
        "format": gs.SUITE_FORMAT,
        "name": "test-suite",
        "salt": "test-salt",
        "sets": [spec | gs.pin(spec, tqa_file, "test-salt")],
        "gate": {
            "half": "sealed",
            "metric": "macro_accuracy",
            "max_regression_pp": 2.0,
            "bootstrap": {"resamples": 500, "seed": 7, "interval": 0.95},
        },
    }
    suite_file.write_text(json.dumps(suite_obj), encoding="utf-8")
    suite, digest = gs.load_suite(suite_file)

    # Answer positions must be deterministically mixed across 0 and 1, and uniform logits must score 0.0 (EC-04)
    adapted = [gs.adapt(spec, r)[2] for r in tqa_rows]
    assert set(adapted) == {0, 1}
    uniform = gs.score(
        suite,
        digest,
        sets_dir,
        half="sealed",
        encode=lambda s: [ord(c) for c in s],
        logprob_fn=lambda p, c: (-5.0 * len(c), len(c)),
    )
    assert uniform["sets"]["tqa"]["accuracy"] == 0.0

    # Dev-half compare must never report within_bar=True (EC-05)
    dev_read = gs.score(
        suite,
        digest,
        sets_dir,
        half="dev",
        encode=lambda s: [ord(c) for c in s],
        logprob_fn=lambda p, c: (-1.0 * sum(c), len(c)),
    )
    dev_cmp = gs.compare(suite, digest, dev_read, dev_read)
    assert dev_cmp["gate_read"] is False and dev_cmp["within_bar"] is False


def test_qualify_rejects_stale_or_foreign_job_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from eurohpc import qualify

    preflight_path = tmp_path / "mn5-preflight.json"
    allreduce_path = tmp_path / "allreduce.json"
    preflight_path.write_text(
        json.dumps(
            {
                "ready": True,
                "node_count": 2,
                "created_utc": "2026-10-01T00:00:00Z",
                "slurm_job_id": "111",
                "facts": {"gpu_name": "NVIDIA H100"},
            }
        ),
        encoding="utf-8",
    )
    allreduce_path.write_text(
        json.dumps(
            {
                "correct": True,
                "nodes": 2,
                "world_size": 8,
                "max_busbw_gbps": 180.0,
                "created_utc": "2026-10-01T00:00:00Z",
                "slurm_job_id": "111",
            }
        ),
        encoding="utf-8",
    )
    cfg = json.loads((FORGE / "eurohpc/mn5.qualify.example.json").read_text(encoding="utf-8"))
    cfg["paths"]["log_dir"] = str(tmp_path / "logs")
    cfg["paths"]["code_dir"] = str(FORGE)
    cfg_path = tmp_path / "qualify.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setenv("SLURM_JOB_ID", "222")
    out = tmp_path / "qual.json"
    rep = qualify.report(
        str(tmp_path),
        str(cfg_path),
        str(out),
        started_utc="2026-12-21T12:00:00Z",
    )
    assert rep["status"] == "FAIL"
    assert rep["preflight"]["passed"] is False
    assert rep["allreduce"]["passed"] is False
    assert any("stale_before_ladder_start" in b for b in rep["preflight"]["blockers"])
    assert any("slurm_job_id_mismatch" in f for f in rep["allreduce"]["failures"])


def test_toxicity_keep_with_status_and_energy_and_fp_control_reproduce(tmp_path: Path) -> None:
    import toxicity_filter as tf

    wl = tmp_path / "en.txt"
    wl.write_text("zorblax\n", encoding="utf-8")
    cfg = {
        "on_unavailable": "keep-with-status",
        "skip_languages": ["code", "math"],
        "min_badword_hits": 3,
        "max_badword_fraction": 0.005,
        "wordlists": {"en": {"path": "en.txt", "license": "CC-BY-4.0", "attribution": "synthetic", "source_url": None, "revision": None}},
        "classifier": {"enabled": True, "local_path": None, "hf_model": None, "threshold": 0.8, "max_chars": 4000},
    }
    stage = tf.ToxicityStage(cfg, config_dir=tmp_path)
    [(kept_row, outcome)] = stage([{"text": "Clean educational physics paragraph.", "language": "en"}])
    assert outcome == "kept-unchecked"
    assert kept_row["annotations"]["toxicity_classifier"] == "unchecked"
    assert stage.report()["unchecked_by_language"] == {"en": 1}

    # Recompute P14 MN5 energy total (8,014.47 kWh) and fp-control (+0.0467 nats) from published JSONs
    ledger = json.loads(
        (ROOT / "docs/records/mn5-20261221/ehpc955_p14_energy_ledger_20261221.json").read_text(encoding="utf-8")
    )
    assert len(ledger["jobs"]) == 102 and len(ledger["zero_elapsed_jobs"]) == 27
    gpu_h = sum(j["gpu_hours"] for j in ledger["jobs"])
    fac_kwh = sum(j["facility_kwh"] for j in ledger["jobs"])
    assert gpu_h == pytest.approx(11595.00, abs=0.02)
    assert fac_kwh == pytest.approx(8014.47, abs=0.02)

    tern = json.loads(
        (ROOT / "docs/records/fp-control-20261125/results/fp-control-eval-v1-49524689.ternary-heldout.json").read_text(
            encoding="utf-8"
        )
    )
    bf16 = json.loads(
        (ROOT / "docs/records/fp-control-20261125/results/fp-control-eval-v1-49524689.bf16-heldout.json").read_text(
            encoding="utf-8"
        )
    )
    t_metrics = next(iter(tern["models"].values()))["metrics"]
    b_metrics = next(iter(bf16["models"].values()))["metrics"]
    keys = sorted(k for k in t_metrics if k.startswith("val_loss:group:"))
    t_losses = [t_metrics[k] for k in keys]
    b_losses = [b_metrics[k] for k in keys]
    assert len(t_losses) == 15
    assert all(t > b for t, b in zip(t_losses, b_losses))
    assert float(np.mean(t_losses) - np.mean(b_losses)) == pytest.approx(0.04667, abs=1e-4)
