# Ilaria MicroCortex (`IMC-1B`) — EuroHPC Open Recipes, Evaluation Utilities & Reconciled Results

Public open-source release (**Apache-2.0**, [`https://github.com/Swypik-Tehnology/ilaria-eurohpc`](https://github.com/Swypik-Tehnology/ilaria-eurohpc)) of the standalone multi-node EuroHPC Slurm/container launcher & qualification recipes, 9-language PII & word-list toxicity filtering modules, benchmark & promotion-gate verification utilities, `TritPack20` ternary weight packing specification & codec (`1.60 bits/trit` stored; `~2.49 bits/parameter` full bundle including the `int8` tied embedding), EU AI Act Art. 53 transparency Model Card, and internally verified & Slurm-reconciled EuroHPC Final Report & JSON run/energy ledgers for **Ilaria MicroCortex (`IMC`)**, trained from random initialization by **Swypik-Tehnology (THERAPIUM GROUP S.R.L.)**.

## Contents

- [`docs/MODEL_CARD_IMC_1B.md`](docs/MODEL_CARD_IMC_1B.md) — Public EU AI Act Art. 53(1)(d) training-data summary, `S7` checkpoint lineage disclosure (initialized from `genesis-1b-predecay` `cc826580`, `436.2B` `Genesis` tokens), GDPR Art. 6(1)(f) & `Corpus v4` PII scrubber remediation notes, estimated `P14` energy ledger, capability (`P8`), bias/word-list toxicity (`P13`), and off-cluster `ilaria-pii-probe-v2` (`P12` / `IC-1`) Model Card.
- [`docs/records/mn5-20261221/FINAL_REPORT_EHPC-AIF-2026FL01-1157_V2.md`](docs/records/mn5-20261221/FINAL_REPORT_EHPC-AIF-2026FL01-1157_V2.md) — Internally verified & Slurm-reconciled Final Report for EuroHPC AI Factory allocation **`EHPC-AIF-2026FL01-1157`** (MareNostrum 5 ACC, BSC-CNS), accompanied by:
  - [`ehpc955_p14_energy_ledger_20261221.json`](docs/records/mn5-20261221/ehpc955_p14_energy_ledger_20261221.json) — Complete `129`-job (`102` non-zero GPU-job, `11,595.00 H100 GPU-h` / `231.90 CPU khours` / `8,014.47 kWh` estimated facility energy) Slurm & `P14` energy ledger.
  - [`pii-probe-v2/`](docs/records/mn5-20261221/pii-probe-v2/SUMMARY_IC1_PII_V2.json) — Per-checkpoint off-cluster `ilaria-pii-probe-v2` safety receipts across `21` MareNostrum 5 and MeluXina checkpoints (with per-category attempt denominators and runtime bindings).
  - [`receipts/`](docs/records/mn5-20261221/receipts/mn5-s7-trunk-1t-2k-8n-v1.run.state.json) — Checkpoint publication provenance records (`*.checkpoint.publish.json`, where the `"signature"` object holds SHA-256 training/lineage digests rather than a cryptographic signature), `1.00T` `S7` segment completion state, Swyp RFT receipts, and hardware-attributed CPU AVX2 & CUDA `dp4a` `TritPack20` runtime benchmarks.
  - [`docs/records/fp-control-20261125/results/`](docs/records/fp-control-20261125/results/fp-control-eval-v1-49524689.md) — Matched `20.0B`-token ternary (`log2(3) ≈ 1.585`-bit weight entropy) vs `BF16` controlled drift evaluation (`+0.0467 nats/token` across `15 / 15` held-out domains).
  - [`docs/records/meluxina-20261210/`](docs/records/meluxina-20261210/meluxina_stage1_5_energy_ledger.json) & [`docs/records/errata-20261216/evidence/`](docs/records/errata-20261216/evidence/turbo-bench/turbo-bench-h100-49588979.json) — Supporting `P5`, `P6`, `P8`, `P13`, `BTX 8×1B`, `NeuralThalamusRouter`, `8K` long-context, JUPITER 19-node mesh, and redacted WAN routing JSON receipts cited by the Model Card and Final Report.
- [`docs/architecture/TRITPACK20_V1.md`](docs/architecture/TRITPACK20_V1.md) — `TritPack20` v1 binary container and `20`-trits-per-`u32` (`1.60 bits/trit`) packing specification.
- [`benchmarks/devicecortex-eval-v2/`](benchmarks/devicecortex-eval-v2/manifest.json) — Frozen length-balanced `DeviceCortex-v2` OBD-II, CAN/DBC, Linux/OS, and formal `Swyp` contract benchmark suite (SHA-256 verified over LF bytes).

## Reproducibility Scope: Standalone Modules vs Proprietary Core

Every Python module shipped in [`forge/`](forge/) imports and executes standalone without private dependencies (continuously verified on Linux and Windows in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) via [`tests/test_public_release.py`](tests/test_public_release.py)):

1. **Standalone runnable in this repository (`pytest` verified):**
   - `forge/pii_scrub.py` & `forge/config/pretrain_pipeline_v2.json` — 9-EU-language PII detector & pre-tokenization scrubber (`email`, `ipv4`, `ipv6`, `iban`, `pl_account`, `ro_cnp`, `credit_card`, `phone`, `phone_nanp`, `phone_labeled`).
   - `forge/toxicity_filter.py` — Per-language `LDNOOBW` word-list filter and `keep-with-status` classifier availability tracker.
   - `forge/general_suite.py` & `forge/config/general_suite_v1.json` — Deterministic `dev`/`sealed` benchmark splitter, hash-shuffled `TruthfulQA-binary` & tie-fail scorer, and `10,000`-resample paired bootstrap `compare` gate.
   - `forge/devicecortex_eval.py` — `freeze`, `verify-manifest`, and fail-closed `check_promotion_gate` (`swyp-bin` enforced) for `benchmarks/devicecortex-eval-v2/`.
   - `forge/eurohpc_compliance_eval.py` — `P14` Slurm/TDP energy calculator (`compute_eurohpc_energy_report`), `ilaria-pii-probe-v2` completion scanner, deobfuscated `LDNOOBW` word-list scorer, and `NaN`-aware `FP8` vs `BF16` loss comparator.
   - `forge/export_tritpack20.py` — Exact `TritPack20` `u32` ternary bit-packing & unpacking codec (`pack_trits_to_u32`, `unpack_u32_to_trits`).
   - `forge/eurohpc/{launch,qualify,preflight,stage,contract,bounded_log}.py` & `*.example.json` — Slurm job renderer, node preflight, all-reduce qualification, NVMe shard stager, and job-bound qualification report verifier for **MareNostrum 5 ACC** (`H100`), **MeluXina GPU** (`A100`), and **LUMI-G** (`MI250X` ROCm).
2. **Proprietary core not distributed in this repository (`Swypik-Tehnology/ilaria`):**
   - Core neural architecture, pre-training loop, tokenizer runtime, and mesh/inference daemons (`forge/imc_model.py`, `forge/train_ilaria.py`, `forge/hf_tokenizer.py`, `forge/dataset_manifest.py`, `forge/shard_data.py`, `cmd/ilaria-infer`, `cmd/myriad-net`, and `swyp`) as well as trained checkpoint weights (`*.pt`, `*.tritpack20`) are proprietary to THERAPIUM GROUP S.R.L. CLI subcommands that run live neural forward passes (`general_suite.py score`, `devicecortex_eval.py eval/rft`, `eurohpc_compliance_eval.py --checkpoint`, `export_tritpack20.py --checkpoint`) require an internal `Swypik-Tehnology/ilaria` checkout and checkpoint weights.

### Running the Verification Suite Locally

```bash
pip install -e ".[test]"
pytest -q
```

*(Note on line endings: all SHA-256 digests in `benchmarks/devicecortex-eval-v2/manifest.json` and `docs/records/**` are computed over Unix `LF` bytes, enforced across platforms by [`.gitattributes`](.gitattributes).)*

## EuroHPC Acknowledgements

We gratefully acknowledge the **EuroHPC Joint Undertaking** for awarding access to:
- **MareNostrum 5 ACC** at Barcelona Supercomputing Center (`BSC-CNS`): `EHPC-AIF-2026FL01-1157` and `EHPC-AIF-2026LS21-082`;
- **MeluXina GPU** at LuxProvide: `EHPC-AIF-2026FL01-1346`;
- **JUPITER Booster** at Jülich Supercomputing Centre (`JSC`): `EHPC-BEN-2026B11-130`;
- **LUMI-G** at CSC — IT Center for Science: `EHPC-AIF-2026PG01-2467`.

## License

All files in this repository are released under the [Apache License, Version 2.0](LICENSE); see [NOTICE](NOTICE) for attribution, open benchmark scope, and proprietary weight exclusions, and [SECURITY.md](SECURITY.md) for vulnerability disclosure.
