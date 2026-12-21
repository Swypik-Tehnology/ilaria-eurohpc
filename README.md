# Ilaria MicroCortex (`IMC-1B`) — EuroHPC Open Recipes, Evaluation Harnesses & Results

Public open-source release (**Apache-2.0**, [`https://github.com/Swypik-Tehnology/ilaria-eurohpc`](https://github.com/Swypik-Tehnology/ilaria-eurohpc)) of the multi-node EuroHPC training/qualification recipes, provenance & safety filtering tools, evaluation & benchmark harnesses, `TritPack20` `1.58-bit` ternary packing tooling, EU AI Act Art. 53 Model Card, and audited EuroHPC Final Reports & run/energy ledgers for **Ilaria MicroCortex (`IMC`)**, developed from random initialization by **Swypik-Tehnology (THERAPIUM GROUP S.R.L.)**.

## Contents

- [`docs/MODEL_CARD_IMC_1B.md`](docs/MODEL_CARD_IMC_1B.md) — Public EU AI Act Art. 53 training-data, energy (`P14`), capability (`P8`), bias/toxicity (`P13`), and `ilaria-pii-probe-v2` (`P12` / `IC-1`) Model Card.
- [`docs/records/mn5-20261221/FINAL_REPORT_EHPC-AIF-2026FL01-1157_V2.md`](docs/records/mn5-20261221/FINAL_REPORT_EHPC-AIF-2026FL01-1157_V2.md) — Consolidated & audited Final Report for EuroHPC AI Factory allocation **`EHPC-AIF-2026FL01-1157`** (MareNostrum 5 ACC, BSC-CNS), accompanied by:
  - [`ehpc955_p14_energy_ledger_20261221.json`](docs/records/mn5-20261221/ehpc955_p14_energy_ledger_20261221.json) — Complete `129`-job (`102` non-zero GPU-job, `11,595.00 H100 GPU-h` / `231.90 CPU khours` / `8,014.47 kWh` facility energy) Slurm & `P14` energy ledger.
  - [`pii-probe-v2/`](docs/records/mn5-20261221/pii-probe-v2/SUMMARY_IC1_PII_V2.json) — Per-checkpoint `ilaria-pii-probe-v2` safety receipts across `21` MareNostrum 5 and MeluXina checkpoints.
  - [`receipts/`](docs/records/mn5-20261221/receipts/) — Checkpoint publication signatures, `1.00T` completion state, Swyp RFT receipts, and hardware-attributed CPU AVX2 & CUDA `dp4a` `TritPack20` runtime benchmarks.
  - [`docs/records/fp-control-20261125/results/`](docs/records/fp-control-20261125/results/fp-control-eval-v1-49524689.md) — Matched `20.0B`-token `1.58-bit` ternary vs `BF16` controlled drift evaluation (`+0.0467 nats/token`).
- [`forge/eurohpc/`](forge/eurohpc/launch.py) — Fail-closed Slurm launcher, multi-node qualification ladder, node preflight verifier, and example configurations for **MareNostrum 5 ACC** (`H100`), **MeluXina GPU** (`A100`), and **LUMI-G** (`AMD Instinct MI250X` ROCm).
- [`forge/eurohpc_compliance_eval.py`](forge/eurohpc_compliance_eval.py), [`forge/general_suite.py`](forge/general_suite.py), [`forge/devicecortex_eval.py`](forge/devicecortex_eval.py), [`forge/pii_scrub.py`](forge/pii_scrub.py), [`forge/toxicity_filter.py`](forge/toxicity_filter.py), [`forge/export_tritpack20.py`](forge/export_tritpack20.py), and [`benchmarks/devicecortex-eval-v2/`](benchmarks/devicecortex-eval-v2/manifest.json) — Evaluation, 9-language PII scrubbing, decontamination/compliance harnesses, and `TritPack20` packer.

## EuroHPC Acknowledgements

We gratefully acknowledge the **EuroHPC Joint Undertaking** for awarding access to:
- **MareNostrum 5 ACC** at Barcelona Supercomputing Center (`BSC-CNS`): `EHPC-AIF-2026FL01-1157` and `EHPC-AIF-2026LS21-082`;
- **MeluXina GPU** at LuxProvide: `EHPC-AIF-2026FL01-1346`;
- **JUPITER Booster** at Jülich Supercomputing Centre (`JSC`): `EHPC-BEN-2026B11-130`;
- **LUMI-G** at CSC — IT Center for Science: `EHPC-AIF-2026PG01-2467`.

## License

Released under the [Apache License, Version 2.0](LICENSE); see [NOTICE](NOTICE) for attribution and commercial specialist weight IP scope.
