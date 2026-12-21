# Full-precision control evaluation on MN5: job 49524689 (2026-11-29)

- **Scope.** Evaluates the completed matched EuroHPC MN5 pair (`EHPC-AIF-2026FL01-1157`, 20.0B identical tokens in identical Feistel-shuffled order from `imc-genesis-3b-v3`, 221.70 H100 GPU-h total training):
  - `fp-control-ternary-v1` (job `49399431`, 1.58-bit native ternary, peak LR `1.2e-3`, `imc.pt` sha256 `c0605e501c59c04370bbe9b720b3bbb4f4ba6f535653c75f4703493f7a046b6b`, training `val_loss 2.1138` / `ppl 8.28`)
  - `fp-control-bf16-v1` (job `49399432`, full-precision bf16 weights, peak LR `4e-4`, `imc.pt` sha256 `333f61a9b50cd2cddae576b4e31edd39a1e983439552202866756317e1d7b6ae`, training `val_loss 2.0635` / `ppl 7.87`)
- **Job.** `fpc-eval-v1`, 1 exclusive MN5 ACC node (`acc_debug`, 4 × H100), `--time=00:30:00`, staged script [fpc-eval-v1-49524689.sbatch](fpc-eval-v1-49524689.sbatch) (`sha256: 1b8cc427551eb702...`), code tree `$IMC/code/ilaria-6d1b1bc0` (`code.SHA256SUMS: 17199a196d67249f...`). All 13 input pins + code tree verified via `sha256sum -c` before GPU execution.
- **Run.** `COMPLETED`, exit `0:0`, elapsed `00:12:47` (**`0.85 H100 GPU-h`**). `passed: true`, `problems: []`.
- **Files (copied from `$IMC/runs/fp-control-eval-v1/`):**
  - [fp-control-eval-v1-49524689.summary.json](fp-control-eval-v1-49524689.summary.json) (`75e1bc9b0e434cbc...`)
  - [fp-control-eval-v1-49524689.ternary-heldout.json](fp-control-eval-v1-49524689.ternary-heldout.json) (`07bce6755e07dd6e...`)
  - [fp-control-eval-v1-49524689.bf16-heldout.json](fp-control-eval-v1-49524689.bf16-heldout.json) (`cc934b3e751d1edb...`)
  - [fp-control-eval-v1-49524689.ternary-gsv1.json](fp-control-eval-v1-49524689.ternary-gsv1.json) (`d815fb10c9b71b0c...`)
  - [fp-control-eval-v1-49524689.bf16-gsv1.json](fp-control-eval-v1-49524689.bf16-gsv1.json) (`ee8ee0c5ee88976c...`)
  - [fp-control-eval-v1-49524689.predecay-gsv1.json](fp-control-eval-v1-49524689.predecay-gsv1.json) (`6b15ed6444e30433...`)
  - [fp-control-eval-v1-49524689.final-gsv1.json](fp-control-eval-v1-49524689.final-gsv1.json) (`d35cd4047bf731d1...`)
  - [fp-control-eval-v1-49524689.compare-ternary-vs-bf16.json](fp-control-eval-v1-49524689.compare-ternary-vs-bf16.json) (PC paired bootstrap via `forge/general_suite.py compare`, 10,000 resamples, seed `20261110`)

## 1. `heldout-trunk-v1` (15 clean domains, 7,868,160 tokens, evalset `0b92909f...`)

Mean NLL per token (nats) and next-token accuracy across 256 windows of 2,049 tokens per domain. Genesis-1B final (494B tokens, ternary, job `49205140`) is shown alongside for token-scale context.

| Group | Ternary 20B NLL | bf16 20B NLL | Gap (ternary - bf16) | Ternary Top-1 | bf16 Top-1 | Genesis-1B Final (494B, `49205140`) |
|---|---:|---:|---:|---:|---:|---:|
| books | 3.0198 | 2.9730 | +0.0468 | 0.4171 | 0.4237 | 2.7966 |
| de | 2.7263 | 2.6738 | +0.0525 | 0.4685 | 0.4775 | 2.5224 |
| en | 2.6475 | 2.6000 | +0.0475 | 0.4616 | 0.4682 | 2.4470 |
| es | 2.6535 | 2.6133 | +0.0402 | 0.4607 | 0.4661 | 2.4803 |
| fr | 2.5463 | 2.5032 | +0.0432 | 0.4770 | 0.4838 | 2.3803 |
| it | 2.7086 | 2.6541 | +0.0545 | 0.4621 | 0.4702 | 2.5252 |
| maths | 2.0490 | 1.9835 | +0.0655 | 0.5608 | 0.5739 | 1.8730 |
| nl | 2.6705 | 2.6203 | +0.0503 | 0.4667 | 0.4751 | 2.4178 |
| papers | 1.9358 | 1.8945 | +0.0413 | 0.5745 | 0.5814 | 1.7697 |
| pdf_en | 2.7123 | 2.6718 | +0.0405 | 0.4553 | 0.4614 | 2.5186 |
| pdf_ro | 2.7736 | 2.7393 | +0.0343 | 0.4569 | 0.4621 | 2.5189 |
| pl | 2.5224 | 2.4708 | +0.0516 | 0.5050 | 0.5131 | 2.3265 |
| pt | 2.5986 | 2.5572 | +0.0414 | 0.4760 | 0.4822 | 2.3861 |
| ro | 2.7076 | 2.6556 | +0.0521 | 0.4578 | 0.4657 | 2.6485 |
| ro_mt | 2.6156 | 2.5772 | +0.0384 | 0.4710 | 0.4771 | 2.3622 |
| **Unweighted mean** | **2.5925** | **2.5458** | **+0.0467** | **0.4741** | **0.4814** | **2.3982** |

## 2. `general-suite-v1` (`dev` half, suite `3d477b9d...`)

| Model | ARC-Challenge (586) | TruthfulQA binary (395) | Macro Accuracy (gate sets) | `continual_regression` (128, mean logprob) |
|---|---:|---:|---:|---:|
| `fp-control-ternary-v1` (20B) | 27.99% | 41.52% | **34.75%** | -6.1672 |
| `fp-control-bf16-v1` (20B) | 28.50% | 37.22% | **32.86%** | -6.7833 |
| `genesis-1b-predecay` (436.2B) | 29.69% | 42.53% | **36.11%** | -5.1546 |
| `genesis-1b-final` (494B) | 33.45% | 38.99% | **36.22%** | -5.3550 |

- **Paired bootstrap (`forge/general_suite.py compare`, `fp-control-bf16-v1` baseline vs `fp-control-ternary-v1` candidate, 10,000 resamples, seed `20261110`):**
  - `regression_pp`: **`-1.896 pp`** (ternary is `+1.90 pp` higher on macro accuracy), 95% CI **`[-3.98, +0.10] pp`**, `within_bar: true` (`bar_pp: 2.0`).
  - `science_arc_challenge`: `+0.51 pp` regression (`73` flips, NLL change `-0.0243`).
  - `general_truthfulqa`: `-4.30 pp` regression (ternary `+4.30 pp` higher, `37` flips).
  - `continual_regression`: `+0.6161` higher mean logprob for ternary (`-6.1672` vs `-6.7833`).

## 3. Reading

1. **Quantization tax at IMC-1B / 20B tokens is tightly bounded:** `+0.0467` nats/token unweighted mean across all 15 clean held-out domains (`+4.78%` perplexity; range `+0.0343` on `pdf_ro` to `+0.0655` on `maths`), matching the `+0.0503` nats training-validation gap measured on `imc-genesis-3b-v3` (`2.1138` vs `2.0635`), in exchange for a 10× smaller ternary weight body (~0.17 GB vs ~1.74 GB).
2. **Downstream parity at 20B tokens:** on `general-suite-v1` dev, ternary matches bf16 on ARC-Challenge (`-0.51 pp`, within noise) and leads on TruthfulQA (`+4.30 pp`) and `continual_regression` (`+0.616` logprob), for a `-1.90 pp` macro regression (`95% CI [-3.98, +0.10] pp`).
3. **Token scale dominates precision:** Genesis-1B final (ternary, 494B tokens) reaches `2.3982` mean NLL on the exact same 15-domain evalset — `0.1476` nats *below* the 20B bf16 control (over 3× larger than the ternary-vs-bf16 gap) and `33.45%` on ARC-Challenge (`+5.0 pp` above 20B bf16).
4. **Remaining optional read:** `general-suite-v2` (24 multilingual sets) + `s6-metrics-v1` (`code`, `maths`, `ro`) can be appended in a single ~2.5 H100 GPU-h `s6-read` job once the 55 MB `general-suite-v2` + `s6-metrics-v1` directories are copied from the other workstation (neither this PC nor `cloud-pc-abel` holds the post-Nov-18 freeze files).
