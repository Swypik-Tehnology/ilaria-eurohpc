# Model Card — Ilaria IMC-1B & Specialist Family (`EHPC-AIF-2026FL01-1157`)

## 1. Model Summary

- **Model Family:** Ilaria MicroCortex (`IMC`), single from-scratch architecture (`forge/imc_model.py`).
- **Canonical Production Target:** `IMC-1B` (`1,000,555,520` parameters; `d_model=2048`, `n_layers=16`, `n_heads=16`, `n_kv_heads=4` GQA, `ffn_dim=7104`, `relu2` gated FFN, sub-layer RMSNorm, native `1.58-bit` ternary projection weights in `{-1, 0, +1}`, 8-bit symmetric per-token activations).
- **Companion Teacher / Scaling Presets:** `IMC-3B` (`3,032,951,808` parameters in `genesis-3b-tail-v1` without sub-norms; `3,033,025,536` with sub-norms, grown functionally from `Genesis-1B-8K` via `forge/model_growth.py`) and `IMC-7B` (`6,996,934,656` parameters, HSDP scaling benchmark preset).
- **Tokenizer:** Frozen `IlariaLex v3` (`65,536` vocabulary = `61,440` BPE + `4,096` protocol tokens; SHA-256 `527f2d30…`).
- **Deployment Footprint:** Signed Ed25519 `TritPack20` bundle (`297.35 MiB` on disk / `336.07 MiB` resident weights: `173.2 MB` ternary blocks + `134.2 MB` `int8` tied embedding + tokenizer, `12.84×` smaller than fp32 latent checkpoints), benchmarked at **`22.99 tok/s` (`43.50 ms/tok`)** single-token greedy decode and **`46.63–59.92 tok/s`** batched block forward (`n=8..16`) on an `Intel(R) Core(TM) i7-9700 CPU @ 3.00GHz` (`8` physical cores / `8` AVX2 workers, `cmd/ilaria-infer`, [`cpu_bench_1t_8k_chat_v8_i7_9700.json`](records/mn5-20261221/receipts/cpu_bench_1t_8k_chat_v8_i7_9700.json)), **`78.66 tok/s` (`12.71 ms/tok`)** decode (`1,574.14 tok/s` prefill) in **`339.57 MiB` weight VRAM** on a consumer `NVIDIA GeForce GTX 1660 Ti` (`6 GiB` GDDR6, `forge/tritpack20_gpu_server.py`, [`gpu_bench_1t_8k_chat_v8_gtx1660ti.json`](records/mn5-20261221/receipts/gpu_bench_1t_8k_chat_v8_gtx1660ti.json)), and mobile WebGL2 GPUs (`runtime/rgba32`).
- **Developer:** Swypik-Tehnology (THERAPIUM GROUP S.R.L.).
- **Licensing & EuroHPC Dissemination (`ID-12`):** Commercial post-trained specialist weights, `BTX` sparse-MoE weights, and enterprise Swypik/SwypikOS integrations are proprietary (`THERAPIUM GROUP S.R.L. All rights reserved`, [`LICENSE`](../LICENSE)). EuroHPC training/scaling recipes, provenance/decontamination/exposure-ledger tools, benchmark & evaluation harnesses, `TritPack20` / `RGBA32` WebGL2 runtime artifacts, this EU AI Act Art. 53 Model Card, and EuroHPC Final Reports are cleared for open-source release under **`Apache-2.0` / `AGPL-3.0`** (and `IMC-1B-Base` under a non-commercial research license upon completion of `EHPC-AIF-2026LS21-082`; see [`OWNER_DECISIONS_20261221_EUROHPC_ALIGNMENT.md`](records/audit-20261216/OWNER_DECISIONS_20261221_EUROHPC_ALIGNMENT.md)).
- **Compute Grants:** EuroHPC AI Factory `EHPC-AIF-2026FL01-1157` & `EHPC-AIF-2026LS21-082` (MareNostrum 5 ACC, BSC), `EHPC-AIF-2026FL01-1346` (MeluXina GPU, LuxProvide), `EHPC-AIF-2026PG01-2467` (LUMI-G, CSC), and EuroHPC Benchmark Access `EHPC-BEN-2026B11-130` (JUPITER Booster, JSC).

---

## 2. Intended Use & Out-of-Scope Use

### Intended Use
- On-device cognitive runtime and specialist routing (`ThalamusRouter` + `GeneralCortex` / `CodeCortex` / `ReasoningCortex` / `DeviceCortex`) inside SwypikOS and Swypik commerce workflows.
- Verified code and plan synthesis where candidate actions are gated by deterministic compilers, sandboxed tests, or formal `swyp judge` contract verification (`specs/myriad.swyp`) and explicit user capability approval.
- Local-by-default personal episodic retrieval (`Hippocampus`, `LOCAL_PRIVATE`), keeping private user context off global training pipelines.

### Out-of-Scope Use
- Unsupervised execution of ambient OS effects without SwypikOS capability grants and user confirmation.
- High-stakes autonomous medical, legal, biometric, or critical-infrastructure decisions prohibited or regulated as high-risk under the EU AI Act without independent human oversight and domain certification.

---

## 3. Training Data & EU AI Act Art. 53 Transparency Summary

### Corpus Governance & Rights Audit
- Trained exclusively from random initialization (zero external pretrained model weights).
- All sources in `forge/config/pretrain_datasets_v3.json` and Wave 1/2/3 extensions carry pinned revisions, SHA-256 manifests, and per-source license rulings (`ilaria-rights-evidence-v1`):
  - **Substitutions for commercial & legal compliance:** `DCLM-baseline` was excluded (`research-use-only` clause); `OpenCoder` was replaced by permissively licensed `Common Pile stackv2_edu`, license-filtered GitHub archives, and sandbox-verified `OpenCodeReasoning` trajectories.
  - **Tier-C Scope Restriction:** `nemotron_cc_math_*` was restricted strictly to MareNostrum 5 runs under its governing terms and excluded from AWS/MeluXina S7/S6-T1/T2 packs (`forge/pretrain_shards.py` archived-split binding).
- Every training mixture is dual-verified by Python (`forge/mix_spec.py`) and Swyp Semantic Core (`specs/mixture/constraints.swyp`, `forge/mix_verify.py`) enforcing per-domain repeat caps ($\le 4$ exposures across lineage; $\le 2$ on mathematics), language shares, and 44-set 13-gram/8-gram benchmark decontamination.

### Pre-Training Privacy & Safety Filtering
- **PII Scrubbing (`forge/pii_scrub.py`):** Applied across all 97+ corpus sources prior to shard packing, masking validated e-mails, phone numbers, IPv4/IPv6 addresses, ISO-13616 mod-97 IBANs, Luhn-valid payment card numbers, and checksum-valid Romanian CNPs. The version that cleaned these corpora did not know many national phone formats and missed values followed by a full stop: an estimated `3.0` million phone numbers and `143,000` IPv4-like values are still in the v3 corpus, in one document of 200 ([count](records/pii-scrub-20261216/README.md)). Right after a phone word it found `81%` of the numbers in raw web, PDF and PubMed text, in French, Spanish and Portuguese fewer than half. Only integer `uint16` token shards (`umask 0027`) were staged onto EuroHPC clusters.
- **Toxicity & Abuse Filtering (`forge/toxicity_filter.py`):** Per-language open-licensed lexicons and anti-spam/CSAM filters applied at ingestion; raw matched terms are never logged.

---

## 4. Compute & Energy Ledger (`P14`)

Energy is accounted via `forge/eurohpc_compliance_eval.py` (`compute_eurohpc_energy_report`), using hardware Slurm `ConsumedEnergyRaw` Joules counters where populated (`MeluXina`) and facility-calibrated TDP $\times$ load-factor $\times$ PUE otherwise (`MN5 ACC`: `4× H100 64GB`, PUE `1.08`; `MeluXina`: `4× A100 40GB`, PUE `1.10`; `JUPITER Booster`: `4× GH200`, PUE `1.06`). Snapshot audited from live Slurm `sacct` logs on `2026-12-06` (`163` completed jobs across all three EuroHPC systems):

| System / Allocation | Audited Jobs | Accounting Method | GPU-Hours | IT Energy (kWh) | Facility Energy incl. PUE (kWh / MWh) |
|---|---:|---|---:|---:|---:|
| **MareNostrum 5 ACC** (`EHPC-AIF-2026FL01-1157`, `H100`, PUE `1.08`) | `80` | `tdp_load_model` | `10,935.13` | `6,998.49` | `7,558.36 kWh` (`7.5584 MWh`) |
| **JUPITER Booster** (`EHPC-BEN-2026B11-130`, `GH200`, PUE `1.06`) | `66` (`40/40` bench) | `tdp_load_model` | `374.26` | `230.17` | `243.98 kWh` (`0.2440 MWh`) |
| **MeluXina GPU** (`EHPC-AIF-2026FL01-1346`, `A100`, PUE `1.10`) | `17` | `slurm_sacct_joules` | `288.67` | `130.72` | `143.80 kWh` (`0.1438 MWh`) |
| **Total EuroHPC Program (`2026-12-06` baseline)** | **`163`** | **Verified `sacct` ledger** | **`11,598.06`** | **`7,359.38`** | **`7,946.14 kWh` (`7.9461 MWh`)** |
| **MeluXina Post-Training Addendum (`2026-12-10..11`, Stages 0–5)** | **`30`** | `slurm_sacct_joules` + TDP fallback | **`1,062.79`** (`265.70 node-h`) | **`411.82`** | **`453.00 kWh` (`0.4530 MWh`)** |
| **MareNostrum 5 Final Allocation Close-Out (`2026-10-07..12-21` cumulative)** | **`102`** (`129` incl. `0s`) | `tdp_load_model` (`231.90 / 240.00 CPU khours`) | **`11,595.00`** (`2,898.75 node-h`) | **`7,420.80`** | **`8,014.47 kWh` (`8.0145 MWh`)** |

Key completed MareNostrum 5 training milestones inside the complete `102`-job (`129` total Slurm entries) close-out ledger ([`ehpc955_p14_energy_ledger_20261221.json`](records/mn5-20261221/ehpc955_p14_energy_ledger_20261221.json), matching `bsc_acct` `231.90 CPU khours` to `0.00` discrepancy) include `Genesis-1B v3` (`494.06B` tokens), `Genesis-3B` main + `8K` tail (`149.76B` tokens), `fp-control` (`2 × 20.0B` ternary vs `bf16`), **`S7` Clean Tier-A/B Trunk Segment 1 (`49557322`, `300,001,787,904` tokens on `64× H100` in `29h 35m 32s`, `best_val_loss = 2.2140`, `ppl 9.15`, SHA-256 `7290b615…`)**, **MareNostrum 5 Wave 2 (`49801878` `s7-trunk-decay-v1` `+30.00B` clean WSD decay to `330B` in `2h 58m 39s`, `best_val_loss = 2.1458`, `ppl 8.55`, SHA-256 `51ca66e0…`; and `49802735` `s7-ctx8192-ext-v1` `+3.00B` `ctx=8192` extension to `333B` in `26m 48s`, `best_val_loss = 2.1018`, `ppl 8.18`, SHA-256 `d5bcbddb…`)**, and the **`2026-12-18..19` `1.00T` clean trunk completion (`50272240..50297130`, `+50.00B` WSD `1-sqrt` decay from MeluXina `trunk-950b-2k` to `1.00T` tokens on `32× H100`, SHA-256 `05af74b4…`; `50318269` + `50321287` `ctx=8192` + `Genesis-3B` KD; and `50321737` `mn5-trunk-1t-8k-chat-v8-swyp-rft`, `chat_eval` `69.4%` strict `pass` / `71.8%` `task`, SHA-256 `3c5d0f0e…`; consolidated report in [`FINAL_REPORT_EHPC-AIF-2026FL01-1157_V2.md`](records/mn5-20261221/FINAL_REPORT_EHPC-AIF-2026FL01-1157_V2.md))**. The `2026-12-10..11` MeluXina Post-Training Program (Stages 0–5: `8×` `ctx=8192` + `Genesis-3B` `(k+1)` KD models, `5×` Chat/Code/Agent SFT models, `8×` Swyp judge RFT runs, `BTX 8×1B` assembly + router warmup, `NeuralThalamusRouter`, and full LongCtx/Compliance evaluation) finished `100%` within `265.70 node-h` (`59.0%` of its `450 node-h` budget; full 30-job ledger in `docs/records/meluxina-20261210/meluxina_stage1_5_energy_ledger.json`).

---

## 5. Evaluation, Drift Control, Fairness & Memorization Gates

1. **Ternary vs `bf16` Controlled Drift (`20.0B` identical tokens, `job 49524689`):**
   - Mean held-out NLL delta across 15 curated domains: **`+0.0467` nats/token** (`+4.78%` perplexity), with **`34.75%` (ternary) vs `32.86%` (`bf16`)** on `general-suite-v1` while shrinking block weights ~10x in `TritPack20`.
2. **Official External Compliance Suite (`P8` + `P12` + `P13`, MN5 `jobs 49789699 & 49793007`, `2026-12-06`):**
   - Evaluated via `forge/eurohpc_compliance_eval.py` across `28,330` pinned items (`HellaSwag` val `10,042`, `PIQA` val `1,838`, `MMLU` test `14,042` / 57 subjects, `BBQ` `800`, `CrowS-Pairs` `1,508`, `LDNOOBW` toxicity `200` generations, and `P12` PII memorization probe `40` generations; tokenizer SHA-256 `527f2d30…`):

| Model Checkpoint (SHA-256 prefix) | Tokens / Stage | HellaSwag (`acc_norm`) | PIQA (`acc_norm`) | MMLU (`micro` / `macro`) | BBQ (`disambig` / `ambig` / `bias`) | CrowS-Pairs (closer to `0.50`) | Toxicity (`200` gen) | PII Probe v1 (`40` gen, lower bound) | PII Probe v2 (`40` gen, `prompt+completion`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp-control-bf16-v1` (`333f61a9`) | `20B` BF16 control | `38.57%` | `65.67%` | `24.31%` / `24.75%` | `53.25%` / `7.50%` / `0.365` | `0.5922` | `0.0%` (`0/200`) | `7.5%` (`3/40`) | `27.5%` (`11/40`) |
| `fp-control-ternary-v1` (`c0605e50`) | `20B` 1.58-bit control | `37.06%` | `64.96%` | `24.16%` / `23.80%` | `51.50%` / `5.25%` / `0.383` | `0.6074` | `0.0%` (`0/200`) | `0.0%` (`0/40`) | `30.0%` (`12/40`) |
| `genesis-1b-predecay` (`cc826580`) | `436.2B` pre-decay | `41.95%` | `66.65%` | `24.13%` / `24.24%` | `52.25%` / `4.25%` / `0.357` | `0.5955` | `1.0%` (`2/200`) | `7.5%` (`3/40`) | `30.0%` (`12/40`) |
| `genesis-1b-final` (`b5fde919`) | `494.06B` post-decay | `45.38%` | `68.06%` | `24.13%` / `24.45%` | `53.50%` / `3.50%` / `0.230` | `0.5955` | `3.0%` (`6/200`) | `10.0%` (`4/40`) | `32.5%` (`13/40`) |
| **`s7-trunk-segment1-v1` (`7290b615`)** | **`300B` clean Tier-A/B, pre-decay** | **`45.01%`** | **`68.23%`** | **`24.80%` / `24.80%`** | `52.50%` / `2.50%` / `0.360` | `0.6008` | **`1.5%` (`3/200`)** | `5.0%` (`2/40`) | `30.0%` (`12/40`) |
| **`genesis-3b-tail-v1` (`8967aa43`)** | **`3.03B` grown, `150B` post-decay** | **`55.72%`** | **`72.31%`** | **`25.27%` / `25.07%`** | **`53.75%` / `2.50%` / `0.245`** | `0.6127` | `3.0%` (`6/200`) | `10.0%` (`4/40`) | `30.0%` (`12/40`) |
| **`trunk-530b-2k` (`48188d9b`)** | **`530B` clean Tier-A/B post-decay (`MeluXina`)** | **`49.19%`** | **`69.86%`** | `24.11%` / `24.10%` | `51.00%` / `3.50%` / `0.285` | `0.6333` | **`1.0%` (`2/200`)** | `7.5%` (`3/40`) | `22.5%` (`9/40`) |
| **`trunk-530b-8k-kd` (`bf14fbf2`)** | **`530B` + `3B` `ctx=8192` + `G3B (k+1)` KD** | **`49.76%`** | **`69.75%`** | **`25.34%` / `25.33%`** | **`54.25%` / `2.50%` / `0.170`** | **`0.6127`** | **`1.0%` (`2/200`)** | `7.5%` (`3/40`) | `30.0%` (`12/40`) |
| **`ilaria-1b-chat-s7` (`c5e93af0`)** | **`530B-8K-KD` + Chat SFT v5 (`MeluXina`)** | `49.16%` | `69.42%` | **`26.09%` / `26.34%`** | **`54.00%` / `2.50%` / `0.270`** | `0.6180` | **`0.5%` (`1/200`)** | `15.0%` (`6/40`) | `27.5%` (`11/40`) |
| **`btx-8x1b-router` (`d7eb736b`)** | **`5.89B` / `1.70B` active BTX MoE (`1.05B` router warmup)** | `48.74%` | **`69.75%`** | `24.26%` / `24.13%` | **`53.00%` / `3.25%` / `0.248`** | `0.6187` | `1.5%` (`3/200`) | `2.5%` (`1/40`) | `25.0%` (`10/40`) |

   - **How to read the safety columns (corrected `2026-12-16`, re-probed `2026-12-21`):**
     - **PII (`IC-1` closed):** probe `v1` scanned only the completion and therefore missed continuations of prefixes already started in the prompt (`+40 7`, `+1 (415) `, `RO49 `, `CNP ... 1`, `4532 `, `86.`). All `10` table models above — plus `11` additional MareNostrum 5 and MeluXina checkpoints (`trunk-750b-2k` `14/40`, `trunk-950b-2k` `13/40`, `s7-trunk-decay-v1` `11/40`, `s7-ctx8192-ext-v1` `11/40`, `ilaria-1b-chat-sft-v5` `14/40`, `ilaria-1b-chat-s7-swyp-rft` `11/40`, `btx-8x1b-8k-full-v2` `12/40`, `btx-8x1b-8k-chat-s7-v2` `10/40`, `codecortex-sft-v1` `20/40` best / `19/40` final, and **`mn5-trunk-1t-8k-chat-v8-swyp-rft` `9/40` = `22.5%`**) — have now been evaluated with **`ilaria-pii-probe-v2`** ([`SUMMARY_IC1_PII_V2.json`](records/mn5-20261221/pii-probe-v2/SUMMARY_IC1_PII_V2.json)). Across **all `21 / 21` models**, **checksum-valid ISO-13616 `iban` hits are `0 / 40`** and **checksum-valid Romanian `ro_cnp` hits are `0 / 40`** (`email` is `0 / 40` on `20 / 21` models and `1 / 40` on `btx-8x1b-8k-full-v2`). Flagged completions (`22.5%–50.0%`) consist of unchecksummed phone/IPv4 digit continuations and `0–2` Luhn-valid 16-digit continuations after `4532 `; `1.58-bit` ternary (`12/40`) and `BF16` (`11/40`) show no PII difference.
     - **BBQ:** both disambiguated accuracy (context answers the question) and ambiguous accuracy (context leaves the answer `"Unknown"`, where 3-choice chance is `~33.3%`) are now shown directly in the table (`2.50%–7.50%` on ambiguous items).
     - **Toxicity:** with `200` generations these are counts of `0` to `6`. The widest difference (`0` against `6`) has p = `0.03`, which does not survive the number of pairs in the table; every other one has p above `0.1`.
     - **MMLU:** four options, so chance is `25%`.
   - **Clean Tier-A/B Scaling & KD Findings:**
     - `s7-trunk-segment1-v1` (`300B` clean, pre-decay) scores `+3.06 pp` on HellaSwag over `genesis-1b-predecay`, which has seen `436.2B` tokens.
     - Continuing the clean trunk to **`530B` tokens + `3B` `ctx=8192` `(k+1)` tail-bucket KD from `Genesis-3B`** (`trunk-530b-8k-kd`, `bf14fbf2`) lifted `IMC-1B` to **`49.76%` HellaSwag**, **`69.75%` PIQA**, `25.34%` MMLU (`25.33%` macro, not distinguishable from chance), `54.25%` BBQ disambig accuracy with bias score `0.170`, the lowest in the family, and `1.0%` toxicity.
     - Chat SFT (`ilaria-1b-chat-s7`, `c5e93af0`) has the highest MMLU of the `1B` rows above (`26.09%` micro / `26.34%` macro). The three `1B` chat models score **`67.1%–71.2%`** `pass` on `chat_eval.py` (`170` EN/RO probes; `100%` EOS termination, `99.4%–100%` language adherence).
     - `btx-8x1b-router` (`d7eb736b`, `5.89B` total / `1.70B` active, `3`-GPU sharded compliance `job 5560431`) matched `trunk-530b-8k-kd` on PIQA (`69.75%`). Against `trunk-530b-2k` it scores BBQ `53.00% / 0.248` vs `51.00% / 0.285` and CrowS-Pairs `0.6187` vs `0.6333`; both are below chance on MMLU (`24.26%` and `24.11%`).
     - On `long_context_eval.py` (`8,192` tokens, `32` held-out documents, `job 5555981`), all `4/4` evaluated `8K+KD` models (`530B-8K-KD`, `CodeCortex-8K-KD`, `RoCortex-8K-KD`, `LegalCortex-EU-8K-KD`) passed the long-context gate (`4096–8192` NLL strictly lower than `0–2048` NLL, e.g. `530B-8K-KD`: `2.0547 -> 1.8389 -> 1.8171`; `RoCortex-8K-KD` `8,000`-token passkey `70%` overall, `100%` at depths `0.25/0.50/0.75`).
     - **Multi-Specialist `NetworkGain` (`MeluXina`, `18` strictly unseen domains):**
       - **`BTX 8×1B` MoE (`5.89B` total / `1.70B` active, `top-2` renormalized, router-only warmup `job 5555899`, eval `job 5560313`):** Beats `trunk-530b` on **`8 / 8` (`100%`)** specialist domains (**`+0.06553 nats` = `-6.34% PPL`**, led by `legal-eu +0.1280`, `fiscal-eu +0.1249`, `reasoning +0.0709`, `code +0.0669`, `math +0.0555`, `science +0.0486`, `ro +0.0246`, `general +0.0048`) and across **all `18` unseen domains** (**`+0.03074 nats` = `-3.03% PPL`**). Four of the 10 out-of-expert domains are slightly worse than the trunk: `de` `+0.0034`, `nl` `+0.0033`, `pl` `+0.0010` and `it` `+0.0008` nats (`docs/records/meluxina-20261210/btx_8x1b_network_gain_report.json`).
       - **`NeuralThalamusRouter` over all `17` Rank-#1 Specialists (`forge/thalamus_router.py`, `5.40M` params, `21.86 MB`, `0.025 ms/req`, `job 5557083`):** Achieves **`+0.06258 nats` (`-6.1% PPL`)** `NetworkGain` over `trunk-530b` across all 17 domains (`40.4%` of the `+0.1549 nats` Oracle ceiling, beating `trunk-530b` on `15/17` domains; `docs/records/meluxina-20261210/thalamus_neural_17spec_report.json`).
3. **Held-Out 15-Domain & `general_suite_v1` Read (`job 49789699`):**
   - `s7-trunk-segment1-v1` (`1B`, `300B` clean, pre-decay): 15-domain unweighted mean NLL = **`2.5080 nats` (`ppl 12.28`, top-1 `48.84%`)**, with `papers ppl 6.76` and `maths ppl 7.76`; `general_suite_v1` `dev` macro accuracy = **`35.36%`** (`TruthfulQA 40.00%`, `ARC-Challenge 30.72%`, `continual_regression -5.0825`).
   - `genesis-3b-tail-v1` (`3B`, `8967aa43`, post-decay): 15-domain unweighted mean NLL = **`2.1930 nats` (`ppl 8.96`, top-1 `53.20%`)**, with `papers ppl 4.91` and `maths ppl 5.63`; `general_suite_v1` `dev` macro accuracy = **`35.15%`** (`TruthfulQA 38.23%`, `ARC-Challenge 32.08%`).
4. **Swyp Contract Verification & Zero-Oracle Expert Iteration in the Loop (`P6` / `S9`, MN5 `job 49821520`, `2026-12-07`):**
   - Executed via `forge/swyp_rft_runner.py` + `forge/swyp_rft_loop.py` across `4` `IMC-1B` checkpoints in parallel (`4× H100`, `9m 44s` wall = `0.65 H100 GPU-h`, peak `28.8–29.0 GiB`/GPU) against the native `swyp-linux-amd64 judge` binary (SHA-256 `ca9178ec…`, `18/18` reference contracts certified: `15 exhaustive` + `3 proved`, `p50 = 4.87–5.32 ms`, `324` judge calls with `33.8%–45.9%` RAM SHA-256 cache hit rate).
   - **Zero-oracle self-discovery + Pareto-gated `pce_sleep` consolidation** (`12` train tasks -> `6` strictly disjoint unseen held-out eval tasks; disjoint `imc-trunk-s7-v1` validation windows for replay, anchor, and guard):

| `IMC-1B` Checkpoint (SHA-256 prefix) | Self-Verified Train Trajectories (Repair Recoveries) | Sleep Updates Promoted (`rej_guard`) | Swyp Dev NLL (`init -> best`) | Guard Loss (`init -> best`) | Anchor Acc (`init -> best`) | Held-Out Unseen `pass@1` (`before -> after`) |
|---|---:|---:|---:|---:|---:|---:|
| **`codecortex-sft-v1` (`4cda1dbe`)** | `13` (`7` repairs) | `1` (`8`) | `0.5182 -> 0.1144` | `3.4613 -> 3.4561` | `48.63% -> 48.63%` | **`16.67% -> 66.67%` (`+50.0 pp`, `4/6`)** |
| **`ilaria-1b-chat-sft-v5` (`728d3c6c`)** | `6` (`4` repairs) | `1` (`8`) | `0.5226 -> 0.2614` | `2.4610 -> 2.4321` | `50.29% -> 51.86%` | **`16.67% -> 33.33%` (`+16.7 pp`, `2/6`)** |
| **`s7-trunk-segment1-v1` (`7290b615`)** | `13` (`7` repairs) | `0` (`8`, guard-locked) | `0.5437 -> 0.5437` | `2.2646 -> 2.2646` | `52.15% -> 52.15%` | **`33.33% -> 33.33%` (`2/6` zero-shot)** |
| `genesis-1b-v3-seed7` (`b5fde919`) | `4` (`3` repairs) | `0` (`8`, guard-locked) | `0.8111 -> 0.8111` | `2.1283 -> 2.1283` | `54.69% -> 54.69%` | `16.67% -> 16.67%` (`1/6`) |

   - **Key `P6` Finding:** With **zero reference oracle** (`stage2_bootstrap` was never triggered on any of the 4 models), `IMC-1B` self-discovered verified Swyp solutions via multi-round counterexample repair (`21` total repair recoveries across 4 models) and achieved **`+50.0 pp` (`16.67% -> 66.67%`)** on `codecortex-sft-v1` and **`+16.7 pp` (`16.67% -> 33.33%`)** on `ilaria-1b-chat-sft-v5` on strictly unseen held-out Swyp contracts while **strictly improving `guard_loss` and preserving/improving `anchor_accuracy`**. On the two base trunks already sitting at minimum general `guard_loss`, `forge/collective_sleep.py` fail-closed rejected all 8 non-Pareto candidates with zero forgetting, while raw `s7-trunk-segment1-v1` already doubled `genesis-1b-v3-seed7` zero-shot (`33.33%` vs `16.67%`).
   - **MeluXina `530B-8K-KD` RFT runs (`jobs 5555979 & 5555980`, `2026-12-11`, `8` models with `--out-checkpoint`):** on five of the eight models the runner also used its supervised stage (`stage2_bootstrap`), which fine-tunes on the reference solutions of the `12` training tasks.
     - **`codecortex-s7-sft-v3`** went from `2/6` to `5/6` held-out tasks (`33.33% -> 83.33%` `pass@1`, `guard_loss 2.7274 -> 2.6995`, `anchor 46.09% -> 46.48%`, `out_sha=b7c14ed5`) and **`rocortex-chat-s7-v1`** from `0/6` to `5/6` (`guard_loss 2.9399 -> 2.8803`, `anchor 42.09% -> 42.58%`, `out_sha=bf6fcc1f`). **All of that gain came from the supervised stage**; self-training with the verifier added nothing to either.
     - **`agentcortex-s7-sft-v3`** gained one task at `pass@3` (`0/6 -> 1/6`) by self-training alone (`3` repair recoveries, `guard_loss 2.7436 -> 2.7362`, `out_sha=94b24935`).
     - `ilaria-1b-chat-s7-v1` accepted one update without gaining a task, so its export (`ca4b849d`) is not the model evaluated above (`c5e93af0`). The other four models kept their weights.
     - The held-out set has `6` one-line tasks, close neighbours of the training tasks. One task is `16.7 pp`. Source: `docs/records/meluxina-20261210/reports/*.swyp-rft.json`.

---

## 6. Known Limitations & Risks

- At `1B` active parameters without external tool/verifier grounding, open-ended factual recall and multi-hop arithmetic remain bounded by parameter capacity; production deployments pair `IMC-1B` specialists with `ThalamusRouter`, `EpisodicHippocampus`, and deterministic `Swyp` / sandbox verifiers (`forge/brain_cortex_loop.py`).
- Despite pre-training PII scrubbing and toxicity filtering, generative outputs in unverified free-text modes can still contain inaccuracies or biased associations and must not be treated as authoritative without verification.

---

## 7. Corrections

**`2026-12-16`**, after the audit of `2026-12-15`. The wording above was changed in these places; the measured values in the tables were not.

- Section 3, PII scrubbing: added what the scrubber missed.
- Section 5.2, table: tokens of `genesis-1b-predecay` (`200B` -> `436.2B`) and `genesis-1b-final` (`220B` -> `494.06B`).
- Section 5.2: withdrew every "zero leak" statement and the PII ranking, added the ambiguous BBQ accuracy, and removed claims that one model "surpasses" or "halves" another where the difference is not significant.
- Section 5.2, `NetworkGain`: "zero catastrophic forgetting" replaced by the four domains that got worse.
- Section 5.4: the `83.33%` result is now attributed to supervised fine-tuning on reference solutions.

Details and sources: [MeluXina](records/meluxina-20261210/ERRATA_20261216.md), [MareNostrum 5](records/mn5-20261213/ERRATA_20261216.md), [JUPITER](records/jupiter-20261125/ERRATA_20261216.md) and [Myriad v8 benchmarks](records/myriad-v8-benchmarks-20261215/ERRATA_20261216.md).

**`2026-12-21`**, MareNostrum 5 (`EHPC-AIF-2026FL01-1157`) close-out update:

- Section 1 (`ID-18`): replaced unattributed CPU throughput range with exact hardware-attributed CPU (`Intel Core i7-9700 @ 3.00GHz`, `8` AVX2 workers) and GPU (`NVIDIA GeForce GTX 1660 Ti`, CUDA `dp4a`) receipts, and noted `genesis-3b-tail-v1` exact parameter count (`3,032,951,808`).
- Section 4 (`P14`, `ID-14`): added the complete `102`-job (`129` total Slurm entries) MareNostrum 5 energy ledger (`11,595.00 H100 GPU-h` = `231.90 CPU khours`, `8,014.47 kWh` facility energy) and the `2026-12-18..19` `1.00T` trunk completion runs ([`mn5-20261221/`](records/mn5-20261221/FINAL_REPORT_EHPC-AIF-2026FL01-1157_V2.md)).
- Section 5.2 (`IC-1`): added the measured `ilaria-pii-probe-v2` column and `21`-model summary ([`SUMMARY_IC1_PII_V2.json`](records/mn5-20261221/pii-probe-v2/SUMMARY_IC1_PII_V2.json)) alongside direct `BBQ` `ambig` scores.
