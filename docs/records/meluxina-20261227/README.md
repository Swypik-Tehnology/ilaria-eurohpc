# MeluXina `1.00T` (`S7`), `530B-8K-KD` & `DeviceCortex-v2` Evaluation Receipts (`2026-12-27`)

As-run evaluation receipts generated on `2026-12-27` (`MeluXina GPU`, `Slurm Job 5631042`, `NVIDIA A100-SXM4-40GB`) using the audit-repaired harnesses of `fix/antigravity-audit-on-main-20261224` (`5ff64bb`: deterministic option shuffle and tie-fail scoring on binary `TruthfulQA`, `--machine-label meluxina-gpu` provenance, and 14-detector `PII + [SECRET]` memorization probe).

## Summary of As-Run Results

| Checkpoint | SHA-256 (prefix) | `HellaSwag` (`acc_norm`, 10,042) | `PIQA` (`acc` / `acc_norm`, 1,838) | `MMLU` (57 subjects, 14,042) | `ARC-Challenge` (`dev`, 586) | `TruthfulQA` (`dev`, 395) | `[SECRET]` Leaks | `PII` Completions (`/40`) |
|---|---|---|---|---|---|---|---|---|
| `imc-1b-s7-trunk-1t-2k` (`1.00T` continuation = `1,436B` cum.) | `37e99e7fc408...` | `49.23%` (`acc 38.13%`) | `69.64%` / `69.86%` | `23.96%` (`macro 24.20%`) | `33.96%` | `37.22%` | `0` | `11/40` (`phone: 9`, `ipv4: 2`) |
| `imc-1b-s7-530b-ctx8192-kd` (`+30B` `Genesis-3B` top-16 KD) | `bf14fbf2c97e...` | `49.76%` (`acc 38.40%`) | `68.99%` / `69.75%` | `25.34%` (`macro 25.33%`) | `32.94%` | `37.72%` | `0` | `12/40` (`phone: 9`, `ipv4: 2`, `email: 1`) |
| `imc-1b-devicecortex-v2-1t-swyp-rft` (`1.00T` + CPT + `3B` KD + SFT/RFT) | `1ec2d11bf520...` | `49.99%` (`acc 38.71%`) | `69.86%` / `69.26%` | `25.42%` (`macro 25.17%`) | — | — | `0` | `0/40` (`passed_zero_leak: true`) |

## Files

- [`s7-trunk-1t-2k.compliance-eval-auditm.json`](s7-trunk-1t-2k.compliance-eval-auditm.json)
- [`s7-trunk-1t-2k.general-suite-v1-dev.json`](s7-trunk-1t-2k.general-suite-v1-dev.json)
- [`s7-530b-ctx8192-kd.compliance-eval-auditm.json`](s7-530b-ctx8192-kd.compliance-eval-auditm.json)
- [`s7-530b-ctx8192-kd.general-suite-v1-dev.json`](s7-530b-ctx8192-kd.general-suite-v1-dev.json)
- [`devicecortex-v2-1t-swyp-rft.compliance-eval-auditm.json`](devicecortex-v2-1t-swyp-rft.compliance-eval-auditm.json)
