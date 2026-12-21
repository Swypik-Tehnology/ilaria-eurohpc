# Contributing

This repository publishes the open-source EuroHPC recipes, filtering/evaluation utilities, frozen `DeviceCortex-v2` benchmark suite, and reconciled Final Report records for **Ilaria MicroCortex (`IMC`)** under the [Apache License, Version 2.0](LICENSE).

## Pull Request Requirements

1. **Line endings & formatting:** Keep Unix `LF` line endings on all files (enforced by [`.gitattributes`](.gitattributes)) so SHA-256 digests in [`benchmarks/devicecortex-eval-v2/manifest.json`](benchmarks/devicecortex-eval-v2/manifest.json) remain byte-exact across Linux, macOS, and Windows.
2. **Standalone import closure:** Every module under [`forge/`](forge/) must import cleanly without private `Swypik-Tehnology/ilaria` runtime dependencies.
3. **Strict JSON & link integrity:** All `.json` and `.jsonl` files must conform to strict RFC-8259 JSON (no bare `NaN` or `Infinity` tokens), and all relative Markdown links must resolve to tracked files.
4. **Tests & sign-off:** Run `pytest -q` locally and sign off commits (`git commit -s`) under the Apache-2.0 contribution terms.
