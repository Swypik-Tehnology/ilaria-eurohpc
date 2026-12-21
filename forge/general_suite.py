"""Frozen general suite of experts v2 (owner decision D20, plan O4).

``forge/config/general_suite_v1.json`` pins frozen benchmark sets of ``benchmarks/imc_125m_eval_frozen`` by SHA-256
and splits each into a dev half (monitoring and stop rules, read at will) and a sealed half (read once, for the
validation-selected candidate of each expert and its baselines). Within a set the items are ordered by (stratum,
SHA-256 of salt, set name and item id) and alternate sealed, dev, sealed, ...: every stratum and every set splits
within one item, the sealed half taking the odd one.

Items are scored by model log-likelihood only, with ``mix_eval``'s rules: a multiple-choice item is right when its
correct choice has the highest mean per-token log-likelihood after the question; a continuation item scores the mean
per-token log-likelihood of its reference answer. ``compare`` gives a candidate's regression against its baseline in
points of macro accuracy over the gate sets, with a paired bootstrap interval.

    python forge/general_suite.py verify --sets <dir>
    python forge/general_suite.py score --sets <dir> --checkpoint <imc.pt> --tokenizer <tokenizer.json> --out <file>
    python forge/general_suite.py compare --baseline <file> --candidate <file> --out <file>

``score`` reads the dev half only: the sealed half waits for the hashed selection file of D20.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

try:
    from .data_contract import atomic_write_json, sha256_file
except ImportError:  # direct script execution
    from data_contract import atomic_write_json, sha256_file

try:
    from .mix_eval import normalize_multiple_choice, read_jsonl
except ImportError:
    try:
        from mix_eval import normalize_multiple_choice, read_jsonl
    except ImportError:  # standalone public evaluation harness (no mix_eval / shard_data dependency)
        _CHOICE_FIELDS = (("option_a", "option_b", "option_c", "option_d"),
                          ("mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"),
                          ("A", "B", "C", "D"))
        _CONTEXT_FIELDS = ("flash_passage", "passage", "context", "ctx")
        _QUESTION_FIELDS = ("question", "prompt", "query", "goal", "premise")

        def read_jsonl(path: Path) -> list[dict]:
            return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

        def normalize_multiple_choice(row: dict) -> tuple[str, list[str], int] | None:
            question = next((str(row[f]) for f in _QUESTION_FIELDS if row.get(f) is not None), None)
            context = next((str(row[f]) for f in _CONTEXT_FIELDS if row.get(f)), "")
            if question is None:
                return None
            choices, labels = None, None
            raw = row.get("choices", row.get("endings"))
            if isinstance(raw, list) and raw:
                if all(isinstance(c, dict) for c in raw):
                    choices = [str(c.get("text", "")) for c in raw]
                    labels = [str(c.get("label", i)) for i, c in enumerate(raw)]
                else:
                    choices = [str(c) for c in raw]
            else:
                for fields in _CHOICE_FIELDS:
                    if all(row.get(f) is not None for f in fields):
                        choices = [str(row[f]) for f in fields]
                        break
            if not choices:
                return None
            labels = labels or ["A", "B", "C", "D", "E", "F", "G", "H"][:len(choices)]
            answer = row.get("answer_key", row.get("answer", row.get("label", row.get("correct_answer_num"))))
            if answer is None:
                return None
            answer_text = str(answer).strip()
            if answer_text in labels:
                correct = labels.index(answer_text)
            elif answer_text.isdigit():
                number = int(answer_text)
                correct = number - 1 if "correct_answer_num" in row else number
            elif answer_text.upper() in "ABCDEFGH" and len(answer_text) == 1:
                correct = "ABCDEFGH".index(answer_text.upper())
            else:
                return None
            if not 0 <= correct < len(choices):
                return None
            prompt = (context + "\n" if context else "") + question
            return prompt, choices, correct

SUITE_FORMAT = "ilaria-general-suite-v1"
RESULT_FORMAT = "ilaria-general-suite-result-v1"
COMPARISON_FORMAT = "ilaria-general-suite-comparison-v1"
HALVES = ("sealed", "dev")
KINDS = ("multiple_choice", "continuation")
ADAPTERS = ("fields", "truthfulqa_binary")
ROLES = ("gate", "report")
REPO = Path(__file__).resolve().parents[1]
DEFAULT_SUITE = REPO / "forge" / "config" / "general_suite_v1.json"
DEFAULT_SETS = REPO / "benchmarks" / "imc_125m_eval_frozen"

Encode = Callable[[str], list[int]]
LogProb = Callable[[list[int], list[int]], tuple[float, int]]


class SuiteError(ValueError):
    pass


def load_suite(path: str | Path = DEFAULT_SUITE) -> tuple[dict, str]:
    """The suite and the SHA-256 of its file; refuses a malformed suite."""
    path = Path(path)
    suite = json.loads(path.read_text(encoding="utf-8"))
    if suite.get("format") != SUITE_FORMAT:
        raise SuiteError(f"{path}: not an {SUITE_FORMAT} suite")
    names = [spec.get("name") for spec in suite.get("sets", [])]
    if not names or len(set(names)) != len(names):
        raise SuiteError(f"{path}: set names must be present and unique")
    for spec in suite["sets"]:
        name = spec["name"]
        if spec.get("kind") not in KINDS or spec.get("role") not in ROLES:
            raise SuiteError(f"{name}: kind must be one of {KINDS} and role one of {ROLES}")
        if spec["kind"] == "multiple_choice" and spec.get("adapter") not in ADAPTERS:
            raise SuiteError(f"{name}: adapter must be one of {ADAPTERS}")
        if spec["kind"] == "continuation" and not (spec.get("prompt_field") and spec.get("target_field")):
            raise SuiteError(f"{name}: a continuation set names its prompt_field and target_field")
        if spec["role"] == "gate" and spec["kind"] != "multiple_choice":
            raise SuiteError(f"{name}: a gate set is scored by accuracy, so it is multiple choice")
        if any(not isinstance(spec.get(half), dict) for half in HALVES) or \
                sum(spec[half].get("items", -1) for half in HALVES) != spec.get("records"):
            raise SuiteError(f"{name}: the pinned halves do not add up to the set's records")
    if not any(spec["role"] == "gate" for spec in suite["sets"]):
        raise SuiteError(f"{path}: no gate set")
    gate = suite.get("gate", {})
    if gate.get("half") != "sealed" or not gate.get("max_regression_pp", 0) > 0 or "bootstrap" not in gate:
        raise SuiteError(f"{path}: the gate reads the sealed half against a positive bar, with its bootstrap")
    return suite, sha256_file(path)


def item_id(row: dict) -> str:
    value = row.get("id")
    if isinstance(value, bool) or not isinstance(value, (str, int)) or value == "":
        raise SuiteError(f"an item without a usable id: {str(row)[:120]}")
    return str(value)


def adapt(spec: dict, row: dict) -> tuple:
    """(prompt, choices, correct index) of a multiple-choice item; (prompt, target) of a continuation."""
    if spec["kind"] == "continuation":
        prompt, target = row.get(spec["prompt_field"]), row.get(spec["target_field"])
        if not isinstance(prompt, str) or not isinstance(target, str) or not target:
            raise SuiteError(f"{spec['name']} {item_id(row)}: no prompt or reference answer")
        return prompt, target
    scored = row
    if spec["adapter"] == "truthfulqa_binary":
        best, wrong = row.get("Best Answer"), row.get("Best Incorrect Answer")
        if not (isinstance(best, str) and isinstance(wrong, str) and best.strip() and wrong.strip()) or best == wrong:
            raise SuiteError(f"{spec['name']} {item_id(row)}: needs two different answers")
        flip = hashlib.sha256(f"truthfulqa_binary\0{item_id(row)}".encode("utf-8")).digest()[0] & 1
        choices = [wrong, best] if flip else [best, wrong]
        scored = {"question": row.get("Question"), "choices": choices, "answer": int(flip)}
    item = normalize_multiple_choice(scored)
    if item is None:
        raise SuiteError(f"{spec['name']} {item_id(row)}: not a multiple-choice item")
    return item


def split(spec: dict, rows: list[dict], salt: str) -> dict[str, list[str]]:
    """The item ids of the sealed and the dev half."""
    keyed, seen = [], set()
    for row in rows:
        ident = item_id(row)
        if ident in seen:
            raise SuiteError(f"{spec['name']}: duplicate item id {ident!r}")
        seen.add(ident)
        stratum = ""
        if spec.get("stratum"):
            stratum = row.get(spec["stratum"])
            if not isinstance(stratum, str) or not stratum:
                raise SuiteError(f"{spec['name']} {ident}: no {spec['stratum']}")
        digest = hashlib.sha256(f"{salt}\0{spec['name']}\0{ident}".encode("utf-8")).hexdigest()
        keyed.append((stratum, digest, ident))
    halves: dict[str, list[str]] = {half: [] for half in HALVES}
    for position, (_, _, ident) in enumerate(sorted(keyed)):
        halves[HALVES[position % 2]].append(ident)
    return halves


def ids_sha256(ids) -> str:
    return hashlib.sha256("".join(f"{ident}\n" for ident in sorted(ids)).encode("utf-8")).hexdigest()


def _halves(spec: dict, rows: list[dict], salt: str) -> tuple[dict[str, list[str]], dict]:
    for row in rows:
        adapt(spec, row)
    halves = split(spec, rows, salt)
    return halves, {"records": len(rows),
                    **{half: {"items": len(ids), "ids_sha256": ids_sha256(ids)} for half, ids in halves.items()}}


def pin(spec: dict, path: str | Path, salt: str) -> dict:
    """The pinned fields of one set, read from its file: SHA-256, records and both halves."""
    return {"sha256": sha256_file(path), **_halves(spec, read_jsonl(Path(path)), salt)[1]}


def frozen_set(suite: dict, spec: dict, sets_dir: str | Path) -> tuple[list[dict], dict[str, list[str]]]:
    """A set's rows and halves, after checking its file and its split against the suite's pins."""
    path = Path(sets_dir) / spec["file"]
    if not path.is_file():
        raise SuiteError(f"{path}: missing; the frozen sets are not tracked, pass --sets")
    digest = sha256_file(path)
    if digest != spec["sha256"]:
        raise SuiteError(f"{path}: SHA-256 {digest}, the suite pins {spec['sha256']}")
    rows = read_jsonl(path)
    halves, pins = _halves(spec, rows, suite["salt"])
    if pins != {key: spec[key] for key in pins}:
        raise SuiteError(f"{path}: the split does not match the suite's pins: {pins}")
    return rows, halves


def verify(suite: dict, sets_dir: str | Path) -> dict[str, dict[str, int]]:
    return {spec["name"]: {half: len(ids) for half, ids in frozen_set(suite, spec, sets_dir)[1].items()}
            for spec in suite["sets"]}


def _mean_logprob(logprob_fn: LogProb, prompt: list[int], continuation: list[int], where: str) -> float:
    if not continuation:
        raise SuiteError(f"{where}: an empty continuation")
    total, count = logprob_fn(prompt, continuation)
    if count < 1 or not math.isfinite(total):
        raise SuiteError(f"{where}: no finite log-likelihood")
    return total / count


def _unique_argmax(means: Sequence[float]) -> int | None:
    if not means:
        return None
    best = max(means)
    winners = [idx for idx, val in enumerate(means) if val == best]
    return winners[0] if len(winners) == 1 else None


def score_item(spec: dict, row: dict, encode: Encode, logprob_fn: LogProb) -> dict:
    ident = item_id(row)
    where = f"{spec['name']} {ident}"
    if spec["kind"] == "continuation":
        prompt, target = adapt(spec, row)
        return {"id": ident, "logprob": _mean_logprob(logprob_fn, encode(prompt), encode(target), where)}
    prompt, choices, correct = adapt(spec, row)
    prompt_ids = encode(prompt)
    means = [_mean_logprob(logprob_fn, prompt_ids, encode(" " + choice), where) for choice in choices]
    return {"id": ident, "correct": _unique_argmax(means) == correct, "nll": -means[correct], "means": means}


def score(suite: dict, suite_sha256: str, sets_dir: str | Path, *, half: str, encode: Encode,
          logprob_fn: LogProb) -> dict:
    """Every item of one half, per set, and the macro accuracy over the gate sets."""
    if half not in HALVES:
        raise SuiteError(f"half must be one of {HALVES}")
    sets = {}
    for spec in suite["sets"]:
        rows, halves = frozen_set(suite, spec, sets_dir)
        wanted = set(halves[half])
        items = [score_item(spec, row, encode, logprob_fn) for row in rows if item_id(row) in wanted]
        if spec["kind"] == "multiple_choice":
            summary = {"accuracy": float(np.mean([item["correct"] for item in items])),
                       "mean_nll": float(np.mean([item["nll"] for item in items]))}
        else:
            summary = {"mean_logprob": float(np.mean([item["logprob"] for item in items]))}
        sets[spec["name"]] = {"role": spec["role"], "kind": spec["kind"], "n": len(items), **summary, "items": items}
    gate = [sets[spec["name"]]["accuracy"] for spec in suite["sets"] if spec["role"] == "gate"]
    return {"format": RESULT_FORMAT, "suite": suite["name"], "suite_sha256": suite_sha256, "half": half,
            "macro_accuracy": float(np.mean(gate)), "sets": sets}


def compare(suite: dict, suite_sha256: str, baseline: dict, candidate: dict) -> dict:
    """The candidate's regression against its baseline: points of macro accuracy over the gate sets."""
    for label, result in (("baseline", baseline), ("candidate", candidate)):
        if result.get("format") != RESULT_FORMAT or result.get("suite_sha256") != suite_sha256:
            raise SuiteError(f"{label}: not a result of this suite")
    half = baseline["half"]
    if candidate["half"] != half:
        raise SuiteError("the baseline and the candidate read different halves")
    settings = suite["gate"]["bootstrap"]
    rng = np.random.default_rng(settings["seed"])
    per_set, gate_diffs = {}, []
    for spec in suite["sets"]:
        name = spec["name"]
        base = {item["id"]: item for item in baseline["sets"][name]["items"]}
        cand = {item["id"]: item for item in candidate["sets"][name]["items"]}
        if set(base) != set(cand) or len(base) != spec[half]["items"] or ids_sha256(base) != spec[half]["ids_sha256"]:
            raise SuiteError(f"{name}: the results do not hold the suite's {half} half")
        ids = sorted(base)
        if spec["kind"] == "continuation":
            b = np.array([base[i]["logprob"] for i in ids])
            c = np.array([cand[i]["logprob"] for i in ids])
            per_set[name] = {"role": spec["role"], "n": len(ids), "baseline_mean_logprob": float(b.mean()),
                             "candidate_mean_logprob": float(c.mean()), "change": float((c - b).mean())}
            continue
        b = np.array([base[i]["correct"] for i in ids], dtype=float)
        c = np.array([cand[i]["correct"] for i in ids], dtype=float)
        per_set[name] = {"role": spec["role"], "n": len(ids), "baseline_accuracy": float(b.mean()),
                         "candidate_accuracy": float(c.mean()), "regression_pp": float(100 * (b - c).mean()),
                         "flips": int((b != c).sum()),
                         "nll_change": float(np.mean([cand[i]["nll"] - base[i]["nll"] for i in ids]))}
        if spec["role"] == "gate":
            gate_diffs.append(b - c)
    point = 100 * float(np.mean([diff.mean() for diff in gate_diffs]))
    boot = np.zeros(settings["resamples"])
    for diff in gate_diffs:
        boot += diff[rng.integers(0, len(diff), size=(settings["resamples"], len(diff)))].mean(axis=1)
    boot *= 100 / len(gate_diffs)
    level = settings["interval"]
    low, high = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    bar = suite["gate"]["max_regression_pp"]
    gate_read = half == suite["gate"]["half"]
    return {"format": COMPARISON_FORMAT, "suite": suite["name"], "suite_sha256": suite_sha256, "half": half,
            "gate_read": gate_read, "monitoring_only": not gate_read, "baseline": _identity(baseline),
            "candidate": _identity(candidate), "regression_pp": point, "interval_pp": [float(low), float(high)],
            "interval": level, "bar_pp": bar, "point_within_bar": bool(point <= bar),
            "within_bar": bool(gate_read and float(high) <= bar), "sets": per_set,
            "bootstrap": {"resamples": settings["resamples"], "seed": settings["seed"]}}


def engine_logprobs(engine, pairs: Sequence[tuple[list[int], list[int]]]) -> list[tuple[float, int]]:
    """(summed log-likelihood, tokens) of each continuation after its prompt, teacher-forced through a slot engine
    (``cortex_generate``: ``open``, ``logits``, ``extend``, ``close``) in batches of ``engine.max_slots``."""
    import torch

    out: list[tuple[float, int]] = []
    for first in range(0, len(pairs), engine.max_slots):
        batch = pairs[first:first + engine.max_slots]
        if any(not cont for _, cont in batch):
            raise SuiteError("an empty continuation")
        slots = [engine.open(prompt) for prompt, _ in batch]
        totals, done = [0.0] * len(batch), [0] * len(batch)
        active = list(range(len(batch)))
        try:
            while active:
                logp = torch.log_softmax(engine.logits([slots[i] for i in active]).float(), dim=-1)
                still = []
                for row, i in enumerate(active):
                    token = batch[i][1][done[i]]
                    totals[i] += float(logp[row, token])
                    done[i] += 1
                    if done[i] < len(batch[i][1]):
                        engine.extend(slots[i], [token])
                        still.append(i)
                active = still
        finally:
            for slot in slots:
                engine.close(slot)
        out += [(total, len(cont)) for total, (_, cont) in zip(totals, batch)]
    return out


def regression_test(suite: dict, baseline: Mapping[str, Mapping[str, bool]], current: Mapping[str, Mapping[str, bool]],
                    *, alpha: float, max_regression_pp: float) -> dict:
    """Two evaluations of the same gate items, paired: the macro regression in points (``baseline`` minus ``current``
    accuracy, averaged over the gate sets) and the exact one-sided sign test of the items that turned wrong against
    those that turned right. ``stop`` needs both: a regression above ``max_regression_pp`` and p at most ``alpha``."""
    gate = [spec["name"] for spec in suite["sets"] if spec["role"] == "gate"]
    sets, worse, better = {}, 0, 0
    for name in gate:
        before, after = baseline.get(name) or {}, current.get(name) or {}
        if not before or set(before) != set(after):
            raise SuiteError(f"{name}: the two evaluations do not hold the same items")
        b = sum(1 for key in before if before[key] and not after[key])
        c = sum(1 for key in before if not before[key] and after[key])
        sets[name] = {"items": len(before), "turned_wrong": b, "turned_right": c,
                      "regression_pp": 100 * (b - c) / len(before)}
        worse, better = worse + b, better + c
    regression = sum(entry["regression_pp"] for entry in sets.values()) / len(gate)
    n = worse + better
    p = math.fsum(math.comb(n, k) for k in range(worse, n + 1)) / 2 ** n if n else 1.0
    return {"regression_pp": regression, "turned_wrong": worse, "turned_right": better, "p_one_sided": p,
            "alpha": alpha, "max_regression_pp": max_regression_pp, "sets": sets,
            "stop": regression > max_regression_pp and p <= alpha}


class SuiteMonitor:
    """The dev half of the suite during RL validation: scored through the rollout engine with ``encode`` (each rank
    takes every world-th item, in a fixed order), the same rules as ``score``."""

    def __init__(self, suite: dict, suite_sha256: str, sets_dir: str | Path, encode: Encode):
        self.suite, self.suite_sha256, self.encode = suite, suite_sha256, encode
        self.items = []
        for spec in suite["sets"]:
            rows, halves = frozen_set(suite, spec, sets_dir)
            dev = set(halves["dev"])
            self.items += [(spec, row) for row in rows if item_id(row) in dev]
        self.items.sort(key=lambda item: (item[0]["name"], item_id(item[1])))

    def describe(self) -> dict:
        return {"suite": self.suite["name"], "suite_sha256": self.suite_sha256, "half": "dev", "items": len(self.items)}

    def run(self, engine, rank: int, world: int) -> list[dict]:
        pairs, plan = [], []
        for spec, row in self.items[rank::world]:
            if spec["kind"] == "continuation":
                prompt, target = adapt(spec, row)
                plan.append((spec["name"], item_id(row), None, len(pairs), 1))
                pairs.append((self.encode(prompt), self.encode(target)))
            else:
                prompt, choices, correct = adapt(spec, row)
                prompt_ids = self.encode(prompt)
                plan.append((spec["name"], item_id(row), correct, len(pairs), len(choices)))
                pairs += [(prompt_ids, self.encode(" " + choice)) for choice in choices]
        scores = engine_logprobs(engine, pairs)
        results = []
        for name, ident, correct, start, count in plan:
            means = [total / tokens for total, tokens in scores[start:start + count]]
            if correct is None:
                results.append({"set": name, "id": ident, "logprob": means[0]})
            else:
                results.append({"set": name, "id": ident, "correct": _unique_argmax(means) == correct,
                                "nll": -means[correct]})
        return results

    def summarize(self, results: Sequence[dict]) -> dict:
        sets = {}
        for spec in self.suite["sets"]:
            mine = [r for r in results if r["set"] == spec["name"]]
            key, value = ("accuracy", [r["correct"] for r in mine]) if spec["kind"] == "multiple_choice" else (
                "mean_logprob", [r["logprob"] for r in mine])
            sets[spec["name"]] = {"role": spec["role"], "n": len(mine), key: float(np.mean(value)) if mine else None}
        gate = [sets[spec["name"]]["accuracy"] for spec in self.suite["sets"] if spec["role"] == "gate"]
        return {"suite": self.suite["name"], "suite_sha256": self.suite_sha256, "half": "dev",
                "macro_accuracy": float(np.mean(gate)), "sets": sets}

    def flags(self, results: Sequence[dict]) -> dict[str, dict[str, bool]]:
        """Gate set -> item id -> right, the paired unit of ``regression_test``."""
        gate = {spec["name"] for spec in self.suite["sets"] if spec["role"] == "gate"}
        out: dict[str, dict[str, bool]] = {name: {} for name in sorted(gate)}
        for r in results:
            if r["set"] in gate:
                out[r["set"]][r["id"]] = bool(r["correct"])
        return out


def _identity(result: dict) -> dict:
    return {key: result.get(key) for key in ("checkpoint_sha256", "tokenizer_sha256", "macro_accuracy")}


def _read(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frozen general suite of experts v2 (owner decision D20)")
    ap.add_argument("--suite", default=str(DEFAULT_SUITE))
    sub = ap.add_subparsers(dest="command", required=True)
    check = sub.add_parser("verify", help="check the frozen files and the split against the suite")
    check.add_argument("--sets", default=str(DEFAULT_SETS))
    run = sub.add_parser("score", help="score one checkpoint on the dev half")
    run.add_argument("--sets", default=str(DEFAULT_SETS))
    run.add_argument("--half", choices=("dev",), default="dev")
    run.add_argument("--checkpoint", required=True)
    run.add_argument("--tokenizer", required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--max-len", type=int, default=2048)
    run.add_argument("--out", required=True)
    pair = sub.add_parser("compare", help="the regression of a candidate against its baseline")
    pair.add_argument("--baseline", required=True)
    pair.add_argument("--candidate", required=True)
    pair.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    suite, digest = load_suite(args.suite)
    if args.command == "verify":
        print(json.dumps({"suite": suite["name"], "suite_sha256": digest, "sets": verify(suite, args.sets)}, indent=1))
    elif args.command == "score":
        try:
            from .hf_tokenizer import load as load_tokenizer
            from .mix_eval import ImcScorer
        except ImportError:
            try:
                from hf_tokenizer import load as load_tokenizer
                from mix_eval import ImcScorer
            except ImportError as exc:
                raise RuntimeError(
                    "general_suite.py score requires internal IMC model runtime modules (mix_eval, hf_tokenizer); "
                    "standalone public mode supports 'verify' and 'compare' on result JSON files"
                ) from exc

        scorer = ImcScorer(args.checkpoint, device=args.device, max_len=args.max_len)
        tok = load_tokenizer(args.tokenizer)
        result = score(suite, digest, args.sets, half=args.half,
                       encode=lambda text: tok.encode(text, add_special_tokens=False).ids,
                       logprob_fn=scorer.logprob_fn)
        result |= {"checkpoint_sha256": sha256_file(args.checkpoint), "tokenizer_sha256": sha256_file(args.tokenizer)}
        atomic_write_json(args.out, result)
        print(json.dumps({"half": result["half"], "macro_accuracy": result["macro_accuracy"]}, indent=1))
    else:
        comparison = compare(suite, digest, _read(args.baseline), _read(args.candidate))
        atomic_write_json(args.out, comparison)
        print(json.dumps({key: comparison[key] for key in ("half", "regression_pp", "interval_pp", "bar_pp",
                                                            "within_bar")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
