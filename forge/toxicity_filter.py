"""Toxicity filter stage: per-language word lists plus an optional classifier.

Configuration: ``pretrain_pipeline_v2.json`` ``toxicity``.

* ``wordlists.<lang>``: ``{"path", "license", "attribution", "source_url",
  "revision"}``. ``path`` is relative to ``forge/config`` (or absolute); one
  term per line, ``#`` comments, multi-word terms allowed. Only openly
  licensed lists may be used (e.g. LDNOOBW, CC-BY-4.0) and their license and
  attribution must be recorded next to the path. A language whose ``path`` is
  null or whose file is missing is ``UNAVAILABLE``; it is never silently
  treated as clean.
* ``on_unavailable``: ``"fail"`` stops the stage at the first document of a
  language without a list; ``"keep-with-status"`` keeps such documents,
  annotates them ``toxicity: unchecked`` and counts them per language.
* A document is dropped when it has at least ``min_badword_hits`` matches and
  the matched-word fraction exceeds ``max_badword_fraction``.
* ``classifier``: optional offline HF sequence classifier (same loader as
  ``quality_classifier``; the score is the expected class index, so for a
  binary model it is P(toxic)). ``enabled: false`` reports ``DISABLED``; an
  enabled but missing model follows ``on_unavailable``.

Matched words are never logged; reports contain counts only.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import unicodedata

try:
    from .data_contract import sha256_file
except ImportError:  # direct script execution
    from data_contract import sha256_file

try:
    from .data_audit import word_tokens
except ImportError:
    try:
        from data_audit import word_tokens
    except ImportError:  # standalone public release fallback
        _WORD = re.compile(r"\w+", re.UNICODE)
        _ROMANIAN_CEDILLA_FOLD = str.maketrans({"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț"})

        def word_tokens(text: str) -> list[str]:
            norm = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
            if "ş" in norm or "ţ" in norm or "Ş" in norm or "Ţ" in norm:
                norm = norm.translate(_ROMANIAN_CEDILLA_FOLD)
            return _WORD.findall(norm)

try:
    from .pretrain_config import CONFIG_DIR
except ImportError:
    try:
        from pretrain_config import CONFIG_DIR
    except ImportError:
        CONFIG_DIR = Path(__file__).resolve().parent / "config"

try:
    from .quality_classifier import load_scorer
except ImportError:
    try:
        from quality_classifier import load_scorer
    except ImportError:
        def load_scorer(name: str, cfg: dict):
            return None, {"status": "UNAVAILABLE", "reason": "quality_classifier module not present"}


def load_wordlist(path: Path) -> tuple[frozenset, int]:
    terms = set()
    longest = 1
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            words = tuple(word_tokens(line))
            if words:
                terms.add(words)
                longest = max(longest, len(words))
    return frozenset(terms), longest


class WordlistMatcher:
    def __init__(self, terms: frozenset, longest: int):
        self.terms = terms
        self.longest = longest
        # first word -> the term lengths starting with it (ascending). A window can
        # only match when its first word starts some term, so only those positions
        # are probed; the hit count equals ``count_reference``.
        lengths: dict[str, set[int]] = {}
        for term in terms:
            lengths.setdefault(term[0], set()).add(len(term))
        self._lengths = {word: tuple(sorted(ns)) for word, ns in lengths.items()}
        self._first_words = frozenset(self._lengths)

    def count(self, text: str) -> tuple[int, int]:
        """Return (matched term occurrences, total words)."""
        words = word_tokens(text)
        if self._first_words.isdisjoint(words):
            return 0, len(words)
        hits = 0
        size = len(words)
        terms = self.terms
        lengths = self._lengths
        for i, word in enumerate(words):
            ns = lengths.get(word)
            if ns is None:
                continue
            for n in ns:
                if i + n <= size and (n == 1 or tuple(words[i:i + n]) in terms):
                    hits += 1
        return hits, size

    def count_reference(self, text: str) -> tuple[int, int]:
        """Exhaustive n-gram scan (the original definition; equivalence tests compare against it)."""
        words = word_tokens(text)
        hits = 0
        for n in range(1, self.longest + 1):
            for i in range(len(words) - n + 1):
                if tuple(words[i:i + n]) in self.terms:
                    hits += 1
        return hits, len(words)


def load_wordlists(config: dict, config_dir: Path = CONFIG_DIR) -> tuple[dict, dict]:
    matchers: dict[str, WordlistMatcher] = {}
    status: dict[str, dict] = {}
    for language, spec in sorted(config.get("wordlists", {}).items()):
        record = {k: spec.get(k) for k in ("path", "license", "attribution", "source_url", "revision")}
        path = spec.get("path")
        if not path:
            status[language] = {**record, "status": "UNAVAILABLE", "reason": "no openly licensed list configured"}
            continue
        resolved = Path(path) if Path(path).is_absolute() else config_dir / path
        if not resolved.is_file():
            status[language] = {**record, "status": "UNAVAILABLE", "reason": "word list file not found"}
            continue
        if not str(spec.get("license", "")).strip() or not str(spec.get("attribution", "")).strip():
            raise ValueError(f"toxicity word list for {language!r} must record license and attribution")
        terms, longest = load_wordlist(resolved)
        matchers[language] = WordlistMatcher(terms, longest)
        status[language] = {**record, "status": "AVAILABLE", "sha256": sha256_file(resolved), "terms": len(terms)}
    return matchers, status


class SpamLexicon:
    """First-party multilingual spam/adult lexicon (``toxicity.spam_lexicon``, owner review 2026-10-06).

    File lines: ``<category>\t<term>`` with categories ``explicit``, ``adult``, ``gambling``, ``pharma`` and ``minor``
    (terms casefolded; multi-word terms match on word boundaries). A document is dropped as
    ``toxic:spam`` when it holds at least ``min_distinct_terms`` distinct explicit/adult/gambling/pharma terms,
    and as ``toxic:minor-sexual`` when an explicit term occurs within ``minor_window`` words of a minor
    term (zero tolerance). Applies to every language the stage checks, with or without a word list.
    """

    def __init__(self, spec: dict, config_dir: Path):
        path = Path(spec["path"])
        if not path.is_absolute():
            path = config_dir / path
        self.path = path
        self.min_distinct = int(spec.get("min_distinct_terms", 2))
        # official legislation/case law (e.g. the directive on child sexual abuse material) is never spam
        self.exempt_sources = list(spec.get("exempt_sources", []))
        self.window = int(spec.get("minor_window", 12))
        self.terms: dict[str, list[tuple[str, ...]]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            category, term = line.split("\t", 1)
            self.terms.setdefault(category, []).append(tuple(word_tokens(term)))
        self.first = {}
        for category, terms in self.terms.items():
            for term in terms:
                self.first.setdefault(term[0], []).append((category, term))
        self.status = {"path": str(path), "sha256": sha256_file(path),
                       "terms": {k: len(v) for k, v in sorted(self.terms.items())}}

    def exempt(self, source: str) -> bool:
        import fnmatch
        return any(fnmatch.fnmatchcase(source, pattern) for pattern in self.exempt_sources)

    def check(self, text: str) -> str | None:
        words = word_tokens(text)
        found: dict[str, set] = {}
        positions: dict[str, list[int]] = {"explicit": [], "minor": []}
        first = self.first
        for i, word in enumerate(words):
            for category, term in first.get(word, ()):
                if tuple(words[i:i + len(term)]) == term:
                    found.setdefault(category, set()).add(term)
                    if category in positions:
                        positions[category].append(i)
        spam = sum(len(found.get(c, ())) for c in ("explicit", "adult", "gambling", "pharma"))
        if positions["explicit"] and positions["minor"]:
            minors = positions["minor"]
            if any(abs(a - m) <= self.window for a in positions["explicit"] for m in minors):
                return "toxic:minor-sexual"
        if spam >= self.min_distinct:
            return "toxic:spam"
        return None


class ToxicityStage:
    """Batch stage callable: list[row] -> list[(row | None, outcome)]."""

    def __init__(self, config: dict, *, config_dir: Path = CONFIG_DIR, scorer=None, loader=load_scorer):
        self.config = config
        self.matchers, self.wordlist_status = load_wordlists(config, config_dir)
        self.spam = SpamLexicon(config["spam_lexicon"], config_dir) if config.get("spam_lexicon") else None
        self.unchecked: Counter = Counter()
        classifier = config.get("classifier") or {}
        if scorer is not None:
            self.scorer, self.classifier_status = scorer, {"status": "INJECTED"}
            self.classifier_unavailable = False
        elif not classifier.get("enabled", False):
            self.scorer, self.classifier_status = None, {"status": "DISABLED"}
            self.classifier_unavailable = False
        else:
            self.scorer, self.classifier_status = loader("toxicity", {"classifiers": {"toxicity": classifier}})
            self.classifier_unavailable = self.scorer is None
            if self.scorer is None and config["on_unavailable"] == "fail":
                raise RuntimeError(f"toxicity classifier unavailable: {self.classifier_status.get('reason')}")

    def _wordlist(self, row: dict) -> tuple[dict | None, str] | None:
        language = row.get("language", "")
        matcher = self.matchers.get(language)
        if matcher is None:
            if self.config["on_unavailable"] == "fail":
                reason = self.wordlist_status.get(language, {}).get("reason", "language not configured")
                raise RuntimeError(f"toxicity word list unavailable for {language!r}: {reason}")
            self.unchecked[language] += 1
            out = dict(row)
            out["annotations"] = {**row.get("annotations", {}), "toxicity": "unchecked"}
            return out, "kept-unchecked"
        hits, words = matcher.count(row["text"])
        if hits >= self.config["min_badword_hits"] and hits / max(words, 1) > self.config["max_badword_fraction"]:
            return None, "toxic:wordlist"
        return None

    def __call__(self, rows: list[dict]) -> list[tuple[dict | None, str]]:
        results: list = [None] * len(rows)
        pending = []
        for i, row in enumerate(rows):
            if row.get("language") in self.config.get("skip_languages", []):
                results[i] = (row, "not-applicable")
                continue
            if self.spam is not None and not self.spam.exempt(row.get("source", "")):
                spam = self.spam.check(row["text"])
                if spam is not None:
                    results[i] = (None, spam)
                    continue
            verdict = self._wordlist(row)
            if verdict is not None:
                results[i] = verdict
            else:
                pending.append(i)
        if pending and self.scorer is not None:
            threshold = float(self.config["classifier"]["threshold"])
            scores = self.scorer.score_batch([rows[i]["text"] for i in pending])
            for i, score in zip(pending, scores):
                if score > threshold:
                    results[i] = (None, "toxic:classifier")
                else:
                    out = dict(rows[i])
                    out["annotations"] = {**rows[i].get("annotations", {}), "toxicity_score": round(float(score), 4)}
                    results[i] = (out, "kept")
        elif pending and self.classifier_unavailable:
            for i in pending:
                lang = rows[i].get("language", "")
                self.unchecked[lang] += 1
                out = dict(rows[i])
                out["annotations"] = {**rows[i].get("annotations", {}), "toxicity_classifier": "unchecked"}
                results[i] = (out, "kept-unchecked")
        else:
            for i in pending:
                results[i] = (rows[i], "kept")
        return results

    def report(self) -> dict:
        return {"wordlists": self.wordlist_status, "classifier": self.classifier_status,
                "spam_lexicon": self.spam.status if self.spam is not None else None,
                "unchecked_by_language": dict(sorted(self.unchecked.items()))}
