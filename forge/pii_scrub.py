"""PII scrubbing with validated detectors and per-type counters.

Extends the masking promised in the EuroHPC ethics self-assessment
(``prepare_corpus.scrub_pii``: e-mail, phone, IBAN) and reuses its e-mail and
IBAN patterns. Detectors validate before replacing, so ordinary numbers survive:

* ``iban``        - ``prepare_corpus`` IBAN pattern + ISO 13616 mod-97 check.
* ``pl_account``  - Polish account number without the letters PL: 26 digits
  with the same check digits as the IBAN.
* ``ro_cnp``      - Romanian personal numeric code: 13 digits, valid sex/century
  digit, calendar date, county code and the official 279146358279 checksum.
  Invalid CNP-shaped numbers are left untouched.
* ``credit_card`` - 13-19 digits (optional spaces/dashes), Luhn-valid.
* ``ipv4`` / ``ipv6`` - validated with :mod:`ipaddress`.
* ``email``       - ``prepare_corpus`` pattern.
* ``phone``       - international numbers (+CC, 00CC) and the national forms
  that differ from other numbers (``_PHONE_FORMS``).
* ``phone_nanp``  - North American numbers with separators.
* ``phone_labeled`` - any 6-15 digits right after a phone or fax label.

Replacement tokens and the application order come from
``pretrain_pipeline_v2.json`` ``pii``. Counts are returned per type; the stage
report aggregates them. Raw matches are never logged.
"""
from __future__ import annotations

import datetime as _dt
import ipaddress
import re
from collections import Counter
from typing import Callable, Iterator

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_IBAN = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]{2}|(?<=[a-z])[A-Z]{2})\d{2}"
    r"(?:[ -]?[A-Za-z0-9]{4}){2,7}(?:[ -]?[A-Za-z0-9]{1,4})?(?![A-Za-z0-9])"
)
_CNP = re.compile(r"(?<!\d)(?<!\.\d)[1-9](?:[ .-]?\d){12}(?!\d|\.\d)")
_CARD = re.compile(r"(?<![\d-])(?<!\.\d)(?:\d[ .-]?){12,18}\d(?![\d-]|\.\d)")
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_SMALL_QUAD = r"(?:\d\d?\.){3}\d\d?(?!\d)"
# Neither a part of a longer dotted number, nor an enzyme (EC 3.4.21.4), nor a version (Version("1.0.0.0")). Four numbers
# below 100 are no address either when they number a heading (they open a line before a full stop, a word or the end of the
# line) or follow a section word.
_IPV4 = re.compile(
    rf"(?=\d)(?<![\d.])(?<!\bEC )(?<!\bEC: )(?<!\bEC:)"
    rf"(?<!ersion )(?<!ersion=)(?<!ersion: )(?<!ersion=[\"'])(?<!ersion\([\"'])(?<!ersiunea )(?<!ersi[oó]n )(?<!ersione )"
    rf"(?!(?:(?<![^\n])|(?<=# )){_SMALL_QUAD}(?:\.|[ \t]+[^\W\d_]|[ \t]*(?![^\n])))"
    rf"(?!(?:(?<=ection )|(?<=§)|(?<=§ )|(?<=\bpct\. )|(?<=\b[Aa]rt\. )|(?<=unctul )|(?<=hapter )|(?<=[Tt]able )){_SMALL_QUAD})"
    rf"(?:{_OCTET}\.){{3}}{_OCTET}(?!\d|\.\d)")
_IPV6 = re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![0-9A-Fa-f:])")
_CNP_WEIGHTS = (2, 7, 9, 1, 4, 6, 3, 5, 8, 2, 7, 9)
_CNP_CENTURY = {"1": 1900, "2": 1900, "3": 1800, "4": 1800, "5": 2000, "6": 2000,
                "7": 1900, "8": 1900, "9": 1900}
# County (JJ) codes: 01-46 counties and Bucharest (40) with sectors 1-6 (41-46),
# 47/48 the former Bucharest sectors 7/8 (older CNPs), 51 Calarasi, 52 Giurgiu,
# and 70, allocated regardless of county under the newer CNP allocation rules
# (CNPs issued since 2024). Source: Romanian CNP structure as documented in the
# Wikipedia article "Cod numeric personal (Romania)", JJ table.
_CNP_COUNTIES = {f"{n:02d}" for n in range(1, 49)} | {"51", "52", "70"}


def valid_cnp(value: str) -> bool:
    value = re.sub(r"[ .-]", "", value)
    if len(value) != 13 or not value.isdigit() or value[0] == "0":
        return False
    year = _CNP_CENTURY[value[0]] + int(value[1:3])
    try:
        _dt.date(year, int(value[3:5]), int(value[5:7]))
    except ValueError:
        return False
    if value[7:9] not in _CNP_COUNTIES:
        return False
    checksum = sum(int(d) * w for d, w in zip(value[:12], _CNP_WEIGHTS)) % 11
    return (1 if checksum == 10 else checksum) == int(value[12])


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def valid_card(match: str) -> bool:
    digits = re.sub(r"[ .-]", "", match)
    return 13 <= len(digits) <= 19 and digits[0] in "23456" and luhn_valid(digits)


def valid_iban(match: str) -> bool:
    compact = re.sub(r"[ -]", "", match).upper()
    if not (15 <= len(compact) <= 34 and compact[:2].isalpha() and compact[2:4].isdigit()):
        return False
    rearranged = compact[4:] + compact[:4]
    try:
        number = int("".join(str(int(ch, 36)) for ch in rearranged))
    except ValueError:
        return False
    return number % 97 == 1


_PL_ACCOUNT = re.compile(r"(?<![\w.,-])\d{2}(?:[ -]?\d{4}){6}(?![\w-])")


def valid_pl_account(match: str) -> bool:
    return valid_iban("PL" + re.sub(r"[ -]", "", match))


def valid_ipv6(match: str) -> bool:
    groups = [group for group in match.split(":") if group]
    if len(groups) < 2:
        return False
    if len(groups) == 2 and not (len(groups[0]) == 4 or any(c in "abcdefABCDEF" for g in groups for c in g)):
        return False
    try:
        ipaddress.IPv6Address(match)
    except ValueError:
        return False
    return True


def valid_ipv4(match: str) -> bool:
    try:
        ipaddress.IPv4Address(match)
    except ValueError:
        return False
    return True


# Phone numbers. The forms, and what they must not take (docs/records/pii-scrub-20261216), were measured on raw web pages,
# PDFs and PubMed articles in nine languages.
_DASH = r"[-‐‑–]"
_GAP = rf"(?: ?/ ?| ?{_DASH} ?|[ .])"  # after the area code: 0264/555014, 020 - 555 01 23
_SEP = rf"(?:{_DASH}|[ .])"  # between the groups of a number
_PHONE_FORMS = (
    # +40 721 555 014, 0040 721 555 014, +49 (0)30 23125 123, +1 (212) 555-0147; not the cents of an amount (1.234,00 12.345)
    rf"(?:\+|(?<!\d )(?<!\d,)00(?: |(?=[34]\d)|(?=[1-9]\d{{0,2}}[ .-])))[1-9]\d{{0,2}}(?: ?{_DASH} ?|[ ./])?(?:\(0\) ?)?"
    rf"(?:\(\d{{1,4}}\) ?)?\d{{1,10}}(?:{_GAP}\d{{2,8}}){{0,5}}",
    # 01 99 00 12 34, one separator throughout and not a part of a longer row
    r"(?<!\d )0[1-9](?:(?: \d\d){4}|(?:\.\d\d){4}|(?:-\d\d){4})(?![ .-]\d)",
    # an area code of two digits: 06-55501234, 02 5550 1234, 02 555 01 23, 06 5550123
    rf"\(?0[1-9]\)?(?:{_GAP}(?:\d{{8}}|\d{{3}}{_SEP}\d\d{_SEP}\d\d|\d{{4}}{_SEP}\d{{4}})|(?: ?/ ?|[ .])\d{{7}})",
    # an area code of three to six digits: 0264/555014, (030) 23125-123, 021 555 01 47
    rf"(?:\(0[1-9]\d{{1,4}}\)(?:{_GAP})?|0[1-9]\d{{1,4}}{_GAP})(?:\d{{2,5}}(?:{_SEP}\d{{2,5}}){{1,3}}|\d{{4,8}})(?:{_DASH}\d{{1,4}})?",
    # 0721555014
    r"0[1-9]\d{7,9}",
    # an area code in brackets without a 0: (11) 95555-0123, (22) 555 01 23
    rf"\([1-9]\d\) ?(?:9 ?)?(?:\d{{4}}{_SEP}\d{{4}}|\d{{3}}{_SEP}\d\d{_SEP}\d\d)",
    # Poland, Spain, Portugal and Italian mobiles, not as a part of a row of numbers or decimal amount:
    # 22 555 01 23, 21 123 4567, 910 55 01 23, 612 345 678, 601-555-012, 612345678, 347 123 4567, 3471234567
    r"(?<!\d[ /-])(?:[1-9]\d (?:\d{3} \d\d \d\d|\d{3}-\d\d-\d\d)"
    r"|2[1-9] \d{3}[ -]\d{4}"
    r"|[4-9]\d\d(?: \d\d \d\d \d\d|\.\d\d\.\d\d\.\d\d|-\d\d-\d\d-\d\d| \d{3} \d{3}|-\d{3}-\d{3}|\.\d{3}\.\d{3}|\d{6})"
    r"|3[1-9]\d(?: \d{3} \d{3,4}|-\d{3}-\d{3,4}|\.\d{3}\.\d{3,4}| \d\d \d\d \d{2,3}| \d{6,7}|\d{6,7}))(?![ /-]\d|,\d)",
)
# Not inside a word, a decimal, an identifier (DMS-0312345), a path, a DOI, an ISBN or an Italian VAT number, nor a file name.
_PHONE = re.compile(
    r"(?=[+(\d])(?<![\w.+#=])(?<![\w.]-)(?<![^\W\d]/)(?<!10\.\d{4}/)(?<!10\.\d{5}/)(?<!97[89] )(?<!ISBN )(?<!ISBN: )(?<!ISBN:)"
    rf"(?<!IVA )(?<!IVA: )(?<!\d{{4}} - )(?:{'|'.join(_PHONE_FORMS)})"
    r"(?!\w|\.\d|-\d|\.(?:html?|php|jpe?g|png|gif|pdf|aspx?|xml|txt|docx?)\b)")
_PHONE_NANP = re.compile(r"(?<![\w.+])(?:\+?1[ .-])?\(?[2-9]\d{2}\)?[ .-]\d{3}[ .-]\d{4}(?!\w|[.-]\d)")
_PHONE_LABEL = (r"(?:t[eé]l(?:[eé](?:phones?|phonique|fax|f[oó]n\w{0,9}|foon\w{0,8}|f|m[oó]vel)|f)?|tlf|tfno?|phones?|fone?|fax|faks"
                r"|mob(?:ile?|iel|iltelefon|ilfunk|il)?|m[oó]vil|cell(?:ulare| ?phone|(?=[.:]))|gsm|handy|whatsapp|hotline"
                r"|infolin(?:e|ia)|(?!(?-i:pH))ph)")  # "pH 7.0-7.5" is chemistry
_PHONE_LABELED = re.compile(
    rf"(?i)(?<!\w){_PHONE_LABEL}(?!\w)\.?(?:[ \t]?[/&+,][ \t]?(?:tel|fax|mob)\w{{0,12}}\.?)?"
    rf"(?:[ \t]?(?:nr|no|n[°º]|number|num[aă]rul|n[uú]mero|al|la|au|at)\.?)?[ \t]{{0,3}}(?:[:;=]|{_DASH})?[ \t]{{0,3}}"
    rf"(?P<number>(?:\+{{1,2}}|\(\+?)?\d(?:[ ()./‐‑–-]{{0,3}}\d){{5,14}})(?!\w)")
_DATE = re.compile(r"(?<!\d)(?:[0-3]?\d[./-][01]?\d[./-](?:19|20)\d\d|(?:19|20)\d\d[./-][01]?\d[./-][0-3]?\d)(?!\d)")
_YEAR = re.compile(r"(?:19|20)\d\d")
_DECIMAL = re.compile(r"[+-]?\d+\.\d+")
_BINARY = re.compile(r"[+(]?[01][01 ()./-]*")  # bit patterns, +1 000 000
_GSM_BANDS = {"700", "800", "850", "900", "1700", "1800", "1900", "2100", "2600"}  # GSM 850/900/1800/1900


def valid_phone(match: str) -> bool:
    """A plausible length, and no decimal, date, range of numbers, row of years or counting sequence."""
    groups = re.findall(r"\d+", match)
    digits = "".join(groups)
    if _DECIMAL.fullmatch(match) or _BINARY.fullmatch(match) or _DATE.search(match):
        return False
    if match.startswith(("+", "00")):
        return 8 <= len(digits) - 2 * match.startswith("00") - ("(0)" in match) <= 15
    if not 9 <= len(digits) <= 13 or len(set(digits)) <= 2 or digits in "01234567890123456789" or digits.endswith("000000"):
        return False
    if len(groups) == 2 and (len(groups[0]) == len(groups[1]) and groups[1][0] == "0" or re.fullmatch(r"0\d{4}-\d{4}", match)):
        return False  # pages 01234-01245, the ZIP code 02139-4307
    if len(groups) >= 4 and all(int(b) - int(a) == 1 for a, b in zip(groups, groups[1:])):
        return False  # 01 02 03 04 05
    return len(digits) > 11 or not any(_YEAR.fullmatch(g) for g in groups[1:3])


def valid_labeled_phone(number: str) -> bool:
    groups = re.findall(r"\d+", number)
    digits = len("".join(groups))
    if _DATE.search(number) and digits < 10 or all(_YEAR.fullmatch(g) or g in _GSM_BANDS for g in groups):
        return False
    if re.fullmatch(r"\d\d?(?:[ .]\d{3})+", number) or re.match(r"\d\d?\.\d", number) and digits < 8:  # 1 200 000, 7.45 1000
        return False
    return digits > 6 or all(len(g) >= 2 for g in groups)


DETECTORS: dict[str, tuple[re.Pattern, Callable[[str], bool] | None]] = {
    "email": (_EMAIL, None),
    "ipv6": (_IPV6, valid_ipv6),
    "ipv4": (_IPV4, valid_ipv4),
    "iban": (_IBAN, valid_iban),
    "pl_account": (_PL_ACCOUNT, valid_pl_account),
    "ro_cnp": (_CNP, valid_cnp),
    "credit_card": (_CARD, valid_card),
    "phone": (_PHONE, valid_phone),
    "phone_nanp": (_PHONE_NANP, None),
    "phone_labeled": (_PHONE_LABELED, valid_labeled_phone),
}


def _searcher(pattern: str) -> Callable[[str], bool]:
    compiled = re.compile(pattern)
    return lambda text: compiled.search(text) is not None


# Necessary conditions for each detector to match at all: every accepted match
# of the detector contains a substring matched by the precheck (which has no
# lookarounds and starts with a literal or a small class, so it scans several
# times faster). A False only skips a regex pass that could not have replaced
# anything, so the output is unchanged:
#   email        "@"
#   ipv6         two group colons: ":" + up to 4 hex digits + ":"
#   ipv4         a.b.c.d contains ".b.c.d" (octets are 1-3 digits)
#   iban         two capitals then two digits
#   pl_account   26 digits in groups of 2 and 4
#   ro_cnp       13 digits in a row
#   credit_card  13 digits, each but the last optionally followed by " " or "-"
#   phone        8 digits with at most 4 other characters between two of them
#   phone_labeled  a label, and 6 digits with at most 3 others between two
_has_label = _searcher(r"(?i)t[eé]l|tlf|tfn|fon|phone|fax|faks|mob|m[oó]vil|cell|gsm|handy|whatsapp|hotline|infolin|ph")
_has_six_digits = _searcher(r"\d(?:[ ()./‐‑–-]{0,3}\d){5}")
PRECHECKS: dict[str, Callable[[str], bool]] = {
    "email": lambda text: "@" in text,
    "ipv6": _searcher(r":[0-9A-Fa-f]{0,4}:"),
    "ipv4": _searcher(r"\.\d{1,3}\.\d{1,3}\.\d"),
    "iban": _searcher(r"[A-Za-z]{2}\d{2}"),
    "pl_account": _searcher(r"\d\d(?:[ -]?\d{4}){6}"),
    "ro_cnp": _searcher(r"\d(?:[ .-]?\d){12}"),
    "credit_card": _searcher(r"(?:\d[ .-]?){12}\d"),
    "phone": _searcher(r"\d(?:[ ()./‐‑–-]{0,4}\d){7}"),
    "phone_nanp": _searcher(r"\d{3}[ .-]\d{4}"),
    "phone_labeled": lambda text: _has_six_digits(text) and _has_label(text),
}


def spans(text: str, kind: str) -> Iterator[tuple[int, int]]:
    """Where ``text`` holds a value of ``kind`` that passes its validator. A pattern that matches more than the value (a
    phone label) names the value ``number``."""
    pattern, validator = DETECTORS[kind]
    group = pattern.groupindex.get("number", 0)
    for match in pattern.finditer(text):
        if validator is None or validator(match.group(group)):
            yield match.span(group)


def scrub(text: str, config: dict, *, precheck: bool = True) -> tuple[str, Counter]:
    """Replace configured PII types in order; return (text, per-type counts).

    ``precheck=False`` runs every regex pass (the reference behaviour that the
    equivalence tests compare against).
    """
    counts: Counter = Counter()
    for kind in config["types"]:
        if kind not in DETECTORS:
            raise ValueError(f"unknown PII type {kind!r}")
        if precheck and not PRECHECKS[kind](text):
            continue
        token, parts, position = config["replacements"][kind], [], 0
        for start, end in spans(text, kind):
            parts += (text[position:start], token)
            position = end
            counts[kind] += 1
        if parts:
            text = "".join((*parts, text[position:]))
    return text, counts


def find(text: str, config: dict) -> list[tuple[str, int, int]]:
    """The (kind, start, end) of every match that ``scrub`` would replace, for callers that need the position. As
    there, a span that one type takes is out of reach for the types after it."""
    found = []
    for kind in config["types"]:
        hits = list(spans(text, kind))
        for start, end in hits:
            text = text[:start] + "\x00" * (end - start) + text[end:]
        found += [(kind, start, end) for start, end in hits]
    return found


class PIIStage:
    def __init__(self, config: dict):
        self.config = config
        self.counts: Counter = Counter()

    def __call__(self, row: dict) -> tuple[dict, str]:
        text, counts = scrub(row["text"], self.config)
        if not counts:
            return row, "kept"
        self.counts.update(counts)
        out = dict(row)
        out["text"] = text
        out["annotations"] = {**row.get("annotations", {}), "pii_replacements": dict(sorted(counts.items()))}
        return out, "kept-scrubbed"
