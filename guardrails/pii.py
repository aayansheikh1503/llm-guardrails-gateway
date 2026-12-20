"""PII detection and redaction, tuned for Indian and common global identifiers.

Regexes alone flag every 12-digit number as an Aadhaar and every 16-digit
number as a card. Where an identifier has a checksum (Aadhaar: Verhoeff,
cards: Luhn) we validate it, which removes most false positives.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# --- checksums -------------------------------------------------------------
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(number: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(number: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def luhn_valid(number: str) -> bool:
    total, alt = 0, False
    for ch in reversed(number):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


# --- detectors -------------------------------------------------------------
@dataclass(frozen=True)
class Detector:
    name: str
    pattern: re.Pattern
    validate: object = None  # callable(str) -> bool, or None

    def ok(self, match: str) -> bool:
        return self.validate is None or self.validate(match)


def _aadhaar_ok(m: str) -> bool:
    d = _digits(m)
    return len(d) == 12 and d[0] not in "01" and verhoeff_valid(d)


def _card_ok(m: str) -> bool:
    d = _digits(m)
    return 13 <= len(d) <= 19 and luhn_valid(d)


def _ipv4_ok(m: str) -> bool:
    return all(0 <= int(p) <= 255 for p in m.split("."))


DETECTORS: list[Detector] = [
    Detector("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    Detector("UPI_ID", re.compile(r"\b[\w.-]{2,}@(?:ok)?(?:axis|hdfcbank|icici|sbi|ybl|paytm|upi|apl|ibl|axl)\b", re.I)),
    Detector("PAN", re.compile(r"\b[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]\b")),
    Detector("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    Detector("CREDIT_CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), _card_ok),
    Detector("AADHAAR", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b"), _aadhaar_ok),
    Detector("PHONE_IN", re.compile(r"(?<![\w+])(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}\b")),
    Detector("IPV4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), _ipv4_ok),
]
# UPI before EMAIL in priority, so that "name@okaxis" is labelled UPI_ID.
_PRIORITY = {"UPI_ID": 0, "CREDIT_CARD": 1, "AADHAAR": 2, "EMAIL": 3, "PAN": 4, "IFSC": 5, "PHONE_IN": 6, "IPV4": 7}


@dataclass(frozen=True)
class Finding:
    type: str
    start: int
    end: int
    text: str


def find_pii(text: str, types: set[str] | None = None) -> list[Finding]:
    """All non-overlapping PII spans; on overlap the higher-priority type wins."""
    cands = []
    for det in DETECTORS:
        if types and det.name not in types:
            continue
        for m in det.pattern.finditer(text):
            if det.ok(m.group()):
                cands.append(Finding(det.name, m.start(), m.end(), m.group()))
    cands.sort(key=lambda f: (_PRIORITY[f.type], f.start))
    chosen: list[Finding] = []
    for f in cands:
        if all(f.end <= c.start or f.start >= c.end for c in chosen):
            chosen.append(f)
    return sorted(chosen, key=lambda f: f.start)


def redact(text: str, types: set[str] | None = None) -> tuple[str, list[Finding]]:
    """Replace each PII span with a typed placeholder like [EMAIL_1]."""
    findings = find_pii(text, types)
    counters: dict[str, int] = {}
    out, last = [], 0
    for f in findings:
        counters[f.type] = counters.get(f.type, 0) + 1
        out.append(text[last:f.start])
        out.append(f"[{f.type}_{counters[f.type]}]")
        last = f.end
    out.append(text[last:])
    return "".join(out), findings
