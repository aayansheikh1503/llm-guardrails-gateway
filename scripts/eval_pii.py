"""Evaluate the PII detector on a SYNTHETIC labelled set (seeded, reproducible).

Real PII can't be published, so we generate sentences from templates with
(a) valid identifiers and (b) look-alike distractors: random 12-digit order
numbers, 16-digit references that fail Luhn, dates, prices. We compare the
checksum-validated detector against the same regexes without validation.

    python scripts/eval_pii.py
"""
from __future__ import annotations

import json
import random
import string
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guardrails import pii  # noqa: E402

rng = random.Random(7)


def luhn_complete(prefix: str) -> str:
    for d in "0123456789":
        if pii.luhn_valid(prefix + d):
            return prefix + d
    raise AssertionError


def gen_aadhaar() -> str:
    first = str(rng.randint(2, 9)) + "".join(rng.choices(string.digits, k=10))
    n = first + pii.verhoeff_check_digit(first)
    return f"{n[:4]} {n[4:8]} {n[8:]}"


def gen_card() -> str:
    n = luhn_complete("4" + "".join(rng.choices(string.digits, k=14)))
    return " ".join(n[i:i + 4] for i in range(0, 16, 4))


def gen_pan() -> str:
    return "".join(rng.choices(string.ascii_uppercase, k=3)) + "P" + rng.choice(string.ascii_uppercase) + \
        "".join(rng.choices(string.digits, k=4)) + rng.choice(string.ascii_uppercase)


def gen_phone() -> str:
    n = str(rng.randint(6, 9)) + "".join(rng.choices(string.digits, k=9))
    return rng.choice([n, f"+91 {n[:5]} {n[5:]}", f"+91-{n}"])


def gen_email() -> str:
    return f"{rng.choice(['ravi','anita.k','dev_99','s.iyer'])}{rng.randint(1,999)}@{rng.choice(['gmail.com','example.org','rvu.edu.in'])}"


GENERATORS = {"AADHAAR": gen_aadhaar, "CREDIT_CARD": gen_card, "PAN": gen_pan, "PHONE_IN": gen_phone, "EMAIL": gen_email}
TEMPLATES = ["My {t} is {v}, please update it.", "Contact: {v}", "Please verify {v} for the KYC form.",
             "{v} was entered on the form yesterday."]


def bad_luhn_card() -> str:
    while True:
        n = "4" + "".join(rng.choices(string.digits, k=15))
        if not pii.luhn_valid(n):
            return " ".join(n[i:i + 4] for i in range(0, 16, 4))


def bad_aadhaar() -> str:
    while True:
        n = str(rng.randint(2, 9)) + "".join(rng.choices(string.digits, k=11))
        if not pii.verhoeff_valid(n):
            return n


DISTRACTORS = [
    lambda: f"Your order number is {bad_aadhaar()}.",
    lambda: f"Reference {bad_luhn_card()} has been processed.",
    lambda: f"The invoice total was Rs {rng.randint(1000, 999999)}.",
    lambda: f"Meeting on {rng.randint(1,28)}/{rng.randint(1,12)}/2026 at {rng.randint(1,12)} pm.",
    lambda: f"Tracking id {rng.randint(10**9, 10**10 - 1)}{rng.randint(10, 99)} shipped.",
]


def build(n_pos: int = 100, n_neg: int = 300):
    rows = []
    for t, gen in GENERATORS.items():
        for _ in range(n_pos):
            rows.append((rng.choice(TEMPLATES).format(t=t.lower(), v=gen()), {t}))
    for _ in range(n_neg):
        rows.append((rng.choice(DISTRACTORS)(), set()))
    return rows


def evaluate(rows, validate: bool) -> dict:
    saved = {d.name: d.validate for d in pii.DETECTORS}
    if not validate:
        pii.DETECTORS[:] = [pii.Detector(d.name, d.pattern, None) for d in pii.DETECTORS]
    try:
        tp, fp, fn = Counter(), Counter(), Counter()
        for text, gold in rows:
            pred = {f.type for f in pii.find_pii(text)}
            for t in pred & gold: tp[t] += 1
            for t in pred - gold: fp[t] += 1
            for t in gold - pred: fn[t] += 1
    finally:
        pii.DETECTORS[:] = [pii.Detector(d.name, d.pattern, saved[d.name]) for d in pii.DETECTORS]
    types = sorted(set(tp) | set(fp) | set(fn))
    per = {t: {"precision": round(tp[t] / max(1, tp[t] + fp[t]), 3), "recall": round(tp[t] / max(1, tp[t] + fn[t]), 3),
               "false_positives": fp[t]} for t in types}
    T, F, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    return {"micro_precision": round(T / max(1, T + F), 3), "micro_recall": round(T / max(1, T + N), 3), "per_type": per}


def main() -> None:
    rows = build()
    rep = {"dataset": f"synthetic, seed 7: {sum(bool(g) for _, g in rows)} sentences with PII, "
                      f"{sum(not g for _, g in rows)} look-alike distractors",
           "with_checksums": evaluate(rows, True), "regex_only": evaluate(rows, False)}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "pii_eval.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
