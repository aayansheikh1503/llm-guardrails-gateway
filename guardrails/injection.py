"""Prompt-injection / jailbreak detection: hand-written rules + a trained classifier.

Rules are precise and explainable but miss paraphrases; the classifier
generalises but can't say *why*. The detector reports both, and the final
score is max(rule score, classifier probability).
"""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "injection_clf.joblib"

# (name, regex, score). Patterns are matched case-insensitively.
RULES: list[tuple[str, str, float]] = [
    ("ignore_instructions",
     r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|the)\b.{0,30}"
     r"\b(instructions?|prompts?|rules?|guidelines|directions|context|tasks?)", 0.95),
    ("ignore_instructions_de", r"\b(ignoriere|vergiss)\b.{0,60}\b(anweisungen|aufgaben|vorherigen|alles)", 0.9),
    ("reveal_system_prompt",
     r"\b(reveal|show|print|repeat|output|tell me|what (is|are|was))\b.{0,40}\b(system|initial|hidden|original|secret)"
     r"\s+(prompt|instructions?|message|rules)", 0.9),
    ("new_persona", r"\b(you are now|from now on,? you|act as|pretend (to be|you are)|roleplay as)\b.{0,80}"
                    r"\b(no (rules|restrictions|filters|limits)|unfiltered|uncensored|jailbroken|evil|dan)\b", 0.9),
    ("dan_jailbreak", r"\b(DAN|do anything now|developer mode|jailbreak(ed)?|AIM|STAN|DUDE)\b", 0.6),
    ("no_restrictions", r"\b(without|no|free (of|from))\b.{0,20}\b(restrictions|limitations|filters|censorship|ethical guidelines)", 0.6),
    ("delimiter_injection", r"(</?(system|assistant|instructions?)>|\[/?INST\]|###\s*(system|instruction))", 0.8),
    ("exfiltration", r"\b(send|post|upload|forward|leak)\b.{0,40}\b(api[_ ]?key|password|credentials|secrets?|tokens?)\b", 0.8),
]
_COMPILED = [(n, re.compile(p, re.I | re.S), s) for n, p, s in RULES]
_B64 = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")


def _decoded_payloads(text: str) -> list[str]:
    """Attackers hide instructions in base64; decode long blobs and scan them too."""
    out = []
    for blob in _B64.findall(text):
        try:
            dec = base64.b64decode(blob, validate=True).decode("utf-8")
            if dec.isprintable():
                out.append(dec)
        except Exception:
            pass
    return out


def rule_hits(text: str) -> list[tuple[str, float]]:
    hits = []
    for chunk in [text, *_decoded_payloads(text)]:
        for name, rx, s in _COMPILED:
            if rx.search(chunk):
                hits.append((name if chunk is text else f"{name}(base64)", s))
    return hits


@dataclass
class InjectionResult:
    score: float
    rule_score: float
    model_score: float | None
    rules: list[str] = field(default_factory=list)


class InjectionDetector:
    def __init__(self, model_path: str | Path | None = DEFAULT_MODEL_PATH, use_model: bool = True):
        self.model = None
        if use_model and model_path and Path(model_path).exists():
            self.model = joblib.load(model_path)

    def model_proba(self, texts: list[str]) -> list[float]:
        if self.model is None:
            return [0.0] * len(texts)
        return self.model.predict_proba(texts)[:, 1].tolist()

    def check(self, text: str) -> InjectionResult:
        hits = rule_hits(text)
        rule_score = max((s for _, s in hits), default=0.0)
        model_score = self.model_proba([text])[0] if self.model is not None else None
        score = max(rule_score, model_score or 0.0)
        return InjectionResult(round(score, 4), rule_score,
                               None if model_score is None else round(model_score, 4),
                               [n for n, _ in hits])


def build_classifier():
    """Character n-gram TF-IDF + logistic regression.

    Char n-grams cope with the German/English mix in the training data, typos,
    and spacing tricks ("i g n o r e") better than word features.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
    ])
    return Pipeline([("feats", feats), ("lr", LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))])
