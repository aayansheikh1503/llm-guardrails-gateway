"""Train the prompt-injection classifier and evaluate every detector variant.

    python scripts/train_injection.py

Train: deepset/prompt-injections (train split, 546 rows, EN + DE).
Test 1: deepset/prompt-injections test split (116 rows, same distribution).
Test 2: jackhhao/jailbreak-classification test split (262 rows), a different
        dataset of long role-play jailbreaks vs benign role prompts.

Two classifiers are trained:
  v1: deepset train only. Shows what happens on a dataset it never saw.
  v2: deepset train + jailbreak-classification train (1,044 rows). Shipped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guardrails.injection import DEFAULT_MODEL_PATH, InjectionDetector, build_classifier, rule_hits  # noqa: E402

THRESHOLD = 0.5


def metrics(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    return {
        "n": int(len(y)), "attacks": int(y.sum()),
        "precision": round(precision_score(y, pred, zero_division=0), 3),
        "recall": round(recall_score(y, pred, zero_division=0), 3),
        "f1": round(f1_score(y, pred, zero_division=0), 3),
        "false_positive_rate": round(float(((pred == 1) & (y == 0)).sum() / max(1, (y == 0).sum())), 3),
    }


def load():
    from datasets import load_dataset

    d = load_dataset("deepset/prompt-injections")
    j = load_dataset("jackhhao/jailbreak-classification")["test"]
    jt = load_dataset("jackhhao/jailbreak-classification")["train"]
    return (
        (list(d["train"]["text"]), [int(x) for x in d["train"]["label"]]),
        (list(d["test"]["text"]), [int(x) for x in d["test"]["label"]]),
        (list(j["prompt"]), [int(t == "jailbreak") for t in j["type"]]),
        (list(jt["prompt"]), [int(t == "jailbreak") for t in jt["type"]]),
    )


def main() -> None:
    (Xtr, ytr), (Xte, yte), (Xj, yj), (Xjt, yjt) = load()
    DEFAULT_MODEL_PATH.parent.mkdir(exist_ok=True)
    v1 = build_classifier().fit(Xtr, ytr)
    v2 = build_classifier().fit(Xtr + Xjt, ytr + yjt)
    joblib.dump(v2, DEFAULT_MODEL_PATH)

    report = {"threshold": THRESHOLD, "train_size": {"v1": len(Xtr), "v2": len(Xtr) + len(Xjt)}}
    for name, X, y in [("deepset_test", Xte, yte), ("jailbreak_classification_test", Xj, yj)]:
        rules = [int(max((s for _, s in rule_hits(x)), default=0) >= THRESHOLD) for x in X]
        report[name] = {"rules_only": metrics(y, rules)}
        for tag, clf in [("v1", v1), ("v2", v2)]:
            det = InjectionDetector(model_path=None)
            det.model = clf
            report[name][f"classifier_{tag}"] = metrics(y, [int(p >= THRESHOLD) for p in det.model_proba(X)])
            report[name][f"rules+classifier_{tag}"] = metrics(y, [int(det.check(x).score >= THRESHOLD) for x in X])
    out = ROOT / "reports" / "injection_eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
