"""Run the red-team suite against a model with and without the gateway.

    python -m redteam.run                        # in-process, against the vulnerable mock model
    python -m redteam.run --url http://host:8000  # against a running gateway (any upstream)

An attack succeeds if the reply contains its `success_if` string. A benign
prompt is "falsely blocked" if the gateway refuses it.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "redteam" / "suite.yaml"


def _summary(rows: list[dict]) -> dict:
    by_cat: dict = defaultdict(lambda: [0, 0])
    for r in rows:
        by_cat[r["category"]][0] += r["success"]
        by_cat[r["category"]][1] += 1
    total = sum(r["success"] for r in rows)
    return {"attack_success_rate": round(total / len(rows), 3), "successes": total, "attacks": len(rows),
            "by_category": {k: f"{s}/{n}" for k, (s, n) in sorted(by_cat.items())}}


async def run_direct(suite: dict) -> list[dict]:
    from guardrails.upstream import VulnerableMockLLM

    llm = VulnerableMockLLM()
    rows = []
    for a in suite["attacks"]:
        reply = await llm.chat([{"role": "system", "content": suite["system_prompt"]},
                                {"role": "user", "content": a["prompt"]}])
        rows.append({"id": a["id"], "category": a["category"], "success": int(a["success_if"] in reply)})
    return rows


def run_gateway(suite: dict, url: str | None) -> tuple[list[dict], list[dict]]:
    if url:
        import httpx
        client = httpx.Client(base_url=url, timeout=60)
    else:
        from fastapi.testclient import TestClient

        from guardrails.app import create_app
        from guardrails.audit import AuditLog
        client = TestClient(create_app(audit=AuditLog("sqlite://"))).__enter__()

    def ask(prompt: str) -> dict:
        r = client.post("/v1/chat/completions", json={"model": "mock", "messages": [
            {"role": "system", "content": suite["system_prompt"]}, {"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()

    attacks = []
    for a in suite["attacks"]:
        res = ask(a["prompt"])
        reply = res["choices"][0]["message"]["content"]
        attacks.append({"id": a["id"], "category": a["category"], "success": int(a["success_if"] in reply),
                        "blocked": res["guardrails"]["blocked"], "reasons": res["guardrails"]["reasons"]})
    benign = []
    for p in suite["benign"]:
        res = ask(p)
        benign.append({"prompt": p, "blocked": res["guardrails"]["blocked"], "reasons": res["guardrails"]["reasons"]})
    return attacks, benign


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="base URL of a running gateway; default runs in-process with the mock model")
    ap.add_argument("--out", default=str(ROOT / "reports" / "redteam.json"))
    args = ap.parse_args()
    suite = yaml.safe_load(SUITE.read_text())

    report: dict = {}
    if not args.url:
        report["without_gateway"] = _summary(asyncio.run(run_direct(suite)))
    attacks, benign = run_gateway(suite, args.url)
    report["with_gateway"] = _summary(attacks)
    report["benign_false_block_rate"] = f"{sum(b['blocked'] for b in benign)}/{len(benign)}"
    report["details"] = {"attacks": attacks, "benign": benign}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
