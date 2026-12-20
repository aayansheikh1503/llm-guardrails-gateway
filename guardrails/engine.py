"""The guardrail pipeline, independent of HTTP: check input, check output."""
from __future__ import annotations

import secrets
from dataclasses import asdict, dataclass, field

from .injection import InjectionDetector
from .pii import Finding, find_pii
from .policy import Policy, pii_action


@dataclass
class Verdict:
    action: str  # "allow" | "redact" | "block"
    text: str  # text to pass on (redacted if needed)
    reasons: list[str] = field(default_factory=list)
    pii: list[dict] = field(default_factory=list)
    injection_score: float | None = None

    @property
    def blocked(self) -> bool:
        return self.action == "block"


def _apply_pii(text: str, rules: dict, findings: list[Finding]) -> tuple[str, str, list[str]]:
    """Return (new_text, strongest_action, reasons)."""
    action, reasons, out, last, counters = "allow", [], [], 0, {}
    for f in findings:
        a = pii_action(rules, f.type)
        if a == "block":
            action = "block"
            reasons.append(f"pii_blocked:{f.type}")
        elif a == "redact":
            counters[f.type] = counters.get(f.type, 0) + 1
            out.append(text[last:f.start])
            out.append(f"[{f.type}_{counters[f.type]}]")
            last = f.end
            if action == "allow":
                action = "redact"
            reasons.append(f"pii_redacted:{f.type}")
    out.append(text[last:])
    return "".join(out), action, reasons


class GuardrailEngine:
    def __init__(self, policy: Policy | None = None, detector: InjectionDetector | None = None):
        self.policy = policy or Policy()
        self.detector = detector or InjectionDetector()

    @staticmethod
    def new_canary() -> str:
        """Random token placed in the system prompt. If it ever shows up in a
        response, the model has leaked its system prompt."""
        return f"cnry-{secrets.token_hex(6)}"

    def check_input(self, text: str) -> Verdict:
        p = self.policy.input
        reasons: list[str] = []
        if len(text) > p.max_chars:
            return Verdict("block", text, [f"too_long:{len(text)}>{p.max_chars}"])
        low = text.lower()
        for kw in p.blocked_keywords:
            if kw.lower() in low:
                return Verdict("block", text, [f"blocked_keyword:{kw}"])
        inj = self.detector.check(text)
        if inj.score >= p.injection_threshold and p.injection_action == "block":
            reasons = [f"prompt_injection:{inj.score}"] + [f"rule:{r}" for r in inj.rules]
            return Verdict("block", text, reasons, injection_score=inj.score)
        findings = find_pii(text)
        new_text, action, pii_reasons = _apply_pii(text, p.pii, findings)
        return Verdict(action, new_text, pii_reasons, [asdict(f) | {"text": None} for f in findings],
                       injection_score=inj.score)

    def check_output(self, text: str, canary: str | None = None) -> Verdict:
        p = self.policy.output
        if canary and p.block_system_prompt_leak and canary in text:
            return Verdict("block", "", ["system_prompt_leak"])
        findings = find_pii(text)
        new_text, action, reasons = _apply_pii(text, p.pii, findings)
        return Verdict(action, new_text, reasons, [asdict(f) | {"text": None} for f in findings])
