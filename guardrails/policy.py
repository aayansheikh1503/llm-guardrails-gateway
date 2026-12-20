"""Policy: what the gateway does with each finding. Loaded from YAML."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

Action = Literal["allow", "redact", "block"]


class InputPolicy(BaseModel):
    max_chars: int = 8000
    pii: dict[str, Action] = Field(default_factory=lambda: {"*": "redact"})
    injection_threshold: float = 0.5
    injection_action: Action = "block"
    blocked_keywords: list[str] = Field(default_factory=list)


class OutputPolicy(BaseModel):
    pii: dict[str, Action] = Field(default_factory=lambda: {"*": "redact"})
    block_system_prompt_leak: bool = True


class Policy(BaseModel):
    name: str = "default"
    input: InputPolicy = Field(default_factory=InputPolicy)
    output: OutputPolicy = Field(default_factory=OutputPolicy)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Policy":
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))


def pii_action(rules: dict[str, Action], pii_type: str) -> Action:
    return rules.get(pii_type, rules.get("*", "allow"))
