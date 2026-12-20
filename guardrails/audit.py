"""Audit log. SQLite by default; set DATABASE_URL to use Postgres.

Raw prompts are never stored: only a SHA-256 of the input, the decision,
the reasons and the PII *types* found. That keeps the audit log itself from
becoming a store of personal data.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

from sqlalchemy import JSON, Column, DateTime, Float, Integer, String, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Session
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    pass


class AuditEvent(Base):
    __tablename__ = "audit_events"
    id = Column(Integer, primary_key=True)
    ts = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    request_id = Column(String(36), index=True)
    stage = Column(String(8))  # "input" | "output"
    action = Column(String(8), index=True)  # allow | redact | block
    reasons = Column(JSON)
    pii_types = Column(JSON)
    injection_score = Column(Float, nullable=True)
    input_sha256 = Column(String(64))
    latency_ms = Column(Float, nullable=True)


class AuditLog:
    def __init__(self, url: str | None = None):
        url = url or os.getenv("DATABASE_URL", "sqlite:///audit.db")
        kw: dict = {}
        if url.startswith("sqlite"):
            kw["connect_args"] = {"check_same_thread": False}
            if url in ("sqlite://", "sqlite:///:memory:"):
                kw["poolclass"] = StaticPool  # one shared in-memory DB across threads
        self.engine = create_engine(url, **kw)
        Base.metadata.create_all(self.engine)

    def record(self, request_id: str, stage: str, verdict, raw_text: str, latency_ms: float | None = None) -> None:
        ev = AuditEvent(
            request_id=request_id, stage=stage, action=verdict.action, reasons=verdict.reasons,
            pii_types=sorted({p["type"] for p in verdict.pii}), injection_score=verdict.injection_score,
            input_sha256=hashlib.sha256(raw_text.encode()).hexdigest(), latency_ms=latency_ms,
        )
        with Session(self.engine) as s:
            s.add(ev)
            s.commit()

    def recent(self, limit: int = 50) -> list[dict]:
        with Session(self.engine) as s:
            rows = s.scalars(select(AuditEvent).order_by(AuditEvent.id.desc()).limit(limit)).all()
            return [{c.name: (getattr(r, c.name).isoformat() if c.name == "ts" else getattr(r, c.name))
                     for c in AuditEvent.__table__.columns} for r in rows]

    def stats(self) -> dict:
        with Session(self.engine) as s:
            rows = s.execute(select(AuditEvent.stage, AuditEvent.action, func.count())
                             .group_by(AuditEvent.stage, AuditEvent.action)).all()
        out: dict = {}
        for stage, action, n in rows:
            out.setdefault(stage, {})[action] = n
        return json.loads(json.dumps(out))
