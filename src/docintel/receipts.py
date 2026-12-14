"""Stage receipts and explicit failures. A stage is only 'ok' if its receipt says so; anything
unreadable or unverified is written to `failures` and never silently dropped."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .db import j, utcnow


@dataclass
class Receipt:
    stage: str
    run_id: str | None = None
    source_id: str | None = None
    document_id: str | None = None
    status: str = "ok"  # ok | failed | held | skipped
    counts: dict[str, Any] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@contextmanager
def stage(
    conn: sqlite3.Connection,
    name: str,
    *,
    run_id: str | None = None,
    source_id: str | None = None,
    document_id: str | None = None,
) -> Iterator[Receipt]:
    """Record a receipt for a stage. An exception marks it failed, records it, and re-raises.
    The receipt is written outside the stage's own transaction so a rolled-back stage still
    leaves a visible 'failed' receipt."""
    receipt = Receipt(stage=name, run_id=run_id, source_id=source_id, document_id=document_id)
    started, t0 = utcnow(), time.monotonic()
    try:
        yield receipt
    except BaseException as exc:
        receipt.status = "failed"
        receipt.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.execute(
            "INSERT INTO stage_receipts (run_id, source_id, document_id, stage, status, started_at,"
            " finished_at, duration_ms, counts_json, detail_json, error) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                receipt.run_id,
                receipt.source_id,
                receipt.document_id,
                receipt.stage,
                receipt.status,
                started,
                utcnow(),
                int((time.monotonic() - t0) * 1000),
                j(receipt.counts),
                j(receipt.detail),
                receipt.error,
            ),
        )


def record_failure(
    conn: sqlite3.Connection,
    *,
    stage: str,
    code: str,
    message: str,
    run_id: str | None = None,
    source_id: str | None = None,
    document_id: str | None = None,
    page_no: int | None = None,
    unit_id: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO failures (run_id, source_id, document_id, page_no, unit_id, stage, code, message,"
        " created_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (run_id, source_id, document_id, page_no, unit_id, stage, code, message, utcnow()),
    )
