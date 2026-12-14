"""SQLite access. One durable file, WAL mode, foreign keys on.

`transaction()` is the only way stages write: either everything in the block commits or nothing
does. Stages then re-read what they wrote (see receipts) - a returned call is not a commit.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

from .config import get_settings


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else get_settings().db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60, isolation_level=None)  # explicit transactions only
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=60000")
    init_schema(conn)
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    sql = resources.files("docintel").joinpath("schema.sql").read_text(encoding="utf-8")
    conn.executescript(sql)


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """All-or-nothing write block. Nested use is not supported."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def j(value: Any) -> str:
    """Compact, stable JSON for storage."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def unj(value: str | None, default: Any = None) -> Any:
    return default if value is None else json.loads(value)


def upsert(conn: sqlite3.Connection, table: str, row: dict[str, Any], key: str | tuple[str, ...]) -> None:
    """INSERT ... ON CONFLICT(key) DO UPDATE for every non-key column."""
    keys = (key,) if isinstance(key, str) else key
    cols = list(row)
    updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c not in keys)
    sql = (
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)}) "
        f"ON CONFLICT({', '.join(keys)}) DO "
        + (f"UPDATE SET {updates}" if updates else "NOTHING")
    )
    conn.execute(sql, [row[c] for c in cols])
