"""Deterministic identifiers. Same bytes in -> same IDs out, on any machine, on any retry."""

from __future__ import annotations

import hashlib


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _h(*parts: object, n: int = 16) -> str:
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()[:n]


def source_id(raw_sha256: str) -> str:
    return f"src_{raw_sha256[:16]}"


def email_id(raw_sha256: str) -> str:
    return f"eml_{raw_sha256[:16]}"


def message_pk(email_id_: str, seq: int) -> str:
    return f"{email_id_}:m{seq:02d}"


def document_id(source_sha256: str, part_index: int, attachment_sha256: str) -> str:
    return f"doc_{_h(source_sha256, part_index, attachment_sha256)}"


def page_id(document_id_: str, page_no: int) -> str:
    return f"{document_id_}:p{page_no:04d}"


def unit_id(parent_id: str, seq: int) -> str:
    """parent_id is a page_id or a message_pk."""
    return f"{parent_id}:u{seq:04d}"


def table_id(page_id_: str, n: int) -> str:
    return f"{page_id_}:t{n:02d}"


def cell_id(table_id_: str, row: int, col: int) -> str:
    return f"{table_id_}:r{row}c{col}"


def chunk_id(source_id_: str, revision_id: str, primary_unit_ids: list[str]) -> str:
    return f"chk_{_h(source_id_, revision_id, *primary_unit_ids, n=20)}"


def question_id(source_id_: str, text: str) -> str:
    return f"{source_id_}:q:{_h(' '.join(text.split()), n=12)}"


def revision_id(*config_parts: object) -> str:
    return f"rev_{_h(*config_parts, n=12)}"
