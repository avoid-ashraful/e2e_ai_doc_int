"""Email intake (R01): MIME parsing, conversation splitting, durable storage, verified readback."""

from .mime import IntakeError, parse_email
from .store import (
    IngestResult,
    export_original,
    ingest_eml,
    source_counts,
    verify_readback,
)

__all__ = [
    "IngestResult",
    "IntakeError",
    "export_original",
    "ingest_eml",
    "parse_email",
    "source_counts",
    "verify_readback",
]
