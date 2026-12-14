"""Structure-driven chunking (R04). See `chunker` for the rules."""

from .chunker import (
    ChunkConfig,
    ChunkResult,
    build_drafts,
    chunk_source,
    content_sha256,
    is_eligible,
    verify_chunks,
)

__all__ = [
    "ChunkConfig",
    "ChunkResult",
    "build_drafts",
    "chunk_source",
    "content_sha256",
    "is_eligible",
    "verify_chunks",
]
