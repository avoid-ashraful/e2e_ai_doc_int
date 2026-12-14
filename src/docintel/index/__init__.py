"""Lexical + semantic index, by-ID census, hybrid retrieval and exact table-cell lookup (R06)."""

from .embed import HASH_MODEL, get_embedder
from .indexer import IndexResult, census, index_source
from .retrieval import (
    Evidence,
    build_match_query,
    find_cells,
    load_evidence,
    normalise_label,
    retrieve,
)

__all__ = [
    "HASH_MODEL",
    "Evidence",
    "IndexResult",
    "build_match_query",
    "census",
    "find_cells",
    "get_embedder",
    "index_source",
    "load_evidence",
    "normalise_label",
    "retrieve",
]
