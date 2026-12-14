"""Embedding models and the rule for what text of a chunk is embedded.

The model is loaded lazily, once per process, and its files are cached under
`settings.cache_dir / "fastembed"`.

What is embedded (`embedding_windows`)
--------------------------------------
bge-small reads at most 512 tokens, so nothing here relies on silent truncation:

* Table chunk: a descriptor built for meaning - context (document, section, title, unit scale,
  page, continuation note) + column headers + row labels + the first lines of the table. The
  numbers themselves are deliberately not what the vector is for: figures are found by the lexical
  index (FTS5) and by `find_cells`.
* Every other chunk: `context_text` + `text`.
* The resulting string is cut into windows of at most `WINDOW_CHARS` characters at line (then
  sentence, then word) boundaries. One window -> one vector. Several windows -> each is embedded
  (every window after the first is prefixed with the chunk's section line), the vectors are
  mean-pooled and the result is L2-normalised again. At most `MAX_WINDOWS` windows are pooled; a
  chunk longer than that is counted in the receipt as `window_capped` (its full text is still in
  the lexical index).
"""

from __future__ import annotations

import hashlib
import re
import threading
from typing import Any, Protocol

import numpy as np

from ..chunking.chunker import LINEARISED_MARKER
from ..config import get_settings

WINDOW_CHARS = 1200
MAX_WINDOWS = 12
TABLE_HEAD_LINES = 6
HASH_MODEL = "hashing-bow-384"  # deterministic, offline; for tests and negative controls only
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dim: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class FastEmbedder:
    """ONNX model through fastembed."""

    def __init__(self, name: str) -> None:
        from fastembed import TextEmbedding

        cache = get_settings().cache_dir / "fastembed"
        cache.mkdir(parents=True, exist_ok=True)
        self.name = name
        self._model = TextEmbedding(model_name=name, cache_dir=str(cache))
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))
        self.calls = 0

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return _normalise(np.vstack(list(self._model.embed(texts, batch_size=32))))

    def embed_query(self, text: str) -> np.ndarray:
        prefix = _BGE_QUERY_PREFIX if "bge-" in self.name.lower() and "-en" in self.name.lower() else ""
        return _normalise(np.vstack(list(self._model.embed([prefix + text]))))[0]


class HashingEmbedder:
    """Bag-of-words feature hashing. No model files, fully deterministic. It is only used when the
    configured model name is exactly `hashing-bow-384` - never as a silent fallback."""

    name = HASH_MODEL
    dim = 384

    def __init__(self) -> None:
        self.calls = 0
        self.texts_embedded = 0

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        if not v.any():
            v[0] = 1.0
        return v

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        self.texts_embedded += len(texts)
        return _normalise(np.vstack([self._one(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._one(text)[None, :])[0]


_lock = threading.Lock()
_cache: dict[str, Any] = {}


def get_embedder(name: str | None = None) -> Embedder:
    """The process-wide embedder for a model name (default: settings.embed_model)."""
    name = name or get_settings().embed_model
    with _lock:
        if name not in _cache:
            _cache[name] = HashingEmbedder() if name == HASH_MODEL else FastEmbedder(name)
        return _cache[name]


# --------------------------------------------------------------------------- what gets embedded


def _split_long(line: str, limit: int) -> list[str]:
    out: list[str] = []
    while len(line) > limit:
        cut = max(line.rfind(". ", 0, limit) + 1, line.rfind("; ", 0, limit) + 1)
        if cut <= limit // 3:
            cut = line.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        out.append(line[:cut].strip())
        line = line[cut:].strip()
    if line:
        out.append(line)
    return out


def windows(text: str, limit: int = WINDOW_CHARS) -> list[str]:
    """Cut text into pieces of at most `limit` characters at line / sentence / word boundaries."""
    pieces: list[str] = []
    cur = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        for part in _split_long(line, limit):
            if cur and len(cur) + 1 + len(part) > limit:
                pieces.append(cur)
                cur = part
            else:
                cur = f"{cur}\n{part}" if cur else part
    if cur:
        pieces.append(cur)
    return pieces


def semantic_text(kind: str, text: str, context_text: str | None, meta: dict[str, Any]) -> str:
    """The string whose meaning the vector should carry (see module docstring)."""
    context = context_text or ""
    if kind != "table":
        return f"{context}\n{text}".strip()
    lines = [context]
    cols = [c for c in (meta.get("col_headers") or []) if c]
    rows = [r for r in (meta.get("row_labels") or []) if r]
    if cols:
        lines.append("Columns: " + "; ".join(cols))
    if rows:
        lines.append("Rows: " + "; ".join(rows))
    markdown = text.split(LINEARISED_MARKER, 1)[0]
    head = [ln for ln in markdown.splitlines() if ln.strip() and not set(ln.strip()) <= set("|-: ")][:TABLE_HEAD_LINES]
    lines.append("\n".join(head))
    return "\n".join(x for x in lines if x).strip()


def embedding_windows(kind: str, text: str, context_text: str | None, meta: dict[str, Any]) -> tuple[list[str], bool]:
    """Windows to embed for one chunk and whether the window cap was hit."""
    pieces = windows(semantic_text(kind, text, context_text, meta)) or ["(empty)"]
    capped = len(pieces) > MAX_WINDOWS
    pieces = pieces[:MAX_WINDOWS]
    if len(pieces) > 1:
        section = next((ln for ln in (context_text or "").splitlines() if ln.startswith(("Section:", "Table:"))), "")
        if section:
            pieces = [pieces[0]] + [f"{section[:200]}\n{p}" for p in pieces[1:]]
    return pieces, capped


def pool(vectors: np.ndarray) -> np.ndarray:
    """Mean-pool window vectors into one L2-normalised float32 vector."""
    return _normalise(np.asarray(vectors, dtype=np.float32).mean(axis=0, keepdims=True))[0]


def to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def from_blob(blob: bytes, dim: int) -> np.ndarray:
    v = np.frombuffer(blob, dtype="<f4")
    if v.shape[0] != dim:
        raise ValueError(f"vector has {v.shape[0]} values, expected {dim}")
    return v
