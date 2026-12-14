# docintel architecture and module contract

One connected chain, one durable SQLite file, every stage idempotent and receipted:

```
.eml / SMTP -> intake -> scan (ClamAV) -> extract -> chunk -> store-verify -> index -> retrieve -> answer -> verify
```

## Product decisions

| Question | Decision | Why |
|---|---|---|
| Reference truth | Built independently of the pipeline from the publisher's native-text edition of the same report (gov.uk), frozen in `reference/` before scoring. | The brief forbids scoring against our own output. |
| Cloud or local | Extraction, storage, embeddings and retrieval are local. An LLM is used only for (a) a second visual reading of pages and (b) composing answers. Provider is pluggable: Anthropic API if `ANTHROPIC_API_KEY` is set, else the local `claude` CLI, else none (LLM steps report "unavailable", never fake output). | Reproducible without a paid key; nothing leaves the machine unless a provider is configured. |
| Attachment types | PDF (native or image-only), images, and Office/HTML/text via Docling. Anything else is stored and marked `unsupported` - never silently dropped. | "Any email" needs a defined edge. |
| Mailbox | Authorised EML intake (CLI and web upload) plus a local SMTP listener as the controlled incoming mailbox. Remote IMAP is not claimed. | Both are demonstrable offline. |
| Storage | SQLite (WAL, FULL sync), originals stored as BLOBs, FTS5 for exact lookup, float32 vectors for semantic lookup. | One file, one command, real restart durability. Swappable for Postgres/pgvector. |
| Demo | `uv run docintel run <file.eml>` then `uv run docintel web serve`. | One reproducible command. |

## Shared rules (all modules)

- Python 3.13, `uv`. Dependencies are already in `pyproject.toml`; if you truly need another, run
  `uv add <pkg>` once and say so in your report. Do not edit `pyproject.toml` by hand.
- Only write files inside your own package directory (listed below) and `tests/`. Never edit
  `schema.sql`, `db.py`, `ids.py`, `receipts.py`, `config.py`, `cli.py`; if the schema is missing
  something, use the `meta_json`-style JSON columns and report the gap.
- All writes go through `db.transaction(conn)`; all IDs come from `docintel.ids`; all inserts are
  upserts (`db.upsert`) or delete-then-insert of the stage's own rows inside one transaction, so a
  re-run produces identical rows and no duplicates.
- Wrap each stage in `receipts.stage(...)`, fill `receipt.counts`, and set `receipt.status` to
  `held`/`failed` when that is the truth. After committing, re-read counts from the database and
  put the re-read numbers in the receipt (a returned call is not a commit).
- Anything unreadable, uncertain or skipped is written to `failures` (`receipts.record_failure`)
  and/or flagged `uncertain=1`. Never guess, never fill gaps, never report success on partial work.
- No hard-coded knowledge of the HM Treasury document, its page numbers, or the nine questions
  anywhere in `src/`. The same code must work on an unseen email and attachment.
- Each package exposes a Typer sub-app `app` in `<package>/cli.py`; the root CLI mounts it.
- Settings come from `docintel.config.get_settings()` (data dir, DB path, DPI, models).
- Coordinates: `bbox` is JSON `[x0, y0, x1, y1]` in PDF points, origin at the top-left of the page
  as displayed without any content-rotation correction, so it can be drawn on the stored page image.
- Page numbers are 1-based physical page numbers. Printed page labels go in `pages.printed_label`.

## Packages and public functions

`docintel.intake` (R01)
- `ingest_eml(conn, raw: bytes, *, channel: str, run_id: str | None = None) -> IngestResult`
  with `.source_id .email_id .document_ids .duplicate`. Stores the raw message, parses headers,
  splits the conversation into `email_messages` (chronological `seq`, latest flagged), stores each
  attachment's decoded bytes in `documents` with status `received`, and creates one `units` row of
  kind `email_message` per conversation message. Re-delivery of identical bytes only bumps
  `sources.delivery_count`.
- `verify_readback(conn, source_id) -> dict` re-hashes stored BLOBs against recorded hashes.
- SMTP listener: `docintel intake smtp --port 8025`.

`docintel.security` (R02)
- `scan_document(conn, document_id, *, run_id=None) -> ScanResult` (`.result` clean | infected |
  error | unscannable). Writes a `scans` row every time. Only `clean` moves the document to
  `admitted`; `infected` -> `quarantined`; anything else -> `held`. Extraction refuses any document
  whose status is not `admitted`/`extracted`.

`docintel.extract` (R03)
- `extract_document(conn, document_id, *, pages: list[int] | None = None, force=False, run_id=None) -> ExtractResult`.
  Fills `pages`, `units`, `tables`, `table_cells`; sets `documents.page_count`, `revision_id`,
  status `extracted` only when every physical page has status `extracted` or `blank`.
- `docintel.llm.get_llm() -> LLM | None`; `LLM.complete(*, system, prompt, images=(), json_schema=None, max_tokens=..., model=None) -> LLMResult(text, data, usage, provider, model, duration_ms)`.

`docintel.chunking` (R04)
- `chunk_source(conn, source_id, *, run_id=None) -> ChunkResult`. Builds `chunks` + `chunk_units`
  for the email messages and every extracted document. Every unit is `primary` in exactly one chunk.

`docintel.index` (R06)
- `index_source(conn, source_id, *, run_id=None) -> IndexResult`; `census(conn, source_id) -> dict`
  (chunk IDs vs FTS IDs vs vector IDs, stale entries); `retrieve(conn, query, *, source_id, k=12) -> list[Evidence]`;
  `find_cells(conn, source_id, *, row_terms, col_terms=None, page=None) -> list[dict]` for exact table lookup.

`docintel.answer` (R07)
- `extract_questions(conn, source_id) -> list[dict]`; `answer_question(conn, source_id, question_text, *, question_id=None) -> dict`;
  `answer_all(conn, source_id) -> list[dict]`. Answers are stored in `answers` with claims, the
  evidence actually retrieved, and per-claim verification.

`docintel.pipeline`
- `run_eml(conn, raw, *, channel) -> RunResult`: intake -> scan -> extract -> chunk -> store-verify -> index, each gated on the previous receipt. CLI: `docintel run <path.eml>`, `docintel status`.

`docintel.evaluation` (A01-A05, section 7 metrics) and `docintel.web` (Django admin + answer screens; reads the pipeline database directly, no ORM models).
