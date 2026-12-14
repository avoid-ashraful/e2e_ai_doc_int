-- docintel durable store. SQLite (WAL). Every table is keyed by a deterministic, content-derived ID
-- so that re-running any stage (or re-delivering the same email) upserts instead of duplicating.

CREATE TABLE IF NOT EXISTS sources (
    source_id       TEXT PRIMARY KEY,            -- "src_" + sha256[:16] of the raw RFC822 bytes
    channel         TEXT NOT NULL,               -- eml_file | smtp | imap | web_upload
    sha256          TEXT NOT NULL UNIQUE,        -- sha256 of raw bytes as received
    size_bytes      INTEGER NOT NULL,
    raw             BLOB NOT NULL,               -- the complete original message, byte for byte
    received_at     TEXT NOT NULL,
    delivery_count  INTEGER NOT NULL DEFAULT 1,  -- incremented on repeated delivery (no new rows)
    last_delivered_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS emails (
    email_id        TEXT PRIMARY KEY,            -- "eml_" + source sha256[:16]
    source_id       TEXT NOT NULL UNIQUE REFERENCES sources(source_id),
    message_id      TEXT,
    subject         TEXT,
    from_addr       TEXT,
    to_addrs        TEXT,                        -- JSON list
    cc_addrs        TEXT,                        -- JSON list
    date_raw        TEXT,
    date_utc        TEXT,                        -- ISO-8601 UTC
    in_reply_to     TEXT,
    references_hdr  TEXT,
    headers_json    TEXT NOT NULL,               -- all headers, ordered list of [name, value]
    body_text       TEXT,
    body_html       TEXT,
    mime_tree       TEXT NOT NULL                -- JSON description of every MIME part
);

-- One row per message in the conversation (latest + each quoted message), in chronological order.
CREATE TABLE IF NOT EXISTS email_messages (
    message_pk      TEXT PRIMARY KEY,            -- "{email_id}:m{seq:02d}"
    email_id        TEXT NOT NULL REFERENCES emails(email_id),
    seq             INTEGER NOT NULL,            -- 1 = oldest ... N = latest
    is_latest       INTEGER NOT NULL,
    sender          TEXT,
    recipients      TEXT,
    sent_raw        TEXT,
    sent_utc        TEXT,
    subject         TEXT,
    body            TEXT NOT NULL,
    char_start      INTEGER,                     -- offsets into emails.body_text
    char_end        INTEGER,
    UNIQUE (email_id, seq)
);

CREATE TABLE IF NOT EXISTS documents (
    document_id     TEXT PRIMARY KEY,            -- "doc_" + sha256(source sha + part index + attachment sha)[:16]
    source_id       TEXT NOT NULL REFERENCES sources(source_id),
    email_id        TEXT NOT NULL REFERENCES emails(email_id),
    part_index      INTEGER NOT NULL,            -- index of the MIME part in walk order
    filename        TEXT,
    content_type    TEXT,
    transfer_encoding TEXT,
    sha256          TEXT NOT NULL,               -- sha256 of decoded attachment bytes
    size_bytes      INTEGER NOT NULL,
    bytes           BLOB NOT NULL,               -- decoded attachment, byte for byte
    status          TEXT NOT NULL,               -- received | admitted | quarantined | held | extracted | failed | unsupported
    status_reason   TEXT,
    page_count      INTEGER,                     -- physical pages, independently enumerated
    revision_id     TEXT,                        -- extraction revision that produced the current units
    UNIQUE (source_id, part_index)
);

CREATE TABLE IF NOT EXISTS scans (
    scan_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id     TEXT NOT NULL REFERENCES documents(document_id),
    sha256          TEXT NOT NULL,               -- hash of the exact bytes handed to the scanner
    scanner         TEXT NOT NULL,
    scanner_version TEXT,
    signature_db    TEXT,                        -- signature database version / date
    result          TEXT NOT NULL,               -- clean | infected | error | unscannable
    signature_name  TEXT,
    detail          TEXT,
    limits_json     TEXT,                        -- scanner limits in force (max file size etc.)
    started_at      TEXT NOT NULL,
    finished_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pages (
    page_id         TEXT PRIMARY KEY,            -- "{document_id}:p{page_no:04d}"
    document_id     TEXT NOT NULL REFERENCES documents(document_id),
    page_no         INTEGER NOT NULL,            -- 1-based PHYSICAL page number
    width_pt        REAL,
    height_pt       REAL,
    pdf_rotation    INTEGER,                     -- /Rotate from the PDF
    content_rotation INTEGER,                    -- detected rotation of the content (0/90/180/270, clockwise degrees needed to make it upright)
    printed_label   TEXT,                        -- page number printed on the page, if read
    image_path      TEXT,                        -- rendered PNG, relative to data dir
    image_sha256    TEXT,
    dpi             INTEGER,
    status          TEXT NOT NULL,               -- extracted | blank | failed
    failure_reason  TEXT,
    unit_count      INTEGER NOT NULL DEFAULT 0,
    meta_json       TEXT,                        -- engines used, agreement stats, timings
    revision_id     TEXT,
    UNIQUE (document_id, page_no)
);

-- An extracted unit: the smallest addressable piece of source content.
CREATE TABLE IF NOT EXISTS units (
    unit_id         TEXT PRIMARY KEY,            -- "{page_id}:u{seq:04d}" or "{message_pk}:u0001" for email messages
    source_id       TEXT NOT NULL REFERENCES sources(source_id),
    document_id     TEXT REFERENCES documents(document_id),
    page_id         TEXT REFERENCES pages(page_id),
    page_no         INTEGER,
    message_pk      TEXT REFERENCES email_messages(message_pk),
    seq             INTEGER NOT NULL,            -- reading order within the page
    kind            TEXT NOT NULL,               -- heading | paragraph | list_item | table | figure | chart_text | caption | footnote | page_header | page_footer | email_message | other
    text            TEXT NOT NULL,               -- reconciled text (tables: markdown rendering)
    bbox            TEXT,                        -- JSON [x0,y0,x1,y1], PDF points, origin top-left of the page as displayed unrotated
    heading_level   INTEGER,
    section_path    TEXT,                        -- JSON list of enclosing headings, outermost first
    parent_unit_id  TEXT,                        -- e.g. caption -> figure, footnote -> table
    table_id        TEXT,
    readings        TEXT,                        -- JSON {engine: raw reading} kept verbatim
    confidence      REAL,
    uncertain       INTEGER NOT NULL DEFAULT 0,  -- 1 = engines disagree / low confidence; never counted as verified
    uncertainty_note TEXT,
    revision_id     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS units_page ON units(page_id, seq);
CREATE INDEX IF NOT EXISTS units_doc ON units(document_id, page_no, seq);

CREATE TABLE IF NOT EXISTS tables (
    table_id        TEXT PRIMARY KEY,            -- "{page_id}:t{n:02d}"
    document_id     TEXT NOT NULL REFERENCES documents(document_id),
    page_id         TEXT NOT NULL REFERENCES pages(page_id),
    page_no         INTEGER NOT NULL,
    unit_id         TEXT NOT NULL REFERENCES units(unit_id),
    title           TEXT,
    unit_scale      TEXT,                        -- as printed, e.g. "£000", "£m", "£ million"
    n_rows          INTEGER NOT NULL,
    n_cols          INTEGER NOT NULL,
    header_rows     INTEGER NOT NULL DEFAULT 0,
    bbox            TEXT,
    markdown        TEXT,
    logical_table_id TEXT,                       -- shared by every fragment of one table split across pages
    continues_from  TEXT REFERENCES tables(table_id),
    continues_to    TEXT REFERENCES tables(table_id),
    meta_json       TEXT
);
CREATE INDEX IF NOT EXISTS tables_doc ON tables(document_id, page_no);

CREATE TABLE IF NOT EXISTS table_cells (
    cell_id         TEXT PRIMARY KEY,            -- "{table_id}:r{row}c{col}"
    table_id        TEXT NOT NULL REFERENCES tables(table_id),
    row_idx         INTEGER NOT NULL,
    col_idx         INTEGER NOT NULL,
    row_span        INTEGER NOT NULL DEFAULT 1,
    col_span        INTEGER NOT NULL DEFAULT 1,
    is_col_header   INTEGER NOT NULL DEFAULT 0,
    is_row_header   INTEGER NOT NULL DEFAULT 0,
    text            TEXT NOT NULL,               -- exactly as read, e.g. "(1,234)"
    numeric_value   TEXT,                        -- normalised decimal string, sign applied ("(1,234)" -> "-1234"); NULL if not numeric
    row_label       TEXT,                        -- full row header path for this cell
    col_label       TEXT,                        -- full column header path, levels joined with " | "
    bbox            TEXT,
    readings        TEXT,
    uncertain       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS cells_table ON table_cells(table_id, row_idx, col_idx);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,            -- "chk_" + sha256(source_id, revision, primary unit ids)[:20]
    source_id       TEXT NOT NULL REFERENCES sources(source_id),
    document_id     TEXT REFERENCES documents(document_id),
    email_id        TEXT REFERENCES emails(email_id),
    revision_id     TEXT NOT NULL,
    kind            TEXT NOT NULL,               -- email_message | narrative | table | figure | footnotes
    seq             INTEGER NOT NULL,            -- order within the source
    text            TEXT NOT NULL,               -- primary content only (what this chunk owns)
    context_text    TEXT,                        -- headings / table title / carried-over headers; NOT owned content
    section_path    TEXT,
    page_start      INTEGER,
    page_end        INTEGER,
    table_id        TEXT,
    logical_table_id TEXT,
    prev_chunk_id   TEXT,
    next_chunk_id   TEXT,
    content_sha256  TEXT NOT NULL,
    meta_json       TEXT
);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source_id, seq);

-- Unit -> chunk mapping. role='primary' means the chunk owns the unit; 'context' is repeated context
-- (overlap) that must never be counted as a second occurrence of the fact.
CREATE TABLE IF NOT EXISTS chunk_units (
    chunk_id        TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    unit_id         TEXT NOT NULL REFERENCES units(unit_id),
    role            TEXT NOT NULL CHECK (role IN ('primary', 'context')),
    PRIMARY KEY (chunk_id, unit_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS chunk_units_one_primary ON chunk_units(unit_id) WHERE role = 'primary';

CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    chunk_id UNINDEXED, text, context_text, tokenize = "unicode61 remove_diacritics 2"
);

CREATE TABLE IF NOT EXISTS chunk_vectors (
    chunk_id        TEXT PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    model           TEXT NOT NULL,
    dim             INTEGER NOT NULL,
    vector          BLOB NOT NULL,               -- float32 little-endian, L2-normalised
    content_sha256  TEXT NOT NULL,               -- must equal chunks.content_sha256, else the entry is stale
    indexed_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    source_id       TEXT,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    status          TEXT NOT NULL,               -- running | complete | held | failed
    pipeline_version TEXT,
    config_json     TEXT
);

CREATE TABLE IF NOT EXISTS stage_receipts (
    receipt_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT,
    source_id       TEXT,
    document_id     TEXT,
    stage           TEXT NOT NULL,               -- intake | scan | extract | chunk | store_verify | index | answer | verify
    status          TEXT NOT NULL,               -- ok | failed | held | skipped
    started_at      TEXT NOT NULL,
    finished_at     TEXT NOT NULL,
    duration_ms     INTEGER,
    counts_json     TEXT,
    detail_json     TEXT,
    error           TEXT
);

CREATE TABLE IF NOT EXISTS failures (
    failure_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT,
    source_id       TEXT,
    document_id     TEXT,
    page_no         INTEGER,
    unit_id         TEXT,
    stage           TEXT NOT NULL,
    code            TEXT NOT NULL,
    message         TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS questions (
    question_id     TEXT PRIMARY KEY,            -- "{source_id}:q:" + sha256(text)[:12]
    source_id       TEXT NOT NULL REFERENCES sources(source_id),
    label           TEXT,                        -- e.g. "Q3"
    text            TEXT NOT NULL,
    origin          TEXT NOT NULL,               -- email | user
    message_pk      TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS answers (
    answer_id       TEXT PRIMARY KEY,
    source_id       TEXT NOT NULL REFERENCES sources(source_id),
    question_id     TEXT REFERENCES questions(question_id),
    question_text   TEXT NOT NULL,
    status          TEXT NOT NULL,               -- answered | partially_supported | abstained | failed
    answer_text     TEXT,
    claims_json     TEXT,                        -- list of claims with kind reported|calculated and citations
    evidence_json   TEXT,                        -- retrieved chunks actually shown to the model
    verification_json TEXT,                      -- per-claim checks
    provider        TEXT,
    model           TEXT,
    usage_json      TEXT,
    duration_ms     INTEGER,
    created_at      TEXT NOT NULL
);
