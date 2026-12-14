"""Index, census, retrieval and cell lookup on the synthetic source. The deterministic hashing
embedder stands in for the ONNX model so these tests run offline; one test uses the real model if
its files are already cached."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from test_chunking_support import SOURCE_ID, build_source, fresh_db

from docintel import db
from docintel.chunking import chunk_source
from docintel.config import get_settings
from docintel.index import (
    HASH_MODEL,
    build_match_query,
    census,
    find_cells,
    index_source,
    retrieve,
)
from docintel.index import embed as emb
from docintel.pipeline import census_problems, index_census


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCINTEL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DOCINTEL_EMBED_MODEL", HASH_MODEL)
    monkeypatch.delenv("DOCINTEL_DB", raising=False)
    return tmp_path


@pytest.fixture
def conn(env):
    c = fresh_db(get_settings().db_path)
    assert chunk_source(c, SOURCE_ID).ok
    yield c
    c.close()


def chunk_of(conn, name):
    return conn.execute(
        "SELECT chunk_id FROM chunk_units WHERE unit_id = ? AND role = 'primary'", (build_source.units[name],)
    ).fetchone()[0]


# ------------------------------------------------------------------ FTS query builder


def test_match_query_keeps_numbers_and_periods_searchable():
    assert build_match_query("28,873") == '"28 873" OR "28873"'
    assert build_match_query("28873") == '"28873" OR "28 873"'
    assert build_match_query("2024-25") == '"2024 25"'
    assert build_match_query("(1,234.5)") == '"1 234 5" OR "1234 5"'
    assert build_match_query("in 2025") == '"2025"'  # a year is not comma-grouped, stopword dropped
    assert build_match_query("£m year-end") == '"m" OR "year end"'


def test_match_query_is_safe_against_fts_syntax():
    q = build_match_query('total "assets" AND (NOT group) OR NEAR(x y) col:val * ^ -minus "unbalanced')
    assert q.count('"') % 2 == 0
    assert '"assets"' in q and '"col val"' in q and '"not"' in q and '"near x"' in q
    assert build_match_query("") == "" and build_match_query("!!! ??? --") == ""
    assert build_match_query("the of and") == '"the" OR "of" OR "and"'  # only stopwords: keep them
    assert build_match_query("Total total TOTAL") == '"total"'


def test_match_queries_run_against_fts5(conn):
    index_source(conn, SOURCE_ID)
    for text in ['"quoted" (paren) AND OR NOT', "28,873", "2024-25", "a*b^c:d", "NEAR(a b, 3)", "it's £000 — 50%"]:
        match = build_match_query(text)
        assert match
        conn.execute("SELECT COUNT(*) FROM chunk_fts WHERE chunk_fts MATCH ?", (match,)).fetchone()
    hit = conn.execute("SELECT chunk_id FROM chunk_fts WHERE chunk_fts MATCH ?", (build_match_query("28,873"),)).fetchall()
    assert [h[0] for h in hit] == [chunk_of(conn, "t2")]  # the phrase, not a scattered 28 and 873
    assert conn.execute("SELECT COUNT(*) FROM chunk_fts WHERE chunk_fts MATCH ?", (build_match_query("873,28"),)).fetchone()[0] == 0


# ------------------------------------------------------------------ build + census


def test_every_chunk_is_indexed_and_both_censuses_agree(conn):
    result = index_source(conn, SOURCE_ID, run_id="run_i")
    assert result.ok and result.chunks == 19 and result.embedded == 19 and result.fts_written == 19
    report = census(conn, SOURCE_ID)
    assert report["ok"] and report["chunks"] == report["fts_entries"] == report["vector_entries"] == 19
    assert report["eligible"] + report["ineligible"] == 19 and report["ineligible"] == 6  # 5 furniture + 1 picture
    assert census_problems(report) == [] and index_census(conn, SOURCE_ID)["ok"]
    row = conn.execute("SELECT v.*, c.content_sha256 AS chunk_sha FROM chunk_vectors v JOIN chunks c USING (chunk_id) LIMIT 1").fetchone()
    vector = np.frombuffer(row["vector"], dtype="<f4")
    assert row["model"] == HASH_MODEL and row["dim"] == vector.shape[0] == 384 and row["content_sha256"] == row["chunk_sha"]
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-5
    receipt = conn.execute("SELECT * FROM stage_receipts WHERE stage = 'index'").fetchone()
    assert receipt["status"] == "ok" and receipt["run_id"] == "run_i"
    assert json.loads(receipt["counts_json"])["vector_entries"] == 19


def test_second_build_embeds_nothing(conn):
    embedder = emb.HashingEmbedder()
    first = index_source(conn, SOURCE_ID, embedder=embedder)
    assert first.embedded == 19 and embedder.texts_embedded >= 19
    calls, texts = embedder.calls, embedder.texts_embedded
    rows = conn.execute("SELECT chunk_id, indexed_at FROM chunk_vectors ORDER BY 1").fetchall()
    second = index_source(conn, SOURCE_ID, embedder=embedder)
    assert second.ok and second.embedded == 0 and second.fts_written == 0
    assert (second.vectors_unchanged, second.fts_unchanged) == (19, 19)
    assert (embedder.calls, embedder.texts_embedded) == (calls, texts)
    assert [tuple(r) for r in conn.execute("SELECT chunk_id, indexed_at FROM chunk_vectors ORDER BY 1")] == [tuple(r) for r in rows]
    assert conn.execute("SELECT COUNT(*) FROM chunk_fts").fetchone()[0] == 19


def test_census_detects_missing_stale_and_orphan_entries_and_rebuild_repairs_them(conn):
    index_source(conn, SOURCE_ID)
    ids_ = [r[0] for r in conn.execute("SELECT chunk_id FROM chunks ORDER BY seq")]
    gone, stale, no_fts = ids_[0], ids_[1], ids_[2]
    conn.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (gone,))
    conn.execute("UPDATE chunk_vectors SET content_sha256 = 'deadbeef' WHERE chunk_id = ?", (stale,))
    conn.execute("DELETE FROM chunk_fts WHERE chunk_id = ?", (no_fts,))
    conn.execute("INSERT INTO chunk_fts (chunk_id, text, context_text) VALUES ('chk_orphan', 'x', '')")
    conn.execute("INSERT INTO chunk_fts (chunk_id, text, context_text) SELECT chunk_id, text, context_text FROM chunks WHERE chunk_id = ?", (ids_[3],))
    conn.execute("UPDATE chunk_fts SET text = 'tampered' WHERE chunk_id = ?", (ids_[4],))
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("INSERT INTO chunk_vectors SELECT 'chk_orphan_v', model, dim, vector, content_sha256, indexed_at FROM chunk_vectors LIMIT 1")
    conn.execute("PRAGMA foreign_keys=ON")
    report = census(conn, SOURCE_ID)
    assert report["ok"] is False
    assert report["missing_vectors"] == [gone] and report["stale_vectors"] == [stale] and report["missing_fts"] == [no_fts]
    assert report["orphan_fts"] == ["chk_orphan"] and report["orphan_vectors"] == ["chk_orphan_v"]
    assert report["duplicate_fts"] == [ids_[3]] and report["stale_fts"] == [ids_[4]]
    assert len(census_problems(report)) >= 7  # the pipeline treats each as a failure
    fixed = index_source(conn, SOURCE_ID)
    assert fixed.ok and fixed.embedded == 2 and fixed.fts_written == 3
    assert (fixed.removed_fts, fixed.removed_vectors) == (1, 1)
    assert census(conn, SOURCE_ID)["ok"] and index_census(conn, SOURCE_ID)["ok"]


def test_vectors_from_another_model_are_reported_and_never_used(conn, monkeypatch):
    index_source(conn, SOURCE_ID)
    conn.execute("UPDATE chunk_vectors SET model = 'some-other-model'")
    report = census(conn, SOURCE_ID)
    assert not report["ok"] and len(report["model_mismatch_vectors"]) == 19
    assert all(e.scores["vector_rank"] is None for e in retrieve(conn, "total assets", source_id=SOURCE_ID))


class FailingEmbedder(emb.HashingEmbedder):
    def embed_passages(self, texts):
        if any("Public correspondence" in t for t in texts):
            raise RuntimeError("simulated embedding failure")
        return super().embed_passages(texts)


def test_embedding_failure_fails_the_stage_and_names_the_chunk(conn):
    bad = chunk_of(conn, "p_contact")
    result = index_source(conn, SOURCE_ID, run_id="run_f", embedder=FailingEmbedder())
    assert result.status == "failed" and result.failed_chunk_ids == [bad] and result.embedded == 18
    assert result.census["ok"] is False and result.census["missing_vectors"] == [bad]
    receipt = conn.execute("SELECT * FROM stage_receipts WHERE stage = 'index'").fetchone()
    assert receipt["status"] == "failed" and bad in receipt["error"]
    assert json.loads(receipt["detail_json"])["embedding_failed_chunk_ids"] == [bad]
    failure = conn.execute("SELECT code, message FROM failures WHERE stage = 'index'").fetchone()
    assert failure["code"] == "embedding_failed" and bad in failure["message"]
    assert not index_census(conn, SOURCE_ID)["ok"]
    recovered = index_source(conn, SOURCE_ID)  # only the failed chunk is embedded on retry
    assert recovered.ok and recovered.embedded == 1


def test_unavailable_model_fails_every_chunk_but_keeps_the_lexical_index(conn, monkeypatch):
    def boom(name=None):
        raise RuntimeError("model files missing")

    monkeypatch.setattr(emb, "get_embedder", boom)
    result = index_source(conn, SOURCE_ID)
    assert result.status == "failed" and len(result.failed_chunk_ids) == 19 and result.fts_written == 19
    assert len(census(conn, SOURCE_ID)["missing_vectors"]) == 19
    hits = retrieve(conn, "28,873", source_id=SOURCE_ID)  # degrades to lexical and says so
    assert hits and hits[0].scores["semantic"].startswith("unavailable")


def test_rechunk_invalidates_only_the_changed_chunk(conn):
    embedder = emb.HashingEmbedder()
    index_source(conn, SOURCE_ID, embedder=embedder)
    target = chunk_of(conn, "p_contact")
    conn.execute("UPDATE units SET text = 'Public correspondence: new.address@example.invalid' WHERE unit_id = ?",
                 (build_source.units["p_contact"],))  # fmt: skip
    again = chunk_source(conn, SOURCE_ID)
    assert (again.changed, again.created, again.removed, again.unchanged) == (1, 0, 0, 18)
    report = census(conn, SOURCE_ID)
    assert report["missing_fts"] == [target] and report["missing_vectors"] == [target] and not report["stale_vectors"]
    rebuilt = index_source(conn, SOURCE_ID, embedder=embedder)
    assert rebuilt.ok and rebuilt.embedded == 1 and rebuilt.fts_written == 1
    assert retrieve(conn, "new.address", source_id=SOURCE_ID, mode="lexical")[0].chunk_id == target


def test_rechunk_that_removes_chunks_leaves_no_orphans(conn):
    from docintel.chunking import ChunkConfig

    index_source(conn, SOURCE_ID)
    chunk_source(conn, SOURCE_ID, config=ChunkConfig(soft_chars=600))
    report = census(conn, SOURCE_ID)
    assert report["orphan_fts"] == [] and report["orphan_vectors"] == [] and report["stale_vectors"] == []
    assert report["missing_vectors"] and report["missing_vectors"] == report["missing_fts"]
    assert index_source(conn, SOURCE_ID).ok


# ------------------------------------------------------------------ long chunks


def test_long_chunks_are_windowed_not_truncated():
    text = "\n".join(f"Line {i}: " + "word " * 40 for i in range(40))
    pieces, capped = emb.embedding_windows("narrative", text, "Document: A.pdf\nSection: One > Two\nPage: 3", {})
    assert len(pieces) > 1 and not capped
    assert all(len(p) <= emb.WINDOW_CHARS + 220 for p in pieces)
    assert all(p.startswith("Section: One > Two") for p in pieces[1:])
    assert "Line 39" in pieces[-1]  # the end of the chunk is represented
    single = emb.windows("x" * 5000)
    assert all(len(p) <= emb.WINDOW_CHARS for p in single) and "".join(single) == "x" * 5000
    pooled = emb.pool(emb.HashingEmbedder().embed_passages(pieces))
    assert pooled.dtype == np.float32 and abs(float(np.linalg.norm(pooled)) - 1.0) < 1e-5


def test_table_descriptor_is_built_from_headers_and_labels(conn):
    row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_of(conn, "t2"),)).fetchone()
    described = emb.semantic_text("table", row["text"], row["context_text"], json.loads(row["meta_json"]))
    assert "Columns: 31 March 2025 | Core Department; 31 March 2025 | Departmental Group" in described
    assert "Rows: Cash and cash equivalents; Total assets" in described
    assert "Statement of Financial Position as at 31 March 2025" in described and "Unit scale: £000" in described
    assert "Values by row and column header" not in described


# ------------------------------------------------------------------ retrieval


def test_hybrid_retrieval_returns_evidence_with_provenance(conn):
    index_source(conn, SOURCE_ID)
    hits = retrieve(conn, "Departmental Group total assets 28,873", source_id=SOURCE_ID, k=3)
    top = hits[0]
    assert top.chunk_id == chunk_of(conn, "t2") and top.kind == "table" and top.rank == 1 and top.origin == "hit"
    assert (top.page_start, top.page_end) == (3, 3) and top.document_id and top.table_id and top.logical_table_id
    assert top.section_path == ["Annual Report", "Statement of Financial Position"]
    assert top.scores["bm25_rank"] == 1 and top.scores["vector_rank"] and top.scores["fused"] > 0
    unit = next(u for u in top.units if u["role"] == "primary")
    assert unit["unit_id"] == build_source.units["t2"] and unit["page_no"] == 3 and len(unit["bbox"]) == 4
    assert any(u["role"] == "context" for u in top.units)
    as_dict = top.to_dict()
    assert json.loads(json.dumps(as_dict))["chunk_id"] == top.chunk_id and "28,873" in as_dict["text"]
    # a hit on one fragment brings the other fragments of the logical table
    by_id = {e.chunk_id: e for e in hits}
    for name in ("t1", "t3"):
        assert chunk_of(conn, name) in by_id
    siblings = [e for e in hits if e.origin == "table_sibling"]
    assert all(e.expanded_from and e.rank is None for e in siblings)
    assert len({e.chunk_id for e in hits}) == len(hits)
    assert not [e for e in retrieve(conn, "total assets 28,873", source_id=SOURCE_ID, k=1, expand_tables=False) if e.origin != "hit"]


def test_filters_forced_email_and_all_sources(conn):
    index_source(conn, SOURCE_ID)
    assert {e.kind for e in retrieve(conn, "total assets group", source_id=SOURCE_ID, kinds=["narrative"])} == {"narrative"}
    paged = retrieve(conn, "total assets group", source_id=SOURCE_ID, page_from=4, page_to=4, expand_tables=False)
    assert paged and all(e.page_start <= 4 <= e.page_end for e in paged)
    # page furniture is stored and indexed but stays out of the rankings unless asked for
    assert not [e for e in retrieve(conn, "Performance Report", source_id=SOURCE_ID, k=19) if e.kind == "page_furniture"]
    assert [e for e in retrieve(conn, "Performance Report", source_id=SOURCE_ID, k=19, include_ineligible=True) if e.kind == "page_furniture"]
    forced = retrieve(conn, "property plant and equipment", source_id=SOURCE_ID, k=2, kinds=["table"], include_email=True)
    emails = [e for e in forced if e.kind == "email_message"]
    assert [e.meta["email"]["seq"] for e in emails] == [1, 2, 3] and all(e.origin == "email_forced" for e in emails)
    assert emails[-1].meta["email"]["is_latest"] is True and emails[-1].email_id
    everywhere = retrieve(conn, "which scope should we use, core or group", source_id=None, k=5, include_email=True)
    assert everywhere and len([e for e in everywhere if e.kind == "email_message"]) == 3
    assert retrieve(conn, "deadline 8 December 2026", source_id=SOURCE_ID, k=3)[0].meta["email"]["is_latest"] is True
    assert retrieve(conn, "anything", source_id="src_none") == []
    with pytest.raises(ValueError):
        retrieve(conn, "x", source_id=SOURCE_ID, mode="psychic")


def test_neighbour_expansion_follows_the_section_chain(conn):
    index_source(conn, SOURCE_ID)
    hits = retrieve(conn, "priorities for the coming year sustainable public finances", source_id=SOURCE_ID, k=1,
                    expand_neighbours=True, mode="lexical")  # fmt: skip
    assert hits[0].chunk_id == chunk_of(conn, "li1")
    assert [(e.origin, e.chunk_id) for e in hits[1:]] == [("neighbour", chunk_of(conn, "p1"))]


# ------------------------------------------------------------------ exact cell lookup


def test_find_cells_matches_labels_insensitively(conn):
    cells = find_cells(conn, SOURCE_ID, row_terms="total assets", col_terms=["Departmental  GROUP", "31-March 2025"])
    assert [c["text"] for c in cells] == ["28,873", "(163,470)"]  # exact row label first
    exact = cells[0]
    assert exact["row_label_exact"] and exact["numeric_value"] == "28873" and exact["page"] == 3
    assert exact["chunk_id"] == chunk_of(conn, "t2") and exact["table_title"] is None and exact["unit_scale"] == "£000"
    assert exact["cell_id"].endswith(":r1c2") and len(exact["bbox"]) == 4 and exact["uncertain"] is False
    # the continuation fragment has no header cells of its own: the label comes from the first fragment
    assert exact["col_label"] == "31 March 2025 | Departmental Group"
    assert exact["col_label_carried_from"] == exact["logical_table_id"] != exact["table_id"]
    first = find_cells(conn, SOURCE_ID, row_terms="Total non-current assets:", col_terms="departmental group")
    assert [(c["text"], c["col_label"]) for c in first] == [
        ("19,252", "31 March 2025 | Departmental Group"), ("22,717", "31 March 2024 | Departmental Group")]  # fmt: skip
    assert first[0]["col_label_carried_from"] is None
    assert [c["numeric_value"] for c in find_cells(conn, SOURCE_ID, row_terms="total liabilities", page=4)] == ["-190100", "-192343", "-190840"]
    assert find_cells(conn, SOURCE_ID, row_terms="total liabilities", page=4)[0]["uncertain"] is True
    assert find_cells(conn, SOURCE_ID, row_terms="asset", limit=2).__len__() == 2  # prefix of a word matches
    assert find_cells(conn, SOURCE_ID, row_terms="otal assets") == []  # but not the middle of a word
    assert find_cells(conn, "src_none", row_terms="total assets") == []
    with pytest.raises(ValueError):
        find_cells(conn, SOURCE_ID, row_terms=None)


# ------------------------------------------------------------------ after restart


def _cli(env_dir, *args):
    env = os.environ | {"DOCINTEL_DATA_DIR": str(env_dir), "DOCINTEL_EMBED_MODEL": HASH_MODEL, "COLUMNS": "200"}
    env.pop("DOCINTEL_DB", None)
    return subprocess.run([sys.executable, "-m", "docintel.cli", *args], capture_output=True, text=True, env=env, timeout=120, check=False)


def test_retrieval_works_in_a_fresh_process_from_the_database_on_disk(conn, env):
    assert index_source(conn, SOURCE_ID).ok
    expected = chunk_of(conn, "t2")
    conn.close()  # nothing of this process survives except the file
    out = _cli(env, "index", "search", "Group total assets 28,873", "--source", SOURCE_ID, "-k", "3", "--json")
    assert out.returncode == 0, out.stderr
    results = json.loads(out.stdout)
    assert results[0]["chunk_id"] == expected and results[0]["page_start"] == 3
    assert results[0]["scores"]["bm25_rank"] == 1 and results[0]["scores"]["vector_rank"] is not None
    assert results[0]["units"][0]["bbox"]
    report = _cli(env, "index", "census", SOURCE_ID, "--json")
    assert report.returncode == 0 and json.loads(report.stdout)["ok"] is True
    cells = _cli(env, "index", "cells", "--row", "total assets", "--col", "group", "--json")
    assert cells.returncode == 0 and [c["text"] for c in json.loads(cells.stdout)][:2] == ["28,873", "30,169"]
    table = _cli(env, "index", "search", "which figures should the review use", "--email", "-k", "2")
    assert table.returncode == 0 and table.stdout.count("email_message") == 3
    stats = _cli(env, "chunk", "stats", SOURCE_ID)
    assert stats.returncode == 0 and "invariants: ok" in stats.stdout


def test_census_cli_exits_nonzero_when_the_index_is_incomplete(conn, env):
    index_source(conn, SOURCE_ID)
    conn.execute("DELETE FROM chunk_vectors WHERE chunk_id = ?", (chunk_of(conn, "p1"),))
    conn.close()
    out = _cli(env, "index", "census", SOURCE_ID, "--json")
    assert out.returncode == 1 and json.loads(out.stdout)["missing_vectors"]


def test_real_model_if_cached(conn, env, monkeypatch):
    """Uses BAAI/bge-small-en-v1.5 only when its files are already on disk (no download in tests)."""
    from pathlib import Path

    project_cache = Path(__file__).resolve().parents[1] / "data" / "cache" / "fastembed"
    if not any(project_cache.glob("models--*bge-small-en-v1.5*")):
        pytest.skip("bge-small-en-v1.5 is not cached under data/cache/fastembed")
    monkeypatch.setenv("DOCINTEL_DATA_DIR", str(project_cache.parents[1]))
    monkeypatch.setenv("DOCINTEL_DB", str(env / "docintel.sqlite3"))
    monkeypatch.setenv("DOCINTEL_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    result = index_source(conn, SOURCE_ID)
    assert result.ok and result.model == "BAAI/bge-small-en-v1.5" and result.dim == 384
    figure = retrieve(conn, "chart comparing group total assets between the two years", source_id=SOURCE_ID, k=3, mode="semantic")
    assert figure[0].chunk_id == chunk_of(conn, "fig") and figure[0].scores["bm25_rank"] is None
    email = retrieve(conn, "has the earlier instruction about scope been withdrawn?", source_id=SOURCE_ID, k=3, mode="semantic")
    assert email[0].kind == "email_message"
    assert any(e.kind == "email_message" and e.meta["email"]["is_latest"] for e in email)
    tables = retrieve(conn, "balance sheet", source_id=SOURCE_ID, k=3, mode="semantic", kinds=["table"])
    assert {e.kind for e in tables} == {"table"} and len(tables) == 3
    assert db.unj(conn.execute("SELECT counts_json FROM stage_receipts WHERE stage = 'index'").fetchone()[0])["embedded"] == 19
