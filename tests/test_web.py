"""Web UI (Django) tests against a seeded fixture store: every route renders with and without
later-stage rows, downloads are the stored bytes, stored content is escaped, jobs report honestly."""

from __future__ import annotations

import hashlib
import io
import sys
import time
import types
from pathlib import Path

import pytest
import test_web_support as support
from django.test import Client

from docintel import db, ids
from docintel.web import data
from docintel.web.views.common import REGISTRY

STAGES = ["intake", "extracted", "chunked", "indexed", "answered"]


def build(monkeypatch, tmp_path: Path, stage: str) -> dict:
    conn = support.use_store(monkeypatch, tmp_path)
    ctx = support.seed_intake(conn)
    data_dir = tmp_path / "data"
    if stage != "intake":
        ctx = support.seed_extraction(conn, ctx, data_dir)
    if stage in ("chunked", "indexed", "answered"):
        ctx = support.seed_chunks(conn, ctx, index=stage != "chunked")
    if stage == "answered":
        ctx = support.seed_answers(conn, ctx)
    ctx["conn"] = conn
    return ctx


@pytest.fixture
def client():
    return Client(SERVER_NAME="127.0.0.1")


@pytest.fixture
def no_index(monkeypatch):
    """Views must not call the real index package (it would load an embedding model)."""
    monkeypatch.setitem(sys.modules, "docintel.index", None)


@pytest.fixture
def full(monkeypatch, tmp_path, no_index):
    ctx = build(monkeypatch, tmp_path, "answered")
    yield ctx
    ctx["conn"].close()


def routes(ctx: dict) -> list[str]:
    sid, doc = ctx["source_id"], ctx["document_id"]
    out = [
        "/", "/ask", "/search", f"/search?source={sid}&q=income", "/search?source=all&q=income",
        f"/source/{sid}", f"/source/{sid}?doc={doc}&page=2", f"/source/{sid}?doc={doc}&page=4", f"/source/{sid}?page=999",
        f"/source/{sid}/failures", f"/source/{sid}/chunks", f"/source/{sid}/chunks?kind=table&page=2&q=Item&state=no_vector",
        f"/source/{sid}/chunks?chunk=chk_missing", f"/source/{sid}/tables", f"/source/{sid}/tables?only=multipage",
        f"/source/{sid}/answers", f"/source/{sid}/readback", f"/source/{sid}/doc/{doc}/page/1", f"/source/{sid}/doc/{doc}/page/3",
    ]  # fmt: skip
    if ctx.get("chunks"):
        out.append(f"/source/{sid}/chunks?chunk={ctx['chunks'][-1]}")
    if ctx.get("t2"):
        out += [f"/source/{sid}/table?id={ctx['t2']}", f"/source/{sid}/table?id={ctx['t3']}&cell={ids.cell_id(ctx['t3'], 1, 2)}"]
    return out


@pytest.mark.parametrize("stage", STAGES)
def test_every_route_renders_at_every_stage(monkeypatch, tmp_path, client, no_index, stage):
    ctx = build(monkeypatch, tmp_path, stage)
    try:
        for url in routes(ctx):
            resp = client.get(url)
            assert resp.status_code == 200, f"{stage}: {url} -> {resp.status_code}"
            assert "Content-Security-Policy" in resp.headers
    finally:
        ctx["conn"].close()


def test_empty_store_renders(monkeypatch, tmp_path, client, no_index):
    support.use_store(monkeypatch, tmp_path).close()
    for url in ("/", "/ask", "/search", "/search?q=x"):
        assert client.get(url).status_code == 200
    assert client.get("/source/src_missing").status_code == 404
    assert client.get("/source/src_missing/answers").status_code == 404


def test_later_stages_are_not_shown_as_done_before_they_ran(monkeypatch, tmp_path, client, no_index):
    ctx = build(monkeypatch, tmp_path, "intake")
    try:
        html = client.get(f"/source/{ctx['source_id']}").content.decode()
        assert "Extraction has not run yet" in html
        assert "chunks: not run yet" in html and "index: not run yet" in html
        assert html.count("no receipt") >= 4  # scan, extract, chunk, store_verify, index have no receipt
        assert "No scan is recorded" in html
        answers = client.get(f"/source/{ctx['source_id']}/answers").content.decode()
        assert "no chunks yet" in answers and "No questions have been extracted" in answers
    finally:
        ctx["conn"].close()


def test_admin_shows_missing_things_in_red(full, client):
    sid, doc = full["source_id"], full["document_id"]
    html = client.get(f"/source/{sid}").content.decode()
    assert "pages accounted <b>3 / 4</b>" in html
    assert "pages with no row <b>1</b>" in html
    assert 'class="pn missing' in html  # page 4 in the navigator
    assert "units mapped to a primary chunk" in html and 'chip bad">units mapped' in html  # one unit has no chunk
    assert "1 stale" in html
    assert "no chunk holds this unit" in html  # the 'other' unit on page 1
    assert "✗ stale" in html or "✗ missing" in html
    assert "held" in html and "1 page missing" in html  # extract receipt is 'held', not shown as ok
    page4 = client.get(f"/source/{sid}/doc/{doc}/page/4").content.decode()
    assert "No row is stored" in page4 and "page_render_failed" not in page4  # no page row -> stated, not invented
    failures = client.get(f"/source/{sid}/failures").content.decode()
    assert "page_render_failed" in failures and "&lt;b&gt;(fixture)&lt;/b&gt;" in failures


def test_page_view_units_boxes_and_table(full, client):
    sid, doc = full["source_id"], full["document_id"]
    p1 = client.get(f"/source/{sid}/doc/{doc}/page/1").content.decode()
    assert p1.count('<rect class="ub') == 2  # two of three units have a location
    assert 'viewBox="0 0 612.0 792.0"' in p1
    assert "no location on page" in p1 and "apple_vision=&#x27;rose&#x27; vs tesseract=&#x27;r0se&#x27;" in p1
    assert "raw readings (2 engines)" in p1 and "r0se" in p1
    assert "items" in p1  # a meta dict with a key called 'items' still lists its pairs
    p2 = client.get(f"/source/{sid}/doc/{doc}/page/2").content.decode()
    assert 'colspan="2"' in p2 and "Year &lt;b&gt;ended&lt;/b&gt;" in p2
    assert "numeric value: -1100" in p2 and 'class="num ' in p2
    assert "continues on page 3" in p2 and "view whole logical table" in p2
    assert 'class="miss"' in p2 and "1 position without a cell" in p2  # r2c2 has no stored cell
    p3 = client.get(f"/source/{sid}/doc/{doc}/page/3").content.decode()
    assert "continues from page 2" in p3 and "content rotation detected <b>90°</b>" in p3
    assert "UNCERTAIN - readings" in p3 and "8O0" in p3
    whole = client.get(f"/source/{sid}/table?id={full['t3']}").content.decode()
    assert "Stitched view" in whole and whole.count('class="fragsep"') == 2
    assert whole.index("Total income") < whole.index("Fees")  # page 2 fragment before page 3 fragment
    assert "£000" in whole


def test_table_grid_spans_and_holes():
    cells = [
        {"cell_id": "a", "row_idx": 0, "col_idx": 0, "row_span": 2, "col_span": 1},
        {"cell_id": "b", "row_idx": 0, "col_idx": 1, "row_span": 1, "col_span": 2},
        {"cell_id": "c", "row_idx": 1, "col_idx": 1, "row_span": 1, "col_span": 1},
    ]
    grid = data.table_grid({"n_rows": 2, "n_cols": 3}, cells)
    assert [c.get("cell_id") for c in grid[0]] == ["a", "b"]
    assert [c.get("cell_id") for c in grid[1]] == ["c", None] and grid[1][1]["missing"]


def test_downloads_return_exact_stored_bytes_as_attachments(full, client):
    sid, doc = full["source_id"], full["document_id"]
    eml = client.get(f"/source/{sid}/raw.eml")
    assert eml.status_code == 200 and eml.content == full["raw"]
    assert eml.headers["X-Recorded-SHA256"] == hashlib.sha256(full["raw"]).hexdigest()
    assert eml.headers["Content-Disposition"].startswith("attachment") and eml.headers["Content-Type"] == "application/octet-stream"
    att = client.get(f"/source/{sid}/doc/{doc}/bytes")
    assert att.content == full["pdf"] and hashlib.sha256(att.content).hexdigest() == att.headers["X-Recorded-SHA256"]
    cd = att.headers["Content-Disposition"]
    assert cd.startswith("attachment") and ".." not in cd and "/" not in cd and "\r" not in cd and "\n" not in cd
    assert att.headers["X-Content-Type-Options"] == "nosniff"
    body = client.get(f"/source/{sid}/body.html.txt")
    assert body.headers["Content-Type"] == "application/octet-stream" and b"<script>" in body.content
    assert client.get(f"/source/{sid}/doc/doc_other/bytes").status_code == 404


def test_readback_reports_match_and_mismatch(full, client):
    sid = full["source_id"]
    ok = client.get(f"/source/{sid}/readback").content.decode()
    assert "Readback matches" in ok and "mismatch" not in ok.lower().replace("readback mismatch", "")
    conn = full["conn"]
    conn.execute("UPDATE documents SET bytes = ? WHERE document_id = ?", (b"tampered", full["document_id"]))
    bad = client.get(f"/source/{sid}/readback").content.decode()
    assert "READBACK MISMATCH" in bad and "mismatch</span>" in bad


def test_untrusted_content_is_escaped_everywhere(full, client):
    sid, doc = full["source_id"], full["document_id"]
    pages = [f"/source/{sid}", f"/source/{sid}/doc/{doc}/page/1", f"/source/{sid}/answers", "/", "/ask",
             f"/source/{sid}/chunks", f"/source/{sid}/chunks?chunk={full['chunks'][0]}", f"/source/{sid}/tables"]  # fmt: skip
    for url in pages:
        html = client.get(url).content.decode()
        assert "<script>alert" not in html, url
        assert "onerror=\"steal()\"" not in html and "<img src=x" not in html, url
        assert "<i>review</i>" not in html, url
    admin = client.get(f"/source/{sid}").content.decode()
    assert "&lt;script&gt;alert(&quot;xss-marker&quot;)&lt;/script&gt;" in admin  # HTML body shown as source
    assert "RE: Accounts &lt;i&gt;review&lt;/i&gt; &amp; questions" in admin
    assert "evil" in admin and "latest" in admin and "quoted" in admin
    answers = client.get(f"/source/{sid}/answers").content.decode()
    assert "&lt;script&gt;alert(&#x27;claim&#x27;)&lt;/script&gt;" in answers


def test_page_image_and_crop(full, client):
    sid, doc = full["source_id"], full["document_id"]
    img = client.get(f"/source/{sid}/doc/{doc}/page/1/image")
    assert img.status_code == 200 and img.headers["Content-Type"] == "image/jpeg" and img.content[:2] == b"\xff\xd8"
    full_png = client.get(f"/source/{sid}/doc/{doc}/page/1/image?full=1")
    assert full_png.content == (Path(full["conn"].execute("PRAGMA database_list").fetchone()[2]).parent / f"pages/{doc}/p0001.png").read_bytes()
    from PIL import Image

    for url in (
        f"/source/{sid}/crop.png?doc={doc}&page=2&bbox=220,130,320,155&margin=10",
        f"/source/{sid}/crop.png?cell={full['cell']}",
        f"/source/{sid}/crop.png?unit={full['units']['h1']}",
    ):
        resp = client.get(url)
        assert resp.status_code == 200 and resp.headers["Content-Type"] == "image/png", url
        assert resp.content[:8] == b"\x89PNG\r\n\x1a\n"
    crop = Image.open(io.BytesIO(client.get(f"/source/{sid}/crop.png?doc={doc}&page=2&bbox=220,130,320,155&margin=10").content))
    assert crop.size == (121, 46)  # 100x25 pt box + 10 pt margin each side at 72 dpi (+1 px inclusive edge)
    assert client.get(f"/source/{sid}/crop.png?doc={doc}&page=2&bbox=1,2,x").status_code == 400
    assert client.get(f"/source/{sid}/crop.png?unit={full['units']['x1']}").status_code == 404  # unit has no bbox
    assert client.get(f"/source/{sid}/crop.png?doc={doc}&page=4&bbox=1,2,3,4").status_code == 404  # no such page
    assert client.get(f"/source/src_other/crop.png?cell={full['cell']}").status_code == 404


def test_page_image_path_cannot_leave_data_dir(full, client, tmp_path):
    sid, doc = full["source_id"], full["document_id"]
    secret = tmp_path / "outside.png"
    secret.write_bytes(b"\x89PNG outside")
    full["conn"].execute("UPDATE pages SET image_path = ? WHERE document_id = ? AND page_no = 1", ("../outside.png", doc))
    assert client.get(f"/source/{sid}/doc/{doc}/page/1/image?full=1").status_code == 404
    assert "is not in the data directory" in client.get(f"/source/{sid}/doc/{doc}/page/1").content.decode()


def test_answer_screen_renders_claims_citations_and_evidence(full, client):
    sid = full["source_id"]
    html = client.get(f"/source/{sid}/answers").content.decode()
    assert "partially supported" in html and "Total income was £1,250k." in html
    assert "reported in document" in html and "calculated" in html and "a - b" in html
    assert "physical page 2" in html and "(printed label 12)" in html and "row “Total income”" in html and "column “2025”" in html
    assert f"/source/{sid}/crop.png?doc=" in html and "cell=" in html
    assert "message #2" in html and "Lead &lt;lead@example.invalid&gt;" in html
    assert "citation does not resolve to a stored row" in html  # the made-up cell id
    assert "recompute" in html and "expected 150" in html
    assert "Retrieved evidence - the 1 chunk given to the model" in html and "bm25" in html
    assert "Q1" in html and "Q2" in html and "Not answered yet." in html
    assert "Stored JSON could not be parsed for: evidence_json" in html and "Odd one?" in html


def _wait(job_id: str, client: Client, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        d = client.get(f"/jobs/{job_id}").json()
        if d["state"] != "running":
            return d
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_answer_jobs_report_unavailable_component_and_run_when_present(full, client, monkeypatch):
    sid = full["source_id"]
    monkeypatch.setitem(sys.modules, "docintel.answer", None)
    page = client.get(f"/source/{sid}/answers").content.decode()
    assert "component unavailable: docintel.answer" in page
    job = client.post(f"/source/{sid}/answers/run", {"mode": "free", "text": "Anything?"}, headers={"X-Requested-With": "fetch"}).json()
    done = _wait(job["job_id"], client)
    assert done["state"] == "error" and "component unavailable" in done["html"]

    calls = []
    fake = types.ModuleType("docintel.answer")

    def answer_question(conn, source_id, text, question_id=None):
        calls.append((source_id, text, question_id))
        with db.transaction(conn):
            db.upsert(conn, "answers", {"answer_id": f"{source_id}:a:fake{len(calls)}", "source_id": source_id, "question_id": question_id,
                                        "question_text": text, "status": "abstained", "answer_text": "Not in the evidence.",
                                        "claims_json": "[]", "evidence_json": "[]", "verification_json": "{}", "created_at": db.utcnow()}, "answer_id")  # fmt: skip
        return {"answer_id": f"{source_id}:a:fake{len(calls)}", "status": "abstained"}

    fake.answer_question = answer_question
    fake.answer_all = lambda conn, source_id: [answer_question(conn, source_id, "all", None)]
    fake.extract_questions = lambda conn, source_id: [{"question_id": "x"}]
    monkeypatch.setitem(sys.modules, "docintel.answer", fake)
    for form in ({"mode": "question", "question_id": full["q2"]}, {"mode": "free", "text": "  New   one? "}, {"mode": "all"}, {"mode": "extract"}):
        job = client.post(f"/source/{sid}/answers/run", form, headers={"X-Requested-With": "fetch"}).json()
        assert _wait(job["job_id"], client)["state"] == "done", form
    assert (sid, "What is the change?", full["q2"]) in calls and (sid, "New one?", None) in calls
    html = client.get(f"/source/{sid}/answers").content.decode()
    assert "Not in the evidence." in html and "abstained" in html and "New one?" in html
    # global ask page, all sources
    resp = client.post("/ask", {"source": sid, "text": "From ask page?"})
    assert resp.status_code == 302 and "/ask?job=" in resp["Location"]
    _wait(resp["Location"].split("job=")[1], client)
    assert "From ask page?" in client.get("/ask").content.decode()
    assert client.post(f"/source/{sid}/answers/run", {"mode": "free", "text": " "}).status_code == 400
    assert client.post(f"/source/{sid}/answers/run", {"mode": "question", "question_id": "nope"}).status_code == 404
    assert client.get(f"/source/{sid}/answers/run").status_code == 405


def test_upload_runs_pipeline_in_a_job_and_reports_receipts(monkeypatch, tmp_path, client, no_index):
    support.use_store(monkeypatch, tmp_path).close()
    raw, _ = support.build_message("report.pdf")
    from docintel import pipeline, receipts
    from docintel.intake import ingest_eml

    def fake_run_eml(conn, raw_bytes, *, channel, run_id=None, **_):
        db.upsert(conn, "runs", {"run_id": run_id, "started_at": db.utcnow(), "status": "running"}, "run_id")
        res = ingest_eml(conn, raw_bytes, channel=channel, run_id=run_id)
        with receipts.stage(conn, "scan", run_id=run_id, source_id=res.source_id, document_id=res.document_ids[0]) as r:
            r.status, r.error = "held", "scanner unavailable (fixture)"
        conn.execute("UPDATE runs SET status = 'held', source_id = ? WHERE run_id = ?", (res.source_id, run_id))
        return pipeline.RunResult(run_id=run_id, source_id=res.source_id, status="held", reasons=["scan: held"])

    monkeypatch.setattr(pipeline, "run_eml", fake_run_eml)
    resp = client.post("/upload", {"eml": io.BytesIO(raw)}, headers={"X-Requested-With": "fetch"})
    assert resp.status_code == 200
    done = _wait(resp.json()["job_id"], client)
    assert done["state"] == "done" and done["source_id"] == ids.source_id(hashlib.sha256(raw).hexdigest())
    assert "scanner unavailable (fixture)" in done["html"] and "Pipeline returned status <b>held</b>" in done["html"]
    assert "this run did not write a receipt for this stage" in done["html"]  # extract/chunk/... never claimed
    assert client.get(f"/source/{done['source_id']}/raw.eml").content == raw
    inbox = client.get("/").content.decode()
    assert "web_upload" in inbox and "report.pdf" in inbox and "held" in inbox
    assert client.post("/upload", {}).status_code == 400

    def broken(conn, raw_bytes, **_):
        raise RuntimeError("pipeline exploded")

    monkeypatch.setattr(pipeline, "run_eml", broken)
    failed = _wait(client.post("/upload", {"eml": io.BytesIO(raw)}, headers={"X-Requested-With": "fetch"}).json()["job_id"], client)
    assert failed["state"] == "error" and "RuntimeError: pipeline exploded" in failed["html"]


def test_csrf_is_enforced_on_post_forms(full):
    strict = Client(SERVER_NAME="127.0.0.1", enforce_csrf_checks=True)
    sid = full["source_id"]
    assert strict.post(f"/source/{sid}/answers/run", {"mode": "all"}).status_code == 403
    assert strict.post("/upload", {"eml": io.BytesIO(b"x")}).status_code == 403
    page = strict.get(f"/source/{sid}/answers")
    token = page.content.decode().split('name="csrfmiddlewaretoken" value="')[1].split('"')[0]
    ok = strict.post(f"/source/{sid}/answers/run", {"mode": "free", "text": "", "csrfmiddlewaretoken": token})
    assert ok.status_code == 400  # passed CSRF, rejected for the empty question


def test_search_uses_index_retrieve_and_reports_missing_component(full, client, monkeypatch):
    sid = full["source_id"]
    html = client.get(f"/search?source={sid}&q=income").content.decode()
    assert "component unavailable: docintel.index" in html

    class Ev:
        def to_dict(self):
            return {"chunk_id": full["chunks"][-1], "rank": 1, "kind": "table", "page_start": 2, "page_end": 3,
                    "text": "<b>hit</b> text", "context_text": "ctx", "scores": {"bm25": 1.5}, "origin": "hit", "units": [{"unit_id": "u"}]}  # fmt: skip

    fake = types.ModuleType("docintel.index")
    seen = {}

    def retrieve(conn, query, *, source_id, k=12):
        seen.update(query=query, source_id=source_id, k=k)
        return [Ev()]

    fake.retrieve = retrieve
    fake.census = lambda conn, source_id: {"chunks": 5, "eligible": 5, "eligible_fts_entries": 5, "eligible_vector_entries": 4,
                                           "missing_vectors": ["a"], "ok": False}  # fmt: skip
    monkeypatch.setitem(sys.modules, "docintel.index", fake)
    html = client.get(f"/search?source={sid}&q=total+income&k=5").content.decode()
    assert seen == {"query": "total income", "source_id": sid, "k": 5}
    assert "&lt;b&gt;hit&lt;/b&gt; text" in html and "bm25" in html and "pages 2–3" in html
    admin = client.get(f"/source/{sid}").content.decode()
    assert "eligible chunks <b>5</b>" in admin and "missing vectors" in admin and "reports problems" in admin

    def boom(conn, query, *, source_id, k=12):
        raise ValueError("index is empty")

    fake.retrieve = boom
    assert "retrieve failed: ValueError: index is empty" in client.get(f"/search?source={sid}&q=x").content.decode()


def test_static_files_and_settings(client):
    from django.conf import settings

    css = client.get("/static/docintel_web/app.css")
    assert css.status_code == 200 and b"".join(css.streaming_content).startswith(b"/* docintel")
    assert client.get("/static/../settings.py").status_code in (400, 404)
    assert settings.DATABASES["default"]["ENGINE"] == "django.db.backends.dummy" and settings.DEBUG is False  # no ORM database
    assert "django.middleware.csrf.CsrfViewMiddleware" in settings.MIDDLEWARE
    assert settings.INSTALLED_APPS == ["django.contrib.staticfiles", "docintel.web"]
    assert Client().get("/").status_code == 400  # Host 'testserver' is not allowed
    assert REGISTRY.get("nope") is None and client.get("/jobs/nope").status_code == 404
