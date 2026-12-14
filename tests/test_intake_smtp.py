from __future__ import annotations

import socket

from test_security_support import use_tmp_store

from docintel import ids
from docintel.intake.smtp import PipelineHandler, send_file, start_server
from docintel.security.fixtures import build_eml, make_pdf


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_smtp_round_trip_stores_and_scans_the_delivered_message(monkeypatch, tmp_path):
    conn = use_tmp_store(monkeypatch, tmp_path, scanner_mode="smart")
    pdf = make_pdf("over smtp", pad_to=300_000)
    raw = build_eml("Via SMTP", [("report.pdf", "application/pdf", pdf)], body="Line one\n.leading dot line\nLast\n")
    path = tmp_path / "msg.eml"
    path.write_bytes(raw)
    handler = PipelineHandler(stop_after="scan")
    port = free_port()
    controller = start_server(handler, "127.0.0.1", port)
    try:
        first = send_file(path, "127.0.0.1", port)
        assert first["code"] == 250, first
        assert handler.processed.wait(30)
        handler.processed.clear()
        second = send_file(path, "127.0.0.1", port)
        assert handler.processed.wait(30)
    finally:
        controller.stop()
        handler.worker.shutdown(wait=True)

    assert first["code"] == 250 and "duplicate=no" in first["reply"] and "duplicate=yes" in second["reply"]
    src = conn.execute("SELECT sha256, channel, delivery_count, raw FROM sources").fetchall()
    assert len(src) == 1 and src[0]["channel"] == "smtp" and src[0]["delivery_count"] == 2
    # the hash recorded is the hash of what the server actually received
    assert first["server_sha256"] == src[0]["sha256"] == ids.sha256_hex(bytes(src[0]["raw"]))
    # the generated file has LF line endings; SMTP carries CRLF, so the message bytes legitimately differ ...
    assert first["line_endings_converted"] and first["server_sha256"] == first["wire_sha256"] != first["file_sha256"]
    # ... while the attachment, decoded from its MIME part, is byte-identical
    doc = conn.execute("SELECT sha256, status, bytes FROM documents").fetchone()
    assert doc["sha256"] == ids.sha256_hex(pdf) and bytes(doc["bytes"]) == pdf and doc["status"] == "admitted"
    assert ".leading dot line" in conn.execute("SELECT body_text FROM emails").fetchone()[0]
    assert [r.status for r in handler.results] == ["stopped", "stopped"]
    conn.close()
