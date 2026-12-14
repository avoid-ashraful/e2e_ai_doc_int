"""`docintel extract ...` - run and inspect the extraction stage."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from .. import db
from ..config import get_settings

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Extract documents into units and tables.")


def parse_pages(spec: str | None) -> list[int] | None:
    """'7,100-102' -> [7, 100, 101, 102]"""
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if lo > hi:
                raise typer.BadParameter(f"bad page range '{part}'")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    return sorted(out)


@app.command("doc")
def doc_cmd(
    document_id: str,
    pages: str = typer.Option(None, "--pages", help="e.g. 7,100-102 (default: all pages)"),
    force: bool = typer.Option(False, "--force", help="re-extract pages already done at this revision"),
) -> None:
    """Extract a document (must have been admitted by the security scan)."""
    from .persist import ExtractionRefused, extract_document
    from .pipeline import ExtractionError

    conn = db.connect()
    try:
        res = extract_document(conn, document_id, pages=parse_pages(pages), force=force)
    except (ExtractionRefused, ExtractionError) as exc:
        typer.echo(f"REFUSED: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(res.as_dict(), indent=2, ensure_ascii=False))
    if res.status != "extracted":
        raise typer.Exit(1)


@app.command("page")
def page_cmd(
    document_id: str,
    page_no: int,
    cells: bool = typer.Option(False, "--cells", help="list every table cell"),
) -> None:
    """Print the units and tables of one page."""
    conn = db.connect()
    page = conn.execute("SELECT * FROM pages WHERE document_id=? AND page_no=?", (document_id, page_no)).fetchone()
    if page is None:
        typer.echo("no such page (not extracted yet?)", err=True)
        raise typer.Exit(1)
    meta = db.unj(page["meta_json"], {})
    typer.echo(
        f"page {page_no}  status={page['status']}  printed_label={page['printed_label']}  "
        f"content_rotation={page['content_rotation']}  units={page['unit_count']}  image={page['image_path']}"
    )
    if page["failure_reason"]:
        typer.echo(f"  failure: {page['failure_reason']}")
    typer.echo(f"  engines={meta.get('engines')}  agreement={meta.get('ocr_agreement')}  vlm={(meta.get('vlm') or {}).get('reasons')}")
    typer.echo(f"  conservation={meta.get('conservation')}")
    for u in conn.execute("SELECT * FROM units WHERE page_id=? ORDER BY seq", (page["page_id"],)):
        flag = " UNCERTAIN" if u["uncertain"] else ""
        level = f" h{u['heading_level']}" if u["heading_level"] else ""
        parent = f" parent={u['parent_unit_id'].rsplit(':', 1)[-1]}" if u["parent_unit_id"] else ""
        typer.echo(f"\n[{u['seq']:03d}] {u['kind']}{level}{parent}{flag}  bbox={u['bbox']}  section={u['section_path']}")
        typer.echo(u["text"])
        if u["uncertain"]:
            typer.echo(f"    note: {u['uncertainty_note']}")
        if u["table_id"]:
            t = conn.execute("SELECT * FROM tables WHERE table_id=?", (u["table_id"],)).fetchone()
            typer.echo(
                f"    table {t['table_id']}: {t['n_rows']}x{t['n_cols']} header_rows={t['header_rows']} "
                f"title={t['title']!r} unit_scale={t['unit_scale']!r} logical={t['logical_table_id']} "
                f"from={t['continues_from']} to={t['continues_to']}"
            )
            q = "SELECT * FROM table_cells WHERE table_id=? " + ("" if cells else "AND uncertain=1 ") + "ORDER BY row_idx, col_idx"
            for c in conn.execute(q, (u["table_id"],)):
                typer.echo(
                    f"    r{c['row_idx']}c{c['col_idx']} {c['text']!r} num={c['numeric_value']} "
                    f"row={c['row_label']!r} col={c['col_label']!r}" + (f" UNCERTAIN {c['readings']}" if c["uncertain"] else "")
                )
    for f in conn.execute("SELECT code, message FROM failures WHERE document_id=? AND page_no=? AND stage='extract'", (document_id, page_no)):
        typer.echo(f"\nFAILURE {f['code']}: {f['message']}")


@app.command("overlay")
def overlay_cmd(
    document_id: str,
    page_no: int,
    out: Path = typer.Option(..., "--out", help="PNG to write"),  # noqa: B008
    cells: bool = typer.Option(False, "--cells", help="also draw table cell boxes"),
) -> None:
    """Draw unit boxes on the stored page image."""
    from PIL import Image, ImageDraw

    conn = db.connect()
    page = conn.execute("SELECT * FROM pages WHERE document_id=? AND page_no=?", (document_id, page_no)).fetchone()
    if page is None or not page["image_path"]:
        typer.echo("no stored image for that page", err=True)
        raise typer.Exit(1)
    img = Image.open(get_settings().data_dir / page["image_path"]).convert("RGB")
    k = (page["dpi"] or 72) / 72.0
    draw = ImageDraw.Draw(img)
    colours = {"heading": (200, 0, 0), "paragraph": (0, 90, 200), "table": (0, 140, 0), "figure": (150, 0, 150),
               "chart_text": (220, 120, 0), "caption": (0, 150, 150), "footnote": (110, 70, 20),
               "page_header": (120, 120, 120), "page_footer": (120, 120, 120), "list_item": (0, 60, 130)}  # fmt: skip
    for u in conn.execute("SELECT * FROM units WHERE page_id=? ORDER BY seq", (page["page_id"],)):
        if not u["bbox"]:
            continue
        b = [v * k for v in json.loads(u["bbox"])]
        col = colours.get(u["kind"], (60, 60, 60))
        draw.rectangle(b, outline=col, width=5 if u["uncertain"] else 3)
        draw.text((b[0] + 4, max(0, b[1] - 34)), f"{u['seq']} {u['kind']}", fill=col, font_size=30)
        if cells and u["table_id"]:
            for c in conn.execute("SELECT bbox, uncertain FROM table_cells WHERE table_id=? AND bbox IS NOT NULL", (u["table_id"],)):
                cb = [v * k for v in json.loads(c["bbox"])]
                draw.rectangle(cb, outline=(230, 0, 0) if c["uncertain"] else (0, 170, 0), width=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    typer.echo(f"wrote {out}")


@app.command("stats")
def stats_cmd(document_id: str) -> None:
    """Counts re-read from the database for a document."""
    from .persist import summarize

    conn = db.connect()
    doc = conn.execute("SELECT status, status_reason, page_count, revision_id FROM documents WHERE document_id=?", (document_id,)).fetchone()
    if doc is None:
        typer.echo("no such document", err=True)
        raise typer.Exit(1)
    res = summarize(conn, document_id)
    out = res.as_dict()
    out["status"] = doc["status"]
    out["message"] = doc["status_reason"]
    out["failures_by_code"] = {
        r[0]: r[1]
        for r in conn.execute("SELECT code, COUNT(*) FROM failures WHERE document_id=? AND stage='extract' GROUP BY code", (document_id,))
    }
    out["rotated_pages"] = [
        r[0] for r in conn.execute("SELECT page_no FROM pages WHERE document_id=? AND content_rotation != 0 ORDER BY page_no", (document_id,))
    ]
    out.pop("llm", None)
    typer.echo(json.dumps(out, indent=2, ensure_ascii=False))
