"""`docintel chunk ...` - build and inspect chunks. Everything printed is read from the database."""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .. import db
from ..config import get_settings
from .chunker import chunk_source, verify_chunks

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Structure-driven chunking.")
_probe = Console()
console = _probe if _probe.is_terminal else Console(width=200)


@app.command("source")
def source_cmd(source_id: str) -> None:
    """Chunk (or re-chunk) every unit of a source, then verify the stored rows."""
    conn = db.connect()
    console.print(f"database: {get_settings().db_path}")
    result = chunk_source(conn, source_id)
    console.print(
        f"chunk {source_id}: [bold]{result.status}[/bold]  units {result.units}  chunks {result.chunks}"
        f"  primary links {result.primary_links}  context links {result.context_links}"
    )
    console.print(f"  by kind: {result.by_kind}  eligible {result.eligible}  ineligible {result.ineligible}")
    console.print(
        f"  created {result.created}  changed {result.changed}  unchanged {result.unchanged}  removed {result.removed}"
    )
    for p in result.problems:
        console.print(f"  [red]problem[/red]: {p}", markup=True)
    raise typer.Exit(0 if result.ok else 1)


@app.command("stats")
def stats_cmd(
    source_id: str, as_json: bool = typer.Option(False, "--json", help="Print the verification as JSON.")
) -> None:
    """Counts and invariants for the stored chunks of a source (re-read now)."""
    conn = db.connect()
    check = verify_chunks(conn, source_id)
    if as_json:
        typer.echo(json.dumps(check, indent=2, ensure_ascii=False))
        raise typer.Exit(0 if check["ok"] else 1)
    console.print(f"database: {get_settings().db_path}")
    t = Table(title=f"Chunks of {source_id}", title_justify="left")
    for col in ("kind", "chunks", "eligible", "primary units", "chars min / median / max", "pages"):
        t.add_column(col)
    rows = conn.execute(
        "SELECT kind, COUNT(*) n, SUM(COALESCE(json_extract(meta_json, '$.eligible'), 1)) e, MIN(page_start) p0,"
        " MAX(page_end) p1 FROM chunks WHERE source_id = ? GROUP BY kind ORDER BY kind",
        (source_id,),
    ).fetchall()
    for r in rows:
        lengths = sorted(
            x[0] for x in conn.execute(
                "SELECT length(text) FROM chunks WHERE source_id = ? AND kind = ?", (source_id, r["kind"])
            )
        )  # fmt: skip
        units = conn.execute(
            "SELECT COUNT(*) FROM chunk_units cu JOIN chunks c USING (chunk_id) WHERE c.source_id = ? AND c.kind = ?"
            " AND cu.role = 'primary'",
            (source_id, r["kind"]),
        ).fetchone()[0]
        pages = "-" if r["p0"] is None else f"{r['p0']}-{r['p1']}"
        t.add_row(r["kind"], str(r["n"]), str(r["e"]), str(units),
                  f"{lengths[0]} / {lengths[len(lengths) // 2]} / {lengths[-1]}", pages)  # fmt: skip
    console.print(t)
    console.print(
        f"units {check['units']}  chunks {check['chunks']}  primary links {check['primary_links']}"
        f"  context links {check['context_links']}  eligible {check['eligible']}  ineligible {check['ineligible']}"
    )
    console.print("invariants: " + ("[green]ok[/green]" if check["ok"] else "[red]FAILED[/red]"))
    for p in check["problems"]:
        console.print(f"  - {p}", markup=False)
    raise typer.Exit(0 if check["ok"] else 1)


@app.command("show")
def show_cmd(chunk_id: str) -> None:
    """One stored chunk: context, text, metadata and the units it owns."""
    conn = db.connect()
    c = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
    if c is None:
        console.print(f"[red]chunk {chunk_id} not found[/red]")
        raise typer.Exit(1)
    console.print(
        f"[bold]{c['chunk_id']}[/bold]  kind {c['kind']}  seq {c['seq']}  pages {c['page_start']}-{c['page_end']}"
        f"  revision {c['revision_id']}"
    )
    console.print(f"source {c['source_id']}  document {c['document_id']}  email {c['email_id']}", markup=False)
    console.print(f"table {c['table_id']}  logical table {c['logical_table_id']}", markup=False)
    console.print(f"prev {c['prev_chunk_id']}  next {c['next_chunk_id']}", markup=False)
    console.print(f"content_sha256 {c['content_sha256']}", markup=False)
    console.rule("context_text (not owned content)")
    console.print(c["context_text"] or "", markup=False, highlight=False)
    console.rule("text (owned content)")
    console.print(c["text"], markup=False, highlight=False)
    console.rule("units")
    t = Table()
    for col in ("role", "unit_id", "kind", "page", "bbox", "uncertain"):
        t.add_column(col, overflow="fold")
    for u in conn.execute(
        "SELECT cu.role, u.unit_id, u.kind, u.page_no, u.bbox, u.uncertain FROM chunk_units cu JOIN units u"
        " USING (unit_id) WHERE cu.chunk_id = ? ORDER BY cu.role DESC, u.page_no, u.seq",
        (chunk_id,),
    ):
        t.add_row(u["role"], u["unit_id"], u["kind"], str(u["page_no"] or "-"), Text(u["bbox"] or "-"),
                  "yes" if u["uncertain"] else "")  # fmt: skip
    console.print(t)
    console.rule("meta_json")
    console.print(json.dumps(db.unj(c["meta_json"], {}), indent=2, ensure_ascii=False), markup=False, highlight=False)
