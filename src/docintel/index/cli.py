"""`docintel index ...` - build, reconcile and query the index. Each command is a fresh process
reading the on-disk database, which is the "after restart" evidence."""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .. import db
from ..config import get_settings
from .indexer import census, index_source
from .retrieval import build_match_query, find_cells, retrieve

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Lexical + semantic index and retrieval.")
_probe = Console()
console = _probe if _probe.is_terminal else Console(width=200)

_LISTS = ("missing_fts", "duplicate_fts", "stale_fts", "missing_vectors", "stale_vectors", "model_mismatch_vectors",
          "malformed_vectors_mismatch", "orphan_fts", "orphan_vectors")  # fmt: skip


def _print_census(report: dict) -> None:
    t = Table(title=f"Index census for {report['source_id']} (model {report['model']})", title_justify="left")
    t.add_column("population")
    t.add_column("count", justify="right")
    for key in ("chunks", "eligible", "ineligible", "fts_entries", "vector_entries", "eligible_fts_entries",
                "eligible_vector_entries"):  # fmt: skip
        t.add_row(key, str(report[key]))
    for key in _LISTS:
        value = report[key]
        t.add_row(key, f"[red]{len(value)}[/red]  e.g. {value[0]}" if value else "0")
    console.print(t)
    console.print("census: " + ("[green]ok[/green]" if report["ok"] else "[red]NOT CLEAN[/red]"))
    for p in report["problems"]:
        console.print(f"  - {p}", markup=False)


@app.command("build")
def build_cmd(
    source_id: str,
    force: bool = typer.Option(False, "--force", help="Rewrite every FTS row and recompute every vector."),
) -> None:
    """Index every chunk of a source (incremental), then print the census."""
    conn = db.connect()
    console.print(f"database: {get_settings().db_path}")
    result = index_source(conn, source_id, force=force)
    console.print(
        f"index {source_id}: [bold]{result.status}[/bold]  model {result.model} (dim {result.dim})"
        f"  fts written {result.fts_written} / unchanged {result.fts_unchanged}"
        f"  vectors embedded {result.embedded} / unchanged {result.vectors_unchanged}"
        f"  windows {result.windows_embedded}  removed fts {result.removed_fts} vectors {result.removed_vectors}"
    )
    for e in result.errors:
        console.print(f"  error: {e}", markup=False)
    _print_census(result.census)
    raise typer.Exit(0 if result.ok else 1)


@app.command("census")
def census_cmd(source_id: str, as_json: bool = typer.Option(False, "--json", help="Print the census as JSON.")) -> None:
    """Reconcile stored chunk ids against FTS ids and vector ids (re-read now)."""
    conn = db.connect()
    report = census(conn, source_id)
    if as_json:
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        console.print(f"database: {get_settings().db_path}")
        _print_census(report)
    raise typer.Exit(0 if report["ok"] else 1)


@app.command("search")
def search_cmd(
    query: str,
    source: str | None = typer.Option(None, "--source", help="Source id; omit to search every source."),
    k: int = typer.Option(8, "-k", help="Number of ranked hits."),
    kind: list[str] | None = typer.Option(None, "--kind", help="Only these chunk kinds (repeatable)."),  # noqa: B008
    page_from: int | None = typer.Option(None, "--page-from"),
    page_to: int | None = typer.Option(None, "--page-to"),
    email: bool = typer.Option(False, "--email", help="Always include the email-message chunks."),
    neighbours: bool = typer.Option(False, "--neighbours", help="Also include neighbouring parts of a split section."),
    mode: str = typer.Option("hybrid", "--mode", help="hybrid | lexical | semantic"),
    chars: int = typer.Option(220, "--chars", help="Characters of text to show per result."),
    as_json: bool = typer.Option(False, "--json", help="Print full Evidence objects as JSON."),
) -> None:
    """Hybrid retrieval from the persisted index; prints ranked evidence with pages and scores."""
    conn = db.connect()
    results = retrieve(conn, query, source_id=source, k=k, kinds=kind or None, page_from=page_from, page_to=page_to,
                       include_email=email, expand_neighbours=neighbours, mode=mode)  # fmt: skip
    if as_json:
        typer.echo(json.dumps([e.to_dict() for e in results], indent=2, ensure_ascii=False))
        return
    console.print(f"database: {get_settings().db_path}")
    console.print(f"query: {query}", markup=False, highlight=False)
    console.print(f"fts match: {build_match_query(query)}", markup=False, highlight=False)
    t = Table(show_lines=True)
    for col in ("#", "origin", "fused", "bm25 (rank)", "cosine (rank)", "kind", "pages", "chunk / section", "text"):
        t.add_column(col, overflow="fold")
    fmt = lambda v, n: "-" if v is None else f"{v:.{n}f}"
    for e in results:
        s = e.scores
        pages = "-" if e.page_start is None else (str(e.page_start) if e.page_start == e.page_end else f"{e.page_start}-{e.page_end}")
        if e.kind == "email_message":
            m = e.meta.get("email") or {}
            where = f"email message {m.get('seq')} of {m.get('of')}{' (latest)' if m.get('is_latest') else ''}, sent {m.get('sent_utc')}"
        else:
            where = " > ".join(e.section_path[-2:]) or "-"
            if e.meta.get("table_title"):
                where += f"\ntable: {e.meta['table_title']}"
        text = " ".join(e.text.split())
        t.add_row(
            str(e.rank or ""), e.origin, fmt(s.get("fused"), 4),
            f"{fmt(s.get('bm25'), 2)} ({s.get('bm25_rank') or '-'})", f"{fmt(s.get('vector'), 3)} ({s.get('vector_rank') or '-'})",
            e.kind, pages, Text(f"{e.chunk_id}\n{where}"), Text(text[:chars] + ("…" if len(text) > chars else "")),
        )  # fmt: skip
    console.print(t)
    if results and results[0].scores.get("semantic") not in ("ok", "not used"):
        console.print(f"semantic ranking {results[0].scores.get('semantic')}", markup=False)
    if not results:
        console.print("no results")


@app.command("cells")
def cells_cmd(
    row: list[str] = typer.Option(None, "--row", help="Term that must occur in the row label (repeatable)."),  # noqa: B008
    col: list[str] = typer.Option(None, "--col", help="Term that must occur in the column label (repeatable)."),  # noqa: B008
    source: str | None = typer.Option(None, "--source", help="Source id (default: the only source in the database)."),
    page: int | None = typer.Option(None, "--page"),
    limit: int = typer.Option(50, "--limit"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Exact table-cell lookup by row and column header terms."""
    conn = db.connect()
    if source is None:
        ids_ = [r[0] for r in conn.execute("SELECT source_id FROM sources ORDER BY received_at")]
        if len(ids_) != 1:
            console.print(f"[red]--source is required: the database holds {len(ids_)} sources[/red]")
            raise typer.Exit(64)
        source = ids_[0]
    if not row and not col:
        console.print("[red]give --row and/or --col[/red]")
        raise typer.Exit(64)
    cells = find_cells(conn, source, row_terms=row or None, col_terms=col or None, page=page, limit=limit)
    if as_json:
        typer.echo(json.dumps(cells, indent=2, ensure_ascii=False))
        return
    console.print(f"database: {get_settings().db_path}   source: {source}")
    t = Table(show_lines=False)
    for col_name in ("page", "table title (scale)", "row label", "column label", "text", "numeric", "uncertain", "cell_id", "chunk_id"):
        t.add_column(col_name, overflow="fold")
    for c in cells:
        title = (c["table_title"] or "-") + (f" ({c['unit_scale']})" if c["unit_scale"] else "")
        t.add_row(str(c["page"]), Text(title), Text(c["row_label"] or ""), Text(c["col_label"] or ""), Text(c["text"]),
                  c["numeric_value"] or "",
                  "yes" if c["uncertain"] else "", c["cell_id"], c["chunk_id"] or "-")  # fmt: skip
    console.print(t)
    console.print(f"{len(cells)} cell(s)")
