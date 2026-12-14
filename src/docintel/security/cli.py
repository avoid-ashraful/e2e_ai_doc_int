"""`docintel scan ...`"""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table

from .. import db
from .clamav import ScannerConfig, probe, update_database
from .scan import scan_document

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Malware scanning (ClamAV).")
console = Console() if Console().is_terminal else Console(width=200)


@app.command("update-db")
def update_db() -> None:
    """Download or refresh ClamAV signatures into the project-local database directory."""
    console.print("Running freshclam with a project-local configuration (first download is ~300 MB) ...")
    res = update_database()
    if res.get("output"):
        console.print(res["output"], markup=False, highlight=False)
    console.print(f"config        : {res.get('config')}")
    console.print(f"database dir  : {res.get('db_dir')}")
    for f in res.get("db_files") or []:
        console.print(f"  {f['name']}  {f['size']:,} bytes")
    console.print(f"engine        : ClamAV {res.get('engine_version')}")
    console.print(f"signature db  : {res.get('signature_db')}")
    if not res["ok"]:
        console.print(f"[red]FAILED[/red]: {res.get('error') or res.get('problem') or 'freshclam exit ' + str(res.get('exit_code'))}")
        raise typer.Exit(1)
    console.print("[green]signature database ready[/green]")


@app.command("info")
def info() -> None:
    """Show the scanner, signature database and limits that would be used."""
    cfg = ScannerConfig.from_settings()
    i = probe(cfg)
    console.print_json(json.dumps({
        "binary": cfg.binary, "available": i.available, "problem": i.problem, "engine_version": i.engine_version,
        "signature_db": i.signature_db, "db_dir": str(cfg.db_dir), "db_files": i.db_files, "limits": cfg.limits(),
    }))  # fmt: skip
    if not i.available:
        raise typer.Exit(1)


@app.command("doc")
def scan_doc(document_id: str, show_detail: bool = typer.Option(False, "--detail", help="Print the stored scan detail JSON.")) -> None:
    """Scan one stored attachment and record the result."""
    conn = db.connect()
    try:
        res = scan_document(conn, document_id)
    except KeyError as exc:
        console.print(f"[red]{exc.args[0]}[/red]")
        raise typer.Exit(1) from exc
    colour = "green" if res.result == "clean" else "red"
    console.print(f"document      : {res.document_id}")
    console.print(f"sha256 scanned: {res.sha256}  ({res.size_bytes:,} bytes)")
    console.print(f"scanner       : {res.scanner} {res.scanner_version}, signatures {res.signature_db}")
    console.print(f"result        : [{colour}]{res.result}[/{colour}]" + (f"  ({res.signature_name})" if res.signature_name else ""))
    console.print(f"document state: {res.status}")
    if res.reason:
        console.print(f"reason        : {res.reason}", markup=False)
    console.print(f"scan row      : scan_id {res.scan_id}, {res.duration_ms} ms")
    if show_detail:
        row = conn.execute("SELECT detail, limits_json FROM scans WHERE scan_id = ?", (res.scan_id,)).fetchone()
        console.print_json(row["detail"])
        console.print_json(row["limits_json"])
    raise typer.Exit(0 if res.result == "clean" else 2)


@app.command("selftest")
def selftest(keep: bool = typer.Option(False, "--keep", help="Keep the throwaway data directory.")) -> None:
    """Negative and positive controls with the real scanner, in a throwaway data directory."""
    from .selftest import run_selftest

    console.print("Running security controls in a throwaway data directory (real ClamAV, no live malware) ...")
    out = run_selftest(keep=keep)
    s = out["scanner"]
    console.print(f"scanner: {s['binary']}  ClamAV {s['engine']}  signatures {s['signature_db']}"
                  + (f"  [red]PROBLEM: {s['problem']}[/red]" if s["problem"] else ""))  # fmt: skip
    table = Table(title="Security gate: expected vs actual", show_lines=True)
    for col in ("control", "expected scan / document", "actual scan / document", "pass", "evidence"):
        table.add_column(col, overflow="fold")
    for c in out["cases"]:
        table.add_row(
            c.name,
            f"{c.expected_result} / {c.expected_status}",
            f"{c.actual_result} / {c.actual_status}",
            "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]",
            c.note,
        )
    console.print(table)
    console.print(
        f"documents: {out['documents_total']}  admitted: {out['documents_admitted']} (expected exactly 1, the clean "
        f"control)  scan rows written: {out['scan_rows']}"
    )
    console.print(f"throwaway data dir: {out['data_dir']} ({'kept' if out['kept'] else 'removed'})")
    if not out["ok"]:
        console.print("[red]SELFTEST FAILED[/red]")
        raise typer.Exit(1)
    console.print("[green]SELFTEST PASSED[/green]")
