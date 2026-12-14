"""`docintel intake ...`"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from .. import db
from ..config import get_settings
from .store import export_original, ingest_eml, source_counts, verify_readback

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Email intake (EML file or local SMTP mailbox).")
console = Console() if Console().is_terminal else Console(width=200)


def _print_readback(rb: dict) -> None:
    t = Table(title="Original-byte readback (fresh read-only connection, re-hashed now)", title_justify="left")
    for col in ("object", "recorded sha256", "re-read sha256", "recorded size", "re-read size", "match", "MIME part re-parse"):
        t.add_column(col, overflow="fold")
    s = rb.get("source")
    if s:
        t.add_row("email (raw message)", s["recorded_sha256"], s["readback_sha256"], f"{s['recorded_size']:,}",
                  f"{s['readback_size']:,}", "[green]yes[/]" if s["match"] else "[red]NO[/]", "-")  # fmt: skip
    for d in rb.get("documents", []):
        t.add_row(f"{d['filename']} ({d['document_id']}, part {d['part_index']})", d["recorded_sha256"],
                  d["readback_sha256"], f"{d['recorded_size']:,}", f"{d['readback_size']:,}",
                  "[green]yes[/]" if d["match"] else "[red]NO[/]",
                  "-" if "mime_part_match" not in d else ("[green]same bytes[/]" if d["mime_part_match"] else "[red]DIFFERENT[/]"))  # fmt: skip
    console.print(t)
    console.print("rows: " + ", ".join(f"{k}={v}" for k, v in rb["counts"].items()), highlight=False)
    if rb["ok"]:
        console.print("[green]readback verified[/green]")
    else:
        for m in rb["mismatches"]:
            console.print(f"[red]MISMATCH[/red]: {m}", highlight=False)


@app.command("eml")
def eml(path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)]) -> None:
    """Store one .eml file (intake only; use `docintel run` for the whole chain)."""
    conn = db.connect()
    raw = path.read_bytes()
    try:
        res = ingest_eml(conn, raw, channel="eml_file")
    except Exception as exc:
        console.print(f"[red]intake failed - nothing was stored[/red]: {type(exc).__name__}: {exc}", highlight=False)
        raise typer.Exit(1) from exc
    console.print(f"source_id  : {res.source_id}")
    console.print(f"eml sha256 : {res.sha256}  ({res.size_bytes:,} bytes)")
    console.print(f"duplicate  : {'yes - no new rows, delivery_count is now ' + str(res.delivery_count) if res.duplicate else 'no'}")
    console.print(f"messages   : {res.message_count}   attachments: {len(res.document_ids)}")
    _print_readback(verify_readback(conn, res.source_id))


@app.command("show")
def show(source_id: str, body: bool = typer.Option(False, "--body", help="Print each message body.")) -> None:
    """Show the stored email, its conversation and its attachments."""
    from ..pipeline import print_report

    conn = db.connect()
    print_report(conn, source_id, out=console)
    if body:
        for m in conn.execute(
            "SELECT m.* FROM email_messages m JOIN emails e USING (email_id) WHERE e.source_id = ? ORDER BY seq",
            (source_id,),
        ):
            console.rule(f"message {m['seq']}{' (latest)' if m['is_latest'] else ''}  {m['sender']}  {m['sent_raw']}")
            console.print(m["body"], markup=False, highlight=False)


@app.command("readback")
def readback(source_id: str, as_json: bool = typer.Option(False, "--json")) -> None:
    """Re-read the stored originals from the database, re-hash and compare."""
    conn = db.connect()
    rb = verify_readback(conn, source_id)
    if as_json:
        typer.echo(json.dumps(rb, indent=2))
    else:
        _print_readback(rb)
    raise typer.Exit(0 if rb["ok"] else 1)


@app.command("export")
def export(
    source_id: str,
    out_dir: Annotated[Path, typer.Option("--out", help="Target directory.")] = Path("data/export"),
) -> None:
    """Write the stored email and attachments back to disk and hash the written files."""
    conn = db.connect()
    try:
        res = export_original(conn, source_id, out_dir)
    except KeyError as exc:
        console.print(f"[red]{exc.args[0]}[/red]")
        raise typer.Exit(1) from exc
    for f in res["files"]:
        console.print(f"{f['kind']:10s} {f['path']}\n           {f['size']:,} bytes  sha256 {f['file_sha256']}  "
                      f"{'[green]matches recorded hash[/]' if f['match'] else '[red]DOES NOT MATCH[/]'}", highlight=False)  # fmt: skip
    raise typer.Exit(0 if res["ok"] else 1)


@app.command("smtp")
def smtp(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8025, "--port"),
    max_mb: int = typer.Option(200, "--max-mb", help="Largest message accepted, in MiB."),
    stop_after: str | None = typer.Option(None, "--stop-after", help="Stop each run after this stage."),
    once: bool = typer.Option(False, "--once", help="Exit after the first message has been processed."),
) -> None:
    """Listen for incoming mail and run the pipeline on every message received."""
    from ..pipeline import STAGES, print_report
    from .smtp import PipelineHandler, start_server

    if stop_after is not None and stop_after not in STAGES:
        console.print(f"[red]--stop-after must be one of: {', '.join(STAGES)}[/red]")
        raise typer.Exit(64)

    def on_event(kind: str, payload: object) -> None:
        if kind == "received":
            p = payload  # type: ignore[assignment]
            console.print(f"received {p['size']:,} bytes from {p['peer']}  sha256 (as received) {p['sha256']}", highlight=False)  # type: ignore[index]
        elif kind == "stored":
            console.print(f"stored durably: {payload.source_id} duplicate={payload.duplicate} - replying 250", highlight=False)  # type: ignore[attr-defined]
        elif kind == "processed":
            conn = db.connect()
            print_report(conn, payload.source_id, payload.run_id, out=console)  # type: ignore[attr-defined]
            conn.close()
        elif kind == "rejected":
            console.print(f"[red]message rejected, nothing stored[/red]: {payload}", highlight=False)
        else:
            console.print(f"[red]error[/red]: {payload!r}", highlight=False)

    handler = PipelineHandler(stop_after=stop_after, on_event=on_event)
    controller = start_server(handler, host, port, max_bytes=max_mb * 1024 * 1024)
    console.print(f"SMTP mailbox listening on {host}:{port} (max message {max_mb} MiB, database {get_settings().db_path})")
    console.print("local, unauthenticated, plain-text listener for controlled delivery - not an internet-facing MX")
    try:
        while not (once and handler.processed.is_set()):
            time.sleep(0.2)
    except KeyboardInterrupt:
        console.print("stopping")
    finally:
        controller.stop()
        handler.worker.shutdown(wait=True)


@app.command("send")
def send(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8025, "--port"),
    mail_from: str | None = typer.Option(None, "--from"),
    rcpt_to: Annotated[list[str] | None, typer.Option("--to")] = None,
) -> None:
    """Deliver an .eml file to the SMTP mailbox (smtplib), to demonstrate the round trip."""
    from .smtp import send_file

    try:
        res = send_file(path, host, port, mail_from, rcpt_to)
    except OSError as exc:
        console.print(f"[red]delivery failed[/red]: {type(exc).__name__}: {exc}", highlight=False)
        raise typer.Exit(1) from exc
    console.print(f"sent       : {path} ({res['file_size']:,} bytes) from {res['mail_from']} to {', '.join(res['rcpt_to'])}", highlight=False)
    console.print(f"file sha256: {res['file_sha256']}", highlight=False)
    console.print(f"server said: {res['code']} {res['reply']}", highlight=False)
    if res["code"] != 250:
        raise typer.Exit(1)
    if res["line_endings_converted"]:
        console.print(
            f"note       : the file has bare LF/CR line endings; SMTP requires CRLF, so {res['wire_size']:,} bytes were "
            f"put on the wire (sha256 {res['wire_sha256']})", highlight=False)  # fmt: skip
    if res["server_sha256"] is None:
        console.print("the server did not report the hash of what it received - byte identity is unknown")
    elif res["server_sha256"] == res["file_sha256"]:
        console.print("[green]the server received exactly the bytes of the file (same sha256)[/green]")
    else:
        console.print(
            "[yellow]the bytes stored by the server differ from the file[/yellow] (SMTP transport rewrote line "
            "endings); the stored source and its sha256 are of the bytes as received. Compare the attachment sha256, "
            "which is computed from the decoded MIME part and does not depend on transport line endings."
        )


@app.command("counts")
def counts(source_id: str) -> None:
    """Row counts per table for one source."""
    conn = db.connect()
    for k, v in source_counts(conn, source_id).items():
        console.print(f"{k:16s} {v:,}", highlight=False)
