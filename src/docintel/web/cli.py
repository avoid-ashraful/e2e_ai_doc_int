"""`docintel web ...` - serve the admin and answer screens (Django)."""

from __future__ import annotations

import os

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Web UI: admin and answer screens.")


@app.callback()
def _root() -> None:
    """Web UI: admin and answer screens."""


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Interface to bind. Keep 127.0.0.1 unless you mean to expose it."),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Start the web UI with Django's runserver (no autoreload, threaded)."""
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "docintel.web.settings")
    if host not in ("127.0.0.1", "localhost", "::1"):
        extra = os.environ.get("DOCINTEL_WEB_ALLOWED_HOSTS", "")
        os.environ["DOCINTEL_WEB_ALLOWED_HOSTS"] = ",".join(x for x in (extra, host) if x)
        typer.echo(f"warning: binding to {host}; the UI has no login and exposes stored email content.", err=True)
    import django
    from django.core.management import call_command

    from ..config import get_settings

    django.setup()
    s = get_settings()
    typer.echo(f"docintel web UI  http://{host}:{port}/   database: {s.db_path}")
    addr = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    call_command("runserver", addr, "--noreload")
