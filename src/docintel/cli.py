"""`docintel` command line. Each package owns a Typer sub-app in its own `cli.py`; this file only
mounts them, so a missing optional component never breaks the others."""

from __future__ import annotations

import importlib

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Email-to-answer document intelligence.")

# (module, attribute, mount name or None to merge commands at top level)
_SUBAPPS = [
    ("docintel.pipeline", "app", None),
    ("docintel.intake.cli", "app", "intake"),
    ("docintel.security.cli", "app", "scan"),
    ("docintel.extract.cli", "app", "extract"),
    ("docintel.chunking.cli", "app", "chunk"),
    ("docintel.index.cli", "app", "index"),
    ("docintel.answer.cli", "app", "answer"),
    ("docintel.evaluation.cli", "app", "eval"),
    ("docintel.web.cli", "app", "web"),
]

for _module, _attr, _name in _SUBAPPS:
    try:
        _sub = getattr(importlib.import_module(_module), _attr)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("docintel"):
            continue  # component not built yet
        raise
    if _name is None:
        app.add_typer(_sub)
    else:
        app.add_typer(_sub, name=_name)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
