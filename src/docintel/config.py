"""Runtime settings. Everything is overridable by environment variable so tests and negative
controls can run against throwaway data directories."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PIPELINE_VERSION = "0.1.0"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    db_path: Path
    render_dpi: int
    embed_model: str
    llm_provider: str  # auto | anthropic | claude_cli | none
    llm_model: str
    clamav_db_dir: Path
    max_scan_bytes: int

    @property
    def pages_dir(self) -> Path:
        return self.data_dir / "pages"

    @property
    def quarantine_dir(self) -> Path:
        return self.data_dir / "quarantine"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"


def get_settings() -> Settings:
    data_dir = Path(os.environ.get("DOCINTEL_DATA_DIR", _project_root() / "data")).resolve()
    return Settings(
        data_dir=data_dir,
        db_path=Path(os.environ.get("DOCINTEL_DB", data_dir / "docintel.sqlite3")).resolve(),
        render_dpi=int(os.environ.get("DOCINTEL_RENDER_DPI", "300")),
        embed_model=os.environ.get("DOCINTEL_EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        llm_provider=os.environ.get("DOCINTEL_LLM_PROVIDER", "auto"),
        llm_model=os.environ.get("DOCINTEL_LLM_MODEL", ""),
        clamav_db_dir=Path(os.environ.get("DOCINTEL_CLAMAV_DB", data_dir / "clamav-db")).resolve(),
        max_scan_bytes=int(os.environ.get("DOCINTEL_MAX_SCAN_BYTES", str(500 * 1024 * 1024))),
    )
