"""In-process registry of long-running jobs (pipeline runs, answering). Each job runs in its own
thread with its own database connection; the pages poll `/jobs/<id>`. A job is 'done' only when
its function returned; any exception is kept and shown as the error it was."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..db import utcnow

_MAX_JOBS = 200


@dataclass
class Job:
    job_id: str
    kind: str  # pipeline | answer | questions
    title: str
    source_id: str | None = None
    run_id: str | None = None
    state: str = "running"  # running | done | error
    started_at: str = field(default_factory=utcnow)
    finished_at: str | None = None
    t0: float = field(default_factory=time.monotonic)
    t1: float | None = None
    error: str | None = None
    trace: str | None = None
    note: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed_s(self) -> float:
        return round((self.t1 or time.monotonic()) - self.t0, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id, "kind": self.kind, "title": self.title, "source_id": self.source_id,
            "run_id": self.run_id, "state": self.state, "started_at": self.started_at,
            "finished_at": self.finished_at, "elapsed_s": self.elapsed_s, "error": self.error,
            "note": self.note, "result": self.result,
        }  # fmt: skip


class ComponentUnavailable(RuntimeError):
    """A pipeline component (another package) could not be imported."""


class JobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def start(self, kind: str, title: str, fn: Callable[[Job], Any], **fields: Any) -> Job:
        job = Job(job_id=uuid.uuid4().hex[:12], kind=kind, title=title, **fields)
        with self._lock:
            if len(self._jobs) >= _MAX_JOBS:
                for old in [j for j in self._jobs.values() if j.state != "running"][: _MAX_JOBS // 4]:
                    del self._jobs[old.job_id]
            self._jobs[job.job_id] = job

        def runner() -> None:
            state = "error"
            try:
                out = fn(job)
                if isinstance(out, dict):
                    job.result.update(out)
                state = "done"
            except ComponentUnavailable as exc:
                job.error = str(exc)
            except BaseException as exc:  # noqa: BLE001 - the job must record every failure
                job.error = f"{type(exc).__name__}: {exc}"
                job.trace = traceback.format_exc(limit=8)
            finally:
                job.t1 = time.monotonic()
                job.finished_at = utcnow()
                job.state = state  # last: a poller that sees a final state sees the complete job

        threading.Thread(target=runner, name=f"docintel-job-{job.job_id}", daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def recent(self, *, source_id: str | None = None, kinds: tuple[str, ...] = (), limit: int = 10) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        if source_id is not None:
            jobs = [j for j in jobs if j.source_id == source_id or source_id in j.params.get("source_ids", ())]
        if kinds:
            jobs = [j for j in jobs if j.kind in kinds]
        jobs.sort(key=lambda j: j.started_at, reverse=True)
        return jobs[:limit]

    def running(self, kind: str, source_id: str | None) -> Job | None:
        return next((j for j in self.recent(source_id=source_id, kinds=(kind,), limit=50) if j.state == "running"), None)
