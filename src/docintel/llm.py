"""LLM provider abstraction (used by extraction for a second visual reading, later by answering).

Providers
---------
`anthropic`   Anthropic Messages API through the official SDK (needs credentials).
`claude_cli`  The local `claude` CLI in headless mode. It is started with its system prompt replaced,
              no tools, no MCP servers, no settings and no session persistence, from a neutral working
              directory, so a call costs roughly the image + prompt tokens only.
`none`        `get_llm()` returns None; callers must report "LLM unavailable", never fake output.

Every completed call is cached on disk under `settings.cache_dir / "llm"`, keyed by
sha256(provider, model, system, prompt, image hashes, schema), so re-runs are free and deterministic.
Bypass with `use_cache=False` or `DOCINTEL_LLM_CACHE=0` (the fresh answer still refreshes the cache).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import get_settings

DEFAULT_MODEL = "claude-opus-5-5"
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """The provider could not produce a usable answer."""


class LLMOutputError(LLMError):
    """The provider answered, but not with JSON that satisfies the requested schema."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    data: Any
    usage: dict[str, Any]
    provider: str
    model: str
    duration_ms: int
    cached: bool = False


@dataclass
class UsageLedger:
    """Running totals for one LLM instance (thread-safe)."""

    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, result: LLMResult) -> None:
        with self._lock:
            if result.cached:
                self.cache_hits += 1
                return
            self.calls += 1
            self.input_tokens += int(result.usage.get("input_tokens_total", 0) or 0)
            self.output_tokens += int(result.usage.get("output_tokens", 0) or 0)
            self.cost_usd += float(result.usage.get("cost_usd", 0.0) or 0.0)
            self.duration_ms += result.duration_ms

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 4),
            "duration_ms": self.duration_ms,
        }


def _image_bytes(image: bytes | Path) -> bytes:
    return image if isinstance(image, bytes | bytearray) else Path(image).read_bytes()


def _media_type(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise LLMError("unsupported image type for LLM input (need PNG, JPEG, GIF or WebP)")


def cache_key(
    provider: str, model: str, system: str, prompt: str, images: Sequence[bytes], json_schema: dict | None
) -> str:
    h = hashlib.sha256()
    for part in (
        provider,
        model,
        system,
        prompt,
        *[hashlib.sha256(i).hexdigest() for i in images],
        json.dumps(json_schema, sort_keys=True) if json_schema is not None else "",
    ):
        h.update(part.encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def parse_json_output(text: str) -> Any:
    """Parse a JSON answer, tolerating a Markdown code fence around it."""
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    try:
        return json.loads(s)
    except json.JSONDecodeError as exc:
        raise LLMOutputError(f"LLM output is not valid JSON: {exc}") from exc


def validate_json(data: Any, schema: dict) -> None:
    import jsonschema

    try:
        jsonschema.validate(data, schema)
    except jsonschema.ValidationError as exc:
        path = "/".join(str(p) for p in exc.absolute_path)
        raise LLMOutputError(f"LLM output does not match the schema at '{path}': {exc.message}") from exc


class LLM:
    """Base class: caching, validation and one retry. Subclasses implement `_call`."""

    provider = "base"

    def __init__(self, default_model: str | None = None, cache_dir: Path | None = None) -> None:
        settings = get_settings()
        self.default_model = default_model or settings.llm_model or DEFAULT_MODEL
        self.cache_dir = Path(cache_dir) if cache_dir else settings.cache_dir / "llm"
        self.usage = UsageLedger()

    # -- provider hook -------------------------------------------------------------------------
    def _call(
        self, *, system: str, prompt: str, images: list[bytes], json_schema: dict | None, max_tokens: int, model: str
    ) -> tuple[str, Any, dict[str, Any]]:
        """Return (text, structured data or None, usage)."""
        raise NotImplementedError

    # -- public API ----------------------------------------------------------------------------
    def complete(
        self,
        *,
        system: str,
        prompt: str,
        images: Sequence[bytes | Path] = (),
        json_schema: dict | None = None,
        max_tokens: int = 8000,
        model: str | None = None,
        use_cache: bool = True,
    ) -> LLMResult:
        model = model or self.default_model
        imgs = [_image_bytes(i) for i in images]
        key = cache_key(self.provider, model, system, prompt, imgs, json_schema)
        path = self.cache_dir / key[:2] / f"{key}.json"
        read_cache = use_cache and os.environ.get("DOCINTEL_LLM_CACHE", "1") != "0"
        if read_cache and path.exists():
            try:
                c = json.loads(path.read_text(encoding="utf-8"))
                result = LLMResult(c["text"], c["data"], c["usage"], c["provider"], c["model"], c["duration_ms"], True)
                self.usage.add(result)
                return result
            except (OSError, ValueError, KeyError):
                pass  # unreadable cache entry: fall through and call the provider

        last: LLMOutputError | None = None
        for _attempt in range(2):  # one retry on output that is not valid for the schema
            t0 = time.monotonic()
            text, data, usage = self._call(
                system=system, prompt=prompt, images=imgs, json_schema=json_schema, max_tokens=max_tokens, model=model
            )
            duration = int((time.monotonic() - t0) * 1000)
            try:
                if json_schema is not None:
                    if data is None:
                        data = parse_json_output(text)
                    validate_json(data, json_schema)
                else:
                    data = None
            except LLMOutputError as exc:
                last = exc
                self.usage.add(LLMResult(text, None, usage, self.provider, model, duration))
                continue
            result = LLMResult(text, data, usage, self.provider, model, duration)
            self.usage.add(result)
            self._write_cache(path, result)
            return result
        raise LLMOutputError(f"{self.provider}/{model}: invalid structured output after one retry: {last}")

    def _write_cache(self, path: Path, r: LLMResult) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "text": r.text,
            "data": r.data,
            "usage": r.usage,
            "provider": r.provider,
            "model": r.model,
            "duration_ms": r.duration_ms,
        }
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp, path)


class AnthropicLLM(LLM):
    """Anthropic Messages API. Structured output uses `output_config.format` (JSON schema); a
    policy refusal is routed by the server-side fallback and otherwise raised, never returned as text."""

    provider = "anthropic"

    def __init__(self, default_model: str | None = None, cache_dir: Path | None = None) -> None:
        super().__init__(default_model, cache_dir)
        import anthropic

        self._anthropic = anthropic
        self._client = anthropic.Anthropic()

    def _call(self, *, system, prompt, images, json_schema, max_tokens, model):
        anthropic = self._anthropic
        content: list[dict[str, Any]] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": _media_type(img),
                    "data": base64.standard_b64encode(img).decode("ascii"),
                },
            }
            for img in images
        ]
        content.append({"type": "text", "text": prompt})
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "betas": [_FALLBACK_BETA],
            "fallbacks": "default",
        }
        if json_schema is not None:
            kwargs["output_config"] = {"format": {"type": "json_schema", "schema": json_schema}}
        try:
            with self._client.beta.messages.stream(**kwargs) as stream:
                message = stream.get_final_message()
        except anthropic.RateLimitError as exc:
            raise LLMError(f"anthropic: rate limited after retries: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"anthropic: API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"anthropic: connection error: {exc}") from exc
        if message.stop_reason == "refusal":
            raise LLMError("anthropic: the request was refused")
        if message.stop_reason == "max_tokens":
            raise LLMError(f"anthropic: output truncated at max_tokens={max_tokens}")
        text = "".join(b.text for b in message.content if b.type == "text")
        u = message.usage
        cache_create = getattr(u, "cache_creation_input_tokens", 0) or 0
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        usage = {
            "input_tokens": u.input_tokens,
            "cache_creation_input_tokens": cache_create,
            "cache_read_input_tokens": cache_read,
            "input_tokens_total": u.input_tokens + cache_create + cache_read,
            "output_tokens": u.output_tokens,
            "served_by": message.model,
        }
        return text, None, usage


_CLI_SLOTS = threading.BoundedSemaphore(int(os.environ.get("DOCINTEL_LLM_CONCURRENCY", "8")))


class ClaudeCliLLM(LLM):
    """Headless `claude -p`. Images go in as base64 content blocks on stdin (stream-json input)."""

    provider = "claude_cli"

    def __init__(
        self, default_model: str | None = None, cache_dir: Path | None = None, *, executable: str | None = None
    ) -> None:
        super().__init__(default_model, cache_dir)
        self.executable = executable or shutil.which("claude") or "claude"
        self.timeout_s = int(os.environ.get("DOCINTEL_LLM_TIMEOUT", "600"))

    def _command(self, *, system: str, json_schema: dict | None, model: str) -> list[str]:
        cmd = [
            self.executable,
            "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
            "--system-prompt", system,          # replaces the default (large) system prompt
            "--tools", "",                      # no built-in tools
            "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}',  # no MCP servers
            "--setting-sources", "",            # no user/project/local settings, hooks or CLAUDE.md
            "--disable-slash-commands",
            "--no-session-persistence",
            "--model", model,
        ]  # fmt: skip
        if json_schema is not None:
            cmd += ["--json-schema", json.dumps(json_schema)]
        return cmd

    def _call(self, *, system, prompt, images, json_schema, max_tokens, model):
        content: list[dict[str, Any]] = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": _media_type(img),
                    "data": base64.standard_b64encode(img).decode("ascii"),
                },
            }
            for img in images
        ]
        content.append({"type": "text", "text": prompt})
        stdin = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
        env = dict(os.environ)
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_tokens)
        env.pop("CLAUDECODE", None)
        with _CLI_SLOTS, tempfile.TemporaryDirectory(prefix="docintel-llm-") as neutral_cwd:
            try:
                proc = subprocess.run(
                    self._command(system=system, json_schema=json_schema, model=model),
                    input=stdin,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    cwd=neutral_cwd,
                    env=env,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise LLMError(f"claude CLI timed out after {self.timeout_s}s") from exc
            except OSError as exc:
                raise LLMError(f"claude CLI could not be started: {exc}") from exc
        result: dict[str, Any] | None = None
        for line in proc.stdout.splitlines():
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get("type") == "result":
                result = obj
        if result is None:
            raise LLMError(f"claude CLI returned no result (exit {proc.returncode}): {proc.stderr.strip()[:400]}")
        if result.get("is_error") or result.get("subtype") != "success":
            raise LLMError(f"claude CLI error ({result.get('subtype')}): {str(result.get('result'))[:400]}")
        u = result.get("usage") or {}
        cache_create = int(u.get("cache_creation_input_tokens", 0) or 0)
        cache_read = int(u.get("cache_read_input_tokens", 0) or 0)
        usage = {
            "input_tokens": int(u.get("input_tokens", 0) or 0),
            "cache_creation_input_tokens": cache_create,
            "cache_read_input_tokens": cache_read,
            "input_tokens_total": int(u.get("input_tokens", 0) or 0) + cache_create + cache_read,
            "output_tokens": int(u.get("output_tokens", 0) or 0),
            "cost_usd": float(result.get("total_cost_usd", 0.0) or 0.0),
            "duration_api_ms": result.get("duration_api_ms"),
            "num_turns": result.get("num_turns"),
        }
        text = result.get("result") or ""
        data = result.get("structured_output") if json_schema is not None else None
        return text, data, usage


def get_llm() -> LLM | None:
    """Pick a provider from settings.llm_provider. 'auto' = Anthropic API if ANTHROPIC_API_KEY is
    set, else the local `claude` CLI if it is on PATH, else None."""
    provider = get_settings().llm_provider.strip().lower()
    if provider == "none":
        return None
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "claude_cli":
        return ClaudeCliLLM() if shutil.which("claude") else None
    if provider != "auto":
        raise LLMError(f"unknown DOCINTEL_LLM_PROVIDER '{provider}' (use auto | anthropic | claude_cli | none)")
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicLLM()
    if shutil.which("claude"):
        return ClaudeCliLLM()
    return None
