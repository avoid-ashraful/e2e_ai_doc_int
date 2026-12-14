"""docintel.llm: caching, schema validation, retry, provider selection (no network, no CLI)."""

from __future__ import annotations

import json

import pytest

from docintel import llm as L

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer"],
    "properties": {"answer": {"type": "string"}},
}
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class FakeLLM(L.LLM):
    provider = "fake"

    def __init__(self, outputs, tmp_path):
        super().__init__(default_model="fake-1", cache_dir=tmp_path / "llm")
        self.outputs = list(outputs)
        self.seen: list[dict] = []

    def _call(self, *, system, prompt, images, json_schema, max_tokens, model):
        self.seen.append({"prompt": prompt, "images": images, "model": model})
        out = self.outputs.pop(0)
        if isinstance(out, dict):
            return json.dumps(out), out, {"input_tokens_total": 10, "output_tokens": 5, "cost_usd": 0.01}
        return out, None, {"input_tokens_total": 10, "output_tokens": 5, "cost_usd": 0.01}


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCINTEL_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DOCINTEL_LLM_CACHE", raising=False)


def test_valid_structured_output_and_cache_hit(tmp_path):
    m = FakeLLM([{"answer": "yes"}], tmp_path)
    r1 = m.complete(system="s", prompt="p", images=[PNG], json_schema=SCHEMA)
    assert r1.data == {"answer": "yes"} and not r1.cached and (r1.provider, r1.model) == ("fake", "fake-1")
    r2 = m.complete(system="s", prompt="p", images=[PNG], json_schema=SCHEMA)
    assert r2.cached and r2.data == r1.data and len(m.seen) == 1
    assert m.usage.as_dict()["calls"] == 1 and m.usage.as_dict()["cache_hits"] == 1
    assert m.usage.as_dict()["cost_usd"] == 0.01


def test_cache_key_depends_on_every_input():
    base = L.cache_key("p", "m", "s", "q", [PNG], SCHEMA)
    assert base == L.cache_key("p", "m", "s", "q", [PNG], SCHEMA)
    others = [
        L.cache_key("p2", "m", "s", "q", [PNG], SCHEMA),
        L.cache_key("p", "m2", "s", "q", [PNG], SCHEMA),
        L.cache_key("p", "m", "s2", "q", [PNG], SCHEMA),
        L.cache_key("p", "m", "s", "q2", [PNG], SCHEMA),
        L.cache_key("p", "m", "s", "q", [PNG + b"x"], SCHEMA),
        L.cache_key("p", "m", "s", "q", [], SCHEMA),
        L.cache_key("p", "m", "s", "q", [PNG], None),
    ]
    assert len({base, *others}) == 8


def test_cache_bypass_by_argument_and_env(tmp_path, monkeypatch):
    m = FakeLLM([{"answer": "1"}, {"answer": "2"}, {"answer": "3"}], tmp_path)
    assert m.complete(system="s", prompt="p", json_schema=SCHEMA).data["answer"] == "1"
    assert m.complete(system="s", prompt="p", json_schema=SCHEMA, use_cache=False).data["answer"] == "2"
    monkeypatch.setenv("DOCINTEL_LLM_CACHE", "0")
    assert m.complete(system="s", prompt="p", json_schema=SCHEMA).data["answer"] == "3"


def test_one_retry_on_invalid_output_then_success(tmp_path):
    m = FakeLLM(["not json at all", '```json\n{"answer": "ok"}\n```'], tmp_path)
    r = m.complete(system="s", prompt="p", json_schema=SCHEMA)
    assert r.data == {"answer": "ok"} and len(m.seen) == 2


def test_clear_error_after_one_retry_and_nothing_cached(tmp_path):
    m = FakeLLM([{"answer": 5}, {"wrong": "x"}, {"answer": "fine"}], tmp_path)
    with pytest.raises(L.LLMOutputError, match="after one retry"):
        m.complete(system="s", prompt="p", json_schema=SCHEMA)
    assert len(m.seen) == 2
    assert m.complete(system="s", prompt="p", json_schema=SCHEMA).data == {"answer": "fine"}  # failure was not cached


def test_plain_text_completion_has_no_data(tmp_path):
    r = FakeLLM(["hello"], tmp_path).complete(system="s", prompt="p")
    assert r.text == "hello" and r.data is None


def test_image_media_type_detection():
    assert L._media_type(PNG) == "image/png"
    assert L._media_type(b"\xff\xd8\xff\xe0rest") == "image/jpeg"
    with pytest.raises(L.LLMError):
        L._media_type(b"BM not supported")


def test_provider_selection(monkeypatch):
    monkeypatch.setenv("DOCINTEL_LLM_PROVIDER", "none")
    assert L.get_llm() is None
    monkeypatch.setenv("DOCINTEL_LLM_PROVIDER", "bogus")
    with pytest.raises(L.LLMError):
        L.get_llm()
    monkeypatch.setenv("DOCINTEL_LLM_PROVIDER", "auto")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(L.shutil, "which", lambda name: None)
    assert L.get_llm() is None
    monkeypatch.setattr(L.shutil, "which", lambda name: "/usr/local/bin/claude")
    assert isinstance(L.get_llm(), L.ClaudeCliLLM)


def test_cli_command_is_isolated_and_headless(tmp_path):
    cmd = L.ClaudeCliLLM(cache_dir=tmp_path)._command(system="SYS", json_schema=SCHEMA, model="claude-opus-5-5")
    joined = " ".join(cmd)
    assert "--system-prompt" in cmd and "SYS" in cmd and "--json-schema" in cmd
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd and "claude-opus-5-5" in joined
