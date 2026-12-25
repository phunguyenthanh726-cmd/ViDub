from __future__ import annotations

import pytest

from app.models import Segment
from app.services.transcriber import merge_short_segments
from app.services.translator import (
    _build_chat_completions_url,
    _chunk_by_char_limit,
    _parse_llm_json_mapping,
    _split_long_text,
    translate_segments,
)


def test_translate_empty_segments() -> None:
    assert translate_segments([], mode="free") == []
    assert translate_segments([], mode="llm") == []


def test_chunk_by_char_limit() -> None:
    texts = ["hello world"] * 10
    chunks = _chunk_by_char_limit(texts, max_chars=30, max_items=4)
    flattened = [idx for chunk in chunks for idx in chunk]
    assert flattened == list(range(10))
    assert all(len(c) <= 4 for c in chunks)


def test_parse_llm_json_mapping_variants() -> None:
    raw_fenced = '```json\n{"translations": [{"id": 0, "vi": "Xin chào"}, {"id": 1, "vi": "Tạm biệt"}]}\n```'
    assert _parse_llm_json_mapping(raw_fenced, [0, 1]) == {0: "Xin chào", 1: "Tạm biệt"}

    raw_dict = '{"0": "Một", "1": "Hai"}'
    assert _parse_llm_json_mapping(raw_dict, [0, 1]) == {0: "Một", 1: "Hai"}

    with pytest.raises(ValueError):
        _parse_llm_json_mapping('{"translations": [{"id": 0, "vi": "Thiếu"}]}', [0, 1])


def test_llm_requires_api_key_for_remote_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.translator.DEFAULT_LLM_API_KEY", "")
    segs = [Segment(index=0, start=0.0, end=1.0, text_en="Hello")]
    with pytest.raises(ValueError, match="API Key"):
        translate_segments(
            segs,
            mode="llm",
            llm_api_key="",
            llm_base_url="https://api.openai.com/v1",
            llm_model="gpt-4o-mini",
        )


def test_free_translator_falls_back_on_line_count_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class FakeGoogleTranslator:
        def __init__(self, source: str = "en", target: str = "vi") -> None:
            pass

        def translate(self, text: str) -> str:
            calls.append(text)
            if "\n" in text:
                # Simulate Google merging two lines into one
                return "Chỉ một dòng bị gộp"
            return f"VI:{text}"

    monkeypatch.setattr("deep_translator.GoogleTranslator", FakeGoogleTranslator)

    segs = [
        Segment(index=0, start=0.0, end=1.0, text_en="First line"),
        Segment(index=1, start=1.2, end=2.2, text_en="Second line"),
    ]
    out = translate_segments(segs, mode="free")
    assert [s.text_vi for s in out] == ["VI:First line", "VI:Second line"]
    assert len(calls) == 3  # 1 batch attempt + 2 exact single fallbacks


def test_free_translator_failover_google_429_to_mymemory(monkeypatch: pytest.MonkeyPatch) -> None:
    class RateLimitedGoogle:
        def __init__(self, source: str = "en", target: str = "vi") -> None:
            pass

        def translate(self, text: str) -> str:
            raise RuntimeError("429 Too Many Requests")

    class FakeMyMemory:
        def __init__(self, source: str = "en-US", target: str = "vi-VN") -> None:
            pass

        def translate(self, text: str) -> str:
            return f"MM:{text}"

    monkeypatch.setattr("deep_translator.GoogleTranslator", RateLimitedGoogle)
    monkeypatch.setattr("deep_translator.MyMemoryTranslator", FakeMyMemory)

    segs = [
        Segment(index=0, start=0.0, end=1.0, text_en="Hello world"),
        Segment(index=1, start=1.2, end=2.2, text_en="Good morning"),
    ]
    out = translate_segments(segs, mode="free")
    assert [s.text_vi for s in out] == ["MM:Hello world", "MM:Good morning"]


def test_split_long_text_word_boundaries() -> None:
    text = " ".join(["sentence"] * 80)  # ~719 chars
    pieces = _split_long_text(text, max_chars=200)
    assert len(pieces) >= 4
    assert all(len(p) <= 200 for p in pieces)
    assert " ".join(pieces) == text


def test_merge_short_segments() -> None:
    segs = [
        Segment(index=0, start=0.0, end=0.5, text_en="Hello"),
        Segment(index=1, start=0.6, end=1.4, text_en="everyone."),
        Segment(index=2, start=1.5, end=2.0, text_en="Welcome"),
        Segment(index=3, start=2.1, end=3.2, text_en="to the show!"),
    ]
    merged = merge_short_segments(segs)
    assert len(merged) == 2
    assert merged[0].text_en == "Hello everyone."
    assert merged[0].start == 0.0 and merged[0].end == 1.4
    assert merged[1].text_en == "Welcome to the show!"
    assert merged[1].index == 1


def test_parse_llm_json_mapping_with_surrounding_prose() -> None:
    prose = (
        "Here is your Vietnamese translation:\n"
        '```json\n{"translations": [{"id": 0, "vi": "Xin chào mọi người"}, {"id": 1, "vi": "Chào mừng"}]}\n```\n'
        "Hope this helps!"
    )
    assert _parse_llm_json_mapping(prose, [0, 1]) == {0: "Xin chào mọi người", 1: "Chào mừng"}

    unwrapped = 'Sure! {"0": "Một", "1": "Hai"} done.'
    assert _parse_llm_json_mapping(unwrapped, [0, 1]) == {0: "Một", 1: "Hai"}


def test_build_chat_completions_url_avoids_duplication() -> None:
    assert _build_chat_completions_url("http://localhost:11434/v1") == "http://localhost:11434/v1/chat/completions"
    assert _build_chat_completions_url("http://localhost:11434/v1/") == "http://localhost:11434/v1/chat/completions"
    assert (
        _build_chat_completions_url("http://localhost:11434/v1/chat/completions")
        == "http://localhost:11434/v1/chat/completions"
    )


def test_mymemory_quota_warning_is_detected_and_fails_over_to_gtx(monkeypatch: pytest.MonkeyPatch) -> None:
    class RateLimitedGoogle:
        def __init__(self, source: str = "en", target: str = "vi") -> None:
            pass

        def translate(self, text: str) -> str:
            raise RuntimeError("429 Too Many Requests")

    class QuotaExceededMyMemory:
        def __init__(self, source: str = "en-US", target: str = "vi-VN") -> None:
            pass

        def translate(self, text: str) -> str:
            return "MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY."

    monkeypatch.setattr("deep_translator.GoogleTranslator", RateLimitedGoogle)
    monkeypatch.setattr("deep_translator.MyMemoryTranslator", QuotaExceededMyMemory)
    monkeypatch.setattr("app.services.translator._translate_gtx_single", lambda text, retries=2: f"GTX:{text}")

    segs = [Segment(index=0, start=0.0, end=1.0, text_en="Hello world")]
    out = translate_segments(segs, mode="free")
    assert out[0].text_vi == "GTX:Hello world"


def test_llm_translator_retries_and_parses_local_ollama_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    attempts = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        assert str(request.url) == "http://localhost:11434/v1/chat/completions"
        if attempts["n"] == 1:
            return httpx.Response(503, text="temporarily unavailable")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": 'Here you go: {"translations": [{"id": 0, "vi": "Xin chào từ Ollama"}]}'
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(_handler)
    real_client = httpx.Client

    def _mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr("app.services.translator.httpx.Client", _mock_client)

    segs = [Segment(index=0, start=0.0, end=1.5, text_en="Hello from Ollama")]
    out = translate_segments(
        segs,
        mode="llm",
        llm_api_key="",
        llm_base_url="http://localhost:11434/v1/chat/completions",
        llm_model="llama3.2",
    )
    assert attempts["n"] == 2
    assert out[0].text_vi == "Xin chào từ Ollama"
