from __future__ import annotations

import json
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import LiveSessionCreateRequest, Segment
from app.services.ffmpeg_utils import probe_wav_duration
from app.services.live_media import (
    ResolvedLiveMedia,
    build_whisper_initial_prompt,
    extract_audio_chunk_16k,
    parse_vtt_to_segments,
    reconstruct_sentences,
    resolve_live_media,
    stitch_chunk_segments,
)
from app.services.live_session import LiveSessionManager, canonicalize_video_url
from app.services.translator import translate_streaming_window
from tests.conftest import make_synthetic_video, make_tone_wav


def test_parse_vtt_and_reconstruct_sentences() -> None:
    vtt = """WEBVTT

00:00.500 --> 00:02.000
<c>Hello</c> everyone [Music]

00:02.050 --> 00:03.600
Hello everyone
and welcome back to

00:03.650 --> 00:05.000
our channel! (applause)

00:05.800 --> 00:07.200
Today we &amp; our team

00:07.300 --> 00:09.100
will build something fast.
"""
    raw = parse_vtt_to_segments(vtt)
    assert len(raw) >= 3
    assert all("[Music]" not in s.text_en and "<c>" not in s.text_en for s in raw)
    assert all("&amp;" not in s.text_en for s in raw)

    merged = reconstruct_sentences(raw)
    assert len(merged) == 2
    assert merged[0].text_en == "Hello everyone and welcome back to our channel!"
    assert merged[0].start == 0.5
    assert merged[0].end == 5.0
    assert merged[1].text_en == "Today we & our team will build something fast."
    assert merged[1].index == 1


def test_stitch_chunk_segments_dedups_overlap_boundary() -> None:
    chunk_segs = [
        Segment(index=0, start=0.0, end=1.8, text_en="which we just finished setting up."),
        Segment(index=1, start=1.9, end=4.2, text_en="Now let's look at the benchmark results."),
        Segment(index=2, start=4.3, end=6.0, text_en="They are three times faster."),
    ]
    stitched = stitch_chunk_segments(
        last_emitted_end=13.9,
        last_emitted_text="This is the server which we just finished setting up.",
        chunk_segments=chunk_segs,
        chunk_start=12.0,
    )
    assert len(stitched) == 2
    assert stitched[0].text_en.startswith("Now let's look at")
    assert stitched[0].start == 13.9
    assert stitched[1].text_en == "They are three times faster."


def test_build_whisper_initial_prompt_limits_length() -> None:
    long_desc = "https://example.com\n#tag\n" + ("Deep learning transformers architecture " * 10)
    prompt = build_whisper_initial_prompt("Understanding FlashAttention-3", "AI Explained", long_desc)
    assert "Understanding FlashAttention-3" in prompt
    assert "AI Explained" in prompt
    assert "https://" not in prompt
    assert len(prompt) <= 220


def test_resolve_live_media_strictly_rejects_automatic_captions(monkeypatch) -> None:
    # Fake yt_dlp.YoutubeDL returning ONLY automatic_captions (no author subtitles)
    fake_info = {
        "title": "Demo Auto Captions Only",
        "uploader": "TechChannel",
        "description": "Fast video",
        "duration": 120.0,
        "automatic_captions": {
            "en": [{"ext": "vtt", "url": "https://example.com/auto.vtt"}],
            "vi": [{"ext": "vtt", "url": "https://example.com/auto_vi.vtt"}],
        },
        "subtitles": {},
        "formats": [
            {"url": "https://example.com/audio_96.m4a", "vcodec": "none", "acodec": "mp4a.40.2", "ext": "m4a", "abr": 96},
            {"url": "https://example.com/video.mp4", "vcodec": "avc1", "acodec": "mp4a.40.2", "ext": "mp4", "abr": 128},
        ],
    }

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            assert download is False
            return fake_info

    import sys

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYDL))

    # 1. With ONLY automatic_captions -> MUST fall back to whisper_chunk
    res_auto_only = resolve_live_media("https://www.youtube.com/watch?v=abc123456", source_mode="manual_subs_first")
    assert res_auto_only.source_kind == "whisper_chunk"
    assert res_auto_only.audio_url == "https://example.com/audio_96.m4a"
    assert res_auto_only.manual_segments == []

    # 2. Add author-uploaded manual EN subtitle -> accepted when manual_subs_first
    fake_info["subtitles"] = {"en": [{"ext": "vtt", "url": "https://example.com/manual.vtt"}]}
    vtt_body = "WEBVTT\n\n00:00.000 --> 00:02.500\nWelcome to this tutorial.\n"

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None):
            assert url == "https://example.com/manual.vtt"
            return httpx.Response(200, text=vtt_body, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "Client", FakeClient)

    res_manual = resolve_live_media("https://www.youtube.com/watch?v=abc123456", source_mode="manual_subs_first")
    assert res_manual.source_kind == "manual_sub"
    assert len(res_manual.manual_segments) == 1
    assert res_manual.manual_segments[0].text_en == "Welcome to this tutorial."

    # 3. whisper_only ignores even manual subtitles
    res_whisper_only = resolve_live_media("https://www.youtube.com/watch?v=abc123456", source_mode="whisper_only")
    assert res_whisper_only.source_kind == "whisper_chunk"
    assert res_whisper_only.manual_segments == []


def test_extract_audio_chunk_16k_real_ffmpeg(tmp_path: Path) -> None:
    video = make_synthetic_video(tmp_path / "src_12s.mp4", duration=12.0, with_audio=True)
    out_wav = tmp_path / "chunk.wav"
    extract_audio_chunk_16k(str(video), start_sec=3.0, duration_sec=4.0, out_wav=out_wav)

    assert out_wav.exists()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2
    dur = probe_wav_duration(out_wav)
    assert 3.7 <= dur <= 4.3


def test_translate_streaming_window_llm_context_and_duration_budget(monkeypatch) -> None:
    captured_payload: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payload.update(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "translations": [
                                        {"id": 0, "vi": "Hôm nay ta sẽ đi thẳng vào vấn đề."},
                                        {"id": 1, "vi": "Kết quả chạy nhanh hơn gấp ba lần."},
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    orig_client = httpx.Client

    def patched_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", patched_client)

    segs = [
        Segment(index=0, start=0.0, end=2.5, text_en="Um, today we'll dive right in."),
        Segment(index=1, start=2.6, end=5.1, text_en="You know, the results are 3x faster."),
    ]
    out = translate_streaming_window(
        segs,
        mode="llm",
        video_title="Rust vs Python Performance",
        video_topic="Benchmarking web servers",
        previous_context=[("Welcome back!", "Chào mừng quay trở lại!")],
        llm_api_key="test-key",
        llm_base_url="https://api.example.com/v1",
        llm_model="gemini-2.5-flash",
    )

    assert len(out) == 2
    assert out[0].text_vi == "Hôm nay ta sẽ đi thẳng vào vấn đề."
    user_json = json.loads(captured_payload["messages"][1]["content"])
    assert "Rust vs Python Performance" in user_json["video_info"]
    assert user_json["previous_context_read_only"][0]["vi"] == "Chào mừng quay trở lại!"
    assert user_json["items"][0]["en"] == "today we'll dive right in."
    assert user_json["items"][0]["duration_sec"] == 2.5
    assert user_json["items"][0]["target_max_words"] == max(4, int(round(2.5 * 3.8)))


def test_canonicalize_youtube_url() -> None:
    assert canonicalize_video_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s&si=abc") == "yt:dQw4w9WgXcQ"
    assert canonicalize_video_url("https://youtu.be/dQw4w9WgXcQ?t=10") == "yt:dQw4w9WgXcQ"


def test_live_session_manager_and_api_end_to_end_with_seek_and_disk_cache(tmp_path: Path) -> None:
    secret_key = "sk-live-secret-never-persist-999"
    sample_wav = make_tone_wav(tmp_path / "stub_tts.wav", duration=1.1, freq=520.0)
    sample_mp3_bytes = sample_wav.read_bytes()

    transcriber_calls: list[float] = []
    tts_calls: list[str] = []
    gate_slow_chunk = threading.Event()

    def fake_resolver(url, **_kwargs):
        return ResolvedLiveMedia(
            url=url,
            title="Live Test Video",
            channel="Demo",
            description="Testing live streaming",
            duration=40.0,
            source_kind="whisper_chunk",
            audio_url="https://example.com/audio.m4a",
            http_headers={},
        )

    def fake_extractor(audio_source, start_sec, duration_sec, out_wav, http_headers=None):
        transcriber_calls.append(start_sec)
        # Make chunk starting at 6.5s-13.0s pause briefly so a seek can supersede it cleanly
        if 6.0 <= start_sec <= 13.0 and not gate_slow_chunk.is_set():
            gate_slow_chunk.wait(timeout=0.35)
        make_tone_wav(out_wav, duration=min(duration_sec, 2.0), freq=440.0)
        return out_wav

    def fake_transcriber(wav_path, *, model_size, language, total_duration, initial_prompt=None):
        assert initial_prompt and "Live Test Video" in initial_prompt
        return [
            Segment(index=0, start=0.5, end=2.5, text_en="First sentence here."),
            Segment(index=1, start=3.0, end=5.5, text_en="Second sentence here."),
        ]

    def fake_translator(segments, **_kwargs):
        return [s.model_copy(update={"text_vi": f"VI: {s.text_en}"}) for s in segments]

    def fake_tts(text, voice, out_mp3):
        tts_calls.append(text)
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_mp3_bytes)
        return 1.1

    live_root = tmp_path / "live_cache"
    app = create_app(jobs_root=tmp_path / "jobs", live_root=live_root)
    app.state.live_manager = LiveSessionManager(
        live_root=live_root,
        resolver_fn=fake_resolver,
        chunk_extractor_fn=fake_extractor,
        transcriber_fn=fake_transcriber,
        translator_fn=fake_translator,
        tts_fn=fake_tts,
    )
    client = TestClient(app)

    # 1. Health endpoint
    r_health = client.get("/api/live/health")
    assert r_health.status_code == 200
    assert r_health.json()["ok"] is True
    assert len(r_health.json()["llm_presets"]) >= 3

    # 2. Create session with secret LLM key (must NEVER hit disk or API output)
    r_create = client.post(
        "/api/live/sessions",
        json={
            "url": "https://www.youtube.com/watch?v=testLive1234&t=0s",
            "voice": "vi-VN-HoaiMyNeural",
            "translator": "llm",
            "llm_api_key": secret_key,
            "llm_model": "gemini-2.5-flash",
        },
    )
    assert r_create.status_code == 200
    assert secret_key not in r_create.text
    sid = r_create.json()["session"]["session_id"]

    # Wait briefly for bootstrap cues
    cues_resp = None
    for _ in range(40):
        cues_resp = client.get(f"/api/live/sessions/{sid}/cues?after_seq=-1").json()
        if len(cues_resp["cues"]) >= 2:
            break
        time.sleep(0.05)

    assert cues_resp is not None and len(cues_resp["cues"]) >= 2
    first_cue = cues_resp["cues"][0]
    assert first_cue["audio_ready"] is True
    assert first_cue["text_vi"].startswith("VI:")

    # Incremental delta endpoint returns only newer cues
    r_delta = client.get(f"/api/live/sessions/{sid}/cues?after_seq={first_cue['seq']}")
    assert r_delta.status_code == 200
    assert all(c["seq"] > first_cue["seq"] for c in r_delta.json()["cues"])

    # Serve cue audio MP3
    r_audio = client.get(f"/api/live/sessions/{sid}/cues/{first_cue['cue_id']}/audio")
    assert r_audio.status_code == 200
    assert len(r_audio.content) == len(sample_mp3_bytes)

    # Path traversal guard
    assert client.get(f"/api/live/sessions/{sid}/cues/..secret/audio").status_code == 404

    # Verify secret key NEVER persisted anywhere in live_cache
    for disk_file in live_root.rglob("*.json"):
        assert secret_key not in disk_file.read_text(encoding="utf-8")

    # 3. Seek far ahead bumps generation and cancels stale work
    gen_before = cues_resp["session"]["generation"]
    r_seek = client.post(
        f"/api/live/sessions/{sid}/seek",
        json={"position": 28.0, "playback_rate": 1.25, "force_rebuffer": True},
    )
    assert r_seek.status_code == 200
    assert r_seek.json()["session"]["generation"] > gen_before
    gate_slow_chunk.set()

    # Wait briefly for seeked chunk to finish
    for _ in range(40):
        st = client.get(f"/api/live/sessions/{sid}").json()
        if any(c["start"] >= 28.0 for c in st["cues"]):
            break
        time.sleep(0.05)

    # 4. Close session
    r_del = client.delete(f"/api/live/sessions/{sid}")
    assert r_del.status_code == 200
    assert client.get(f"/api/live/sessions/{sid}").status_code == 404

    # 5. Re-create session using tracking param variant (same llm_model) -> hits disk cache immediately!
    tts_count_before = len(tts_calls)
    r_reopen = client.post(
        "/api/live/sessions",
        json={
            "url": "https://youtu.be/testLive1234?si=tracking999",
            "voice": "vi-VN-HoaiMyNeural",
            "translator": "llm",
            "llm_model": "gemini-2.5-flash",
            "llm_api_key": secret_key,
        },
    )
    assert r_reopen.status_code == 200
    assert r_reopen.json()["session"]["session_id"] == sid
    assert len(r_reopen.json()["cues"]) >= 2

    # Switching llm_model MUST isolate cache (different session_id, never serves stale Gemini output for Groq)
    r_other_model = client.post(
        "/api/live/sessions",
        json={
            "url": "https://youtu.be/testLive1234",
            "voice": "vi-VN-HoaiMyNeural",
            "translator": "llm",
            "llm_model": "llama-3.3-70b-versatile",
            "llm_api_key": secret_key,
        },
    )
    assert r_other_model.status_code == 200
    other_sid = r_other_model.json()["session"]["session_id"]
    assert other_sid != sid

    # Close cleanly
    client.delete(f"/api/live/sessions/{sid}")
    client.delete(f"/api/live/sessions/{other_sid}")
    assert tts_count_before >= 2


def test_vtt_short_word_prefix_not_eaten_and_notes_abbrevs_handled() -> None:
    vtt = """WEBVTT

NOTE
00:00.000 --> 00:01.000
This note must be ignored!

STYLE
::cue { color: white; }

00:00:01,000 --> 00:00:01,400
>> Hi

00:00:01,500 --> 00:00:03,000
History of Dr.

00:00:03,100 --> 00:00:04,500
Smith in the U.S. [upbeat music]

00:00:04,600 --> 00:00:06,000
was amazing. ♪ la la la ♪
"""
    raw = parse_vtt_to_segments(vtt)
    assert any(s.text_en == "Hi" for s in raw), f"Short cue 'Hi' was erroneously overwritten: {raw}"
    assert all("This note" not in s.text_en for s in raw)
    assert all("upbeat music" not in s.text_en.lower() and "♪" not in s.text_en for s in raw)

    merged = reconstruct_sentences(raw)
    # "Dr." and "U.S." must NOT falsely split the sentence
    joined_all = " ".join(s.text_en for s in merged)
    assert "Dr. Smith in the U.S. was amazing." in joined_all


def test_stitch_chunk_segments_trims_boundary_overlap_and_stays_monotonic() -> None:
    chunk_segs = [
        Segment(index=0, start=0.0, end=3.5, text_en="going to build a fast server today."),
        Segment(index=1, start=3.6, end=5.0, text_en="Let's measure latency."),
    ]
    stitched = stitch_chunk_segments(
        last_emitted_end=13.9,
        last_emitted_text="Now we are going to",
        chunk_segments=chunk_segs,
        chunk_start=12.0,
    )
    assert len(stitched) == 2
    assert stitched[0].start >= 13.9
    assert stitched[0].text_en == "build a fast server today."
    assert stitched[1].start >= stitched[0].end


def test_resolve_live_media_prefers_direct_english_audio_and_auto_mode_rejects_auto_captions(monkeypatch) -> None:
    fake_info = {
        "title": "Multi-Audio Video",
        "uploader": "GlobalChannel",
        "description": "Multilingual test",
        "duration": 90.0,
        "automatic_captions": {"en": [{"ext": "vtt", "url": "https://example.com/auto.vtt"}]},
        "subtitles": {},
        "formats": [
            {"url": "https://example.com/drm.m4a", "vcodec": "none", "acodec": "mp4a", "ext": "m4a", "abr": 96, "language": "en", "has_drm": True},
            {"url": "https://example.com/hls_en.m3u8", "vcodec": "none", "acodec": "mp4a", "ext": "m4a", "abr": 96, "language": "en", "protocol": "m3u8_native"},
            {"url": "https://example.com/hi_96.m4a", "vcodec": "none", "acodec": "mp4a", "ext": "m4a", "abr": 96, "language": "hi", "protocol": "https"},
            {"url": "https://example.com/en_128.m4a", "vcodec": "none", "acodec": "mp4a", "ext": "m4a", "abr": 128, "language": "en-US", "protocol": "https"},
        ],
    }

    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            return fake_info

    import sys

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYDL))

    res = resolve_live_media("https://www.youtube.com/watch?v=multiAud123", source_mode="auto", source_language="en")
    assert res.source_kind == "whisper_chunk"
    assert res.audio_url == "https://example.com/en_128.m4a"
    assert res.manual_segments == []


def test_manual_sub_rolling_context_punctuation_skip_and_seek_after_ready(tmp_path: Path) -> None:
    sample_bytes = make_tone_wav(tmp_path / "t.wav", duration=0.8, freq=480.0).read_bytes()
    seen_contexts: list[list[tuple[str, str]]] = []
    tts_inputs: list[str] = []

    manual_segs = [
        Segment(index=0, start=0.0, end=2.0, text_en="Intro line zero."),
        Segment(index=1, start=10.0, end=12.0, text_en="First sentence after seek."),
        Segment(index=2, start=12.2, end=14.0, text_en="Second sentence."),
        Segment(index=3, start=14.2, end=16.0, text_en="..."),  # punctuation only -> skip TTS
        Segment(index=4, start=16.2, end=18.0, text_en="Fourth sentence in batch two."),
    ]

    def fake_resolver(url, **_kwargs):
        return ResolvedLiveMedia(
            url=url,
            title="Manual Sub Demo",
            channel="Ch",
            description="Desc",
            duration=20.0,
            source_kind="manual_sub",
            audio_url=None,
            manual_segments=manual_segs,
        )

    def fake_translator(segments, **kwargs):
        seen_contexts.append(list(kwargs.get("previous_context") or []))
        return [
            s.model_copy(update={"text_vi": "..." if s.text_en == "..." else f"Dịch: {s.text_en}"})
            for s in segments
        ]

    def fake_tts(text, voice, out_mp3):
        tts_inputs.append(text)
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_bytes)
        return 0.8

    mgr = LiveSessionManager(
        live_root=tmp_path / "live_cache",
        resolver_fn=fake_resolver,
        translator_fn=fake_translator,
        tts_fn=fake_tts,
    )

    # Start at 10.0s so [0..2s] is uncovered; worker finishes [10..18s] -> status == "ready"
    req = LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=manualCtx123", start_time=10.0)
    session = mgr.create_session(req)

    for _ in range(50):
        if session.snapshot().status == "ready":
            break
        time.sleep(0.05)

    assert session.snapshot().status == "ready"
    assert "..." not in tts_inputs
    # Batch 2 must have received rolling previous_context from Batch 1
    assert len(seen_contexts) >= 2
    assert len(seen_contexts[1]) >= 1

    # Now seek BACK to uncovered 0.0s after session reached "ready" -> MUST restart worker and cover 0.0s!
    gen_ready = session.snapshot().generation
    info_after_seek = session.seek(0.0, force_rebuffer=False)
    assert info_after_seek.generation > gen_ready

    for _ in range(50):
        if any(c.start == 0.0 for c in session.get_cues_after(-1)):
            break
        time.sleep(0.05)

    assert any(c.start == 0.0 for c in session.get_cues_after(-1))
    mgr.close_session(session.session_id)


def test_whisper_url_refresh_on_403_and_sse_and_export_dynamic_url(tmp_path: Path, monkeypatch) -> None:
    sample_bytes = make_tone_wav(tmp_path / "s.wav", duration=0.9, freq=500.0).read_bytes()
    resolve_count = {"n": 0}
    extract_urls: list[str] = []

    def fake_resolver(url, **_kwargs):
        resolve_count["n"] += 1
        audio = "https://cdn.example.com/expired.m4a" if resolve_count["n"] == 1 else "https://cdn.example.com/fresh.m4a"
        return ResolvedLiveMedia(
            url=url,
            title="Refresh Video",
            channel="Demo",
            description="",
            duration=12.0,
            source_kind="whisper_chunk",
            audio_url=audio,
            http_headers={},
        )

    def fake_extractor(audio_source, start_sec, duration_sec, out_wav, http_headers=None):
        extract_urls.append(audio_source)
        if "expired" in audio_source:
            raise RuntimeError("HTTP error 403 Forbidden")
        make_tone_wav(out_wav, duration=1.5, freq=440.0)
        return out_wav

    def fake_transcriber(wav_path, **_kwargs):
        return [Segment(index=0, start=0.2, end=2.0, text_en="Recovered after refresh.")]

    def fake_translator(segments, **_kwargs):
        return [s.model_copy(update={"text_vi": "Đã khôi phục sau khi làm mới."}) for s in segments]

    def fake_tts(text, voice, out_mp3):
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_bytes)
        return 0.9

    live_root = tmp_path / "live_cache"
    app = create_app(jobs_root=tmp_path / "jobs", live_root=live_root)
    app.state.live_manager = LiveSessionManager(
        live_root=live_root,
        resolver_fn=fake_resolver,
        chunk_extractor_fn=fake_extractor,
        transcriber_fn=fake_transcriber,
        translator_fn=fake_translator,
        tts_fn=fake_tts,
    )
    # Prevent export from actually running yt-dlp/whisper in background thread
    submitted_exports: list[tuple] = []
    monkeypatch.setattr(app.state.executor, "submit", lambda fn, *args, **kwargs: submitted_exports.append((fn, args, kwargs)))

    client = TestClient(app, base_url="http://127.0.0.1:8088")
    r = client.post("/api/live/sessions", json={"url": "https://www.youtube.com/watch?v=refreshTest1"})
    assert r.status_code == 200
    sid = r.json()["session"]["session_id"]

    for _ in range(50):
        st = client.get(f"/api/live/sessions/{sid}").json()
        if st["session"]["status"] == "ready":
            break
        time.sleep(0.05)

    assert resolve_count["n"] == 2
    assert extract_urls == ["https://cdn.example.com/expired.m4a", "https://cdn.example.com/fresh.m4a"]

    # Export endpoint must use request base_url (port 8088), NOT hardcoded 8000, and propagate max_speed
    r_exp = client.post(f"/api/live/sessions/{sid}/export")
    assert r_exp.status_code == 200
    exp_data = r_exp.json()
    assert exp_data["studio_url"].startswith("http://127.0.0.1:8088/?job=")
    assert len(submitted_exports) == 1
    exported_opts = submitted_exports[0][1][2]
    assert exported_opts.max_speed == 1.35

    # SSE stream emits initial session_info + cue_ready and terminates cleanly when session closes
    session_obj = app.state.live_manager.get_session(sid)
    assert session_obj is not None
    threading.Timer(0.15, app.state.live_manager.close_session, args=(sid,)).start()
    with client.stream("GET", f"/api/live/sessions/{sid}/events") as sse_resp:
        assert sse_resp.status_code == 200
        body = "".join(sse_resp.iter_text())
    assert "event: session_info" in body
    assert "event: cue_ready" in body
    assert body.count("event: cue_ready") == 1


def test_transcriber_filters_music_hallucinations_on_vad_fallback(tmp_path: Path, monkeypatch) -> None:
    from app.services.transcriber import transcribe_audio

    wav = make_tone_wav(tmp_path / "music.wav", duration=2.0, freq=350.0, amplitude=8000, sample_rate=16000)

    class _FakeSeg:
        def __init__(self, start, end, text, no_speech_prob=0.0, avg_logprob=-0.2, compression_ratio=1.2):
            self.start = start
            self.end = end
            self.text = text
            self.no_speech_prob = no_speech_prob
            self.avg_logprob = avg_logprob
            self.compression_ratio = compression_ratio

    class _FakeModel:
        def transcribe(self, audio, **kwargs):
            if kwargs.get("vad_filter"):
                return iter([]), SimpleNamespace(duration=2.0)
            return iter(
                [
                    _FakeSeg(0.0, 1.0, "Thank you for watching!", no_speech_prob=0.85, avg_logprob=-1.3),
                    _FakeSeg(1.0, 1.8, "the the the the the the", compression_ratio=3.2),
                ]
            ), SimpleNamespace(duration=2.0)

    monkeypatch.setattr("app.services.transcriber.get_whisper_model", lambda size: _FakeModel())
    segs = transcribe_audio(wav, model_size="tiny", total_duration=2.0)
    assert segs == []


def test_partial_disk_cache_skips_covered_range_without_duplicate_cues(tmp_path: Path) -> None:
    sample_bytes = make_tone_wav(tmp_path / "p.wav", duration=0.7, freq=460.0).read_bytes()
    extracted_starts: list[float] = []

    live_root = tmp_path / "live_cache"
    req = LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=partialCache1")

    def fake_resolver(url, **_kwargs):
        return ResolvedLiveMedia(
            url=url,
            title="Partial Cache",
            channel="Demo",
            description="",
            duration=32.0,
            source_kind="whisper_chunk",
            audio_url="https://example.com/audio.m4a",
        )

    def fake_extractor(audio_source, start_sec, duration_sec, out_wav, http_headers=None):
        extracted_starts.append(round(start_sec, 1))
        make_tone_wav(out_wav, duration=1.5, freq=440.0)
        return out_wav

    def fake_transcriber(wav_path, **_kwargs):
        return [Segment(index=0, start=1.0, end=3.0, text_en=f"Sentence from call {len(extracted_starts)}.")]

    def fake_translator(segments, **_kwargs):
        return [s.model_copy(update={"text_vi": f"VI {s.text_en}"}) for s in segments]

    def fake_tts(text, voice, out_mp3):
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_bytes)
        return 0.7

    # Pre-seed disk cache covering [0.0, 14.0] with 1 cached cue
    mgr1 = LiveSessionManager(live_root=live_root)
    from app.services.live_session import make_live_cache_key

    key = make_live_cache_key(req.url, req.voice, req.source_mode, req.translator, req.whisper_model, req.source_language)
    sdir = live_root / key
    (sdir / "audio").mkdir(parents=True, exist_ok=True)
    (sdir / "audio" / "c_00001000_cached0001.mp3").write_bytes(sample_bytes)
    (sdir / "meta.json").write_text(
        json.dumps(
            {
                "session_id": key,
                "url": req.url,
                "title": "Partial Cache",
                "duration": 32.0,
                "source_kind": "whisper_chunk",
                "voice": req.voice,
                "translator_mode": req.translator,
                "covered_ranges": [[0.0, 14.0]],
            }
        ),
        encoding="utf-8",
    )
    (sdir / "cues.json").write_text(
        json.dumps(
            [
                {
                    "cue_id": "c_00001000_cached0001",
                    "seq": 0,
                    "start": 1.0,
                    "end": 13.5,
                    "text_en": "Cached intro sentence.",
                    "text_vi": "Câu mở đầu từ cache.",
                    "audio_ready": True,
                    "audio_duration": 0.7,
                    "suggested_rate": 1.0,
                    "source_kind": "whisper_chunk",
                }
            ]
        ),
        encoding="utf-8",
    )

    mgr2 = LiveSessionManager(
        live_root=live_root,
        resolver_fn=fake_resolver,
        chunk_extractor_fn=fake_extractor,
        transcriber_fn=fake_transcriber,
        translator_fn=fake_translator,
        tts_fn=fake_tts,
    )
    session = mgr2.create_session(req)
    for _ in range(50):
        if session.snapshot().status == "ready":
            break
        time.sleep(0.05)

    from app.services.live_session import CHUNK_OVERLAP_SEC

    assert session.snapshot().status == "ready"
    # Must NOT have re-extracted 0.0s — jumped straight to 14.0 - CHUNK_OVERLAP_SEC!
    assert 0.0 not in extracted_starts
    assert extracted_starts[0] == round(14.0 - CHUNK_OVERLAP_SEC, 1)
    cues = session.get_cues_after(-1)
    assert cues[0].cue_id == "c_00001000_cached0001"
    mgr2.close_session(session.session_id)


def test_tts_isolated_failure_tolerated_and_total_outage_fails_session(tmp_path: Path) -> None:
    sample_bytes = make_tone_wav(tmp_path / "ok.wav", duration=0.8, freq=480.0).read_bytes()

    manual_segs = [
        Segment(index=0, start=0.0, end=2.0, text_en="Line one fails once."),
        Segment(index=1, start=2.2, end=4.0, text_en="Line two succeeds."),
        Segment(index=2, start=4.2, end=6.0, text_en="Line three succeeds."),
    ]

    def fake_resolver(url, **_kwargs):
        return ResolvedLiveMedia(
            url=url,
            title="TTS Fault Test",
            channel="Ch",
            description="",
            duration=8.0,
            source_kind="manual_sub",
            manual_segments=manual_segs,
        )

    def fake_translator(segments, **_kwargs):
        return [s.model_copy(update={"text_vi": s.text_en}) for s in segments]

    def flaky_tts(text, voice, out_mp3):
        if "fails once" in text:
            raise RuntimeError("Transient Edge-TTS hiccup")
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_bytes)
        return 0.8

    mgr = LiveSessionManager(
        live_root=tmp_path / "live_flaky",
        resolver_fn=fake_resolver,
        translator_fn=fake_translator,
        tts_fn=flaky_tts,
    )
    sess = mgr.create_session(LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=flakyTts01"))
    for _ in range(50):
        if sess.snapshot().status in {"ready", "error"}:
            break
        time.sleep(0.05)

    assert sess.snapshot().status == "ready"
    assert len(sess.get_cues_after(-1)) == 2
    mgr.close_session(sess.session_id)

    # Total outage (3 consecutive failures) MUST fail the session cleanly
    def dead_tts(text, voice, out_mp3):
        raise RuntimeError("Edge-TTS unreachable")

    mgr_dead = LiveSessionManager(
        live_root=tmp_path / "live_dead",
        resolver_fn=fake_resolver,
        translator_fn=fake_translator,
        tts_fn=dead_tts,
    )
    sess_dead = mgr_dead.create_session(LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=deadTts001"))
    for _ in range(50):
        if sess_dead.snapshot().status in {"ready", "error"}:
            break
        time.sleep(0.05)

    assert sess_dead.snapshot().status == "error"
    assert "Edge-TTS unreachable" in (sess_dead.snapshot().error or "")
    mgr_dead.close_session(sess_dead.session_id)


def test_translate_streaming_window_subbatches_large_llm_and_free_inputs(monkeypatch) -> None:
    llm_batches: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_obj = json.loads(body["messages"][1]["content"])
        items = user_obj["items"]
        llm_batches.append(len(items))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"translations": [{"id": it["id"], "vi": f"VI#{it['id']}"} for it in items]},
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    orig_client = httpx.Client

    def patched_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", patched_client)

    many_segs = [
        Segment(index=i, start=float(i * 2), end=float(i * 2 + 1.5), text_en=f"Sentence number {i}.")
        for i in range(25)
    ]
    out_llm = translate_streaming_window(
        many_segs,
        mode="llm",
        video_title="Long Lecture",
        llm_api_key="test-key",
        llm_base_url="https://api.example.com/v1",
        llm_model="gemini-2.5-flash",
    )
    assert len(out_llm) == 25
    assert llm_batches == [15, 10]
    assert out_llm[0].text_vi == "VI#0"
    assert out_llm[24].text_vi == "VI#24"

    # Free mode with >3200 chars also chunks cleanly
    free_batches: list[int] = []

    def fake_free_batch(texts, prefer_mymemory=False):
        free_batches.append(len(texts))
        return [f"FREE:{t[:10]}" for t in texts], prefer_mymemory

    monkeypatch.setattr("app.services.translator._translate_free_batch", fake_free_batch)
    long_segs = [
        Segment(index=i, start=float(i), end=float(i + 1), text_en=("word " * 100).strip())
        for i in range(10)
    ]
    out_free = translate_streaming_window(long_segs, mode="free")
    assert len(out_free) == 10
    assert len(free_batches) >= 2
    assert all(s.text_vi.startswith("FREE:") for s in out_free)


def test_config_exposes_extension_dir(tmp_path: Path) -> None:
    app = create_app(jobs_root=tmp_path / "jobs", live_root=tmp_path / "live_cache")
    client = TestClient(app)
    cfg = client.get("/api/config").json()
    assert cfg.get("extension_dir")
    assert Path(cfg["extension_dir"]).name == "extension"
    assert (Path(cfg["extension_dir"]) / "manifest.json").exists()


def test_extension_content_js_behavioral_playback_ducking_seek_and_ads(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import pytest

    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("node not installed")

    content_js = Path(__file__).resolve().parent.parent / "extension" / "content.js"
    assert content_js.exists()

    harness = tmp_path / "test_content_harness.js"
    harness.write_text(
        r'''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const code = fs.readFileSync(process.argv[2], "utf8");

class FakeClassList {
  constructor() { this.set = new Set(); }
  add(...xs) { xs.forEach(x => this.set.add(x)); }
  remove(...xs) { xs.forEach(x => this.set.delete(x)); }
  contains(x) { return this.set.has(x); }
}

class FakeElement {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.id = "";
    this.className = "";
    this.classList = new FakeClassList();
    this.children = [];
    this.listeners = {};
    this.textContent = "";
    this.disabled = false;
  }
  appendChild(el) { this.children.push(el); return el; }
  prepend(el) { this.children.unshift(el); return el; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  dispatch(ev, arg = {}) { (this.listeners[ev] || []).forEach(fn => fn(arg)); }
  querySelector(sel) {
    if (sel === ".vidub-btn-pill") return this.children.find(c => c.className.includes("vidub-btn-pill")) || null;
    if (sel === "span") return this.children.find(c => c.tagName === "SPAN") || null;
    return null;
  }
}

class FakeVideo extends FakeElement {
  constructor() {
    super("video");
    this._vol = 1.0;
    this.muted = false;
    this.paused = false;
    this.ended = false;
    this.currentTime = 0;
    this.playbackRate = 1.0;
  }
  get volume() { return this._vol; }
  set volume(v) {
    this._vol = v;
    // HTML5 spec: volumechange fires ASYNCHRONOUSLY!
    setTimeout(() => this.dispatch("volumechange"), 2);
  }
}

let createdAudios = [];
class FakeAudio {
  constructor() {
    this.src = "";
    this.preload = "";
    this.preservesPitch = true;
    this.playbackRate = 1.0;
    this.volume = 1.0;
    this.muted = false;
    this.paused = true;
    this.ended = false;
    this.currentTime = 0;
    this.onended = null;
    this.onerror = null;
    createdAudios.push(this);
  }
  removeAttribute(a) { if (a === "src") { this.src = ""; this.currentTime = 0; } }
  pause() { this.paused = true; }
  play() { this.paused = false; this.ended = false; return Promise.resolve(); }
}

const video = new FakeVideo();
const player = new FakeElement("div");
player.id = "movie_player";
const rightControls = new FakeElement("div");
const byId = {};

const document = {
  title: "Test Video - YouTube",
  createElement(tag) { return new FakeElement(tag); },
  getElementById(id) { return byId[id] || null; },
  querySelector(sel) {
    if (sel === "video.html5-main-video") return video;
    if (sel === "#movie_player") return player;
    if (sel === ".ytp-right-controls") return rightControls;
    return null;
  },
  addEventListener() {},
};

const origAppend = player.appendChild.bind(player);
player.appendChild = (el) => { if (el.id) byId[el.id] = el; return origAppend(el); };
const origPrepend = rightControls.prepend.bind(rightControls);
rightControls.prepend = (el) => { if (el.id) byId[el.id] = el; return origPrepend(el); };

const bgCalls = [];
const revoked = [];
let blobSeq = 0;
let createDelayMs = 5;
const cuesFromServer = [
  { cue_id: "c1", seq: 0, start: 1.0, end: 3.0, text_en: "One", text_vi: "Một", audio_ready: true, audio_duration: 2.8, suggested_rate: 1.2 },
  { cue_id: "c2", seq: 1, start: 3.2, end: 5.0, text_en: "Two", text_vi: "Hai", audio_ready: true, audio_duration: 1.8, suggested_rate: 1.0 },
];

const chrome = {
  storage: { local: { get: async (d) => ({ ...d }) } },
  runtime: {
    lastError: null,
    onMessage: { addListener() {} },
    sendMessage(msg, cb) {
      bgCalls.push(msg);
      const delay = msg.type === "VIDUB_CREATE_SESSION" ? createDelayMs : 5;
      setTimeout(() => {
        if (msg.type === "VIDUB_CREATE_SESSION") {
          cb({ ok: true, data: { session: { session_id: "sess_" + bgCalls.length, status: "streaming", source_kind: "whisper_chunk", cues_ready: 2 }, cues: cuesFromServer } });
        } else if (msg.type === "VIDUB_FETCH_AUDIO") {
          cb({ ok: true, base64: Buffer.from("ID3fake").toString("base64"), dataUrl: "data:audio/mpeg;base64,SUQzZmFrZQ==" });
        } else if (msg.type === "VIDUB_POLL_CUES") {
          cb({ ok: true, data: { session: { session_id: msg.sessionId, status: "ready", source_kind: "whisper_chunk", cues_ready: 2 }, cues: [] } });
        } else if (msg.type === "VIDUB_SEEK") {
          cb({ ok: true, data: { session: { session_id: msg.sessionId, status: "streaming" }, cues: [] } });
        } else if (msg.type === "VIDUB_CLOSE_SESSION") {
          cb({ ok: true });
        }
      }, delay);
    },
  },
};

const timers = [];
const intervals = [];
const sandbox = {
  window: { location: { href: "https://www.youtube.com/watch?v=abc12345678" }, addEventListener() {} },
  document,
  chrome,
  Audio: FakeAudio,
  URL: Object.assign(URL, {
    createObjectURL: () => `blob:https://www.youtube.com/${++blobSeq}`,
    revokeObjectURL: (u) => revoked.push(u),
  }),
  Blob,
  Uint8Array,
  atob: (s) => Buffer.from(s, "base64").toString("binary"),
  performance,
  requestAnimationFrame: (fn) => setTimeout(() => fn(performance.now()), 10),
  cancelAnimationFrame: (id) => clearTimeout(id),
  setTimeout: (fn, ms) => { const id = setTimeout(fn, ms); timers.push(id); return id; },
  clearTimeout,
  setInterval: (fn, ms) => { const id = setInterval(fn, ms); intervals.push(id); return id; },
  clearInterval,
  console,
};

vm.runInNewContext(code, sandbox);

(async () => {
  await new Promise(r => setTimeout(r, 30));
  const btn = byId["vidub-yt-toggle-btn"];
  assert(btn, "YouTube toggle button must be injected");

  // 0. Rapid double-click toggle during in-flight CREATE must close orphan session!
  createDelayMs = 60;
  btn.dispatch("click", { stopPropagation() {} });
  await new Promise(r => setTimeout(r, 15));
  btn.dispatch("click", { stopPropagation() {} }); // cancel before CREATE returns
  await new Promise(r => setTimeout(r, 90));
  assert(bgCalls.some(c => c.type === "VIDUB_CLOSE_SESSION"), "cancelled in-flight create must close orphan session");
  createDelayMs = 5;

  // 1. Start Live Dub
  btn.dispatch("click", { stopPropagation() {} });
  await new Promise(r => setTimeout(r, 80));

  const dub = createdAudios[0];
  assert(bgCalls.some(c => c.type === "VIDUB_FETCH_AUDIO"), "audio prefetched");

  // 2. Play cue 1 at t = 1.0 -> Blob URL used (CSP safe), volume ducked
  video.currentTime = 1.0;
  await new Promise(r => setTimeout(r, 160));
  assert(dub.src.startsWith("blob:https://www.youtube.com/"), "must use blob URL, got: " + dub.src);
  assert(!dub.paused, "dub audio should be playing");
  assert(video.volume < 0.25, "original volume should be ducked, got: " + video.volume);
  assert(dub.playbackRate > 1.25 && dub.playbackRate <= 1.35, "elastic rate wrong: " + dub.playbackRate);

  // 3. Test mid-cue ratechange to 1.5x when half played
  dub.currentTime = 1.4;
  video.currentTime = 2.1;
  video.playbackRate = 1.5;
  video.dispatch("ratechange");
  assert(dub.playbackRate > 1.8 && dub.playbackRate <= 2.05, "mid-cue 1.5x rate wrong: " + dub.playbackRate);

  // 4. End cue 1 with gap -> background original volume stays STABLY ducked (no loud/soft pumping!)
  video.playbackRate = 1.0;
  dub.ended = true;
  dub.onended();
  await new Promise(r => setTimeout(r, 420));
  assert(video.volume < 0.25, "original volume must stay stably ducked between cues! volume=" + video.volume);

  // 5. Cue 2 plays cleanly while background stays locked at bgVolume (no exponential decay!)
  video.currentTime = 3.3;
  await new Promise(r => setTimeout(r, 180));
  assert(dub.src.startsWith("blob:"), "cue 2 should play");
  assert(video.volume < 0.25, "cue 2 should keep volume ducked");
  dub.ended = true;
  dub.onended();
  await new Promise(r => setTimeout(r, 220));
  assert(video.volume < 0.25, "original volume must stay stably ducked after cue 2! volume=" + video.volume);

  // 6. Test seeked AFTER syncTick already saw new currentTime (the race bug!)
  const seeksBefore = bgCalls.filter(c => c.type === "VIDUB_SEEK").length;
  video.currentTime = 1.0;
  await new Promise(r => setTimeout(r, 130));
  video.dispatch("seeked");
  await new Promise(r => setTimeout(r, 260));
  const seeksAfter = bgCalls.filter(c => c.type === "VIDUB_SEEK").length;
  assert(seeksAfter > seeksBefore, "seeked MUST send VIDUB_SEEK even after syncTick ran!");
  assert(!dub.paused && dub.src.startsWith("blob:"), "rewound cue 1 must replay!");

  // 7. Test YouTube Ad interruption stops dub & restores full baseVolume
  player.classList.add("ad-showing");
  await new Promise(r => setTimeout(r, 380));
  assert(dub.paused && dub.src === "", "ad must stop active dub cue");
  assert(video.volume > 0.95, "ad must restore full baseVolume! volume=" + video.volume);
  player.classList.remove("ad-showing");

  // 8. Stop live dub -> revokes Blob URLs, restores full baseVolume & sends CLOSE
  const closesBefore = bgCalls.filter(c => c.type === "VIDUB_CLOSE_SESSION").length;
  btn.dispatch("click", { stopPropagation() {} });
  await new Promise(r => setTimeout(r, 380));
  assert(video.volume > 0.95, "stop must restore full baseVolume! volume=" + video.volume);
  assert(revoked.length >= 2, "must revoke blob URLs on stop, revoked=" + revoked.length);
  assert(bgCalls.filter(c => c.type === "VIDUB_CLOSE_SESSION").length > closesBefore, "must close backend session");

  intervals.forEach(clearInterval);
  timers.forEach(clearTimeout);
})().catch(e => {
  console.error(e);
  process.exit(1);
});
''',
        encoding="utf-8",
    )

    proc = subprocess.run(
        [node_exe, str(harness), str(content_js)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"content.js behavioral test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_heartbeat_never_kills_slow_bootstrap_or_loops_on_error(tmp_path: Path) -> None:
    sample_bytes = make_tone_wav(tmp_path / "hb.wav", duration=0.8, freq=480.0).read_bytes()
    resolve_release = threading.Event()
    resolve_started = threading.Event()
    resolve_calls = {"n": 0}

    def slow_resolver(url, **_kwargs):
        resolve_calls["n"] += 1
        resolve_started.set()
        resolve_release.wait(timeout=2.0)
        return ResolvedLiveMedia(
            url=url,
            title="Slow Bootstrap Video",
            channel="Ch",
            description="",
            duration=20.0,
            source_kind="whisper_chunk",
            audio_url="https://example.com/a.m4a",
        )

    def fake_extractor(audio_source, start_sec, duration_sec, out_wav, http_headers=None):
        make_tone_wav(out_wav, duration=1.0, freq=440.0)
        return out_wav

    def fake_transcriber(wav_path, **_kwargs):
        return [Segment(index=0, start=1.0, end=3.0, text_en="Bootstrap survived heartbeat.")]

    def fake_translator(segments, **_kwargs):
        return [s.model_copy(update={"text_vi": "Câu đầu không bị ngắt bởi heartbeat."}) for s in segments]

    def fake_tts(text, voice, out_mp3):
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_bytes)
        return 0.8

    app = create_app(jobs_root=tmp_path / "jobs", live_root=tmp_path / "live_hb")
    app.state.live_manager = LiveSessionManager(
        live_root=tmp_path / "live_hb",
        resolver_fn=slow_resolver,
        chunk_extractor_fn=fake_extractor,
        transcriber_fn=fake_transcriber,
        translator_fn=fake_translator,
        tts_fn=fake_tts,
    )
    client = TestClient(app)

    r = client.post("/api/live/sessions", json={"url": "https://www.youtube.com/watch?v=slowBoot01"})
    assert r.status_code == 200
    sid = r.json()["session"]["session_id"]
    gen_initial = r.json()["session"]["generation"]
    assert resolve_started.wait(timeout=2.0)

    # Fire passive heartbeats at 4.5s, 8.5s, 12.0s WHILE initial bootstrap is still in progress!
    for hb_pos in (4.5, 8.5, 12.0):
        r_hb = client.post(
            f"/api/live/sessions/{sid}/seek",
            json={"position": hb_pos, "playback_rate": 1.0, "force_rebuffer": False, "include_cues": False},
        )
        assert r_hb.status_code == 200
        assert r_hb.json()["cues"] == []
        assert r_hb.json()["session"]["generation"] == gen_initial, (
            f"Passive heartbeat at {hb_pos}s erroneously killed in-flight bootstrap worker!"
        )

    resolve_release.set()
    for _ in range(50):
        st = client.get(f"/api/live/sessions/{sid}").json()
        if st["session"]["status"] == "ready":
            break
        time.sleep(0.05)

    assert st["session"]["status"] == "ready"
    assert resolve_calls["n"] == 1
    assert len(st["cues"]) >= 1
    client.delete(f"/api/live/sessions/{sid}")

    # Verify passive heartbeat NEVER loops an errored session, whereas force_rebuffer=True DOES retry
    fail_calls = {"n": 0}

    def failing_resolver(url, **_kwargs):
        fail_calls["n"] += 1
        raise RuntimeError("Invalid API key")

    mgr_err = LiveSessionManager(live_root=tmp_path / "live_err", resolver_fn=failing_resolver)
    sess_err = mgr_err.create_session(LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=errLoop001"))
    for _ in range(50):
        if sess_err.snapshot().status == "error":
            break
        time.sleep(0.03)
    assert sess_err.snapshot().status == "error"
    err_gen = sess_err.snapshot().generation

    # Passive heartbeat MUST NOT restart errored session
    info_hb = sess_err.seek(5.0, force_rebuffer=False)
    assert info_hb.generation == err_gen
    assert fail_calls["n"] == 1

    # Explicit user seek (force_rebuffer=True) DOES retry
    info_retry = sess_err.seek(5.0, force_rebuffer=True)
    assert info_retry.generation > err_gen
    mgr_err.close_session(sess_err.session_id)


def test_backward_seek_avoids_duplicate_overlapping_cues_and_future_context(tmp_path: Path) -> None:
    sample_bytes = make_tone_wav(tmp_path / "bk.wav", duration=0.8, freq=500.0).read_bytes()
    extracted_ranges: list[tuple[float, float]] = []
    seen_contexts: list[tuple[float, list[tuple[str, str]]]] = []

    def fake_resolver(url, **_kwargs):
        return ResolvedLiveMedia(
            url=url,
            title="Backward Seek Test",
            channel="Ch",
            description="",
            duration=60.0,
            source_kind="whisper_chunk",
            audio_url="https://example.com/a.m4a",
        )

    def fake_extractor(audio_source, start_sec, duration_sec, out_wav, http_headers=None):
        extracted_ranges.append((round(start_sec, 1), round(start_sec + duration_sec, 1)))
        make_tone_wav(out_wav, duration=1.0, freq=440.0)
        return out_wav

    def fake_transcriber(wav_path, *, total_duration, **_kwargs):
        # Emit a segment near start AND a segment near end of the chunk (to test boundary overlap filtering)
        return [
            Segment(index=0, start=1.0, end=3.5, text_en="Early chunk sentence."),
            Segment(index=1, start=max(4.0, total_duration - 0.8), end=total_duration, text_en="Boundary overlap sentence."),
        ]

    def fake_translator(segments, **kwargs):
        seen_contexts.append((segments[0].start, list(kwargs.get("previous_context") or [])))
        return [s.model_copy(update={"text_vi": f"VI@{s.start:.1f}: {s.text_en}"}) for s in segments]

    def fake_tts(text, voice, out_mp3):
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_bytes)
        return 0.8

    mgr = LiveSessionManager(
        live_root=tmp_path / "live_bk",
        resolver_fn=fake_resolver,
        chunk_extractor_fn=fake_extractor,
        transcriber_fn=fake_transcriber,
        translator_fn=fake_translator,
        tts_fn=fake_tts,
    )
    # Start at 40s so [40..60s] becomes cached
    sess = mgr.create_session(LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=backSeek01", start_time=40.0))
    for _ in range(60):
        if sess.snapshot().status == "ready":
            break
        time.sleep(0.05)
    assert sess.snapshot().status == "ready"
    cached_40_plus = [c for c in sess.get_cues_after(-1) if c.start >= 40.0]
    assert len(cached_40_plus) >= 1

    # Now seek backward to 25.0s -> must NOT send future 40s+ cues as context, and must NOT duplicate 40s+ cues!
    sess.seek(25.0, force_rebuffer=True)
    for _ in range(60):
        cues = sess.get_cues_after(-1)
        if any(25.0 <= c.start < 40.0 for c in cues) and sess.snapshot().status == "ready":
            break
        time.sleep(0.05)

    assert sess.snapshot().status == "ready"
    # Translator calls for start < 40.0 must NEVER receive future (40s+) cues as previous_context!
    early_contexts = [ctx for st_time, ctx in seen_contexts if st_time < 40.0]
    assert early_contexts, "Expected translation call for [25..40s]"
    for ctx in early_contexts:
        for _en, vi in ctx:
            assert not vi.startswith("VI@4"), f"Future cue leaked into backward-seek context: {ctx}"

    # Chunks starting at 25s must stop near 41s (clamped to cached range), NOT re-extract [40..60s]
    post_seek_ranges = [r for r in extracted_ranges if r[0] < 40.0]
    assert post_seek_ranges and all(end <= 42.0 for _start, end in post_seek_ranges), f"Re-extracted cached range: {post_seek_ranges}"

    # No duplicate overlapping cues in [40..60s]
    all_cues = sorted(sess.get_cues_after(-1), key=lambda c: c.start)
    for prev_c, curr_c in zip(all_cues, all_cues[1:]):
        assert abs(curr_c.start - prev_c.start) >= 0.35, f"Duplicate overlapping cues emitted: {prev_c} vs {curr_c}"
    mgr.close_session(sess.session_id)


def test_full_disk_cache_reopen_works_offline_and_idle_reap(tmp_path: Path) -> None:
    sample_bytes = make_tone_wav(tmp_path / "off.wav", duration=0.7, freq=460.0).read_bytes()
    live_root = tmp_path / "live_offline"
    req = LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=offlineOk1")

    from app.services.live_session import make_live_cache_key

    key = make_live_cache_key(
        req.url, req.voice, req.source_mode, req.translator, req.whisper_model, req.source_language
    )
    sdir = live_root / key
    (sdir / "audio").mkdir(parents=True, exist_ok=True)
    (sdir / "audio" / "c_00001000_cachedfull.mp3").write_bytes(sample_bytes)
    (sdir / "meta.json").write_text(
        json.dumps(
            {
                "session_id": key,
                "url": req.url,
                "title": "Offline Cached Video",
                "duration": 20.0,
                "source_kind": "whisper_chunk",
                "voice": req.voice,
                "translator_mode": req.translator,
                "covered_ranges": [[0.0, 20.0]],
            }
        ),
        encoding="utf-8",
    )
    (sdir / "cues.json").write_text(
        json.dumps(
            [
                {
                    "cue_id": "c_00001000_cachedfull",
                    "seq": 0,
                    "start": 1.0,
                    "end": 5.0,
                    "text_en": "Cached completely.",
                    "text_vi": "Đã lưu cache đầy đủ.",
                    "audio_ready": True,
                    "audio_duration": 0.7,
                    "suggested_rate": 1.0,
                    "source_kind": "whisper_chunk",
                }
            ]
        ),
        encoding="utf-8",
    )

    def offline_resolver(*_args, **_kwargs):
        raise RuntimeError("Should NOT call yt-dlp when 100% cached!")

    mgr = LiveSessionManager(live_root=live_root, resolver_fn=offline_resolver)
    sess = mgr.create_session(req)
    for _ in range(50):
        if sess.snapshot().status in {"ready", "error"}:
            break
        time.sleep(0.03)

    assert sess.snapshot().status == "ready"
    assert len(sess.get_cues_after(-1)) == 1

    # Simulate idle TTL expiration -> next create_session must reap the abandoned session
    sess.last_activity -= 3600.0
    assert sess.is_idle() is True
    sess2 = mgr.create_session(LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=anotherVid2"))
    assert sess.closed is True
    mgr.close_all()
    assert sess2.closed is True


def test_manual_sub_covers_intro_gaps_and_rejects_asr_marker_and_preserves_math_vtt(tmp_path: Path) -> None:
    from app.services.live_media import _select_manual_sub_track

    # Reject track URL containing kind=asr even if present in subtitles dict
    bad_subs = {
        "en": [
            {"ext": "vtt", "url": "https://www.youtube.com/api/timedtext?lang=en&kind=asr"},
        ]
    }
    assert _select_manual_sub_track(bad_subs, "en") is None

    # Preserve math inequality operators while stripping actual WebVTT tags
    vtt_math = """WEBVTT

00:00.500 --> 00:02.500
<c>When x < 5 and y > 2</c>, we return <i>true</i>.
"""
    parsed = parse_vtt_to_segments(vtt_math)
    assert len(parsed) == 1
    assert parsed[0].text_en == "When x < 5 and y > 2, we return true."

    # Stitch preserves short continuation after trimming repeated prefix (>65% raw overlap!)
    stitched = stitch_chunk_segments(
        last_emitted_end=13.8,
        last_emitted_text="Now we are going to build",
        chunk_segments=[
            Segment(index=0, start=0.5, end=4.0, text_en="Now we are going to build a new compiler."),
        ],
        chunk_start=12.0,
    )
    assert len(stitched) == 1
    assert stitched[0].text_en == "a new compiler."

    # Manual sub with 20s musical intro and 15s silence gap marks full timeline covered
    sample_bytes = make_tone_wav(tmp_path / "m.wav", duration=0.7, freq=480.0).read_bytes()
    manual_segs = [
        Segment(index=0, start=20.0, end=25.0, text_en="Speech starts after intro."),
        Segment(index=1, start=40.0, end=45.0, text_en="Speech resumes after gap."),
    ]
    mgr = LiveSessionManager(
        live_root=tmp_path / "live_gaps",
        resolver_fn=lambda url, **_: ResolvedLiveMedia(
            url=url,
            title="Intro Gap Video",
            channel="Ch",
            description="",
            duration=60.0,
            source_kind="manual_sub",
            manual_segments=manual_segs,
        ),
        translator_fn=lambda segs, **_: [s.model_copy(update={"text_vi": s.text_en}) for s in segs],
        tts_fn=lambda text, voice, out_mp3: (out_mp3.parent.mkdir(parents=True, exist_ok=True), out_mp3.write_bytes(sample_bytes), 0.7)[2],
    )
    sess = mgr.create_session(LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=introGap01"))
    for _ in range(50):
        if sess.snapshot().status == "ready":
            break
        time.sleep(0.05)
    assert sess.snapshot().status == "ready"
    gen_ready = sess.snapshot().generation

    # Seeking into intro (2s), middle gap (30s), or outro (55s) must NOT restart worker!
    for pos in (2.0, 30.0, 55.0):
        assert sess.seek(pos, force_rebuffer=False).generation == gen_ready
    mgr.close_all()


def test_transcriber_cancel_check_and_translator_duplicate_indices(tmp_path: Path, monkeypatch) -> None:
    from app.services.transcriber import transcribe_audio
    from app.services.translator import _parse_llm_json_mapping

    wav = make_tone_wav(tmp_path / "cancel.wav", duration=2.0, freq=400.0, amplitude=8000, sample_rate=16000)
    yielded = {"n": 0}
    cancelled = {"flag": False}

    class _Seg:
        def __init__(self, s, e, t, nsp=0.1, lp=-0.2):
            self.start = s
            self.end = e
            self.text = t
            self.no_speech_prob = nsp
            self.avg_logprob = lp
            self.compression_ratio = 1.2

    class _CancelModel:
        def transcribe(self, audio, **kwargs):
            def _gen():
                for i in range(5):
                    yielded["n"] += 1
                    if i == 1:
                        cancelled["flag"] = True
                    yield _Seg(i * 0.3, i * 0.3 + 0.25, f"Word {i}")

            return _gen(), SimpleNamespace(duration=2.0)

    monkeypatch.setattr("app.services.transcriber.get_whisper_model", lambda size: _CancelModel())
    out = transcribe_audio(wav, model_size="tiny", total_duration=2.0, cancel_check=lambda: cancelled["flag"])
    assert out == []
    assert yielded["n"] == 2  # Stopped early instead of decoding all 5

    # VAD-on music hallucination filter
    class _HallucinationModel:
        def transcribe(self, audio, **kwargs):
            return iter([_Seg(0.0, 1.0, "Thank you for watching.", nsp=0.91, lp=-1.25)]), SimpleNamespace(duration=2.0)

    monkeypatch.setattr("app.services.transcriber.get_whisper_model", lambda size: _HallucinationModel())
    assert transcribe_audio(wav, model_size="tiny", total_duration=2.0) == []

    # Malformed extra id in LLM JSON must NOT break valid translations
    parsed = _parse_llm_json_mapping(
        '{"translations": [{"id": "bogus", "vi": "ignore"}, {"id": 0, "vi": "Xin chào"}, {"id": 1, "vi": "Tạm biệt"}]}',
        [0, 1],
    )
    assert parsed == {0: "Xin chào", 1: "Tạm biệt"}

    # Duplicate seg.index in translate_streaming_window(mode="llm") must NOT collide
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        items = json.loads(body["messages"][1]["content"])["items"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"translations": [{"id": it["id"], "vi": f"VI:{it['en']}"} for it in items]}
                            )
                        }
                    }
                ]
            },
        )

    orig_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **kw: orig_client(*a, **{**kw, "transport": httpx.MockTransport(handler)}),
    )
    dup_segs = [
        Segment(index=0, start=0.0, end=1.0, text_en="First line"),
        Segment(index=0, start=1.2, end=2.2, text_en="Second line"),
    ]
    translated = translate_streaming_window(
        dup_segs,
        mode="llm",
        llm_api_key="k",
        llm_base_url="https://api.example.com/v1",
        llm_model="m",
    )
    assert [s.text_vi for s in translated] == ["VI:First line", "VI:Second line"]


def test_extension_background_and_content_js_edge_cases(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import pytest

    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("node not installed")

    ext_dir = Path(__file__).resolve().parent.parent / "extension"
    bg_js = ext_dir / "background.js"
    content_js = ext_dir / "content.js"

    # 1. Execute background.js in Node VM
    bg_harness = tmp_path / "test_bg_harness.js"
    bg_harness.write_text(
        r'''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const code = fs.readFileSync(process.argv[2], "utf8");
let messageListener = null;
const openedTabs = [];
const fetchLog = [];

const sandbox = {
  URL,
  Uint8Array,
  AbortController,
  setTimeout,
  clearTimeout,
  btoa: (s) => Buffer.from(s, "binary").toString("base64"),
  chrome: {
    storage: { local: { get: async (d) => ({ ...d, serverUrl: "127.0.0.1:8088/" }) } },
    tabs: { create: (opts) => openedTabs.push(opts) },
    runtime: { onMessage: { addListener: (fn) => { messageListener = fn; } } },
  },
  fetch: async (url, opts) => {
    fetchLog.push({ url, method: opts.method });
    if (url.endsWith("/api/live/health")) {
      return { ok: true, status: 200, json: async () => ({ ok: true }) };
    }
    if (url.includes("/cues/missing")) {
      return { ok: false, status: 404, json: async () => ({ detail: "Not found" }) };
    }
    if (url.includes("/audio")) {
      const buf = Buffer.from("MP3DATA");
      return { ok: true, status: 200, arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) };
    }
    if (url.endsWith("/export")) {
      return { ok: true, status: 200, json: async () => ({ job_id: "j1", studio_url: "http://127.0.0.1:8088/?job=j1" }) };
    }
    throw new TypeError("Failed to fetch");
  },
  console,
};

vm.runInNewContext(code, sandbox);

function callBg(msg) {
  return new Promise((resolve) => messageListener(msg, {}, resolve));
}

(async () => {
  // Normalizes bare host:port without http://
  const h = await callBg({ type: "VIDUB_HEALTH" });
  assert.strictEqual(h.ok, true);
  assert.strictEqual(h.serverUrl, "http://127.0.0.1:8088");

  // Preserves HTTP 404 status for content.js auto-recovery
  const r404 = await callBg({ type: "VIDUB_POLL_CUES", sessionId: "s1", afterSeq: -1, serverUrl: "http://127.0.0.1:8088" });
  // Trigger actual 404 path
  const rAudio404 = await callBg({ type: "VIDUB_FETCH_AUDIO", sessionId: "s1", cueId: "missing" });
  assert.strictEqual(rAudio404.ok, false);
  assert.strictEqual(rAudio404.status, 404);

  // Network error mentions custom serverUrl, NOT hardcoded 8000
  assert.strictEqual(r404.ok, false);
  assert(r404.error.includes("127.0.0.1:8088"), "Error must cite custom serverUrl: " + r404.error);

  // Audio fetch returns base64
  const rAud = await callBg({ type: "VIDUB_FETCH_AUDIO", sessionId: "s1", cueId: "c1" });
  assert.strictEqual(rAud.ok, true);
  assert.strictEqual(Buffer.from(rAud.base64, "base64").toString("utf8"), "MP3DATA");

  // Export opens studio_url tab
  const rExp = await callBg({ type: "VIDUB_EXPORT_MP4", sessionId: "s1" });
  assert.strictEqual(rExp.ok, true);
  assert.strictEqual(openedTabs.length, 1);
  assert.strictEqual(openedTabs[0].url, "http://127.0.0.1:8088/?job=j1");
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
''',
        encoding="utf-8",
    )
    proc_bg = subprocess.run([node_exe, str(bg_harness), str(bg_js)], capture_output=True, text=True, timeout=15)
    assert proc_bg.returncode == 0, f"background.js test failed:\n{proc_bg.stdout}\n{proc_bg.stderr}"

    # 2. Test new content.js edge cases: defaultPlaybackRate, Cue 2 leftover currentTime, baseVolume===0, waiting/playing, error stops active, 404 auto-recover, storage.onChanged dedup
    c_harness = tmp_path / "test_content_edge_harness.js"
    c_harness.write_text(
        r'''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const code = fs.readFileSync(process.argv[2], "utf8");

class FakeClassList {
  constructor() { this.set = new Set(); }
  add(...xs) { xs.forEach(x => this.set.add(x)); }
  remove(...xs) { xs.forEach(x => this.set.delete(x)); }
  contains(x) { return this.set.has(x); }
}
class FakeElement {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.id = "";
    this.className = "";
    this.classList = new FakeClassList();
    this.children = [];
    this.listeners = {};
    this.textContent = "";
  }
  appendChild(el) { this.children.push(el); return el; }
  prepend(el) { this.children.unshift(el); return el; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  dispatch(ev, arg = {}) { (this.listeners[ev] || []).forEach(fn => fn(arg)); }
  querySelector(sel) {
    if (sel === ".vidub-btn-pill") return this.children.find(c => c.className.includes("vidub-btn-pill")) || null;
    if (sel === "span") return this.children.find(c => c.tagName === "SPAN") || null;
    return null;
  }
}
class FakeVideo extends FakeElement {
  constructor() {
    super("video");
    this._vol = 0.0; // Start at 0% volume to test falsy 0 bug!
    this.muted = false;
    this.paused = false;
    this.ended = false;
    this.readyState = 4;
    this.currentTime = 0;
    this.playbackRate = 1.0;
  }
  get volume() { return this._vol; }
  set volume(v) { this._vol = v; setTimeout(() => this.dispatch("volumechange"), 2); }
}

let dub = null;
class FakeAudio {
  constructor() {
    this.src = "";
    this.preload = "";
    this.preservesPitch = true;
    this.defaultPlaybackRate = 1.0;
    this.playbackRate = 1.0;
    this.volume = 1.0;
    this.muted = false;
    this.paused = true;
    this.ended = false;
    this.currentTime = 0;
    this.onended = null;
    this.onerror = null;
    dub = this;
  }
  removeAttribute(a) { if (a === "src") { this.src = ""; this.currentTime = 0; } }
  pause() { this.paused = true; }
  play() { this.paused = false; this.ended = false; return Promise.resolve(); }
}

const video = new FakeVideo();
const player = new FakeElement("div");
const rightControls = new FakeElement("div");
const byId = {};
const origAppend = player.appendChild.bind(player);
player.appendChild = (el) => { if (el.id) byId[el.id] = el; return origAppend(el); };
const origPrepend = rightControls.prepend.bind(rightControls);
rightControls.prepend = (el) => { if (el.id) byId[el.id] = el; return origPrepend(el); };

let storageData = { voice: "vi-VN-HoaiMyNeural", maxSpeed: 1.35 };
const storageListeners = [];
const runtimeListeners = [];
const bgCalls = [];
let pollMode = "ok";
let createCount = 0;

const cues = [
  { cue_id: "c1", seq: 0, start: 1.0, end: 2.5, text_en: "One", text_vi: "Một", audio_ready: true, audio_duration: 2.0 },
  { cue_id: "c2", seq: 1, start: 2.6, end: 4.0, text_en: "Two", text_vi: "Hai", audio_ready: true, audio_duration: 2.5 },
];

const chrome = {
  storage: {
    local: { get: async (d) => ({ ...d, ...storageData }) },
    onChanged: { addListener: (fn) => storageListeners.push(fn) },
  },
  runtime: {
    lastError: null,
    onMessage: { addListener: (fn) => runtimeListeners.push(fn) },
    sendMessage(msg, cb) {
      bgCalls.push(msg);
      setTimeout(() => {
        if (msg.type === "VIDUB_CREATE_SESSION") {
          createCount += 1;
          cb({ ok: true, data: { session: { session_id: "s" + createCount, status: "streaming", source_kind: "whisper_chunk", cues_ready: 2 }, cues } });
        } else if (msg.type === "VIDUB_FETCH_AUDIO") {
          cb({ ok: true, base64: Buffer.from("ID3").toString("base64") });
        } else if (msg.type === "VIDUB_POLL_CUES") {
          if (pollMode === "404") {
            pollMode = "ok";
            cb({ ok: false, status: 404, error: "Not found" });
          } else if (pollMode === "error") {
            cb({ ok: true, data: { session: { session_id: msg.sessionId, status: "error", error: "Bad API key" }, cues: [] } });
          } else {
            cb({ ok: true, data: { session: { session_id: msg.sessionId, status: "streaming", source_kind: "whisper_chunk", cues_ready: 2 }, cues: [] } });
          }
        } else {
          cb({ ok: true });
        }
      }, 5);
    },
  },
};

const timers = [], intervals = [];
vm.runInNewContext(code, {
  window: { location: { href: "https://www.youtube.com/live/liveVid1234" }, addEventListener() {} },
  document: {
    title: "Live Stream - YouTube",
    createElement: (t) => new FakeElement(t),
    getElementById: (id) => byId[id] || null,
    querySelector: (s) => (s === "video.html5-main-video" ? video : s === "#movie_player" ? player : s === ".ytp-right-controls" ? rightControls : null),
    addEventListener() {},
  },
  chrome,
  Audio: FakeAudio,
  URL: Object.assign(URL, { createObjectURL: () => "blob:https://www.youtube.com/1", revokeObjectURL() {} }),
  Blob, Uint8Array, atob: (s) => Buffer.from(s, "base64").toString("binary"),
  performance,
  requestAnimationFrame: (fn) => setTimeout(() => fn(performance.now()), 5),
  cancelAnimationFrame: clearTimeout,
  setTimeout: (fn, ms) => { const id = setTimeout(fn, ms); timers.push(id); return id; },
  clearTimeout,
  setInterval: (fn, ms) => { const id = setInterval(fn, ms); intervals.push(id); return id; },
  clearInterval,
  console,
});

(async () => {
  await new Promise(r => setTimeout(r, 30));
  const btn = byId["vidub-yt-toggle-btn"];
  btn.dispatch("click", { stopPropagation() {} });
  await new Promise(r => setTimeout(r, 70));

  // 1. baseVolume === 0 MUST keep dub.volume === 0 (NOT 1.0!)
  video.currentTime = 1.0;
  await new Promise(r => setTimeout(r, 150));
  assert.strictEqual(dub.volume, 0, "baseVolume=0 must yield dub.volume=0, got " + dub.volume);
  assert.strictEqual(dub.defaultPlaybackRate, dub.playbackRate, "defaultPlaybackRate must match playbackRate");
  assert(dub.playbackRate > 1.2, "Cue 1 should be tempo-locked: " + dub.playbackRate);

  // 2. waiting pauses dubAudio, playing resumes it
  video.dispatch("waiting");
  assert.strictEqual(dub.paused, true, "waiting must pause dubAudio");
  video.dispatch("playing");
  assert.strictEqual(dub.paused, false, "playing must resume dubAudio");

  // 3. Simulate Cue 1 finishing right before Cue 2 with leftover dub.currentTime = 2.0
  dub.currentTime = 2.0;
  video.currentTime = 2.55;
  dub.ended = true;
  dub.onended();
  await new Promise(r => setTimeout(r, 50));
  assert(dub.playbackRate > 1.25, "Cue 2 rate must ignore Cue 1 leftover currentTime! got " + dub.playbackRate);
  assert.strictEqual(dub.defaultPlaybackRate, dub.playbackRate);

  // 4. Simultaneous chrome.storage.onChanged + VIDUB_SETTINGS_UPDATED triggers ONLY ONE restart
  const createsBeforeSettings = createCount;
  storageData.voice = "vi-VN-NamMinhNeural";
  storageListeners.forEach(fn => fn({ voice: { newValue: "vi-VN-NamMinhNeural" } }, "local"));
  runtimeListeners.forEach(fn => fn({ type: "VIDUB_SETTINGS_UPDATED" }));
  await new Promise(r => setTimeout(r, 80));
  assert.strictEqual(createCount, createsBeforeSettings + 1, "Dual settings signals must NOT double-restart!");

  // 5. HTTP 404 poll auto-recovers session once
  const createsBefore404 = createCount;
  pollMode = "404";
  await new Promise(r => setTimeout(r, 600));
  assert.strictEqual(createCount, createsBefore404 + 1, "404 poll must auto-recover session!");

  // 6. Backend status="error" stops session cleanly (no further polls/heartbeats)
  pollMode = "error";
  await new Promise(r => setTimeout(r, 600));
  const pollsAfterErr = bgCalls.filter(c => c.type === "VIDUB_POLL_CUES").length;
  await new Promise(r => setTimeout(r, 600));
  assert.strictEqual(bgCalls.filter(c => c.type === "VIDUB_POLL_CUES").length, pollsAfterErr, "status=error must stop polling!");

  intervals.forEach(clearInterval);
  timers.forEach(clearTimeout);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
''',
        encoding="utf-8",
    )
    proc_c = subprocess.run([node_exe, str(c_harness), str(content_js)], capture_output=True, text=True, timeout=20)
    assert proc_c.returncode == 0, f"content.js edge-case test failed:\n{proc_c.stdout}\n{proc_c.stderr}"

    # 3. Execute popup.js against actual popup.html element IDs in Node VM
    popup_html = ext_dir / "popup.html"
    popup_js = ext_dir / "popup.js"
    p_harness = tmp_path / "test_popup_harness.js"
    p_harness.write_text(
        r'''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const html = fs.readFileSync(process.argv[2], "utf8");
const js = fs.readFileSync(process.argv[3], "utf8");
const ids = [...html.matchAll(/id="([^"]+)"/g)].map(m => m[1]);
const els = {};
for (const id of ids) {
  els[id] = {
    id, value: "", checked: false, textContent: "", className: "",
    classList: { add() {}, remove() {} },
    listeners: {},
    addEventListener(e, fn) { (this.listeners[e] ||= []).push(fn); },
  };
}
let saved = null;
const healthCalls = [];
vm.runInNewContext(js, {
  URL,
  document: { getElementById: (id) => els[id] || null },
  setTimeout: () => 0,
  chrome: {
    storage: {
      local: {
        get: async (d) => ({ ...d }),
        set: async (obj) => { saved = obj; },
      },
    },
    runtime: {
      lastError: null,
      sendMessage(msg, cb) {
        healthCalls.push(msg);
        cb({ ok: true, data: { ok: true, has_env_llm_key: false } });
      },
    },
    tabs: {
      query(_q, cb) { cb([{ id: 1 }]); },
      sendMessage(_id, _m, cb) { if (cb) cb(); },
    },
  },
  console,
});

setTimeout(async () => {
  try {
    assert.strictEqual(els.serverUrl.value, "http://127.0.0.1:8000");
    assert.strictEqual(els["status-dot"].textContent, "🟢 Đã kết nối");
    els.serverUrl.value = "127.0.0.1:8088/";
    els.translatorPreset.value = "groq";
    els.translatorPreset.listeners.change[0]();
    assert.strictEqual(els.llmModel.value, "llama-3.3-70b-versatile");
    await els.saveBtn.listeners.click[0]();
    assert.strictEqual(saved.serverUrl, "http://127.0.0.1:8088");
    assert.strictEqual(saved.translator, "llm");
    assert.strictEqual(saved.llmModel, "llama-3.3-70b-versatile");
    assert.strictEqual(healthCalls.length, 2);
    assert.strictEqual(healthCalls[1].serverUrl, "http://127.0.0.1:8088");
  } catch (err) {
    console.error(err);
    process.exit(1);
  }
}, 30);
''',
        encoding="utf-8",
    )
    proc_p = subprocess.run([node_exe, str(p_harness), str(popup_html), str(popup_js)], capture_output=True, text=True, timeout=15)
    assert proc_p.returncode == 0, f"popup.js behavioral test failed:\n{proc_p.stdout}\n{proc_p.stderr}"


def test_trim_and_measure_tts_mp3_real_ffmpeg(tmp_path: Path) -> None:
    from app.services.ffmpeg_utils import export_audio_mp3
    from app.services.live_media import trim_and_measure_tts_mp3

    tone_wav = make_tone_wav(
        tmp_path / "tone_padded.wav",
        duration=1.0,
        freq=520.0,
        leading_silence=0.4,
        trailing_silence=0.4,
    )
    raw_mp3 = tmp_path / "raw.mp3"
    export_audio_mp3(tone_wav, raw_mp3, bitrate="128k")

    out_dir = tmp_path / "audio_out"
    out_mp3 = out_dir / "c_00014417_test.mp3"
    dur = trim_and_measure_tts_mp3(raw_mp3, out_mp3)

    assert out_mp3.exists()
    assert out_mp3.stat().st_size > 0
    assert 0.85 <= dur <= 1.25
    assert list(out_dir.glob("*.tmp*")) == []


def test_translate_streaming_window_auto_recovers_from_deprecated_model_404(monkeypatch) -> None:
    requested_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        requested_models.append(model)
        if model == "gemini-2.5-flash":
            return httpx.Response(
                404,
                json=[
                    {
                        "error": {
                            "code": 404,
                            "message": (
                                "This model models/gemini-2.5-flash is no longer available to new users. "
                                "Please update your code to use models/gemini-3.5-flash-lite for the latest "
                                "features and improvements."
                            ),
                        }
                    }
                ],
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"translations": [{"id": 0, "vi": "Xin chào thế giới!"}]},
                                ensure_ascii=False,
                            )
                        }
                    }
                ]
            },
        )

    orig_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **kw: orig_client(*a, **{**kw, "transport": httpx.MockTransport(handler)}),
    )

    segs = [Segment(index=0, start=0.0, end=2.0, text_en="Hello world!")]
    out = translate_streaming_window(
        segs,
        mode="llm",
        llm_api_key="test-key",
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        llm_model="gemini-2.5-flash",
    )

    assert requested_models == ["gemini-2.5-flash", "gemini-3.5-flash-lite"]
    assert out[0].text_vi == "Xin chào thế giới!"


def test_favicon_endpoint_returns_200(tmp_path: Path) -> None:
    app = create_app(jobs_root=tmp_path / "jobs")
    client = TestClient(app)
    resp = client.get("/favicon.ico")
    assert resp.status_code == 200

