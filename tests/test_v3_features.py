from __future__ import annotations

import array
import base64
import json
import math
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import LiveSessionCreateRequest, Segment
from app.services.ffmpeg_utils import export_audio_mp3, probe_media
from app.services.live_media import (
    ResolvedLiveMedia,
    build_whisper_initial_prompt,
    trim_and_measure_tts_mp3,
)
from app.services.live_session import (
    BOOTSTRAP_CHUNK_SEC,
    LiveSessionManager,
    make_live_cache_key,
)
from app.services.speaker import (
    FEMALE_VOICE,
    MALE_VOICE,
    assign_speaker_voices,
    estimate_segment_pitch_hz,
)
from app.services.translator import translate_streaming_window
from app.services.tts import synthesize_text
from tests.conftest import make_tone_wav


def _write_multi_tone_wav_16k(path: Path, blocks: list[tuple[float, Optional[float]]], sample_rate: int = 16000) -> Path:
    """Create a 16-bit mono 16kHz WAV composed of (duration_sec, freq_hz_or_None_for_silence) blocks."""
    samples = array.array("h")
    amplitude = 14000
    for duration, freq in blocks:
        n = int(round(duration * sample_rate))
        if freq is None or freq <= 0:
            samples.extend([0] * n)
        else:
            for i in range(n):
                val = int(amplitude * math.sin(2.0 * math.pi * freq * i / sample_rate))
                samples.append(val)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return path


def test_speaker_f0_pitch_detection_hysteresis_and_clusters(tmp_path: Path) -> None:
    wav_path = _write_multi_tone_wav_16k(
        tmp_path / "speakers.wav",
        [
            (1.0, 120.0),  # Male F0
            (1.0, 170.0),  # Ambiguous [165..175] -> retain Male
            (1.0, 220.0),  # Female F0
            (1.0, None),   # Silence -> None, retain Female
            (1.0, 170.0),  # Ambiguous [165..175] -> retain Female
        ],
    )

    f0_male = estimate_segment_pitch_hz(wav_path, 0.0, 1.0)
    f0_ambig = estimate_segment_pitch_hz(wav_path, 1.0, 2.0)
    f0_female = estimate_segment_pitch_hz(wav_path, 2.0, 3.0)
    f0_silent = estimate_segment_pitch_hz(wav_path, 3.0, 4.0)

    assert f0_male is not None and 115.0 <= f0_male <= 125.0, f"Unexpected male F0: {f0_male}"
    assert f0_ambig is not None and 166.0 <= f0_ambig <= 174.0, f"Unexpected ambiguous F0: {f0_ambig}"
    assert f0_female is not None and 215.0 <= f0_female <= 225.0, f"Unexpected female F0: {f0_female}"
    assert f0_silent is None

    # Test chunk_start offset + hysteresis continuity
    chunk_start = 10.0
    segs = [
        Segment(index=0, start=10.0, end=11.0, text_en="Male speaking"),
        Segment(index=1, start=11.0, end=12.0, text_en="Borderline after male"),
        Segment(index=2, start=12.0, end=13.0, text_en="Female speaking"),
        Segment(index=3, start=13.0, end=14.0, text_en="Silent cue"),
        Segment(index=4, start=14.0, end=15.0, text_en="Borderline after female"),
    ]
    assigned = assign_speaker_voices(
        segs,
        wav_path,
        default_voice=FEMALE_VOICE,
        chunk_start=chunk_start,
        prev_voice=None,
    )
    assert assigned[0] == ("Speaker M", MALE_VOICE, "+0Hz")
    assert assigned[1] == ("Speaker M", MALE_VOICE, "+0Hz")
    assert assigned[2] == ("Speaker F", FEMALE_VOICE, "+0Hz")
    assert assigned[3] == ("Speaker F", FEMALE_VOICE, "+0Hz")
    assert assigned[4] == ("Speaker F", FEMALE_VOICE, "+0Hz")

    # Test same-gender secondary cluster (>35 Hz gap -> subtle +/-4Hz pitch offset)
    cluster_wav = _write_multi_tone_wav_16k(
        tmp_path / "two_males.wav",
        [
            (1.0, 95.0),
            (1.0, 145.0),  # 50 Hz gap > 35 Hz
        ],
    )
    cluster_segs = [
        Segment(index=0, start=0.0, end=1.0, text_en="Deep male"),
        Segment(index=1, start=1.0, end=2.0, text_en="Higher male"),
    ]
    cluster_map = assign_speaker_voices(cluster_segs, cluster_wav, default_voice=FEMALE_VOICE)
    assert cluster_map[0][1] == MALE_VOICE
    assert cluster_map[1][1] == MALE_VOICE
    pitches = {cluster_map[0][2], cluster_map[1][2]}
    assert "+0Hz" in pitches
    assert any(p in {"+4Hz", "-4Hz"} for p in pitches)


def test_tts_pitch_parameter_forwarded_to_edge_tts(tmp_path: Path, monkeypatch) -> None:
    captured: list[dict[str, str]] = []

    class FakeCommunicate:
        def __init__(self, *, text: str, voice: str, rate: str = "+0%", pitch: str = "+0Hz"):
            captured.append({"text": text, "voice": voice, "rate": rate, "pitch": pitch})

        async def save(self, out_path: str) -> None:
            Path(out_path).write_bytes(b"ID3FAKE_MP3_CONTENT")

    monkeypatch.setattr("app.services.tts.edge_tts.Communicate", FakeCommunicate)

    out1 = tmp_path / "default_pitch.mp3"
    out2 = tmp_path / "shifted_pitch.mp3"
    synthesize_text("Xin chào mọi người", MALE_VOICE, out1)
    synthesize_text("Câu nói thứ hai", FEMALE_VOICE, out2, pitch="+4Hz")

    assert out1.exists() and out2.exists()
    assert captured[0]["pitch"] == "+0Hz"
    assert captured[0]["voice"] == MALE_VOICE
    assert captured[1]["pitch"] == "+4Hz"
    assert captured[1]["voice"] == FEMALE_VOICE


def test_one_pass_trim_and_measure_tts_mp3_real_ffmpeg_and_silence_fallback(tmp_path: Path) -> None:
    padded_wav = make_tone_wav(
        tmp_path / "padded.wav",
        duration=1.0,
        freq=440.0,
        leading_silence=0.45,
        trailing_silence=0.45,
    )
    raw_mp3 = tmp_path / "raw.mp3"
    export_audio_mp3(padded_wav, raw_mp3, bitrate="128k")
    raw_dur = probe_media(raw_mp3).duration
    assert raw_dur >= 1.75

    out_dir = tmp_path / "trimmed_out"
    out_mp3 = out_dir / "c_v3_onepass.mp3"
    trimmed_dur = trim_and_measure_tts_mp3(raw_mp3, out_mp3)

    assert out_mp3.exists() and out_mp3.stat().st_size > 0
    probed_dur = probe_media(out_mp3).duration
    assert 0.85 <= trimmed_dur <= 1.25
    assert abs(trimmed_dur - probed_dur) <= 0.08
    # No .tmp* files (including dotfiles) may remain
    assert [p.name for p in out_dir.iterdir() if ".tmp" in p.name] == []

    # Pure silence should hit fallback cleanly without crashing or leaking temp files
    silent_wav = _write_multi_tone_wav_16k(tmp_path / "silent.wav", [(0.6, None)])
    silent_mp3 = tmp_path / "silent.mp3"
    export_audio_mp3(silent_wav, silent_mp3, bitrate="128k")
    fallback_out = out_dir / "c_v3_silent.mp3"
    fb_dur = trim_and_measure_tts_mp3(silent_mp3, fallback_out)
    assert fb_dur >= 0.0
    assert [p.name for p in out_dir.iterdir() if ".tmp" in p.name] == []


def test_glossary_whisper_prompt_llm_prompt_free_mode_and_cache_key_isolation(monkeypatch) -> None:
    glossary = [
        {"source": "SMTP", "target": "SMTP"},
        {"source": "queue", "target": "hàng đợi"},
        {"source": "Kubernetes", "target": "Kubernetes"},
    ]

    # 1. Whisper initial_prompt includes glossary terms within 220-char budget
    prompt = build_whisper_initial_prompt(
        "Distributed Mail Servers Explained",
        channel="Systems Engineering",
        description="A very long video description " * 15,
        glossary=glossary,
    )
    assert "SMTP" in prompt
    assert "queue" in prompt
    assert "Kubernetes" in prompt
    assert len(prompt) <= 220

    # 2. LLM streaming prompt injects glossary + dynamic words_per_sec target_max_words
    captured_body: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"translations": [{"id": 0, "vi": "Tin nhắn đi qua SMTP vào hàng đợi."}]},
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

    segs = [Segment(index=0, start=0.0, end=4.0, text_en="Messages enter the SMTP queue.")]
    out_llm = translate_streaming_window(
        segs,
        mode="llm",
        video_title="Mail Architecture",
        llm_api_key="test-key",
        llm_base_url="https://api.example.com/v1",
        llm_model="gemini-3.5-flash-lite",
        words_per_sec=2.75,
        glossary=glossary,
    )
    assert out_llm[0].text_vi == "Tin nhắn đi qua SMTP vào hàng đợi."
    sys_prompt = captured_body["messages"][0]["content"]
    user_payload = json.loads(captured_body["messages"][1]["content"])
    assert '"SMTP" -> "SMTP"' in sys_prompt
    assert '"queue" -> "hàng đợi"' in sys_prompt
    assert user_payload["items"][0]["target_max_words"] == max(4, int(round(4.0 * 2.75)))

    # 3. Free mode whole-word glossary substitution (does not corrupt substrings like "dequeued")
    monkeypatch.setattr(
        "app.services.translator._translate_free_batch",
        lambda texts, prefer_mymemory=False: (["Đẩy vào queue rồi dequeued ngay."], False),
    )
    out_free = translate_streaming_window(segs, mode="free", glossary=[{"source": "queue", "target": "hàng đợi"}])
    assert "hàng đợi" in out_free[0].text_vi
    assert "dequeued" in out_free[0].text_vi

    # 4. Cache key isolation for glossary & multi_speaker while remaining v2 default-compatible
    base_key = make_live_cache_key("https://youtu.be/v3cache001", FEMALE_VOICE, "manual_subs_first", "free", "base", "en")
    empty_gloss_key = make_live_cache_key(
        "https://youtu.be/v3cache001",
        FEMALE_VOICE,
        "manual_subs_first",
        "free",
        "base",
        "en",
        glossary=[],
        multi_speaker=False,
    )
    assert base_key == empty_gloss_key

    gloss_key_1 = make_live_cache_key(
        "https://youtu.be/v3cache001",
        FEMALE_VOICE,
        "manual_subs_first",
        "free",
        "base",
        "en",
        glossary=[{"source": "SMTP", "target": "SMTP"}, {"source": "queue", "target": "hàng đợi"}],
    )
    gloss_key_reordered = make_live_cache_key(
        "https://youtu.be/v3cache001",
        FEMALE_VOICE,
        "manual_subs_first",
        "free",
        "base",
        "en",
        glossary=[{"source": "queue", "target": "hàng đợi"}, {"source": "smtp", "target": "SMTP"}],
    )
    ms_key = make_live_cache_key(
        "https://youtu.be/v3cache001",
        FEMALE_VOICE,
        "manual_subs_first",
        "free",
        "base",
        "en",
        multi_speaker=True,
    )
    assert gloss_key_1 != base_key
    assert gloss_key_1 == gloss_key_reordered
    assert ms_key != base_key
    assert ms_key != gloss_key_1


def test_auto_compression_calibration_parallel_first_batch_and_multispeaker_session(tmp_path: Path) -> None:
    assert BOOTSTRAP_CHUNK_SEC == 9.5

    sample_mp3 = make_tone_wav(tmp_path / "tts_stub.wav", duration=0.5, freq=500.0).read_bytes()

    # 1. Auto-compression calibration lowers words_per_sec after 3 slow-fitting cues (ratio > 1.25)
    observed_wps_auto: list[float] = []
    manual_segs = [
        Segment(index=i, start=float(i * 2), end=float(i * 2 + 2), text_en=f"Sentence number {i}.")
        for i in range(6)
    ]

    def run_calibration_session(auto_compress: bool, sub_dir: str) -> list[float]:
        wps_log: list[float] = []

        def fake_resolver(url, **_kwargs):
            return ResolvedLiveMedia(
                url=url,
                title="Fast Speaker Talk",
                channel="Tech",
                description="",
                duration=12.0,
                source_kind="manual_sub",
                manual_segments=manual_segs,
            )

        def fake_translator(segments, *, words_per_sec=3.8, glossary=None, **_kwargs):
            wps_log.append(words_per_sec)
            return [s.model_copy(update={"text_vi": f"VI {s.index}"}) for s in segments]

        def fake_tts(text, voice, out_mp3, pitch="+0Hz"):
            out_mp3.parent.mkdir(parents=True, exist_ok=True)
            out_mp3.write_bytes(sample_mp3)
            # Each slot is 2.0s; return 3.0s audio_duration -> ratio = 1.5 > 1.25!
            return 3.0

        mgr = LiveSessionManager(
            live_root=tmp_path / sub_dir,
            resolver_fn=fake_resolver,
            translator_fn=fake_translator,
            tts_fn=fake_tts,
        )
        sess = mgr.create_session(
            LiveSessionCreateRequest(
                url="https://www.youtube.com/watch?v=autoComp01",
                auto_compress=auto_compress,
            )
        )
        for _ in range(80):
            if sess.snapshot().status in {"ready", "error"}:
                break
            time.sleep(0.03)
        assert sess.snapshot().status == "ready"
        mgr.close_all()
        return wps_log

    observed_wps_auto = run_calibration_session(True, "cal_on")
    observed_wps_off = run_calibration_session(False, "cal_off")
    assert len(observed_wps_auto) >= 2
    assert observed_wps_auto[0] == 3.8
    assert observed_wps_auto[1] < 3.0  # 3.8 / 1.5 ~= 2.53
    assert observed_wps_off == [3.8] * len(observed_wps_off)

    # 2. Parallel first-batch TTS: cue #1 starts in parallel AND cue #0 emits BEFORE cue #1 finishes
    cue1_started = threading.Event()
    allow_cue1_finish = threading.Event()
    cue0_emitted_before_cue1_finished = {"ok": False}

    def parallel_tts(text, voice, out_mp3, pitch="+0Hz"):
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        if "Cue One" in text:
            # Wait briefly so background thread has time to start Cue Two
            cue1_started.wait(timeout=1.5)
            out_mp3.write_bytes(sample_mp3)
            return 0.6
        if "Cue Two" in text:
            cue1_started.set()
            allow_cue1_finish.wait(timeout=2.0)
            out_mp3.write_bytes(sample_mp3)
            return 0.6
        out_mp3.write_bytes(sample_mp3)
        return 0.6

    mgr_par = LiveSessionManager(
        live_root=tmp_path / "parallel_tts",
        resolver_fn=lambda url, **_: ResolvedLiveMedia(
            url=url,
            title="Parallel Batch",
            channel="Ch",
            description="",
            duration=6.0,
            source_kind="manual_sub",
            manual_segments=[
                Segment(index=0, start=0.0, end=2.0, text_en="Cue One"),
                Segment(index=1, start=2.1, end=4.0, text_en="Cue Two"),
            ],
        ),
        translator_fn=lambda segs, **_: [s.model_copy(update={"text_vi": s.text_en}) for s in segs],
        tts_fn=parallel_tts,
    )
    sess_par = mgr_par.create_session(LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=parBatch01"))
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        cues_now = sess_par.get_cues_after(-1)
        if len(cues_now) == 1 and cues_now[0].text_en == "Cue One":
            cue0_emitted_before_cue1_finished["ok"] = True
            allow_cue1_finish.set()
            break
        time.sleep(0.02)
    allow_cue1_finish.set()
    for _ in range(60):
        if sess_par.snapshot().status == "ready":
            break
        time.sleep(0.03)
    assert cue1_started.is_set(), "Cue #1 must start synthesizing in parallel while Cue #0 runs"
    assert cue0_emitted_before_cue1_finished["ok"], "Cue #0 must be emitted immediately without waiting for Cue #1"
    assert len(sess_par.get_cues_after(-1)) == 2
    mgr_par.close_all()

    # 3. Multi-speaker end-to-end inside Whisper chunk loop
    tts_voice_by_text: dict[str, tuple[str, str]] = {}
    tts_lock = threading.Lock()

    def ms_extractor(_src, start_sec, duration_sec, out_wav, http_headers=None):
        _write_multi_tone_wav_16k(out_wav, [(2.0, 120.0), (2.0, 220.0)])
        return out_wav

    def ms_transcriber(wav_path, *, model_size, language, total_duration, initial_prompt=None):
        assert initial_prompt and "SMTP" in initial_prompt
        return [
            Segment(index=0, start=0.1, end=1.8, text_en="Hello from the male host."),
            Segment(index=1, start=2.1, end=3.8, text_en="Thanks from the female guest."),
        ]

    def ms_tts(text, voice, out_mp3, pitch="+0Hz"):
        with tts_lock:
            tts_voice_by_text[text] = (voice, pitch)
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_mp3)
        return 1.0

    mgr_ms = LiveSessionManager(
        live_root=tmp_path / "multi_speaker_live",
        resolver_fn=lambda url, **_: ResolvedLiveMedia(
            url=url,
            title="Podcast Interview",
            channel="Pod",
            description="SMTP discussion",
            duration=4.0,
            source_kind="whisper_chunk",
            audio_url="https://example.com/pod.m4a",
        ),
        chunk_extractor_fn=ms_extractor,
        transcriber_fn=ms_transcriber,
        translator_fn=lambda segs, **_: [s.model_copy(update={"text_vi": f"VI: {s.text_en}"}) for s in segs],
        tts_fn=ms_tts,
    )
    sess_ms = mgr_ms.create_session(
        LiveSessionCreateRequest(
            url="https://www.youtube.com/watch?v=multiSpk01",
            source_mode="whisper_only",
            multi_speaker=True,
            glossary=[{"source": "SMTP", "target": "SMTP"}],
        )
    )
    for _ in range(80):
        if sess_ms.snapshot().status in {"ready", "error"}:
            break
        time.sleep(0.03)
    assert sess_ms.snapshot().status == "ready"
    ms_cues = sess_ms.get_cues_after(-1)
    assert len(ms_cues) == 2
    assert ms_cues[0].speaker == "Speaker M"
    assert ms_cues[0].voice_used == MALE_VOICE
    assert ms_cues[1].speaker == "Speaker F"
    assert ms_cues[1].voice_used == FEMALE_VOICE
    assert tts_voice_by_text["VI: Hello from the male host."] == (MALE_VOICE, "+0Hz")
    assert tts_voice_by_text["VI: Thanks from the female guest."] == (FEMALE_VOICE, "+0Hz")
    mgr_ms.close_all()


def test_api_ask_multimodal_fallback_404_recovery_and_zero_key_persistence(tmp_path: Path, monkeypatch) -> None:
    secret_ask_key = "sk-ask-super-secret-never-write-777"
    sample_mp3 = b"ID3ASK_SPOKEN_AUDIO_BYTES"
    sample_tts_cue = make_tone_wav(tmp_path / "cue.wav", duration=0.5, freq=480.0).read_bytes()

    manual_segs = [
        Segment(index=0, start=10.0, end=15.0, text_en="SMTP delivers outgoing mail.", text_vi="SMTP gửi thư đi."),
        Segment(index=1, start=120.0, end=126.0, text_en="Much later topic.", text_vi="Chủ đề ở đoạn rất xa."),
    ]

    live_root = tmp_path / "live_ask"
    app = create_app(jobs_root=tmp_path / "jobs_ask", live_root=live_root)
    app.state.live_manager = LiveSessionManager(
        live_root=live_root,
        resolver_fn=lambda url, **_: ResolvedLiveMedia(
            url=url,
            title="Email Architecture Diagram",
            channel="NetDev",
            description="",
            duration=130.0,
            source_kind="manual_sub",
            manual_segments=manual_segs,
        ),
        translator_fn=lambda segs, **_: [s.model_copy(update={"text_vi": s.text_vi or s.text_en}) for s in segs],
        tts_fn=lambda text, voice, out_mp3: (out_mp3.parent.mkdir(parents=True, exist_ok=True), out_mp3.write_bytes(sample_tts_cue), 0.5)[2],
    )
    client = TestClient(app)

    r_create = client.post(
        "/api/live/sessions",
        json={"url": "https://www.youtube.com/watch?v=askVideo001"},
    )
    assert r_create.status_code == 200
    sid = r_create.json()["session"]["session_id"]

    # Wait until first cues are ready
    sess = app.state.live_manager.get_session(sid)
    assert sess is not None
    for _ in range(60):
        if len(sess.get_cues_after(-1)) >= 1:
            break
        time.sleep(0.03)

    # Mock TTS for spoken answer
    tts_should_fail = {"flag": False}

    def fake_ask_tts(text, voice, out_mp3, **kwargs):
        if tts_should_fail["flag"]:
            raise RuntimeError("Simulated Edge-TTS timeout")
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_mp3)
        return out_mp3

    monkeypatch.setattr("app.main.synthesize_text", fake_ask_tts)

    # Case A: Multimodal JPEG base64 + spoken audio_base64
    llm_requests: list[dict] = []
    mode = {"scenario": "multimodal"}

    def llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        llm_requests.append(body)
        if mode["scenario"] == "400_fallback":
            user_content = body["messages"][1]["content"]
            if isinstance(user_content, list):
                return httpx.Response(400, json={"error": {"message": "This model does not support image_url input"}})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Dựa trên lời thoại, SMTP dùng để gửi email đi."}}]},
            )
        if mode["scenario"] == "404_deprecated":
            if body["model"] == "gemini-2.5-flash":
                return httpx.Response(
                    404,
                    json={
                        "error": {
                            "message": "Model models/gemini-2.5-flash is deprecated. Please update your code to use models/gemini-3.5-flash-lite."
                        }
                    },
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Mô hình mới đã giải thích sơ đồ thành công."}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "**Sơ đồ** cho thấy SMTP gửi thư từ client tới mail server."}}]},
        )

    orig_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **kw: orig_client(*a, **{**kw, "transport": httpx.MockTransport(llm_handler)}),
    )

    fake_jpeg_b64 = base64.b64encode(b"\xff\xd8\xff\xe0FAKEJPEG").decode("ascii")
    r_ask = client.post(
        f"/api/live/sessions/{sid}/ask",
        json={
            "question": "Sơ đồ này nói gì?",
            "current_time": 20.0,
            "image_base64": fake_jpeg_b64,
            "voice": MALE_VOICE,
            "speak_answer": True,
            "llm_api_key": secret_ask_key,
            "llm_base_url": "https://api.example.com/v1",
            "llm_model": "gemini-3.5-flash-lite",
        },
    )
    assert r_ask.status_code == 200
    body_a = r_ask.json()
    assert body_a["used_image"] is True
    assert body_a["context_cues_used"] == 1  # Only cue at 10..15s (120s is outside 65s window)
    assert "**" not in body_a["answer_vi"]
    assert "SMTP" in body_a["answer_vi"]
    assert base64.b64decode(body_a["audio_base64"]) == sample_mp3
    sent_user_content = llm_requests[-1]["messages"][1]["content"]
    assert isinstance(sent_user_content, list)
    assert sent_user_content[1]["type"] == "image_url"
    assert sent_user_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    # Case B: Automatic text-only fallback on HTTP 400
    llm_requests.clear()
    mode["scenario"] = "400_fallback"
    r_fb = client.post(
        f"/api/live/sessions/{sid}/ask",
        json={
            "question": "Giải thích lại?",
            "current_time": 20.0,
            "image_base64": fake_jpeg_b64,
            "speak_answer": False,
            "llm_api_key": secret_ask_key,
            "llm_base_url": "https://api.example.com/v1",
            "llm_model": "text-only-model",
        },
    )
    assert r_fb.status_code == 200
    body_b = r_fb.json()
    assert body_b["used_image"] is False
    assert body_b["audio_base64"] is None
    assert len(llm_requests) == 2
    assert isinstance(llm_requests[0]["messages"][1]["content"], list)
    assert isinstance(llm_requests[1]["messages"][1]["content"], str)

    # Case C: 404 deprecated model auto-recovery
    llm_requests.clear()
    mode["scenario"] = "404_deprecated"
    r_404 = client.post(
        f"/api/live/sessions/{sid}/ask",
        json={
            "question": "Kiểm tra model mới",
            "current_time": 20.0,
            "speak_answer": False,
            "llm_api_key": secret_ask_key,
            "llm_base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "llm_model": "gemini-2.5-flash",
        },
    )
    assert r_404.status_code == 200
    assert [req["model"] for req in llm_requests] == ["gemini-2.5-flash", "gemini-3.5-flash-lite"]

    # Case D: TTS failure does NOT break text answer
    mode["scenario"] = "multimodal"
    tts_should_fail["flag"] = True
    r_tts_fail = client.post(
        f"/api/live/sessions/{sid}/ask",
        json={
            "question": "TTS bị lỗi thì sao?",
            "current_time": 20.0,
            "speak_answer": True,
            "llm_api_key": secret_ask_key,
            "llm_base_url": "https://api.example.com/v1",
            "llm_model": "gemini-3.5-flash-lite",
        },
    )
    assert r_tts_fail.status_code == 200
    assert r_tts_fail.json()["audio_base64"] is None
    assert "SMTP" in r_tts_fail.json()["answer_vi"]

    # Case E: Zero API key persistence anywhere under tmp_path or responses
    assert secret_ask_key not in r_ask.text
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".txt", ".log", ".srt"}:
            assert secret_ask_key not in path.read_text(encoding="utf-8", errors="ignore")

    app.state.live_manager.close_all()


def test_api_summarize_llm_chapters_and_no_key_extractive_fallback(tmp_path: Path, monkeypatch) -> None:
    secret_sum_key = "sk-sum-secret-never-persist-888"
    sample_tts = make_tone_wav(tmp_path / "s.wav", duration=0.4, freq=460.0).read_bytes()
    manual_segs = [
        Segment(index=0, start=0.0, end=10.0, text_en="Intro to queues", text_vi="Giới thiệu về hàng đợi tin nhắn."),
        Segment(index=1, start=15.0, end=30.0, text_en="Producer sends jobs", text_vi="Producer gửi tác vụ vào hàng đợi."),
        Segment(index=2, start=40.0, end=55.0, text_en="Workers consume", text_vi="Worker lấy tác vụ ra xử lý song song."),
        Segment(index=3, start=75.0, end=90.0, text_en="Dead letter queue", text_vi="Xử lý lỗi bằng Dead Letter Queue."),
        Segment(index=4, start=100.0, end=115.0, text_en="Scaling workers", text_vi="Mở rộng số lượng worker theo tải."),
    ]

    live_root = tmp_path / "live_sum"
    app = create_app(jobs_root=tmp_path / "jobs_sum", live_root=live_root)
    app.state.live_manager = LiveSessionManager(
        live_root=live_root,
        resolver_fn=lambda url, **_: ResolvedLiveMedia(
            url=url,
            title="Message Queues 101",
            channel="BackendLab",
            description="",
            duration=120.0,
            source_kind="manual_sub",
            manual_segments=manual_segs,
        ),
        translator_fn=lambda segs, **_: [s.model_copy(update={"text_vi": s.text_vi or s.text_en}) for s in segs],
        tts_fn=lambda text, voice, out_mp3: (out_mp3.parent.mkdir(parents=True, exist_ok=True), out_mp3.write_bytes(sample_tts), 0.4)[2],
    )
    client = TestClient(app)

    r_create = client.post("/api/live/sessions", json={"url": "https://www.youtube.com/watch?v=sumVideo001"})
    assert r_create.status_code == 200
    sid = r_create.json()["session"]["session_id"]
    sess = app.state.live_manager.get_session(sid)
    assert sess is not None
    for _ in range(80):
        if sess.snapshot().status == "ready":
            break
        time.sleep(0.03)
    assert sess.snapshot().status == "ready"

    # Case A: LLM structured JSON overview + chapters with up_to_time=60.0
    def sum_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "overview": "Video giải thích cơ chế hàng đợi tin nhắn từ producer tới worker.",
                                    "chapters": [
                                        {"timestamp": 40.0, "title": "Worker xử lý", "summary": "Worker đọc và xử lý song song."},
                                        {"timestamp": 0.0, "title": "Giới thiệu", "summary": "Tổng quan vai trò hàng đợi."},
                                    ],
                                },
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
        lambda *a, **kw: orig_client(*a, **{**kw, "transport": httpx.MockTransport(sum_handler)}),
    )

    r_sum = client.post(
        f"/api/live/sessions/{sid}/summarize",
        json={
            "up_to_time": 60.0,
            "llm_api_key": secret_sum_key,
            "llm_base_url": "https://api.example.com/v1",
            "llm_model": "gemini-3.5-flash-lite",
        },
    )
    assert r_sum.status_code == 200
    data = r_sum.json()
    assert data["cues_covered"] == 3  # Only 0s, 15s, 40s <= 60s
    assert "hàng đợi" in data["overview"]
    assert len(data["chapters"]) == 2
    # Must be sorted ascending by timestamp
    assert data["chapters"][0]["timestamp"] == 0.0
    assert data["chapters"][1]["timestamp"] == 40.0

    # Case B: No-key extractive fallback (no remote call attempted)
    monkeypatch.setattr("app.services.translator.DEFAULT_LLM_API_KEY", "")
    r_fb = client.post(
        f"/api/live/sessions/{sid}/summarize",
        json={
            "up_to_time": None,
            "llm_api_key": None,
            "llm_base_url": "https://api.example.com/v1",
            "llm_model": "gemini-3.5-flash-lite",
        },
    )
    assert r_fb.status_code == 200
    fb_data = r_fb.json()
    assert fb_data["cues_covered"] == 5
    assert "Message Queues 101" in fb_data["overview"]
    assert len(fb_data["chapters"]) >= 2
    assert all("timestamp" in ch and "title" in ch and "summary" in ch for ch in fb_data["chapters"])

    # Verify zero key persistence
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".txt"}:
            assert secret_sum_key not in path.read_text(encoding="utf-8", errors="ignore")

    app.state.live_manager.close_all()


def test_extension_v3_modular_shortcuts_bilingual_ask_and_background(tmp_path: Path) -> None:
    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("node not installed")

    ext_dir = Path(__file__).resolve().parent.parent / "extension"
    harness = tmp_path / "test_v3_modular_harness.js"
    harness.write_text(
        r'''
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const extDir = process.argv[2];

// ---- 1. Boot background.js in its own VM ----
let bgListener = null;
const bgBroadcasts = [];
const bgTabMessages = [];
const sidePanelOpened = [];
const fetchRequests = [];
let captureTabCalled = 0;

const bgSandbox = {
  URL,
  Uint8Array,
  AbortController,
  setTimeout,
  clearTimeout,
  btoa: (s) => Buffer.from(s, "binary").toString("base64"),
  chrome: {
    storage: { local: { get: async (d) => ({ ...d, serverUrl: "http://127.0.0.1:8000" }) } },
    sidePanel: { open: async (opts) => { sidePanelOpened.push(opts); } },
    tabs: {
      onRemoved: { addListener() {} },
      create() {},
      query: (_q, cb) => cb([{ id: 42, windowId: 7 }]),
      captureVisibleTab: (_winId, _opts, cb) => {
        captureTabCalled += 1;
        cb("data:image/jpeg;base64,TABCAPTUREFALLBACKDATA");
      },
      sendMessage: (tabId, msg, cb) => {
        bgTabMessages.push({ tabId, msg });
        if (cb) cb({ ok: true });
      },
    },
    runtime: {
      lastError: null,
      onMessage: { addListener: (fn) => { bgListener = fn; } },
      sendMessage: (msg, cb) => {
        bgBroadcasts.push(msg);
        if (cb) cb();
      },
    },
  },
  fetch: async (url, opts) => {
    const parsedBody = opts && opts.body ? JSON.parse(opts.body) : null;
    fetchRequests.push({ url, method: opts.method, body: parsedBody });
    if (url.endsWith("/api/live/sessions")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          session: { session_id: "sess_v3", status: "streaming", source_kind: "whisper_chunk", cues_ready: 2 },
          cues: [
            { cue_id: "c1", seq: 0, start: 1.0, end: 2.5, text_en: "Hello world.", text_vi: "Xin chào thế giới.", audio_ready: true, audio_duration: 1.4, speaker: "Speaker M" },
            { cue_id: "c2", seq: 1, start: 2.6, end: 4.5, text_en: "Next cue here.", text_vi: "Câu tiếp theo đây.", audio_ready: true, audio_duration: 1.5, speaker: "Speaker F" },
          ],
        }),
      };
    }
    if (url.includes("/cues?")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          session: { session_id: "sess_v3", status: "streaming", source_kind: "whisper_chunk", cues_ready: 2 },
          cues: [],
        }),
      };
    }
    if (url.includes("/audio")) {
      const buf = Buffer.from("ID3AUDIODATA");
      return { ok: true, status: 200, arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) };
    }
    if (url.endsWith("/ask")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          answer_vi: "Sơ đồ <img src=x onerror=alert(1)> minh họa SMTP.",
          audio_base64: Buffer.from("ID3ASKAUDIO").toString("base64"),
          used_image: Boolean(parsedBody && parsedBody.image_base64),
          context_cues_used: 2,
        }),
      };
    }
    if (url.endsWith("/summarize")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          overview: "Tổng quan ngắn",
          chapters: [{ timestamp: 1.0, title: "Mở đầu", summary: "Giới thiệu" }],
          cues_covered: 2,
        }),
      };
    }
    if (url.endsWith("/seek")) {
      return { ok: true, status: 200, json: async () => ({ session: { status: "streaming" }, cues: [] }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  },
  console,
};
vm.runInNewContext(fs.readFileSync(path.join(extDir, "background.js"), "utf8"), bgSandbox);

function callBg(msg, sender = { tab: { id: 42, windowId: 7 } }) {
  return new Promise((resolve) => bgListener(msg, sender, resolve));
}

// ---- 2. Boot modular content scripts in manifest order ----
class FakeClassList {
  constructor() { this.set = new Set(); }
  add(...xs) { xs.forEach((x) => this.set.add(x)); }
  remove(...xs) { xs.forEach((x) => this.set.delete(x)); }
  contains(x) { return this.set.has(x); }
}

const byId = {};
class FakeElement {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this._id = "";
    this.className = "";
    this.classList = new FakeClassList();
    this.children = [];
    this.listeners = {};
    this.textContent = "";
    this.style = {};
    this.dataset = {};
    this.value = "";
    this.checked = false;
    this.disabled = false;
    this.src = "";
    this.isContentEditable = false;
    this.width = 0;
    this.height = 0;
  }
  get id() { return this._id; }
  set id(v) { this._id = v; if (v) byId[v] = this; }
  appendChild(el) { this.children.push(el); if (el.id) byId[el.id] = el; return el; }
  prepend(el) { this.children.unshift(el); if (el.id) byId[el.id] = el; return el; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  dispatch(ev, arg = {}) { (this.listeners[ev] || []).forEach((fn) => fn(arg)); }
  getAttribute() { return null; }
  closest() { return null; }
  focus() { fakeDoc.activeElement = this; }
  querySelector(sel) {
    const queue = [...this.children];
    while (queue.length) {
      const node = queue.shift();
      if (sel.startsWith(".") && String(node.className || "").split(/\s+/).includes(sel.slice(1))) return node;
      if (sel.toUpperCase() === node.tagName) return node;
      if (node.children) queue.push(...node.children);
    }
    return null;
  }
}

let throwCanvasSecurityError = false;
class FakeCanvas extends FakeElement {
  constructor() { super("canvas"); }
  getContext() { return { drawImage() {} }; }
  toDataURL() {
    if (throwCanvasSecurityError) throw new Error("SecurityError: Tainted canvas");
    return "data:image/jpeg;base64,CANVASFRAMEJPEGDATA";
  }
}

class FakeVideo extends FakeElement {
  constructor() {
    super("video");
    this._vol = 0.8;
    this.muted = false;
    this.paused = false;
    this.ended = false;
    this.readyState = 4;
    this.currentTime = 0;
    this.playbackRate = 1.0;
    this.videoWidth = 1280;
    this.videoHeight = 720;
  }
  get volume() { return this._vol; }
  set volume(v) { this._vol = v; }
  pause() { this.paused = true; this.dispatch("pause"); }
  play() { this.paused = false; this.ended = false; this.dispatch("play"); return Promise.resolve(); }
  getBoundingClientRect() { return { left: 0, top: 0, width: 640, height: 360 }; }
}

const audios = [];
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
    audios.push(this);
  }
  removeAttribute(a) { if (a === "src") { this.src = ""; this.currentTime = 0; } }
  pause() { this.paused = true; }
  play() { this.paused = false; this.ended = false; return Promise.resolve(); }
}

const video = new FakeVideo();
const player = new FakeElement("div");
const rightControls = new FakeElement("div");
const docListeners = {};
const fakeDoc = {
  title: "SMTP Explained - YouTube",
  activeElement: null,
  createElement: (t) => (String(t).toLowerCase() === "canvas" ? new FakeCanvas() : new FakeElement(t)),
  getElementById: (id) => byId[id] || null,
  querySelector: (s) =>
    s === "video.html5-main-video" ? video : s === "#movie_player" ? player : s === ".ytp-right-controls" ? rightControls : null,
  addEventListener: (ev, fn) => { (docListeners[ev] ||= []).push(fn); },
  dispatch: (ev, arg = {}) => { (docListeners[ev] || []).forEach((fn) => fn(arg)); },
};

let storageState = {
  voice: "vi-VN-HoaiMyNeural",
  bgVolume: 0.15,
  maxSpeed: 1.35,
  subtitleMode: "vi",
  subtitleFontSize: 19,
  subtitleBottomPx: 72,
  autoCompress: true,
  multiSpeaker: true,
  glossary: [{ source: "SMTP", target: "SMTP" }],
  llmApiKey: "sk-test-vm",
};
const storagePersistedPatches = [];
const storageListeners = [];
const contentRuntimeListeners = [];
const recordedPollDelays = [];
const timers = [];
const intervals = [];

const contentSandbox = {
  window: { location: { href: "https://www.youtube.com/watch?v=v3TestVideo" }, addEventListener() {}, devicePixelRatio: 1 },
  document: fakeDoc,
  chrome: {
    storage: {
      local: {
        get: async (d) => ({ ...d, ...storageState }),
        set: async (patch) => {
          storagePersistedPatches.push(patch);
          storageState = { ...storageState, ...patch };
          const changes = {};
          for (const [k, v] of Object.entries(patch)) changes[k] = { newValue: v };
          storageListeners.forEach((fn) => fn(changes, "local"));
        },
      },
      onChanged: { addListener: (fn) => storageListeners.push(fn) },
    },
    runtime: {
      lastError: null,
      onMessage: { addListener: (fn) => contentRuntimeListeners.push(fn) },
      sendMessage: (msg, cb) => {
        callBg(msg).then((resp) => { if (cb) cb(resp); });
      },
    },
  },
  Audio: FakeAudio,
  URL: Object.assign(URL, { createObjectURL: () => "blob:https://www.youtube.com/audio", revokeObjectURL() {} }),
  Blob,
  Uint8Array,
  atob: (s) => Buffer.from(s, "base64").toString("binary"),
  performance,
  requestAnimationFrame: (fn) => setTimeout(() => fn(performance.now() + 100), 1),
  cancelAnimationFrame: clearTimeout,
  setTimeout: (fn, ms) => {
    if (ms === 180 || ms === 750 || ms === 3500) recordedPollDelays.push(ms);
    const id = setTimeout(fn, ms);
    timers.push(id);
    return id;
  },
  clearTimeout,
  setInterval: (fn, ms) => { const id = setInterval(fn, ms); intervals.push(id); return id; },
  clearInterval,
  console,
};
contentSandbox.globalThis = contentSandbox;

for (const scriptName of ["shared.js", "audio_engine.js", "ui_overlay.js", "ask_overlay.js", "content.js"]) {
  vm.runInNewContext(fs.readFileSync(path.join(extDir, scriptName), "utf8"), contentSandbox);
}

(async () => {
  await new Promise((r) => setTimeout(r, 40));

  // Verify player controls injected: toggle, ask (?), panel (clipboard)
  assert(byId["vidub-yt-toggle-btn"], "Toggle button missing");
  assert(byId["vidub-yt-ask-btn"], "Ask button missing");
  assert(byId["vidub-yt-panel-btn"], "SidePanel button missing");

  // Click side panel icon -> calls VIDUB_OPEN_SIDEPANEL in background
  byId["vidub-yt-panel-btn"].dispatch("click", { stopPropagation() {} });
  await new Promise((r) => setTimeout(r, 25));
  assert.strictEqual(sidePanelOpened.length, 1);
  assert.strictEqual(sidePanelOpened[0].tabId, 42);

  // Start Live Dubbing -> sends glossary, auto_compress, multi_speaker
  byId["vidub-yt-toggle-btn"].dispatch("click", { stopPropagation() {} });
  await new Promise((r) => setTimeout(r, 80));

  const createReq = fetchRequests.find((r) => r.url.endsWith("/api/live/sessions"));
  assert(createReq, "VIDUB_CREATE_SESSION not sent");
  assert.strictEqual(createReq.body.auto_compress, true);
  assert.strictEqual(createReq.body.multi_speaker, true);
  assert.strictEqual(JSON.stringify(createReq.body.glossary), JSON.stringify([{ source: "SMTP", target: "SMTP" }]));
  assert(recordedPollDelays.includes(180), "Fast 180ms startup poll should run when cues < 3");

  // Play Cue 1 at t=1.2s -> ducks original volume & shows VI subtitle (EN hidden in 'vi' mode)
  video.currentTime = 1.2;
  await new Promise((r) => setTimeout(r, 150));
  const dubAudio = audios[0];
  assert.strictEqual(dubAudio.paused, false, "Cue 1 should be playing");
  assert(video.volume < 0.3, "Original video should be ducked while Cue 1 plays, got " + video.volume);
  assert.strictEqual(byId["vidub-sub-vi"].textContent, "Xin chào thế giới.");
  assert.strictEqual(byId["vidub-sub-en"].classList.contains("hidden"), true);

  // Toggle bilingual mode + A+ font size + drag position -> all persist to chrome.storage.local
  byId["vidub-sub-mode-btn"].dispatch("click", { stopPropagation() {} });
  assert.strictEqual(storageState.subtitleMode, "bilingual");
  assert.strictEqual(byId["vidub-sub-en"].classList.contains("hidden"), false);
  assert.strictEqual(byId["vidub-sub-en"].textContent, "Hello world.");

  byId["vidub-sub-font-inc"].dispatch("click", { stopPropagation() {} });
  assert.strictEqual(storageState.subtitleFontSize, 21);
  assert.strictEqual(byId["vidub-sub-vi"].style.fontSize, "21px");

  const dragHandle = byId["vidub-sub-drag-handle"];
  dragHandle.dispatch("pointerdown", { button: 0, clientY: 300, stopPropagation() {}, preventDefault() {} });
  dragHandle.dispatch("pointermove", { clientY: 250 });
  dragHandle.dispatch("pointerup", {});
  assert.strictEqual(storageState.subtitleBottomPx, 122);
  assert.strictEqual(byId["vidub-sub-overlay"].style.bottom, "122px");

  // Switch back to 'vi' mode before testing Key R forced bilingual replay
  byId["vidub-sub-mode-btn"].dispatch("click", { stopPropagation() {} });
  assert.strictEqual(storageState.subtitleMode, "vi");

  // Verify Q and R are IGNORED when focused inside <input> or <textarea>
  const inputTarget = new FakeElement("input");
  const textareaTarget = new FakeElement("textarea");
  fakeDoc.dispatch("keydown", { key: "q", target: inputTarget, preventDefault() {}, stopPropagation() {} });
  assert.strictEqual(video.paused, false, "Q inside <input> must NOT pause video");
  assert(!byId["vidub-ask-overlay"] || byId["vidub-ask-overlay"].classList.contains("hidden"), "Q inside <input> must NOT open Ask");
  fakeDoc.dispatch("keydown", { key: "r", target: textareaTarget, preventDefault() {}, stopPropagation() {} });
  assert.strictEqual(video.currentTime, 1.2, "R inside <textarea> must NOT replay cue");

  // Press R on normal body -> replays Cue 1 in original 100% EN volume + forced bilingual subtitle!
  const bodyTarget = new FakeElement("div");
  fakeDoc.dispatch("keydown", { key: "r", target: bodyTarget, preventDefault() {}, stopPropagation() {} });
  await new Promise((r) => setTimeout(r, 60));
  assert.strictEqual(dubAudio.paused, true, "R replay must pause VI dub audio");
  assert.strictEqual(video.currentTime, 1.0, "R replay must seek to cue.start");
  assert(video.volume >= 0.75, "R replay must restore 100% baseVolume (~0.8), got " + video.volume);
  assert.strictEqual(byId["vidub-sub-overlay"].classList.contains("replay-mode"), true);
  assert.strictEqual(byId["vidub-sub-en"].classList.contains("hidden"), false, "R replay must force bilingual EN line");

  // Advance past cue1.end + 0.08 -> automatically resumes VI dubbing on Cue 2!
  video.currentTime = 2.7;
  await new Promise((r) => setTimeout(r, 160));
  assert.strictEqual(dubAudio.paused, false, "After R replay ends, VI dubbing must resume on Cue 2");
  assert.strictEqual(byId["vidub-sub-vi"].textContent, "Câu tiếp theo đây.");
  assert.strictEqual(byId["vidub-sub-overlay"].classList.contains("replay-mode"), false);
  assert(video.volume < 0.3, "Original audio must duck again when Cue 2 VI plays");

  // Press Q on normal body -> pauses video, captures JPEG frame (test SecurityError fallback too!), calls VIDUB_ASK, displays XSS-safe text & speaks answer
  throwCanvasSecurityError = true;
  fakeDoc.dispatch("keydown", { key: "q", target: bodyTarget, preventDefault() {}, stopPropagation() {} });
  await new Promise((r) => setTimeout(r, 60));
  assert.strictEqual(video.paused, true, "Q shortcut must pause video");
  assert.strictEqual(byId["vidub-ask-overlay"].classList.contains("hidden"), false, "Ask overlay must open");
  assert.strictEqual(captureTabCalled, 1, "SecurityError must trigger VIDUB_CAPTURE_TAB fallback");

  byId["vidub-ask-input"].value = "Giải thích sơ đồ SMTP";
  byId["vidub-ask-submit"].dispatch("click", { preventDefault() {} });
  await new Promise((r) => setTimeout(r, 60));

  const askReq = fetchRequests.find((r) => r.url.endsWith("/ask"));
  assert(askReq, "VIDUB_ASK HTTP call missing");
  assert.strictEqual(askReq.body.image_base64, "TABCAPTUREFALLBACKDATA");
  assert.strictEqual(byId["vidub-ask-answer-text"].textContent, "Sơ đồ <img src=x onerror=alert(1)> minh họa SMTP.");
  assert.strictEqual(audios.length, 2, "Ask answer should lazily create dedicated Audio element");
  assert.strictEqual(audios[1].paused, false, "Ask answer audio should play automatically");

  // Press Escape -> closes Ask overlay, stops ask audio, resumes video
  fakeDoc.dispatch("keydown", { key: "Escape", target: bodyTarget, preventDefault() {}, stopPropagation() {} });
  assert.strictEqual(byId["vidub-ask-overlay"].classList.contains("hidden"), true);
  assert.strictEqual(audios[1].paused, true);
  assert.strictEqual(video.paused, false, "Escape must resume video playback");

  // Verify SidePanel state stored in background.js & VIDUB_SIDEPANEL_JUMP relays VIDUB_JUMP_TO_TIME
  const spState = await callBg({ type: "VIDUB_SIDEPANEL_GET_STATE" }, {});
  assert.strictEqual(spState.ok, true);
  assert.strictEqual(spState.tabId, 42);
  assert.strictEqual(spState.state.sessionId, "sess_v3");
  assert.strictEqual(spState.state.cues.length, 2);

  const jumpRes = await callBg({ type: "VIDUB_SIDEPANEL_JUMP", tabId: 42, time: 2.6, cueId: "c2" }, {});
  assert.strictEqual(jumpRes.ok, true);
  assert.strictEqual(bgTabMessages.length, 1);
  assert.strictEqual(bgTabMessages[0].msg.type, "VIDUB_JUMP_TO_TIME");

  // Deliver VIDUB_JUMP_TO_TIME to content.js and confirm video seeks
  contentRuntimeListeners.forEach((fn) => fn(bgTabMessages[0].msg, {}, () => {}));
  assert.strictEqual(video.currentTime, 2.6);

  // Verify background VIDUB_SUMMARIZE proxy
  const sumRes = await callBg({ type: "VIDUB_SUMMARIZE", sessionId: "sess_v3", payload: { up_to_time: 10.0 } }, {});
  assert.strictEqual(sumRes.ok, true);
  assert.strictEqual(sumRes.data.chapters[0].title, "Mở đầu");

  intervals.forEach(clearInterval);
  timers.forEach(clearTimeout);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
''',
        encoding="utf-8",
    )

    proc = subprocess.run([node_exe, str(harness), str(ext_dir)], capture_output=True, text=True, timeout=25)
    assert proc.returncode == 0, f"v3 modular extension test failed:\n{proc.stdout}\n{proc.stderr}"


def test_extension_v3_sidepanel_and_popup_behavioral_and_xss(tmp_path: Path) -> None:
    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("node not installed")

    ext_dir = Path(__file__).resolve().parent.parent / "extension"
    harness = tmp_path / "test_v3_panels_harness.js"
    harness.write_text(
        r'''
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const extDir = process.argv[2];

class FakeClassList {
  constructor() { this.set = new Set(); }
  add(...xs) { xs.forEach((x) => this.set.add(x)); }
  remove(...xs) { xs.forEach((x) => this.set.delete(x)); }
  contains(x) { return this.set.has(x); }
}

class FakeEl {
  constructor(tag = "DIV", id = "") {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.className = "";
    this.classList = new FakeClassList();
    this.children = [];
    this.attrs = {};
    this.listeners = {};
    this.textContent = "";
    this.value = "";
    this.checked = false;
    this.disabled = false;
  }
  appendChild(el) { this.children.push(el); return el; }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  dispatch(ev, arg = {}) { (this.listeners[ev] || []).forEach((fn) => fn(arg)); }
  scrollIntoView() {}
}

// ---- 1. Test sidepanel.js against actual sidepanel.html IDs ----
const spHtml = fs.readFileSync(path.join(extDir, "sidepanel.html"), "utf8");
const spJs = fs.readFileSync(path.join(extDir, "sidepanel.js"), "utf8");
const spIds = [...spHtml.matchAll(/id="([^"]+)"/g)].map((m) => m[1]);
const spEls = {};
for (const id of spIds) spEls[id] = new FakeEl("DIV", id);

let spStorage = { glossary: [], subtitleMode: "vi", serverUrl: "http://127.0.0.1:8000", llmApiKey: "", llmBaseUrl: "", llmModel: "" };
const spSent = [];
const spRuntimeListeners = [];

vm.runInNewContext(spJs, {
  URL,
  document: {
    getElementById: (id) => spEls[id] || null,
    createElement: (tag) => new FakeEl(tag),
  },
  chrome: {
    storage: {
      local: {
        get: async (d) => ({ ...d, ...spStorage }),
        set: async (patch) => { spStorage = { ...spStorage, ...patch }; },
      },
      onChanged: { addListener() {} },
    },
    runtime: {
      lastError: null,
      onMessage: { addListener: (fn) => spRuntimeListeners.push(fn) },
      sendMessage: (msg, cb) => {
        spSent.push(msg);
        if (msg.type === "VIDUB_SIDEPANEL_GET_STATE") {
          cb({
            ok: true,
            tabId: 99,
            state: {
              active: true,
              sessionId: "sess_sp",
              videoId: "vid99",
              title: "<script>alert('xss')</script> Mail Guide",
              currentTime: 25.0,
              activeCueId: "c1",
              status: "streaming",
              sourceKind: "whisper_chunk",
              cues: [
                { cue_id: "c1", seq: 0, start: 5.0, end: 12.0, text_en: "SMTP <img src=x>", text_vi: "Giao thức SMTP", speaker: "Speaker M" },
                { cue_id: "c2", seq: 1, start: 20.0, end: 30.0, text_en: "Queue workers", text_vi: "Hàng đợi worker", speaker: "Speaker F" },
              ],
            },
          });
        } else if (msg.type === "VIDUB_SUMMARIZE") {
          cb({
            ok: true,
            data: {
              overview: "Tóm tắt <b>an toàn</b> về SMTP.",
              cues_covered: 2,
              chapters: [
                { timestamp: 20.0, title: "Worker <script>x</script>", summary: "Xử lý hàng đợi" },
              ],
            },
          });
        } else if (cb) {
          cb({ ok: true });
        }
      },
    },
  },
  setTimeout,
  clearTimeout,
  Date,
  console,
});

// ---- 2. Test popup.js v3 controls against actual popup.html IDs ----
const popHtml = fs.readFileSync(path.join(extDir, "popup.html"), "utf8");
const popJs = fs.readFileSync(path.join(extDir, "popup.js"), "utf8");
const popIds = [...popHtml.matchAll(/id="([^"]+)"/g)].map((m) => m[1]);
const popEls = {};
for (const id of popIds) popEls[id] = new FakeEl("INPUT", id);

let popSaved = null;
const popSent = [];
const popSidePanelOpened = [];

vm.runInNewContext(popJs, {
  URL,
  document: { getElementById: (id) => popEls[id] || null },
  setTimeout: () => 0,
  window: { close() {} },
  chrome: {
    sidePanel: { open: async (opts) => { popSidePanelOpened.push(opts); } },
    storage: {
      local: {
        get: async (d) => ({ ...d, glossary: [{ source: "SMTP", target: "SMTP" }] }),
        set: async (obj) => { popSaved = obj; },
      },
    },
    runtime: {
      lastError: null,
      sendMessage: (msg, cb) => {
        popSent.push(msg);
        if (cb) cb({ ok: true, data: { ok: true, has_env_llm_key: false } });
      },
    },
    tabs: {
      query: (_q, cb) => cb([{ id: 77 }]),
      sendMessage: (_id, _m, cb) => { if (cb) cb(); },
    },
  },
  console,
});

(async () => {
  await new Promise((r) => setTimeout(r, 40));

  // SidePanel: Title & cues rendered safely via textContent (zero XSS)
  assert.strictEqual(spEls["sp-video-title"].textContent, "<script>alert('xss')</script> Mail Guide");
  assert.strictEqual(spEls["transcript-list"].children.length, 2);

  // Toggle bilingual in SidePanel -> EN text appears safely
  spEls["mode-bilingual-btn"].dispatch("click");
  const firstCue = spEls["transcript-list"].children[0];
  const enNode = firstCue.children.find((c) => c.className === "cue-text-en");
  assert(enNode && enNode.textContent === "SMTP <img src=x>");

  // Click second cue -> sends VIDUB_SIDEPANEL_JUMP with time=20
  spEls["transcript-list"].children[1].dispatch("click");
  const jumpMsg = spSent.find((m) => m.type === "VIDUB_SIDEPANEL_JUMP");
  assert(jumpMsg, "Clicking cue must send VIDUB_SIDEPANEL_JUMP");
  assert.strictEqual(jumpMsg.tabId, 99);
  assert.strictEqual(jumpMsg.time, 20);
  assert.strictEqual(jumpMsg.cueId, "c2");

  // Summary tab: click 'Tóm tắt tới lúc này' -> sends VIDUB_SUMMARIZE and renders clickable chapter
  spEls["tab-btn-summary"].dispatch("click");
  spEls["btn-summarize-now"].dispatch("click");
  await new Promise((r) => setTimeout(r, 30));
  const sumMsg = spSent.find((m) => m.type === "VIDUB_SUMMARIZE");
  assert(sumMsg && sumMsg.sessionId === "sess_sp" && sumMsg.payload.up_to_time === 25);
  assert.strictEqual(spEls["summary-overview-text"].textContent, "Tóm tắt <b>an toàn</b> về SMTP.");
  assert.strictEqual(spEls["summary-chapters"].children.length, 1);
  // Click chapter -> jumps to 20s
  const jumpsBefore = spSent.filter((m) => m.type === "VIDUB_SIDEPANEL_JUMP").length;
  spEls["summary-chapters"].children[0].dispatch("click");
  assert.strictEqual(spSent.filter((m) => m.type === "VIDUB_SIDEPANEL_JUMP").length, jumpsBefore + 1);

  // Glossary tab: add custom term, add IT preset, delete one -> persists to chrome.storage.local
  spEls["tab-btn-glossary"].dispatch("click");
  spEls["glossary-source"].value = "queue";
  spEls["glossary-target"].value = "hàng đợi";
  spEls["glossary-form"].dispatch("submit", { preventDefault() {} });
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(JSON.stringify(spStorage.glossary), JSON.stringify([{ source: "queue", target: "hàng đợi" }]));

  spEls["glossary-preset-it-btn"].dispatch("click");
  await new Promise((r) => setTimeout(r, 20));
  assert(spStorage.glossary.some((g) => g.source === "SMTP"));
  assert(spStorage.glossary.some((g) => g.source === "Kubernetes"));
  const countBeforeDel = spStorage.glossary.length;

  // Delete first item ("queue")
  const firstDelBtn = spEls["glossary-list"].children[0].children.find((c) => c.className === "glossary-del-btn");
  assert(firstDelBtn, "Delete button missing");
  firstDelBtn.dispatch("click");
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(spStorage.glossary.length, countBeforeDel - 1);
  assert(!spStorage.glossary.some((g) => g.source === "queue"));

  // Popup v3 controls: subtitleMode <-> showSubtitles sync, fontSize, autoCompress, multiSpeaker, openSidePanelBtn
  popEls.subtitleMode.value = "bilingual";
  popEls.subtitleMode.dispatch("change");
  assert.strictEqual(popEls.showSubtitles.checked, true);
  popEls.subtitleFontSize.value = "24";
  popEls.subtitleFontSize.dispatch("input");
  assert.strictEqual(popEls.subtitleFontSizeVal.textContent, "24px");
  popEls.autoCompress.checked = false;
  popEls.multiSpeaker.checked = true;
  await popEls.saveBtn.listeners.click[0]();
  assert.strictEqual(popSaved.subtitleMode, "bilingual");
  assert.strictEqual(popSaved.showSubtitles, true);
  assert.strictEqual(popSaved.subtitleFontSize, 24);
  assert.strictEqual(popSaved.autoCompress, false);
  assert.strictEqual(popSaved.multiSpeaker, true);
  assert.strictEqual("glossary" in popSaved, false, "Popup save must NOT overwrite glossary");

  popEls.openSidePanelBtn.dispatch("click");
  await new Promise((r) => setTimeout(r, 20));
  assert(popSent.some((m) => m.type === "VIDUB_OPEN_SIDEPANEL" && m.tabId === 77));
  assert(popSidePanelOpened.some((o) => o.tabId === 77));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
''',
        encoding="utf-8",
    )

    proc = subprocess.run([node_exe, str(harness), str(ext_dir)], capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f"v3 sidepanel/popup test failed:\n{proc.stdout}\n{proc.stderr}"
