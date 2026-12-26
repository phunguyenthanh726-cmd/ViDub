from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import LiveSessionCreateRequest, Segment
from app.services.live_media import ResolvedLiveMedia
from app.services.live_session import (
    BOOTSTRAP_CHUNK_SEC,
    LOOKAHEAD_HORIZON_SEC,
    SECOND_CHUNK_SEC,
    STEADY_CHUNK_SEC,
    LiveSessionManager,
)
from app.services.transcriber import transcribe_audio_groq
from tests.conftest import make_tone_wav


def test_transcribe_audio_groq_multipart_hallucination_and_fallback(tmp_path: Path, monkeypatch) -> None:
    wav = make_tone_wav(tmp_path / "g.wav", duration=2.0, freq=440.0, sample_rate=16000)
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.6,
                        "text": "Hello from Groq Whisper.",
                        "no_speech_prob": 0.05,
                        "avg_logprob": -0.2,
                        "compression_ratio": 1.1,
                    },
                    {
                        "start": 1.6,
                        "end": 2.0,
                        "text": "Thank you for watching.",
                        "no_speech_prob": 0.92,
                        "avg_logprob": -1.3,
                        "compression_ratio": 1.2,
                    },
                ]
            },
        )

    orig_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *a, **kw: orig_client(*a, **{**kw, "transport": httpx.MockTransport(handler)}),
    )

    segs = transcribe_audio_groq(
        wav,
        api_key="gsk_test_12345",
        language="en",
        initial_prompt="Video: SMTP Design.",
    )
    assert captured["url"] == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert captured["auth"] == "Bearer gsk_test_12345"
    assert len(segs) == 1
    assert segs[0].text_en == "Hello from Groq Whisper."


def test_chunk_ladder_retry_progress_full_process_and_no_key_persistence(tmp_path: Path) -> None:
    assert BOOTSTRAP_CHUNK_SEC == 9.5
    assert SECOND_CHUNK_SEC == 14.0
    assert STEADY_CHUNK_SEC == 18.0
    assert LOOKAHEAD_HORIZON_SEC == 90.0

    sample_bytes = make_tone_wav(tmp_path / "t.wav", duration=0.8, freq=500.0).read_bytes()
    extracted_lens: list[float] = []
    tts_attempts: dict[str, int] = {}
    tts_lock = threading.Lock()
    secret_asr_key = "gsk_secret_asr_never_save_999"

    def fake_resolver(url, **_kwargs):
        return ResolvedLiveMedia(
            url=url,
            title="Full Process Test",
            channel="Demo",
            description="Testing progress",
            duration=120.0,
            source_kind="whisper_chunk",
            audio_url="https://example.com/audio.m4a",
        )

    def fake_extractor(audio_source, start_sec, duration_sec, out_wav, http_headers=None):
        extracted_lens.append(round(duration_sec, 1))
        make_tone_wav(out_wav, duration=1.0, freq=440.0, sample_rate=16000)
        return out_wav

    def fake_transcriber(wav_path, *, total_duration, **_kwargs):
        return [
            Segment(index=0, start=0.2, end=3.0, text_en="Line one here."),
            Segment(index=1, start=3.2, end=6.0, text_en="Line two here."),
        ]

    def fake_translator(segments, **_kwargs):
        return [s.model_copy(update={"text_vi": f"VI {s.start:.1f}: {s.text_en}"}) for s in segments]

    def fake_tts(text, voice, out_mp3):
        with tts_lock:
            n = tts_attempts.get(text, 0) + 1
            tts_attempts[text] = n
        # Fail ONCE on the very first attempt of "Line two" to prove anti-gap retry recovers it!
        if "Line two" in text and n == 1:
            raise RuntimeError("Transient Edge-TTS hiccup")
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_bytes)
        return 0.8

    live_root = tmp_path / "live_v31"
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

    r_create = client.post(
        "/api/live/sessions",
        json={
            "url": "https://www.youtube.com/watch?v=progTest123",
            "asr_provider": "groq",
            "asr_api_key": secret_asr_key,
            "full_video_mode": False,
        },
    )
    assert r_create.status_code == 200
    assert secret_asr_key not in r_create.text
    sid = r_create.json()["session"]["session_id"]

    # Wait until worker hits lookahead pause (~90s)
    st = None
    for _ in range(80):
        st = client.get(f"/api/live/sessions/{sid}").json()
        if st["session"]["stage"] == "waiting_lookahead" or st["session"]["status"] == "ready":
            break
        time.sleep(0.05)

    assert st is not None
    assert extracted_lens[:3] == [9.5, 14.0, 18.0]
    assert st["session"]["progress_pct"] > 0.0
    assert st["session"]["processing_speed_x"] > 0.0
    assert len(st["session"]["covered_ranges"]) >= 1
    assert any("Line two" in c["text_en"] for c in st["cues"]), "Transient TTS failure must be retried and recovered!"

    # Enable full-process -> runs to 100% ready
    r_full = client.post(f"/api/live/sessions/{sid}/full-process")
    assert r_full.status_code == 200
    assert r_full.json()["session"]["full_video_mode"] is True

    for _ in range(80):
        st = client.get(f"/api/live/sessions/{sid}").json()
        if st["session"]["status"] == "ready":
            break
        time.sleep(0.05)

    assert st["session"]["status"] == "ready"
    assert st["session"]["progress_pct"] == 100.0
    assert st["session"]["stage"] == "ready"

    # Zero secret persistence on disk
    for jf in live_root.rglob("*.json"):
        assert secret_asr_key not in jf.read_text(encoding="utf-8")

    client.delete(f"/api/live/sessions/{sid}")


def test_extension_v31_stable_volume_autopause_and_progress_hud(tmp_path: Path) -> None:
    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("node not installed")

    ext_dir = Path(__file__).resolve().parent.parent / "extension"
    harness = tmp_path / "v31_harness.js"
    harness.write_text(
        r'''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const extDir = process.argv[2];

class FakeClassList {
  constructor() { this.set = new Set(); }
  add(...xs) { xs.forEach(x => this.set.add(x)); }
  remove(...xs) { xs.forEach(x => this.set.delete(x)); }
  toggle(x, force) {
    if (force === undefined) {
      if (this.set.has(x)) { this.set.delete(x); return false; }
      this.set.add(x); return true;
    }
    if (force) this.set.add(x); else this.set.delete(x);
    return Boolean(force);
  }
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
    this.style = {};
    this.dataset = {};
    this.disabled = false;
  }
  get firstChild() { return this.children[0] || null; }
  appendChild(el) { this.children.push(el); if (el.id) byId[el.id] = el; return el; }
  prepend(el) { this.children.unshift(el); if (el.id) byId[el.id] = el; return el; }
  removeChild(el) { this.children = this.children.filter(c => c !== el); return el; }
  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
  dispatch(ev, arg = {}) { (this.listeners[ev] || []).forEach(fn => fn(arg)); }
  querySelector(sel) {
    if (sel.startsWith(".")) {
      const cls = sel.slice(1);
      for (const c of this.children) {
        if (String(c.className || "").split(/\s+/).includes(cls)) return c;
        const found = c.querySelector && c.querySelector(sel);
        if (found) return found;
      }
    }
    if (sel === "span") {
      for (const c of this.children) {
        if (c.tagName === "SPAN") return c;
      }
    }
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
    this.readyState = 4;
    this.currentTime = 0;
    this.duration = 100;
    this.playbackRate = 1.0;
  }
  get volume() { return this._vol; }
  set volume(v) { this._vol = v; }
  pause() { this.paused = true; this.dispatch("pause"); }
  play() { this.paused = false; this.dispatch("play"); return Promise.resolve(); }
}

const byId = {};
const video = new FakeVideo();
const player = new FakeElement("div");
const rightControls = new FakeElement("div");
const progressBar = new FakeElement("div");
const dubInstances = [];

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
    dubInstances.push(this);
  }
  removeAttribute(a) { if (a === "src") { this.src = ""; this.currentTime = 0; } }
  pause() { this.paused = true; }
  play() { this.paused = false; this.ended = false; return Promise.resolve(); }
}

const fullProcessCalls = [];
let sessionInfo = {
  session_id: "s_v31",
  status: "streaming",
  stage: "whisper",
  source_kind: "whisper_chunk",
  asr_provider_used: "groq",
  duration: 100.0,
  progress_pct: 12.0,
  processing_speed_x: 4.5,
  full_video_mode: false,
  covered_ranges: [[0.0, 12.0]],
  cues_ready: 1,
};
let serverCues = [
  { cue_id: "c1", seq: 0, start: 1.0, end: 3.0, text_en: "Hello", text_vi: "Xin chào", audio_ready: true, audio_duration: 1.5 },
];

const chrome = {
  storage: {
    local: { get: async (d) => ({ ...d, autoBufferPause: true, bgVolume: 0.15 }) },
    onChanged: { addListener() {} },
  },
  runtime: {
    lastError: null,
    onMessage: { addListener() {} },
    sendMessage(msg, cb) {
      setTimeout(() => {
        if (msg.type === "VIDUB_CREATE_SESSION") {
          cb({ ok: true, data: { session: { ...sessionInfo }, cues: [...serverCues] } });
        } else if (msg.type === "VIDUB_FETCH_AUDIO") {
          cb({ ok: true, base64: Buffer.from("ID3").toString("base64") });
        } else if (msg.type === "VIDUB_POLL_CUES") {
          cb({ ok: true, data: { session: { ...sessionInfo }, cues: serverCues.filter(c => c.seq > msg.afterSeq) } });
        } else if (msg.type === "VIDUB_FULL_PROCESS") {
          fullProcessCalls.push(msg);
          sessionInfo.full_video_mode = true;
          cb({ ok: true, data: { session: { ...sessionInfo } } });
        } else {
          cb({ ok: true });
        }
      }, 5);
    },
  },
};

const timers = [], intervals = [];
const sandbox = {
  window: { location: { href: "https://www.youtube.com/watch?v=v31Test1234" }, addEventListener() {} },
  document: {
    title: "Test v3.1 - YouTube",
    activeElement: null,
    createElement: (t) => new FakeElement(t),
    getElementById: (id) => byId[id] || null,
    querySelector: (s) => (
      s === "video.html5-main-video" ? video :
      s === "#movie_player" ? player :
      s === ".ytp-right-controls" ? rightControls :
      s === ".ytp-progress-bar" ? progressBar : null
    ),
    addEventListener() {},
  },
  chrome,
  Audio: FakeAudio,
  URL: Object.assign(URL, { createObjectURL: () => "blob:https://www.youtube.com/v31", revokeObjectURL() {} }),
  Blob,
  Uint8Array,
  atob: (s) => Buffer.from(s, "base64").toString("binary"),
  performance,
  requestAnimationFrame: (fn) => setTimeout(() => fn(performance.now()), 5),
  cancelAnimationFrame: (id) => clearTimeout(id),
  setTimeout: (fn, ms) => { const id = setTimeout(fn, ms); timers.push(id); return id; },
  clearTimeout,
  setInterval: (fn, ms) => { const id = setInterval(fn, ms); intervals.push(id); return id; },
  clearInterval,
  console,
};

for (const file of ["shared.js", "audio_engine.js", "ui_overlay.js", "ask_overlay.js", "content.js"]) {
  vm.runInNewContext(fs.readFileSync(require("path").join(extDir, file), "utf8"), sandbox);
}

(async () => {
  await new Promise(r => setTimeout(r, 30));
  byId["vidub-yt-toggle-btn"].dispatch("click", { stopPropagation() {} });
  await new Promise(r => setTimeout(r, 120));

  // 1. Progress HUD & timeline markers populated
  const fill = byId["vidub-progress-fill"];
  assert.strictEqual(fill.style.width, "12.0%");
  const tl = byId["vidub-timeline-overlay"];
  assert(tl && tl.children.length === 1, "timeline marker must render covered range");
  assert.strictEqual(tl.children[0].style.width, "12.00%");

  // 2. Clicking "Hết 100%" calls VIDUB_FULL_PROCESS
  byId["vidub-full-process-btn"].dispatch("click", { stopPropagation() {} });
  await new Promise(r => setTimeout(r, 40));
  assert.strictEqual(fullProcessCalls.length, 1);

  // 3. Stable background volume stays locked at 15% even AFTER cue 1 finishes!
  video.currentTime = 1.1;
  await new Promise(r => setTimeout(r, 160));
  assert(video.volume < 0.25, "volume should be ducked during cue 1, got " + video.volume);
  const dub = dubInstances[0];
  dub.ended = true;
  dub.onended();
  await new Promise(r => setTimeout(r, 320));
  assert(video.volume < 0.25, "volume MUST stay locked stably at bgVolume between cues! got " + video.volume);

  // 4. Auto-Buffer Pause triggers when hitting uncovered region (t = 20s)
  video.currentTime = 20.0;
  await new Promise(r => setTimeout(r, 180));
  assert.strictEqual(video.paused, true, "video must auto-pause on uncovered region!");
  assert(!byId["vidub-skip-wait-btn"].classList.contains("hidden"), "skip-wait button must appear while auto-paused");

  // 5. Coverage arrives -> video auto-resumes!
  sessionInfo.covered_ranges = [[0.0, 30.0]];
  sessionInfo.progress_pct = 30.0;
  await new Promise(r => setTimeout(r, 380));
  assert.strictEqual(video.paused, false, "video must auto-resume once region is covered!");

  // 6. Manual user pause must NOT be overridden when coverage arrives
  video.pause();
  assert.strictEqual(video.paused, true);
  await new Promise(r => setTimeout(r, 250));
  assert.strictEqual(video.paused, true, "manual user pause must be respected!");

  // 7. Stop ViDub restores full original volume
  byId["vidub-yt-toggle-btn"].dispatch("click", { stopPropagation() {} });
  await new Promise(r => setTimeout(r, 380));
  assert(video.volume > 0.95, "stopping ViDub must restore full baseVolume, got " + video.volume);

  intervals.forEach(clearInterval);
  timers.forEach(clearTimeout);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
''',
        encoding="utf-8",
    )

    proc = subprocess.run([node_exe, str(harness), str(ext_dir)], capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f"v3.1 extension test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_stitch_chunk_segments_retains_long_mid_sentence_across_seam() -> None:
    from app.services.live_media import stitch_chunk_segments

    prev_text = "MX record, it begins transmitting the email to Yahoo Server via SMTP. The email might pass through"
    chunk_segs = [
        Segment(
            index=0,
            start=0.0,
            end=8.2,
            text_en="the email might pass through several relays before reaching Yahoo Server, where it is processed and stored.",
        ),
    ]
    stitched = stitch_chunk_segments(
        last_emitted_end=52.088,
        last_emitted_text=prev_text,
        chunk_segments=chunk_segs,
        chunk_start=49.088,
    )
    assert len(stitched) == 1
    assert "several relays before reaching Yahoo Server" in stitched[0].text_en
    assert not stitched[0].text_en.lower().startswith("the email might pass through")
    assert stitched[0].start >= 52.088


def test_clip_overlapping_cue_does_not_drop_long_new_segment(tmp_path: Path) -> None:
    from app.models import LiveCue
    from app.services.live_session import LiveSession

    req = LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=clipTest123")
    sess = LiveSession("clip_sess", req, tmp_path / "clip_sess")
    sess.cues = [
        LiveCue(
            cue_id="c_existing",
            seq=0,
            start=10.0,
            end=11.5,
            text_en="Short intro.",
            text_vi="Mở đầu ngắn.",
            audio_ready=True,
            audio_duration=1.2,
            source_kind="whisper_chunk",
        )
    ]
    new_segs = [Segment(index=0, start=10.5, end=17.5, text_en="Long continuation sentence covering many seconds.")]
    clipped = sess._clip_or_filter_overlapping_segments_locked(new_segs)
    assert len(clipped) == 1
    assert clipped[0].start == 11.5
    assert clipped[0].end == 17.5


def test_failed_tts_cue_is_excluded_from_covered_ranges(tmp_path: Path, monkeypatch) -> None:
    import app.services.live_session as live_session_mod

    # Speed up retry backoffs for deterministic unit test without disabling the test poll sleep
    real_sleep = time.sleep
    monkeypatch.setattr(live_session_mod.time, "sleep", lambda _s: None)
    sample_bytes = make_tone_wav(tmp_path / "ok.wav", duration=0.8, freq=480.0).read_bytes()

    def fake_resolver(url, **_kwargs):
        return ResolvedLiveMedia(
            url=url,
            title="Hole Protection Test",
            channel="Demo",
            description="Testing failed TTS exclusion",
            duration=11.5,
            source_kind="whisper_chunk",
            audio_url="https://example.com/audio.m4a",
        )

    def fake_extractor(audio_source, start_sec, duration_sec, out_wav, http_headers=None):
        make_tone_wav(out_wav, duration=1.0, freq=440.0, sample_rate=16000)
        return out_wav

    def fake_transcriber(wav_path, *, total_duration, **_kwargs):
        return [
            Segment(index=0, start=0.5, end=3.5, text_en="First working line."),
            Segment(index=1, start=4.0, end=8.0, text_en="Always broken line."),
            Segment(index=2, start=8.5, end=11.0, text_en="Third working line."),
        ]

    def fake_translator(segments, **_kwargs):
        return [s.model_copy(update={"text_vi": f"VI: {s.text_en}"}) for s in segments]

    def fake_tts(text, voice, out_mp3):
        if "Always broken line" in text:
            raise RuntimeError("Permanent TTS error")
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_bytes)
        return 0.8

    live_root = tmp_path / "live_holes"
    mgr = LiveSessionManager(
        live_root=live_root,
        resolver_fn=fake_resolver,
        chunk_extractor_fn=fake_extractor,
        transcriber_fn=fake_transcriber,
        translator_fn=fake_translator,
        tts_fn=fake_tts,
    )
    sess = mgr.create_session(LiveSessionCreateRequest(url="https://www.youtube.com/watch?v=holeTest123"))
    for _ in range(80):
        if sess.snapshot().status in {"ready", "error"}:
            break
        real_sleep(0.05)

    snap = sess.snapshot()
    assert snap.status == "ready"
    assert snap.cues_ready == 2
    # [4.0, 8.0] MUST NOT be sealed as covered!
    for a, b in snap.covered_ranges:
        assert not (a <= 4.5 and b >= 7.5), f"Failed TTS span [4.0, 8.0] must not be covered! Got {snap.covered_ranges}"
    mgr.close_all()


def test_reset_cache_endpoint_clears_cues_and_rebuilds(tmp_path: Path) -> None:
    sample_bytes = make_tone_wav(tmp_path / "rc.wav", duration=0.8, freq=510.0).read_bytes()
    call_counter = {"n": 0}

    def fake_resolver(url, **_kwargs):
        return ResolvedLiveMedia(
            url=url,
            title="Reset Cache Video",
            channel="Demo",
            description="Testing reset-cache endpoint",
            duration=10.0,
            source_kind="whisper_chunk",
            audio_url="https://example.com/audio.m4a",
        )

    def fake_extractor(audio_source, start_sec, duration_sec, out_wav, http_headers=None):
        make_tone_wav(out_wav, duration=1.0, freq=440.0, sample_rate=16000)
        return out_wav

    def fake_transcriber(wav_path, *, total_duration, **_kwargs):
        call_counter["n"] += 1
        return [Segment(index=0, start=0.2, end=3.5, text_en=f"Pass {call_counter['n']} line.")]

    def fake_translator(segments, **_kwargs):
        return [s.model_copy(update={"text_vi": f"VI: {s.text_en}"}) for s in segments]

    def fake_tts(text, voice, out_mp3):
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(sample_bytes)
        return 0.8

    live_root = tmp_path / "live_reset"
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

    r_create = client.post("/api/live/sessions", json={"url": "https://www.youtube.com/watch?v=resetTest12"})
    assert r_create.status_code == 200
    sid = r_create.json()["session"]["session_id"]

    st = None
    for _ in range(80):
        st = client.get(f"/api/live/sessions/{sid}").json()
        if st["session"]["status"] == "ready":
            break
        time.sleep(0.05)
    assert st["cues"] and "Pass 1" in st["cues"][0]["text_en"]

    r_reset = client.post(f"/api/live/sessions/{sid}/reset-cache")
    assert r_reset.status_code == 200
    assert r_reset.json()["cues"] == []

    for _ in range(80):
        st = client.get(f"/api/live/sessions/{sid}").json()
        if st["session"]["status"] == "ready" and st["cues"]:
            break
        time.sleep(0.05)
    assert st["session"]["status"] == "ready"
    assert any("Pass 2" in c["text_en"] for c in st["cues"])
    client.delete(f"/api/live/sessions/{sid}")


def test_transcribe_audio_vad_gap_recovery(tmp_path: Path, monkeypatch) -> None:
    import app.services.transcriber as transcriber_mod

    wav = make_tone_wav(tmp_path / "gap12s.wav", duration=12.0, freq=440.0, sample_rate=16000)

    class FakeModel:
        def transcribe(self, audio_array, **kwargs):
            if kwargs.get("vad_filter"):
                # Simulate Silero VAD dropping [3.0, 10.0] mid-chunk speech
                segs = [
                    SimpleNamespace(start=0.2, end=3.0, text="Opening sentence.", no_speech_prob=0.05, avg_logprob=-0.2, compression_ratio=1.1),
                    SimpleNamespace(start=10.0, end=11.8, text="Closing sentence.", no_speech_prob=0.05, avg_logprob=-0.2, compression_ratio=1.1),
                ]
            else:
                segs = [
                    SimpleNamespace(start=0.5, end=5.0, text="Recovered middle sentence.", no_speech_prob=0.05, avg_logprob=-0.2, compression_ratio=1.1),
                ]
            return iter(segs), SimpleNamespace(duration=12.0)

    monkeypatch.setattr(transcriber_mod, "get_whisper_model", lambda _size: FakeModel())

    segs = transcriber_mod.transcribe_audio(wav, model_size="base", language="en", total_duration=12.0)
    joined = " ".join(s.text_en for s in segs)
    assert "Opening sentence." in joined
    assert "Recovered middle sentence." in joined
    assert "Closing sentence." in joined
    # Verify chronological order
    starts = [s.start for s in segs]
    assert starts == sorted(starts)
