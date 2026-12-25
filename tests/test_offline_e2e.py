from __future__ import annotations

from pathlib import Path

import pytest

from app.jobs import JobManager
from app.models import DubOptions, Segment
from app.services.ffmpeg_utils import extract_audio_for_whisper, probe_media
from app.services.pipeline import run_dub_pipeline, run_redub_pipeline
from app.services.transcriber import transcribe_audio
from tests.conftest import make_synthetic_video, make_tone_wav


def test_transcriber_vad_zero_segment_fallback_retries_without_vad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When VAD drops all segments on non-silent audio, transcriber must retry once with vad_filter=False."""
    wav = make_tone_wav(tmp_path / "quiet.wav", duration=1.5, freq=300.0, amplitude=4000, sample_rate=16000)

    calls: list[bool] = []

    class _FakeSeg:
        def __init__(self) -> None:
            self.start = 0.1
            self.end = 1.2
            self.text = "Recovered quiet speech."

    class _FakeInfo:
        duration = 1.5

    class _FakeModel:
        def transcribe(self, audio, **kwargs):
            use_vad = bool(kwargs.get("vad_filter"))
            calls.append(use_vad)
            if use_vad:
                return iter([]), _FakeInfo()
            return iter([_FakeSeg()]), _FakeInfo()

    monkeypatch.setattr("app.services.transcriber.get_whisper_model", lambda size: _FakeModel())

    segs = transcribe_audio(wav, model_size="tiny", total_duration=1.5)
    assert calls == [True, False]
    assert len(segs) == 1
    assert segs[0].text_en == "Recovered quiet speech."


def test_offline_full_pipeline_and_redub_with_real_ffmpeg_and_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Deterministic offline end-to-end test covering:
    FFmpeg probe & 16kHz extraction -> ASR segments -> EN->VI translation -> TTS synthesis
    -> REAL Adaptive Time-Sync (including two-pass resynth & atempo)
    -> REAL FFmpeg sidechain-ducked mux + MP3 + SRT
    -> REAL Re-dub with edited lines, burned-in subtitles, and error=None clearing.
    """
    src_mp4 = make_synthetic_video(tmp_path / "clip.mp4", duration=6.0, with_audio=True)

    def _fake_transcribe(wav_path: Path, **kwargs) -> list[Segment]:
        assert wav_path.exists() and wav_path.stat().st_size > 1000
        return [
            Segment(index=0, start=0.3, end=1.6, text_en="Hello everyone."),
            Segment(index=1, start=1.8, end=3.2, text_en="Welcome to ViDub."),
            Segment(index=2, start=4.2, end=5.4, text_en="Time sync works automatically."),
        ]

    def _fake_translate(segments: list[Segment], **kwargs) -> list[Segment]:
        vi_map = {
            0: "Xin chào tất cả mọi người.",
            1: "Chào mừng đến với công cụ thuyết minh tự động ViDub.",
            2: "Tốc độ giọng đọc được căn chỉnh hoàn toàn tự động.",
        }
        return [seg.model_copy(update={"text_vi": vi_map[seg.index]}) for seg in segments]

    def _fake_synth_segments(segments: list[Segment], voice: str, out_dir: Path, **kwargs) -> dict[int, Path | None]:
        out_dir.mkdir(parents=True, exist_ok=True)
        durs = {0: 2.2, 1: 2.4, 2: 1.0}
        out: dict[int, Path | None] = {}
        for seg in segments:
            if not seg.text_vi.strip():
                out[seg.index] = None
            else:
                out[seg.index] = make_tone_wav(
                    out_dir / f"seg_{seg.index:04d}.wav",
                    duration=durs.get(seg.index, 1.4),
                    freq=440.0 + seg.index * 60.0,
                    leading_silence=0.15,
                    trailing_silence=0.15,
                )
        return out

    def _fake_synth_text(text: str, voice: str, out_mp3: Path, rate: str = "+0%", **kwargs) -> Path:
        return make_tone_wav(out_mp3.with_suffix(".wav"), duration=1.5, freq=520.0)

    monkeypatch.setattr("app.services.pipeline.transcribe_audio", _fake_transcribe)
    monkeypatch.setattr("app.services.pipeline.translate_segments", _fake_translate)
    monkeypatch.setattr("app.services.pipeline.synthesize_segments", _fake_synth_segments)
    monkeypatch.setattr("app.services.pipeline.synthesize_text", _fake_synth_text)

    manager = JobManager(jobs_root=tmp_path / "jobs")
    opts = DubOptions(
        voice="vi-VN-HoaiMyNeural",
        whisper_model="tiny",
        translator="free",
        original_audio_volume=0.15,
        duck_original_audio=True,
        time_sync=True,
        max_speed=1.75,
        burn_subtitles=False,
    )
    job = manager.create_job(source_type="upload", source_name="clip.mp4", options=opts)
    job_src = manager.job_dir(job.job_id) / "source.mp4"
    job_src.write_bytes(src_mp4.read_bytes())

    run_dub_pipeline(manager, job.job_id, opts, source_path=job_src)

    finished = manager.get_job(job.job_id)
    assert finished is not None
    assert finished.status == "completed", f"Pipeline failed: {finished.error}"
    assert finished.error is None
    assert len(finished.segments) == 3
    # Verify anti-overlap and zero drift on seg 2
    assert finished.segments[0].speed_ratio > 1.2
    assert finished.segments[1].synced_start >= finished.segments[0].synced_end
    assert finished.segments[2].synced_start == 4.2

    jdir = manager.job_dir(job.job_id)
    out_media = jdir / finished.outputs["media"]
    out_audio = jdir / finished.outputs["audio_vi"]
    assert probe_media(out_media).has_video is True
    assert probe_media(out_audio).has_audio is True

    # Simulate a prior failure, mute segment 1, enable burned-in subtitles, and Re-dub!
    manager.update_job(job.job_id, status="failed", error="Simulated previous failure")
    edited = [
        finished.segments[0].model_copy(update={"text_vi": "Câu một đã sửa"}),
        finished.segments[1].model_copy(update={"text_vi": ""}),  # muted middle segment
        finished.segments[2].model_copy(update={"text_vi": "Câu ba đã sửa"}),
    ]
    redub_opts = opts.model_copy(update={"voice": "vi-VN-NamMinhNeural", "burn_subtitles": True})
    run_redub_pipeline(manager, job.job_id, edited, redub_opts)

    redubbed = manager.get_job(job.job_id)
    assert redubbed is not None
    assert redubbed.status == "completed", f"Redub failed: {redubbed.error}"
    assert redubbed.error is None
    srt_vi = (jdir / redubbed.outputs["srt_vi"]).read_text(encoding="utf-8")
    assert "Câu một đã sửa" in srt_vi
    assert "Câu ba đã sửa" in srt_vi
    assert probe_media(jdir / redubbed.outputs["media"]).has_video is True
