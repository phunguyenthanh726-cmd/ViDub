from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from app.jobs import JobManager
from app.main import create_app
from app.models import DubOptions
from app.services.ffmpeg_utils import get_ffmpeg_exe, probe_media
from app.services.pipeline import run_dub_pipeline, run_redub_pipeline
from app.services.tts import synthesize_text_async


def _create_english_speech_video(out_mp4: Path, work_dir: Path) -> Path:
    """Generate a real English spoken clip via Edge-TTS and mux it into an H.264 MP4 video."""
    en_mp3 = work_dir / "en_speech.mp3"
    text = (
        "Hello everyone! Welcome to our quick demonstration. "
        "Artificial intelligence can now dub English videos into natural Vietnamese speech."
    )
    asyncio.run(synthesize_text_async(text, "en-US-AriaNeural", en_mp3))
    assert en_mp3.exists() and en_mp3.stat().st_size > 1000

    info = probe_media(en_mp3)
    dur = max(3.0, info.duration + 0.5)
    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=midnightblue:s=480x270:r=24:d={dur:.2f}",
        "-i",
        str(en_mp3),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ac",
        "2",
        "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.returncode == 0, proc.stderr
    return out_mp4


def test_real_end_to_end_dubbing_and_redub_pipeline(tmp_path: Path) -> None:
    """
    Full real-world integration test:
    English MP4 -> FFmpeg extract -> faster-whisper (tiny) -> Google Translate (EN->VI)
    -> Edge-TTS (vi-VN-HoaiMyNeural) -> Adaptive Time-Sync -> FFmpeg sidechain-ducked mux + SRT
    -> Re-dub with edited Vietnamese text + vi-VN-NamMinhNeural + burned-in subtitles.
    """
    src_mp4 = _create_english_speech_video(tmp_path / "english_demo.mp4", tmp_path)
    src_info = probe_media(src_mp4)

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
    job = manager.create_job(source_type="upload", source_name="english_demo.mp4", options=opts)
    # Copy source into job dir as the upload endpoint does
    job_source = manager.job_dir(job.job_id) / "source.mp4"
    job_source.write_bytes(src_mp4.read_bytes())

    run_dub_pipeline(manager, job.job_id, opts, source_path=job_source)

    finished = manager.get_job(job.job_id)
    assert finished is not None
    assert finished.status == "completed", f"Pipeline failed: {finished.error}"
    assert finished.progress == 100
    assert len(finished.segments) >= 1

    # Verify transcription, translation, and time-sync metadata
    all_en = " ".join(s.text_en.lower() for s in finished.segments)
    assert any(word in all_en for word in ("hello", "welcome", "vietnamese", "english", "intelligence"))
    for seg in finished.segments:
        assert seg.text_vi.strip() != ""
        assert seg.synced_start is not None and seg.synced_end is not None
        assert seg.synced_end > seg.synced_start
        assert seg.speed_ratio >= 0.9

    # Verify all output artifacts
    jdir = manager.job_dir(job.job_id)
    out_video = jdir / finished.outputs["media"]
    out_audio = jdir / finished.outputs["audio_vi"]
    out_srt_vi = jdir / finished.outputs["srt_vi"]
    out_srt_en = jdir / finished.outputs["srt_en"]

    assert out_video.exists() and out_video.stat().st_size > 10_000
    assert out_audio.exists() and out_audio.stat().st_size > 5_000
    assert "-->" in out_srt_vi.read_text(encoding="utf-8")
    assert "-->" in out_srt_en.read_text(encoding="utf-8")

    out_info = probe_media(out_video)
    assert out_info.has_video and out_info.has_audio
    assert abs(out_info.duration - src_info.duration) < 0.8

    # Now test Re-dubbing with edited Vietnamese text, Male voice, and Burned-in Subtitles!
    edited = [
        seg.model_copy(update={"text_vi": f"Bản chỉnh sửa số {seg.index + 1}: {seg.text_vi}"})
        for seg in finished.segments
    ]
    redub_opts = opts.model_copy(
        update={
            "voice": "vi-VN-NamMinhNeural",
            "original_audio_volume": 0.0,
            "burn_subtitles": True,
        }
    )
    run_redub_pipeline(manager, job.job_id, edited, redub_opts)

    redubbed = manager.get_job(job.job_id)
    assert redubbed is not None
    assert redubbed.status == "completed", f"Redub failed: {redubbed.error}"
    assert "Bản chỉnh sửa số 1:" in (jdir / redubbed.outputs["srt_vi"]).read_text(encoding="utf-8")
    assert probe_media(jdir / redubbed.outputs["media"]).has_video is True


def test_real_voice_preview_endpoint(tmp_path: Path) -> None:
    app = create_app(jobs_root=tmp_path / "jobs")
    client = TestClient(app)

    resp = client.post(
        "/api/voices/preview",
        json={"voice": "vi-VN-HoaiMyNeural", "text": "Xin chào, đây là bài kiểm tra giọng đọc."},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/mpeg")
    assert len(resp.content) > 2000
