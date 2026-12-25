from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from app.jobs import JobManager
from app.models import DubOptions, Segment
from app.services.downloader import download_video_from_url
from app.services.ffmpeg_utils import (
    export_audio_mp3,
    extract_audio_for_whisper,
    mux_dubbed_media,
    probe_media,
    probe_wav_duration,
)
from app.services.subtitles import write_srt
from app.services.sync import sync_and_assemble_segments
from app.services.transcriber import transcribe_audio
from app.services.translator import translate_segments
from app.services.tts import format_edge_rate, synthesize_segments, synthesize_text


def _find_source_media(jdir: Path) -> Optional[Path]:
    for p in sorted(jdir.glob("source.*")):
        if p.is_file() and not p.name.endswith(".part"):
            return p
    return None


def _scale_progress(base: int, span: int, pct: int) -> int:
    return max(base, min(base + span, int(round(base + (span * pct) / 100.0))))


def _run_tts_sync_and_mux(
    manager: JobManager,
    job_id: str,
    source_path: Path,
    segments: list[Segment],
    options: DubOptions,
    *,
    duration: float,
    has_video: bool,
    has_original_audio: bool,
    progress_start: int = 55,
) -> None:
    jdir = manager.job_dir(job_id)
    tts_dir = jdir / "tts"
    sync_dir = jdir / "sync"
    if tts_dir.exists():
        shutil.rmtree(tts_dir, ignore_errors=True)
    if sync_dir.exists():
        shutil.rmtree(sync_dir, ignore_errors=True)

    # Stage: TTS synthesis
    tts_span = int((100 - progress_start) * 0.45)
    sync_start = progress_start + tts_span
    sync_span = int((100 - progress_start) * 0.35)
    mux_start = sync_start + sync_span

    manager.update_job(
        job_id,
        status="synthesizing",
        progress=progress_start,
        stage_message=f"Đang tạo giọng đọc tiếng Việt ({options.voice})...",
    )

    raw_audio_map = synthesize_segments(
        segments,
        voice=options.voice,
        out_dir=tts_dir,
        progress_cb=lambda pct, msg: manager.update_job(
            job_id,
            status="synthesizing",
            progress=_scale_progress(progress_start, tts_span, pct),
            stage_message=msg,
        ),
    )

    # Stage: Adaptive Time-Sync & PCM Timeline Assembly
    manager.update_job(
        job_id,
        status="syncing",
        progress=sync_start,
        stage_message="Đang căn chỉnh tốc độ giọng đọc khớp từng câu (Time-Sync)...",
    )

    def _resynth_fast(seg: Segment, rate_pct: int, out_mp3: Path) -> Optional[Path]:
        return synthesize_text(
            seg.text_vi,
            options.voice,
            out_mp3,
            rate=format_edge_rate(rate_pct),
        )

    dub_wav = jdir / "dub_vi_master.wav"
    synced_segments, dub_wav = sync_and_assemble_segments(
        segments,
        raw_audio_map,
        sync_dir,
        dub_wav,
        total_duration=duration,
        time_sync=options.time_sync,
        max_speed=options.max_speed,
        resynth_fast_cb=_resynth_fast if options.time_sync else None,
        progress_cb=lambda pct, msg: manager.update_job(
            job_id,
            status="syncing",
            progress=_scale_progress(sync_start, sync_span, pct),
            stage_message=msg,
        ),
    )

    # Stage: Subtitles & Final Muxing
    manager.update_job(
        job_id,
        status="muxing",
        progress=mux_start,
        stage_message="Đang ghép âm thanh thuyết minh vào video & xuất phụ đề...",
        segments=synced_segments,
    )

    srt_en_path = write_srt(synced_segments, jdir / "subtitles_en.srt", use_vietnamese=False, use_synced_times=False)
    srt_vi_path = write_srt(synced_segments, jdir / "subtitles_vi.srt", use_vietnamese=True, use_synced_times=True)

    audio_mp3_path = jdir / "dub_vi.mp3"
    export_audio_mp3(dub_wav, audio_mp3_path)

    out_media_path = jdir / ("dubbed_output.mp4" if has_video else "dubbed_output.mp3")
    mux_dubbed_media(
        source_path,
        dub_wav,
        out_media_path,
        has_video=has_video,
        has_original_audio=has_original_audio,
        original_audio_volume=options.original_audio_volume,
        duck_original_audio=options.duck_original_audio,
        burn_subtitles_srt=srt_vi_path if (has_video and options.burn_subtitles) else None,
    )

    outputs = {
        "media": out_media_path.name,
        "audio_vi": audio_mp3_path.name,
        "srt_vi": srt_vi_path.name,
        "srt_en": srt_en_path.name,
    }
    manager.update_job(
        job_id,
        status="completed",
        progress=100,
        stage_message="Hoàn tất thuyết minh! Bạn có thể nghe thử và tải về ngay.",
        segments=synced_segments,
        outputs=outputs,
        error=None,
    )


def run_dub_pipeline(
    manager: JobManager,
    job_id: str,
    options: DubOptions,
    *,
    source_path: Optional[Path] = None,
    source_url: Optional[str] = None,
) -> None:
    """Execute the full English -> Vietnamese dubbing pipeline for a job."""
    jdir = manager.job_dir(job_id)
    try:
        # 1. Acquire source media
        if source_url:
            manager.update_job(
                job_id,
                status="downloading",
                progress=3,
                stage_message="Đang tải video từ đường dẫn...",
            )
            downloaded_path, title = download_video_from_url(
                source_url,
                jdir,
                progress_cb=lambda pct, msg: manager.update_job(
                    job_id,
                    status="downloading",
                    progress=_scale_progress(3, 15, pct),
                    stage_message=msg,
                ),
            )
            source_path = downloaded_path
            manager.update_job(job_id, source_name=title)
        elif source_path is None:
            source_path = _find_source_media(jdir)

        if source_path is None or not source_path.exists():
            raise FileNotFoundError("Không tìm thấy tệp video/âm thanh nguồn để xử lý.")

        # 2. Probe media & extract 16kHz mono audio for Whisper
        manager.update_job(
            job_id,
            status="extracting",
            progress=19,
            stage_message="Đang phân tích video & tách âm thanh gốc...",
        )
        info = probe_media(source_path)
        if not info.has_audio:
            raise ValueError("Tệp video này không có kênh âm thanh (audio) để nhận diện lời thoại.")

        manager.update_job(
            job_id,
            duration=round(info.duration, 3),
            has_video=info.has_video,
            has_original_audio=info.has_audio,
        )

        whisper_wav = jdir / "whisper_input_16k.wav"
        extract_audio_for_whisper(source_path, whisper_wav)
        # Cross-check duration from decoded PCM WAV so MP3s with album cover art or WebM/MKV streams
        # with missing container Duration headers always get exact duration for Time-Sync.
        wav_duration = probe_wav_duration(whisper_wav)
        effective_duration = max(info.duration, wav_duration)
        if effective_duration != info.duration:
            manager.update_job(job_id, duration=round(effective_duration, 3))

        # 3. Transcribe English speech locally with faster-whisper
        manager.update_job(
            job_id,
            status="transcribing",
            progress=22,
            stage_message=f"Đang nhận diện tiếng Anh bằng Whisper ({options.whisper_model})...",
        )
        segments = transcribe_audio(
            whisper_wav,
            model_size=options.whisper_model,
            language=options.source_language,
            total_duration=effective_duration,
            progress_cb=lambda pct, msg: manager.update_job(
                job_id,
                status="transcribing",
                progress=_scale_progress(22, 23, pct),
                stage_message=msg,
            ),
        )

        if not segments:
            raise ValueError(
                "Không phát hiện lời thoại tiếng Anh nào trong video. "
                "Hãy kiểm tra lại âm thanh hoặc thử mô hình Whisper lớn hơn (small/medium)."
            )

        manager.update_job(job_id, segments=segments)

        # 4. Translate EN -> VI
        manager.update_job(
            job_id,
            status="translating",
            progress=46,
            stage_message="Đang dịch lời thoại từ tiếng Anh sang tiếng Việt...",
        )
        translated_segments = translate_segments(
            segments,
            mode=options.translator,
            llm_api_key=options.llm_api_key,
            llm_base_url=options.llm_base_url,
            llm_model=options.llm_model,
            progress_cb=lambda pct, msg: manager.update_job(
                job_id,
                status="translating",
                progress=_scale_progress(46, 9, pct),
                stage_message=msg,
            ),
        )
        manager.update_job(job_id, segments=translated_segments)

        # 5. Synthesize Edge-TTS + Time-Sync + Mux
        _run_tts_sync_and_mux(
            manager,
            job_id,
            source_path,
            translated_segments,
            options,
            duration=effective_duration,
            has_video=info.has_video,
            has_original_audio=info.has_audio,
            progress_start=56,
        )
    except Exception as exc:
        manager.update_job(
            job_id,
            status="failed",
            stage_message="Quá trình thuyết minh gặp lỗi.",
            error=str(exc),
        )


def run_redub_pipeline(
    manager: JobManager,
    job_id: str,
    updated_segments: list[Segment],
    options: DubOptions,
) -> None:
    """Re-synthesize Vietnamese voice, re-sync, and re-mux using edited segments without re-running Whisper."""
    jdir = manager.job_dir(job_id)
    try:
        job = manager.get_job(job_id)
        if not job:
            raise KeyError(f"Job '{job_id}' không tồn tại.")
        source_path = _find_source_media(jdir)
        if not source_path or not source_path.exists():
            raise FileNotFoundError("Không tìm thấy tệp gốc để tạo lại bản thuyết minh.")

        manager.update_job(
            job_id,
            options=options,
            segments=updated_segments,
            error=None,
            progress=10,
            status="synthesizing",
            stage_message="Đang tạo lại bản thuyết minh với nội dung/cài đặt mới...",
        )

        _run_tts_sync_and_mux(
            manager,
            job_id,
            source_path,
            updated_segments,
            options,
            duration=job.duration,
            has_video=job.has_video,
            has_original_audio=job.has_original_audio,
            progress_start=12,
        )
    except Exception as exc:
        manager.update_job(
            job_id,
            status="failed",
            stage_message="Tạo lại thuyết minh thất bại.",
            error=str(exc),
        )
