from __future__ import annotations

import array
import math
import shutil
import wave
from pathlib import Path
from typing import Callable, Optional

from app.models import Segment
from app.services.ffmpeg_utils import (
    decode_to_pcm_wav,
    probe_wav_duration,
    time_stretch_wav,
)


DEFAULT_SAMPLE_RATE = 44100


def _apply_edge_fades(samples: array.array, sample_rate: int, fade_ms: float = 5.0) -> None:
    """Apply short linear fade-in and fade-out in place to prevent boundary clicks."""
    n = len(samples)
    if n < 4:
        return
    fade_len = min(int(sample_rate * fade_ms / 1000.0), n // 4)
    if fade_len <= 1:
        return
    for i in range(fade_len):
        gain = i / float(fade_len)
        samples[i] = int(samples[i] * gain)
        samples[n - 1 - i] = int(samples[n - 1 - i] * gain)


def _apply_edge_fades_to_wav(in_wav: Path, out_wav: Path, fade_ms: float = 5.0) -> float:
    """Apply short linear fade-in/out to a 16-bit mono WAV without re-trimming speech onsets."""
    with wave.open(str(in_wav), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if channels != 1 or sampwidth != 2:
        raise ValueError(f"Expected 16-bit mono WAV, got channels={channels}, sampwidth={sampwidth}")

    samples = array.array("h")
    samples.frombytes(raw)
    _apply_edge_fades(samples, sample_rate, fade_ms=fade_ms)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())

    return len(samples) / float(sample_rate)


def trim_wav_silence(
    in_wav: Path,
    out_wav: Path,
    *,
    threshold: int = 350,
    pad_start_ms: float = 25.0,
    pad_end_ms: float = 35.0,
    window_ms: float = 10.0,
) -> float:
    """
    Trim leading and trailing silence from a 16-bit mono PCM WAV file.
    Returns the resulting duration in seconds.
    """
    with wave.open(str(in_wav), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if channels != 1 or sampwidth != 2:
        raise ValueError(f"Expected 16-bit mono WAV, got channels={channels}, sampwidth={sampwidth}")

    samples = array.array("h")
    samples.frombytes(raw)
    total = len(samples)
    if total == 0:
        shutil.copyfile(in_wav, out_wav)
        return 0.0

    win = max(1, int(sample_rate * window_ms / 1000.0))
    first_active: Optional[int] = None
    last_active: Optional[int] = None

    for start in range(0, total, win):
        end = min(total, start + win)
        peak = 0
        for s in samples[start:end]:
            a = -s if s < 0 else s
            if a > peak:
                peak = a
                if peak >= threshold:
                    break
        if peak >= threshold:
            if first_active is None:
                first_active = start
            last_active = end

    if first_active is None or last_active is None:
        # Pure silence clip: keep original without crashing
        trimmed = samples
    else:
        pad_start = int(sample_rate * pad_start_ms / 1000.0)
        pad_end = int(sample_rate * pad_end_ms / 1000.0)
        lo = max(0, first_active - pad_start)
        hi = min(total, last_active + pad_end)
        trimmed = array.array("h", samples[lo:hi])

    _apply_edge_fades(trimmed, sample_rate)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(trimmed.tobytes())

    return len(trimmed) / float(sample_rate)


def compute_slot_budget(
    seg: Segment,
    next_seg: Optional[Segment],
    *,
    effective_start: float,
    total_duration: float,
    min_gap: float = 0.06,
    max_borrow: float = 0.85,
) -> tuple[float, float]:
    """
    Compute (available_duration, hard_limit_end) for placing `seg` starting at `effective_start`.
    Borrows natural pause before `next_seg` up to `max_borrow` seconds while preserving `min_gap`.
    """
    natural_end = max(seg.end, effective_start + 0.15)

    if next_seg is not None:
        hard_limit = max(effective_start + 0.15, next_seg.start - min_gap)
        desired_end = min(hard_limit, natural_end + max_borrow)
        available = max(0.18, desired_end - effective_start)
        return available, hard_limit

    if total_duration > 0:
        hard_limit = max(effective_start + 0.15, total_duration - 0.03)
        desired_end = min(hard_limit, natural_end + max_borrow)
        available = max(0.18, desired_end - effective_start)
        return available, hard_limit

    desired_end = natural_end + max_borrow
    return max(0.18, desired_end - effective_start), desired_end


def assemble_timeline_wav(
    placements: list[tuple[float, Path]],
    output_wav: Path,
    *,
    total_duration: float,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """
    Assemble non-overlapping synced PCM clips into a single sample-accurate mono WAV timeline.
    Streams in chunks so multi-hour videos use constant memory and have zero cumulative drift.
    """
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(placements, key=lambda item: item[0])

    # Determine final frame count so neither video duration nor trailing speech gets truncated
    max_end_sec = max(0.0, float(total_duration))
    for start_sec, clip_path in ordered:
        clip_dur = probe_wav_duration(clip_path)
        if start_sec + clip_dur > max_end_sec:
            max_end_sec = start_sec + clip_dur

    total_frames = max(1, int(math.ceil(max_end_sec * sample_rate)))
    zero_chunk = b"\x00\x00" * sample_rate  # 1 second of 16-bit mono silence

    def _write_silence(wf: wave.Wave_write, num_frames: int) -> None:
        remaining = num_frames
        while remaining > 0:
            step = min(remaining, sample_rate)
            wf.writeframes(zero_chunk[: step * 2])
            remaining -= step

    cursor_frame = 0
    with wave.open(str(output_wav), "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(sample_rate)

        for start_sec, clip_path in ordered:
            target_frame = max(cursor_frame, int(round(max(0.0, start_sec) * sample_rate)))
            if target_frame > cursor_frame:
                _write_silence(out_wf, target_frame - cursor_frame)
                cursor_frame = target_frame

            with wave.open(str(clip_path), "rb") as clip_wf:
                if (
                    clip_wf.getnchannels() != 1
                    or clip_wf.getsampwidth() != 2
                    or clip_wf.getframerate() != sample_rate
                ):
                    raise ValueError(
                        f"Clip '{clip_path.name}' must be 16-bit mono {sample_rate}Hz WAV."
                    )
                while True:
                    chunk = clip_wf.readframes(sample_rate)
                    if not chunk:
                        break
                    out_wf.writeframes(chunk)
                    cursor_frame += len(chunk) // 2

        if cursor_frame < total_frames:
            _write_silence(out_wf, total_frames - cursor_frame)

    return output_wav


def sync_and_assemble_segments(
    segments: list[Segment],
    raw_audio_map: dict[int, Optional[Path]],
    work_dir: Path,
    output_wav: Path,
    *,
    total_duration: float,
    time_sync: bool = True,
    max_speed: float = 1.75,
    min_gap: float = 0.06,
    max_borrow: float = 0.85,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    resynth_fast_cb: Optional[Callable[[Segment, int, Path], Optional[Path]]] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> tuple[list[Segment], Path]:
    """
    Core Adaptive Time-Sync Engine:
    1. Decodes each TTS clip to uniform PCM WAV and trims leading/trailing silence.
    2. Computes available time slot (borrowing natural pause up to `max_borrow` while keeping `min_gap`).
    3. If clip exceeds slot and `time_sync=True`:
       - For large ratios (>1.30x) with `resynth_fast_cb`: re-synthesizes with native faster Edge-TTS prosody
         for sharper consonant articulation, then fine-tunes with pitch-preserving FFmpeg `atempo`.
       - Otherwise applies pitch-preserving FFmpeg `atempo`, capped at `max_speed`.
    4. Prevents overlap via monotonic placement (`effective_start = max(seg.start, prev_end + min_gap)`)
       and recovers automatically at the next pause.
    5. Assembles sample-accurate master Vietnamese narration WAV.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    ordered_segments = sorted(segments, key=lambda s: (s.start, s.index))

    synced_segments: list[Segment] = []
    placements: list[tuple[float, Path]] = []
    prev_end: Optional[float] = None
    total = len(ordered_segments)

    def _has_audio_clip(s: Segment) -> bool:
        p = raw_audio_map.get(s.index)
        return bool(p and p.exists())

    for pos, seg in enumerate(ordered_segments):
        raw_path = raw_audio_map.get(seg.index)
        if not raw_path or not raw_path.exists():
            synced_segments.append(
                seg.model_copy(
                    update={
                        "synced_start": seg.start,
                        "synced_end": seg.end,
                        "speed_ratio": 1.0,
                        "tts_raw_duration": 0.0,
                        "overflow_ms": 0,
                    }
                )
            )
            continue

        decoded_wav = work_dir / f"seg_{seg.index:04d}_dec.wav"
        trimmed_wav = work_dir / f"seg_{seg.index:04d}_trim.wav"
        decode_to_pcm_wav(raw_path, decoded_wav, sample_rate=sample_rate)
        raw_dur = trim_wav_silence(decoded_wav, trimmed_wav)

        if raw_dur <= 0.01:
            synced_segments.append(
                seg.model_copy(
                    update={
                        "synced_start": seg.start,
                        "synced_end": seg.end,
                        "speed_ratio": 1.0,
                        "tts_raw_duration": 0.0,
                        "overflow_ms": 0,
                    }
                )
            )
            continue

        effective_start = seg.start if prev_end is None else max(seg.start, prev_end + min_gap)
        # Look ahead to the next segment that actually has spoken audio so muted/empty lines do not block gap borrowing.
        next_seg = next(
            (cand for cand in ordered_segments[pos + 1 :] if _has_audio_clip(cand)),
            None,
        )
        available_dur, hard_limit = compute_slot_budget(
            seg,
            next_seg,
            effective_start=effective_start,
            total_duration=total_duration,
            min_gap=min_gap,
            max_borrow=max_borrow,
        )

        final_wav = trimmed_wav
        if time_sync and raw_dur > available_dur * 1.015:
            needed_ratio = raw_dur / available_dur
            min_allowed_dur = raw_dur / max(1.0, max_speed)

            working_wav = trimmed_wav
            working_dur = raw_dur

            # Stage 1: Native Edge-TTS prosody acceleration for high speedups (> 1.30x)
            if needed_ratio > 1.30 and resynth_fast_cb is not None and max_speed > 1.15:
                target_boost = min(needed_ratio, max_speed)
                rate_pct = min(45, max(15, int(round((target_boost - 1.0) * 75))))
                fast_mp3 = work_dir / f"seg_{seg.index:04d}_fast.mp3"
                try:
                    resynthed = resynth_fast_cb(seg, rate_pct, fast_mp3)
                    if resynthed and resynthed.exists():
                        fast_dec = work_dir / f"seg_{seg.index:04d}_fast_dec.wav"
                        fast_trim = work_dir / f"seg_{seg.index:04d}_fast_trim.wav"
                        decode_to_pcm_wav(resynthed, fast_dec, sample_rate=sample_rate)
                        fast_dur = trim_wav_silence(fast_dec, fast_trim)
                        if 0.05 < fast_dur < working_dur:
                            working_wav = fast_trim
                            working_dur = fast_dur
                except Exception:
                    # Fall back cleanly to single-pass FFmpeg atempo
                    pass

            # Stage 2: Pitch-preserving FFmpeg atempo fine-tuning (capped at overall max_speed)
            target_dur = max(available_dur, min_allowed_dur)
            if working_dur > target_dur * 1.015:
                atempo_factor = working_dur / target_dur
                stretched_wav = work_dir / f"seg_{seg.index:04d}_sync.wav"
                time_stretch_wav(working_wav, stretched_wav, atempo_factor, sample_rate=sample_rate)
                # Apply micro-fades only (do not re-trim with tighter padding that could clip soft Vietnamese onsets)
                final_wav = work_dir / f"seg_{seg.index:04d}_final.wav"
                _apply_edge_fades_to_wav(stretched_wav, final_wav, fade_ms=5.0)
            else:
                final_wav = working_wav

        final_dur = probe_wav_duration(final_wav)
        synced_end = effective_start + final_dur
        speed_ratio = round(raw_dur / final_dur, 2) if final_dur > 0.01 else 1.0
        overflow_ms = max(0, int(round((synced_end - hard_limit) * 1000)))

        placements.append((effective_start, final_wav))
        prev_end = synced_end

        synced_segments.append(
            seg.model_copy(
                update={
                    "synced_start": round(effective_start, 3),
                    "synced_end": round(synced_end, 3),
                    "speed_ratio": speed_ratio,
                    "tts_raw_duration": round(raw_dur, 3),
                    "overflow_ms": overflow_ms,
                }
            )
        )

        if progress_cb and total > 0:
            pct = int(min(92, ((pos + 1) / total) * 92))
            progress_cb(pct, f"Đang căn chỉnh thời gian từng câu... ({pos + 1}/{total})")

    if progress_cb:
        progress_cb(95, "Đang ghép trục âm thanh thuyết minh tiếng Việt...")

    assemble_timeline_wav(
        placements,
        output_wav,
        total_duration=total_duration,
        sample_rate=sample_rate,
    )

    if progress_cb:
        progress_cb(100, "Đã hoàn tất căn chỉnh tốc độ và đồng bộ giọng đọc.")

    return synced_segments, output_wav
