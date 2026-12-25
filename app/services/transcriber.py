from __future__ import annotations

import threading
import wave
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from app.config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE
from app.models import Segment


_MODEL_CACHE: dict[tuple[str, str, str], object] = {}
_MODEL_LOCK = threading.Lock()


def _resolve_device_and_compute() -> tuple[str, str]:
    device = WHISPER_DEVICE.lower().strip()
    compute = WHISPER_COMPUTE_TYPE.lower().strip()

    if device == "auto":
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda", "float16" if compute == "auto" else compute
        except Exception:
            pass
        return "cpu", "int8" if compute in {"auto", "float16"} else compute

    if device == "cpu" and compute == "float16":
        compute = "int8"
    return device, compute


def get_whisper_model(model_size: str):
    device, compute = _resolve_device_and_compute()
    key = (model_size, device, compute)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            from faster_whisper import WhisperModel

            _MODEL_CACHE[key] = WhisperModel(model_size, device=device, compute_type=compute)
        return _MODEL_CACHE[key]


def merge_short_segments(segments: list[Segment], max_gap: float = 0.25, max_merged_dur: float = 6.5) -> list[Segment]:
    """Merge very short fragmented clauses into smoother spoken phrases without losing time alignment."""
    if not segments:
        return []

    merged: list[Segment] = [segments[0].model_copy()]
    for seg in segments[1:]:
        prev = merged[-1]
        gap = seg.start - prev.end
        prev_dur = prev.end - prev.start
        seg_dur = seg.end - seg.start
        combined_dur = seg.end - prev.start
        prev_ends_sentence = prev.text_en.rstrip().endswith((".", "!", "?"))

        should_merge = (
            not prev_ends_sentence
            and gap <= max_gap
            and combined_dur <= max_merged_dur
            and (prev_dur < 0.85 or seg_dur < 0.75)
        )
        if should_merge:
            prev.end = max(prev.end, seg.end)
            prev.text_en = f"{prev.text_en.rstrip()} {seg.text_en.lstrip()}".strip()
        else:
            merged.append(seg.model_copy())

    for idx, seg in enumerate(merged):
        seg.index = idx
    return merged


def _load_wav_as_float32(wav_path: Path) -> np.ndarray:
    """Load 16-bit mono PCM WAV into normalized float32 numpy array (bypasses PyAV version quirks)."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(
                f"Expected 16-bit mono WAV for Whisper, got channels={wf.getnchannels()}, width={wf.getsampwidth()}"
            )
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_audio(
    wav_path: Path,
    *,
    model_size: str = "base",
    language: str = "en",
    total_duration: float = 0.0,
    initial_prompt: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> list[Segment]:
    """Transcribe English speech to timestamped segments using local faster-whisper."""
    if cancel_check and cancel_check():
        return []
    if progress_cb:
        progress_cb(5, f"Đang tải mô hình Whisper ({model_size})...")

    model = get_whisper_model(model_size)
    if cancel_check and cancel_check():
        return []
    audio_array = _load_wav_as_float32(wav_path)
    if audio_array.size == 0:
        return []

    if progress_cb:
        progress_cb(12, "Đang nhận diện giọng nói tiếng Anh...")

    def _collect(use_vad: bool) -> list[Segment]:
        if cancel_check and cancel_check():
            return []
        kwargs = {
            "language": language or "en",
            "beam_size": 5,
            "vad_filter": use_vad,
            "condition_on_previous_text": True,
        }
        if initial_prompt and initial_prompt.strip():
            kwargs["initial_prompt"] = initial_prompt.strip()
        if use_vad:
            kwargs["vad_parameters"] = {"min_silence_duration_ms": 400}

        raw_segments, info = model.transcribe(audio_array, **kwargs)
        duration = total_duration or float(getattr(info, "duration", 0.0) or 0.0)
        items: list[Segment] = []

        for seg in raw_segments:
            if cancel_check and cancel_check():
                return []
            text = " ".join((seg.text or "").split()).strip()
            if not text:
                continue
            # Guard against Whisper music/silence hallucinations
            no_speech_prob = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            avg_logprob = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
            compression_ratio = float(getattr(seg, "compression_ratio", 0.0) or 0.0)
            if compression_ratio >= 2.8:
                continue
            if not use_vad and no_speech_prob >= 0.72 and avg_logprob <= -1.0:
                continue
            if use_vad and no_speech_prob >= 0.85 and avg_logprob <= -1.1:
                continue
            start = max(0.0, float(seg.start))
            end = max(start + 0.08, float(seg.end))
            items.append(
                Segment(
                    index=len(items),
                    start=round(start, 3),
                    end=round(end, 3),
                    text_en=text,
                )
            )
            if progress_cb and duration > 0:
                pct = int(min(98, 12 + (end / duration) * 86))
                progress_cb(pct, f"Đang nhận diện lời thoại... ({len(items)} câu)")
        return items

    collected = _collect(use_vad=True)
    if cancel_check and cancel_check():
        return []
    # If VAD filtered out quiet speech or speech over loud music, retry once without VAD on non-silent audio.
    if not collected and float(np.max(np.abs(audio_array))) > 0.005:
        if progress_cb:
            progress_cb(50, "Thử nhận diện lại không dùng bộ lọc VAD cho đoạn âm thanh nhỏ...")
        collected = _collect(use_vad=False)

    if cancel_check and cancel_check():
        return []
    merged = merge_short_segments(collected)
    if progress_cb:
        progress_cb(100, f"Đã nhận diện xong {len(merged)} câu thoại.")
    return merged
