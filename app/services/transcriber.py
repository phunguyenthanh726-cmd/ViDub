from __future__ import annotations

import threading
import time
import wave
from pathlib import Path
from typing import Callable, Optional

import httpx
import numpy as np

from app.config import GROQ_WHISPER_MODEL, WHISPER_COMPUTE_TYPE, WHISPER_DEVICE
from app.models import Segment


GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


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
    beam_size: int = 5,
    condition_on_previous_text: bool = True,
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

    def _collect(
        use_vad: bool,
        slice_audio: Optional[np.ndarray] = None,
        offset_sec: float = 0.0,
    ) -> list[Segment]:
        if cancel_check and cancel_check():
            return []
        target_audio = audio_array if slice_audio is None else slice_audio
        kwargs = {
            "language": language or "en",
            "beam_size": max(1, int(beam_size)),
            "vad_filter": use_vad,
            "condition_on_previous_text": bool(condition_on_previous_text),
        }
        if initial_prompt and initial_prompt.strip():
            kwargs["initial_prompt"] = initial_prompt.strip()
        if use_vad:
            kwargs["vad_parameters"] = {
                "threshold": 0.35,
                "min_silence_duration_ms": 300,
                "speech_pad_ms": 300,
            }

        raw_segments, info = model.transcribe(target_audio, **kwargs)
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
            if compression_ratio >= 3.2:
                continue
            if not use_vad and no_speech_prob >= 0.72 and avg_logprob <= -1.0:
                continue
            if use_vad and no_speech_prob >= 0.85 and avg_logprob <= -1.1:
                continue
            start = max(0.0, offset_sec + float(seg.start))
            end = max(start + 0.08, offset_sec + float(seg.end))
            items.append(
                Segment(
                    index=len(items),
                    start=round(start, 3),
                    end=round(end, 3),
                    text_en=text,
                )
            )
            if progress_cb and duration > 0 and slice_audio is None:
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
    elif collected:
        # Mid-Chunk VAD Gap Recovery: rescue loud >=4s leading/internal/trailing gaps skipped by Silero VAD.
        sample_rate = 16000
        audio_dur = len(audio_array) / float(sample_rate)
        if audio_dur >= 4.0:
            ordered = sorted(collected, key=lambda s: (s.start, s.end))
            gaps: list[tuple[float, float]] = []
            if ordered[0].start >= 4.0:
                gaps.append((0.0, ordered[0].start))
            for prev_seg, next_seg in zip(ordered, ordered[1:]):
                if next_seg.start - prev_seg.end >= 4.0:
                    gaps.append((prev_seg.end, next_seg.start))
            if audio_dur - ordered[-1].end >= 4.0:
                gaps.append((ordered[-1].end, audio_dur))

            recovered: list[Segment] = []
            for gap_start, gap_end in gaps:
                if cancel_check and cancel_check():
                    return []
                lo = max(0, int(gap_start * sample_rate))
                hi = min(len(audio_array), int(gap_end * sample_rate))
                if hi <= lo:
                    continue
                gap_slice = audio_array[lo:hi]
                rms = float(np.sqrt(np.mean(np.square(gap_slice))))
                if rms < 0.012:
                    continue
                rescued = _collect(use_vad=False, slice_audio=gap_slice, offset_sec=gap_start)
                for rseg in rescued:
                    # Clamp to gap bounds and avoid duplicating existing segments
                    if rseg.end <= gap_start + 0.05 or rseg.start >= gap_end - 0.05:
                        continue
                    clamped_start = max(gap_start, rseg.start)
                    clamped_end = min(gap_end, rseg.end)
                    if clamped_end - clamped_start < 0.1:
                        continue
                    overlaps_existing = any(
                        min(clamped_end, es.end) - max(clamped_start, es.start) > 0.25
                        for es in collected
                    )
                    if not overlaps_existing:
                        recovered.append(
                            rseg.model_copy(
                                update={
                                    "start": round(clamped_start, 3),
                                    "end": round(clamped_end, 3),
                                }
                            )
                        )
            if recovered:
                collected = sorted([*collected, *recovered], key=lambda s: (s.start, s.end))
                for idx, seg in enumerate(collected):
                    seg.index = idx

    if cancel_check and cancel_check():
        return []
    merged = merge_short_segments(collected)
    if progress_cb:
        progress_cb(100, f"Đã nhận diện xong {len(merged)} câu thoại.")
    return merged


def transcribe_audio_groq(
    wav_path: Path,
    *,
    api_key: str,
    language: str = "en",
    initial_prompt: Optional[str] = None,
    model: str = GROQ_WHISPER_MODEL,
    timeout_sec: float = 25.0,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> list[Segment]:
    """
    Transcribe a short audio WAV slice using Groq Cloud Whisper (`whisper-large-v3-turbo`).
    Free tier offers ~8h/day at ~200x realtime. Raises RuntimeError on API failure so callers
    can seamlessly fall back to local `faster-whisper`.
    """
    key = (api_key or "").strip()
    if not key:
        raise ValueError("Missing Groq API key for cloud Whisper.")
    if cancel_check and cancel_check():
        return []
    if not wav_path.exists() or wav_path.stat().st_size == 0:
        return []

    wav_bytes = wav_path.read_bytes()
    data: dict[str, str] = {
        "model": (model or GROQ_WHISPER_MODEL).strip(),
        "language": (language or "en").strip(),
        "response_format": "verbose_json",
        "temperature": "0",
    }
    if initial_prompt and initial_prompt.strip():
        data["prompt"] = initial_prompt.strip()[:220]

    headers = {"Authorization": f"Bearer {key}"}
    files = {"file": ("chunk.wav", wav_bytes, "audio/wav")}

    resp: Optional[httpx.Response] = None
    last_exc: Optional[Exception] = None
    with httpx.Client(timeout=timeout_sec) as client:
        for attempt in range(2):
            if cancel_check and cancel_check():
                return []
            try:
                resp = client.post(GROQ_TRANSCRIPTION_URL, headers=headers, data=data, files=files)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt == 0:
                    time.sleep(0.5)
                    continue
                break
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                raise RuntimeError(f"Groq Whisper connection error: {exc}") from exc

    if resp is None:
        raise RuntimeError(f"Groq Whisper returned no response: {last_exc}")
    if resp.status_code >= 400:
        raise RuntimeError(f"Groq Whisper API error ({resp.status_code}): {resp.text[:250]}")

    try:
        payload = resp.json()
    except Exception as exc:
        raise RuntimeError(f"Groq Whisper invalid JSON response: {resp.text[:200]}") from exc

    raw_segments = payload.get("segments") if isinstance(payload, dict) else None
    items: list[Segment] = []
    if isinstance(raw_segments, list):
        for seg in raw_segments:
            if not isinstance(seg, dict):
                continue
            text = " ".join(str(seg.get("text") or "").split()).strip()
            if not text:
                continue
            no_speech_prob = float(seg.get("no_speech_prob") or 0.0)
            avg_logprob = float(seg.get("avg_logprob") or 0.0)
            compression_ratio = float(seg.get("compression_ratio") or 0.0)
            if compression_ratio >= 3.2:
                continue
            if no_speech_prob >= 0.85 and avg_logprob <= -1.1:
                continue
            start = max(0.0, float(seg.get("start") or 0.0))
            end = max(start + 0.08, float(seg.get("end") or (start + 0.08)))
            items.append(
                Segment(
                    index=len(items),
                    start=round(start, 3),
                    end=round(end, 3),
                    text_en=text,
                )
            )
    elif isinstance(payload, dict) and str(payload.get("text") or "").strip():
        dur = float(payload.get("duration") or 1.0)
        items.append(
            Segment(
                index=0,
                start=0.0,
                end=round(max(0.1, dur), 3),
                text_en=" ".join(str(payload["text"]).split()).strip(),
            )
        )

    return merge_short_segments(items)
