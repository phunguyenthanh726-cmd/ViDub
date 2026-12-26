from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Callable, Optional

import edge_tts

from app.config import PREVIEW_CACHE_DIR, VIETNAMESE_VOICES
from app.models import Segment


def format_edge_rate(percent_delta: int) -> str:
    """Format integer delta (e.g. 25 or -10) as Edge-TTS prosody rate ('+25%' or '-10%')."""
    clamped = max(-50, min(100, int(percent_delta)))
    return f"+{clamped}%" if clamped >= 0 else f"{clamped}%"


async def synthesize_text_async(
    text: str,
    voice: str,
    out_mp3: Path,
    *,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    max_retries: int = 5,
) -> Optional[Path]:
    """Synthesize a single Vietnamese text utterance to MP3 via Microsoft Edge-TTS."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return None

    resolved_pitch = (pitch or "+0Hz").strip() or "+0Hz"
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            if out_mp3.exists():
                out_mp3.unlink()
            communicate = edge_tts.Communicate(
                text=cleaned,
                voice=voice,
                rate=rate,
                pitch=resolved_pitch,
            )
            await communicate.save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 0:
                return out_mp3
            raise RuntimeError("Edge-TTS produced an empty audio file.")
        except Exception as exc:
            last_err = exc
            if out_mp3.exists():
                try:
                    out_mp3.unlink()
                except OSError:
                    pass
            if attempt + 1 < max_retries:
                await asyncio.sleep(min(5.0, 0.8 * (2**attempt)))

    raise RuntimeError(
        f"Edge-TTS không thể tạo giọng đọc cho câu '{cleaned[:40]}...' sau {max_retries} lần thử: {last_err}"
    ) from last_err


def synthesize_text(
    text: str,
    voice: str,
    out_mp3: Path,
    *,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    max_retries: int = 5,
) -> Optional[Path]:
    return asyncio.run(
        synthesize_text_async(
            text,
            voice,
            out_mp3,
            rate=rate,
            pitch=pitch,
            max_retries=max_retries,
        )
    )


async def synthesize_segments_async(
    segments: list[Segment],
    voice: str,
    out_dir: Path,
    *,
    concurrency: int = 2,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[int, Optional[Path]]:
    """Synthesize all Vietnamese segments concurrently with bounded semaphore."""
    out_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    results: dict[int, Optional[Path]] = {}
    completed = 0
    total = len(segments)

    async def _worker(seg: Segment) -> None:
        nonlocal completed
        async with semaphore:
            mp3_path = out_dir / f"seg_{seg.index:04d}_raw.mp3"
            if seg.text_vi.strip():
                path = await synthesize_text_async(seg.text_vi, voice, mp3_path)
            else:
                path = None
            results[seg.index] = path
            completed += 1
            if progress_cb and total > 0:
                pct = int(min(99, (completed / total) * 100))
                progress_cb(pct, f"Đang tạo giọng đọc Edge-TTS... ({completed}/{total} câu)")

    await asyncio.gather(*(_worker(seg) for seg in segments))
    if progress_cb:
        progress_cb(100, f"Đã tạo xong giọng đọc cho {total} câu.")
    return results


def synthesize_segments(
    segments: list[Segment],
    voice: str,
    out_dir: Path,
    *,
    concurrency: int = 2,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[int, Optional[Path]]:
    return asyncio.run(
        synthesize_segments_async(
            segments,
            voice,
            out_dir,
            concurrency=concurrency,
            progress_cb=progress_cb,
        )
    )


async def get_or_create_voice_preview_async(
    voice: str,
    text: Optional[str] = None,
    rate: str = "+0%",
    cache_dir: Optional[Path] = None,
) -> Path:
    """Return path to cached MP3 preview sample for a Vietnamese voice."""
    target_cache_dir = cache_dir or PREVIEW_CACHE_DIR
    target_cache_dir.mkdir(parents=True, exist_ok=True)
    voice_info = next((v for v in VIETNAMESE_VOICES if v["id"] == voice), None)
    sample_text = (text or (voice_info["sample_text"] if voice_info else "")).strip()
    if not sample_text:
        sample_text = "Xin chào! Đây là giọng đọc thuyết minh tiếng Việt."

    cache_key = hashlib.sha256(f"{voice}|{rate}|{sample_text}".encode("utf-8")).hexdigest()[:16]
    cached_path = target_cache_dir / f"preview_{voice}_{cache_key}.mp3"
    if cached_path.exists() and cached_path.stat().st_size > 0:
        return cached_path

    await synthesize_text_async(sample_text, voice, cached_path, rate=rate)
    return cached_path
