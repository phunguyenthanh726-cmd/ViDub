from __future__ import annotations

from pathlib import Path
from typing import Iterable

from app.models import Segment


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into SRT timestamp HH:MM:SS,mmm."""
    clamped = max(0.0, float(seconds))
    total_ms = int(round(clamped * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def build_srt(segments: Iterable[Segment], use_vietnamese: bool = True, use_synced_times: bool = True) -> str:
    """Build valid SRT subtitle text from segments."""
    blocks: list[str] = []
    cue_num = 1
    for seg in segments:
        text = (seg.text_vi if use_vietnamese else seg.text_en).strip()
        if not text:
            continue
        if use_synced_times and seg.synced_start is not None and seg.synced_end is not None:
            start = seg.synced_start
            end = max(seg.synced_end, start + 0.1)
        else:
            start = seg.start
            end = max(seg.end, start + 0.1)

        blocks.append(
            f"{cue_num}\n"
            f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n"
            f"{text}\n"
        )
        cue_num += 1
    return "\n".join(blocks)


def write_srt(
    segments: Iterable[Segment],
    output_path: Path,
    use_vietnamese: bool = True,
    use_synced_times: bool = True,
) -> Path:
    content = build_srt(segments, use_vietnamese=use_vietnamese, use_synced_times=use_synced_times)
    output_path.write_text(content, encoding="utf-8")
    return output_path


def escape_ffmpeg_subtitle_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg's libass subtitles='...' filter (handles Windows drive colons and quotes)."""
    raw = str(path.resolve()).replace("\\", "/")
    raw = raw.replace(":", "\\:")
    # Inside FFmpeg single-quoted filtergraph args ('...'), a literal apostrophe requires closing, escaping, reopening.
    raw = raw.replace("'", "'\\\\\\''")
    return raw
