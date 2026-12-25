from __future__ import annotations

from pathlib import Path

from app.models import Segment
from app.services.subtitles import build_srt, escape_ffmpeg_subtitle_path, format_srt_timestamp


def test_format_srt_timestamp_boundaries() -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(-3.5) == "00:00:00,000"
    assert format_srt_timestamp(1.234) == "00:00:01,234"
    assert format_srt_timestamp(0.9999) == "00:00:01,000"
    assert format_srt_timestamp(3661.505) == "01:01:01,505"


def test_build_srt_uses_synced_times_and_skips_empty() -> None:
    segments = [
        Segment(index=0, start=0.5, end=2.0, text_en="Hello", text_vi="Xin chào", synced_start=0.5, synced_end=1.8),
        Segment(index=1, start=2.1, end=3.0, text_en="Empty", text_vi="   "),
        Segment(index=2, start=3.2, end=4.5, text_en="World", text_vi="Thế giới", synced_start=3.3, synced_end=4.4),
    ]
    srt_vi = build_srt(segments, use_vietnamese=True, use_synced_times=True)
    assert "1\n00:00:00,500 --> 00:00:01,800\nXin chào" in srt_vi
    assert "2\n00:00:03,300 --> 00:00:04,400\nThế giới" in srt_vi
    assert "Empty" not in srt_vi

    srt_en = build_srt(segments, use_vietnamese=False, use_synced_times=False)
    assert "1\n00:00:00,500 --> 00:00:02,000\nHello" in srt_en
    assert "3\n00:00:03,200 --> 00:00:04,500\nWorld" in srt_en


def test_escape_ffmpeg_subtitle_path_windows_colon(tmp_path: Path) -> None:
    p = tmp_path / "sub's.srt"
    p.write_text("", encoding="utf-8")
    escaped = escape_ffmpeg_subtitle_path(p)
    if ":" in str(p.resolve()):
        assert "\\:" in escaped
    # Literal apostrophe inside FFmpeg single-quoted filter argument uses '\'' escaping
    assert "'\\\\\\''" in escaped
