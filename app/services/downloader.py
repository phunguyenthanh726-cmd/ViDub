from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

from app.services.ffmpeg_utils import get_ffmpeg_exe


def validate_video_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL không hợp lệ. Vui lòng nhập đường dẫn bắt đầu bằng http:// hoặc https://")
    return cleaned


def _sanitize_title(title: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", title).strip()
    return (cleaned[:120] or "video").strip(" ._") or "video"


def download_video_from_url(
    url: str,
    dest_dir: Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> tuple[Path, str]:
    """Download video from a URL using yt-dlp and return (local_path, display_title)."""
    import yt_dlp

    cleaned_url = validate_video_url(url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_exe()

    def _hook(d: dict) -> None:
        if not progress_cb:
            return
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            pct = int(min(99, (downloaded / total) * 100)) if total else 0
            progress_cb(pct, f"Đang tải video từ link... ({pct}%)")
        elif status == "finished":
            progress_cb(100, "Đã tải xong, đang ghép định dạng video...")

    outtmpl = str(dest_dir / "source.%(ext)s")
    ydl_opts = {
        "format": "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4][height<=1080]/bestvideo[height<=1080]+bestaudio/best",
        "merge_output_format": "mp4",
        "outtmpl": outtmpl,
        "ffmpeg_location": ffmpeg_exe,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(cleaned_url, download=True)
        if not info:
            raise RuntimeError("Không thể trích xuất thông tin video từ đường dẫn đã cung cấp.")
        title = _sanitize_title(str(info.get("title") or "downloaded_video"))
        # Locate actual downloaded file
        requested = info.get("requested_downloads")
        candidates: list[Path] = []
        if requested and isinstance(requested, list):
            for item in requested:
                fp = item.get("filepath")
                if fp and Path(fp).exists():
                    candidates.append(Path(fp))
        prepared = Path(ydl.prepare_filename(info))
        if prepared.exists():
            candidates.append(prepared)
        mp4_candidate = prepared.with_suffix(".mp4")
        if mp4_candidate.exists():
            candidates.insert(0, mp4_candidate)

        if not candidates:
            for p in sorted(dest_dir.glob("source.*")):
                if p.is_file() and not p.name.endswith(".part"):
                    candidates.append(p)

        if not candidates:
            raise RuntimeError("Tải video hoàn tất nhưng không tìm thấy tệp đầu ra.")

        return candidates[0], title
