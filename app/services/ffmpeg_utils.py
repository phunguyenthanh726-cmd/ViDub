from __future__ import annotations

import dataclasses
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional

from app.config import AUDIO_ONLY_EXTENSIONS
from app.services.subtitles import escape_ffmpeg_subtitle_path


_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_STREAM_RE = re.compile(r"Stream\s+#\d+:\d+.*:\s*Video:")
_AUDIO_STREAM_RE = re.compile(r"Stream\s+#\d+:\d+.*:\s*Audio:")
_VIDEO_DIM_RE = re.compile(r",\s*(\d{2,5})x(\d{2,5})(?:[\s,\[]|$)")


@dataclasses.dataclass(frozen=True)
class MediaInfo:
    duration: float
    has_video: bool
    has_audio: bool
    width: int = 0
    height: int = 0


def get_ffmpeg_exe() -> str:
    """Locate FFmpeg binary: prefer system PATH, fallback to bundled imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg not found on PATH and imageio-ffmpeg fallback failed. "
            "Install ffmpeg or imageio-ffmpeg."
        ) from exc
    raise RuntimeError("FFmpeg executable could not be located.")


def _run_ffmpeg(args: list[str], timeout: Optional[int] = None) -> subprocess.CompletedProcess[str]:
    ffmpeg = get_ffmpeg_exe()
    cmd = [ffmpeg, "-hide_banner", *args]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc


def probe_wav_duration(wav_path: Path) -> float:
    """Fast stdlib WAV duration reader (no subprocess)."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        if rate <= 0:
            return 0.0
        return frames / float(rate)


def probe_media(media_path: Path) -> MediaInfo:
    """Inspect duration, stream presence, and video dimensions using ffmpeg -i (works without ffprobe)."""
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    proc = _run_ffmpeg(["-i", str(media_path)])
    stderr = proc.stderr or ""

    is_audio_only_ext = media_path.suffix.lower() in AUDIO_ONLY_EXTENSIONS
    has_audio = bool(_AUDIO_STREAM_RE.search(stderr))
    has_video = False
    width = 0
    height = 0

    if not is_audio_only_ext:
        for line in stderr.splitlines():
            if not _VIDEO_STREAM_RE.search(line):
                continue
            # Ignore embedded album cover art streams (attached pic)
            if "(attached pic)" in line.lower():
                continue
            has_video = True
            dim_match = _VIDEO_DIM_RE.search(line)
            if dim_match and width == 0:
                width = int(dim_match.group(1))
                height = int(dim_match.group(2))
            break

    duration = 0.0
    match = _DURATION_RE.search(stderr)
    if match:
        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        duration = hours * 3600.0 + minutes * 60.0 + seconds
    elif media_path.suffix.lower() == ".wav":
        duration = probe_wav_duration(media_path)

    if not has_video and not has_audio:
        raise ValueError(f"Could not detect valid audio/video streams in '{media_path.name}'.")

    return MediaInfo(duration=duration, has_video=has_video, has_audio=has_audio, width=width, height=height)


def extract_audio_for_whisper(media_path: Path, out_wav: Path) -> Path:
    """Extract 16kHz mono PCM WAV for faster-whisper transcription."""
    proc = _run_ffmpeg(
        [
            "-y",
            "-i",
            str(media_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(out_wav),
        ]
    )
    if proc.returncode != 0 or not out_wav.exists():
        raise RuntimeError(f"Failed to extract audio for transcription:\n{proc.stderr[-1000:]}")
    return out_wav


def decode_to_pcm_wav(input_audio: Path, out_wav: Path, sample_rate: int = 44100) -> Path:
    """Decode any audio file (mp3/m4a/wav/etc.) to uniform 16-bit mono PCM WAV."""
    proc = _run_ffmpeg(
        [
            "-y",
            "-i",
            str(input_audio),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            str(out_wav),
        ]
    )
    if proc.returncode != 0 or not out_wav.exists():
        raise RuntimeError(f"Failed to decode audio '{input_audio.name}':\n{proc.stderr[-1000:]}")
    return out_wav


def build_atempo_filter(speed: float) -> str:
    """Build FFmpeg atempo filter chain compatible with all FFmpeg versions ([0.5, 2.0] per stage)."""
    if speed <= 0:
        raise ValueError(f"Speed must be positive, got {speed}")
    if abs(speed - 1.0) < 0.005:
        return ""

    factors: list[float] = []
    remaining = float(speed)
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    if abs(remaining - 1.0) >= 0.002 or not factors:
        factors.append(remaining)

    return ",".join(f"atempo={f:.4f}" for f in factors)


def time_stretch_wav(in_wav: Path, out_wav: Path, speed_ratio: float, sample_rate: int = 44100) -> Path:
    """Apply pitch-preserving time-stretch to a WAV file using FFmpeg atempo."""
    filter_expr = build_atempo_filter(speed_ratio)
    if not filter_expr:
        shutil.copyfile(in_wav, out_wav)
        return out_wav

    proc = _run_ffmpeg(
        [
            "-y",
            "-i",
            str(in_wav),
            "-filter:a",
            filter_expr,
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            str(out_wav),
        ]
    )
    if proc.returncode != 0 or not out_wav.exists():
        raise RuntimeError(
            f"FFmpeg atempo failed (speed={speed_ratio:.3f}):\n{proc.stderr[-1000:]}"
        )
    return out_wav


def export_audio_mp3(in_wav: Path, out_mp3: Path, bitrate: str = "192k") -> Path:
    """Encode final Vietnamese narration WAV to MP3 for lightweight download."""
    proc = _run_ffmpeg(
        [
            "-y",
            "-i",
            str(in_wav),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            "-f",
            "mp3",
            str(out_mp3),
        ]
    )
    if proc.returncode != 0 or not out_mp3.exists():
        # Fallback to AAC-in-m4a or copy if libmp3lame is absent
        raise RuntimeError(f"Failed to export MP3 audio:\n{proc.stderr[-1000:]}")
    return out_mp3


def _has_nonempty_srt(srt_path: Optional[Path]) -> bool:
    if not srt_path or not srt_path.exists():
        return False
    try:
        return srt_path.stat().st_size > 0 and bool(srt_path.read_text(encoding="utf-8", errors="ignore").strip())
    except OSError:
        return False


def mux_dubbed_media(
    source_media: Path,
    dub_wav: Path,
    output_path: Path,
    *,
    has_video: bool,
    has_original_audio: bool,
    original_audio_volume: float = 0.15,
    duck_original_audio: bool = True,
    burn_subtitles_srt: Optional[Path] = None,
    video_width: int = 0,
    video_height: int = 0,
) -> Path:
    """
    Combine original media with synced Vietnamese dub track.
    - When original_audio_volume > 0 and original audio exists:
      mixes low-volume (optionally sidechain-ducked) original audio underneath the Vietnamese voice.
    - When original_audio_volume == 0 or source has no audio:
      replaces audio track cleanly with Vietnamese voice track.
    - Supports optional burned-in Vietnamese subtitles (with safe even-dimension scaling and portrait-aware sizing).
    """
    vol = max(0.0, min(1.0, float(original_audio_volume)))
    keep_bg = has_original_audio and vol > 0.005
    should_burn = has_video and _has_nonempty_srt(burn_subtitles_srt)

    if should_burn and (video_width <= 0 or video_height <= 0):
        try:
            src_info = probe_media(source_media)
            video_width = src_info.width
            video_height = src_info.height
        except Exception:
            pass

    # Libass PlayResY defaults to 288; smaller font avoids cramped wrapping on vertical 9:16 portrait videos.
    sub_font_size = 14 if (0 < video_width < video_height) else 18

    def _run_mux(use_sidechain: bool, reencode_video: bool) -> subprocess.CompletedProcess[str]:
        args: list[str] = ["-y", "-i", str(source_media), "-i", str(dub_wav)]
        filter_parts: list[str] = []
        audio_map = "1:a:0"

        if keep_bg:
            if use_sidechain:
                # Normalize both streams to 44.1kHz stereo so sidechaincompress & amix never fail on channel mismatch.
                # normalize=0 sums [bg_ducked] + [dub_mix] directly without halving/re-doubling volume when streams differ in length.
                filter_parts.append(
                    f"[1:a]aresample=44100,aformat=channel_layouts=stereo,asplit=2[dub_sc][dub_mix];"
                    f"[0:a]aresample=44100,aformat=channel_layouts=stereo,volume={vol:.3f}[bg_scaled];"
                    f"[bg_scaled][dub_sc]sidechaincompress=threshold=0.02:ratio=6:attack=25:release=350[bg_ducked];"
                    f"[bg_ducked][dub_mix]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]"
                )
            else:
                filter_parts.append(
                    f"[0:a]aresample=44100,aformat=channel_layouts=stereo,volume={vol:.3f}[bg_scaled];"
                    f"[1:a]aresample=44100,aformat=channel_layouts=stereo[dub_st];"
                    f"[bg_scaled][dub_st]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]"
                )
            audio_map = "[aout]"

        if has_video:
            if should_burn and burn_subtitles_srt is not None:
                escaped = escape_ffmpeg_subtitle_path(burn_subtitles_srt)
                sub_filter = (
                    f"[0:v]scale=trunc(iw/2)*2:trunc(ih/2)*2,"
                    f"subtitles='{escaped}':force_style="
                    f"'FontName=Arial,FontSize={sub_font_size},PrimaryColour=&H00FFFFFF,"
                    f"OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,MarginV=22'[vout]"
                )
                filter_parts.append(sub_filter)
                video_map = "[vout]"
                vcodec_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
            elif reencode_video:
                filter_parts.append("[0:v]scale=trunc(iw/2)*2:trunc(ih/2)*2[vout]")
                video_map = "[vout]"
                vcodec_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
            else:
                video_map = "0:v:0"
                # Copy video stream directly when container is compatible (fast & lossless),
                # falling back to H.264 re-encode when source codec is incompatible with MP4.
                vcodec_args = ["-c:v", "copy"]

            if filter_parts:
                args.extend(["-filter_complex", ";".join(filter_parts)])

            args.extend(
                [
                    "-map",
                    video_map,
                    "-map",
                    audio_map,
                    *vcodec_args,
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    str(output_path),
                ]
            )
        else:
            if filter_parts:
                args.extend(["-filter_complex", ";".join(filter_parts)])
            args.extend(
                [
                    "-map",
                    audio_map,
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "192k",
                    str(output_path),
                ]
            )

        return _run_ffmpeg(args)

    # Attempt 1: preferred settings (stream copy if possible, sidechain ducking if enabled)
    proc = _run_mux(use_sidechain=duck_original_audio, reencode_video=should_burn)

    # Attempt 2: if stream copy failed (e.g., VP8/VP9/WMV -> MP4), re-encode H.264 while preserving sidechain ducking
    if proc.returncode != 0 and has_video and not should_burn:
        proc = _run_mux(use_sidechain=duck_original_audio, reencode_video=True)

    # Attempt 3: if sidechaincompress failed on an unusual build/stream, fall back to plain amix
    if proc.returncode != 0 and keep_bg and duck_original_audio:
        proc = _run_mux(use_sidechain=False, reencode_video=has_video)

    if proc.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"Failed to mux dubbed output:\n{proc.stderr[-1500:]}")
    return output_path
