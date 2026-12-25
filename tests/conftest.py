from __future__ import annotations

import array
import math
import subprocess
import wave
from pathlib import Path

import pytest

from app.services.ffmpeg_utils import get_ffmpeg_exe


def make_tone_wav(
    path: Path,
    *,
    duration: float = 1.0,
    freq: float = 440.0,
    amplitude: int = 12000,
    sample_rate: int = 44100,
    leading_silence: float = 0.0,
    trailing_silence: float = 0.0,
) -> Path:
    """Create a deterministic 16-bit mono PCM WAV file with optional leading/trailing silence."""
    lead_n = int(round(leading_silence * sample_rate))
    tone_n = int(round(duration * sample_rate))
    trail_n = int(round(trailing_silence * sample_rate))

    samples = array.array("h", [0] * lead_n)
    for i in range(tone_n):
        val = int(amplitude * math.sin(2.0 * math.pi * freq * i / sample_rate))
        samples.append(val)
    samples.extend([0] * trail_n)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return path


def make_synthetic_video(out_mp4: Path, duration: float = 4.0, with_audio: bool = True) -> Path:
    """Create a tiny real MP4 video (and optional stereo audio) using FFmpeg."""
    ffmpeg = get_ffmpeg_exe()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if with_audio:
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:s=320x240:r=24:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=330:sample_rate=48000:duration={duration}",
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
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=navy:s=320x240:r=24:d={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.returncode == 0, proc.stderr
    return out_mp4
