from __future__ import annotations

from pathlib import Path

import pytest

from app.models import Segment
from app.services.ffmpeg_utils import (
    build_atempo_filter,
    extract_audio_for_whisper,
    get_ffmpeg_exe,
    mux_dubbed_media,
    probe_media,
    probe_wav_duration,
    time_stretch_wav,
)
from app.services.subtitles import write_srt
from tests.conftest import make_synthetic_video, make_tone_wav


def test_ffmpeg_executable_exists() -> None:
    exe = get_ffmpeg_exe()
    assert Path(exe).exists()


def test_build_atempo_filter_chaining() -> None:
    assert build_atempo_filter(1.0) == ""
    assert build_atempo_filter(1.002) == ""
    assert build_atempo_filter(1.5) == "atempo=1.5000"
    assert build_atempo_filter(2.5) == "atempo=2.0000,atempo=1.2500"
    assert build_atempo_filter(0.3) == "atempo=0.5000,atempo=0.6000"
    with pytest.raises(ValueError):
        build_atempo_filter(0.0)
    with pytest.raises(ValueError):
        build_atempo_filter(-1.2)


def test_probe_extract_and_time_stretch(tmp_path: Path) -> None:
    vid = make_synthetic_video(tmp_path / "clip.mp4", duration=3.0, with_audio=True)
    info = probe_media(vid)
    assert info.has_video is True
    assert info.has_audio is True
    assert 2.7 <= info.duration <= 3.3

    wav16 = extract_audio_for_whisper(vid, tmp_path / "w16.wav")
    assert 2.7 <= probe_wav_duration(wav16) <= 3.3

    tone = make_tone_wav(tmp_path / "tone.wav", duration=2.4)
    stretched_15 = time_stretch_wav(tone, tmp_path / "s15.wav", speed_ratio=1.5)
    assert abs(probe_wav_duration(stretched_15) - 1.6) < 0.08

    stretched_24 = time_stretch_wav(tone, tmp_path / "s24.wav", speed_ratio=2.4)
    assert abs(probe_wav_duration(stretched_24) - 1.0) < 0.08


def test_mux_dubbed_video_sidechain_and_burn_subs(tmp_path: Path) -> None:
    vid = make_synthetic_video(tmp_path / "src.mp4", duration=3.0, with_audio=True)
    dub_wav = make_tone_wav(tmp_path / "dub.wav", duration=3.0, freq=660.0)

    # 1. With sidechain ducking (stereo original + mono dub)
    out_ducked = tmp_path / "out_ducked.mp4"
    mux_dubbed_media(
        vid,
        dub_wav,
        out_ducked,
        has_video=True,
        has_original_audio=True,
        original_audio_volume=0.2,
        duck_original_audio=True,
    )
    info1 = probe_media(out_ducked)
    assert info1.has_video and info1.has_audio
    assert 2.7 <= info1.duration <= 3.3

    # 2. Replacing audio completely + burned subtitles
    srt = write_srt(
        [Segment(index=0, start=0.2, end=2.5, text_en="Hello", text_vi="Xin chào thế giới!", synced_start=0.2, synced_end=2.5)],
        tmp_path / "vi.srt",
    )
    out_subs = tmp_path / "out_subs.mp4"
    mux_dubbed_media(
        vid,
        dub_wav,
        out_subs,
        has_video=True,
        has_original_audio=True,
        original_audio_volume=0.0,
        duck_original_audio=False,
        burn_subtitles_srt=srt,
    )
    info2 = probe_media(out_subs)
    assert info2.has_video and info2.has_audio
    assert 2.7 <= info2.duration <= 3.3

    # 3. Audio-only muxing
    src_audio = make_tone_wav(tmp_path / "podcast.wav", duration=2.0, freq=220.0)
    out_mp3 = tmp_path / "out_podcast.mp3"
    mux_dubbed_media(
        src_audio,
        make_tone_wav(tmp_path / "dub_pod.wav", duration=2.0, freq=520.0),
        out_mp3,
        has_video=False,
        has_original_audio=True,
        original_audio_volume=0.15,
        duck_original_audio=True,
    )
    info3 = probe_media(out_mp3)
    assert info3.has_video is False and info3.has_audio is True


def test_probe_mp3_with_cover_art_is_audio_only(tmp_path: Path) -> None:
    import subprocess

    ffmpeg = get_ffmpeg_exe()
    wav = make_tone_wav(tmp_path / "podcast.wav", duration=2.0, freq=330.0)
    cover_jpg = tmp_path / "cover.jpg"
    p_jpg = subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "color=c=red:s=200x200:d=1",
            "-frames:v", "1",
            str(cover_jpg),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p_jpg.returncode == 0, p_jpg.stderr

    mp3_cover = tmp_path / "podcast_with_cover.mp3"
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(wav), "-i", str(cover_jpg),
            "-map", "0:a", "-map", "1:v",
            "-c:a", "libmp3lame", "-c:v", "copy", "-id3v2_version", "3",
            "-disposition:v:0", "attached_pic",
            str(mp3_cover),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    info = probe_media(mp3_cover)
    assert info.has_video is False
    assert info.has_audio is True

    # Extracted Whisper WAV recovers exact duration
    w16 = extract_audio_for_whisper(mp3_cover, tmp_path / "w16.wav")
    assert 1.9 <= probe_wav_duration(w16) <= 2.2

    out_mp3 = tmp_path / "dubbed_podcast.mp3"
    mux_dubbed_media(
        mp3_cover,
        make_tone_wav(tmp_path / "dub.wav", duration=2.0, freq=520.0),
        out_mp3,
        has_video=info.has_video,
        has_original_audio=info.has_audio,
    )
    out_info = probe_media(out_mp3)
    assert out_info.has_video is False and out_info.has_audio is True
    assert out_info.duration >= 1.8


def test_mux_handles_empty_srt_odd_dimensions_apostrophe_path_and_long_dub(tmp_path: Path) -> None:
    import subprocess

    ffmpeg = get_ffmpeg_exe()
    vid = make_synthetic_video(tmp_path / "src.mp4", duration=2.0, with_audio=True)
    dub = make_tone_wav(tmp_path / "dub.wav", duration=2.0, freq=600.0)

    # 1. Empty SRT should not crash FFmpeg when burn_subtitles_srt is passed
    empty_srt = tmp_path / "empty.srt"
    empty_srt.write_text("   \n", encoding="utf-8")
    out_empty = tmp_path / "out_empty.mp4"
    mux_dubbed_media(vid, dub, out_empty, has_video=True, has_original_audio=True, burn_subtitles_srt=empty_srt)
    assert probe_media(out_empty).has_video is True

    # 2. Path containing apostrophe, brackets, comma, semicolon + odd-dimension video (321x241)
    weird_dir = tmp_path / "dir's [1], a;b"
    weird_dir.mkdir()
    weird_srt = write_srt(
        [Segment(index=0, start=0.1, end=1.8, text_en="Hi", text_vi="Xin chào Việt Nam!", synced_start=0.1, synced_end=1.8)],
        weird_dir / "user's_sub.srt",
    )
    odd_vid = tmp_path / "odd.mkv"
    p_odd = subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "color=c=green:s=321x241:r=24:d=2",
            "-f", "lavfi", "-i", "sine=f=300:d=2",
            "-c:v", "libvpx", "-c:a", "libopus",
            str(odd_vid),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p_odd.returncode == 0, p_odd.stderr
    out_odd = tmp_path / "out_odd.mp4"
    mux_dubbed_media(
        odd_vid,
        dub,
        out_odd,
        has_video=True,
        has_original_audio=True,
        duck_original_audio=True,
        burn_subtitles_srt=weird_srt,
    )
    odd_info = probe_media(out_odd)
    assert odd_info.has_video and odd_info.has_audio
    assert odd_info.width % 2 == 0 and odd_info.height % 2 == 0

    # 3. Audio-only mix where dub is longer than original background does NOT truncate dub
    short_bg = make_tone_wav(tmp_path / "short_bg.wav", duration=1.2, freq=220.0)
    long_dub = make_tone_wav(tmp_path / "long_dub.wav", duration=2.8, freq=520.0)
    out_long_mp3 = tmp_path / "out_long.mp3"
    mux_dubbed_media(
        short_bg,
        long_dub,
        out_long_mp3,
        has_video=False,
        has_original_audio=True,
        original_audio_volume=0.2,
        duck_original_audio=True,
    )
    assert probe_media(out_long_mp3).duration >= 2.6
