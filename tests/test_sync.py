from __future__ import annotations

import array
import wave
from pathlib import Path

from app.models import Segment
from app.services.ffmpeg_utils import probe_wav_duration
from app.services.sync import (
    compute_slot_budget,
    sync_and_assemble_segments,
    trim_wav_silence,
)
from tests.conftest import make_tone_wav


def _rms_in_window(wav_path: Path, start_sec: float, end_sec: float) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    lo = max(0, int(start_sec * sr))
    hi = min(len(samples), int(end_sec * sr))
    if hi <= lo:
        return 0.0
    sq = sum(s * s for s in samples[lo:hi])
    return (sq / (hi - lo)) ** 0.5


def test_trim_wav_silence_removes_lead_and_trail(tmp_path: Path) -> None:
    raw = make_tone_wav(
        tmp_path / "padded.wav",
        duration=1.0,
        leading_silence=0.6,
        trailing_silence=0.7,
    )
    assert abs(probe_wav_duration(raw) - 2.3) < 0.02

    trimmed = tmp_path / "trimmed.wav"
    dur = trim_wav_silence(raw, trimmed)
    # 1.0s tone + ~25ms start pad + ~35ms end pad
    assert 1.0 <= dur <= 1.12


def test_trim_wav_pure_silence_does_not_crash(tmp_path: Path) -> None:
    silent = make_tone_wav(tmp_path / "silent.wav", duration=0.5, amplitude=0)
    out = tmp_path / "silent_out.wav"
    dur = trim_wav_silence(silent, out)
    assert dur >= 0.45


def test_compute_slot_budget_borrows_gap_safely() -> None:
    s0 = Segment(index=0, start=1.0, end=2.0, text_en="A", text_vi="A")
    s1 = Segment(index=1, start=4.0, end=5.0, text_en="B", text_vi="B")
    # Gap is 2.0s, max_borrow is 0.85s -> available should be 1.85s
    avail, hard = compute_slot_budget(s0, s1, effective_start=1.0, total_duration=10.0)
    assert abs(avail - 1.85) < 0.01
    assert abs(hard - 3.94) < 0.01

    # Tight gap: s1 starts at 2.1s -> hard limit = 2.04s -> available = 1.04s
    s1_tight = Segment(index=1, start=2.1, end=3.0, text_en="B", text_vi="B")
    avail_t, hard_t = compute_slot_budget(s0, s1_tight, effective_start=1.0, total_duration=10.0)
    assert abs(avail_t - 1.04) < 0.01
    assert abs(hard_t - 2.04) < 0.01


def test_sync_fits_long_clip_without_overlap_and_zero_drift(tmp_path: Path) -> None:
    # Three segments:
    # seg 0: [0.5, 1.5], next at 1.7 -> slot ~1.14s. Give a 2.0s TTS clip -> must compress (~1.75x) to fit!
    # seg 1: [1.7, 3.0], next at 5.0 -> slot ~2.15s. Give a 1.0s TTS clip -> keeps natural 1.0x speed!
    # seg 2: [5.0, 6.2], end at 8.0  -> Give a 3.0s clip with max_speed=1.5 -> clamped to ~2.0s, placed at 5.0s!
    segments = [
        Segment(index=0, start=0.5, end=1.5, text_en="One", text_vi="Một"),
        Segment(index=1, start=1.7, end=3.0, text_en="Two", text_vi="Hai"),
        Segment(index=2, start=5.0, end=6.2, text_en="Three", text_vi="Ba"),
    ]
    raw_map = {
        0: make_tone_wav(tmp_path / "r0.wav", duration=2.0, freq=440.0, leading_silence=0.2, trailing_silence=0.2),
        1: make_tone_wav(tmp_path / "r1.wav", duration=1.0, freq=550.0, leading_silence=0.1, trailing_silence=0.1),
        2: make_tone_wav(tmp_path / "r2.wav", duration=3.0, freq=660.0),
    }

    synced, out_wav = sync_and_assemble_segments(
        segments,
        raw_map,
        tmp_path / "work",
        tmp_path / "master.wav",
        total_duration=8.0,
        time_sync=True,
        max_speed=1.8,
    )

    assert len(synced) == 3
    # Seg 0 was compressed to fit before seg 1 (1.7s)
    assert synced[0].synced_start == 0.5
    assert synced[0].synced_end is not None and synced[0].synced_end <= 1.70
    assert synced[0].speed_ratio >= 1.5

    # Seg 1 starts cleanly at 1.7 (zero overlap!) and stays ~1.0x natural speed
    assert synced[1].synced_start is not None and synced[1].synced_start >= synced[0].synced_end
    assert abs(synced[1].synced_start - 1.7) < 0.08
    assert synced[1].speed_ratio == 1.0

    # Seg 2 starts right on time at 5.0s (zero drift!)
    assert synced[2].synced_start == 5.0
    assert synced[2].speed_ratio >= 1.3

    # Verify waveform energy at exact timeline positions
    assert probe_wav_duration(out_wav) >= 7.95
    assert _rms_in_window(out_wav, 0.05, 0.40) < 50.0       # Silent before seg 0
    assert _rms_in_window(out_wav, 0.65, 1.30) > 2000.0     # Seg 0 active
    assert _rms_in_window(out_wav, 3.30, 4.70) < 50.0       # Silent gap between seg 1 & 2
    assert _rms_in_window(out_wav, 5.15, 6.10) > 2000.0     # Seg 2 active right at 5.0s


def test_sync_uses_two_pass_resynth_callback_for_high_speedup(tmp_path: Path) -> None:
    segments = [
        Segment(index=0, start=0.0, end=1.0, text_en="Fast", text_vi="Nhanh"),
        Segment(index=1, start=1.1, end=2.5, text_en="Next", text_vi="Tiếp"),
    ]
    raw_map = {
        0: make_tone_wav(tmp_path / "slow0.wav", duration=2.0),
        1: make_tone_wav(tmp_path / "ok1.wav", duration=0.8),
    }

    called_rates: list[int] = []

    def _fake_resynth(seg: Segment, rate_pct: int, out_path: Path) -> Path:
        called_rates.append(rate_pct)
        # Simulate Edge-TTS returning a crisper 1.35s version at faster prosody
        return make_tone_wav(out_path.with_suffix(".wav"), duration=1.35)

    synced, _ = sync_and_assemble_segments(
        segments,
        raw_map,
        tmp_path / "work2",
        tmp_path / "master2.wav",
        total_duration=3.0,
        time_sync=True,
        max_speed=1.8,
        resynth_fast_cb=_fake_resynth,
    )
    assert len(called_rates) == 1
    assert 15 <= called_rates[0] <= 45
    assert synced[0].synced_end is not None and synced[0].synced_end <= 1.25
    assert synced[1].synced_start is not None and synced[1].synced_start >= synced[0].synced_end


def test_sync_handles_skipped_first_and_middle_empty_segments(tmp_path: Path) -> None:
    # seg 0 is skipped (empty/None), seg 1 starts at 0.0 (should NOT be pushed to 0.06!),
    # seg 2 is skipped (muted), seg 3 starts at 4.0 -> seg 1 can borrow across seg 2's gap instead of speeding up!
    segments = [
        Segment(index=0, start=0.0, end=0.5, text_en="Noise", text_vi=""),
        Segment(index=1, start=0.0, end=1.0, text_en="First spoken", text_vi="Câu một"),
        Segment(index=2, start=1.1, end=1.8, text_en="Muted", text_vi=""),
        Segment(index=3, start=4.0, end=5.0, text_en="Last", text_vi="Câu cuối"),
    ]
    raw_map = {
        0: None,
        1: make_tone_wav(tmp_path / "r1.wav", duration=1.5, freq=440.0),
        2: None,
        3: make_tone_wav(tmp_path / "r3.wav", duration=0.8, freq=550.0),
    }

    synced, out_wav = sync_and_assemble_segments(
        segments,
        raw_map,
        tmp_path / "work_skip",
        tmp_path / "master_skip.wav",
        total_duration=5.5,
        time_sync=True,
        max_speed=1.75,
    )
    by_idx = {s.index: s for s in synced}
    # seg 1 starts cleanly at 0.0 (not shifted by min_gap) and borrows across skipped seg 2 -> natural 1.0x speed!
    assert by_idx[1].synced_start == 0.0
    assert by_idx[1].speed_ratio == 1.0
    assert by_idx[3].synced_start == 4.0
    assert probe_wav_duration(out_wav) >= 5.45
