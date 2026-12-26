from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from app.models import Segment


MALE_VOICE = "vi-VN-NamMinhNeural"
FEMALE_VOICE = "vi-VN-HoaiMyNeural"

_MIN_F0_HZ = 75.0
_MAX_F0_HZ = 320.0
_MALE_MAX_HZ = 165.0
_FEMALE_MIN_HZ = 175.0
_CLUSTER_SPLIT_HZ = 35.0


def _label_for_voice(voice_id: str) -> str:
    if voice_id == MALE_VOICE:
        return "Speaker M"
    if voice_id == FEMALE_VOICE:
        return "Speaker F"
    return "Speaker"


def _read_wav_slice(wav_path: Path, start_sec: float, end_sec: float) -> tuple[np.ndarray, int]:
    """Read mono float32 PCM slice [-1, 1] from a 16-bit WAV file for [start_sec, end_sec]."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()

        if sr <= 0 or total_frames <= 0 or sampwidth != 2:
            return np.empty(0, dtype=np.float32), sr

        start_frame = max(0, min(total_frames, int(round(max(0.0, float(start_sec)) * sr))))
        end_frame = max(start_frame, min(total_frames, int(round(max(0.0, float(end_sec)) * sr))))
        count = end_frame - start_frame
        if count <= 0:
            return np.empty(0, dtype=np.float32), sr

        wf.setpos(start_frame)
        raw = wf.readframes(count)

    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nchannels > 1:
        usable = (len(data) // nchannels) * nchannels
        data = data[:usable].reshape(-1, nchannels).mean(axis=1)
    return data, sr


def estimate_segment_pitch_hz(wav_path: Path, start_sec: float, end_sec: float) -> Optional[float]:
    """
    Estimate median fundamental frequency F0 in [75.0, 320.0] Hz for `[start_sec, end_sec]`
    of a 16kHz (or arbitrary-rate) 16-bit PCM WAV using windowed normalized autocorrelation
    over 30ms voiced frames. Returns None if silent or unvoiced.
    """
    if not wav_path or not Path(wav_path).exists():
        return None
    if end_sec <= start_sec + 0.03:
        return None

    try:
        samples, sr = _read_wav_slice(Path(wav_path), start_sec, end_sec)
    except Exception:
        return None

    frame_len = max(64, int(round(sr * 0.030)))  # 30ms analysis window
    hop_len = max(32, frame_len // 2)  # 15ms hop
    if len(samples) < frame_len:
        return None

    min_lag = max(2, int(math.floor(sr / _MAX_F0_HZ)))
    max_lag = min(frame_len - 8, int(math.ceil(sr / _MIN_F0_HZ)))
    if max_lag <= min_lag + 2:
        return None

    num_frames = 1 + (len(samples) - frame_len) // hop_len
    if num_frames <= 0:
        return None

    # Cap analyzed frames to keep latency bounded (~2-15ms) even on very long segments.
    max_frames = 220
    if num_frames > max_frames:
        starts = np.linspace(0, len(samples) - frame_len, max_frames, dtype=np.int64)
    else:
        starts = np.arange(num_frames, dtype=np.int64) * hop_len

    idx = starts[:, None] + np.arange(frame_len, dtype=np.int64)[None, :]
    frames = samples[idx]

    # Remove per-frame DC offset and filter out silent frames.
    frames = frames - frames.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    active_mask = rms >= 0.008
    if not np.any(active_mask):
        return None

    active_frames = frames[active_mask]

    # Windowed autocorrelation via batched FFT, normalized by the window autocorrelation (Boersma/Praat).
    window = np.hanning(frame_len).astype(np.float32)
    nfft = 1 << (2 * frame_len - 1).bit_length()

    w_spec = np.fft.rfft(window, n=nfft)
    r_w = np.fft.irfft(w_spec * np.conj(w_spec), n=nfft)[:frame_len]
    r_w_norm = np.maximum(r_w / max(float(r_w[0]), 1e-12), 1e-6)

    xw = active_frames * window[None, :]
    spec = np.fft.rfft(xw, n=nfft, axis=1)
    r_x = np.fft.irfft(spec * np.conj(spec), n=nfft, axis=1)[:, :frame_len]

    r0 = r_x[:, 0]
    valid_energy = r0 > 1e-9
    if not np.any(valid_energy):
        return None

    r_x = r_x[valid_energy]
    r0 = r0[valid_energy]
    nacf = (r_x / r0[:, None]) / r_w_norm[None, :]

    f0_estimates: list[float] = []
    voiced_threshold = 0.45
    first_peak_ratio = 0.88

    for row in nacf:
        search = row[min_lag : max_lag + 1]
        if search.size < 3:
            continue

        # Interior local maxima avoid boundary slope artifacts and prevent subharmonic octave drops.
        mid = search[1:-1]
        is_peak = (mid >= search[:-2]) & (mid >= search[2:])
        peak_rel = np.flatnonzero(is_peak) + 1
        if peak_rel.size == 0:
            continue

        peak_vals = search[peak_rel]
        max_peak = float(np.max(peak_vals))
        if max_peak < voiced_threshold:
            continue

        # McLeod / Praat first-strong-peak rule: choose smallest lag (fundamental, not 2*T0 subharmonic).
        strong = peak_rel[peak_vals >= first_peak_ratio * max_peak]
        if strong.size == 0:
            continue
        chosen_lag = int(min_lag + strong[0])

        # Parabolic interpolation for sub-sample frequency precision.
        refined_lag = float(chosen_lag)
        if 0 < chosen_lag < frame_len - 1:
            y0 = float(row[chosen_lag - 1])
            y1 = float(row[chosen_lag])
            y2 = float(row[chosen_lag + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
                refined_lag = chosen_lag + delta

        if refined_lag > 0:
            f0 = sr / refined_lag
            if _MIN_F0_HZ <= f0 <= _MAX_F0_HZ:
                f0_estimates.append(f0)

    min_voiced_frames = 1 if (end_sec - start_sec) < 0.12 else 2
    if len(f0_estimates) < min_voiced_frames:
        return None

    return round(float(np.median(f0_estimates)), 2)


def assign_speaker_voices(
    segments: list[Segment],
    wav_path: Optional[Path],
    *,
    default_voice: str = FEMALE_VOICE,
    chunk_start: float = 0.0,
    prev_voice: Optional[str] = None,
) -> dict[int, tuple[str, str, str]]:
    """
    Assign `(speaker_label, voice_id, pitch_str)` for each segment index based on F0 pitch:
    - F0 < 165.0 Hz  -> ("Speaker M", "vi-VN-NamMinhNeural", "+0Hz")
    - F0 >= 175.0 Hz -> ("Speaker F", "vi-VN-HoaiMyNeural", "+0Hz")
    - Ambiguous [165..175] Hz or None -> retain previous voice (or default_voice).
    If a clear secondary pitch cluster (>35 Hz gap) appears within the same gender, apply a
    subtle "+4Hz" or "-4Hz" pitch offset so multiple same-gender speakers stay distinct.
    """
    if not segments:
        return {}

    fallback_voice = prev_voice or default_voice or FEMALE_VOICE
    has_wav = bool(wav_path and Path(wav_path).exists())

    current_voice = fallback_voice
    assigned: dict[int, tuple[str, str, str]] = {}
    measured_f0: dict[int, float] = {}

    for seg in segments:
        f0: Optional[float] = None
        if has_wav and wav_path is not None:
            rel_start = max(0.0, float(seg.start) - float(chunk_start))
            rel_end = max(rel_start, float(seg.end) - float(chunk_start))
            if rel_end > rel_start + 0.03:
                f0 = estimate_segment_pitch_hz(wav_path, rel_start, rel_end)

        if f0 is not None:
            measured_f0[seg.index] = f0
            if f0 < _MALE_MAX_HZ:
                voice_id = MALE_VOICE
                label = "Speaker M"
                current_voice = voice_id
            elif f0 >= _FEMALE_MIN_HZ:
                voice_id = FEMALE_VOICE
                label = "Speaker F"
                current_voice = voice_id
            else:
                voice_id = current_voice
                label = _label_for_voice(voice_id)
        else:
            voice_id = current_voice
            label = _label_for_voice(voice_id)

        assigned[seg.index] = (label, voice_id, "+0Hz")

    # Apply subtle secondary-speaker pitch offset (+/-4Hz) only when a clear >35 Hz gap exists
    # among unambiguously classified segments within the same gender (never triggered by hysteresis zone).
    for target_voice, base_label in ((MALE_VOICE, "Speaker M"), (FEMALE_VOICE, "Speaker F")):
        group = [
            (seg_idx, measured_f0[seg_idx])
            for seg_idx, (_lbl, v_id, _p) in assigned.items()
            if v_id == target_voice
            and seg_idx in measured_f0
            and (
                (target_voice == MALE_VOICE and measured_f0[seg_idx] < _MALE_MAX_HZ)
                or (target_voice == FEMALE_VOICE and measured_f0[seg_idx] >= _FEMALE_MIN_HZ)
            )
        ]
        if len(group) < 2:
            continue

        group.sort(key=lambda item: item[1])
        best_gap = 0.0
        split_pos = -1
        for i in range(len(group) - 1):
            gap = group[i + 1][1] - group[i][1]
            if gap > best_gap:
                best_gap = gap
                split_pos = i + 1

        if best_gap <= _CLUSTER_SPLIT_HZ or split_pos <= 0:
            continue

        low_cluster = group[:split_pos]
        high_cluster = group[split_pos:]
        # Keep the larger (or lower if tied) cluster at +0Hz, offset the secondary cluster subtly.
        if len(high_cluster) > len(low_cluster):
            for seg_idx, _f0 in low_cluster:
                assigned[seg_idx] = (f"{base_label}2", target_voice, "-4Hz")
        else:
            for seg_idx, _f0 in high_cluster:
                assigned[seg_idx] = (f"{base_label}2", target_voice, "+4Hz")

    return assigned
