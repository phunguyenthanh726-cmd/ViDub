from __future__ import annotations

import dataclasses
import html
import re
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Literal, Optional, Sequence

import httpx

from app.models import Segment
from app.services.downloader import validate_video_url
from app.services.ffmpeg_utils import (
    decode_to_pcm_wav,
    export_audio_mp3,
    get_ffmpeg_exe,
    probe_media,
    probe_wav_duration,
)
from app.services.sync import trim_wav_silence


_VTT_TIME_RE = re.compile(
    r"^\s*(?:(\d{1,3}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,3}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"</?(?:[a-zA-Z][a-zA-Z0-9._-]*|\d{1,2}:\d{2}(?::\d{2})?\.\d{3})(?:\s[^>]*)?>")
_NON_SPEECH_RE = re.compile(
    r"(?:\[(?:[^\]\n]{0,24}\b(?:music|applause|laughter|cheering|sighs?|groans?|gasp|inaudible|silence)\b[^\]\n]{0,24}|sound[^\]]*)\]"
    r"|\((?:[^\)\n]{0,24}\b(?:music|applause|laughter|cheering|sighs?|groans?|gasp|inaudible|silence)\b[^\)\n]{0,24})\)"
    r"|♪[^♪\n]*♪)",
    re.IGNORECASE,
)
_SPEAKER_CHEVRON_RE = re.compile(r"^\s*>>+\s*")
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9']+")
_ABBREV_END_RE = re.compile(
    r"(?:^|\s)(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|fig|no|vol|e\.g|i\.e|u\.s|u\.k)\.$",
    re.IGNORECASE,
)
_VTT_SKIP_BLOCKS = ("NOTE", "STYLE", "REGION")


@dataclasses.dataclass
class ResolvedLiveMedia:
    url: str
    title: str
    channel: str
    description: str
    duration: float
    source_kind: Literal["manual_sub", "whisper_chunk"]
    audio_url: Optional[str] = None
    http_headers: dict[str, str] = dataclasses.field(default_factory=dict)
    manual_segments: list[Segment] = dataclasses.field(default_factory=list)


def _clean_text(text: str) -> str:
    no_tags = _TAG_RE.sub("", text)
    unescaped = html.unescape(no_tags)
    no_chevrons = _SPEAKER_CHEVRON_RE.sub("", unescaped)
    no_noise = _NON_SPEECH_RE.sub(" ", no_chevrons).replace("♪", " ")
    return _WHITESPACE_RE.sub(" ", no_noise).strip()


def _ts_to_seconds(hours: Optional[str], mins: str, secs: str, millis: str) -> float:
    h = int(hours) if hours else 0
    return h * 3600.0 + int(mins) * 60.0 + int(secs) + int(millis) / 1000.0


def _extract_glossary_source_terms(glossary: Optional[Sequence[object]]) -> list[str]:
    if not glossary:
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for item in glossary:
        if isinstance(item, dict):
            raw = str(item.get("source") or "")
        elif isinstance(item, str):
            raw = item
        else:
            raw = str(getattr(item, "source", "") or "")
        cleaned = _WHITESPACE_RE.sub(" ", raw).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        terms.append(cleaned)
    return terms


def build_whisper_initial_prompt(
    title: str,
    channel: str = "",
    description: str = "",
    glossary: Optional[Sequence[object]] = None,
) -> str:
    """Build a compact <=220-char initial_prompt to help Whisper transcribe proper nouns & glossary jargon accurately."""
    parts: list[str] = []
    clean_title = _WHITESPACE_RE.sub(" ", (title or "").strip())
    if clean_title:
        parts.append(f"Video: {clean_title}.")
    clean_channel = _WHITESPACE_RE.sub(" ", (channel or "").strip())
    if clean_channel:
        parts.append(f"Channel: {clean_channel}.")

    terms = _extract_glossary_source_terms(glossary)
    if terms:
        base_len = len(" ".join(parts))
        # Ensure glossary terms stay inside the 220-char cap before appending description text.
        prefix = "Terms: "
        budget = max(0, 220 - base_len - (1 if parts else 0) - len(prefix) - 1)
        chosen: list[str] = []
        used = 0
        for term in terms:
            add_len = len(term) + (2 if chosen else 0)
            if used + add_len > budget:
                break
            chosen.append(term)
            used += add_len
        if chosen:
            parts.append(f"{prefix}{', '.join(chosen)}.")

    clean_desc = ""
    for line in (description or "").splitlines():
        candidate = _WHITESPACE_RE.sub(" ", line.strip())
        if candidate and not candidate.lower().startswith(("http://", "https://", "#")):
            clean_desc = candidate
            break
    if clean_desc:
        current = " ".join(parts).strip()
        if not current or len(current) < 205:
            parts.append(clean_desc)

    prompt = " ".join(parts).strip()
    if len(prompt) > 220:
        prompt = prompt[:217].rsplit(" ", 1)[0].strip() + "..."
    return prompt


def parse_vtt_to_segments(vtt_text: str) -> list[Segment]:
    """
    Parse WebVTT cues (both HH:MM:SS.mmm and MM:SS.mmm) into cleaned Segment items.
    Strips inline tags, HTML entities, non-speech markers, and deduplicates rolling cue overlaps.
    """
    if not vtt_text:
        return []

    raw_lines = vtt_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    segments: list[Segment] = []
    i = 0
    n = len(raw_lines)

    while i < n:
        line = raw_lines[i]
        stripped_head = line.strip()
        if any(stripped_head == blk or stripped_head.startswith(f"{blk} ") or stripped_head.startswith(f"{blk}\t") for blk in _VTT_SKIP_BLOCKS):
            i += 1
            while i < n and raw_lines[i].strip() != "":
                i += 1
            continue
        m = _VTT_TIME_RE.match(line)
        if not m:
            i += 1
            continue

        start = _ts_to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
        end = _ts_to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))
        i += 1

        text_lines: list[str] = []
        while i < n and raw_lines[i].strip() != "":
            if _VTT_TIME_RE.match(raw_lines[i]):
                break
            cleaned_line = _clean_text(raw_lines[i])
            if cleaned_line:
                text_lines.append(cleaned_line)
            i += 1

        text = _WHITESPACE_RE.sub(" ", " ".join(text_lines)).strip()
        if not text:
            continue
        if end <= start:
            end = start + 0.12

        if segments:
            prev = segments[-1]
            prev_norm = prev.text_en.lower()
            curr_norm = text.lower()
            # Exact duplicate cue (very common in rolling VTTs)
            if curr_norm == prev_norm and abs(start - prev.start) < 5.0:
                prev.end = max(prev.end, end)
                continue
            # New cue starts with full previous cue text on a word/punctuation boundary -> extend cleanly
            if (
                curr_norm.startswith(prev_norm)
                and (len(curr_norm) == len(prev_norm) or curr_norm[len(prev_norm)] in " \t,.;:!?-—")
                and start <= prev.end + 0.5
            ):
                prev.text_en = text
                prev.end = max(prev.end, end)
                continue
            # Remove overlapping prefix line repeated from the end of previous cue (word-boundary safe)
            if len(text_lines) >= 2:
                first_norm = text_lines[0].lower()
                if len(first_norm) >= 2 and (prev_norm == first_norm or prev_norm.endswith(f" {first_norm}")):
                    deduped = " ".join(text_lines[1:]).strip()
                    if deduped:
                        text = deduped
                    else:
                        prev.end = max(prev.end, end)
                        continue

        segments.append(
            Segment(
                index=len(segments),
                start=round(start, 3),
                end=round(end, 3),
                text_en=text,
            )
        )

    return segments


def reconstruct_sentences(
    segments: list[Segment],
    max_gap: float = 0.65,
    max_duration: float = 7.5,
    max_chars: int = 180,
) -> list[Segment]:
    """
    Merge fragmented subtitle/ASR cues into complete spoken clauses/sentences so translation
    always receives full context rather than 4-word scraps.
    """
    if not segments:
        return []

    ordered = sorted(segments, key=lambda s: (s.start, s.end, s.index))
    merged: list[Segment] = [ordered[0].model_copy()]

    for seg in ordered[1:]:
        prev = merged[-1]
        gap = seg.start - prev.end
        combined_dur = seg.end - prev.start
        combined_text = f"{prev.text_en.rstrip()} {seg.text_en.lstrip()}".strip()
        prev_stripped = prev.text_en.rstrip(" \"'”’)]")
        prev_ends_sentence = prev_stripped.endswith((".", "!", "?")) and not _ABBREV_END_RE.search(prev_stripped)

        can_merge = (
            not prev_ends_sentence
            and gap <= max_gap
            and combined_dur <= max_duration
            and len(combined_text) <= max_chars
        )
        if can_merge:
            prev.end = max(prev.end, seg.end)
            prev.text_en = combined_text
        else:
            merged.append(seg.model_copy())

    for idx, seg in enumerate(merged):
        seg.index = idx
    return merged


def _word_overlap_ratio(prev_text: str, curr_text: str) -> float:
    prev_words = _WORD_RE.findall(prev_text.lower())
    curr_words = _WORD_RE.findall(curr_text.lower())
    if not prev_words or not curr_words:
        return 0.0
    prev_tail = set(prev_words[-10:])
    curr_head = curr_words[: min(len(curr_words), 10)]
    hits = sum(1 for w in curr_head if w in prev_tail)
    return hits / float(len(curr_head))


def _whole_segment_overlap_ratio(prev_text: str, curr_text: str) -> float:
    prev_words = _WORD_RE.findall(prev_text.lower())
    curr_words = _WORD_RE.findall(curr_text.lower())
    if not prev_words or not curr_words:
        return 0.0
    prev_tail = set(prev_words[-16:])
    hits = sum(1 for w in curr_words if w in prev_tail)
    return hits / float(len(curr_words))


def _trim_repeated_prefix(prev_text: str, curr_text: str) -> str:
    """If curr_text starts with repeated words from the tail of prev_text, trim the duplicate prefix."""
    prev_words = _WORD_RE.findall(prev_text.lower())
    curr_tokens = curr_text.split()
    if len(prev_words) < 2 or len(curr_tokens) < 3:
        return curr_text

    curr_words = ["".join(_WORD_RE.findall(t.lower())) for t in curr_tokens]
    max_k = min(len(prev_words), len(curr_words) - 1, 10)
    for k in range(max_k, 1, -1):
        if prev_words[-k:] == curr_words[:k]:
            trimmed = " ".join(curr_tokens[k:]).strip(" ,;:-—")
            if trimmed:
                return trimmed

    # Fuzzy anchor fallback: locate a short tail sequence inside the opening of curr_text
    prev_tail = prev_words[-12:]
    anchor_len = 3 if len(prev_tail) >= 4 else 2
    max_search_end = min(14, len(curr_words) - 2)
    best_cut = -1
    if max_search_end >= anchor_len and len(prev_tail) >= anchor_len:
        for p_idx in range(len(prev_tail) - anchor_len, -1, -1):
            anchor = prev_tail[p_idx : p_idx + anchor_len]
            if not all(anchor):
                continue
            for c_idx in range(0, max_search_end - anchor_len + 1):
                if curr_words[c_idx : c_idx + anchor_len] == anchor:
                    cut = c_idx + anchor_len
                    if len(curr_words) - cut >= 2 and cut > best_cut:
                        best_cut = cut
            if best_cut > 0:
                break
    if best_cut > 0:
        trimmed = " ".join(curr_tokens[best_cut:]).strip(" ,;:-—")
        if trimmed:
            return trimmed
    return curr_text


def stitch_chunk_segments(
    last_emitted_end: float,
    last_emitted_text: str,
    chunk_segments: list[Segment],
    chunk_start: float,
    overlap_guard: float = 0.35,
) -> list[Segment]:
    """
    Offset chunk-relative Whisper timestamps by `chunk_start`, drop duplicate segments
    falling inside the overlap region already emitted by the previous chunk, and enforce
    strictly monotonic non-overlapping start times across chunk seams.
    """
    if not chunk_segments:
        return []

    kept: list[Segment] = []
    floor_end = max(0.0, float(last_emitted_end))
    prev_text = last_emitted_text

    for seg in chunk_segments:
        abs_start = max(0.0, chunk_start + seg.start)
        abs_end = max(abs_start + 0.08, chunk_start + seg.end)
        midpoint = (abs_start + abs_end) / 2.0
        seg_text = seg.text_en.strip()
        if not seg_text:
            continue

        if floor_end > 0.0:
            extends_far = abs_end > floor_end + 0.85
            if not extends_far and midpoint <= floor_end - overlap_guard:
                continue
            if abs_end <= floor_end + 0.15:
                continue
            if abs_start < floor_end and prev_text:
                if seg_text.lower() in prev_text.strip().lower():
                    continue
                trimmed_text = _trim_repeated_prefix(prev_text, seg_text)
                if trimmed_text != seg_text:
                    seg_text = trimmed_text
                elif (
                    (not extends_far and abs_start < floor_end - 0.15 and _word_overlap_ratio(prev_text, seg_text) >= 0.65)
                    or _whole_segment_overlap_ratio(prev_text, seg_text) >= 0.78
                ):
                    continue
            if abs_start < floor_end:
                abs_start = floor_end
                if abs_end - abs_start < 0.12:
                    continue

        kept.append(
            seg.model_copy(
                update={
                    "start": round(abs_start, 3),
                    "end": round(abs_end, 3),
                    "text_en": seg_text,
                }
            )
        )
        floor_end = max(floor_end, abs_end)
        prev_text = seg_text

    return reconstruct_sentences(kept)


def _select_manual_sub_track(subtitles: dict, source_language: str) -> Optional[dict]:
    """
    Strictly inspect author-uploaded `info['subtitles']` ONLY (NEVER `automatic_captions`).
    Returns the best VTT track entry matching `source_language` or None.
    """
    if not isinstance(subtitles, dict) or not subtitles:
        return None

    lang = (source_language or "en").lower().strip()
    preferred_keys = [lang, f"{lang}-US", f"{lang}-GB", f"{lang}-orig", f"{lang}-CA", f"{lang}-AU"]

    matched_key: Optional[str] = None
    lower_map = {str(k).lower(): k for k in subtitles.keys()}
    for pk in preferred_keys:
        if pk.lower() in lower_map:
            matched_key = lower_map[pk.lower()]
            break

    if matched_key is None:
        for k_lower, k_orig in lower_map.items():
            if k_lower.startswith(f"{lang}-") or k_lower.startswith(f"{lang}_"):
                matched_key = k_orig
                break

    if matched_key is None:
        return None

    tracks = subtitles.get(matched_key)
    if not isinstance(tracks, list):
        return None

    # Prefer native VTT tracks, fallback to SRT (parse_vtt_to_segments supports both '.' and ',').
    # Belt-and-suspenders: also reject any track URL carrying YouTube's ASR marker (`kind=asr`).
    for preferred_ext in ("vtt", "srt"):
        for track in tracks:
            if not isinstance(track, dict):
                continue
            track_url = str(track.get("url") or "")
            if not track_url or "kind=asr" in track_url.lower():
                continue
            if str(track.get("ext", "")).lower() == preferred_ext:
                return track
    return None


def _pick_audio_only_stream(info: dict, source_language: str = "en") -> tuple[Optional[str], dict[str, str]]:
    """
    Select a compact, fast-seeking direct audio-only stream URL (48-160 kbps preferred).
    Skips DRM streams, prefers direct HTTP(S) range-seekable streams over HLS/DASH manifests,
    and prefers matching `source_language` (or default untagged track) on multi-audio videos.
    """
    formats = info.get("formats") or []
    audio_candidates: list[dict] = []
    for fmt in formats:
        if not isinstance(fmt, dict):
            continue
        if not fmt.get("url"):
            continue
        if fmt.get("has_drm"):
            continue
        if fmt.get("vcodec") == "none" and fmt.get("acodec") not in (None, "none"):
            audio_candidates.append(fmt)

    target_lang = (source_language or "en").lower().strip()

    def _score(fmt: dict) -> tuple[int, int, int, int, float]:
        proto = str(fmt.get("protocol") or "https").lower()
        is_direct = 1 if proto in {"https", "http", ""} else 0

        fmt_lang = str(fmt.get("language") or "").lower().strip()
        if not fmt_lang:
            lang_score = 1  # default / single-language video
        elif fmt_lang == target_lang or fmt_lang.startswith(f"{target_lang}-") or fmt_lang.startswith(f"{target_lang}_"):
            lang_score = 2  # explicit match on multi-audio video
        else:
            lang_score = 0  # foreign dubbed audio track

        ext = str(fmt.get("ext") or "").lower()
        abr = float(fmt.get("abr") or fmt.get("tbr") or 0.0)
        in_sweet_spot = 1 if (48.0 <= abr <= 160.0) else 0
        ext_pref = 2 if ext == "m4a" else (1 if ext == "webm" else 0)
        # Prefer moderate bitrate (smallest reliable download for fast bootstrap)
        dist = -abs(abr - 96.0) if abr > 0 else -500.0
        return (is_direct, lang_score, in_sweet_spot, ext_pref, dist)

    if audio_candidates:
        best = max(audio_candidates, key=_score)
        headers = dict(best.get("http_headers") or info.get("http_headers") or {})
        return str(best["url"]), headers

    fallback_url = info.get("url")
    headers = dict(info.get("http_headers") or {})
    return (str(fallback_url) if fallback_url else None), headers


def resolve_live_media(
    url: str,
    *,
    source_mode: str = "manual_subs_first",
    source_language: str = "en",
    title_hint: Optional[str] = None,
    channel_hint: Optional[str] = None,
) -> ResolvedLiveMedia:
    """
    Resolve metadata, audio-only stream URL, and optional AUTHOR-UPLOADED manual English captions.
    CRITICAL: Never reads YouTube `automatic_captions` (auto-generated subs are rejected by design).
    """
    import yt_dlp

    cleaned_url = validate_video_url(url)
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(cleaned_url, download=False)
        if not info or not isinstance(info, dict):
            raise RuntimeError("Không thể trích xuất thông tin video từ đường dẫn đã cung cấp.")

    title = str(info.get("title") or title_hint or "Video").strip()
    channel = str(info.get("uploader") or info.get("channel") or channel_hint or "").strip()
    description = str(info.get("description") or "").strip()
    duration = float(info.get("duration") or 0.0)
    audio_url, http_headers = _pick_audio_only_stream(info, source_language=source_language)

    # Strictly inspect ONLY author-uploaded subtitles — NEVER info.get("automatic_captions")!
    manual_segments: list[Segment] = []
    if source_mode != "whisper_only":
        manual_track = _select_manual_sub_track(info.get("subtitles") or {}, source_language)
        if manual_track and manual_track.get("url"):
            try:
                sub_headers = dict(http_headers)
                with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                    resp = client.get(str(manual_track["url"]), headers=sub_headers)
                    resp.raise_for_status()
                    parsed = parse_vtt_to_segments(resp.text)
                    manual_segments = reconstruct_sentences(parsed)
            except Exception:
                manual_segments = []

    if manual_segments:
        return ResolvedLiveMedia(
            url=cleaned_url,
            title=title,
            channel=channel,
            description=description,
            duration=duration,
            source_kind="manual_sub",
            audio_url=audio_url,
            http_headers=http_headers,
            manual_segments=manual_segments,
        )

    if not audio_url:
        raise RuntimeError("Không tìm thấy luồng âm thanh (audio stream) khả dụng cho video này.")

    return ResolvedLiveMedia(
        url=cleaned_url,
        title=title,
        channel=channel,
        description=description,
        duration=duration,
        source_kind="whisper_chunk",
        audio_url=audio_url,
        http_headers=http_headers,
        manual_segments=[],
    )


def extract_audio_chunk_16k(
    audio_source: str,
    start_sec: float,
    duration_sec: float,
    out_wav: Path,
    http_headers: Optional[dict[str, str]] = None,
) -> Path:
    """
    Extract a short 16kHz mono PCM WAV slice using fast input seeking (`-ss` before `-i`).
    Downloads only the requested byte range for HTTP(S) audio streams instead of the entire video.
    """
    ffmpeg = get_ffmpeg_exe()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = [ffmpeg, "-hide_banner", "-y"]

    is_http = audio_source.lower().startswith(("http://", "https://"))
    if is_http:
        cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "2"])
        if http_headers:
            safe_lines = []
            for k, v in http_headers.items():
                sk = str(k).replace("\r", "").replace("\n", "").strip()
                sv = str(v).replace("\r", "").replace("\n", "").strip()
                if sk:
                    safe_lines.append(f"{sk}: {sv}\r\n")
            if safe_lines:
                cmd.extend(["-headers", "".join(safe_lines)])

    # Fast seek BEFORE -i is essential for HTTP Range seeking.
    cmd.extend(
        [
            "-ss",
            f"{max(0.0, float(start_sec)):.3f}",
            "-i",
            str(audio_source),
            "-t",
            f"{max(1.0, float(duration_sec)):.3f}",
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

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if proc.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size == 0:
        raise RuntimeError(
            f"Không thể cắt đoạn âm thanh ({start_sec:.1f}s+{duration_sec:.1f}s):\n{proc.stderr[-800:]}"
        )
    return out_wav


def trim_and_measure_tts_mp3(raw_mp3: Path, out_mp3: Path) -> float:
    """
    Trim leading/trailing silence from an Edge-TTS MP3 clip via a fast 1-pass FFmpeg
    silenceremove filter directly to atomic 128k MP3, measuring exact duration via probe_media.
    Automatically falls back to the 2-pass PCM WAV trim if 1-pass fails or yields <= 0.05s.
    """
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:10]
    tmp_onepass = out_mp3.with_name(f".{out_mp3.stem}.{token}.tmp.mp3")
    try:
        ffmpeg = get_ffmpeg_exe()
        filter_expr = (
            "silenceremove=start_periods=1:start_silence=0.02:start_threshold=-40dB,"
            "areverse,"
            "silenceremove=start_periods=1:start_silence=0.03:start_threshold=-40dB,"
            "areverse"
        )
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-y",
                "-i",
                str(raw_mp3),
                "-af",
                filter_expr,
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "128k",
                "-f",
                "mp3",
                str(tmp_onepass),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if proc.returncode == 0 and tmp_onepass.exists() and tmp_onepass.stat().st_size > 0:
            dur = probe_media(tmp_onepass).duration
            if dur > 0.05:
                tmp_onepass.replace(out_mp3)
                return round(dur, 3)
    except Exception:
        pass
    finally:
        if tmp_onepass.exists():
            try:
                tmp_onepass.unlink()
            except OSError:
                pass

    # Fallback: existing 2-pass PCM WAV silence trim + atomic MP3 export
    with tempfile.TemporaryDirectory(prefix="vidub_trim_") as tmp_dir:
        tmp = Path(tmp_dir)
        dec_wav = tmp / "dec.wav"
        trim_wav = tmp / "trim.wav"
        decode_to_pcm_wav(raw_mp3, dec_wav, sample_rate=44100)
        trim_wav_silence(dec_wav, trim_wav)
        dur = probe_wav_duration(trim_wav)
        tmp_mp3 = out_mp3.with_name(f".{out_mp3.stem}.{tmp.name}.tmp.mp3")
        try:
            export_audio_mp3(trim_wav, tmp_mp3, bitrate="128k")
            tmp_mp3.replace(out_mp3)
        finally:
            if tmp_mp3.exists():
                try:
                    tmp_mp3.unlink()
                except OSError:
                    pass
    return round(dur, 3)
