from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import parse_qs, urlparse

from app.config import DEFAULT_LLM_MODEL, LIVE_CACHE_DIR, ensure_workspace_dirs
from app.models import LiveCue, LiveSessionCreateRequest, LiveSessionInfo, Segment
from app.services.ffmpeg_utils import probe_media, probe_wav_duration
from app.services.live_media import (
    ResolvedLiveMedia,
    build_whisper_initial_prompt,
    extract_audio_chunk_16k,
    resolve_live_media,
    stitch_chunk_segments,
    trim_and_measure_tts_mp3,
)
from app.services.transcriber import transcribe_audio
from app.services.translator import translate_streaming_window
from app.services.tts import synthesize_text


BOOTSTRAP_CHUNK_SEC = 14.0
STEADY_CHUNK_SEC = 30.0
CHUNK_OVERLAP_SEC = 2.0
LOOKAHEAD_HORIZON_SEC = 75.0
IDLE_SESSION_TTL_SEC = 1800.0

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")


def canonicalize_video_url(url: str) -> str:
    """Normalize YouTube URLs (strip tracking params like &t=, &si=, &feature=) so cache hits cleanly."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if host.endswith("youtube.com"):
        if parsed.path == "/watch":
            vid = parse_qs(parsed.query).get("v", [None])[0]
            if vid and _YT_ID_RE.match(vid):
                return f"yt:{vid}"
        elif parsed.path.startswith("/shorts/") or parsed.path.startswith("/embed/") or parsed.path.startswith("/live/"):
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and _YT_ID_RE.match(parts[1]):
                return f"yt:{parts[1]}"
    elif host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        if vid and _YT_ID_RE.match(vid):
            return f"yt:{vid}"
    return cleaned


def make_live_cache_key(
    url: str,
    voice: str,
    source_mode: str,
    translator: str,
    whisper_model: str,
    source_language: str,
    llm_model: Optional[str] = None,
) -> str:
    canon = canonicalize_video_url(url)
    model_tag = whisper_model if source_mode == "whisper_only" else f"{source_mode}:{whisper_model}"
    if translator == "llm":
        resolved_llm = (llm_model or DEFAULT_LLM_MODEL).strip().lower()
        trans_tag = f"llm:{resolved_llm}"
    else:
        trans_tag = translator
    raw = f"{canon}|{voice}|{model_tag}|{trans_tag}|{source_language}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _make_cue_id(start: float, end: float, text_en: str) -> str:
    digest = hashlib.sha1(f"{start:.2f}|{end:.2f}|{text_en.strip()}".encode("utf-8")).hexdigest()[:10]
    return f"c_{int(round(start * 1000)):08d}_{digest}"


def _has_speakable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in (text or ""))


def _build_chunk_prompt(base_prompt: str, tail_text: str) -> str:
    """Keep title/channel prefix intact while appending recent spoken tail (<=220 chars) for Whisper continuity."""
    base = (base_prompt or "").strip()
    tail = " ".join((tail_text or "").split()).strip()
    if not tail:
        return base
    if not base:
        return tail[-220:]
    budget = 220 - len(base) - 1
    if budget < 24:
        return base
    snippet = tail[-budget:].lstrip()
    if len(tail) > budget and " " in snippet:
        snippet = snippet.split(" ", 1)[1].strip()
    return f"{base} {snippet}".strip() if snippet else base


def _default_tts_to_mp3(text: str, voice: str, out_mp3: Path) -> float:
    with tempfile.TemporaryDirectory(prefix="vidub_live_tts_") as tmp_dir:
        raw_mp3 = Path(tmp_dir) / "raw.mp3"
        produced = synthesize_text(text, voice, raw_mp3, max_retries=3)
        if not produced or not produced.exists():
            return 0.0
        return trim_and_measure_tts_mp3(produced, out_mp3)


class LiveSession:
    """Thread-safe progressive streaming dubbing session with seek-aware cancellation & disk caching."""

    def __init__(
        self,
        session_id: str,
        req: LiveSessionCreateRequest,
        session_dir: Path,
        *,
        resolver_fn: Callable[..., ResolvedLiveMedia] = resolve_live_media,
        chunk_extractor_fn: Callable[..., Path] = extract_audio_chunk_16k,
        transcriber_fn: Callable[..., list[Segment]] = transcribe_audio,
        translator_fn: Callable[..., list[Segment]] = translate_streaming_window,
        tts_fn: Callable[[str, str, Path], float] = _default_tts_to_mp3,
    ) -> None:
        self.session_id = session_id
        self.req = req
        self.session_dir = session_dir
        self.audio_dir = session_dir / "audio"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.audio_dir.mkdir(parents=True, exist_ok=True)

        self._resolver_fn = resolver_fn
        self._chunk_extractor_fn = chunk_extractor_fn
        self._transcriber_fn = transcriber_fn
        self._translator_fn = translator_fn
        self._tts_fn = tts_fn
        try:
            sig = inspect.signature(transcriber_fn)
            self._transcriber_accepts_cancel = "cancel_check" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (ValueError, TypeError):
            self._transcriber_accepts_cancel = False

        self._lock = threading.RLock()
        self._wake_event = threading.Event()
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

        self.resolved: Optional[ResolvedLiveMedia] = None
        self.cues: list[LiveCue] = []
        self.cues_by_id: dict[str, LiveCue] = {}
        self._next_seq = 0
        self._rolling_context: list[tuple[str, str]] = []
        self.playback_pos: float = max(0.0, float(req.start_time))
        self.playback_rate: float = 1.0
        self._window_start: float = self.playback_pos
        self._active_chunk_start: float = self.playback_pos
        self._active_chunk_end: float = self.playback_pos + BOOTSTRAP_CHUNK_SEC
        self._worker_running: bool = False
        self._covered_ranges: list[tuple[float, float]] = []
        self.generation: int = 0
        self.closed: bool = False
        self.last_activity: float = time.monotonic()

        self.info = LiveSessionInfo(
            session_id=session_id,
            url=req.url,
            title=req.title_hint or req.url,
            duration=0.0,
            source_kind="resolving",
            status="initializing",
            message="Đang phân tích video...",
            buffered_until=self.playback_pos,
            cues_ready=0,
            generation=0,
            translator_mode=req.translator,
            voice=req.voice,
        )
        self._load_disk_cache()

    def _meta_path(self) -> Path:
        return self.session_dir / "meta.json"

    def _cues_path(self) -> Path:
        return self.session_dir / "cues.json"

    def _load_disk_cache(self) -> None:
        meta_path = self._meta_path()
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.info.title = str(meta.get("title") or self.info.title)
                self.info.duration = float(meta.get("duration") or 0.0)
                sk = meta.get("source_kind")
                if sk in {"manual_sub", "whisper_chunk"}:
                    self.info.source_kind = sk
                raw_ranges = meta.get("covered_ranges") or []
                self._covered_ranges = [
                    (float(r[0]), float(r[1])) for r in raw_ranges if isinstance(r, list) and len(r) == 2
                ]
            except Exception:
                pass

        cues_path = self._cues_path()
        if cues_path.exists():
            try:
                raw_cues = json.loads(cues_path.read_text(encoding="utf-8"))
                loaded: list[LiveCue] = []
                for item in raw_cues:
                    cue = LiveCue.model_validate(item)
                    mp3 = self.audio_dir / f"{cue.cue_id}.mp3"
                    if cue.audio_ready and mp3.exists() and mp3.stat().st_size > 0:
                        loaded.append(cue)
                loaded.sort(key=lambda c: (c.start, c.end, c.seq))
                self.cues = loaded
                self.cues_by_id = {c.cue_id: c for c in loaded}
                self._next_seq = max((c.seq for c in loaded), default=-1) + 1
                self.info.cues_ready = len(loaded)
                if loaded:
                    self.info.buffered_until = max(c.end for c in loaded)
                    self._rolling_context = [(c.text_en, c.text_vi) for c in loaded[-3:]]
            except Exception:
                pass

    def _persist_meta_locked(self) -> None:
        # NEVER persist llm_api_key to disk!
        payload = {
            "session_id": self.info.session_id,
            "url": self.info.url,
            "title": self.info.title,
            "duration": self.info.duration,
            "source_kind": self.info.source_kind,
            "voice": self.info.voice,
            "translator_mode": self.info.translator_mode,
            "covered_ranges": [[round(a, 2), round(b, 2)] for a, b in self._covered_ranges],
        }
        tmp = self._meta_path().with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._meta_path())

    def _persist_cues_locked(self) -> None:
        payload = [c.model_dump() for c in self.cues]
        tmp = self._cues_path().with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._cues_path())

    def _add_covered_range_locked(self, start: float, end: float) -> None:
        if end <= start:
            return
        self._covered_ranges.append((start, end))
        self._covered_ranges.sort()
        merged: list[tuple[float, float]] = []
        for a, b in self._covered_ranges:
            if merged and a <= merged[-1][1] + 0.5:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        self._covered_ranges = merged

    def _is_range_covered_locked(self, start: float, end: float) -> bool:
        return any(a <= start + 0.25 and b >= end - 0.25 for a, b in self._covered_ranges)

    def _covered_end_from_locked(self, pos: float) -> Optional[float]:
        for a, b in self._covered_ranges:
            if a <= pos + 0.25 and b > pos:
                return b
        return None

    def _next_covered_start_after_locked(self, pos: float) -> Optional[float]:
        for a, _b in self._covered_ranges:
            if a > pos + 0.5:
                return a
        return None

    def _has_overlapping_cue_locked(self, start: float, end: float) -> bool:
        seg_dur = max(0.08, end - start)
        for cue in self.cues:
            if not cue.audio_ready:
                continue
            if cue.end <= start - 0.35:
                continue
            if cue.start >= end + 0.35:
                break
            if abs(cue.start - start) < 0.35:
                return True
            overlap = min(end, cue.end) - max(start, cue.start)
            if overlap > 0:
                cue_dur = max(0.08, cue.end - cue.start)
                if overlap >= 0.45 * min(seg_dur, cue_dur):
                    return True
        return False

    def _get_context_before_locked(self, target_start: float, limit: int = 3) -> list[tuple[str, str]]:
        """Select up to `limit` nearby translated cues immediately preceding `target_start`."""
        prior = [
            (c.text_en, c.text_vi)
            for c in self.cues
            if c.text_vi.strip()
            and c.end <= target_start + 0.5
            and c.end >= target_start - 45.0
        ]
        return prior[-limit:]

    def _touch_locked(self) -> None:
        self.last_activity = time.monotonic()

    def is_idle(self, ttl_sec: float = IDLE_SESSION_TTL_SEC) -> bool:
        with self._lock:
            if self._subscribers:
                return False
            return (time.monotonic() - self.last_activity) > ttl_sec

    def _has_cached_cue_at_locked(self, start: float, text_en: str) -> Optional[LiveCue]:
        norm = text_en.strip().lower()
        for cue in self.cues:
            if abs(cue.start - start) < 0.25 and cue.audio_ready:
                mp3 = self.audio_dir / f"{cue.cue_id}.mp3"
                if mp3.exists() and mp3.stat().st_size > 0:
                    if not norm or cue.text_en.strip().lower() == norm or abs(cue.start - start) < 0.12:
                        return cue
        return None

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.append((loop, q))
            self._touch_locked()
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers = [(lp, queue) for lp, queue in self._subscribers if queue is not q]

    def _broadcast(self, event_type: str, payload: dict) -> None:
        with self._lock:
            subs = list(self._subscribers)
        msg = (event_type, payload)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._safe_put, q, msg)
            except RuntimeError:
                pass

    @staticmethod
    def _safe_put(q: asyncio.Queue, item: object) -> None:
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def _broadcast_info(self) -> None:
        with self._lock:
            snap = self.info.model_dump()
        self._broadcast("session_info", snap)

    def _emit_ready_cue(self, cue: LiveCue, my_gen: int) -> None:
        with self._lock:
            if self.closed or self.generation != my_gen:
                return
            existing = self.cues_by_id.get(cue.cue_id)
            if existing is not None:
                return
            cue = cue.model_copy(update={"seq": self._next_seq})
            self._next_seq += 1
            self.cues.append(cue)
            self.cues.sort(key=lambda c: (c.start, c.end, c.seq))
            self.cues_by_id[cue.cue_id] = cue
            self.info.cues_ready = len(self.cues)
            if cue.end > self.info.buffered_until:
                self.info.buffered_until = round(cue.end, 3)
            if self.info.status in {"initializing", "buffering"}:
                self.info.status = "streaming"
                label = "Sub gốc kênh" if cue.source_kind == "manual_sub" else "Whisper Audio"
                self.info.message = f"Đang thuyết minh trực tiếp ({label})..."
            self._rolling_context.append((cue.text_en, cue.text_vi))
            self._rolling_context = self._rolling_context[-6:]
            self._persist_cues_locked()
            cue_dump = cue.model_dump()
            info_dump = self.info.model_dump()
        self._broadcast("cue_ready", cue_dump)
        self._broadcast("session_info", info_dump)

    def snapshot(self) -> LiveSessionInfo:
        with self._lock:
            return self.info.model_copy(deep=True)

    def get_cues_after(self, after_seq: int = -1) -> list[LiveCue]:
        with self._lock:
            self._touch_locked()
            out = [c.model_copy(deep=True) for c in self.cues if c.seq > after_seq]
        out.sort(key=lambda c: c.seq)
        return out

    def get_cue_audio_path(self, cue_id: str) -> Optional[Path]:
        if not re.match(r"^[A-Za-z0-9_-]+$", cue_id or ""):
            return None
        with self._lock:
            self._touch_locked()
        path = (self.audio_dir / f"{cue_id}.mp3").resolve()
        if self.audio_dir.resolve() not in path.parents:
            return None
        if path.exists() and path.stat().st_size > 0:
            return path
        return None

    def update_credentials(self, req: LiveSessionCreateRequest) -> None:
        """Refresh transient in-memory LLM credentials without writing secrets to disk."""
        with self._lock:
            self.req = req
            self._touch_locked()

    def start_worker(self, start_pos: Optional[float] = None) -> None:
        with self._lock:
            if self.closed:
                return
            pos = self.playback_pos if start_pos is None else max(0.0, float(start_pos))
            self.playback_pos = pos
            self._window_start = pos
            self._active_chunk_start = pos
            self._active_chunk_end = pos + BOOTSTRAP_CHUNK_SEC
            self._worker_running = True
            self._touch_locked()
            self.generation += 1
            my_gen = self.generation
            self.info.generation = my_gen
            self.info.error = None
            has_local_cache = self._is_range_covered_locked(
                pos, min(pos + 4.0, self.info.duration or pos + 4.0)
            ) or any(c.audio_ready and c.start <= pos + 6.0 and c.end >= pos - 0.5 for c in self.cues)
            if has_local_cache:
                self.info.status = "streaming"
                self.info.message = f"Đang phát từ cache ({len(self.cues)} câu sẵn sàng)..."
            elif self.info.status != "streaming":
                self.info.status = "buffering"
                self.info.message = f"Đang chuẩn bị đoạn từ {int(pos)}s..."
            else:
                self.info.message = f"Đang chuẩn bị đoạn từ {int(pos)}s..."
            self._wake_event.set()
        self._broadcast_info()

        thread = threading.Thread(
            target=self._worker_loop,
            args=(my_gen, pos),
            name=f"vidub-live-{self.session_id[:6]}-g{my_gen}",
            daemon=True,
        )
        thread.start()

    def seek(self, position: float, playback_rate: float = 1.0, force_rebuffer: bool = False) -> LiveSessionInfo:
        pos = max(0.0, float(position))
        need_restart = False
        with self._lock:
            self.playback_pos = pos
            self.playback_rate = playback_rate
            self._wake_event.set()
            self._touch_locked()
            if self.closed:
                return self.info.model_copy(deep=True)

            at_eof = self.info.duration > 0 and pos >= self.info.duration - 0.5
            if not at_eof:
                check_end = min(pos + 6.0, self.info.duration) if self.info.duration > 0 else pos + 6.0
                covered = self._is_range_covered_locked(pos, max(pos + 0.2, check_end))
                in_active_chunk = (
                    self._worker_running
                    and (self._active_chunk_start - 1.5) <= pos <= (self._active_chunk_end + 2.0)
                )
                near_active_head = (
                    self._worker_running
                    and (self._active_chunk_start - 1.0) <= pos <= (self._active_chunk_start + 4.0)
                )
                active_horizon = max(
                    self.info.buffered_until,
                    self._active_chunk_end if self._worker_running else 0.0,
                )

                if force_rebuffer:
                    if self.info.status == "error":
                        need_restart = True
                    elif not covered and not near_active_head:
                        need_restart = True
                else:
                    # Passive heartbeat during normal playback:
                    # Never kill an active worker that is already processing or catching up to `pos`,
                    # and never auto-retry a failed session on heartbeat.
                    if self.info.status == "error":
                        need_restart = False
                    elif self.info.status == "ready" and not covered:
                        need_restart = True
                    elif not self._worker_running and not covered:
                        need_restart = True
                    elif not covered and not in_active_chunk:
                        jumped_backward = pos < self._window_start - 2.0
                        jumped_far_ahead = pos > active_horizon + 12.0
                        if jumped_backward or jumped_far_ahead:
                            need_restart = True

        if need_restart and not self.closed:
            self.start_worker(start_pos=pos)
        return self.snapshot()

    def close(self) -> None:
        with self._lock:
            self.closed = True
            self.generation += 1
            self.info.status = "closed"
            self.info.message = "Đã đóng phiên thuyết minh trực tiếp."
            self._wake_event.set()
            subs = list(self._subscribers)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(self._safe_put, q, None)
            except RuntimeError:
                pass

    def _is_stale(self, my_gen: int) -> bool:
        with self._lock:
            return self.closed or self.generation != my_gen

    def _wait_for_lookahead(self, target_time: float, my_gen: int) -> bool:
        """Pause prefetching when already sufficiently ahead of playback_pos; returns False if cancelled."""
        while not self._is_stale(my_gen):
            with self._lock:
                lead = target_time - self.playback_pos
            if lead <= LOOKAHEAD_HORIZON_SEC:
                return True
            self._wake_event.clear()
            self._wake_event.wait(timeout=0.5)
        return False

    def _compute_suggested_rate(self, audio_dur: float, slot_dur: float) -> float:
        if audio_dur <= 0.05 or slot_dur <= 0.05:
            return 1.0
        ratio = audio_dur / max(0.35, slot_dur)
        clamped = max(1.0, min(ratio, self.req.max_speed))
        return round(clamped, 2)

    def _synthesize_and_emit_batch(
        self,
        translated_segments: list[Segment],
        source_kind: str,
        my_gen: int,
    ) -> None:
        consecutive_failures = 0
        attempted = 0
        emitted = 0
        last_tts_err: Optional[Exception] = None

        for seg in translated_segments:
            if self._is_stale(my_gen):
                return
            text_vi = (seg.text_vi or "").strip()
            if not text_vi or not _has_speakable_text(text_vi):
                continue

            cue_id = _make_cue_id(seg.start, seg.end, seg.text_en)
            with self._lock:
                if cue_id in self.cues_by_id:
                    continue

            mp3_path = self.audio_dir / f"{cue_id}.mp3"
            attempted += 1
            if mp3_path.exists() and mp3_path.stat().st_size > 0:
                try:
                    probed = probe_media(mp3_path).duration
                    audio_dur = probed if probed > 0.05 else max(0.1, seg.end - seg.start)
                except Exception:
                    audio_dur = max(0.1, seg.end - seg.start)
            else:
                try:
                    audio_dur = self._tts_fn(text_vi, self.req.voice, mp3_path)
                    consecutive_failures = 0
                except Exception as exc:
                    consecutive_failures += 1
                    last_tts_err = exc
                    if consecutive_failures >= 3:
                        raise
                    continue
            if audio_dur <= 0.01 or not mp3_path.exists():
                continue
            if self._is_stale(my_gen):
                return

            suggested = self._compute_suggested_rate(audio_dur, max(0.35, seg.end - seg.start))
            cue = LiveCue(
                cue_id=cue_id,
                seq=0,
                start=round(seg.start, 3),
                end=round(seg.end, 3),
                text_en=seg.text_en,
                text_vi=text_vi,
                audio_ready=True,
                audio_duration=round(audio_dur, 3),
                suggested_rate=suggested,
                source_kind=source_kind,  # type: ignore[arg-type]
            )
            self._emit_ready_cue(cue, my_gen)
            emitted += 1

        if attempted > 0 and emitted == 0 and last_tts_err is not None:
            raise last_tts_err

    def _run_manual_sub_loop(self, resolved: ResolvedLiveMedia, start_pos: float, my_gen: int) -> None:
        upcoming = [s for s in resolved.manual_segments if s.end >= max(0.0, start_pos - 0.5)]
        idx = 0
        is_first = True
        range_floor = max(0.0, start_pos)

        while idx < len(upcoming):
            if self._is_stale(my_gen):
                return
            batch_size = 3 if is_first else 6
            batch = upcoming[idx : idx + batch_size]
            idx += len(batch)
            is_first = False

            if not self._wait_for_lookahead(batch[0].start, my_gen):
                return

            with self._lock:
                if self.generation == my_gen:
                    self._active_chunk_start = min(range_floor, batch[0].start)
                    self._active_chunk_end = batch[-1].end

            pending: list[Segment] = []
            with self._lock:
                for seg in batch:
                    if not self._has_cached_cue_at_locked(seg.start, seg.text_en):
                        pending.append(seg)

            if not pending:
                with self._lock:
                    if not self.closed and self.generation == my_gen:
                        self._add_covered_range_locked(min(range_floor, batch[0].start), batch[-1].end)
                        range_floor = max(range_floor, batch[-1].end)
                        if batch[-1].end > self.info.buffered_until:
                            self.info.buffered_until = round(batch[-1].end, 3)
                        self._persist_meta_locked()
                continue

            with self._lock:
                ctx = self._get_context_before_locked(pending[0].start)
                if self.info.status != "streaming":
                    self.info.status = "buffering"
                    self.info.message = f"Đang dịch ngữ cảnh ({len(pending)} câu từ Sub gốc)..."
            self._broadcast_info()

            translated = self._translator_fn(
                pending,
                mode=self.req.translator,
                video_title=resolved.title,
                video_topic=resolved.description,
                previous_context=ctx,
                llm_api_key=self.req.llm_api_key,
                llm_base_url=self.req.llm_base_url,
                llm_model=self.req.llm_model,
            )
            if self._is_stale(my_gen):
                return

            self._synthesize_and_emit_batch(translated, "manual_sub", my_gen)

            with self._lock:
                if not self.closed and self.generation == my_gen:
                    self._add_covered_range_locked(min(range_floor, batch[0].start), batch[-1].end)
                    range_floor = max(range_floor, batch[-1].end)
                    if batch[-1].end > self.info.buffered_until:
                        self.info.buffered_until = round(batch[-1].end, 3)
                    self._persist_meta_locked()

        with self._lock:
            if not self.closed and self.generation == my_gen and resolved.duration > range_floor:
                self._add_covered_range_locked(range_floor, resolved.duration)
                self._persist_meta_locked()

    def _run_whisper_chunk_loop(self, resolved: ResolvedLiveMedia, start_pos: float, my_gen: int) -> None:
        cursor = max(0.0, start_pos)
        is_first = True
        whisper_prompt = build_whisper_initial_prompt(
            resolved.title,
            channel=resolved.channel,
            description=resolved.description,
        )
        last_stitched_end = 0.0
        last_stitched_text = ""

        def _seed_stitch_up_to(limit_sec: float) -> None:
            nonlocal last_stitched_end, last_stitched_text
            with self._lock:
                nearby = [
                    c
                    for c in self.cues
                    if c.end <= limit_sec + 1.0 and c.end >= limit_sec - 10.0
                ]
                if nearby:
                    last_stitched_end = nearby[-1].end
                    last_stitched_text = nearby[-1].text_en
                else:
                    last_stitched_end = max(0.0, limit_sec - 0.5) if limit_sec > 0.5 else 0.0
                    last_stitched_text = ""

        # Seed stitch guard from any nearby cue immediately before start_pos
        _seed_stitch_up_to(cursor)

        while not self._is_stale(my_gen):
            if resolved.duration > 0 and cursor >= resolved.duration - 0.3:
                break
            if not self._wait_for_lookahead(cursor, my_gen):
                return

            with self._lock:
                covering_end = self._covered_end_from_locked(cursor)
            if covering_end is not None:
                if resolved.duration > 0 and covering_end >= resolved.duration - 0.3:
                    break
                if covering_end > cursor + CHUNK_OVERLAP_SEC + 1.0:
                    _seed_stitch_up_to(covering_end)
                    cursor = covering_end - CHUNK_OVERLAP_SEC
                    is_first = False
                    continue

            chunk_len = BOOTSTRAP_CHUNK_SEC if is_first else STEADY_CHUNK_SEC
            if resolved.duration > 0:
                chunk_len = min(chunk_len, resolved.duration - cursor)

            # Avoid re-transcribing into an already-cached range ahead (e.g. after backward seek)
            with self._lock:
                next_cov_start = self._next_covered_start_after_locked(cursor)
            if next_cov_start is not None and cursor + chunk_len > next_cov_start + 1.0:
                chunk_len = (next_cov_start + 1.0) - cursor

            if chunk_len < 0.8:
                if next_cov_start is not None:
                    with self._lock:
                        next_end = self._covered_end_from_locked(next_cov_start)
                    if next_end is not None and next_end > cursor + 0.5:
                        _seed_stitch_up_to(next_end)
                        cursor = next_end - CHUNK_OVERLAP_SEC if next_end > CHUNK_OVERLAP_SEC + 1.0 else next_end
                        is_first = False
                        continue
                break

            chunk_end = cursor + chunk_len
            with self._lock:
                already_covered = self._is_range_covered_locked(cursor, chunk_end - 0.5)
            if already_covered:
                _seed_stitch_up_to(chunk_end)
                cursor = chunk_end - CHUNK_OVERLAP_SEC if chunk_len > CHUNK_OVERLAP_SEC + 1.0 else chunk_end
                is_first = False
                continue

            with self._lock:
                if self.generation == my_gen:
                    self._active_chunk_start = cursor
                    self._active_chunk_end = chunk_end
                if self.info.status != "streaming":
                    self.info.status = "buffering"
                    self.info.message = f"⚡ Đang nhận diện Whisper ({int(cursor)}s–{int(chunk_end)}s)..."
            self._broadcast_info()

            chunk_prompt = _build_chunk_prompt(whisper_prompt, last_stitched_text)
            reached_eof = False
            with tempfile.TemporaryDirectory(prefix="vidub_live_chunk_") as tmp_dir:
                chunk_wav = Path(tmp_dir) / "chunk.wav"
                audio_src = resolved.audio_url or resolved.url
                try:
                    self._chunk_extractor_fn(
                        audio_src,
                        cursor,
                        chunk_len,
                        chunk_wav,
                        http_headers=resolved.http_headers,
                    )
                except Exception as exc:
                    if resolved.duration > 0 and cursor >= resolved.duration - 2.5:
                        reached_eof = True
                    else:
                        err_low = str(exc).lower()
                        is_expired_http = (
                            str(audio_src).lower().startswith(("http://", "https://"))
                            and any(tok in err_low for tok in ("403", "410", "forbidden", "expired", "http error"))
                        )
                        if not is_expired_http or self._is_stale(my_gen):
                            raise
                        refreshed = self._resolver_fn(
                            self.req.url,
                            source_mode="whisper_only",
                            source_language=self.req.source_language,
                            title_hint=self.req.title_hint,
                            channel_hint=self.req.channel_hint,
                        )
                        if refreshed.audio_url:
                            with self._lock:
                                resolved.audio_url = refreshed.audio_url
                                resolved.http_headers = refreshed.http_headers
                        self._chunk_extractor_fn(
                            resolved.audio_url or resolved.url,
                            cursor,
                            chunk_len,
                            chunk_wav,
                            http_headers=resolved.http_headers,
                        )

                if self._is_stale(my_gen):
                    return

                if not reached_eof and resolved.duration <= 0 and chunk_wav.exists():
                    try:
                        if probe_wav_duration(chunk_wav) < 0.5:
                            reached_eof = True
                    except Exception:
                        pass

                if reached_eof:
                    raw_segs = []
                else:
                    transcribe_kwargs: dict[str, object] = {
                        "model_size": self.req.whisper_model,
                        "language": self.req.source_language,
                        "total_duration": chunk_len,
                        "initial_prompt": chunk_prompt,
                    }
                    if self._transcriber_accepts_cancel:
                        transcribe_kwargs["cancel_check"] = lambda: self._is_stale(my_gen)
                    raw_segs = self._transcriber_fn(chunk_wav, **transcribe_kwargs)

            if reached_eof:
                break

            if self._is_stale(my_gen):
                return

            stitched = stitch_chunk_segments(
                last_stitched_end,
                last_stitched_text,
                raw_segs,
                chunk_start=cursor,
            )

            if stitched:
                # Filter out segments that overlap already-cached cues (e.g. backward-seek seam)
                with self._lock:
                    fresh_stitched = [
                        seg for seg in stitched if not self._has_overlapping_cue_locked(seg.start, seg.end)
                    ]
                last_stitched_end = max(last_stitched_end, stitched[-1].end)
                last_stitched_text = stitched[-1].text_en
            else:
                fresh_stitched = []

            if fresh_stitched:
                with self._lock:
                    ctx = self._get_context_before_locked(fresh_stitched[0].start)
                    if self.info.status != "streaming":
                        self.info.message = f"Đang dịch ngữ cảnh ({len(fresh_stitched)} câu)..."
                self._broadcast_info()

                translated = self._translator_fn(
                    fresh_stitched,
                    mode=self.req.translator,
                    video_title=resolved.title,
                    video_topic=resolved.description,
                    previous_context=ctx,
                    llm_api_key=self.req.llm_api_key,
                    llm_base_url=self.req.llm_base_url,
                    llm_model=self.req.llm_model,
                )
                if self._is_stale(my_gen):
                    return

                self._synthesize_and_emit_batch(translated, "whisper_chunk", my_gen)

            with self._lock:
                if not self.closed and self.generation == my_gen:
                    self._add_covered_range_locked(cursor, chunk_end)
                    if chunk_end > self.info.buffered_until:
                        self.info.buffered_until = round(chunk_end, 3)
                    self._persist_meta_locked()

            if next_cov_start is not None and chunk_end >= next_cov_start:
                cursor = next_cov_start
            elif chunk_len <= CHUNK_OVERLAP_SEC + 1.0:
                cursor = chunk_end
            else:
                cursor = chunk_end - CHUNK_OVERLAP_SEC
            is_first = False

    def _worker_loop(self, my_gen: int, start_pos: float) -> None:
        try:
            with self._lock:
                resolved = self.resolved
                fully_covered_from_start = (
                    resolved is None
                    and self.info.duration > 0
                    and len(self.cues) > 0
                    and self._is_range_covered_locked(
                        start_pos, max(start_pos + 0.1, self.info.duration - 0.3)
                    )
                )

            if fully_covered_from_start:
                with self._lock:
                    if not self.closed and self.generation == my_gen:
                        self.info.status = "ready"
                        self.info.message = f"Đã tải sẵn thuyết minh từ cache ({len(self.cues)} câu)!"
                        self.info.buffered_until = max(self.info.buffered_until, self.info.duration)
                        self._persist_meta_locked()
                if not self._is_stale(my_gen):
                    self._broadcast_info()
                return

            if resolved is None:
                resolved = self._resolver_fn(
                    self.req.url,
                    source_mode=self.req.source_mode,
                    source_language=self.req.source_language,
                    title_hint=self.req.title_hint,
                    channel_hint=self.req.channel_hint,
                )
                if self._is_stale(my_gen):
                    return
                with self._lock:
                    self.resolved = resolved
                    self.info.title = resolved.title
                    self.info.duration = round(resolved.duration, 3)
                    self.info.source_kind = resolved.source_kind
                    if self.info.status != "streaming":
                        self.info.status = "buffering"
                    label = "Sub gốc tác giả" if resolved.source_kind == "manual_sub" else "Whisper Audio"
                    self.info.message = f"Đã kết nối ({label}). Đang chuẩn bị câu đầu..."
                    self._persist_meta_locked()
                self._broadcast_info()

            if resolved.source_kind == "manual_sub" and resolved.manual_segments:
                self._run_manual_sub_loop(resolved, start_pos, my_gen)
            else:
                self._run_whisper_chunk_loop(resolved, start_pos, my_gen)

            with self._lock:
                if not self.closed and self.generation == my_gen:
                    self.info.status = "ready"
                    self.info.message = "Đã chuẩn bị xong toàn bộ thuyết minh!"
                    if self.info.duration > 0:
                        self.info.buffered_until = max(self.info.buffered_until, self.info.duration)
                    self._persist_meta_locked()
            if not self._is_stale(my_gen):
                self._broadcast_info()
        except Exception as exc:
            with self._lock:
                if not self.closed and self.generation == my_gen:
                    self.info.status = "error"
                    self.info.error = str(exc)
                    self.info.message = "Gặp lỗi khi thuyết minh trực tiếp."
            if not self._is_stale(my_gen):
                self._broadcast_info()
        finally:
            with self._lock:
                if self.generation == my_gen:
                    self._worker_running = False


class LiveSessionManager:
    """Registry managing active LiveSession instances with persistent per-video disk cache."""

    def __init__(
        self,
        live_root: Optional[Path] = None,
        *,
        resolver_fn: Callable[..., ResolvedLiveMedia] = resolve_live_media,
        chunk_extractor_fn: Callable[..., Path] = extract_audio_chunk_16k,
        transcriber_fn: Callable[..., list[Segment]] = transcribe_audio,
        translator_fn: Callable[..., list[Segment]] = translate_streaming_window,
        tts_fn: Callable[[str, str, Path], float] = _default_tts_to_mp3,
    ) -> None:
        ensure_workspace_dirs()
        self.live_root = live_root or LIVE_CACHE_DIR
        self.live_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._sessions: dict[str, LiveSession] = {}

        self._resolver_fn = resolver_fn
        self._chunk_extractor_fn = chunk_extractor_fn
        self._transcriber_fn = transcriber_fn
        self._translator_fn = translator_fn
        self._tts_fn = tts_fn

    def _reap_idle_sessions_locked(self) -> None:
        stale_ids = [sid for sid, sess in self._sessions.items() if sess.is_idle()]
        for sid in stale_ids:
            sess = self._sessions.pop(sid, None)
            if sess is not None:
                sess.close()

    def create_session(self, req: LiveSessionCreateRequest) -> LiveSession:
        cache_key = make_live_cache_key(
            req.url,
            req.voice,
            req.source_mode,
            req.translator,
            req.whisper_model,
            req.source_language,
            llm_model=req.llm_model,
        )
        with self._lock:
            self._reap_idle_sessions_locked()
            existing = self._sessions.get(cache_key)
            if existing is not None and not existing.closed:
                existing.update_credentials(req)
                existing.seek(req.start_time, force_rebuffer=(existing.snapshot().status == "error"))
                return existing

            session = LiveSession(
                cache_key,
                req,
                self.live_root / cache_key,
                resolver_fn=self._resolver_fn,
                chunk_extractor_fn=self._chunk_extractor_fn,
                transcriber_fn=self._transcriber_fn,
                translator_fn=self._translator_fn,
                tts_fn=self._tts_fn,
            )
            self._sessions[cache_key] = session

        session.start_worker(start_pos=req.start_time)
        return session

    def get_session(self, session_id: str) -> Optional[LiveSession]:
        with self._lock:
            return self._sessions.get(session_id)

    def close_session(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        session.close()
        return True

    def close_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for sess in sessions:
            sess.close()

    def list_sessions(self) -> list[LiveSessionInfo]:
        with self._lock:
            return [s.snapshot() for s in self._sessions.values()]
