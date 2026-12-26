from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import re
import tempfile
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    ALLOWED_MEDIA_EXTENSIONS,
    DEFAULT_GROQ_API_KEY,
    DEFAULT_LLM_API_KEY,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_WHISPER_MODEL,
    FRONTEND_DIR,
    LLM_PRESETS,
    MAX_UPLOAD_BYTES,
    PROJECT_ROOT,
    VIETNAMESE_VOICES,
    WHISPER_MODELS,
    ensure_workspace_dirs,
)
from app.jobs import JobManager
from app.models import (
    DubOptions,
    LiveAskRequest,
    LiveAskResponse,
    LiveSeekRequest,
    LiveSessionCreateRequest,
    LiveSummarizeRequest,
    LiveSummarizeResponse,
    LiveSummaryItem,
    RedubRequest,
    UrlJobRequest,
    VoicePreviewRequest,
)
from app.services.downloader import validate_video_url
from app.services.live_session import LiveSessionManager
from app.services.pipeline import run_dub_pipeline, run_redub_pipeline
from app.services.translator import answer_live_question, summarize_live_transcript
from app.services.tts import get_or_create_voice_preview_async, synthesize_text


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", base).strip()
    return cleaned or "uploaded_video.mp4"


def _extract_download_stem(source_name: str, fallback: str) -> str:
    """Strip extension only when source_name actually ends with a known media extension (preserves dots in URL titles)."""
    name = (source_name or "").strip()
    if not name:
        return fallback
    p = Path(name)
    if p.suffix.lower() in ALLOWED_MEDIA_EXTENSIONS:
        return p.stem or fallback
    return name


def create_app(
    jobs_root: Optional[Path] = None,
    preview_cache_dir: Optional[Path] = None,
    live_root: Optional[Path] = None,
) -> FastAPI:
    ensure_workspace_dirs()
    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        lm = getattr(_app.state, "live_manager", None)
        if lm is not None:
            lm.close_all()

    app = FastAPI(
        title="ViDub — English-to-Vietnamese Video Dubbing",
        version="3.0.0",
        lifespan=_lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "https://www.youtube.com",
            "https://youtube.com",
            "https://m.youtube.com",
        ],
        allow_origin_regex=r"^(chrome-extension://.*|extension://.*|https?://(localhost|127\.0\.0\.1)(:\d+)?)$",
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    manager = JobManager(jobs_root=jobs_root)
    live_manager = LiveSessionManager(
        live_root=live_root or (jobs_root.parent / "live_cache" if jobs_root else None)
    )
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vidub-worker")

    app.state.job_manager = manager
    app.state.live_manager = live_manager
    app.state.executor = executor
    app.state.preview_cache_dir = preview_cache_dir or (jobs_root.parent / "voice_previews" if jobs_root else None)

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        index_html = FRONTEND_DIR / "index.html"
        if not index_html.exists():
            return HTMLResponse("<h1>ViDub Frontend not found</h1>", status_code=404)
        return HTMLResponse(index_html.read_text(encoding="utf-8"))

    @app.get("/favicon.ico")
    async def favicon() -> Response:
        icon_path = PROJECT_ROOT / "extension" / "icons" / "icon48.png"
        if icon_path.exists():
            return FileResponse(icon_path, media_type="image/png")
        return Response(status_code=204)

    @app.get("/api/config")
    async def get_config() -> dict:
        return {
            "voices": VIETNAMESE_VOICES,
            "whisper_models": WHISPER_MODELS,
            "default_whisper_model": DEFAULT_WHISPER_MODEL,
            "default_llm_base_url": DEFAULT_LLM_BASE_URL,
            "default_llm_model": DEFAULT_LLM_MODEL,
            "llm_presets": LLM_PRESETS,
            "has_env_llm_key": bool(DEFAULT_LLM_API_KEY),
            "has_env_groq_key": bool(DEFAULT_GROQ_API_KEY),
            "extension_dir": str(PROJECT_ROOT / "extension"),
            "allowed_extensions": sorted(ALLOWED_MEDIA_EXTENSIONS),
            "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        }

    # ---- ViDub Live Streaming Endpoints ----

    @app.get("/api/live/health")
    async def live_health() -> dict:
        return {
            "ok": True,
            "version": "3.1.0",
            "has_env_llm_key": bool(DEFAULT_LLM_API_KEY),
            "has_env_groq_key": bool(DEFAULT_GROQ_API_KEY),
            "voices": VIETNAMESE_VOICES,
            "whisper_models": WHISPER_MODELS,
            "llm_presets": LLM_PRESETS,
        }

    @app.post("/api/live/sessions")
    async def create_live_session(req: LiveSessionCreateRequest) -> dict:
        try:
            cleaned_url = validate_video_url(req.url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        normalized_req = req.model_copy(update={"url": cleaned_url})
        session = app.state.live_manager.create_session(normalized_req)
        return {
            "session": session.snapshot().model_dump(),
            "cues": [c.model_dump() for c in session.get_cues_after(-1)],
        }

    @app.get("/api/live/sessions/{session_id}")
    async def get_live_session(session_id: str) -> dict:
        session = app.state.live_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")
        return {
            "session": session.snapshot().model_dump(),
            "cues": [c.model_dump() for c in session.get_cues_after(-1)],
        }

    @app.get("/api/live/sessions/{session_id}/cues")
    async def get_live_cues(session_id: str, after_seq: int = -1) -> dict:
        session = app.state.live_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")
        return {
            "session": session.snapshot().model_dump(),
            "cues": [c.model_dump() for c in session.get_cues_after(after_seq)],
        }

    @app.get("/api/live/sessions/{session_id}/events")
    async def stream_live_events(session_id: str) -> StreamingResponse:
        session = app.state.live_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")

        loop = asyncio.get_running_loop()
        queue = session.subscribe(loop)

        async def _event_gen():
            sent_cue_ids: set[str] = set()
            try:
                init_info = json.dumps(session.snapshot().model_dump(), ensure_ascii=False)
                yield f"event: session_info\ndata: {init_info}\n\n"
                for cue in session.get_cues_after(-1):
                    sent_cue_ids.add(cue.cue_id)
                    cue_json = json.dumps(cue.model_dump(), ensure_ascii=False)
                    yield f"event: cue_ready\ndata: {cue_json}\n\n"
                if session.closed:
                    return
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        if session.closed:
                            break
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    ev_type, ev_payload = item
                    if ev_type == "cue_ready" and isinstance(ev_payload, dict):
                        cid = ev_payload.get("cue_id")
                        if cid and cid in sent_cue_ids:
                            continue
                        if cid:
                            sent_cue_ids.add(str(cid))
                    data_str = json.dumps(ev_payload, ensure_ascii=False)
                    yield f"event: {ev_type}\ndata: {data_str}\n\n"
            finally:
                session.unsubscribe(queue)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    @app.post("/api/live/sessions/{session_id}/seek")
    async def seek_live_session(session_id: str, req: LiveSeekRequest) -> dict:
        session = app.state.live_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")
        info = session.seek(req.position, req.playback_rate, req.force_rebuffer)
        cues = [c.model_dump() for c in session.get_cues_after(-1)] if req.include_cues else []
        return {
            "session": info.model_dump(),
            "cues": cues,
        }

    @app.post("/api/live/sessions/{session_id}/full-process")
    async def enable_full_process(session_id: str) -> dict:
        session = app.state.live_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")
        info = session.enable_full_video_mode()
        return {"session": info.model_dump()}

    @app.post("/api/live/sessions/{session_id}/reset-cache")
    async def reset_live_session_cache(session_id: str) -> dict:
        session = app.state.live_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")
        info = session.reset_cache()
        return {"session": info.model_dump(), "cues": []}

    @app.get("/api/live/sessions/{session_id}/cues/{cue_id}/audio")
    async def get_live_cue_audio(session_id: str, cue_id: str) -> FileResponse:
        session = app.state.live_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")
        audio_path = session.get_cue_audio_path(cue_id)
        if not audio_path:
            raise HTTPException(status_code=404, detail="Không tìm thấy âm thanh câu thoại.")
        return FileResponse(audio_path, media_type="audio/mpeg", filename=audio_path.name)

    @app.delete("/api/live/sessions/{session_id}")
    async def delete_live_session(session_id: str) -> dict:
        closed = app.state.live_manager.close_session(session_id)
        if not closed:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")
        return {"closed": True, "session_id": session_id}

    @app.post("/api/live/sessions/{session_id}/ask")
    async def ask_live_session(session_id: str, req: LiveAskRequest) -> dict:
        session = app.state.live_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")

        info = session.snapshot()
        context_cues = session.get_context_window(req.current_time, lookback_sec=65.0)
        context_lines = [
            {
                "start": c.start,
                "end": c.end,
                "text_en": c.text_en,
                "text_vi": c.text_vi,
            }
            for c in context_cues
        ]

        llm_api_key = req.llm_api_key or session.req.llm_api_key
        llm_base_url = req.llm_base_url or session.req.llm_base_url
        llm_model = req.llm_model or session.req.llm_model

        try:
            answer_vi, used_image = await asyncio.to_thread(
                answer_live_question,
                question=req.question,
                video_title=info.title,
                context_lines=context_lines,
                image_base64=req.image_base64,
                llm_api_key=llm_api_key,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Không thể hỏi AI: {exc}") from exc

        audio_base64: Optional[str] = None
        if req.speak_answer and answer_vi.strip():
            target_voice = req.voice or session.req.voice
            try:
                def _synth_answer_b64() -> Optional[str]:
                    with tempfile.TemporaryDirectory(prefix="vidub_ask_tts_") as tmp_dir:
                        out_mp3 = Path(tmp_dir) / "answer.mp3"
                        produced = synthesize_text(answer_vi, target_voice, out_mp3, max_retries=2)
                        if produced and produced.exists() and produced.stat().st_size > 0:
                            return base64.b64encode(produced.read_bytes()).decode("ascii")
                    return None

                audio_base64 = await asyncio.to_thread(_synth_answer_b64)
            except Exception:
                audio_base64 = None

        return LiveAskResponse(
            answer_vi=answer_vi,
            audio_base64=audio_base64,
            used_image=used_image,
            context_cues_used=len(context_cues),
        ).model_dump()

    @app.post("/api/live/sessions/{session_id}/summarize")
    async def summarize_live_session(session_id: str, req: LiveSummarizeRequest) -> dict:
        session = app.state.live_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")

        info = session.snapshot()
        cues = session.get_all_cues_for_summary(up_to_time=req.up_to_time)
        llm_api_key = req.llm_api_key or session.req.llm_api_key
        llm_base_url = req.llm_base_url or session.req.llm_base_url
        llm_model = req.llm_model or session.req.llm_model

        try:
            overview, raw_chapters = await asyncio.to_thread(
                summarize_live_transcript,
                video_title=info.title,
                cues=cues,
                llm_api_key=llm_api_key,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Không thể tóm tắt video: {exc}") from exc

        chapters = [
            LiveSummaryItem(
                timestamp=float(ch.get("timestamp", 0.0)),
                title=str(ch.get("title") or ""),
                summary=str(ch.get("summary") or ""),
            )
            for ch in raw_chapters
        ]
        return LiveSummarizeResponse(
            overview=overview,
            chapters=chapters,
            cues_covered=len(cues),
        ).model_dump()

    @app.post("/api/live/sessions/{session_id}/export")
    async def export_live_session(session_id: str, request: Request) -> dict:
        session = app.state.live_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Không tìm thấy phiên thuyết minh trực tiếp.")

        info = session.snapshot()
        req = session.req
        opts = DubOptions(
            voice=req.voice,
            whisper_model=req.whisper_model,
            translator=req.translator,
            llm_api_key=req.llm_api_key,
            llm_base_url=req.llm_base_url,
            llm_model=req.llm_model,
            max_speed=req.max_speed,
            source_language=req.source_language,
        )
        job = manager.create_job(source_type="url", source_name=info.title or info.url, options=opts)
        executor.submit(run_dub_pipeline, manager, job.job_id, opts, source_url=info.url)
        base_url = str(request.base_url).rstrip("/")
        return {
            "job_id": job.job_id,
            "studio_url": f"{base_url}/?job={job.job_id}",
        }

    @app.post("/api/voices/preview")
    async def preview_voice(req: VoicePreviewRequest) -> FileResponse:
        try:
            mp3_path = await get_or_create_voice_preview_async(
                voice=req.voice,
                text=req.text,
                rate=req.rate,
                cache_dir=app.state.preview_cache_dir,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Không thể tạo mẫu giọng đọc: {exc}") from exc
        return FileResponse(mp3_path, media_type="audio/mpeg", filename=mp3_path.name)

    @app.post("/api/jobs/upload")
    async def create_upload_job(
        file: UploadFile = File(...),
        options_json: str = Form(default="{}"),
    ) -> dict:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Thiếu tên tệp tải lên.")

        safe_name = _sanitize_filename(file.filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_MEDIA_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Định dạng '{ext or 'không xác định'}' chưa được hỗ trợ. Hỗ trợ: {', '.join(sorted(ALLOWED_MEDIA_EXTENSIONS))}",
            )

        try:
            raw_opts = json.loads(options_json) if options_json.strip() else {}
            options = DubOptions.model_validate(raw_opts)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Tùy chọn không hợp lệ: {exc}") from exc

        job = manager.create_job(source_type="upload", source_name=safe_name, options=options)
        jdir = manager.job_dir(job.job_id)
        dest_path = jdir / f"source{ext}"

        written = 0
        try:
            with dest_path.open("wb") as out_f:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Tệp vượt quá giới hạn tối đa {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                        )
                    out_f.write(chunk)
            if written == 0:
                raise HTTPException(status_code=400, detail="Tệp tải lên rỗng (0 byte).")
        except HTTPException:
            manager.delete_job(job.job_id)
            raise
        except Exception as exc:
            manager.delete_job(job.job_id)
            raise HTTPException(status_code=500, detail=f"Lỗi lưu tệp tải lên: {exc}") from exc
        finally:
            await file.close()

        executor.submit(run_dub_pipeline, manager, job.job_id, options, source_path=dest_path)
        return job.model_dump()

    @app.post("/api/jobs/url")
    async def create_url_job(req: UrlJobRequest) -> dict:
        try:
            cleaned_url = validate_video_url(req.url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job = manager.create_job(source_type="url", source_name=cleaned_url, options=req.options)
        executor.submit(run_dub_pipeline, manager, job.job_id, req.options, source_url=cleaned_url)
        return job.model_dump()

    @app.get("/api/jobs")
    async def list_jobs() -> list[dict]:
        return [j.model_dump() for j in manager.list_jobs()]

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict:
        job = manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình này.")
        return job.model_dump()

    @app.delete("/api/jobs/{job_id}")
    async def delete_job(job_id: str) -> dict:
        try:
            deleted = manager.try_delete_job(job_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình này.")
        return {"deleted": True, "job_id": job_id}

    @app.post("/api/jobs/{job_id}/redub")
    async def redub_job(job_id: str, req: RedubRequest) -> dict:
        job = manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình này.")
        if job.status not in {"completed", "failed"}:
            raise HTTPException(status_code=409, detail="Tiến trình đang chạy, vui lòng đợi hoàn tất.")
        if not job.segments:
            raise HTTPException(status_code=400, detail="Tiến trình chưa có câu thoại nào để tạo lại giọng đọc.")

        edits_by_idx = {item.index: item for item in req.segments}
        updated_segments = []
        for seg in job.segments:
            edit = edits_by_idx.get(seg.index)
            if edit:
                new_start = seg.start if edit.start is None else max(0.0, float(edit.start))
                new_end = seg.end if edit.end is None else max(new_start + 0.1, float(edit.end))
                updated_segments.append(
                    seg.model_copy(
                        update={
                            "text_vi": edit.text_vi.strip(),
                            "start": round(new_start, 3),
                            "end": round(new_end, 3),
                        }
                    )
                )
            else:
                updated_segments.append(seg)

        new_opts_data = job.options.model_dump()
        if req.voice is not None:
            new_opts_data["voice"] = req.voice
        if req.original_audio_volume is not None:
            new_opts_data["original_audio_volume"] = req.original_audio_volume
        if req.duck_original_audio is not None:
            new_opts_data["duck_original_audio"] = req.duck_original_audio
        if req.time_sync is not None:
            new_opts_data["time_sync"] = req.time_sync
        if req.max_speed is not None:
            new_opts_data["max_speed"] = req.max_speed
        if req.burn_subtitles is not None:
            new_opts_data["burn_subtitles"] = req.burn_subtitles

        try:
            new_options = DubOptions.model_validate(new_opts_data)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Cài đặt không hợp lệ: {exc}") from exc

        try:
            updated = manager.try_start_redub(
                job_id,
                segments=updated_segments,
                options=new_options,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình này.") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        executor.submit(run_redub_pipeline, manager, job_id, updated_segments, new_options)
        return updated.model_dump()

    @app.get("/api/jobs/{job_id}/files/{artifact_key}")
    async def get_job_file(job_id: str, artifact_key: str, download: bool = False) -> FileResponse:
        job = manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình này.")

        jdir = manager.job_dir(job_id)
        if artifact_key == "source":
            matches = [p for p in sorted(jdir.glob("source.*")) if p.is_file() and not p.name.endswith(".part")]
            if not matches:
                raise HTTPException(status_code=404, detail="Không tìm thấy tệp gốc.")
            target = matches[0]
            out_name = job.source_name
        else:
            filename = job.outputs.get(artifact_key)
            if not filename:
                raise HTTPException(status_code=404, detail=f"Không tìm thấy tệp '{artifact_key}'.")
            target = (jdir / filename).resolve()
            # Prevent path traversal
            if jdir.resolve() not in target.parents or not target.exists():
                raise HTTPException(status_code=404, detail="Tệp không tồn tại.")
            stem = _extract_download_stem(job.source_name, fallback=f"vidub_{job_id}")
            ext = target.suffix
            suffix_map = {
                "media": "_vi_dubbed",
                "audio_vi": "_vi_audio",
                "srt_vi": "_vi",
                "srt_en": "_en",
            }
            out_name = f"{stem}{suffix_map.get(artifact_key, '')}{ext}"

        media_type, _ = mimetypes.guess_type(str(target))
        if target.suffix.lower() == ".srt":
            media_type = "text/plain; charset=utf-8"

        headers = {}
        if download:
            safe_dl = _sanitize_filename(out_name)
            ascii_dl = safe_dl.encode("ascii", "ignore").decode("ascii").strip(" ._") or f"vidub_{job_id}{target.suffix}"
            utf8_dl = quote(safe_dl)
            headers["Content-Disposition"] = f"attachment; filename=\"{ascii_dl}\"; filename*=UTF-8''{utf8_dl}"

        return FileResponse(target, media_type=media_type or "application/octet-stream", headers=headers)

    return app


app = create_app()
