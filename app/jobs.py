from __future__ import annotations

import json
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import JOBS_DIR, ensure_workspace_dirs
from app.models import DubOptions, JobState, JobStatus, Segment


_UNSET: Any = object()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobManager:
    """Thread-safe job store with JSON persistence on disk."""

    def __init__(self, jobs_root: Optional[Path] = None) -> None:
        ensure_workspace_dirs()
        self.jobs_root = jobs_root or JOBS_DIR
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._jobs: dict[str, JobState] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        for state_file in sorted(self.jobs_root.glob("*/state.json")):
            try:
                data = json.loads(state_file.read_text(encoding="utf-8"))
                job = JobState.model_validate(data)
                # Mark jobs interrupted by server restart as failed cleanly
                if job.status not in {"completed", "failed"}:
                    job.status = "failed"
                    job.error = "Tiến trình bị gián đoạn do máy chủ khởi động lại."
                    job.stage_message = "Đã dừng đột ngột."
                    self._persist(job)
                self._jobs[job.job_id] = job
            except Exception:
                continue

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_root / job_id

    def _persist(self, job: JobState) -> None:
        jdir = self.job_dir(job.job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        safe_job = job.model_copy(update={"options": job.options.safe_copy()})
        state_file = jdir / "state.json"
        tmp_file = jdir / "state.json.tmp"
        tmp_file.write_text(safe_job.model_dump_json(indent=2), encoding="utf-8")
        tmp_file.replace(state_file)

    def create_job(
        self,
        *,
        source_type: str,
        source_name: str,
        options: DubOptions,
    ) -> JobState:
        now = _utc_now_iso()
        job_id = uuid.uuid4().hex[:12]
        job = JobState(
            job_id=job_id,
            status="queued",
            progress=0,
            stage_message="Đã tiếp nhận yêu cầu...",
            source_type=source_type,  # type: ignore[arg-type]
            source_name=source_name,
            options=options.safe_copy(),
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._persist(job)
        return job

    def get_job(self, job_id: str) -> Optional[JobState]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def list_jobs(self) -> list[JobState]:
        with self._lock:
            items = [j.model_copy(deep=True) for j in self._jobs.values()]
        items.sort(key=lambda j: j.created_at, reverse=True)
        return items

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[JobStatus] = None,
        progress: Optional[int] = None,
        stage_message: Optional[str] = None,
        source_name: Optional[str] = None,
        duration: Optional[float] = None,
        has_video: Optional[bool] = None,
        has_original_audio: Optional[bool] = None,
        options: Optional[DubOptions] = None,
        segments: Optional[list[Segment]] = None,
        error: Any = _UNSET,
        outputs: Optional[dict[str, str]] = None,
    ) -> JobState:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Job '{job_id}' not found")
            if status is not None:
                job.status = status
            if progress is not None:
                job.progress = max(0, min(100, int(progress)))
            if stage_message is not None:
                job.stage_message = stage_message
            if source_name is not None:
                job.source_name = source_name
            if duration is not None:
                job.duration = duration
            if has_video is not None:
                job.has_video = has_video
            if has_original_audio is not None:
                job.has_original_audio = has_original_audio
            if options is not None:
                job.options = options.safe_copy()
            if segments is not None:
                job.segments = segments
            if error is not _UNSET:
                job.error = error
            if outputs is not None:
                job.outputs = outputs
            job.updated_at = _utc_now_iso()
            self._persist(job)
            return job.model_copy(deep=True)

    def try_start_redub(
        self,
        job_id: str,
        *,
        segments: list[Segment],
        options: DubOptions,
    ) -> JobState:
        """Atomically verify the job is idle and transition it to queued for Re-dub."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Job '{job_id}' not found")
            if job.status not in {"completed", "failed"}:
                raise RuntimeError("Tiến trình đang chạy, vui lòng đợi hoàn tất.")
            if not job.segments:
                raise ValueError("Tiến trình chưa có câu thoại nào để tạo lại giọng đọc.")
            job.status = "queued"
            job.progress = 5
            job.stage_message = "Đang chuẩn bị tạo lại bản thuyết minh..."
            job.options = options.safe_copy()
            job.segments = segments
            job.error = None
            job.updated_at = _utc_now_iso()
            self._persist(job)
            return job.model_copy(deep=True)

    def try_delete_job(self, job_id: str) -> bool:
        """Atomically check that the job is not running and delete it."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job.status not in {"completed", "failed"}:
                raise RuntimeError("Không thể xóa tiến trình đang chạy.")
            del self._jobs[job_id]
        jdir = self.job_dir(job_id)
        if jdir.exists():
            shutil.rmtree(jdir, ignore_errors=True)
        return True

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            if job_id not in self._jobs:
                return False
            del self._jobs[job_id]
        jdir = self.job_dir(job_id)
        if jdir.exists():
            shutil.rmtree(jdir, ignore_errors=True)
        return True
