from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def test_api_root_and_config(tmp_path: Path) -> None:
    app = create_app(jobs_root=tmp_path / "jobs")
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "ViDub" in r_root.text

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg = r_cfg.json()
    voice_ids = {v["id"] for v in cfg["voices"]}
    assert "vi-VN-HoaiMyNeural" in voice_ids
    assert "vi-VN-NamMinhNeural" in voice_ids
    assert ".mp4" in cfg["allowed_extensions"]


def test_api_upload_and_url_validation(tmp_path: Path) -> None:
    app = create_app(jobs_root=tmp_path / "jobs")
    client = TestClient(app)

    # Unsupported extension
    r_bad_ext = client.post(
        "/api/jobs/upload",
        files={"file": ("malware.exe", b"1234", "application/octet-stream")},
    )
    assert r_bad_ext.status_code == 400

    # Empty file
    r_empty = client.post(
        "/api/jobs/upload",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert r_empty.status_code == 400

    # Invalid voice option
    r_bad_voice = client.post(
        "/api/jobs/upload",
        files={"file": ("clip.mp4", b"fakebytes", "video/mp4")},
        data={"options_json": json.dumps({"voice": "invalid-voice"})},
    )
    assert r_bad_voice.status_code == 422

    # Invalid URL schemes
    r_file_url = client.post("/api/jobs/url", json={"url": "file:///C:/Windows/win.ini"})
    assert r_file_url.status_code == 400

    r_bad_url = client.post("/api/jobs/url", json={"url": "not-a-valid-url"})
    assert r_bad_url.status_code == 400

    # Missing job
    assert client.get("/api/jobs/doesnotexist").status_code == 404


def test_api_never_persists_llm_api_key_and_handles_unicode_download(tmp_path: Path) -> None:
    app = create_app(jobs_root=tmp_path / "jobs")
    manager = app.state.job_manager
    client = TestClient(app)

    from app.models import DubOptions

    opts = DubOptions(
        voice="vi-VN-HoaiMyNeural",
        translator="llm",
        llm_api_key="sk-super-secret-key-12345",
        llm_model="gpt-4o-mini",
    )
    job = manager.create_job(source_type="upload", source_name="Hướng dẫn tiếng Anh.mp4", options=opts)

    # Check persisted state.json has zero trace of the secret key
    state_text = (manager.job_dir(job.job_id) / "state.json").read_text(encoding="utf-8")
    assert "sk-super-secret-key-12345" not in state_text

    # Check API response also strips secret key
    resp = client.get(f"/api/jobs/{job.job_id}")
    assert resp.status_code == 200
    assert "sk-super-secret-key-12345" not in resp.text

    # Create a dummy output file and verify Unicode Content-Disposition header works without UnicodeEncodeError
    out_file = manager.job_dir(job.job_id) / "subtitles_vi.srt"
    out_file.write_text("1\n00:00:00,000 --> 00:00:01,000\nXin chào\n", encoding="utf-8")
    manager.update_job(job.job_id, status="completed", outputs={"srt_vi": "subtitles_vi.srt"})

    dl = client.get(f"/api/jobs/{job.job_id}/files/srt_vi?download=true")
    assert dl.status_code == 200
    assert "filename*=UTF-8''" in dl.headers.get("content-disposition", "")
    assert "Xin chào" in dl.text


def test_job_error_clears_on_redub_and_preserves_dots_in_url_title_and_blocks_concurrent_redub(
    tmp_path: Path,
) -> None:
    from app.models import DubOptions, Segment

    app = create_app(jobs_root=tmp_path / "jobs")
    manager = app.state.job_manager
    client = TestClient(app)

    # 1. URL title with version number containing dots ("Learn Python v3.13") must NOT strip ".13"
    job = manager.create_job(source_type="url", source_name="Learn Python v3.13", options=DubOptions())
    out_file = manager.job_dir(job.job_id) / "dubbed_output.mp4"
    out_file.write_bytes(b"fake-mp4")
    manager.update_job(
        job.job_id,
        status="failed",
        error="Previous transient failure",
        segments=[Segment(index=0, start=0.0, end=1.5, text_en="Hello", text_vi="Xin chào")],
        outputs={"media": "dubbed_output.mp4"},
    )
    assert manager.get_job(job.job_id).error == "Previous transient failure"

    dl = client.get(f"/api/jobs/{job.job_id}/files/media?download=true")
    assert dl.status_code == 200
    assert "Learn Python v3.13_vi_dubbed.mp4" in dl.headers.get("content-disposition", "")

    # 2. update_job(error=None) MUST actually clear job.error (in memory & state.json)
    manager.update_job(job.job_id, status="completed", error=None)
    cleared = manager.get_job(job.job_id)
    assert cleared is not None and cleared.error is None
    persisted = json.loads((manager.job_dir(job.job_id) / "state.json").read_text(encoding="utf-8"))
    assert persisted["error"] is None

    # 3. Atomic try_start_redub transitions status and blocks concurrent redub & delete with 409
    manager.try_start_redub(
        job.job_id,
        segments=cleared.segments,
        options=cleared.options,
    )
    r_dup_redub = client.post(
        f"/api/jobs/{job.job_id}/redub",
        json={"segments": [{"index": 0, "text_vi": "Sửa lại"}]},
    )
    assert r_dup_redub.status_code == 409

    r_del_running = client.delete(f"/api/jobs/{job.job_id}")
    assert r_del_running.status_code == 409
