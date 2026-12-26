from __future__ import annotations

import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
WORKSPACE_DIR = PROJECT_ROOT / "workspace"
JOBS_DIR = WORKSPACE_DIR / "jobs"
PREVIEW_CACHE_DIR = WORKSPACE_DIR / "voice_previews"
LIVE_CACHE_DIR = WORKSPACE_DIR / "live_cache"


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(PROJECT_ROOT / ".env")

HOST: str = os.environ.get("VIDUB_HOST", "127.0.0.1")
PORT: int = int(os.environ.get("VIDUB_PORT", "8000"))

DEFAULT_WHISPER_MODEL: str = os.environ.get("VIDUB_DEFAULT_WHISPER_MODEL", "base")
WHISPER_DEVICE: str = os.environ.get("VIDUB_WHISPER_DEVICE", "auto")
WHISPER_COMPUTE_TYPE: str = os.environ.get("VIDUB_WHISPER_COMPUTE_TYPE", "int8")

DEFAULT_LLM_API_KEY: str = os.environ.get("VIDUB_LLM_API_KEY", "")
DEFAULT_LLM_BASE_URL: str = os.environ.get("VIDUB_LLM_BASE_URL", "https://api.openai.com/v1")
DEFAULT_LLM_MODEL: str = os.environ.get("VIDUB_LLM_MODEL", "gpt-4o-mini")

DEFAULT_GROQ_API_KEY: str = os.environ.get("VIDUB_GROQ_API_KEY", "")
GROQ_WHISPER_MODEL: str = os.environ.get("VIDUB_GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")

LLM_PRESETS: list[dict[str, str]] = [
    {
        "id": "gemini",
        "name": "Gemini 3.5 Flash-Lite (Miễn phí Google AI Studio — Khuyên dùng)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-3.5-flash-lite",
        "requires_key": "true",
    },
    {
        "id": "groq",
        "name": "Groq Llama 3.3 70B (Siêu tốc ~0.4s — Miễn phí)",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "requires_key": "true",
    },
    {
        "id": "openai",
        "name": "OpenAI GPT-4o Mini",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "requires_key": "true",
    },
    {
        "id": "ollama",
        "name": "Ollama Local (100% Offline, không cần Key)",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5:7b",
        "requires_key": "false",
    },
]

MAX_UPLOAD_BYTES: int = 1500 * 1024 * 1024  # 1.5 GB

ALLOWED_MEDIA_EXTENSIONS: set[str] = {
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
    ".m4v",
    ".flv",
    ".wmv",
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
}

AUDIO_ONLY_EXTENSIONS: set[str] = {".mp3", ".wav", ".m4a", ".ogg"}

VIETNAMESE_VOICES: list[dict[str, Any]] = [
    {
        "id": "vi-VN-HoaiMyNeural",
        "name": "Hoài Mỹ",
        "gender": "Nữ",
        "description": "Giọng nữ tự nhiên, truyền cảm — phù hợp thuyết minh phim, vlog, giáo dục",
        "sample_text": "Xin chào! Đây là giọng đọc tiếng Việt Hoài Mỹ. Tôi sẽ tự động căn chỉnh tốc độ để khớp từng câu trong video của bạn.",
    },
    {
        "id": "vi-VN-NamMinhNeural",
        "name": "Nam Minh",
        "gender": "Nam",
        "description": "Giọng nam trầm ấm, rõ ràng — phù hợp tin tức, công nghệ, tài liệu",
        "sample_text": "Xin chào! Đây là giọng đọc tiếng Việt Nam Minh. Hệ thống sẽ dịch và đồng bộ thời gian từng câu một cách tự nhiên nhất.",
    },
]

VOICE_IDS: set[str] = {v["id"] for v in VIETNAMESE_VOICES}

WHISPER_MODELS: list[dict[str, str]] = [
    {"id": "tiny", "label": "Tiny (Rất nhanh, độ chính xác cơ bản)"},
    {"id": "base", "label": "Base (Cân bằng tốc độ & chất lượng — Khuyên dùng trên CPU)"},
    {"id": "small", "label": "Small (Chính xác hơn, chậm hơn một chút)"},
    {"id": "medium", "label": "Medium (Độ chính xác cao, cần CPU mạnh hoặc GPU)"},
]


def ensure_workspace_dirs() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
