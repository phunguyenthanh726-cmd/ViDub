from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

from app.config import VOICE_IDS


JobStatus = Literal[
    "queued",
    "downloading",
    "extracting",
    "transcribing",
    "translating",
    "synthesizing",
    "syncing",
    "muxing",
    "completed",
    "failed",
]


class DubOptions(BaseModel):
    voice: str = Field(default="vi-VN-HoaiMyNeural")
    whisper_model: Literal["tiny", "base", "small", "medium"] = "base"
    translator: Literal["free", "llm"] = "free"
    llm_api_key: Optional[str] = Field(default=None, exclude=True)
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    original_audio_volume: float = Field(default=0.15, ge=0.0, le=1.0)
    duck_original_audio: bool = True
    time_sync: bool = True
    max_speed: float = Field(default=1.75, ge=1.0, le=2.5)
    burn_subtitles: bool = False
    source_language: str = "en"

    @field_validator("voice")
    @classmethod
    def validate_voice(cls, value: str) -> str:
        if value not in VOICE_IDS:
            raise ValueError(f"Unsupported voice '{value}'. Allowed: {sorted(VOICE_IDS)}")
        return value

    def safe_copy(self) -> "DubOptions":
        """Return a copy without any secret API key."""
        return self.model_copy(update={"llm_api_key": None})


class Segment(BaseModel):
    index: int
    start: float
    end: float
    text_en: str
    text_vi: str = ""
    synced_start: Optional[float] = None
    synced_end: Optional[float] = None
    speed_ratio: float = 1.0
    tts_raw_duration: Optional[float] = None
    overflow_ms: int = 0


class JobState(BaseModel):
    job_id: str
    status: JobStatus = "queued"
    progress: int = Field(default=0, ge=0, le=100)
    stage_message: str = "Đang chờ xử lý..."
    source_type: Literal["upload", "url"]
    source_name: str
    duration: float = 0.0
    has_video: bool = True
    has_original_audio: bool = True
    options: DubOptions = Field(default_factory=DubOptions)
    segments: list[Segment] = Field(default_factory=list)
    error: Optional[str] = None
    created_at: str
    updated_at: str
    outputs: dict[str, str] = Field(default_factory=dict)


class UrlJobRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    options: DubOptions = Field(default_factory=DubOptions)


class SegmentEditItem(BaseModel):
    index: int
    text_vi: str
    start: Optional[float] = None
    end: Optional[float] = None


class RedubRequest(BaseModel):
    segments: list[SegmentEditItem]
    voice: Optional[str] = None
    original_audio_volume: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    duck_original_audio: Optional[bool] = None
    time_sync: Optional[bool] = None
    max_speed: Optional[float] = Field(default=None, ge=1.0, le=2.5)
    burn_subtitles: Optional[bool] = None


class VoicePreviewRequest(BaseModel):
    voice: str = "vi-VN-HoaiMyNeural"
    text: Optional[str] = None
    rate: str = "+0%"

    @field_validator("voice")
    @classmethod
    def validate_voice(cls, value: str) -> str:
        if value not in VOICE_IDS:
            raise ValueError(f"Unsupported voice '{value}'. Allowed: {sorted(VOICE_IDS)}")
        return value


# ---- ViDub Live (Direction A: Browser Streaming Dubbing) ----

LiveSourceMode = Literal["manual_subs_first", "whisper_only", "auto"]
LiveSourceKind = Literal["resolving", "manual_sub", "whisper_chunk"]
LiveSessionStatus = Literal["initializing", "buffering", "streaming", "ready", "error", "closed"]
LiveAsrProvider = Literal["auto", "groq", "local"]
LiveStage = Literal[
    "idle",
    "resolving",
    "extracting",
    "whisper",
    "translating",
    "tts",
    "waiting_lookahead",
    "ready",
    "error",
]


class GlossaryItem(BaseModel):
    source: str = ""
    target: str = ""


class LiveSessionCreateRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    start_time: float = Field(default=0.0, ge=0.0)
    voice: str = "vi-VN-HoaiMyNeural"
    source_mode: LiveSourceMode = "manual_subs_first"
    whisper_model: Literal["tiny", "base", "small", "medium"] = "base"
    translator: Literal["free", "llm"] = "free"
    llm_api_key: Optional[str] = Field(default=None, exclude=True)
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    max_speed: float = Field(default=1.35, ge=1.0, le=2.0)
    source_language: str = "en"
    title_hint: Optional[str] = None
    channel_hint: Optional[str] = None
    glossary: list[GlossaryItem] = Field(default_factory=list)
    auto_compress: bool = True
    multi_speaker: bool = False
    asr_provider: LiveAsrProvider = "auto"
    asr_api_key: Optional[str] = Field(default=None, exclude=True)
    full_video_mode: bool = False

    @field_validator("voice")
    @classmethod
    def validate_voice(cls, value: str) -> str:
        if value not in VOICE_IDS:
            raise ValueError(f"Unsupported voice '{value}'. Allowed: {sorted(VOICE_IDS)}")
        return value

    @field_validator("glossary", mode="before")
    @classmethod
    def normalize_glossary(cls, value: object) -> list[dict[str, str]]:
        if not value or not isinstance(value, list):
            return []
        cleaned: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in value:
            if isinstance(item, GlossaryItem):
                src = item.source.strip()
                tgt = item.target.strip()
            elif isinstance(item, dict):
                src = str(item.get("source") or "").strip()
                tgt = str(item.get("target") or "").strip()
            else:
                continue
            if not src:
                continue
            key = src.lower()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append({"source": src[:120], "target": (tgt or src)[:120]})
            if len(cleaned) >= 100:
                break
        return cleaned


class LiveSeekRequest(BaseModel):
    position: float = Field(..., ge=0.0)
    playback_rate: float = Field(default=1.0, ge=0.5, le=2.5)
    force_rebuffer: bool = False
    include_cues: bool = True


class LiveCue(BaseModel):
    cue_id: str
    seq: int
    start: float
    end: float
    text_en: str
    text_vi: str
    audio_ready: bool = False
    audio_duration: float = 0.0
    suggested_rate: float = 1.0
    source_kind: Literal["manual_sub", "whisper_chunk"] = "whisper_chunk"
    speaker: Optional[str] = None
    voice_used: Optional[str] = None
    pitch_used: str = "+0Hz"


class LiveAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    current_time: float = Field(default=0.0, ge=0.0)
    image_base64: Optional[str] = None
    voice: Optional[str] = None
    speak_answer: bool = True
    llm_api_key: Optional[str] = Field(default=None, exclude=True)
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Câu hỏi không được để trống.")
        return cleaned

    @field_validator("voice")
    @classmethod
    def validate_optional_voice(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not str(value).strip():
            return None
        cleaned = str(value).strip()
        if cleaned not in VOICE_IDS:
            raise ValueError(f"Unsupported voice '{cleaned}'. Allowed: {sorted(VOICE_IDS)}")
        return cleaned


class LiveAskResponse(BaseModel):
    answer_vi: str
    audio_base64: Optional[str] = None
    used_image: bool = False
    context_cues_used: int = 0


class LiveSummarizeRequest(BaseModel):
    up_to_time: Optional[float] = Field(default=None, ge=0.0)
    llm_api_key: Optional[str] = Field(default=None, exclude=True)
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None


class LiveSummaryItem(BaseModel):
    timestamp: float
    title: str
    summary: str


class LiveSummarizeResponse(BaseModel):
    overview: str
    chapters: list[LiveSummaryItem] = Field(default_factory=list)
    cues_covered: int = 0


class LiveSessionInfo(BaseModel):
    session_id: str
    url: str
    title: str
    duration: float = 0.0
    source_kind: LiveSourceKind = "resolving"
    status: LiveSessionStatus = "initializing"
    message: str = ""
    buffered_until: float = 0.0
    cues_ready: int = 0
    generation: int = 0
    error: Optional[str] = None
    translator_mode: str = "free"
    voice: str = "vi-VN-HoaiMyNeural"
    progress_pct: float = 0.0
    covered_ranges: list[list[float]] = Field(default_factory=list)
    stage: LiveStage = "idle"
    processing_speed_x: float = 0.0
    full_video_mode: bool = False
    active_chunk_start: float = 0.0
    active_chunk_end: float = 0.0
    asr_provider_used: str = "local"
