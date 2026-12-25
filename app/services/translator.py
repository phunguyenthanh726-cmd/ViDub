from __future__ import annotations

import json
import re
import time
from typing import Callable, Optional
from urllib.parse import urlparse

import httpx

from app.config import DEFAULT_LLM_API_KEY, DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL
from app.models import Segment


_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _normalize_single_line(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()


def _split_long_text(text: str, max_chars: int = 450) -> list[str]:
    """Split a long sentence into <= max_chars pieces on word boundaries."""
    cleaned = _normalize_single_line(text)
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    parts: list[str] = []
    words = cleaned.split(" ")
    current: list[str] = []
    cur_len = 0
    for word in words:
        add_len = len(word) + (1 if current else 0)
        if current and cur_len + add_len > max_chars:
            parts.append(" ".join(current))
            current = [word]
            cur_len = len(word)
        else:
            current.append(word)
            cur_len += add_len
    if current:
        parts.append(" ".join(current))
    return parts


_MYMEMORY_ERROR_MARKERS = (
    "MYMEMORY WARNING",
    "QUERY LENGTH LIMIT EXCEEDED",
    "PLEASE SELECT TWO DISTINCT LANGUAGES",
    "INVALID TARGET LANGUAGE",
)


def _translate_gtx_single(text: str, retries: int = 2) -> str:
    """Fallback free translator using Google's lightweight JSON endpoint."""
    cleaned = _normalize_single_line(text)
    if not cleaned:
        return ""
    last_err: Optional[Exception] = None
    with httpx.Client(timeout=20.0) as client:
        for attempt in range(retries):
            try:
                resp = client.get(
                    "https://translate.googleapis.com/translate_a/single",
                    params={"client": "gtx", "sl": "en", "tl": "vi", "dt": "t", "q": cleaned},
                )
                if resp.status_code == 429:
                    raise RuntimeError("Google GTX đang giới hạn tần suất (429).")
                resp.raise_for_status()
                payload = resp.json()
                if isinstance(payload, list) and payload and isinstance(payload[0], list):
                    joined = "".join(
                        str(chunk[0]) for chunk in payload[0] if isinstance(chunk, list) and chunk and chunk[0]
                    )
                    if joined.strip():
                        return _normalize_single_line(joined)
                raise RuntimeError("Google GTX trả về định dạng không hợp lệ.")
            except Exception as exc:
                last_err = exc
                if attempt + 1 < retries:
                    time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Google GTX dịch thất bại: {last_err}") from last_err


def _translate_mymemory_single(text: str, retries: int = 3) -> str:
    from deep_translator import MyMemoryTranslator

    pieces = _split_long_text(text, max_chars=450)
    if not pieces:
        return ""

    translated_parts: list[str] = []
    for piece in pieces:
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                res = MyMemoryTranslator(source="en-US", target="vi-VN").translate(piece)
                normalized = _normalize_single_line(res or "")
                upper = normalized.upper()
                if any(marker in upper for marker in _MYMEMORY_ERROR_MARKERS):
                    raise RuntimeError(f"MyMemory báo lỗi/hết hạn mức miễn phí: {normalized[:120]}")
                translated_parts.append(normalized or piece)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if "MYMEMORY" in str(exc).upper() or "HẾT HẠN MỨC" in str(exc).upper():
                    break
                time.sleep(0.4 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(f"MyMemory dịch thất bại sau {retries} lần thử: {last_err}") from last_err

    return _normalize_single_line(" ".join(translated_parts))


def _translate_google_single(text: str, retries: int = 2) -> str:
    from deep_translator import GoogleTranslator

    cleaned = _normalize_single_line(text)
    if not cleaned:
        return ""

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            res = GoogleTranslator(source="en", target="vi").translate(cleaned)
            return _normalize_single_line(res or cleaned)
        except Exception as exc:
            last_err = exc
            if "too many requests" in str(exc).lower() or "429" in str(exc):
                break
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Google Translate lỗi: {last_err}") from last_err


def _translate_google_batch(texts: list[str], retries: int = 2) -> list[str]:
    """Translate a batch of single-line English segments via Google, guaranteeing exact 1-to-1 alignment."""
    from deep_translator import GoogleTranslator

    if not texts:
        return []
    if len(texts) == 1:
        return [_translate_google_single(texts[0], retries=retries)]

    cleaned = [_normalize_single_line(t) for t in texts]
    joined = "\n".join(cleaned)

    rate_limited = False
    for attempt in range(retries):
        try:
            translated_blob = GoogleTranslator(source="en", target="vi").translate(joined) or ""
            lines = [line.strip() for line in translated_blob.splitlines() if line.strip() != ""]
            if len(lines) == len(cleaned):
                return [_normalize_single_line(line) for line in lines]
            break  # Line count diverged; fall back to exact per-line translation
        except Exception as exc:
            if "too many requests" in str(exc).lower() or "429" in str(exc):
                rate_limited = True
                break
            if attempt + 1 < retries:
                time.sleep(0.4 * (attempt + 1))
            else:
                rate_limited = True

    if rate_limited:
        raise RuntimeError("Google Translate đang giới hạn tần suất (429).")

    return [_translate_google_single(t, retries=retries) for t in cleaned]


def _translate_free_batch(texts: list[str], prefer_mymemory: bool = False) -> tuple[list[str], bool]:
    """
    Translate a batch of English lines using free providers with automatic failover:
    1. Google Translate via deep_translator (fast batched)
    2. Automatic failover to MyMemoryTranslator (with quota-warning detection)
    3. Tertiary failover to Google GTX JSON endpoint if MyMemory fails or hits daily free quota.
    Returns (translated_lines, should_prefer_mymemory_next).
    """
    if not texts:
        return [], prefer_mymemory

    if not prefer_mymemory:
        try:
            return _translate_google_batch(texts), False
        except Exception:
            # Seamlessly fail over to MyMemory for this and remaining chunks
            prefer_mymemory = True

    try:
        results = [_translate_mymemory_single(t) for t in texts]
        return results, True
    except Exception as mm_err:
        try:
            results = [_translate_gtx_single(t) for t in texts]
            return results, True
        except Exception as gtx_err:
            raise RuntimeError(
                f"Các bộ dịch miễn phí đều không khả dụng (MyMemory: {mm_err}; Google GTX: {gtx_err}). "
                "Vui lòng thử lại sau hoặc chuyển sang chế độ dịch AI (LLM)."
            ) from gtx_err


def _chunk_by_char_limit(texts: list[str], max_chars: int = 3200, max_items: int = 25) -> list[list[int]]:
    chunks: list[list[int]] = []
    current: list[int] = []
    char_count = 0
    for idx, text in enumerate(texts):
        length = len(text) + 1
        if current and (char_count + length > max_chars or len(current) >= max_items):
            chunks.append(current)
            current = []
            char_count = 0
        current.append(idx)
        char_count += length
    if current:
        chunks.append(current)
    return chunks


def _translate_free(
    segments: list[Segment],
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> list[Segment]:
    texts = [_normalize_single_line(s.text_en) for s in segments]
    chunks = _chunk_by_char_limit(texts)
    translated_all = [""] * len(segments)

    done = 0
    use_mymemory = False
    for chunk_indices in chunks:
        batch_texts = [texts[i] for i in chunk_indices]
        batch_vi, use_mymemory = _translate_free_batch(batch_texts, prefer_mymemory=use_mymemory)
        for idx, vi_text in zip(chunk_indices, batch_vi):
            translated_all[idx] = vi_text
        done += len(chunk_indices)
        if progress_cb and segments:
            pct = int(min(99, (done / len(segments)) * 100))
            provider = "MyMemory" if use_mymemory else "Google"
            progress_cb(pct, f"Đang dịch miễn phí ({provider})... ({done}/{len(segments)} câu)")

    result: list[Segment] = []
    for seg, vi_text in zip(segments, translated_all):
        result.append(seg.model_copy(update={"text_vi": vi_text}))
    return result


def _is_local_llm_url(base_url: str) -> bool:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _extract_json_payload(raw_content: str) -> object:
    """Parse JSON from LLM output even when wrapped in prose or markdown code fences."""
    text = raw_content.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        text = _JSON_FENCE_RE.sub("", text).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text, idx)
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("Could not extract valid JSON from LLM response.")


def _parse_llm_json_mapping(raw_content: str, expected_ids: list[int]) -> dict[int, str]:
    data = _extract_json_payload(raw_content)

    mapping: dict[int, str] = {}
    if isinstance(data, dict) and "translations" in data and isinstance(data["translations"], list):
        data = data["translations"]

    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "id" in item and "vi" in item:
                try:
                    item_id = int(item["id"])
                except (ValueError, TypeError):
                    continue
                mapping[item_id] = _normalize_single_line(str(item["vi"]))
    elif isinstance(data, dict):
        for k, v in data.items():
            if str(k).isdigit():
                mapping[int(k)] = _normalize_single_line(str(v))

    missing = [eid for eid in expected_ids if eid not in mapping or not mapping[eid]]
    if missing:
        raise ValueError(f"LLM response missing translated IDs: {missing}")
    return mapping


def _build_chat_completions_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


_RECOMMENDED_MODEL_RE = re.compile(
    r"(?:update your code to use|please use|use)\s+(?:models/)?([A-Za-z0-9._-]+)",
    re.IGNORECASE,
)


def _extract_recommended_model_from_404(error_text: str, failed_model: str) -> Optional[str]:
    """Parse replacement model name from provider deprecation 404 errors (e.g., Google AI Studio)."""
    if not error_text:
        return None
    for match in _RECOMMENDED_MODEL_RE.finditer(error_text):
        candidate = match.group(1).strip().rstrip(".,;:")
        if (
            candidate
            and candidate.lower() != failed_model.lower()
            and not candidate.lower().startswith(("the", "a", "an", "http"))
        ):
            return candidate
    return None


def _translate_llm(
    segments: list[Segment],
    *,
    api_key: Optional[str],
    base_url: Optional[str],
    model: Optional[str],
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> list[Segment]:
    resolved_base = (base_url or DEFAULT_LLM_BASE_URL).strip().rstrip("/")
    resolved_model = (model or DEFAULT_LLM_MODEL).strip()
    resolved_key = (api_key or DEFAULT_LLM_API_KEY).strip()

    if not resolved_key and not _is_local_llm_url(resolved_base):
        raise ValueError(
            "Chế độ dịch AI (LLM) yêu cầu API Key (hoặc dùng Ollama local tại http://localhost:11434/v1). "
            "Hãy nhập API Key hoặc chuyển sang chế độ 'Miễn phí'."
        )

    endpoint = _build_chat_completions_url(resolved_base)
    headers = {"Content-Type": "application/json"}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    system_prompt = (
        "Bạn là biên dịch viên thuyết minh video chuyên nghiệp từ tiếng Anh sang tiếng Việt. "
        "Hãy dịch các câu thoại theo văn nói tự nhiên, mượt mà, súc tích để khi đọc thuyết minh dễ khớp thời lượng gốc. "
        "Giữ nguyên ngữ cảnh giữa các câu liên tiếp. "
        'CHỈ trả về JSON hợp lệ dạng: {"translations": [{"id": 0, "vi": "..."}, ...]}. '
        "Không giải thích thêm, không bỏ sót bất kỳ id nào."
    )

    chunk_size = 20
    translated_map: dict[int, str] = {}

    with httpx.Client(timeout=90.0) as client:
        for start_idx in range(0, len(segments), chunk_size):
            batch = segments[start_idx : start_idx + chunk_size]
            payload_items = [
                {
                    "id": seg.index,
                    "duration_sec": round(max(0.1, seg.end - seg.start), 2),
                    "en": _normalize_single_line(seg.text_en),
                }
                for seg in batch
            ]
            body = {
                "model": resolved_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(payload_items, ensure_ascii=False)},
                ],
            }

            resp: Optional[httpx.Response] = None
            last_exc: Optional[Exception] = None
            retried_deprecated_model = False
            for attempt in range(3):
                try:
                    resp = client.post(endpoint, headers=headers, json=body)
                    if resp.status_code == 404 and not retried_deprecated_model:
                        replacement = _extract_recommended_model_from_404(resp.text, resolved_model)
                        if replacement:
                            resolved_model = replacement
                            body["model"] = resolved_model
                            retried_deprecated_model = True
                            resp = client.post(endpoint, headers=headers, json=body)
                    if resp.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                        time.sleep(0.8 * (attempt + 1))
                        continue
                    break
                except httpx.HTTPError as exc:
                    last_exc = exc
                    if attempt < 2:
                        time.sleep(0.8 * (attempt + 1))
                    else:
                        raise RuntimeError(f"Không thể kết nối API dịch AI ({endpoint}): {exc}") from exc

            if resp is None:
                raise RuntimeError(f"Không nhận được phản hồi từ API dịch AI: {last_exc}")
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Lỗi API dịch AI ({resp.status_code}): {resp.text[:300]}"
                )

            try:
                resp_json = resp.json()
                choices = resp_json.get("choices") if isinstance(resp_json, dict) else None
                content = choices[0]["message"]["content"] if choices else ""
            except Exception as exc:
                raise RuntimeError(f"API dịch AI trả về phản hồi không đúng chuẩn OpenAI: {resp.text[:250]}") from exc

            expected_ids = [seg.index for seg in batch]
            try:
                batch_map = _parse_llm_json_mapping(str(content or ""), expected_ids)
                translated_map.update(batch_map)
            except Exception:
                fallback, _ = _translate_free_batch([seg.text_en for seg in batch])
                for seg, vi in zip(batch, fallback):
                    translated_map[seg.index] = vi

            if progress_cb:
                done = min(len(segments), start_idx + len(batch))
                pct = int(min(99, (done / len(segments)) * 100))
                progress_cb(pct, f"Đang dịch AI ({resolved_model})... ({done}/{len(segments)} câu)")

    return [
        seg.model_copy(update={"text_vi": translated_map.get(seg.index, seg.text_en)})
        for seg in segments
    ]


def translate_segments(
    segments: list[Segment],
    *,
    mode: str = "free",
    llm_api_key: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    llm_model: Optional[str] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> list[Segment]:
    """Translate English segments to Vietnamese using free providers (Google + MyMemory failover) or OpenAI-compatible LLM."""
    if not segments:
        return []

    if mode == "llm":
        translated = _translate_llm(
            segments,
            api_key=llm_api_key,
            base_url=llm_base_url,
            model=llm_model,
            progress_cb=progress_cb,
        )
    else:
        translated = _translate_free(segments, progress_cb=progress_cb)

    if progress_cb:
        progress_cb(100, f"Đã dịch xong {len(translated)} câu sang tiếng Việt.")
    return translated


_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:um|uh|er|ah|hmm|you know|i mean|like)\s*[,.\-—]+\s*)+",
    re.IGNORECASE,
)


def _strip_english_fillers(text: str) -> str:
    """Gently strip standalone spoken filler starters without ever emptying a sentence."""
    cleaned = _normalize_single_line(text)
    if not cleaned:
        return ""
    stripped = _LEADING_FILLER_RE.sub("", cleaned).strip()
    return stripped if stripped else cleaned


def translate_streaming_window(
    segments: list[Segment],
    *,
    mode: str = "free",
    video_title: str = "",
    video_topic: str = "",
    previous_context: Optional[list[tuple[str, str]]] = None,
    llm_api_key: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> list[Segment]:
    """
    Context-aware, duration-budgeted translation optimized for live streaming dubbing.
    Passes video title/topic + rolling previous (en, vi) pairs + per-segment target word budget
    so Vietnamese narration stays natural, idiom-aware, and easy to tempo-lock.
    """
    if not segments:
        return []

    cleaned_texts = [_strip_english_fillers(s.text_en) for s in segments]

    if mode != "llm":
        chunks = _chunk_by_char_limit(cleaned_texts)
        translated_all = [""] * len(segments)
        use_mymemory = False
        for chunk_indices in chunks:
            batch_texts = [cleaned_texts[i] for i in chunk_indices]
            batch_vi, use_mymemory = _translate_free_batch(batch_texts, prefer_mymemory=use_mymemory)
            for idx, vi_text in zip(chunk_indices, batch_vi):
                translated_all[idx] = vi_text
        return [
            seg.model_copy(update={"text_vi": vi_text})
            for seg, vi_text in zip(segments, translated_all)
        ]

    if len(segments) > 20:
        out_all: list[Segment] = []
        rolling = list(previous_context or [])
        for start_i in range(0, len(segments), 15):
            sub_batch = segments[start_i : start_i + 15]
            sub_out = translate_streaming_window(
                sub_batch,
                mode="llm",
                video_title=video_title,
                video_topic=video_topic,
                previous_context=rolling[-3:],
                llm_api_key=llm_api_key,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
            )
            out_all.extend(sub_out)
            rolling.extend((s.text_en, s.text_vi) for s in sub_out if s.text_vi.strip())
        return out_all

    resolved_base = (llm_base_url or DEFAULT_LLM_BASE_URL).strip().rstrip("/")
    resolved_model = (llm_model or DEFAULT_LLM_MODEL).strip()
    resolved_key = (llm_api_key or DEFAULT_LLM_API_KEY).strip()

    if not resolved_key and not _is_local_llm_url(resolved_base):
        raise ValueError(
            "Chế độ dịch AI (LLM) yêu cầu API Key (hoặc dùng Ollama local tại http://localhost:11434/v1). "
            "Hãy nhập API Key hoặc chuyển sang chế độ 'Miễn phí'."
        )

    endpoint = _build_chat_completions_url(resolved_base)
    headers = {"Content-Type": "application/json"}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    topic_lines: list[str] = []
    if video_title.strip():
        topic_lines.append(f"Tiêu đề video: {video_title.strip()}")
    if video_topic.strip():
        snippet = _normalize_single_line(video_topic)[:260]
        if snippet:
            topic_lines.append(f"Chủ đề / mô tả: {snippet}")
    topic_block = "\n".join(topic_lines)

    context_items = [
        {"en": _normalize_single_line(en), "vi": _normalize_single_line(vi)}
        for en, vi in (previous_context or [])[-3:]
        if en.strip() and vi.strip()
    ]

    system_prompt = (
        "Bạn là biên dịch viên thuyết minh trực tiếp (live dubbing) chuyên nghiệp từ tiếng Anh sang tiếng Việt.\n"
        "Yêu cầu bắt buộc:\n"
        "1. Dịch theo văn nói tiếng Việt tự nhiên, mạch lạc, đúng ngữ cảnh chủ đề video.\n"
        "2. Dịch thoát ý thành ngữ/idiom (tuyệt đối không dịch nghĩa đen máy móc kiểu auto-sub YouTube).\n"
        "3. Tự lược bỏ từ đệm thừa (um, uh, like, you know) và sửa lỗi chính tả/đồng âm do nhận diện giọng nói nếu ngữ cảnh rõ ràng.\n"
        "4. Giữ nguyên tên riêng, thương hiệu, thuật ngữ kỹ thuật phổ biến.\n"
        "5. Giữ nhất quán đại từ xưng hô với các câu đã dịch trước đó (nếu có).\n"
        "6. Cô đọng câu vừa với ngân sách `target_max_words` của từng câu để giọng đọc khớp thời lượng gốc mà không phải tua nhanh.\n"
        '7. CHỈ trả về JSON hợp lệ dạng: {"translations": [{"id": 0, "vi": "..."}, ...]}. '
        "Không giải thích thêm, không bỏ sót bất kỳ id nào."
    )

    unique_indices = len({seg.index for seg in segments}) == len(segments)
    item_ids = [seg.index if unique_indices else i for i, seg in enumerate(segments)]

    payload_items = []
    for item_id, seg, cleaned_en in zip(item_ids, segments, cleaned_texts):
        dur = round(max(0.15, seg.end - seg.start), 2)
        payload_items.append(
            {
                "id": item_id,
                "duration_sec": dur,
                "target_max_words": max(4, int(round(dur * 3.8))),
                "en": cleaned_en,
            }
        )

    user_payload: dict[str, object] = {"items": payload_items}
    if topic_block:
        user_payload["video_info"] = topic_block
    if context_items:
        user_payload["previous_context_read_only"] = context_items

    body = {
        "model": resolved_model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
    }

    resp: Optional[httpx.Response] = None
    last_exc: Optional[Exception] = None
    retried_deprecated_model = False
    with httpx.Client(timeout=45.0) as client:
        for attempt in range(3):
            try:
                resp = client.post(endpoint, headers=headers, json=body)
                if resp.status_code == 404 and not retried_deprecated_model:
                    replacement = _extract_recommended_model_from_404(resp.text, resolved_model)
                    if replacement:
                        resolved_model = replacement
                        body["model"] = resolved_model
                        retried_deprecated_model = True
                        resp = client.post(endpoint, headers=headers, json=body)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                break
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.6 * (attempt + 1))
                else:
                    raise RuntimeError(f"Không thể kết nối API dịch AI ({endpoint}): {exc}") from exc

    if resp is None:
        raise RuntimeError(f"Không nhận được phản hồi từ API dịch AI: {last_exc}")
    if resp.status_code >= 400:
        raise RuntimeError(f"Lỗi API dịch AI ({resp.status_code}): {resp.text[:300]}")

    try:
        resp_json = resp.json()
        choices = resp_json.get("choices") if isinstance(resp_json, dict) else None
        content = choices[0]["message"]["content"] if choices else ""
    except Exception as exc:
        raise RuntimeError(f"API dịch AI trả về phản hồi không đúng chuẩn OpenAI: {resp.text[:250]}") from exc

    expected_ids = list(item_ids)
    try:
        batch_map = _parse_llm_json_mapping(str(content or ""), expected_ids)
    except Exception:
        fallback, _ = _translate_free_batch(cleaned_texts)
        batch_map = {item_id: vi for item_id, vi in zip(item_ids, fallback)}

    return [
        seg.model_copy(update={"text_vi": batch_map.get(item_id, cleaned_en)})
        for item_id, seg, cleaned_en in zip(item_ids, segments, cleaned_texts)
    ]
