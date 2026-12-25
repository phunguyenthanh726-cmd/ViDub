# ViDub — Tool Thuyết Minh Video Tiếng Anh sang Tiếng Việt (Local Web App)

Ứng dụng web chạy hoàn toàn trên máy cá nhân giúp thuyết minh (dubbing) bất kỳ clip tiếng Anh nào sang tiếng Việt với giọng đọc tự nhiên và **tự động căn chỉnh thời gian từng câu (Adaptive Time-Sync)**.

## Tính năng chính

- **Giao diện Web App local**: Kéo-thả video/âm thanh trực tiếp (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`, `.mp3`, `.wav`...) hoặc dán đường dẫn video (YouTube, TikTok, Vimeo... qua `yt-dlp`).
- **Miễn phí / Hybrid chất lượng cao**:
  - **Nhận diện giọng nói (ASR)**: `faster-whisper` chạy local (CPU `int8` hoặc GPU CUDA tự động), kèm bộ lọc VAD hạn chế ảo giác trong đoạn nhạc nền.
  - **Dịch thuật EN → VI**: Mặc định miễn phí bằng Google Translate (`deep-translator`, không cần API Key); hỗ trợ chế độ **AI Hybrid** (OpenAI / Gemini / Groq / OpenRouter / Ollama chuẩn OpenAI API) để dịch văn nói tự nhiên hơn.
  - **Giọng đọc tiếng Việt tự nhiên**: Microsoft Edge-TTS Neural (`vi-VN-HoaiMyNeural` - Nữ & `vi-VN-NamMinhNeural` - Nam), hỗ trợ nút **Nghe thử** ngay trên trình duyệt.
- **Tự động căn chỉnh thời gian từng câu (Adaptive Time-Sync)**:
  - Tự động cắt khoảng lặng đầu/cuối của từng câu TTS.
  - Tự động mượn khoảng nghỉ tự nhiên trước câu kế tiếp trước khi tăng tốc.
  - Tự động nén tốc độ giữ nguyên cao độ giọng (kết hợp prosody gốc của Edge-TTS + FFmpeg `atempo`), tránh chồng lấn giữa các câu và lắp ráp trên trục thời gian PCM chuẩn từng mẫu (không trôi tiếng trên video dài).
- **Trộn âm thanh thông minh (Auto-Ducking)**: Giữ nhạc nền/hiệu ứng gốc ở mức tùy chỉnh (0%–100%) và tự động hạ nhỏ nhạc nền khi có giọng thuyết minh.
- **Xem trực tiếp, so sánh A/B, chỉnh sửa & Re-dub nhanh**:
  - Chuyển nhanh giữa bản Thuyết minh (VI) và bản Gốc (EN) ngay trên trình phát.
  - Chỉnh sửa bất kỳ câu dịch tiếng Việt nào rồi bấm **Tạo lại giọng đọc (Re-dub)** mà không cần chạy lại Whisper.
  - Tải về Video thuyết minh (`.mp4`), file giọng đọc (`.mp3`), phụ đề tiếng Việt (`.srt`) và tiếng Anh (`.srt`); tùy chọn gắn cứng phụ đề (burn-in).

## Chạy nhanh

### Cách 1: Double-click `run.bat`
Mở thư mục `ViDub` và chạy `run.bat` (hoặc chạy `.\run.ps1` trong PowerShell). Trình duyệt sẽ tự mở tại `http://127.0.0.1:8000`.

### Cách 2: Chạy bằng dòng lệnh
```powershell
cd "C:\Study Material\My Project\phunguyenthanh726-cmd\ViDub"
.\.venv\Scripts\python.exe -m app
```

Tùy chọn CLI:
```powershell
.\.venv\Scripts\python.exe -m app --host 127.0.0.1 --port 8080 --no-browser
```

## Cấu hình AI dịch nâng cao (Tùy chọn)
Sao chép `.env.example` thành `.env` (hoặc nhập trực tiếp trong giao diện Web mục **Bộ dịch Anh → Việt -> AI nâng cao**):
- Hỗ trợ mọi endpoint tương thích OpenAI Chat Completions (OpenAI, Gemini OpenAI-compatible, Groq, OpenRouter, hoặc Ollama local tại `http://localhost:11434/v1`).
- API Key không bao giờ được lưu xuống `workspace/jobs/*/state.json`.

## Chạy kiểm thử (Tests)
```powershell
.\.venv\Scripts\pytest.exe -v
```
