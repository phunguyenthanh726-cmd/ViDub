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

## Xem & Thuyết minh Trực tiếp trên YouTube (ViDub Live v3 Extension)

Không cần tải cả video hay chờ render lâu! Sau **~2–4 giây**, bạn có thể xem thẳng YouTube với giọng đọc tiếng Việt chạy song song:
- **Bỏ qua hoàn toàn Auto-Sub lỗi của YouTube**: chỉ dùng sub gốc do chính tác giả tải lên (`subtitles`); nếu không có sẽ tự stream **Audio-Only chunk** vào **Whisper local** kèm `initial_prompt` (tiêu đề/kênh/mô tả + từ điển thuật ngữ) và ghép nối gối đầu `2s`.
- **Khởi động siêu nhanh (Fast Bootstrap)**: đoạn đầu rút gọn xuống `9.5s`, cắt khoảng lặng MP3 1-pass FFmpeg, song song hóa TTS 2 câu đầu tiên và tự cuộn trước `75s` (hủy tức thì khi bạn tua `seek`).
- **Auto-Ducking, Elastic Tempo-Lock & Tự cân độ cô đọng**: tự hạ âm lượng gốc xuống `15%` khi có tiếng Việt, tự bám theo `Pause / Play / 1.25x / 1.5x / 2x`, tự hiệu chỉnh ngân sách từ (`auto_compress`) theo tốc độ nói của YouTuber.
- **Hỏi AI nhìn sơ đồ / slide (Phím `Q` hoặc nút `❓`)**: tạm dừng video, tự chụp khung hình hiện tại + 65 giây lời thoại gần nhất gửi tới AI đa phương thức, hiển thị và **đọc thành tiếng** câu trả lời tiếng Việt rồi tiếp tục xem (`Esc`).
- **Nghe lại 1 câu tiếng Anh gốc (Phím `R`)**: tua lại đúng câu vừa nghe, khôi phục 100% âm thanh gốc kèm phụ đề song ngữ EN–VI rồi tự bật lại thuyết minh tiếng Việt khi hết câu.
- **Chrome Side Panel (Nút `📋`)**: xem **Lời thoại trực tiếp** (tìm kiếm, song ngữ, bấm để nhảy tới đúng mốc video), **Tóm tắt video theo chương** có mốc thời gian, và quản lý **Từ điển thuật ngữ (Glossary)** giúp Whisper & AI giữ đúng tên riêng/thuật ngữ IT.
- **Phụ đề nổi Song ngữ & Đa giọng Nam/Nữ**: hỗ trợ chế độ Chỉ Việt / Song ngữ EN–VI kéo thả vị trí & cỡ chữ trực tiếp trên player, cùng tùy chọn **Đa giọng (Multi-Speaker)** tự nhận diện cao độ F0 phân biệt giọng Nam (`NamMinh`) / Nữ (`HoaiMy`) và nút **💾 Lưu MP4**.

### Cài đặt Extension trong 3 bước (Chrome / Edge)
1. Mở trình duyệt và vào `chrome://extensions` (hoặc `edge://extensions`).
2. Bật **Chế độ nhà phát triển (Developer mode)**.
3. Bấm **Tải tiện ích đã giải nén (Load unpacked)** → chọn thư mục:
   `C:\Study Material\My Project\phunguyenthanh726-cmd\ViDub\extension`
4. Mở bất kỳ video YouTube tiếng Anh nào và bấm nút **`🇻🇳 Thuyết minh`** ngay trên thanh điều khiển player.

> **Mẹo để dịch mượt và vượt xa Vietsub YouTube:** bấm icon **ViDub Live** trên thanh extension → chọn preset **Gemini 3.5 Flash-Lite** (miễn phí từ Google AI Studio) hoặc **Groq Llama 3.3** (siêu tốc ~0.4s, miễn phí) rồi dán API key một lần duy nhất (key chỉ lưu trong trình duyệt và không bao giờ ghi ra đĩa).

## Cấu hình AI dịch nâng cao (Tùy chọn)
Sao chép `.env.example` thành `.env` (hoặc nhập trực tiếp trong giao diện Web mục **Bộ dịch Anh → Việt -> AI nâng cao**):
- Hỗ trợ mọi endpoint tương thích OpenAI Chat Completions (OpenAI, Gemini OpenAI-compatible, Groq, OpenRouter, hoặc Ollama local tại `http://localhost:11434/v1`).
- API Key không bao giờ được lưu xuống `workspace/jobs/*/state.json`.

## Chạy kiểm thử (Tests)
```powershell
.\.venv\Scripts\pytest.exe -v
```
