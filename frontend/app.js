(() => {
  const state = {
    config: null,
    activeTab: "upload",
    selectedFile: null,
    selectedVoice: "vi-VN-HoaiMyNeural",
    currentJobId: null,
    currentJob: null,
    pollTimer: null,
    playerMode: "dubbed", // 'dubbed' | 'original'
    previewVoiceId: null,
    previewStatus: "idle", // 'idle' | 'loading' | 'playing'
    previewUrl: null,
    previewReqSeq: 0,
  };

  const els = {
    tabBtns: document.querySelectorAll(".tab-btn"),
    tabUpload: document.getElementById("tab-upload"),
    tabUrl: document.getElementById("tab-url"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    selectedFilePill: document.getElementById("selected-file-pill"),
    urlInput: document.getElementById("url-input"),
    voiceGrid: document.getElementById("voice-grid"),
    voicePreviewAudio: document.getElementById("voice-preview-audio"),
    optTimeSync: document.getElementById("opt-time-sync"),
    maxSpeedWrap: document.getElementById("max-speed-wrap"),
    optMaxSpeed: document.getElementById("opt-max-speed"),
    maxSpeedVal: document.getElementById("max-speed-val"),
    optBgVol: document.getElementById("opt-bg-vol"),
    bgVolVal: document.getElementById("bg-vol-val"),
    optDucking: document.getElementById("opt-ducking"),
    optBurnSubs: document.getElementById("opt-burn-subs"),
    optWhisperModel: document.getElementById("opt-whisper-model"),
    optTranslator: document.getElementById("opt-translator"),
    llmSettings: document.getElementById("llm-settings"),
    optLlmBaseUrl: document.getElementById("opt-llm-base-url"),
    optLlmModel: document.getElementById("opt-llm-model"),
    optLlmKey: document.getElementById("opt-llm-key"),
    llmPresetChips: document.getElementById("llm-preset-chips"),
    openExtModalBtn: document.getElementById("open-ext-modal-btn"),
    closeExtModalBtn: document.getElementById("close-ext-modal-btn"),
    extModal: document.getElementById("ext-modal"),
    extPathCode: document.getElementById("ext-path-code"),
    copyExtPathBtn: document.getElementById("copy-ext-path-btn"),
    formError: document.getElementById("form-error"),
    startBtn: document.getElementById("start-btn"),
    emptyState: document.getElementById("empty-state"),
    jobPanel: document.getElementById("job-panel"),
    jobStatusBadge: document.getElementById("job-status-badge"),
    jobTitle: document.getElementById("job-title"),
    jobMeta: document.getElementById("job-meta"),
    newJobBtn: document.getElementById("new-job-btn"),
    progressBlock: document.getElementById("progress-block"),
    stageMessage: document.getElementById("stage-message"),
    progressPercent: document.getElementById("progress-percent"),
    progressBarFill: document.getElementById("progress-bar-fill"),
    pipelineSteps: document.getElementById("pipeline-steps"),
    jobErrorBox: document.getElementById("job-error-box"),
    resultBlock: document.getElementById("result-block"),
    playDubbedBtn: document.getElementById("play-dubbed-btn"),
    playOriginalBtn: document.getElementById("play-original-btn"),
    syncSummaryBadge: document.getElementById("sync-summary-badge"),
    resultVideo: document.getElementById("result-video"),
    resultAudio: document.getElementById("result-audio"),
    dlMedia: document.getElementById("dl-media"),
    dlAudio: document.getElementById("dl-audio"),
    dlSrtVi: document.getElementById("dl-srt-vi"),
    dlSrtEn: document.getElementById("dl-srt-en"),
    transcriptBlock: document.getElementById("transcript-block"),
    segmentsList: document.getElementById("segments-list"),
    redubBtn: document.getElementById("redub-btn"),
    historyList: document.getElementById("history-list"),
    refreshHistoryBtn: document.getElementById("refresh-history-btn"),
  };

  const STATUS_LABELS = {
    queued: "Đang chờ",
    downloading: "Đang tải video",
    extracting: "Tách âm thanh",
    transcribing: "Whisper ASR",
    translating: "Đang dịch",
    synthesizing: "Edge-TTS",
    syncing: "Time-Sync",
    muxing: "Xuất video",
    completed: "Hoàn tất",
    failed: "Lỗi",
  };

  const STEP_ORDER = ["extract", "transcribe", "translate", "tts", "sync", "mux"];
  const STATUS_TO_STEP = {
    queued: 0,
    downloading: 0,
    extracting: 0,
    transcribing: 1,
    translating: 2,
    synthesizing: 3,
    syncing: 4,
    muxing: 5,
    completed: 6,
  };

  function formatTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const mins = Math.floor(s / 60);
    const rem = s - mins * 60;
    return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
  }

  function formatBytes(bytes) {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function showFormError(msg) {
    if (!msg) {
      els.formError.classList.add("hidden");
      els.formError.textContent = "";
    } else {
      els.formError.textContent = msg;
      els.formError.classList.remove("hidden");
    }
  }

  function collectOptions() {
    return {
      voice: state.selectedVoice,
      whisper_model: els.optWhisperModel.value,
      translator: els.optTranslator.value,
      llm_base_url: els.optLlmBaseUrl.value.trim() || null,
      llm_model: els.optLlmModel.value.trim() || null,
      llm_api_key: els.optLlmKey.value.trim() || null,
      original_audio_volume: Number(els.optBgVol.value) / 100,
      duck_original_audio: els.optDucking.checked,
      time_sync: els.optTimeSync.checked,
      max_speed: Number(els.optMaxSpeed.value),
      burn_subtitles: els.optBurnSubs.checked,
    };
  }

  // ---- Config & Voice Cards ----
  async function loadConfig() {
    const resp = await fetch("/api/config");
    state.config = await resp.json();

    els.optWhisperModel.innerHTML = "";
    for (const m of state.config.whisper_models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.label;
      if (m.id === state.config.default_whisper_model) opt.selected = true;
      els.optWhisperModel.appendChild(opt);
    }

    els.optLlmBaseUrl.value = state.config.default_llm_base_url || "https://api.openai.com/v1";
    els.optLlmModel.value = state.config.default_llm_model || "gpt-4o-mini";
    if (els.extPathCode && state.config.extension_dir) {
      els.extPathCode.textContent = state.config.extension_dir;
    }

    renderLlmPresets();
    renderVoiceCards();
  }

  function renderLlmPresets() {
    if (!els.llmPresetChips || !state.config || !Array.isArray(state.config.llm_presets)) return;
    els.llmPresetChips.innerHTML = "";
    for (const preset of state.config.llm_presets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.textContent = preset.id === "gemini" ? "Gemini Flash" : preset.id === "groq" ? "Groq (Siêu tốc)" : preset.id === "openai" ? "OpenAI" : "Ollama Local";
      btn.title = preset.name;
      btn.addEventListener("click", () => {
        els.optLlmBaseUrl.value = preset.base_url;
        els.optLlmModel.value = preset.model;
        els.llmPresetChips.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
        btn.classList.add("active");
      });
      els.llmPresetChips.appendChild(btn);
    }
  }

  function renderVoiceCards() {
    if (!state.config || !state.config.voices) return;
    els.voiceGrid.innerHTML = "";
    for (const v of state.config.voices) {
      const card = document.createElement("div");
      card.className = `voice-card ${v.id === state.selectedVoice ? "selected" : ""}`;
      card.dataset.voiceId = v.id;

      const isThisLoading = state.previewVoiceId === v.id && state.previewStatus === "loading";
      const isThisPlaying = state.previewVoiceId === v.id && state.previewStatus === "playing";
      const btnLabel = isThisLoading ? "⏳ Đang tạo..." : isThisPlaying ? "⏹ Dừng" : "🔊 Nghe thử";

      card.innerHTML = `
        <div class="voice-info">
          <div class="voice-name">
            <span>${escapeHtml(v.name)}</span>
            <span class="voice-gender">${escapeHtml(v.gender)}</span>
          </div>
          <p class="voice-desc">${escapeHtml(v.description)}</p>
        </div>
        <button type="button" class="btn btn-secondary btn-xs preview-btn" ${isThisLoading ? "disabled" : ""}>
          ${btnLabel}
        </button>
      `;

      card.addEventListener("click", (ev) => {
        if (ev.target.closest(".preview-btn")) return;
        state.selectedVoice = v.id;
        renderVoiceCards();
      });

      const previewBtn = card.querySelector(".preview-btn");
      previewBtn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        await previewVoice(v.id);
      });

      els.voiceGrid.appendChild(card);
    }
  }

  function stopVoicePreview() {
    state.previewReqSeq += 1;
    try {
      els.voicePreviewAudio.pause();
      els.voicePreviewAudio.removeAttribute("src");
      els.voicePreviewAudio.load();
    } catch {
      // Ignore audio reset errors
    }
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
    state.previewVoiceId = null;
    state.previewStatus = "idle";
    renderVoiceCards();
  }

  async function previewVoice(voiceId) {
    // Clicking the currently playing voice stops it cleanly.
    if (state.previewVoiceId === voiceId && state.previewStatus === "playing") {
      stopVoicePreview();
      return;
    }

    stopVoicePreview();
    const reqSeq = state.previewReqSeq;
    state.previewVoiceId = voiceId;
    state.previewStatus = "loading";
    renderVoiceCards();

    try {
      const resp = await fetch("/api/voices/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ voice: voiceId }),
      });
      if (reqSeq !== state.previewReqSeq) return;
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || "Không thể phát mẫu giọng đọc.");
      }
      const blob = await resp.blob();
      if (reqSeq !== state.previewReqSeq) return;

      const url = URL.createObjectURL(blob);
      state.previewUrl = url;
      els.voicePreviewAudio.onended = () => {
        if (reqSeq === state.previewReqSeq) stopVoicePreview();
      };
      els.voicePreviewAudio.onerror = () => {
        if (reqSeq === state.previewReqSeq) {
          stopVoicePreview();
          showFormError("Trình duyệt không phát được mẫu giọng đọc.");
        }
      };
      els.voicePreviewAudio.src = url;
      await els.voicePreviewAudio.play();
      if (reqSeq !== state.previewReqSeq) return;
      state.previewStatus = "playing";
      renderVoiceCards();
    } catch (err) {
      if (reqSeq === state.previewReqSeq) {
        stopVoicePreview();
        showFormError(err.message);
      }
    }
  }

  // ---- Input Tabs & Drag-Drop ----
  els.tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeTab = btn.dataset.tab;
      els.tabBtns.forEach((b) => {
        const active = b.dataset.tab === state.activeTab;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      els.tabUpload.classList.toggle("active", state.activeTab === "upload");
      els.tabUrl.classList.toggle("active", state.activeTab === "url");
      showFormError("");
    });
  });

  function setSelectedFile(file) {
    state.selectedFile = file;
    if (file) {
      els.selectedFilePill.textContent = `✓ ${file.name} (${formatBytes(file.size)})`;
      els.selectedFilePill.classList.remove("hidden");
    } else {
      els.selectedFilePill.classList.add("hidden");
    }
    showFormError("");
  }

  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener("change", () => {
    if (els.fileInput.files && els.fileInput.files[0]) {
      setSelectedFile(els.fileInput.files[0]);
    }
  });
  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
  els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("dragover"));
  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  });

  // ---- Sliders & Toggles ----
  els.optTimeSync.addEventListener("change", () => {
    els.maxSpeedWrap.classList.toggle("hidden", !els.optTimeSync.checked);
  });
  els.optMaxSpeed.addEventListener("input", () => {
    els.maxSpeedVal.textContent = `${Number(els.optMaxSpeed.value).toFixed(2)}x`;
  });
  els.optBgVol.addEventListener("input", () => {
    els.bgVolVal.textContent = `${els.optBgVol.value}%`;
  });
  els.optTranslator.addEventListener("change", () => {
    els.llmSettings.classList.toggle("hidden", els.optTranslator.value !== "llm");
  });

  // ---- Submit Job ----
  els.startBtn.addEventListener("click", async () => {
    showFormError("");
    const options = collectOptions();

    els.startBtn.disabled = true;
    els.startBtn.textContent = "⏳ Đang gửi yêu cầu...";

    try {
      let resp;
      if (state.activeTab === "upload") {
        if (!state.selectedFile) {
          throw new Error("Vui lòng chọn hoặc kéo thả một tệp video/âm thanh trước.");
        }
        const fd = new FormData();
        fd.append("file", state.selectedFile);
        fd.append("options_json", JSON.stringify(options));
        resp = await fetch("/api/jobs/upload", { method: "POST", body: fd });
      } else {
        const url = els.urlInput.value.trim();
        if (!url) {
          throw new Error("Vui lòng dán đường dẫn video (YouTube, TikTok, Vimeo...).");
        }
        resp = await fetch("/api/jobs/url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url, options }),
        });
      }

      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || "Không thể khởi chạy tiến trình thuyết minh.");
      }

      openJob(data.job_id, data);
      await loadHistory();
    } catch (err) {
      showFormError(err.message);
    } finally {
      els.startBtn.disabled = false;
      els.startBtn.textContent = "✨ Bắt đầu thuyết minh tiếng Việt";
    }
  });

  function stopMediaPlayers() {
    for (const mediaEl of [els.resultVideo, els.resultAudio]) {
      try {
        mediaEl.pause();
      } catch {
        // Ignore pause errors
      }
    }
  }

  function syncControlsFromJob(job) {
    if (!job || !job.options) return;
    const opts = job.options;
    if (opts.voice && state.config?.voices?.some((v) => v.id === opts.voice)) {
      state.selectedVoice = opts.voice;
      renderVoiceCards();
    }
    if (typeof opts.time_sync === "boolean") {
      els.optTimeSync.checked = opts.time_sync;
      els.maxSpeedWrap.classList.toggle("hidden", !opts.time_sync);
    }
    if (typeof opts.max_speed === "number") {
      els.optMaxSpeed.value = String(opts.max_speed);
      els.maxSpeedVal.textContent = `${Number(opts.max_speed).toFixed(2)}x`;
    }
    if (typeof opts.original_audio_volume === "number") {
      const pct = Math.round(opts.original_audio_volume * 100);
      els.optBgVol.value = String(pct);
      els.bgVolVal.textContent = `${pct}%`;
    }
    if (typeof opts.duck_original_audio === "boolean") {
      els.optDucking.checked = opts.duck_original_audio;
    }
    if (typeof opts.burn_subtitles === "boolean") {
      els.optBurnSubs.checked = opts.burn_subtitles;
    }
  }

  els.newJobBtn.addEventListener("click", () => {
    stopPolling();
    stopMediaPlayers();
    state.currentJobId = null;
    state.currentJob = null;
    els.jobPanel.classList.add("hidden");
    els.emptyState.classList.remove("hidden");
  });

  // ---- Job Polling & Rendering ----
  function stopPolling() {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function openJob(jobId, initialData = null, syncControls = false) {
    stopPolling();
    stopMediaPlayers();
    state.currentJobId = jobId;
    state.currentJob = initialData || null;
    state.pendingSyncControls = Boolean(syncControls && !initialData);
    state.playerMode = "dubbed";
    els.emptyState.classList.add("hidden");
    els.jobPanel.classList.remove("hidden");
    if (initialData) {
      if (syncControls) syncControlsFromJob(initialData);
      renderJob(initialData, true);
    }
    pollJob(jobId);
  }

  async function pollJob(jobId) {
    if (state.currentJobId !== jobId) return;
    try {
      const resp = await fetch(`/api/jobs/${jobId}`);
      if (!resp.ok) {
        if (!state.currentJob) {
          state.currentJobId = null;
          els.jobPanel.classList.add("hidden");
          els.emptyState.classList.remove("hidden");
          showFormError("Không tìm thấy tiến trình thuyết minh được yêu cầu.");
        }
        return;
      }
      const job = await resp.json();
      const prevStatus = state.currentJob ? state.currentJob.status : null;
      const prevUpdated = state.currentJob ? state.currentJob.updated_at : null;
      const needsFullRender = prevStatus !== job.status || prevUpdated !== job.updated_at;
      state.currentJob = job;
      if (state.pendingSyncControls) {
        state.pendingSyncControls = false;
        syncControlsFromJob(job);
      }
      renderJob(job, needsFullRender);

      if (job.status !== "completed" && job.status !== "failed") {
        state.pollTimer = setTimeout(() => pollJob(jobId), 1100);
      } else {
        await loadHistory();
      }
    } catch {
      state.pollTimer = setTimeout(() => pollJob(jobId), 2000);
    }
  }

  function renderSteps(status) {
    const idx = STATUS_TO_STEP[status] ?? -1;
    els.pipelineSteps.querySelectorAll(".step-chip").forEach((chip) => {
      const stepIndex = STEP_ORDER.indexOf(chip.dataset.step);
      chip.classList.remove("active", "done");
      if (status === "completed") {
        chip.classList.add("done");
      } else if (stepIndex < idx) {
        chip.classList.add("done");
      } else if (stepIndex === idx) {
        chip.classList.add("active");
      }
    });
  }

  function getActivePlayer() {
    return state.currentJob && !state.currentJob.has_video ? els.resultAudio : els.resultVideo;
  }

  function setPlayerSource(job, mode, preserveTime = false) {
    state.playerMode = mode;
    els.playDubbedBtn.classList.toggle("active", mode === "dubbed");
    els.playOriginalBtn.classList.toggle("active", mode === "original");

    const isVideo = job.has_video !== false;
    els.resultVideo.classList.toggle("hidden", !isVideo);
    els.resultAudio.classList.toggle("hidden", isVideo);
    // Ensure the inactive player is paused so audio never leaks in the background
    (isVideo ? els.resultAudio : els.resultVideo).pause();

    const player = isVideo ? els.resultVideo : els.resultAudio;
    const prevTime = preserveTime ? player.currentTime : 0;
    const wasPlaying = preserveTime && !player.paused;

    const cacheBust = encodeURIComponent(job.updated_at || Date.now());
    const artifact = mode === "dubbed" ? "media" : "source";
    const newSrc = `/api/jobs/${job.job_id}/files/${artifact}?v=${cacheBust}`;

    if (player.dataset.loadedSrc !== newSrc) {
      player.src = newSrc;
      player.dataset.loadedSrc = newSrc;
      player.onloadedmetadata = () => {
        if (prevTime > 0 && prevTime < player.duration) {
          player.currentTime = prevTime;
        }
        if (wasPlaying) {
          player.play().catch(() => {});
        }
      };
    }
  }

  els.playDubbedBtn.addEventListener("click", () => {
    if (state.currentJob) setPlayerSource(state.currentJob, "dubbed", true);
  });
  els.playOriginalBtn.addEventListener("click", () => {
    if (state.currentJob) setPlayerSource(state.currentJob, "original", true);
  });

  function renderJob(job, refreshMediaAndSegments) {
    els.jobTitle.textContent = job.source_name || job.job_id;
    els.jobStatusBadge.textContent = STATUS_LABELS[job.status] || job.status;
    els.jobStatusBadge.className = `status-badge ${job.status}`;

    const parts = [];
    if (job.duration > 0) parts.push(`Thời lượng: ${formatTime(job.duration)}`);
    if (job.segments && job.segments.length > 0) parts.push(`${job.segments.length} câu thoại`);
    if (job.options && job.options.voice) parts.push(`Giọng: ${job.options.voice}`);
    els.jobMeta.textContent = parts.join(" • ");

    els.stageMessage.textContent = job.stage_message || "";
    els.progressPercent.textContent = `${job.progress || 0}%`;
    els.progressBarFill.style.width = `${job.progress || 0}%`;
    renderSteps(job.status);

    if (job.status === "failed") {
      els.jobErrorBox.textContent = job.error || "Đã xảy ra lỗi không xác định.";
      els.jobErrorBox.classList.remove("hidden");
    } else {
      els.jobErrorBox.classList.add("hidden");
    }

    if (job.status === "completed") {
      els.resultBlock.classList.remove("hidden");
      const base = `/api/jobs/${job.job_id}/files`;
      const v = encodeURIComponent(job.updated_at || "");
      els.dlMedia.href = `${base}/media?download=true&v=${v}`;
      els.dlMedia.textContent = job.has_video ? "⬇ Tải Video thuyết minh (MP4)" : "⬇ Tải Âm thanh thuyết minh (MP3)";
      els.dlAudio.href = `${base}/audio_vi?download=true&v=${v}`;
      els.dlSrtVi.href = `${base}/srt_vi?download=true&v=${v}`;
      els.dlSrtEn.href = `${base}/srt_en?download=true&v=${v}`;

      const ratios = (job.segments || []).map((s) => s.speed_ratio || 1.0);
      const avgSpeed = ratios.length ? (ratios.reduce((a, b) => a + b, 0) / ratios.length) : 1.0;
      const syncedCount = ratios.filter((r) => r > 1.02).length;
      els.syncSummaryBadge.textContent = `Time-Sync TB: ${avgSpeed.toFixed(2)}x (${syncedCount}/${ratios.length} câu đã nén nhịp)`;

      if (refreshMediaAndSegments) {
        setPlayerSource(job, state.playerMode, false);
      }
    } else {
      stopMediaPlayers();
      els.resultBlock.classList.add("hidden");
    }

    // Show editable transcript once segments are available
    if (job.segments && job.segments.length > 0 && (job.status === "completed" || job.status === "failed")) {
      els.transcriptBlock.classList.remove("hidden");
      if (refreshMediaAndSegments) {
        renderSegments(job.segments);
      }
      els.redubBtn.disabled = false;
    } else {
      els.transcriptBlock.classList.add("hidden");
    }
  }

  function renderSegments(segments) {
    els.segmentsList.innerHTML = "";
    for (const seg of segments) {
      const card = document.createElement("div");
      card.className = "seg-card";
      const ratio = Number(seg.speed_ratio || 1.0);
      const speedClass = ratio > 1.55 ? "fast" : ratio > 1.15 ? "moderate" : "";
      const startDisplay = seg.synced_start ?? seg.start;
      const endDisplay = seg.synced_end ?? seg.end;

      card.innerHTML = `
        <div class="seg-top">
          <button type="button" class="seg-time-btn" data-jump="${startDisplay}" title="Nhấn để phát từ câu này">
            #${seg.index + 1} • ${formatTime(startDisplay)} → ${formatTime(endDisplay)}
          </button>
          <span class="speed-badge ${speedClass}" title="Tốc độ căn chỉnh khớp thời gian">
            ${ratio.toFixed(2)}x${seg.overflow_ms > 100 ? ` (+${(seg.overflow_ms / 1000).toFixed(1)}s)` : ""}
          </span>
        </div>
        <div class="seg-en">EN: ${escapeHtml(seg.text_en)}</div>
        <textarea class="seg-vi-input" data-seg-index="${seg.index}" rows="2"></textarea>
      `;

      const textarea = card.querySelector(".seg-vi-input");
      textarea.value = seg.text_vi || "";

      const jumpBtn = card.querySelector(".seg-time-btn");
      jumpBtn.addEventListener("click", () => {
        const player = getActivePlayer();
        if (player) {
          player.currentTime = Number(jumpBtn.dataset.jump) || 0;
          player.play().catch(() => {});
        }
      });

      els.segmentsList.appendChild(card);
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  // ---- Re-Dub with Edited Translations / New Settings ----
  els.redubBtn.addEventListener("click", async () => {
    if (!state.currentJobId) return;
    const textareas = els.segmentsList.querySelectorAll(".seg-vi-input");
    const editedSegments = Array.from(textareas).map((ta) => ({
      index: Number(ta.dataset.segIndex),
      text_vi: ta.value.trim(),
    }));

    els.redubBtn.disabled = true;
    els.redubBtn.textContent = "⏳ Đang gửi yêu cầu tạo lại...";

    try {
      const resp = await fetch(`/api/jobs/${state.currentJobId}/redub`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          segments: editedSegments,
          voice: state.selectedVoice,
          original_audio_volume: Number(els.optBgVol.value) / 100,
          duck_original_audio: els.optDucking.checked,
          time_sync: els.optTimeSync.checked,
          max_speed: Number(els.optMaxSpeed.value),
          burn_subtitles: els.optBurnSubs.checked,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || "Không thể tạo lại bản thuyết minh.");
      }
      openJob(data.job_id, data);
    } catch (err) {
      els.jobErrorBox.textContent = err.message;
      els.jobErrorBox.classList.remove("hidden");
    } finally {
      els.redubBtn.disabled = false;
      els.redubBtn.textContent = "🔄 Áp dụng & Tạo lại giọng đọc";
    }
  });

  // ---- History ----
  async function loadHistory() {
    try {
      const resp = await fetch("/api/jobs");
      const jobs = await resp.json();
      renderHistory(jobs);
    } catch {
      // Ignore transient error
    }
  }

  function renderHistory(jobs) {
    els.historyList.innerHTML = "";
    if (!jobs || jobs.length === 0) {
      els.historyList.innerHTML = `<p class="field-hint">Chưa có video nào được xử lý.</p>`;
      return;
    }

    for (const j of jobs.slice(0, 15)) {
      const item = document.createElement("div");
      item.className = `history-item ${j.job_id === state.currentJobId ? "active" : ""}`;
      item.innerHTML = `
        <div style="min-width:0">
          <div class="history-title"></div>
          <div class="history-sub">${escapeHtml(STATUS_LABELS[j.status] || j.status)} • ${Number(j.progress || 0)}% • ${escapeHtml(j.options?.voice || "")}</div>
        </div>
        <button type="button" class="btn btn-ghost btn-xs del-job-btn" title="Xóa bản này">🗑</button>
      `;
      const titleEl = item.querySelector(".history-title");
      titleEl.textContent = j.source_name || j.job_id;
      titleEl.title = j.source_name || j.job_id;

      item.addEventListener("click", (ev) => {
        if (ev.target.closest(".del-job-btn")) return;
        openJob(j.job_id, j, true);
      });

      const delBtn = item.querySelector(".del-job-btn");
      delBtn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        const resp = await fetch(`/api/jobs/${j.job_id}`, { method: "DELETE" });
        if (resp.ok) {
          if (state.currentJobId === j.job_id) {
            els.newJobBtn.click();
          }
          await loadHistory();
        }
      });

      els.historyList.appendChild(item);
    }
  }

  els.refreshHistoryBtn.addEventListener("click", loadHistory);

  // ---- Extension Modal ----
  if (els.openExtModalBtn && els.extModal) {
    els.openExtModalBtn.addEventListener("click", () => els.extModal.classList.remove("hidden"));
  }
  if (els.closeExtModalBtn && els.extModal) {
    els.closeExtModalBtn.addEventListener("click", () => els.extModal.classList.add("hidden"));
  }
  if (els.extModal) {
    els.extModal.addEventListener("click", (ev) => {
      if (ev.target === els.extModal) els.extModal.classList.add("hidden");
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !els.extModal.classList.contains("hidden")) {
        els.extModal.classList.add("hidden");
      }
    });
  }
  if (els.copyExtPathBtn && els.extPathCode) {
    els.copyExtPathBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(els.extPathCode.textContent.trim());
        els.copyExtPathBtn.textContent = "✓ Đã chép";
        setTimeout(() => { els.copyExtPathBtn.textContent = "Sao chép"; }, 1600);
      } catch {
        els.copyExtPathBtn.textContent = "Hãy copy tay";
      }
    });
  }

  // ---- Boot ----
  (async () => {
    try {
      await loadConfig();
      await loadHistory();
      const params = new URLSearchParams(window.location.search);
      const deepLinkJobId = params.get("job");
      if (deepLinkJobId) {
        openJob(deepLinkJobId, null, true);
      }
    } catch (err) {
      showFormError("Không thể kết nối tới máy chủ ViDub local: " + err.message);
    }
  })();
})();
