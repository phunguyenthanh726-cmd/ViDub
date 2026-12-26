(() => {
  function createUIOverlay(state, hooks = {}) {
    const Shared =
      (typeof window !== "undefined" && window.ViDubShared) ||
      (typeof globalThis !== "undefined" && globalThis.ViDubShared) ||
      null;
    const sendBg = hooks.sendBg || (Shared && Shared.sendBg) || (() => Promise.resolve({ ok: false }));
    const clamp =
      (Shared && Shared.clampNumber) ||
      ((v, min, max, fb) => {
        const n = Number(v);
        return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : fb;
      });
    const onToggleDub = hooks.onToggleDub || (() => {});
    const onOpenAsk = hooks.onOpenAsk || (() => {});
    const onOpenSidePanel = hooks.onOpenSidePanel || (() => {});
    const onFullProcess = hooks.onFullProcess || (() => {});
    const onSkipBufferWait = hooks.onSkipBufferWait || (() => {});
    const onResetCache = hooks.onResetCache || (() => {});
    const fmtTime =
      (Shared && Shared.formatTime) ||
      ((sec) => {
        const n = Math.max(0, Math.floor(Number(sec) || 0));
        return `${String(Math.floor(n / 60)).padStart(2, "0")}:${String(n % 60).padStart(2, "0")}`;
      });

    const STAGE_LABELS = {
      resolving: "Phân tích video",
      extracting: "Tách audio",
      whisper: "Whisper ASR",
      translating: "Dịch AI",
      tts: "Tạo giọng đọc",
      waiting_lookahead: "Đã đệm trước",
      ready: "Hoàn tất",
      error: "Lỗi",
    };

    let lastSubtitleCue = null;
    let lastForceBilingual = false;
    let dragging = false;
    let dragStartY = 0;
    let dragStartBottom = 72;

    function persistSettingsPatch(patch) {
      if (!patch || typeof patch !== "object") return;
      Object.assign(state.settings, patch);
      applySubtitleStyle();
      refreshSubtitle();
      try {
        if (
          typeof chrome !== "undefined" &&
          chrome.storage &&
          chrome.storage.local &&
          typeof chrome.storage.local.set === "function"
        ) {
          const maybePromise = chrome.storage.local.set(patch);
          if (maybePromise && typeof maybePromise.catch === "function") {
            maybePromise.catch(() => {});
          }
        }
      } catch {
        // Ignore storage errors in restricted environments
      }
    }

    function updateBtnState(mode) {
      if (!state.ytBtn) return;
      state.ytBtn.classList.remove("active", "buffering");
      const pill = state.ytBtn.querySelector(".vidub-btn-pill");
      if (!pill) return;
      if (mode === "buffering") {
        state.ytBtn.classList.add("buffering");
        pill.textContent = "⏳ ViDub...";
      } else if (mode === "active") {
        state.ytBtn.classList.add("active");
        pill.textContent = "🇻🇳 ViDub ON";
      } else {
        pill.textContent = "🇻🇳 Thuyết minh";
      }
    }

    function showToast(text, { isError = false, autoFade = false, force = false } = {}) {
      if (!state.toastEl || !state.toastTextEl) return;
      const key = `${isError ? "E" : "I"}|${autoFade ? "F" : "S"}|${text}`;
      if (!force && key === state.lastToastKey) return;
      state.lastToastKey = key;

      if (state.toastFadeTimer) {
        clearTimeout(state.toastFadeTimer);
        state.toastFadeTimer = null;
      }
      state.toastTextEl.textContent = text;
      state.toastEl.classList.remove("hidden", "faded", "error");
      if (isError) state.toastEl.classList.add("error");
      if (autoFade && !isError) {
        state.toastFadeTimer = setTimeout(() => {
          if (state.toastEl) state.toastEl.classList.add("faded");
        }, 3200);
      }
    }

    function hideToast() {
      state.lastToastKey = "";
      if (state.toastFadeTimer) {
        clearTimeout(state.toastFadeTimer);
        state.toastFadeTimer = null;
      }
      if (state.toastEl) state.toastEl.classList.add("hidden");
      if (state.timelineOverlayEl) {
        while (state.timelineOverlayEl.firstChild) {
          state.timelineOverlayEl.removeChild(state.timelineOverlayEl.firstChild);
        }
      }
    }

    function ensureTimelineOverlay() {
      const bar = document.querySelector(".ytp-progress-bar");
      if (!bar) return null;
      let overlay = document.getElementById("vidub-timeline-overlay");
      if (!overlay) {
        overlay = document.createElement("div");
        overlay.id = "vidub-timeline-overlay";
        overlay.className = "vidub-timeline-overlay";
        bar.appendChild(overlay);
      }
      state.timelineOverlayEl = overlay;
      return overlay;
    }

    function updateTimelineMarkers(info) {
      const overlay = ensureTimelineOverlay();
      if (!overlay) return;
      while (overlay.firstChild) {
        overlay.removeChild(overlay.firstChild);
      }
      if (!info || !state.active) return;
      const duration = Number(info.duration || (state.videoEl ? state.videoEl.duration : 0) || 0);
      if (duration <= 0) return;
      const ranges = Array.isArray(info.covered_ranges) ? info.covered_ranges : [];
      for (const pair of ranges) {
        if (!Array.isArray(pair) || pair.length < 2) continue;
        const a = Math.max(0, Math.min(duration, Number(pair[0]) || 0));
        const b = Math.max(a, Math.min(duration, Number(pair[1]) || 0));
        if (b - a < 0.2) continue;
        const seg = document.createElement("div");
        seg.className = "vidub-timeline-seg";
        if (seg.style) {
          seg.style.left = `${((a / duration) * 100).toFixed(2)}%`;
          seg.style.width = `${(((b - a) / duration) * 100).toFixed(2)}%`;
        }
        overlay.appendChild(seg);
      }
    }

    function updateProgress(info, isAutoPaused = false) {
      if (!state.toastEl || !info) return;
      const status = String(info.status || "");
      const stage = String(info.stage || "");
      const duration = Number(info.duration || 0);
      const pct = status === "ready" ? 100 : Math.max(0, Math.min(100, Number(info.progress_pct || 0)));
      const speed = Number(info.processing_speed_x || 0);
      const ranges = Array.isArray(info.covered_ranges) ? info.covered_ranges : [];
      const coveredSec = ranges.reduce(
        (acc, pair) => acc + (Array.isArray(pair) && pair.length >= 2 ? Math.max(0, Number(pair[1]) - Number(pair[0])) : 0),
        0
      );

      let stageText = STAGE_LABELS[stage] || "Đang xử lý";
      if (stage === "whisper" && info.asr_provider_used === "groq") {
        stageText = "Groq Whisper";
      } else if (info.source_kind === "manual_sub" && status === "streaming") {
        stageText = "Sub gốc";
      }

      let label = "";
      if (isAutoPaused) {
        label = `⏳ Đang đệm đoạn ${fmtTime(state.videoEl ? state.videoEl.currentTime : 0)} (${Math.round(pct)}%)`;
      } else if (status === "ready") {
        label = `✅ Hoàn tất 100% (${info.cues_ready || 0} câu)`;
      } else if (status === "error") {
        label = info.error || "Lỗi thuyết minh trực tiếp.";
      } else if (duration > 0) {
        const speedTxt = speed > 0 ? ` • ${speed.toFixed(1)}x` : "";
        label = `${stage === "waiting_lookahead" ? "🟢" : "⚡"} ${stageText} • ${fmtTime(coveredSec)}/${fmtTime(duration)} (${Math.round(pct)}%)${speedTxt}`;
      } else {
        label = info.message || `⚡ ${stageText}...`;
      }

      const canFade = status === "ready" || (stage === "waiting_lookahead" && !isAutoPaused);
      showToast(label, { isError: status === "error", autoFade: canFade, force: true });

      const setCls = (el, cls, on) => {
        if (!el || !el.classList) return;
        if (on) el.classList.add(cls);
        else el.classList.remove(cls);
      };
      if (state.progressFillEl && state.progressFillEl.style) {
        state.progressFillEl.style.width = `${pct.toFixed(1)}%`;
        setCls(state.progressFillEl, "done", status === "ready");
        setCls(state.progressFillEl, "paused", stage === "waiting_lookahead" && !isAutoPaused);
      }
      if (state.progressTrackEl) {
        setCls(state.progressTrackEl, "hidden", status === "error");
      }
      if (state.fullProcessBtn) {
        const hideFull = status === "ready" || status === "error" || Boolean(info.full_video_mode);
        setCls(state.fullProcessBtn, "hidden", hideFull);
      }
      if (state.skipWaitBtn) {
        setCls(state.skipWaitBtn, "hidden", !isAutoPaused);
      }
      updateTimelineMarkers(info);
    }

    function applySubtitleStyle() {
      const sub = state.subOverlayEl;
      if (!sub) return;
      const fontSize = Math.round(clamp(state.settings.subtitleFontSize, 14, 32, 19));
      const bottomPx = Math.round(clamp(state.settings.subtitleBottomPx, 36, 260, 72));
      if (sub.style) {
        sub.style.bottom = `${bottomPx}px`;
      }
      if (state.subViEl && state.subViEl.style) {
        state.subViEl.style.fontSize = `${fontSize}px`;
      }
      if (state.subEnEl && state.subEnEl.style) {
        state.subEnEl.style.fontSize = `${Math.max(12, Math.round(fontSize * 0.78))}px`;
      }
      if (state.subModeBtn) {
        state.subModeBtn.textContent = state.settings.subtitleMode === "bilingual" ? "EN+VI" : "VI";
      }
    }

    function getEffectiveSubtitleMode(forceBilingual) {
      if (forceBilingual) return "bilingual";
      if (!state.settings.showSubtitles || state.settings.subtitleMode === "off") return "off";
      return state.settings.subtitleMode === "bilingual" ? "bilingual" : "vi";
    }

    function setSubtitle(cueOrText, { forceBilingual = false } = {}) {
      lastSubtitleCue = cueOrText || null;
      lastForceBilingual = Boolean(forceBilingual);

      const sub = state.subOverlayEl;
      if (!sub) return;

      const mode = getEffectiveSubtitleMode(lastForceBilingual);
      let viText = "";
      let enText = "";
      if (typeof cueOrText === "string") {
        viText = cueOrText.trim();
      } else if (cueOrText && typeof cueOrText === "object") {
        viText = String(cueOrText.text_vi || "").trim();
        enText = String(cueOrText.text_en || "").trim();
      }

      if (mode === "off" || (!viText && !enText)) {
        sub.classList.add("hidden");
        sub.classList.remove("bilingual", "replay-mode");
        if (state.subViEl) state.subViEl.textContent = "";
        if (state.subEnEl) {
          state.subEnEl.textContent = "";
          state.subEnEl.classList.add("hidden");
        }
        return;
      }

      applySubtitleStyle();
      if (state.subViEl) {
        state.subViEl.textContent = viText || enText;
      }
      if (state.subEnEl) {
        if (mode === "bilingual" && enText) {
          state.subEnEl.textContent = enText;
          state.subEnEl.classList.remove("hidden");
          sub.classList.add("bilingual");
        } else {
          state.subEnEl.textContent = "";
          state.subEnEl.classList.add("hidden");
          sub.classList.remove("bilingual");
        }
      }
      if (lastForceBilingual) {
        sub.classList.add("replay-mode");
      } else {
        sub.classList.remove("replay-mode");
      }
      if (sub.dataset) {
        sub.dataset.mode = mode;
      }
      sub.classList.remove("hidden");
    }

    function refreshSubtitle() {
      setSubtitle(lastSubtitleCue, { forceBilingual: lastForceBilingual });
    }

    function bindSubtitleDrag(subEl, handleEl) {
      if (!subEl || !handleEl) return;

      function onPointerDown(ev) {
        if (ev.button !== undefined && ev.button !== 0) return;
        if (typeof ev.stopPropagation === "function") ev.stopPropagation();
        if (typeof ev.preventDefault === "function") ev.preventDefault();
        dragging = true;
        dragStartY = Number(ev.clientY || 0);
        dragStartBottom = Math.round(clamp(state.settings.subtitleBottomPx, 36, 260, 72));
        subEl.classList.add("dragging");
        if (typeof handleEl.setPointerCapture === "function" && ev.pointerId !== undefined) {
          try {
            handleEl.setPointerCapture(ev.pointerId);
          } catch {
            // Ignore pointer capture errors
          }
        }
      }

      function onPointerMove(ev) {
        if (!dragging) return;
        const dy = dragStartY - Number(ev.clientY || 0);
        const nextBottom = Math.round(clamp(dragStartBottom + dy, 36, 260, 72));
        state.settings.subtitleBottomPx = nextBottom;
        if (subEl.style) {
          subEl.style.bottom = `${nextBottom}px`;
        }
      }

      function onPointerUp(ev) {
        if (!dragging) return;
        dragging = false;
        subEl.classList.remove("dragging");
        if (typeof handleEl.releasePointerCapture === "function" && ev && ev.pointerId !== undefined) {
          try {
            handleEl.releasePointerCapture(ev.pointerId);
          } catch {
            // Ignore release errors
          }
        }
        persistSettingsPatch({ subtitleBottomPx: state.settings.subtitleBottomPx });
      }

      handleEl.addEventListener("pointerdown", onPointerDown);
      handleEl.addEventListener("pointermove", onPointerMove);
      handleEl.addEventListener("pointerup", onPointerUp);
      handleEl.addEventListener("pointercancel", onPointerUp);
    }

    function ensureSubtitleOverlay(player) {
      let sub = document.getElementById("vidub-sub-overlay");
      if (!sub) {
        sub = document.createElement("div");
        sub.id = "vidub-sub-overlay";
        sub.className = "vidub-sub-overlay hidden";

        const controls = document.createElement("div");
        controls.className = "vidub-sub-controls";
        controls.addEventListener("click", (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
        });

        const dragHandle = document.createElement("span");
        dragHandle.id = "vidub-sub-drag-handle";
        dragHandle.className = "vidub-sub-drag-handle";
        dragHandle.title = "Kéo lên/xuống để chỉnh vị trí phụ đề";
        dragHandle.textContent = "⋮⋮";

        const decBtn = document.createElement("button");
        decBtn.id = "vidub-sub-font-dec";
        decBtn.type = "button";
        decBtn.className = "vidub-sub-ctrl-btn";
        decBtn.title = "Giảm cỡ chữ phụ đề";
        decBtn.textContent = "A-";
        decBtn.addEventListener("click", (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          const nextSize = Math.round(clamp(Number(state.settings.subtitleFontSize || 19) - 2, 14, 32, 19));
          persistSettingsPatch({ subtitleFontSize: nextSize });
        });

        const incBtn = document.createElement("button");
        incBtn.id = "vidub-sub-font-inc";
        incBtn.type = "button";
        incBtn.className = "vidub-sub-ctrl-btn";
        incBtn.title = "Tăng cỡ chữ phụ đề";
        incBtn.textContent = "A+";
        incBtn.addEventListener("click", (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          const nextSize = Math.round(clamp(Number(state.settings.subtitleFontSize || 19) + 2, 14, 32, 19));
          persistSettingsPatch({ subtitleFontSize: nextSize });
        });

        const modeBtn = document.createElement("button");
        modeBtn.id = "vidub-sub-mode-btn";
        modeBtn.type = "button";
        modeBtn.className = "vidub-sub-ctrl-btn";
        modeBtn.title = "Chuyển nhanh Chỉ tiếng Việt / Song ngữ EN-VI";
        modeBtn.textContent = state.settings.subtitleMode === "bilingual" ? "EN+VI" : "VI";
        modeBtn.addEventListener("click", (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          const nextMode = state.settings.subtitleMode === "bilingual" ? "vi" : "bilingual";
          persistSettingsPatch({ subtitleMode: nextMode, showSubtitles: true });
        });

        controls.appendChild(dragHandle);
        controls.appendChild(decBtn);
        controls.appendChild(incBtn);
        controls.appendChild(modeBtn);

        const viEl = document.createElement("div");
        viEl.id = "vidub-sub-vi";
        viEl.className = "vidub-sub-vi";

        const enEl = document.createElement("div");
        enEl.id = "vidub-sub-en";
        enEl.className = "vidub-sub-en hidden";

        sub.appendChild(controls);
        sub.appendChild(viEl);
        sub.appendChild(enEl);
        player.appendChild(sub);

        bindSubtitleDrag(sub, dragHandle);
        state.subOverlayEl = sub;
        state.subViEl = viEl;
        state.subEnEl = enEl;
        state.subModeBtn = modeBtn;
      } else {
        state.subOverlayEl = sub;
        state.subViEl = document.getElementById("vidub-sub-vi") || state.subViEl;
        state.subEnEl = document.getElementById("vidub-sub-en") || state.subEnEl;
        state.subModeBtn = document.getElementById("vidub-sub-mode-btn") || state.subModeBtn;
      }
      applySubtitleStyle();
    }

    function ensurePlayerElements(bindVideoFn) {
      const video = document.querySelector("video.html5-main-video");
      const player = document.querySelector("#movie_player");
      const rightControls = document.querySelector(".ytp-right-controls");
      if (!video || !player || !rightControls) return false;

      state.videoEl = video;
      state.playerEl = player;

      // Inject compact buttons into .ytp-right-controls (prepended in reverse order -> [🇻🇳 Thuyết minh] [❓] [📋])
      if (!document.getElementById("vidub-yt-panel-btn")) {
        const panelBtn = document.createElement("button");
        panelBtn.id = "vidub-yt-panel-btn";
        panelBtn.type = "button";
        panelBtn.className = "ytp-button vidub-yt-icon-btn";
        panelBtn.title = "Mở Bảng Lời thoại, Tóm tắt & Từ điển (Side Panel)";
        const iconPill = document.createElement("span");
        iconPill.className = "vidub-icon-pill";
        iconPill.textContent = "📋";
        panelBtn.appendChild(iconPill);
        panelBtn.addEventListener("click", (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          onOpenSidePanel();
        });
        rightControls.prepend(panelBtn);
        state.panelBtn = panelBtn;
      } else {
        state.panelBtn = document.getElementById("vidub-yt-panel-btn");
      }

      if (!document.getElementById("vidub-yt-ask-btn")) {
        const askBtn = document.createElement("button");
        askBtn.id = "vidub-yt-ask-btn";
        askBtn.type = "button";
        askBtn.className = "ytp-button vidub-yt-icon-btn";
        askBtn.title = "Hỏi AI về đoạn & sơ đồ hiện tại (Phím Q)";
        const iconPill = document.createElement("span");
        iconPill.className = "vidub-icon-pill";
        iconPill.textContent = "❓";
        askBtn.appendChild(iconPill);
        askBtn.addEventListener("click", (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          onOpenAsk();
        });
        rightControls.prepend(askBtn);
        state.askBtn = askBtn;
      } else {
        state.askBtn = document.getElementById("vidub-yt-ask-btn");
      }

      if (!document.getElementById("vidub-yt-toggle-btn")) {
        const btn = document.createElement("button");
        btn.id = "vidub-yt-toggle-btn";
        btn.type = "button";
        btn.className = "ytp-button vidub-yt-btn";
        btn.title = "Bật/tắt thuyết minh tiếng Việt trực tiếp (ViDub Live)";
        const pill = document.createElement("span");
        pill.className = "vidub-btn-pill";
        pill.textContent = "🇻🇳 Thuyết minh";
        btn.appendChild(pill);
        btn.addEventListener("click", (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          onToggleDub();
        });
        rightControls.prepend(btn);
        state.ytBtn = btn;
      } else {
        state.ytBtn = document.getElementById("vidub-yt-toggle-btn");
      }

      if (!document.getElementById("vidub-live-toast")) {
        const toast = document.createElement("div");
        toast.id = "vidub-live-toast";
        toast.className = "vidub-toast hidden";

        const topRow = document.createElement("div");
        topRow.className = "vidub-toast-row";

        const txt = document.createElement("span");
        txt.className = "vidub-toast-text";
        txt.textContent = "";

        const actions = document.createElement("div");
        actions.className = "vidub-toast-actions";

        const skipWaitBtn = document.createElement("button");
        skipWaitBtn.id = "vidub-skip-wait-btn";
        skipWaitBtn.type = "button";
        skipWaitBtn.className = "vidub-toast-action hidden";
        skipWaitBtn.textContent = "▶ Bỏ qua chờ";
        skipWaitBtn.title = "Tiếp tục phát video ngay (có thể khuyết câu chưa xử lý xong)";
        skipWaitBtn.addEventListener("click", (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          onSkipBufferWait();
        });

        const fullBtn = document.createElement("button");
        fullBtn.id = "vidub-full-process-btn";
        fullBtn.type = "button";
        fullBtn.className = "vidub-toast-action";
        fullBtn.textContent = "⚡ Hết 100%";
        fullBtn.title = "Xử lý liên tục toàn bộ video tới 100% (không dừng đệm +90s)";
        fullBtn.addEventListener("click", (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          onFullProcess();
        });

        const saveBtn = document.createElement("button");
        saveBtn.type = "button";
        saveBtn.className = "vidub-toast-action";
        saveBtn.textContent = "💾 Lưu MP4";
        saveBtn.title = "Xuất video đã thuyết minh thành file MP4 trong ViDub Studio";
        saveBtn.addEventListener("click", async (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          if (!state.sessionId) return;
          saveBtn.disabled = true;
          saveBtn.textContent = "Đang tạo...";
          const res = await sendBg({
            type: "VIDUB_EXPORT_MP4",
            sessionId: state.sessionId,
            serverUrl: state.settings.serverUrl,
          });
          saveBtn.disabled = false;
          saveBtn.textContent = "💾 Lưu MP4";
          if (res.ok) {
            showToast("Đã mở tác vụ xuất MP4 trong ViDub Studio!", { autoFade: true });
          } else {
            showToast(res.error || "Không thể xuất MP4.", { isError: true });
          }
        });

        const resetBtn = document.createElement("button");
        resetBtn.id = "vidub-reset-cache-btn";
        resetBtn.type = "button";
        resetBtn.className = "vidub-toast-action";
        resetBtn.textContent = "🔄";
        resetBtn.title = "Xóa cache video này & tạo lại thuyết minh từ đầu";
        resetBtn.addEventListener("click", (ev) => {
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          onResetCache();
        });

        actions.appendChild(skipWaitBtn);
        actions.appendChild(fullBtn);
        actions.appendChild(resetBtn);
        actions.appendChild(saveBtn);
        topRow.appendChild(txt);
        topRow.appendChild(actions);

        const track = document.createElement("div");
        track.className = "vidub-progress-track";
        const fill = document.createElement("div");
        fill.id = "vidub-progress-fill";
        fill.className = "vidub-progress-fill";
        track.appendChild(fill);

        toast.appendChild(topRow);
        toast.appendChild(track);
        player.appendChild(toast);
        state.toastEl = toast;
        state.toastTextEl = txt;
        state.progressTrackEl = track;
        state.progressFillEl = fill;
        state.fullProcessBtn = fullBtn;
        state.skipWaitBtn = skipWaitBtn;
        state.resetCacheBtn = resetBtn;
      } else {
        state.toastEl = document.getElementById("vidub-live-toast");
        state.toastTextEl = state.toastEl.querySelector(".vidub-toast-text") || state.toastEl.querySelector("span");
        state.progressFillEl = document.getElementById("vidub-progress-fill") || state.progressFillEl;
        state.fullProcessBtn = document.getElementById("vidub-full-process-btn") || state.fullProcessBtn;
        state.skipWaitBtn = document.getElementById("vidub-skip-wait-btn") || state.skipWaitBtn;
        state.resetCacheBtn = document.getElementById("vidub-reset-cache-btn") || state.resetCacheBtn;
      }

      ensureSubtitleOverlay(player);
      if (typeof bindVideoFn === "function") {
        bindVideoFn(video);
      }
      return true;
    }

    return {
      ensurePlayerElements,
      updateBtnState,
      showToast,
      hideToast,
      updateProgress,
      updateTimelineMarkers,
      applySubtitleStyle,
      setSubtitle,
      refreshSubtitle,
    };
  }

  const api = { createUIOverlay };
  if (typeof window !== "undefined") {
    window.ViDubUI = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.ViDubUI = api;
  }
})();
