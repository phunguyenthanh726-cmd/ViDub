(() => {
  const MAX_FRAME_WIDTH = 960;
  const FRAME_JPEG_QUALITY = 0.72;
  const QUICK_CHIPS = [
    "Giải thích đoạn vừa rồi",
    "Tóm tắt sơ đồ này",
    "Cho ví dụ dễ hiểu hơn",
  ];

  function stripDataUrlPrefix(dataUrl) {
    if (typeof dataUrl !== "string") return null;
    const idx = dataUrl.indexOf("base64,");
    return idx >= 0 ? dataUrl.slice(idx + 7) : dataUrl;
  }

  function base64ToAudioUrl(b64) {
    try {
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) {
        bytes[i] = bin.charCodeAt(i);
      }
      if (typeof Blob !== "undefined" && typeof URL !== "undefined" && typeof URL.createObjectURL === "function") {
        return URL.createObjectURL(new Blob([bytes], { type: "audio/mpeg" }));
      }
    } catch {
      // Fallback to data URL
    }
    return `data:audio/mpeg;base64,${b64}`;
  }

  function revokeUrlIfBlob(url) {
    if (typeof url === "string" && url.startsWith("blob:") && typeof URL !== "undefined" && typeof URL.revokeObjectURL === "function") {
      try {
        URL.revokeObjectURL(url);
      } catch {
        // Ignore revoke errors
      }
    }
  }

  function createAskOverlay(state, hooks = {}) {
    const Shared =
      (typeof window !== "undefined" && window.ViDubShared) ||
      (typeof globalThis !== "undefined" && globalThis.ViDubShared) ||
      null;
    const sendBg = hooks.sendBg || (Shared && Shared.sendBg) || (() => Promise.resolve({ ok: false }));

    let isOpen = false;
    let wasPlayingBeforeAsk = false;
    let inFlight = false;
    let capturePromise = null;
    let capturedDataUrl = null;
    let capturedBase64 = null;
    let attachFrame = true;

    let askAudio = null; // Created lazily on first answer audio so Audio[0] stays dubAudio
    let askAudioUrl = null;

    let overlayEl = null;
    let thumbRowEl = null;
    let thumbImgEl = null;
    let attachCheckboxEl = null;
    let frameNoteEl = null;
    let inputEl = null;
    let submitBtnEl = null;
    let answerBoxEl = null;
    let metaEl = null;
    let answerTextEl = null;
    let audioBtnEl = null;

    function stopAskAudio() {
      if (askAudio) {
        try {
          askAudio.pause();
          askAudio.onended = null;
          askAudio.onerror = null;
          if (typeof askAudio.removeAttribute === "function") {
            askAudio.removeAttribute("src");
          } else {
            askAudio.src = "";
          }
        } catch {
          // Ignore audio stop errors
        }
      }
      if (askAudioUrl) {
        revokeUrlIfBlob(askAudioUrl);
        askAudioUrl = null;
      }
      if (audioBtnEl) {
        audioBtnEl.textContent = "🔊 Nghe lại";
      }
    }

    function playAnswerAudio(audioBase64) {
      stopAskAudio();
      if (!audioBase64 || typeof Audio === "undefined") {
        if (audioBtnEl) audioBtnEl.classList.add("hidden");
        return;
      }
      askAudioUrl = base64ToAudioUrl(audioBase64);
      if (!askAudio) {
        askAudio = new Audio();
        askAudio.preload = "auto";
      }
      askAudio.src = askAudioUrl;
      askAudio.muted = Boolean(state.videoEl && state.videoEl.muted);
      const base = Number.isFinite(state.baseVolume) ? state.baseVolume : 1.0;
      askAudio.volume = base <= 0.001 ? 0 : Math.max(0.15, Math.min(1, base));

      if (audioBtnEl) {
        audioBtnEl.classList.remove("hidden");
        audioBtnEl.textContent = "⏹ Dừng đọc";
      }
      askAudio.onended = () => {
        if (audioBtnEl) audioBtnEl.textContent = "🔊 Nghe lại";
      };
      askAudio.onerror = () => {
        if (audioBtnEl) audioBtnEl.textContent = "🔊 Nghe lại";
      };
      try {
        const p = askAudio.play();
        if (p && typeof p.catch === "function") {
          p.catch(() => {
            if (audioBtnEl) audioBtnEl.textContent = "🔊 Nghe lại";
          });
        }
      } catch {
        if (audioBtnEl) audioBtnEl.textContent = "🔊 Nghe lại";
      }
    }

    function cropTabCaptureToVideo(tabDataUrl, videoEl) {
      return new Promise((resolve) => {
        if (
          !tabDataUrl ||
          !videoEl ||
          typeof Image === "undefined" ||
          typeof videoEl.getBoundingClientRect !== "function"
        ) {
          resolve(tabDataUrl);
          return;
        }
        const rect = videoEl.getBoundingClientRect();
        if (!rect || rect.width <= 10 || rect.height <= 10) {
          resolve(tabDataUrl);
          return;
        }
        try {
          const img = new Image();
          img.onload = () => {
            try {
              const dpr = Number(typeof window !== "undefined" && window.devicePixelRatio ? window.devicePixelRatio : 1);
              const sx = Math.max(0, Math.round(rect.left * dpr));
              const sy = Math.max(0, Math.round(rect.top * dpr));
              const sw = Math.min(img.width - sx, Math.round(rect.width * dpr));
              const sh = Math.min(img.height - sy, Math.round(rect.height * dpr));
              if (sw <= 10 || sh <= 10) {
                resolve(tabDataUrl);
                return;
              }
              const scale = sw > MAX_FRAME_WIDTH ? MAX_FRAME_WIDTH / sw : 1;
              const tw = Math.max(1, Math.round(sw * scale));
              const th = Math.max(1, Math.round(sh * scale));
              const canvas = document.createElement("canvas");
              canvas.width = tw;
              canvas.height = th;
              const ctx = typeof canvas.getContext === "function" ? canvas.getContext("2d") : null;
              if (!ctx) {
                resolve(tabDataUrl);
                return;
              }
              ctx.drawImage(img, sx, sy, sw, sh, 0, 0, tw, th);
              const cropped = canvas.toDataURL("image/jpeg", FRAME_JPEG_QUALITY);
              resolve(cropped || tabDataUrl);
            } catch {
              resolve(tabDataUrl);
            }
          };
          img.onerror = () => resolve(tabDataUrl);
          img.src = tabDataUrl;
        } catch {
          resolve(tabDataUrl);
        }
      });
    }

    async function captureCurrentFrame(videoEl) {
      if (!videoEl) return { dataUrl: null, base64: null };

      // 1. Primary path: direct offscreen <canvas> JPEG frame capture
      let securityOrCanvasFailed = false;
      try {
        const canvas = document.createElement("canvas");
        const vw = Number(videoEl.videoWidth || 0) || 960;
        const vh = Number(videoEl.videoHeight || 0) || 540;
        const scale = vw > MAX_FRAME_WIDTH ? MAX_FRAME_WIDTH / vw : 1;
        canvas.width = Math.max(1, Math.round(vw * scale));
        canvas.height = Math.max(1, Math.round(vh * scale));
        const ctx = typeof canvas.getContext === "function" ? canvas.getContext("2d") : null;
        if (ctx && typeof ctx.drawImage === "function" && typeof canvas.toDataURL === "function") {
          ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
          const dataUrl = canvas.toDataURL("image/jpeg", FRAME_JPEG_QUALITY);
          if (typeof dataUrl === "string" && dataUrl.startsWith("data:image/")) {
            return { dataUrl, base64: stripDataUrlPrefix(dataUrl) };
          }
        }
        securityOrCanvasFailed = true;
      } catch {
        // SecurityError (DRM/CORS tainted canvas) or unsupported canvas -> fall back to tab capture
        securityOrCanvasFailed = true;
      }

      // 2. Fallback path: chrome.tabs.captureVisibleTab + crop to video rect
      if (securityOrCanvasFailed) {
        try {
          const tabRes = await sendBg({ type: "VIDUB_CAPTURE_TAB" });
          if (tabRes && tabRes.ok && tabRes.dataUrl) {
            const croppedUrl = await cropTabCaptureToVideo(tabRes.dataUrl, videoEl);
            return { dataUrl: croppedUrl, base64: stripDataUrlPrefix(croppedUrl) };
          }
        } catch {
          // Proceed text-only if capture fails
        }
      }

      return { dataUrl: null, base64: null };
    }

    function updateFramePreviewUI() {
      if (!thumbRowEl || !thumbImgEl || !frameNoteEl) return;
      if (capturedDataUrl) {
        thumbImgEl.src = capturedDataUrl;
        thumbImgEl.classList.remove("hidden");
        thumbRowEl.classList.remove("no-frame");
        frameNoteEl.textContent = "👁 Đính kèm ảnh sơ đồ khung hình hiện tại";
        if (attachCheckboxEl) {
          attachCheckboxEl.disabled = false;
          attachCheckboxEl.checked = attachFrame;
        }
      } else {
        thumbImgEl.src = "";
        thumbImgEl.classList.add("hidden");
        thumbRowEl.classList.add("no-frame");
        frameNoteEl.textContent = "📝 Chưa chụp được khung hình — sẽ hỏi theo ngữ cảnh lời thoại";
        if (attachCheckboxEl) {
          attachCheckboxEl.checked = false;
          attachCheckboxEl.disabled = true;
        }
      }
    }

    function showAnswerState({ meta = "", text = "", isError = false, audioBase64 = null } = {}) {
      if (!answerBoxEl || !answerTextEl || !metaEl) return;
      answerBoxEl.classList.remove("hidden", "error");
      if (isError) answerBoxEl.classList.add("error");
      metaEl.textContent = meta;
      answerTextEl.textContent = text;
      if (audioBase64) {
        playAnswerAudio(audioBase64);
      } else {
        stopAskAudio();
        if (audioBtnEl) audioBtnEl.classList.add("hidden");
      }
    }

    async function submitQuestion(rawQuestion) {
      const question = String(rawQuestion !== undefined ? rawQuestion : inputEl ? inputEl.value : "").trim();
      if (!question || inFlight) return;
      if (inputEl) inputEl.value = question;

      if (!state.sessionId) {
        showAnswerState({
          meta: "⚠️ Chưa bật thuyết minh trực tiếp",
          text: "Hãy bấm nút 🇻🇳 Thuyết minh trước để ViDub AI đọc được ngữ cảnh lời thoại video.",
          isError: true,
        });
        return;
      }

      inFlight = true;
      if (submitBtnEl) {
        submitBtnEl.disabled = true;
        submitBtnEl.textContent = "Đang hỏi...";
      }
      showAnswerState({
        meta: attachFrame && capturedBase64 ? "👁 Đang phân tích sơ đồ & lời thoại..." : "⏳ Đang suy nghĩ...",
        text: "Đang hỏi ViDub AI...",
      });

      try {
        if (capturePromise) {
          await capturePromise;
        }
        const video = state.videoEl || document.querySelector("video.html5-main-video");
        const currentTime = video ? Math.max(0, Number(video.currentTime || 0)) : 0;
        const res = await sendBg({
          type: "VIDUB_ASK",
          sessionId: state.sessionId,
          serverUrl: state.settings.serverUrl,
          payload: {
            question,
            current_time: currentTime,
            image_base64: attachFrame && capturedBase64 ? capturedBase64 : null,
            voice: state.settings.voice,
            speak_answer: true,
            llm_base_url: state.settings.llmBaseUrl || null,
            llm_model: state.settings.llmModel || null,
            llm_api_key: state.settings.llmApiKey || null,
          },
        });

        if (!isOpen) return;

        if (!res || !res.ok || !res.data) {
          showAnswerState({
            meta: "❌ Không thể trả lời",
            text: (res && res.error) || "Lỗi khi gọi ViDub AI. Kiểm tra lại LLM API key trong Popup.",
            isError: true,
          });
          return;
        }

        const data = res.data;
        const cuesCount = Number(data.context_cues_used || 0);
        const visionLabel = data.used_image ? "👁 Đã nhìn ảnh khung hình" : "📝 Theo ngữ cảnh lời thoại";
        const metaText = cuesCount > 0 ? `${visionLabel} • ${cuesCount} câu gần nhất` : visionLabel;
        showAnswerState({
          meta: metaText,
          text: String(data.answer_vi || "").trim() || "Không có nội dung trả lời.",
          isError: false,
          audioBase64: data.audio_base64 || null,
        });
      } catch (err) {
        if (!isOpen) return;
        showAnswerState({
          meta: "❌ Lỗi kết nối",
          text: err && err.message ? err.message : String(err),
          isError: true,
        });
      } finally {
        inFlight = false;
        if (submitBtnEl) {
          submitBtnEl.disabled = false;
          submitBtnEl.textContent = "Hỏi AI";
        }
      }
    }

    function ensureOverlayDOM(player) {
      if (overlayEl && document.getElementById("vidub-ask-overlay")) {
        return overlayEl;
      }

      const card = document.createElement("div");
      card.id = "vidub-ask-overlay";
      card.className = "vidub-ask-overlay hidden";

      // Block YouTube player shortcuts while interacting inside Ask card
      const stopKeyBubble = (ev) => {
        if (ev && String(ev.key || "").toLowerCase() === "escape") {
          if (typeof ev.preventDefault === "function") ev.preventDefault();
          if (typeof ev.stopPropagation === "function") ev.stopPropagation();
          close({ resume: true });
          return;
        }
        if (ev && typeof ev.stopPropagation === "function") {
          ev.stopPropagation();
        }
      };
      card.addEventListener("keydown", stopKeyBubble);
      card.addEventListener("keyup", (ev) => {
        if (ev && typeof ev.stopPropagation === "function") ev.stopPropagation();
      });
      card.addEventListener("keypress", (ev) => {
        if (ev && typeof ev.stopPropagation === "function") ev.stopPropagation();
      });
      card.addEventListener("click", (ev) => {
        if (ev && typeof ev.stopPropagation === "function") ev.stopPropagation();
      });

      // Header
      const header = document.createElement("div");
      header.className = "vidub-ask-header";

      const title = document.createElement("div");
      title.className = "vidub-ask-title";
      title.textContent = "🤖 Hỏi AI ViDub (Pause-to-Ask)";

      const closeBtn = document.createElement("button");
      closeBtn.id = "vidub-ask-close";
      closeBtn.type = "button";
      closeBtn.className = "vidub-ask-close";
      closeBtn.title = "Đóng & tiếp tục xem (Esc)";
      closeBtn.textContent = "✕";
      closeBtn.addEventListener("click", () => close({ resume: true }));

      header.appendChild(title);
      header.appendChild(closeBtn);

      // Captured Frame Preview Row
      thumbRowEl = document.createElement("div");
      thumbRowEl.className = "vidub-ask-frame-row";

      thumbImgEl = document.createElement("img");
      thumbImgEl.id = "vidub-ask-thumb";
      thumbImgEl.className = "vidub-ask-thumb hidden";
      thumbImgEl.alt = "Khung hình video hiện tại";

      const frameMeta = document.createElement("label");
      frameMeta.className = "vidub-ask-frame-label";

      attachCheckboxEl = document.createElement("input");
      attachCheckboxEl.id = "vidub-ask-attach";
      attachCheckboxEl.type = "checkbox";
      attachCheckboxEl.checked = true;
      attachCheckboxEl.addEventListener("change", () => {
        attachFrame = Boolean(attachCheckboxEl.checked);
      });

      frameNoteEl = document.createElement("span");
      frameNoteEl.textContent = "👁 Đính kèm ảnh sơ đồ khung hình hiện tại";

      frameMeta.appendChild(attachCheckboxEl);
      frameMeta.appendChild(frameNoteEl);
      thumbRowEl.appendChild(thumbImgEl);
      thumbRowEl.appendChild(frameMeta);

      // Quick-ask Chips
      const chipsRow = document.createElement("div");
      chipsRow.className = "vidub-ask-chips";
      for (const chipText of QUICK_CHIPS) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "vidub-ask-chip";
        chip.textContent = chipText;
        chip.addEventListener("click", () => submitQuestion(chipText));
        chipsRow.appendChild(chip);
      }

      // Question Input Row
      const form = document.createElement("form");
      form.className = "vidub-ask-form";
      form.addEventListener("submit", (ev) => {
        if (ev && typeof ev.preventDefault === "function") ev.preventDefault();
        submitQuestion();
      });

      inputEl = document.createElement("input");
      inputEl.id = "vidub-ask-input";
      inputEl.type = "text";
      inputEl.className = "vidub-ask-input";
      inputEl.placeholder = "Hỏi về đoạn vừa nghe hoặc sơ đồ trên màn hình...";

      submitBtnEl = document.createElement("button");
      submitBtnEl.id = "vidub-ask-submit";
      submitBtnEl.type = "submit";
      submitBtnEl.className = "vidub-ask-send";
      submitBtnEl.textContent = "Hỏi AI";
      submitBtnEl.addEventListener("click", (ev) => {
        // Ensure click works both in real DOM and minimal VM tests without form submit dispatch
        if (ev && typeof ev.preventDefault === "function") ev.preventDefault();
        submitQuestion();
      });

      form.appendChild(inputEl);
      form.appendChild(submitBtnEl);

      // Answer Box
      answerBoxEl = document.createElement("div");
      answerBoxEl.id = "vidub-ask-answer";
      answerBoxEl.className = "vidub-ask-answer hidden";

      const answerTop = document.createElement("div");
      answerTop.className = "vidub-ask-answer-top";

      metaEl = document.createElement("span");
      metaEl.id = "vidub-ask-meta";
      metaEl.className = "vidub-ask-meta";

      audioBtnEl = document.createElement("button");
      audioBtnEl.id = "vidub-ask-audio-btn";
      audioBtnEl.type = "button";
      audioBtnEl.className = "vidub-ask-audio-btn hidden";
      audioBtnEl.textContent = "🔊 Nghe lại";
      audioBtnEl.addEventListener("click", () => {
        if (!askAudio || !askAudioUrl) return;
        if (!askAudio.paused) {
          askAudio.pause();
          audioBtnEl.textContent = "🔊 Nghe lại";
        } else {
          askAudio.currentTime = 0;
          audioBtnEl.textContent = "⏹ Dừng đọc";
          try {
            const p = askAudio.play();
            if (p && typeof p.catch === "function") p.catch(() => {});
          } catch {
            // Ignore play errors
          }
        }
      });

      answerTop.appendChild(metaEl);
      answerTop.appendChild(audioBtnEl);

      answerTextEl = document.createElement("div");
      answerTextEl.id = "vidub-ask-answer-text";
      answerTextEl.className = "vidub-ask-answer-text";

      answerBoxEl.appendChild(answerTop);
      answerBoxEl.appendChild(answerTextEl);

      // Footer
      const footer = document.createElement("div");
      footer.className = "vidub-ask-footer";

      const resumeBtn = document.createElement("button");
      resumeBtn.id = "vidub-ask-resume";
      resumeBtn.type = "button";
      resumeBtn.className = "vidub-ask-resume";
      resumeBtn.textContent = "▶ Tiếp tục xem (Esc)";
      resumeBtn.addEventListener("click", () => close({ resume: true, forceResume: true }));

      footer.appendChild(resumeBtn);

      card.appendChild(header);
      card.appendChild(thumbRowEl);
      card.appendChild(chipsRow);
      card.appendChild(form);
      card.appendChild(answerBoxEl);
      card.appendChild(footer);

      player.appendChild(card);
      overlayEl = card;
      return card;
    }

    function open() {
      const player = state.playerEl || document.querySelector("#movie_player");
      const video = state.videoEl || document.querySelector("video.html5-main-video");
      if (!player) return false;

      ensureOverlayDOM(player);
      if (isOpen) {
        if (inputEl && typeof inputEl.focus === "function") inputEl.focus();
        return true;
      }

      isOpen = true;
      wasPlayingBeforeAsk = Boolean(video && !video.paused && !video.ended);
      attachFrame = true;
      capturedDataUrl = null;
      capturedBase64 = null;
      stopAskAudio();

      if (video && typeof video.pause === "function") {
        video.pause();
      }
      if (state.dubAudio && !state.dubAudio.paused) {
        state.dubAudio.pause();
      }

      if (answerBoxEl) answerBoxEl.classList.add("hidden");
      if (inputEl) inputEl.value = "";
      if (attachCheckboxEl) attachCheckboxEl.checked = true;
      if (frameNoteEl) frameNoteEl.textContent = "👁 Đang chụp khung hình hiện tại...";
      overlayEl.classList.remove("hidden");

      capturePromise = captureCurrentFrame(video).then((result) => {
        if (!isOpen) return result;
        capturedDataUrl = result.dataUrl;
        capturedBase64 = result.base64;
        updateFramePreviewUI();
        return result;
      });

      if (inputEl && typeof inputEl.focus === "function") {
        setTimeout(() => {
          if (isOpen && inputEl && typeof inputEl.focus === "function") inputEl.focus();
        }, 0);
      }
      return true;
    }

    function close({ resume = true, forceResume = false } = {}) {
      if (!isOpen) return;
      isOpen = false;
      capturePromise = null;
      stopAskAudio();
      if (overlayEl) {
        overlayEl.classList.add("hidden");
      }
      const video = state.videoEl || document.querySelector("video.html5-main-video");
      if (resume && (wasPlayingBeforeAsk || forceResume) && video && typeof video.play === "function") {
        try {
          const p = video.play();
          if (p && typeof p.catch === "function") p.catch(() => {});
        } catch {
          // Ignore resume errors
        }
      }
      wasPlayingBeforeAsk = false;
    }

    return {
      open,
      close,
      submitQuestion,
      captureCurrentFrame,
      isOpen: () => isOpen,
    };
  }

  const api = { createAskOverlay };
  if (typeof window !== "undefined") {
    window.ViDubAsk = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.ViDubAsk = api;
  }
})();
