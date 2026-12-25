(() => {
  const DEFAULT_SETTINGS = {
    serverUrl: "http://127.0.0.1:8000",
    voice: "vi-VN-HoaiMyNeural",
    sourceMode: "manual_subs_first",
    whisperModel: "base",
    translatorPreset: "free",
    translator: "free",
    llmBaseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    llmModel: "gemini-3.5-flash-lite",
    llmApiKey: "",
    bgVolume: 0.15,
    maxSpeed: 1.35,
    showSubtitles: true,
  };

  const state = {
    active: false,
    sessionId: null,
    videoId: null,
    videoUrl: null,
    settings: { ...DEFAULT_SETTINGS },
    cues: [], // sorted by start
    cueIds: new Set(),
    lastSeq: -1,
    playedCueIds: new Set(),
    audioCache: new Map(), // cueId -> blobUrl (or dataUrl fallback)
    prefetchInFlight: new Set(),
    fetchFailures: new Map(), // cueId -> attempt count
    activeCue: null,
    dubAudio: new Audio(),
    pollTimer: null,
    tickTimer: null,
    heartbeatTimer: null,
    seekDebounceTimer: null,
    toastFadeTimer: null,
    lastToastKey: "",
    volumeRafId: null,
    baseVolume: 1.0,
    isDucked: false,
    lastProgrammaticVolume: null,
    lastProgrammaticVolumeAt: 0,
    lastAutoRecoverAt: 0,
    startSeq: 0,
    playerEl: null,
    videoEl: null,
    ytBtn: null,
    toastEl: null,
    toastTextEl: null,
    subOverlayEl: null,
    boundVideoEl: null,
  };

  state.dubAudio.preload = "auto";
  state.dubAudio.preservesPitch = true;

  function sendBg(msg) {
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage(msg, (resp) => {
          if (chrome.runtime.lastError) {
            resolve({ ok: false, error: chrome.runtime.lastError.message });
          } else {
            resolve(resp || { ok: false, error: "Không nhận được phản hồi từ extension." });
          }
        });
      } catch (err) {
        resolve({ ok: false, error: err && err.message ? err.message : String(err) });
      }
    });
  }

  function normalizeLoadedSettings(stored) {
    const merged = { ...DEFAULT_SETTINGS, ...(stored || {}) };
    if (
      merged.llmModel === "gemini-2.5-flash" &&
      (!merged.llmBaseUrl || String(merged.llmBaseUrl).includes("generativelanguage.googleapis.com"))
    ) {
      merged.llmModel = "gemini-3.5-flash-lite";
    }
    return merged;
  }

  async function loadSettings() {
    try {
      const stored = await chrome.storage.local.get(DEFAULT_SETTINGS);
      state.settings = normalizeLoadedSettings(stored);
      if (state.settings.translator === "llm" && !state.settings.llmApiKey && !isLocalUrl(state.settings.llmBaseUrl)) {
        // Keep user selection; backend will check env key or report cleanly
      }
    } catch {
      state.settings = { ...DEFAULT_SETTINGS };
    }
  }

  function isLocalUrl(url) {
    try {
      const host = new URL(url).hostname.toLowerCase();
      return host === "localhost" || host === "127.0.0.1" || host === "::1";
    } catch {
      return false;
    }
  }

  function getCurrentYouTubeVideoId() {
    try {
      const u = new URL(window.location.href);
      if (u.pathname === "/watch") return u.searchParams.get("v");
      if (u.pathname.startsWith("/shorts/") || u.pathname.startsWith("/live/")) {
        return u.pathname.split("/")[2] || null;
      }
      return null;
    } catch {
      return null;
    }
  }

  function getYouTubeTitle() {
    const el =
      document.querySelector("h1.ytd-watch-metadata yt-formatted-string") ||
      document.querySelector("h1.title yt-formatted-string") ||
      document.querySelector("#title h1");
    return (el ? el.textContent : document.title || "").replace(/\s*-\s*YouTube$/i, "").trim();
  }

  function getYouTubeChannel() {
    const el = document.querySelector("#owner #channel-name a") || document.querySelector("ytd-channel-name a");
    return (el ? el.textContent : "").trim();
  }

  // ---- Smooth 60fps Volume Ducking (avoids createMediaElementSource MSE silence!) ----
  function isAdPlaying() {
    return Boolean(
      state.playerEl &&
        (state.playerEl.classList.contains("ad-showing") ||
          state.playerEl.classList.contains("ad-interrupting"))
    );
  }

  function setVideoVolumeInternal(vol) {
    const video = state.videoEl;
    if (!video) return;
    const clamped = Math.max(0, Math.min(1, vol));
    state.lastProgrammaticVolume = clamped;
    state.lastProgrammaticVolumeAt = performance.now();
    video.volume = clamped;
  }

  function smoothRampVolume(targetVol, durationMs) {
    const video = state.videoEl;
    if (!video) return;
    if (state.volumeRafId !== null) {
      cancelAnimationFrame(state.volumeRafId);
      state.volumeRafId = null;
    }

    const startVol = video.volume;
    const clampedTarget = Math.max(0, Math.min(1, targetVol));
    if (Math.abs(startVol - clampedTarget) < 0.005 || durationMs <= 0) {
      setVideoVolumeInternal(clampedTarget);
      return;
    }

    const startTime = performance.now();
    function step(now) {
      const elapsed = now - startTime;
      const t = Math.min(1, elapsed / durationMs);
      const eased = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      setVideoVolumeInternal(startVol + (clampedTarget - startVol) * eased);
      if (t < 1) {
        state.volumeRafId = requestAnimationFrame(step);
      } else {
        state.volumeRafId = null;
      }
    }
    state.volumeRafId = requestAnimationFrame(step);
  }

  function getEffectiveDubVolume() {
    const base = Number.isFinite(state.baseVolume) ? state.baseVolume : 1.0;
    if (base <= 0.001) return 0;
    return Math.max(0.05, Math.min(1, base));
  }

  function duckOriginal() {
    if (!state.videoEl) return;
    if (!state.isDucked) {
      if (state.volumeRafId === null) {
        state.baseVolume = state.videoEl.volume;
      }
      state.isDucked = true;
    }
    state.dubAudio.muted = Boolean(state.videoEl.muted);
    state.dubAudio.volume = getEffectiveDubVolume();
    const target = state.baseVolume * Math.max(0, Math.min(1, Number(state.settings.bgVolume ?? 0.15)));
    smoothRampVolume(target, 80);
  }

  function restoreOriginal() {
    if (!state.videoEl || !state.isDucked) return;
    state.isDucked = false;
    smoothRampVolume(state.baseVolume, 280);
  }

  // ---- UI Injection ----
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
  }

  function setSubtitleText(text) {
    if (!state.subOverlayEl) return;
    if (!state.settings.showSubtitles || !text) {
      state.subOverlayEl.classList.add("hidden");
      state.subOverlayEl.textContent = "";
    } else {
      state.subOverlayEl.textContent = text;
      state.subOverlayEl.classList.remove("hidden");
    }
  }

  function ensurePlayerElements() {
    const video = document.querySelector("video.html5-main-video");
    const player = document.querySelector("#movie_player");
    const rightControls = document.querySelector(".ytp-right-controls");
    if (!video || !player || !rightControls) return false;

    state.videoEl = video;
    state.playerEl = player;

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
        ev.stopPropagation();
        toggleLiveDub();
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

      const txt = document.createElement("span");
      txt.textContent = "";

      const saveBtn = document.createElement("button");
      saveBtn.type = "button";
      saveBtn.className = "vidub-toast-action";
      saveBtn.textContent = "💾 Lưu MP4";
      saveBtn.title = "Xuất video đã thuyết minh thành file MP4 trong ViDub Studio";
      saveBtn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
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

      toast.appendChild(txt);
      toast.appendChild(saveBtn);
      player.appendChild(toast);
      state.toastEl = toast;
      state.toastTextEl = txt;
    } else {
      state.toastEl = document.getElementById("vidub-live-toast");
      state.toastTextEl = state.toastEl.querySelector("span");
    }

    if (!document.getElementById("vidub-sub-overlay")) {
      const sub = document.createElement("div");
      sub.id = "vidub-sub-overlay";
      sub.className = "vidub-sub-overlay hidden";
      player.appendChild(sub);
      state.subOverlayEl = sub;
    } else {
      state.subOverlayEl = document.getElementById("vidub-sub-overlay");
    }

    bindVideoEvents(video);
    return true;
  }

  function bindVideoEvents(video) {
    if (state.boundVideoEl === video) return;
    state.boundVideoEl = video;

    video.addEventListener("volumechange", () => {
      if (state.active) {
        state.dubAudio.muted = Boolean(video.muted);
      }
      const now = performance.now();
      const isProgrammatic =
        state.volumeRafId !== null ||
        (state.lastProgrammaticVolume !== null &&
          Math.abs(video.volume - state.lastProgrammaticVolume) < 0.025 &&
          now - state.lastProgrammaticVolumeAt < 320);
      if (isProgrammatic) return;

      if (!state.isDucked) {
        state.baseVolume = video.volume;
        if (state.active) {
          state.dubAudio.volume = getEffectiveDubVolume();
        }
      } else if (state.active) {
        const bgRatio = Math.max(0.05, Math.min(1, Number(state.settings.bgVolume ?? 0.15)));
        if (video.volume <= 0.01 && state.baseVolume * bgRatio > 0.04) {
          state.baseVolume = 0;
          state.dubAudio.volume = 0;
        } else if (video.volume > state.baseVolume * bgRatio + 0.08) {
          state.baseVolume = Math.max(0, Math.min(1, video.volume));
          state.dubAudio.volume = getEffectiveDubVolume();
        }
      }
    });

    video.addEventListener("pause", () => {
      if (!state.active) return;
      state.dubAudio.pause();
    });

    video.addEventListener("waiting", () => {
      if (!state.active) return;
      if (!state.dubAudio.paused) state.dubAudio.pause();
    });

    video.addEventListener("ended", () => {
      if (!state.active) return;
      stopActiveCue();
    });

    video.addEventListener("play", () => {
      if (!state.active || isAdPlaying()) return;
      if (state.activeCue && state.dubAudio.src && state.dubAudio.ended === false) {
        state.dubAudio.play().catch(() => stopActiveCue());
      }
    });

    video.addEventListener("playing", () => {
      if (!state.active || isAdPlaying()) return;
      if (state.activeCue && state.dubAudio.src && state.dubAudio.paused && state.dubAudio.ended === false) {
        state.dubAudio.play().catch(() => stopActiveCue());
      }
    });

    video.addEventListener("ratechange", () => {
      if (!state.active || !state.activeCue) return;
      updateLivePlaybackRate(state.activeCue);
    });

    video.addEventListener("seeking", () => {
      if (!state.active || isAdPlaying()) return;
      stopActiveCue();
    });

    video.addEventListener("seeked", () => {
      if (!state.active || !state.sessionId || isAdPlaying()) return;
      const t = video.currentTime;
      stopActiveCue();
      for (const cue of state.cues) {
        if (cue.end >= t - 0.3) {
          state.playedCueIds.delete(cue.cue_id);
          state.fetchFailures.delete(cue.cue_id);
        }
      }
      prefetchUpcoming();

      if (state.seekDebounceTimer) clearTimeout(state.seekDebounceTimer);
      const currentSession = state.sessionId;
      state.seekDebounceTimer = setTimeout(() => {
        if (!state.active || state.sessionId !== currentSession || !state.videoEl || isAdPlaying()) return;
        const seekPos = state.videoEl.currentTime;
        sendBg({
          type: "VIDUB_SEEK",
          sessionId: currentSession,
          serverUrl: state.settings.serverUrl,
          payload: {
            position: seekPos,
            playback_rate: state.videoEl.playbackRate || 1.0,
            force_rebuffer: true,
          },
        }).then((res) => {
          if (!state.active || state.sessionId !== currentSession) return;
          if (res.ok && res.data) {
            ingestCues(res.data.cues || []);
            if (res.data.session && res.data.session.status === "buffering") {
              updateBtnState("buffering");
              showToast(res.data.session.message || `Đang đồng bộ tại ${Math.floor(seekPos)}s...`, { force: true });
              schedulePoll(150);
            }
          }
        });
      }, 120);
    });
  }

  // ---- Audio Prefetch & Playback Sync ----
  function base64ToBlobUrl(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) {
      bytes[i] = bin.charCodeAt(i);
    }
    return URL.createObjectURL(new Blob([bytes], { type: "audio/mpeg" }));
  }

  function clearAudioCache() {
    for (const url of state.audioCache.values()) {
      if (typeof url === "string" && url.startsWith("blob:")) {
        try {
          URL.revokeObjectURL(url);
        } catch {
          // Ignore revoke error
        }
      }
    }
    state.audioCache.clear();
  }

  function evictStaleAudioCache(currentTime) {
    if (state.audioCache.size <= 80) return;
    const activeId = state.activeCue ? state.activeCue.cue_id : null;
    for (const cue of state.cues) {
      if (state.audioCache.size <= 60) break;
      if (cue.cue_id === activeId) continue;
      if (cue.end < currentTime - 120 && state.audioCache.has(cue.cue_id)) {
        const url = state.audioCache.get(cue.cue_id);
        state.audioCache.delete(cue.cue_id);
        if (typeof url === "string" && url.startsWith("blob:")) {
          try {
            URL.revokeObjectURL(url);
          } catch {
            // Ignore revoke error
          }
        }
      }
    }
  }

  function stopActiveCue() {
    state.dubAudio.pause();
    state.dubAudio.onended = null;
    state.dubAudio.onerror = null;
    state.dubAudio.removeAttribute("src");
    state.activeCue = null;
    setSubtitleText("");
    restoreOriginal();
  }

  function ingestCues(newCues) {
    if (!Array.isArray(newCues) || newCues.length === 0) return;
    let added = false;
    for (const cue of newCues) {
      if (!cue || !cue.cue_id) continue;
      if (cue.seq > state.lastSeq) state.lastSeq = cue.seq;
      if (state.cueIds.has(cue.cue_id)) continue;
      state.cueIds.add(cue.cue_id);
      state.cues.push(cue);
      added = true;
    }
    if (added) {
      state.cues.sort((a, b) => a.start - b.start || a.end - b.end);
      prefetchUpcoming();
    }
  }

  function prefetchUpcoming() {
    if (!state.active || !state.sessionId || !state.videoEl || isAdPlaying()) return;
    const t = state.videoEl.currentTime;
    evictStaleAudioCache(t);
    const upcoming = state.cues
      .filter(
        (c) =>
          c.audio_ready &&
          c.end >= t - 0.5 &&
          !state.audioCache.has(c.cue_id) &&
          !state.prefetchInFlight.has(c.cue_id) &&
          (state.fetchFailures.get(c.cue_id) || 0) < 3
      )
      .slice(0, 3);

    for (const cue of upcoming) {
      state.prefetchInFlight.add(cue.cue_id);
      const currentSession = state.sessionId;
      sendBg({
        type: "VIDUB_FETCH_AUDIO",
        sessionId: currentSession,
        cueId: cue.cue_id,
        serverUrl: state.settings.serverUrl,
      }).then((res) => {
        state.prefetchInFlight.delete(cue.cue_id);
        if (state.sessionId !== currentSession) return;
        if (res.ok && (res.base64 || res.dataUrl)) {
          try {
            const mediaUrl = res.base64 ? base64ToBlobUrl(res.base64) : res.dataUrl;
            state.audioCache.set(cue.cue_id, mediaUrl);
            state.fetchFailures.delete(cue.cue_id);
          } catch {
            if (res.dataUrl) state.audioCache.set(cue.cue_id, res.dataUrl);
          }
        } else {
          state.fetchFailures.set(cue.cue_id, (state.fetchFailures.get(cue.cue_id) || 0) + 1);
        }
      });
    }
  }

  function getNextCueAfter(cue) {
    const idx = state.cues.findIndex((c) => c.cue_id === cue.cue_id);
    if (idx >= 0 && idx + 1 < state.cues.length) return state.cues[idx + 1];
    return null;
  }

  function updateLivePlaybackRate(cue, fromStart = false) {
    if (!state.videoEl) return;
    const ytRate = Math.max(0.5, Math.min(2.5, Number(state.videoEl.playbackRate || 1.0)));
    const nextCue = getNextCueAfter(cue);
    const t = state.videoEl.currentTime;
    const slotEnd = nextCue ? nextCue.start - 0.06 : cue.end + 0.5;
    const audioDur = cue.audio_duration > 0.05 ? cue.audio_duration : Math.max(0.35, cue.end - cue.start);
    const playedSoFar =
      !fromStart &&
      state.dubAudio.src &&
      Number.isFinite(state.dubAudio.currentTime) &&
      state.dubAudio.currentTime > 0
        ? Math.min(audioDur * 0.9, state.dubAudio.currentTime)
        : 0;
    const remainingAudio = Math.max(0.1, audioDur - playedSoFar);
    const remainingSlot = Math.max(0.35, slotEnd - Math.max(t, cue.start));
    const ratio = remainingAudio / remainingSlot;
    const maxElastic = Math.min(2.5, Number(state.settings.maxSpeed || 1.35) * ytRate);
    const elasticRate = Math.max(ytRate, Math.min(ratio * ytRate, maxElastic));
    state.dubAudio.preservesPitch = true;
    // Set both defaultPlaybackRate and playbackRate so the HTML5 media load algorithm never resets to 1.0x
    state.dubAudio.defaultPlaybackRate = elasticRate;
    state.dubAudio.playbackRate = elasticRate;
  }

  function playCue(cue) {
    const mediaUrl = state.audioCache.get(cue.cue_id);
    if (!mediaUrl || !state.videoEl) return false;

    const thisCueId = cue.cue_id;
    state.activeCue = cue;
    state.playedCueIds.add(thisCueId);
    state.dubAudio.src = mediaUrl;
    state.dubAudio.muted = Boolean(state.videoEl.muted);
    state.dubAudio.volume = getEffectiveDubVolume();
    updateLivePlaybackRate(cue, true);
    duckOriginal();
    setSubtitleText(cue.text_vi);

    state.dubAudio.onended = () => {
      if (state.activeCue && state.activeCue.cue_id === thisCueId) {
        const nextCue = getNextCueAfter(cue);
        const nowT = state.videoEl ? state.videoEl.currentTime : 0;
        const imminentNext =
          nextCue &&
          !state.playedCueIds.has(nextCue.cue_id) &&
          state.audioCache.has(nextCue.cue_id) &&
          nextCue.start - nowT <= 0.15 &&
          nowT <= nextCue.end + 0.6;
        state.activeCue = null;
        if (!imminentNext) {
          setSubtitleText("");
          restoreOriginal();
        } else {
          setTimeout(syncTick, 0);
        }
      }
    };

    state.dubAudio.onerror = () => {
      if (state.activeCue && state.activeCue.cue_id === thisCueId) {
        stopActiveCue();
      }
    };

    state.dubAudio.play().catch((err) => {
      if (state.activeCue && state.activeCue.cue_id === thisCueId) {
        if (err && err.name === "NotAllowedError") {
          showToast("Trình duyệt chặn phát âm thanh tự động — hãy bấm lại nút ViDub.", { isError: true });
        }
        stopActiveCue();
      }
    });
    return true;
  }

  function syncTick() {
    if (!state.active || !state.videoEl) return;
    if (isAdPlaying()) {
      if (state.activeCue || state.isDucked) stopActiveCue();
      return;
    }

    const video = state.videoEl;
    const t = video.currentTime;

    prefetchUpcoming();

    if (video.paused || video.ended || (video.readyState !== undefined && video.readyState < 3)) {
      if (!state.dubAudio.paused) state.dubAudio.pause();
      if (video.ended && (state.activeCue || state.isDucked)) stopActiveCue();
      return;
    }

    if (state.activeCue) {
      if (t > state.activeCue.end + 4.5 || t < state.activeCue.start - 2.5) {
        stopActiveCue();
        return;
      }
      if (state.dubAudio.ended) {
        state.activeCue = null;
      } else {
        if (state.dubAudio.paused && state.dubAudio.src) {
          state.dubAudio.play().catch(() => stopActiveCue());
        }
        return;
      }
    }

    let candidate = null;
    for (let i = 0; i < state.cues.length; i += 1) {
      const c = state.cues[i];
      if (!c.audio_ready || state.playedCueIds.has(c.cue_id)) continue;
      if (t < c.start - 0.15) break;
      if (t > c.end + 0.6) continue;
      // Skip an already-over cue if the next cue has already started (prevents domino lag)
      const nextCue = i + 1 < state.cues.length ? state.cues[i + 1] : null;
      if (nextCue && t >= nextCue.start - 0.1 && t > c.end) {
        state.playedCueIds.add(c.cue_id);
        continue;
      }
      if (state.audioCache.has(c.cue_id)) {
        candidate = c;
        break;
      }
    }
    if (candidate) {
      playCue(candidate);
    } else if (state.isDucked) {
      setSubtitleText("");
      restoreOriginal();
    }
  }

  function schedulePoll(delayMs) {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
    if (!state.active || !state.sessionId) return;
    state.pollTimer = setTimeout(pollLoop, delayMs);
  }

  async function pollLoop() {
    if (!state.active || !state.sessionId) return;
    const sid = state.sessionId;
    const res = await sendBg({
      type: "VIDUB_POLL_CUES",
      sessionId: sid,
      afterSeq: state.lastSeq,
      serverUrl: state.settings.serverUrl,
    });
    if (!state.active || state.sessionId !== sid) return;

    let nextDelay = state.cues.length < 3 ? 450 : 950;
    if (res.ok && res.data) {
      const info = res.data.session;
      ingestCues(res.data.cues || []);
      if (info) {
        if (info.status === "error") {
          const errMsg = info.error || "Lỗi thuyết minh trực tiếp.";
          stopLiveDub(false);
          showToast(errMsg, { isError: true, force: true });
          return;
        } else if (info.status === "streaming" || info.status === "ready") {
          updateBtnState("active");
          const kindLabel = info.source_kind === "manual_sub" ? "Sub gốc" : "Whisper Audio";
          showToast(
            info.status === "ready"
              ? `✅ Sẵn sàng (${info.cues_ready} câu • ${kindLabel})`
              : `🔊 Đang thuyết minh (${kindLabel})`,
            { autoFade: true }
          );
          if (info.status === "ready") {
            nextDelay = 3500;
          }
        } else {
          updateBtnState("buffering");
          showToast(info.message || "⚡ Đang chuẩn bị 14s đầu...");
        }
      }
    } else if (res.status === 404 && Date.now() - state.lastAutoRecoverAt > 15000) {
      // Backend server restarted or session expired -> auto-recreate once (resumes from disk cache!)
      state.lastAutoRecoverAt = Date.now();
      stopLiveDub(false);
      startLiveDub();
      return;
    } else if (res.error) {
      showToast(res.error, { isError: true });
      nextDelay = 2000;
    }

    schedulePoll(nextDelay);
  }

  function startHeartbeat() {
    if (state.heartbeatTimer) clearInterval(state.heartbeatTimer);
    state.heartbeatTimer = setInterval(() => {
      if (!state.active || !state.sessionId || !state.videoEl || isAdPlaying()) return;
      sendBg({
        type: "VIDUB_SEEK",
        sessionId: state.sessionId,
        serverUrl: state.settings.serverUrl,
        payload: {
          position: state.videoEl.currentTime,
          playback_rate: state.videoEl.playbackRate || 1.0,
          force_rebuffer: false,
          include_cues: false,
        },
      });
    }, 4000);
  }

  // ---- Start / Stop Session ----
  async function startLiveDub() {
    if (!ensurePlayerElements()) return;
    if (state.active) {
      stopLiveDub(false);
    }
    await loadSettings();

    const vid = getCurrentYouTubeVideoId();
    if (!vid) {
      showToast("Hãy mở một video YouTube để bật thuyết minh.", { isError: true, force: true });
      return;
    }

    const reqToken = ++state.startSeq;
    state.active = true;
    state.videoId = vid;
    state.videoUrl = window.location.href;
    state.cues = [];
    state.cueIds.clear();
    state.playedCueIds.clear();
    clearAudioCache();
    state.prefetchInFlight.clear();
    state.fetchFailures.clear();
    state.lastSeq = -1;
    state.baseVolume = state.videoEl.volume;
    state.isDucked = false;
    state.lastProgrammaticVolume = null;

    updateBtnState("buffering");
    showToast("⚡ Đang chuẩn bị thuyết minh trực tiếp (~3–5 giây)...", { force: true });

    const startTime = isAdPlaying() ? 0 : Math.max(0, state.videoEl.currentTime || 0);
    const payload = {
      url: state.videoUrl,
      start_time: startTime,
      voice: state.settings.voice,
      source_mode: state.settings.sourceMode,
      whisper_model: state.settings.whisperModel,
      translator: state.settings.translator,
      llm_base_url: state.settings.translator === "llm" ? state.settings.llmBaseUrl : null,
      llm_model: state.settings.translator === "llm" ? state.settings.llmModel : null,
      llm_api_key: state.settings.translator === "llm" ? state.settings.llmApiKey || null : null,
      max_speed: Number(state.settings.maxSpeed || 1.35),
      title_hint: getYouTubeTitle(),
      channel_hint: getYouTubeChannel(),
    };

    const res = await sendBg({
      type: "VIDUB_CREATE_SESSION",
      serverUrl: state.settings.serverUrl,
      payload,
    });

    if (!state.active || state.videoId !== vid || state.startSeq !== reqToken) {
      if (res.ok && res.data && res.data.session && res.data.session.session_id) {
        sendBg({
          type: "VIDUB_CLOSE_SESSION",
          sessionId: res.data.session.session_id,
          serverUrl: state.settings.serverUrl,
        });
      }
      return;
    }

    if (!res.ok || !res.data || !res.data.session) {
      stopLiveDub(false);
      showToast(res.error || "Không khởi chạy được ViDub Live.", { isError: true, force: true });
      return;
    }

    state.sessionId = res.data.session.session_id;
    ingestCues(res.data.cues || []);
    if (res.data.session.cues_ready > 0) {
      updateBtnState("active");
      showToast(`🔊 Đang phát từ cache (${res.data.session.cues_ready} câu sẵn sàng)`, { autoFade: true, force: true });
    }

    if (state.tickTimer) clearInterval(state.tickTimer);
    state.tickTimer = setInterval(syncTick, 100);
    startHeartbeat();
    pollLoop();
  }

  function stopLiveDub(hideMessage = true) {
    const closingId = state.sessionId;
    state.startSeq += 1;
    state.active = false;
    state.sessionId = null;

    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
    if (state.tickTimer) {
      clearInterval(state.tickTimer);
      state.tickTimer = null;
    }
    if (state.heartbeatTimer) {
      clearInterval(state.heartbeatTimer);
      state.heartbeatTimer = null;
    }
    if (state.seekDebounceTimer) {
      clearTimeout(state.seekDebounceTimer);
      state.seekDebounceTimer = null;
    }

    stopActiveCue();
    clearAudioCache();
    state.prefetchInFlight.clear();
    state.fetchFailures.clear();
    updateBtnState("idle");
    if (hideMessage) hideToast();

    if (closingId) {
      sendBg({
        type: "VIDUB_CLOSE_SESSION",
        sessionId: closingId,
        serverUrl: state.settings.serverUrl,
      });
    }
  }

  function toggleLiveDub() {
    if (state.active) {
      stopLiveDub(true);
    } else {
      startLiveDub();
    }
  }

  // Receive live settings updates from popup.js (both chrome.storage.onChanged and runtime message)
  function applySettingsUpdate() {
    chrome.storage.local
      .get(DEFAULT_SETTINGS)
      .then((stored) => {
        const prev = { ...state.settings };
        const next = normalizeLoadedSettings(stored);
        state.settings = next;

        const changed = Object.keys(DEFAULT_SETTINGS).some((k) => prev[k] !== next[k]);
        if (!changed) return;

        if (!next.showSubtitles) setSubtitleText("");
        if (state.isDucked) duckOriginal();
        if (state.activeCue) updateLivePlaybackRate(state.activeCue);

        const needsRestart =
          state.active &&
          (prev.serverUrl !== next.serverUrl ||
            prev.voice !== next.voice ||
            prev.sourceMode !== next.sourceMode ||
            prev.whisperModel !== next.whisperModel ||
            prev.translator !== next.translator ||
            prev.llmModel !== next.llmModel ||
            prev.llmBaseUrl !== next.llmBaseUrl ||
            prev.llmApiKey !== next.llmApiKey);
        if (needsRestart) {
          stopLiveDub(false);
          startLiveDub();
        }
      })
      .catch(() => {});
  }

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg && msg.type === "VIDUB_SETTINGS_UPDATED") {
      applySettingsUpdate();
    }
  });

  if (chrome.storage && chrome.storage.onChanged) {
    chrome.storage.onChanged.addListener((_changes, areaName) => {
      if (areaName === "local") applySettingsUpdate();
    });
  }

  // Handle YouTube SPA navigation and tab unload cleanly
  function handleNavigation() {
    const newVid = getCurrentYouTubeVideoId();
    if (state.active && newVid !== state.videoId) {
      stopLiveDub(true);
    }
    setTimeout(ensurePlayerElements, 500);
  }

  document.addEventListener("yt-navigate-finish", handleNavigation);
  window.addEventListener("pagehide", () => {
    if (state.active) stopLiveDub(true);
  });
  setInterval(() => {
    const vid = getCurrentYouTubeVideoId();
    if (state.active && vid !== state.videoId) {
      stopLiveDub(true);
    }
    if (vid) ensurePlayerElements();
  }, 1500);

  loadSettings().then(() => ensurePlayerElements());
})();
