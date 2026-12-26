(() => {
  const root =
    typeof window !== "undefined" ? window : typeof globalThis !== "undefined" ? globalThis : {};

  // ---- Fallback helpers ONLY used if content.js is executed standalone (e.g. legacy single-file VM tests) ----
  function createFallbackShared() {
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
      subtitleMode: "vi",
      subtitleFontSize: 19,
      subtitleBottomPx: 72,
      autoCompress: true,
      multiSpeaker: false,
      glossary: [],
      asrProvider: "auto",
      asrApiKey: "",
      autoBufferPause: true,
    };
    const normalizeGlossary = (raw) =>
      Array.isArray(raw)
        ? raw
            .filter((g) => g && String(g.source || "").trim() && String(g.target || "").trim())
            .map((g) => ({ source: String(g.source).trim(), target: String(g.target).trim() }))
        : [];
    const normalizeLoadedSettings = (stored) => {
      const raw = stored && typeof stored === "object" ? stored : {};
      const merged = { ...DEFAULT_SETTINGS, ...raw };
      if (
        merged.llmModel === "gemini-2.5-flash" &&
        (!merged.llmBaseUrl || String(merged.llmBaseUrl).includes("generativelanguage.googleapis.com"))
      ) {
        merged.llmModel = "gemini-3.5-flash-lite";
      }
      let mode = ["vi", "bilingual", "off"].includes(merged.subtitleMode) ? merged.subtitleMode : "vi";
      if (mode === "off") merged.showSubtitles = false;
      else if (mode === "bilingual") merged.showSubtitles = true;
      else if (raw.showSubtitles === false) {
        mode = "off";
        merged.showSubtitles = false;
      } else merged.showSubtitles = true;
      merged.subtitleMode = mode;
      merged.autoCompress = merged.autoCompress !== false;
      merged.multiSpeaker = Boolean(merged.multiSpeaker);
      merged.glossary = normalizeGlossary(merged.glossary);
      merged.asrProvider = ["auto", "groq", "local"].includes(merged.asrProvider) ? merged.asrProvider : "auto";
      merged.asrApiKey = String(merged.asrApiKey || "").trim();
      merged.autoBufferPause = merged.autoBufferPause !== false;
      return merged;
    };
    const settingsEqual = (a, b) =>
      Object.keys(DEFAULT_SETTINGS).every((k) =>
        k === "glossary" ? JSON.stringify(a.glossary || []) === JSON.stringify(b.glossary || []) : a[k] === b[k]
      );
    const sendBg = (msg) =>
      new Promise((resolve) => {
        try {
          chrome.runtime.sendMessage(msg, (resp) => {
            if (chrome.runtime && chrome.runtime.lastError) {
              resolve({ ok: false, error: chrome.runtime.lastError.message });
            } else {
              resolve(resp || { ok: false, error: "Không nhận được phản hồi từ extension." });
            }
          });
        } catch (err) {
          resolve({ ok: false, error: err && err.message ? err.message : String(err) });
        }
      });
    const sendBgFireAndForget = (msg) => {
      try {
        chrome.runtime.sendMessage(msg, () => {
          void (chrome.runtime && chrome.runtime.lastError);
        });
      } catch {
        // Ignore
      }
    };
    const isLocalUrl = (url) => {
      try {
        const host = new URL(url).hostname.toLowerCase();
        return host === "localhost" || host === "127.0.0.1" || host === "::1";
      } catch {
        return false;
      }
    };
    const formatTime = (sec) => {
      const n = Number(sec);
      if (!Number.isFinite(n) || n < 0) return "00:00";
      const total = Math.floor(n);
      const mm = String(Math.floor(total / 60)).padStart(2, "0");
      const ss = String(total % 60).padStart(2, "0");
      return `${mm}:${ss}`;
    };
    const isEditableTarget = (el) => {
      if (!el) return false;
      const tag = String(el.tagName || "").toUpperCase();
      return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(el.isContentEditable);
    };
    const getCurrentYouTubeVideoId = () => {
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
    };
    const getYouTubeTitle = () => {
      const el =
        document.querySelector("h1.ytd-watch-metadata yt-formatted-string") ||
        document.querySelector("h1.title yt-formatted-string") ||
        document.querySelector("#title h1");
      return (el ? el.textContent : document.title || "").replace(/\s*-\s*YouTube$/i, "").trim();
    };
    const getYouTubeChannel = () => {
      const el = document.querySelector("#owner #channel-name a") || document.querySelector("ytd-channel-name a");
      return (el ? el.textContent : "").trim();
    };
    return {
      DEFAULT_SETTINGS,
      normalizeGlossary,
      normalizeLoadedSettings,
      settingsEqual,
      sendBg,
      sendBgFireAndForget,
      isLocalUrl,
      formatTime,
      isEditableTarget,
      getCurrentYouTubeVideoId,
      getYouTubeTitle,
      getYouTubeChannel,
    };
  }

  function createFallbackUI(state, hooks) {
    const updateBtnState = (mode) => {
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
    };
    const showToast = (text, { isError = false, autoFade = false, force = false } = {}) => {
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
    };
    const hideToast = () => {
      state.lastToastKey = "";
      if (state.toastFadeTimer) {
        clearTimeout(state.toastFadeTimer);
        state.toastFadeTimer = null;
      }
      if (state.toastEl) state.toastEl.classList.add("hidden");
    };
    const setSubtitle = (cueOrText) => {
      if (!state.subOverlayEl) return;
      const text = typeof cueOrText === "string" ? cueOrText : cueOrText ? cueOrText.text_vi || "" : "";
      if (!state.settings.showSubtitles || state.settings.subtitleMode === "off" || !text) {
        state.subOverlayEl.classList.add("hidden");
        state.subOverlayEl.textContent = "";
      } else {
        state.subOverlayEl.textContent = text;
        state.subOverlayEl.classList.remove("hidden");
      }
    };
    const ensurePlayerElements = (bindVideoFn) => {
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
        const pill = document.createElement("span");
        pill.className = "vidub-btn-pill";
        pill.textContent = "🇻🇳 Thuyết minh";
        btn.appendChild(pill);
        btn.addEventListener("click", (ev) => {
          if (ev && typeof ev.stopPropagation === "function") ev.stopPropagation();
          hooks.onToggleDub();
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
        toast.appendChild(txt);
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
      if (typeof bindVideoFn === "function") bindVideoFn(video);
      return true;
    };
    return {
      ensurePlayerElements,
      updateBtnState,
      showToast,
      hideToast,
      applySubtitleStyle: () => {},
      setSubtitle,
      refreshSubtitle: () => {},
    };
  }

  function createFallbackAudio(state, hooks) {
    const isAdPlaying = () =>
      Boolean(
        state.playerEl &&
          (state.playerEl.classList.contains("ad-showing") || state.playerEl.classList.contains("ad-interrupting"))
      );
    const setVideoVolumeInternal = (vol) => {
      const video = state.videoEl;
      if (!video) return;
      const clamped = Math.max(0, Math.min(1, vol));
      state.lastProgrammaticVolume = clamped;
      state.lastProgrammaticVolumeAt = performance.now();
      video.volume = clamped;
    };
    const smoothRampVolume = (targetVol, durationMs) => {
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
      const step = (now) => {
        const t = Math.min(1, (now - startTime) / durationMs);
        const eased = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
        setVideoVolumeInternal(startVol + (clampedTarget - startVol) * eased);
        if (t < 1) state.volumeRafId = requestAnimationFrame(step);
        else state.volumeRafId = null;
      };
      state.volumeRafId = requestAnimationFrame(step);
    };
    const getEffectiveDubVolume = () => {
      const base = Number.isFinite(state.baseVolume) ? state.baseVolume : 1.0;
      return base <= 0.001 ? 0 : Math.max(0.05, Math.min(1, base));
    };
    const duckOriginal = () => {
      if (!state.videoEl) return;
      if (!state.isDucked) {
        if (state.volumeRafId === null) state.baseVolume = state.videoEl.volume;
        state.isDucked = true;
      }
      state.dubAudio.muted = Boolean(state.videoEl.muted);
      state.dubAudio.volume = getEffectiveDubVolume();
      smoothRampVolume(state.baseVolume * Math.max(0, Math.min(1, Number(state.settings.bgVolume ?? 0.15))), 80);
    };
    const restoreOriginal = () => {
      if (!state.videoEl || !state.isDucked) return;
      state.isDucked = false;
      smoothRampVolume(state.baseVolume, 280);
    };
    const base64ToBlobUrl = (b64) => {
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
      return URL.createObjectURL(new Blob([bytes], { type: "audio/mpeg" }));
    };
    const clearAudioCache = () => {
      for (const url of state.audioCache.values()) {
        if (typeof url === "string" && url.startsWith("blob:")) {
          try {
            URL.revokeObjectURL(url);
          } catch {}
        }
      }
      state.audioCache.clear();
    };
    const stopActiveCue = ({ restoreVolume = false } = {}) => {
      state.dubAudio.pause();
      state.dubAudio.onended = null;
      state.dubAudio.onerror = null;
      state.dubAudio.removeAttribute("src");
      state.activeCue = null;
      hooks.onSubtitle(null);
      if (restoreVolume || !state.active || isAdPlaying() || (state.videoEl && state.videoEl.ended)) {
        restoreOriginal();
      }
    };
    const prefetchUpcoming = () => {
      if (!state.active || !state.sessionId || !state.videoEl || isAdPlaying()) return;
      const t = state.videoEl.currentTime;
      const upcoming = state.cues
        .filter(
          (c) =>
            c.audio_ready &&
            c.end >= t - 0.5 &&
            !state.audioCache.has(c.cue_id) &&
            !state.prefetchInFlight.has(c.cue_id) &&
            (state.fetchFailures.get(c.cue_id) || 0) < 3
        )
        .slice(0, 8);
      for (const cue of upcoming) {
        state.prefetchInFlight.add(cue.cue_id);
        const currentSession = state.sessionId;
        hooks
          .sendBg({
            type: "VIDUB_FETCH_AUDIO",
            sessionId: currentSession,
            cueId: cue.cue_id,
            serverUrl: state.settings.serverUrl,
          })
          .then((res) => {
            state.prefetchInFlight.delete(cue.cue_id);
            if (state.sessionId !== currentSession) return;
            if (res.ok && (res.base64 || res.dataUrl)) {
              try {
                state.audioCache.set(cue.cue_id, res.base64 ? base64ToBlobUrl(res.base64) : res.dataUrl);
                state.fetchFailures.delete(cue.cue_id);
              } catch {
                if (res.dataUrl) state.audioCache.set(cue.cue_id, res.dataUrl);
              }
            } else {
              state.fetchFailures.set(cue.cue_id, (state.fetchFailures.get(cue.cue_id) || 0) + 1);
            }
          });
      }
    };
    const ingestCues = (newCues) => {
      if (!Array.isArray(newCues) || newCues.length === 0) return false;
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
      return added;
    };
    const getNextCueAfter = (cue) => {
      const idx = state.cues.findIndex((c) => c.cue_id === cue.cue_id);
      return idx >= 0 && idx + 1 < state.cues.length ? state.cues[idx + 1] : null;
    };
    const updateLivePlaybackRate = (cue, fromStart = false) => {
      if (!state.videoEl) return;
      const ytRate = Math.max(0.5, Math.min(2.5, Number(state.videoEl.playbackRate || 1.0)));
      const nextCue = getNextCueAfter(cue);
      const t = state.videoEl.currentTime;
      const slotEnd = nextCue ? nextCue.start - 0.06 : cue.end + 0.5;
      const audioDur = cue.audio_duration > 0.05 ? cue.audio_duration : Math.max(0.35, cue.end - cue.start);
      const playedSoFar =
        !fromStart && state.dubAudio.src && Number.isFinite(state.dubAudio.currentTime) && state.dubAudio.currentTime > 0
          ? Math.min(audioDur * 0.9, state.dubAudio.currentTime)
          : 0;
      const ratio = Math.max(0.1, audioDur - playedSoFar) / Math.max(0.35, slotEnd - Math.max(t, cue.start));
      const maxElastic = Math.min(2.5, Number(state.settings.maxSpeed || 1.35) * ytRate);
      const elasticRate = Math.max(ytRate, Math.min(ratio * ytRate, maxElastic));
      state.dubAudio.preservesPitch = true;
      state.dubAudio.defaultPlaybackRate = elasticRate;
      state.dubAudio.playbackRate = elasticRate;
    };
    const playCue = (cue) => {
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
      hooks.onSubtitle(cue);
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
            hooks.onSubtitle(null);
            // Keep original background volume locked stably across cue pauses
          } else {
            setTimeout(syncTick, 0);
          }
        }
      };
      state.dubAudio.onerror = () => {
        if (state.activeCue && state.activeCue.cue_id === thisCueId) stopActiveCue();
      };
      state.dubAudio.play().catch(() => {
        if (state.activeCue && state.activeCue.cue_id === thisCueId) stopActiveCue();
      });
      return true;
    };
    const syncTick = () => {
      if (!state.active || !state.videoEl) return;
      if (isAdPlaying()) {
        if (state.activeCue || state.isDucked) stopActiveCue({ restoreVolume: true });
        return;
      }
      const video = state.videoEl;
      const t = video.currentTime;
      prefetchUpcoming();
      if (video.paused || video.ended || (video.readyState !== undefined && video.readyState < 3)) {
        if (!state.dubAudio.paused) state.dubAudio.pause();
        if (video.ended && (state.activeCue || state.isDucked)) stopActiveCue({ restoreVolume: true });
        return;
      }
      duckOriginal();
      if (state.activeCue) {
        if (t > state.activeCue.end + 5.5 || t < state.activeCue.start - 2.5) {
          stopActiveCue();
          return;
        }
        if (state.dubAudio.ended) state.activeCue = null;
        else {
          if (state.dubAudio.paused && state.dubAudio.src) state.dubAudio.play().catch(() => stopActiveCue());
          return;
        }
      }
      let candidate = null;
      for (let i = 0; i < state.cues.length; i += 1) {
        const c = state.cues[i];
        if (!c.audio_ready || state.playedCueIds.has(c.cue_id)) continue;
        if (t < c.start - 0.15) break;
        if (t > c.end + 3.0) continue;
        const nextCue = i + 1 < state.cues.length ? state.cues[i + 1] : null;
        if (nextCue && state.audioCache.has(nextCue.cue_id) && t >= nextCue.start + 1.2 && t > c.end) {
          state.playedCueIds.add(c.cue_id);
          continue;
        }
        if (state.audioCache.has(c.cue_id)) {
          candidate = c;
          break;
        }
      }
      if (candidate) playCue(candidate);
    };
    const bindVideoEvents = (video) => {
      if (state.boundVideoEl === video) return;
      state.boundVideoEl = video;
      video.addEventListener("volumechange", () => {
        if (state.active) state.dubAudio.muted = Boolean(video.muted);
        const now = performance.now();
        const isProgrammatic =
          state.volumeRafId !== null ||
          (state.lastProgrammaticVolume !== null &&
            Math.abs(video.volume - state.lastProgrammaticVolume) < 0.025 &&
            now - state.lastProgrammaticVolumeAt < 320);
        if (isProgrammatic) return;
        if (!state.isDucked) {
          state.baseVolume = video.volume;
          if (state.active) state.dubAudio.volume = getEffectiveDubVolume();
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
      video.addEventListener("pause", () => state.active && state.dubAudio.pause());
      video.addEventListener("waiting", () => state.active && !state.dubAudio.paused && state.dubAudio.pause());
      video.addEventListener("ended", () => state.active && stopActiveCue());
      video.addEventListener("play", () => {
        if (state.active && !isAdPlaying() && state.activeCue && state.dubAudio.src && state.dubAudio.ended === false) {
          state.dubAudio.play().catch(() => stopActiveCue());
        }
      });
      video.addEventListener("playing", () => {
        if (
          state.active &&
          !isAdPlaying() &&
          state.activeCue &&
          state.dubAudio.src &&
          state.dubAudio.paused &&
          state.dubAudio.ended === false
        ) {
          state.dubAudio.play().catch(() => stopActiveCue());
        }
      });
      video.addEventListener("ratechange", () => state.active && state.activeCue && updateLivePlaybackRate(state.activeCue));
      video.addEventListener("seeking", () => state.active && !isAdPlaying() && stopActiveCue());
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
          hooks
            .sendBg({
              type: "VIDUB_SEEK",
              sessionId: currentSession,
              serverUrl: state.settings.serverUrl,
              payload: { position: seekPos, playback_rate: state.videoEl.playbackRate || 1.0, force_rebuffer: true },
            })
            .then((res) => {
              if (!state.active || state.sessionId !== currentSession) return;
              if (res.ok && res.data) {
                ingestCues(res.data.cues || []);
                hooks.onSeekRebuffer(res.data, seekPos);
              }
            });
        }, 120);
      });
    };
    return {
      isAdPlaying,
      duckOriginal,
      restoreOriginal,
      clearAudioCache,
      clearReplayState: () => {},
      stopActiveCue,
      ingestCues,
      prefetchUpcoming,
      updateLivePlaybackRate,
      replayOriginalCurrentCue: () => false,
      jumpToTime: (t) => {
        if (state.videoEl) state.videoEl.currentTime = Math.max(0, Number(t || 0));
      },
      syncTick,
      bindVideoEvents,
    };
  }

  // ---- Wire Modular Components ----
  const Shared = root.ViDubShared || createFallbackShared();
  const { DEFAULT_SETTINGS, normalizeLoadedSettings, settingsEqual, sendBg, sendBgFireAndForget } = Shared;

  const state = {
    active: false,
    sessionId: null,
    sessionStatus: "idle",
    sessionMessage: "",
    sourceKind: null,
    videoId: null,
    videoUrl: null,
    settings: { ...DEFAULT_SETTINGS },
    cues: [],
    cueIds: new Set(),
    lastSeq: -1,
    playedCueIds: new Set(),
    audioCache: new Map(),
    prefetchInFlight: new Set(),
    fetchFailures: new Map(),
    activeCue: null,
    lastPlayedCue: null,
    replayCue: null,
    replayOriginalUntil: null,
    replaySeeking: false,
    replaySeekTimer: null,
    sessionInfo: null,
    autoPausedByBuffer: false,
    userManualPaused: false,
    skipBufferWaitUntil: 0,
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
    askBtn: null,
    panelBtn: null,
    toastEl: null,
    toastTextEl: null,
    subOverlayEl: null,
    subViEl: null,
    subEnEl: null,
    subModeBtn: null,
    boundVideoEl: null,
  };

  state.dubAudio.preload = "auto";
  state.dubAudio.preservesPitch = true;

  function buildSidePanelSnapshot() {
    return {
      active: Boolean(state.active),
      sessionId: state.sessionId || null,
      videoId: state.videoId || Shared.getCurrentYouTubeVideoId(),
      videoUrl: state.videoUrl || (typeof window !== "undefined" && window.location ? window.location.href : ""),
      title: Shared.getYouTubeTitle(),
      channel: Shared.getYouTubeChannel(),
      status: state.sessionStatus || (state.active ? "buffering" : "idle"),
      statusMessage: state.sessionMessage || "",
      error: state.sessionStatus === "error" ? state.sessionMessage || "" : "",
      sourceKind: state.sourceKind || null,
      currentTime: state.videoEl ? Number(state.videoEl.currentTime || 0) : 0,
      activeCueId: state.activeCue ? state.activeCue.cue_id : state.replayCue ? state.replayCue.cue_id : null,
      cuesCount: state.cues.length,
      progressPct: state.sessionInfo ? Number(state.sessionInfo.progress_pct || 0) : 0,
      coveredRanges: state.sessionInfo && Array.isArray(state.sessionInfo.covered_ranges) ? state.sessionInfo.covered_ranges : [],
      stage: state.sessionInfo ? String(state.sessionInfo.stage || "") : "",
      processingSpeedX: state.sessionInfo ? Number(state.sessionInfo.processing_speed_x || 0) : 0,
      fullVideoMode: Boolean(state.sessionInfo && state.sessionInfo.full_video_mode),
      duration: state.sessionInfo ? Number(state.sessionInfo.duration || 0) : 0,
      bufferedUntil: state.sessionInfo ? Number(state.sessionInfo.buffered_until || 0) : 0,
      asrProviderUsed: state.sessionInfo ? String(state.sessionInfo.asr_provider_used || "") : "",
      autoPausedByBuffer: Boolean(state.autoPausedByBuffer),
      cues: state.cues.map((c) => ({
        cue_id: c.cue_id,
        seq: c.seq,
        start: c.start,
        end: c.end,
        text_en: c.text_en || "",
        text_vi: c.text_vi || "",
        audio_ready: Boolean(c.audio_ready),
        speaker: c.speaker || null,
        voice_used: c.voice_used || null,
        pitch_used: c.pitch_used || "+0Hz",
      })),
      updatedAt: Date.now(),
    };
  }

  function pushSidePanelUpdate() {
    if (!root.ViDubShared && !root.ViDubUI) return; // Keep legacy single-file VM mock bgCalls clean
    sendBgFireAndForget({
      type: "VIDUB_SIDEPANEL_UPDATE",
      state: buildSidePanelSnapshot(),
    });
  }

  const askOverlay = root.ViDubAsk
    ? root.ViDubAsk.createAskOverlay(state, { sendBg })
    : { open: () => false, close: () => {}, isOpen: () => false };

  const ui = (root.ViDubUI ? root.ViDubUI.createUIOverlay : createFallbackUI)(state, {
    sendBg,
    onToggleDub: () => toggleLiveDub(),
    onOpenAsk: () => openAskOverlay(),
    onOpenSidePanel: () => openSidePanel(),
    onFullProcess: () => triggerFullProcess(),
    onSkipBufferWait: () => {
      if (typeof audio.skipBufferWait === "function") audio.skipBufferWait();
    },
    onResetCache: () => triggerResetCache(),
  });

  const audio = (root.ViDubAudio ? root.ViDubAudio.createAudioEngine : createFallbackAudio)(state, {
    sendBg,
    onSubtitle: (cueOrText, opts) => ui.setSubtitle(cueOrText, opts),
    onToast: (text, opts) => ui.showToast(text, opts),
    onStateChange: () => pushSidePanelUpdate(),
    onBufferPause: (paused) => {
      if (state.sessionInfo && typeof ui.updateProgress === "function") {
        ui.updateProgress(state.sessionInfo, paused);
      }
      pushSidePanelUpdate();
    },
    onSeekRebuffer: (resData, seekPos) => {
      if (resData && resData.session) {
        state.sessionInfo = resData.session;
        state.sessionStatus = resData.session.status || state.sessionStatus;
        state.sessionMessage = resData.session.message || `Đang đồng bộ tại ${Math.floor(seekPos)}s...`;
        if (resData.session.status === "buffering") {
          ui.updateBtnState("buffering");
          if (typeof ui.updateProgress === "function") {
            ui.updateProgress(resData.session, state.autoPausedByBuffer);
          } else {
            ui.showToast(state.sessionMessage, { force: true });
          }
          pushSidePanelUpdate();
          schedulePoll(150);
        }
      }
    },
  });

  async function triggerResetCache() {
    if (!state.active || !state.sessionId) return;
    ui.showToast("🔄 Đang xóa cache & tạo lại thuyết minh...", { force: true });
    audio.stopActiveCue({ silentStateChange: true });
    audio.clearAudioCache();
    state.cues = [];
    state.cueIds.clear();
    state.playedCueIds.clear();
    state.prefetchInFlight.clear();
    state.fetchFailures.clear();
    state.lastPlayedCue = null;
    state.lastSeq = -1;
    const res = await sendBg({
      type: "VIDUB_RESET_CACHE",
      sessionId: state.sessionId,
      serverUrl: state.settings.serverUrl,
    });
    if (res.ok && res.data && res.data.session) {
      state.sessionInfo = res.data.session;
      state.sessionStatus = res.data.session.status || "buffering";
      ui.updateBtnState("buffering");
      if (typeof ui.updateProgress === "function") {
        ui.updateProgress(state.sessionInfo, false);
      }
      pushSidePanelUpdate();
      schedulePoll(180);
    } else if (res.error) {
      ui.showToast(res.error, { isError: true, force: true });
    }
  }

  async function triggerFullProcess() {
    if (!state.active || !state.sessionId) return;
    const res = await sendBg({
      type: "VIDUB_FULL_PROCESS",
      sessionId: state.sessionId,
      serverUrl: state.settings.serverUrl,
    });
    if (res.ok && res.data && res.data.session) {
      state.sessionInfo = res.data.session;
      if (typeof ui.updateProgress === "function") {
        ui.updateProgress(state.sessionInfo, state.autoPausedByBuffer);
      }
      pushSidePanelUpdate();
      schedulePoll(250);
    } else if (res.error) {
      ui.showToast(res.error, { isError: true, force: true });
    }
  }

  function ensurePlayerElements() {
    return ui.ensurePlayerElements(audio.bindVideoEvents);
  }

  function openAskOverlay() {
    ensurePlayerElements();
    askOverlay.open();
  }

  async function openSidePanel() {
    pushSidePanelUpdate();
    const res = await sendBg({ type: "VIDUB_OPEN_SIDEPANEL" });
    if (!res.ok && res.error) {
      ui.showToast(res.error, { isError: true, force: true });
    }
  }

  async function loadSettings() {
    try {
      const stored = await chrome.storage.local.get(DEFAULT_SETTINGS);
      state.settings = normalizeLoadedSettings(stored);
      ui.applySubtitleStyle();
    } catch {
      state.settings = { ...DEFAULT_SETTINGS };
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

    // Fast startup polling (180ms while < 3 cues, then 750ms, 3500ms when ready)
    let nextDelay = state.cues.length < 3 ? 180 : 750;
    if (res.ok && res.data) {
      const info = res.data.session;
      const added = audio.ingestCues(res.data.cues || []);
      let statusChanged = false;
      if (info) {
        state.sessionInfo = info;
        if (info.status !== state.sessionStatus || info.source_kind !== state.sourceKind) {
          statusChanged = true;
        }
        state.sessionStatus = info.status || state.sessionStatus;
        state.sourceKind = info.source_kind || state.sourceKind;
        state.sessionMessage = info.message || "";

        if (info.status === "error") {
          const errMsg = info.error || "Lỗi thuyết minh trực tiếp.";
          stopLiveDub(false);
          state.sessionStatus = "error";
          state.sessionMessage = errMsg;
          ui.showToast(errMsg, { isError: true, force: true });
          pushSidePanelUpdate();
          return;
        } else if (info.status === "streaming" || info.status === "ready") {
          ui.updateBtnState("active");
          if (typeof ui.updateProgress === "function") {
            ui.updateProgress(info, state.autoPausedByBuffer);
          } else {
            const kindLabel = info.source_kind === "manual_sub" ? "Sub gốc" : "Whisper Audio";
            ui.showToast(
              info.status === "ready"
                ? `✅ Sẵn sàng (${info.cues_ready} câu • ${kindLabel})`
                : `🔊 Đang thuyết minh (${kindLabel})`,
              { autoFade: true }
            );
          }
          if (info.status === "ready") {
            nextDelay = 3500;
          }
        } else {
          ui.updateBtnState("buffering");
          if (typeof ui.updateProgress === "function") {
            ui.updateProgress(info, state.autoPausedByBuffer);
          } else {
            ui.showToast(info.message || "⚡ Đang chuẩn bị đoạn đầu...");
          }
        }
        pushSidePanelUpdate();
      } else if (statusChanged && !added) {
        pushSidePanelUpdate();
      }
    } else if (res.status === 404 && Date.now() - state.lastAutoRecoverAt > 15000) {
      // Backend server restarted or session expired -> auto-recreate once (resumes from disk cache!)
      state.lastAutoRecoverAt = Date.now();
      stopLiveDub(false);
      startLiveDub();
      return;
    } else if (res.error) {
      ui.showToast(res.error, { isError: true });
      nextDelay = 2000;
    }

    schedulePoll(nextDelay);
  }

  function startHeartbeat() {
    if (state.heartbeatTimer) clearInterval(state.heartbeatTimer);
    state.heartbeatTimer = setInterval(() => {
      if (!state.active || !state.sessionId || !state.videoEl || audio.isAdPlaying()) return;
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
      pushSidePanelUpdate();
    }, 4000);
  }

  // ---- Start / Stop Session ----
  async function startLiveDub() {
    if (!ensurePlayerElements()) return;
    if (state.active) {
      stopLiveDub(false);
    }
    await loadSettings();

    const vid = Shared.getCurrentYouTubeVideoId();
    if (!vid) {
      ui.showToast("Hãy mở một video YouTube để bật thuyết minh.", { isError: true, force: true });
      return;
    }

    const reqToken = ++state.startSeq;
    state.active = true;
    state.sessionStatus = "buffering";
    state.sessionMessage = "Đang chuẩn bị thuyết minh trực tiếp...";
    state.sourceKind = null;
    state.videoId = vid;
    state.videoUrl = window.location.href;
    state.cues = [];
    state.cueIds.clear();
    state.playedCueIds.clear();
    state.lastPlayedCue = null;
    audio.clearReplayState();
    audio.clearAudioCache();
    state.prefetchInFlight.clear();
    state.fetchFailures.clear();
    state.lastSeq = -1;
    state.baseVolume = state.videoEl.volume;
    state.isDucked = false;
    state.lastProgrammaticVolume = null;
    state.sessionInfo = null;
    state.autoPausedByBuffer = false;
    state.userManualPaused = false;
    state.skipBufferWaitUntil = 0;

    // Lock original background volume smoothly from start to avoid sudden volume jumps
    audio.duckOriginal();

    ui.updateBtnState("buffering");
    ui.showToast("⚡ Đang chuẩn bị thuyết minh trực tiếp (~2–4 giây)...", { force: true });
    pushSidePanelUpdate();

    const startTime = audio.isAdPlaying() ? 0 : Math.max(0, state.videoEl.currentTime || 0);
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
      title_hint: Shared.getYouTubeTitle(),
      channel_hint: Shared.getYouTubeChannel(),
      auto_compress: Boolean(state.settings.autoCompress),
      multi_speaker: Boolean(state.settings.multiSpeaker),
      glossary: Shared.normalizeGlossary(state.settings.glossary),
      asr_provider: state.settings.asrProvider || "auto",
      asr_api_key: state.settings.asrApiKey || null,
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
      ui.showToast(res.error || "Không khởi chạy được ViDub Live.", { isError: true, force: true });
      return;
    }

    state.sessionId = res.data.session.session_id;
    state.sessionInfo = res.data.session;
    state.sessionStatus = res.data.session.status || "buffering";
    state.sourceKind = res.data.session.source_kind || null;
    audio.ingestCues(res.data.cues || []);
    if (res.data.session.cues_ready > 0) {
      ui.updateBtnState("active");
      if (typeof ui.updateProgress === "function") {
        ui.updateProgress(res.data.session, false);
      } else {
        ui.showToast(`🔊 Đang phát từ cache (${res.data.session.cues_ready} câu sẵn sàng)`, {
          autoFade: true,
          force: true,
        });
      }
    }
    pushSidePanelUpdate();

    if (state.tickTimer) clearInterval(state.tickTimer);
    state.tickTimer = setInterval(audio.syncTick, 100);
    startHeartbeat();
    pollLoop();
  }

  function stopLiveDub(hideMessage = true) {
    const closingId = state.sessionId;
    state.startSeq += 1;
    state.active = false;
    state.sessionId = null;
    state.sessionInfo = null;
    state.autoPausedByBuffer = false;
    state.userManualPaused = false;
    state.sessionStatus = "idle";
    state.sessionMessage = "";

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

    audio.stopActiveCue({ silentStateChange: true, restoreVolume: true });
    audio.clearAudioCache();
    state.prefetchInFlight.clear();
    state.fetchFailures.clear();
    ui.updateBtnState("idle");
    if (hideMessage) ui.hideToast();
    pushSidePanelUpdate();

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

  // Receive live settings updates from popup.js / sidepanel.js (both chrome.storage.onChanged and runtime message)
  function applySettingsUpdate() {
    chrome.storage.local
      .get(DEFAULT_SETTINGS)
      .then((stored) => {
        const prev = { ...state.settings, glossary: [...(state.settings.glossary || [])] };
        const next = normalizeLoadedSettings(stored);
        state.settings = next;

        if (settingsEqual(prev, next)) return;

        ui.applySubtitleStyle();
        if (!next.showSubtitles || next.subtitleMode === "off") {
          if (state.replayOriginalUntil === null) {
            ui.setSubtitle(null);
          }
        } else {
          ui.refreshSubtitle();
        }
        if (state.isDucked) audio.duckOriginal();
        if (state.activeCue) audio.updateLivePlaybackRate(state.activeCue);

        const glossaryChanged = JSON.stringify(prev.glossary || []) !== JSON.stringify(next.glossary || []);
        const needsRestart =
          state.active &&
          (prev.serverUrl !== next.serverUrl ||
            prev.voice !== next.voice ||
            prev.sourceMode !== next.sourceMode ||
            prev.whisperModel !== next.whisperModel ||
            prev.translator !== next.translator ||
            prev.llmModel !== next.llmModel ||
            prev.llmBaseUrl !== next.llmBaseUrl ||
            prev.llmApiKey !== next.llmApiKey ||
            prev.autoCompress !== next.autoCompress ||
            prev.multiSpeaker !== next.multiSpeaker ||
            prev.asrProvider !== next.asrProvider ||
            prev.asrApiKey !== next.asrApiKey ||
            glossaryChanged);
        if (needsRestart) {
          stopLiveDub(false);
          startLiveDub();
        }
      })
      .catch(() => {});
  }

  // ---- Incoming messages from Popup / Side Panel / Background ----
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || !msg.type) return false;
    if (msg.type === "VIDUB_SETTINGS_UPDATED") {
      applySettingsUpdate();
      return false;
    }
    if (msg.type === "VIDUB_JUMP_TO_TIME") {
      ensurePlayerElements();
      const ok = audio.jumpToTime(msg.time, msg.cueId || null);
      if (typeof sendResponse === "function") sendResponse({ ok: Boolean(ok) });
      return false;
    }
    if (msg.type === "VIDUB_TRIGGER_REPLAY") {
      const ok = audio.replayOriginalCurrentCue();
      if (typeof sendResponse === "function") sendResponse({ ok: Boolean(ok) });
      return false;
    }
    if (msg.type === "VIDUB_OPEN_ASK") {
      openAskOverlay();
      if (typeof sendResponse === "function") sendResponse({ ok: true });
      return false;
    }
    return false;
  });

  if (chrome.storage && chrome.storage.onChanged) {
    chrome.storage.onChanged.addListener((_changes, areaName) => {
      if (areaName === "local") applySettingsUpdate();
    });
  }

  // ---- Keyboard Shortcuts: Q (Ask AI) & R (Replay 1 Original EN Cue) & Esc ----
  document.addEventListener("keydown", (ev) => {
    if (!ev) return;
    const key = String(ev.key || "").toLowerCase();

    if (key === "escape" && askOverlay.isOpen()) {
      if (typeof ev.preventDefault === "function") ev.preventDefault();
      if (typeof ev.stopPropagation === "function") ev.stopPropagation();
      askOverlay.close({ resume: true });
      return;
    }

    if (ev.ctrlKey || ev.altKey || ev.metaKey || ev.isComposing) return;
    const activeEl = typeof document !== "undefined" ? document.activeElement : null;
    if (Shared.isEditableTarget(ev.target) || Shared.isEditableTarget(activeEl)) return;

    if (key === "q") {
      if (!Shared.getCurrentYouTubeVideoId()) return;
      ensurePlayerElements();
      if (!state.videoEl) return;
      if (typeof ev.preventDefault === "function") ev.preventDefault();
      if (typeof ev.stopPropagation === "function") ev.stopPropagation();
      openAskOverlay();
      return;
    }

    if (key === "r") {
      if (!state.active || askOverlay.isOpen()) return;
      if (typeof ev.preventDefault === "function") ev.preventDefault();
      if (typeof ev.stopPropagation === "function") ev.stopPropagation();
      audio.replayOriginalCurrentCue();
    }
  });

  // ---- Handle YouTube SPA navigation and tab unload cleanly ----
  function handleNavigation() {
    const newVid = Shared.getCurrentYouTubeVideoId();
    if (newVid !== state.videoId) {
      if (askOverlay.isOpen()) askOverlay.close({ resume: false });
      if (state.active) stopLiveDub(true);
    }
    setTimeout(ensurePlayerElements, 500);
  }

  document.addEventListener("yt-navigate-finish", handleNavigation);
  window.addEventListener("pagehide", () => {
    if (askOverlay.isOpen()) askOverlay.close({ resume: false });
    if (state.active) stopLiveDub(true);
  });
  setInterval(() => {
    const vid = Shared.getCurrentYouTubeVideoId();
    if (vid !== state.videoId) {
      if (askOverlay.isOpen()) askOverlay.close({ resume: false });
      if (state.active) stopLiveDub(true);
    }
    if (vid) ensurePlayerElements();
  }, 1500);

  loadSettings().then(() => {
    ensurePlayerElements();
    pushSidePanelUpdate();
  });
})();
