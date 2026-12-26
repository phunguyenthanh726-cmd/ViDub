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
    subtitleMode: "vi", // "vi" | "bilingual" | "off"
    subtitleFontSize: 19, // 14..32
    subtitleBottomPx: 72, // 36..260
    autoCompress: true,
    multiSpeaker: false,
    glossary: [], // [{ source: "SMTP", target: "SMTP" }]
    asrProvider: "auto", // "auto" | "groq" | "local"
    asrApiKey: "",
    autoBufferPause: true,
  };

  const VALID_SUBTITLE_MODES = new Set(["vi", "bilingual", "off"]);
  const VALID_ASR_PROVIDERS = new Set(["auto", "groq", "local"]);

  function clampNumber(value, min, max, fallback) {
    const n = Number(value);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(min, Math.min(max, n));
  }

  function normalizeGlossary(raw) {
    if (!Array.isArray(raw)) return [];
    const seen = new Set();
    const cleaned = [];
    for (const item of raw) {
      if (!item || typeof item !== "object") continue;
      const source = String(item.source || "").trim();
      const target = String(item.target || "").trim();
      if (!source || !target) continue;
      const key = source.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      cleaned.push({ source, target });
      if (cleaned.length >= 200) break;
    }
    return cleaned;
  }

  function normalizeLoadedSettings(stored) {
    const raw = stored && typeof stored === "object" ? stored : {};
    const merged = { ...DEFAULT_SETTINGS, ...raw };

    // Auto-migrate deprecated Gemini 2.5 Flash model to Gemini 3.5 Flash-Lite
    if (
      merged.llmModel === "gemini-2.5-flash" &&
      (!merged.llmBaseUrl || String(merged.llmBaseUrl).includes("generativelanguage.googleapis.com"))
    ) {
      merged.llmModel = "gemini-3.5-flash-lite";
    }

    // Keep subtitleMode and showSubtitles strictly consistent across v2 & v3 configs
    let mode = VALID_SUBTITLE_MODES.has(merged.subtitleMode) ? merged.subtitleMode : "vi";
    if (mode === "off") {
      merged.showSubtitles = false;
    } else if (mode === "bilingual") {
      merged.showSubtitles = true;
    } else if (raw.showSubtitles === false) {
      mode = "off";
      merged.showSubtitles = false;
    } else {
      merged.showSubtitles = true;
    }
    merged.subtitleMode = mode;

    merged.bgVolume = clampNumber(merged.bgVolume, 0, 1, DEFAULT_SETTINGS.bgVolume);
    merged.maxSpeed = clampNumber(merged.maxSpeed, 1.0, 2.2, DEFAULT_SETTINGS.maxSpeed);
    merged.subtitleFontSize = Math.round(clampNumber(merged.subtitleFontSize, 14, 32, DEFAULT_SETTINGS.subtitleFontSize));
    merged.subtitleBottomPx = Math.round(clampNumber(merged.subtitleBottomPx, 36, 260, DEFAULT_SETTINGS.subtitleBottomPx));
    merged.autoCompress = merged.autoCompress !== false;
    merged.multiSpeaker = Boolean(merged.multiSpeaker);
    merged.glossary = normalizeGlossary(merged.glossary);
    merged.asrProvider = VALID_ASR_PROVIDERS.has(merged.asrProvider) ? merged.asrProvider : "auto";
    merged.asrApiKey = String(merged.asrApiKey || "").trim();
    merged.autoBufferPause = merged.autoBufferPause !== false;

    return merged;
  }

  function settingsEqual(a, b) {
    if (!a || !b) return false;
    for (const k of Object.keys(DEFAULT_SETTINGS)) {
      if (k === "glossary") {
        if (JSON.stringify(a.glossary || []) !== JSON.stringify(b.glossary || [])) return false;
      } else if (a[k] !== b[k]) {
        return false;
      }
    }
    return true;
  }

  function sendBg(msg) {
    return new Promise((resolve) => {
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
  }

  function sendBgFireAndForget(msg) {
    try {
      const maybePromise = chrome.runtime.sendMessage(msg, () => {
        if (chrome.runtime && chrome.runtime.lastError) {
          // Ignore disconnected receiver errors
        }
      });
      if (maybePromise && typeof maybePromise.catch === "function") {
        maybePromise.catch(() => {});
      }
    } catch {
      // Ignore fire-and-forget failures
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

  function formatTime(sec) {
    const n = Number(sec);
    if (!Number.isFinite(n) || n < 0) return "00:00";
    const total = Math.floor(n);
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    const mm = String(mins).padStart(2, "0");
    const ss = String(secs).padStart(2, "0");
    return hrs > 0 ? `${hrs}:${mm}:${ss}` : `${mm}:${ss}`;
  }

  function isEditableTarget(el) {
    if (!el) return false;
    const tag = String(el.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
    if (el.isContentEditable) return true;
    if (typeof el.getAttribute === "function") {
      const ce = el.getAttribute("contenteditable");
      if (ce !== null && ce !== "false") return true;
    }
    if (typeof el.closest === "function") {
      try {
        if (el.closest('input, textarea, select, [contenteditable="true"], [contenteditable=""]')) {
          return true;
        }
      } catch {
        // Ignore selector errors in minimal DOMs
      }
    }
    return false;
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

  const api = {
    DEFAULT_SETTINGS,
    clampNumber,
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

  if (typeof window !== "undefined") {
    window.ViDubShared = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.ViDubShared = api;
  }
})();
