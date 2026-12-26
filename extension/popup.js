const PRESETS = {
  gemini: {
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    model: "gemini-3.5-flash-lite",
  },
  groq: {
    baseUrl: "https://api.groq.com/openai/v1",
    model: "llama-3.3-70b-versatile",
  },
  openai: {
    baseUrl: "https://api.openai.com/v1",
    model: "gpt-4o-mini",
  },
  ollama: {
    baseUrl: "http://localhost:11434/v1",
    model: "qwen2.5:7b",
  },
};

const VALID_SUBTITLE_MODES = new Set(["vi", "bilingual", "off"]);

const DEFAULT_SETTINGS = {
  serverUrl: "http://127.0.0.1:8000",
  voice: "vi-VN-HoaiMyNeural",
  sourceMode: "manual_subs_first",
  whisperModel: "base",
  translatorPreset: "free",
  translator: "free",
  llmBaseUrl: PRESETS.gemini.baseUrl,
  llmModel: PRESETS.gemini.model,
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

const els = {
  statusDot: document.getElementById("status-dot"),
  serverWarning: document.getElementById("server-warning"),
  openSidePanelBtn: document.getElementById("openSidePanelBtn"),
  voice: document.getElementById("voice"),
  multiSpeaker: document.getElementById("multiSpeaker"),
  sourceMode: document.getElementById("sourceMode"),
  whisperModel: document.getElementById("whisperModel"),
  asrProvider: document.getElementById("asrProvider"),
  asrKeyBox: document.getElementById("asr-key-box"),
  asrApiKey: document.getElementById("asrApiKey"),
  autoBufferPause: document.getElementById("autoBufferPause"),
  translatorPreset: document.getElementById("translatorPreset"),
  llmBox: document.getElementById("llm-box"),
  llmApiKey: document.getElementById("llmApiKey"),
  llmModel: document.getElementById("llmModel"),
  llmBaseUrl: document.getElementById("llmBaseUrl"),
  bgVolume: document.getElementById("bgVolume"),
  bgVolVal: document.getElementById("bgVolVal"),
  maxSpeed: document.getElementById("maxSpeed"),
  maxSpeedVal: document.getElementById("maxSpeedVal"),
  autoCompress: document.getElementById("autoCompress"),
  subtitleMode: document.getElementById("subtitleMode"),
  showSubtitles: document.getElementById("showSubtitles"),
  subtitleFontSize: document.getElementById("subtitleFontSize"),
  subtitleFontSizeVal: document.getElementById("subtitleFontSizeVal"),
  serverUrl: document.getElementById("serverUrl"),
  saveBtn: document.getElementById("saveBtn"),
  savedMsg: document.getElementById("saved-msg"),
};

function updatePresetVisibility(applyDefaults = false) {
  const preset = els.translatorPreset.value;
  if (preset === "free") {
    els.llmBox.classList.add("hidden");
  } else {
    els.llmBox.classList.remove("hidden");
    if (applyDefaults && PRESETS[preset]) {
      els.llmBaseUrl.value = PRESETS[preset].baseUrl;
      els.llmModel.value = PRESETS[preset].model;
    }
  }
  if (els.asrKeyBox && els.asrProvider) {
    if (els.asrProvider.value === "local") {
      els.asrKeyBox.classList.add("hidden");
    } else {
      els.asrKeyBox.classList.remove("hidden");
    }
  }
}

let serverHasEnvKey = false;
let lastNonOffSubtitleMode = "vi";
let lastSyncedSubtitleMode = "vi";

function clampFontSize(val) {
  const n = Math.round(Number(val));
  if (!Number.isFinite(n)) return DEFAULT_SETTINGS.subtitleFontSize;
  return Math.max(14, Math.min(32, n));
}

function normalizeServerUrl(url) {
  let cleaned = String(url || DEFAULT_SETTINGS.serverUrl).trim().replace(/\/+$/, "");
  if (!cleaned) return DEFAULT_SETTINGS.serverUrl;
  if (!/^https?:\/\//i.test(cleaned)) {
    cleaned = `http://${cleaned}`;
  }
  try {
    const parsed = new URL(cleaned);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return DEFAULT_SETTINGS.serverUrl;
    }
    return parsed.origin;
  } catch {
    return DEFAULT_SETTINGS.serverUrl;
  }
}

function syncSubtitleControls(mode) {
  const validMode = VALID_SUBTITLE_MODES.has(mode) ? mode : "vi";
  if (validMode !== "off") {
    lastNonOffSubtitleMode = validMode;
  }
  lastSyncedSubtitleMode = validMode;
  if (els.subtitleMode) {
    els.subtitleMode.value = validMode;
  }
  if (els.showSubtitles) {
    els.showSubtitles.checked = validMode !== "off";
  }
}

async function checkServerHealth(explicitUrl) {
  chrome.runtime.sendMessage({ type: "VIDUB_HEALTH", serverUrl: explicitUrl }, (resp) => {
    if (chrome.runtime.lastError || !resp || !resp.ok) {
      serverHasEnvKey = false;
      els.statusDot.textContent = "🔴 Chưa bật";
      els.statusDot.className = "status-pill offline";
      els.serverWarning.classList.remove("hidden");
      return;
    }
    serverHasEnvKey = Boolean(resp.data && resp.data.has_env_llm_key);
    els.statusDot.textContent = "🟢 Đã kết nối";
    els.statusDot.className = "status-pill online";
    els.serverWarning.classList.add("hidden");
  });
}

async function load() {
  const s = await chrome.storage.local.get({ ...DEFAULT_SETTINGS, subtitleMode: "" });
  els.voice.value = s.voice;
  els.sourceMode.value = s.sourceMode;
  els.whisperModel.value = s.whisperModel;
  els.translatorPreset.value = s.translatorPreset;
  els.llmApiKey.value = s.llmApiKey || "";
  els.llmModel.value =
    !s.llmModel || s.llmModel === "gemini-2.5-flash" ? PRESETS.gemini.model : s.llmModel;
  els.llmBaseUrl.value = s.llmBaseUrl || PRESETS.gemini.baseUrl;

  const bgPct = Math.round(Number(s.bgVolume ?? 0.15) * 100);
  els.bgVolume.value = String(bgPct);
  els.bgVolVal.textContent = `${bgPct}%`;

  const ms = Number(s.maxSpeed ?? 1.35);
  els.maxSpeed.value = String(ms);
  els.maxSpeedVal.textContent = `${ms.toFixed(2)}x`;

  const resolvedSubMode = VALID_SUBTITLE_MODES.has(s.subtitleMode)
    ? s.subtitleMode
    : s.showSubtitles === false
      ? "off"
      : "vi";
  syncSubtitleControls(resolvedSubMode);

  const fontSize = Math.min(30, clampFontSize(s.subtitleFontSize ?? DEFAULT_SETTINGS.subtitleFontSize));
  if (els.subtitleFontSize) {
    els.subtitleFontSize.value = String(fontSize);
  }
  if (els.subtitleFontSizeVal) {
    els.subtitleFontSizeVal.textContent = `${fontSize}px`;
  }

  if (els.autoCompress) {
    els.autoCompress.checked = s.autoCompress !== false;
  }
  if (els.multiSpeaker) {
    els.multiSpeaker.checked = Boolean(s.multiSpeaker);
  }
  if (els.asrProvider) {
    els.asrProvider.value = ["auto", "groq", "local"].includes(s.asrProvider) ? s.asrProvider : "auto";
  }
  if (els.asrApiKey) {
    els.asrApiKey.value = s.asrApiKey || "";
  }
  if (els.autoBufferPause) {
    els.autoBufferPause.checked = s.autoBufferPause !== false;
  }
  if (els.serverUrl) {
    els.serverUrl.value = normalizeServerUrl(s.serverUrl);
  }

  updatePresetVisibility(false);
  checkServerHealth(normalizeServerUrl(s.serverUrl));
}

els.translatorPreset.addEventListener("change", () => updatePresetVisibility(true));
if (els.asrProvider) {
  els.asrProvider.addEventListener("change", () => updatePresetVisibility(false));
}
els.bgVolume.addEventListener("input", () => {
  els.bgVolVal.textContent = `${els.bgVolume.value}%`;
});
els.maxSpeed.addEventListener("input", () => {
  els.maxSpeedVal.textContent = `${Number(els.maxSpeed.value).toFixed(2)}x`;
});

if (els.subtitleMode) {
  els.subtitleMode.addEventListener("change", () => {
    syncSubtitleControls(els.subtitleMode.value);
  });
}

if (els.showSubtitles) {
  els.showSubtitles.addEventListener("change", () => {
    if (els.showSubtitles.checked) {
      const current = els.subtitleMode ? els.subtitleMode.value : "vi";
      syncSubtitleControls(current === "off" || !VALID_SUBTITLE_MODES.has(current) ? lastNonOffSubtitleMode : current);
    } else {
      syncSubtitleControls("off");
    }
  });
}

if (els.subtitleFontSize) {
  els.subtitleFontSize.addEventListener("input", () => {
    const px = clampFontSize(els.subtitleFontSize.value);
    if (els.subtitleFontSizeVal) {
      els.subtitleFontSizeVal.textContent = `${px}px`;
    }
  });
}

if (els.openSidePanelBtn) {
  els.openSidePanelBtn.addEventListener("click", () => {
    const closePopupIfAvailable = () => {
      if (typeof window !== "undefined" && typeof window.close === "function") {
        window.close();
      }
    };

    const triggerOpen = (tabId) => {
      chrome.runtime.sendMessage({ type: "VIDUB_OPEN_SIDEPANEL", tabId }, () => {
        void chrome.runtime.lastError;
      });

      if (chrome.sidePanel && typeof chrome.sidePanel.open === "function" && tabId != null) {
        try {
          const opened = chrome.sidePanel.open({ tabId });
          if (opened && typeof opened.then === "function") {
            opened.then(closePopupIfAvailable).catch(() => {});
          } else {
            closePopupIfAvailable();
          }
          return;
        } catch {
          // Background message already sent above
        }
      }
    };

    if (chrome.tabs && typeof chrome.tabs.query === "function") {
      chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        void chrome.runtime.lastError;
        const activeTab = Array.isArray(tabs) && tabs.length ? tabs[0] : null;
        const tabId = activeTab && activeTab.id != null ? activeTab.id : undefined;
        triggerOpen(tabId);
      });
    } else {
      triggerOpen(undefined);
    }
  });
}

els.saveBtn.addEventListener("click", async () => {
  const preset = els.translatorPreset.value;
  const serverUrl = normalizeServerUrl(els.serverUrl ? els.serverUrl.value : DEFAULT_SETTINGS.serverUrl);
  if (els.serverUrl) els.serverUrl.value = serverUrl;

  let subtitleMode =
    els.subtitleMode && VALID_SUBTITLE_MODES.has(els.subtitleMode.value)
      ? els.subtitleMode.value
      : els.showSubtitles.checked
        ? "vi"
        : "off";
  if (!els.showSubtitles.checked && subtitleMode !== "off" && subtitleMode === lastSyncedSubtitleMode) {
    subtitleMode = "off";
  } else if (els.showSubtitles.checked && subtitleMode === "off" && subtitleMode === lastSyncedSubtitleMode) {
    subtitleMode = lastNonOffSubtitleMode || "vi";
  }
  syncSubtitleControls(subtitleMode);
  const showSubtitles = subtitleMode !== "off";

  const subtitleFontSize = els.subtitleFontSize
    ? clampFontSize(els.subtitleFontSize.value)
    : DEFAULT_SETTINGS.subtitleFontSize;

  const updated = {
    serverUrl,
    voice: els.voice.value,
    sourceMode: els.sourceMode.value,
    whisperModel: els.whisperModel.value,
    translatorPreset: preset,
    translator: preset === "free" ? "free" : "llm",
    llmApiKey: els.llmApiKey.value.trim(),
    llmModel: els.llmModel.value.trim() || PRESETS.gemini.model,
    llmBaseUrl: els.llmBaseUrl.value.trim() || PRESETS.gemini.baseUrl,
    bgVolume: Number(els.bgVolume.value) / 100,
    maxSpeed: Number(els.maxSpeed.value),
    showSubtitles,
    subtitleMode,
    subtitleFontSize,
    autoCompress: els.autoCompress ? Boolean(els.autoCompress.checked) : DEFAULT_SETTINGS.autoCompress,
    multiSpeaker: els.multiSpeaker ? Boolean(els.multiSpeaker.checked) : DEFAULT_SETTINGS.multiSpeaker,
    asrProvider: els.asrProvider ? els.asrProvider.value : DEFAULT_SETTINGS.asrProvider,
    asrApiKey: els.asrApiKey ? els.asrApiKey.value.trim() : "",
    autoBufferPause: els.autoBufferPause ? Boolean(els.autoBufferPause.checked) : DEFAULT_SETTINGS.autoBufferPause,
  };
  await chrome.storage.local.set(updated);
  checkServerHealth(serverUrl);

  const needsKey =
    updated.translator === "llm" &&
    preset !== "ollama" &&
    !updated.llmApiKey &&
    !serverHasEnvKey;
  els.savedMsg.textContent = needsKey
    ? "⚠ Đã lưu (chưa có API Key)"
    : "✓ Đã lưu!";
  setTimeout(() => {
    els.savedMsg.textContent = "";
  }, 2400);

  // Notify open YouTube tabs (content.js also listens to chrome.storage.onChanged)
  chrome.tabs.query({ url: "https://www.youtube.com/*" }, (tabs) => {
    void chrome.runtime.lastError;
    for (const tab of tabs || []) {
      if (tab.id) {
        chrome.tabs.sendMessage(tab.id, { type: "VIDUB_SETTINGS_UPDATED" }, () => {
          void chrome.runtime.lastError;
        });
      }
    }
  });
});

load();
