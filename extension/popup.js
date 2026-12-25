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
};

const els = {
  statusDot: document.getElementById("status-dot"),
  serverWarning: document.getElementById("server-warning"),
  voice: document.getElementById("voice"),
  sourceMode: document.getElementById("sourceMode"),
  whisperModel: document.getElementById("whisperModel"),
  translatorPreset: document.getElementById("translatorPreset"),
  llmBox: document.getElementById("llm-box"),
  llmApiKey: document.getElementById("llmApiKey"),
  llmModel: document.getElementById("llmModel"),
  llmBaseUrl: document.getElementById("llmBaseUrl"),
  bgVolume: document.getElementById("bgVolume"),
  bgVolVal: document.getElementById("bgVolVal"),
  maxSpeed: document.getElementById("maxSpeed"),
  maxSpeedVal: document.getElementById("maxSpeedVal"),
  showSubtitles: document.getElementById("showSubtitles"),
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
}

let serverHasEnvKey = false;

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
  const s = await chrome.storage.local.get(DEFAULT_SETTINGS);
  els.voice.value = s.voice;
  els.sourceMode.value = s.sourceMode;
  els.whisperModel.value = s.whisperModel;
  els.translatorPreset.value = s.translatorPreset;
  els.llmApiKey.value = s.llmApiKey || "";
  els.llmModel.value =
    !s.llmModel || s.llmModel === "gemini-2.5-flash" ? PRESETS.gemini.model : s.llmModel;
  els.llmBaseUrl.value = s.llmBaseUrl || PRESETS.gemini.baseUrl;
  const bgPct = Math.round((Number(s.bgVolume ?? 0.15)) * 100);
  els.bgVolume.value = String(bgPct);
  els.bgVolVal.textContent = `${bgPct}%`;
  const ms = Number(s.maxSpeed ?? 1.35);
  els.maxSpeed.value = String(ms);
  els.maxSpeedVal.textContent = `${ms.toFixed(2)}x`;
  els.showSubtitles.checked = Boolean(s.showSubtitles);
  if (els.serverUrl) {
    els.serverUrl.value = normalizeServerUrl(s.serverUrl);
  }
  updatePresetVisibility(false);
  checkServerHealth(normalizeServerUrl(s.serverUrl));
}

els.translatorPreset.addEventListener("change", () => updatePresetVisibility(true));
els.bgVolume.addEventListener("input", () => {
  els.bgVolVal.textContent = `${els.bgVolume.value}%`;
});
els.maxSpeed.addEventListener("input", () => {
  els.maxSpeedVal.textContent = `${Number(els.maxSpeed.value).toFixed(2)}x`;
});

els.saveBtn.addEventListener("click", async () => {
  const preset = els.translatorPreset.value;
  const serverUrl = normalizeServerUrl(els.serverUrl ? els.serverUrl.value : DEFAULT_SETTINGS.serverUrl);
  if (els.serverUrl) els.serverUrl.value = serverUrl;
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
    showSubtitles: els.showSubtitles.checked,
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
  setTimeout(() => { els.savedMsg.textContent = ""; }, 2400);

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
