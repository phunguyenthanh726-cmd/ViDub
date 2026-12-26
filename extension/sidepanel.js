const DEFAULT_SERVER_URL = "http://127.0.0.1:8000";

const DEFAULT_SETTINGS = {
  serverUrl: DEFAULT_SERVER_URL,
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
};

const IT_GLOSSARY_PRESET = [
  { source: "API", target: "API" },
  { source: "OAuth", target: "OAuth" },
  { source: "SMTP", target: "SMTP" },
  { source: "IMAP", target: "IMAP" },
  { source: "Docker", target: "Docker" },
  { source: "Kubernetes", target: "Kubernetes" },
];

const els = {
  videoTitle: document.getElementById("sp-video-title"),
  statusBadge: document.getElementById("sp-status-badge"),
  sourceBadge: document.getElementById("sp-source-badge"),
  cueCount: document.getElementById("sp-cue-count"),
  glossaryCount: document.getElementById("sp-glossary-count"),
  progressWrap: document.getElementById("sp-progress-wrap"),
  progressLabel: document.getElementById("sp-progress-label"),
  progressSpeed: document.getElementById("sp-progress-speed"),
  fullProcessBtn: document.getElementById("sp-full-process-btn"),
  progressFill: document.getElementById("sp-progress-fill"),

  tabBtnTranscript: document.getElementById("tab-btn-transcript"),
  tabBtnSummary: document.getElementById("tab-btn-summary"),
  tabBtnGlossary: document.getElementById("tab-btn-glossary"),

  panelTranscript: document.getElementById("panel-transcript"),
  panelSummary: document.getElementById("panel-summary"),
  panelGlossary: document.getElementById("panel-glossary"),

  transcriptSearch: document.getElementById("transcript-search"),
  transcriptSearchClear: document.getElementById("transcript-search-clear"),
  modeViBtn: document.getElementById("mode-vi-btn"),
  modeBilingualBtn: document.getElementById("mode-bilingual-btn"),
  autoScrollResumeBtn: document.getElementById("autoscroll-resume-btn"),
  transcriptList: document.getElementById("transcript-list"),
  transcriptEmpty: document.getElementById("transcript-empty"),

  btnSummarizeNow: document.getElementById("btn-summarize-now"),
  btnSummarizeAll: document.getElementById("btn-summarize-all"),
  summaryStatus: document.getElementById("summary-status"),
  summaryError: document.getElementById("summary-error"),
  summaryEmpty: document.getElementById("summary-empty"),
  summaryContent: document.getElementById("summary-content"),
  summaryMeta: document.getElementById("summary-meta"),
  summaryOverviewText: document.getElementById("summary-overview-text"),
  summaryChapters: document.getElementById("summary-chapters"),

  glossaryForm: document.getElementById("glossary-form"),
  glossarySource: document.getElementById("glossary-source"),
  glossaryTarget: document.getElementById("glossary-target"),
  glossaryAddBtn: document.getElementById("glossary-add-btn"),
  glossaryPresetItBtn: document.getElementById("glossary-preset-it-btn"),
  glossaryClearBtn: document.getElementById("glossary-clear-btn"),
  glossaryFeedback: document.getElementById("glossary-feedback"),
  glossaryList: document.getElementById("glossary-list"),
  glossaryEmpty: document.getElementById("glossary-empty"),
};

const uiState = {
  activeTab: "transcript",
  bilingual: false,
  searchQuery: "",
  userScrolled: false,
  programmaticScrollUntil: 0,
  renderedCueSignature: "",
  cueElementsById: new Map(),
  highlightedCueId: null,
  summarizing: false,
  glossary: [],
  live: {
    tabId: null,
    active: false,
    sessionId: null,
    videoId: null,
    title: "",
    currentTime: 0,
    activeCueId: null,
    cues: [],
    status: "idle",
    sourceKind: "",
    error: "",
    progressPct: 0,
    duration: 0,
    coveredRanges: [],
    stage: "",
    processingSpeedX: 0,
    fullVideoMode: false,
    asrProviderUsed: "",
    autoPausedByBuffer: false,
  },
};

function setClass(el, className, enabled) {
  if (!el || !el.classList) return;
  if (enabled) {
    el.classList.add(className);
  } else {
    el.classList.remove(className);
  }
}

function setAttr(el, name, value) {
  if (el && typeof el.setAttribute === "function") {
    el.setAttribute(name, value);
  }
}

function clearChildren(el) {
  if (!el) return;
  if (typeof el.replaceChildren === "function") {
    el.replaceChildren();
    return;
  }
  while (el.firstChild) {
    el.removeChild(el.firstChild);
  }
  if (Array.isArray(el.children)) {
    el.children.length = 0;
  }
}

function normalizeServerUrl(url) {
  let cleaned = String(url || DEFAULT_SERVER_URL).trim().replace(/\/+$/, "");
  if (!cleaned) return DEFAULT_SERVER_URL;
  if (!/^https?:\/\//i.test(cleaned)) {
    cleaned = `http://${cleaned}`;
  }
  try {
    const parsed = new URL(cleaned);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return DEFAULT_SERVER_URL;
    }
    return parsed.origin;
  } catch {
    return DEFAULT_SERVER_URL;
  }
}

function formatTime(sec) {
  const numeric = Number(sec);
  const clamped = Number.isFinite(numeric) && numeric > 0 ? Math.floor(numeric) : 0;
  const hrs = Math.floor(clamped / 3600);
  const mins = Math.floor((clamped % 3600) / 60);
  const secs = clamped % 60;
  const pad = (n) => String(n).padStart(2, "0");
  if (hrs > 0) {
    return `${hrs}:${pad(mins)}:${pad(secs)}`;
  }
  return `${pad(mins)}:${pad(secs)}`;
}

function formatSpeakerBadge(speaker) {
  const raw = String(speaker || "").trim();
  if (!raw) return null;
  const lower = raw.toLowerCase();
  if (lower === "speaker m" || lower === "speaker_m" || lower === "male") {
    return { label: "🎙 Nam", cls: "speaker-m" };
  }
  if (lower === "speaker f" || lower === "speaker_f" || lower === "female") {
    return { label: "🎙 Nữ", cls: "speaker-f" };
  }
  if (lower.includes("speaker m") || lower.includes("speaker_m") || lower.includes("male")) {
    return { label: `🎙 ${raw}`, cls: "speaker-m" };
  }
  if (lower.includes("speaker f") || lower.includes("speaker_f") || lower.includes("female")) {
    return { label: `🎙 ${raw}`, cls: "speaker-f" };
  }
  return { label: `🎙 ${raw}`, cls: "speaker-other" };
}

function formatSourceKind(sourceKind) {
  const kind = String(sourceKind || "").trim().toLowerCase();
  if (!kind) return "";
  if (kind === "manual_sub" || kind === "manual_subs") return "Sub gốc tác giả";
  if (kind === "whisper_chunk" || kind === "whisper") return "Whisper Audio";
  if (kind === "cache") return "Cache cục bộ";
  return String(sourceKind);
}

function formatStatus(status, active) {
  const st = String(status || "").trim().toLowerCase();
  if (st === "error") return { text: "Lỗi phiên", cls: "error" };
  if (st === "connecting" || st === "resolving" || st === "starting" || st === "buffering") {
    return { text: "Đang tải...", cls: "loading" };
  }
  if (st === "streaming") {
    return { text: "Đang thuyết minh", cls: "live" };
  }
  if (st === "ready") {
    return active ? { text: "Đang thuyết minh", cls: "live" } : { text: "Đã sẵn sàng", cls: "live" };
  }
  if (active) {
    return { text: "Đang hoạt động", cls: "live" };
  }
  return { text: "Chờ thuyết minh", cls: "idle" };
}

function normalizeGlossary(list) {
  if (!Array.isArray(list)) return [];
  const seen = new Map();
  const out = [];
  for (const item of list) {
    if (!item || typeof item !== "object") continue;
    const source = String(item.source || "").trim();
    const target = String(item.target || "").trim();
    if (!source || !target) continue;
    const key = source.toLowerCase();
    if (seen.has(key)) {
      out[seen.get(key)] = { source, target };
    } else {
      seen.set(key, out.length);
      out.push({ source, target });
    }
  }
  return out;
}

function getCueId(cue, fallbackIdx) {
  if (!cue || typeof cue !== "object") return `cue_${fallbackIdx}`;
  return String(cue.cue_id || cue.cueId || cue.id || `cue_${fallbackIdx}`);
}

function getCueVi(cue) {
  if (!cue || typeof cue !== "object") return "";
  return String(cue.text_vi ?? cue.textVi ?? "").trim();
}

function getCueEn(cue) {
  if (!cue || typeof cue !== "object") return "";
  return String(cue.text_en ?? cue.textEn ?? "").trim();
}

function switchTab(tabName) {
  uiState.activeTab = tabName;
  const tabs = [
    { key: "transcript", btn: els.tabBtnTranscript, panel: els.panelTranscript },
    { key: "summary", btn: els.tabBtnSummary, panel: els.panelSummary },
    { key: "glossary", btn: els.tabBtnGlossary, panel: els.panelGlossary },
  ];
  for (const tab of tabs) {
    const isActive = tab.key === tabName;
    setClass(tab.btn, "active", isActive);
    setAttr(tab.btn, "aria-selected", isActive ? "true" : "false");
    setClass(tab.panel, "active", isActive);
    setClass(tab.panel, "hidden", !isActive);
  }
  if (tabName === "transcript" && !uiState.userScrolled) {
    scrollToActiveCue(false);
  }
}

function renderHeader() {
  const { title, status, active, sourceKind, cues } = uiState.live;
  const cleanTitle = String(title || "").trim() || "Chưa kết nối video YouTube";
  if (els.videoTitle) {
    els.videoTitle.textContent = cleanTitle;
    els.videoTitle.title = cleanTitle;
  }

  const stInfo = formatStatus(status, active);
  if (els.statusBadge) {
    els.statusBadge.textContent = stInfo.text;
    els.statusBadge.className = `sp-badge ${stInfo.cls}`;
  }

  const sourceLabel = formatSourceKind(sourceKind);
  if (els.sourceBadge) {
    if (sourceLabel) {
      els.sourceBadge.textContent = sourceLabel;
      setClass(els.sourceBadge, "hidden", false);
    } else {
      els.sourceBadge.textContent = "";
      setClass(els.sourceBadge, "hidden", true);
    }
  }

  const count = Array.isArray(cues) ? cues.length : 0;
  if (els.cueCount) {
    els.cueCount.textContent = `${count} câu`;
  }

  renderProgressBanner();
}

function renderProgressBanner() {
  if (!els.progressWrap) return;
  const { active, sessionId, status, stage, progressPct, duration, coveredRanges, processingSpeedX, fullVideoMode, autoPausedByBuffer } = uiState.live;
  const show = Boolean(active || sessionId || progressPct > 0);
  setClass(els.progressWrap, "hidden", !show);
  if (!show) return;

  const pct = status === "ready" ? 100 : Math.max(0, Math.min(100, Number(progressPct || 0)));
  const ranges = Array.isArray(coveredRanges) ? coveredRanges : [];
  const coveredSec = ranges.reduce(
    (acc, pair) => acc + (Array.isArray(pair) && pair.length >= 2 ? Math.max(0, Number(pair[1]) - Number(pair[0])) : 0),
    0
  );

  if (els.progressLabel) {
    if (autoPausedByBuffer) {
      els.progressLabel.textContent = `⏳ Đang chờ đệm (${Math.round(pct)}%)`;
    } else if (status === "ready") {
      els.progressLabel.textContent = "✅ Đã hoàn tất 100%";
    } else if (duration > 0) {
      els.progressLabel.textContent = `${formatTime(coveredSec)} / ${formatTime(duration)} (${Math.round(pct)}%)`;
    } else {
      els.progressLabel.textContent = stage === "whisper" ? "Đang nhận diện Whisper..." : "Đang chuẩn bị...";
    }
  }
  if (els.progressSpeed) {
    if (processingSpeedX > 0 && status !== "ready") {
      els.progressSpeed.textContent = `${processingSpeedX.toFixed(1)}x`;
      setClass(els.progressSpeed, "hidden", false);
    } else {
      setClass(els.progressSpeed, "hidden", true);
    }
  }
  if (els.fullProcessBtn) {
    const hideFull = status === "ready" || status === "error" || Boolean(fullVideoMode) || !sessionId;
    setClass(els.fullProcessBtn, "hidden", hideFull);
  }
  if (els.progressFill) {
    if (els.progressFill.style) {
      els.progressFill.style.width = `${pct.toFixed(1)}%`;
    }
    setClass(els.progressFill, "done", status === "ready");
  }
}

function jumpToTime(timeSec, cueId = null) {
  const numeric = Number(timeSec);
  const safeTime = Number.isFinite(numeric) && numeric >= 0 ? numeric : 0;
  uiState.userScrolled = false;
  setClass(els.autoScrollResumeBtn, "hidden", true);

  if (chrome.runtime && typeof chrome.runtime.sendMessage === "function") {
    chrome.runtime.sendMessage(
      {
        type: "VIDUB_SIDEPANEL_JUMP",
        tabId: uiState.live.tabId,
        time: safeTime,
        cueId: cueId || null,
      },
      () => {
        void chrome.runtime.lastError;
      }
    );
  }
}

function buildCueSignature(cues, query, bilingual) {
  const len = cues.length;
  const firstId = len > 0 ? getCueId(cues[0], 0) : "";
  const lastCue = len > 0 ? cues[len - 1] : null;
  const lastId = lastCue ? getCueId(lastCue, len - 1) : "";
  const lastVi = lastCue ? getCueVi(lastCue) : "";
  const lastSpeaker = lastCue ? String(lastCue.speaker || "") : "";
  const sid = uiState.live.sessionId || "";
  const act = uiState.live.active ? 1 : 0;
  return `${sid}|${act}|${len}|${firstId}|${lastId}|${lastVi}|${lastSpeaker}|${query}|${bilingual ? 1 : 0}`;
}

function createEmptyMessage(icon, titleText, subText) {
  const box = document.createElement("div");
  box.className = "sp-empty";

  if (icon) {
    const iconEl = document.createElement("div");
    iconEl.className = "sp-empty-icon";
    setAttr(iconEl, "aria-hidden", "true");
    iconEl.textContent = icon;
    box.appendChild(iconEl);
  }

  const titleEl = document.createElement("p");
  titleEl.className = "sp-empty-title";
  titleEl.textContent = titleText;
  box.appendChild(titleEl);

  const subEl = document.createElement("p");
  subEl.className = "sp-empty-sub";
  subEl.textContent = subText;
  box.appendChild(subEl);

  return box;
}

function scrollToActiveCue(smooth = true) {
  if (uiState.activeTab !== "transcript" || uiState.userScrolled || uiState.searchQuery) {
    return;
  }
  const activeId = uiState.live.activeCueId;
  if (!activeId) return;
  const el = uiState.cueElementsById.get(String(activeId));
  if (!el || typeof el.scrollIntoView !== "function") return;

  uiState.programmaticScrollUntil = Date.now() + 350;
  try {
    el.scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "nearest" });
  } catch {
    el.scrollIntoView();
  }
}

function updateActiveCueHighlight() {
  const nextActiveId = uiState.live.activeCueId ? String(uiState.live.activeCueId) : null;
  if (uiState.highlightedCueId && uiState.highlightedCueId !== nextActiveId) {
    const prevEl = uiState.cueElementsById.get(uiState.highlightedCueId);
    setClass(prevEl, "active", false);
  }
  uiState.highlightedCueId = nextActiveId;
  if (nextActiveId) {
    const nextEl = uiState.cueElementsById.get(nextActiveId);
    setClass(nextEl, "active", true);
    scrollToActiveCue(true);
  }
}

function renderTranscript(forceRebuild = false) {
  if (!els.transcriptList) return;
  const cues = Array.isArray(uiState.live.cues) ? uiState.live.cues : [];
  const query = uiState.searchQuery.trim().toLowerCase();
  const signature = buildCueSignature(cues, query, uiState.bilingual);

  if (!forceRebuild && signature === uiState.renderedCueSignature) {
    updateActiveCueHighlight();
    return;
  }
  uiState.renderedCueSignature = signature;
  uiState.cueElementsById.clear();
  clearChildren(els.transcriptList);

  const filtered = query
    ? cues.filter((cue) => {
        const vi = getCueVi(cue).toLowerCase();
        const en = getCueEn(cue).toLowerCase();
        const spk = String(cue.speaker || "").toLowerCase();
        return vi.includes(query) || en.includes(query) || spk.includes(query);
      })
    : cues;

  if (filtered.length === 0) {
    if (query) {
      els.transcriptList.appendChild(
        createEmptyMessage("🔍", "Không tìm thấy lời thoại phù hợp", `Không có câu nào khớp với "${uiState.searchQuery.trim()}".`)
      );
    } else if (uiState.live.active) {
      els.transcriptList.appendChild(
        createEmptyMessage("⏳", "Đang chuẩn bị lời thoại...", "Câu đầu tiên sẽ xuất hiện sau vài giây.")
      );
    } else {
      els.transcriptList.appendChild(
        createEmptyMessage(
          "🎧",
          "Chưa có lời thoại trực tiếp",
          "Mở video YouTube tiếng Anh và bấm nút 🇻🇳 Thuyết minh trên thanh điều khiển player để xem lời thoại."
        )
      );
    }
    return;
  }

  const activeId = uiState.live.activeCueId ? String(uiState.live.activeCueId) : null;

  for (let i = 0; i < filtered.length; i += 1) {
    const cue = filtered[i];
    const cueId = getCueId(cue, i);
    const startSec = Number(cue.start) || 0;
    const viText = getCueVi(cue);
    const enText = getCueEn(cue);
    const speakerInfo = formatSpeakerBadge(cue.speaker);

    const card = document.createElement("div");
    card.className = "cue-item";
    setAttr(card, "role", "listitem");
    setAttr(card, "tabindex", "0");
    setAttr(card, "data-cue-id", cueId);
    setAttr(card, "data-start", String(startSec));
    if (activeId && cueId === activeId) {
      setClass(card, "active", true);
    }

    const meta = document.createElement("div");
    meta.className = "cue-meta";

    const timeBtn = document.createElement("button");
    timeBtn.type = "button";
    timeBtn.className = "cue-time-btn";
    timeBtn.textContent = formatTime(startSec);
    timeBtn.addEventListener("click", (ev) => {
      if (ev && typeof ev.stopPropagation === "function") ev.stopPropagation();
      jumpToTime(startSec, cueId);
    });
    meta.appendChild(timeBtn);

    if (speakerInfo) {
      const spkEl = document.createElement("span");
      spkEl.className = `cue-speaker-badge ${speakerInfo.cls}`;
      spkEl.textContent = speakerInfo.label;
      meta.appendChild(spkEl);
    }

    card.appendChild(meta);

    const viEl = document.createElement("p");
    viEl.className = "cue-text-vi";
    viEl.textContent = viText || enText || "(Đang dịch...)";
    card.appendChild(viEl);

    if (uiState.bilingual && enText) {
      const enEl = document.createElement("p");
      enEl.className = "cue-text-en";
      enEl.textContent = enText;
      card.appendChild(enEl);
    }

    card.addEventListener("click", () => {
      jumpToTime(startSec, cueId);
    });
    card.addEventListener("keydown", (ev) => {
      if (ev && (ev.key === "Enter" || ev.key === " ")) {
        if (typeof ev.preventDefault === "function") ev.preventDefault();
        jumpToTime(startSec, cueId);
      }
    });

    uiState.cueElementsById.set(cueId, card);
    els.transcriptList.appendChild(card);
  }

  uiState.highlightedCueId = activeId;
  scrollToActiveCue(false);
}

function updateBilingualToggleUI() {
  setClass(els.modeViBtn, "active", !uiState.bilingual);
  setClass(els.modeBilingualBtn, "active", uiState.bilingual);
}

function applyIncomingState(incomingState, tabId) {
  if (tabId !== undefined && tabId !== null) {
    uiState.live.tabId = tabId;
  }
  if (!incomingState || typeof incomingState !== "object") {
    renderHeader();
    renderTranscript(false);
    return;
  }

  const prevSessionId = uiState.live.sessionId;
  uiState.live.active = Boolean(incomingState.active);
  uiState.live.sessionId = incomingState.sessionId || null;
  uiState.live.videoId = incomingState.videoId || null;
  uiState.live.title = incomingState.title || "";
  uiState.live.currentTime = Number(incomingState.currentTime) || 0;
  uiState.live.activeCueId = incomingState.activeCueId || null;
  uiState.live.cues = Array.isArray(incomingState.cues) ? incomingState.cues : [];
  uiState.live.status = incomingState.status || (uiState.live.active ? "streaming" : "idle");
  uiState.live.sourceKind = incomingState.sourceKind || incomingState.source_kind || "";
  uiState.live.error = incomingState.error || "";
  uiState.live.progressPct = Number(incomingState.progressPct ?? incomingState.progress_pct ?? 0);
  uiState.live.duration = Number(incomingState.duration || 0);
  uiState.live.coveredRanges = Array.isArray(incomingState.coveredRanges)
    ? incomingState.coveredRanges
    : Array.isArray(incomingState.covered_ranges)
      ? incomingState.covered_ranges
      : [];
  uiState.live.stage = String(incomingState.stage || "");
  uiState.live.processingSpeedX = Number(incomingState.processingSpeedX ?? incomingState.processing_speed_x ?? 0);
  uiState.live.fullVideoMode = Boolean(incomingState.fullVideoMode ?? incomingState.full_video_mode);
  uiState.live.asrProviderUsed = String(incomingState.asrProviderUsed || incomingState.asr_provider_used || "");
  uiState.live.autoPausedByBuffer = Boolean(incomingState.autoPausedByBuffer);

  if (prevSessionId && uiState.live.sessionId && prevSessionId !== uiState.live.sessionId) {
    uiState.userScrolled = false;
    setClass(els.autoScrollResumeBtn, "hidden", true);
    setSummaryFeedback("", "");
    setClass(els.summaryContent, "hidden", true);
    setClass(els.summaryEmpty, "hidden", false);
  }

  renderHeader();
  renderTranscript(false);
}

function setSummaryFeedback(statusMsg, errorMsg) {
  if (els.summaryStatus) {
    els.summaryStatus.textContent = statusMsg || "";
    setClass(els.summaryStatus, "hidden", !statusMsg);
  }
  if (els.summaryError) {
    els.summaryError.textContent = errorMsg || "";
    setClass(els.summaryError, "hidden", !errorMsg);
  }
}

function setSummaryButtonsDisabled(disabled) {
  if (els.btnSummarizeNow) els.btnSummarizeNow.disabled = disabled;
  if (els.btnSummarizeAll) els.btnSummarizeAll.disabled = disabled;
}

function renderSummaryResult(data) {
  const overview = String((data && data.overview) || "").trim();
  const chapters = Array.isArray(data && data.chapters) ? data.chapters : [];
  const covered = Number(data && data.cues_covered) || 0;

  setClass(els.summaryEmpty, "hidden", true);
  setClass(els.summaryContent, "hidden", false);

  if (els.summaryMeta) {
    els.summaryMeta.textContent = covered > 0 ? `${covered} câu thoại` : "";
    setClass(els.summaryMeta, "hidden", covered <= 0);
  }
  if (els.summaryOverviewText) {
    els.summaryOverviewText.textContent = overview || "Chưa có nội dung tổng quan.";
  }

  if (!els.summaryChapters) return;
  clearChildren(els.summaryChapters);

  if (chapters.length === 0) {
    const emptyNote = document.createElement("p");
    emptyNote.className = "sp-empty-sub";
    emptyNote.textContent = "Chưa đủ đoạn hội thoại để tách mốc chương.";
    els.summaryChapters.appendChild(emptyNote);
    return;
  }

  for (const ch of chapters) {
    if (!ch || typeof ch !== "object") continue;
    const ts = Number(ch.timestamp) || 0;
    const titleText = String(ch.title || "").trim() || `Mốc ${formatTime(ts)}`;
    const summaryText = String(ch.summary || "").trim();

    const item = document.createElement("div");
    item.className = "chapter-item";
    setAttr(item, "role", "listitem");
    setAttr(item, "tabindex", "0");

    const head = document.createElement("div");
    head.className = "chapter-head";

    const timeEl = document.createElement("span");
    timeEl.className = "chapter-time";
    timeEl.textContent = formatTime(ts);
    head.appendChild(timeEl);

    const titleEl = document.createElement("span");
    titleEl.className = "chapter-title";
    titleEl.textContent = titleText;
    head.appendChild(titleEl);

    item.appendChild(head);

    if (summaryText) {
      const descEl = document.createElement("p");
      descEl.className = "chapter-summary";
      descEl.textContent = summaryText;
      item.appendChild(descEl);
    }

    item.addEventListener("click", () => {
      jumpToTime(ts, null);
    });
    item.addEventListener("keydown", (ev) => {
      if (ev && (ev.key === "Enter" || ev.key === " ")) {
        if (typeof ev.preventDefault === "function") ev.preventDefault();
        jumpToTime(ts, null);
      }
    });

    els.summaryChapters.appendChild(item);
  }
}

async function requestSummary(mode) {
  if (uiState.summarizing) return;
  if (!uiState.live.sessionId) {
    setSummaryFeedback("", "Hãy mở video YouTube và bật nút 🇻🇳 Thuyết minh trước khi tóm tắt.");
    return;
  }

  uiState.summarizing = true;
  setSummaryButtonsDisabled(true);
  setSummaryFeedback(
    mode === "now" ? "Đang tóm tắt nội dung tới vị trí đang xem..." : "Đang tóm tắt toàn bộ lời thoại đã dịch...",
    ""
  );

  try {
    const settings = await chrome.storage.local.get(DEFAULT_SETTINGS);
    const serverUrl = normalizeServerUrl(settings.serverUrl);
    const upToTime =
      mode === "now" && Number.isFinite(uiState.live.currentTime) && uiState.live.currentTime > 0
        ? uiState.live.currentTime
        : null;

    const payload = {
      up_to_time: upToTime,
      llm_api_key: settings.llmApiKey ? String(settings.llmApiKey).trim() : null,
      llm_base_url: settings.llmBaseUrl ? String(settings.llmBaseUrl).trim() : null,
      llm_model: settings.llmModel ? String(settings.llmModel).trim() : null,
    };

    chrome.runtime.sendMessage(
      {
        type: "VIDUB_SUMMARIZE",
        sessionId: uiState.live.sessionId,
        serverUrl,
        payload,
      },
      (resp) => {
        uiState.summarizing = false;
        setSummaryButtonsDisabled(false);

        if (chrome.runtime.lastError || !resp || !resp.ok) {
          const errMsg =
            (resp && resp.error) ||
            (chrome.runtime.lastError && chrome.runtime.lastError.message) ||
            "Không thể tạo tóm tắt lúc này.";
          setSummaryFeedback("", errMsg);
          return;
        }
        setSummaryFeedback("", "");
        renderSummaryResult(resp.data || {});
      }
    );
  } catch (err) {
    uiState.summarizing = false;
    setSummaryButtonsDisabled(false);
    setSummaryFeedback("", (err && err.message) || "Đã xảy ra lỗi khi gửi yêu cầu tóm tắt.");
  }
}

let glossaryFeedbackTimer = null;
function showGlossaryFeedback(msg, isWarn = false) {
  if (!els.glossaryFeedback) return;
  if (glossaryFeedbackTimer) clearTimeout(glossaryFeedbackTimer);
  els.glossaryFeedback.textContent = msg;
  setClass(els.glossaryFeedback, "warn", isWarn);
  setClass(els.glossaryFeedback, "hidden", !msg);
  if (msg) {
    glossaryFeedbackTimer = setTimeout(() => {
      if (els.glossaryFeedback) {
        els.glossaryFeedback.textContent = "";
        setClass(els.glossaryFeedback, "hidden", true);
      }
    }, 2400);
  }
}

async function persistGlossary(nextGlossary, feedbackMsg) {
  uiState.glossary = normalizeGlossary(nextGlossary);
  renderGlossary();
  await chrome.storage.local.set({ glossary: uiState.glossary });
  if (feedbackMsg) {
    showGlossaryFeedback(feedbackMsg, false);
  }
}

function renderGlossary() {
  const list = uiState.glossary;
  if (els.glossaryCount) {
    els.glossaryCount.textContent = String(list.length);
  }
  setClass(els.glossaryClearBtn, "hidden", list.length === 0);

  if (!els.glossaryList) return;
  clearChildren(els.glossaryList);

  if (list.length === 0) {
    els.glossaryList.appendChild(
      createEmptyMessage(
        "",
        "Chưa có thuật ngữ nào",
        "Thêm từ như SMTP → SMTP, queue → hàng đợi hoặc bấm ⚡ Bộ từ điển IT."
      )
    );
    return;
  }

  for (let i = 0; i < list.length; i += 1) {
    const entry = list[i];
    const row = document.createElement("div");
    row.className = "glossary-item";
    setAttr(row, "role", "listitem");

    const pair = document.createElement("div");
    pair.className = "glossary-pair";

    const srcEl = document.createElement("span");
    srcEl.className = "glossary-source";
    srcEl.textContent = entry.source;
    pair.appendChild(srcEl);

    const arrowEl = document.createElement("span");
    arrowEl.className = "glossary-arrow";
    arrowEl.textContent = "→";
    pair.appendChild(arrowEl);

    const tgtEl = document.createElement("span");
    tgtEl.className = "glossary-target";
    tgtEl.textContent = entry.target;
    pair.appendChild(tgtEl);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "glossary-del-btn";
    delBtn.textContent = "✕";
    setAttr(delBtn, "aria-label", `Xóa ${entry.source}`);
    delBtn.addEventListener("click", () => {
      const updated = uiState.glossary.filter((_, idx) => idx !== i);
      persistGlossary(updated, `Đã xóa "${entry.source}".`);
    });

    row.appendChild(pair);
    row.appendChild(delBtn);
    els.glossaryList.appendChild(row);
  }
}

function bindEvents() {
  if (els.tabBtnTranscript) {
    els.tabBtnTranscript.addEventListener("click", () => switchTab("transcript"));
  }
  if (els.tabBtnSummary) {
    els.tabBtnSummary.addEventListener("click", () => switchTab("summary"));
  }
  if (els.tabBtnGlossary) {
    els.tabBtnGlossary.addEventListener("click", () => switchTab("glossary"));
  }

  if (els.transcriptSearch) {
    els.transcriptSearch.addEventListener("input", () => {
      uiState.searchQuery = String(els.transcriptSearch.value || "");
      setClass(els.transcriptSearchClear, "hidden", !uiState.searchQuery.trim());
      renderTranscript(true);
    });
  }

  if (els.transcriptSearchClear) {
    els.transcriptSearchClear.addEventListener("click", () => {
      if (els.transcriptSearch) els.transcriptSearch.value = "";
      uiState.searchQuery = "";
      setClass(els.transcriptSearchClear, "hidden", true);
      renderTranscript(true);
    });
  }

  if (els.modeViBtn) {
    els.modeViBtn.addEventListener("click", () => {
      uiState.bilingual = false;
      updateBilingualToggleUI();
      renderTranscript(true);
    });
  }

  if (els.modeBilingualBtn) {
    els.modeBilingualBtn.addEventListener("click", () => {
      uiState.bilingual = true;
      updateBilingualToggleUI();
      renderTranscript(true);
    });
  }

  if (els.transcriptList) {
    const markUserScrolled = () => {
      if (Date.now() < uiState.programmaticScrollUntil) return;
      if (!uiState.live.activeCueId) return;
      uiState.userScrolled = true;
      setClass(els.autoScrollResumeBtn, "hidden", false);
    };
    els.transcriptList.addEventListener("wheel", markUserScrolled, { passive: true });
    els.transcriptList.addEventListener("touchstart", markUserScrolled, { passive: true });
    els.transcriptList.addEventListener("scroll", markUserScrolled, { passive: true });
  }

  if (els.autoScrollResumeBtn) {
    els.autoScrollResumeBtn.addEventListener("click", () => {
      uiState.userScrolled = false;
      setClass(els.autoScrollResumeBtn, "hidden", true);
      scrollToActiveCue(true);
    });
  }

  if (els.btnSummarizeNow) {
    els.btnSummarizeNow.addEventListener("click", () => {
      requestSummary("now");
    });
  }

  if (els.btnSummarizeAll) {
    els.btnSummarizeAll.addEventListener("click", () => {
      requestSummary("all");
    });
  }

  const handleGlossaryAdd = async (ev) => {
    if (ev && typeof ev.preventDefault === "function") ev.preventDefault();
    const source = String((els.glossarySource && els.glossarySource.value) || "").trim();
    const targetRaw = String((els.glossaryTarget && els.glossaryTarget.value) || "").trim();
    if (!source) {
      showGlossaryFeedback("Hãy nhập từ gốc tiếng Anh trước.", true);
      return;
    }
    const target = targetRaw || source;
    const next = [...uiState.glossary, { source, target }];
    if (els.glossarySource) els.glossarySource.value = "";
    if (els.glossaryTarget) els.glossaryTarget.value = "";
    await persistGlossary(next, `✓ Đã lưu "${source} → ${target}"`);
  };

  if (els.glossaryForm) {
    els.glossaryForm.addEventListener("submit", handleGlossaryAdd);
  }
  if (els.glossaryAddBtn) {
    els.glossaryAddBtn.addEventListener("click", handleGlossaryAdd);
  }

  if (els.glossaryPresetItBtn) {
    els.glossaryPresetItBtn.addEventListener("click", async () => {
      const existingKeys = new Set(uiState.glossary.map((g) => g.source.toLowerCase()));
      const additions = IT_GLOSSARY_PRESET.filter((item) => !existingKeys.has(item.source.toLowerCase()));
      if (additions.length === 0) {
        showGlossaryFeedback("Bộ từ điển IT đã có đủ trong danh sách.", true);
        return;
      }
      const next = [...uiState.glossary, ...additions];
      await persistGlossary(next, `✓ Đã thêm ${additions.length} thuật ngữ IT!`);
    });
  }

  if (els.glossaryClearBtn) {
    els.glossaryClearBtn.addEventListener("click", async () => {
      await persistGlossary([], "Đã xóa toàn bộ từ điển.");
    });
  }

  if (els.fullProcessBtn) {
    els.fullProcessBtn.addEventListener("click", () => {
      if (!uiState.live.sessionId) return;
      els.fullProcessBtn.disabled = true;
      chrome.runtime.sendMessage(
        {
          type: "VIDUB_FULL_PROCESS",
          sessionId: uiState.live.sessionId,
        },
        (resp) => {
          void chrome.runtime.lastError;
          els.fullProcessBtn.disabled = false;
          if (resp && resp.ok) {
            uiState.live.fullVideoMode = true;
            renderProgressBanner();
          }
        }
      );
    });
  }

  if (chrome.runtime && chrome.runtime.onMessage && typeof chrome.runtime.onMessage.addListener === "function") {
    chrome.runtime.onMessage.addListener((msg) => {
      if (!msg || msg.type !== "VIDUB_SIDEPANEL_STATE") return;
      const incoming = msg.state !== undefined ? msg.state : msg;
      applyIncomingState(incoming, msg.tabId);
    });
  }

  if (chrome.storage && chrome.storage.onChanged && typeof chrome.storage.onChanged.addListener === "function") {
    chrome.storage.onChanged.addListener((changes, area) => {
      if (area && area !== "local") return;
      if (changes && changes.glossary) {
        uiState.glossary = normalizeGlossary(changes.glossary.newValue);
        renderGlossary();
      }
    });
  }
}

async function init() {
  bindEvents();
  switchTab("transcript");

  try {
    const stored = await chrome.storage.local.get({
      glossary: [],
      subtitleMode: "vi",
    });
    uiState.glossary = normalizeGlossary(stored.glossary);
    uiState.bilingual = stored.subtitleMode === "bilingual";
  } catch {
    uiState.glossary = [];
  }

  updateBilingualToggleUI();
  renderHeader();
  renderGlossary();
  renderTranscript(true);

  if (chrome.runtime && typeof chrome.runtime.sendMessage === "function") {
    chrome.runtime.sendMessage({ type: "VIDUB_SIDEPANEL_GET_STATE" }, (resp) => {
      if (chrome.runtime.lastError || !resp || !resp.ok) return;
      const incoming =
        resp.state !== undefined ? resp.state : resp.sessionId || resp.cues ? resp : null;
      applyIncomingState(incoming, resp.tabId);
    });
  }
}

init();
