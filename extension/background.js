const DEFAULT_SERVER_URL = "http://127.0.0.1:8000";

const tabLiveStates = new Map(); // tabId -> live state snapshot
let lastActiveTabId = null;

if (
  typeof chrome !== "undefined" &&
  chrome.tabs &&
  chrome.tabs.onRemoved &&
  typeof chrome.tabs.onRemoved.addListener === "function"
) {
  chrome.tabs.onRemoved.addListener((tabId) => {
    tabLiveStates.delete(tabId);
    if (lastActiveTabId === tabId) {
      const remaining = Array.from(tabLiveStates.keys());
      lastActiveTabId = remaining.length > 0 ? remaining[remaining.length - 1] : null;
    }
  });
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

async function getServerUrl(explicitUrl) {
  if (explicitUrl) return normalizeServerUrl(explicitUrl);
  const stored = await chrome.storage.local.get({ serverUrl: DEFAULT_SERVER_URL });
  return normalizeServerUrl(stored.serverUrl);
}

function arrayBufferToBase64Chunked(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 8192;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    binary += String.fromCharCode.apply(null, slice);
  }
  return btoa(binary);
}

async function parseError(resp) {
  try {
    const data = await resp.json();
    if (data && data.detail) return String(data.detail);
  } catch {
    // Ignore non-JSON body
  }
  return `Lỗi kết nối ViDub (${resp.status})`;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 20000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } catch (err) {
    if (err && err.name === "AbortError") {
      throw new Error("ViDub Local phản hồi quá chậm (timeout).");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

async function makeHttpError(resp) {
  const err = new Error(await parseError(resp));
  err.status = resp.status;
  return err;
}

function captureVisibleTabAsync(windowId, options) {
  return new Promise((resolve, reject) => {
    if (!chrome.tabs || typeof chrome.tabs.captureVisibleTab !== "function") {
      reject(new Error("Trình duyệt không hỗ trợ chụp khung hình tab."));
      return;
    }
    let settled = false;
    const done = (val) => {
      if (!settled) {
        settled = true;
        resolve(val);
      }
    };
    const fail = (err) => {
      if (!settled) {
        settled = true;
        reject(err);
      }
    };
    try {
      const maybePromise = chrome.tabs.captureVisibleTab(windowId, options, (dataUrl) => {
        if (chrome.runtime && chrome.runtime.lastError) {
          fail(new Error(chrome.runtime.lastError.message));
        } else if (dataUrl) {
          done(dataUrl);
        } else {
          fail(new Error("Không chụp được khung hình tab."));
        }
      });
      if (maybePromise && typeof maybePromise.then === "function") {
        maybePromise.then(
          (val) => {
            if (val) done(val);
            else fail(new Error("Không chụp được khung hình tab."));
          },
          fail
        );
      }
    } catch (err) {
      try {
        const p = chrome.tabs.captureVisibleTab(windowId, options);
        if (p && typeof p.then === "function") {
          p.then(done, fail);
        } else {
          fail(err);
        }
      } catch (err2) {
        fail(err2);
      }
    }
  });
}

function queryActiveTabAsync() {
  return new Promise((resolve) => {
    if (!chrome.tabs || typeof chrome.tabs.query !== "function") {
      resolve(null);
      return;
    }
    let settled = false;
    const finish = (tabs) => {
      if (!settled) {
        settled = true;
        resolve(Array.isArray(tabs) && tabs.length > 0 ? tabs[0] : null);
      }
    };
    try {
      const maybePromise = chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        if (chrome.runtime && chrome.runtime.lastError) {
          finish(null);
        } else {
          finish(tabs);
        }
      });
      if (maybePromise && typeof maybePromise.then === "function") {
        maybePromise.then(finish, () => finish(null));
      }
    } catch {
      finish(null);
    }
  });
}

function tabsSendMessageAsync(tabId, payload) {
  return new Promise((resolve, reject) => {
    if (!chrome.tabs || typeof chrome.tabs.sendMessage !== "function") {
      reject(new Error("Không thể gửi lệnh tới tab YouTube."));
      return;
    }
    let settled = false;
    const done = (val) => {
      if (!settled) {
        settled = true;
        resolve(val);
      }
    };
    const fail = (err) => {
      if (!settled) {
        settled = true;
        reject(err);
      }
    };
    try {
      const maybePromise = chrome.tabs.sendMessage(tabId, payload, (resp) => {
        if (chrome.runtime && chrome.runtime.lastError) {
          fail(new Error(chrome.runtime.lastError.message));
        } else {
          done(resp || { ok: true });
        }
      });
      if (maybePromise && typeof maybePromise.then === "function") {
        maybePromise.then(done, fail);
      }
    } catch (err) {
      fail(err);
    }
  });
}

function broadcastSidePanelState(tabId, state) {
  if (!chrome.runtime || typeof chrome.runtime.sendMessage !== "function") return;
  try {
    const maybePromise = chrome.runtime.sendMessage(
      { type: "VIDUB_SIDEPANEL_STATE", tabId, state },
      () => {
        // Consume lastError when Side Panel is closed (no receiver)
        if (chrome.runtime && chrome.runtime.lastError) {
          // Intentionally ignored
        }
      }
    );
    if (maybePromise && typeof maybePromise.catch === "function") {
      maybePromise.catch(() => {});
    }
  } catch {
    // Ignore when no sidepanel listener is active
  }
}

async function handleMessage(msg, sender) {
  // Handle local extension/tab coordination messages without touching storage/network
  switch (msg.type) {
    case "VIDUB_CAPTURE_TAB": {
      const winId =
        msg.windowId !== undefined
          ? msg.windowId
          : sender && sender.tab && sender.tab.windowId !== undefined
            ? sender.tab.windowId
            : undefined;
      const dataUrl = await captureVisibleTabAsync(winId, { format: "jpeg", quality: 75 });
      return { ok: true, dataUrl };
    }

    case "VIDUB_OPEN_SIDEPANEL": {
      let tabId = msg.tabId ?? (sender && sender.tab ? sender.tab.id : null);
      let windowId = msg.windowId ?? (sender && sender.tab ? sender.tab.windowId : null);
      if (tabId == null) {
        const activeTab = await queryActiveTabAsync();
        if (activeTab) {
          tabId = activeTab.id;
          if (windowId == null) windowId = activeTab.windowId;
        }
      }
      if (tabId == null) tabId = lastActiveTabId;
      if (!chrome.sidePanel || typeof chrome.sidePanel.open !== "function") {
        throw new Error("Trình duyệt chưa hỗ trợ Chrome Side Panel (cần Chrome 116+).");
      }
      const openOpts = tabId != null ? { tabId } : windowId != null ? { windowId } : {};
      await chrome.sidePanel.open(openOpts);
      return { ok: true, tabId };
    }

    case "VIDUB_SIDEPANEL_UPDATE": {
      const tabId = msg.tabId ?? (sender && sender.tab && sender.tab.id != null ? sender.tab.id : 0);
      const nextState = msg.state || null;
      if (nextState) {
        tabLiveStates.set(tabId, nextState);
        const currentLast = lastActiveTabId != null ? tabLiveStates.get(lastActiveTabId) : null;
        const shouldPromote =
          lastActiveTabId === null ||
          lastActiveTabId === tabId ||
          Boolean(nextState.active) ||
          !currentLast ||
          !currentLast.active;
        if (shouldPromote) {
          lastActiveTabId = tabId;
          broadcastSidePanelState(tabId, nextState);
        }
      } else {
        tabLiveStates.delete(tabId);
        if (lastActiveTabId === tabId) {
          broadcastSidePanelState(tabId, null);
        }
      }
      return { ok: true, tabId };
    }

    case "VIDUB_SIDEPANEL_GET_STATE":
    case "VIDUB_GET_ACTIVE_STATE": {
      let targetTabId = msg.tabId ?? null;
      if (targetTabId != null && !tabLiveStates.has(targetTabId)) {
        targetTabId = null;
      }
      if (targetTabId == null && lastActiveTabId != null && tabLiveStates.has(lastActiveTabId)) {
        targetTabId = lastActiveTabId;
      }
      if (targetTabId == null && tabLiveStates.size > 0) {
        const keys = Array.from(tabLiveStates.keys());
        targetTabId = keys[keys.length - 1];
      }
      return {
        ok: true,
        tabId: targetTabId,
        state: targetTabId != null ? tabLiveStates.get(targetTabId) || null : null,
      };
    }

    case "VIDUB_SIDEPANEL_JUMP": {
      let targetTabId = msg.tabId ?? lastActiveTabId;
      if (targetTabId == null && tabLiveStates.size > 0) {
        const keys = Array.from(tabLiveStates.keys());
        targetTabId = keys[keys.length - 1];
      }
      if (targetTabId == null) {
        throw new Error("Không tìm thấy tab YouTube đang mở ViDub Live.");
      }
      const jumpTime = Number(msg.time);
      if (!Number.isFinite(jumpTime) || jumpTime < 0) {
        throw new Error("Mốc thời gian không hợp lệ.");
      }
      await tabsSendMessageAsync(targetTabId, {
        type: "VIDUB_JUMP_TO_TIME",
        time: jumpTime,
        cueId: msg.cueId || null,
      });
      return { ok: true, tabId: targetTabId };
    }

    default:
      break;
  }

  const serverUrl = await getServerUrl(msg.serverUrl);

  try {
    switch (msg.type) {
      case "VIDUB_HEALTH": {
        const resp = await fetchWithTimeout(`${serverUrl}/api/live/health`, { method: "GET" }, 5000);
        if (!resp.ok) throw await makeHttpError(resp);
        return { ok: true, data: await resp.json(), serverUrl };
      }

      case "VIDUB_CREATE_SESSION": {
        const resp = await fetchWithTimeout(
          `${serverUrl}/api/live/sessions`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(msg.payload || {}),
          },
          30000
        );
        if (!resp.ok) throw await makeHttpError(resp);
        return { ok: true, data: await resp.json() };
      }

      case "VIDUB_POLL_CUES": {
        const sid = encodeURIComponent(msg.sessionId);
        const afterSeq = Number.isFinite(msg.afterSeq) ? msg.afterSeq : -1;
        const resp = await fetchWithTimeout(
          `${serverUrl}/api/live/sessions/${sid}/cues?after_seq=${afterSeq}`,
          { method: "GET" },
          12000
        );
        if (!resp.ok) throw await makeHttpError(resp);
        return { ok: true, data: await resp.json() };
      }

      case "VIDUB_SEEK": {
        const sid = encodeURIComponent(msg.sessionId);
        const resp = await fetchWithTimeout(
          `${serverUrl}/api/live/sessions/${sid}/seek`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(msg.payload || {}),
          },
          15000
        );
        if (!resp.ok) throw await makeHttpError(resp);
        return { ok: true, data: await resp.json() };
      }

      case "VIDUB_FETCH_AUDIO": {
        const sid = encodeURIComponent(msg.sessionId);
        const cid = encodeURIComponent(msg.cueId);
        const resp = await fetchWithTimeout(
          `${serverUrl}/api/live/sessions/${sid}/cues/${cid}/audio`,
          { method: "GET" },
          20000
        );
        if (!resp.ok) throw await makeHttpError(resp);
        const buf = await resp.arrayBuffer();
        const b64 = arrayBufferToBase64Chunked(buf);
        return { ok: true, base64: b64, dataUrl: `data:audio/mpeg;base64,${b64}` };
      }

      case "VIDUB_CLOSE_SESSION": {
        const sid = encodeURIComponent(msg.sessionId);
        const resp = await fetchWithTimeout(`${serverUrl}/api/live/sessions/${sid}`, { method: "DELETE" }, 8000);
        if (!resp.ok && resp.status !== 404) throw await makeHttpError(resp);
        return { ok: true };
      }

      case "VIDUB_EXPORT_MP4": {
        const sid = encodeURIComponent(msg.sessionId);
        const resp = await fetchWithTimeout(`${serverUrl}/api/live/sessions/${sid}/export`, { method: "POST" }, 15000);
        if (!resp.ok) throw await makeHttpError(resp);
        const data = await resp.json();
        if (data && data.studio_url) {
          chrome.tabs.create({ url: data.studio_url });
        }
        return { ok: true, data };
      }

      case "VIDUB_FULL_PROCESS": {
        const sid = encodeURIComponent(msg.sessionId);
        const resp = await fetchWithTimeout(
          `${serverUrl}/api/live/sessions/${sid}/full-process`,
          { method: "POST" },
          15000
        );
        if (!resp.ok) throw await makeHttpError(resp);
        return { ok: true, data: await resp.json() };
      }

      case "VIDUB_RESET_CACHE": {
        const sid = encodeURIComponent(msg.sessionId);
        const resp = await fetchWithTimeout(
          `${serverUrl}/api/live/sessions/${sid}/reset-cache`,
          { method: "POST" },
          15000
        );
        if (!resp.ok) throw await makeHttpError(resp);
        return { ok: true, data: await resp.json() };
      }

      case "VIDUB_ASK": {
        const sid = encodeURIComponent(msg.sessionId);
        const resp = await fetchWithTimeout(
          `${serverUrl}/api/live/sessions/${sid}/ask`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(msg.payload || {}),
          },
          45000
        );
        if (!resp.ok) throw await makeHttpError(resp);
        return { ok: true, data: await resp.json() };
      }

      case "VIDUB_SUMMARIZE": {
        const sid = encodeURIComponent(msg.sessionId);
        const resp = await fetchWithTimeout(
          `${serverUrl}/api/live/sessions/${sid}/summarize`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(msg.payload || {}),
          },
          45000
        );
        if (!resp.ok) throw await makeHttpError(resp);
        return { ok: true, data: await resp.json() };
      }

      default:
        throw new Error(`Không hỗ trợ lệnh: ${msg.type}`);
    }
  } catch (err) {
    if (err && typeof err === "object") {
      err.serverUrl = serverUrl;
    }
    throw err;
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || !msg.type || !msg.type.startsWith("VIDUB_")) return false;
  handleMessage(msg, sender)
    .then((result) => sendResponse(result))
    .catch((err) => {
      const message = err && err.message ? err.message : String(err);
      const targetUrl = (err && err.serverUrl) || DEFAULT_SERVER_URL;
      sendResponse({
        ok: false,
        status: (err && err.status) || 0,
        error: message.includes("Failed to fetch")
          ? `Chưa kết nối được ViDub Local (${targetUrl}). Hãy chạy run.bat trước!`
          : message,
      });
    });
  return true; // keep message channel open for async response
});
