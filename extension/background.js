const DEFAULT_SERVER_URL = "http://127.0.0.1:8000";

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

async function handleMessage(msg) {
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

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || !msg.type || !msg.type.startsWith("VIDUB_")) return false;
  handleMessage(msg)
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
