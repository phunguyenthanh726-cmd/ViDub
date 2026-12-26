(() => {
  function createAudioEngine(state, hooks = {}) {
    const sendBg = hooks.sendBg || (() => Promise.resolve({ ok: false }));
    const onSubtitle = hooks.onSubtitle || (() => {});
    const onToast = hooks.onToast || (() => {});
    const onStateChange = hooks.onStateChange || (() => {});
    const onSeekRebuffer = hooks.onSeekRebuffer || (() => {});
    const onBufferPause = hooks.onBufferPause || (() => {});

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

    function restoreOriginal(durationMs = 280) {
      if (!state.videoEl || !state.isDucked) return;
      state.isDucked = false;
      smoothRampVolume(state.baseVolume, durationMs);
    }

    function ensureStableBackgroundVolume() {
      if (!state.active || !state.videoEl || isAdPlaying() || state.replayOriginalUntil !== null) {
        return;
      }
      duckOriginal();
    }

    function isTimeCovered(t) {
      const info = state.sessionInfo;
      if (info && info.status === "ready") return true;
      const ranges = (info && Array.isArray(info.covered_ranges)) ? info.covered_ranges : [];
      for (const pair of ranges) {
        if (Array.isArray(pair) && pair.length >= 2) {
          const a = Number(pair[0]);
          const b = Number(pair[1]);
          if (t >= a - 0.5 && t <= b - 0.1) return true;
        }
      }
      for (const c of state.cues) {
        if (c.audio_ready && t >= c.start - 0.5 && t <= c.end + 1.5) return true;
      }
      return false;
    }

    function clearBufferPause({ resumePlay = false } = {}) {
      if (!state.autoPausedByBuffer) return;
      state.autoPausedByBuffer = false;
      onBufferPause(false, state.videoEl ? state.videoEl.currentTime : 0);
      if (resumePlay && state.videoEl && !state.userManualPaused && state.videoEl.paused) {
        try {
          const p = state.videoEl.play();
          if (p && typeof p.catch === "function") p.catch(() => {});
        } catch {
          // Ignore autoplay restriction
        }
      }
      onStateChange();
    }

    function skipBufferWait() {
      state.skipBufferWaitUntil = Date.now() + 15000;
      clearBufferPause({ resumePlay: true });
    }

    // ---- Blob Audio Cache & Eviction ----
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

    function clearReplayState() {
      state.replayOriginalUntil = null;
      state.replayCue = null;
      state.replaySeeking = false;
      if (state.replaySeekTimer) {
        clearTimeout(state.replaySeekTimer);
        state.replaySeekTimer = null;
      }
    }

    function stopActiveCue({ keepReplay = false, silentStateChange = false, restoreVolume = false } = {}) {
      const hadActive = Boolean(state.activeCue || state.replayCue);
      state.dubAudio.pause();
      state.dubAudio.onended = null;
      state.dubAudio.onerror = null;
      state.dubAudio.removeAttribute("src");
      state.activeCue = null;
      if (!keepReplay) {
        clearReplayState();
        onSubtitle(null);
      }
      if (restoreVolume || !state.active || isAdPlaying() || (state.videoEl && state.videoEl.ended)) {
        restoreOriginal();
      }
      if (hadActive && !silentStateChange) {
        onStateChange();
      }
    }

    function ingestCues(newCues) {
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
        onStateChange();
      }
      return added;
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
        .slice(0, 8);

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
      state.lastPlayedCue = cue;
      state.playedCueIds.add(thisCueId);
      state.dubAudio.src = mediaUrl;
      state.dubAudio.muted = Boolean(state.videoEl.muted);
      state.dubAudio.volume = getEffectiveDubVolume();
      updateLivePlaybackRate(cue, true);
      duckOriginal();
      onSubtitle(cue);
      onStateChange();

      state.dubAudio.onended = () => {
        if (state.activeCue && state.activeCue.cue_id === thisCueId) {
          const nextCue = getNextCueAfter(cue);
          const nowT = state.videoEl ? state.videoEl.currentTime : 0;
          const imminentNext =
            nextCue &&
            !state.playedCueIds.has(nextCue.cue_id) &&
            state.audioCache.has(nextCue.cue_id) &&
            nextCue.start - nowT <= 0.25 &&
            nowT <= nextCue.end + 2.0;
          state.activeCue = null;
          if (!imminentNext) {
            onSubtitle(null);
            // Keep background original volume stably ducked across pauses (zero loud/soft pumping!)
            onStateChange();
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
            onToast("Trình duyệt chặn phát âm thanh tự động — hãy bấm lại nút ViDub.", { isError: true });
          }
          stopActiveCue();
        }
      });
      return true;
    }

    // ---- Key R: Replay 1 Original English Cue then auto-resume Vietnamese dubbing ----
    function findCueForReplay() {
      if (state.activeCue) return state.activeCue;
      const video = state.videoEl;
      const t = video ? Number(video.currentTime || 0) : 0;

      // Cue currently covering video timestamp
      for (let i = state.cues.length - 1; i >= 0; i -= 1) {
        const c = state.cues[i];
        if (t >= c.start - 0.15 && t <= c.end + 0.45) {
          return c;
        }
      }

      // Most recently played cue if it's before or near current time
      if (state.lastPlayedCue && state.lastPlayedCue.start <= t + 0.5) {
        return state.lastPlayedCue;
      }

      // Closest preceding cue
      for (let i = state.cues.length - 1; i >= 0; i -= 1) {
        if (state.cues[i].start <= t + 0.2) {
          return state.cues[i];
        }
      }
      return null;
    }

    function replayOriginalCurrentCue() {
      if (!state.active || !state.videoEl || isAdPlaying()) return false;
      const cue = findCueForReplay();
      if (!cue) {
        onToast("Chưa có câu thoại nào để nghe lại.", { autoFade: true, force: true });
        return false;
      }

      // Preserve user's baseVolume before un-ducking
      if (!state.isDucked && state.volumeRafId === null) {
        state.baseVolume = state.videoEl.volume;
      }

      if (state.replaySeekTimer) {
        clearTimeout(state.replaySeekTimer);
        state.replaySeekTimer = null;
      }

      state.replayCue = cue;
      state.replayOriginalUntil = cue.end + 0.08;
      state.replaySeeking = true;
      state.playedCueIds.add(cue.cue_id);

      // Stop Vietnamese dubbing without wiping replay state
      state.dubAudio.pause();
      state.dubAudio.onended = null;
      state.dubAudio.onerror = null;
      state.dubAudio.removeAttribute("src");
      state.activeCue = null;

      // Restore 100% of user's original YouTube audio immediately
      state.isDucked = false;
      smoothRampVolume(state.baseVolume, 40);

      // Seek back to cue start and force bilingual EN+VI subtitle
      state.videoEl.currentTime = Math.max(0, cue.start);
      if (state.videoEl.paused && typeof state.videoEl.play === "function") {
        try {
          const p = state.videoEl.play();
          if (p && typeof p.catch === "function") p.catch(() => {});
        } catch {
          // Ignore autoplay restriction
        }
      }

      onSubtitle(cue, { forceBilingual: true });
      onToast("🔁 Nghe lại câu gốc tiếng Anh — sẽ tự bật lại thuyết minh sau câu này", {
        autoFade: true,
        force: true,
      });
      onStateChange();

      // Safety clear in case browser/VM does not dispatch seeked
      state.replaySeekTimer = setTimeout(() => {
        state.replaySeeking = false;
        state.replaySeekTimer = null;
      }, 150);
      return true;
    }

    // ---- Jump to timestamp from Side Panel ----
    function jumpToTime(timeSec, cueId = null) {
      const video = state.videoEl;
      const target = Number(timeSec);
      if (!video || !Number.isFinite(target) || target < 0) return false;

      clearReplayState();
      stopActiveCue({ silentStateChange: true });

      for (const cue of state.cues) {
        if (cue.end >= target - 0.3 || (cueId && cue.cue_id === cueId)) {
          state.playedCueIds.delete(cue.cue_id);
          state.fetchFailures.delete(cue.cue_id);
        }
      }

      video.currentTime = target;
      if (video.paused && typeof video.play === "function") {
        try {
          const p = video.play();
          if (p && typeof p.catch === "function") p.catch(() => {});
        } catch {
          // Ignore autoplay error
        }
      }

      prefetchUpcoming();
      onStateChange();

      if (state.active && state.sessionId && !isAdPlaying()) {
        const currentSession = state.sessionId;
        sendBg({
          type: "VIDUB_SEEK",
          sessionId: currentSession,
          serverUrl: state.settings.serverUrl,
          payload: {
            position: target,
            playback_rate: video.playbackRate || 1.0,
            force_rebuffer: true,
          },
        }).then((res) => {
          if (!state.active || state.sessionId !== currentSession) return;
          if (res.ok && res.data) {
            ingestCues(res.data.cues || []);
            onSeekRebuffer(res.data, target);
          }
        });
      }
      return true;
    }

    function syncTick() {
      if (!state.active || !state.videoEl) return;
      if (isAdPlaying()) {
        if (state.activeCue || state.isDucked || state.replayOriginalUntil !== null || state.autoPausedByBuffer) {
          clearBufferPause({ resumePlay: false });
          stopActiveCue({ restoreVolume: true });
        }
        return;
      }

      const video = state.videoEl;
      const t = video.currentTime;

      prefetchUpcoming();

      if (video.ended) {
        clearBufferPause({ resumePlay: false });
        if (state.activeCue || state.isDucked || state.replayOriginalUntil !== null) {
          stopActiveCue({ restoreVolume: true });
        }
        return;
      }

      // If auto-paused waiting for buffer, resume as soon as coverage or a ready cue arrives
      if (state.autoPausedByBuffer) {
        const readyHere = state.cues.some(
          (c) =>
            c.audio_ready &&
            !state.playedCueIds.has(c.cue_id) &&
            state.audioCache.has(c.cue_id) &&
            t >= c.start - 0.5 &&
            t <= c.end + 2.0
        );
        if (readyHere || isTimeCovered(t) || Date.now() <= state.skipBufferWaitUntil) {
          clearBufferPause({ resumePlay: true });
        }
        return;
      }

      if (video.paused || (video.readyState !== undefined && video.readyState < 3)) {
        if (!state.dubAudio.paused) state.dubAudio.pause();
        return;
      }

      // Key R Replay-Original window: hold original volume + bilingual cue until cue ends
      if (state.replayOriginalUntil !== null) {
        const startFloor = state.replayCue ? state.replayCue.start - 0.5 : -Infinity;
        if (t < state.replayOriginalUntil && t >= startFloor) {
          if (state.isDucked) {
            state.isDucked = false;
            smoothRampVolume(state.baseVolume, 40);
          }
          if (state.replayCue) {
            onSubtitle(state.replayCue, { forceBilingual: true });
          }
          return;
        }
        clearReplayState();
        onSubtitle(null);
        ensureStableBackgroundVolume();
        onStateChange();
      }

      // Keep original background volume locked stably throughout ViDub playback
      ensureStableBackgroundVolume();

      if (state.activeCue) {
        if (t > state.activeCue.end + 5.5 || t < state.activeCue.start - 2.5) {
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
      let hasUnfetchedCurrentCue = false;
      let unfetchedCueStart = 0;
      for (let i = 0; i < state.cues.length; i += 1) {
        const c = state.cues[i];
        if (!c.audio_ready || state.playedCueIds.has(c.cue_id)) continue;
        if (t < c.start - 0.15) break;
        if (t > c.end + 3.0) continue;
        // Relaxed catch-up: only skip a prior cue when next cue is already fetched & > 1.2s underway
        const nextCue = i + 1 < state.cues.length ? state.cues[i + 1] : null;
        if (nextCue && state.audioCache.has(nextCue.cue_id) && t >= nextCue.start + 1.2 && t > c.end) {
          state.playedCueIds.add(c.cue_id);
          continue;
        }
        if (state.audioCache.has(c.cue_id)) {
          candidate = c;
          break;
        }
        if (t <= c.end + 2.0) {
          hasUnfetchedCurrentCue = true;
          unfetchedCueStart = c.start;
        }
      }
      if (candidate) {
        playCue(candidate);
        return;
      }

      if (hasUnfetchedCurrentCue) {
        prefetchUpcoming();
      }

      // Auto-Buffer Pause: if playback hits an uncovered region (or an unfetched current cue past its start)
      // while backend is still processing, pause smoothly so no sentence is missed and resume automatically once ready.
      const info = state.sessionInfo;
      const waitForUnfetchedBlob =
        hasUnfetchedCurrentCue &&
        t > unfetchedCueStart + 0.35 &&
        state.settings.autoBufferPause !== false &&
        !state.userManualPaused &&
        Date.now() > state.skipBufferWaitUntil;
      const shouldWaitBuffer =
        waitForUnfetchedBlob ||
        (state.settings.autoBufferPause !== false &&
          !state.userManualPaused &&
          Date.now() > state.skipBufferWaitUntil &&
          info &&
          info.status !== "ready" &&
          info.status !== "error" &&
          info.status !== "closed" &&
          !isTimeCovered(t));

      if (shouldWaitBuffer) {
        const hasPendingReadyAhead = state.cues.some(
          (c) =>
            c.audio_ready &&
            !state.playedCueIds.has(c.cue_id) &&
            c.start <= t + 1.5 &&
            c.end >= t - 0.5 &&
            state.audioCache.has(c.cue_id)
        );
        if (!hasPendingReadyAhead) {
          state.autoPausedByBuffer = true;
          try {
            video.pause();
          } catch {
            // Ignore pause error
          }
          onBufferPause(true, t);
          onStateChange();
        }
      }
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
        if (!state.autoPausedByBuffer) {
          state.userManualPaused = true;
        }
        state.dubAudio.pause();
      });

      video.addEventListener("waiting", () => {
        if (!state.active) return;
        if (!state.dubAudio.paused) state.dubAudio.pause();
      });

      video.addEventListener("ended", () => {
        if (!state.active) return;
        clearBufferPause({ resumePlay: false });
        stopActiveCue({ restoreVolume: true });
      });

      video.addEventListener("play", () => {
        if (!state.active || isAdPlaying() || state.replayOriginalUntil !== null) return;
        state.userManualPaused = false;
        if (state.autoPausedByBuffer) {
          state.autoPausedByBuffer = false;
          state.skipBufferWaitUntil = Date.now() + 10000;
          onBufferPause(false, video.currentTime);
        }
        if (state.activeCue && state.dubAudio.src && state.dubAudio.ended === false) {
          state.dubAudio.play().catch(() => stopActiveCue());
        }
      });

      video.addEventListener("playing", () => {
        if (!state.active || isAdPlaying() || state.replayOriginalUntil !== null) return;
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
        if (state.replaySeeking) return;
        stopActiveCue();
      });

      video.addEventListener("seeked", () => {
        if (!state.active || !state.sessionId || isAdPlaying()) return;
        if (state.replaySeeking) {
          state.replaySeeking = false;
          if (state.replaySeekTimer) {
            clearTimeout(state.replaySeekTimer);
            state.replaySeekTimer = null;
          }
          return;
        }
        const t = video.currentTime;
        stopActiveCue();
        for (const cue of state.cues) {
          if (cue.end >= t - 0.3) {
            state.playedCueIds.delete(cue.cue_id);
            state.fetchFailures.delete(cue.cue_id);
          }
        }
        prefetchUpcoming();
        onStateChange();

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
              onSeekRebuffer(res.data, seekPos);
            }
          });
        }, 120);
      });
    }

    return {
      isAdPlaying,
      smoothRampVolume,
      getEffectiveDubVolume,
      duckOriginal,
      restoreOriginal,
      ensureStableBackgroundVolume,
      isTimeCovered,
      clearBufferPause,
      skipBufferWait,
      base64ToBlobUrl,
      clearAudioCache,
      evictStaleAudioCache,
      clearReplayState,
      stopActiveCue,
      ingestCues,
      prefetchUpcoming,
      getNextCueAfter,
      updateLivePlaybackRate,
      playCue,
      replayOriginalCurrentCue,
      jumpToTime,
      syncTick,
      bindVideoEvents,
    };
  }

  const api = { createAudioEngine };
  if (typeof window !== "undefined") {
    window.ViDubAudio = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.ViDubAudio = api;
  }
})();
