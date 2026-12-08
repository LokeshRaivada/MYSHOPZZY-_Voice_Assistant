/**
 * Clean pluggable Text-to-Speech adapter layer.
 * Active implementation: Browser Web Speech API (window.speechSynthesis, 100% local/free).
 * Extensible for future Phase 4 local neural Piper TTS audio streams via createTtsService('piper').
 */

export const TTS_LANGUAGE_META = {
  English: { bcp47: 'en-IN', prefix: 'en', label: 'English' },
  Telugu: { bcp47: 'te-IN', prefix: 'te', label: 'Telugu' },
  Hindi: { bcp47: 'hi-IN', prefix: 'hi', label: 'Hindi' },
};

function getSpeechSynthesis() {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
    return null;
  }
  return window.speechSynthesis;
}

export function normalizeVoices(rawVoices = []) {
  return (rawVoices || []).map((v) => ({
    voiceURI: v.voiceURI,
    name: v.name,
    lang: v.lang || '',
    localService: Boolean(v.localService),
    default: Boolean(v.default),
    raw: v,
  }));
}

export function countVoicesByLanguage(voices = []) {
  const counts = { English: 0, Telugu: 0, Hindi: 0 };
  for (const voice of voices) {
    if (voice.language && counts[voice.language] !== undefined) {
      counts[voice.language] += 1;
      continue;
    }
    const langLower = (voice.lang || voice.locale || '').toLowerCase();
    for (const [langName, meta] of Object.entries(TTS_LANGUAGE_META)) {
      if (langLower === meta.prefix || langLower.startsWith(`${meta.prefix}-`) || langLower.startsWith(`${meta.prefix}_`)) {
        counts[langName] += 1;
      }
    }
  }
  return counts;
}

export function selectVoiceForLanguage(voices = [], language = 'English', preferredVoiceURI = '') {
  const meta = TTS_LANGUAGE_META[language] || TTS_LANGUAGE_META.English;
  const prefix = meta.prefix.toLowerCase();
  const preferredBcp = meta.bcp47.toLowerCase();

  const matchingVoices = voices.filter((v) => {
    if (v.language) {
      return v.language === language;
    }
    const code = (v.lang || v.locale || '').toLowerCase().replace('_', '-');
    return code === prefix || code.startsWith(`${prefix}-`);
  });

  if (preferredVoiceURI) {
    const explicit = voices.find(
      (v) => (v.voiceURI || v.voice_id) === preferredVoiceURI
    );
    if (explicit) {
      const explicitMatchesLang = matchingVoices.some(
        (m) => (m.voiceURI || m.voice_id) === (explicit.voiceURI || explicit.voice_id)
      );
      if (explicitMatchesLang || !explicit.language) {
        return {
          voice: explicit.raw || explicit,
          voiceURI: explicit.voiceURI || explicit.voice_id,
          hasNativeLanguageVoice: matchingVoices.length > 0,
          warning:
            matchingVoices.length === 0
              ? `No native ${language} voice is available in this provider; using "${explicit.name}".`
              : '',
        };
      }
    }
  }

  // Prefer exact regional match (e.g., en-IN / te-IN / hi-IN), then local service, then any prefix match
  const exactLocal = matchingVoices.find(
    (v) => v.lang.toLowerCase().replace('_', '-') === preferredBcp && v.localService
  );
  const exactAny = matchingVoices.find(
    (v) => v.lang.toLowerCase().replace('_', '-') === preferredBcp
  );
  const prefixLocal = matchingVoices.find((v) => v.localService);
  const chosen = exactLocal || exactAny || prefixLocal || matchingVoices[0];

  if (chosen) {
    return {
      voice: chosen.raw || chosen,
      voiceURI: chosen.voiceURI,
      hasNativeLanguageVoice: true,
      warning: '',
    };
  }

  const fallback = voices.find((v) => v.default) || voices[0] || null;
  return {
    voice: fallback ? fallback.raw || fallback : null,
    voiceURI: fallback ? fallback.voiceURI : '',
    hasNativeLanguageVoice: false,
    warning:
      voices.length === 0
        ? `No browser SpeechSynthesis voices are currently available for ${language}.`
        : `No ${language} SpeechSynthesis voice is installed in this browser; falling back to "${fallback?.name || 'default'}".`,
  };
}

export function createBrowserSpeechSynthesisAdapter() {
  let activeSessionId = 0;
  let activeUtterance = null;
  let pendingStartTimer = null;
  let explicitlyPaused = false;
  let playbackState = 'idle'; // idle | speaking | paused

  const clearPendingTimer = () => {
    if (pendingStartTimer !== null) {
      clearTimeout(pendingStartTimer);
      pendingStartTimer = null;
    }
  };

  const isSupported = () =>
    Boolean(getSpeechSynthesis()) && typeof SpeechSynthesisUtterance !== 'undefined';

  const getVoices = () => {
    const synth = getSpeechSynthesis();
    if (!synth) return [];
    return normalizeVoices(synth.getVoices());
  };

  const subscribeVoicesChanged = (listener) => {
    const synth = getSpeechSynthesis();
    if (!synth || typeof listener !== 'function') return () => {};

    const handler = () => listener(getVoices());
    if (typeof synth.addEventListener === 'function') {
      synth.addEventListener('voiceschanged', handler);
      return () => synth.removeEventListener('voiceschanged', handler);
    }
    const prev = synth.onvoiceschanged;
    synth.onvoiceschanged = handler;
    return () => {
      if (synth.onvoiceschanged === handler) {
        synth.onvoiceschanged = prev || null;
      }
    };
  };

  const stop = () => {
    activeSessionId += 1;
    clearPendingTimer();
    explicitlyPaused = false;
    playbackState = 'idle';

    if (activeUtterance) {
      activeUtterance.onstart = null;
      activeUtterance.onpause = null;
      activeUtterance.onresume = null;
      activeUtterance.onend = null;
      activeUtterance.onerror = null;
      activeUtterance = null;
    }

    const synth = getSpeechSynthesis();
    if (synth) {
      try {
        synth.cancel();
      } catch {
        // Ignore browser cancel errors
      }
    }
  };

  const pause = () => {
    const synth = getSpeechSynthesis();
    if (!synth || playbackState !== 'speaking') return false;
    try {
      synth.pause();
      explicitlyPaused = true;
      playbackState = 'paused';
      return true;
    } catch {
      return false;
    }
  };

  const resume = () => {
    const synth = getSpeechSynthesis();
    if (!synth || playbackState !== 'paused') return false;
    try {
      synth.resume();
      explicitlyPaused = false;
      playbackState = 'speaking';
      return true;
    } catch {
      return false;
    }
  };

  const speak = (
    text,
    {
      language = 'English',
      voiceURI = '',
      volume = 0.9,
      rate = 1.0,
      muted = false,
      onStart,
      onEnd,
      onError,
      onWarning,
    } = {}
  ) => {
    const cleanText = (text || '').trim();
    if (!cleanText) {
      onEnd?.();
      return false;
    }

    const synth = getSpeechSynthesis();
    if (!synth || typeof SpeechSynthesisUtterance === 'undefined') {
      onError?.('Browser SpeechSynthesis API is not supported in this browser.');
      return false;
    }

    const wasBusy = synth.speaking || synth.pending;
    stop();
    const sessionId = activeSessionId;

    const voices = getVoices();
    const selection = selectVoiceForLanguage(voices, language, voiceURI);
    if (selection.warning) {
      onWarning?.(selection.warning);
    }

    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.lang = (TTS_LANGUAGE_META[language] || TTS_LANGUAGE_META.English).bcp47;
    utterance.volume = muted ? 0 : Math.max(0, Math.min(1, Number(volume ?? 0.9)));
    utterance.rate = Math.max(0.5, Math.min(2, Number(rate ?? 1.0)));
    if (selection.voice) {
      utterance.voice = selection.voice;
    }

    utterance.onstart = () => {
      if (sessionId !== activeSessionId) return;
      playbackState = explicitlyPaused ? 'paused' : 'speaking';
      onStart?.(selection);
    };

    utterance.onend = () => {
      if (sessionId !== activeSessionId) return;
      activeUtterance = null;
      explicitlyPaused = false;
      playbackState = 'idle';
      onEnd?.();
    };

    utterance.onerror = (event) => {
      if (sessionId !== activeSessionId) return;
      const errCode = event?.error || 'unknown';
      activeUtterance = null;
      explicitlyPaused = false;
      playbackState = 'idle';
      // Chromium fires 'interrupted' or 'canceled' when cancel() stops speech deliberately
      if (errCode === 'interrupted' || errCode === 'canceled') {
        onEnd?.();
        return;
      }
      onError?.(`Speech output error (${errCode}).`);
    };

    activeUtterance = utterance;
    playbackState = 'speaking';

    const startNow = () => {
      if (sessionId !== activeSessionId) return;
      try {
        synth.speak(utterance);
      } catch (err) {
        activeUtterance = null;
        playbackState = 'idle';
        onError?.(err?.message || 'Unable to start SpeechSynthesis playback.');
      }
    };

    if (wasBusy) {
      // Allow Chromium SpeechSynthesis queue to flush after cancel() before starting next utterance
      pendingStartTimer = setTimeout(() => {
        pendingStartTimer = null;
        startNow();
      }, 30);
    } else {
      startNow();
    }

    return true;
  };

  return {
    providerName: 'browser',
    isLocal: true,
    isSupported,
    getVoices,
    subscribeVoicesChanged,
    selectVoice: (language, preferredVoiceURI) =>
      selectVoiceForLanguage(getVoices(), language, preferredVoiceURI),
    getLanguageAvailability: () => countVoicesByLanguage(getVoices()),
    getPlaybackState: () => playbackState,
    speak,
    pause,
    resume,
    stop,
  };
}

function base64ToUint8Array(base64) {
  if (typeof atob === 'function') {
    const bin = atob(base64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) {
      bytes[i] = bin.charCodeAt(i);
    }
    return bytes;
  }
  if (typeof Buffer !== 'undefined') {
    return new Uint8Array(Buffer.from(base64, 'base64'));
  }
  return new Uint8Array(0);
}

/**
 * Local offline Piper neural TTS adapter via FastAPI /api/v1/voice/tts/piper WAV endpoint
 * and WebSocket incremental sentence-level WAV chunks.
 * Shares the exact same playback control contract as BrowserSpeechSynthesisAdapter.
 */
export function createPiperTtsAdapter({ apiSynthesizeFn, getVoicesFn } = {}) {
  let activeSessionId = 0;
  let activeController = null;
  let activeAudio = null;
  let activeUrl = null;
  let playbackState = 'idle'; // idle | speaking | paused

  // Incremental sentence WAV queue state
  let streamQueue = [];
  let streamUtteranceId = '';
  let streamEnded = false;
  let streamStarted = false;
  let streamCallbacks = null;
  let streamVolume = 0.9;
  let streamMuted = false;

  const revokeQueueUrls = () => {
    for (const item of streamQueue) {
      if (item?.url) {
        try {
          URL.revokeObjectURL(item.url);
        } catch {
          // Ignore
        }
      }
    }
    streamQueue = [];
  };

  const cleanupAudioOnly = () => {
    if (activeAudio) {
      try {
        activeAudio.onended = null;
        activeAudio.onerror = null;
        activeAudio.pause();
      } catch {
        // Ignore
      }
      activeAudio = null;
    }
    if (activeUrl) {
      try {
        URL.revokeObjectURL(activeUrl);
      } catch {
        // Ignore
      }
      activeUrl = null;
    }
  };

  const resetStreamState = () => {
    revokeQueueUrls();
    streamUtteranceId = '';
    streamEnded = false;
    streamStarted = false;
    streamCallbacks = null;
  };

  const stop = () => {
    activeSessionId += 1;
    playbackState = 'idle';
    if (activeController) {
      try {
        activeController.abort();
      } catch {
        // Ignore
      }
      activeController = null;
    }
    cleanupAudioOnly();
    resetStreamState();
  };

  const getVoices = () =>
    typeof getVoicesFn === 'function' ? getVoicesFn() : [];

  const setVolume = (nextVolume) => {
    const clamped = Math.max(0, Math.min(1, Number(nextVolume ?? 0.9)));
    streamVolume = clamped;
    if (activeAudio) {
      activeAudio.volume = streamMuted ? 0 : clamped;
    }
  };

  const playNextStreamChunk = (sessionId) => {
    if (sessionId !== activeSessionId || playbackState === 'paused') {
      return;
    }
    if (activeAudio) {
      return;
    }

    const nextItem = streamQueue.shift();
    if (!nextItem) {
      if (streamEnded) {
        const endCb = streamCallbacks?.onEnd;
        playbackState = 'idle';
        resetStreamState();
        endCb?.();
      }
      return;
    }

    const audio = new Audio(nextItem.url);
    audio.volume = streamMuted ? 0 : streamVolume;
    activeAudio = audio;
    activeUrl = nextItem.url;

    audio.onended = () => {
      if (sessionId !== activeSessionId) return;
      cleanupAudioOnly();
      playNextStreamChunk(sessionId);
    };

    audio.onerror = () => {
      if (sessionId !== activeSessionId) return;
      cleanupAudioOnly();
      const errCb = streamCallbacks?.onError;
      playbackState = 'idle';
      resetStreamState();
      errCb?.('Queued Piper WAV chunk playback failed in browser.');
    };

    if (!streamStarted) {
      streamStarted = true;
      streamCallbacks?.onStart?.({ voiceURI: nextItem.voiceId || '' });
    }

    const playPromise = audio.play();
    if (playPromise && typeof playPromise.catch === 'function') {
      playPromise.catch((err) => {
        if (sessionId !== activeSessionId) return;
        cleanupAudioOnly();
        const errCb = streamCallbacks?.onError;
        playbackState = 'idle';
        resetStreamState();
        errCb?.(err?.message || 'Unable to start queued Piper playback.');
      });
    }
  };

  const startStream = ({
    utteranceId = '',
    volume = 0.9,
    muted = false,
    onStart,
    onEnd,
    onError,
  } = {}) => {
    stop();
    streamUtteranceId = utteranceId;
    streamEnded = false;
    streamStarted = false;
    streamVolume = Math.max(0, Math.min(1, Number(volume ?? 0.9)));
    streamMuted = Boolean(muted);
    streamCallbacks = { onStart, onEnd, onError };
    playbackState = 'speaking';
    return activeSessionId;
  };

  const enqueueChunk = ({
    utteranceId = '',
    audioBase64 = '',
    mediaType = 'audio/wav',
    voiceId = '',
  } = {}) => {
    if (!streamCallbacks || playbackState === 'idle') {
      return false;
    }
    if (utteranceId && streamUtteranceId && utteranceId !== streamUtteranceId) {
      return false;
    }
    if (!audioBase64) {
      return false;
    }

    const sessionId = activeSessionId;
    const bytes = base64ToUint8Array(audioBase64);
    if (!bytes.length) {
      return false;
    }

    const blob = new Blob([bytes], { type: mediaType || 'audio/wav' });
    const url = URL.createObjectURL(blob);
    streamQueue.push({ url, voiceId });
    playNextStreamChunk(sessionId);
    return true;
  };

  const finishStream = (utteranceId = '') => {
    if (!streamCallbacks) return;
    if (utteranceId && streamUtteranceId && utteranceId !== streamUtteranceId) {
      return;
    }
    streamEnded = true;
    if (!activeAudio && streamQueue.length === 0 && playbackState !== 'paused') {
      const endCb = streamCallbacks?.onEnd;
      playbackState = 'idle';
      resetStreamState();
      endCb?.();
    }
  };

  const speak = async (
    text,
    {
      language = 'English',
      voiceURI = '',
      volume = 0.9,
      muted = false,
      onStart,
      onEnd,
      onError,
      onWarning,
    } = {}
  ) => {
    const cleanText = (text || '').trim();
    if (!cleanText) {
      onEnd?.();
      return false;
    }
    if (typeof apiSynthesizeFn !== 'function') {
      onError?.('Piper synthesis endpoint is not configured.');
      return false;
    }

    stop();
    const sessionId = activeSessionId;
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
    activeController = controller;
    playbackState = 'speaking';

    const selection = selectVoiceForLanguage(getVoices(), language, voiceURI);
    if (selection.warning) {
      onWarning?.(selection.warning);
    }

    try {
      const res = await apiSynthesizeFn(
        cleanText,
        language,
        selection.voiceURI || undefined,
        controller?.signal
      );
      if (sessionId !== activeSessionId) {
        return false;
      }

      const blob = new Blob([res.data], { type: 'audio/wav' });
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.volume = muted ? 0 : Math.max(0, Math.min(1, Number(volume ?? 0.9)));

      activeController = null;
      activeAudio = audio;
      activeUrl = url;

      audio.onended = () => {
        if (sessionId !== activeSessionId) return;
        cleanupAudioOnly();
        playbackState = 'idle';
        onEnd?.();
      };

      audio.onerror = () => {
        if (sessionId !== activeSessionId) return;
        cleanupAudioOnly();
        playbackState = 'idle';
        onError?.('Piper WAV audio playback failed in browser.');
      };

      onStart?.(selection);
      await audio.play();
      return true;
    } catch (err) {
      if (sessionId !== activeSessionId || err?.name === 'CanceledError' || err?.name === 'AbortError') {
        return false;
      }
      cleanupAudioOnly();
      activeController = null;
      playbackState = 'idle';
      const serverMsg =
        err?.response?.data?.error?.message ||
        err?.message ||
        'Local Piper TTS synthesis failed.';
      onError?.(serverMsg);
      return false;
    }
  };

  return {
    providerName: 'piper',
    isLocal: true,
    isSupported: () => typeof apiSynthesizeFn === 'function',
    getVoices,
    subscribeVoicesChanged: () => () => {},
    selectVoice: (language, preferredVoiceURI) =>
      selectVoiceForLanguage(getVoices(), language, preferredVoiceURI),
    getLanguageAvailability: () => countVoicesByLanguage(getVoices()),
    getPlaybackState: () => playbackState,
    setVolume,
    startStream,
    enqueueChunk,
    finishStream,
    speak,
    pause: () => {
      if (!activeAudio || playbackState !== 'speaking') return false;
      activeAudio.pause();
      playbackState = 'paused';
      return true;
    },
    resume: () => {
      if (playbackState !== 'paused') return false;
      playbackState = 'speaking';
      if (activeAudio) {
        activeAudio.play().catch(() => {});
      } else if (streamCallbacks) {
        playNextStreamChunk(activeSessionId);
      }
      return true;
    },
    stop,
  };
}

export function createTtsService(provider = 'browser', options = {}) {
  if (provider === 'piper') {
    return createPiperTtsAdapter(options);
  }
  return createBrowserSpeechSynthesisAdapter();
}
