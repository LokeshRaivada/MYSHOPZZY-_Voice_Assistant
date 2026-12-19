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

export function splitTextForChunkedPlayback(text) {
  const clean = (text || '').trim();
  if (!clean) return [];
  if (clean.length <= 95) return [clean];
  const rawParts = clean.split(/(?<!\d)(?<=[.!?।॥\n])\s+/);
  const segments = [];
  let buf = '';
  for (const part of rawParts) {
    const piece = part.trim();
    if (!piece) continue;
    if (!buf) {
      buf = piece;
    } else if (buf.length < 32) {
      buf = `${buf} ${piece}`;
    } else {
      segments.push(buf);
      buf = piece;
    }
  }
  if (buf) segments.push(buf);
  return segments.length > 0 ? segments : [clean];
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

function parsePcm16Wav(bytes) {
  if (!bytes || bytes.length <= 44) return null;
  if (
    bytes[0] !== 0x52 ||
    bytes[1] !== 0x49 ||
    bytes[2] !== 0x46 ||
    bytes[3] !== 0x46 ||
    bytes[8] !== 0x57 ||
    bytes[9] !== 0x41 ||
    bytes[10] !== 0x56 ||
    bytes[11] !== 0x45
  ) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let sampleRate = view.getUint32(24, true) || 22050;
  let offset = 12;
  let dataStart = -1;
  let dataLen = 0;
  while (offset + 8 <= bytes.length) {
    const id =
      String.fromCharCode(bytes[offset]) +
      String.fromCharCode(bytes[offset + 1]) +
      String.fromCharCode(bytes[offset + 2]) +
      String.fromCharCode(bytes[offset + 3]);
    const chunkSize = view.getUint32(offset + 4, true);
    if (id === 'fmt ' && offset + 24 <= bytes.length) {
      sampleRate = view.getUint32(offset + 12, true) || sampleRate;
    } else if (id === 'data') {
      dataStart = offset + 8;
      dataLen = Math.min(chunkSize, bytes.length - dataStart);
      break;
    }
    offset += 8 + chunkSize + (chunkSize % 2);
  }
  if (dataStart < 0 || dataLen < 2) return null;
  const sampleCount = Math.floor(dataLen / 2);
  const floatSamples = new Float32Array(sampleCount);
  for (let i = 0; i < sampleCount; i += 1) {
    floatSamples[i] = view.getInt16(dataStart + i * 2, true) / 32768.0;
  }
  return { floatSamples, sampleRate };
}

/**
 * Sarvam Bulbul v4 Flash neural TTS adapter via FastAPI /api/v1/voice/tts endpoint
 * and WebSocket incremental sentence-level audio chunks.
 * Shares the exact same playback control contract as BrowserSpeechSynthesisAdapter.
 */
export function createSarvamTtsAdapter({ apiSynthesizeFn, getVoicesFn } = {}) {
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

  // Web Audio API analyser & sample-accurate gapless WAV scheduler (browser only)
  let outputAudioCtx = null;
  let outputGain = null;
  let outputAnalyser = null;
  let outputFreqData = null;
  const scheduledSources = new Set();
  let scheduledSegments = [];
  let playedHtmlSegments = [];
  let activeHtmlItem = null;
  let streamStartPerfMs = 0;
  let lastPlaybackSnapshot = { utteranceId: '', playedText: '', playedMs: 0 };
  let nextScheduleTime = 0;
  // Cartesia-only streaming jitter buffer (~100ms pre-playback) and explicit sentence-gap state
  let cartesiaPrebuffer = [];
  let cartesiaPrebufferDurSec = 0;
  let cartesiaPlaybackReleased = false;
  let cartesiaFlushTimer = null;
  let prevCartesiaSentenceEnded = false;
  let loggedCartesiaRateForUtterance = '';

  // Seamless continuous subtle office background ambience (strictly agent output only, bypasses outputAnalyser)
  const ambienceBufferCache = new Map();
  let ambienceSource = null;
  let ambienceGain = null;
  let ambienceLoadSeq = 0;
  let ambienceLinearGain = Math.pow(10, -27.0 / 20);
  let ambienceActive = false;

  const ensureOutputAnalyser = () => {
    if (outputAnalyser) return outputAnalyser;
    if (typeof window === 'undefined') return null;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    try {
      outputAudioCtx = outputAudioCtx || new AudioCtx();
      outputGain = outputAudioCtx.createGain();
      outputGain.gain.value = streamMuted ? 0 : streamVolume;
      outputAnalyser = outputAudioCtx.createAnalyser();
      outputAnalyser.fftSize = 256;
      outputAnalyser.smoothingTimeConstant = 0.55;
      outputGain.connect(outputAnalyser);
      outputAnalyser.connect(outputAudioCtx.destination);
      outputFreqData = new Uint8Array(outputAnalyser.frequencyBinCount);
      return outputAnalyser;
    } catch {
      return null;
    }
  };

  const unlockAudio = () => {
    const analyser = ensureOutputAnalyser();
    if (analyser && outputAudioCtx && outputAudioCtx.state === 'suspended') {
      outputAudioCtx.resume().catch(() => {});
    }
    return Boolean(analyser);
  };

  const clearCartesiaBuffer = () => {
    if (cartesiaFlushTimer) {
      clearTimeout(cartesiaFlushTimer);
      cartesiaFlushTimer = null;
    }
    cartesiaPrebuffer = [];
    cartesiaPrebufferDurSec = 0;
    cartesiaPlaybackReleased = false;
    prevCartesiaSentenceEnded = false;
  };

  const stopScheduledWebAudio = () => {
    nextScheduleTime = 0;
    clearCartesiaBuffer();
    for (const src of Array.from(scheduledSources)) {
      try {
        src.onended = null;
        src.stop();
        src.disconnect();
      } catch {
        // Ignore already-stopped source
      }
    }
    scheduledSources.clear();
    scheduledSegments = [];
  };

  const attachAnalyserToAudio = (audio) => {
    if (!audio || typeof HTMLMediaElement === 'undefined' || !(audio instanceof HTMLMediaElement)) {
      return;
    }
    const analyser = ensureOutputAnalyser();
    if (!analyser || !outputAudioCtx || typeof outputAudioCtx.createMediaElementSource !== 'function') {
      return;
    }
    try {
      if (outputAudioCtx.state === 'suspended') {
        outputAudioCtx.resume().catch(() => {});
      }
      if (outputAudioCtx.state === 'running') {
        const src = outputAudioCtx.createMediaElementSource(audio);
        src.connect(analyser);
      }
    } catch {
      // Fall back cleanly to direct HTMLAudioElement playback
    }
  };

  const scheduleCartesiaParsedWav = (
    sessionId,
    parsed,
    voiceId = '',
    textSegment = '',
    {
      isSentenceStart = null,
      isSentenceEnd = null,
      gapBeforeMs = null,
      requestedSampleRate = null,
    } = {}
  ) => {
    if (typeof window === 'undefined' || typeof globalThis.AudioBuffer === 'undefined') {
      return false;
    }
    const analyser = ensureOutputAnalyser();
    if (!analyser || !outputAudioCtx || !outputGain) {
      return false;
    }
    if (outputAudioCtx.state === 'suspended') {
      outputAudioCtx.resume().catch(() => {});
    }
    if (outputAudioCtx.state !== 'running') {
      return false;
    }
    if (!parsed || !parsed.floatSamples?.length) {
      return false;
    }
    try {
      const reqHz = Number(requestedSampleRate || parsed.sampleRate || 0);
      const browserHz = Number(outputAudioCtx.sampleRate || 0);
      if (loggedCartesiaRateForUtterance !== streamUtteranceId || reqHz !== browserHz) {
        loggedCartesiaRateForUtterance = streamUtteranceId || '__cartesia__';
        console.info(
          '[CartesiaTTS] sample_rate requested_hz=%d wav_header_hz=%d browser_ctx_hz=%d match=%s',
          reqHz,
          parsed.sampleRate,
          browserHz,
          parsed.sampleRate === browserHz
        );
      }

      const buf = outputAudioCtx.createBuffer(
        1,
        parsed.floatSamples.length,
        parsed.sampleRate
      );
      buf.copyToChannel(parsed.floatSamples, 0);
      const src = outputAudioCtx.createBufferSource();
      src.buffer = buf;
      src.connect(outputGain);

      const now = outputAudioCtx.currentTime;
      const cleanSeg = String(textSegment || '').trim();
      // Only insert the 200ms inter-sentence gap strictly between sentences (never mid-sentence)
      let interSentenceGap = 0;
      if (typeof gapBeforeMs === 'number') {
        interSentenceGap = gapBeforeMs > 0 ? gapBeforeMs / 1000 : 0;
      } else if (prevCartesiaSentenceEnded && isSentenceStart !== false) {
        interSentenceGap = 0.2;
      }
      const startAt = Math.max(
        now + 0.02,
        nextScheduleTime > 0 ? nextScheduleTime + interSentenceGap : 0
      );
      nextScheduleTime = startAt + buf.duration;
      if (typeof isSentenceEnd === 'boolean') {
        prevCartesiaSentenceEnded = isSentenceEnd;
      } else if (cleanSeg && /[.!?।]\s*$/.test(cleanSeg)) {
        prevCartesiaSentenceEnded = true;
      } else if (isSentenceStart === false) {
        prevCartesiaSentenceEnded = false;
      }

      if (cleanSeg) {
        scheduledSegments.push({
          utteranceId: streamUtteranceId,
          startAt,
          duration: buf.duration,
          textSegment: cleanSeg,
          ended: false,
        });
      }

      if (!streamStarted) {
        streamStarted = true;
        streamStartPerfMs = Date.now();
        streamCallbacks?.onStart?.({ voiceURI: voiceId || '' });
      }

      scheduledSources.add(src);
      src.onended = () => {
        scheduledSources.delete(src);
        for (const seg of scheduledSegments) {
          if (seg.startAt === startAt && seg.duration === buf.duration) {
            seg.ended = true;
            break;
          }
        }
        try {
          src.disconnect();
        } catch {
          // Ignore
        }
        if (sessionId !== activeSessionId) return;
        if (
          scheduledSources.size === 0 &&
          cartesiaPrebuffer.length === 0 &&
          streamQueue.length === 0 &&
          !activeAudio &&
          streamEnded &&
          playbackState !== 'paused'
        ) {
          const endCb = streamCallbacks?.onEnd;
          playbackState = 'idle';
          resetStreamState();
          endCb?.();
        }
      };

      src.start(startAt);
      return true;
    } catch {
      return false;
    }
  };

  const flushCartesiaPrebuffer = (sessionId) => {
    if (sessionId !== activeSessionId) return false;
    if (cartesiaFlushTimer) {
      clearTimeout(cartesiaFlushTimer);
      cartesiaFlushTimer = null;
    }
    cartesiaPlaybackReleased = true;
    const items = cartesiaPrebuffer;
    cartesiaPrebuffer = [];
    cartesiaPrebufferDurSec = 0;
    let ok = true;
    for (const item of items) {
      const scheduled = scheduleCartesiaParsedWav(
        sessionId,
        item.parsed,
        item.voiceId,
        item.textSegment,
        item.meta
      );
      if (!scheduled) {
        ok = false;
        const blob = new Blob([item.bytes], { type: item.mediaType || 'audio/wav' });
        const url = URL.createObjectURL(blob);
        streamQueue.push({ url, voiceId: item.voiceId, textSegment: item.textSegment });
        playNextStreamChunk(sessionId);
      }
    }
    return ok;
  };

  const tryScheduleWebAudioWav = (
    sessionId,
    bytes,
    voiceId = '',
    textSegment = '',
    { gapBeforeMs = null } = {}
  ) => {
    if (typeof window === 'undefined' || typeof globalThis.AudioBuffer === 'undefined') {
      return false;
    }
    const analyser = ensureOutputAnalyser();
    if (!analyser || !outputAudioCtx || !outputGain) {
      return false;
    }
    if (outputAudioCtx.state === 'suspended') {
      outputAudioCtx.resume().catch(() => {});
    }
    if (outputAudioCtx.state !== 'running') {
      return false;
    }
    const parsed = parsePcm16Wav(bytes);
    if (!parsed || !parsed.floatSamples.length) {
      return false;
    }
    try {
      const buf = outputAudioCtx.createBuffer(
        1,
        parsed.floatSamples.length,
        parsed.sampleRate
      );
      buf.copyToChannel(parsed.floatSamples, 0);
      const src = outputAudioCtx.createBufferSource();
      src.buffer = buf;
      src.connect(outputGain);

      const now = outputAudioCtx.currentTime;
      const cleanSeg = String(textSegment || '').trim();
      const prevSeg =
        cleanSeg && scheduledSegments.length > 0
          ? scheduledSegments[scheduledSegments.length - 1]
          : null;
      const interSentenceGap =
        typeof gapBeforeMs === 'number'
          ? gapBeforeMs > 0
            ? gapBeforeMs / 1000
            : 0
          : prevSeg && /[.!?।]\s*$/.test(prevSeg.textSegment || '')
            ? 0.2
            : 0;
      const startAt = Math.max(
        now + 0.008,
        nextScheduleTime > 0 ? nextScheduleTime + interSentenceGap : 0
      );
      nextScheduleTime = startAt + buf.duration;

      if (cleanSeg) {
        scheduledSegments.push({
          utteranceId: streamUtteranceId,
          startAt,
          duration: buf.duration,
          textSegment: cleanSeg,
          ended: false,
        });
      }

      if (!streamStarted) {
        streamStarted = true;
        streamStartPerfMs = Date.now();
        streamCallbacks?.onStart?.({ voiceURI: voiceId || '' });
      }

      scheduledSources.add(src);
      src.onended = () => {
        scheduledSources.delete(src);
        for (const seg of scheduledSegments) {
          if (seg.startAt === startAt && seg.duration === buf.duration) {
            seg.ended = true;
            break;
          }
        }
        try {
          src.disconnect();
        } catch {
          // Ignore
        }
        if (sessionId !== activeSessionId) return;
        if (
          scheduledSources.size === 0 &&
          streamQueue.length === 0 &&
          !activeAudio &&
          streamEnded &&
          playbackState !== 'paused'
        ) {
          const endCb = streamCallbacks?.onEnd;
          playbackState = 'idle';
          resetStreamState();
          endCb?.();
        }
      };

      src.start(startAt);
      return true;
    } catch {
      return false;
    }
  };

  const getOutputAmplitude = () => {
    if (!outputAnalyser || !outputFreqData || playbackState !== 'speaking') {
      return 0;
    }
    try {
      outputAnalyser.getByteFrequencyData(outputFreqData);
      let sum = 0;
      for (let i = 0; i < outputFreqData.length; i += 1) {
        sum += outputFreqData[i] || 0;
      }
      return outputFreqData.length ? sum / outputFreqData.length : 0;
    } catch {
      return 0;
    }
  };

  const getOutputLevels = (barCount = 22) => {
    if (!outputAnalyser || !outputFreqData || playbackState !== 'speaking') {
      return null;
    }
    try {
      outputAnalyser.getByteFrequencyData(outputFreqData);
      const step = Math.max(1, Math.floor(outputFreqData.length / Math.max(1, barCount)));
      let peak = 0;
      const bars = Array.from({ length: barCount }, (_, i) => {
        const raw = outputFreqData[i * step] || 0;
        if (raw > peak) peak = raw;
        return Math.max(6, Math.min(40, Math.round((raw / 255) * 36) + 6));
      });
      return peak > 2 ? bars : null;
    } catch {
      return null;
    }
  };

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

  const computePlaybackSnapshot = (targetUtteranceId = '') => {
    const uttId = targetUtteranceId || streamUtteranceId || '';
    if (!streamUtteranceId || (targetUtteranceId && targetUtteranceId !== streamUtteranceId)) {
      if (
        lastPlaybackSnapshot.utteranceId &&
        (!targetUtteranceId || lastPlaybackSnapshot.utteranceId === targetUtteranceId)
      ) {
        return { ...lastPlaybackSnapshot };
      }
      return { utteranceId: uttId, playedText: '', playedMs: 0 };
    }

    const segments = [];
    if (scheduledSegments.length > 0 && outputAudioCtx) {
      const nowCtx = Number(outputAudioCtx.currentTime || 0);
      for (const seg of scheduledSegments) {
        const elapsedInSeg = nowCtx - seg.startAt;
        if (seg.ended || elapsedInSeg >= 0.08) {
          segments.push(seg.textSegment);
        }
      }
    }
    if (playedHtmlSegments.length > 0) {
      segments.push(...playedHtmlSegments);
    }
    if (activeHtmlItem?.textSegment && activeAudio && Number(activeAudio.currentTime || 0) >= 0.08) {
      segments.push(activeHtmlItem.textSegment);
    }
    const playedMs = streamStartPerfMs ? Math.max(0, Date.now() - streamStartPerfMs) : 0;
    return {
      utteranceId: streamUtteranceId,
      playedText: segments.join(' ').replace(/\s+/g, ' ').trim(),
      playedMs,
    };
  };

  const resetStreamState = () => {
    revokeQueueUrls();
    streamUtteranceId = '';
    streamEnded = false;
    streamStarted = false;
    streamCallbacks = null;
    playedHtmlSegments = [];
    activeHtmlItem = null;
    streamStartPerfMs = 0;
  };

  const stop = () => {
    if (playbackState !== 'idle' && streamUtteranceId) {
      lastPlaybackSnapshot = computePlaybackSnapshot(streamUtteranceId);
    }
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
    stopScheduledWebAudio();
    cleanupAudioOnly();
    resetStreamState();
  };

  const getPlaybackSnapshot = (utteranceId = '') => {
    if (playbackState !== 'idle' && streamUtteranceId) {
      return computePlaybackSnapshot(utteranceId);
    }
    if (
      lastPlaybackSnapshot.utteranceId &&
      (!utteranceId || lastPlaybackSnapshot.utteranceId === utteranceId)
    ) {
      return { ...lastPlaybackSnapshot };
    }
    return { utteranceId: utteranceId || '', playedText: '', playedMs: 0 };
  };

  const getVoices = () =>
    typeof getVoicesFn === 'function' ? getVoicesFn() : [];

  const setVolume = (nextVolume) => {
    const clamped = Math.max(0, Math.min(1, Number(nextVolume ?? 0.9)));
    streamVolume = clamped;
    if (outputGain) {
      outputGain.gain.value = streamMuted ? 0 : clamped;
    }
    if (ambienceGain) {
      ambienceGain.gain.value = streamMuted ? 0 : ambienceLinearGain * clamped;
    }
    if (activeAudio) {
      activeAudio.volume = streamMuted ? 0 : clamped;
    }
  };

  const stopAmbience = () => {
    ambienceLoadSeq += 1;
    ambienceActive = false;
    if (ambienceSource) {
      try {
        ambienceSource.onended = null;
        ambienceSource.stop();
        ambienceSource.disconnect();
      } catch {
        // Ignore already-stopped loop
      }
      ambienceSource = null;
    }
    if (ambienceGain) {
      try {
        ambienceGain.disconnect();
      } catch {
        // Ignore
      }
      ambienceGain = null;
    }
  };

  const startAmbience = async ({
    url = '/api/v1/voice/ambience.wav',
    volumeDb = -20.0,
    enabled = true,
  } = {}) => {
    if (!enabled || !url || typeof window === 'undefined' || typeof fetch !== 'function') {
      stopAmbience();
      return false;
    }
    const analyser = ensureOutputAnalyser();
    if (!analyser || !outputAudioCtx) {
      return false;
    }
    if (outputAudioCtx.state === 'suspended') {
      try {
        await outputAudioCtx.resume();
      } catch {
        // Ignore resume failure
      }
    }
    const clampedDb = Math.max(-40, Math.min(-12, Number(volumeDb ?? -20.0)));
    ambienceLinearGain = Math.pow(10, clampedDb / 20);
    if (ambienceActive && ambienceSource && ambienceGain && outputAudioCtx) {
      try {
        const targetGain = streamMuted ? 0 : ambienceLinearGain * streamVolume;
        ambienceGain.gain.setTargetAtTime(targetGain, outputAudioCtx.currentTime, 0.08);
        return true;
      } catch {
        // Fall through to recreate source cleanly
      }
    }
    const seq = ++ambienceLoadSeq;

    try {
      let decoded = ambienceBufferCache.get(url);
      if (!decoded) {
        const res = await fetch(url);
        if (!res.ok) return false;
        const arrBuf = await res.arrayBuffer();
        decoded = await outputAudioCtx.decodeAudioData(arrBuf.slice(0));
        ambienceBufferCache.set(url, decoded);
      }
      if (seq !== ambienceLoadSeq || !outputAudioCtx) {
        return false;
      }
      if (outputAudioCtx.state === 'suspended') {
        try {
          await outputAudioCtx.resume();
        } catch {
          // Ignore
        }
      }
      stopAmbience();
      ambienceLoadSeq = seq;
      const gainNode = outputAudioCtx.createGain();
      const targetGain = streamMuted ? 0 : ambienceLinearGain * streamVolume;
      const nowCtx = outputAudioCtx.currentTime;
      gainNode.gain.setValueAtTime(0.0, nowCtx);
      gainNode.gain.linearRampToValueAtTime(targetGain, nowCtx + 0.18);

      const src = outputAudioCtx.createBufferSource();
      src.buffer = decoded;
      src.loop = true;
      src.connect(gainNode);
      // Route strictly to destination (bypassing outputAnalyser & completely separate from mic capture/barge-in)
      gainNode.connect(outputAudioCtx.destination);
      src.start(nowCtx);
      ambienceSource = src;
      ambienceGain = gainNode;
      ambienceActive = true;
      if (typeof console !== 'undefined' && typeof console.info === 'function') {
        console.info(`ambience on, file=${url}, volume=${clampedDb}dB`);
      }
      return true;
    } catch {
      return false;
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
    audio.preload = 'auto';
    audio.volume = streamMuted ? 0 : streamVolume;
    attachAnalyserToAudio(audio);
    activeAudio = audio;
    activeUrl = nextItem.url;
    activeHtmlItem = nextItem;

    audio.onended = () => {
      if (sessionId !== activeSessionId) return;
      if (nextItem.textSegment) {
        playedHtmlSegments.push(nextItem.textSegment);
      }
      activeHtmlItem = null;
      cleanupAudioOnly();
      playNextStreamChunk(sessionId);
    };

    audio.onerror = () => {
      if (sessionId !== activeSessionId) return;
      activeHtmlItem = null;
      cleanupAudioOnly();
      const errCb = streamCallbacks?.onError;
      playbackState = 'idle';
      resetStreamState();
      errCb?.('Queued Sarvam Bulbul audio chunk playback failed in browser.');
    };

    if (!streamStarted) {
      streamStarted = true;
      streamStartPerfMs = Date.now();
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
        errCb?.(err?.message || 'Unable to start queued Sarvam Bulbul playback.');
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
    streamStartPerfMs = 0;
    lastPlaybackSnapshot = { utteranceId: '', playedText: '', playedMs: 0 };
    streamVolume = Math.max(0, Math.min(1, Number(volume ?? 0.9)));
    streamMuted = Boolean(muted);
    streamCallbacks = { onStart, onEnd, onError };
    playbackState = 'speaking';
    unlockAudio();
    if (outputGain) {
      outputGain.gain.value = streamMuted ? 0 : streamVolume;
    }
    return activeSessionId;
  };

  const enqueueChunk = ({
    utteranceId = '',
    audioBase64 = '',
    mediaType = 'audio/wav',
    voiceId = '',
    textSegment = '',
    ttsProvider = '',
    isSentenceStart = null,
    isSentenceEnd = null,
    gapBeforeMs = null,
    requestedSampleRate = null,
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

    const cleanSegment = String(textSegment || '').trim();
    const isCartesia = String(ttsProvider || '').toLowerCase() === 'cartesia';
    if (isCartesia && (mediaType || '').toLowerCase().includes('wav')) {
      const parsed = parsePcm16Wav(bytes);
      if (parsed && parsed.floatSamples.length) {
        const meta = {
          isSentenceStart,
          isSentenceEnd,
          gapBeforeMs,
          requestedSampleRate,
        };
        if (cartesiaPlaybackReleased) {
          if (scheduleCartesiaParsedWav(sessionId, parsed, voiceId, cleanSegment, meta)) {
            return true;
          }
        } else {
          const chunkDurSec = parsed.floatSamples.length / (parsed.sampleRate || 22050);
          cartesiaPrebuffer.push({
            bytes,
            parsed,
            mediaType,
            voiceId,
            textSegment: cleanSegment,
            meta,
          });
          cartesiaPrebufferDurSec += chunkDurSec;
          // Hold Cartesia playback start until ~100ms is buffered (or sentence/stream ends) to prevent early underruns
          if (cartesiaPrebufferDurSec >= 0.1 || isSentenceEnd === true || streamEnded) {
            flushCartesiaPrebuffer(sessionId);
          } else if (!cartesiaFlushTimer) {
            cartesiaFlushTimer = setTimeout(() => {
              flushCartesiaPrebuffer(sessionId);
            }, 115);
          }
          return true;
        }
      }
    }

    if (!isCartesia && cartesiaPrebuffer.length > 0 && !cartesiaPlaybackReleased) {
      // Flush any preceding Cartesia hold/audio before chaining Sarvam fallback in the same queue
      flushCartesiaPrebuffer(sessionId);
    }

    if (
      (mediaType || '').toLowerCase().includes('wav') &&
      tryScheduleWebAudioWav(sessionId, bytes, voiceId, cleanSegment, { gapBeforeMs })
    ) {
      return true;
    }

    const blob = new Blob([bytes], { type: mediaType || 'audio/wav' });
    const url = URL.createObjectURL(blob);
    streamQueue.push({ url, voiceId, textSegment: cleanSegment });
    playNextStreamChunk(sessionId);
    return true;
  };

  const enqueueBlob = ({
    utteranceId = '',
    blob = null,
    voiceId = '',
  } = {}) => {
    if (!streamCallbacks || playbackState === 'idle' || !blob || !blob.size) {
      return false;
    }
    if (utteranceId && streamUtteranceId && utteranceId !== streamUtteranceId) {
      return false;
    }
    const sessionId = activeSessionId;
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
    if (cartesiaPrebuffer.length > 0 && !cartesiaPlaybackReleased) {
      flushCartesiaPrebuffer(activeSessionId);
    }
    if (
      !activeAudio &&
      streamQueue.length === 0 &&
      cartesiaPrebuffer.length === 0 &&
      scheduledSources.size === 0 &&
      playbackState !== 'paused'
    ) {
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
      onError?.('Sarvam TTS synthesis endpoint is not configured.');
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

    const segments = splitTextForChunkedPlayback(cleanText);
    if (segments.length > 1) {
      const uttId = `rest-chunked-${sessionId}`;
      startStream({
        utteranceId: uttId,
        volume,
        muted,
        onStart: () => onStart?.(selection),
        onEnd,
        onError,
      });
      const streamSessionId = activeSessionId;
      const chunkController =
        typeof AbortController !== 'undefined' ? new AbortController() : null;
      activeController = chunkController;
      try {
        // Synthesize segment 0 immediately so audio starts ASAP while prefetching segments 1..N
        const inflight = segments.map((seg) =>
          apiSynthesizeFn(
            seg,
            language,
            selection.voiceURI || undefined,
            chunkController?.signal
          )
        );
        for (let i = 0; i < inflight.length; i += 1) {
          const res = await inflight[i];
          if (streamSessionId !== activeSessionId) {
            return false;
          }
          const contentType = res?.headers?.['content-type'] || 'audio/mpeg';
          const blob = new Blob([res.data], { type: contentType });
          enqueueBlob({ utteranceId: uttId, blob, voiceId: selection.voiceURI || '' });
        }
        activeController = null;
        finishStream(uttId);
        return true;
      } catch (err) {
        if (
          streamSessionId !== activeSessionId ||
          err?.name === 'CanceledError' ||
          err?.name === 'AbortError'
        ) {
          return false;
        }
        stop();
        const serverMsg =
          err?.response?.data?.error?.message ||
          err?.message ||
          'Sarvam TTS synthesis failed.';
        onError?.(serverMsg);
        return false;
      }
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

      const contentType = res?.headers?.['content-type'] || 'audio/mpeg';
      const blob = new Blob([res.data], { type: contentType });
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.volume = muted ? 0 : Math.max(0, Math.min(1, Number(volume ?? 0.9)));
      attachAnalyserToAudio(audio);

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
        onError?.('Sarvam Bulbul audio playback failed in browser.');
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
        'Sarvam Bulbul TTS synthesis failed.';
      onError?.(serverMsg);
      return false;
    }
  };

  const playSoftBackchannel = ({
    audioBase64 = '',
    softVolume = 0.25,
  } = {}) => {
    if (!audioBase64 || typeof window === 'undefined' || typeof globalThis.AudioBuffer === 'undefined') {
      return false;
    }
    const analyser = ensureOutputAnalyser();
    if (!analyser || !outputAudioCtx || streamMuted) {
      return false;
    }
    if (outputAudioCtx.state === 'suspended') {
      outputAudioCtx.resume().catch(() => {});
    }
    const bytes = base64ToUint8Array(audioBase64);
    const parsed = parsePcm16Wav(bytes);
    if (!parsed || !parsed.floatSamples.length) {
      return false;
    }
    try {
      const buf = outputAudioCtx.createBuffer(1, parsed.floatSamples.length, parsed.sampleRate);
      buf.copyToChannel(parsed.floatSamples, 0);
      const src = outputAudioCtx.createBufferSource();
      const gainNode = outputAudioCtx.createGain();
      gainNode.gain.value = Math.max(0.08, Math.min(0.4, Number(softVolume ?? 0.25))) * streamVolume;
      src.buffer = buf;
      src.connect(gainNode);
      gainNode.connect(outputAudioCtx.destination);
      src.onended = () => {
        try {
          src.disconnect();
          gainNode.disconnect();
        } catch {
          // Ignore
        }
      };
      src.start();
      return true;
    } catch {
      return false;
    }
  };

  return {
    providerName: 'sarvam',
    isLocal: false,
    isSupported: () => typeof apiSynthesizeFn === 'function',
    getVoices,
    subscribeVoicesChanged: () => () => {},
    selectVoice: (language, preferredVoiceURI) =>
      selectVoiceForLanguage(getVoices(), language, preferredVoiceURI),
    getLanguageAvailability: () => countVoicesByLanguage(getVoices()),
    getPlaybackState: () => playbackState,
    unlockAudio,
    getOutputSampleRate: () => {
      ensureOutputAnalyser();
      return Number(outputAudioCtx?.sampleRate || 0);
    },
    getOutputAmplitude,
    getOutputLevels,
    getPlaybackSnapshot,
    playSoftBackchannel,
    startAmbience,
    stopAmbience,
    isAmbienceActive: () => ambienceActive,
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

export const createPiperTtsAdapter = createSarvamTtsAdapter;

export function createTtsService(provider = 'browser', options = {}) {
  if (provider === 'sarvam' || provider === 'piper') {
    return createSarvamTtsAdapter(options);
  }
  return createBrowserSpeechSynthesisAdapter();
}
