import { useState, useEffect, useRef, useCallback } from 'react';
import { voiceWsClient } from '../services/websocket';
import { settingsApi, voiceApi, resolveBackendAssetUrl } from '../services/api';
import {
  createTtsService,
  countVoicesByLanguage,
  selectVoiceForLanguage,
} from '../services/ttsAdapter';

const BAR_COUNT = 22;
const IDLE_BARS = Array.from({ length: BAR_COUNT }, (_, idx) =>
  6 + Math.round(Math.sin(idx * 0.6) * 2 + 2)
);
const VAD_SPEECH_THRESHOLD = 19;
const VAD_ONSET_MIN_MS = 100;
const VAD_MIN_RMS = 0.022;
const BARGE_IN_VAD_THRESHOLD = 22;
const BARGE_IN_MIN_RMS = 0.018;
const BARGE_IN_MIN_DURATION_MS = 400;
const BARGE_IN_MAX_DIP_MS = 120;
const BARGE_IN_ECHO_GUARD_MS = 180;
export const SILENCE_HANGOVER_MS = 720;
export const SHORT_SPEECH_HANGOVER_MS = 650;
export const INCOMPLETE_SILENCE_HANGOVER_MS = 1450;
const LONG_SPEECH_MIN_MS = 850;

const _INCOMPLETE_TRAIL_RE =
  /(?:,|ఆ|మరో|మాది|మాకు|మేము|నాకు|నేను|అది|ఇది|ఏమో|లో|కి|ని|ను|లోనే|ద్వారా|through|అంటే|అనేవి|మరియు|కానీ|అయితే|నుంచి|వరకు|గురించి|కోసం|తర్వాత|ఇంకా|కాబట్టి|మేడం|మామ్|సార్|sir|madam|and|or|but|so|because|with|for|to|that|which)[.!?।]*\s*$/i;
const _COMPLETE_SINGLE_WORD_RE =
  /^(?:హా+|అవును|అవునండి|లేదు|లేదండి|లేదమ్మా|సరే|ఓకే|కాదు|చేయండి|చెప్పండి|చూపించండి|చూస్తాం?|తీసుకుంటాను?|రేపు|ఈరోజు|ఎల్లుండి|ధన్యవాదాలు|థాంక్స్|yes+|no+|ok(?:ay)?|sure|thanks?|thank|hello+|bye|lokesh|ramesh|pro|advance|[\d,]+)[.!?।]*$/i;

export function isIncompleteUtteranceTranscript(partialSnap, _utteranceElapsed) {
  const s = String(partialSnap || '').trim();
  if (!s) return false;
  if (_COMPLETE_SINGLE_WORD_RE.test(s)) return false;
  if (_INCOMPLETE_TRAIL_RE.test(s)) return true;
  const words = s.replace(/[.!?।]+$/g, '').trim().split(/\s+/).filter(Boolean);
  if (words.length === 1 && !_COMPLETE_SINGLE_WORD_RE.test(s) && !/\d/.test(s)) {
    return true;
  }
  return false;
}
const BACKCHANNEL_MIN_SPEECH_MS = 4000;
const IDLE_ROLLOVER_MS = 8000;
const MAX_UTTERANCE_MS = 25000;
const MIN_UPLOAD_AUDIO_BYTES = 450;
const STREAM_PCM_SAMPLE_RATE = 16000;
const PCM_PREROLL_MAX_CHUNKS = 14;

function downsampleFloat32ToInt16Pcm(input, inputRate, targetRate = STREAM_PCM_SAMPLE_RATE) {
  if (!input || !input.length) {
    return new ArrayBuffer(0);
  }
  const srcRate = Number(inputRate) || targetRate;
  if (srcRate <= targetRate) {
    const out = new Int16Array(input.length);
    for (let i = 0; i < input.length; i += 1) {
      const s = Math.max(-1, Math.min(1, input[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out.buffer;
  }
  const ratio = srcRate / targetRate;
  const outLength = Math.max(1, Math.floor(input.length / ratio));
  const out = new Int16Array(outLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < outLength) {
    const nextOffsetBuffer = Math.min(
      input.length,
      Math.round((offsetResult + 1) * ratio)
    );
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer; i += 1) {
      accum += input[i];
      count += 1;
    }
    const sample = count > 0 ? accum / count : 0;
    const clamped = Math.max(-1, Math.min(1, sample));
    out[offsetResult] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    offsetResult += 1;
    offsetBuffer = nextOffsetBuffer;
  }
  return out.buffer;
}

function stripSourceCitation(text) {
  return (text || '').replace(/\s*\[[^\[\]]+?\s*·\s*#\d+\]\s*$/, '').trim();
}

function analyzeMicSpeech(analyser, freqArray, timeArray) {
  if (!analyser || !freqArray || !freqArray.length) {
    return { voiceBandAvg: 0, lowBandAvg: 0, rms: 0, speechBandRatio: 1 };
  }
  analyser.getByteFrequencyData(freqArray);
  const sampleRate = analyser.context?.sampleRate || 48000;
  const binHz = sampleRate / (analyser.fftSize || 256);

  const minSpeechBin = Math.max(1, Math.floor(300 / binHz));
  const maxSpeechBin = Math.min(freqArray.length - 1, Math.ceil(3400 / binHz));
  let speechSum = 0;
  for (let i = minSpeechBin; i <= maxSpeechBin; i += 1) {
    speechSum += freqArray[i] || 0;
  }
  const voiceBandAvg =
    maxSpeechBin >= minSpeechBin ? speechSum / (maxSpeechBin - minSpeechBin + 1) : 0;

  const maxLowBin = Math.max(1, Math.min(freqArray.length - 1, Math.floor(170 / binHz)));
  let lowSum = 0;
  for (let i = 0; i <= maxLowBin; i += 1) {
    lowSum += freqArray[i] || 0;
  }
  const lowBandAvg = lowSum / (maxLowBin + 1);

  let rms = 0;
  if (timeArray && timeArray.length) {
    analyser.getByteTimeDomainData(timeArray);
    let sq = 0;
    for (let i = 0; i < timeArray.length; i += 1) {
      const v = (timeArray[i] - 128) / 128.0;
      sq += v * v;
    }
    rms = Math.sqrt(sq / timeArray.length);
  }

  return {
    voiceBandAvg,
    lowBandAvg,
    rms,
    speechBandRatio: (voiceBandAvg + 2) / (lowBandAvg + 2),
  };
}

function getPreferredAudioMimeType() {
  if (typeof MediaRecorder === 'undefined' || !MediaRecorder.isTypeSupported) {
    return '';
  }
  const candidates = [
    'audio/webm;codecs=opus',
    'audio/webm',
    'audio/ogg;codecs=opus',
    'audio/mp4',
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || '';
}

export const CALL_LANGUAGES = ['English', 'Telugu'];

export const LANGUAGE_CONFIG = {
  English: { label: 'English (en-IN)', bcp47: 'en-IN' },
  Telugu: { label: 'Telugu (తెలుగు)', bcp47: 'te-IN' },
  Auto: { label: 'Auto (Detect EN/TE)', bcp47: 'auto' },
};

export const DEFAULT_SARVAM_VOICE_ID = 'kavitha_te_conversation';
export const DEFAULT_CARTESIA_VOICE_ID = 'f786b574-daa5-4673-aa0c-cbe3e8534c02';

export const CALL_TEST_VOICE_OPTIONS = [
  {
    id: 'kavitha_te_conversation',
    label: 'Sarvam Kavitha',
    provider: 'sarvam',
  },
  {
    id: 'f786b574-daa5-4673-aa0c-cbe3e8534c02',
    label: 'Katie',
    provider: 'cartesia',
  },
  {
    id: 'cbf06104-2d6e-4bb1-aa87-d089cf0b908d',
    label: 'Katie Localized (telangana)',
    provider: 'cartesia',
  },
  {
    id: 'cf061d8b-a752-4865-81a2-57570a6e0565',
    label: 'Ramya',
    provider: 'cartesia',
  },
  {
    id: '07bc462a-c644-49f1-baf7-82d5599131be',
    label: 'Sindhu',
    provider: 'cartesia',
  },
];

export const DEFAULT_MALE_SARVAM_VOICE_BY_LANG = {
  English: 'ishita_enhi_customer',
  Telugu: 'kavitha_te_conversation',
};

export const VOICE_STATES = {
  IDLE: 'idle',
  CONNECTING: 'connecting',
  LISTENING: 'listening',
  USER_SPEAKING: 'user_speaking',
  PROCESSING: 'processing',
  ASSISTANT_SPEAKING: 'assistant_speaking',
  INTERRUPTED: 'interrupted',
  ENDED: 'ended',
  ERROR: 'error',
};

export function formatDuration(seconds) {
  const mins = String(Math.floor(seconds / 60)).padStart(2, '0');
  const secs = String(seconds % 60).padStart(2, '0');
  return `${mins}:${secs}`;
}

export function useVoiceAssistant({
  backendOnline = false,
  onAiMessage,
  onAiStreamStart,
  onAiStreamDelta,
  onAiStreamCancel,
  onUserTranscript,
  onSessionRestored,
  onSessionEnded,
} = {}) {
  const [assistantState, setAssistantState] = useState(VOICE_STATES.IDLE);
  const [callPhase, setCallPhase] = useState('pre_call'); // 'pre_call' | 'connecting' | 'active' | 'ended'
  const [endedCallInfo, setEndedCallInfo] = useState(null);
  const [processingSubphase, setProcessingSubphase] = useState(''); // '' | 'transcribing' | 'generating'
  const [isSessionActive, setIsSessionActive] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [language, setLanguage] = useState('Auto'); // 'Auto' (Tenglish Start) | 'Telugu' | 'English' | 'Hindi'
  const [detectedLanguage, setDetectedLanguage] = useState('Telugu'); // concrete language
  const [volume, setVolume] = useState(0.9);
  const [voiceActivityDetected, setVoiceActivityDetected] = useState(false);
  const [lastTranscript, setLastTranscript] = useState('');
  const [latencyMetrics, setLatencyMetrics] = useState(null);
  const [isOnline, setIsOnline] = useState(() =>
    typeof navigator !== 'undefined' ? navigator.onLine : true
  );
  const [micPermission, setMicPermission] = useState(() => {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      return 'unsupported';
    }
    return 'prompt';
  });
  const [errorMessage, setErrorMessage] = useState('');
  const [callDuration, setCallDuration] = useState(0);
  const [wsStatus, setWsStatus] = useState('standby');
  const [activeConversationId, setActiveConversationId] = useState(null);
  const [llmMode, setLlmMode] = useState('standby');
  const [audioLevels, setAudioLevels] = useState(IDLE_BARS);
  const [aiAudioLevels, setAiAudioLevels] = useState(IDLE_BARS);
  const [ttsProvider, setTtsProvider] = useState('sarvam'); // sarvam | cartesia | browser
  const [sarvamReady, setSarvamReady] = useState(false);
  const [sarvamVoices, setSarvamVoices] = useState([]);
  const [clonedVoice, setClonedVoice] = useState(null);
  const [micNoiseControl, setMicNoiseControl] = useState({
    echoCancellation: null,
    noiseSuppression: null,
    autoGainControl: null,
  });
  const [ttsState, setTtsState] = useState('idle'); // idle | speaking | paused
  const [isTtsMuted, setIsTtsMuted] = useState(false);
  const [ambienceEnabled, setAmbienceEnabled] = useState(true);
  const [browserVoices, setBrowserVoices] = useState([]);
  const [browserVoiceSelectionByLang, setBrowserVoiceSelectionByLang] = useState({
    English: '',
    Telugu: '',
    Hindi: '',
  });
  const [piperVoiceSelectionByLang, setPiperVoiceSelectionByLang] = useState({
    English: DEFAULT_SARVAM_VOICE_ID,
    Telugu: DEFAULT_SARVAM_VOICE_ID,
    Hindi: DEFAULT_SARVAM_VOICE_ID,
  });
  const [selectedCallVoiceId, setSelectedCallVoiceId] = useState(DEFAULT_SARVAM_VOICE_ID);
  const [ttsNotice, setTtsNotice] = useState('');
  const [lastSpokenReply, setLastSpokenReply] = useState({
    text: '',
    language: 'English',
  });

  const mediaStreamRef = useRef(null);
  const audioContextRef = useRef(null);
  const analyserRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const browserAdapterRef = useRef(null);
  const piperAdapterRef = useRef(null);
  const activeAdapterRef = useRef(null);
  const piperVoicesRef = useRef([]);
  const piperReadyRef = useRef(false);
  const ttsProviderRef = useRef('sarvam');
  const selectedVoiceOverrideRef = useRef(false);
  const clonedVoiceRef = useRef(null);
  const statusLoadedRef = useRef(false);
  const statusPromiseRef = useRef(null);
  const activeConversationIdRef = useRef(null);
  const rafRef = useRef(null);
  const timerRef = useRef(null);
  const interruptedTimerRef = useRef(null);
  const bargeInSpeechStartedAtRef = useRef(0);
  const bargeInLastVoiceAtRef = useRef(0);
  const ambientNoiseFloorRef = useRef(10);
  const aiEchoFloorRef = useRef(18);
  const speakingStartedAtRef = useRef(0);
  const turnTimingRef = useRef(null);
  const uttCounterRef = useRef(0);
  const activeUtteranceIdRef = useRef(null);
  const currentTurnResponseModeRef = useRef('short');
  const currentTurnEstimatedAudioSecRef = useRef(0);
  const latestSttPartialRef = useRef('');
  const cancelledUtterancesRef = useRef(new Set());
  const submittedUtterancesRef = useRef(new Set());
  const streamingFallbackUsedRef = useRef(false);
  const callDurationRef = useRef(0);
  const isMutedRef = useRef(false);
  const isTtsMutedRef = useRef(false);
  const ambienceEnabledRef = useRef(true);
  const ambienceConfigRef = useRef({
    enabled: true,
    volumeDb: -20.0,
    url: '/api/v1/voice/ambience.wav',
  });
  const ttsStateRef = useRef('idle');
  const isSessionActiveRef = useRef(false);
  const assistantStateRef = useRef(VOICE_STATES.IDLE);
  const languageRef = useRef('English');
  const detectedLanguageRef = useRef('English');
  const volumeRef = useRef(0.9);
  const browserVoiceSelectionByLangRef = useRef(browserVoiceSelectionByLang);
  const piperVoiceSelectionByLangRef = useRef(piperVoiceSelectionByLang);
  const activeCallVoiceIdRef = useRef('shubh_enhi_companion');
  const endDisconnectTimerRef = useRef(null);
  const lastSpokenReplyRef = useRef(lastSpokenReply);

  callDurationRef.current = callDuration;
  isMutedRef.current = isMuted;
  isTtsMutedRef.current = isTtsMuted;
  ttsStateRef.current = ttsState;
  ttsProviderRef.current = ttsProvider;
  piperReadyRef.current = sarvamReady;
  piperVoicesRef.current = sarvamVoices;
  clonedVoiceRef.current = clonedVoice;
  activeConversationIdRef.current = activeConversationId;
  isSessionActiveRef.current = isSessionActive;
  assistantStateRef.current = assistantState;
  languageRef.current = language;
  detectedLanguageRef.current = detectedLanguage;
  volumeRef.current = volume;
  browserVoiceSelectionByLangRef.current = browserVoiceSelectionByLang;
  piperVoiceSelectionByLangRef.current = piperVoiceSelectionByLang;
  lastSpokenReplyRef.current = lastSpokenReply;

  if (!browserAdapterRef.current) {
    browserAdapterRef.current = createTtsService('browser');
  }
  if (!piperAdapterRef.current) {
    piperAdapterRef.current = createTtsService('sarvam', {
      apiSynthesizeFn: (text, lang, voiceId, signal) =>
        voiceApi.synthesizeSarvam(text, lang, voiceId, signal),
      getVoicesFn: () => piperVoicesRef.current,
    });
  }
  if (!activeAdapterRef.current) {
    activeAdapterRef.current = browserAdapterRef.current;
  }

  const nextUtteranceId = useCallback(() => {
    uttCounterRef.current += 1;
    return `utt-${Date.now()}-${uttCounterRef.current}`;
  }, []);

  const markUtteranceCancelled = useCallback((uttId) => {
    if (!uttId) return;
    cancelledUtterancesRef.current.add(uttId);
    if (cancelledUtterancesRef.current.size > 200) {
      const oldest = cancelledUtterancesRef.current.values().next().value;
      cancelledUtterancesRef.current.delete(oldest);
    }
  }, []);

  const isStaleOrCancelled = useCallback((uttId) => {
    if (!uttId) return false;
    if (cancelledUtterancesRef.current.has(uttId)) return true;
    if (
      activeUtteranceIdRef.current &&
      uttId !== activeUtteranceIdRef.current
    ) {
      return true;
    }
    return false;
  }, []);

  // Subscribe to browser SpeechSynthesis voices dynamically
  useEffect(() => {
    const adapter = browserAdapterRef.current;
    if (!adapter) return undefined;
    setBrowserVoices(adapter.getVoices());
    const unsub = adapter.subscribeVoicesChanged((voices) => {
      setBrowserVoices(voices);
    });
    return () => unsub();
  }, []);

  // Live volume control updates playing Piper audio immediately
  useEffect(() => {
    piperAdapterRef.current?.setVolume?.(isTtsMuted ? 0 : volume);
  }, [volume, isTtsMuted]);

  const applyVoiceStatusMeta = useCallback((ttsMeta, fallbackClone = null) => {
    if (!ttsMeta && !fallbackClone) return;
    const activeClone = ttsMeta?.active_cloned_voice || fallbackClone || null;
    const ready = Boolean(
      ttsMeta?.ready ?? ttsMeta?.sarvam_ready ?? ttsMeta?.piper_ready ?? activeClone?.voice_id
    );
    const catalogVoices = (ttsMeta?.voices || []).map((v) => ({
      voiceURI: v.voice_id,
      voice_id: v.voice_id,
      name: v.name,
      language: v.language,
      lang: v.locale,
      localService: false,
    }));
    const cloneEntry = activeClone?.voice_id
      ? [
          {
            voiceURI: activeClone.voice_id,
            voice_id: activeClone.voice_id,
            name: `${activeClone.voice_name} (Cloned Voice)`,
            language: '',
            lang: 'en-IN · te-IN',
            localService: false,
            isCloned: true,
          },
        ]
      : [];
    const mergedVoices = [...cloneEntry, ...catalogVoices];

    setClonedVoice(activeClone);
    clonedVoiceRef.current = activeClone;
    setSarvamReady(ready);
    piperReadyRef.current = ready;
    setSarvamVoices(mergedVoices);
    piperVoicesRef.current = mergedVoices;

    if (activeClone?.voice_id) {
      const nextSel = {
        English: activeClone.voice_id,
        Telugu: activeClone.voice_id,
        Hindi: activeClone.voice_id,
      };
      setPiperVoiceSelectionByLang(nextSel);
      piperVoiceSelectionByLangRef.current = nextSel;
      activeCallVoiceIdRef.current = activeClone.voice_id;
      voiceWsClient.updateParams({
        tts_provider: 'sarvam',
        voice_id: activeClone.voice_id,
      });
    } else if (!isSessionActiveRef.current && !selectedVoiceOverrideRef.current) {
      if (ttsMeta?.provider === 'cartesia') {
        const cVoice = ttsMeta?.voice_id || DEFAULT_CARTESIA_VOICE_ID;
        const nextSel = { English: cVoice, Telugu: cVoice, Hindi: cVoice };
        setPiperVoiceSelectionByLang(nextSel);
        piperVoiceSelectionByLangRef.current = nextSel;
        setSelectedCallVoiceId(cVoice);
        activeCallVoiceIdRef.current = cVoice;
      } else {
        const targetLang =
          languageRef.current === 'Auto' ? detectedLanguageRef.current : languageRef.current;
        const sVoice =
          DEFAULT_MALE_SARVAM_VOICE_BY_LANG[targetLang] || 'kavitha_te_conversation';
        const nextSel = { English: sVoice, Telugu: sVoice, Hindi: sVoice };
        setPiperVoiceSelectionByLang(nextSel);
        piperVoiceSelectionByLangRef.current = nextSel;
        setSelectedCallVoiceId(sVoice);
        activeCallVoiceIdRef.current = sVoice;
      }
    }

    if (
      ready &&
      !selectedVoiceOverrideRef.current &&
      (activeClone?.voice_id ||
        ttsMeta?.provider === 'sarvam' ||
        ttsMeta?.provider === 'sarvam_voice_cloning' ||
        ttsMeta?.provider === 'cartesia')
    ) {
      const nextServerProv =
        ttsMeta?.provider === 'cartesia' && !activeClone?.voice_id ? 'cartesia' : 'sarvam';
      setTtsProvider(nextServerProv);
      ttsProviderRef.current = nextServerProv;
    }
  }, []);

  const ensureVoiceStatusLoaded = useCallback(async () => {
    if (!backendOnline) return null;
    if (statusLoadedRef.current && (piperReadyRef.current || clonedVoiceRef.current)) {
      return {
        sarvamReady: piperReadyRef.current,
        clonedVoice: clonedVoiceRef.current,
      };
    }
    if (statusPromiseRef.current) {
      return statusPromiseRef.current;
    }
    const p = voiceApi
      .getStatus()
      .then((res) => {
        statusLoadedRef.current = true;
        applyVoiceStatusMeta(res.data?.tts, res.data?.cloned_voice);
        if (res.data?.ambience && typeof res.data.ambience.enabled === 'boolean') {
          ambienceConfigRef.current = {
            enabled: Boolean(res.data.ambience.enabled),
            volumeDb: Number(res.data.ambience.volume_db ?? -20.0),
            url: res.data.ambience.url || '/api/v1/voice/ambience.wav',
          };
          ambienceEnabledRef.current = Boolean(res.data.ambience.enabled);
          setAmbienceEnabled(Boolean(res.data.ambience.enabled));
        }
        return res.data;
      })
      .catch(() => null)
      .finally(() => {
        statusPromiseRef.current = null;
      });
    statusPromiseRef.current = p;
    return p;
  }, [applyVoiceStatusMeta, backendOnline]);

  // Load Sarvam TTS / personal cloned voice availability while keeping English (en-IN) as default conversation language
  useEffect(() => {
    if (!backendOnline) {
      statusLoadedRef.current = false;
      setSarvamReady(false);
      setSarvamVoices([]);
      setClonedVoice(null);
      clonedVoiceRef.current = null;
      setTtsProvider('browser');
      return undefined;
    }
    ensureVoiceStatusLoaded();
    return undefined;
  }, [backendOnline, ensureVoiceStatusLoaded]);

  // Internet connectivity listeners
  useEffect(() => {
    if (typeof window === 'undefined') return undefined;
    const handleOffline = () => {
      setIsOnline(false);
      if (isSessionActiveRef.current) {
        setErrorMessage('Network connection lost. Waiting to reconnect...');
        setAssistantState(VOICE_STATES.ERROR);
      }
    };
    const handleOnline = () => {
      setIsOnline(true);
      setErrorMessage((prev) =>
        prev.includes('connection lost') ? '' : prev
      );
      if (
        isSessionActiveRef.current &&
        assistantStateRef.current === VOICE_STATES.ERROR
      ) {
        setAssistantState(VOICE_STATES.LISTENING);
      }
    };
    window.addEventListener('offline', handleOffline);
    window.addEventListener('online', handleOnline);
    return () => {
      window.removeEventListener('offline', handleOffline);
      window.removeEventListener('online', handleOnline);
    };
  }, []);

  // Inspect browser mic permission passively
  useEffect(() => {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      setMicPermission('unsupported');
      return;
    }

    if (navigator.permissions?.query) {
      navigator.permissions
        .query({ name: 'microphone' })
        .then((permStatus) => {
          setMicPermission(permStatus.state);
          permStatus.onchange = () => setMicPermission(permStatus.state);
        })
        .catch(() => {});
    }
  }, []);

  const stopTtsPlayback = useCallback(() => {
    bargeInSpeechStartedAtRef.current = 0;
    bargeInLastVoiceAtRef.current = 0;
    browserAdapterRef.current?.stop();
    piperAdapterRef.current?.stop();
    setTtsState('idle');
  }, []);

  const speakWithBrowserFallback = useCallback(
    (cleanText, targetLang, fallbackPrefixNotice = '') => {
      const browserAdapter = browserAdapterRef.current;
      activeAdapterRef.current = browserAdapter;
      if (!browserAdapter?.isSupported()) {
        setTtsState('idle');
        setTtsNotice(
          fallbackPrefixNotice ||
            'Browser SpeechSynthesis is not supported in this environment.'
        );
        setAssistantState(
          isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
        );
        return false;
      }

      const preferredURI = browserVoiceSelectionByLangRef.current[targetLang] || '';
      speakingStartedAtRef.current = Date.now();
      setTtsState('speaking');
      setAssistantState(VOICE_STATES.ASSISTANT_SPEAKING);

      const started = browserAdapter.speak(cleanText, {
        language: targetLang,
        voiceURI: preferredURI,
        volume: volumeRef.current,
        muted: false,
        onStart: () => {
          speakingStartedAtRef.current = Date.now();
          setTtsState('speaking');
          setAssistantState(VOICE_STATES.ASSISTANT_SPEAKING);
        },
        onWarning: (warningMsg) => {
          setTtsNotice(
            fallbackPrefixNotice ? `${fallbackPrefixNotice} (${warningMsg})` : warningMsg
          );
        },
        onEnd: () => {
          setTtsState('idle');
          bargeInFramesRef.current = 0;
          if (assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
            setAssistantState(
              isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
            );
          }
        },
        onError: (errMsg) => {
          setTtsState('idle');
          bargeInFramesRef.current = 0;
          setTtsNotice(
            fallbackPrefixNotice || errMsg || 'SpeechSynthesis playback failed.'
          );
          if (assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
            setAssistantState(
              isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
            );
          }
        },
      });

      if (!started) {
        setTtsState('idle');
        setAssistantState(
          isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
        );
      }
      return started;
    },
    []
  );

  const speakResponse = useCallback(
    async (text, lang = detectedLanguageRef.current) => {
      const cleanText = stripSourceCitation(text);
      const targetLang =
        lang && lang !== 'Auto' && LANGUAGE_CONFIG[lang]
          ? lang
          : detectedLanguageRef.current || 'English';

      if (cleanText) {
        const nextReply = { text: cleanText, language: targetLang };
        lastSpokenReplyRef.current = nextReply;
        setLastSpokenReply(nextReply);
      }

      stopTtsPlayback();
      setTtsNotice('');

      if (!cleanText) {
        setAssistantState(
          isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
        );
        return false;
      }

      if (isTtsMutedRef.current) {
        setTtsNotice(
          'AI voice output is muted. Unmute Output or click Play to hear this reply.'
        );
        setAssistantState(
          isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
        );
        return false;
      }

      await ensureVoiceStatusLoaded();

      const activeCloneId = clonedVoiceRef.current?.voice_id || '';
      const hasClonedVoice = Boolean(activeCloneId);
      const useSarvam =
        backendOnline &&
        (hasClonedVoice ||
          ((ttsProviderRef.current === 'sarvam' ||
            ttsProviderRef.current === 'sarvam_voice_cloning' ||
            ttsProviderRef.current === 'cartesia') &&
            piperReadyRef.current));

      if (useSarvam && piperAdapterRef.current?.isSupported()) {
        const sarvamAdapter = piperAdapterRef.current;
        activeAdapterRef.current = sarvamAdapter;
        const preferredVoiceId =
          activeCloneId ||
          activeCallVoiceIdRef.current ||
          piperVoiceSelectionByLangRef.current[targetLang] ||
          DEFAULT_MALE_SARVAM_VOICE_BY_LANG[targetLang] ||
          'kavitha_te_conversation';
        speakingStartedAtRef.current = Date.now();
        setTtsState('speaking');
        setAssistantState(VOICE_STATES.ASSISTANT_SPEAKING);

        const started = await sarvamAdapter.speak(cleanText, {
          language: targetLang,
          voiceURI: preferredVoiceId,
          volume: volumeRef.current,
          muted: false,
          onStart: () => {
            speakingStartedAtRef.current = Date.now();
            setTtsState('speaking');
            setAssistantState(VOICE_STATES.ASSISTANT_SPEAKING);
          },
          onWarning: (warningMsg) => {
            setTtsNotice(warningMsg);
          },
          onEnd: () => {
            setTtsState('idle');
            bargeInSpeechStartedAtRef.current = 0;
            bargeInLastVoiceAtRef.current = 0;
            if (assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
              setAssistantState(
                isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
              );
            }
          },
          onError: (sarvamErr) => {
            if (hasClonedVoice || clonedVoiceRef.current?.voice_id) {
              setTtsState('idle');
              bargeInFramesRef.current = 0;
              setTtsNotice(
                `Cloned voice playback error (${sarvamErr}). Browser fallback is disabled while your cloned voice is active.`
              );
              if (assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
                setAssistantState(
                  isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
                );
              }
              return;
            }
            const notice = `Sarvam TTS unavailable (${sarvamErr}); falling back to Browser SpeechSynthesis.`;
            setTtsNotice(notice);
            speakWithBrowserFallback(cleanText, targetLang, notice);
          },
        });
        return started;
      }

      if (hasClonedVoice) {
        setTtsState('idle');
        setTtsNotice(
          'Cloned voice requires an active backend connection; browser SpeechSynthesis is disabled.'
        );
        setAssistantState(
          isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
        );
        return false;
      }

      return speakWithBrowserFallback(cleanText, targetLang);
    },
    [backendOnline, ensureVoiceStatusLoaded, speakWithBrowserFallback, stopTtsPlayback]
  );

  const interruptSpeech = useCallback(
    (reason = 'manual') => {
      const prevId = activeUtteranceIdRef.current;
      const playbackSnapshot =
        piperAdapterRef.current?.getPlaybackSnapshot?.(prevId || '') || null;
      markUtteranceCancelled(prevId);
      activeUtteranceIdRef.current = null;
      stopTtsPlayback();
      setProcessingSubphase('');
      onAiStreamCancel?.({
        utterance_id: prevId,
        played_text: playbackSnapshot?.playedText || '',
        played_ms: playbackSnapshot?.playedMs || 0,
        reason,
      });

      if (voiceWsClient.status === 'connected') {
        voiceWsClient.sendJson({
          type: 'interrupt',
          utterance_id: prevId || undefined,
          reason,
          played_text: playbackSnapshot?.playedText || undefined,
          played_ms: playbackSnapshot?.playedMs ?? undefined,
        });
      }

      if (interruptedTimerRef.current) {
        clearTimeout(interruptedTimerRef.current);
        interruptedTimerRef.current = null;
      }

      if (reason === 'barge_in' && isSessionActiveRef.current) {
        // Resume listening/capturing immediately (< 20 ms) so interrupting words continue seamlessly
        setTtsNotice('Listening to you...');
        assistantStateRef.current = VOICE_STATES.USER_SPEAKING;
        setAssistantState(VOICE_STATES.USER_SPEAKING);
      } else {
        setTtsNotice('Speech interrupted — ready for your question.');
        assistantStateRef.current = VOICE_STATES.INTERRUPTED;
        setAssistantState(VOICE_STATES.INTERRUPTED);

        interruptedTimerRef.current = setTimeout(() => {
          interruptedTimerRef.current = null;
          if (assistantStateRef.current === VOICE_STATES.INTERRUPTED) {
            const nextState = isSessionActiveRef.current
              ? VOICE_STATES.LISTENING
              : VOICE_STATES.IDLE;
            assistantStateRef.current = nextState;
            setAssistantState(nextState);
          }
        }, 180);
      }
    },
    [markUtteranceCancelled, onAiStreamCancel, stopTtsPlayback]
  );

  // WebSocket event wiring
  useEffect(() => {
    const unsubStatus = voiceWsClient.on('status', (payload) => {
      if (payload.status) setWsStatus(payload.status);

      if (payload.utterance_id && isStaleOrCancelled(payload.utterance_id)) {
        return;
      }

      if (payload.state === 'transcribing') {
        setProcessingSubphase('transcribing');
        setAssistantState(VOICE_STATES.PROCESSING);
      } else if (payload.state === 'processing') {
        setProcessingSubphase(payload.subphase || 'generating');
        setAssistantState(VOICE_STATES.PROCESSING);
      }

      if (payload.status === 'reconnecting') {
        setErrorMessage(
          `Connection interrupted. Reconnecting automatically (attempt ${payload.attempt})...`
        );
      } else if (payload.status === 'connected') {
        setErrorMessage('');
        if (
          isSessionActiveRef.current &&
          assistantStateRef.current === VOICE_STATES.ERROR
        ) {
          setAssistantState(VOICE_STATES.LISTENING);
        }
      }
    });

    const unsubStart = voiceWsClient.on('session_started', (payload) => {
      const convId = payload.conversation_id || null;
      setActiveConversationId(convId);
      activeConversationIdRef.current = convId;
      setCallPhase('active');
      setAssistantState((prev) =>
        prev === VOICE_STATES.CONNECTING ? VOICE_STATES.LISTENING : prev
      );
      if (convId) {
        voiceWsClient.updateParams({ conversation_id: convId });
      }
      if (payload.tts || payload.cloned_voice) {
        applyVoiceStatusMeta(payload.tts, payload.cloned_voice);
      }
      if (payload.llm?.provider) {
        setLlmMode(payload.llm.provider);
      }
      if (payload.language && LANGUAGE_CONFIG[payload.language]) {
        setLanguage(payload.language);
      }
      if (
        payload.resolved_language &&
        payload.resolved_language !== 'Auto' &&
        LANGUAGE_CONFIG[payload.resolved_language]
      ) {
        setDetectedLanguage(payload.resolved_language);
      }
      if (payload.resumed && Array.isArray(payload.messages)) {
        onSessionRestored?.(payload.messages, convId);
      }
      if (payload.ambience && typeof payload.ambience.enabled === 'boolean') {
        const srvEnabled = Boolean(payload.ambience.enabled);
        const srvVolDb = Number(payload.ambience.volume_db ?? -20.0);
        const srvUrl = payload.ambience.url || '/api/v1/voice/ambience.wav';
        ambienceConfigRef.current = {
          enabled: srvEnabled,
          volumeDb: srvVolDb,
          url: srvUrl,
        };
        ambienceEnabledRef.current = srvEnabled;
        setAmbienceEnabled(srvEnabled);
        if (srvEnabled && !isTtsMutedRef.current && isSessionActiveRef.current) {
          piperAdapterRef.current?.startAmbience?.({
            url: resolveBackendAssetUrl(srvUrl),
            volumeDb: srvVolDb,
            enabled: true,
          });
        } else if (!srvEnabled) {
          piperAdapterRef.current?.stopAmbience?.();
        }
      }
    });

    const unsubLang = voiceWsClient.on('language_updated', (payload) => {
      if (payload.language && LANGUAGE_CONFIG[payload.language]) {
        setLanguage(payload.language);
      }
      if (
        payload.resolved_language &&
        payload.resolved_language !== 'Auto' &&
        LANGUAGE_CONFIG[payload.resolved_language]
      ) {
        setDetectedLanguage(payload.resolved_language);
      }
    });

    const unsubTranscription = voiceWsClient.on('transcription', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      const timing = turnTimingRef.current;
      if (timing && (!payload.utterance_id || timing.utteranceId === payload.utterance_id) && timing.sttFinalAt == null) {
        timing.sttFinalAt = performance.now();
        timing.client_stt_ms = Math.round(timing.sttFinalAt - timing.speechEndAt);
      }
      setErrorMessage('');
      if (payload.language && payload.language !== 'Auto') {
        setDetectedLanguage(payload.language);
      }
      if (payload.text) {
        setLastTranscript(payload.text);
        onUserTranscript?.(payload.text, payload);
      }
      latestSttPartialRef.current = '';
    });

    const unsubStreamStart = voiceWsClient.on('ai_stream_start', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      currentTurnResponseModeRef.current = payload?.response_mode || 'short';
      currentTurnEstimatedAudioSecRef.current =
        payload?.response_mode === 'explain'
          ? 9.0
          : payload?.response_mode === 'micro'
          ? 1.8
          : 2.6;
      const timing = turnTimingRef.current;
      if (timing && (!payload.utterance_id || timing.utteranceId === payload.utterance_id) && timing.ragReadyAt == null) {
        timing.ragReadyAt = performance.now();
        timing.client_rag_done_ms = Math.round(timing.ragReadyAt - timing.speechEndAt);
      }
      if (payload.utterance_id && (payload.is_greeting || !activeUtteranceIdRef.current)) {
        activeUtteranceIdRef.current = payload.utterance_id;
      }
      streamingFallbackUsedRef.current = false;
      setProcessingSubphase('generating');
      setAssistantState(VOICE_STATES.PROCESSING);
      if (payload.mode) setLlmMode(payload.mode);
      if (payload.language && payload.language !== 'Auto') {
        setDetectedLanguage(payload.language);
      }
      onAiStreamStart?.(payload);

      if (payload.streamed_tts && !isTtsMutedRef.current) {
        const piperAdapter = piperAdapterRef.current;
        if (piperAdapter) {
          activeAdapterRef.current = piperAdapter;
          piperAdapter.startStream({
            utteranceId: payload.utterance_id,
            volume: volumeRef.current,
            muted: false,
            onStart: () => {
              speakingStartedAtRef.current = Date.now();
              const curTiming = turnTimingRef.current;
              if (curTiming && (!payload.utterance_id || curTiming.utteranceId === payload.utterance_id) && curTiming.firstPlaybackAt == null) {
                curTiming.firstPlaybackAt = performance.now();
                curTiming.client_first_playback_ms = Math.round(curTiming.firstPlaybackAt - curTiming.speechEndAt);
                setLatencyMetrics((prev) => ({
                  ...(prev || {}),
                  client_stt_ms: curTiming.client_stt_ms,
                  client_rag_done_ms: curTiming.client_rag_done_ms,
                  client_llm_first_token_ms: curTiming.client_llm_first_token_ms,
                  client_first_tts_byte_ms: curTiming.client_first_tts_byte_ms,
                  client_first_playback_ms: curTiming.client_first_playback_ms,
                }));
                if (voiceWsClient.status === 'connected') {
                  voiceWsClient.sendJson({
                    type: 'playback_started',
                    utterance_id: payload.utterance_id || undefined,
                    playback_start_ms: curTiming.client_first_playback_ms,
                    client_stt_ms: curTiming.client_stt_ms,
                    client_llm_first_token_ms: curTiming.client_llm_first_token_ms,
                    client_first_tts_byte_ms: curTiming.client_first_tts_byte_ms,
                  });
                }
              }
              setTtsState('speaking');
              setAssistantState(VOICE_STATES.ASSISTANT_SPEAKING);
            },
            onEnd: () => {
              setTtsState('idle');
              bargeInSpeechStartedAtRef.current = 0;
              bargeInLastVoiceAtRef.current = 0;
              if (voiceWsClient.status === 'connected') {
                voiceWsClient.sendJson({
                  type: 'playback_ended',
                  utterance_id: payload.utterance_id || undefined,
                });
              }
              if (assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
                const nextState = isSessionActiveRef.current
                  ? VOICE_STATES.LISTENING
                  : VOICE_STATES.IDLE;
                assistantStateRef.current = nextState;
                setAssistantState(nextState);
              }
            },
            onError: (errMsg) => {
              setTtsState('idle');
              streamingFallbackUsedRef.current = true;
              setTtsNotice(errMsg || 'Sarvam stream playback failed; using fallback.');
            },
          });
        }
      }
    });

    const unsubStreamDelta = voiceWsClient.on('ai_text_delta', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      if (payload.delta) {
        const timing = turnTimingRef.current;
        if (timing && (!payload.utterance_id || timing.utteranceId === payload.utterance_id) && timing.llmFirstTokenAt == null) {
          timing.llmFirstTokenAt = performance.now();
          timing.client_llm_first_token_ms = Math.round(timing.llmFirstTokenAt - timing.speechEndAt);
        }
        onAiStreamDelta?.(payload.delta, payload);
      }
    });

    const unsubTtsChunk = voiceWsClient.on('tts_audio_chunk', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      const timing = turnTimingRef.current;
      if (timing && (!payload.utterance_id || timing.utteranceId === payload.utterance_id) && timing.firstTtsByteAt == null) {
        timing.firstTtsByteAt = performance.now();
        timing.client_first_tts_byte_ms = Math.round(timing.firstTtsByteAt - timing.speechEndAt);
      }
      if (isTtsMutedRef.current) return;
      setTtsState('speaking');
      setAssistantState(VOICE_STATES.ASSISTANT_SPEAKING);
      piperAdapterRef.current?.enqueueChunk({
        utteranceId: payload.utterance_id,
        audioBase64: payload.audio_base64,
        mediaType: payload.media_type,
        voiceId: payload.voice_id,
        textSegment: payload.text_segment || payload.text || '',
        ttsProvider: payload.tts_provider || ttsProviderRef.current,
        isSentenceStart: payload.is_sentence_start ?? null,
        isSentenceEnd: payload.is_sentence_end ?? null,
        gapBeforeMs: payload.gap_before_ms ?? null,
        requestedSampleRate: payload.requested_sample_rate || payload.sample_rate || null,
      });
    });

    const unsubSttPartial = voiceWsClient.on('stt_partial', (payload) => {
      if (!isSessionActiveRef.current || isMutedRef.current) return;
      const transcriptText = String(payload?.text || '').trim();
      if (transcriptText) {
        latestSttPartialRef.current = transcriptText;
      }
      const realWords = Number(payload?.real_words || 0);
      const aiActive =
        ttsStateRef.current === 'speaking' ||
        assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING ||
        (assistantStateRef.current === VOICE_STATES.PROCESSING &&
          Boolean(activeUtteranceIdRef.current));
      const allowBargeOnTurn =
        currentTurnResponseModeRef.current === 'explain' ||
        currentTurnEstimatedAudioSecRef.current > 3.2;
      if (aiActive && allowBargeOnTurn && realWords >= 2 && transcriptText) {
        interruptSpeech('barge_in');
      }
    });

    const unsubBackchannel = voiceWsClient.on('backchannel', (payload) => {
      if (!isSessionActiveRef.current || isTtsMutedRef.current) return;
      if (ttsStateRef.current === 'speaking' || assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
        return;
      }
      if (payload?.audio_base64) {
        piperAdapterRef.current?.playSoftBackchannel?.({
          audioBase64: payload.audio_base64,
          softVolume: payload.soft_volume ?? 0.25,
        });
      }
    });

    const unsubBargeIn = voiceWsClient.on('barge_in', (payload) => {
      if (!isSessionActiveRef.current) return;
      const targetUttId = payload?.utterance_id || activeUtteranceIdRef.current;
      if (targetUttId && !cancelledUtterancesRef.current.has(targetUttId)) {
        const snapshot =
          piperAdapterRef.current?.getPlaybackSnapshot?.(targetUttId) || null;
        markUtteranceCancelled(targetUttId);
        activeUtteranceIdRef.current = null;
        stopTtsPlayback();
        setProcessingSubphase('');
        onAiStreamCancel?.({
          utterance_id: targetUttId,
          played_text: payload?.played_text || snapshot?.playedText || '',
          played_ms: snapshot?.playedMs || 0,
          reason: payload?.reason || 'barge_in',
        });
        assistantStateRef.current = VOICE_STATES.USER_SPEAKING;
        setAssistantState(VOICE_STATES.USER_SPEAKING);
        setTtsNotice('Listening to you...');
      }
    });

    const unsubTtsFallback = voiceWsClient.on('tts_fallback', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      piperAdapterRef.current?.stop();
      setTtsState('idle');
      if (clonedVoiceRef.current?.voice_id) {
        streamingFallbackUsedRef.current = false;
        setTtsNotice(
          `Cloned voice streaming temporarily unavailable (${payload.reason || 'retry shortly'}).`
        );
        setAssistantState(
          isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
        );
        return;
      }
      streamingFallbackUsedRef.current = true;
      setTtsNotice(
        `Sarvam TTS fallback (${payload.reason || 'unavailable'}) — switching to Browser SpeechSynthesis.`
      );
    });

    const unsubTtsEnd = voiceWsClient.on('tts_stream_end', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      piperAdapterRef.current?.finishStream(payload.utterance_id);
    });

    const unsubAi = voiceWsClient.on('ai_response', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      setProcessingSubphase('');
      if (typeof payload.reply_audio_seconds === 'number') {
        currentTurnEstimatedAudioSecRef.current = payload.reply_audio_seconds;
      }
      if (payload.mode) setLlmMode(payload.mode);
      if (payload.language && payload.language !== 'Auto') {
        setDetectedLanguage(payload.language);
      }
      if (payload.metrics) {
        const timing = turnTimingRef.current;
        const clientStats =
          timing && (!payload.utterance_id || timing.utteranceId === payload.utterance_id)
            ? {
                client_stt_ms: timing.client_stt_ms ?? null,
                client_rag_done_ms: timing.client_rag_done_ms ?? null,
                client_llm_first_token_ms: timing.client_llm_first_token_ms ?? null,
                client_first_tts_byte_ms: timing.client_first_tts_byte_ms ?? null,
                client_first_playback_ms: timing.client_first_playback_ms ?? null,
              }
            : {};
        setLatencyMetrics({ ...payload.metrics, ...clientStats });
      }

      const cleanText = (payload.text || '').trim();
      const replyLang =
        payload.language && payload.language !== 'Auto'
          ? payload.language
          : detectedLanguageRef.current;
      if (cleanText) {
        const nextReply = { text: cleanText, language: replyLang };
        lastSpokenReplyRef.current = nextReply;
        setLastSpokenReply(nextReply);
      }

      onAiMessage?.(payload);

      if (payload.cloned_fallback_used) {
        setTtsNotice('Cloned voice temporarily unavailable; using Bulbul v4 Flash.');
      }

      if (payload.streamed_tts && !streamingFallbackUsedRef.current) {
        if (isTtsMutedRef.current) {
          setTtsNotice(
            'AI voice output is muted. Unmute Output or click Play to hear this reply.'
          );
          setAssistantState(
            isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
          );
        }
        return;
      }

      speakResponse(payload.text, replyLang);
    });

    const formatDetailedVoiceError = (payload = {}) => {
      const code = String(payload.code || '');
      const statusSuffix = payload.status_code ? ` (HTTP ${payload.status_code})` : '';
      const refSuffix = payload.request_id ? ` [Ref: ${payload.request_id}]` : '';
      let summary = payload.message || '';
      if (code === 'GEMINI_QUOTA_EXCEEDED') {
        summary = `Gemini API quota exhausted${statusSuffix}. Check billing & quota limits in Google AI Studio.`;
      } else if (code === 'GEMINI_RATE_LIMITED') {
        summary = `Gemini rate limit reached${statusSuffix}. Please pause a few seconds and speak again.`;
      } else if (code === 'GEMINI_SERVER_ERROR') {
        summary = `Gemini (${payload.model || 'gemini-2.5-flash'}) temporarily unavailable${statusSuffix}. Auto-retries exhausted; please try again shortly.`;
      } else if (code === 'GEMINI_TIMEOUT') {
        summary = `Gemini response timed out${statusSuffix}. Please repeat your question.`;
      } else if (code === 'GEMINI_INVALID_REQUEST') {
        summary = `Gemini rejected request format${statusSuffix}. Check backend logs for details.`;
      } else if (code === 'INVALID_GEMINI_API_KEY' || code === 'GEMINI_PERMISSION_DENIED' || code === 'GEMINI_API_KEY_MISSING') {
        summary = `Gemini authentication/permission error${statusSuffix}. Verify GEMINI_API_KEY in backend/.env.`;
      }
      return summary ? `${summary}${refSuffix}` : '';
    };

    const unsubErr = voiceWsClient.on('error', (payload) => {
      if (payload.utterance_id && cancelledUtterancesRef.current.has(payload.utterance_id)) {
        return;
      }
      setProcessingSubphase('');
      piperAdapterRef.current?.stop();
      activeAdapterRef.current?.stop?.();
      setTtsState('idle');
      onAiStreamCancel?.(payload);
      const formattedErr = formatDetailedVoiceError(payload);
      if (formattedErr) {
        setErrorMessage(formattedErr);
      }
      const nonRecoverableCodes = new Set([
        'INVALID_GEMINI_API_KEY',
        'GEMINI_PERMISSION_DENIED',
        'GEMINI_API_KEY_MISSING',
        'GEMINI_QUOTA_EXCEEDED',
        'GEMINI_INVALID_REQUEST',
      ]);
      const isRecoverable =
        Boolean(payload.recoverable) ||
        payload.code === 'EMPTY_AUDIO' ||
        payload.code === 'EMPTY_QUERY' ||
        payload.code === 'EMPTY_SPEECH' ||
        payload.code === 'AUDIO_TOO_SHORT' ||
        payload.code === 'VOICE_TURN_FAILED' ||
        (String(payload.code || '').startsWith('GEMINI_') && !nonRecoverableCodes.has(payload.code));

      if (isSessionActiveRef.current && payload.fallback_text) {
        speakResponse(
          payload.fallback_text,
          payload.language || detectedLanguageRef.current
        );
        return;
      }

      if (isRecoverable && !nonRecoverableCodes.has(payload.code)) {
        if (
          isSessionActiveRef.current &&
          (payload.code === 'EMPTY_AUDIO' || payload.code === 'EMPTY_SPEECH') &&
          payload.message
        ) {
          speakResponse(payload.message, detectedLanguageRef.current);
          return;
        }
        setAssistantState(
          isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
        );
      } else {
        setAssistantState(VOICE_STATES.ERROR);
      }
    });

    const unsubEnd = voiceWsClient.on('session_ended', (payload) => {
      if (endDisconnectTimerRef.current) {
        clearTimeout(endDisconnectTimerRef.current);
        endDisconnectTimerRef.current = null;
      }
      const finalDur = callDurationRef.current;
      const finishCallEnd = () => {
        if (voiceWsClient.status === 'connected') {
          voiceWsClient.disconnect();
        }
        if (payload?.end_call) {
          stopMediaResources();
          setIsSessionActive(false);
          isSessionActiveRef.current = false;
          setIsMuted(false);
          setProcessingSubphase('');
          setCallPhase('ended');
          setAssistantState(VOICE_STATES.ENDED);
          setCallDuration(0);
          setLastTranscript('');
        }
        setActiveConversationId(null);
        setEndedCallInfo((prev) => ({
          durationSeconds: prev?.durationSeconds ?? finalDur,
          formattedDuration: prev?.formattedDuration ?? formatDuration(finalDur),
          summary: payload?.summary || prev?.summary || '',
          conversationId: payload?.conversation_id || prev?.conversationId || null,
          crmInsights: payload?.crm_insights || prev?.crmInsights || null,
        }));
        onSessionEnded?.(payload);
      };
      const isPlayingOutage =
        Boolean(payload?.end_call) &&
        (ttsStateRef.current === 'speaking' ||
          piperAdapterRef.current?.getPlaybackState?.() === 'speaking');
      if (isPlayingOutage) {
        let waitElapsedMs = 0;
        const waitTimer = setInterval(() => {
          waitElapsedMs += 200;
          const stillSpeaking =
            ttsStateRef.current === 'speaking' ||
            piperAdapterRef.current?.getPlaybackState?.() === 'speaking';
          if (!stillSpeaking || waitElapsedMs >= 6500) {
            clearInterval(waitTimer);
            finishCallEnd();
          }
        }, 200);
      } else {
        finishCallEnd();
      }
    });

    return () => {
      unsubStatus();
      unsubStart();
      unsubLang();
      unsubTranscription();
      unsubStreamStart();
      unsubStreamDelta();
      unsubTtsChunk();
      unsubSttPartial();
      unsubBackchannel();
      unsubBargeIn();
      unsubTtsFallback();
      unsubTtsEnd();
      unsubAi();
      unsubErr();
      unsubEnd();
    };
  }, [
    isStaleOrCancelled,
    onAiMessage,
    onAiStreamCancel,
    onAiStreamDelta,
    onAiStreamStart,
    onSessionEnded,
    onSessionRestored,
    onUserTranscript,
    speakResponse,
  ]);

  // Call duration timer
  useEffect(() => {
    if (isSessionActive) {
      timerRef.current = setInterval(() => {
        setCallDuration((prev) => prev + 1);
      }, 1000);
    } else if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }

    return () => {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [isSessionActive]);

  // Real-time dual-speaker waveforms (Customer mic AnalyserNode + AI output AnalyserNode) + barge-in
  useEffect(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }

    if (
      assistantState === VOICE_STATES.IDLE ||
      assistantState === VOICE_STATES.ENDED ||
      assistantState === VOICE_STATES.ERROR
    ) {
      setAudioLevels(IDLE_BARS);
      setAiAudioLevels(IDLE_BARS);
      setVoiceActivityDetected(false);
      return undefined;
    }

    if (assistantState === VOICE_STATES.CONNECTING) {
      setAudioLevels(IDLE_BARS);
      setAiAudioLevels(IDLE_BARS);
      setVoiceActivityDetected(false);
      return undefined;
    }

    if (
      (assistantState === VOICE_STATES.LISTENING ||
        assistantState === VOICE_STATES.USER_SPEAKING) &&
      isMuted
    ) {
      setAudioLevels(Array(BAR_COUNT).fill(6));
      setAiAudioLevels(IDLE_BARS);
      setVoiceActivityDetected(false);
      return undefined;
    }

    let phase = 0;
    const dataArray = analyserRef.current
      ? new Uint8Array(analyserRef.current.frequencyBinCount)
      : null;
    const timeArray = analyserRef.current
      ? new Uint8Array(analyserRef.current.fftSize || 256)
      : null;

    const tick = () => {
      phase += 0.14;
      const now = Date.now();

      const isAiOutputActive =
        assistantState === VOICE_STATES.ASSISTANT_SPEAKING ||
        ttsStateRef.current === 'speaking' ||
        piperAdapterRef.current?.getPlaybackState?.() === 'speaking';

      if (
        (assistantState === VOICE_STATES.LISTENING ||
          assistantState === VOICE_STATES.USER_SPEAKING) &&
        !isAiOutputActive &&
        analyserRef.current &&
        dataArray &&
        !isMuted
      ) {
        const micSig = analyzeMicSpeech(analyserRef.current, dataArray, timeArray);
        const step = Math.max(1, Math.floor(dataArray.length / BAR_COUNT));
        const nextBars = Array.from({ length: BAR_COUNT }, (_, i) => {
          const raw = dataArray[i * step] || 0;
          return Math.max(6, Math.min(40, Math.round((raw / 255) * 38) + 6));
        });
        const speechGate = Math.max(
          VAD_SPEECH_THRESHOLD,
          ambientNoiseFloorRef.current * 1.7
        );
        const detected =
          micSig.voiceBandAvg > speechGate && micSig.rms >= VAD_MIN_RMS;
        if (!detected && assistantState === VOICE_STATES.LISTENING) {
          ambientNoiseFloorRef.current = Math.max(
            6,
            Math.min(28, ambientNoiseFloorRef.current * 0.94 + micSig.voiceBandAvg * 0.06)
          );
        }
        setVoiceActivityDetected(detected);
        setAudioLevels(nextBars);
        setAiAudioLevels(
          Array.from({ length: BAR_COUNT }, (_, i) =>
            Math.max(6, Math.round(8 + Math.sin(phase * 0.7 + i * 0.4) * 2))
          )
        );
      } else if (
        isAiOutputActive ||
        (assistantState === VOICE_STATES.PROCESSING && Boolean(activeUtteranceIdRef.current))
      ) {
        // Duration-gated full-duplex barge-in active across speaking AND pre-playback processing
        if (
          isSessionActiveRef.current &&
          !isMutedRef.current &&
          analyserRef.current &&
          dataArray
        ) {
          const micSig = analyzeMicSpeech(analyserRef.current, dataArray, timeArray);
          const speakingElapsed = speakingStartedAtRef.current
            ? now - speakingStartedAtRef.current
            : BARGE_IN_ECHO_GUARD_MS + 1;

          if (isAiOutputActive && speakingElapsed <= BARGE_IN_ECHO_GUARD_MS) {
            aiEchoFloorRef.current = Math.max(
              10,
              Math.min(45, aiEchoFloorRef.current * 0.85 + micSig.voiceBandAvg * 0.2)
            );
          } else {
            const bargeThreshold = Math.max(
              BARGE_IN_VAD_THRESHOLD,
              ambientNoiseFloorRef.current * 1.65
            );
            const isStrongVocal =
              micSig.voiceBandAvg >= bargeThreshold &&
              micSig.rms >= BARGE_IN_MIN_RMS;

            if (isStrongVocal) {
              if (!bargeInSpeechStartedAtRef.current) {
                bargeInSpeechStartedAtRef.current = now;
              }
              bargeInLastVoiceAtRef.current = now;
              const sustainedMs = now - bargeInSpeechStartedAtRef.current;
              if (sustainedMs >= BARGE_IN_MIN_DURATION_MS) {
                if (voiceWsClient.status === 'connected') {
                  voiceWsClient.sendJson({
                    type: 'vad_speech_active',
                    utterance_id: activeUtteranceIdRef.current || undefined,
                    duration_ms: Math.round(sustainedMs),
                  });
                }
                bargeInSpeechStartedAtRef.current = 0;
                bargeInLastVoiceAtRef.current = 0;
                setVoiceActivityDetected(true);
                interruptSpeech('barge_in');
                return;
              }
            } else if (
              bargeInSpeechStartedAtRef.current &&
              now - bargeInLastVoiceAtRef.current > BARGE_IN_MAX_DIP_MS
            ) {
              bargeInSpeechStartedAtRef.current = 0;
            }
          }
        }

        setVoiceActivityDetected(false);
        setAudioLevels(isMutedRef.current ? Array(BAR_COUNT).fill(6) : IDLE_BARS);

        if (isAiOutputActive) {
          const realAiBars =
            ttsStateRef.current === 'paused'
              ? Array(BAR_COUNT).fill(8)
              : piperAdapterRef.current?.getOutputLevels?.(BAR_COUNT);
          if (Array.isArray(realAiBars) && realAiBars.length === BAR_COUNT) {
            setAiAudioLevels(realAiBars);
          } else {
            const fallbackAiBars = Array.from({ length: BAR_COUNT }, (_, i) => {
              if (ttsStateRef.current === 'paused') return 8;
              const wave =
                Math.abs(Math.sin(phase + i * 0.45)) * 24 +
                Math.cos(phase * 1.4 - i * 0.3) * 6;
              return Math.max(8, Math.min(38, Math.round(wave + 10)));
            });
            setAiAudioLevels(fallbackAiBars);
          }
        } else {
          setAiAudioLevels(
            Array.from({ length: BAR_COUNT }, (_, i) =>
              Math.max(6, Math.round(Math.sin(phase * 1.3 + i * 0.5) * 6 + 13))
            )
          );
        }
      } else if (assistantState === VOICE_STATES.INTERRUPTED) {
        setVoiceActivityDetected(false);
        setAudioLevels(IDLE_BARS);
        setAiAudioLevels(Array(BAR_COUNT).fill(8));
      } else {
        setVoiceActivityDetected(false);
        const gentle = Array.from({ length: BAR_COUNT }, (_, i) =>
          Math.max(6, Math.round(9 + Math.sin(phase + i * 0.5) * 3))
        );
        setAudioLevels(gentle);
        setAiAudioLevels(IDLE_BARS);
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);

    return () => {
      if (rafRef.current) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [assistantState, interruptSpeech, isMuted]);

  const stopMediaResources = useCallback(() => {
    if (interruptedTimerRef.current) {
      clearTimeout(interruptedTimerRef.current);
      interruptedTimerRef.current = null;
    }
    if (endDisconnectTimerRef.current) {
      clearTimeout(endDisconnectTimerRef.current);
      endDisconnectTimerRef.current = null;
    }
    if (mediaRecorderRef.current) {
      try {
        mediaRecorderRef.current.ondataavailable = null;
        mediaRecorderRef.current.onerror = null;
        mediaRecorderRef.current.onstop = null;
        if (mediaRecorderRef.current.state !== 'inactive') {
          mediaRecorderRef.current.stop();
        }
      } catch {
        // Ignore
      }
      mediaRecorderRef.current = null;
    }
    stopTtsPlayback();
    piperAdapterRef.current?.stopAmbience?.();
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (audioContextRef.current) {
      audioContextRef.current.close().catch(() => {});
      audioContextRef.current = null;
      analyserRef.current = null;
    }
    setVoiceActivityDetected(false);
  }, [stopTtsPlayback]);

  useEffect(() => {
    return () => {
      stopMediaResources();
      voiceWsClient.disconnect();
    };
  }, [stopMediaResources]);

  const sendTextToWebSocket = useCallback(
    async (text) => {
      const clean = (text || '').trim();
      if (!clean) return false;
      const uttId = nextUtteranceId();
      activeUtteranceIdRef.current = uttId;
      bargeInFramesRef.current = 0;
      setTtsNotice('');
      setErrorMessage('');
      stopTtsPlayback();
      setProcessingSubphase('generating');
      setAssistantState(VOICE_STATES.PROCESSING);

      await ensureVoiceStatusLoaded();
      if (!backendOnline) return false;

      if (voiceWsClient.status !== 'connected') {
        const voiceLang =
          languageRef.current === 'Auto'
            ? detectedLanguageRef.current
            : languageRef.current;
        const activeVoiceId =
          clonedVoiceRef.current?.voice_id ||
          piperVoiceSelectionByLangRef.current[voiceLang] ||
          undefined;

        const connected = await new Promise((resolve) => {
          let settled = false;
          const finish = (ok) => {
            if (settled) return;
            settled = true;
            unsubStarted();
            unsubStatusErr();
            clearTimeout(timer);
            resolve(ok);
          };
          const unsubStarted = voiceWsClient.on('session_started', () => finish(true));
          const unsubStatusErr = voiceWsClient.on('status', (p) => {
            if (p?.status === 'error') finish(false);
          });
          const timer = setTimeout(() => finish(voiceWsClient.status === 'connected'), 3500);
          voiceWsClient.connect(
            {
              language: languageRef.current,
              tts_provider: 'sarvam',
              voice_id: activeVoiceId,
              conversation_id: activeConversationIdRef.current || undefined,
              stream: '1',
              text_only: '1',
            },
            { autoReconnect: true }
          );
        });

        if (!connected || voiceWsClient.status !== 'connected') {
          return false;
        }
      }

      const voiceLang =
        languageRef.current === 'Auto'
          ? detectedLanguageRef.current
          : languageRef.current;
      const preferredVoiceId =
        clonedVoiceRef.current?.voice_id ||
        activeCallVoiceIdRef.current ||
        piperVoiceSelectionByLangRef.current[voiceLang] ||
        'kavitha_te_conversation';
      return voiceWsClient.sendJson({
        type: 'user_message',
        utterance_id: uttId,
        text: clean,
        language: languageRef.current,
        voice_id: preferredVoiceId || undefined,
        stream: true,
      });
    },
    [backendOnline, ensureVoiceStatusLoaded, nextUtteranceId, stopTtsPlayback]
  );

  const changeLanguage = useCallback((nextLang) => {
    if (!LANGUAGE_CONFIG[nextLang]) {
      setErrorMessage(`Unsupported language: ${nextLang}`);
      return;
    }
    setLanguage(nextLang);
    languageRef.current = nextLang;
    if (nextLang !== 'Auto') {
      setDetectedLanguage(nextLang);
      detectedLanguageRef.current = nextLang;
    }
    setTtsNotice('');

    const resolvedNextLang =
      nextLang === 'Auto' ? detectedLanguageRef.current : nextLang;
    const nextVoiceId =
      clonedVoiceRef.current?.voice_id ||
      (isSessionActiveRef.current && activeCallVoiceIdRef.current
        ? activeCallVoiceIdRef.current
        : nextLang === 'Auto' || nextLang === 'Telugu'
        ? piperVoiceSelectionByLangRef.current.Telugu || 'kavitha_te_conversation'
        : piperVoiceSelectionByLangRef.current[resolvedNextLang] ||
          DEFAULT_MALE_SARVAM_VOICE_BY_LANG[resolvedNextLang] ||
          'kavitha_te_conversation');
    activeCallVoiceIdRef.current = nextVoiceId;

    voiceWsClient.updateParams({
      language: nextLang,
      voice_id: nextVoiceId,
    });

    if (voiceWsClient.status === 'connected') {
      voiceWsClient.sendJson({ type: 'set_language', language: nextLang });
    }
  }, []);

  const pauseTts = useCallback(() => {
    if (activeAdapterRef.current?.pause()) {
      setTtsState('paused');
    }
  }, []);

  const resumeTts = useCallback(() => {
    if (activeAdapterRef.current?.resume()) {
      speakingStartedAtRef.current = Date.now();
      setTtsState('speaking');
      setAssistantState(VOICE_STATES.ASSISTANT_SPEAKING);
    }
  }, []);

  const playTts = useCallback(
    (textOverride = null, langOverride = null) => {
      if (!textOverride && ttsStateRef.current === 'paused') {
        resumeTts();
        return;
      }
      const targetText = (textOverride ?? lastSpokenReplyRef.current.text).trim();
      if (!targetText) {
        setTtsNotice('No AI response is available to play yet.');
        return;
      }
      const targetLang =
        (langOverride && langOverride !== 'Auto' ? langOverride : null) ||
        lastSpokenReplyRef.current.language ||
        detectedLanguageRef.current;
      if (isTtsMutedRef.current) {
        isTtsMutedRef.current = false;
        setIsTtsMuted(false);
      }
      speakResponse(targetText, targetLang);
    },
    [resumeTts, speakResponse]
  );

  const stopTts = useCallback(() => {
    interruptSpeech('manual_stop');
  }, [interruptSpeech]);

  const toggleTtsMute = useCallback(() => {
    setIsTtsMuted((prev) => {
      const nextMuted = !prev;
      isTtsMutedRef.current = nextMuted;
      if (nextMuted) {
        piperAdapterRef.current?.stopAmbience?.();
        if (ttsStateRef.current !== 'idle') {
          stopTtsPlayback();
          if (assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
            setAssistantState(
              isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
            );
          }
        }
        setTtsNotice('AI voice output muted.');
      } else {
        setTtsNotice('');
        if (isSessionActiveRef.current && ambienceEnabledRef.current) {
          piperAdapterRef.current?.startAmbience?.({
            url: resolveBackendAssetUrl(ambienceConfigRef.current.url),
            volumeDb: ambienceConfigRef.current.volumeDb,
            enabled: true,
          });
        }
      }
      return nextMuted;
    });
  }, [stopTtsPlayback]);

  const toggleAmbience = useCallback((explicitNext = null) => {
    setAmbienceEnabled((prev) => {
      const next = typeof explicitNext === 'boolean' ? explicitNext : !prev;
      ambienceEnabledRef.current = next;
      ambienceConfigRef.current = {
        ...ambienceConfigRef.current,
        enabled: next,
      };
      if (next && isSessionActiveRef.current && !isTtsMutedRef.current) {
        piperAdapterRef.current?.startAmbience?.({
          url: resolveBackendAssetUrl(ambienceConfigRef.current.url),
          volumeDb: ambienceConfigRef.current.volumeDb,
          enabled: true,
        });
      } else {
        piperAdapterRef.current?.stopAmbience?.();
      }
      return next;
    });
  }, []);

  const changeTestVoice = useCallback((nextVoiceId) => {
    const cleanId = (nextVoiceId || '').trim();
    if (!cleanId) return;
    selectedVoiceOverrideRef.current = true;
    const matched = CALL_TEST_VOICE_OPTIONS.find((v) => v.id === cleanId);
    const nextProvider = matched?.provider || (cleanId === 'kavitha_te_conversation' ? 'sarvam' : 'cartesia');
    const nextSel = {
      English: cleanId,
      Telugu: cleanId,
      Hindi: cleanId,
    };
    setPiperVoiceSelectionByLang(nextSel);
    piperVoiceSelectionByLangRef.current = nextSel;
    setSelectedCallVoiceId(cleanId);
    activeCallVoiceIdRef.current = cleanId;
    setTtsProvider(nextProvider);
    ttsProviderRef.current = nextProvider;
    setTtsNotice('');
    voiceWsClient.updateParams({
      tts_provider: nextProvider,
      voice_id: cleanId,
    });
    if (voiceWsClient.status === 'connected') {
      voiceWsClient.sendJson({ type: 'set_tts_provider', provider: nextProvider });
      voiceWsClient.sendJson({ type: 'set_voice', voice_id: cleanId });
    }
  }, []);

  const selectVoice = useCallback((voiceURI) => {
    const activeLang =
      languageRef.current === 'Auto'
        ? detectedLanguageRef.current
        : languageRef.current;
    if (ttsProviderRef.current === 'sarvam' || ttsProviderRef.current === 'cartesia') {
      selectedVoiceOverrideRef.current = true;
      setPiperVoiceSelectionByLang((prev) => ({
        ...prev,
        [activeLang]: voiceURI,
      }));
      setSelectedCallVoiceId(voiceURI || DEFAULT_SARVAM_VOICE_ID);
      activeCallVoiceIdRef.current = voiceURI || DEFAULT_SARVAM_VOICE_ID;
      voiceWsClient.updateParams({ voice_id: voiceURI || undefined });
      if (voiceWsClient.status === 'connected') {
        voiceWsClient.sendJson({ type: 'set_voice', voice_id: voiceURI || null });
      }
    } else {
      setBrowserVoiceSelectionByLang((prev) => ({
        ...prev,
        [activeLang]: voiceURI,
      }));
    }
    setTtsNotice('');
  }, []);

  const changeTtsProvider = useCallback(
    (nextProvider) => {
      const normalized =
        nextProvider === 'cartesia'
          ? 'cartesia'
          : nextProvider === 'sarvam'
            ? 'sarvam'
            : 'browser';
      stopTtsPlayback();
      if (assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
        setAssistantState(
          isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
        );
      }

      if (normalized === 'browser' && clonedVoiceRef.current?.voice_id) {
        setTtsProvider('sarvam');
        ttsProviderRef.current = 'sarvam';
        setTtsNotice(
          'Personal cloned voice is active; keeping Sarvam Voice Cloning for consistent voice output.'
        );
        return;
      }

      if (normalized === 'sarvam' && (!backendOnline || !piperReadyRef.current)) {
        setTtsProvider('browser');
        ttsProviderRef.current = 'browser';
        setTtsNotice(
          backendOnline
            ? 'Sarvam Bulbul TTS is not configured on the backend; keeping Browser SpeechSynthesis.'
            : 'Backend is offline; keeping Browser SpeechSynthesis.'
        );
        return;
      }

      setTtsProvider(normalized);
      ttsProviderRef.current = normalized;
      setTtsNotice('');
      voiceWsClient.updateParams({ tts_provider: normalized });
      if (voiceWsClient.status === 'connected') {
        voiceWsClient.sendJson({ type: 'set_tts_provider', provider: normalized });
      }
    },
    [backendOnline, stopTtsPlayback]
  );

  // Capture mic frames across LISTENING/USER_SPEAKING; keep PCM pre-roll alive during ASSISTANT_SPEAKING
  const isCapturePhase =
    assistantState === VOICE_STATES.LISTENING ||
    assistantState === VOICE_STATES.USER_SPEAKING ||
    assistantState === VOICE_STATES.ASSISTANT_SPEAKING;

  // Real-time incremental audio chunk streaming over /ws/voice
  useEffect(() => {
    const canCapture =
      backendOnline &&
      isOnline &&
      isSessionActive &&
      !isMuted &&
      isCapturePhase &&
      wsStatus === 'connected' &&
      Boolean(mediaStreamRef.current);

    if (!canCapture) {
      return undefined;
    }

    const canUsePcmStreaming = Boolean(
      audioContextRef.current &&
        analyserRef.current &&
        typeof audioContextRef.current.createScriptProcessor === 'function'
    );

    if (!canUsePcmStreaming && typeof MediaRecorder === 'undefined') {
      setErrorMessage(
        'MediaRecorder audio capture is not supported in this browser. You can still type questions below.'
      );
      return undefined;
    }

    let cancelled = false;
    let activeRecorder = null;
    let pcmProcessor = null;
    let pcmMuteGain = null;
    let vadTimer = null;
    let stoppingForUpload = false;
    const freqData = analyserRef.current
      ? new Uint8Array(analyserRef.current.frequencyBinCount)
      : null;
    const timeData = analyserRef.current
      ? new Uint8Array(analyserRef.current.fftSize || 256)
      : null;

    if (canUsePcmStreaming) {
      const ctx = audioContextRef.current;
      const analyser = analyserRef.current;
      let pcmHadSpeech = false;
      let pcmOnsetStartedAt = 0;
      let pcmSpeechStartedAt = 0;
      let pcmLastSpeechAt = 0;
      let pcmUttId = '';
      let pcmUploadedBytes = 0;
      let backchannelSentForUtt = false;
      const preRollPcmChunks = [];

      const finalizePcmUtterance = (silenceElapsedMs = SILENCE_HANGOVER_MS) => {
        const finId = pcmUttId;
        const sentBytes = pcmUploadedBytes;
        const lastSpeechWall = pcmLastSpeechAt;
        pcmHadSpeech = false;
        pcmOnsetStartedAt = 0;
        pcmSpeechStartedAt = 0;
        pcmLastSpeechAt = 0;
        pcmUttId = '';
        pcmUploadedBytes = 0;
        backchannelSentForUtt = false;
        latestSttPartialRef.current = '';
        preRollPcmChunks.length = 0;

        if (
          !isSessionActiveRef.current ||
          isMutedRef.current ||
          !finId ||
          cancelledUtterancesRef.current.has(finId) ||
          submittedUtterancesRef.current.has(finId)
        ) {
          return;
        }
        if (sentBytes < MIN_UPLOAD_AUDIO_BYTES) {
          if (isSessionActiveRef.current && !cancelled) {
            setAssistantState(VOICE_STATES.LISTENING);
          }
          return;
        }
        if (voiceWsClient.status !== 'connected') {
          setErrorMessage('WebSocket disconnected before utterance finished streaming.');
          return;
        }

        submittedUtterancesRef.current.add(finId);
        if (submittedUtterancesRef.current.size > 200) {
          const oldest = submittedUtterancesRef.current.values().next().value;
          submittedUtterancesRef.current.delete(oldest);
        }

        const activeVoiceLang =
          languageRef.current === 'Auto'
            ? detectedLanguageRef.current
            : languageRef.current;
        const preferredVoiceId =
          clonedVoiceRef.current?.voice_id ||
          activeCallVoiceIdRef.current ||
          piperVoiceSelectionByLangRef.current[activeVoiceLang] ||
          DEFAULT_MALE_SARVAM_VOICE_BY_LANG[activeVoiceLang] ||
          'kavitha_te_conversation';

        setErrorMessage('');
        setProcessingSubphase('transcribing');
        setAssistantState(VOICE_STATES.PROCESSING);

        const actualSilenceMs = lastSpeechWall
          ? Math.max(0, Math.min(2000, Date.now() - lastSpeechWall))
          : Math.round(silenceElapsedMs);
        turnTimingRef.current = {
          utteranceId: finId,
          speechEndAt: performance.now() - actualSilenceMs,
          sttFinalAt: null,
          ragReadyAt: null,
          llmFirstTokenAt: null,
          firstTtsByteAt: null,
          firstPlaybackAt: null,
        };

        voiceWsClient.sendJson({
          type: 'audio_end',
          utterance_id: finId,
          language: languageRef.current,
          voice_id: preferredVoiceId || undefined,
          silence_hangover_ms: actualSilenceMs,
          stream: true,
        });
      };

      pcmProcessor = ctx.createScriptProcessor(1024, 1, 1);
      pcmMuteGain = ctx.createGain();
      pcmMuteGain.gain.value = 0;
      analyser.connect(pcmProcessor);
      pcmProcessor.connect(pcmMuteGain);
      pcmMuteGain.connect(ctx.destination);

      if (voiceWsClient.status === 'connected') {
        voiceWsClient.sendJson({
          type: 'audio_stream_start',
          mode: 'continuous',
          mime_type: 'audio/pcm',
          sample_rate: STREAM_PCM_SAMPLE_RATE,
          language: languageRef.current,
        });
      }

      pcmProcessor.onaudioprocess = (ev) => {
        if (
          cancelled ||
          !isSessionActiveRef.current ||
          isMutedRef.current ||
          voiceWsClient.status !== 'connected'
        ) {
          return;
        }
        const channel = ev.inputBuffer?.getChannelData?.(0);
        if (!channel || !channel.length) return;
        const pcmBuf = downsampleFloat32ToInt16Pcm(
          channel,
          ctx.sampleRate,
          STREAM_PCM_SAMPLE_RATE
        );
        if (!pcmBuf.byteLength) return;

        // Full-duplex continuous mic streaming: NEVER drop PCM audio while AI speaks/processes
        const sent = voiceWsClient.sendAudioChunk(pcmBuf);
        if (sent && pcmHadSpeech) {
          pcmUploadedBytes += pcmBuf.byteLength;
        }

        const curState = assistantStateRef.current;
        if (
          typeof window !== 'undefined' &&
          (window.__BARGE_DEBUG_CHUNKS_LOGGED || 0) < 200
        ) {
          window.__bargeDebugLog = window.__bargeDebugLog || [];
          if (
            curState === VOICE_STATES.ASSISTANT_SPEAKING ||
            ttsStateRef.current === 'speaking' ||
            pcmHadSpeech
          ) {
            window.__BARGE_DEBUG_CHUNKS_LOGGED = (window.__BARGE_DEBUG_CHUNKS_LOGGED || 0) + 1;
            window.__bargeDebugLog.push({
              ts: new Date().toISOString(),
              event: 'mic_chunk_sent',
              assistantState: curState,
              ttsState: ttsStateRef.current,
              bytes: pcmBuf.byteLength,
              sentToWs: Boolean(sent),
            });
          }
        }
      };

      vadTimer = setInterval(() => {
        if (cancelled || !analyserRef.current || !isSessionActiveRef.current || isMutedRef.current) {
          return;
        }
        const curState = assistantStateRef.current;
        const aiActive =
          curState === VOICE_STATES.ASSISTANT_SPEAKING ||
          ttsStateRef.current === 'speaking' ||
          (curState === VOICE_STATES.PROCESSING && Boolean(activeUtteranceIdRef.current));
        const now = Date.now();
        const micSig = analyzeMicSpeech(analyserRef.current, freqData, timeData);
        const speechGate = Math.max(
          VAD_SPEECH_THRESHOLD,
          ambientNoiseFloorRef.current * 1.7
        );
        const isSpeechNow =
          micSig.voiceBandAvg > speechGate && micSig.rms >= VAD_MIN_RMS;

        if (isSpeechNow) {
          if (!pcmOnsetStartedAt) {
            pcmOnsetStartedAt = now;
          }
          pcmLastSpeechAt = now;
          if (!pcmHadSpeech && now - pcmOnsetStartedAt >= VAD_ONSET_MIN_MS) {
            pcmHadSpeech = true;
            pcmSpeechStartedAt = pcmOnsetStartedAt;
          }
          if (aiActive) {
            const allowBargeOnTurn =
              currentTurnResponseModeRef.current === 'explain' ||
              currentTurnEstimatedAudioSecRef.current > 3.2;
            const speechDur = now - (pcmSpeechStartedAt || pcmOnsetStartedAt);
            if (allowBargeOnTurn && speechDur >= BARGE_IN_MIN_DURATION_MS) {
              if (voiceWsClient.status === 'connected') {
                voiceWsClient.sendJson({
                  type: 'vad_speech_active',
                  utterance_id: activeUtteranceIdRef.current || undefined,
                  duration_ms: Math.round(speechDur),
                });
              }
              interruptSpeech('barge_in');
            }
            return;
          }
          if (pcmHadSpeech && !pcmUttId) {
            pcmUttId = nextUtteranceId();
            activeUtteranceIdRef.current = pcmUttId;
            pcmUploadedBytes = Math.max(
              pcmUploadedBytes,
              Math.max(1024, Math.round(((now - pcmSpeechStartedAt) / 1000) * STREAM_PCM_SAMPLE_RATE * 2))
            );

            const activeVoiceLang =
              languageRef.current === 'Auto'
                ? detectedLanguageRef.current
                : languageRef.current;
            const preferredVoiceId =
              clonedVoiceRef.current?.voice_id ||
              (languageRef.current === 'Auto'
                ? ''
                : activeCallVoiceIdRef.current ||
                  piperVoiceSelectionByLangRef.current[activeVoiceLang] ||
                  DEFAULT_MALE_SARVAM_VOICE_BY_LANG[activeVoiceLang] ||
                  'kavitha_te_conversation');

            voiceWsClient.sendJson({
              type: 'audio_start',
              utterance_id: pcmUttId,
              language: languageRef.current,
              voice_id: preferredVoiceId || undefined,
              mime_type: 'audio/pcm',
              sample_rate: STREAM_PCM_SAMPLE_RATE,
              speech_detected: true,
              stream: true,
            });
            assistantStateRef.current = VOICE_STATES.USER_SPEAKING;
            setAssistantState(VOICE_STATES.USER_SPEAKING);
          }
        } else {
          pcmOnsetStartedAt = 0;
        }

        if (pcmHadSpeech && !aiActive && pcmUttId) {
          const silenceElapsed = now - pcmLastSpeechAt;
          const utteranceElapsed = now - pcmSpeechStartedAt;
          if (
            !backchannelSentForUtt &&
            utteranceElapsed >= BACKCHANNEL_MIN_SPEECH_MS &&
            silenceElapsed >= 180 &&
            silenceElapsed <= 360 &&
            voiceWsClient.status === 'connected'
          ) {
            backchannelSentForUtt = true;
            voiceWsClient.sendJson({
              type: 'customer_long_turn_pause',
              utterance_id: pcmUttId,
              speech_elapsed_ms: Math.round(utteranceElapsed),
            });
          }
          const partialSnap = (latestSttPartialRef.current || '').trim();
          const looksIncomplete = isIncompleteUtteranceTranscript(partialSnap, utteranceElapsed);
          const adaptiveHangover = looksIncomplete
            ? INCOMPLETE_SILENCE_HANGOVER_MS
            : utteranceElapsed >= LONG_SPEECH_MIN_MS
            ? SILENCE_HANGOVER_MS
            : SHORT_SPEECH_HANGOVER_MS;
          if (silenceElapsed >= adaptiveHangover || utteranceElapsed >= MAX_UTTERANCE_MS) {
            finalizePcmUtterance(silenceElapsed);
          }
        } else if (pcmHadSpeech && aiActive && now - pcmLastSpeechAt > BARGE_IN_MAX_DIP_MS) {
          // Brief ack (< 400ms) while AI spoke — reset onset cleanly without cancelling AI
          pcmHadSpeech = false;
          pcmSpeechStartedAt = 0;
          pcmUploadedBytes = 0;
        }
      }, 40);

      return () => {
        cancelled = true;
        if (vadTimer) {
          clearInterval(vadTimer);
          vadTimer = null;
        }
        if (pcmProcessor) {
          try {
            pcmProcessor.onaudioprocess = null;
            analyser.disconnect(pcmProcessor);
            pcmProcessor.disconnect();
          } catch {
            // Ignore cleanup errors
          }
          pcmProcessor = null;
        }
        if (pcmMuteGain) {
          try {
            pcmMuteGain.disconnect();
          } catch {
            // Ignore cleanup errors
          }
          pcmMuteGain = null;
        }
      };
    }

    const startUtteranceCycle = () => {
      if (cancelled || !mediaStreamRef.current || voiceWsClient.status !== 'connected') {
        return;
      }

      const preferredMime = getPreferredAudioMimeType();
      let recorder;
      try {
        recorder = new MediaRecorder(
          mediaStreamRef.current,
          preferredMime ? { mimeType: preferredMime } : undefined
        );
      } catch (err) {
        setErrorMessage(err?.message || 'Unable to initialize MediaRecorder audio capture.');
        setAssistantState(VOICE_STATES.ERROR);
        return;
      }

      activeRecorder = recorder;
      mediaRecorderRef.current = recorder;
      stoppingForUpload = false;

      let initHeaderChunk = null;
      let preRollChunk = null;
      let hasStreamedStart = false;
      let streamUttId = '';
      let uploadedBytes = 0;
      let chunkChain = Promise.resolve();
      let discardThisRecording = false;
      let rollingRestart = false;
      let hadSpeech = false;
      let onsetStartedAt = 0;
      const startedAt = Date.now();
      let speechStartedAt = 0;
      let lastSpeechAt = 0;

      const enqueueChunkUpload = (blob, targetUttId) => {
        if (!blob || blob.size === 0 || !targetUttId) return;
        chunkChain = chunkChain
          .then(async () => {
            if (cancelled || cancelledUtterancesRef.current.has(targetUttId)) {
              return;
            }
            const buf = await blob.arrayBuffer();
            if (cancelled || cancelledUtterancesRef.current.has(targetUttId)) {
              return;
            }
            if (voiceWsClient.sendAudioChunk(buf)) {
              uploadedBytes += buf.byteLength;
            }
          })
          .catch(() => {});
      };

      recorder.ondataavailable = (event) => {
        if (!event.data || event.data.size === 0) return;
        if (!initHeaderChunk) {
          initHeaderChunk = event.data;
          if (hasStreamedStart && streamUttId) {
            enqueueChunkUpload(initHeaderChunk, streamUttId);
          }
          return;
        }
        if (!hasStreamedStart) {
          preRollChunk = event.data;
          return;
        }
        enqueueChunkUpload(event.data, streamUttId);
      };

      recorder.onerror = () => {
        if (vadTimer) {
          clearInterval(vadTimer);
          vadTimer = null;
        }
        if (!cancelled) {
          setErrorMessage('Microphone recording error occurred. Please check your audio device.');
        }
      };

      recorder.onstop = async () => {
        if (vadTimer) {
          clearInterval(vadTimer);
          vadTimer = null;
        }
        if (mediaRecorderRef.current === recorder) {
          mediaRecorderRef.current = null;
        }

        if (rollingRestart && !cancelled && isSessionActiveRef.current && !isMutedRef.current) {
          startUtteranceCycle();
          return;
        }

        if (discardThisRecording || (!stoppingForUpload && cancelled)) {
          return;
        }

        await chunkChain;

        if (
          !isSessionActiveRef.current ||
          isMutedRef.current ||
          !streamUttId ||
          cancelledUtterancesRef.current.has(streamUttId) ||
          submittedUtterancesRef.current.has(streamUttId)
        ) {
          return;
        }

        if (uploadedBytes < MIN_UPLOAD_AUDIO_BYTES) {
          if (isSessionActiveRef.current && !cancelled) {
            setAssistantState(VOICE_STATES.LISTENING);
            startUtteranceCycle();
          }
          return;
        }

        if (voiceWsClient.status !== 'connected') {
          setErrorMessage('WebSocket disconnected before utterance finished streaming.');
          return;
        }

        submittedUtterancesRef.current.add(streamUttId);
        if (submittedUtterancesRef.current.size > 200) {
          const oldest = submittedUtterancesRef.current.values().next().value;
          submittedUtterancesRef.current.delete(oldest);
        }

        const activeVoiceLang =
          languageRef.current === 'Auto'
            ? detectedLanguageRef.current
            : languageRef.current;
        const preferredVoiceId =
          clonedVoiceRef.current?.voice_id ||
          activeCallVoiceIdRef.current ||
          piperVoiceSelectionByLangRef.current[activeVoiceLang] ||
          DEFAULT_MALE_SARVAM_VOICE_BY_LANG[activeVoiceLang] ||
          'kavitha_te_conversation';

        setErrorMessage('');
        setProcessingSubphase('transcribing');
        setAssistantState(VOICE_STATES.PROCESSING);

        turnTimingRef.current = {
          utteranceId: streamUttId,
          speechEndAt: performance.now(),
          sttFinalAt: null,
          ragReadyAt: null,
          llmFirstTokenAt: null,
          firstTtsByteAt: null,
          firstPlaybackAt: null,
        };

        voiceWsClient.sendJson({
          type: 'audio_end',
          utterance_id: streamUttId,
          language: languageRef.current,
          voice_id: preferredVoiceId || undefined,
          stream: true,
        });
      };

      try {
        recorder.start(100);
      } catch (err) {
        setErrorMessage(err?.message || 'Unable to start microphone recording.');
        setAssistantState(VOICE_STATES.ERROR);
        return;
      }

      vadTimer = setInterval(() => {
        if (cancelled || recorder.state !== 'recording') {
          return;
        }
        const curState = assistantStateRef.current;
        if (
          curState !== VOICE_STATES.LISTENING &&
          curState !== VOICE_STATES.USER_SPEAKING
        ) {
          onsetStartedAt = 0;
          return;
        }

        const now = Date.now();
        let micSig = { voiceBandAvg: 0, rms: 0, speechBandRatio: 1 };

        if (analyserRef.current && freqData && !isMutedRef.current) {
          micSig = analyzeMicSpeech(analyserRef.current, freqData, timeData);
        }

        const speechGate = Math.max(
          VAD_SPEECH_THRESHOLD,
          ambientNoiseFloorRef.current * 1.7
        );
        const isSpeechNow =
          micSig.voiceBandAvg > speechGate && micSig.rms >= VAD_MIN_RMS;

        if (isSpeechNow) {
          if (!onsetStartedAt) {
            onsetStartedAt = now;
          }
          lastSpeechAt = now;
          if (!hadSpeech && now - onsetStartedAt >= VAD_ONSET_MIN_MS) {
            hadSpeech = true;
            speechStartedAt = onsetStartedAt;
            streamUttId = nextUtteranceId();
            activeUtteranceIdRef.current = streamUttId;
            hasStreamedStart = true;

            const activeVoiceLang =
              languageRef.current === 'Auto'
                ? detectedLanguageRef.current
                : languageRef.current;
            const preferredVoiceId =
              clonedVoiceRef.current?.voice_id ||
              (languageRef.current === 'Auto'
                ? ''
                : activeCallVoiceIdRef.current ||
                  piperVoiceSelectionByLangRef.current[activeVoiceLang] ||
                  DEFAULT_MALE_SARVAM_VOICE_BY_LANG[activeVoiceLang] ||
                  'kavitha_te_conversation');

            voiceWsClient.sendJson({
              type: 'audio_start',
              utterance_id: streamUttId,
              language: languageRef.current,
              voice_id: preferredVoiceId || undefined,
              mime_type: recorder.mimeType || preferredMime || 'audio/webm',
              speech_detected: true,
              stream: true,
            });
            setAssistantState(VOICE_STATES.USER_SPEAKING);

            if (initHeaderChunk) {
              enqueueChunkUpload(initHeaderChunk, streamUttId);
            }
            if (preRollChunk) {
              enqueueChunkUpload(preRollChunk, streamUttId);
              preRollChunk = null;
            }
          }
        } else {
          onsetStartedAt = 0;
        }

        if (hadSpeech) {
          const silenceElapsed = now - lastSpeechAt;
          const utteranceElapsed = now - speechStartedAt;
          const partialSnap = (latestSttPartialRef.current || '').trim();
          const looksIncomplete = isIncompleteUtteranceTranscript(partialSnap, utteranceElapsed);
          const adaptiveHangover = looksIncomplete
            ? INCOMPLETE_SILENCE_HANGOVER_MS
            : utteranceElapsed >= LONG_SPEECH_MIN_MS
            ? SILENCE_HANGOVER_MS
            : SHORT_SPEECH_HANGOVER_MS;
          if (silenceElapsed >= adaptiveHangover || utteranceElapsed >= MAX_UTTERANCE_MS) {
            stoppingForUpload = true;
            discardThisRecording = false;
            clearInterval(vadTimer);
            vadTimer = null;
            try {
              recorder.stop();
            } catch {
              // Ignore
            }
          }
        } else if (now - startedAt >= IDLE_ROLLOVER_MS) {
          discardThisRecording = true;
          rollingRestart = true;
          clearInterval(vadTimer);
          vadTimer = null;
          try {
            recorder.stop();
          } catch {
            // Ignore
          }
        }
      }, 50);
    };

    startUtteranceCycle();

    return () => {
      cancelled = true;
      if (vadTimer) {
        clearInterval(vadTimer);
        vadTimer = null;
      }
      if (activeRecorder && activeRecorder.state !== 'inactive' && !stoppingForUpload) {
        try {
          activeRecorder.onstop = null;
          activeRecorder.ondataavailable = null;
          activeRecorder.stop();
        } catch {
          // Ignore
        }
      }
      if (mediaRecorderRef.current === activeRecorder) {
        mediaRecorderRef.current = null;
      }
    };
  }, [backendOnline, isOnline, isSessionActive, isMuted, isCapturePhase, wsStatus, nextUtteranceId]);

  const startConversation = useCallback(
    async ({ resumeConversationId = null, preferredLanguage = null, callDirection = 'inbound' } = {}) => {
      setErrorMessage('');
      setEndedCallInfo(null);
      setCallPhase('connecting');
      setAssistantState(VOICE_STATES.CONNECTING);
      piperAdapterRef.current?.unlockAudio?.();

      if (typeof navigator !== 'undefined' && !navigator.onLine) {
        setIsOnline(false);
        setCallPhase('pre_call');
        setAssistantState(VOICE_STATES.ERROR);
        setErrorMessage('You are offline. Check your connection to start a live AI session.');
        return;
      }

      if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
        setMicPermission('unsupported');
        setCallPhase('pre_call');
        setAssistantState(VOICE_STATES.ERROR);
        setErrorMessage(
          'Browser microphone capture is not supported in this browser or context (requires HTTPS or localhost).'
        );
        return;
      }

      const targetLanguage =
        preferredLanguage && LANGUAGE_CONFIG[preferredLanguage]
          ? preferredLanguage
          : languageRef.current;
      if (targetLanguage !== languageRef.current) {
        setLanguage(targetLanguage);
        languageRef.current = targetLanguage;
        if (targetLanguage !== 'Auto') {
          setDetectedLanguage(targetLanguage);
          detectedLanguageRef.current = targetLanguage;
        }
      }

      try {
        if (backendOnline) {
          if (!statusLoadedRef.current) {
            ensureVoiceStatusLoaded().catch(() => {});
          }
          const effectiveVoiceLang =
            targetLanguage === 'Auto' ? detectedLanguageRef.current : targetLanguage;
          const fallbackDefaultVoice =
            ttsProviderRef.current === 'cartesia'
              ? DEFAULT_CARTESIA_VOICE_ID
              : DEFAULT_MALE_SARVAM_VOICE_BY_LANG[effectiveVoiceLang] ||
                'kavitha_te_conversation';
          const activeVoiceId =
            clonedVoiceRef.current?.voice_id ||
            (targetLanguage === 'Auto'
              ? piperVoiceSelectionByLangRef.current.Telugu || fallbackDefaultVoice
              : piperVoiceSelectionByLangRef.current[effectiveVoiceLang] || fallbackDefaultVoice);
          activeCallVoiceIdRef.current = activeVoiceId;
          const browserOutputSampleRate =
            Number(piperAdapterRef.current?.getOutputSampleRate?.() || 0) || undefined;
          voiceWsClient.connect(
            {
              language: targetLanguage,
              tts_provider: clonedVoiceRef.current?.voice_id
                ? 'sarvam'
                : ttsProviderRef.current,
              voice_id: activeVoiceId,
              output_sample_rate: browserOutputSampleRate,
              conversation_id: resumeConversationId || undefined,
              call_direction: callDirection || 'inbound',
              stream: '1',
              greet: resumeConversationId ? '0' : '1',
            },
            { autoReconnect: true }
          );
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
            channelCount: 1,
          },
        });

        const [audioTrack] = stream.getAudioTracks();
        if (audioTrack?.applyConstraints) {
          await audioTrack
            .applyConstraints({
              echoCancellation: true,
              noiseSuppression: true,
              autoGainControl: true,
            })
            .catch(() => {});
        }
        const trackSettings = audioTrack?.getSettings?.() || {};
        setMicNoiseControl({
          echoCancellation:
            trackSettings.echoCancellation !== undefined
              ? Boolean(trackSettings.echoCancellation)
              : true,
          noiseSuppression:
            trackSettings.noiseSuppression !== undefined
              ? Boolean(trackSettings.noiseSuppression)
              : true,
          autoGainControl:
            trackSettings.autoGainControl !== undefined
              ? Boolean(trackSettings.autoGainControl)
              : true,
        });

        mediaStreamRef.current = stream;
        setMicPermission('granted');
        setIsMuted(false);
        setCallDuration(0);
        setIsSessionActive(true);
        isSessionActiveRef.current = true;
        if (ambienceEnabledRef.current && !isTtsMutedRef.current) {
          piperAdapterRef.current?.startAmbience?.({
            url: resolveBackendAssetUrl(ambienceConfigRef.current.url),
            volumeDb: ambienceConfigRef.current.volumeDb,
            enabled: true,
          });
        }
        if (!backendOnline) {
          setCallPhase('active');
          setAssistantState(VOICE_STATES.LISTENING);
        }

        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) {
          const ctx = new AudioCtx();
          const source = ctx.createMediaStreamSource(stream);
          const highpass = ctx.createBiquadFilter();
          highpass.type = 'highpass';
          highpass.frequency.value = 95;
          highpass.Q.value = 0.707;
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 256;
          analyser.smoothingTimeConstant = 0.5;
          source.connect(highpass);
          highpass.connect(analyser);
          audioContextRef.current = ctx;
          analyserRef.current = analyser;
        }
      } catch (err) {
        setIsSessionActive(false);
        setCallPhase('pre_call');
        setAssistantState(VOICE_STATES.ERROR);

        if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
          setMicPermission('denied');
          setErrorMessage(
            'Microphone permission was denied. Allow microphone access in browser settings and try again.'
          );
        } else if (err?.name === 'NotFoundError' || err?.name === 'DevicesNotFoundError') {
          setErrorMessage(
            'No microphone device was detected. Connect a microphone to capture voice.'
          );
        } else {
          setErrorMessage(
            err?.message || 'Unable to access the browser microphone.'
          );
        }
      }
    },
    [backendOnline, ensureVoiceStatusLoaded]
  );

  const endConversation = useCallback(() => {
    const finalDuration = callDurationRef.current;
    const convIdSnapshot = activeConversationIdRef.current;
    markUtteranceCancelled(activeUtteranceIdRef.current);
    activeUtteranceIdRef.current = null;
    stopMediaResources();
    if (wsStatus === 'connected') {
      voiceWsClient.sendJson({
        type: 'end_session',
        duration_seconds: finalDuration,
      });
      endDisconnectTimerRef.current = setTimeout(() => {
        endDisconnectTimerRef.current = null;
        if (voiceWsClient.status === 'connected') {
          voiceWsClient.disconnect();
        }
      }, 450);
    } else {
      voiceWsClient.disconnect();
    }
    setIsSessionActive(false);
    setIsMuted(false);
    setProcessingSubphase('');
    setErrorMessage('');
    setTtsNotice('');
    setCallPhase('ended');
    setAssistantState(VOICE_STATES.ENDED);
    setEndedCallInfo({
      durationSeconds: finalDuration,
      formattedDuration: formatDuration(finalDuration),
      summary: '',
      conversationId: convIdSnapshot,
    });
    setCallDuration(0);
    setActiveConversationId(null);
    setLastTranscript('');
    setLatencyMetrics(null);
  }, [markUtteranceCancelled, stopMediaResources, wsStatus]);

  const toggleMute = useCallback(() => {
    if (!mediaStreamRef.current) return;
    setIsMuted((prev) => {
      const nextMuted = !prev;
      mediaStreamRef.current.getAudioTracks().forEach((track) => {
        track.enabled = !nextMuted;
      });
      if (nextMuted && assistantStateRef.current === VOICE_STATES.USER_SPEAKING) {
        setAssistantState(VOICE_STATES.LISTENING);
      }
      return nextMuted;
    });
  }, []);

  const previewDemoState = useCallback((nextState) => {
    if (nextState === VOICE_STATES.ERROR) {
      setErrorMessage('Demo Error Preview: Simulated voice interface error state.');
      setAssistantState(VOICE_STATES.ERROR);
      return;
    }
    setErrorMessage('');
    setAssistantState(nextState);
  }, []);

  const silenceProbeSentRef = useRef(false);

  // If caller is silent for several seconds while listening, ask once: "హలో? వినపడుతుందా అండి?"
  useEffect(() => {
    if (
      !isSessionActive ||
      isMuted ||
      voiceActivityDetected ||
      assistantState !== VOICE_STATES.LISTENING ||
      ttsState !== 'idle' ||
      wsStatus !== 'connected'
    ) {
      if (assistantState === VOICE_STATES.USER_SPEAKING || voiceActivityDetected) {
        silenceProbeSentRef.current = false;
      }
      return undefined;
    }
    if (silenceProbeSentRef.current) return undefined;

    const timerId = window.setTimeout(() => {
      if (
        silenceProbeSentRef.current ||
        !isSessionActiveRef.current ||
        assistantStateRef.current !== VOICE_STATES.LISTENING
      ) {
        return;
      }
      silenceProbeSentRef.current = true;
      voiceWsClient.sendJson({ type: 'silence_probe' });
    }, 9500);

    return () => window.clearTimeout(timerId);
  }, [assistantState, isMuted, isSessionActive, ttsState, voiceActivityDetected, wsStatus]);

  const connectionLabel = !isOnline
    ? 'Offline — Network Disconnected'
    : wsStatus === 'connected'
    ? `WebSocket Live · ${
        llmMode === 'gemini'
          ? 'Gemini 2.5 Flash + Qdrant RAG'
          : 'Qdrant + PostgreSQL'
      }`
    : wsStatus === 'reconnecting'
    ? 'WebSocket Reconnecting...'
    : isSessionActive
    ? 'Browser Mic Active (Demo Mode)'
    : backendOnline
    ? 'FastAPI Ready — Click Mic or Start'
    : 'Demo Mode — Backend Offline';

  const voiceTargetLanguage =
    language === 'Auto' ? detectedLanguage : language;
  const activeVoices = ttsProvider === 'sarvam' ? sarvamVoices : browserVoices;
  const activeVoicePref =
    ttsProvider === 'sarvam'
      ? piperVoiceSelectionByLang[voiceTargetLanguage] || ''
      : browserVoiceSelectionByLang[voiceTargetLanguage] || '';
  const voiceSelectionInfo = selectVoiceForLanguage(
    activeVoices,
    voiceTargetLanguage,
    activeVoicePref
  );
  const voiceAvailability = countVoicesByLanguage(activeVoices);
  const ttsSupported =
    ttsProvider === 'sarvam'
      ? Boolean(piperAdapterRef.current?.isSupported() && backendOnline && sarvamReady)
      : Boolean(browserAdapterRef.current?.isSupported());

  return {
    assistantState,
    callPhase,
    endedCallInfo,
    processingSubphase,
    isSessionActive,
    isMuted,
    language,
    detectedLanguage,
    voiceTargetLanguage,
    volume,
    voiceActivityDetected,
    lastTranscript,
    latencyMetrics,
    isOnline,
    micPermission,
    errorMessage,
    callDuration,
    formattedDuration: formatDuration(callDuration),
    connectionLabel,
    wsStatus,
    activeConversationId,
    llmMode,
    audioLevels,
    aiAudioLevels,
    ttsProvider,
    sarvamReady,
    piperReady: sarvamReady,
    clonedVoice,
    micNoiseControl,
    ttsState,
    isTtsMuted,
    ambienceEnabled,
    ttsSupported,
    ttsNotice,
    availableVoices: activeVoices,
    selectedVoiceURI: voiceSelectionInfo.voiceURI,
    selectedCallVoiceId,
    activeSpeakerId: activeCallVoiceIdRef.current || selectedCallVoiceId,
    hasNativeVoiceForLanguage: voiceSelectionInfo.hasNativeLanguageVoice,
    voiceAvailability,
    lastSpokenReply,
    startConversation,
    endConversation,
    dismissEndedCall: () => {
      setEndedCallInfo(null);
      setCallPhase('pre_call');
      setAssistantState(VOICE_STATES.IDLE);
    },
    toggleMute,
    interruptSpeech,
    changeLanguage,
    changeTtsProvider,
    changeTestVoice,
    setVolume,
    sendTextToWebSocket,
    speakResponse,
    playTts,
    pauseTts,
    resumeTts,
    stopTts,
    toggleTtsMute,
    toggleAmbience,
    selectVoice,
    previewDemoState,
  };
}

export default useVoiceAssistant;
