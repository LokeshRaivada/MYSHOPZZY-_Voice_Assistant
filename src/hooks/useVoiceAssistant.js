import { useState, useEffect, useRef, useCallback } from 'react';
import { voiceWsClient } from '../services/websocket';
import { settingsApi, voiceApi } from '../services/api';
import {
  createTtsService,
  countVoicesByLanguage,
  selectVoiceForLanguage,
} from '../services/ttsAdapter';

const BAR_COUNT = 22;
const IDLE_BARS = Array.from({ length: BAR_COUNT }, (_, idx) =>
  6 + Math.round(Math.sin(idx * 0.6) * 2 + 2)
);
const VAD_SPEECH_THRESHOLD = 16;
const VAD_REQUIRED_SPEECH_FRAMES = 3;
const BARGE_IN_VAD_THRESHOLD = 40;
const BARGE_IN_REQUIRED_FRAMES = 12;
const BARGE_IN_ECHO_GUARD_MS = 450;
const SILENCE_HANGOVER_MS = 950;
const IDLE_ROLLOVER_MS = 8000;
const MAX_UTTERANCE_MS = 25000;
const MIN_UPLOAD_AUDIO_BYTES = 450;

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

export const LANGUAGE_CONFIG = {
  Auto: { label: 'Auto (Detect EN/TE/HI)', bcp47: 'auto' },
  English: { label: 'English', bcp47: 'en-IN' },
  Telugu: { label: 'Telugu (తెలుగు)', bcp47: 'te-IN' },
  Hindi: { label: 'Hindi (हिन्दी)', bcp47: 'hi-IN' },
};

export const VOICE_STATES = {
  IDLE: 'idle',
  LISTENING: 'listening',
  USER_SPEAKING: 'user_speaking',
  PROCESSING: 'processing',
  ASSISTANT_SPEAKING: 'assistant_speaking',
  INTERRUPTED: 'interrupted',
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
  const [processingSubphase, setProcessingSubphase] = useState(''); // '' | 'transcribing' | 'generating'
  const [isSessionActive, setIsSessionActive] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [language, setLanguage] = useState('English'); // 'Auto' | 'English' | 'Telugu' | 'Hindi'
  const [detectedLanguage, setDetectedLanguage] = useState('English'); // concrete language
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
  const [ttsProvider, setTtsProvider] = useState('browser'); // piper | browser
  const [piperReady, setPiperReady] = useState(false);
  const [piperVoices, setPiperVoices] = useState([]);
  const [ttsState, setTtsState] = useState('idle'); // idle | speaking | paused
  const [isTtsMuted, setIsTtsMuted] = useState(false);
  const [browserVoices, setBrowserVoices] = useState([]);
  const [browserVoiceSelectionByLang, setBrowserVoiceSelectionByLang] = useState({
    English: '',
    Telugu: '',
    Hindi: '',
  });
  const [piperVoiceSelectionByLang, setPiperVoiceSelectionByLang] = useState({
    English: '',
    Telugu: '',
    Hindi: '',
  });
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
  const ttsProviderRef = useRef('browser');
  const rafRef = useRef(null);
  const timerRef = useRef(null);
  const interruptedTimerRef = useRef(null);
  const bargeInFramesRef = useRef(0);
  const speakingStartedAtRef = useRef(0);
  const uttCounterRef = useRef(0);
  const activeUtteranceIdRef = useRef(null);
  const cancelledUtterancesRef = useRef(new Set());
  const submittedUtterancesRef = useRef(new Set());
  const streamingFallbackUsedRef = useRef(false);
  const callDurationRef = useRef(0);
  const isMutedRef = useRef(false);
  const isTtsMutedRef = useRef(false);
  const ttsStateRef = useRef('idle');
  const isSessionActiveRef = useRef(false);
  const assistantStateRef = useRef(VOICE_STATES.IDLE);
  const languageRef = useRef('English');
  const detectedLanguageRef = useRef('English');
  const volumeRef = useRef(0.9);
  const browserVoiceSelectionByLangRef = useRef(browserVoiceSelectionByLang);
  const piperVoiceSelectionByLangRef = useRef(piperVoiceSelectionByLang);
  const lastSpokenReplyRef = useRef(lastSpokenReply);

  callDurationRef.current = callDuration;
  isMutedRef.current = isMuted;
  isTtsMutedRef.current = isTtsMuted;
  ttsStateRef.current = ttsState;
  ttsProviderRef.current = ttsProvider;
  piperReadyRef.current = piperReady;
  piperVoicesRef.current = piperVoices;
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
    piperAdapterRef.current = createTtsService('piper', {
      apiSynthesizeFn: (text, lang, voiceId, signal) =>
        voiceApi.synthesizePiper(text, lang, voiceId, signal),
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

  // Load default language & local Piper neural TTS availability when backend is online
  useEffect(() => {
    if (!backendOnline) {
      setPiperReady(false);
      setPiperVoices([]);
      setTtsProvider('browser');
      return undefined;
    }
    let mounted = true;
    settingsApi
      .getSettings()
      .then((res) => {
        const savedLang = res.data?.settings?.language;
        if (mounted && savedLang && LANGUAGE_CONFIG[savedLang]) {
          setLanguage(savedLang);
          if (savedLang !== 'Auto') {
            setDetectedLanguage(savedLang);
          }
        }
      })
      .catch(() => {});

    voiceApi
      .getStatus()
      .then((res) => {
        if (!mounted) return;
        const ttsMeta = res.data?.tts;
        const ready = Boolean(ttsMeta?.piper_ready);
        const voices = (ttsMeta?.voices || []).map((v) => ({
          voiceURI: v.voice_id,
          voice_id: v.voice_id,
          name: v.name,
          language: v.language,
          lang: v.locale,
          localService: true,
        }));
        setPiperReady(ready);
        setPiperVoices(voices);
        if (ready && ttsMeta?.provider === 'piper') {
          setTtsProvider('piper');
          ttsProviderRef.current = 'piper';
        }
      })
      .catch(() => {});

    return () => {
      mounted = false;
    };
  }, [backendOnline]);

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
    bargeInFramesRef.current = 0;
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
      const cleanText = (text || '').trim();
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

      const usePiper =
        ttsProviderRef.current === 'piper' && backendOnline && piperReadyRef.current;

      if (usePiper && piperAdapterRef.current?.isSupported()) {
        const piperAdapter = piperAdapterRef.current;
        activeAdapterRef.current = piperAdapter;
        const preferredVoiceId = piperVoiceSelectionByLangRef.current[targetLang] || '';
        speakingStartedAtRef.current = Date.now();
        setTtsState('speaking');
        setAssistantState(VOICE_STATES.ASSISTANT_SPEAKING);

        const started = await piperAdapter.speak(cleanText, {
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
            bargeInFramesRef.current = 0;
            if (assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
              setAssistantState(
                isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
              );
            }
          },
          onError: (piperErr) => {
            const notice = `Piper TTS unavailable (${piperErr}); falling back to Browser SpeechSynthesis.`;
            setTtsNotice(notice);
            speakWithBrowserFallback(cleanText, targetLang, notice);
          },
        });
        return started;
      }

      return speakWithBrowserFallback(cleanText, targetLang);
    },
    [backendOnline, speakWithBrowserFallback, stopTtsPlayback]
  );

  const interruptSpeech = useCallback(
    (reason = 'manual') => {
      const prevId = activeUtteranceIdRef.current;
      markUtteranceCancelled(prevId);
      activeUtteranceIdRef.current = null;
      stopTtsPlayback();
      setProcessingSubphase('');
      onAiStreamCancel?.(prevId);

      if (voiceWsClient.status === 'connected') {
        voiceWsClient.sendJson({
          type: 'interrupt',
          utterance_id: prevId || undefined,
          reason,
        });
      }

      if (interruptedTimerRef.current) {
        clearTimeout(interruptedTimerRef.current);
        interruptedTimerRef.current = null;
      }

      setTtsNotice('Speech interrupted — ready for your question.');
      setAssistantState(VOICE_STATES.INTERRUPTED);

      interruptedTimerRef.current = setTimeout(() => {
        interruptedTimerRef.current = null;
        if (assistantStateRef.current === VOICE_STATES.INTERRUPTED) {
          setAssistantState(
            isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
          );
        }
      }, 180);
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
      if (convId) {
        voiceWsClient.updateParams({ conversation_id: convId });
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
      setErrorMessage('');
      if (payload.language && payload.language !== 'Auto') {
        setDetectedLanguage(payload.language);
      }
      if (payload.text) {
        setLastTranscript(payload.text);
        onUserTranscript?.(payload.text, payload);
      }
    });

    const unsubStreamStart = voiceWsClient.on('ai_stream_start', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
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
              setTtsState('speaking');
              setAssistantState(VOICE_STATES.ASSISTANT_SPEAKING);
            },
            onEnd: () => {
              setTtsState('idle');
              bargeInFramesRef.current = 0;
              if (assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
                setAssistantState(
                  isSessionActiveRef.current
                    ? VOICE_STATES.LISTENING
                    : VOICE_STATES.IDLE
                );
              }
            },
            onError: (errMsg) => {
              setTtsState('idle');
              streamingFallbackUsedRef.current = true;
              setTtsNotice(errMsg || 'Piper stream playback failed; using fallback.');
            },
          });
        }
      }
    });

    const unsubStreamDelta = voiceWsClient.on('ai_text_delta', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      if (payload.delta) {
        onAiStreamDelta?.(payload.delta, payload);
      }
    });

    const unsubTtsChunk = voiceWsClient.on('tts_audio_chunk', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      if (isTtsMutedRef.current) return;
      setTtsState('speaking');
      setAssistantState(VOICE_STATES.ASSISTANT_SPEAKING);
      piperAdapterRef.current?.enqueueChunk({
        utteranceId: payload.utterance_id,
        audioBase64: payload.audio_base64,
        mediaType: payload.media_type,
        voiceId: payload.voice_id,
      });
    });

    const unsubTtsFallback = voiceWsClient.on('tts_fallback', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      streamingFallbackUsedRef.current = true;
      piperAdapterRef.current?.stop();
      setTtsState('idle');
      setTtsNotice(
        `Piper TTS fallback (${payload.reason || 'unavailable'}) — switching to Browser SpeechSynthesis.`
      );
    });

    const unsubTtsEnd = voiceWsClient.on('tts_stream_end', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      piperAdapterRef.current?.finishStream(payload.utterance_id);
    });

    const unsubAi = voiceWsClient.on('ai_response', (payload) => {
      if (isStaleOrCancelled(payload.utterance_id)) return;
      setProcessingSubphase('');
      if (payload.mode) setLlmMode(payload.mode);
      if (payload.language && payload.language !== 'Auto') {
        setDetectedLanguage(payload.language);
      }
      if (payload.metrics) {
        setLatencyMetrics(payload.metrics);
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

    const unsubErr = voiceWsClient.on('error', (payload) => {
      if (payload.utterance_id && cancelledUtterancesRef.current.has(payload.utterance_id)) {
        return;
      }
      setProcessingSubphase('');
      if (payload.message) {
        setErrorMessage(payload.message);
      }
      if (
        payload.recoverable ||
        payload.code === 'EMPTY_AUDIO' ||
        payload.code === 'EMPTY_QUERY' ||
        payload.code === 'EMPTY_SPEECH' ||
        payload.code === 'AUDIO_TOO_SHORT'
      ) {
        setAssistantState(
          isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
        );
      } else {
        setAssistantState(VOICE_STATES.ERROR);
      }
    });

    const unsubEnd = voiceWsClient.on('session_ended', (payload) => {
      setActiveConversationId(null);
      onSessionEnded?.(payload);
    });

    return () => {
      unsubStatus();
      unsubStart();
      unsubLang();
      unsubTranscription();
      unsubStreamStart();
      unsubStreamDelta();
      unsubTtsChunk();
      unsubTtsFallback();
      unsubTtsEnd();
      unsubAi();
      unsubErr();
      unsubEnd();
    };
  }, [
    isStaleOrCancelled,
    onAiMessage,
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

  // Real-time waveform + Voice Activity Detection + instant barge-in (speaking & processing)
  useEffect(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }

    if (
      assistantState === VOICE_STATES.IDLE ||
      assistantState === VOICE_STATES.ERROR
    ) {
      setAudioLevels(IDLE_BARS);
      setVoiceActivityDetected(false);
      return undefined;
    }

    if (
      (assistantState === VOICE_STATES.LISTENING ||
        assistantState === VOICE_STATES.USER_SPEAKING) &&
      isMuted
    ) {
      setAudioLevels(Array(BAR_COUNT).fill(6));
      setVoiceActivityDetected(false);
      return undefined;
    }

    let phase = 0;
    const dataArray = analyserRef.current
      ? new Uint8Array(analyserRef.current.frequencyBinCount)
      : null;

    const tick = () => {
      phase += 0.14;

      if (
        (assistantState === VOICE_STATES.LISTENING ||
          assistantState === VOICE_STATES.USER_SPEAKING) &&
        analyserRef.current &&
        dataArray &&
        !isMuted
      ) {
        analyserRef.current.getByteFrequencyData(dataArray);
        const step = Math.max(1, Math.floor(dataArray.length / BAR_COUNT));
        let sum = 0;
        const nextBars = Array.from({ length: BAR_COUNT }, (_, i) => {
          const raw = dataArray[i * step] || 0;
          sum += raw;
          return Math.max(6, Math.min(40, Math.round((raw / 255) * 38) + 6));
        });
        const avgRaw = sum / BAR_COUNT;
        setVoiceActivityDetected(avgRaw > VAD_SPEECH_THRESHOLD);
        setAudioLevels(nextBars);
      } else if (assistantState === VOICE_STATES.ASSISTANT_SPEAKING) {
        // Barge-in monitoring ONLY while Assistant is actively speaking (never interrupt PROCESSING on ambient mic noise)
        const echoGuardPassed =
          Date.now() - speakingStartedAtRef.current > BARGE_IN_ECHO_GUARD_MS;

        if (
          isSessionActiveRef.current &&
          !isMutedRef.current &&
          analyserRef.current &&
          dataArray &&
          echoGuardPassed
        ) {
          analyserRef.current.getByteFrequencyData(dataArray);
          const step = Math.max(1, Math.floor(dataArray.length / BAR_COUNT));
          let sum = 0;
          for (let i = 0; i < BAR_COUNT; i += 1) {
            sum += dataArray[i * step] || 0;
          }
          const avgRaw = sum / BAR_COUNT;
          if (avgRaw > BARGE_IN_VAD_THRESHOLD) {
            bargeInFramesRef.current += 1;
            if (bargeInFramesRef.current >= BARGE_IN_REQUIRED_FRAMES) {
              bargeInFramesRef.current = 0;
              setVoiceActivityDetected(true);
              interruptSpeech('barge_in');
              return;
            }
          } else {
            bargeInFramesRef.current = 0;
          }
        }

        setVoiceActivityDetected(false);
        const nextBars = Array.from({ length: BAR_COUNT }, (_, i) => {
          if (ttsStateRef.current === 'paused') return 8;
          const wave =
            Math.abs(Math.sin(phase + i * 0.45)) * 26 +
            Math.cos(phase * 1.4 - i * 0.3) * 6;
          return Math.max(8, Math.min(40, Math.round(wave + 10)));
        });
        setAudioLevels(nextBars);
      } else if (assistantState === VOICE_STATES.PROCESSING) {
        bargeInFramesRef.current = 0;
        setVoiceActivityDetected(false);
        const nextBars = Array.from({ length: BAR_COUNT }, (_, i) =>
          Math.max(6, Math.round(Math.sin(phase * 1.3 + i * 0.5) * 7 + 14))
        );
        setAudioLevels(nextBars);
      } else if (assistantState === VOICE_STATES.INTERRUPTED) {
        setVoiceActivityDetected(false);
        setAudioLevels(Array(BAR_COUNT).fill(10));
      } else {
        setVoiceActivityDetected(false);
        const nextBars = Array.from({ length: BAR_COUNT }, (_, i) =>
          Math.max(6, Math.round(10 + Math.sin(phase + i * 0.5) * 4))
        );
        setAudioLevels(nextBars);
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
    (text) => {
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
      const voiceLang =
        languageRef.current === 'Auto'
          ? detectedLanguageRef.current
          : languageRef.current;
      const preferredVoiceId = piperVoiceSelectionByLangRef.current[voiceLang] || '';
      return voiceWsClient.sendJson({
        type: 'user_message',
        utterance_id: uttId,
        text: clean,
        language: languageRef.current,
        voice_id: preferredVoiceId || undefined,
        stream: true,
      });
    },
    [nextUtteranceId, stopTtsPlayback]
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
    voiceWsClient.updateParams({ language: nextLang });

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
      }
      return nextMuted;
    });
  }, [stopTtsPlayback]);

  const selectVoice = useCallback((voiceURI) => {
    const activeLang =
      languageRef.current === 'Auto'
        ? detectedLanguageRef.current
        : languageRef.current;
    if (ttsProviderRef.current === 'piper') {
      setPiperVoiceSelectionByLang((prev) => ({
        ...prev,
        [activeLang]: voiceURI,
      }));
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
      const normalized = nextProvider === 'piper' ? 'piper' : 'browser';
      stopTtsPlayback();
      if (assistantStateRef.current === VOICE_STATES.ASSISTANT_SPEAKING) {
        setAssistantState(
          isSessionActiveRef.current ? VOICE_STATES.LISTENING : VOICE_STATES.IDLE
        );
      }

      if (normalized === 'piper' && (!backendOnline || !piperReadyRef.current)) {
        setTtsProvider('browser');
        ttsProviderRef.current = 'browser';
        setTtsNotice(
          backendOnline
            ? 'Local Piper models are not ready on the backend; keeping Browser SpeechSynthesis.'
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

  // Use a single capture phase boolean so LISTENING -> USER_SPEAKING keeps MediaRecorder intact
  const isCapturePhase =
    assistantState === VOICE_STATES.LISTENING ||
    assistantState === VOICE_STATES.USER_SPEAKING;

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

    if (typeof MediaRecorder === 'undefined') {
      setErrorMessage(
        'MediaRecorder audio capture is not supported in this browser. You can still type questions below.'
      );
      return undefined;
    }

    let cancelled = false;
    let activeRecorder = null;
    let vadTimer = null;
    let stoppingForUpload = false;
    const freqData = analyserRef.current
      ? new Uint8Array(analyserRef.current.frequencyBinCount)
      : null;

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
      let speechFrames = 0;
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
          piperVoiceSelectionByLangRef.current[activeVoiceLang] || '';

        setErrorMessage('');
        setProcessingSubphase('transcribing');
        setAssistantState(VOICE_STATES.PROCESSING);

        voiceWsClient.sendJson({
          type: 'audio_end',
          utterance_id: streamUttId,
          language: languageRef.current,
          voice_id: preferredVoiceId || undefined,
          stream: true,
        });
      };

      try {
        recorder.start(250);
      } catch (err) {
        setErrorMessage(err?.message || 'Unable to start microphone recording.');
        setAssistantState(VOICE_STATES.ERROR);
        return;
      }

      vadTimer = setInterval(() => {
        if (cancelled || recorder.state !== 'recording') {
          return;
        }

        const now = Date.now();
        let avgRaw = 0;

        if (analyserRef.current && freqData && !isMutedRef.current) {
          analyserRef.current.getByteFrequencyData(freqData);
          const step = Math.max(1, Math.floor(freqData.length / BAR_COUNT));
          let sum = 0;
          for (let i = 0; i < BAR_COUNT; i += 1) {
            sum += freqData[i * step] || 0;
          }
          avgRaw = sum / BAR_COUNT;
        }

        if (avgRaw > VAD_SPEECH_THRESHOLD) {
          speechFrames += 1;
          lastSpeechAt = now;
          if (!hadSpeech && speechFrames >= VAD_REQUIRED_SPEECH_FRAMES) {
            hadSpeech = true;
            speechStartedAt = now;
            streamUttId = nextUtteranceId();
            activeUtteranceIdRef.current = streamUttId;
            hasStreamedStart = true;

            const activeVoiceLang =
              languageRef.current === 'Auto'
                ? detectedLanguageRef.current
                : languageRef.current;
            const preferredVoiceId =
              piperVoiceSelectionByLangRef.current[activeVoiceLang] || '';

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
          speechFrames = 0;
        }

        if (hadSpeech) {
          const silenceElapsed = now - lastSpeechAt;
          const utteranceElapsed = now - speechStartedAt;
          if (silenceElapsed >= SILENCE_HANGOVER_MS || utteranceElapsed >= MAX_UTTERANCE_MS) {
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
      }, 80);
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
    async ({ resumeConversationId = null, preferredLanguage = null } = {}) => {
      setErrorMessage('');

      if (typeof navigator !== 'undefined' && !navigator.onLine) {
        setIsOnline(false);
        setAssistantState(VOICE_STATES.ERROR);
        setErrorMessage('You are offline. Check your connection to start a live AI session.');
        return;
      }

      if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
        setMicPermission('unsupported');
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
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });

        mediaStreamRef.current = stream;
        setMicPermission('granted');
        setIsMuted(false);
        setCallDuration(0);
        setIsSessionActive(true);
        setAssistantState(VOICE_STATES.LISTENING);

        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) {
          const ctx = new AudioCtx();
          const source = ctx.createMediaStreamSource(stream);
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 128;
          source.connect(analyser);
          audioContextRef.current = ctx;
          analyserRef.current = analyser;
        }

        if (backendOnline) {
          const effectiveVoiceLang =
            targetLanguage === 'Auto' ? detectedLanguageRef.current : targetLanguage;
          const activeVoiceId =
            ttsProviderRef.current === 'piper'
              ? piperVoiceSelectionByLangRef.current[effectiveVoiceLang] || undefined
              : undefined;
          voiceWsClient.connect(
            {
              language: targetLanguage,
              tts_provider: ttsProviderRef.current,
              voice_id: activeVoiceId,
              conversation_id: resumeConversationId || undefined,
              stream: '1',
            },
            { autoReconnect: true }
          );
        }
      } catch (err) {
        setIsSessionActive(false);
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
    [backendOnline]
  );

  const endConversation = useCallback(() => {
    markUtteranceCancelled(activeUtteranceIdRef.current);
    activeUtteranceIdRef.current = null;
    if (wsStatus === 'connected') {
      voiceWsClient.sendJson({
        type: 'end_session',
        duration_seconds: callDurationRef.current,
      });
    }
    voiceWsClient.disconnect();
    stopMediaResources();
    setIsSessionActive(false);
    setIsMuted(false);
    setProcessingSubphase('');
    setErrorMessage('');
    setTtsNotice('');
    setAssistantState(VOICE_STATES.IDLE);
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

  const connectionLabel = !isOnline
    ? 'Offline — Network Disconnected'
    : wsStatus === 'connected'
    ? `WebSocket Live · ${
        llmMode === 'ollama'
          ? 'Ollama qwen2.5:3b + RAG'
          : llmMode === 'gemini'
          ? 'Gemini + RAG'
          : 'RAG + PostgreSQL'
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
  const activeVoices = ttsProvider === 'piper' ? piperVoices : browserVoices;
  const activeVoicePref =
    ttsProvider === 'piper'
      ? piperVoiceSelectionByLang[voiceTargetLanguage] || ''
      : browserVoiceSelectionByLang[voiceTargetLanguage] || '';
  const voiceSelectionInfo = selectVoiceForLanguage(
    activeVoices,
    voiceTargetLanguage,
    activeVoicePref
  );
  const voiceAvailability = countVoicesByLanguage(activeVoices);
  const ttsSupported =
    ttsProvider === 'piper'
      ? Boolean(piperAdapterRef.current?.isSupported() && backendOnline && piperReady)
      : Boolean(browserAdapterRef.current?.isSupported());

  return {
    assistantState,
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
    ttsProvider,
    piperReady,
    ttsState,
    isTtsMuted,
    ttsSupported,
    ttsNotice,
    availableVoices: activeVoices,
    selectedVoiceURI: voiceSelectionInfo.voiceURI,
    hasNativeVoiceForLanguage: voiceSelectionInfo.hasNativeLanguageVoice,
    voiceAvailability,
    lastSpokenReply,
    startConversation,
    endConversation,
    toggleMute,
    interruptSpeech,
    changeLanguage,
    changeTtsProvider,
    setVolume,
    sendTextToWebSocket,
    speakResponse,
    playTts,
    pauseTts,
    resumeTts,
    stopTts,
    toggleTtsMute,
    selectVoice,
    previewDemoState,
  };
}

export default useVoiceAssistant;
