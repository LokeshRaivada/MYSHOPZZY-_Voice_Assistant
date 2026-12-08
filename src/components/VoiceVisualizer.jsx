import React from 'react';
import {
  Mic,
  MicOff,
  Radio,
  Volume2,
  Loader2,
  AlertTriangle,
  Wifi,
  ShieldAlert,
  ShieldCheck,
  Activity,
  Globe,
} from 'lucide-react';

const STATE_CONFIG = {
  idle: {
    label: 'Ready',
    desc: 'Click the microphone button or Start Conversation to begin.',
  },
  listening: {
    label: 'Listening',
    desc: 'Speak naturally — voice activity is detected automatically.',
  },
  user_speaking: {
    label: 'Listening to you',
    desc: 'Capturing your voice in real time.',
  },
  processing: {
    label: 'Thinking',
    desc: 'Understanding your question and preparing an answer.',
  },
  assistant_speaking: {
    label: 'Speaking',
    desc: 'Playing AI response. Speak anytime or click Interrupt to stop.',
  },
  interrupted: {
    label: 'Interrupted',
    desc: 'Playback stopped — ready for your new question.',
  },
  error: {
    label: 'Attention Required',
    desc: 'Check the microphone or connection notice below.',
  },
};

export function VoiceVisualizer({
  assistantState,
  processingSubphase = '',
  isSessionActive,
  isMuted,
  micPermission,
  formattedDuration,
  connectionLabel,
  audioLevels,
  errorMessage,
  ttsState = 'idle',
  ttsNotice = '',
  voiceActivityDetected,
  language,
  detectedLanguage,
  latencyMetrics = null,
  onOrbAction,
}) {
  let currentMeta = STATE_CONFIG[assistantState] || STATE_CONFIG.idle;
  if (assistantState === 'processing' && processingSubphase === 'transcribing') {
    currentMeta = {
      label: 'Transcribing',
      desc: 'Converting your speech into text.',
    };
  }

  const friendlyConnection = connectionLabel
    ?.replace('FastAPI Ready — Click Mic or Start', 'Voice Assistant Ready')
    ?.replace('WebSocket Live · Ollama qwen2.5:3b + RAG', 'Live Voice Active')
    ?.replace('WebSocket Live · Gemini + RAG', 'Live Voice Active')
    ?.replace('WebSocket Live · RAG + PostgreSQL', 'Live Voice Active')
    ?.replace('WebSocket Reconnecting...', 'Reconnecting...')
    ?.replace('Demo Mode — Backend Offline', 'Backend Offline');

  const permChipClass =
    micPermission === 'granted'
      ? 'ok'
      : micPermission === 'denied' || micPermission === 'unsupported'
      ? 'error'
      : 'warn';

  const permLabel =
    micPermission === 'granted'
      ? 'Mic: Granted'
      : micPermission === 'denied'
      ? 'Mic: Denied'
      : micPermission === 'unsupported'
      ? 'Mic Unsupported'
      : 'Mic: Ready';

  const avgLevel =
    audioLevels.reduce((sum, v) => sum + v, 0) / Math.max(1, audioLevels.length);
  const orbStateClass = assistantState || 'idle';
  const orbScale =
    (assistantState === 'listening' || assistantState === 'user_speaking') && !isMuted
      ? 1 + Math.min(0.16, (avgLevel - 6) / 200)
      : assistantState === 'assistant_speaking'
      ? 1 + Math.min(0.12, (avgLevel - 8) / 240)
      : 1;

  const orbTitle = !isSessionActive
    ? 'Click to start voice conversation'
    : assistantState === 'assistant_speaking' || assistantState === 'processing'
    ? 'Click to interrupt assistant immediately'
    : isMuted
    ? 'Click to unmute microphone'
    : 'Click to mute microphone';

  const langChipText =
    language === 'Auto' && detectedLanguage
      ? `Auto · ${detectedLanguage}`
      : language;

  return (
    <div className="voice-stage-header-wrap" style={{ display: 'contents' }}>
      <div className="voice-stage-header">
        <div className="voice-status-chips">
          <span className="voice-chip">
            <Wifi size={14} />
            {friendlyConnection}
          </span>
          <span className={`voice-chip ${permChipClass}`}>
            {micPermission === 'granted' ? (
              <ShieldCheck size={14} />
            ) : (
              <ShieldAlert size={14} />
            )}
            {permLabel}
          </span>
          {language && (
            <span className="voice-chip">
              <Globe size={13} />
              {langChipText}
            </span>
          )}
          {isSessionActive &&
            (assistantState === 'listening' || assistantState === 'user_speaking') &&
            !isMuted && (
              <span
                className={`voice-chip ${
                  voiceActivityDetected || assistantState === 'user_speaking' ? 'ok' : ''
                }`}
              >
                <Activity size={13} />
                {assistantState === 'user_speaking' || voiceActivityDetected
                  ? 'Speech Detected'
                  : 'Listening'}
              </span>
            )}
          {latencyMetrics && (
            <span className="voice-chip mono tabular-nums" title="Response timings">
              {latencyMetrics.total_ms != null
                ? `${Math.round(latencyMetrics.total_ms)}ms`
                : 'Ready'}
            </span>
          )}
        </div>

        <div className="call-timer-pill tabular-nums" aria-label="Session duration">
          {isSessionActive ? 'LIVE ' : 'TIMER '}
          {formattedDuration}
        </div>
      </div>

      <div className="voice-visualizer-center">
        <div className={`voice-orb-shell state-${orbStateClass}`}>
          <div className="voice-ring outer" />
          <div className="voice-ring middle" />
          <div className="voice-ring inner" />
          <button
            type="button"
            className="voice-orb-core"
            onClick={() => onOrbAction?.()}
            style={{ transform: `scale(${orbScale.toFixed(3)})` }}
            aria-label={orbTitle}
            title={orbTitle}
          >
            {isMuted && isSessionActive ? (
              <MicOff size={38} />
            ) : assistantState === 'processing' ? (
              <Loader2 size={38} className="spin-icon" />
            ) : assistantState === 'assistant_speaking' ? (
              <Volume2 size={38} />
            ) : assistantState === 'error' ? (
              <AlertTriangle size={38} />
            ) : (
              <Mic size={38} />
            )}
          </button>
        </div>

        <div className="voice-state-readout">
          <div className="voice-state-badge">
            {(assistantState === 'listening' || assistantState === 'user_speaking') &&
              !isMuted && <Radio size={14} color="#6ee7b7" />}
            {assistantState === 'assistant_speaking' && (
              <Volume2 size={14} color="#7dd3fc" />
            )}
            {assistantState === 'interrupted' && (
              <AlertTriangle size={14} color="#fbbf24" />
            )}
            {assistantState === 'error' && <AlertTriangle size={14} color="#fda4af" />}
            <span>
              {isMuted && isSessionActive
                ? 'Microphone Muted (Session Active)'
                : assistantState === 'assistant_speaking' && ttsState === 'paused'
                ? 'ASSISTANT_SPEAKING — Paused'
                : currentMeta.label}
            </span>
          </div>
          <p className="voice-state-desc">{currentMeta.desc}</p>
        </div>

        <div className="waveform-strip" aria-label="Voice waveform visualization">
          {audioLevels.map((height, index) => (
            <span
              key={index}
              className={`wave-bar ${
                isMuted && isSessionActive
                  ? 'muted'
                  : assistantState === 'listening' || assistantState === 'user_speaking'
                  ? 'listening'
                  : ''
              }`}
              style={{ height: `${height}px` }}
            />
          ))}
        </div>
      </div>

      {errorMessage && (
        <div className="voice-error-box" role="alert">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>
            <strong>Voice Interface Notice:</strong> {errorMessage}
          </div>
        </div>
      )}

      {!errorMessage && ttsNotice && (
        <div className="voice-tts-notice" role="status">
          <Volume2 size={15} style={{ flexShrink: 0 }} />
          <span>{ttsNotice}</span>
        </div>
      )}
    </div>
  );
}

export default VoiceVisualizer;
