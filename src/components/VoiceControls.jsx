import React, { useState } from 'react';
import {
  PhoneCall,
  PhoneOff,
  Mic,
  MicOff,
  Play,
  Pause,
  RotateCcw,
  Square,
  Volume2,
  VolumeX,
  Globe,
  SlidersHorizontal,
  ChevronDown,
  ChevronUp,
  Sparkles,
  AudioLines,
} from 'lucide-react';

export function VoiceControls({
  assistantState,
  isSessionActive,
  isMuted,
  language,
  voiceTargetLanguage = 'English',
  volume,
  ttsProvider = 'browser',
  sarvamReady = false,
  clonedVoice = null,
  ttsState = 'idle',
  isTtsMuted = false,
  ttsSupported = true,
  availableVoices = [],
  selectedVoiceURI = '',
  hasNativeVoiceForLanguage = true,
  voiceAvailability = {},
  hasPlayableReply = false,
  onStart,
  onEnd,
  onToggleMute,
  onInterrupt,
  onChangeLanguage,
  onChangeTtsProvider,
  onChangeVolume,
  onPlayTts,
  onPauseTts,
  onResumeTts,
  onStopTts,
  onToggleTtsMute,
  onSelectVoice,
}) {
  const [audioOpen, setAudioOpen] = useState(false);

  const effectiveLang =
    language === 'Auto' ? voiceTargetLanguage || 'English' : language;
  const langPrefix =
    effectiveLang === 'Telugu' ? 'te' : effectiveLang === 'Hindi' ? 'hi' : 'en';
  const sortedVoices = [...availableVoices]
    .filter((v) => ttsProvider !== 'sarvam' || !v.language || v.language === effectiveLang)
    .sort((a, b) => {
      const aMatch = (a.lang || '').toLowerCase().startsWith(langPrefix);
      const bMatch = (b.lang || '').toLowerCase().startsWith(langPrefix);
      if (aMatch !== bMatch) return aMatch ? -1 : 1;
      return a.name.localeCompare(b.name);
    });
  const langCount = voiceAvailability[effectiveLang] ?? 0;
  const canInterrupt =
    assistantState === 'assistant_speaking' || assistantState === 'processing';

  return (
    <div className="voice-controls-panel">
      {/* Primary Voice Controls */}
      <div className="voice-primary-controls">
        {!isSessionActive ? (
          <button
            type="button"
            className="voice-btn voice-btn-start"
            onClick={() => onStart()}
          >
            <PhoneCall size={17} />
            Start Conversation
          </button>
        ) : (
          <button
            type="button"
            className="voice-btn voice-btn-end"
            onClick={onEnd}
          >
            <PhoneOff size={17} />
            End Conversation
          </button>
        )}

        <button
          type="button"
          className={`voice-btn voice-btn-mute ${isMuted ? 'muted' : ''}`}
          onClick={onToggleMute}
          disabled={!isSessionActive}
          title={
            isSessionActive
              ? isMuted
                ? 'Unmute microphone'
                : 'Mute microphone'
              : 'Start conversation to toggle mute'
          }
        >
          {isMuted ? <MicOff size={17} /> : <Mic size={17} />}
          {isMuted ? 'Unmute' : 'Mute'}
        </button>

        <button
          type="button"
          className="voice-btn voice-btn-interrupt"
          onClick={() => onInterrupt?.('button')}
          disabled={!canInterrupt}
          title="Interrupt assistant immediately"
        >
          <Square size={15} />
          Interrupt
        </button>
      </div>

      {/* Compact Language + Volume Row */}
      <div className="voice-secondary-controls">
        <label className="voice-control-pill" title="Select conversation language">
          <Globe size={14} color="var(--accent)" />
          <span>Language:</span>
          <select
            className="voice-lang-select"
            value={language}
            onChange={(e) => onChangeLanguage?.(e.target.value)}
            aria-label="Voice conversation language"
          >
            <option value="Auto">Auto (Detect EN/TE/HI)</option>
            <option value="English">English</option>
            <option value="Telugu">Telugu (తెలుగు)</option>
            <option value="Hindi">Hindi (हिन्दी)</option>
          </select>
        </label>

        <label className="voice-control-pill" title="Adjust speaker volume">
          <Volume2 size={14} color="var(--accent)" />
          <span>Vol:</span>
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={volume}
            onChange={(e) => onChangeVolume?.(parseFloat(e.target.value))}
            className="voice-volume-slider"
            aria-label="Assistant output volume"
          />
          <span className="tabular-nums" style={{ minWidth: 34, textAlign: 'right' }}>
            {Math.round(volume * 100)}%
          </span>
        </label>
      </div>

      {/* Collapsible Audio Settings Drawer */}
      <div className="voice-tts-bar" aria-label="Audio settings">
        <button
          type="button"
          className="audio-settings-toggle"
          aria-expanded={audioOpen}
          onClick={() => setAudioOpen((prev) => !prev)}
        >
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
            <SlidersHorizontal size={14} color="var(--accent)" />
            Audio settings
          </span>
          {audioOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>

        {audioOpen && (
          <div className="audio-settings-drawer">
            <div className="voice-tts-controls-row">
              <button
                type="button"
                className={`voice-tts-btn ${ttsState === 'speaking' ? 'active' : ''}`}
                onClick={() => onPlayTts?.()}
                disabled={!ttsSupported || (!hasPlayableReply && ttsState !== 'paused')}
                title="Play latest response"
              >
                <Play size={13} />
                Play
              </button>

              <button
                type="button"
                className="voice-tts-btn"
                onClick={() => onPauseTts?.()}
                disabled={!ttsSupported || ttsState !== 'speaking'}
                title="Pause playback"
              >
                <Pause size={13} />
                Pause
              </button>

              <button
                type="button"
                className={`voice-tts-btn ${ttsState === 'paused' ? 'active' : ''}`}
                onClick={() => onResumeTts?.()}
                disabled={!ttsSupported || ttsState !== 'paused'}
                title="Resume playback"
              >
                <RotateCcw size={13} />
                Resume
              </button>

              <button
                type="button"
                className="voice-tts-btn"
                onClick={() => onStopTts?.()}
                disabled={!ttsSupported || ttsState === 'idle'}
                title="Stop playback"
              >
                <Square size={12} />
                Stop
              </button>

              <button
                type="button"
                className={`voice-tts-btn ${isTtsMuted ? 'muted' : ''}`}
                onClick={() => onToggleTtsMute?.()}
                title={isTtsMuted ? 'Unmute speaker output' : 'Mute speaker output'}
              >
                {isTtsMuted ? <VolumeX size={13} /> : <Volume2 size={13} />}
                {isTtsMuted ? 'Unmute Output' : 'Mute Output'}
              </button>
            </div>

            <div className="voice-tts-controls-row">
              <label className="voice-control-pill" title="Select voice engine">
                <Sparkles size={14} color="var(--accent)" />
                <span>TTS:</span>
                <select
                  className="voice-lang-select"
                  value={ttsProvider}
                  onChange={(e) => onChangeTtsProvider?.(e.target.value)}
                  aria-label="Text-to-speech provider"
                >
                  <option value="sarvam" disabled={!sarvamReady}>
                    {clonedVoice?.voice_id
                      ? `Sarvam Voice Cloning (${clonedVoice.voice_name})`
                      : `Sarvam Bulbul v4 Flash${sarvamReady ? '' : ' — Unavailable'}`}
                  </option>
                  <option value="browser" disabled={Boolean(clonedVoice?.voice_id)}>
                    {clonedVoice?.voice_id
                      ? 'Browser Voice (Disabled while clone active)'
                      : 'Browser Voice'}
                  </option>
                </select>
              </label>

              <label className="voice-control-pill" title="Select voice">
                <AudioLines size={14} color="var(--accent)" />
                <span>Voice ({langCount}):</span>
                <select
                  className="voice-lang-select voice-select-dropdown"
                  value={selectedVoiceURI}
                  onChange={(e) => onSelectVoice?.(e.target.value)}
                  disabled={!ttsSupported || sortedVoices.length === 0}
                  aria-label="Speech output voice"
                >
                  {sortedVoices.length === 0 ? (
                    <option value="">
                      {ttsProvider === 'sarvam'
                        ? `No Sarvam voice for ${effectiveLang}`
                        : 'No browser voices'}
                    </option>
                  ) : (
                    sortedVoices.map((voice) => (
                      <option key={voice.voiceURI} value={voice.voiceURI}>
                        {voice.name} ({voice.lang})
                      </option>
                    ))
                  )}
                </select>
              </label>

              {ttsSupported && availableVoices.length > 0 && !hasNativeVoiceForLanguage && (
                <span style={{ fontSize: '0.72rem', color: '#F59E0B' }}>
                  No native {effectiveLang} voice available; using fallback
                </span>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default VoiceControls;
