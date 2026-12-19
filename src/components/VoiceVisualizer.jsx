import React from 'react';
import {
  PhoneCall,
  PhoneOff,
  Mic,
  MicOff,
  Volume2,
  Loader2,
  AlertTriangle,
  Globe,
  User,
  Radio,
  ArrowLeftRight,
  Square,
  CheckCircle2,
  Clock,
} from 'lucide-react';
import HeitsLogo from '../assets/HeitsLogo';

const CALL_STATE_LABELS = {
  idle: 'Ready',
  connecting: 'Connecting...',
  listening: 'Listening...',
  user_speaking: 'Customer speaking...',
  processing_transcribing: 'Understanding...',
  processing_generating: 'AI responding...',
  assistant_speaking: 'AI speaking...',
  interrupted: 'Listening...',
  ended: 'Call ended.',
  error: 'Call connection issue',
};

const LANGUAGE_LOCALE_BADGES = {
  Auto: 'Tenglish Start · Auto (EN/TE/HI)',
  English: 'English · en-IN',
  Telugu: 'Telugu · te-IN',
  Hindi: 'Hindi · hi-IN',
};

const VOICE_FRIENDLY_LABELS = {
  'f786b574-daa5-4673-aa0c-cbe3e8534c02': 'Katie · Cartesia Sonic',
  'cbf06104-2d6e-4bb1-aa87-d089cf0b908d': 'Katie Localized (telangana)',
  'cf061d8b-a752-4865-81a2-57570a6e0565': 'Ramya · Cartesia',
  '07bc462a-c644-49f1-baf7-82d5599131be': 'Sindhu · Cartesia',
  kavitha_te_conversation: 'Kavitha · Female Telugu',
  ishita_enhi_customer: 'Ishita · Female English/Hindi',
  simran_en_conversation: 'Simran · Female English',
  simran_enhi_customer: 'Simran · Warm Customer Engagement',
  kavya_hi_conversational: 'Kavya · Female Hindi',
  simran_hi_sales: 'Simran · Female Hindi Sales',
  ritu_hi_customer_warm: 'Ritu · Female Hindi Support',
  sunny_en_social: 'Sunny · Male Sales Conversational',
  sunny_enhi_customer: 'Sunny · Warm Customer Sales',
  shubh_enhi_companion: 'Shubh · Male Conversational',
  ojas_en_social: 'Ojas · Consultative Sales',
  manan_hi_conversational: 'Manan · Male Conversational',
  dev_en_conversational: 'Dev · Male Conversational',
  deven_en_conversation: 'Deven · Male Warm',
  tarun_te_narration: 'Tarun · Male Telugu',
  tarun_hi_sales: 'Tarun · Hindi Sales Male',
  aditya_hi_sales: 'Aditya · Hindi Sales Male',
  shubh_hi_ecomm: 'Shubh · Hindi E-Commerce Male',
  aditya_hi_conversational: 'Aditya · Male Conversational',
};

export function getCallStatusText({
  callPhase,
  assistantState,
  processingSubphase,
  isMuted,
  voiceActivityDetected,
}) {
  if (callPhase === 'ended' || assistantState === 'ended') {
    return CALL_STATE_LABELS.ended;
  }
  if (callPhase === 'connecting' || assistantState === 'connecting') {
    return CALL_STATE_LABELS.connecting;
  }
  if (assistantState === 'assistant_speaking') {
    return CALL_STATE_LABELS.assistant_speaking;
  }
  if (assistantState === 'processing') {
    return processingSubphase === 'transcribing'
      ? CALL_STATE_LABELS.processing_transcribing
      : CALL_STATE_LABELS.processing_generating;
  }
  if (
    !isMuted &&
    (assistantState === 'user_speaking' || voiceActivityDetected)
  ) {
    return CALL_STATE_LABELS.user_speaking;
  }
  if (assistantState === 'error') {
    return CALL_STATE_LABELS.error;
  }
  return CALL_STATE_LABELS.listening;
}

const TEST_VOICE_OPTIONS = [
  { id: 'kavitha_te_conversation', label: 'Sarvam Kavitha' },
  { id: 'f786b574-daa5-4673-aa0c-cbe3e8534c02', label: 'Katie' },
  { id: 'cbf06104-2d6e-4bb1-aa87-d089cf0b908d', label: 'Katie Localized (telangana)' },
  { id: 'cf061d8b-a752-4865-81a2-57570a6e0565', label: 'Ramya' },
  { id: '07bc462a-c644-49f1-baf7-82d5599131be', label: 'Sindhu' },
];

export function VoiceVisualizer({
  callPhase = 'pre_call',
  assistantState = 'idle',
  processingSubphase = '',
  endedCallInfo = null,
  isSessionActive = false,
  isMuted = false,
  language = 'Auto',
  detectedLanguage = 'Telugu',
  formattedDuration = '00:00',
  audioLevels = [],
  aiAudioLevels = [],
  voiceActivityDetected = false,
  errorMessage = '',
  ttsNotice = '',
  customerName = '',
  activeSpeakerId = 'kavitha_te_conversation',
  clonedVoice = null,
  callDirection = 'inbound',
  onChangeCallDirection,
  onChangeVoice,
  onStartCall,
  onEndCall,
  onToggleMute,
  onInterrupt,
  onChangeLanguage,
}) {
  const isInCall = callPhase === 'connecting' || callPhase === 'active' || isSessionActive;
  const isAiSpeaking = assistantState === 'assistant_speaking';
  const isUnderstanding =
    assistantState === 'processing' && processingSubphase === 'transcribing';
  const isAiResponding =
    assistantState === 'processing' && processingSubphase !== 'transcribing';
  const isCustomerSpeaking =
    !isMuted &&
    (assistantState === 'user_speaking' ||
      (assistantState === 'listening' && voiceActivityDetected));
  const isConnecting = callPhase === 'connecting' || assistantState === 'connecting';

  const statusText = getCallStatusText({
    callPhase,
    assistantState,
    processingSubphase,
    isMuted,
    voiceActivityDetected,
  });

  const activeVoiceLabel = clonedVoice?.voice_id
    ? `${clonedVoice.voice_name} (Cloned Voice)`
    : VOICE_FRIENDLY_LABELS[activeSpeakerId] || 'Kavitha · Female Telugu';

  const localeBadge =
    LANGUAGE_LOCALE_BADGES[language] ||
    `${language} · ${detectedLanguage}`;

  // PRE-CALL / CALL ENDED WELCOME VIEW
  if (!isInCall) {
    return (
      <div className="phone-welcome-stage" aria-label="MyShopzzy AI Sales Telephone Welcome Screen">
        <div className="phone-welcome-card">
          <div className="phone-welcome-emblem">
            <div className="phone-emblem-ring" />
            <div className="phone-emblem-core">
              <HeitsLogo size={46} />
            </div>
          </div>

          <div className="phone-welcome-copy">
            <span className="phone-brand-pill">MyShopzzy AI Sales Agent</span>
            <h1 className="phone-welcome-title">MyShopzzy Sales & Demo Line</h1>
            <p className="phone-welcome-sub">
              Speak naturally with our MyShopzzy consultative sales agent in English,
              Telugu, Hindi, or mixed speech about online stores, POS, shipping, and plans.
            </p>
          </div>

          {callPhase === 'ended' && endedCallInfo && (
            <div className="phone-ended-banner" role="status" aria-live="polite" style={{ flexWrap: 'wrap', gap: 8 }}>
              <CheckCircle2 size={17} color="#34d399" />
              <span>
                <strong>Call ended.</strong> Duration: {endedCallInfo.formattedDuration}
                {endedCallInfo.crmInsights?.lead_status
                  ? ` · Lead: ${endedCallInfo.crmInsights.lead_status}`
                  : ''}
                {endedCallInfo.crmInsights?.recommended_plan
                  ? ` · Plan: ${endedCallInfo.crmInsights.recommended_plan}`
                  : ''}
              </span>
            </div>
          )}

          {errorMessage && (
            <div className="voice-error-box" role="alert" style={{ width: '100%' }}>
              <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>{errorMessage}</span>
            </div>
          )}

          <div className="phone-precall-controls">
            <div className="phone-lang-block">
              <label className="phone-lang-label" htmlFor="precall-language-select">
                <Globe size={15} color="#38bdf8" />
                <span>Call Language</span>
              </label>
              <div className="phone-lang-pills" role="radiogroup" aria-label="Select call language">
                {[
                  { id: 'Auto', label: 'Tenglish Start · Auto (Default)' },
                  { id: 'Telugu', label: 'Telugu (తెలుగు)' },
                  { id: 'English', label: 'English (en-IN)' },
                  { id: 'Hindi', label: 'Hindi (हिन्दी)' },
                ].map((opt) => {
                  const selected = language === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      className={`phone-lang-pill ${selected ? 'active' : ''}`}
                      onClick={() => onChangeLanguage?.(opt.id)}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
              <select
                id="precall-language-select"
                className="sr-only-select"
                value={language}
                onChange={(e) => onChangeLanguage?.(e.target.value)}
                aria-label="Conversation language"
              >
                <option value="Auto">Tenglish Start · Auto</option>
                <option value="Telugu">Telugu</option>
                <option value="English">English</option>
                <option value="Hindi">Hindi</option>
              </select>
            </div>

            <div className="phone-lang-block">
              <span className="phone-lang-label">Call Mode</span>
              <div className="phone-lang-pills" role="radiogroup" aria-label="Select sales call mode">
                {[
                  { id: 'inbound', label: 'Inbound Enquiry' },
                  { id: 'outbound', label: 'Outbound Sales Call' },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    role="radio"
                    aria-checked={callDirection === opt.id}
                    className={`phone-lang-pill ${callDirection === opt.id ? 'active' : ''}`}
                    onClick={() => onChangeCallDirection?.(opt.id)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="phone-lang-block">
              <label className="phone-lang-label" htmlFor="precall-voice-select">
                <Volume2 size={14} color="#7dd3fc" />
                <span>Voice (Test)</span>
              </label>
              <div className="phone-lang-pills" role="radiogroup" aria-label="Select AI voice for testing">
                {TEST_VOICE_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    role="radio"
                    aria-checked={activeSpeakerId === opt.id}
                    className={`phone-lang-pill ${activeSpeakerId === opt.id ? 'active' : ''}`}
                    onClick={() => onChangeVoice?.(opt.id)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <select
                id="precall-voice-select"
                className="sr-only-select"
                value={activeSpeakerId}
                onChange={(e) => onChangeVoice?.(e.target.value)}
                aria-label="Voice"
              >
                {TEST_VOICE_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="phone-voice-meta">
              <Volume2 size={14} color="#7dd3fc" />
              <span>Voice Persona: Kavitha ({activeVoiceLabel})</span>
            </div>
          </div>

          <button
            type="button"
            className="phone-start-call-btn"
            onClick={() => onStartCall?.(callDirection)}
          >
            <PhoneCall size={20} />
            <span>{callDirection === 'outbound' ? 'Start Outbound Sales Call' : 'Start Call'}</span>
          </button>
        </div>
      </div>
    );
  }

  // ACTIVE TWO-SPEAKER CALLING SCREEN (MYSHOPZZY AI <-> CUSTOMER ONLY, NO CHAT)
  const aiCardStateClass = isConnecting
    ? 'is-connecting'
    : isAiSpeaking
    ? 'is-speaking'
    : isAiResponding || isUnderstanding
    ? 'is-thinking'
    : 'is-listening';

  const customerCardStateClass = isMuted
    ? 'is-muted'
    : isCustomerSpeaking
    ? 'is-speaking'
    : isUnderstanding
    ? 'is-processing'
    : 'is-listening';

  const aiCaption = isConnecting
    ? 'Connecting call...'
    : isAiSpeaking
    ? 'AI speaking...'
    : isAiResponding
    ? 'AI responding...'
    : isUnderstanding
    ? 'Understanding...'
    : 'Listening...';

  const customerCaption = isMuted
    ? 'Microphone muted'
    : isCustomerSpeaking
    ? 'Customer speaking...'
    : isUnderstanding
    ? 'Understanding speech...'
    : 'Listening to your microphone...';

  return (
    <div className="phone-active-stage" aria-label="Live Two-Speaker Telephone Call">
      {/* Top Call Bar */}
      <div className="phone-call-topbar">
        <div className="phone-call-status-group">
          <span
            className={`phone-call-status-pill ${
              isAiSpeaking
                ? 'ai-active'
                : isCustomerSpeaking
                ? 'customer-active'
                : isConnecting
                ? 'connecting'
                : isUnderstanding || isAiResponding
                ? 'thinking'
                : 'listening'
            }`}
            role="status"
            aria-live="polite"
          >
            {isConnecting || isUnderstanding || isAiResponding ? (
              <Loader2 size={14} className="spin-icon" />
            ) : (
              <Radio size={14} />
            )}
            <span>{statusText}</span>
          </span>

          <span className="phone-locale-pill">
            <Globe size={13} />
            <span>{localeBadge}</span>
          </span>
        </div>

        <div className="call-timer-pill tabular-nums" aria-label="Call duration">
          <Clock size={13} style={{ marginRight: 6, verticalAlign: '-2px' }} />
          {formattedDuration}
        </div>
      </div>

      {/* Two-Speaker Stage: MyShopzzy AI <-> Customer */}
      <div className="two-speaker-grid">
        {/* Speaker 1: MyShopzzy AI */}
        <article
          className={`speaker-card speaker-ai ${aiCardStateClass}`}
          aria-label="MyShopzzy AI Speaker"
          onClick={() => {
            if (isAiSpeaking || isAiResponding) {
              onInterrupt?.('speaker_card_interrupt');
            }
          }}
          title={
            isAiSpeaking || isAiResponding
              ? 'Speak anytime or click to interrupt MyShopzzy AI'
              : 'MyShopzzy AI Sales Calling Agent'
          }
        >
          <div className="speaker-card-top">
            <span className="speaker-role-tag ai">Sales Agent</span>
            <span className="speaker-voice-tag">{activeVoiceLabel}</span>
          </div>

          <div className="speaker-avatar-wrap">
            <div className="speaker-pulse-ring outer" />
            <div className="speaker-pulse-ring inner" />
            <div className="speaker-avatar-core ai">
              <HeitsLogo size={42} />
            </div>
          </div>

          <div className="speaker-identity">
            <h2 className="speaker-name">Kavitha · MyShopzzy AI</h2>
            <p className="speaker-state-text">{aiCaption}</p>
          </div>

          <div
            className="speaker-waveform"
            aria-label="MyShopzzy AI audio waveform"
          >
            {aiAudioLevels.map((height, idx) => (
              <span
                key={idx}
                className={`speaker-wave-bar ai ${
                  isAiSpeaking
                    ? 'active'
                    : isAiResponding || isUnderstanding
                    ? 'thinking'
                    : 'idle'
                }`}
                style={{ height: `${height}px` }}
              />
            ))}
          </div>
        </article>

        {/* Center Live Call Link */}
        <div className="speaker-bridge" aria-hidden="true">
          <div
            className={`speaker-bridge-badge ${
              isAiSpeaking
                ? 'flow-ai'
                : isCustomerSpeaking
                ? 'flow-customer'
                : ''
            }`}
          >
            <ArrowLeftRight size={18} />
          </div>
          <span className="speaker-bridge-label">LIVE CALL</span>
        </div>

        {/* Speaker 2: Customer */}
        <article
          className={`speaker-card speaker-customer ${customerCardStateClass}`}
          aria-label="Customer Speaker"
        >
          <div className="speaker-card-top">
            <span className="speaker-role-tag customer">Caller</span>
            <span className={`speaker-mic-pill ${isMuted ? 'muted' : ''}`}>
              {isMuted ? <MicOff size={12} /> : <Mic size={12} />}
              <span>{isMuted ? 'Muted' : 'Mic On'}</span>
            </span>
          </div>

          <div className="speaker-avatar-wrap">
            <div className="speaker-pulse-ring outer customer" />
            <div className="speaker-pulse-ring inner customer" />
            <div className="speaker-avatar-core customer">
              {isMuted ? <MicOff size={34} /> : <User size={34} />}
            </div>
          </div>

          <div className="speaker-identity">
            <h2 className="speaker-name">You / Customer</h2>
            <p className="speaker-state-text">
              {customerName ? `${customerName} · ${customerCaption}` : customerCaption}
            </p>
          </div>

          <div
            className="speaker-waveform"
            aria-label="Customer microphone waveform"
          >
            {audioLevels.map((height, idx) => (
              <span
                key={idx}
                className={`speaker-wave-bar customer ${
                  isMuted
                    ? 'muted'
                    : isCustomerSpeaking
                    ? 'active'
                    : 'idle'
                }`}
                style={{ height: `${height}px` }}
              />
            ))}
          </div>
        </article>
      </div>

      {errorMessage && (
        <div className="voice-error-box" role="alert">
          <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{errorMessage}</span>
        </div>
      )}

      {!errorMessage && ttsNotice && (
        <div className="voice-tts-notice" role="status">
          <Volume2 size={15} style={{ flexShrink: 0 }} />
          <span>{ttsNotice}</span>
        </div>
      )}

      {/* Bottom Call Dock: Mute/Unmute + Optional Interrupt + End Call */}
      <div className="phone-call-dock" role="toolbar" aria-label="Active call controls">
        <button
          type="button"
          className={`voice-btn voice-btn-mute phone-dock-btn ${isMuted ? 'muted' : ''}`}
          onClick={() => onToggleMute?.()}
          disabled={isConnecting}
          aria-pressed={isMuted}
        >
          {isMuted ? <MicOff size={18} /> : <Mic size={18} />}
          <span>{isMuted ? 'Unmute Mic' : 'Mute Mic'}</span>
        </button>

        {(isAiSpeaking || isAiResponding) && (
          <button
            type="button"
            className="voice-btn voice-btn-interrupt phone-dock-btn"
            onClick={() => onInterrupt?.('dock_interrupt')}
            title="Interrupt MyShopzzy AI immediately"
          >
            <Square size={15} />
            <span>Interrupt</span>
          </button>
        )}

        <button
          type="button"
          className="voice-btn voice-btn-end phone-dock-btn phone-end-btn"
          onClick={() => onEndCall?.()}
        >
          <PhoneOff size={18} />
          <span>End Call</span>
        </button>
      </div>
    </div>
  );
}

export default VoiceVisualizer;
