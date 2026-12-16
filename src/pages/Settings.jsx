import React, { useState, useEffect, useCallback } from 'react';
import {
  Cpu,
  Volume2,
  Mic,
  Database,
  PhoneForwarded,
  Save,
  RotateCcw,
  RefreshCw,
  Info,
  Radio,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { DEFAULT_SETTINGS } from '../data/demoData';
import BackendOfflineNotice from '../components/BackendOfflineNotice';
import VoiceCloningSection from '../components/VoiceCloningSection';
import { settingsApi } from '../services/api';

const STORAGE_KEY = 'heits_ai_local_settings';

const LEGACY_OLD_VALUES = /deepgram|elevenlabs|gpt-4|claude|aria-enterprise|alloy|shimmer|ollama|qwen|faster-whisper|piper|en_US-|te_IN-|hi_IN-/i;

function sanitizeSettingsCache(raw) {
  if (!raw || typeof raw !== 'object') return DEFAULT_SETTINGS;
  const next = { ...DEFAULT_SETTINGS, ...raw };
  if (LEGACY_OLD_VALUES.test(next.aiModel || '')) next.aiModel = DEFAULT_SETTINGS.aiModel;
  if (LEGACY_OLD_VALUES.test(next.sttProvider || '')) next.sttProvider = DEFAULT_SETTINGS.sttProvider;
  if (LEGACY_OLD_VALUES.test(next.ttsProvider || '')) next.ttsProvider = DEFAULT_SETTINGS.ttsProvider;
  if (LEGACY_OLD_VALUES.test(next.voiceProfile || '')) next.voiceProfile = DEFAULT_SETTINGS.voiceProfile;
  return next;
}

const SETTINGS_TABS = [
  { id: 'llm', label: 'LLM', icon: Cpu },
  { id: 'speech', label: 'Speech & TTS', icon: Mic },
  { id: 'knowledge', label: 'Knowledge / RAG', icon: Database },
  { id: 'telephony', label: 'Telephony', icon: PhoneForwarded },
];

function mapApiToUi(s) {
  return {
    aiModel: s.ai_model,
    temperature: s.temperature,
    maxTokens: s.max_tokens,
    sttProvider: s.stt_provider,
    ttsProvider: s.tts_provider,
    voiceProfile: s.voice_profile,
    speechPace: Number(s.speech_pace ?? 0.98),
    language: s.language,
    memoryEnabled: s.memory_enabled,
    memoryWindowTurns: s.memory_window_turns,
    redisSessionTtlMins: s.redis_session_ttl_mins,
    ragTopK: s.rag_top_k,
    humanTransferEnabled: s.human_transfer_enabled,
    transferConfidenceThreshold: s.transfer_confidence_threshold,
    escalationQueue: s.escalation_queue,
    escalationMessage: s.escalation_message || '',
  };
}

function mapUiToApi(c) {
  return {
    ai_model: c.aiModel,
    temperature: c.temperature,
    max_tokens: c.maxTokens,
    stt_provider: c.sttProvider,
    tts_provider: c.ttsProvider,
    voice_profile: c.voiceProfile,
    speech_pace: Number(c.speechPace ?? 0.98),
    language: c.language,
    memory_enabled: c.memoryEnabled,
    memory_window_turns: c.memoryWindowTurns,
    redis_session_ttl_mins: c.redisSessionTtlMins,
    rag_top_k: c.ragTopK,
    human_transfer_enabled: c.humanTransferEnabled,
    transfer_confidence_threshold: c.transferConfidenceThreshold,
    escalation_queue: c.escalationQueue,
    escalation_message: c.escalationMessage,
  };
}

function StatusBadge({ ok, warn = false, label }) {
  const cls = ok ? 'badge-emerald' : warn ? 'badge-amber' : 'badge-rose';
  return <span className={`badge ${cls}`}>{label}</span>;
}

export function Settings({
  onNotify,
  backendOnline,
  backendError = '',
  retryingConnection = false,
  onRetryConnection,
}) {
  const [activeTab, setActiveTab] = useState('llm');
  const [showTelephonyDetails, setShowTelephonyDetails] = useState(false);
  const [saving, setSaving] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [runtime, setRuntime] = useState(null);
  const [config, setConfig] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      const cleaned = saved ? sanitizeSettingsCache(JSON.parse(saved)) : DEFAULT_SETTINGS;
      if (saved) {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(cleaned));
      }
      return cleaned;
    } catch {
      return DEFAULT_SETTINGS;
    }
  });

  const loadSettingsAndRuntime = useCallback(async () => {
    if (!backendOnline) return;
    setRefreshing(true);
    try {
      const [settingsRes, runtimeRes] = await Promise.all([
        settingsApi.getSettings(),
        settingsApi.getRuntimeStatus(),
      ]);
      if (settingsRes.data?.settings) {
        const synced = mapApiToUi(settingsRes.data.settings);
        setConfig((prev) => ({ ...prev, ...synced }));
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify(synced));
        } catch {
          // Ignore storage quota errors
        }
      }
      if (runtimeRes.data) {
        setRuntime(runtimeRes.data);
      }
    } catch (err) {
      onNotify?.(`Could not load settings: ${err.message}`);
    } finally {
      setRefreshing(false);
    }
  }, [backendOnline, onNotify]);

  useEffect(() => {
    loadSettingsAndRuntime();
  }, [loadSettingsAndRuntime]);

  const updateField = (key, value) => {
    setConfig((prev) => ({ ...prev, [key]: value }));
  };

  const handleSave = async (e) => {
    e.preventDefault();
    if (backendOnline) {
      setSaving(true);
      try {
        const res = await settingsApi.updateSettings(mapUiToApi(config));
        if (res.data?.settings) {
          setConfig((prev) => ({ ...prev, ...mapApiToUi(res.data.settings) }));
        }
        onNotify?.('Configuration saved.');
        loadSettingsAndRuntime();
      } catch (err) {
        const msg = err?.response?.data?.error?.message || err.message;
        onNotify?.(`Failed to save settings: ${msg}`);
      } finally {
        setSaving(false);
      }
      return;
    }

    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(config));
    } catch {
      // Ignore storage errors
    }
    onNotify?.('Preferences saved locally.');
  };

  const handleReset = async () => {
    setConfig(DEFAULT_SETTINGS);
    if (backendOnline) {
      try {
        await settingsApi.updateSettings(mapUiToApi(DEFAULT_SETTINGS));
        onNotify?.('Configuration reset to defaults.');
        loadSettingsAndRuntime();
        return;
      } catch {
        // Ignore
      }
    }
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore
    }
    onNotify?.('Configuration reset to defaults.');
  };

  const llmMeta = runtime?.llm;
  const sttMeta = runtime?.stt;
  const ttsMeta = runtime?.tts;
  const ragMeta = runtime?.rag;
  const memMeta = runtime?.memory;
  const dbMeta = runtime?.database;
  const telMeta = runtime?.telephony;

  const installedModels =
    llmMeta?.installed_models && llmMeta.installed_models.length > 0
      ? llmMeta.installed_models
      : [llmMeta?.model || 'gemini-2.5-flash'];
  const sarvamVoices = ttsMeta?.voices || [];

  if (!backendOnline) {
    return (
      <BackendOfflineNotice
        title="System configuration unavailable"
        message={
          backendError ||
          'Start the FastAPI backend and PostgreSQL database to inspect live AI pipeline health and modify settings.'
        }
        onRetry={onRetryConnection}
        retrying={retryingConnection}
      />
    );
  }

  return (
    <form onSubmit={handleSave} style={{ paddingBottom: 16 }}>
      <div className="demo-banner">
        <div className="demo-banner-left">
          <span className="demo-tag">
            <Info size={12} /> System Configuration
          </span>
          <span>
            Manage Gemini 2.5 Flash, Sarvam Saaras v4 STT, Sarvam Bulbul v4 Flash TTS, Qdrant RAG, and phone line settings.
          </span>
        </div>
      </div>

      {/* Live Health Overview */}
      {backendOnline && runtime && (
        <section className="card" style={{ marginBottom: 20 }} aria-label="Service Health Overview">
          <div className="card-header">
            <div className="card-title-group">
              <h2 className="card-title">
                <CheckCircle2 size={18} color="var(--success)" />
                Service Health Overview
              </h2>
              <p className="card-subtitle">Live status of voice, AI, and storage components</p>
            </div>
            <StatusBadge
              ok={Boolean(dbMeta?.connected)}
              label={`Storage: ${dbMeta?.status || 'Unknown'}`}
            />
          </div>
          <div
            className="card-body"
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
              gap: 12,
            }}
          >
            <div className="toggle-row" style={{ flexDirection: 'column', alignItems: 'flex-start', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', width: '100%' }}>
                <strong style={{ fontSize: '0.84rem' }}>AI Model</strong>
                <StatusBadge
                  ok={Boolean(llmMeta?.reachable && llmMeta?.model_available)}
                  warn={Boolean(llmMeta?.reachable && !llmMeta?.model_available)}
                  label={llmMeta?.status || 'Disconnected'}
                />
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                {llmMeta?.display_name || 'Google Gemini API'} · {llmMeta?.model || 'gemini-2.5-flash'}
              </div>
            </div>

            <div className="toggle-row" style={{ flexDirection: 'column', alignItems: 'flex-start', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', width: '100%' }}>
                <strong style={{ fontSize: '0.84rem' }}>Speech Recognition</strong>
                <StatusBadge ok={Boolean(sttMeta?.ready)} label={sttMeta?.status || 'Not Ready'} />
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                Sarvam AI · {sttMeta?.model || 'saaras:v4'}
              </div>
            </div>

            <div className="toggle-row" style={{ flexDirection: 'column', alignItems: 'flex-start', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', width: '100%' }}>
                <strong style={{ fontSize: '0.84rem' }}>Voice Output</strong>
                <StatusBadge
                  ok={Boolean(ttsMeta?.sarvam_ready)}
                  warn={!ttsMeta?.sarvam_ready && Boolean(ttsMeta?.browser_ready)}
                  label={ttsMeta?.status || 'Fallback'}
                />
              </div>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                Sarvam Bulbul v4 Flash · {sarvamVoices.length} voices
              </div>
            </div>

            <div className="toggle-row" style={{ flexDirection: 'column', alignItems: 'flex-start', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', width: '100%' }}>
                <strong style={{ fontSize: '0.84rem' }}>Knowledge Search</strong>
                <StatusBadge ok={Boolean(ragMeta?.ready)} label={ragMeta?.retrieval || 'Ready'} />
              </div>
              <div className="tabular-nums" style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                {ragMeta?.documents_count ?? 0} docs · {ragMeta?.embedded_chunks_count ?? 0}{' '}
                vectors in Qdrant ({ragMeta?.embedding_model || 'gemini-embedding-2'})
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Tabbed Navigation */}
      <div className="settings-tabs" role="tablist" aria-label="Settings Categories">
        {SETTINGS_TABS.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              className={`settings-tab-btn ${isActive ? 'active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              <Icon size={16} />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Tab 1: LLM */}
      {activeTab === 'llm' && (
        <section className="card">
          <div className="card-header">
            <div className="card-title-group">
              <h2 className="card-title">
                <Cpu size={18} color="var(--primary)" />
                Language Model (Google Gemini API)
              </h2>
              <p className="card-subtitle">Configure response creativity and length</p>
            </div>
            {llmMeta && (
              <StatusBadge
                ok={Boolean(llmMeta.reachable && llmMeta.model_available)}
                warn={Boolean(llmMeta.reachable && !llmMeta.model_available)}
                label={llmMeta.status}
              />
            )}
          </div>
          <div className="card-body form-grid">
            <div className="form-field">
              <label className="form-label" htmlFor="llm-provider-read">
                AI Engine
              </label>
              <input
                id="llm-provider-read"
                type="text"
                className="input-control"
                value={llmMeta ? llmMeta.display_name || 'Google Gemini API' : 'Google Gemini API'}
                readOnly
                disabled
              />
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="ai-model-select">
                Active Model
              </label>
              <select
                id="ai-model-select"
                className="select-control"
                value={config.aiModel}
                onChange={(e) => updateField('aiModel', e.target.value)}
              >
                {installedModels.map((modelName) => (
                  <option key={modelName} value={modelName}>
                    {modelName}
                  </option>
                ))}
              </select>
              {llmMeta && !llmMeta.reachable && (
                <span style={{ fontSize: '0.76rem', color: 'var(--danger)' }}>
                  {llmMeta.detail}
                </span>
              )}
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="temp-range">
                <span>Response Temperature</span>
                <span className="tabular-nums">{config.temperature}</span>
              </label>
              <input
                id="temp-range"
                type="range"
                min="0"
                max="1"
                step="0.1"
                value={config.temperature}
                onChange={(e) => updateField('temperature', parseFloat(e.target.value))}
              />
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="max-tokens">
                Max Response Length (Tokens)
              </label>
              <input
                id="max-tokens"
                type="number"
                className="input-control tabular-nums"
                min="50"
                max="4096"
                step="50"
                value={config.maxTokens}
                onChange={(e) => updateField('maxTokens', Number(e.target.value))}
              />
            </div>
          </div>
        </section>
      )}

      {/* Tab 2: Speech & TTS */}
      {activeTab === 'speech' && (
        <>
          <section className="card">
            <div className="card-header">
              <div className="card-title-group">
                <h2 className="card-title">
                  <Mic size={18} color="var(--accent)" />
                  Speech Recognition & Voice Synthesis
                </h2>
                <p className="card-subtitle">
                  Configure speech recognition, neural voice playback, and fallback options
                </p>
              </div>
              {sttMeta && <StatusBadge ok={Boolean(sttMeta.ready)} label={`STT: ${sttMeta.status}`} />}
            </div>
            <div className="card-body form-grid">
              <div className="form-field">
                <label className="form-label" htmlFor="stt-select">
                  <span>Speech Recognition</span>
                  <span className="tabular-nums" style={{ fontSize: '0.74rem', color: 'var(--muted)' }}>
                    {sttMeta ? `${sttMeta.model} · ${sttMeta.mode || 'codemix'} (no hints)` : 'saaras:v4'}
                  </span>
                </label>
                <select
                  id="stt-select"
                  className="select-control"
                  value={config.sttProvider}
                  onChange={(e) => updateField('sttProvider', e.target.value)}
                >
                  <option value="sarvam-saaras-v4">Sarvam AI Saaras v4 (Multilingual Indian STT)</option>
                </select>
              </div>

              <div className="form-field">
                <label className="form-label" htmlFor="tts-select">
                  <span>Voice Output Engine</span>
                  <span style={{ fontSize: '0.74rem', color: 'var(--muted)' }}>
                    Fallback: Browser SpeechSynthesis
                  </span>
                </label>
                <select
                  id="tts-select"
                  className="select-control"
                  value={config.ttsProvider}
                  onChange={(e) => updateField('ttsProvider', e.target.value)}
                >
                  <option value="sarvam-bulbul-v4-flash">
                    Sarvam Bulbul v4 Flash (Primary{ttsMeta && !ttsMeta.sarvam_ready ? ' — Missing Key' : ''})
                  </option>
                  <option value="browser">Browser Voice (Fallback)</option>
                </select>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
                <div className="form-field">
                  <label className="form-label" htmlFor="voice-select">
                    Default Voice Persona
                  </label>
                  <select
                    id="voice-select"
                    className="select-control"
                    value={config.voiceProfile}
                    onChange={(e) => updateField('voiceProfile', e.target.value)}
                  >
                    {sarvamVoices.length === 0 ? (
                      <option value="simran_en_customer">simran_en_customer</option>
                    ) : (
                      sarvamVoices.map((v) => (
                        <option key={v.voice_id} value={v.voice_id}>
                          {v.voice_id} ({v.language})
                        </option>
                      ))
                    )}
                  </select>
                </div>

                <div className="form-field">
                  <label className="form-label" htmlFor="lang-select">
                    Default Language
                  </label>
                  <select
                    id="lang-select"
                    className="select-control"
                    value={config.language}
                    onChange={(e) => updateField('language', e.target.value)}
                  >
                    <option value="English">English</option>
                    <option value="Telugu">Telugu (తెలుగు)</option>
                    <option value="Hindi">Hindi (हिन्दी)</option>
                  </select>
                </div>
              </div>

              <div className="form-field">
                <label className="form-label" htmlFor="speech-pace-range">
                  <span>Speech Speed (Pace)</span>
                  <span className="tabular-nums">
                    {Number(config.speechPace ?? 1.2).toFixed(2)}x
                    {Math.abs(Number(config.speechPace ?? 1.2) - 1.2) < 0.01 ? ' (Recommended)' : ''}
                  </span>
                </label>
                <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                  <input
                    id="speech-pace-range"
                    type="range"
                    min="0.7"
                    max="1.6"
                    step="0.05"
                    style={{ flex: '1 1 200px' }}
                    value={Number(config.speechPace ?? 1.2)}
                    onChange={(e) => updateField('speechPace', parseFloat(e.target.value))}
                  />
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    {[1.0, 1.1, 1.2, 1.3].map((preset) => (
                      <button
                        key={preset}
                        type="button"
                        className={`btn btn-sm ${
                          Math.abs(Number(config.speechPace ?? 1.2) - preset) < 0.01
                            ? 'btn-primary'
                            : 'btn-secondary'
                        }`}
                        onClick={() => updateField('speechPace', preset)}
                      >
                        {preset.toFixed(1)}x
                      </button>
                    ))}
                  </div>
                </div>
                <span style={{ fontSize: '0.76rem', color: 'var(--muted)' }}>
                  Applies uniformly across microphone voice, typed chat, telephone calls, and English/Telugu/Hindi playback while keeping your cloned pitch intact.
                </span>
              </div>

              {sarvamVoices.length > 0 && (
                <div style={{ fontSize: '0.78rem', color: 'var(--muted)', lineHeight: 1.5 }}>
                  <Volume2 size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                  <strong>Available Voices:</strong>{' '}
                  {sarvamVoices.map((v) => v.voice_id).join(', ')}
                </div>
              )}
            </div>
          </section>

          <VoiceCloningSection
            backendOnline={backendOnline}
            onNotify={onNotify}
            speechPace={Number(config.speechPace ?? 1.2)}
          />
        </>
      )}

      {/* Tab 3: Knowledge / RAG */}
      {activeTab === 'knowledge' && (
        <section className="card">
          <div className="card-header">
            <div className="card-title-group">
              <h2 className="card-title">
                <Database size={18} color="var(--success)" />
                Knowledge Search & Conversation Memory
              </h2>
              <p className="card-subtitle">
                Control how documents are retrieved and how multi-turn context is retained
              </p>
            </div>
            {memMeta && (
              <StatusBadge
                ok={Boolean(ragMeta?.ready)}
                label={memMeta.redis_active ? 'Redis Memory' : 'Local Memory Active'}
              />
            )}
          </div>
          <div className="card-body form-grid">
            <div className="toggle-row">
              <div>
                <div style={{ fontWeight: 600, fontSize: '0.88rem' }}>
                  Remember Multi-Turn Conversation Context
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--muted)' }}>
                  Keep recent user and AI turns so follow-up questions stay grounded
                </div>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={config.memoryEnabled}
                className={`toggle-switch ${config.memoryEnabled ? 'on' : ''}`}
                onClick={() => updateField('memoryEnabled', !config.memoryEnabled)}
              >
                <span className="toggle-thumb" />
              </button>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
              <div className="form-field">
                <label className="form-label" htmlFor="memory-turns">
                  Context Window (Turns)
                </label>
                <input
                  id="memory-turns"
                  type="number"
                  className="input-control tabular-nums"
                  min="1"
                  max="30"
                  value={config.memoryWindowTurns}
                  onChange={(e) =>
                    updateField('memoryWindowTurns', Number(e.target.value))
                  }
                />
              </div>

              <div className="form-field">
                <label className="form-label" htmlFor="rag-topk">
                  Retrieved Document Excerpts (Top-K)
                </label>
                <input
                  id="rag-topk"
                  type="number"
                  className="input-control tabular-nums"
                  min="1"
                  max="20"
                  value={config.ragTopK}
                  onChange={(e) => updateField('ragTopK', Number(e.target.value))}
                />
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12 }}>
              <div className="form-field">
                <label className="form-label" htmlFor="session-ttl">
                  Memory Retention (Minutes)
                </label>
                <input
                  id="session-ttl"
                  type="number"
                  className="input-control tabular-nums"
                  min="5"
                  max="1440"
                  value={config.redisSessionTtlMins}
                  onChange={(e) =>
                    updateField('redisSessionTtlMins', Number(e.target.value))
                  }
                />
              </div>

              <div className="form-field">
                <label className="form-label" htmlFor="rag-engine-read">
                  Indexed Library Status
                </label>
                <input
                  id="rag-engine-read"
                  type="text"
                  className="input-control"
                  value={
                    ragMeta
                      ? `${ragMeta.documents_count} docs · ${ragMeta.embedded_chunks_count ?? 0} vectors in Qdrant (${ragMeta.embedding_model || 'gemini-embedding-2'})`
                      : 'Qdrant vector search configured'
                  }
                  readOnly
                  disabled
                />
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Tab 4: Telephony */}
      {activeTab === 'telephony' && (
        <section className="card">
          <div className="card-header">
            <div className="card-title-group">
              <h2 className="card-title">
                <PhoneForwarded size={18} color="var(--warning)" />
                Human Handoff & Phone Line Integration
              </h2>
              <p className="card-subtitle">
                Escalation rules and external telephone line connectivity
              </p>
            </div>
            {telMeta && (
              <StatusBadge
                ok={Boolean(telMeta.configured)}
                warn={!telMeta.configured}
                label={telMeta.configured ? 'Phone Line Active' : 'Not Connected'}
              />
            )}
          </div>
          <div className="card-body form-grid">
            {telMeta && (
              <div
                style={{
                  padding: '12px 14px',
                  borderRadius: 12,
                  background: telMeta.configured
                    ? 'rgba(34, 197, 94, 0.1)'
                    : 'rgba(245, 158, 11, 0.12)',
                  border: telMeta.configured
                    ? '1px solid rgba(34, 197, 94, 0.28)'
                    : '1px solid rgba(245, 158, 11, 0.3)',
                  fontSize: '0.82rem',
                  color: 'var(--text-secondary)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    {telMeta.configured ? (
                      <Radio size={16} color="var(--success)" />
                    ) : (
                      <AlertTriangle size={16} color="var(--warning)" />
                    )}
                    <span>
                      {telMeta.configured
                        ? 'Phone line integration is connected and ready for incoming customer calls.'
                        : 'Phone line integration is not connected. Web voice conversations work normally.'}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => setShowTelephonyDetails((prev) => !prev)}
                  >
                    Details {showTelephonyDetails ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                  </button>
                </div>

                {showTelephonyDetails && (
                  <div
                    style={{
                      marginTop: 10,
                      paddingTop: 10,
                      borderTop: '1px solid var(--border)',
                      fontSize: '0.78rem',
                      color: 'var(--muted)',
                    }}
                  >
                    {telMeta.configured ? (
                      <span>
                        Virtual Number: {telMeta.virtual_number || 'Configured'} · Audio Sample Rate:{' '}
                        {telMeta.sample_rate || 8000} Hz
                      </span>
                    ) : (
                      <span>
                        Optional telephony credentials are not set on the server (
                        {(telMeta.missing_fields || []).length || 0} configuration fields unset).
                      </span>
                    )}
                  </div>
                )}
              </div>
            )}

            <div className="toggle-row">
              <div>
                <div style={{ fontWeight: 600, fontSize: '0.88rem' }}>
                  Allow Human Support Transfer
                </div>
                <div style={{ fontSize: '0.76rem', color: 'var(--muted)' }}>
                  Permit agents or low-confidence fallback triggers to escalate sessions
                </div>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={config.humanTransferEnabled}
                className={`toggle-switch ${
                  config.humanTransferEnabled ? 'on' : ''
                }`}
                onClick={() =>
                  updateField('humanTransferEnabled', !config.humanTransferEnabled)
                }
              >
                <span className="toggle-thumb" />
              </button>
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="conf-threshold">
                <span>Confidence Threshold</span>
                <span className="tabular-nums">{config.transferConfidenceThreshold}</span>
              </label>
              <input
                id="conf-threshold"
                type="range"
                min="0.3"
                max="0.95"
                step="0.05"
                value={config.transferConfidenceThreshold}
                onChange={(e) =>
                  updateField(
                    'transferConfidenceThreshold',
                    parseFloat(e.target.value)
                  )
                }
              />
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="escalation-queue">
                Target Support Queue
              </label>
              <input
                id="escalation-queue"
                type="text"
                className="input-control"
                value={config.escalationQueue}
                onChange={(e) => updateField('escalationQueue', e.target.value)}
              />
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="handoff-msg">
                Handoff Announcement
              </label>
              <textarea
                id="handoff-msg"
                rows={2}
                className="textarea-control"
                value={config.escalationMessage}
                onChange={(e) => updateField('escalationMessage', e.target.value)}
              />
            </div>
          </div>
        </section>
      )}

      {/* Sticky Bottom Action Bar */}
      <div className="settings-sticky-bar">
        <span style={{ fontSize: '0.8rem', color: 'var(--muted)' }}>
          Changes apply across active voice and chat conversations.
        </span>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          {backendOnline && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={loadSettingsAndRuntime}
              disabled={refreshing}
            >
              <RefreshCw size={14} />
              {refreshing ? 'Checking...' : 'Verify Status'}
            </button>
          )}
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleReset}
          >
            <RotateCcw size={14} />
            Reset Defaults
          </button>
          <button type="submit" className="btn btn-primary btn-sm" disabled={saving}>
            <Save size={14} />
            {saving ? 'Saving...' : 'Save Configuration'}
          </button>
        </div>
      </div>
    </form>
  );
}

export default Settings;
