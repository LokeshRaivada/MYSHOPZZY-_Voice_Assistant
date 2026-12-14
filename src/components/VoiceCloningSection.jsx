import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AudioWaveform,
  CheckCircle2,
  Mic,
  Play,
  ShieldCheck,
  Square,
  Trash2,
  Upload,
  Volume2,
  X,
} from 'lucide-react';
import { voiceCloningApi } from '../services/api';
import {
  convertRecordedBlobToWav,
  formatAudioDuration,
  readAudioFileDuration,
} from '../services/voiceRecorder';

const SAMPLE_PROMPTS = {
  English:
    'Hello! Welcome to MyShopzzy. I can help you launch your online store and recommend the best plan for your business.',
  Telugu:
    'హలో అండి! మై షాప్ జీకి స్వాగతం. మీ బిజినెస్ కోసం ఆన్‌లైన్ స్టోర్ క్రియేట్ చేయడంలో నేను హెల్ప్ చేస్తాను.',
  Hindi:
    'नमस्ते जी! माय शॉप ज़ी में आपका स्वागत है। मैं आपका ऑनलाइन स्टोर शुरू करने और सही प्लान चुनने में मदद कर सकता हूँ।',
};

export function VoiceCloningSection({ backendOnline, onNotify, speechPace = null }) {
  const [cloningStatus, setCloningStatus] = useState(null);
  const [profiles, setProfiles] = useState([]);
  const [loadingProfiles, setLoadingProfiles] = useState(false);

  // Recorder & uploaded clip state
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [clipBlob, setClipBlob] = useState(null);
  const [clipName, setClipName] = useState('');
  const [clipDuration, setClipDuration] = useState(null);
  const [clipPreviewUrl, setClipPreviewUrl] = useState('');

  // Form state
  const [voiceName, setVoiceName] = useState('My Personal Voice');
  const [refLanguage, setRefLanguage] = useState('English');
  const [cloneStyle, setCloneStyle] = useState('conversational');
  const [consentConfirmed, setConsentConfirmed] = useState(false);
  const [activateOnSave, setActivateOnSave] = useState(true);
  const [creating, setCreating] = useState(false);
  const [statusMessage, setStatusMessage] = useState('');

  // Sample test playback state
  const [selectedTestProfileId, setSelectedTestProfileId] = useState('');
  const [testLanguage, setTestLanguage] = useState('English');
  const [testText, setTestText] = useState(SAMPLE_PROMPTS.English);
  const [testingSample, setTestingSample] = useState(false);
  const [testAudioUrl, setTestAudioUrl] = useState('');

  // Activate / Delete actions
  const [busyProfileId, setBusyProfileId] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState('');

  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const recordedChunksRef = useRef([]);
  const timerRef = useRef(null);
  const recordSecondsRef = useRef(0);
  const fileInputRef = useRef(null);

  const loadCloningData = useCallback(async () => {
    if (!backendOnline) return;
    setLoadingProfiles(true);
    try {
      const [statusRes, profilesRes] = await Promise.all([
        voiceCloningApi.getStatus(),
        voiceCloningApi.listProfiles(),
      ]);
      setCloningStatus(statusRes.data);
      const items = profilesRes.data?.items || [];
      setProfiles(items);
      if (items.length > 0) {
        const active = items.find((p) => p.is_active) || items[0];
        setSelectedTestProfileId((prev) =>
          prev && items.some((p) => p.id === prev) ? prev : active.id
        );
      } else {
        setSelectedTestProfileId('');
      }
    } catch (err) {
      const msg = err?.response?.data?.error?.message || err.message;
      setStatusMessage(`Unable to load voice cloning profiles: ${msg}`);
    } finally {
      setLoadingProfiles(false);
    }
  }, [backendOnline]);

  useEffect(() => {
    loadCloningData();
  }, [loadCloningData]);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      }
      if (clipPreviewUrl) URL.revokeObjectURL(clipPreviewUrl);
      if (testAudioUrl) URL.revokeObjectURL(testAudioUrl);
    };
  }, [clipPreviewUrl, testAudioUrl]);

  const setPreparedClip = (blob, filename, durationSecs) => {
    if (clipPreviewUrl) URL.revokeObjectURL(clipPreviewUrl);
    const nextUrl = URL.createObjectURL(blob);
    setClipBlob(blob);
    setClipName(filename);
    setClipDuration(durationSecs);
    setClipPreviewUrl(nextUrl);
  };

  const clearPreparedClip = () => {
    if (clipPreviewUrl) URL.revokeObjectURL(clipPreviewUrl);
    setClipBlob(null);
    setClipName('');
    setClipDuration(null);
    setClipPreviewUrl('');
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const startMicRecording = async () => {
    if (!navigator?.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      onNotify?.('Microphone recording is not supported in this browser.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      mediaStreamRef.current = stream;
      recordedChunksRef.current = [];
      recordSecondsRef.current = 0;
      setRecordingSeconds(0);

      const recorder = new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          recordedChunksRef.current.push(ev.data);
        }
      };

      recorder.onstop = async () => {
        if (timerRef.current) {
          clearInterval(timerRef.current);
          timerRef.current = null;
        }
        stream.getTracks().forEach((t) => t.stop());
        mediaStreamRef.current = null;
        setIsRecording(false);

        try {
          const rawBlob = new Blob(recordedChunksRef.current, {
            type: recorder.mimeType || 'audio/webm',
          });
          const { blob: wavBlob, durationSeconds } = await convertRecordedBlobToWav(rawBlob);
          const finalDur = durationSeconds || recordSecondsRef.current;
          setPreparedClip(wavBlob, 'personal_recording.wav', finalDur);
          setStatusMessage(
            `Recorded ${formatAudioDuration(finalDur)} WAV sample. Preview it below before cloning.`
          );
        } catch (err) {
          onNotify?.(`Failed to encode microphone recording as WAV: ${err.message}`);
        }
      };

      recorder.start(250);
      setIsRecording(true);
      timerRef.current = setInterval(() => {
        recordSecondsRef.current += 1;
        setRecordingSeconds(recordSecondsRef.current);
      }, 1000);
    } catch (err) {
      onNotify?.(`Microphone access denied or unavailable: ${err.message}`);
    }
  };

  const stopMicRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const ext = file.name.split('.').pop()?.toLowerCase() || '';
    if (!['wav', 'mp3'].includes(ext)) {
      onNotify?.('Only WAV and MP3 audio recordings are supported for voice cloning.');
      e.target.value = '';
      return;
    }
    const durationSecs = await readAudioFileDuration(file);
    setPreparedClip(file, file.name, durationSecs);
    setStatusMessage(`Loaded "${file.name}". Preview and confirm ownership below.`);
  };

  const handleCreateClonedVoice = async () => {
    if (!clipBlob) {
      onNotify?.('Record or upload a WAV/MP3 sample first.');
      return;
    }
    if (!voiceName.trim()) {
      onNotify?.('Please enter a name for your voice profile.');
      return;
    }
    if (!consentConfirmed) {
      onNotify?.('Please confirm voice ownership and consent before creating a clone.');
      return;
    }

    setCreating(true);
    setStatusMessage('Uploading sample and creating Sarvam voice clone...');
    try {
      const res = await voiceCloningApi.createProfile({
        file: clipBlob,
        filename: clipName || 'voice_sample.wav',
        voiceName: voiceName.trim(),
        language: refLanguage,
        consentConfirmed,
        activateImmediately: activateOnSave,
        style: cloneStyle,
      });
      const created = res.data?.profile;
      setStatusMessage(
        `Created cloned voice "${created?.voice_name}" (${created?.provider_voice_id}).`
      );
      onNotify?.(`Cloned voice "${created?.voice_name}" saved to PostgreSQL.`);
      clearPreparedClip();
      setConsentConfirmed(false);
      await loadCloningData();
    } catch (err) {
      const msg = err?.response?.data?.error?.message || err.message;
      setStatusMessage(`Voice cloning failed: ${msg}`);
      onNotify?.(`Voice cloning failed: ${msg}`);
    } finally {
      setCreating(false);
    }
  };

  const handleToggleActive = async (profile) => {
    setBusyProfileId(profile.id);
    try {
      const nextActive = !profile.is_active;
      await voiceCloningApi.setActive(profile.id, nextActive);
      onNotify?.(
        nextActive
          ? `Activated "${profile.voice_name}".`
          : `Deactivated "${profile.voice_name}" (Bulbul v4 Flash default).`
      );
      await loadCloningData();
    } catch (err) {
      const msg = err?.response?.data?.error?.message || err.message;
      onNotify?.(`Failed to update voice profile: ${msg}`);
    } finally {
      setBusyProfileId('');
    }
  };

  const handleDeleteProfile = async (profile) => {
    setBusyProfileId(profile.id);
    try {
      await voiceCloningApi.deleteProfile(profile.id);
      setConfirmDeleteId('');
      onNotify?.(`Deleted cloned voice "${profile.voice_name}".`);
      await loadCloningData();
    } catch (err) {
      const msg = err?.response?.data?.error?.message || err.message;
      onNotify?.(`Failed to delete voice profile: ${msg}`);
    } finally {
      setBusyProfileId('');
    }
  };

  const handleLanguageChange = (nextLang) => {
    const prevDefault = SAMPLE_PROMPTS[testLanguage];
    setTestLanguage(nextLang);
    if (!testText.trim() || testText === prevDefault) {
      setTestText(SAMPLE_PROMPTS[nextLang] || SAMPLE_PROMPTS.English);
    }
  };

  const handleTestSample = async () => {
    if (!selectedTestProfileId) {
      onNotify?.('Create or select a saved voice profile first.');
      return;
    }
    if (!testText.trim()) {
      onNotify?.('Enter text to synthesize a sample preview.');
      return;
    }
    setTestingSample(true);
    try {
      const res = await voiceCloningApi.testSample(selectedTestProfileId, {
        text: testText.trim(),
        language: testLanguage,
        outputAudioCodec: 'mp3',
        pace: speechPace,
      });
      if (testAudioUrl) URL.revokeObjectURL(testAudioUrl);
      const mime = res?.headers?.['content-type'] || 'audio/mpeg';
      const url = URL.createObjectURL(new Blob([res.data], { type: mime }));
      setTestAudioUrl(url);
      onNotify?.(`Generated ${testLanguage} preview in your cloned voice.`);
    } catch (err) {
      let msg = err.message;
      if (err?.response?.data instanceof Blob) {
        try {
          const parsed = JSON.parse(await err.response.data.text());
          msg = parsed?.error?.message || msg;
        } catch {
          // Ignore non-JSON blob error
        }
      } else {
        msg = err?.response?.data?.error?.message || msg;
      }
      onNotify?.(`Sample generation failed: ${msg}`);
    } finally {
      setTestingSample(false);
    }
  };

  const activeProfile = profiles.find((p) => p.is_active);
  const cloningReady = Boolean(cloningStatus?.cloning_ready);

  return (
    <section className="card" style={{ marginTop: 16 }}>
      <div className="card-header">
        <div className="card-title-group">
          <h2 className="card-title">
            <AudioWaveform size={18} color="var(--primary)" />
            Personal Voice Cloning (Sarvam Instant Clone)
          </h2>
          <p className="card-subtitle">
            Record or upload a clean WAV/MP3 sample of your own voice, preview it, and test EN/TE/HI playback
          </p>
        </div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          <span className={`badge ${cloningReady ? 'badge-emerald' : 'badge-amber'}`}>
            {cloningReady ? 'Sarvam Cloning Ready' : 'Missing SARVAM_API_KEY'}
          </span>
          {activeProfile && (
            <span className="badge badge-blue">Active: {activeProfile.voice_name}</span>
          )}
        </div>
      </div>

      <div className="card-body form-grid">
        {/* Step 1: Capture or Upload Audio */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
          <div className="form-field">
            <label className="form-label" htmlFor="clone-voice-name">
              Voice Profile Name
            </label>
            <input
              id="clone-voice-name"
              type="text"
              className="input-control"
              maxLength={100}
              value={voiceName}
              onChange={(e) => setVoiceName(e.target.value)}
              placeholder="e.g. Lokesh Personal Voice"
            />
          </div>

          <div className="form-field">
            <label className="form-label" htmlFor="clone-ref-lang">
              Reference Recording Language
            </label>
            <select
              id="clone-ref-lang"
              className="select-control"
              value={refLanguage}
              onChange={(e) => setRefLanguage(e.target.value)}
            >
              <option value="English">English (en-IN)</option>
              <option value="Telugu">Telugu (te-IN)</option>
              <option value="Hindi">Hindi (hi-IN)</option>
            </select>
          </div>

          <div className="form-field">
            <label className="form-label" htmlFor="clone-style">
              Speaking Style
            </label>
            <select
              id="clone-style"
              className="select-control"
              value={cloneStyle}
              onChange={(e) => setCloneStyle(e.target.value)}
            >
              <option value="conversational">Conversational</option>
              <option value="sales">Sales & Support</option>
              <option value="audiobooks">Narration / Clear</option>
              <option value="entertainment">Expressive</option>
            </select>
          </div>
        </div>

        {/* Mic Recorder & Upload Controls */}
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          {!isRecording ? (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={startMicRecording}
            >
              <Mic size={14} />
              Record My Voice
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-danger-solid btn-sm"
              onClick={stopMicRecording}
            >
              <Square size={14} />
              Stop Recording ({formatAudioDuration(recordingSeconds)})
            </button>
          )}

          <label className="btn btn-secondary btn-sm" style={{ cursor: 'pointer', margin: 0 }}>
            <Upload size={14} />
            Upload WAV / MP3
            <input
              ref={fileInputRef}
              type="file"
              accept=".wav,.mp3,audio/wav,audio/mpeg"
              onChange={handleFileUpload}
              style={{ display: 'none' }}
            />
          </label>

          {clipBlob && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={clearPreparedClip}
            >
              <X size={14} />
              Clear Sample
            </button>
          )}
        </div>

        {/* Audio Preview Before Creation */}
        {clipPreviewUrl && (
          <div
            style={{
              padding: 12,
              borderRadius: 10,
              background: 'var(--bg-subtle)',
              border: '1px solid var(--border)',
              display: 'grid',
              gap: 8,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, fontSize: '0.82rem' }}>
              <span>
                <strong>Selected Sample:</strong> {clipName}
              </span>
              <span className="tabular-nums" style={{ color: 'var(--muted)' }}>
                {clipDuration !== null ? `Duration: ${formatAudioDuration(clipDuration)} · ` : ''}
                {Math.max(1, Math.round(clipBlob.size / 1024))} KB
              </span>
            </div>
            <audio controls src={clipPreviewUrl} style={{ width: '100%', height: 36 }} />
          </div>
        )}

        {/* Ownership & Consent + Activation Checkbox */}
        <div style={{ display: 'grid', gap: 8 }}>
          <label
            style={{
              display: 'flex',
              alignItems: 'flex-start',
              gap: 10,
              fontSize: '0.83rem',
              cursor: 'pointer',
              padding: '10px 12px',
              borderRadius: 8,
              background: 'var(--bg-subtle)',
              border: '1px solid var(--border)',
            }}
          >
            <input
              type="checkbox"
              checked={consentConfirmed}
              onChange={(e) => setConsentConfirmed(e.target.checked)}
              style={{ marginTop: 3 }}
            />
            <span>
              <ShieldCheck size={14} style={{ verticalAlign: 'middle', marginRight: 6, color: 'var(--primary)' }} />
              <strong>Voice Ownership & Consent:</strong> I confirm that this recording is my own voice
              (or I have explicit permission) and I consent to create a personal cloned voice profile.
            </span>
          </label>

          <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.82rem', cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={activateOnSave}
              onChange={(e) => setActivateOnSave(e.target.checked)}
            />
            <span>Mark newly created voice as my active personal voice profile</span>
          </label>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            disabled={creating || !clipBlob || !voiceName.trim() || !consentConfirmed}
            onClick={handleCreateClonedVoice}
          >
            <CheckCircle2 size={14} />
            {creating ? 'Cloning Voice...' : 'Create Cloned Voice'}
          </button>
          {statusMessage && (
            <span style={{ fontSize: '0.8rem', color: 'var(--muted)' }}>{statusMessage}</span>
          )}
        </div>

        {/* Saved Profiles List */}
        <div style={{ borderTop: '1px solid var(--border)', paddingTop: 14 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <strong style={{ fontSize: '0.88rem' }}>
              Saved Voice Profiles ({profiles.length})
            </strong>
            {loadingProfiles && (
              <span style={{ fontSize: '0.76rem', color: 'var(--muted)' }}>Refreshing...</span>
            )}
          </div>

          {profiles.length === 0 ? (
            <div style={{ fontSize: '0.82rem', color: 'var(--muted)', padding: '8px 0' }}>
              No personal cloned voices saved yet. Record or upload a 10-30s clean clip above to create one.
            </div>
          ) : (
            <div style={{ display: 'grid', gap: 8 }}>
              {profiles.map((p) => (
                <div
                  key={p.id}
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    flexWrap: 'wrap',
                    gap: 10,
                    padding: '10px 12px',
                    borderRadius: 10,
                    background: 'var(--bg-subtle)',
                    border: p.is_active ? '1px solid var(--primary)' : '1px solid var(--border)',
                  }}
                >
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <strong style={{ fontSize: '0.88rem' }}>{p.voice_name}</strong>
                      <span className={`badge ${p.is_active ? 'badge-emerald' : 'badge-slate'}`}>
                        {p.is_active ? 'Active' : 'Inactive'}
                      </span>
                      <span className="badge badge-blue">{p.status}</span>
                    </div>
                    <div style={{ fontSize: '0.76rem', color: 'var(--muted)', marginTop: 2 }}>
                      ID: <code className="tabular-nums">{p.provider_voice_id}</code> · Ref: {p.reference_language}
                    </div>
                  </div>

                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={busyProfileId === p.id}
                      onClick={() => handleToggleActive(p)}
                    >
                      {p.is_active ? 'Deactivate' : 'Set Active'}
                    </button>

                    {confirmDeleteId === p.id ? (
                      <>
                        <button
                          type="button"
                          className="btn btn-danger-solid btn-sm"
                          disabled={busyProfileId === p.id}
                          onClick={() => handleDeleteProfile(p)}
                        >
                          Confirm Delete
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => setConfirmDeleteId('')}
                        >
                          Cancel
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className="btn btn-danger btn-sm"
                        disabled={busyProfileId === p.id}
                        onClick={() => setConfirmDeleteId(p.id)}
                      >
                        <Trash2 size={14} />
                        Delete
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Sample Speech Preview Player (EN / TE / HI) */}
        {profiles.length > 0 && (
          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 14, display: 'grid', gap: 10 }}>
            <strong style={{ fontSize: '0.88rem', display: 'flex', alignItems: 'center', gap: 6 }}>
              <Volume2 size={15} color="var(--accent)" />
              Test Cloned Voice Sample (English / Telugu / Hindi)
            </strong>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 10 }}>
              <div className="form-field">
                <label className="form-label" htmlFor="test-profile-select">
                  Voice Profile
                </label>
                <select
                  id="test-profile-select"
                  className="select-control"
                  value={selectedTestProfileId}
                  onChange={(e) => setSelectedTestProfileId(e.target.value)}
                >
                  {profiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.voice_name} ({p.is_active ? 'Active' : 'Saved'})
                    </option>
                  ))}
                </select>
              </div>

              <div className="form-field">
                <label className="form-label" htmlFor="test-lang-select">
                  Output Language
                </label>
                <select
                  id="test-lang-select"
                  className="select-control"
                  value={testLanguage}
                  onChange={(e) => handleLanguageChange(e.target.value)}
                >
                  <option value="English">English (en-IN)</option>
                  <option value="Telugu">Telugu (te-IN)</option>
                  <option value="Hindi">Hindi (hi-IN)</option>
                </select>
              </div>
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="test-sample-text">
                Sample Text
              </label>
              <textarea
                id="test-sample-text"
                rows={2}
                className="textarea-control"
                value={testText}
                onChange={(e) => setTestText(e.target.value)}
              />
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                disabled={testingSample || !selectedTestProfileId}
                onClick={handleTestSample}
              >
                <Play size={14} />
                {testingSample ? 'Generating Speech...' : `Generate ${testLanguage} Sample`}
              </button>
            </div>

            {testAudioUrl && (
              <audio controls autoPlay src={testAudioUrl} style={{ width: '100%', height: 36 }} />
            )}
          </div>
        )}
      </div>
    </section>
  );
}

export default VoiceCloningSection;
