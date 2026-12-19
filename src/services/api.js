import axios from 'axios';

/**
 * FastAPI Backend Integration Client
 * ---------------------------------------------------------------------------
 * Configured via VITE_API_BASE_URL (defaults to local FastAPI dev server).
 * Connects to PostgreSQL-backed REST endpoints under /api/v1.
 */
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api/v1';

export function resolveBackendAssetUrl(assetPath = '/api/v1/voice/ambience.wav') {
  try {
    return new URL(assetPath, API_BASE_URL).toString();
  } catch {
    return assetPath;
  }
}

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15000,
  headers: {
    'Content-Type': 'application/json',
  },
});

apiClient.interceptors.request.use((config) => {
  const token = localStorage.getItem('heits_auth_token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    const reqUrl = error?.config?.url || '';
    const isAuthAttempt =
      reqUrl.includes('/auth/login') || reqUrl.includes('/auth/register');
    if (error?.response?.status === 401 && !isAuthAttempt) {
      try {
        localStorage.removeItem('heits_auth_token');
        localStorage.removeItem('heits_auth_user');
        if (typeof window !== 'undefined') {
          window.dispatchEvent(new CustomEvent('heits-auth-expired'));
        }
      } catch {
        // Ignore storage errors
      }
    }
    return Promise.reject(error);
  }
);

/**
 * Authentication & Security Audit API
 */
export const authApi = {
  register: (payload) => apiClient.post('/auth/register', payload),
  login: (payload) => apiClient.post('/auth/login', payload),
  logout: () => apiClient.post('/auth/logout'),
  me: () => apiClient.get('/auth/me'),
  getAuditLogs: (params = {}) => apiClient.get('/auth/audit-logs', { params }),
};

/**
 * Check FastAPI health endpoint (/health)
 */
export async function checkBackendHealth() {
  try {
    const response = await apiClient.get('/health', { timeout: 6000 });
    const dbConnected = Boolean(response.data?.database?.connected);
    const healthy = response.data?.status === 'ok' && dbConnected;
    return {
      connected: healthy,
      apiReachable: true,
      dbConnected,
      data: response.data,
      error: healthy
        ? ''
        : response.data?.database?.detail ||
          'Backend API is running, but PostgreSQL database is disconnected.',
    };
  } catch (error) {
    return {
      connected: false,
      apiReachable: false,
      dbConnected: false,
      error:
        error?.message === 'Network Error'
          ? `Cannot reach FastAPI backend (${API_BASE_URL}). Start uvicorn on port 8000.`
          : error?.message || `FastAPI backend unreachable (${API_BASE_URL}).`,
    };
  }
}

/**
 * Dashboard & Analytics API endpoints (PostgreSQL backed)
 */
export const dashboardApi = {
  getOverviewStats: () => apiClient.get('/dashboard/stats'),
  getAnalytics: (timeframe = 'daily') =>
    apiClient.get('/analytics', { params: { timeframe } }),
};

/**
 * Conversations & History API endpoints (PostgreSQL backed)
 */
export const conversationsApi = {
  listAll: (params = {}) => apiClient.get('/conversations', { params }),
  listLive: (params = {}) => apiClient.get('/conversations/live', { params }),
  listHistory: (params = {}) => apiClient.get('/conversations/history', { params }),
  getById: (conversationId) => apiClient.get(`/conversations/${conversationId}`),
  create: (payload) => apiClient.post('/conversations', payload),
  update: (conversationId, payload) =>
    apiClient.patch(`/conversations/${conversationId}`, payload),
  remove: (conversationId) => apiClient.delete(`/conversations/${conversationId}`),
  addMessage: (conversationId, payload) =>
    apiClient.post(`/conversations/${conversationId}/messages`, payload),
  upsertSummary: (conversationId, payload) =>
    apiClient.put(`/conversations/${conversationId}/summary`, payload),
  transferToHuman: (conversationId, reason) =>
    apiClient.post(`/conversations/${conversationId}/transfer`, { reason }),
};

/**
 * Customers API endpoints (PostgreSQL backed)
 */
export const customersApi = {
  list: (params = {}) => apiClient.get('/customers', { params }),
  getById: (customerId) => apiClient.get(`/customers/${customerId}`),
  create: (payload) => apiClient.post('/customers', payload),
  update: (customerId, payload) => apiClient.patch(`/customers/${customerId}`, payload),
  remove: (customerId) => apiClient.delete(`/customers/${customerId}`),
};

/**
 * Knowledge Base API endpoints (PostgreSQL + file upload)
 */
export const knowledgeBaseApi = {
  listDocuments: (params = {}) => apiClient.get('/knowledge/documents', { params }),
  uploadDocument: (file, onUploadProgress) => {
    const formData = new FormData();
    formData.append('file', file);
    return apiClient.post('/knowledge/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress,
    });
  },
  getChunks: (documentId) =>
    apiClient.get(`/knowledge/documents/${documentId}/chunks`),
  reindexDocument: (documentId) =>
    apiClient.post(`/knowledge/documents/${documentId}/reindex`),
  search: (query, topK = 4) =>
    apiClient.post('/knowledge/search', { query, top_k: topK }),
  deleteDocument: (documentId) =>
    apiClient.delete(`/knowledge/documents/${documentId}`),
};

/**
 * Voice AI Pipeline Configuration (PostgreSQL backed)
 */
export const settingsApi = {
  getSettings: () => apiClient.get('/settings'),
  getRuntimeStatus: () => apiClient.get('/settings/runtime-status'),
  updateSettings: (payload) => apiClient.put('/settings', payload),
};

/**
 * Voice Pipeline Status & Neural TTS Synthesis
 */
export const voiceApi = {
  getStatus: () => apiClient.get('/voice/status'),
  sendChat: (payload) => apiClient.post('/voice/chat', payload, { timeout: 95000 }),
  getSarvamVoices: (language = null) =>
    apiClient.get('/voice/tts/voices', {
      params: language ? { language } : {},
    }),
  transcribeAudio: (audioBlob, language = 'Auto') => {
    const formData = new FormData();
    formData.append('audio', audioBlob, 'recording.webm');
    formData.append('language', language);
    return apiClient.post('/voice/transcribe', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 60000,
    });
  },
  synthesizeSarvam: (text, language = 'English', voiceId = null, signal = undefined) =>
    apiClient.post(
      '/voice/tts',
      { text, language, voice_id: voiceId || undefined },
      { responseType: 'blob', timeout: 35000, signal }
    ),
  synthesizeTts: (text, language = 'English', voiceId = null, signal = undefined) =>
    apiClient.post(
      '/voice/tts',
      { text, language, voice_id: voiceId || undefined },
      { responseType: 'blob', timeout: 35000, signal }
    ),
};

/**
 * Sarvam Instant Voice Cloning (Admin-only, PostgreSQL voice_profiles backed)
 */
export const voiceCloningApi = {
  getStatus: () => apiClient.get('/voice-cloning/status'),
  listProfiles: () => apiClient.get('/voice-cloning/profiles'),
  createProfile: ({
    file,
    filename,
    voiceName,
    language = 'English',
    consentConfirmed = false,
    activateImmediately = true,
    style = 'conversational',
    removeBackgroundNoise = true,
  }) => {
    const formData = new FormData();
    formData.append('file', file, filename || file?.name || 'voice_sample.wav');
    formData.append('voice_name', voiceName);
    formData.append('language', language);
    formData.append('consent_confirmed', String(Boolean(consentConfirmed)));
    formData.append('activate_immediately', String(Boolean(activateImmediately)));
    if (style) formData.append('style', style);
    formData.append('remove_background_noise', String(Boolean(removeBackgroundNoise)));
    return apiClient.post('/voice-cloning/profiles', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 65000,
    });
  },
  setActive: (profileId, isActive) =>
    apiClient.post(`/voice-cloning/profiles/${profileId}/activate`, {
      is_active: Boolean(isActive),
    }),
  testSample: (profileId, { text, language = 'English', outputAudioCodec = 'mp3', pace = null }) =>
    apiClient.post(
      `/voice-cloning/profiles/${profileId}/test`,
      {
        text,
        language,
        output_audio_codec: outputAudioCodec,
        ...(pace !== null && pace !== undefined ? { pace: Number(pace) } : {}),
      },
      { responseType: 'blob', timeout: 45000 }
    ),
  deleteProfile: (profileId) => apiClient.delete(`/voice-cloning/profiles/${profileId}`),
};

/**
 * Incoming Telephone Calls (Exotel Telephony + PostgreSQL)
 */
export const callsApi = {
  getStatus: () => apiClient.get('/calls/status'),
  list: (params = {}) => apiClient.get('/calls', { params }),
  getById: (callId) => apiClient.get(`/calls/${callId}`),
  getTranscript: (callId) => apiClient.get(`/calls/${callId}/transcript`),
  getSummary: (callId) => apiClient.get(`/calls/${callId}/summary`),
};

export default apiClient;
