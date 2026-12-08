/**
 * WebSocket Client for Real-Time Voice AI Communication
 * ---------------------------------------------------------------------------
 * Connects to FastAPI /ws/voice with automatic reconnection while an active
 * voice session is running.
 */

const DEFAULT_WS_URL =
  import.meta.env.VITE_WS_URL || 'ws://127.0.0.1:8000/ws/voice';

export class VoiceWebSocketClient {
  constructor(url = DEFAULT_WS_URL) {
    this.url = url;
    this.socket = null;
    this.listeners = new Map();
    this.status = 'standby'; // 'standby' | 'connecting' | 'connected' | 'reconnecting' | 'disconnected' | 'error'
    this.shouldReconnect = false;
    this.reconnectAttempts = 0;
    this.reconnectTimer = null;
    this.lastParams = {};
  }

  on(event, handler) {
    if (!this.listeners.has(event)) {
      this.listeners.set(event, new Set());
    }
    this.listeners.get(event).add(handler);
    return () => this.off(event, handler);
  }

  off(event, handler) {
    const handlers = this.listeners.get(event);
    if (handlers) {
      handlers.delete(handler);
    }
  }

  emit(event, payload) {
    const handlers = this.listeners.get(event);
    if (handlers) {
      handlers.forEach((handler) => handler(payload));
    }
  }

  connect(sessionParams = {}, { autoReconnect = true } = {}) {
    if (typeof WebSocket === 'undefined') {
      this.status = 'error';
      this.emit('status', { status: 'error', reason: 'WebSocket unsupported' });
      return;
    }

    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }

    if (this.socket && this.socket.readyState <= WebSocket.OPEN) {
      this.socket.onclose = null;
      this.socket.close();
    }

    this.shouldReconnect = autoReconnect;
    this.lastParams = { ...sessionParams };

    const token =
      sessionParams.token ||
      (typeof localStorage !== 'undefined'
        ? localStorage.getItem('heits_auth_token')
        : null);
    const mergedParams = { ...sessionParams, ...(token ? { token } : {}) };

    const cleanParams = Object.fromEntries(
      Object.entries(mergedParams).filter(([, v]) => v !== undefined && v !== null && v !== '')
    );
    const query = new URLSearchParams(cleanParams).toString();
    const targetUrl = query ? `${this.url}?${query}` : this.url;

    this.status = this.reconnectAttempts > 0 ? 'reconnecting' : 'connecting';
    this.emit('status', { status: this.status, url: targetUrl });

    try {
      this.socket = new WebSocket(targetUrl);

      this.socket.onopen = () => {
        this.reconnectAttempts = 0;
        this.status = 'connected';
        this.emit('status', { status: 'connected', url: targetUrl });
      };

      this.socket.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          this.emit('message', data);
          if (data?.type) {
            this.emit(data.type, data);
          }
        } catch {
          this.emit('audio', event.data);
        }
      };

      this.socket.onerror = () => {
        this.emit('status', {
          status: 'error',
          reason: 'WebSocket connection error',
        });
      };

      this.socket.onclose = (closeEvent) => {
        this.socket = null;
        if (closeEvent.code === 4401 || closeEvent.code === 4403) {
          this.shouldReconnect = false;
          this.status = 'error';
          this.emit('status', {
            status: 'error',
            reason:
              closeEvent.code === 4401
                ? 'WebSocket authentication required or expired.'
                : 'Access denied to this conversation.',
          });
          return;
        }
        if (this.shouldReconnect && closeEvent.code !== 1000 && this.reconnectAttempts < 4) {
          this.reconnectAttempts += 1;
          const delayMs = Math.min(8000, 1000 * 2 ** (this.reconnectAttempts - 1));
          this.status = 'reconnecting';
          this.emit('status', {
            status: 'reconnecting',
            attempt: this.reconnectAttempts,
          });
          this.reconnectTimer = setTimeout(() => {
            if (this.shouldReconnect) {
              this.connect(this.lastParams, { autoReconnect: true });
            }
          }, delayMs);
        } else {
          this.status = 'disconnected';
          this.emit('status', { status: 'disconnected' });
        }
      };
    } catch (err) {
      this.status = 'error';
      this.emit('status', { status: 'error', reason: err.message });
    }
  }

  updateParams(nextParams = {}) {
    this.lastParams = { ...this.lastParams, ...nextParams };
  }

  sendJson(payload) {
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }

  sendAudioChunk(audioBuffer) {
    if (this.socket && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(audioBuffer);
      return true;
    }
    return false;
  }

  disconnect() {
    this.shouldReconnect = false;
    this.reconnectAttempts = 0;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.socket) {
      this.socket.onclose = null;
      this.socket.close(1000, 'Client ended session');
      this.socket = null;
    }
    this.status = 'standby';
    this.emit('status', { status: 'standby' });
  }
}

export const voiceWsClient = new VoiceWebSocketClient();
export default voiceWsClient;
