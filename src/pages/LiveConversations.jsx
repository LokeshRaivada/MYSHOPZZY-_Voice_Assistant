import React, { useState, useEffect, useCallback } from 'react';
import { Radio, PhoneForwarded, Info, RefreshCw, Copy, Check } from 'lucide-react';
import ConversationPanel from '../components/ConversationPanel';
import CustomerPanel from '../components/CustomerPanel';
import BackendOfflineNotice from '../components/BackendOfflineNotice';
import { conversationsApi } from '../services/api';

function formatLiveDuration(sec) {
  const rounded = Math.max(0, Math.round(sec || 0));
  return `${Math.floor(rounded / 60)}m ${rounded % 60}s`;
}

function extractTime(iso) {
  if (!iso) return 'Now';
  const match = String(iso).match(/T(\d{2}:\d{2})/);
  return match ? match[1] : String(iso).slice(11, 16);
}

export function LiveConversations({
  onNotify,
  backendOnline,
  backendError = '',
  retryingConnection = false,
  onRetryConnection,
}) {
  const [sessions, setSessions] = useState([]);
  const [selectedSessionId, setSelectedSessionId] = useState('');
  const [selectedMessages, setSelectedMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [copiedId, setCopiedId] = useState(null);

  const loadLiveSessions = useCallback(async () => {
    if (!backendOnline) {
      setSessions([]);
      setSelectedSessionId('');
      setSelectedMessages([]);
      return;
    }

    setLoading(true);
    try {
      const res = await conversationsApi.listLive({ limit: 50 });
      const mapped = (res.data?.items || []).map((c) => {
        const startTime = extractTime(c.started_at);
        return {
          id: c.id,
          startedTime: startTime,
          customer: {
            id: String(c.customer_id),
            name: `Web Visitor · ${startTime}`,
            phone: null,
            status: 'Active Session',
            preferredLanguage: c.language,
            enquiryCategory: c.enquiry_category || 'General Enquiry',
            previousSummary: `Started at ${startTime}`,
            isLiveProfile: true,
          },
          channel: c.channel,
          state: c.status,
          duration: formatLiveDuration(c.duration_seconds),
          language: c.language,
          messages: [],
        };
      });
      setSessions(mapped);
      if (mapped.length > 0) {
        setSelectedSessionId((prev) =>
          mapped.some((m) => m.id === prev) ? prev : mapped[0].id
        );
      } else {
        setSelectedSessionId('');
        setSelectedMessages([]);
      }
    } catch (err) {
      onNotify?.(`Could not load active sessions: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }, [backendOnline, onNotify]);

  useEffect(() => {
    loadLiveSessions();
  }, [loadLiveSessions]);

  useEffect(() => {
    if (!backendOnline || !selectedSessionId) return;
    let active = true;
    conversationsApi
      .getById(selectedSessionId)
      .then((res) => {
        if (!active) return;
        const msgs = (res.data?.messages || []).map((m) => ({
          id: m.id,
          speaker: m.speaker === 'customer' ? 'Customer' : 'MyShopzzy AI',
          text: m.content,
          timestamp: (m.recorded_at || '').slice(11, 16),
        }));
        setSelectedMessages(msgs);
      })
      .catch(() => {
        if (active) setSelectedMessages([]);
      });
    return () => {
      active = false;
    };
  }, [backendOnline, selectedSessionId]);

  const activeSession =
    sessions.find((s) => s.id === selectedSessionId) || sessions[0] || null;

  const displayedMessages = backendOnline
    ? selectedMessages
    : activeSession?.messages || [];

  const handleCopySessionId = (e, sessionId) => {
    e.stopPropagation();
    const val = String(sessionId || '');
    if (!val || typeof navigator === 'undefined' || !navigator.clipboard) return;
    navigator.clipboard
      .writeText(val)
      .then(() => {
        setCopiedId(val);
        setTimeout(() => setCopiedId((prev) => (prev === val ? null : prev)), 1600);
      })
      .catch(() => {});
  };

  const handleTransfer = async () => {
    if (!activeSession || !backendOnline) return;
    try {
      await conversationsApi.transferToHuman(activeSession.id, 'Operator escalation');
      setSessions((prev) => prev.filter((s) => s.id !== activeSession.id));
      onNotify?.('Conversation transferred to human support.');
    } catch (err) {
      onNotify?.(`Transfer failed: ${err.message}`);
    }
  };

  if (!backendOnline) {
    return (
      <BackendOfflineNotice
        title="Live conversations unavailable"
        message={
          backendError ||
          'Connect to the backend server to monitor active voice and chat sessions in real time.'
        }
        onRetry={onRetryConnection}
        retrying={retryingConnection}
      />
    );
  }

  return (
    <div>
      <div className="demo-banner">
        <div className="demo-banner-left">
          <span className="demo-tag">
            <Info size={12} /> Live Queue
          </span>
          <span>Monitor ongoing customer voice and chat sessions in real time.</span>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={loadLiveSessions}
            disabled={loading}
          >
            <RefreshCw size={14} />
            Refresh
          </button>
          {activeSession && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleTransfer}
            >
              <PhoneForwarded size={15} />
              Transfer to Human
            </button>
          )}
        </div>
      </div>

      {loading && sessions.length === 0 ? (
        <section className="card">
          <div className="card-body" style={{ display: 'grid', gap: 14 }}>
            <div className="skeleton-line lg" />
            <div className="skeleton-line" />
            <div className="skeleton-line" />
          </div>
        </section>
      ) : !activeSession ? (
        <section className="card">
          <div className="empty-state">
            <Radio size={28} color="var(--primary)" />
            <strong>No active conversations right now</strong>
            <span>
              Live voice and chat sessions will appear here automatically when customers connect.
            </span>
            {backendOnline && (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={loadLiveSessions}
              >
                <RefreshCw size={14} /> Check Again
              </button>
            )}
          </div>
        </section>
      ) : (
        <div className="live-sessions-layout">
          <section className="card" aria-label="Active Live Sessions">
            <div className="card-header">
              <div className="card-title-group">
                <h2 className="card-title">
                  <Radio size={18} color="var(--success)" />
                  Active Queue ({sessions.length})
                </h2>
                <p className="card-subtitle">Select an active session</p>
              </div>
            </div>
            <div>
              {sessions.map((session) => (
                <div
                  key={session.id}
                  role="button"
                  tabIndex={0}
                  className={`session-list-item ${
                    session.id === activeSession.id ? 'active' : ''
                  }`}
                  onClick={() => setSelectedSessionId(session.id)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      setSelectedSessionId(session.id);
                    }
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                    <strong style={{ fontSize: '0.88rem' }}>{session.customer.name}</strong>
                    <span className="tabular-nums" style={{ fontSize: '0.75rem', color: 'var(--muted)' }}>
                      {session.duration}
                    </span>
                  </div>
                  <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                    {session.customer.enquiryCategory}
                  </div>
                  <div
                    className="copy-id-row"
                    style={{ justifyContent: 'space-between', width: '100%', marginTop: 2 }}
                  >
                    <div style={{ display: 'flex', gap: 6 }}>
                      <span className="badge badge-blue">{session.state}</span>
                      <span className="badge badge-slate">{session.language}</span>
                    </div>
                    <button
                      type="button"
                      className="copy-id-btn"
                      onClick={(e) => handleCopySessionId(e, session.id)}
                      title={`Copy session ID (${session.id})`}
                      aria-label="Copy session ID"
                    >
                      {copiedId === String(session.id) ? (
                        <Check size={11} color="var(--success)" />
                      ) : (
                        <Copy size={11} />
                      )}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </section>

          <ConversationPanel
            topics={[]}
            activeTopicId=""
            onSelectTopic={() => {}}
            messages={displayedMessages}
            isListening={activeSession.state === 'Listening' || activeSession.state === 'listening'}
            isMuted={false}
            backendOnline={backendOnline}
          />

          <CustomerPanel customer={activeSession.customer} />
        </div>
      )}
    </div>
  );
}

export default LiveConversations;
