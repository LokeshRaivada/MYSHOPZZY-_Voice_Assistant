import React, { useState, useEffect, useCallback, useMemo } from 'react';
import {
  PhoneIncoming,
  PhoneCall,
  CheckCircle2,
  PhoneMissed,
  RefreshCw,
  Activity,
  Globe,
  Clock,
  Cpu,
  Search,
  Eye,
  X,
  Info,
  AlertTriangle,
} from 'lucide-react';
import StatCard from '../components/StatCard';
import BackendOfflineNotice from '../components/BackendOfflineNotice';
import { callsApi } from '../services/api';

function formatCallDuration(seconds) {
  const s = Math.max(0, Math.round(seconds || 0));
  const mins = String(Math.floor(s / 60)).padStart(2, '0');
  const rem = String(s % 60).padStart(2, '0');
  return `${mins}m ${rem}s`;
}

export function IncomingCalls({
  searchQuery = '',
  backendOnline = false,
  backendError = '',
  retryingConnection = false,
  onRetryConnection,
  onNotify,
}) {
  const [telephonyStatus, setTelephonyStatus] = useState(null);
  const [stats, setStats] = useState({
    total_incoming_calls: 0,
    active_calls: 0,
    completed_calls: 0,
    missed_calls: 0,
  });
  const [calls, setCalls] = useState([]);
  const [activeCallDetail, setActiveCallDetail] = useState(null);
  const [selectedCallModal, setSelectedCallModal] = useState(null);
  const [localSearch, setLocalSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('All');
  const [loading, setLoading] = useState(false);

  const loadCallsData = useCallback(async () => {
    if (!backendOnline) return;
    setLoading(true);
    try {
      const [statusRes, listRes] = await Promise.all([
        callsApi.getStatus(),
        callsApi.list({ limit: 100 }),
      ]);
      setTelephonyStatus(statusRes.data);
      if (listRes.data?.stats) {
        setStats(listRes.data.stats);
      }
      const items = listRes.data?.items || [];
      setCalls(items);

      const liveCall = items.find(
        (c) => c.status === 'in_progress' || c.status === 'ringing'
      );
      if (liveCall) {
        const detailRes = await callsApi.getById(liveCall.id);
        setActiveCallDetail(detailRes.data);
      } else {
        setActiveCallDetail(null);
      }
    } catch (err) {
      onNotify?.(`Could not load incoming calls: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }, [backendOnline, onNotify]);

  useEffect(() => {
    loadCallsData();
  }, [loadCallsData]);

  // Poll every 3 seconds while an incoming call is active
  useEffect(() => {
    if (!backendOnline || stats.active_calls === 0) return;
    const timer = setInterval(() => {
      loadCallsData();
    }, 3000);
    return () => clearInterval(timer);
  }, [backendOnline, stats.active_calls, loadCallsData]);

  const handleViewCall = async (call) => {
    try {
      const res = await callsApi.getById(call.id);
      setSelectedCallModal(res.data);
    } catch (err) {
      onNotify?.(`Failed to load call transcript: ${err.message}`);
    }
  };

  const combinedQuery = (localSearch || searchQuery).trim().toLowerCase();
  const filteredCalls = useMemo(() => {
    return calls.filter((c) => {
      const matchesStatus =
        statusFilter === 'All' || c.status.toLowerCase() === statusFilter.toLowerCase();
      const matchesSearch =
        !combinedQuery ||
        (c.caller_number || '').toLowerCase().includes(combinedQuery) ||
        (c.exotel_call_sid || '').toLowerCase().includes(combinedQuery) ||
        (c.selected_language || '').toLowerCase().includes(combinedQuery) ||
        (c.summary?.summary_text || '').toLowerCase().includes(combinedQuery);
      return matchesStatus && matchesSearch;
    });
  }, [calls, statusFilter, combinedQuery]);

  const providerConfigured = Boolean(telephonyStatus?.configured);

  if (!backendOnline) {
    return (
      <BackendOfflineNotice
        title="Incoming calls monitor unavailable"
        message={
          backendError ||
          'Start the FastAPI backend and PostgreSQL database to monitor incoming telephony calls.'
        }
        onRetry={onRetryConnection}
        retrying={retryingConnection}
      />
    );
  }

  return (
    <div>
      {/* Exotel Telephony Configuration Status Banner */}
      <div className="demo-banner">
        <div className="demo-banner-left">
          <span className="demo-tag">
            {providerConfigured ? <Info size={12} /> : <AlertTriangle size={12} />}{' '}
            {providerConfigured ? 'Phone Line Connected' : 'Phone Line Not Configured'}
          </span>
          <span>
            {providerConfigured
              ? `Incoming phone calls active (${telephonyStatus.virtual_number || 'Support Line'}).`
              : 'Phone line integration is inactive. Web voice conversations continue to work normally.'}
          </span>
        </div>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={loadCallsData}
          disabled={loading}
        >
          <RefreshCw size={14} />
          Refresh
        </button>
      </div>

      {/* 4 Incoming Call KPI Cards */}
      <section className="stats-grid-4">
        <StatCard
          label="Total Incoming Calls"
          value={String(stats.total_incoming_calls)}
          delta="Phone"
          subtext="Recorded call sessions"
          accent="blue"
          icon={PhoneIncoming}
        />
        <StatCard
          label="Active Calls"
          value={String(stats.active_calls)}
          delta="Live"
          subtext="Ringing or in progress"
          accent="cyan"
          icon={PhoneCall}
        />
        <StatCard
          label="Completed Calls"
          value={String(stats.completed_calls)}
          delta="Handled"
          subtext="Ended cleanly"
          accent="emerald"
          icon={CheckCircle2}
        />
        <StatCard
          label="Missed Calls"
          value={String(stats.missed_calls)}
          delta="Missed"
          subtext="Unanswered or failed"
          accent="navy"
          icon={PhoneMissed}
        />
      </section>

      {/* Active Call Monitoring Interface (Incoming Only — No Outgoing Controls) */}
      <section className="card" style={{ marginBottom: 20 }} aria-label="Active Incoming Call Monitor">
        <div className="card-header">
          <div className="card-title-group">
            <h2 className="card-title">
              <Activity size={18} color="var(--success)" />
              Active Call Monitor
            </h2>
            <p className="card-subtitle">
              Real-time monitoring for live incoming telephone calls
            </p>
          </div>
          {activeCallDetail && (
            <span className="badge badge-emerald">
              Audio: {activeCallDetail.audio_active ? 'Active Stream' : 'Standby'}
            </span>
          )}
        </div>

        <div className="card-body">
          {loading ? (
            <div style={{ display: 'grid', gap: 12 }}>
              <div className="skeleton-line lg" />
              <div className="skeleton-line" />
            </div>
          ) : !activeCallDetail ? (
            <div className="empty-state" style={{ padding: '24px 16px' }}>
              <PhoneIncoming size={28} color="var(--primary)" />
              <strong>No active incoming calls right now</strong>
              <span>
                {providerConfigured
                  ? 'Waiting for an incoming customer call on your virtual support number.'
                  : 'Connect a phone line in Settings → Telephony to enable incoming telephone calls.'}
              </span>
              {backendOnline && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={loadCallsData}
                >
                  <RefreshCw size={14} /> Check Again
                </button>
              )}
            </div>
          ) : (
            <div className="dashboard-grid">
              <div style={{ display: 'grid', gap: 10 }}>
                <div className="customer-detail-item">
                  <span className="detail-label">Incoming Caller Number</span>
                  <span className="detail-value mono">{activeCallDetail.caller_number}</span>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  <div className="customer-detail-item">
                    <span className="detail-label">Call Status</span>
                    <span className="detail-value">{activeCallDetail.status}</span>
                  </div>
                  <div className="customer-detail-item">
                    <span className="detail-label">AI Processing State</span>
                    <span className="detail-value">
                      <Cpu size={13} style={{ marginRight: 5 }} />
                      {activeCallDetail.ai_state}
                    </span>
                  </div>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  <div className="customer-detail-item">
                    <span className="detail-label">Conversation Language</span>
                    <span className="detail-value">
                      <Globe size={13} style={{ marginRight: 5 }} />
                      {activeCallDetail.selected_language}
                    </span>
                  </div>
                  <div className="customer-detail-item">
                    <span className="detail-label">Duration</span>
                    <span className="detail-value mono">
                      <Clock size={13} style={{ marginRight: 5 }} />
                      {formatCallDuration(activeCallDetail.duration_seconds)}
                    </span>
                  </div>
                </div>
              </div>

              <div className="card" style={{ padding: 14 }}>
                <div className="detail-label" style={{ marginBottom: 10 }}>
                  Live Call Transcript
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10, maxHeight: 230, overflowY: 'auto' }}>
                  {(activeCallDetail.transcripts || []).length === 0 ? (
                    <span style={{ color: 'var(--text-muted)', fontSize: '0.84rem' }}>
                      Waiting for caller speech...
                    </span>
                  ) : (
                    activeCallDetail.transcripts.map((t) => (
                      <div
                        key={t.id}
                        className={`chat-bubble-row ${
                          t.speaker === 'customer' ? 'customer' : 'ai'
                        }`}
                      >
                        <div className="chat-meta">
                          <span className="chat-speaker">
                            {t.speaker === 'customer' ? 'Caller' : 'MyShopzzy AI'}
                          </span>
                          <span>{t.language}</span>
                        </div>
                        <div className="chat-bubble">{t.message_text}</div>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Recent Incoming Call History */}
      <section className="card">
        <div className="card-header">
          <div className="toolbar-row" style={{ width: '100%' }}>
            <div className="toolbar-filters">
              <div className="search-box">
                <Search size={16} />
                <input
                  type="search"
                  className="input-control"
                  placeholder="Search caller number, CallSid, summary..."
                  value={localSearch}
                  onChange={(e) => setLocalSearch(e.target.value)}
                />
              </div>
              <select
                className="select-control"
                style={{ width: 'auto', minWidth: 160 }}
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
              >
                <option value="All">All Statuses</option>
                <option value="in_progress">In Progress</option>
                <option value="completed">Completed</option>
                <option value="missed">Missed</option>
                <option value="failed">Failed</option>
              </select>
            </div>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              {filteredCalls.length} call record(s)
            </span>
          </div>
        </div>

        <div className="table-responsive">
          <table className="data-table">
            <thead>
              <tr>
                <th>Caller Number</th>
                <th>Duration</th>
                <th>Status</th>
                <th>Language</th>
                <th>Call Summary</th>
                <th style={{ textAlign: 'right' }}>Transcript</th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                Array.from({ length: 4 }).map((_, idx) => (
                  <tr key={idx}>
                    <td colSpan={6}>
                      <div className="skeleton-line" />
                    </td>
                  </tr>
                ))
              ) : filteredCalls.length === 0 ? (
                <tr>
                  <td colSpan={6}>
                    <div className="empty-state">
                      <PhoneIncoming size={28} color="var(--primary)" />
                      <strong>No incoming telephone calls recorded yet</strong>
                      <span>
                        Incoming telephone calls and transcripts will appear here once connected.
                      </span>
                      {backendOnline && (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={loadCallsData}
                        >
                          <RefreshCw size={14} /> Refresh
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ) : (
                filteredCalls.map((call) => (
                  <tr key={call.id}>
                    <td>
                      <div className="mono" style={{ fontWeight: 700 }}>
                        {call.caller_number}
                      </div>
                      <div className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                        {call.exotel_call_sid}
                      </div>
                    </td>
                    <td className="mono">{formatCallDuration(call.duration_seconds)}</td>
                    <td>
                      <span
                        className={`badge ${
                          call.status === 'completed'
                            ? 'badge-emerald'
                            : call.status === 'in_progress' || call.status === 'ringing'
                            ? 'badge-blue'
                            : 'badge-rose'
                        }`}
                      >
                        {call.status}
                      </span>
                    </td>
                    <td>
                      <span className="badge badge-slate">{call.selected_language}</span>
                    </td>
                    <td style={{ maxWidth: 360, color: 'var(--text-secondary)', fontSize: '0.83rem' }}>
                      {call.summary?.summary_text || 'Summary pending / no transcript'}
                    </td>
                    <td style={{ textAlign: 'right' }}>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => handleViewCall(call)}
                      >
                        <Eye size={14} />
                        View Transcript
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {selectedCallModal && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Incoming Call Transcript & Summary"
          onClick={() => setSelectedCallModal(null)}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3 style={{ margin: 0, fontSize: '1rem' }}>
                  Call Transcript · <span className="mono">{selectedCallModal.caller_number}</span>
                </h3>
                <div className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                  Exotel SID: {selectedCallModal.exotel_call_sid}
                </div>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setSelectedCallModal(null)}
              >
                <X size={18} />
              </button>
            </div>
            <div className="modal-body">
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 14 }}>
                <span className="badge badge-blue">{selectedCallModal.status}</span>
                <span className="badge badge-slate">{selectedCallModal.selected_language}</span>
                <span className="badge badge-slate mono">
                  {formatCallDuration(selectedCallModal.duration_seconds)}
                </span>
                {selectedCallModal.summary && (
                  <span className="badge badge-emerald">
                    Resolution: {selectedCallModal.summary.resolution_status}
                  </span>
                )}
              </div>

              {selectedCallModal.summary && (
                <div className="customer-detail-item" style={{ marginBottom: 14 }}>
                  <span className="detail-label">Call Summary</span>
                  <span style={{ fontSize: '0.85rem', lineHeight: 1.5 }}>
                    {selectedCallModal.summary.summary_text}
                  </span>
                </div>
              )}

              <div className="detail-label" style={{ marginBottom: 8 }}>
                Full Transcript
              </div>
              {(selectedCallModal.transcripts || []).length === 0 ? (
                <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem' }}>
                  No spoken transcript entries stored for this call.
                </p>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {selectedCallModal.transcripts.map((t) => (
                    <div
                      key={t.id}
                      className={`chat-bubble-row ${
                        t.speaker === 'customer' ? 'customer' : 'ai'
                      }`}
                    >
                      <div className="chat-meta">
                        <span className="chat-speaker">
                          {t.speaker === 'customer' ? 'Caller' : 'MyShopzzy AI'}
                        </span>
                        <span>{t.language}</span>
                      </div>
                      <div className="chat-bubble">{t.message_text}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => setSelectedCallModal(null)}
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default IncomingCalls;
