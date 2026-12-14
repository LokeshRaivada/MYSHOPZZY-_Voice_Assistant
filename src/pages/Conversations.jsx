import React, { useState, useMemo, useEffect } from 'react';
import {
  Search,
  Eye,
  X,
  Info,
  Clock,
  Calendar,
  MessageSquarePlus,
  RefreshCw,
  History,
  Copy,
  Check,
} from 'lucide-react';
import PaginationBar from '../components/PaginationBar';
import BackendOfflineNotice from '../components/BackendOfflineNotice';
import { conversationsApi } from '../services/api';

const PAGE_SIZE = 10;

function formatSecs(seconds) {
  const mins = String(Math.floor((seconds || 0) / 60)).padStart(2, '0');
  const secs = String((seconds || 0) % 60).padStart(2, '0');
  return `${mins}m ${secs}s`;
}

function formatStartedTime(isoString) {
  if (!isoString) return 'Recent';
  return String(isoString).replace('T', ' ').slice(0, 16);
}

function formatShortTime(isoString) {
  if (!isoString) return '';
  const match = String(isoString).match(/T(\d{2}:\d{2})/);
  return match ? match[1] : String(isoString).slice(11, 16);
}

function mapApiConversation(conv, authUser = null) {
  const startedLabel = formatStartedTime(conv.started_at);
  const shortTime = formatShortTime(conv.started_at);
  const displayCustomer =
    authUser?.role === 'CUSTOMER'
      ? authUser.full_name
      : shortTime
      ? `Web Visitor · ${shortTime}`
      : 'Web Visitor';
  return {
    id: conv.id,
    customerId: String(conv.customer_id),
    customerName: displayCustomer,
    date: startedLabel,
    duration: formatSecs(conv.duration_seconds),
    status: conv.status,
    category: conv.enquiry_category || 'General Enquiry',
    language: conv.language,
    summary: `Language: ${conv.language} · Status: ${conv.status}`,
    transcript: [],
    isLiveDb: true,
  };
}

export function Conversations({
  searchQuery = '',
  backendOnline,
  backendError = '',
  retryingConnection = false,
  onRetryConnection,
  authUser = null,
  onNotify,
  onReopenConversation,
}) {
  const [conversations, setConversations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [localSearch, setLocalSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('All');
  const [currentPage, setCurrentPage] = useState(1);
  const [selectedCall, setSelectedCall] = useState(null);
  const [copiedId, setCopiedId] = useState(null);

  const loadConversations = React.useCallback(() => {
    if (!backendOnline) {
      setConversations([]);
      return;
    }
    setLoading(true);
    conversationsApi
      .listAll({ limit: 100 })
      .then((res) => {
        setConversations(
          (res.data?.items || []).map((item) => mapApiConversation(item, authUser))
        );
      })
      .catch((err) => onNotify?.(`Could not load conversations: ${err.message}`))
      .finally(() => {
        setLoading(false);
      });
  }, [authUser, backendOnline, onNotify]);

  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  const handleCopyId = (idText) => {
    const val = String(idText || '');
    if (!val || typeof navigator === 'undefined' || !navigator.clipboard) return;
    navigator.clipboard
      .writeText(val)
      .then(() => {
        setCopiedId(val);
        setTimeout(() => setCopiedId((prev) => (prev === val ? null : prev)), 1600);
      })
      .catch(() => {});
  };

  const handleViewDetails = async (call) => {
    if (!backendOnline || !call.isLiveDb) {
      setSelectedCall(call);
      return;
    }
    try {
      const res = await conversationsApi.getById(call.id);
      const detail = res.data;
      setSelectedCall({
        ...call,
        summary: detail.summary?.summary_text || call.summary,
        transcript: (detail.messages || []).map((m) => ({
          id: m.id,
          speaker: m.speaker === 'customer' ? 'Customer' : 'MyShopzzy AI',
          text: m.content,
          timestamp: (m.recorded_at || '').slice(11, 16),
        })),
      });
    } catch {
      setSelectedCall(call);
    }
  };

  const combinedQuery = (localSearch || searchQuery).trim().toLowerCase();

  const filteredConversations = useMemo(() => {
    return conversations.filter((item) => {
      const matchesStatus =
        statusFilter === 'All' ||
        item.status.toLowerCase() === statusFilter.toLowerCase();
      const matchesSearch =
        !combinedQuery ||
        String(item.customerId).toLowerCase().includes(combinedQuery) ||
        item.customerName.toLowerCase().includes(combinedQuery) ||
        item.summary.toLowerCase().includes(combinedQuery) ||
        item.category.toLowerCase().includes(combinedQuery) ||
        String(item.id).toLowerCase().includes(combinedQuery);
      return matchesStatus && matchesSearch;
    });
  }, [conversations, combinedQuery, statusFilter]);

  useEffect(() => {
    setCurrentPage(1);
  }, [combinedQuery, statusFilter]);

  const paginatedConversations = useMemo(() => {
    const start = (currentPage - 1) * PAGE_SIZE;
    return filteredConversations.slice(start, start + PAGE_SIZE);
  }, [filteredConversations, currentPage]);

  if (!backendOnline) {
    return (
      <BackendOfflineNotice
        title="Conversation history unavailable"
        message={
          backendError ||
          'Start the backend server and PostgreSQL database to inspect saved conversation logs.'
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
            <Info size={12} />{' '}
            {authUser?.role === 'CUSTOMER' ? 'My Conversations' : 'Conversation Archive'}
          </span>
          <span>
            {authUser?.role === 'CUSTOMER'
              ? 'Your private voice and chat transcripts are shown below.'
              : 'Browse saved voice and chat sessions with transcripts and summaries.'}
          </span>
        </div>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={loadConversations}
          disabled={loading}
        >
          <RefreshCw size={14} />
          Refresh
        </button>
      </div>

      <section className="card">
        <div className="card-header">
          <div className="toolbar-row" style={{ width: '100%' }}>
            <div className="toolbar-filters">
              <div className="search-box">
                <Search size={16} />
                <input
                  type="search"
                  className="input-control"
                  placeholder="Search visitor, summary, category..."
                  value={localSearch}
                  onChange={(e) => setLocalSearch(e.target.value)}
                  aria-label="Search conversation history"
                />
              </div>

              <select
                className="select-control"
                style={{ width: 'auto', minWidth: 160 }}
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                aria-label="Filter by call status"
              >
                <option value="All">All Statuses</option>
                <option value="Resolved">Resolved</option>
                <option value="Listening">Listening</option>
                <option value="Transferred">Transferred</option>
                <option value="Active">Active</option>
              </select>
            </div>
            <span className="tabular-nums" style={{ fontSize: '0.8rem', color: 'var(--muted)' }}>
              Showing {filteredConversations.length} of {conversations.length} records
            </span>
          </div>
        </div>

        <div className="table-responsive">
          <table className="data-table">
            <thead>
              <tr>
                <th>Customer / Session</th>
                <th>Started At</th>
                <th>Duration</th>
                <th>Status</th>
                <th>Summary</th>
                <th style={{ textAlign: 'right' }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                Array.from({ length: 5 }).map((_, idx) => (
                  <tr key={idx}>
                    <td colSpan={6}>
                      <div className="skeleton-line" />
                    </td>
                  </tr>
                ))
              ) : filteredConversations.length === 0 ? (
                <tr>
                  <td colSpan={6}>
                    <div className="empty-state">
                      <History size={28} color="var(--primary)" />
                      <strong>No conversations found</strong>
                      <span>
                        {localSearch || statusFilter !== 'All'
                          ? 'No matching sessions match your current search or filter.'
                          : 'Completed and active support sessions will appear here.'}
                      </span>
                      {(localSearch || statusFilter !== 'All') ? (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => {
                            setLocalSearch('');
                            setStatusFilter('All');
                          }}
                        >
                          Clear Filters
                        </button>
                      ) : (
                        backendOnline && (
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={loadConversations}
                          >
                            <RefreshCw size={14} /> Refresh
                          </button>
                        )
                      )}
                    </div>
                  </td>
                </tr>
              ) : (
                paginatedConversations.map((call) => (
                  <tr key={call.id}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{call.customerName}</div>
                      <div
                        className="copy-id-row"
                        style={{ marginTop: 2, fontSize: '0.76rem', color: 'var(--muted)' }}
                      >
                        <span>{call.category}</span>
                        <span>·</span>
                        <span className="mono" title={`Session ID: ${call.id}`}>
                          #{String(call.id).slice(0, 8)}
                        </span>
                        <button
                          type="button"
                          className="copy-id-btn"
                          onClick={() => handleCopyId(call.id)}
                          title={`Copy full session ID (${call.id})`}
                          aria-label="Copy session ID"
                        >
                          {copiedId === String(call.id) ? (
                            <Check size={11} color="var(--success)" />
                          ) : (
                            <Copy size={11} />
                          )}
                        </button>
                      </div>
                    </td>
                    <td className="tabular-nums" style={{ whiteSpace: 'nowrap' }}>
                      {call.date}
                    </td>
                    <td className="tabular-nums" style={{ whiteSpace: 'nowrap' }}>
                      {call.duration}
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          call.status.toLowerCase() === 'resolved'
                            ? 'badge-emerald'
                            : call.status.toLowerCase() === 'transferred'
                            ? 'badge-amber'
                            : 'badge-blue'
                        }`}
                      >
                        {call.status}
                      </span>
                    </td>
                    <td style={{ maxWidth: 360, color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                      {call.summary}
                    </td>
                    <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        style={{ marginRight: backendOnline && call.isLiveDb ? 6 : 0 }}
                        onClick={() => handleViewDetails(call)}
                      >
                        <Eye size={14} />
                        View
                      </button>
                      {backendOnline && call.isLiveDb && onReopenConversation && (
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          onClick={() => onReopenConversation(call)}
                        >
                          <MessageSquarePlus size={14} />
                          Continue
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
        <PaginationBar
          currentPage={currentPage}
          totalItems={filteredConversations.length}
          pageSize={PAGE_SIZE}
          onPageChange={setCurrentPage}
          itemLabel="conversations"
        />
      </section>

      {selectedCall && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Conversation Details Modal"
          onClick={() => setSelectedCall(null)}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h3 style={{ margin: 0, fontSize: '1.05rem' }}>
                  {selectedCall.customerName}
                </h3>
                <div
                  className="copy-id-row"
                  style={{ fontSize: '0.78rem', color: 'var(--muted)', marginTop: 4 }}
                >
                  <span className="mono" title={String(selectedCall.id)}>
                    Session {String(selectedCall.id).slice(0, 8)}…
                  </span>
                  <button
                    type="button"
                    className="copy-id-btn"
                    onClick={() => handleCopyId(selectedCall.id)}
                    title={`Copy full ID (${selectedCall.id})`}
                    aria-label="Copy session ID"
                  >
                    {copiedId === String(selectedCall.id) ? (
                      <Check size={11} color="var(--success)" />
                    ) : (
                      <Copy size={11} />
                    )}
                  </button>
                </div>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setSelectedCall(null)}
                aria-label="Close modal"
              >
                <X size={18} />
              </button>
            </div>

            <div className="modal-body">
              <div
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  gap: 10,
                  marginBottom: 16,
                  padding: 12,
                  borderRadius: 12,
                  background: 'var(--bg-subtle)',
                }}
              >
                <span className="badge badge-blue">{selectedCall.category}</span>
                <span className="badge badge-slate tabular-nums">
                  <Calendar size={12} /> {selectedCall.date}
                </span>
                <span className="badge badge-slate tabular-nums">
                  <Clock size={12} /> {selectedCall.duration}
                </span>
                <span className="badge badge-emerald">{selectedCall.status}</span>
              </div>

              <div style={{ marginBottom: 16 }}>
                <div className="detail-label" style={{ marginBottom: 4 }}>
                  Conversation Summary
                </div>
                <p style={{ margin: 0, fontSize: '0.88rem', lineHeight: 1.5 }}>
                  {selectedCall.summary}
                </p>
              </div>

              <div className="detail-label" style={{ marginBottom: 8 }}>
                Transcript
              </div>
              {selectedCall.transcript.length === 0 ? (
                <p style={{ color: 'var(--muted)', fontSize: '0.85rem' }}>
                  No messages recorded for this conversation.
                </p>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {selectedCall.transcript.map((msg) => (
                    <div
                      key={msg.id}
                      className={`chat-bubble-row ${
                        msg.speaker === 'Customer' ? 'customer' : 'ai'
                      }`}
                    >
                      <div className="chat-meta">
                        <span className="chat-speaker">{msg.speaker}</span>
                        <span className="tabular-nums">{msg.timestamp}</span>
                      </div>
                      <div className="chat-bubble">{msg.text}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="modal-footer">
              {backendOnline && selectedCall.isLiveDb && onReopenConversation && (
                <button
                  type="button"
                  className="btn btn-navy btn-sm"
                  onClick={() => {
                    const target = selectedCall;
                    setSelectedCall(null);
                    onReopenConversation(target);
                  }}
                >
                  <MessageSquarePlus size={14} />
                  Reopen & Continue
                </button>
              )}
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => setSelectedCall(null)}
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

export default Conversations;
