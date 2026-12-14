import React, { useState, useEffect } from 'react';
import {
  PhoneCall,
  Radio,
  CheckCircle2,
  Clock,
  Sparkles,
  ArrowRight,
  Database,
  BookOpen,
  Info,
  Users,
  Globe,
  MessageSquare,
} from 'lucide-react';
import StatCard from '../components/StatCard';
import BackendOfflineNotice from '../components/BackendOfflineNotice';
import { dashboardApi } from '../services/api';

const STAT_ICONS = {
  'total-customers': Users,
  'total-calls': PhoneCall,
  'active-conversations': Radio,
  'resolved-conversations': CheckCircle2,
  'avg-call-duration': Clock,
  'knowledge-docs': BookOpen,
  'ai-resolution-rate': Sparkles,
};

function formatDurationSeconds(sec) {
  const rounded = Math.round(sec || 0);
  const m = String(Math.floor(rounded / 60)).padStart(2, '0');
  const s = String(rounded % 60).padStart(2, '0');
  return `${m}m ${s}s`;
}

export function Dashboard({
  onNavigate,
  searchQuery = '',
  backendOnline,
  backendError = '',
  retryingConnection = false,
  onRetryConnection,
}) {
  const [loading, setLoading] = useState(Boolean(backendOnline));
  const [liveStats, setLiveStats] = useState(null);
  const [liveRecent, setLiveRecent] = useState([]);
  const [liveLanguageUsage, setLiveLanguageUsage] = useState([]);
  const [liveCategories, setLiveCategories] = useState([]);

  useEffect(() => {
    if (!backendOnline) {
      setLoading(false);
      return undefined;
    }
    let active = true;
    setLoading(true);
    Promise.all([
      dashboardApi.getOverviewStats(),
      dashboardApi.getAnalytics('weekly'),
    ])
      .then(([statsRes, analyticsRes]) => {
        if (!active) return;
        const s = statsRes.data?.stats;
        if (s) {
          const accountCount = Number(s.total_registered_users ?? 0);
          const docCount = Number(s.knowledge_documents ?? 0);
          const chunkCount = Number(s.knowledge_chunks ?? 0);
          setLiveStats([
            {
              id: 'total-customers',
              label: 'Registered Customers',
              value: String(s.total_customers ?? 0),
              delta: `${accountCount} ${accountCount === 1 ? 'Account' : 'Accounts'}`,
              subtext: 'Customer profiles',
              accent: 'indigo',
            },
            {
              id: 'total-calls',
              label: 'Total Conversations',
              value: String(s.total_conversations ?? s.total_calls),
              delta: 'Live',
              subtext: 'Voice & chat sessions',
              accent: 'blue',
            },
            {
              id: 'active-conversations',
              label: 'Active Conversations',
              value: String(s.active_conversations),
              delta: 'Live',
              subtext: 'Currently active',
              accent: 'cyan',
            },
            {
              id: 'resolved-conversations',
              label: 'Completed Conversations',
              value: String(s.completed_conversations ?? s.resolved_conversations),
              delta: `${s.ai_resolution_rate}% Resolved`,
              subtext: 'Marked resolved',
              accent: 'emerald',
            },
            {
              id: 'avg-call-duration',
              label: 'Avg Duration',
              value: formatDurationSeconds(s.avg_call_duration_seconds),
              delta: 'Average',
              subtext: 'Mean session length',
              accent: 'navy',
            },
            {
              id: 'knowledge-docs',
              label: 'Knowledge Base',
              value: `${docCount} ${docCount === 1 ? 'Doc' : 'Docs'}`,
              delta: `${chunkCount} ${chunkCount === 1 ? 'Section' : 'Sections'}`,
              subtext: 'MyShopzzy KB indexed',
              accent: 'blue',
            },
            {
              id: 'ai-resolution-rate',
              label: 'Hot Sales Leads',
              value: String(s.hot_leads ?? 0),
              delta: `${s.warm_leads ?? 0} Warm · ${s.cold_leads ?? 0} Cold`,
              subtext: `${s.callbacks_pending ?? 0} callbacks · ${s.demos_scheduled ?? 0} demos`,
              accent: 'indigo',
            },
          ]);
          setLiveRecent(
            (s.recent_conversations || []).map((c) => ({
              id: c.id,
              customerId: String(c.customer_id),
              customerName: c.customer_name || 'Web Visitor',
              language: c.language || 'English',
              category: c.enquiry_category || 'General',
              duration: formatDurationSeconds(c.duration_seconds),
              status: c.status,
              summary: '',
            }))
          );
          setLiveLanguageUsage(s.language_usage || []);
        }
        setLiveCategories(analyticsRes.data?.data?.categories || []);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [backendOnline]);

  const query = searchQuery.trim().toLowerCase();
  const statsCards = liveStats || [];
  const sourceCalls = liveRecent;
  const categories = liveCategories;
  const languageUsage = liveLanguageUsage;

  const recentCalls = sourceCalls
    .filter((item) => {
      if (!query) return true;
      return (
        String(item.customerId).toLowerCase().includes(query) ||
        item.customerName.toLowerCase().includes(query) ||
        item.category.toLowerCase().includes(query)
      );
    })
    .slice(0, 5);

  if (!backendOnline) {
    return (
      <BackendOfflineNotice
        title="Dashboard metrics are offline"
        message={
          backendError ||
          'Start PostgreSQL and the FastAPI backend to load live customer counts, conversations, and knowledge statistics.'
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
            <Info size={12} /> Live Overview
          </span>
          <span>Live metrics updated from recent customer voice and chat activity.</span>
        </div>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => onNavigate('settings')}
        >
          Manage Settings
        </button>
      </div>

      <section className="hero-assistant-banner" aria-label="MyShopzzy AI Sales Agent Overview">
        <div>
          <h2>MyShopzzy AI Sales Calling Agent</h2>
          <p>
            Handle inbound and outbound sales calls naturally in English, Telugu, and Hindi —
            discover seller requirements, recommend Pro, Advance, or International plans, and track Hot/Warm/Cold leads.
          </p>
          <div className="architecture-chips">
            <span className="arch-chip">Inbound & Outbound Sales</span>
            <span className="arch-chip">Hot / Warm / Cold CRM</span>
            <span className="arch-chip">EN · TE · HI Voice</span>
            <span className="arch-chip">Demo & Callback Routing</span>
          </div>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => onNavigate('voice-assistant')}
          >
            Launch Voice Assistant
            <ArrowRight size={16} />
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => onNavigate('knowledge-base')}
          >
            <BookOpen size={16} />
            Knowledge Base
          </button>
        </div>
      </section>

      <section className="stats-grid" aria-label="Key Performance Metrics">
        {loading && !liveStats
          ? Array.from({ length: 6 }).map((_, idx) => (
              <article key={idx} className="stat-card">
                <div className="skeleton-line sm" />
                <div className="skeleton-line lg" />
                <div className="skeleton-line" />
              </article>
            ))
          : statsCards.map((stat) => (
              <StatCard
                key={stat.id}
                label={stat.label}
                value={stat.value}
                delta={stat.delta}
                subtext={stat.subtext}
                accent={stat.accent}
                icon={STAT_ICONS[stat.id]}
              />
            ))}
      </section>

      <div className="dashboard-grid">
        <section className="card">
          <div className="card-header">
            <div className="card-title-group">
              <h3 className="card-title">Recent Conversations</h3>
              <p className="card-subtitle">Latest customer support sessions</p>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigate('conversations')}
            >
              View All History
            </button>
          </div>
          <div className="table-responsive">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Customer</th>
                  <th>Enquiry Category</th>
                  <th>Duration</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {loading && !liveStats ? (
                  Array.from({ length: 4 }).map((_, idx) => (
                    <tr key={idx}>
                      <td colSpan={4}>
                        <div className="skeleton-line" />
                      </td>
                    </tr>
                  ))
                ) : recentCalls.length === 0 ? (
                  <tr>
                    <td colSpan={4}>
                      <div className="empty-state">
                        <MessageSquare size={26} color="var(--primary)" />
                        <strong>No conversations yet</strong>
                        <span>Start a voice or chat session to see recent activity here.</span>
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          onClick={() => onNavigate('voice-assistant')}
                        >
                          Start Conversation
                        </button>
                      </div>
                    </td>
                  </tr>
                ) : (
                  recentCalls.map((call) => (
                    <tr key={call.id}>
                      <td>
                        <div style={{ fontWeight: 600 }}>{call.customerName}</div>
                        <div style={{ fontSize: '0.76rem', color: 'var(--muted)' }}>
                          {call.language || 'English'}
                        </div>
                      </td>
                      <td>{call.category}</td>
                      <td className="tabular-nums">{call.duration}</td>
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
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <div className="card-title-group">
              <h3 className="card-title">
                <Database size={18} color="var(--primary)" />
                Top Enquiry Categories
              </h3>
              <p className="card-subtitle">Language & topic breakdown</p>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigate('analytics')}
            >
              Full Analytics
            </button>
          </div>
          <div className="card-body">
            {loading && !liveStats ? (
              <div style={{ display: 'grid', gap: 12 }}>
                <div className="skeleton-line" />
                <div className="skeleton-line sm" />
                <div className="skeleton-line" />
              </div>
            ) : (
              <>
                {languageUsage.length > 0 && (
                  <div style={{ marginBottom: 18 }}>
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 6,
                        fontSize: '0.8rem',
                        fontWeight: 600,
                        marginBottom: 8,
                        color: 'var(--text)',
                      }}
                    >
                      <Globe size={14} color="var(--primary)" />
                      <span>Language Usage</span>
                    </div>
                    <div className="category-progress-list">
                      {languageUsage.map((langItem) => (
                        <div key={langItem.language} className="category-row">
                          <div className="category-row-top">
                            <span>{langItem.language}</span>
                            <span className="tabular-nums" style={{ color: 'var(--muted)' }}>
                              {langItem.count} ({langItem.percentage}%)
                            </span>
                          </div>
                          <div className="progress-track">
                            <div
                              className="progress-fill"
                              style={{ width: `${langItem.percentage}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {categories.length === 0 ? (
                  <p style={{ margin: 0, fontSize: '0.85rem', color: 'var(--muted)' }}>
                    No enquiry categories recorded yet.
                  </p>
                ) : (
                  <div className="category-progress-list">
                    {categories.map((cat) => (
                      <div key={cat.name} className="category-row">
                        <div className="category-row-top">
                          <span>{cat.name}</span>
                          <span className="tabular-nums" style={{ color: 'var(--muted)' }}>
                            {cat.count} ({cat.percentage}%)
                          </span>
                        </div>
                        <div className="progress-track">
                          <div
                            className="progress-fill"
                            style={{ width: `${cat.percentage}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}

export default Dashboard;
