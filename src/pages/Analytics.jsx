import React, { useState, useEffect } from 'react';
import { BarChart3, Clock, PieChart, Layers, Info } from 'lucide-react';
import BackendOfflineNotice from '../components/BackendOfflineNotice';
import { dashboardApi } from '../services/api';

const WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];

const EMPTY_ANALYTICS = {
  summary: {
    totalCalls: 0,
    resolvedCalls: 0,
    transferredCalls: 0,
    avgDurationSec: 0,
    peakHour: 'N/A',
  },
  callVolume: [],
  durationTrend: [],
  categories: [],
  leadBreakdown: { Hot: 0, Warm: 0, Cold: 0 },
  planInterest: [],
  callbacksPending: 0,
  demosScheduled: 0,
};

function normalizeApiAnalytics(apiData, timeframe) {
  const rawVolume = apiData.call_volume || [];
  const rawDuration = apiData.duration_trend || [];

  let callVolume = rawVolume;
  let durationTrend = rawDuration;

  if (timeframe === 'weekly') {
    const volMap = new Map(rawVolume.map((item) => [item.label, item]));
    const durMap = new Map(rawDuration.map((item) => [item.label, item]));
    callVolume = WEEKDAYS.map(
      (day) => volMap.get(day) || { label: day, total: 0, resolved: 0, transferred: 0 }
    );
    durationTrend = WEEKDAYS.map(
      (day) => durMap.get(day) || { label: day, minutes: 0 }
    );
  }

  return {
    summary: {
      totalCalls: apiData.summary.total_calls,
      resolvedCalls: apiData.summary.resolved_calls,
      transferredCalls: apiData.summary.transferred_calls,
      avgDurationSec: Math.round(apiData.summary.avg_duration_sec || 0),
      peakHour:
        [...callVolume].sort((a, b) => (b.total || 0) - (a.total || 0))[0]?.label || 'N/A',
    },
    callVolume,
    durationTrend,
    categories: apiData.categories || [],
    leadBreakdown: apiData.lead_status_breakdown || { Hot: 0, Warm: 0, Cold: 0 },
    planInterest: apiData.plan_interest_breakdown || [],
    callbacksPending: apiData.callbacks_pending ?? 0,
    demosScheduled: apiData.demos_scheduled ?? 0,
  };
}

export function Analytics({
  backendOnline,
  backendError = '',
  retryingConnection = false,
  onRetryConnection,
}) {
  const [timeframe, setTimeframe] = useState('weekly');
  const [loading, setLoading] = useState(Boolean(backendOnline));
  const [liveDataset, setLiveDataset] = useState(null);

  useEffect(() => {
    if (!backendOnline) {
      setLoading(false);
      return undefined;
    }
    let active = true;
    setLoading(true);
    dashboardApi
      .getAnalytics(timeframe)
      .then((res) => {
        if (active && res.data?.data) {
          setLiveDataset(normalizeApiAnalytics(res.data.data, timeframe));
        }
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [backendOnline, timeframe]);

  const rawDataset = liveDataset || EMPTY_ANALYTICS;

  // Guarantee 7 days on weekly view even for demo or fallback data
  const dataset =
    timeframe === 'weekly' && rawDataset
      ? {
          ...rawDataset,
          callVolume: WEEKDAYS.map(
            (day) =>
              rawDataset.callVolume?.find((item) => item.label === day) || {
                label: day,
                total: 0,
                resolved: 0,
                transferred: 0,
              }
          ),
          durationTrend: WEEKDAYS.map(
            (day) =>
              rawDataset.durationTrend?.find((item) => item.label === day) || {
                label: day,
                minutes: 0,
              }
          ),
        }
      : rawDataset;

  const maxTotal = Math.max(...dataset.callVolume.map((d) => d.total), 1);
  const maxMinutes = Math.max(...dataset.durationTrend.map((d) => d.minutes), 1);
  const resolvedPct =
    dataset.summary.totalCalls > 0
      ? Math.round(
          (dataset.summary.resolvedCalls / dataset.summary.totalCalls) * 100
        )
      : 0;
  const remainingCalls = Math.max(
    0,
    (dataset.summary.totalCalls || 0) - (dataset.summary.resolvedCalls || 0)
  );
  const remainingPct = dataset.summary.totalCalls > 0 ? 100 - resolvedPct : 0;

  if (!backendOnline) {
    return (
      <BackendOfflineNotice
        title="Analytics metrics unavailable"
        message={
          backendError ||
          'Start PostgreSQL and the FastAPI backend to compute live analytics from real conversations.'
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
            <Info size={12} /> Live Analytics
          </span>
          <span>Live breakdown of conversation volume, duration, and resolution rates.</span>
        </div>

        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn btn-sm ${
              timeframe === 'daily' ? 'btn-primary' : 'btn-secondary'
            }`}
            onClick={() => setTimeframe('daily')}
          >
            Daily View
          </button>
          <button
            type="button"
            className={`btn btn-sm ${
              timeframe === 'weekly' ? 'btn-primary' : 'btn-secondary'
            }`}
            onClick={() => setTimeframe('weekly')}
          >
            Weekly View
          </button>
        </div>
      </div>

      <div className="analytics-grid">
        <section className="card">
          <div className="card-header">
            <div className="card-title-group">
              <h2 className="card-title">
                <BarChart3 size={18} color="var(--primary)" />
                Total Conversations ({timeframe === 'daily' ? 'Today' : 'Last 7 Days'})
              </h2>
              <p className="card-subtitle tabular-nums">
                Total volume: <strong>{dataset.summary.totalCalls}</strong> sessions
              </p>
            </div>
            <span className="badge badge-blue">Peak: {dataset.summary.peakHour}</span>
          </div>
          <div className="card-body">
            {loading && !liveDataset ? (
              <div style={{ display: 'grid', gap: 14, padding: '24px 0' }}>
                <div className="skeleton-line lg" />
                <div className="skeleton-line" />
              </div>
            ) : dataset.callVolume.length === 0 ? (
              <div className="empty-state">
                <BarChart3 size={28} color="var(--primary)" />
                <strong>No conversation volume yet</strong>
                <span>Start voice or chat conversations to populate daily volume.</span>
              </div>
            ) : (
              <>
                <div className="chart-bars-wrap">
                  {dataset.callVolume.map((bar) => {
                    const resolvedHeight =
                      bar.resolved > 0
                        ? Math.max(4, Math.round((bar.resolved / maxTotal) * 155))
                        : 0;
                    const nonResolved = Math.max(0, (bar.total || 0) - (bar.resolved || 0));
                    const secondaryHeight =
                      nonResolved > 0
                        ? Math.max(4, Math.round((nonResolved / maxTotal) * 155))
                        : 0;
                    return (
                      <div key={bar.label} className="chart-col">
                        <span className="chart-value-label tabular-nums">{bar.total}</span>
                        <div className="chart-bar-stack" title={`${bar.label}: ${bar.total} sessions`}>
                          {secondaryHeight > 0 && (
                            <div
                              className="chart-bar-secondary"
                              style={{ height: `${secondaryHeight}px` }}
                            />
                          )}
                          <div
                            className="chart-bar-primary"
                            style={{ height: `${resolvedHeight}px` }}
                          />
                        </div>
                        <span className="chart-axis-label">{bar.label}</span>
                      </div>
                    );
                  })}
                </div>
                <div className="chart-legend">
                  <span className="legend-item">
                    <span className="legend-swatch" style={{ background: 'var(--primary)' }} />
                    Resolved
                  </span>
                  <span className="legend-item">
                    <span className="legend-swatch" style={{ background: 'var(--warning)' }} />
                    Active / Pending
                  </span>
                </div>
              </>
            )}
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <div className="card-title-group">
              <h2 className="card-title">
                <PieChart size={18} color="var(--accent)" />
                Resolution Breakdown
              </h2>
              <p className="card-subtitle">Completed vs. active or pending sessions</p>
            </div>
            <span className="badge badge-emerald tabular-nums">{resolvedPct}% Resolved</span>
          </div>
          <div className="card-body">
            <div className="donut-layout">
              <div
                className="donut-ring"
                style={{
                  background:
                    dataset.summary.totalCalls > 0
                      ? `conic-gradient(var(--primary) 0% ${resolvedPct}%, var(--warning) ${resolvedPct}% 100%)`
                      : 'var(--surface-subtle)',
                }}
              >
                <div className="donut-center">
                  <strong className="tabular-nums">{resolvedPct}%</strong>
                  <span>AI Resolved</span>
                </div>
              </div>

              <div style={{ display: 'grid', gap: 12, minWidth: 200 }}>
                <div className="customer-detail-item">
                  <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span className="legend-swatch" style={{ background: 'var(--primary)' }} />
                    AI Resolved
                  </span>
                  <span className="detail-value tabular-nums" style={{ color: 'var(--primary)' }}>
                    {dataset.summary.resolvedCalls} ({resolvedPct}%)
                  </span>
                </div>
                <div className="customer-detail-item">
                  <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span className="legend-swatch" style={{ background: 'var(--warning)' }} />
                    Active / Pending
                  </span>
                  <span className="detail-value tabular-nums" style={{ color: 'var(--warning)' }}>
                    {remainingCalls} ({remainingPct}%)
                  </span>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <div className="card-title-group">
              <h2 className="card-title">
                <Clock size={18} color="var(--indigo-500)" />
                Average Duration Trend
              </h2>
              <p className="card-subtitle">Average minutes per conversation</p>
            </div>
            <span className="badge badge-slate tabular-nums">
              Avg {Math.floor(dataset.summary.avgDurationSec / 60)}m{' '}
              {dataset.summary.avgDurationSec % 60}s
            </span>
          </div>
          <div className="card-body">
            {dataset.durationTrend.length === 0 ? (
              <div className="empty-state">
                <Clock size={26} color="var(--primary)" />
                <strong>No call duration data yet</strong>
              </div>
            ) : (
              <div className="chart-bars-wrap">
                {dataset.durationTrend.map((point) => {
                  const heightPx =
                    point.minutes > 0
                      ? Math.max(4, Math.round((point.minutes / maxMinutes) * 155))
                      : 0;
                  return (
                    <div key={point.label} className="chart-col">
                      <span className="chart-value-label tabular-nums">{point.minutes}m</span>
                      <div className="chart-bar-stack">
                        <div
                          className="chart-bar-primary"
                          style={{
                            height: `${heightPx}px`,
                            background: 'linear-gradient(180deg, var(--accent), var(--indigo-500))',
                          }}
                        />
                      </div>
                      <span className="chart-axis-label">{point.label}</span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <div className="card-title-group">
              <h2 className="card-title">
                <Layers size={18} color="var(--success)" />
                MyShopzzy Sales Pipeline & Plan Interest
              </h2>
              <p className="card-subtitle">
                Hot: {dataset.leadBreakdown?.Hot ?? 0} · Warm: {dataset.leadBreakdown?.Warm ?? 0} · Cold: {dataset.leadBreakdown?.Cold ?? 0} · Pending Callbacks: {dataset.callbacksPending ?? 0} · Demos: {dataset.demosScheduled ?? 0}
              </p>
            </div>
          </div>
          <div className="card-body">
            {dataset.planInterest && dataset.planInterest.length > 0 && (
              <div className="category-progress-list" style={{ marginBottom: 16 }}>
                {dataset.planInterest.map((plan) => (
                  <div key={plan.name} className="category-row">
                    <div className="category-row-top">
                      <span>Plan Interest: {plan.name}</span>
                      <span className="tabular-nums" style={{ color: 'var(--muted)' }}>
                        {plan.count} leads · {plan.percentage}%
                      </span>
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${plan.percentage}%` }} />
                    </div>
                  </div>
                ))}
              </div>
            )}
            {dataset.categories.length === 0 ? (
              <div className="empty-state">
                <Layers size={26} color="var(--primary)" />
                <strong>No enquiry categories recorded yet</strong>
                <span>Sales call topics and business categories appear automatically here.</span>
              </div>
            ) : (
              <div className="category-progress-list">
                {dataset.categories.map((cat) => (
                  <div key={cat.name} className="category-row">
                    <div className="category-row-top">
                      <span>{cat.name}</span>
                      <span className="tabular-nums" style={{ color: 'var(--muted)' }}>
                        {cat.count} sessions · {cat.percentage}%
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
          </div>
        </section>
      </div>
    </div>
  );
}

export default Analytics;
