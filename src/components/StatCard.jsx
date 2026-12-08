import React from 'react';

export function StatCard({ label, value, delta, subtext, icon: Icon, accent = 'blue' }) {
  return (
    <article className="stat-card">
      <div className="stat-card-top">
        <div>
          <div className="stat-label">{label}</div>
        </div>
        {Icon && (
          <div className={`stat-icon-box ${accent}`}>
            <Icon size={18} strokeWidth={2} />
          </div>
        )}
      </div>
      <div className="stat-value tabular-nums">{value}</div>
      <div className="stat-footer">
        {delta && <span className="stat-delta tabular-nums">{delta}</span>}
        <span className="stat-subtext">{subtext}</span>
      </div>
    </article>
  );
}

export default StatCard;
