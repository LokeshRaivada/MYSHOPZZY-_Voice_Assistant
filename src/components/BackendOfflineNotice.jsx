import React from 'react';
import { WifiOff, RefreshCw } from 'lucide-react';

export function BackendOfflineNotice({
  title = 'Backend Services Unavailable',
  message = 'Unable to connect to the backend server and database.',
  onRetry,
  retrying = false,
}) {
  return (
    <section
      className="card"
      role="alert"
      style={{
        marginBottom: 20,
        borderColor: 'rgba(239, 68, 68, 0.35)',
        background: 'rgba(239, 68, 68, 0.06)',
      }}
    >
      <div className="empty-state" style={{ padding: '28px 20px' }}>
        <WifiOff size={28} color="var(--danger)" />
        <strong style={{ color: 'var(--text)', fontSize: '0.98rem' }}>{title}</strong>
        <span style={{ maxWidth: 520, lineHeight: 1.5 }}>{message}</span>
        {onRetry && (
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={onRetry}
            disabled={retrying}
          >
            <RefreshCw size={14} className={retrying ? 'spin-icon' : ''} />
            {retrying ? 'Checking connection...' : 'Retry Connection'}
          </button>
        )}
      </div>
    </section>
  );
}

export default BackendOfflineNotice;
