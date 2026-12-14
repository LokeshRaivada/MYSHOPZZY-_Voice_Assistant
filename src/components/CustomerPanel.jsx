import React, { useState } from 'react';
import {
  UserCheck,
  Mail,
  Phone,
  Hash,
  Tag,
  FileText,
  Globe,
  Copy,
  Check,
} from 'lucide-react';

export function CustomerPanel({ customer }) {
  const [copied, setCopied] = useState(false);

  if (!customer) return null;

  const isLiveProfile = Boolean(customer.isLiveProfile);

  const initials = (customer.name || 'CU')
    .replace('(Demo)', '')
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((part) => part[0])
    .slice(0, 2)
    .join('')
    .toUpperCase();

  const isReturningOrAuth =
    customer.status === 'Returning Customer' ||
    customer.status === 'Authenticated Customer' ||
    customer.status === 'Active Session';

  const fullId = String(customer.id || '');
  const shortId = fullId.length > 12 ? `${fullId.slice(0, 8)}…` : fullId;
  const displayPhone =
    customer.phone && customer.phone !== 'Not provided' ? customer.phone : null;

  const handleCopyId = () => {
    if (!fullId || typeof navigator === 'undefined' || !navigator.clipboard) return;
    navigator.clipboard
      .writeText(fullId)
      .then(() => {
        setCopied(true);
        setTimeout(() => setCopied(false), 1600);
      })
      .catch(() => {});
  };

  return (
    <aside className="card voice-customer-col" aria-label="Account Profile Panel">
      <div className="card-header" style={{ padding: '14px 18px' }}>
        <div className="card-title-group">
          <h2 className="card-title" style={{ fontSize: '0.94rem' }}>
            <UserCheck size={17} color="var(--primary)" />
            {isLiveProfile ? 'Account Profile' : 'Customer Info'}
          </h2>
        </div>
        {isLiveProfile ? (
          <span className="badge badge-emerald">Verified</span>
        ) : (
          <span className="demo-tag">Sample</span>
        )}
      </div>

      <div className="card-body" style={{ padding: '16px 18px' }}>
        <div className="customer-profile-top" style={{ marginBottom: 12 }}>
          <div className="customer-avatar-lg" style={{ width: 40, height: 40, fontSize: '0.9rem' }}>
            {initials || 'CU'}
          </div>
          <div style={{ minWidth: 0 }}>
            <div
              style={{
                fontWeight: 700,
                fontSize: '0.94rem',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
              }}
            >
              {customer.name}
            </div>
            <div style={{ marginTop: 3 }}>
              <span className={`badge ${isReturningOrAuth ? 'badge-blue' : 'badge-emerald'}`}>
                {customer.status}
              </span>
            </div>
          </div>
        </div>

        <div className="customer-detail-grid" style={{ gap: 8 }}>
          <div className="customer-detail-item" style={{ padding: '8px 10px' }}>
            <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
              <Hash size={11} /> Customer ID
            </span>
            <div className="copy-id-row" style={{ justifyContent: 'space-between' }}>
              <span
                className="detail-value mono"
                title={fullId}
                style={{ fontSize: '0.78rem' }}
              >
                {shortId}
              </span>
              <button
                type="button"
                className="copy-id-btn"
                onClick={handleCopyId}
                title={`Copy full ID (${fullId})`}
                aria-label="Copy customer ID"
              >
                {copied ? <Check size={12} color="var(--success)" /> : <Copy size={12} />}
              </button>
            </div>
          </div>

          {customer.email ? (
            <div className="customer-detail-item" style={{ padding: '8px 10px' }}>
              <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                <Mail size={11} /> Email
              </span>
              <span className="detail-value" style={{ fontSize: '0.8rem', wordBreak: 'break-word' }}>
                {customer.email}
              </span>
            </div>
          ) : (
            <div className="customer-detail-item" style={{ padding: '8px 10px' }}>
              <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                <Phone size={11} /> Phone
              </span>
              <span
                className="detail-value tabular-nums"
                style={{
                  fontSize: '0.82rem',
                  color: displayPhone ? 'var(--text)' : 'var(--muted)',
                }}
              >
                {displayPhone || '—'}
              </span>
            </div>
          )}

          {customer.preferredLanguage && (
            <div className="customer-detail-item" style={{ padding: '8px 10px' }}>
              <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                <Globe size={11} /> Language
              </span>
              <span className="detail-value" style={{ fontSize: '0.82rem' }}>
                {customer.preferredLanguage}
              </span>
            </div>
          )}

          <div className="customer-detail-item" style={{ padding: '8px 10px' }}>
            <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
              <Tag size={11} /> Lead Status & Plan
            </span>
            <span className="detail-value" style={{ fontSize: '0.82rem', display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
              <span
                className={`badge ${
                  customer.leadStatus === 'Hot'
                    ? 'badge-rose'
                    : customer.leadStatus === 'Cold'
                    ? 'badge-blue'
                    : 'badge-amber'
                }`}
              >
                {customer.leadStatus || 'Warm'} Lead
              </span>
              {(customer.recommendedPlan || customer.interestedPlan) && (
                <span className="badge badge-emerald">
                  Plan: {customer.interestedPlan || customer.recommendedPlan}
                </span>
              )}
              {customer.callbackRequested && (
                <span className="badge badge-amber">
                  Callback{customer.callbackPreferredTime ? ` · ${customer.callbackPreferredTime}` : ''}
                </span>
              )}
            </span>
          </div>

          {(customer.businessType || customer.businessName || customer.sellingChannels) && (
            <div className="customer-detail-item" style={{ padding: '8px 10px' }}>
              <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                <Tag size={11} /> Business Profile
              </span>
              <span className="detail-value" style={{ fontSize: '0.82rem' }}>
                {[customer.businessName, customer.businessType, customer.sellingChannels]
                  .filter(Boolean)
                  .join(' · ')}
              </span>
            </div>
          )}

          {customer.businessRequirements && (
            <div className="customer-detail-item" style={{ padding: '8px 10px' }}>
              <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                <FileText size={11} /> Business Requirements
              </span>
              <span className="detail-value" style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                {customer.businessRequirements}
              </span>
            </div>
          )}

          <div className="customer-detail-item" style={{ padding: '8px 10px' }}>
            <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
              <Tag size={11} /> Outcome / Follow-Up
            </span>
            <span className="detail-value" style={{ fontSize: '0.82rem' }}>
              {customer.callOutcome || customer.enquiryCategory} ({customer.followUpStatus || 'Pending'})
            </span>
          </div>

          <div className="customer-detail-item" style={{ padding: '8px 10px' }}>
            <span className="detail-label" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
              <FileText size={11} /> Sales Call Summary
            </span>
            <span
              className="detail-value"
              style={{
                fontWeight: 500,
                fontSize: '0.78rem',
                lineHeight: 1.45,
                color: 'var(--text-secondary)',
              }}
            >
              {customer.previousSummary}
            </span>
          </div>
        </div>
      </div>
    </aside>
  );
}

export default CustomerPanel;
