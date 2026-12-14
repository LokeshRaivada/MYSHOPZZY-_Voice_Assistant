import React, { useState, useRef, useEffect } from 'react';
import {
  Search,
  Bell,
  Sun,
  Moon,
  Menu,
  CheckCheck,
  ShieldCheck,
  Sparkles,
  LogOut,
} from 'lucide-react';

const PAGE_SUBTITLES = {
  dashboard: 'Overview of MyShopzzy sales calls, Hot/Warm/Cold leads, and conversion trends',
  'voice-assistant': 'Real-time inbound & outbound MyShopzzy sales calling agent',
  'incoming-calls': 'Telephone line activity, Exotel call transcripts, and lead outcomes',
  'live-conversations': 'Monitor active sales calls and coordinate sales team callbacks',
  conversations: 'Browse past sales call transcripts, business needs, and AI summaries',
  'knowledge-base': 'Manage MyShopzzy plans, features, FAQs, and objection knowledge',
  customers: 'Manage business leads, Hot/Warm/Cold classification, and callbacks',
  analytics: 'Track sales call volume, duration, plan interest, and lead pipeline',
  settings: 'Manage Gemini AI, Bulbul sales voices, RAG search, and telephony behavior',
};

function buildNotifications(backendOnline, authUser) {
  if (!backendOnline) {
    return [
      {
        id: 'n1',
        title: 'Backend Disconnected',
        body: 'Unable to reach backend services on port 8000. Live data is unavailable.',
        time: 'Offline',
        unread: true,
      },
    ];
  }
  return [
    {
      id: 'n1',
      title: 'System Online',
      body: 'All core voice, chat, and storage services are connected.',
      time: 'Live',
      unread: true,
    },
    {
      id: 'n2',
      title: 'Voice Pipeline Ready',
      body: 'Speech recognition, grounded AI answers, and voice synthesis are active.',
      time: 'Active',
      unread: false,
    },
    ...(authUser
      ? [
          {
            id: 'n3',
            title: `Signed in as ${authUser.role}`,
            body: `${authUser.full_name} (${authUser.email})`,
            time: 'Session',
            unread: false,
          },
        ]
      : []),
  ];
}

export function Header({
  activePage = 'dashboard',
  pageTitle,
  searchQuery,
  onSearchChange,
  theme,
  onToggleTheme,
  onOpenMobileMenu,
  backendOnline,
  onNavigate,
  authUser = null,
  onLogout,
}) {
  const displayName = authUser?.full_name || 'MyShopzzy Admin';
  const displayEmail = authUser?.email || 'shopzzysupport@heits.in';
  const displayRole = authUser?.role || 'DEMO';
  const initials = displayName
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0].toUpperCase())
    .join('') || 'HA';
  const [showNotifs, setShowNotifs] = useState(false);
  const [showProfile, setShowProfile] = useState(false);
  const [notifications, setNotifications] = useState(() =>
    buildNotifications(backendOnline, authUser)
  );
  const actionsRef = useRef(null);

  useEffect(() => {
    setNotifications(buildNotifications(backendOnline, authUser));
  }, [backendOnline, authUser]);

  useEffect(() => {
    const handleOutside = (e) => {
      if (actionsRef.current && !actionsRef.current.contains(e.target)) {
        setShowNotifs(false);
        setShowProfile(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, []);

  const unreadCount = notifications.filter((n) => n.unread).length;

  const markAllRead = () => {
    setNotifications((prev) => prev.map((n) => ({ ...n, unread: false })));
  };

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="mobile-menu-btn"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
        >
          <Menu size={20} />
        </button>
        <div className="topbar-title-group">
          <h1 className="topbar-title">{pageTitle}</h1>
          <span className="topbar-tagline">
            {PAGE_SUBTITLES[activePage] || 'Intelligent customer voice & support workspace'}
          </span>
        </div>
      </div>

      <div className="topbar-search-wrap">
        <Search size={16} className="topbar-search-icon" />
        <input
          type="search"
          className="topbar-search-input"
          placeholder="Search calls, docs, customers..."
          value={searchQuery}
          onChange={(e) => onSearchChange(e.target.value)}
          aria-label="Global workspace search"
        />
      </div>

      <div className="topbar-actions" ref={actionsRef}>
        <div
          className="system-status-pill"
          style={
            !backendOnline
              ? {
                  background: 'rgba(239, 68, 68, 0.12)',
                  borderColor: 'rgba(239, 68, 68, 0.35)',
                  color: 'var(--danger)',
                }
              : undefined
          }
          title={
            backendOnline
              ? 'All platform services are connected'
              : 'Backend services disconnected'
          }
        >
          <span
            className="status-dot"
            style={
              !backendOnline
                ? {
                    background: 'var(--danger)',
                    boxShadow: '0 0 0 3px rgba(239, 68, 68, 0.22)',
                  }
                : undefined
            }
          />
          <span>{backendOnline ? 'System Online' : 'Backend Offline'}</span>
        </div>

        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          title={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          aria-label="Toggle color theme"
        >
          {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={() => {
            setShowNotifs((prev) => !prev);
            setShowProfile(false);
          }}
          title="Notifications"
          aria-label="Open notifications"
        >
          <Bell size={18} />
          {unreadCount > 0 && <span className="notif-badge" />}
        </button>

        <button
          type="button"
          className="admin-profile-btn"
          onClick={() => {
            setShowProfile((prev) => !prev);
            setShowNotifs(false);
          }}
          aria-label="User profile menu"
        >
          <span className="admin-avatar">{initials}</span>
          <span className="admin-meta">
            <span className="admin-name">{displayName}</span>
            <span className="admin-role">
              {displayRole === 'ADMIN'
                ? 'Administrator'
                : displayRole === 'CUSTOMER'
                ? 'Customer'
                : 'AI Support Lead'}
            </span>
          </span>
        </button>

        {showNotifs && (
          <div className="topbar-popover" role="dialog" aria-label="Notifications">
            <div className="popover-header">
              <span>Notifications ({unreadCount})</span>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={markAllRead}
              >
                <CheckCheck size={14} /> Mark read
              </button>
            </div>
            <div className="popover-list">
              {notifications.map((item) => (
                <div
                  key={item.id}
                  className={`popover-item ${item.unread ? 'unread' : ''}`}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                    <strong>{item.title}</strong>
                    <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                      {item.time}
                    </span>
                  </div>
                  <span style={{ color: 'var(--text-secondary)', lineHeight: 1.4 }}>
                    {item.body}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {showProfile && (
          <div className="topbar-popover" role="dialog" aria-label="User Profile">
            <div className="popover-header">
              <span>{authUser ? 'Authenticated Session' : 'Demo Session'}</span>
              <span className="badge badge-blue">{displayRole}</span>
            </div>
            <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <ShieldCheck size={18} color="#2563eb" />
                <div style={{ fontSize: '0.83rem' }}>
                  <strong>{displayName}</strong>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.75rem' }}>
                    {displayEmail}
                  </div>
                </div>
              </div>
              <div style={{ display: 'flex', gap: 8 }}>
                {(!authUser || authUser.role === 'ADMIN') && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    style={{ flex: 1 }}
                    onClick={() => {
                      onNavigate('settings');
                      setShowProfile(false);
                    }}
                  >
                    Pipeline Settings
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  style={{ flex: 1 }}
                  onClick={() => {
                    onNavigate('voice-assistant');
                    setShowProfile(false);
                  }}
                >
                  <Sparkles size={14} /> Voice Desk
                </button>
              </div>
              {authUser && onLogout && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  style={{ width: '100%', justifyContent: 'center', color: '#be123c' }}
                  onClick={() => {
                    setShowProfile(false);
                    onLogout();
                  }}
                >
                  <LogOut size={14} /> Sign Out
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </header>
  );
}

export default Header;
