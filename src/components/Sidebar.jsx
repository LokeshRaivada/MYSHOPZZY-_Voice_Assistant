import React from 'react';
import {
  LayoutDashboard,
  Mic,
  PhoneIncoming,
  Radio,
  History,
  BookOpen,
  Users,
  BarChart3,
  Settings,
  ChevronLeft,
  ChevronRight,
  Cpu,
} from 'lucide-react';
import HeitsLogo from '../assets/HeitsLogo';

export const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard, roles: ['ADMIN'] },
  { id: 'voice-assistant', label: 'AI Voice Assistant', icon: Mic, badge: 'Voice', roles: ['ADMIN', 'CUSTOMER'] },
  { id: 'incoming-calls', label: 'Incoming Calls', icon: PhoneIncoming, badge: 'Phone', roles: ['ADMIN'] },
  { id: 'live-conversations', label: 'Live Conversations', icon: Radio, roles: ['ADMIN'] },
  { id: 'conversations', label: 'Conversation History', icon: History, roles: ['ADMIN', 'CUSTOMER'] },
  { id: 'knowledge-base', label: 'Knowledge Base', icon: BookOpen, roles: ['ADMIN'] },
  { id: 'customers', label: 'Customers', icon: Users, roles: ['ADMIN'] },
  { id: 'analytics', label: 'Analytics', icon: BarChart3, roles: ['ADMIN'] },
  { id: 'settings', label: 'Settings', icon: Settings, roles: ['ADMIN'] },
];

export function Sidebar({
  activePage,
  onNavigate,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  backendOnline = false,
  userRole = 'ADMIN',
}) {
  const visibleItems = NAV_ITEMS.filter(
    (item) => !item.roles || item.roles.includes(userRole)
  );
  const handleSelect = (id) => {
    onNavigate(id);
    if (mobileOpen) {
      onCloseMobile();
    }
  };

  return (
    <>
      <div
        className={`sidebar-backdrop ${mobileOpen ? 'visible' : ''}`}
        onClick={onCloseMobile}
        aria-hidden="true"
      />
      <aside
        className={`sidebar ${collapsed ? 'collapsed' : ''} ${
          mobileOpen ? 'mobile-open' : ''
        }`}
        aria-label="Primary Sidebar Navigation"
      >
        <div className="sidebar-header">
          <div className="sidebar-brand">
            <HeitsLogo size={36} />
            {!collapsed && (
              <div className="sidebar-brand-text">
                <span className="sidebar-brand-title">HEITS AI</span>
                <span className="sidebar-brand-sub">Voice Assistant</span>
              </div>
            )}
          </div>
          <button
            type="button"
            className="sidebar-collapse-btn"
            onClick={onToggleCollapse}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
          </button>
        </div>

        <nav className="sidebar-nav">
          {!collapsed && (
            <div className="sidebar-section-label">
              {userRole === 'CUSTOMER' ? 'Customer Portal' : 'Admin Workspace'}
            </div>
          )}
          {visibleItems.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`sidebar-item ${isActive ? 'active' : ''}`}
                onClick={() => handleSelect(item.id)}
                title={collapsed ? item.label : undefined}
                aria-current={isActive ? 'page' : undefined}
              >
                <Icon size={19} strokeWidth={2} />
                {!collapsed && <span>{item.label}</span>}
                {!collapsed && item.badge && (
                  <span className="sidebar-item-badge">{item.badge}</span>
                )}
              </button>
            );
          })}
        </nav>

        {!collapsed && (
          <div className="sidebar-footer">
            <div className="sidebar-status-card">
              <div className="sidebar-status-row">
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
                  aria-hidden="true"
                />
                <span>{backendOnline ? 'System Online' : 'Backend Offline'}</span>
              </div>
            </div>
          </div>
        )}
      </aside>
    </>
  );
}

export default Sidebar;
