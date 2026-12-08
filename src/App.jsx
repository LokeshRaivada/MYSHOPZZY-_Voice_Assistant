import React, { useState, useEffect, useCallback } from 'react';
import { CheckCircle2, X } from 'lucide-react';
import Sidebar, { NAV_ITEMS } from './components/Sidebar';
import Header from './components/Header';
import Dashboard from './pages/Dashboard';
import VoiceAssistant from './pages/VoiceAssistant';
import IncomingCalls from './pages/IncomingCalls';
import LiveConversations from './pages/LiveConversations';
import Conversations from './pages/Conversations';
import KnowledgeBase from './pages/KnowledgeBase';
import Customers from './pages/Customers';
import Analytics from './pages/Analytics';
import Settings from './pages/Settings';
import AuthPage from './pages/AuthPage';
import { authApi, checkBackendHealth } from './services/api';

const ADMIN_ONLY_PAGES = new Set([
  'dashboard',
  'incoming-calls',
  'live-conversations',
  'knowledge-base',
  'customers',
  'analytics',
  'settings',
]);

export function App() {
  const [activePage, setActivePage] = useState('dashboard');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [backendOnline, setBackendOnline] = useState(false);
  const [backendError, setBackendError] = useState('');
  const [retryingConnection, setRetryingConnection] = useState(false);
  const [authUser, setAuthUser] = useState(() => {
    try {
      const saved = localStorage.getItem('heits_auth_user');
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  });
  const [authChecking, setAuthChecking] = useState(true);
  const [toastMessage, setToastMessage] = useState('');
  const [resumeRequest, setResumeRequest] = useState(null);
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem('heits_theme') || 'dark';
    } catch {
      return 'dark';
    }
  });

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('heits_theme', theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

  const verifyConnection = useCallback(async ({ manual = false } = {}) => {
    if (manual) setRetryingConnection(true);
    try {
      const res = await checkBackendHealth();
      const online = Boolean(res.connected);
      setBackendOnline(online);
      setBackendError(online ? '' : res.error || 'Backend services unreachable.');
      if (online && localStorage.getItem('heits_auth_token')) {
        try {
          const meRes = await authApi.me();
          setAuthUser(meRes.data);
          localStorage.setItem('heits_auth_user', JSON.stringify(meRes.data));
          if (meRes.data.role === 'CUSTOMER') {
            setActivePage('voice-assistant');
          }
        } catch {
          setAuthUser(null);
        }
      } else if (online && !localStorage.getItem('heits_auth_token')) {
        setAuthUser(null);
      }
      if (manual && online) {
        setToastMessage('Connected to backend services.');
      }
      return online;
    } finally {
      setAuthChecking(false);
      if (manual) setRetryingConnection(false);
    }
  }, []);

  useEffect(() => {
    verifyConnection();
  }, [verifyConnection]);

  // Automatically re-check backend health every 4s while disconnected
  useEffect(() => {
    if (backendOnline) return undefined;
    const pollId = setInterval(() => {
      verifyConnection();
    }, 4000);
    return () => clearInterval(pollId);
  }, [backendOnline, verifyConnection]);

  useEffect(() => {
    const handleAuthExpired = () => {
      setAuthUser(null);
      setToastMessage('Session expired or signed out. Please log in again.');
    };
    window.addEventListener('heits-auth-expired', handleAuthExpired);
    return () => window.removeEventListener('heits-auth-expired', handleAuthExpired);
  }, []);

  const showToast = useCallback((msg) => {
    setToastMessage(msg);
  }, []);

  const handleAuthSuccess = useCallback((user) => {
    setAuthUser(user);
    setActivePage(user.role === 'ADMIN' ? 'dashboard' : 'voice-assistant');
    setToastMessage(`Signed in as ${user.full_name} (${user.role})`);
  }, []);

  const handleLogout = useCallback(async () => {
    try {
      await authApi.logout();
    } catch {
      // Ignore network errors on logout cleanup
    }
    localStorage.removeItem('heits_auth_token');
    localStorage.removeItem('heits_auth_user');
    setAuthUser(null);
    setActivePage('dashboard');
    setToastMessage('Signed out successfully.');
  }, []);

  useEffect(() => {
    if (!toastMessage) return;
    const timer = setTimeout(() => setToastMessage(''), 3400);
    return () => clearTimeout(timer);
  }, [toastMessage]);

  const handleReopenConversation = useCallback((call) => {
    setResumeRequest({
      conversationId: call.id,
      language: call.language || 'English',
      nonce: Date.now(),
    });
    setActivePage('voice-assistant');
  }, []);

  const effectiveRole = authUser?.role || 'ADMIN';
  const currentNav = NAV_ITEMS.find((item) => item.id === activePage) || NAV_ITEMS[0];

  const handleNavigate = useCallback(
    (pageId) => {
      if (effectiveRole === 'CUSTOMER' && ADMIN_ONLY_PAGES.has(pageId)) {
        setActivePage('voice-assistant');
        return;
      }
      setActivePage(pageId);
    },
    [effectiveRole]
  );

  if (backendOnline && authChecking) {
    return (
      <div style={{ minHeight: '100vh', display: 'grid', placeItems: 'center', color: 'var(--text-muted)' }}>
        Verifying session...
      </div>
    );
  }

  if (backendOnline && !authUser) {
    return <AuthPage onAuthSuccess={handleAuthSuccess} />;
  }

  const renderPage = () => {
    const safePage =
      effectiveRole === 'CUSTOMER' && ADMIN_ONLY_PAGES.has(activePage)
        ? 'voice-assistant'
        : activePage;
    const connProps = {
      backendOnline,
      backendError,
      retryingConnection,
      onRetryConnection: () => verifyConnection({ manual: true }),
    };

    switch (safePage) {
      case 'dashboard':
        return (
          <Dashboard
            onNavigate={setActivePage}
            searchQuery={searchQuery}
            {...connProps}
          />
        );
      case 'voice-assistant':
        return (
          <VoiceAssistant
            {...connProps}
            authUser={authUser}
            resumeRequest={resumeRequest}
            onNotify={showToast}
          />
        );
      case 'incoming-calls':
        return (
          <IncomingCalls
            searchQuery={searchQuery}
            {...connProps}
            onNotify={showToast}
          />
        );
      case 'live-conversations':
        return (
          <LiveConversations
            onNotify={showToast}
            {...connProps}
          />
        );
      case 'conversations':
        return (
          <Conversations
            searchQuery={searchQuery}
            {...connProps}
            authUser={authUser}
            onNotify={showToast}
            onReopenConversation={handleReopenConversation}
          />
        );
      case 'knowledge-base':
        return (
          <KnowledgeBase
            searchQuery={searchQuery}
            onNotify={showToast}
            {...connProps}
          />
        );
      case 'customers':
        return (
          <Customers
            searchQuery={searchQuery}
            {...connProps}
            onNotify={showToast}
          />
        );
      case 'analytics':
        return <Analytics {...connProps} />;
      case 'settings':
        return (
          <Settings
            onNotify={showToast}
            {...connProps}
          />
        );
      default:
        return (
          <Dashboard
            onNavigate={setActivePage}
            searchQuery={searchQuery}
            {...connProps}
          />
        );
    }
  };

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onNavigate={handleNavigate}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((prev) => !prev)}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        backendOnline={backendOnline}
        userRole={effectiveRole}
      />

      <div className={`app-main ${sidebarCollapsed ? 'sidebar-collapsed' : ''}`}>
        <Header
          activePage={activePage}
          pageTitle={currentNav.label}
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          theme={theme}
          onToggleTheme={() => setTheme((prev) => (prev === 'light' ? 'dark' : 'light'))}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          backendOnline={backendOnline}
          onNavigate={handleNavigate}
          authUser={authUser}
          onLogout={handleLogout}
        />

        <main className="page-content">{renderPage()}</main>
      </div>

      {toastMessage && (
        <div className="toast-banner" role="status" aria-live="polite">
          <CheckCircle2 size={17} color="#22D3EE" style={{ flexShrink: 0 }} />
          <span style={{ flex: 1 }}>{toastMessage}</span>
          <button
            type="button"
            onClick={() => setToastMessage('')}
            aria-label="Dismiss notification"
            style={{
              background: 'none',
              border: 'none',
              color: '#9AA8C1',
              cursor: 'pointer',
              padding: 2,
              display: 'inline-flex',
              alignItems: 'center',
            }}
          >
            <X size={14} />
          </button>
        </div>
      )}
    </div>
  );
}

export default App;
