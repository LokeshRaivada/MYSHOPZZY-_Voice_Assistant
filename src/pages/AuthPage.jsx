import React, { useState } from 'react';
import {
  Lock,
  Mail,
  User,
  Phone,
  Globe,
  LogIn,
  UserPlus,
  AlertCircle,
  ShieldCheck,
  Eye,
  EyeOff,
  Mic,
  Cpu,
  Volume2,
  Database,
  Loader2,
} from 'lucide-react';
import HeitsLogo from '../assets/HeitsLogo';
import { authApi } from '../services/api';

export function AuthPage({ onAuthSuccess }) {
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [fullName, setFullName] = useState('');
  const [phone, setPhone] = useState('');
  const [preferredLanguage, setPreferredLanguage] = useState('English');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');

    if (mode === 'register' && fullName.trim().length < 2) {
      setError('Full name must be at least 2 characters.');
      return;
    }
    if (mode === 'register' && password.length < 8) {
      setError('Password must be at least 8 characters long.');
      return;
    }

    setLoading(true);
    try {
      const response =
        mode === 'login'
          ? await authApi.login({ email, password })
          : await authApi.register({
              email,
              full_name: fullName,
              password,
              phone: phone.trim() || null,
              preferred_language: preferredLanguage,
            });
      const { access_token, user } = response.data || {};
      if (!access_token || !user) {
        throw new Error('Authentication server did not return a session token.');
      }
      localStorage.setItem('heits_auth_token', access_token);
      localStorage.setItem('heits_auth_user', JSON.stringify(user));
      onAuthSuccess?.(user, access_token);
    } catch (err) {
      const serverMsg =
        err?.response?.data?.error?.message ||
        err?.response?.data?.detail?.[0]?.msg ||
        err?.message ||
        'Authentication failed. Please check your credentials.';
      setError(serverMsg);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-shell">
      <div className="auth-split">
        <aside className="auth-brand-panel" aria-label="MyShopzzy Platform Overview">
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 22 }}>
              <HeitsLogo size={44} />
              <div>
                <div style={{ fontSize: '1.15rem', fontWeight: 800, letterSpacing: '-0.01em' }}>
                  MyShopzzy AI
                </div>
                <div style={{ fontSize: '0.78rem', color: '#7dd3fc', fontWeight: 600 }}>
                  AI Sales Calling & CRM Agent
                </div>
              </div>
            </div>

            <h2
              style={{
                margin: '0 0 12px',
                fontFamily: 'var(--font-display)',
                fontSize: '1.55rem',
                fontWeight: 800,
                lineHeight: 1.22,
              }}
            >
              Consultative AI Sales Calls. Grounded in MyShopzzy.
            </h2>
            <p style={{ margin: '0 0 24px', fontSize: '0.88rem', color: '#cbd5e1', lineHeight: 1.6 }}>
              Qualify sellers naturally across inbound and outbound voice calls, match their business
              needs to Pro, Advance, or International plans, and track Hot, Warm, and Cold leads.
            </p>

            <ul className="auth-feature-list">
              <li className="auth-feature-item">
                <Mic size={16} color="var(--accent)" style={{ flexShrink: 0, marginTop: 2 }} />
                <span>
                  <strong style={{ color: '#fff' }}>Natural Speech Recognition:</strong> Continuous
                  multilingual capture with natural customer interruption support.
                </span>
              </li>
              <li className="auth-feature-item">
                <Cpu size={16} color="var(--accent)" style={{ flexShrink: 0, marginTop: 2 }} />
                <span>
                  <strong style={{ color: '#fff' }}>MyShopzzy Knowledge Base:</strong> Verified
                  plan pricing, POS, Shiprocket/Shipmozo shipping, and objection handling.
                </span>
              </li>
              <li className="auth-feature-item">
                <Volume2 size={16} color="var(--accent)" style={{ flexShrink: 0, marginTop: 2 }} />
                <span>
                  <strong style={{ color: '#fff' }}>Multilingual Sales Voices:</strong> Clear,
                  conversational responses in English, Telugu, Hindi, and mixed speech.
                </span>
              </li>
              <li className="auth-feature-item">
                <Database size={16} color="var(--accent)" style={{ flexShrink: 0, marginTop: 2 }} />
                <span>
                  <strong style={{ color: '#fff' }}>Sales Lead CRM:</strong> Automatic Hot/Warm/Cold
                  qualification, requirements capture, and demo callback tracking.
                </span>
              </li>
            </ul>
          </div>

          <div
            style={{
              paddingTop: 16,
              borderTop: '1px solid rgba(148, 163, 184, 0.2)',
              fontSize: '0.75rem',
              color: '#9AA8C1',
            }}
          >
            Customer accounts have private access to voice chat and conversation history.
          </div>
        </aside>

        <section className="auth-form-panel" aria-label="Account Authentication">
          <div style={{ marginBottom: 20 }}>
            <h1
              style={{
                margin: '0 0 4px',
                fontFamily: 'var(--font-display)',
                fontSize: '1.35rem',
                fontWeight: 800,
                color: 'var(--text-primary)',
              }}
            >
              {mode === 'login' ? 'Welcome back' : 'Create Customer Account'}
            </h1>
            <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-muted)' }}>
              {mode === 'login'
                ? 'Sign in with your Admin or Customer credentials.'
                : 'Register a private Customer Portal account to talk with MyShopzzy AI.'}
            </p>
          </div>

          <div className="topic-pills" role="tablist" style={{ borderRadius: 12, marginBottom: 18 }}>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'login'}
              className={`topic-pill ${mode === 'login' ? 'active' : ''}`}
              onClick={() => {
                setMode('login');
                setError('');
              }}
              style={{ flex: 1, display: 'inline-flex', alignItems: 'center', justifyContent: 'center', gap: 6 }}
            >
              <LogIn size={14} />
              Sign In
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'register'}
              className={`topic-pill ${mode === 'register' ? 'active' : ''}`}
              onClick={() => {
                setMode('register');
                setError('');
              }}
              style={{ flex: 1, display: 'inline-flex', alignItems: 'center', justifyContent: 'center', gap: 6 }}
            >
              <UserPlus size={14} />
              Register Customer
            </button>
          </div>

          {error && (
            <div
              role="alert"
              style={{
                display: 'flex',
                alignItems: 'flex-start',
                gap: 8,
                padding: '10px 12px',
                marginBottom: 16,
                borderRadius: 10,
                background: 'rgba(225, 29, 72, 0.12)',
                border: '1px solid rgba(225, 29, 72, 0.35)',
                color: '#f43f5e',
                fontSize: '0.82rem',
              }}
            >
              <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            {mode === 'register' && (
              <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: '0.82rem' }}>
                <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Full Name</span>
                <div style={{ position: 'relative' }}>
                  <User
                    size={15}
                    style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }}
                  />
                  <input
                    type="text"
                    required
                    minLength={2}
                    className="input-control"
                    style={{ width: '100%', paddingLeft: 36 }}
                    placeholder="Lokesh Raivada"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                  />
                </div>
              </label>
            )}

            <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: '0.82rem' }}>
              <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Email Address</span>
              <div style={{ position: 'relative' }}>
                <Mail
                  size={15}
                  style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }}
                />
                <input
                  type="email"
                  required
                  className="input-control"
                  style={{ width: '100%', paddingLeft: 36 }}
                  placeholder="you@example.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>
            </label>

            <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: '0.82rem' }}>
              <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Password</span>
              <div style={{ position: 'relative' }}>
                <Lock
                  size={15}
                  style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }}
                />
                <input
                  type={showPassword ? 'text' : 'password'}
                  required
                  minLength={mode === 'register' ? 8 : 1}
                  className="input-control"
                  style={{ width: '100%', paddingLeft: 36, paddingRight: 38 }}
                  placeholder={mode === 'register' ? 'Minimum 8 characters' : 'Enter your password'}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
                <button
                  type="button"
                  className="auth-pw-toggle"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  title={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                </button>
              </div>
            </label>

            {mode === 'register' && (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: 12 }}>
                <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: '0.82rem' }}>
                  <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>
                    Phone (Optional)
                  </span>
                  <div style={{ position: 'relative' }}>
                    <Phone
                      size={15}
                      style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }}
                    />
                    <input
                      type="tel"
                      className="input-control"
                      style={{ width: '100%', paddingLeft: 36 }}
                      placeholder="+91 98765 43210"
                      value={phone}
                      onChange={(e) => setPhone(e.target.value)}
                    />
                  </div>
                </label>

                <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: '0.82rem' }}>
                  <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>
                    Preferred Language
                  </span>
                  <div style={{ position: 'relative' }}>
                    <Globe
                      size={15}
                      style={{ position: 'absolute', left: 12, top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }}
                    />
                    <select
                      className="input-control"
                      style={{ width: '100%', paddingLeft: 36 }}
                      value={preferredLanguage}
                      onChange={(e) => setPreferredLanguage(e.target.value)}
                    >
                      <option value="English">English</option>
                      <option value="Telugu">Telugu (తెలుగు)</option>
                      <option value="Hindi">Hindi (हिन्दी)</option>
                    </select>
                  </div>
                </label>
              </div>
            )}

            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading}
              style={{ width: '100%', height: 42, justifyContent: 'center', marginTop: 4 }}
            >
              {loading ? (
                <>
                  <Loader2 size={16} className="spin-icon" />
                  {mode === 'login' ? 'Signing in...' : 'Creating account...'}
                </>
              ) : mode === 'login' ? (
                'Sign In to Workspace'
              ) : (
                'Create Customer Account'
              )}
            </button>
          </form>

          <div
            style={{
              marginTop: 18,
              paddingTop: 14,
              borderTop: '1px solid var(--border-color)',
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              fontSize: '0.75rem',
              color: 'var(--muted)',
            }}
          >
            <ShieldCheck size={15} color="var(--primary)" style={{ flexShrink: 0 }} />
            <span>Protected by role-based access control and encrypted session tokens.</span>
          </div>
        </section>
      </div>
    </div>
  );
}

export default AuthPage;
