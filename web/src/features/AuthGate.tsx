import { useEffect, useState } from 'react';
import { api, apiUrl } from '../lib/api';

export function AuthGate({
  onAuthenticated,
  onCancel,
  allowCancel = false,
  initialError = '',
}: {
  onAuthenticated: (user: { id: string; email: string; name: string }) => void;
  onCancel?: () => void;
  allowCancel?: boolean;
  initialError?: string;
}) {
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [name, setName] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState(initialError);
  const [busy, setBusy] = useState(false);
  const [providers, setProviders] = useState<{ google: boolean; github: boolean }>({ google: false, github: false });

  useEffect(() => {
    api.authProviders().then((r) => setProviders(r.providers || { google: false, github: false })).catch(() => {});
  }, []);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError('');
    setBusy(true);
    try {
      const res =
        mode === 'register'
          ? await api.authRegister(email, name, password)
          : await api.authLogin(email, password);
      onAuthenticated(res.user);
    } catch (err: any) {
      setError(err.message || 'Authentication failed.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div
      style={{
        minHeight: '100vh',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 24,
        background: 'var(--bg)',
      }}
    >
      <div className="card" style={{ width: 'min(430px, 100%)', padding: 28 }}>
        <div className="breadcrumb" style={{ color: 'var(--accent)', marginBottom: 4 }}>
          SCARCITYLAB WORKSPACE
        </div>
        <h1 style={{ margin: '0 0 6px', fontSize: 22 }}>
          {mode === 'login' ? 'Sign in to continue' : 'Create your workspace'}
        </h1>
        <p style={{ margin: '0 0 18px', fontSize: 13, color: 'var(--muted)' }}>
          Sign in or register to access the Research Workbench. Each account has isolated datasets, experiments, and exports.
        </p>

        <div className="tabs" style={{ marginBottom: 16 }}>
          <button
            type="button"
            className="tab"
            aria-selected={mode === 'login'}
            onClick={() => { setMode('login'); setError(''); }}
          >
            Sign In
          </button>
          <button
            type="button"
            className="tab"
            aria-selected={mode === 'register'}
            onClick={() => { setMode('register'); setError(''); }}
          >
            Register
          </button>
        </div>

        {error && (
          <div className="card" style={{ borderColor: 'var(--danger)', color: 'var(--danger)', marginBottom: 14, padding: 10, fontSize: 12.5 }}>
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {mode === 'register' && (
            <div>
              <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Full name</label>
              <input
                className="input"
                required
                minLength={2}
                placeholder="Aditya Soni"
                value={name}
                onChange={(e) => setName(e.target.value)}
                style={{ width: '100%' }}
              />
            </div>
          )}
          <div>
            <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Email address</label>
            <input
              className="input"
              type="email"
              required
              placeholder="researcher@example.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              style={{ width: '100%' }}
            />
          </div>
          <div>
            <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Password (min 8 chars)</label>
            <input
              className="input"
              type="password"
              required
              minLength={8}
              placeholder="••••••••"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              style={{ width: '100%' }}
            />
          </div>
          <div style={{ display: 'flex', gap: 10, marginTop: 4 }}>
            <button type="submit" className="btn btn--primary" disabled={busy} style={{ flex: 1 }}>
              {busy ? 'Please wait...' : mode === 'login' ? 'Sign In' : 'Create Account'}
            </button>
            {allowCancel && onCancel && (
              <button type="button" className="btn btn--outline" onClick={onCancel}>
                Back
              </button>
            )}
          </div>
        </form>

        <div style={{ marginTop: 18, paddingTop: 14, borderTop: '1px solid var(--border)' }}>
          <div style={{ fontSize: 11.5, color: 'var(--muted)', marginBottom: 8, textAlign: 'center' }}>
            Or continue with OAuth 2.0
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <a
              href={providers.google ? apiUrl('/api/auth/oauth/google/start') : undefined}
              className="btn btn--outline"
              aria-disabled={!providers.google}
              title={providers.google ? 'Sign in with Google' : 'Set GOOGLE_OAUTH_CLIENT_ID & SECRET in .env to enable'}
              style={{ flex: 1, fontSize: 12.5, opacity: providers.google ? 1 : 0.5, pointerEvents: providers.google ? 'auto' : 'none' }}
            >
              Google
            </a>
            <a
              href={providers.github ? apiUrl('/api/auth/oauth/github/start') : undefined}
              className="btn btn--outline"
              aria-disabled={!providers.github}
              title={providers.github ? 'Sign in with GitHub' : 'Set GITHUB_OAUTH_CLIENT_ID & SECRET in .env to enable'}
              style={{ flex: 1, fontSize: 12.5, opacity: providers.github ? 1 : 0.5, pointerEvents: providers.github ? 'auto' : 'none' }}
            >
              GitHub
            </a>
          </div>
        </div>
      </div>
    </div>
  );
}
