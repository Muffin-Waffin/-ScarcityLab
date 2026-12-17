import { useEffect, useState } from 'react';
import { api, apiUrl } from '../lib/api';
import type { ThemeMode } from '../lib/types';

export function ReportsPage({ onNavigate }: { onNavigate: (hash: string) => void }) {
  const [reports, setReports] = useState<any[]>([]);
  const [error, setError] = useState('');

  useEffect(() => {
    api.listReports().then((r) => setReports(r.reports || [])).catch((e) => setError(e.message));
  }, []);

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Reports / Library</p>
          <h1 className="page-title">Reproducible evaluation reports</h1>
        </div>
      </div>
      {error && <div className="card" style={{ color: 'var(--danger)', marginBottom: 16 }}>{error}</div>}
      <div className="card">
        {reports.length === 0 ? (
          <p style={{ color: 'var(--muted)', fontSize: 13 }}>
            No exported reports yet. Open any completed run in Results Lab and click <strong>Export HTML Report</strong>.
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead><tr><th>Report</th><th>Experiment</th><th>Run ID</th><th>Created</th><th>Actions</th></tr></thead>
              <tbody>
                {reports.map((r) => (
                  <tr key={r.id}>
                    <td><strong>{r.title}</strong></td>
                    <td>{r.experiment_name}</td>
                    <td className="tabular">{r.run_id}</td>
                    <td className="tabular">{r.created_at}</td>
                    <td style={{ display: 'flex', gap: 8 }}>
                      <a className="btn btn--outline" style={{ height: 28, padding: '0 10px', fontSize: 12 }} href={apiUrl(`/api/reports/${r.id}/download`)} target="_blank" rel="noreferrer">
                        Open / Print PDF
                      </a>
                      <button type="button" className="btn btn--outline" style={{ height: 28, padding: '0 10px', fontSize: 12 }} onClick={() => onNavigate(`#/app/results/${r.run_id}`)}>
                        Results Lab
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

export function SettingsPage({
  theme,
  onSetTheme,
}: {
  theme: ThemeMode;
  onSetTheme: (t: ThemeMode) => void;
}) {
  const [settings, setSettings] = useState<any>(null);
  const [ver, setVer] = useState<any>(null);
  const [savedMsg, setSavedMsg] = useState('');

  useEffect(() => {
    Promise.all([api.getSettings(), api.version()]).then(([s, v]) => {
      setSettings(s.settings);
      setVer(v);
    });
  }, []);

  async function save(updates: Record<string, unknown>) {
    const res = await api.patchSettings(updates);
    setSettings(res.settings);
    setSavedMsg('Settings saved.');
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Workspace / Settings</p>
          <h1 className="page-title">Preferences &amp; environment</h1>
        </div>
      </div>

      {savedMsg && <div className="card" style={{ borderColor: 'var(--accent)', marginBottom: 16, fontSize: 13 }}>{savedMsg}</div>}

      <div className="grid-2">
        <div className="card">
          <h2 style={{ fontSize: 16, margin: '0 0 14px' }}>Workspace preferences</h2>
          {settings && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div>
                <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Theme</label>
                <select className="input" value={theme} onChange={(e) => { const t = e.target.value as ThemeMode; onSetTheme(t); save({ theme: t }); }}>
                  <option value="light">Light (Scientific Editorial)</option>
                  <option value="dark">Dark (Observatory)</option>
                </select>
              </div>
              <div>
                <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Default primary metric</label>
                <select className="input" value={settings.default_metric} onChange={(e) => save({ default_metric: e.target.value })}>
                  <option value="f1">F1</option>
                  <option value="pr_auc">PR-AUC</option>
                  <option value="roc_auc">ROC-AUC</option>
                </select>
              </div>
              <div>
                <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Default repetitions</label>
                <input className="input" type="number" min={1} max={10} value={settings.default_repetitions} onChange={(e) => save({ default_repetitions: Number(e.target.value) })} />
              </div>
              <div>
                <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Max CSV upload size (MB)</label>
                <input className="input" type="number" min={1} max={100} value={settings.max_upload_mb} onChange={(e) => save({ max_upload_mb: Number(e.target.value) })} />
              </div>
            </div>
          )}
        </div>

        <div className="card">
          <h2 style={{ fontSize: 16, margin: '0 0 14px' }}>Retention &amp; package versions</h2>
          <p style={{ fontSize: 13, color: 'var(--muted)', lineHeight: 1.55 }}>
            Uploaded datasets, SQLite metadata, and generated artifacts are stored locally under <code>results/</code>. Delete any dataset from the Dataset Library to remove its stored files.
          </p>
          {ver && (
            <div className="table-wrap">
              <table>
                <thead><tr><th>Package</th><th>Version</th></tr></thead>
                <tbody>
                  <tr><td>Python</td><td className="tabular">{ver.python}</td></tr>
                  {Object.entries(ver.packages || {}).map(([k, v]) => (
                    <tr key={k}><td>{k}</td><td className="tabular">{String(v)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
