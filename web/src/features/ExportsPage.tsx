import { useEffect, useState } from 'react';
import { api, apiUrl } from '../lib/api';
import type { Experiment } from '../lib/types';

export function ExportsPage({ onNavigate }: { onNavigate: (hash: string) => void }) {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .listExperiments()
      .then((r) => setExperiments(r.experiments || []))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  const completed = experiments.filter(
    (e) => e.latest_run_status === 'COMPLETED' && e.latest_run_id && !e.name.startsWith('E2E Acceptance Run')
  );

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Workspace / Exports</p>
          <h1 className="page-title">Synthetic dataset exports</h1>
          <p style={{ fontSize: 13, color: 'var(--muted)', margin: '4px 0 0' }}>
            Download selected synthetic datasets in CSV or Parquet format with evaluation-consistent provenance.
          </p>
        </div>
      </div>

      {error && <div className="card" style={{ color: 'var(--danger)', marginBottom: 16 }}>{error}</div>}

      <div className="card">
        {loading ? (
          <p style={{ color: 'var(--muted)', fontSize: 13 }}>Loading available exports...</p>
        ) : completed.length === 0 ? (
          <div>
            <h3 style={{ margin: '0 0 6px', fontSize: 15 }}>No completed exports yet</h3>
            <p style={{ color: 'var(--muted)', fontSize: 13, marginBottom: 14 }}>
              Run an Augmentation Lab or Standalone Studio experiment to generate and validate exportable synthetic datasets.
            </p>
            <div style={{ display: 'flex', gap: 10 }}>
              <button type="button" className="btn btn--primary" onClick={() => onNavigate('#/app/experiments/new?mode=augmentation')}>
                + Augmentation Lab
              </button>
              <button type="button" className="btn btn--outline" onClick={() => onNavigate('#/app/experiments/new?mode=standalone')}>
                + Standalone Studio
              </button>
            </div>
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Mode</th>
                  <th>Dataset</th>
                  <th>Scope / Rows</th>
                  <th>Generators</th>
                  <th>Exports</th>
                </tr>
              </thead>
              <tbody>
                {completed.map((e) => {
                  const mode = e.configuration?.mode || e.mode || 'augmentation';
                  const runId = e.latest_run_id!;
                  const scope =
                    mode === 'standalone'
                      ? `${e.configuration?.requested_rows || 'Auto'} rows`
                      : e.configuration.scarcity_levels.map((s) => `${Math.round(s * 100)}%`).join(', ');
                  return (
                    <tr key={e.id}>
                      <td><strong>{e.name}</strong></td>
                      <td>
                        <span className="pill pill--info">
                          {mode === 'standalone' ? 'Standalone Studio' : 'Augmentation Lab'}
                        </span>
                      </td>
                      <td>{e.dataset_name} v{e.dataset_version_number}</td>
                      <td className="tabular">{scope}</td>
                      <td>{e.configuration.generators.join(', ')}</td>
                      <td style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        <a className="btn btn--primary" style={{ height: 28, padding: '0 10px', fontSize: 12 }} href={apiUrl(`/api/runs/${runId}/export?format=csv`)}>
                          ↓ CSV
                        </a>
                        <a className="btn btn--outline" style={{ height: 28, padding: '0 10px', fontSize: 12 }} href={apiUrl(`/api/runs/${runId}/export?format=parquet`)}>
                          ↓ Parquet
                        </a>
                        <button
                          type="button"
                          className="btn btn--outline"
                          style={{ height: 28, padding: '0 10px', fontSize: 12 }}
                          onClick={() => onNavigate(`#/app/results/${runId}`)}
                        >
                          Results Lab
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
