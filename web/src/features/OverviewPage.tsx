import { useEffect, useState } from 'react';
import { api } from '../lib/api';
import type { Dataset, Experiment, Project } from '../lib/types';

export function OverviewPage({ onNavigate }: { onNavigate: (hash: string) => void }) {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState('');
  const [projName, setProjName] = useState('');
  const [projDesc, setProjDesc] = useState('');
  const [creating, setCreating] = useState(false);

  async function load() {
    try {
      const res = await api.overview();
      setData(res);
    } catch (err: any) {
      setError(err.message);
    }
  }

  useEffect(() => {
    load();
  }, []);

  async function handleCreateProject(e: React.FormEvent) {
    e.preventDefault();
    if (!projName.trim()) return;
    setCreating(true);
    try {
      await api.createProject(projName, projDesc);
      setProjName('');
      setProjDesc('');
      await load();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setCreating(false);
    }
  }

  const counts = data?.counts || { projects: 0, datasets: 0, completed_runs: 0, running_runs: 0 };
  const projects: Project[] = data?.projects || [];
  const experiments: Experiment[] = (data?.recent_experiments || []).filter(
    (e: Experiment) => !e.name.startsWith('E2E Acceptance Run')
  );
  const datasets: Dataset[] = data?.recent_datasets || [];

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Workspace / Overview</p>
          <h1 className="page-title">Your experiments, under one roof.</h1>
        </div>
        <div style={{ display: 'flex', gap: 10 }}>
          <button type="button" className="btn btn--outline" onClick={() => onNavigate('#/app/datasets')}>
            Manage datasets
          </button>
          <button type="button" className="btn btn--primary" onClick={() => onNavigate('#/app/experiments/new')}>
            New experiment
          </button>
        </div>
      </div>

      {error && <div className="card" style={{ borderColor: 'var(--danger)', color: 'var(--danger)', marginBottom: 16 }}>{error}</div>}

      <div className="grid-2" style={{ marginBottom: 24 }}>
        <button
          type="button"
          className="card"
          style={{ textAlign: 'left', cursor: 'pointer', borderColor: 'var(--border-strong)' }}
          onClick={() => onNavigate('#/app/experiments/new?mode=augmentation')}
        >
          <div className="breadcrumb" style={{ color: 'var(--accent)' }}>MODE A · AUGMENTATION LAB</div>
          <h2 style={{ fontSize: 16, margin: '4px 0 6px' }}>Improve model performance with limited real data</h2>
          <p style={{ margin: 0, fontSize: 13, color: 'var(--muted)' }}>
            Simulate training-data availability (10%–75%), compare CTGAN, TVAE, Gaussian Copula, and SMOTE, and validate on a sealed test set.
          </p>
        </button>
        <button
          type="button"
          className="card"
          style={{ textAlign: 'left', cursor: 'pointer', borderColor: 'var(--border-strong)' }}
          onClick={() => onNavigate('#/app/experiments/new?mode=standalone')}
        >
          <div className="breadcrumb" style={{ color: 'var(--accent)' }}>MODE B · STANDALONE STUDIO</div>
          <h2 style={{ fontSize: 16, margin: '4px 0 6px' }}>Generate a full synthetic dataset for independent use</h2>
          <p style={{ margin: 0, fontSize: 13, color: 'var(--muted)' }}>
            Specify an exact output row count (10–500,000), evaluate TSTR or targetless fidelity/privacy, and export CSV or Parquet.
          </p>
        </button>
      </div>

      <div className="grid-4" style={{ marginBottom: 24 }}>
        <div className="card">
          <div className="breadcrumb">Projects</div>
          <div className="tabular" style={{ fontSize: 28, fontWeight: 600 }}>{counts.projects}</div>
        </div>
        <div className="card">
          <div className="breadcrumb">Datasets</div>
          <div className="tabular" style={{ fontSize: 28, fontWeight: 600 }}>{counts.datasets}</div>
        </div>
        <div className="card">
          <div className="breadcrumb">Completed runs</div>
          <div className="tabular" style={{ fontSize: 28, fontWeight: 600 }}>{counts.completed_runs}</div>
        </div>
        <div className="card">
          <div className="breadcrumb">Running</div>
          <div className="tabular" style={{ fontSize: 28, fontWeight: 600 }}>{counts.running_runs}</div>
        </div>
      </div>

      <div className="grid-2" style={{ marginBottom: 24 }}>
        <div className="card">
          <h2 style={{ fontSize: 16, margin: '0 0 12px' }}>Projects</h2>
          <form onSubmit={handleCreateProject} style={{ display: 'flex', gap: 8, marginBottom: 14, flexWrap: 'wrap' }}>
            <input
              className="input"
              placeholder="New project name..."
              value={projName}
              onChange={(e) => setProjName(e.target.value)}
              aria-label="New project name"
              style={{ flex: 1, minWidth: 160 }}
            />
            <input
              className="input"
              placeholder="Research question (optional)"
              value={projDesc}
              onChange={(e) => setProjDesc(e.target.value)}
              aria-label="Project description"
              style={{ flex: 1, minWidth: 160 }}
            />
            <button type="submit" className="btn btn--primary" disabled={creating}>
              {creating ? 'Creating...' : 'Create'}
            </button>
          </form>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Name</th><th>Datasets</th><th>Experiments</th></tr>
              </thead>
              <tbody>
                {projects.map((p) => (
                  <tr key={p.id}>
                    <td><strong>{p.name}</strong></td>
                    <td className="tabular">{p.dataset_count ?? 0}</td>
                    <td className="tabular">{p.experiment_count ?? 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h2 style={{ fontSize: 16, margin: '0 0 12px' }}>Recent datasets</h2>
          {datasets.length === 0 ? (
            <p style={{ color: 'var(--muted)', fontSize: 13 }}>
              No datasets registered yet. Go to Datasets to upload a CSV or load credit_g / breast_cancer.
            </p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>Dataset</th><th>Rows × Cols</th><th>Source</th><th>Action</th></tr>
                </thead>
                <tbody>
                  {datasets.map((d) => (
                    <tr key={d.id}>
                      <td><strong>{d.name}</strong> (v{d.latest_version_number ?? 1})</td>
                      <td className="tabular">{d.row_count} × {d.column_count}</td>
                      <td><span className="pill">{d.source_type}</span></td>
                      <td>
                        <button
                          type="button"
                          className="btn btn--outline"
                          style={{ height: 28, padding: '0 10px', fontSize: 12 }}
                          onClick={() => onNavigate(`#/app/datasets/${d.id}`)}
                        >
                          Explore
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

      <div className="card">
        <h2 style={{ fontSize: 16, margin: '0 0 12px' }}>Recent experiments</h2>
        {experiments.length === 0 ? (
          <p style={{ color: 'var(--muted)', fontSize: 13 }}>
            No experiments yet. Click <strong>New experiment</strong> to configure your first scarcity study.
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Dataset</th>
                  <th>Target</th>
                  <th>Scarcity</th>
                  <th>Generators</th>
                  <th>Latest Run</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {experiments.map((e) => (
                  <tr key={e.id}>
                    <td><strong>{e.name}</strong></td>
                    <td>{e.dataset_name} v{e.dataset_version_number}</td>
                    <td className="tabular">{e.target_column} ({e.positive_class})</td>
                    <td className="tabular">{e.configuration.scarcity_levels.map((s) => `${Math.round(s * 100)}%`).join(', ')}</td>
                    <td>{e.configuration.generators.join(', ')}</td>
                    <td>
                      <span className={`pill ${e.latest_run_status === 'COMPLETED' ? 'pill--ok' : 'pill--warn'}`}>
                        {e.latest_run_status || 'DRAFT'}
                      </span>
                    </td>
                    <td>
                      {e.latest_run_id && (
                        <button
                          type="button"
                          className="btn btn--outline"
                          style={{ height: 28, padding: '0 10px', fontSize: 12 }}
                          onClick={() =>
                            onNavigate(
                              e.latest_run_status === 'COMPLETED'
                                ? `#/app/results/${e.latest_run_id}`
                                : `#/app/runs/${e.latest_run_id}`
                            )
                          }
                        >
                          {e.latest_run_status === 'COMPLETED' ? 'Results Lab' : 'Monitor'}
                        </button>
                      )}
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
