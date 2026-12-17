import { useEffect, useState } from 'react';
import { ThemeModal, type ThemeModalConfig } from '../components/ThemeModal';
import { api, apiUrl, getAuthToken } from '../lib/api';
import type { Dataset, DatasetVersion, SchemaColumn } from '../lib/types';

export function DatasetsPage({
  datasetId,
  onNavigate,
}: {
  datasetId?: string;
  onNavigate: (hash: string) => void;
}) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDs, setSelectedDs] = useState<Dataset | null>(null);
  const [activeVer, setActiveVer] = useState<DatasetVersion | null>(null);
  const [tab, setTab] = useState<'overview' | 'schema' | 'distributions' | 'quality' | 'pii'>('overview');
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [error, setError] = useState('');
  const [statusMsg, setStatusMsg] = useState('');
  const [previewRows, setPreviewRows] = useState<any>(null);
  const [modal, setModal] = useState<ThemeModalConfig | null>(null);

  async function loadList() {
    const res = await api.listDatasets();
    setDatasets(res.datasets || []);
  }

  async function loadDetail(id: string) {
    const res = await api.getDataset(id);
    setSelectedDs(res.dataset);
    if (res.versions?.length) {
      setActiveVer(res.versions[0]);
      const prev = await api.previewVersion(id, res.versions[0].id, 1);
      setPreviewRows(prev);
    }
  }

  useEffect(() => {
    loadList().catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    if (datasetId) {
      loadDetail(datasetId).catch((e) => setError(e.message));
    } else {
      setSelectedDs(null);
      setActiveVer(null);
    }
  }, [datasetId]);

  function handleCsvUpload(file: File) {
    setError('');
    setStatusMsg('');
    setUploadProgress(0);
    const xhr = new XMLHttpRequest();
    const fd = new FormData();
    fd.append('file', file);
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) setUploadProgress(Math.round((ev.loaded / ev.total) * 100));
    };
    xhr.onload = async () => {
      setUploadProgress(null);
      try {
        const res = JSON.parse(xhr.responseText);
        if (xhr.status >= 400) {
          setError(res?.error?.message || 'Upload failed.');
          return;
        }
        if (res?.version?.id) {
          localStorage.setItem('scarcitylab-last-version-id', res.version.id);
        }
        await loadList();
        onNavigate(`#/app/datasets/${res.dataset.id}`);
      } catch {
        setError('Invalid server response during upload.');
      }
    };
    xhr.onerror = () => {
      setUploadProgress(null);
      setError('Network error during CSV upload.');
    };
    xhr.open('POST', apiUrl('/api/datasets/upload'));
    xhr.withCredentials = true;
    const tok = getAuthToken();
    if (tok) xhr.setRequestHeader('Authorization', `Bearer ${tok}`);
    xhr.send(fd);
  }

  async function handleSample(name: string) {
    setError('');
    setStatusMsg(`Registering ${name}...`);
    try {
      const res = await api.registerSample(name);
      if (res?.version?.id) {
        localStorage.setItem('scarcitylab-last-version-id', res.version.id);
      }
      await loadList();
      onNavigate(`#/app/datasets/${res.dataset.id}`);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setStatusMsg('');
    }
  }

  async function handleSaveSchema(updated: SchemaColumn[]) {
    if (!selectedDs || !activeVer) return;
    const res = await api.updateSchema(selectedDs.id, activeVer.id, updated);
    setActiveVer(res.version);
    setStatusMsg('Confirmed schema saved.');
  }

  async function handleSavePii(actions: Record<string, string>) {
    if (!selectedDs || !activeVer) return;
    const res = await api.updatePiiActions(selectedDs.id, activeVer.id, actions);
    setActiveVer(res.version);
    setStatusMsg('PII Shield actions saved.');
  }

  function handleDelete(id: string) {
    setModal({
      mode: 'confirm',
      title: 'Delete dataset?',
      message: 'This will permanently delete the dataset and all stored versions.',
      confirmLabel: 'Delete dataset',
      danger: true,
      onConfirm: async () => {
        await api.deleteDataset(id);
        await loadList();
        onNavigate('#/app/datasets');
      },
    });
  }

  if (!datasetId || !selectedDs || !activeVer) {
    return (
      <div>
        <div className="page-header">
          <div>
            <p className="breadcrumb">Datasets / Library</p>
            <h1 className="page-title">Dataset library &amp; upload</h1>
          </div>
        </div>

        {error && <div className="card" style={{ borderColor: 'var(--danger)', color: 'var(--danger)', marginBottom: 16 }}>{error}</div>}
        {statusMsg && <div className="card" style={{ marginBottom: 16 }}>{statusMsg}</div>}

        <div className="grid-2" style={{ marginBottom: 24 }}>
          <div className="card">
            <h2 style={{ fontSize: 16, margin: '0 0 8px' }}>Upload CSV dataset</h2>
            <p style={{ color: 'var(--muted)', fontSize: 13, margin: '0 0 14px' }}>
              Release 1 supports UTF-8 / UTF-8-BOM CSV files (minimum 30 rows, 2 columns, binary target).
            </p>
            <label className="btn btn--primary" style={{ cursor: 'pointer' }}>
              <input
                type="file"
                accept=".csv"
                style={{ display: 'none' }}
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleCsvUpload(f);
                }}
              />
              Choose .CSV file
            </label>
            {uploadProgress !== null && (
              <p className="tabular" style={{ marginTop: 10, fontSize: 12 }}>Uploading: {uploadProgress}%</p>
            )}
          </div>

          <div className="card">
            <h2 style={{ fontSize: 16, margin: '0 0 8px' }}>Built-in sample datasets</h2>
            <p style={{ color: 'var(--muted)', fontSize: 13, margin: '0 0 14px' }}>
              Public benchmarks for immediate testing. Results on these samples do not represent all tabular domains.
            </p>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <button type="button" className="btn btn--outline" onClick={() => handleSample('credit_g')}>
                + credit_g (1,000 rows, mixed)
              </button>
              <button type="button" className="btn btn--outline" onClick={() => handleSample('breast_cancer')}>
                + breast_cancer (569 rows, numeric)
              </button>
            </div>
          </div>
        </div>

        <div className="card">
          <h2 style={{ fontSize: 16, margin: '0 0 12px' }}>Registered datasets</h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Name</th><th>Source</th><th>Latest Version</th><th>Rows × Cols</th><th>Actions</th></tr>
              </thead>
              <tbody>
                {datasets.map((d) => (
                  <tr key={d.id}>
                    <td><strong>{d.name}</strong></td>
                    <td><span className="pill">{d.source_type}</span></td>
                    <td className="tabular">v{d.latest_version_number ?? 1}</td>
                    <td className="tabular">{d.row_count} × {d.column_count}</td>
                    <td style={{ display: 'flex', gap: 8 }}>
                      <button type="button" className="btn btn--outline" style={{ height: 28, padding: '0 10px', fontSize: 12 }} onClick={() => onNavigate(`#/app/datasets/${d.id}`)}>
                        Explore
                      </button>
                      <button type="button" className="btn btn--danger" style={{ height: 28, padding: '0 10px', fontSize: 12 }} onClick={() => handleDelete(d.id)}>
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <ThemeModal modal={modal} onClose={() => setModal(null)} />
      </div>
    );
  }

  const ov = activeVer.profile.overview;
  const qual = activeVer.profile.quality;
  const dists = activeVer.profile.distributions;

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Datasets / {selectedDs.name}</p>
          <h1 className="page-title">{selectedDs.name} (v{activeVer.version_number})</h1>
          <p style={{ color: 'var(--muted)', fontSize: 12.5, margin: '6px 0 0' }}>
            {activeVer.row_count} rows · {activeVer.column_count} columns · SHA-256: <code className="tabular">{activeVer.sha256.slice(0, 12)}</code>
          </p>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <button type="button" className="btn btn--outline" onClick={() => onNavigate('#/app/datasets')}>
            ← All datasets
          </button>
          <button type="button" className="btn btn--primary" onClick={() => onNavigate(`#/app/experiments/new?mode=standalone&version=${activeVer.id}`)}>
            Generate Synthetic Data →
          </button>
          <button type="button" className="btn btn--outline" onClick={() => onNavigate(`#/app/experiments/new?mode=augmentation&version=${activeVer.id}`)}>
            Test Augmentation →
          </button>
        </div>
      </div>

      {statusMsg && <div className="card" style={{ borderColor: 'var(--accent)', marginBottom: 16, fontSize: 13 }}>{statusMsg}</div>}

      <div className="tabs" role="tablist">
        {(['overview', 'schema', 'distributions', 'quality', 'pii'] as const).map((t) => (
          <button key={t} type="button" className="tab" role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>
            {t === 'pii' ? `PII Shield (${activeVer.pii_scan.pii_count})` : t.charAt(0).toUpperCase() + t.slice(1)}
          </button>
        ))}
      </div>

      {tab === 'overview' && (
        <div>
          <div className="grid-4" style={{ marginBottom: 20 }}>
            <div className="card"><div className="breadcrumb">Rows</div><div className="tabular" style={{ fontSize: 24 }}>{ov.row_count}</div></div>
            <div className="card"><div className="breadcrumb">Columns</div><div className="tabular" style={{ fontSize: 24 }}>{ov.column_count}</div></div>
            <div className="card"><div className="breadcrumb">Missing Cells</div><div className="tabular" style={{ fontSize: 24 }}>{ov.missing_pct}%</div></div>
            <div className="card"><div className="breadcrumb">Duplicate Rows</div><div className="tabular" style={{ fontSize: 24 }}>{ov.duplicate_rows}</div></div>
          </div>
          {ov.target_distribution && (
            <div className="card" style={{ marginBottom: 20 }}>
              <h3 style={{ margin: '0 0 8px', fontSize: 15 }}>Target class balance ({ov.target_distribution.column})</h3>
              <p className="tabular" style={{ margin: 0, fontSize: 13 }}>
                Counts: {JSON.stringify(ov.target_distribution.counts)} · Imbalance ratio: {ov.target_distribution.imbalance_ratio}:1
              </p>
            </div>
          )}
          {previewRows && (
            <div className="card">
              <h3 style={{ margin: '0 0 12px', fontSize: 15 }}>Sample records (bounded preview)</h3>
              <div className="table-wrap">
                <table>
                  <thead><tr>{previewRows.columns.slice(0, 8).map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
                  <tbody>
                    {previewRows.rows.slice(0, 8).map((r: any, idx: number) => (
                      <tr key={idx}>{previewRows.columns.slice(0, 8).map((c: string) => <td key={c}>{String(r[c] ?? '—')}</td>)}</tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {tab === 'schema' && (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
            <h3 style={{ margin: 0, fontSize: 15 }}>Inferred vs. Confirmed Schema</h3>
            <span style={{ fontSize: 12, color: 'var(--muted)' }}>Edits persist to confirmed_schema_json</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Feature</th><th>Inferred</th><th>Confirmed Type</th><th>Role</th><th>Missing %</th><th>Unique</th><th>Examples</th></tr>
              </thead>
              <tbody>
                {activeVer.confirmed_schema.map((col, idx) => (
                  <tr key={col.name}>
                    <td><strong>{col.name}</strong></td>
                    <td>{col.inferred_type}</td>
                    <td>
                      <select
                        className="input"
                        style={{ height: 28 }}
                        value={col.confirmed_type}
                        onChange={(e) => {
                          const next = [...activeVer.confirmed_schema];
                          next[idx] = { ...col, confirmed_type: e.target.value };
                          handleSaveSchema(next);
                        }}
                      >
                        <option value="numeric">numeric</option>
                        <option value="categorical">categorical</option>
                        <option value="boolean">boolean</option>
                        <option value="datetime">datetime</option>
                      </select>
                    </td>
                    <td>
                      <select
                        className="input"
                        style={{ height: 28 }}
                        value={col.role}
                        onChange={(e) => {
                          const next = [...activeVer.confirmed_schema];
                          next[idx] = { ...col, role: e.target.value as any };
                          handleSaveSchema(next);
                        }}
                      >
                        <option value="feature">feature</option>
                        <option value="target">target</option>
                        <option value="identifier">identifier</option>
                        <option value="exclude">exclude</option>
                      </select>
                    </td>
                    <td className="tabular">{col.missing_pct}%</td>
                    <td className="tabular">{col.unique_count}</td>
                    <td style={{ color: 'var(--muted)' }}>{col.examples.join(', ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {tab === 'distributions' && (
        <div className="grid-2">
          {dists.numeric.slice(0, 6).map((nd) => (
            <div key={nd.column} className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                <strong>{nd.column}</strong>
                <span className="tabular" style={{ fontSize: 12, color: 'var(--muted)' }}>
                  mean {nd.mean} · std {nd.std}
                </span>
              </div>
              <div style={{ display: 'flex', alignItems: 'flex-end', gap: 4, height: 70 }}>
                {nd.counts.map((c, i) => {
                  const maxC = Math.max(1, ...nd.counts);
                  return (
                    <div
                      key={i}
                      title={`${nd.bins[i]}: ${c}`}
                      style={{
                        flex: 1,
                        height: `${Math.max(4, (c / maxC) * 100)}%`,
                        background: 'var(--accent)',
                        opacity: 0.85,
                      }}
                    />
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      )}

      {tab === 'quality' && (
        <div className="card">
          <h3 style={{ margin: '0 0 12px', fontSize: 15 }}>Data quality diagnostics</h3>
          <p style={{ fontSize: 13, color: 'var(--muted)' }}>
            Outlier flags are diagnostic only and do not automatically delete records.
          </p>
          <ul style={{ fontSize: 13.5, lineHeight: 1.7 }}>
            <li>Missing cells: <strong>{qual.missing_pct}%</strong></li>
            <li>Duplicate rows: <strong>{qual.duplicate_rows}</strong></li>
            <li>Constant columns: <strong>{qual.constant_columns.length ? qual.constant_columns.join(', ') : 'None'}</strong></li>
            <li>IQR outlier columns: <strong>{qual.outlier_flags.map((o) => `${o.column} (${o.outlier_count})`).join(', ') || 'None'}</strong></li>
          </ul>
        </div>
      )}

      {tab === 'pii' && (
        <div className="card">
          <h3 style={{ margin: '0 0 8px', fontSize: 15 }}>PII Shield (Pre-Synthesis Review)</h3>
          <p style={{ fontSize: 13, color: 'var(--muted)', marginBottom: 14 }}>
            Prefer dropping unnecessary identifiers. Keyed HMAC-SHA256 pseudonymisation is still pseudonymous and is <strong>not</strong> anonymous.
          </p>
          {!activeVer.pii_scan.pii_detected ? (
            <span className="pill pill--ok">No PII heuristics triggered in this dataset version.</span>
          ) : (
            <div className="table-wrap">
              <table>
                <thead><tr><th>Column</th><th>Signal</th><th>Confidence</th><th>Action</th></tr></thead>
                <tbody>
                  {activeVer.pii_scan.flagged_columns.map((fc) => (
                    <tr key={fc.column}>
                      <td><strong>{fc.column}</strong></td>
                      <td>{fc.pii_type}</td>
                      <td>{fc.confidence}</td>
                      <td>
                        <select
                          className="input"
                          style={{ height: 28 }}
                          value={activeVer.pii_actions[fc.column] || fc.recommended_action}
                          onChange={(e) =>
                            handleSavePii({ ...activeVer.pii_actions, [fc.column]: e.target.value })
                          }
                        >
                          <option value="drop">Drop before synthesis</option>
                          <option value="mask">Pseudonymise (HMAC-SHA256)</option>
                          <option value="keep">Keep (explicitly acknowledged)</option>
                        </select>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
