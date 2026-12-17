import { useEffect, useState } from 'react';
import { api, apiUrl } from '../lib/api';

function fmt(v: number | null | undefined, d = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return 'N/A';
  return Number(v).toFixed(d);
}

export function BestDataShowcasePage({
  runId,
  onNavigate,
}: {
  runId: string;
  onNavigate: (hash: string) => void;
}) {
  const [results, setResults] = useState<any>(null);
  const [view, setView] = useState<'synthetic' | 'real' | 'combined'>('synthetic');
  const [page, setPage] = useState(1);
  const [feature, setFeature] = useState<string | undefined>(undefined);
  const [selectedArtifactId, setSelectedArtifactId] = useState<string | undefined>(undefined);
  const [preview, setPreview] = useState<any>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .getRunResults(runId)
      .then((d) => {
        setResults(d);
        const bestGen = d.recommendation?.recommended_strategy?.generator;
        const csvArts = (d.artifacts || []).filter((a: any) => a.artifact_type === 'synthetic_csv');
        const matched = bestGen
          ? csvArts.find((a: any) => String(a.filename).includes(bestGen))
          : undefined;
        if (matched) setSelectedArtifactId(matched.id);
        else if (csvArts.length) setSelectedArtifactId(csvArts[0].id);
      })
      .catch((e) => setError(e.message));
  }, [runId]);

  useEffect(() => {
    api
      .getSyntheticPreview(runId, view, page, feature, selectedArtifactId)
      .then(setPreview)
      .catch(() => {});
  }, [runId, view, page, feature, selectedArtifactId]);

  if (error) return <div className="card" style={{ color: 'var(--danger)' }}>{error}</div>;
  if (!results) return <div className="card">Loading best generated dataset...</div>;

  const { experiment, recommendation, artifacts } = results;
  const best = recommendation?.recommended_strategy;
  const csvArtifacts = (artifacts || []).filter((a: any) => a.artifact_type === 'synthetic_csv');
  const metaArtifacts = (artifacts || []).filter((a: any) => a.artifact_type === 'metadata_sidecar');
  const activeArtifact = csvArtifacts.find((a: any) => a.id === selectedArtifactId) || csvArtifacts[0];

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Experiment Complete · Best Generated Data</p>
          <h1 className="page-title">{experiment?.name || runId}</h1>
          <p style={{ fontSize: 12.5, color: 'var(--muted)', margin: '4px 0 0' }}>
            Compare the winning synthetic dataset against real records, inspect feature distributions, and download CSVs.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button type="button" className="btn btn--outline" onClick={() => onNavigate(`#/app/results/${runId}`)}>
            ← Full Results Lab
          </button>
          {activeArtifact && (
            <a className="btn btn--primary" href={apiUrl(`/api/artifacts/${activeArtifact.id}/download`)}>
              ↓ Download Best CSV
            </a>
          )}
        </div>
      </div>

      {/* Winning Strategy Summary */}
      <div className="card" style={{ marginBottom: 16, borderColor: 'var(--accent)' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
          <span className="breadcrumb" style={{ color: 'var(--accent)', margin: 0 }}>
            {best ? 'WINNING AUGMENTATION STRATEGY' : 'EVALUATION VERDICT'}
          </span>
          <span className={`pill ${recommendation?.utility_verdict === 'PROMISING' ? 'pill--solid-ok' : recommendation?.utility_verdict === 'DO NOT AUGMENT' ? 'pill--solid-danger' : 'pill--solid-warn'}`}>
            {recommendation?.utility_verdict}
          </span>
        </div>

        {best ? (
          <div className="grid-4" style={{ marginBottom: 12 }}>
            <div>
              <div className="breadcrumb">Best Method</div>
              <div style={{ fontWeight: 600, fontSize: 15 }}>{best.generator}</div>
            </div>
            <div>
              <div className="breadcrumb">Scarcity / Ratio</div>
              <div className="tabular" style={{ fontWeight: 600, fontSize: 15 }}>
                {Math.round(best.scarcity_level * 100)}% · {best.synthetic_ratio}x
              </div>
            </div>
            <div>
              <div className="breadcrumb">Real-Only vs. Augmented</div>
              <div className="tabular" style={{ fontWeight: 600, fontSize: 15 }}>
                {fmt(best.baseline_mean)} → {fmt(best.augmented_mean)}
              </div>
            </div>
            <div>
              <div className="breadcrumb">F1 Improvement</div>
              <div className="tabular" style={{ fontWeight: 600, fontSize: 15, color: best.delta_mean >= 0 ? 'var(--accent)' : 'var(--danger)' }}>
                {best.delta_mean >= 0 ? '+' : ''}{fmt(best.delta_mean)}
              </div>
            </div>
          </div>
        ) : null}

        <p style={{ margin: 0, fontSize: 13.5, lineHeight: 1.55, color: 'var(--muted)' }}>
          {recommendation?.conclusion_narrative}
        </p>
      </div>

      {/* Generated CSV Selector & Downloads */}
      {csvArtifacts.length > 0 && (
        <div className="card" style={{ marginBottom: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
            <strong style={{ fontSize: 14 }}>Generated Synthetic Datasets ({csvArtifacts.length})</strong>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              {metaArtifacts.slice(0, 2).map((m: any) => (
                <a key={m.id} className="btn btn--outline" style={{ height: 28, fontSize: 12 }} href={apiUrl(`/api/artifacts/${m.id}/download`)}>
                  ↓ {m.filename}
                </a>
              ))}
            </div>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {csvArtifacts.map((a: any) => {
              const isBest = best && String(a.filename).includes(best.generator);
              const isSelected = activeArtifact?.id === a.id;
              return (
                <button
                  key={a.id}
                  type="button"
                  className={`btn ${isSelected ? 'btn--primary' : 'btn--outline'}`}
                  style={{ height: 30, fontSize: 12 }}
                  onClick={() => {
                    setSelectedArtifactId(a.id);
                    setPage(1);
                  }}
                >
                  {isBest ? '★ ' : ''}{a.filename}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Real vs Synthetic Distribution Comparison */}
      {preview?.distribution && (
        <div className="card" style={{ marginBottom: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
            <div>
              <strong style={{ fontSize: 14 }}>Real vs. Synthetic Distribution: {preview.distribution.feature}</strong>
              <div style={{ fontSize: 12, color: 'var(--muted)' }}>Dark = Real development rows · Accent = Synthetic generated rows</div>
            </div>
            <select
              className="input"
              aria-label="Select feature distribution"
              value={preview.distribution.feature}
              onChange={(e) => setFeature(e.target.value)}
            >
              {preview.distribution.numeric_features.map((nf: string) => (
                <option key={nf} value={nf}>{nf}</option>
              ))}
            </select>
          </div>
          <div style={{ display: 'flex', alignItems: 'flex-end', gap: 6, height: 96 }}>
            {preview.distribution.bins.map((b: string, idx: number) => {
              const maxD = Math.max(0.05, ...preview.distribution.real_density, ...preview.distribution.synth_density);
              return (
                <div key={b} style={{ flex: 1, display: 'flex', gap: 2, alignItems: 'flex-end', height: '100%' }} title={b}>
                  <div style={{ flex: 1, height: `${(preview.distribution.real_density[idx] / maxD) * 100}%`, background: 'var(--oi-real)', opacity: 0.75 }} />
                  <div style={{ flex: 1, height: `${(preview.distribution.synth_density[idx] / maxD) * 100}%`, background: 'var(--accent)' }} />
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Interactive Record Preview & Comparison */}
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
          <div style={{ display: 'flex', gap: 6 }}>
            {(['synthetic', 'real', 'combined'] as const).map((v) => (
              <button
                key={v}
                type="button"
                className={`btn ${view === v ? 'btn--primary' : 'btn--outline'}`}
                style={{ height: 30, fontSize: 12 }}
                onClick={() => {
                  setView(v);
                  setPage(1);
                }}
              >
                {v === 'synthetic' ? 'Synthetic Only' : v === 'real' ? 'Real Only' : 'Compare Combined'}
              </button>
            ))}
          </div>
          {activeArtifact && (
            <a className="btn btn--outline" style={{ height: 30, fontSize: 12 }} href={apiUrl(`/api/artifacts/${activeArtifact.id}/download`)}>
              ↓ Download {activeArtifact.filename}
            </a>
          )}
        </div>

        {preview ? (
          <>
            <div className="table-wrap" style={{ marginBottom: 10 }}>
              <table>
                <thead>
                  <tr>
                    {preview.columns.slice(0, 10).map((c: string) => (
                      <th key={c}>{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {preview.rows.map((r: any, idx: number) => (
                    <tr key={idx}>
                      {preview.columns.slice(0, 10).map((c: string) => (
                        <td key={c}>
                          {c === '_provenance' ? (
                            <span className={`pill ${r[c] === 'SYNTHETIC' ? 'pill--warn' : 'pill--info'}`}>
                              {r[c]}
                            </span>
                          ) : (
                            String(r[c] ?? '—')
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12 }}>
              <span className="tabular">Showing page {page} · {preview.total_rows} total rows</span>
              <div style={{ display: 'flex', gap: 8 }}>
                <button type="button" className="btn btn--outline" style={{ height: 28, fontSize: 12 }} disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>
                  Prev
                </button>
                <button type="button" className="btn btn--outline" style={{ height: 28, fontSize: 12 }} disabled={page * 15 >= preview.total_rows} onClick={() => setPage((p) => p + 1)}>
                  Next
                </button>
              </div>
            </div>
          </>
        ) : (
          <p style={{ color: 'var(--muted)', fontSize: 13 }}>Loading dataset preview...</p>
        )}
      </div>
    </div>
  );
}
