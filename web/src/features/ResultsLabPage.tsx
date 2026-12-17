import { useEffect, useState } from 'react';
import { api, apiUrl } from '../lib/api';
import type { RecommendationResult, ThemeMode } from '../lib/types';

const GEN_COLORS: Record<string, { label: string; light: string; dark: string; dash?: string }> = {
  real_only: { label: 'Real-only', light: '#17212B', dark: '#F4F5F2', dash: '5 4' },
  gaussian_copula: { label: 'Gaussian Copula', light: '#287CA5', dark: '#56B4E9' },
  ctgan: { label: 'CTGAN', light: '#E69F00', dark: '#E69F00' },
  tvae: { label: 'TVAE', light: '#00876C', dark: '#80D9B3' },
  smote: { label: 'SMOTE', light: '#D55E00', dark: '#D55E00' },
};

function fmt(v: number | null | undefined, d = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return 'N/A';
  return Number(v).toFixed(d);
}

export function ResultsLabPage({
  runId,
  theme,
  initialTab = 'utility',
  onNavigate,
  onAskAgent,
}: {
  runId: string;
  theme: ThemeMode;
  initialTab?: 'utility' | 'fidelity' | 'quality' | 'privacy' | 'explainability' | 'explorer' | 'reproducibility';
  onNavigate: (hash: string) => void;
  onAskAgent?: (prompt: string) => void;
}) {
  const [res, setRes] = useState<any>(null);
  const [error, setError] = useState('');
  const [tab, setTab] = useState<'utility' | 'fidelity' | 'quality' | 'privacy' | 'explainability' | 'explorer' | 'reproducibility'>(initialTab);
  const [classifier, setClassifier] = useState('random_forest');
  const [ratio, setRatio] = useState('1');
  const [metric, setMetric] = useState<'f1' | 'pr_auc' | 'roc_auc'>('f1');

  // Synthetic Explorer state
  const [expView, setExpView] = useState<'synthetic' | 'real' | 'combined'>('synthetic');
  const [expPage, setExpPage] = useState(1);
  const [expFeat, setExpFeat] = useState<string | undefined>(undefined);
  const [expSearch, setExpSearch] = useState('');
  const [expData, setExpData] = useState<any>(null);
  const [reportBusy, setReportBusy] = useState(false);

  // Leaderboard filters
  const [lbGen, setLbGen] = useState<string>('all');
  const [lbClf, setLbClf] = useState<string>('all');
  const [lbStatus, setLbStatus] = useState<string>('all');

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab, runId]);

  useEffect(() => {
    api
      .getRunResults(runId)
      .then((d) => {
        setRes(d);
        const clfs = d.experiment?.configuration?.classifiers || [];
        if (clfs.length && !clfs.includes(classifier)) setClassifier(clfs[0]);
        const rats = d.experiment?.configuration?.synthetic_ratios || [];
        if (rats.length && !rats.includes(Number(ratio))) setRatio(String(rats[0]));
      })
      .catch((e) => setError(e.message));
  }, [runId]);

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab, runId]);

  useEffect(() => {
    if (tab !== 'explorer') return;
    api.getSyntheticPreview(runId, expView, expPage, expFeat, undefined, expSearch).then(setExpData).catch(() => {});
  }, [runId, tab, expView, expPage, expFeat, expSearch]);

  async function handleGenerateReport() {
    setReportBusy(true);
    try {
      const r = await api.createReport(runId);
      window.open(apiUrl(`/api/reports/${r.report.id}/download`), '_blank');
    } catch (err: any) {
      setError(err.message);
    } finally {
      setReportBusy(false);
    }
  }

  if (error) return <div className="card" style={{ color: 'var(--danger)' }}>{error}</div>;
  if (!res) return <div className="card">Loading Results Lab...</div>;

  const { run, experiment, aggregated_curves, diagnostics, artifacts, recommendation } = res;
  const rec: RecommendationResult = recommendation;
  const scarcities: number[] = Array.from(
    new Set<number>(aggregated_curves.map((c: any) => Number(c.scarcity_level)))
  ).sort((a, b) => a - b);
  const generators: string[] = Array.from(
    new Set<string>(aggregated_curves.map((c: any) => String(c.generator)))
  );

  // Build Data Scarcity Curve SVG
  const W = 620, H = 260, padL = 48, padR = 24, padT = 18, padB = 34;
  const curveRows = aggregated_curves.filter(
    (c: any) => c.classifier === classifier && (c.generator === 'real_only' || String(c.synthetic_ratio) === ratio)
  );
  const allVals = curveRows.map((c: any) => c[metric]?.mean).filter((v: any) => v !== null && v !== undefined);
  const minV = allVals.length ? Math.max(0, Math.floor((Math.min(...allVals) - 0.05) * 10) / 10) : 0;
  const maxV = allVals.length ? Math.min(1, Math.ceil((Math.max(...allVals) + 0.05) * 10) / 10) : 1;
  const xPos = (idx: number) =>
    scarcities.length <= 1 ? padL + (W - padL - padR) / 2 : padL + (idx / (scarcities.length - 1)) * (W - padL - padR);
  const yPos = (v: number) => padT + (1 - (v - minV) / (maxV - minV || 1)) * (H - padT - padB);

  const fidDiags = diagnostics.filter((d: any) => d.dimension === 'fidelity');
  const qualDiags = diagnostics.filter((d: any) => d.dimension === 'quality');
  const privDiags = diagnostics.filter((d: any) => d.dimension === 'privacy');
  const shapDiags = diagnostics.filter((d: any) => d.dimension === 'explainability');

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">
            Results Lab / {run.id} {run.is_demo && <span className="pill pill--info">Sample experiment · Precomputed benchmark</span>}
          </p>
          <h1 className="page-title">{experiment?.name}</h1>
          <p style={{ fontSize: 12.5, color: 'var(--muted)', margin: '4px 0 0' }}>
            Dataset: <strong>{experiment?.dataset_name}</strong> v{experiment?.dataset_version_number} ·
            Target: <code>{experiment?.target_column}</code> (+ve: <code>{experiment?.positive_class}</code>) ·
            Seed: <code className="tabular">{run.master_seed}</code>
          </p>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <button type="button" className="btn btn--outline" onClick={() => onNavigate(`#/app/best-data/${run.id}`)}>
            Best Generated Data →
          </button>
          <a className="btn btn--outline" href={apiUrl(`/api/runs/${run.id}/export?format=csv`)}>
            ↓ Export CSV
          </a>
          <a className="btn btn--outline" href={apiUrl(`/api/runs/${run.id}/export?format=parquet`)}>
            ↓ Export Parquet
          </a>
          <button type="button" className="btn btn--primary" disabled={reportBusy} onClick={handleGenerateReport}>
            {reportBusy ? 'Building report...' : 'Export HTML Report ↗'}
          </button>
        </div>
      </div>

      {/* DETERMINISTIC CONCLUSION & SEPARATE VERDICTS */}
      <div className="card" style={{ marginBottom: 20 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 10 }}>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <span className={`pill ${rec.utility_verdict === 'PROMISING' ? 'pill--solid-ok' : rec.utility_verdict === 'DO NOT AUGMENT' ? 'pill--solid-danger' : 'pill--solid-warn'}`}>
              Utility: {rec.utility_verdict}
            </span>
            <span className={`pill ${rec.quality_fidelity_status === 'ACCEPTABLE FOR TESTED CHECKS' ? 'pill--solid-ok' : 'pill--solid-warn'}`}>
              Quality/Fidelity: {rec.quality_fidelity_status}
            </span>
            <span className={`pill ${rec.privacy_risk_status === 'NO MAJOR ISSUE DETECTED BY IMPLEMENTED CHECKS' ? 'pill--solid-ok' : 'pill--solid-danger'}`}>
              Privacy Risk: {rec.privacy_risk_status}
            </span>
          </div>
          {onAskAgent && (
            <button
              type="button"
              className="btn btn--outline"
              style={{ height: 28, fontSize: 12 }}
              onClick={() =>
                onAskAgent(
                  `Explain the verdict and results for run ${run.id} (${experiment?.name || 'this experiment'}) in plain English, why it happened, and what follow-up experiment we should try.`
                )
              }
            >
              Ask AI to Explain Verdict →
            </button>
          )}
        </div>
        <p style={{ margin: '0 0 12px', fontSize: 14, lineHeight: 1.6 }}>{rec.conclusion_narrative}</p>
        <details style={{ fontSize: 13, color: 'var(--ink)' }}>
          <summary style={{ cursor: 'pointer', fontWeight: 500, color: 'var(--accent)' }}>
            How was this verdict decided? (Plain-English reasons &amp; supporting job IDs)
          </summary>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 10, marginTop: 12 }}>
            <div style={{ padding: 10, background: 'var(--bg)', border: '1px solid var(--border)', borderRadius: 'var(--radius)' }}>
              <div className="breadcrumb" style={{ color: 'var(--accent)', marginBottom: 4 }}>1. Predictive Utility</div>
              <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12.5, lineHeight: 1.55, color: 'var(--muted)' }}>
                {rec.utility_reasons.map((r, i) => <li key={i}>{r}</li>)}
              </ul>
            </div>
            <div style={{ padding: 10, background: 'var(--bg)', border: '1px solid var(--border)', borderRadius: 'var(--radius)' }}>
              <div className="breadcrumb" style={{ color: 'var(--info)', marginBottom: 4 }}>2. Quality &amp; Fidelity</div>
              <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12.5, lineHeight: 1.55, color: 'var(--muted)' }}>
                {rec.quality_reasons.map((r, i) => <li key={i}>{r}</li>)}
              </ul>
            </div>
            <div style={{ padding: 10, background: 'var(--bg)', border: '1px solid var(--border)', borderRadius: 'var(--radius)' }}>
              <div className="breadcrumb" style={{ color: 'var(--warning)', marginBottom: 4 }}>3. Empirical Privacy</div>
              <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12.5, lineHeight: 1.55, color: 'var(--muted)' }}>
                {rec.privacy_reasons.map((r, i) => <li key={i}>{r}</li>)}
              </ul>
            </div>
          </div>
          {rec.recommended_strategy && (
            <div style={{ marginTop: 10, display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', fontSize: 12, color: 'var(--muted)' }}>
              <span>Supporting jobs:</span>
              {rec.recommended_strategy.supporting_job_ids.map((jid: string) => (
                <code key={jid} className="pill tabular" style={{ fontSize: 11 }}>{jid}</code>
              ))}
            </div>
          )}
        </details>
      </div>

      {/* PRIMARY DATA SCARCITY CURVE */}
      <div className="card" style={{ marginBottom: 20 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 12 }}>
          <div>
            <h2 style={{ fontSize: 16, margin: 0 }}>Data Scarcity Curve ({metric.toUpperCase()})</h2>
            <span style={{ fontSize: 12, color: 'var(--muted)' }}>Mean across repetitions with ±1 SD uncertainty bars when n &gt; 1</span>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <select className="input" value={classifier} onChange={(e) => setClassifier(e.target.value)} aria-label="Classifier filter">
              {(experiment?.configuration?.classifiers || ['random_forest']).map((c: string) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
            <select className="input" value={ratio} onChange={(e) => setRatio(e.target.value)} aria-label="Ratio filter">
              {(experiment?.configuration?.synthetic_ratios || [1.0]).map((r: number) => (
                <option key={r} value={String(r)}>{r}x</option>
              ))}
            </select>
            <select className="input" value={metric} onChange={(e) => setMetric(e.target.value as any)} aria-label="Metric filter">
              <option value="f1">F1</option>
              <option value="pr_auc">PR-AUC</option>
              <option value="roc_auc">ROC-AUC</option>
            </select>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', fontSize: 12, marginBottom: 10 }}>
          {generators.map((g) => {
            const gm = GEN_COLORS[g] || { label: g, light: '#697780', dark: '#A6B0B9' };
            const col = theme === 'dark' ? gm.dark : gm.light;
            return (
              <span key={g} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <span style={{ width: 14, height: 3, background: col, display: 'inline-block' }} />
                {gm.label}
              </span>
            );
          })}
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', maxHeight: 280, display: 'block' }} role="img" aria-label="Data Scarcity Curve">
          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
            const v = minV + (maxV - minV) * f;
            const y = yPos(v);
            return (
              <g key={f}>
                <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="var(--border)" />
                <text x={padL - 8} y={y + 4} textAnchor="end" fontSize={10.5} fill="var(--muted)" fontFamily="JetBrains Mono, monospace">
                  {v.toFixed(2)}
                </text>
              </g>
            );
          })}
          {scarcities.map((s, idx) => (
            <text key={s} x={xPos(idx)} y={H - 10} textAnchor="middle" fontSize={11} fill="var(--muted)" fontFamily="JetBrains Mono, monospace">
              {Math.round(s * 100)}%
            </text>
          ))}
          {generators.map((g) => {
            const gm = GEN_COLORS[g] || { label: g, light: '#697780', dark: '#A6B0B9' };
            const col = theme === 'dark' ? gm.dark : gm.light;
            const pts = scarcities
              .map((s, idx) => {
                const row = curveRows.find((r: any) => r.generator === g && Math.abs(r.scarcity_level - s) < 1e-4);
                const m = row?.[metric];
                return m && m.mean !== null ? { x: xPos(idx), y: yPos(m.mean), mean: m.mean, std: m.std, n: m.n, s } : null;
              })
              .filter(Boolean) as Array<{ x: number; y: number; mean: number; std: number | null; n: number; s: number }>;

            const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
            return (
              <g key={g}>
                {pts.length >= 2 && <path d={d} fill="none" stroke={col} strokeWidth={2.2} strokeDasharray={gm.dash} />}
                {pts.map((p) => (
                  <g key={p.s}>
                    {p.std !== null && p.std > 0 && (
                      <line x1={p.x} y1={yPos(Math.min(1, p.mean + p.std))} x2={p.x} y2={yPos(Math.max(0, p.mean - p.std))} stroke={col} strokeWidth={1.5} opacity={0.55} />
                    )}
                    <circle cx={p.x} cy={p.y} r={4.5} fill={col} stroke="var(--surface)" strokeWidth={1.2}>
                      <title>{`${gm.label} @ ${Math.round(p.s * 100)}%: ${p.mean.toFixed(4)} (n=${p.n}${p.std ? `, sd=${p.std}` : ''})`}</title>
                    </circle>
                  </g>
                ))}
              </g>
            );
          })}
        </svg>
      </div>

      {/* EVALUATION DIMENSION TABS */}
      <div className="tabs" role="tablist">
        {[
          ['utility', 'Utility Comparison'],
          ['fidelity', `Fidelity (${fidDiags.length})`],
          ['quality', `Data Quality (${qualDiags.length})`],
          ['privacy', `Privacy Diagnostics (${privDiags.length})`],
          ['explainability', `SHAP (${shapDiags.length})`],
          ['explorer', 'Data Explorer'],
          ['reproducibility', 'Reproducibility'],
        ].map(([k, label]) => (
          <button key={k} type="button" className="tab" role="tab" aria-selected={tab === k} onClick={() => setTab(k as any)}>
            {label}
          </button>
        ))}
      </div>

      {tab === 'utility' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {Array.isArray(res.final_test_metrics) && res.final_test_metrics.length > 0 && (
            <div className="card" style={{ borderColor: 'var(--accent)' }}>
              <div className="breadcrumb" style={{ color: 'var(--accent)' }}>FROZEN PROTOCOL · FINAL HELD-OUT TEST EVALUATION (20% SEALED SPLIT)</div>
              <p style={{ fontSize: 12.5, color: 'var(--muted)', margin: '0 0 10px' }}>
                Evaluated once on the untouched 20% test partition after candidate selection was frozen on validation.
              </p>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr><th>Candidate</th><th>Classifier</th><th>Accuracy</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th></tr>
                  </thead>
                  <tbody>
                    {res.final_test_metrics.map((fm: any, i: number) => (
                      <tr key={i}>
                        <td><strong>{fm.generator}</strong></td>
                        <td>{fm.classifier}</td>
                        <td className="tabular">{fmt(fm.accuracy)}</td>
                        <td className="tabular">{fmt(fm.f1)}</td>
                        <td className="tabular">{fmt(fm.roc_auc)}</td>
                        <td className="tabular">{fmt(fm.pr_auc)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
              <div>
                <h2 style={{ fontSize: 15, margin: 0 }}>Candidate Leaderboard (Validation Split)</h2>
                <span style={{ fontSize: 12, color: 'var(--muted)' }}>
                  Policy: <code>{res.selection?.selection_policy || (rec as any).selection_policy || 'deterministic'}</code>
                </span>
              </div>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <select className="input" value={lbGen} onChange={(e) => setLbGen(e.target.value)} aria-label="Filter generator">
                  <option value="all">All Generators</option>
                  {Array.from(new Set(rec.all_strategies.map((s: any) => String(s.generator)))).map((g) => (
                    <option key={g} value={g}>{g}</option>
                  ))}
                </select>
                <select className="input" value={lbClf} onChange={(e) => setLbClf(e.target.value)} aria-label="Filter classifier">
                  <option value="all">All Classifiers</option>
                  {Array.from(new Set(rec.all_strategies.map((s: any) => String(s.classifier || 'none')))).map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
                <select className="input" value={lbStatus} onChange={(e) => setLbStatus(e.target.value)} aria-label="Filter status">
                  <option value="all">All Statuses</option>
                  <option value="PASS">PASS</option>
                  <option value="CAUTION">CAUTION</option>
                  <option value="REVIEW REQUIRED">REVIEW REQUIRED</option>
                  <option value="FAIL">FAIL</option>
                </select>
              </div>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Rank</th><th>Availability</th><th>Generator</th><th>Ratio</th><th>Classifier</th>
                    <th>Real-Only</th><th>{res.mode === 'standalone' ? 'TSTR' : 'Augmented'}</th><th>Delta</th><th>Quality Status</th><th>Runs</th>
                  </tr>
                </thead>
                <tbody>
                  {rec.all_strategies
                    .filter((s: any) => (lbGen === 'all' || s.generator === lbGen) && (lbClf === 'all' || String(s.classifier || 'none') === lbClf) && (lbStatus === 'all' || s.quality_status === lbStatus))
                    .map((s: any, idx: number) => (
                    <tr key={idx}>
                      <td className="tabular">#{s.rank || idx + 1}</td>
                      <td className="tabular">{Math.round(s.scarcity_level * 100)}%</td>
                      <td><strong>{s.generator}</strong></td>
                      <td className="tabular">{s.synthetic_ratio}x</td>
                      <td>{s.classifier || 'Targetless'}</td>
                      <td className="tabular">{fmt(s.baseline_mean)}</td>
                      <td className="tabular">{fmt(s.augmented_mean)}</td>
                      <td className="tabular" style={{ color: (s.delta_mean ?? 0) >= 0 ? 'var(--accent)' : 'var(--danger)' }}>
                        {s.delta_mean !== null && s.delta_mean !== undefined ? `${s.delta_mean >= 0 ? '+' : ''}${fmt(s.delta_mean)}` : 'N/A'}
                      </td>
                      <td>
                        <span className={`pill ${s.quality_status === 'PASS' ? 'pill--solid-ok' : s.quality_status === 'FAIL' ? 'pill--solid-danger' : 'pill--solid-warn'}`}>
                          {s.quality_status || 'PASS'}
                        </span>
                      </td>
                      <td className="tabular">{s.n_runs}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {tab === 'fidelity' && (
        <div className="card">
          <p style={{ fontSize: 13, color: 'var(--muted)', marginTop: 0 }}>
            Lower distance values indicate closer univariate or correlation match to the real reference split. Marginal similarity does not guarantee multivariate preservation or downstream utility.
          </p>
          {fidDiags.length > 0 && (
            <div style={{ marginBottom: 18, padding: 12, background: 'var(--bg)', border: '1px solid var(--border)', borderRadius: 'var(--radius)' }}>
              <div style={{ fontSize: 12.5, fontWeight: 600, marginBottom: 10 }}>Fidelity Distance Profile (KS &amp; Correlation MAE — lower is closer)</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {fidDiags.slice(0, 8).map((d: any) => {
                  const ks = Number(d.value.mean_ks_stat || 0);
                  const cmae = Number(d.value.corr_matrix_mae || 0);
                  return (
                    <div key={d.id} style={{ display: 'grid', gridTemplateColumns: '90px 1fr 1fr', gap: 10, alignItems: 'center', fontSize: 11.5 }}>
                      <span className="tabular" style={{ color: 'var(--muted)', overflow: 'hidden', textOverflow: 'ellipsis' }} title={d.run_job_id}>
                        {String(d.run_job_id).slice(0, 10)}
                      </span>
                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 2 }}>
                          <span style={{ color: 'var(--muted)' }}>KS</span>
                          <span className="tabular">{fmt(ks)}</span>
                        </div>
                        <div style={{ height: 6, background: 'var(--border)', borderRadius: 3, overflow: 'hidden' }}>
                          <div style={{ width: `${Math.min(100, ks * 100)}%`, height: '100%', background: 'var(--oi-blue)' }} />
                        </div>
                      </div>
                      <div>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 2 }}>
                          <span style={{ color: 'var(--muted)' }}>Corr MAE</span>
                          <span className="tabular">{fmt(cmae)}</span>
                        </div>
                        <div style={{ height: 6, background: 'var(--border)', borderRadius: 3, overflow: 'hidden' }}>
                          <div style={{ width: `${Math.min(100, cmae * 100)}%`, height: '100%', background: 'var(--accent)' }} />
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
          <div className="table-wrap">
            <table>
              <thead><tr><th>Job ID</th><th>Mean KS (↓)</th><th>Norm Wasserstein (↓)</th><th>Cat TVD (↓)</th><th>Corr MAE (↓)</th></tr></thead>
              <tbody>
                {fidDiags.slice(0, 36).map((d: any) => (
                  <tr key={d.id}>
                    <td className="tabular">{d.run_job_id}</td>
                    <td className="tabular">{fmt(d.value.mean_ks_stat)}</td>
                    <td className="tabular">{fmt(d.value.mean_norm_wasserstein)}</td>
                    <td className="tabular">{fmt(d.value.mean_cat_tvd)}</td>
                    <td className="tabular">{fmt(d.value.corr_matrix_mae)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {tab === 'quality' && (
        <div className="card">
          <p style={{ fontSize: 13, color: 'var(--muted)', marginTop: 0 }}>
            Zero invalid values indicates no violations of tested schema bounds, not proof of full semantic validity.
          </p>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Job ID</th><th>Invalid Rate</th><th>Internal Duplicate Rate</th></tr></thead>
              <tbody>
                {qualDiags.slice(0, 36).map((d: any) => (
                  <tr key={d.id}>
                    <td className="tabular">{d.run_job_id}</td>
                    <td className="tabular">{fmt(d.value.invalid_record_rate)}</td>
                    <td className="tabular">{fmt(d.value.synth_internal_dup_rate)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {tab === 'privacy' && (
        <div className="card">
          <p style={{ fontSize: 13, color: 'var(--muted)', marginTop: 0 }}>
            <strong>Limitation:</strong> Empirical exact-match and nearest-neighbour DCR checks are diagnostic signals only and do not provide formal differential privacy or anonymity guarantees.
          </p>
          {privDiags.length > 0 && (
            <div style={{ marginBottom: 18, padding: 12, background: 'var(--bg)', border: '1px solid var(--border)', borderRadius: 'var(--radius)' }}>
              <div style={{ fontSize: 12.5, fontWeight: 600, marginBottom: 10 }}>Nearest-Neighbour DCR Comparison (Train vs. Test/Ref Median)</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {privDiags.slice(0, 8).map((d: any) => {
                  const dTrain = Number(d.value.dcr_train_median || 0);
                  const dTest = Number(d.value.dcr_test_median || 0);
                  const maxD = Math.max(0.01, dTrain, dTest);
                  return (
                    <div key={d.id} style={{ display: 'grid', gridTemplateColumns: '90px 1fr', gap: 10, alignItems: 'center', fontSize: 11.5 }}>
                      <span className="tabular" style={{ color: 'var(--muted)', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        {String(d.run_job_id).slice(0, 10)}
                      </span>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <div style={{ height: 6, width: `${(dTrain / maxD) * 75}%`, background: 'var(--oi-orange)', borderRadius: 3 }} />
                          <span className="tabular" style={{ fontSize: 10.5 }}>Train {fmt(dTrain, 3)}</span>
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <div style={{ height: 6, width: `${(dTest / maxD) * 75}%`, background: 'var(--accent)', borderRadius: 3 }} />
                          <span className="tabular" style={{ fontSize: 10.5 }}>Test {fmt(dTest, 3)}</span>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
          <div className="table-wrap">
            <table>
              <thead><tr><th>Job ID</th><th>Exact Match Rate</th><th>DCR Train Median</th><th>DCR Test/Ref Median</th><th>DCR Ratio</th></tr></thead>
              <tbody>
                {privDiags.slice(0, 36).map((d: any) => (
                  <tr key={d.id}>
                    <td className="tabular">{d.run_job_id}</td>
                    <td className="tabular">{fmt(d.value.exact_real_match_rate)}</td>
                    <td className="tabular">{fmt(d.value.dcr_train_median)}</td>
                    <td className="tabular">{fmt(d.value.dcr_test_median)}</td>
                    <td className="tabular">{fmt(d.value.dcr_train_to_test_ratio)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {tab === 'explainability' && (
        <div className="card">
          <p style={{ fontSize: 13, color: 'var(--muted)', marginTop: 0 }}>
            SHAP values describe model feature attribution on the validation split, not causality, validity, fairness, or privacy.
          </p>
          {shapDiags.length === 0 ? (
            <p style={{ color: 'var(--muted)', fontSize: 13 }}>No SHAP diagnostics stored for this run (demo fixture plots are available in results/figures/).</p>
          ) : (
            <div className="grid-2">
              {shapDiags.slice(0, 4).map((d: any) => {
                const feats = (d.value.top_features || []).slice(0, 6);
                const maxShap = Math.max(1e-6, ...feats.map((f: any) => Number(f.mean_abs_shap || 0)));
                return (
                  <div key={d.id} className="card">
                    <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 10 }}>
                      {d.value.classifier} ({d.value.explainer_type})
                    </div>
                    {feats.map((f: any) => {
                      const val = Number(f.mean_abs_shap || 0);
                      return (
                        <div key={f.feature} style={{ marginBottom: 7 }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 2 }}>
                            <span>{f.feature}</span>
                            <span className="tabular">{fmt(val)}</span>
                          </div>
                          <div style={{ height: 6, background: 'var(--border)', borderRadius: 3, overflow: 'hidden' }}>
                            <div style={{ width: `${(val / maxShap) * 100}%`, height: '100%', background: 'var(--accent)' }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {tab === 'explorer' && (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 14 }}>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
              <input
                className="input"
                placeholder="Search rows..."
                value={expSearch}
                onChange={(e) => { setExpSearch(e.target.value); setExpPage(1); }}
                style={{ height: 32, width: 170 }}
              />
              {(['synthetic', 'real', 'combined'] as const).map((v) => (
                <button key={v} type="button" className={`btn ${expView === v ? 'btn--primary' : 'btn--outline'}`} onClick={() => { setExpView(v); setExpPage(1); }}>
                  {v.toUpperCase()}
                </button>
              ))}
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              {(artifacts || [])
                .filter((a: any) => a.artifact_type === 'synthetic_csv' || a.artifact_type === 'metadata_sidecar')
                .slice(0, 4)
                .map((a: any) => (
                  <a key={a.id} className="btn btn--outline" href={apiUrl(`/api/artifacts/${a.id}/download`)}>
                    ↓ {a.filename}
                  </a>
                ))}
            </div>
          </div>

          {expData?.distribution && (
            <div className="card" style={{ marginBottom: 16 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <strong>Distribution Overlay: {expData.distribution.feature} (Real vs. Synthetic)</strong>
                <select className="input" value={expData.distribution.feature} onChange={(e) => setExpFeat(e.target.value)}>
                  {expData.distribution.numeric_features.map((nf: string) => <option key={nf} value={nf}>{nf}</option>)}
                </select>
              </div>
              <div style={{ display: 'flex', alignItems: 'flex-end', gap: 6, height: 80 }}>
                {expData.distribution.bins.map((b: string, idx: number) => {
                  const maxD = Math.max(0.05, ...expData.distribution.real_density, ...expData.distribution.synth_density);
                  return (
                    <div key={b} style={{ flex: 1, display: 'flex', gap: 2, alignItems: 'flex-end', height: '100%' }} title={b}>
                      <div style={{ flex: 1, height: `${(expData.distribution.real_density[idx] / maxD) * 100}%`, background: 'var(--oi-real)', opacity: 0.7 }} />
                      <div style={{ flex: 1, height: `${(expData.distribution.synth_density[idx] / maxD) * 100}%`, background: 'var(--accent)' }} />
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {expData && (
            <div>
              <div className="table-wrap" style={{ marginBottom: 10 }}>
                <table>
                  <thead><tr>{expData.columns.slice(0, 8).map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
                  <tbody>
                    {expData.rows.map((r: any, idx: number) => (
                      <tr key={idx}>
                        {expData.columns.slice(0, 8).map((c: string) => (
                          <td key={c}>
                            {c === '_provenance' ? (
                              <span className={`pill ${r[c] === 'SYNTHETIC' ? 'pill--warn' : 'pill--info'}`}>{r[c]}</span>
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
                <span className="tabular">Total rows in view: {expData.total_rows} (sealed final test rows excluded)</span>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button type="button" className="btn btn--outline" disabled={expPage <= 1} onClick={() => setExpPage((p) => p - 1)}>Prev</button>
                  <button type="button" className="btn btn--outline" disabled={expPage * 15 >= expData.total_rows} onClick={() => setExpPage((p) => p + 1)}>Next</button>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {tab === 'reproducibility' && (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 14 }}>
            <div>
              <h2 style={{ fontSize: 16, margin: 0 }}>Reproducibility &amp; Protocol Metadata</h2>
              <span style={{ fontSize: 12.5, color: 'var(--muted)' }}>
                Persisted configuration, seeds, split protocol, and software versions.
              </span>
            </div>
            <button
              type="button"
              className="btn btn--outline"
              onClick={() => {
                const blob = new Blob(
                  [JSON.stringify({ run, experiment, selection: res.selection }, null, 2)],
                  { type: 'application/json' }
                );
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = `reproducibility_${run.id}.json`;
                a.click();
                URL.revokeObjectURL(url);
              }}
            >
              ↓ Download Config JSON
            </button>
          </div>
          <div className="grid-2" style={{ marginBottom: 14 }}>
            <div className="card">
              <div className="breadcrumb">Experiment &amp; Dataset</div>
              <p style={{ fontSize: 13, margin: '6px 0' }}>
                Mode: <strong>{res.mode === 'standalone' ? 'Standalone Studio' : 'Augmentation Lab'}</strong><br />
                Dataset: <strong>{experiment?.dataset_name}</strong> (v{experiment?.dataset_version_number})<br />
                Master Seed: <code className="tabular">{run.master_seed}</code> · Config Hash: <code>{experiment?.configuration_hash}</code><br />
                Selection Policy: <code>{res.selection?.selection_policy || 'deterministic'}</code> ({res.selection?.evaluation_version || 'v1'})
              </p>
            </div>
            <div className="card">
              <div className="breadcrumb">Software Versions</div>
              <pre style={{ fontSize: 12, margin: '6px 0 0', overflowX: 'auto' }}>
                {JSON.stringify(run.software_versions, null, 2)}
              </pre>
            </div>
          </div>
          <div className="card">
            <div className="breadcrumb">Full Experiment Configuration</div>
            <pre style={{ fontSize: 12, margin: '6px 0 0', overflowX: 'auto' }}>
              {JSON.stringify(experiment?.configuration, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
