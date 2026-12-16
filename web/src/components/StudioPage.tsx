import { useEffect, useRef, useState } from 'react';
import {
  DistributionOverlayChart,
  StudioUtilityBarChart,
  getSeriesMeta,
} from './ScarcityCharts';
import type {
  ClassifierName,
  GeneratorName,
  StudioJobStatus,
  StudioUploadResponse,
  ThemeMode,
} from '../types';

const GEN_LIST: Array<Exclude<GeneratorName, 'real_only'>> = [
  'gaussian_copula',
  'ctgan',
  'tvae',
  'smote',
];

function fmt(val: number | undefined | null, digits = 4): string {
  if (val === undefined || val === null || Number.isNaN(Number(val))) return '—';
  return Number(val).toFixed(digits);
}

export function StudioPage({
  theme,
  onBack,
}: {
  theme: ThemeMode;
  onBack: () => void;
}) {
  const termRef = useRef<HTMLPreElement>(null);

  const [uploadInfo, setUploadInfo] = useState<StudioUploadResponse | null>(null);
  const [loadingSample, setLoadingSample] = useState<string>('');
  const [uploadError, setUploadError] = useState<string>('');
  const [targetCol, setTargetCol] = useState<string>('target');
  const [piiActions, setPiiActions] = useState<Record<string, string>>({});

  const [selectedGens, setSelectedGens] = useState<Array<Exclude<GeneratorName, 'real_only'>>>([
    'gaussian_copula',
    'ctgan',
    'tvae',
    'smote',
  ]);
  const [studioClf, setStudioClf] = useState<ClassifierName>('random_forest');
  const [studioScarcity, setStudioScarcity] = useState<number>(0.25);
  const [studioRatio, setStudioRatio] = useState<number>(1.0);
  const [studioEpochs, setStudioEpochs] = useState<number>(25);
  const [minorityOnly, setMinorityOnly] = useState<boolean>(false);

  const [studioJob, setStudioJob] = useState<StudioJobStatus | null>(null);
  const [studioRunning, setStudioRunning] = useState<boolean>(false);
  const [activeResultGen, setActiveResultGen] =
    useState<Exclude<GeneratorName, 'real_only'>>('gaussian_copula');

  // Auto-scroll terminal log as new lines arrive
  useEffect(() => {
    if (termRef.current) {
      termRef.current.scrollTop = termRef.current.scrollHeight;
    }
  }, [studioJob?.logs?.length]);

  async function handleFileUpload(file: File) {
    setUploadError('');
    setLoadingSample('csv');
    try {
      const fd = new FormData();
      fd.append('file', file);
      const res = await fetch('/api/studio/upload', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) {
        setUploadError(data.error || 'Upload failed.');
        return;
      }
      setUploadInfo(data);
      setTargetCol(data.default_target);
      const defaults: Record<string, string> = {};
      (data.pii_scan?.flagged_columns || []).forEach((c: any) => {
        defaults[c.column] = c.recommended_action;
      });
      setPiiActions(defaults);
      setStudioJob(null);
    } catch (err) {
      setUploadError(
        `Request failed (${err instanceof Error ? err.message : 'network error'}). Make sure the backend server is running.`
      );
    } finally {
      setLoadingSample('');
    }
  }

  async function handleLoadSample(sampleName: string) {
    setUploadError('');
    setLoadingSample(sampleName);
    try {
      const res = await fetch('/api/studio/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sample_dataset: sampleName }),
      });
      const text = await res.text();
      let data: any;
      try {
        data = JSON.parse(text);
      } catch {
        throw new Error(
          'Backend returned non-JSON response. Please restart uvicorn backend.server:app.'
        );
      }
      if (!res.ok) {
        setUploadError(data.error || 'Could not load sample dataset.');
        return;
      }
      setUploadInfo(data);
      setTargetCol(data.default_target);
      const defaults: Record<string, string> = {};
      (data.pii_scan?.flagged_columns || []).forEach((c: any) => {
        defaults[c.column] = c.recommended_action;
      });
      setPiiActions(defaults);
      setStudioJob(null);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Could not load sample dataset.');
    } finally {
      setLoadingSample('');
    }
  }

  function toggleGenerator(gen: Exclude<GeneratorName, 'real_only'>) {
    setSelectedGens((prev) =>
      prev.includes(gen)
        ? prev.length > 1
          ? prev.filter((g) => g !== gen)
          : prev
        : [...prev, gen]
    );
  }

  async function handleStudioRun() {
    if (!uploadInfo) return;
    setUploadError('');
    setStudioRunning(true);
    setStudioJob({
      job_id: 'init',
      status: 'running',
      progress: Object.fromEntries(selectedGens.map((g) => [g, 'pending'])),
      logs: [`[${new Date().toTimeString().slice(0, 8)}] $ initializing studio job...`],
      results: {},
    });

    try {
      const res = await fetch('/api/studio/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          upload_id: uploadInfo.upload_id,
          target_col: targetCol,
          generators: selectedGens,
          classifier: studioClf,
          scarcity_level: studioScarcity,
          synthetic_ratio: studioRatio,
          epochs: studioEpochs,
          minority_only: minorityOnly,
          pii_actions: piiActions,
        }),
      });
      const init = await res.json();
      if (!res.ok) {
        setStudioRunning(false);
        setUploadError(init.error || 'Could not start studio job.');
        return;
      }

      const timer = window.setInterval(async () => {
        const sRes = await fetch(`/api/studio/status/${init.job_id}`);
        const job: StudioJobStatus = await sRes.json();
        setStudioJob(job);
        if (job.status !== 'running') {
          window.clearInterval(timer);
          setStudioRunning(false);
          const firstDone = Object.keys(job.results || {})[0] as
            | Exclude<GeneratorName, 'real_only'>
            | undefined;
          if (firstDone) setActiveResultGen(firstDone);
        }
      }, 700);
    } catch (err) {
      setStudioRunning(false);
      setUploadError(err instanceof Error ? err.message : 'Failed to run studio job.');
    }
  }

  const metaMap = getSeriesMeta(theme);
  const studioResultsList = Object.values(studioJob?.results || {});
  const activeStudioRes = studioJob?.results?.[activeResultGen] || studioResultsList[0];

  return (
    <section className="v-section" style={{ paddingTop: 96 }}>
      <div className="wrap">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 16 }}>
          <button type="button" className="btn btn--outline" onClick={onBack}>
            ← Back to overview
          </button>
          <span className="pane-meta">DEDICATED SYNTHETIC DATA STUDIO</span>
        </div>

        <h1 className="section-h2">Make your own synthetic data.</h1>
        <p className="section-sub">
          Upload a CSV or load a preloaded dataset, run Gaussian Copula, CTGAN, and TVAE in
          parallel, watch the live generation terminal, download synthetic CSVs, and verify safety.
        </p>
        <div className="hairline-rule" />

        <div className="studio-box">
          {/* STEP 1: DATA INPUT */}
          <div className="studio-step">
            <div className="studio-step__head">
              <h2 className="studio-step__title">1. Load sample dataset or upload CSV</h2>
              {uploadInfo && (
                <span className="pane-meta">
                  Loaded: <strong>{uploadInfo.filename}</strong> ({uploadInfo.n_rows} rows ×{' '}
                  {uploadInfo.n_cols} cols)
                </span>
              )}
            </div>
            <div className="upload-bar">
              <label className="dropzone">
                <input
                  type="file"
                  accept=".csv"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleFileUpload(f);
                  }}
                />
                <span>{loadingSample === 'csv' ? 'Uploading...' : 'Upload .CSV file'}</span>
              </label>
              <span className="pane-meta">or load preloaded sample:</span>
              <button
                type="button"
                className="btn btn--outline"
                disabled={loadingSample !== ''}
                onClick={() => handleLoadSample('breast_cancer')}
              >
                {loadingSample === 'breast_cancer' ? 'Loading...' : 'Breast Cancer (569 rows)'}
              </button>
              <button
                type="button"
                className="btn btn--outline"
                disabled={loadingSample !== ''}
                onClick={() => handleLoadSample('credit_g')}
              >
                {loadingSample === 'credit_g' ? 'Loading...' : 'German Credit (1,000 rows)'}
              </button>
            </div>
            {uploadError && (
              <p className="neg" style={{ marginTop: 10, fontSize: 13 }}>
                {uploadError}
              </p>
            )}

            {uploadInfo && (
              <div style={{ marginTop: 16 }}>
                <div className="toolbar" style={{ marginBottom: 10 }}>
                  <span className="pane-meta">Target column (binary):</span>
                  <select
                    aria-label="Target column"
                    value={targetCol}
                    onChange={(e) => setTargetCol(e.target.value)}
                  >
                    {(uploadInfo.binary_candidates.length
                      ? uploadInfo.binary_candidates
                      : uploadInfo.columns
                    ).map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  <span className={`badge ${uploadInfo.pii_scan?.pii_detected ? 'badge--caution' : 'badge--safe'}`}>
                    {uploadInfo.pii_scan?.pii_detected
                      ? `PII Shield: ${uploadInfo.pii_scan.pii_count} column(s) flagged`
                      : 'PII Shield: 0 PII columns detected'}
                  </span>
                </div>

                {uploadInfo.pii_scan?.pii_detected && (
                  <div className="table-scroll" style={{ marginBottom: 12 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>Flagged PII Column</th>
                          <th>Detected Type</th>
                          <th>Confidence</th>
                          <th>Pre-Synthesis Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        {uploadInfo.pii_scan.flagged_columns.map((fc) => (
                          <tr key={fc.column}>
                            <td><strong>{fc.column}</strong></td>
                            <td>{fc.pii_type}</td>
                            <td>{fc.confidence}</td>
                            <td>
                              <select
                                aria-label={`PII action for ${fc.column}`}
                                value={piiActions[fc.column] || fc.recommended_action}
                                onChange={(e) =>
                                  setPiiActions((prev) => ({ ...prev, [fc.column]: e.target.value }))
                                }
                                style={{ height: 28, background: 'var(--bg)', color: 'var(--ink)', border: '1px solid var(--line-strong)' }}
                              >
                                <option value="drop">Drop before synthesis</option>
                                <option value="mask">Hash / Mask</option>
                                <option value="keep">Keep as-is</option>
                              </select>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        {uploadInfo.columns.slice(0, 7).map((c) => (
                          <th key={c}>{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {uploadInfo.preview_rows.slice(0, 4).map((row, idx) => (
                        <tr key={idx}>
                          {uploadInfo.columns.slice(0, 7).map((c) => (
                            <td key={c}>{String(row[c] ?? '—')}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>

          {/* STEP 2: CONFIGURE & RUN + TERMINAL LOG */}
          <div className="studio-step">
            <div className="studio-step__head">
              <h2 className="studio-step__title">2. Select generative algorithms &amp; run</h2>
            </div>
            <div className="gen-chips" style={{ marginBottom: 16 }}>
              {GEN_LIST.map((gen) => {
                const active = selectedGens.includes(gen);
                const prog = studioJob?.progress?.[gen];
                return (
                  <button
                    key={gen}
                    type="button"
                    className="gen-chip"
                    data-active={active}
                    onClick={() => toggleGenerator(gen)}
                  >
                    <span>
                      {active ? '✓' : '+'} {metaMap[gen].label}
                    </span>
                    {prog && <span className="pane-meta">({prog})</span>}
                  </button>
                );
              })}
            </div>
            <div className="toolbar">
              <select
                aria-label="Studio Classifier"
                value={studioClf}
                onChange={(e) => setStudioClf(e.target.value as ClassifierName)}
              >
                <option value="logistic_regression">Logistic Regression</option>
                <option value="random_forest">Random Forest</option>
                <option value="xgboost">XGBoost</option>
              </select>
              <select
                aria-label="Studio Scarcity"
                value={studioScarcity}
                onChange={(e) => setStudioScarcity(Number(e.target.value))}
              >
                <option value={0.1}>10% real scarcity</option>
                <option value={0.25}>25% real scarcity</option>
                <option value={0.5}>50% real scarcity</option>
                <option value={0.75}>75% real scarcity</option>
              </select>
              <select
                aria-label="Studio Ratio"
                value={studioRatio}
                onChange={(e) => setStudioRatio(Number(e.target.value))}
              >
                <option value={0.5}>0.5x synthetic</option>
                <option value={1.0}>1.0x synthetic</option>
                <option value={2.0}>2.0x synthetic</option>
              </select>
              <input
                aria-label="Epochs"
                type="number"
                min={5}
                max={200}
                value={studioEpochs}
                onChange={(e) => setStudioEpochs(Number(e.target.value))}
                style={{ width: 84 }}
                title="Epochs for CTGAN / TVAE"
              />
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontFamily: 'var(--font-mono)', fontSize: 12, cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={minorityOnly}
                  onChange={(e) => setMinorityOnly(e.target.checked)}
                />
                Balance minority class (50/50)
              </label>
              <button
                type="button"
                className="btn btn--primary"
                disabled={!uploadInfo || studioRunning}
                onClick={handleStudioRun}
              >
                {studioRunning ? 'Generating...' : 'Generate synthetic data & run tests'}
              </button>
            </div>

            {/* LIVE TERMINAL CONSOLE */}
            <div className="terminal-window" aria-live="polite">
              <div className="terminal-bar">
                <div className="terminal-dots" aria-hidden="true">
                  <span />
                  <span />
                  <span />
                </div>
                <span>scarcitylab-studio — generation &amp; safety console</span>
                <span>{studioJob?.status ? studioJob.status.toUpperCase() : 'IDLE'}</span>
              </div>
              <pre ref={termRef} className="terminal-body">
                {!studioJob &&
                  '$ waiting for dataset... Load a sample above or upload a .csv file, then click Generate.'}
                {studioJob?.logs?.map((line, i) => {
                  const cls = line.includes('[error]')
                    ? 'terminal-line--err'
                    : line.includes('[done]') || line.includes('SAFE TO USE')
                      ? 'terminal-line--ok'
                      : line.includes('$ ')
                        ? 'terminal-line--cmd'
                        : '';
                  return (
                    <div key={i} className={cls}>
                      {line}
                    </div>
                  );
                })}
                {studioRunning && <div>▋</div>}
              </pre>
            </div>
          </div>

          {/* STEP 3: RESULTS, DOWNLOADS & LIVE GRAPHS */}
          {studioJob && studioResultsList.length > 0 && (
            <div className="studio-step">
              <div className="studio-step__head">
                <h2 className="studio-step__title">
                  3. Generated synthetic data, safety verdict &amp; live graphs
                </h2>
                <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                  <span className="pane-meta">
                    Train: {studioJob.n_real} rows · Test: {studioJob.n_test} rows ·
                    Real-only F1: <strong>{fmt(studioJob.baseline?.f1)}</strong>
                  </span>
                  {studioJob.status === 'completed' && (
                    <a
                      className="btn btn--outline"
                      style={{ height: 30, padding: '0 12px', fontSize: 12 }}
                      href={`/api/studio/report/${studioJob.job_id}`}
                      target="_blank"
                      rel="noreferrer"
                    >
                      Open Privacy Audit Certificate ↗
                    </a>
                  )}
                </div>
              </div>

              <div className="table-scroll" style={{ marginBottom: 20 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Generator</th>
                      <th>Safety Verdict</th>
                      <th>F1 Score</th>
                      <th>F1 Delta</th>
                      <th>KS Stat</th>
                      <th>Invalid %</th>
                      <th>Exact Match</th>
                      <th>DCR Ratio</th>
                      <th>Download CSV</th>
                    </tr>
                  </thead>
                  <tbody>
                    {studioResultsList.map((r) => (
                      <tr key={r.generator}>
                        <td>
                          <strong>{metaMap[r.generator]?.label || r.generator}</strong>
                        </td>
                        <td>
                          <span
                            className={`badge ${r.safety.safe ? 'badge--safe' : 'badge--caution'}`}
                          >
                            {r.safety.label}
                          </span>
                        </td>
                        <td>{fmt(r.utility.f1)}</td>
                        <td className={r.utility.f1_delta >= 0 ? 'pos' : 'neg'}>
                          {r.utility.f1_delta >= 0 ? '+' : ''}
                          {fmt(r.utility.f1_delta)}
                        </td>
                        <td>{fmt(r.fidelity.mean_ks_stat)}</td>
                        <td>{fmt(r.privacy.invalid_record_rate)}</td>
                        <td>{fmt(r.privacy.exact_real_match_rate)}</td>
                        <td>{fmt(r.privacy.dcr_train_to_test_ratio)}</td>
                        <td>
                          <a
                            className="btn btn--outline"
                            style={{ height: 28, padding: '0 10px', fontSize: 11 }}
                            href={r.download_url}
                          >
                            Download ({r.n_synth} rows)
                          </a>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="pane-grid" style={{ marginBottom: 20 }}>
                <div className="pane-cell">
                  <div className="pane-head">
                    <h3 className="pane-title">Live F1 utility comparison</h3>
                    <span className="pane-meta">Real-only vs. generated datasets</span>
                  </div>
                  <StudioUtilityBarChart
                    baselineF1={studioJob.baseline?.f1 || 0}
                    results={studioResultsList}
                    theme={theme}
                  />
                </div>
                <div className="pane-cell">
                  <div className="pane-head">
                    <h3 className="pane-title">Live feature distribution (Real vs. Synthetic)</h3>
                    <div className="tab-row" style={{ margin: 0 }}>
                      {studioResultsList.map((r) => (
                        <button
                          key={r.generator}
                          type="button"
                          className="tab-btn"
                          aria-selected={activeResultGen === r.generator}
                          onClick={() => setActiveResultGen(r.generator)}
                        >
                          {metaMap[r.generator]?.label || r.generator}
                        </button>
                      ))}
                    </div>
                  </div>
                  {activeStudioRes && (
                    <DistributionOverlayChart
                      dist={activeStudioRes.distribution}
                      generator={activeStudioRes.generator}
                      theme={theme}
                    />
                  )}
                </div>
              </div>

              {activeStudioRes && (
                <div>
                  <div className="pane-head" style={{ marginBottom: 8 }}>
                    <h3 className="pane-title">
                      Generated synthetic rows ({metaMap[activeStudioRes.generator]?.label})
                    </h3>
                    <span className="pane-meta">{activeStudioRes.safety.reasons.join(' · ')}</span>
                  </div>
                  <div className="table-scroll">
                    <table>
                      <thead>
                        <tr>
                          {activeStudioRes.columns.slice(0, 7).map((c) => (
                            <th key={c}>{c}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {activeStudioRes.preview_rows.slice(0, 6).map((row, idx) => (
                          <tr key={idx}>
                            {activeStudioRes.columns.slice(0, 7).map((c) => (
                              <td key={c}>{String(row[c] ?? '—')}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
