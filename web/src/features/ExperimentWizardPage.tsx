import { useEffect, useState } from 'react';
import { api } from '../lib/api';
import type { Dataset, DatasetVersion, Experiment } from '../lib/types';

const GEN_INFO: Record<string, string> = {
  gaussian_copula: 'Statistical baseline modelling marginals and Gaussian copula correlations. Fast on CPU.',
  ctgan: 'Conditional Tabular GAN (PyTorch) for mixed-type distributions; slower and sensitive to epochs.',
  tvae: 'Tabular Variational Autoencoder (PyTorch); smoother training than GANs on small tables.',
  smote: 'Conventional k-NN minority oversampling baseline (not a full joint-distribution synthesizer).',
};

export function ExperimentsListPage({ onNavigate }: { onNavigate: (hash: string) => void }) {
  const [exps, setExps] = useState<Experiment[]>([]);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .listExperiments()
      .then((r) => setExps(r.experiments || []))
      .catch((e) => setError(e.message));
  }, []);

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Experiments / Library</p>
          <h1 className="page-title">Configured experiments</h1>
        </div>
        <button type="button" className="btn btn--primary" onClick={() => onNavigate('#/app/experiments/new')}>
          New experiment
        </button>
      </div>
      {error && <div className="card" style={{ color: 'var(--danger)', marginBottom: 16 }}>{error}</div>}
      <div className="card">
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Name</th><th>Dataset</th><th>Target (+ve)</th><th>Scarcity</th><th>Generators</th><th>Status</th><th>Action</th></tr>
            </thead>
            <tbody>
              {exps.map((e) => (
                <tr key={e.id}>
                  <td><strong>{e.name}</strong></td>
                  <td>{e.dataset_name} v{e.dataset_version_number}</td>
                  <td className="tabular">{e.target_column} ({e.positive_class})</td>
                  <td className="tabular">{e.configuration.scarcity_levels.map((s) => `${Math.round(s * 100)}%`).join(', ')}</td>
                  <td>{e.configuration.generators.join(', ')}</td>
                  <td><span className="pill">{e.latest_run_status || e.status}</span></td>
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
                        {e.latest_run_status === 'COMPLETED' ? 'Results Lab' : 'Execution'}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export function ExperimentWizardPage({
  initialVersionId,
  onNavigate,
}: {
  initialVersionId?: string;
  onNavigate: (hash: string) => void;
}) {
  const [step, setStep] = useState<number>(1);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDsId, setSelectedDsId] = useState<string>('');
  const [version, setVersion] = useState<DatasetVersion | null>(null);

  const [name, setName] = useState('Scarcity Study');
  const [desc, setDesc] = useState('');
  const [targetCol, setTargetCol] = useState('target');
  const [positiveClass, setPositiveClass] = useState('1');
  const [excludedCols, setExcludedCols] = useState<string[]>([]);
  const [scarcityLevels, setScarcityLevels] = useState<number[]>([0.1, 0.25, 0.5, 0.75]);
  const [generators, setGenerators] = useState<string[]>(['gaussian_copula', 'smote']);
  const [ratios, setRatios] = useState<number[]>([1.0]);
  const [balancingMode, setBalancingMode] = useState<'preserve' | 'minority_50_50'>('preserve');
  const [classifiers, setClassifiers] = useState<string[]>(['logistic_regression', 'random_forest']);
  const [repetitions, setRepetitions] = useState<number>(2);
  const [epochs, setEpochs] = useState<number>(30);
  const [primaryMetric, setPrimaryMetric] = useState<string>('f1');
  const [masterSeed, setMasterSeed] = useState<number>(42);

  const [validation, setValidation] = useState<any>(null);
  const [error, setError] = useState('');
  const [launching, setLaunching] = useState(false);

  useEffect(() => {
    api.listDatasets().then((r) => {
      const list: Dataset[] = r.datasets || [];
      setDatasets(list);
      if (list.length) {
        const matched = initialVersionId
          ? list.find((d: any) => d.latest_version_id === initialVersionId)
          : undefined;
        setSelectedDsId((matched || list[0]).id);
      }
    });
  }, [initialVersionId]);

  useEffect(() => {
    if (!selectedDsId) return;
    api.getDataset(selectedDsId).then((r) => {
      const versions: DatasetVersion[] = r.versions || [];
      const v: DatasetVersion | undefined =
        (initialVersionId ? versions.find((item) => item.id === initialVersionId) : undefined) ||
        versions[0];
      if (v) {
        setVersion(v);
        const bins = v.profile.overview.binary_candidates || [];
        const cols = (v.confirmed_schema || []).map((c) => c.name);
        const defT = bins.includes('target')
          ? 'target'
          : bins[0] || cols[cols.length - 1] || 'target';
        setTargetCol(defT);
        const td = v.profile.overview.target_distribution;
        if (td && td.column === defT) {
          const keys = Object.keys(td.counts);
          setPositiveClass(keys.includes('1') ? '1' : keys[keys.length - 1] || '1');
        }
      }
    });
  }, [selectedDsId, initialVersionId]);

  function buildPayload() {
    return {
      dataset_version_id: version?.id,
      name,
      description: desc,
      target_column: targetCol,
      positive_class: positiveClass,
      excluded_columns: excludedCols,
      scarcity_levels: scarcityLevels,
      generators,
      synthetic_ratios: ratios,
      balancing_mode: balancingMode,
      classifiers,
      repetitions,
      epochs,
      primary_metric: primaryMetric,
      master_seed: masterSeed,
    };
  }

  async function handleValidate() {
    setError('');
    try {
      const res = await api.validateExperiment(buildPayload());
      setValidation(res);
      setStep(7);
    } catch (err: any) {
      setError(err.message);
    }
  }

  async function handleLaunch(launchNow: boolean) {
    setError('');
    setLaunching(true);
    try {
      const created = await api.createExperiment(buildPayload());
      if (launchNow) {
        const runRes = await api.launchRun(created.experiment.id);
        onNavigate(`#/app/runs/${runRes.run.id}`);
      } else {
        onNavigate('#/app/experiments');
      }
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLaunching(false);
    }
  }

  function toggleItem<T>(arr: T[], val: T, setter: (v: T[]) => void) {
    setter(arr.includes(val) ? (arr.length > 1 ? arr.filter((x) => x !== val) : arr) : [...arr, val]);
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Experiments / Wizard</p>
          <h1 className="page-title">Design scarcity experiment</h1>
        </div>
        <button type="button" className="btn btn--outline" onClick={() => onNavigate('#/app/experiments')}>
          Cancel
        </button>
      </div>

      {error && <div className="card" style={{ borderColor: 'var(--danger)', color: 'var(--danger)', marginBottom: 16 }}>{error}</div>}

      <div className="tabs">
        {[
          [1, '1. Task'],
          [2, '2. Scarcity'],
          [3, '3. Generators'],
          [4, '4. Augmentation'],
          [5, '5. Classifiers'],
          [6, '6. Evaluation'],
          [7, '7. Review & Launch'],
        ].map(([num, label]) => (
          <button key={num} type="button" className="tab" aria-selected={step === num} onClick={() => setStep(Number(num))}>
            {label}
          </button>
        ))}
      </div>

      <div className="card">
        {step === 1 && (
          <div className="grid-2">
            <div>
              <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Experiment name</label>
              <input className="input" style={{ width: '100%', marginBottom: 12 }} value={name} onChange={(e) => setName(e.target.value)} />

              <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Dataset</label>
              <select className="input" style={{ width: '100%', marginBottom: 12 }} value={selectedDsId} onChange={(e) => setSelectedDsId(e.target.value)}>
                {datasets.map((d) => <option key={d.id} value={d.id}>{d.name} (v{d.latest_version_number})</option>)}
              </select>

              <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Target column (binary)</label>
              <select className="input" style={{ width: '100%', marginBottom: 12 }} value={targetCol} onChange={(e) => setTargetCol(e.target.value)}>
                {((version?.profile.overview.binary_candidates?.length
                  ? version.profile.overview.binary_candidates
                  : (version?.confirmed_schema || []).map((c) => c.name)) || []).map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>

              <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Explicit positive class label</label>
              <input className="input" style={{ width: '100%' }} value={positiveClass} onChange={(e) => setPositiveClass(e.target.value)} />
            </div>
            <div>
              <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Hypothesis / notes (optional)</label>
              <input className="input" style={{ width: '100%', marginBottom: 12 }} value={desc} onChange={(e) => setDesc(e.target.value)} placeholder="e.g. Test whether Copula helps at 10% scarcity" />
              <label style={{ display: 'block', fontSize: 12, marginBottom: 6 }}>Exclude columns from modelling</label>
              <div style={{ maxHeight: 170, overflowY: 'auto', border: '1px solid var(--border)', padding: 8 }}>
                {(version?.confirmed_schema || [])
                  .filter((c) => c.name !== targetCol)
                  .map((c) => (
                    <label key={c.name} style={{ display: 'flex', gap: 8, fontSize: 12.5, padding: '3px 0' }}>
                      <input
                        type="checkbox"
                        checked={excludedCols.includes(c.name)}
                        onChange={() =>
                          setExcludedCols((prev) =>
                            prev.includes(c.name) ? prev.filter((x) => x !== c.name) : [...prev, c.name]
                          )
                        }
                      />
                      {c.name}
                    </label>
                  ))}
              </div>
            </div>
          </div>
        )}

        {step === 2 && (
          <div>
            <h3 style={{ margin: '0 0 8px', fontSize: 15 }}>Scarcity levels (% of development training fold)</h3>
            <p style={{ fontSize: 13, color: 'var(--muted)', marginBottom: 14 }}>
              Scarcity is the fraction of the <strong>development training partition</strong> available to the model/generator. The 20% sealed final test set is never touched.
            </p>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              {[0.1, 0.25, 0.5, 0.75].map((s) => (
                <button
                  key={s}
                  type="button"
                  className={`btn ${scarcityLevels.includes(s) ? 'btn--primary' : 'btn--outline'}`}
                  onClick={() => toggleItem(scarcityLevels, s, setScarcityLevels)}
                >
                  {Math.round(s * 100)}%
                </button>
              ))}
            </div>
          </div>
        )}

        {step === 3 && (
          <div>
            <h3 style={{ margin: '0 0 12px', fontSize: 15 }}>Select generation &amp; oversampling methods</h3>
            <div className="grid-2">
              {Object.entries(GEN_INFO).map(([g, info]) => (
                <label key={g} className="card" style={{ display: 'flex', gap: 10, cursor: 'pointer', borderColor: generators.includes(g) ? 'var(--accent)' : 'var(--border)' }}>
                  <input type="checkbox" checked={generators.includes(g)} onChange={() => toggleItem(generators, g, setGenerators)} />
                  <div>
                    <strong>{g}</strong>
                    <p style={{ margin: '4px 0 0', fontSize: 12.5, color: 'var(--muted)' }}>{info}</p>
                  </div>
                </label>
              ))}
            </div>
          </div>
        )}

        {step === 4 && (
          <div>
            <h3 style={{ margin: '0 0 8px', fontSize: 15 }}>Augmentation ratios &amp; class balancing</h3>
            <p style={{ fontSize: 13, color: 'var(--muted)', marginBottom: 14 }}>
              Ratio = <code>n_synthetic_requested = round(ratio × n_real_subset)</code>.
            </p>
            <div style={{ display: 'flex', gap: 10, marginBottom: 18 }}>
              {[0.5, 1.0, 2.0].map((r) => (
                <button
                  key={r}
                  type="button"
                  className={`btn ${ratios.includes(r) ? 'btn--primary' : 'btn--outline'}`}
                  onClick={() => toggleItem(ratios, r, setRatios)}
                >
                  {r}x
                </button>
              ))}
            </div>
            <label style={{ display: 'block', fontSize: 12, marginBottom: 6 }}>Class distribution policy</label>
            <select className="input" value={balancingMode} onChange={(e) => setBalancingMode(e.target.value as any)}>
              <option value="preserve">Preserve learned class distribution</option>
              <option value="minority_50_50">Oversample minority class toward 50/50 balance</option>
            </select>
          </div>
        )}

        {step === 5 && (
          <div>
            <h3 style={{ margin: '0 0 12px', fontSize: 15 }}>Downstream classifiers</h3>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              {['logistic_regression', 'random_forest', 'xgboost'].map((c) => (
                <button
                  key={c}
                  type="button"
                  className={`btn ${classifiers.includes(c) ? 'btn--primary' : 'btn--outline'}`}
                  onClick={() => toggleItem(classifiers, c, setClassifiers)}
                >
                  {c}
                </button>
              ))}
            </div>
          </div>
        )}

        {step === 6 && (
          <div className="grid-2">
            <div>
              <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Repeated runs (seeds)</label>
              <input className="input" type="number" min={1} max={10} value={repetitions} onChange={(e) => setRepetitions(Number(e.target.value))} style={{ width: '100%', marginBottom: 12 }} />
              <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Master seed</label>
              <input className="input" type="number" value={masterSeed} onChange={(e) => setMasterSeed(Number(e.target.value))} style={{ width: '100%' }} />
            </div>
            <div>
              <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Primary metric</label>
              <select className="input" value={primaryMetric} onChange={(e) => setPrimaryMetric(e.target.value)} style={{ width: '100%', marginBottom: 12 }}>
                <option value="f1">F1 (positive class)</option>
                <option value="pr_auc">PR-AUC</option>
                <option value="roc_auc">ROC-AUC</option>
              </select>
              <label style={{ display: 'block', fontSize: 12, marginBottom: 4 }}>Epochs (CTGAN / TVAE)</label>
              <input className="input" type="number" min={5} max={300} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} style={{ width: '100%' }} />
            </div>
          </div>
        )}

        {step === 7 && (
          <div>
            <h3 style={{ margin: '0 0 10px', fontSize: 15 }}>Review execution matrix</h3>
            {!validation ? (
              <button type="button" className="btn btn--primary" onClick={handleValidate}>
                Validate configuration &amp; compute matrix
              </button>
            ) : (
              <div>
                <p style={{ fontSize: 13.5 }}>
                  <strong>Protocol:</strong> {validation.execution_matrix.protocol}
                </p>
                <p className="tabular" style={{ fontSize: 13.5 }}>
                  Real-only baselines: <strong>{validation.execution_matrix.baseline_jobs}</strong> ·
                  Augmented jobs: <strong>{validation.execution_matrix.augmented_jobs}</strong> ·
                  Total jobs: <strong>{validation.execution_matrix.total_jobs}</strong>
                </p>
                {validation.warnings.map((w: string, i: number) => (
                  <div key={i} className="pill pill--warn" style={{ marginBottom: 10 }}>{w}</div>
                ))}
                <div style={{ display: 'flex', gap: 10, marginTop: 14 }}>
                  <button type="button" className="btn btn--primary" disabled={launching} onClick={() => handleLaunch(true)}>
                    {launching ? 'Launching...' : 'Launch experiment run'}
                  </button>
                  <button type="button" className="btn btn--outline" disabled={launching} onClick={() => handleLaunch(false)}>
                    Save draft only
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 22, paddingTop: 16, borderTop: '1px solid var(--border)' }}>
          <button type="button" className="btn btn--outline" disabled={step === 1} onClick={() => setStep((s) => Math.max(1, s - 1))}>
            ← Previous
          </button>
          {step < 7 ? (
            <button
              type="button"
              className="btn btn--primary"
              onClick={() => (step === 6 ? handleValidate() : setStep((s) => Math.min(7, s + 1)))}
            >
              {step === 6 ? 'Validate & Review →' : 'Next →'}
            </button>
          ) : (
            <span />
          )}
        </div>
      </div>
    </div>
  );
}
