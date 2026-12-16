import { useEffect, useState } from 'react';
import { apiFetch } from '../lib/api';

const ALL_GENS = ['gaussian_copula', 'ctgan', 'tvae', 'smote'];
const ALL_SCARCITY = [0.1, 0.25, 0.5, 0.75];
const ALL_RATIOS = [0.5, 1.0, 2.0];

export function ExperimentConfigCard({
  artifact,
  onApproved,
  onRejected,
  onOpenArtifact,
}: {
  artifact: any;
  onApproved: (runId: string) => void;
  onRejected: () => void;
  onOpenArtifact: (art: any) => void;
}) {
  const [exp, setExp] = useState<any>(null);
  const [editing, setEditing] = useState(false);
  const [gens, setGens] = useState<string[]>([]);
  const [scarcities, setScarcities] = useState<number[]>([]);
  const [ratios, setRatios] = useState<number[]>([]);
  const [reps, setReps] = useState<number>(2);
  const [status, setStatus] = useState<string>(artifact.status || 'PENDING');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    apiFetch<any>(`/api/experiments/${artifact.experiment_id}`)
      .then((d) => {
        setExp(d.experiment);
        const cfg = d.experiment.configuration;
        setGens(cfg.generators || ['gaussian_copula']);
        setScarcities(cfg.scarcity_levels || [0.25]);
        setRatios(cfg.synthetic_ratios || [1.0]);
        setReps(cfg.repetitions || 2);
      })
      .catch(() => {});
  }, [artifact.experiment_id]);

  function toggle<T>(arr: T[], val: T, setter: (v: T[]) => void) {
    setter(arr.includes(val) ? (arr.length > 1 ? arr.filter((x) => x !== val) : arr) : [...arr, val]);
  }

  async function handleApprove() {
    setBusy(true);
    setError('');
    try {
      const updated = editing
        ? {
            generators: gens,
            scarcity_levels: scarcities,
            synthetic_ratios: ratios,
            repetitions: reps,
            classifiers: exp?.configuration?.classifiers || ['logistic_regression', 'random_forest'],
          }
        : undefined;
      const res = await fetch(`/api/approvals/${artifact.approval_id}/approve`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(updated ? { updated_config: updated } : {}),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.error?.message || 'Approval failed');
      setStatus('APPROVED');
      onApproved(data.run.id);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleReject() {
    setBusy(true);
    try {
      await fetch(`/api/approvals/${artifact.approval_id}/reject`, { method: 'POST' });
      setStatus('REJECTED');
      onRejected();
    } finally {
      setBusy(false);
    }
  }

  if (!exp) return <div className="card">Loading experiment configuration...</div>;

  const totalJobs =
    scarcities.length *
    (exp.configuration.classifiers?.length || 1) *
    reps *
    (1 + gens.length * ratios.length);

  return (
    <div className="card" style={{ borderColor: status === 'PENDING' ? 'var(--accent)' : 'var(--border)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, gap: 8 }}>
        <div>
          <span className="breadcrumb">Experiment Configuration</span>
          <div style={{ fontWeight: 600, fontSize: 15 }}>{exp.name}</div>
        </div>
        <span className={`pill ${status === 'APPROVED' ? 'pill--ok' : status === 'REJECTED' ? 'pill--danger' : 'pill--warn'}`}>
          {status}
        </span>
      </div>

      <div style={{ fontSize: 12.5, color: 'var(--muted)', marginBottom: 10 }}>
        Dataset: <strong>{exp.dataset_name}</strong> (v{exp.dataset_version_number}) ·
        Target: <code>{exp.target_column}</code> (+ve: <code>{exp.positive_class}</code>) ·
        Classifiers: {exp.configuration.classifiers?.join(', ')}
      </div>

      {!editing ? (
        <div style={{ fontSize: 13, lineHeight: 1.7, marginBottom: 12 }}>
          <div><strong>Scarcity levels:</strong> <span className="tabular">{scarcities.map((s) => `${Math.round(s * 100)}%`).join(', ')}</span></div>
          <div><strong>Generators:</strong> {gens.join(', ')}</div>
          <div><strong>Ratios:</strong> <span className="tabular">{ratios.map((r) => `${r}x`).join(', ')}</span> · <strong>Repetitions:</strong> <span className="tabular">{reps}</span> · <strong>Total jobs:</strong> <span className="tabular">{totalJobs}</span></div>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginBottom: 12, padding: 10, background: 'var(--bg)', borderRadius: 4 }}>
          <div>
            <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 4 }}>Generators</div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {ALL_GENS.map((g) => (
                <button key={g} type="button" className={`btn ${gens.includes(g) ? 'btn--primary' : 'btn--outline'}`} style={{ height: 28, fontSize: 12 }} onClick={() => toggle(gens, g, setGens)}>
                  {g}
                </button>
              ))}
            </div>
          </div>
          <div>
            <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 4 }}>Scarcity levels</div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {ALL_SCARCITY.map((s) => (
                <button key={s} type="button" className={`btn ${scarcities.includes(s) ? 'btn--primary' : 'btn--outline'}`} style={{ height: 28, fontSize: 12 }} onClick={() => toggle(scarcities, s, setScarcities)}>
                  {Math.round(s * 100)}%
                </button>
              ))}
            </div>
          </div>
          <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
            <div>
              <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 4 }}>Ratios</div>
              <div style={{ display: 'flex', gap: 6 }}>
                {ALL_RATIOS.map((r) => (
                  <button key={r} type="button" className={`btn ${ratios.includes(r) ? 'btn--primary' : 'btn--outline'}`} style={{ height: 28, fontSize: 12 }} onClick={() => toggle(ratios, r, setRatios)}>
                    {r}x
                  </button>
                ))}
              </div>
            </div>
            <div>
              <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 4 }}>Repetitions</div>
              <input className="input" type="number" min={1} max={10} value={reps} onChange={(e) => setReps(Math.max(1, Math.min(10, Number(e.target.value))))} style={{ width: 70, height: 28 }} />
            </div>
          </div>
        </div>
      )}

      {error && <div style={{ color: 'var(--danger)', fontSize: 12.5, marginBottom: 8 }}>{error}</div>}

      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        {status === 'PENDING' && (
          <>
            <button type="button" className="btn btn--primary" disabled={busy} onClick={handleApprove}>
              {busy ? 'Launching...' : 'Approve & Launch'}
            </button>
            <button type="button" className="btn btn--outline" disabled={busy} onClick={() => setEditing((v) => !v)}>
              {editing ? 'Done editing' : 'Edit configuration'}
            </button>
            <button type="button" className="btn btn--danger" disabled={busy} onClick={handleReject}>
              Cancel
            </button>
          </>
        )}
        <button type="button" className="btn btn--outline" onClick={() => onOpenArtifact({ type: 'protocol', experiment: exp })}>
          Review protocol
        </button>
      </div>
    </div>
  );
}
