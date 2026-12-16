import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/api';
import type { Experiment, ExperimentRun, RunEvent, RunJob } from '../lib/types';

export function ExecutionPage({
  runId,
  onNavigate,
}: {
  runId: string;
  onNavigate: (hash: string) => void;
}) {
  const [data, setData] = useState<{
    run: ExperimentRun;
    experiment: Experiment;
    counts: Record<string, number>;
    jobs: RunJob[];
    events: RunEvent[];
  } | null>(null);
  const [error, setError] = useState('');
  const sawActiveRef = useRef(false);
  const redirectedRef = useRef(false);

  useEffect(() => {
    sawActiveRef.current = false;
    redirectedRef.current = false;
  }, [runId]);

  useEffect(() => {
    let active = true;
    let redirectTimer: number | undefined;
    async function poll() {
      try {
        const res = await api.getRunStatus(runId);
        if (!active) return;
        setData(res);
        if (['QUEUED', 'RUNNING'].includes(res.run.status)) {
          sawActiveRef.current = true;
        } else if (res.run.status === 'COMPLETED' && sawActiveRef.current && !redirectedRef.current) {
          redirectedRef.current = true;
          redirectTimer = window.setTimeout(() => {
            if (active) onNavigate(`#/app/best-data/${runId}`);
          }, 1000);
        }
      } catch (err: any) {
        if (active) setError(err.message);
      }
    }
    poll();
    const timer = window.setInterval(() => {
      if (data?.run.status && !['QUEUED', 'RUNNING'].includes(data.run.status)) return;
      poll();
    }, 1000);
    return () => {
      active = false;
      window.clearInterval(timer);
      if (redirectTimer) window.clearTimeout(redirectTimer);
    };
  }, [runId, data?.run.status]);

  if (error) return <div className="card" style={{ color: 'var(--danger)' }}>{error}</div>;
  if (!data) return <div className="card">Loading persisted run state...</div>;

  const { run, experiment, counts, jobs, events } = data;
  const pct = counts.total ? Math.round(((counts.completed + counts.failed + counts.cancelled) / counts.total) * 100) : 0;

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Execution Center / {run.id}</p>
          <h1 className="page-title">{experiment?.name || run.id}</h1>
        </div>
        <div style={{ display: 'flex', gap: 10 }}>
          {['QUEUED', 'RUNNING'].includes(run.status) && (
            <button type="button" className="btn btn--danger" onClick={() => api.cancelRun(run.id)}>
              Cancel run
            </button>
          )}
          {counts.failed > 0 && (
            <button type="button" className="btn btn--outline" onClick={() => api.retryRun(run.id)}>
              Retry failed ({counts.failed})
            </button>
          )}
          {run.status === 'COMPLETED' && (
            <>
              <button type="button" className="btn btn--primary" onClick={() => onNavigate(`#/app/best-data/${run.id}`)}>
                Best Generated Data →
              </button>
              <button type="button" className="btn btn--outline" onClick={() => onNavigate(`#/app/results/${run.id}`)}>
                Full Results Lab
              </button>
            </>
          )}
        </div>
      </div>

      <div className="grid-4" style={{ marginBottom: 20 }}>
        <div className="card">
          <div className="breadcrumb">Status</div>
          <span className={`pill ${run.status === 'COMPLETED' ? 'pill--ok' : run.status === 'FAILED' ? 'pill--danger' : 'pill--warn'}`}>
            {run.status}
          </span>
        </div>
        <div className="card">
          <div className="breadcrumb">Progress</div>
          <div className="tabular" style={{ fontSize: 22 }}>{pct}% ({counts.completed}/{counts.total})</div>
        </div>
        <div className="card">
          <div className="breadcrumb">Stage</div>
          <div className="tabular" style={{ fontSize: 13 }}>{run.progress_stage}</div>
        </div>
        <div className="card">
          <div className="breadcrumb">Failed / Queued</div>
          <div className="tabular" style={{ fontSize: 22 }}>{counts.failed} / {counts.queued}</div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 20 }}>
        <div className="breadcrumb" style={{ marginBottom: 10 }}>Execution Pipeline</div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          {[
            ['validating_dataset', '1. Dataset & PII'],
            ['creating_split_plan', '2. Sealed Split'],
            ['generating', '3. Synthetic Generation'],
            ['fitting_classifier', '4. Downstream Models'],
            ['final_evaluation', '5. Frozen Final Test'],
            ['completed', '6. Completed'],
          ].map(([stageKey, label]) => {
            const cur = String(run.progress_stage || '');
            const isDone = run.status === 'COMPLETED' || (stageKey === 'validating_dataset' && cur !== 'queued') || (stageKey === 'creating_split_plan' && !['queued', 'validating_dataset'].includes(cur));
            const isActive = run.status === 'RUNNING' && cur.includes(stageKey.split('_')[0]);
            return (
              <span
                key={stageKey}
                className={`pill ${isDone ? 'pill--solid-ok' : isActive ? 'pill--info' : ''}`}
                style={{ fontSize: 12 }}
              >
                {isDone ? '✓ ' : isActive ? '◉ ' : '○ '}
                {label}
              </span>
            );
          })}
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2 style={{ fontSize: 15, margin: '0 0 12px' }}>Structured execution log (persisted)</h2>
          <div className="log-box">
            {events.map((e) => `[${e.timestamp}] [${e.level}] [${e.stage}] ${e.message_safe}`).join('\n') || 'Waiting for worker events...'}
          </div>
        </div>

        <div className="card">
          <h2 style={{ fontSize: 15, margin: '0 0 12px' }}>Job matrix ({jobs.length} jobs)</h2>
          <div className="table-wrap" style={{ maxHeight: 280 }}>
            <table>
              <thead><tr><th>Scarcity</th><th>Rep</th><th>Generator</th><th>Classifier</th><th>Status</th></tr></thead>
              <tbody>
                {jobs.map((j) => (
                  <tr key={j.id}>
                    <td className="tabular">{Math.round(j.scarcity_level * 100)}%</td>
                    <td className="tabular">{j.repetition_index}</td>
                    <td>{j.generator_name || 'real_only'}</td>
                    <td>{j.classifier_name}</td>
                    <td>
                      <span className={`pill ${j.status === 'COMPLETED' ? 'pill--ok' : j.status === 'FAILED' ? 'pill--danger' : ''}`}>
                        {j.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
