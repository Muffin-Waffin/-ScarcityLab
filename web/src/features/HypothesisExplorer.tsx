import { useEffect, useState } from 'react';
import { api } from '../lib/api';

interface HypothesisDef {
  id: string;
  title: string;
  statement: string;
  independentVar: string;
  outcomeVar: string;
}

const HYPOTHESES: HypothesisDef[] = [
  {
    id: 'H1',
    title: 'Scarcity Regime Advantage',
    statement:
      'Synthetic augmentation provides greater predictive utility when real training data is severely limited (10%–25%) than when real data is abundant (75%).',
    independentVar: 'Real training-data availability (10%, 25%, 50%, 75%)',
    outcomeVar: 'F1 delta vs. matched real-only baseline',
  },
  {
    id: 'H2',
    title: 'Fidelity–Utility Divergence',
    statement:
      'Higher univariate statistical fidelity (lower KS / Wasserstein distance) does not automatically guarantee higher downstream predictive utility.',
    independentVar: 'Generator statistical fidelity vs. downstream F1 delta',
    outcomeVar: 'Rank agreement between fidelity metrics and F1 gain',
  },
  {
    id: 'H3',
    title: 'Over-Augmentation Degradation',
    statement:
      'Excessive synthetic augmentation when real data is already sufficient can degrade downstream predictive performance.',
    independentVar: 'High scarcity (75%) and synthetic-to-real ratio (2.0x)',
    outcomeVar: 'Negative F1 delta relative to real-only baseline',
  },
  {
    id: 'H4',
    title: 'Classifier & Generator Interaction',
    statement:
      'Different generation strategies (Gaussian Copula, CTGAN, TVAE) and SMOTE (conventional oversampling baseline) behave differently across LR, RF, and XGBoost.',
    independentVar: 'Generator × Classifier pairing',
    outcomeVar: 'Mean F1 and 95% CI across repeated seeds',
  },
];

export function HypothesisExplorer({
  onOpenRun,
}: {
  onOpenRun: (runId: string) => void;
}) {
  const [runs, setRuns] = useState<any[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>('');
  const [runResults, setRunResults] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .overview()
      .then((ov) => {
        const completed = (ov.recent_runs || []).filter((r: any) => r.status === 'COMPLETED');
        setRuns(completed);
        if (completed.length > 0) setSelectedRunId(completed[0].id);
      })
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!selectedRunId) return;
    api.getRunResults(selectedRunId).then(setRunResults).catch(() => setRunResults(null));
  }, [selectedRunId]);

  function evaluateHypothesis(hId: string): { status: string; pill: string; evidence: string } {
    if (!runResults?.recommendation?.all_strategies?.length) {
      return {
        status: 'Requires experimental evidence',
        pill: 'pill--warn',
        evidence: 'Run a completed scarcity experiment to evaluate this hypothesis against stored metrics.',
      };
    }

    const strats = runResults.recommendation.all_strategies as any[];
    if (hId === 'H1') {
      const low = strats.filter((s) => Number(s.scarcity_level) <= 0.25);
      const high = strats.filter((s) => Number(s.scarcity_level) >= 0.75);
      const bestLow = low.length ? Math.max(...low.map((s) => Number(s.delta_mean))) : null;
      const bestHigh = high.length ? Math.max(...high.map((s) => Number(s.delta_mean))) : null;
      if (bestLow === null || bestHigh === null) {
        return {
          status: 'Inconclusive (missing 10–25% or 75% folds)',
          pill: 'pill--warn',
          evidence: 'Run includes only partial scarcity levels; test both <=25% and >=75% to compare regimes.',
        };
      }
      const supported = bestLow > bestHigh;
      return {
        status: supported ? 'Supported by run evidence' : 'Not supported in this run',
        pill: supported ? 'pill--ok' : 'pill--danger',
        evidence: `Peak F1 delta at <=25% scarcity: ${bestLow >= 0 ? '+' : ''}${bestLow.toFixed(4)} vs. at >=75% scarcity: ${bestHigh >= 0 ? '+' : ''}${bestHigh.toFixed(4)} (run ${selectedRunId}).`,
      };
    }

    if (hId === 'H3') {
      const negHigh = strats.filter((s) => Number(s.scarcity_level) >= 0.5 && Number(s.delta_mean) < 0);
      if (negHigh.length > 0) {
        const worst = negHigh.reduce((a, b) => (a.delta_mean < b.delta_mean ? a : b));
        return {
          status: 'Observed in run',
          pill: 'pill--ok',
          evidence: `Degradation observed: ${worst.generator} (${worst.classifier}) at ${Math.round(worst.scarcity_level * 100)}% scarcity yielded ${Number(worst.delta_mean).toFixed(4)} F1 delta.`,
        };
      }
      return {
        status: 'Not observed in this run',
        pill: 'pill--info',
        evidence: 'No negative F1 delta observed at >=50% scarcity in this run.',
      };
    }

    if (hId === 'H4') {
      const gens = new Set(strats.map((s) => s.generator));
      const clfs = new Set(strats.map((s) => s.classifier));
      const best = strats.reduce((a, b) => (a.delta_mean > b.delta_mean ? a : b));
      return {
        status: gens.size > 1 && clfs.size > 1 ? 'Evaluated across pairings' : 'Partial coverage',
        pill: gens.size > 1 && clfs.size > 1 ? 'pill--ok' : 'pill--warn',
        evidence: `Observed ${gens.size} method(s) × ${clfs.size} classifier(s). Top delta: ${best.generator} + ${best.classifier} (${best.delta_mean >= 0 ? '+' : ''}${Number(best.delta_mean).toFixed(4)} F1).`,
      };
    }

    // H2
    const fidCount = (runResults.diagnostics || []).filter((d: any) => d.dimension === 'fidelity').length;
    return {
      status: fidCount > 0 ? 'Inspect Fidelity vs Utility' : 'Requires fidelity diagnostics',
      pill: fidCount > 0 ? 'pill--info' : 'pill--warn',
      evidence:
        fidCount > 0
          ? `${fidCount} fidelity diagnostic records available in run ${selectedRunId}. Compare KS/Wasserstein rankings against Utility F1 deltas.`
          : 'No fidelity diagnostics stored for this run.',
    };
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Research Notebook / Hypotheses</p>
          <h1 className="page-title">Research Hypothesis Explorer</h1>
        </div>
        {runs.length > 0 && (
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <select
              className="input"
              aria-label="Select completed run"
              value={selectedRunId}
              onChange={(e) => setSelectedRunId(e.target.value)}
            >
              {runs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.experiment_name || r.id} {r.is_demo ? '(Benchmark)' : ''}
                </option>
              ))}
            </select>
            <button type="button" className="btn btn--outline" onClick={() => onOpenRun(selectedRunId)}>
              Open Results →
            </button>
          </div>
        )}
      </div>

      {loading ? (
        <div className="card">Loading persisted experiment evidence...</div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {HYPOTHESES.map((h) => {
            const ev = evaluateHypothesis(h.id);
            return (
              <div key={h.id} className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                  <span className="breadcrumb" style={{ color: 'var(--accent)', margin: 0 }}>
                    HYPOTHESIS {h.id} · {h.title}
                  </span>
                  <span className={`pill ${ev.pill}`}>{ev.status}</span>
                </div>
                <p style={{ margin: '0 0 10px', fontSize: 13.5, fontWeight: 500, lineHeight: 1.5 }}>{h.statement}</p>
                <div style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 8 }}>
                  <strong>Manipulated:</strong> {h.independentVar} · <strong>Measured:</strong> {h.outcomeVar}
                </div>
                <div style={{ padding: '8px 10px', background: 'var(--bg)', border: '1px solid var(--border)', borderRadius: 4, fontSize: 12.5 }}>
                  <strong>Stored Evidence:</strong> {ev.evidence}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
