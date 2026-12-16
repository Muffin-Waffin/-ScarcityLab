import { useEffect, useState } from 'react';
import { api } from '../lib/api';
import type { ThemeMode } from '../lib/types';

interface LandingPageProps {
  theme: ThemeMode;
  onToggleTheme: () => void;
  onEnterWorkbench: (options?: { prompt?: string; openBenchmarkRunId?: string }) => void;
}

const QUICK_QUESTIONS = [
  {
    tag: 'DATASET AUDIT',
    prompt: 'Analyse my dataset and identify potential data-quality issues.',
    desc: 'Profile columns, detect class imbalance, outliers, and PII before modelling.',
  },
  {
    tag: 'EXPERIMENT DESIGN',
    prompt: 'Compare Gaussian Copula, CTGAN, TVAE and SMOTE.',
    desc: 'Generate an interactive scarcity protocol across 10%–75% real training folds.',
  },
];

export function LandingPage({ theme, onToggleTheme, onEnterWorkbench }: LandingPageProps) {
  const [demoRunId, setDemoRunId] = useState<string | null>(null);
  const [runCount, setRunCount] = useState<number | null>(null);

  useEffect(() => {
    api
      .overview()
      .then((d) => {
        const runs = d.recent_runs || [];
        setRunCount(runs.length);
        const demo = runs.find((r: any) => r.is_demo);
        if (demo) setDemoRunId(demo.id);
      })
      .catch(() => {});
  }, []);

  return (
    <div className="lp-root">
      {/* Top Navigation */}
      <header className="lp-nav">
        <div className="lp-wrap lp-nav__inner">
          <a href="#top" className="lp-brand">
            <span className="wb-brand__dot" />
            <span>ScarcityLab</span>
            <span className="lp-badge">2.0</span>
          </a>

          <nav className="lp-nav__links" aria-label="Landing navigation">
            <a href="#protocol">Protocol</a>
            <a href="#dimensions">Evaluations</a>
            <a href="#prompts">Workflows</a>
          </nav>

          <div className="lp-nav__actions">
            <button
              type="button"
              className="btn btn--outline"
              style={{ height: 32, fontSize: 12.5 }}
              onClick={onToggleTheme}
            >
              {theme === 'light' ? 'Dark' : 'Light'}
            </button>
            <button
              type="button"
              className="btn btn--primary"
              style={{ height: 32, fontSize: 12.5 }}
              onClick={() => onEnterWorkbench()}
            >
              Open Workbench →
            </button>
          </div>
        </div>
      </header>

      <main id="top">
        {/* Hero Section */}
        <section className="lp-hero">
          <div className="lp-wrap lp-hero__grid">
            <div className="lp-hero__copy">
              <p className="breadcrumb" style={{ color: 'var(--accent)' }}>
                CONVERSATIONAL SYNTHETIC DATA RESEARCH WORKBENCH
              </p>
              <h1 className="lp-h1">
                Don&apos;t just generate data.{' '}
                <span className="lp-h1__serif">Question it.</span>
              </h1>
              <p className="lp-lead">
                An agentic synthetic tabular data workbench with two modes: <strong>Augmentation Lab</strong>{' '}
                (improve model performance under limited training data) and <strong>Standalone Studio</strong>{' '}
                (generate complete independent synthetic datasets of exact requested size)—without leaking your test set or fabricating evidence.
              </p>

              <div className="lp-hero__cta">
                <button
                  type="button"
                  className="btn btn--primary"
                  style={{ height: 40, padding: '0 18px', fontSize: 14 }}
                  onClick={() => onEnterWorkbench()}
                >
                  Launch Research Workbench →
                </button>
                <button
                  type="button"
                  className="btn btn--outline"
                  style={{ height: 40, padding: '0 16px', fontSize: 14 }}
                  onClick={() =>
                    onEnterWorkbench(demoRunId ? { openBenchmarkRunId: demoRunId } : undefined)
                  }
                >
                  Explore credit_g Benchmark
                </button>
              </div>

              <div className="lp-stats-row">
                <div>
                  <div className="tabular lp-stat-val">+0.1079</div>
                  <div className="lp-stat-lbl">Peak F1 gain at 10% data</div>
                </div>
                <div>
                  <div className="tabular lp-stat-val">4</div>
                  <div className="lp-stat-lbl">Generators benchmarked</div>
                </div>
                <div>
                  <div className="tabular lp-stat-val">{runCount ?? 1}</div>
                  <div className="lp-stat-lbl">Persisted workspace runs</div>
                </div>
              </div>
            </div>

            {/* Interactive Workbench Preview Frame */}
            <div className="lp-preview">
              <div className="lp-preview__bar">
                <div className="lp-preview__dots" aria-hidden="true">
                  <span />
                  <span />
                  <span />
                </div>
                <span className="tabular" style={{ fontSize: 11, color: 'var(--muted)' }}>
                  scarcitylab — conversational research session
                </span>
                <span className="pill pill--ok" style={{ fontSize: 10 }}>
                  SEALED TEST SET
                </span>
              </div>

              <div className="lp-preview__body">
                <div className="lp-preview__msg lp-preview__msg--user">
                  Compare Gaussian Copula and CTGAN at 10%, 25%, and 50% of my training data.
                </div>
                <div className="lp-preview__msg lp-preview__msg--agent">
                  <div className="lp-preview__agent-head">
                    <span className="wb-brand__dot" />
                    <span>Research Orchestrator · Tool Call: propose_experiment</span>
                  </div>
                  <p style={{ margin: '6px 0 10px', fontSize: 12.5, lineHeight: 1.5 }}>
                    Proposed a leak-free scarcity protocol on <code>credit_g</code> (target:{' '}
                    <code>class</code>) across LR, Random Forest, and XGBoost.
                  </p>
                  <div className="lp-preview__chart">
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        fontSize: 11,
                        marginBottom: 6,
                      }}
                    >
                      <span style={{ fontWeight: 600 }}>Data Scarcity Curve (Macro F1)</span>
                      <span className="tabular" style={{ color: 'var(--accent)' }}>
                        10% → 75% real fold
                      </span>
                    </div>
                    <svg viewBox="0 0 320 110" width="100%" height="96" aria-hidden="true">
                      <line x1="28" y1="90" x2="306" y2="90" stroke="var(--border-strong)" strokeWidth="1" />
                      <line x1="28" y1="14" x2="28" y2="90" stroke="var(--border-strong)" strokeWidth="1" />
                      {/* Real-only baseline */}
                      <polyline
                        fill="none"
                        stroke="var(--muted)"
                        strokeWidth="2"
                        strokeDasharray="4 3"
                        points="40,74 125,58 210,42 295,28"
                      />
                      {/* Gaussian Copula */}
                      <polyline
                        fill="none"
                        stroke="var(--accent)"
                        strokeWidth="2.5"
                        points="40,56 125,46 210,36 295,33"
                      />
                      {/* CTGAN */}
                      <polyline
                        fill="none"
                        stroke="#e69f00"
                        strokeWidth="2"
                        points="40,65 125,55 210,49 295,43"
                      />
                      <circle cx="40" cy="56" r="3.5" fill="var(--accent)" />
                      <circle cx="125" cy="46" r="3.5" fill="var(--accent)" />
                      <circle cx="210" cy="36" r="3.5" fill="var(--accent)" />
                      <circle cx="295" cy="33" r="3.5" fill="var(--accent)" />
                    </svg>
                    <div className="lp-preview__legend">
                      <span>
                        <i style={{ background: 'var(--accent)' }} /> Gaussian Copula
                      </span>
                      <span>
                        <i style={{ background: '#e69f00' }} /> CTGAN
                      </span>
                      <span>
                        <i style={{ background: 'var(--muted)' }} /> Real-only baseline
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Dark Band: Leak-Free Evaluation Protocol */}
        <section id="protocol" className="lp-band-dark">
          <div className="lp-wrap">
            <p className="breadcrumb" style={{ color: '#80d9b3' }}>
              SCIENTIFIC INTEGRITY BY DESIGN
            </p>
            <h2 className="lp-h2" style={{ color: '#f4f5f2' }}>
              The test split is sealed before any synthesizer sees a row.
            </h2>
            <p className="lp-sub-serif">
              Every experiment enforces strict train/test isolation, deterministic seed tracking,
              and independent fidelity &amp; privacy diagnostics.
            </p>

            <div className="lp-steps-grid">
              {[
                {
                  num: '01',
                  title: 'Seal Test Split',
                  body: '20% stratified holdout is locked away immediately. Generators never touch test records.',
                },
                {
                  num: '02',
                  title: 'Simulate Scarcity',
                  body: 'Subsample development data at 10%, 25%, 50%, and 75% across repeated random seeds.',
                },
                {
                  num: '03',
                  title: 'Synthesize & Augment',
                  body: 'Fit Gaussian Copula, CTGAN, TVAE, and SMOTE strictly on the scarce training fold.',
                },
                {
                  num: '04',
                  title: 'Audit Three Dimensions',
                  body: 'Measure predictive utility, statistical fidelity, and nearest-neighbour memorisation.',
                },
              ].map((step) => (
                <div key={step.num} className="lp-step-card">
                  <div className="tabular lp-step-num">{step.num}</div>
                  <h3>{step.title}</h3>
                  <p>{step.body}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Three Dimensions */}
        <section id="dimensions" className="lp-section">
          <div className="lp-wrap">
            <p className="breadcrumb">EVALUATION FRAMEWORK</p>
            <h2 className="lp-h2">Three separate dimensions—never one misleading score.</h2>

            <div className="lp-dim-grid">
              <div className="card">
                <div className="breadcrumb" style={{ color: 'var(--accent)' }}>
                  01 · PREDICTIVE UTILITY
                </div>
                <h3 className="lp-card-h3">Does it actually improve downstream F1?</h3>
                <p className="lp-card-p">
                  Train Logistic Regression, Random Forest, and XGBoost on real-only vs. augmented
                  splits. &ldquo;Do not augment&rdquo; is treated as a valid, evidence-backed
                  outcome when synthetic data degrades performance.
                </p>
              </div>
              <div className="card">
                <div className="breadcrumb" style={{ color: 'var(--info)' }}>
                  02 · STATISTICAL FIDELITY
                </div>
                <h3 className="lp-card-h3">Do feature distributions and correlations hold?</h3>
                <p className="lp-card-p">
                  Inspect Kolmogorov-Smirnov statistics, Wasserstein distance, Total Variation
                  Distance, Jensen-Shannon divergence, and correlation matrix MAE per feature.
                </p>
              </div>
              <div className="card">
                <div className="breadcrumb" style={{ color: 'var(--warning)' }}>
                  03 · PRIVACY DIAGNOSTICS
                </div>
                <h3 className="lp-card-h3">Are synthetic records memorising training rows?</h3>
                <p className="lp-card-p">
                  Audit exact training match rates and nearest-neighbour Distance-to-Closest-Record
                  (DCR) with explicit empirical limitations rather than false privacy guarantees.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* Conversational Entry Prompts */}
        <section id="prompts" className="lp-section lp-section--alt">
          <div className="lp-wrap">
            <div className="lp-prompts-head">
              <div>
                <p className="breadcrumb">START IN ONE CLICK</p>
                <h2 className="lp-h2" style={{ marginBottom: 0 }}>
                  Ask a research question to enter the workbench.
                </h2>
              </div>
              <button
                type="button"
                className="btn btn--primary"
                onClick={() => onEnterWorkbench()}
              >
                Open Empty Session →
              </button>
            </div>

            <div className="grid-2" style={{ marginTop: 22 }}>
              {QUICK_QUESTIONS.map((q) => (
                <button
                  key={q.tag}
                  type="button"
                  className="lp-prompt-btn"
                  onClick={() => onEnterWorkbench({ prompt: q.prompt })}
                >
                  <span className="breadcrumb" style={{ color: 'var(--accent)' }}>
                    {q.tag}
                  </span>
                  <div className="lp-prompt-btn__title">{q.prompt}</div>
                  <div className="lp-prompt-btn__desc">{q.desc}</div>
                </button>
              ))}
            </div>
          </div>
        </section>
      </main>

      <footer className="lp-footer">
        <div className="lp-wrap lp-footer__inner">
          <span>ScarcityLab 2.0 — Conversational Synthetic Data Research Workbench</span>
          <span>&ldquo;Don&apos;t just generate data. Question it.&rdquo;</span>
        </div>
      </footer>
    </div>
  );
}
