import { BestDataShowcasePage } from './BestDataShowcasePage';
import { DatasetsPage } from './DatasetsPage';
import { ExecutionPage } from './ExecutionPage';
import { ExperimentsListPage, ExperimentWizardPage } from './ExperimentWizardPage';
import { ExportsPage } from './ExportsPage';
import { HypothesisExplorer } from './HypothesisExplorer';
import { OverviewPage } from './OverviewPage';
import { ReportsPage, SettingsPage } from './ReportsAndSettingsPages';
import { ResultsLabPage } from './ResultsLabPage';
import type { ThemeMode } from '../lib/types';

export function ArtifactWorkspace({
  artifact,
  theme,
  onSetTheme,
  onSelectArtifact,
  onAskAgent,
}: {
  artifact: any;
  theme: ThemeMode;
  onSetTheme: (t: ThemeMode) => void;
  onSelectArtifact: (art: any) => void;
  onAskAgent?: (prompt: string) => void;
}) {
  const quickLinks = [
    ['Dataset', 'workspace_datasets'],
    ['Setup', 'workspace_experiments'],
    ['Reports', 'workspace_reports'],
    ['Hypotheses', 'workspace_hypotheses'],
    ['Settings', 'workspace_settings'],
  ] as const;

  const renderQuickBar = () => (
    <div className="wb-art-bar" aria-label="Workspace quick switch">
      {quickLinks.map(([label, type]) => (
        <button
          key={type}
          type="button"
          className="wb-art-pill"
          data-active={artifact?.type === type}
          onClick={() => onSelectArtifact({ type, title: label })}
        >
          {label}
        </button>
      ))}
    </div>
  );

  if (!artifact) {
    return (
      <div>
        {renderQuickBar()}
        <div className="card">
          <div className="breadcrumb">Artifact Workspace</div>
          <h3 style={{ margin: '0 0 8px', fontSize: 16 }}>No artifact selected</h3>
          <p style={{ margin: 0, fontSize: 13.5, color: 'var(--muted)', lineHeight: 1.55 }}>
            Upload a dataset, ask a research question, or use the quick tabs above to inspect
            datasets, experiments, scarcity curves, fidelity, privacy diagnostics, or reports.
          </p>
        </div>
      </div>
    );
  }

  function handleSubNav(hash: string) {
    const clean = hash.replace(/^#/, '');
    const [path, queryStr] = clean.split('?');
    const params = new URLSearchParams(queryStr || '');
    if (path.startsWith('/app/datasets/')) {
      const dsId = path.split('/')[3];
      onSelectArtifact({ type: 'workspace_datasets', datasetId: dsId });
    } else if (path === '/app/datasets') {
      onSelectArtifact({ type: 'workspace_datasets' });
    } else if (path === '/app/experiments/new') {
      const m = params.get('mode') === 'standalone' ? 'standalone' : 'augmentation';
      onSelectArtifact({
        type: 'workspace_experiment_new',
        versionId: params.get('version') || undefined,
        mode: m,
      });
    } else if (path === '/app/experiments') {
      onSelectArtifact({ type: 'workspace_experiments' });
    } else if (path.startsWith('/app/runs/')) {
      onSelectArtifact({ type: 'execution_monitor', run_id: path.split('/')[3] });
    } else if (path.startsWith('/app/best-data/')) {
      onSelectArtifact({ type: 'best_data_showcase', run_id: path.split('/')[3], title: 'Best Generated Data' });
    } else if (path.startsWith('/app/results/')) {
      onSelectArtifact({ type: 'scarcity_curve', run_id: path.split('/')[3] });
    } else if (path === '/app/reports') {
      onSelectArtifact({ type: 'workspace_reports' });
    }
  }

  const tabMap: Record<string, 'utility' | 'fidelity' | 'privacy' | 'explainability' | 'explorer'> = {
    scarcity_curve: 'utility',
    generator_comparison: 'utility',
    fidelity_analysis: 'fidelity',
    privacy_diagnostics: 'privacy',
    shap_analysis: 'explainability',
    synthetic_explorer: 'explorer',
  };

  const renderContent = () => {
    switch (artifact.type) {
      case 'workspace_overview':
        return <OverviewPage onNavigate={handleSubNav} />;

      case 'workspace_exports':
        return <ExportsPage onNavigate={handleSubNav} />;

      case 'dataset_profile':
      case 'workspace_datasets':
        return <DatasetsPage datasetId={artifact.dataset_id || artifact.datasetId} onNavigate={handleSubNav} />;

      case 'workspace_experiments':
        return <ExperimentsListPage onNavigate={handleSubNav} />;

      case 'workspace_experiment_new':
        return (
          <ExperimentWizardPage
            initialVersionId={artifact.versionId}
            initialMode={artifact.mode || 'augmentation'}
            onNavigate={handleSubNav}
          />
        );

      case 'execution_monitor':
        return <ExecutionPage runId={artifact.run_id} onNavigate={handleSubNav} />;

      case 'best_data_showcase':
        return <BestDataShowcasePage runId={artifact.run_id} onNavigate={handleSubNav} />;

      case 'scarcity_curve':
      case 'generator_comparison':
      case 'fidelity_analysis':
      case 'privacy_diagnostics':
      case 'shap_analysis':
      case 'synthetic_explorer':
        return (
          <ResultsLabPage
            runId={artifact.run_id}
            theme={theme}
            initialTab={tabMap[artifact.type] || 'utility'}
            onNavigate={handleSubNav}
            onAskAgent={onAskAgent}
          />
        );

      case 'research_report':
        return (
          <div className="card">
            <div className="breadcrumb">Research Report</div>
            <h3 style={{ margin: '0 0 8px', fontSize: 17 }}>{artifact.title}</h3>
            <p style={{ fontSize: 13.5, color: 'var(--muted)', marginBottom: 14 }}>
              Reproducible 15-section HTML report generated from persisted experiment records.
            </p>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <a className="btn btn--primary" href={artifact.download_url} target="_blank" rel="noreferrer">
                Open / Print PDF ↗
              </a>
              <button type="button" className="btn btn--outline" onClick={() => onSelectArtifact({ type: 'scarcity_curve', run_id: artifact.run_id })}>
                Open Results Lab
              </button>
            </div>
          </div>
        );

      case 'protocol':
        return (
          <div className="card">
            <div className="breadcrumb">Evaluation Protocol</div>
            <h3 style={{ margin: '0 0 10px', fontSize: 16 }}>{artifact.experiment?.name}</h3>
            <ul style={{ fontSize: 13.5, lineHeight: 1.65, paddingLeft: 18 }}>
              <li><strong>Final Test Isolation:</strong> 20% of records are sealed upfront and never used for imputation, scaling, encoding, or generator fitting.</li>
              <li><strong>Development Folds:</strong> Within the 80% development pool, repeated stratified 80/20 train/validation splits are created per repetition.</li>
              <li><strong>Baselines:</strong> Real-only classifiers are trained on the exact same scarcity subset and evaluated on the exact same validation fold as augmented models.</li>
              <li><strong>Privacy Disclaimer:</strong> Exact-match and DCR checks are empirical diagnostics, not formal differential privacy guarantees.</li>
            </ul>
          </div>
        );

      case 'workspace_reports':
        return <ReportsPage onNavigate={handleSubNav} />;

      case 'workspace_hypotheses':
        return (
          <HypothesisExplorer
            onOpenRun={(rid) => onSelectArtifact({ type: 'scarcity_curve', run_id: rid, title: `Results: ${rid}` })}
          />
        );

      case 'workspace_settings':
        return <SettingsPage theme={theme} onSetTheme={onSetTheme} />;

      default:
        return <div className="card">Artifact: {artifact.type}</div>;
    }
  };

  return (
    <div>
      {renderContent()}
    </div>
  );
}
