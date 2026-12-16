"""Reproducible 15-section HTML report generator (Section 4.9 of guideline.md)."""

import html
import json
from pathlib import Path
from typing import Any

from backend.persistence.repository import Repository, utc_now
from backend.services.recommendation_service import evaluate_recommendations
from src.config import ExperimentConfig


class ReportService:
    """Builds and persists printable HTML evaluation reports."""

    def __init__(self, repo: Repository, config: ExperimentConfig | None = None) -> None:
        self.repo = repo
        self.config = config or ExperimentConfig()
        self.reports_dir = self.config.results_dir / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate_html_report(self, run_id: str) -> dict[str, Any]:
        run = self.repo.get_run(run_id)
        if not run:
            raise ValueError(f"Run '{run_id}' not found.")
        exp = self.repo.get_experiment(run["experiment_id"])
        if not exp:
            raise ValueError("Experiment not found.")
        version = self.repo.get_dataset_version(exp["dataset_version_id"])
        jobs = self.repo.list_run_jobs(run_id)
        metrics = self.repo.list_metric_results(run_id)
        diagnostics = self.repo.list_diagnostic_results(run_id)

        cfg = exp["configuration"]
        primary_metric = cfg.get("primary_metric", "f1")
        rec = evaluate_recommendations(run, jobs, metrics, diagnostics, primary_metric=primary_metric)

        # Build strategy table rows
        strat_rows = ""
        for s in rec["all_strategies"]:
            ci_str = (
                f"[{s['ci_low']:+.4f}, {s['ci_high']:+.4f}]"
                if s["ci_low"] is not None
                else "n=1 (single run)"
            )
            strat_rows += (
                f"<tr>"
                f"<td>{int(round(s['scarcity_level']*100))}%</td>"
                f"<td>{html.escape(s['classifier'])}</td>"
                f"<td>{html.escape(s['generator'])}</td>"
                f"<td>{s['synthetic_ratio']}x</td>"
                f"<td>{s['baseline_mean']:.4f}</td>"
                f"<td>{s['augmented_mean']:.4f}</td>"
                f"<td>{s['delta_mean']:+.4f}</td>"
                f"<td>{ci_str}</td>"
                f"<td>{s['n_runs']}</td>"
                f"</tr>"
            )

        # Fidelity & Privacy rows
        fid_rows = ""
        priv_rows = ""
        job_map = {j["id"]: j for j in jobs}
        for d in diagnostics:
            j = job_map.get(d["run_job_id"], {})
            val = d["value"]
            if d["dimension"] == "fidelity" and isinstance(val, dict):
                fid_rows += (
                    f"<tr><td>{int(round(float(j.get('scarcity_level', 0))*100))}%</td>"
                    f"<td>{html.escape(str(j.get('generator_name')))}</td>"
                    f"<td>{val.get('mean_ks_stat', 0):.4f}</td>"
                    f"<td>{val.get('mean_norm_wasserstein', 0):.4f}</td>"
                    f"<td>{val.get('corr_matrix_mae', 0):.4f}</td></tr>"
                )
            elif d["dimension"] == "privacy" and isinstance(val, dict):
                priv_rows += (
                    f"<tr><td>{int(round(float(j.get('scarcity_level', 0))*100))}%</td>"
                    f"<td>{html.escape(str(j.get('generator_name')))}</td>"
                    f"<td>{val.get('invalid_record_rate', 0):.4f}</td>"
                    f"<td>{val.get('exact_real_match_rate', 0):.4f}</td>"
                    f"<td>{val.get('dcr_train_to_test_ratio', 0):.4f}</td></tr>"
                )

        demo_banner = (
            "<div class='banner'>SAMPLE EXPERIMENT (PRECOMPUTED BENCHMARK)</div>"
            if run["is_demo"]
            else ""
        )
        sw_json = html.escape(json.dumps(run["software_versions"], indent=2))
        pii_actions = html.escape(json.dumps(version.get("pii_actions", {}) if version else {}, indent=2))
        now = utc_now()

        doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ScarcityLab Report — {html.escape(exp['name'])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 40px auto; max-width: 980px; color: #17212B; line-height: 1.55; }}
  h1, h2 {{ color: #17212B; border-bottom: 1px solid #DFE5E1; padding-bottom: 6px; }}
  .meta {{ color: #697780; font-size: 13px; margin-bottom: 20px; }}
  .banner {{ background: #FFF8E1; border: 1px solid #D18A00; padding: 10px 14px; font-weight: 600; margin-bottom: 18px; }}
  .card {{ background: #F4F5F1; border: 1px solid #DFE5E1; padding: 14px 18px; margin: 14px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #DFE5E1; padding: 7px 9px; text-align: left; }}
  th {{ background: #F4F5F1; }}
  pre {{ background: #F4F5F1; padding: 10px; font-size: 12px; overflow-x: auto; }}
</style>
</head>
<body>
  {demo_banner}
  <h1>1. ScarcityLab Evaluation Report: {html.escape(exp['name'])}</h1>
  <div class="meta">
    Run ID: <code>{html.escape(run_id)}</code> · Experiment ID: <code>{html.escape(exp['id'])}</code> ·
    Dataset: <strong>{html.escape(exp['dataset_name'])}</strong> (v{exp['dataset_version_number']}) ·
    Generated: {now}
  </div>

  <h2>2. Executive Summary &amp; Research Question</h2>
  <div class="card">
    <p><strong>Central Question:</strong> Given the available labelled training data, does synthetic augmentation improve binary classification of <code>{html.escape(exp['target_column'])}</code> (positive class: <code>{html.escape(exp['positive_class'])}</code>), and what are the fidelity and privacy trade-offs?</p>
    <p><strong>Conclusion:</strong> {html.escape(rec['conclusion_narrative'])}</p>
  </div>

  <h2>3. Dataset Profile &amp; Version</h2>
  <p>Version ID: <code>{html.escape(exp['dataset_version_id'])}</code> · Rows: {version['row_count'] if version else '?'} · Columns: {version['column_count'] if version else '?'} · SHA-256: <code>{version['sha256'][:16] if version else '?'}...</code></p>

  <h2>4. Preprocessing &amp; Split Methodology</h2>
  <p>{html.escape(run['protocol'].get('split_protocol', ''))}</p>
  <p><strong>PII Actions Applied Before Synthesis:</strong></p>
  <pre>{pii_actions}</pre>

  <h2>5. Scarcity Simulation Design</h2>
  <p>Scarcity levels (fraction of development training fold): {html.escape(str(cfg.get('scarcity_levels')))} · Synthetic-to-real ratios: {html.escape(str(cfg.get('synthetic_ratios')))} · Balancing mode: <code>{html.escape(str(cfg.get('balancing_mode', 'preserve')))}</code></p>

  <h2>6. Generator Methods &amp; Configuration</h2>
  <p>Generators: {html.escape(str(cfg.get('generators')))} · Epochs (CTGAN/TVAE): {cfg.get('epochs', 50)}</p>

  <h2>7. Classifiers &amp; Threshold Policy</h2>
  <p>Classifiers: {html.escape(str(cfg.get('classifiers')))} · Primary Metric: <strong>{html.escape(primary_metric.upper())}</strong> · Threshold Policy: <code>{html.escape(str(cfg.get('threshold_policy', 'fixed_0.5')))}</code></p>

  <h2>8. Repetitions, Seeds &amp; Software Versions</h2>
  <p>Master Seed: <code>{run['master_seed']}</code> · Repetitions: {cfg.get('repetitions', 1)}</p>
  <pre>{sw_json}</pre>

  <h2>9. Predictive Utility Results &amp; Uncertainty (Validation Split)</h2>
  <table>
    <thead><tr><th>Scarcity</th><th>Classifier</th><th>Generator</th><th>Ratio</th><th>Real-Only Mean</th><th>Augmented Mean</th><th>Delta</th><th>95% CI</th><th>Runs</th></tr></thead>
    <tbody>{strat_rows or '<tr><td colspan="9">No completed strategy rows.</td></tr>'}</tbody>
  </table>

  <h2>10. Statistical Fidelity Results</h2>
  <table>
    <thead><tr><th>Scarcity</th><th>Generator</th><th>Mean KS (↓)</th><th>Norm Wasserstein (↓)</th><th>Corr Matrix MAE (↓)</th></tr></thead>
    <tbody>{fid_rows or '<tr><td colspan="5">No fidelity rows recorded.</td></tr>'}</tbody>
  </table>

  <h2>11. Data-Quality &amp; 12. Privacy-Risk Diagnostics</h2>
  <p><strong>Quality Status:</strong> {html.escape(rec['quality_fidelity_status'])} · <strong>Privacy-Risk Status:</strong> {html.escape(rec['privacy_risk_status'])}</p>
  <p><em>Limitation: Empirical exact-match and DCR checks do not provide formal differential privacy or anonymity guarantees.</em></p>
  <table>
    <thead><tr><th>Scarcity</th><th>Generator</th><th>Invalid Rate</th><th>Exact Match Rate</th><th>DCR Ratio</th></tr></thead>
    <tbody>{priv_rows or '<tr><td colspan="5">No privacy rows recorded.</td></tr>'}</tbody>
  </table>

  <h2>13. Explainability Findings</h2>
  <p>SHAP global feature attribution values are persisted per run in the Results Lab Explainability tab. Feature importance similarity does not prove causality, fairness, or privacy.</p>

  <h2>14. Recommendation &amp; Evidence</h2>
  <div class="card">
    <p><strong>Utility Verdict:</strong> {html.escape(rec['utility_verdict'])}</p>
    <p><strong>Quality/Fidelity Verdict:</strong> {html.escape(rec['quality_fidelity_status'])}</p>
    <p><strong>Privacy-Risk Verdict:</strong> {html.escape(rec['privacy_risk_status'])}</p>
    <p>{html.escape(rec['conclusion_narrative'])}</p>
  </div>

  <h2>15. Limitations &amp; Reproducibility</h2>
  <p>No raw personal records are included in this report. Reproduce using master seed <code>{run['master_seed']}</code> and configuration hash <code>{html.escape(exp['configuration_hash'])}</code>.</p>
</body>
</html>"""

        filename = f"report_{run_id}.html"
        dest = (self.reports_dir / filename).resolve()
        dest.write_text(doc, encoding="utf-8")
        return self.repo.create_report(
            run_id=run_id,
            title=f"{exp['name']} ({run_id})",
            storage_path=str(dest),
            fmt="html",
        )
