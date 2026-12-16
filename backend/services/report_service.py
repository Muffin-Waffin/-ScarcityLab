"""Reproducible 19-section HTML research report generator for Augmentation Lab & Standalone Studio."""

import html
import json
from typing import Any

from backend.persistence.repository import Repository, utc_now
from backend.services.recommendation_service import evaluate_recommendations
from src.config import ExperimentConfig


class ReportService:
    """Builds and persists printable 19-section HTML evaluation reports."""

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
        artifacts = self.repo.list_artifacts(run_id)
        selection = self.repo.get_candidate_selection(run_id)

        cfg = exp["configuration"]
        mode = cfg.get("mode") or exp.get("mode") or "augmentation"
        has_target = bool(cfg.get("has_target", bool(exp.get("target_column"))))
        primary_metric = cfg.get("primary_metric", "f1")
        rec = evaluate_recommendations(
            run, jobs, metrics, diagnostics, primary_metric=primary_metric, mode=mode, has_target=has_target
        )

        # Validation strategy rows
        strat_rows = ""
        for s in rec["all_strategies"]:
            if not has_target:
                strat_rows += (
                    f"<tr>"
                    f"<td>#{s.get('rank', '-')}</td>"
                    f"<td>{html.escape(str(s['generator']))}</td>"
                    f"<td>{s.get('fidelity_error_score', 'N/A')}</td>"
                    f"<td>{html.escape(str(s.get('quality_verdict', '-')))}</td>"
                    f"<td>{html.escape(str(s.get('privacy_verdict', '-')))}</td>"
                    f"</tr>"
                )
            else:
                ci_str = (
                    f"[{s['ci_low']:+.4f}, {s['ci_high']:+.4f}]"
                    if s.get("ci_low") is not None
                    else "n=1 (single run)"
                )
                strat_rows += (
                    f"<tr>"
                    f"<td>{int(round(s['scarcity_level']*100))}%</td>"
                    f"<td>{html.escape(str(s['classifier']))}</td>"
                    f"<td>{html.escape(str(s['generator']))}</td>"
                    f"<td>{s['synthetic_ratio']}x</td>"
                    f"<td>{s['baseline_mean']:.4f}</td>"
                    f"<td>{s['augmented_mean']:.4f}</td>"
                    f"<td>{s['delta_mean']:+.4f}</td>"
                    f"<td>{ci_str}</td>"
                    f"<td>{html.escape(str(s.get('quality_status', '-')))}</td>"
                    f"<td>{s['n_runs']}</td>"
                    f"</tr>"
                )

        # Final held-out test metrics (strictly separate from validation)
        final_rows = ""
        job_map = {j["id"]: j for j in jobs}
        final_by_job: dict[str, dict[str, Any]] = {}
        for m in metrics:
            if m.get("evaluation_split") == "final_test":
                final_by_job.setdefault(m["run_job_id"], {})[m["metric_name"]] = m["metric_value"]
        for jid, fm in final_by_job.items():
            j = job_map.get(jid, {})
            final_rows += (
                f"<tr>"
                f"<td>{html.escape(str(j.get('generator_name') or 'real_only'))}</td>"
                f"<td>{html.escape(str(j.get('classifier_name', '-')))}</td>"
                f"<td>{fm.get('accuracy', 0):.4f}</td>"
                f"<td>{fm.get('f1', 0):.4f}</td>"
                f"<td>{fm.get('roc_auc', 0) if fm.get('roc_auc') is not None else 'N/A'}</td>"
                f"<td>{fm.get('pr_auc', 0) if fm.get('pr_auc') is not None else 'N/A'}</td>"
                f"</tr>"
            )

        # Fidelity, Quality & Privacy rows
        fid_rows = ""
        qual_rows = ""
        priv_rows = ""
        seen_cand_fid: set[tuple[Any, Any, Any]] = set()
        seen_cand_qual: set[tuple[Any, Any, Any]] = set()
        seen_cand_priv: set[tuple[Any, Any, Any]] = set()
        for d in diagnostics:
            j = job_map.get(d["run_job_id"], {})
            ckey = (j.get("scarcity_level"), j.get("generator_name"), j.get("synthetic_ratio"))
            val = d["value"]
            if d["dimension"] == "fidelity" and isinstance(val, dict) and ckey not in seen_cand_fid:
                seen_cand_fid.add(ckey)
                fid_rows += (
                    f"<tr><td>{int(round(float(j.get('scarcity_level', 0))*100))}%</td>"
                    f"<td>{html.escape(str(j.get('generator_name')))}</td>"
                    f"<td>{val.get('mean_ks_stat', 0):.4f}</td>"
                    f"<td>{val.get('mean_norm_wasserstein', 0):.4f}</td>"
                    f"<td>{val.get('mean_cat_tvd', 0) if val.get('mean_cat_tvd') == val.get('mean_cat_tvd') else 'N/A'}</td>"
                    f"<td>{val.get('corr_matrix_mae', 0) if val.get('corr_matrix_mae') == val.get('corr_matrix_mae') else 'N/A'}</td></tr>"
                )
            elif d["dimension"] == "quality" and isinstance(val, dict) and ckey not in seen_cand_qual:
                seen_cand_qual.add(ckey)
                qual_rows += (
                    f"<tr><td>{html.escape(str(j.get('generator_name')))}</td>"
                    f"<td>{val.get('valid_record_count', 'N/A')} / {val.get('total_synth_records', 'N/A')}</td>"
                    f"<td>{val.get('invalid_record_count', 'N/A')} ({val.get('invalid_record_rate', 0):.2%})</td>"
                    f"<td>{val.get('synth_internal_dup_rate', 0):.2%}</td>"
                    f"<td>{val.get('real_train_internal_dup_rate', 0):.2%}</td></tr>"
                )
            elif d["dimension"] == "privacy" and isinstance(val, dict) and ckey not in seen_cand_priv:
                seen_cand_priv.add(ckey)
                priv_rows += (
                    f"<tr><td>{int(round(float(j.get('scarcity_level', 0))*100))}%</td>"
                    f"<td>{html.escape(str(j.get('generator_name')))}</td>"
                    f"<td>{val.get('exact_real_match_rate', 0):.4f}</td>"
                    f"<td>{val.get('exact_feature_match_rate', 0):.4f}</td>"
                    f"<td>{val.get('dcr_train_median', 0):.4f}</td>"
                    f"<td>{val.get('dcr_test_median', 0):.4f}</td>"
                    f"<td>{val.get('dcr_train_to_test_ratio', 0):.4f}</td></tr>"
                )

        demo_banner = "<div class='banner'>SAMPLE EXPERIMENT (PRECOMPUTED BENCHMARK)</div>" if run["is_demo"] else ""
        ov = version.get("profile", {}).get("overview", {}) if version else {}
        qual_prof = version.get("profile", {}).get("quality", {}) if version else {}
        pii_scan = version.get("pii_scan", {}) if version else {}
        pii_actions = html.escape(json.dumps(version.get("pii_actions", {}) if version else {}, indent=2))
        sw_json = html.escape(json.dumps(run["software_versions"], indent=2))
        cfg_json = html.escape(json.dumps(cfg, indent=2))
        sel_cand = (selection or {}).get("selected_candidate") or rec.get("recommended_strategy")
        sel_json = html.escape(json.dumps(sel_cand, indent=2)) if sel_cand else "No candidate met required quality criteria."
        csv_arts = [a for a in artifacts if a["artifact_type"] == "synthetic_csv"]
        export_rows = "".join(
            f"<tr><td>{html.escape(a['filename'])}</td><td>{a['size_bytes']} B</td><td><code>{a['sha256'][:16]}...</code></td></tr>"
            for a in csv_arts
        )
        now = utc_now()
        mode_label = "Standalone Studio" if mode == "standalone" else "Augmentation Lab"

        utility_table = (
            f"<table><thead><tr><th>Rank</th><th>Generator</th><th>Fidelity Error</th><th>Quality</th><th>Privacy</th></tr></thead>"
            f"<tbody>{strat_rows or '<tr><td colspan=\"5\">No candidate rows.</td></tr>'}</tbody></table>"
            if not has_target
            else f"<table><thead><tr><th>Availability</th><th>Classifier</th><th>Generator</th><th>Ratio</th><th>Real-Only Mean</th><th>{'TSTR' if mode == 'standalone' else 'Augmented'} Mean</th><th>Delta</th><th>95% CI</th><th>Status</th><th>Runs</th></tr></thead>"
            f"<tbody>{strat_rows or '<tr><td colspan=\"10\">No completed strategy rows.</td></tr>'}</tbody></table>"
        )

        doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ScarcityLab Report — {html.escape(exp['name'])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 40px auto; max-width: 1020px; color: #17212B; line-height: 1.55; }}
  h1, h2 {{ color: #17212B; border-bottom: 1px solid #DFE5E1; padding-bottom: 6px; margin-top: 26px; }}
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
  <h1>ScarcityLab Evaluation Report ({mode_label}): {html.escape(exp['name'])}</h1>
  <div class="meta">
    Run ID: <code>{html.escape(run_id)}</code> · Experiment ID: <code>{html.escape(exp['id'])}</code> ·
    Dataset: <strong>{html.escape(exp['dataset_name'])}</strong> (v{exp['dataset_version_number']}) ·
    Generated: {now}
  </div>

  <h2>1. Executive Summary</h2>
  <div class="card">
    <p><strong>Conclusion:</strong> {html.escape(rec['conclusion_narrative'])}</p>
    <p><strong>Verdicts:</strong> Utility = <code>{html.escape(rec['utility_verdict'])}</code> · Quality/Fidelity = <code>{html.escape(rec['quality_fidelity_status'])}</code> · Privacy = <code>{html.escape(rec['privacy_risk_status'])}</code></p>
  </div>

  <h2>2. User Objective</h2>
  <p>{html.escape(exp.get('description') or f'Evaluate synthetic data generation in {mode_label} mode.')}</p>

  <h2>3. Dataset Description</h2>
  <p>Version ID: <code>{html.escape(exp['dataset_version_id'])}</code> · Rows: {version['row_count'] if version else '?'} · Columns: {version['column_count'] if version else '?'} · Target: <code>{html.escape(exp['target_column'] or 'None (Targetless)')}</code> · SHA-256: <code>{version['sha256'][:16] if version else '?'}...</code></p>

  <h2>4. Dataset Quality Profile</h2>
  <p>Missing cells: {ov.get('missing_pct', 0)}% · Duplicate rows: {ov.get('duplicate_rows', 0)} · Constant columns: {len(ov.get('constant_columns', []))} · Outlier-flagged columns: {len(qual_prof.get('outlier_flags', []))}</p>

  <h2>5. PII Findings &amp; Mitigations</h2>
  <p>PII detected: {pii_scan.get('pii_detected', False)} ({pii_scan.get('pii_count', 0)} column(s) flagged).</p>
  <pre>{pii_actions}</pre>

  <h2>6. Experiment Configuration</h2>
  <p>Mode: <strong>{mode_label}</strong> · Generators: {html.escape(str(cfg.get('generators')))} · Classifiers: {html.escape(str(cfg.get('classifiers')))} · Requested Rows: {cfg.get('requested_rows') or 'Ratio-based'}</p>

  <h2>7. Data-Splitting Methodology</h2>
  <p>{html.escape(run['protocol'].get('split_protocol', ''))}</p>

  <h2>8. Generator Descriptions</h2>
  <ul>
    <li><strong>Gaussian Copula:</strong> Statistical copula baseline modelling univariate marginals and linear/rank correlations.</li>
    <li><strong>CTGAN:</strong> Conditional Tabular GAN (PyTorch) for mixed-type tabular synthesis.</li>
    <li><strong>TVAE:</strong> Tabular Variational Autoencoder (PyTorch).</li>
    <li><strong>SMOTE (Baseline):</strong> Conventional k-NN oversampling baseline (not a generative AI model).</li>
  </ul>

  <h2>9. Candidate Generation Summary</h2>
  <p>Total jobs executed: {len(jobs)} (completed: {sum(1 for j in jobs if j['status'] == 'COMPLETED')}, failed: {sum(1 for j in jobs if j['status'] == 'FAILED')}).</p>

  <h2>10. Predictive Utility Comparisons (Validation Split)</h2>
  <p><em>Note: Selection is performed strictly on validation-split metrics, never on the sealed final test set.</em></p>
  {utility_table}

  <h2>11. Statistical Fidelity Results</h2>
  <table>
    <thead><tr><th>Availability</th><th>Generator</th><th>Mean KS (↓)</th><th>Norm Wasserstein (↓)</th><th>Cat TVD (↓)</th><th>Corr Matrix MAE (↓)</th></tr></thead>
    <tbody>{fid_rows or '<tr><td colspan="6">No fidelity rows recorded.</td></tr>'}</tbody>
  </table>

  <h2>12. Data-Quality Findings</h2>
  <table>
    <thead><tr><th>Generator</th><th>Valid / Total</th><th>Invalid Count (Rate)</th><th>Synth Dup Rate</th><th>Real Train Dup Rate</th></tr></thead>
    <tbody>{qual_rows or '<tr><td colspan="5">No data-quality rows recorded.</td></tr>'}</tbody>
  </table>

  <h2>13. Privacy Diagnostics (Empirical Only)</h2>
  <p><em>Empirical exact-match and nearest-neighbour DCR checks are diagnostic risk indicators only; they do NOT provide formal differential privacy or anonymity guarantees.</em></p>
  <table>
    <thead><tr><th>Availability</th><th>Generator</th><th>Exact Match (Full)</th><th>Exact Match (Features)</th><th>DCR Train Median</th><th>DCR Test Median</th><th>DCR Ratio</th></tr></thead>
    <tbody>{priv_rows or '<tr><td colspan="7">No privacy rows recorded.</td></tr>'}</tbody>
  </table>

  <h2>14. Candidate Selection Method</h2>
  <p>Policy: <code>{html.escape(str((selection or {}).get('selection_policy') or rec.get('selection_policy', 'deterministic')))}</code></p>
  <p>{html.escape(str((selection or {}).get('explanation') or rec['conclusion_narrative']))}</p>

  <h2>15. Final Held-Out Test Evaluation (Frozen Protocol)</h2>
  <p><em>Evaluated once on the 20% sealed test partition after candidate selection was frozen.</em></p>
  <table>
    <thead><tr><th>Candidate / Baseline</th><th>Classifier</th><th>Accuracy</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th></tr></thead>
    <tbody>{final_rows or '<tr><td colspan="6">No held-out final test metrics recorded (e.g. targetless run or demo import).</td></tr>'}</tbody>
  </table>

  <h2>16. Limitations</h2>
  <ul>
    <li>Results are scoped strictly to the tested dataset, split seed, and classifiers; causal claims are not supported without further controlled experiments.</li>
    <li>Empirical DCR and exact-match diagnostics do not constitute formal privacy guarantees.</li>
    <li>Evaluation-consistent export uses the generator fitted on the development training partition so reported metrics directly characterize the exported distribution.</li>
  </ul>

  <h2>17. Selected Candidate Details</h2>
  <pre>{sel_json}</pre>

  <h2>18. Export Metadata</h2>
  <table>
    <thead><tr><th>Artifact Filename</th><th>Size</th><th>SHA-256</th></tr></thead>
    <tbody>{export_rows or '<tr><td colspan="3">No synthetic CSV artifacts persisted.</td></tr>'}</tbody>
  </table>

  <h2>19. Reproducibility Configuration &amp; Software Versions</h2>
  <p>Master Seed: <code>{run['master_seed']}</code> · Configuration Hash: <code>{html.escape(exp['configuration_hash'])}</code></p>
  <pre>{cfg_json}</pre>
  <pre>{sw_json}</pre>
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
