"""Controlled, deterministic Research Orchestrator for ScarcityLab 2.0."""

import re
from typing import Any

from backend.persistence.repository import Repository
from backend.services.dataset_service import DatasetService
from backend.services.experiment_service import ExperimentValidationError
from backend.services.langgraph_agent import resume_langgraph_approval, run_langgraph_turn
from backend.services.tools_service import ResearchTools, ToolAccessError


class ResearchOrchestrator:
    """Routes natural-language research requests to typed backend tools with approval gates."""

    def __init__(
        self,
        repo: Repository,
        tools: ResearchTools,
        ds_svc: DatasetService,
    ) -> None:
        self.repo = repo
        self.tools = tools
        self.ds_svc = ds_svc

    def handle_user_message(
        self,
        conversation_id: str,
        user_text: str,
        attached_version_id: str | None = None,
        status_cb: Any | None = None,
    ) -> dict[str, Any]:
        conv = self.repo.get_conversation(conversation_id)
        if not conv:
            raise ValueError("Conversation not found.")
        project_id = conv["project_id"]

        # Update active dataset/version if user attached one with this message
        if attached_version_id:
            ver = self.repo.get_dataset_version(attached_version_id)
            if ver:
                conv = self.repo.update_conversation(
                    conversation_id,
                    active_dataset_id=ver["dataset_id"],
                    active_version_id=ver["id"],
                ) or conv

        # Persist user message
        user_msg = self.repo.add_message(
            conversation_id,
            "user",
            user_text,
            artifacts=[{"type": "dataset_attachment", "version_id": attached_version_id}] if attached_version_id else [],
        )

        # Auto-title conversation on first user message
        if conv["title"] == "New Research Session" and len(user_text.strip()) > 3:
            short_title = user_text.strip()[:48] + ("..." if len(user_text.strip()) > 48 else "")
            conv = self.repo.update_conversation(conversation_id, title=short_title) or conv

        text_lower = user_text.lower()
        tool_calls: list[dict[str, Any]] = []
        artifacts: list[dict[str, Any]] = []

        # If LangGraph + LLM API key is configured, run the stateful tool-calling graph
        lg_result = None
        try:
            history = self.repo.list_messages(conversation_id)[:-1]
            lg_result = run_langgraph_turn(
                self.repo,
                self.tools,
                conv,
                history,
                user_text,
                status_cb=status_cb,
            )
        except Exception:
            lg_result = None

        if lg_result and lg_result.get("reply"):
            assistant_msg = self.repo.add_message(
                conversation_id,
                "assistant",
                lg_result["reply"],
                artifacts=lg_result.get("artifacts", []),
                tool_calls=lg_result.get("tool_calls", []),
            )
            return {
                "user_message": user_msg,
                "assistant_message": assistant_msg,
                "conversation": self.repo.get_conversation(conversation_id),
            }

        # Resolve active run or demo run if needed
        active_run_id = conv.get("active_run_id")
        if not active_run_id:
            # Check if a completed demo run exists in this project
            for r in self.repo.list_runs():
                exp = self.repo.get_experiment(r["experiment_id"])
                if exp and exp["project_id"] == project_id and r["status"] == "COMPLETED":
                    active_run_id = r["id"]
                    break

        # 1. Intent: Report Generation
        if any(k in text_lower for k in ("report", "export report", "prepare a full research report", "pdf")):
            if not active_run_id:
                reply = (
                    "I cannot generate a research report yet because there is no completed experiment run in this project.\n\n"
                    "**Next step:** Upload or select a dataset, approve an experiment configuration, and run it first."
                )
            else:
                rep = self.tools.generate_experiment_report(project_id, active_run_id)
                tool_calls.append({"tool": "generate_experiment_report", "run_id": active_run_id, "report_id": rep["id"]})
                artifacts.append(
                    {
                        "type": "research_report",
                        "report_id": rep["id"],
                        "run_id": active_run_id,
                        "title": rep["title"],
                        "download_url": f"/api/reports/{rep['id']}/download",
                    }
                )
                reply = (
                    f"Generated a reproducible 15-section evaluation report for run `{active_run_id}`.\n\n"
                    f"### Observed Output\n"
                    f"- Report ID: `{rep['id']}`\n"
                    f"- All numerical metrics, seeds, split protocols, fidelity/privacy diagnostics, and limitations were pulled directly from persisted experiment records.\n\n"
                    f"You can open or print/save it as PDF from the **Artifact Workspace** on the right."
                )

        # 2. Intent: Dataset Analysis / Profiling / Quality / PII
        elif any(k in text_lower for k in ("analyse my", "analyze my", "dataset", "data-quality", "data quality", "pii", "profile", "scarcity problem")) and not any(
            k in text_lower for k in ("compare", "experiment", "run ", "gaussian", "ctgan", "tvae", "smote")
        ):
            ver_id = conv.get("active_version_id")
            if not ver_id:
                # Check if project has a dataset already
                ds_list = self.repo.list_datasets(project_id)
                if ds_list and ds_list[0].get("latest_version_id"):
                    ver_id = ds_list[0]["latest_version_id"]
                    self.repo.update_conversation(
                        conversation_id,
                        active_dataset_id=ds_list[0]["id"],
                        active_version_id=ver_id,
                    )
            if not ver_id:
                reply = (
                    "No dataset is attached to this research session yet.\n\n"
                    "Use **Attach CSV** below (or load the built-in `credit_g` or `breast_cancer` sample) so I can run deterministic profiling and PII checks."
                )
            else:
                prof = self.tools.profile_dataset(project_id, ver_id)
                tool_calls.append({"tool": "profile_dataset", "version_id": ver_id})
                ov = prof["overview"]
                qual = prof["quality"]
                pii = prof["pii_scan"]
                ds_name = prof["dataset"]["name"]

                artifacts.append(
                    {
                        "type": "dataset_profile",
                        "dataset_id": prof["dataset"]["id"],
                        "version_id": ver_id,
                        "title": f"Dataset Profile: {ds_name} (v{prof['version_number']})",
                    }
                )

                td = ov.get("target_distribution")
                imb_text = (
                    f"Target `{td['column']}` class counts: `{td['counts']}` (imbalance ratio **{td['imbalance_ratio']}:1**)."
                    if td
                    else "No binary target column has been confirmed yet."
                )
                pii_text = (
                    f"**{pii['pii_count']} column(s) flagged** by PII heuristics ({', '.join(c['column'] for c in pii['flagged_columns'])}). Review recommended actions in the PII Shield tab before synthesis."
                    if pii["pii_detected"]
                    else "No PII heuristics triggered."
                )
                reply = (
                    f"### Observed Dataset Profile (`{ds_name}` v{prof['version_number']})\n"
                    f"- **Dimensions:** {ov['row_count']} rows × {ov['column_count']} columns "
                    f"({ov['type_counts'].get('numeric', 0)} numeric, {ov['type_counts'].get('categorical', 0)} categorical)\n"
                    f"- **Data Quality:** {ov['missing_pct']}% missing cells, {ov['duplicate_rows']} duplicate rows, "
                    f"{len(qual['outlier_flags'])} numeric columns with IQR outlier flags\n"
                    f"- **Class Balance:** {imb_text}\n"
                    f"- **PII Shield:** {pii_text}\n\n"
                    f"### Scarcity Assessment\n"
                    f"Row count alone does not prove whether synthetic augmentation will help—model benefit depends on feature-to-sample complexity, class separation, and minority-class count. "
                    f"Next, ask me to **design an experiment** (e.g. *\"Compare Gaussian Copula, CTGAN, TVAE, and SMOTE at 10%, 25%, and 50% scarcity\"*) to test it empirically."
                )

        # 3. Intent: Design / Create / Propose Experiment (Augmentation Lab or Standalone Studio)
        elif (
            any(k in text_lower for k in ("design an experiment", "compare", "create experiment", "run an experiment", "scarcity", "augment", "standalone", "generate "))
            and any(k in text_lower for k in ("gaussian", "ctgan", "tvae", "smote", "10%", "25%", "50%", "75%", "design", "test synthetic", "standalone", "records", "rows", "tstr"))
            and not any(k in text_lower for k in ("which method", "performed best", "are we sure", "why did"))
        ):
            ver_id = conv.get("active_version_id")
            if not ver_id:
                ds_list = self.repo.list_datasets(project_id)
                if ds_list and ds_list[0].get("latest_version_id"):
                    ver_id = ds_list[0]["latest_version_id"]
                else:
                    reg = self.ds_svc.register_sample("credit_g", project_id)
                    ver_id = reg["version"]["id"]
                    self.repo.update_conversation(
                        conversation_id,
                        active_dataset_id=reg["dataset"]["id"],
                        active_version_id=ver_id,
                    )
            ver = self.repo.get_dataset_version(ver_id)
            assert ver is not None
            ds = self.repo.get_dataset(ver["dataset_id"])

            is_standalone = any(k in text_lower for k in ("standalone", "independent", "tstr", "records", "rows")) and "scarcity" not in text_lower
            row_match = re.search(r"(\d{2,6})\s*(?:synthetic\s*)?(?:records|rows|samples)", text_lower)
            requested_rows = int(row_match.group(1)) if row_match else max(100, ver["row_count"])

            # Parse parameters from natural language
            parsed_gens = []
            for g, kw in (
                ("gaussian_copula", ("gaussian", "copula")),
                ("ctgan", ("ctgan",)),
                ("tvae", ("tvae",)),
                ("smote", ("smote",)),
            ):
                if any(k in text_lower for k in kw):
                    parsed_gens.append(g)
            if "all four" in text_lower or "all 4" in text_lower or not parsed_gens:
                parsed_gens = ["gaussian_copula", "ctgan", "tvae"] if is_standalone else ["gaussian_copula", "ctgan", "tvae", "smote"]

            pct_matches = re.findall(r"(\d{1,2})\s*%", text_lower)
            scarcity_levels = sorted({int(p) / 100.0 for p in pct_matches if 5 <= int(p) <= 95})
            if not scarcity_levels:
                scarcity_levels = [0.1, 0.25, 0.5, 0.75]

            ratios = [1.0]
            if "ratio" in text_lower or "0.5" in text_lower or "2.0" in text_lower or "all" in text_lower:
                ratios = [0.5, 1.0, 2.0]

            classifiers = []
            for c, kw in (
                ("logistic_regression", ("logistic",)),
                ("random_forest", ("random forest", "rf")),
                ("xgboost", ("xgboost", "xgb")),
            ):
                if any(k in text_lower for k in kw):
                    classifiers.append(c)
            if not classifiers:
                classifiers = ["logistic_regression", "random_forest", "xgboost"]

            bins = ver["profile"]["overview"].get("binary_candidates", [])
            no_target = "no target" in text_lower or "without target" in text_lower or "unlabeled" in text_lower
            target_col = None if no_target else ("target" if "target" in bins else (bins[0] if bins else None))
            td = ver["profile"]["overview"].get("target_distribution")
            pos_class = "1"
            if target_col and td and td.get("counts"):
                keys = list(td["counts"].keys())
                pos_class = "1" if "1" in keys else keys[-1]

            balancing = "minority_50_50" if ("balance" in text_lower or "imbalance" in text_lower) else "preserve"

            payload: dict[str, Any] = {
                "dataset_version_id": ver_id,
                "mode": "standalone" if is_standalone else "augmentation",
                "name": f"{ds['name']} {'Standalone Studio' if is_standalone else 'Augmentation Study'}" if ds else "ScarcityLab Study",
                "description": user_text.strip()[:240],
                "target_column": target_col,
                "positive_class": pos_class if target_col else "",
                "generators": parsed_gens,
                "classifiers": classifiers if target_col else [],
                "repetitions": 1 if is_standalone else 2,
                "epochs": 30,
                "primary_metric": "f1",
                "master_seed": 42,
            }
            if is_standalone:
                payload["requested_rows"] = requested_rows
            else:
                payload["scarcity_levels"] = scarcity_levels
                payload["synthetic_ratios"] = ratios
                payload["balancing_mode"] = balancing

            try:
                created = self.tools.create_experiment(project_id, payload)
                exp = created["experiment"]
                matrix = created["execution_matrix"]
                appr = self.repo.create_approval_event(
                    conversation_id=conversation_id,
                    action_type="launch_experiment",
                    experiment_id=exp["id"],
                    payload={"execution_matrix": matrix},
                )
                self.repo.update_conversation(conversation_id, active_experiment_id=exp["id"])
                tool_calls.append({"tool": "create_experiment", "experiment_id": exp["id"]})
                artifacts.append(
                    {
                        "type": "experiment_config",
                        "experiment_id": exp["id"],
                        "approval_id": appr["id"],
                        "status": "PENDING",
                        "execution_matrix": matrix,
                        "warnings": created["warnings"],
                    }
                )
                mode_title = "Standalone Studio" if is_standalone else "Augmentation Lab"
                target_line = f"`{target_col}` (positive class: `{pos_class}`)" if target_col else "None (Targetless quality/fidelity/privacy evaluation)"
                scope_line = (
                    f"- **Requested output rows:** {requested_rows} synthetic records"
                    if is_standalone
                    else f"- **Training-data availability:** {', '.join(f'{int(s*100)}%' for s in scarcity_levels)} of development training fold | Ratios: {', '.join(f'{r}x' for r in ratios)}"
                )
                clf_line = f"{', '.join(classifiers)}" if target_col else "None (targetless)"
                reply = (
                    f"I have prepared and validated a **{mode_title}** experiment configuration on **{ds['name']}** (`v{ver['version_number']}`), "
                    f"and it is **awaiting your approval** before execution.\n\n"
                    f"### Proposed Design\n"
                    f"- **Mode:** {mode_title}\n"
                    f"- **Target:** {target_line}\n"
                    f"{scope_line}\n"
                    f"- **Generators:** {', '.join(parsed_gens)}\n"
                    f"- **Classifiers:** {clf_line} ({matrix['total_jobs']} total jobs)\n"
                    f"- **Protocol:** {matrix['protocol']}\n\n"
                    f"Review or adjust the configuration card below, then click **Approve & Launch** to execute."
                )
            except ExperimentValidationError as exc:
                reply = f"Could not validate that experiment configuration: **{exc.message}**"

        # 4. Intent: Result Analysis / Challenge / Fidelity / Privacy / SHAP / Synthetic Explorer
        elif any(
            k in text_lower
            for k in (
                "best",
                "performed",
                "sure",
                "better",
                "why did",
                "recall",
                "fidelity",
                "privacy",
                "memor",
                "shap",
                "feature",
                "synthetic",
                "result",
                "hurt",
                "follow-up",
                "follow up",
            )
        ):
            if not active_run_id:
                reply = (
                    "There are no completed experiment runs in this project yet, so I cannot cite experimental results.\n\n"
                    "Ask me to **design an experiment** first, or open the precomputed `credit_g` Sample Experiment."
                )
            else:
                res = self.tools.get_experiment_results(project_id, active_run_id)
                tool_calls.append({"tool": "get_experiment_results", "run_id": active_run_id})
                rec = res["recommendation"]
                run = res["run"]
                exp = res["experiment"]
                best = rec.get("recommended_strategy")

                demo_tag = " *(Sample Experiment — Precomputed Benchmark)*" if run["is_demo"] else ""

                if any(k in text_lower for k in ("privacy", "memor", "dcr", "leak")):
                    artifacts.append({"type": "privacy_diagnostics", "run_id": active_run_id, "title": "Privacy-Risk Diagnostics"})
                    reply = (
                        f"### Observed Privacy-Risk Diagnostics ({exp['name']}){demo_tag}\n"
                        f"- **Status:** `{rec['privacy_risk_status']}`\n"
                        f"- {rec['privacy_reasons'][0]}\n\n"
                        f"### Limitations\n"
                        f"- Empirical exact-match and nearest-neighbour DCR checks do **not** provide formal differential privacy or anonymity guarantees.\n"
                        f"- Open the **Privacy Diagnostics** artifact on the right to inspect per-job DCR train/reference ratios."
                    )
                elif any(k in text_lower for k in ("fidelity", "distribution", "ks", "wasserstein")):
                    artifacts.append({"type": "fidelity_analysis", "run_id": active_run_id, "title": "Statistical Fidelity Analysis"})
                    reply = (
                        f"### Observed Statistical Fidelity ({exp['name']}){demo_tag}\n"
                        f"- **Status:** `{rec['quality_fidelity_status']}`\n"
                        f"- {rec['quality_reasons'][0]}\n\n"
                        f"### Possible Explanations & Caveats\n"
                        f"- Univariate KS and Wasserstein distances measure marginal similarity; a generator can match marginals closely while missing conditional decision boundaries (or vice versa).\n"
                        f"- Inspect the **Fidelity Analysis** artifact on the right for per-run KS, Wasserstein, and correlation MAE."
                    )
                elif any(k in text_lower for k in ("shap", "feature", "contributed")):
                    artifacts.append({"type": "shap_analysis", "run_id": active_run_id, "title": "SHAP Feature Attribution"})
                    reply = (
                        f"### Explainability (SHAP) Analysis ({exp['name']}){demo_tag}\n"
                        f"- SHAP global feature attributions compare real-only vs. augmented models using the same preprocessing feature space.\n"
                        f"- **Caveat:** Feature importance similarity describes model attribution behaviour only; it does not prove causality, fairness, or privacy."
                    )
                elif any(k in text_lower for k in ("sure", "uncertain", "statist", "repetition", "confidence")):
                    n_runs = best["n_runs"] if best else 0
                    ci_note = (
                        f"Across **{n_runs} repetitions**, the 95% interval for `{best['generator']}` was `[{best['ci_low']:+.4f}, {best['ci_high']:+.4f}]`."
                        if best and best.get("ci_low") is not None
                        else f"The current run has only **n={n_runs} repetition**, which does **not** provide a multi-seed confidence interval."
                    )
                    artifacts.append({"type": "scarcity_curve", "run_id": active_run_id, "title": "Data Scarcity Curve & Uncertainty"})
                    reply = (
                        f"### Strength of Evidence Check ({exp['name']}){demo_tag}\n"
                        f"1. **Observed Results:** Utility verdict is `{rec['utility_verdict']}`. {ci_note}\n"
                        f"2. **Conclusions Not Yet Supported:** A single-seed difference cannot rule out split variance; a wide CI spanning zero warrants `CAUTION`.\n"
                        f"3. **Recommended Next Step:** Ask me to design a follow-up experiment with **3–5 repetitions** to quantify variance across seeds."
                    )
                else:
                    artifacts.append({"type": "scarcity_curve", "run_id": active_run_id, "title": "Data Scarcity Curve"})
                    artifacts.append({"type": "generator_comparison", "run_id": active_run_id, "title": "Generator Comparison"})
                    best_line = (
                        f"Top observed strategy: **`{best['generator']}` ({best['synthetic_ratio']}x)** on `{best['classifier']}` at "
                        f"**{int(round(best['scarcity_level']*100))}% scarcity**, changing mean {rec['primary_metric'].upper()} by **{best['delta_mean']:+.4f}** "
                        f"(baseline `{best['baseline_mean']:.4f}` → augmented `{best['augmented_mean']:.4f}`)."
                        if best
                        else "No completed baseline-to-augmented comparison pairs were found."
                    )
                    reply = (
                        f"### 1. Observed Experimental Results ({exp['name']}){demo_tag}\n"
                        f"- {best_line}\n"
                        f"- **Verdicts:** Utility = `{rec['utility_verdict']}` | Quality/Fidelity = `{rec['quality_fidelity_status']}` | Privacy = `{rec['privacy_risk_status']}`\n\n"
                        f"### 2. Possible Explanations\n"
                        f"- Synthetic augmentation tends to help most under severe scarcity (e.g., 10%) where minority-class boundaries are undersampled, whereas at higher data availability (e.g., 75%) synthetic noise can dilute real decision boundaries.\n"
                        f"- High statistical fidelity does not guarantee higher downstream F1.\n\n"
                        f"### 3. Conclusions Not Yet Supported\n"
                        f"- Results are scoped strictly to `{exp['dataset_name']}` under the tested classifiers and protocol; they are not universal across all tabular tasks."
                    )

        # 5. General Methodology / Help
        else:
            reply = (
                "I am the **ScarcityLab Research Agent**. Every claim I make is backed by deterministic tools and persisted experiment records—never guessed.\n\n"
                "Here is what we can do together right now:\n"
                "- **Upload or inspect a dataset:** Attach a CSV or ask *\"Analyse my dataset and identify potential data-quality issues.\"*\n"
                "- **Design a controlled experiment:** Ask *\"Compare Gaussian Copula, CTGAN, TVAE, and SMOTE at 10%, 25%, and 50% scarcity.\"*\n"
                "- **Interrogate results & trade-offs:** Ask *\"Which method performed best?\"* or *\"Are we sure Gaussian Copula is better than TVAE?\"*\n"
                "- **Export evidence:** Ask *\"Prepare a full research report for this experiment.\"*"
            )

        assistant_msg = self.repo.add_message(
            conversation_id,
            "assistant",
            reply,
            artifacts=artifacts,
            tool_calls=tool_calls,
        )
        return {
            "user_message": user_msg,
            "assistant_message": assistant_msg,
            "conversation": self.repo.get_conversation(conversation_id),
        }
