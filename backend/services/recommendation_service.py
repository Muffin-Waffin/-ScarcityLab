"""Deterministic candidate selection and rule-based recommendation engine."""

from statistics import mean, stdev
from typing import Any


EVALUATION_VERSION = "v1"

DEFAULT_THRESHOLDS = {
    "min_practical_delta": 0.015,
    "min_repetitions": 2,
    "max_invalid_rate": 0.05,
    "fail_invalid_rate": 0.25,
    "max_exact_match_rate": 0.05,
    "fail_exact_match_rate": 0.30,
    "min_dcr_ratio": 0.70,
    "fail_dcr_ratio": 0.25,
}


def compute_uncertainty(values: list[float]) -> dict[str, Any]:
    """Compute mean, sample std, and 95% normal-approx CI for repeated runs."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_low": None, "ci_high": None}
    m = mean(values)
    if n == 1:
        return {"n": 1, "mean": round(m, 4), "std": None, "ci_low": None, "ci_high": None}
    s = stdev(values)
    half = 1.96 * (s / (n ** 0.5))
    return {
        "n": n,
        "mean": round(m, 4),
        "std": round(s, 4),
        "ci_low": round(m - half, 4),
        "ci_high": round(m + half, 4),
    }


def _assess_candidate_quality_privacy(
    qual_vals: list[dict[str, Any]],
    priv_vals: list[dict[str, Any]],
    fid_vals: list[dict[str, Any]],
    cfg: dict[str, float],
) -> dict[str, Any]:
    """Evaluate PASS / CAUTION / REVIEW REQUIRED / FAIL for a single candidate."""
    reasons: list[str] = []
    inv_rates = [float(v["invalid_record_rate"]) for v in qual_vals if v.get("invalid_record_rate") is not None]
    dup_rates = [float(v["synth_internal_dup_rate"]) for v in qual_vals if v.get("synth_internal_dup_rate") is not None]
    exact_rates = [float(v["exact_real_match_rate"]) for v in priv_vals if v.get("exact_real_match_rate") is not None]
    dcr_ratios = [float(v["dcr_train_to_test_ratio"]) for v in priv_vals if v.get("dcr_train_to_test_ratio") is not None]
    ks_vals = [float(v["mean_ks_stat"]) for v in fid_vals if v.get("mean_ks_stat") is not None]
    tvd_vals = [float(v["mean_cat_tvd"]) for v in fid_vals if v.get("mean_cat_tvd") is not None]
    corr_vals = [float(v["corr_matrix_mae"]) for v in fid_vals if v.get("corr_matrix_mae") is not None]

    max_inv = max(inv_rates) if inv_rates else 0.0
    max_dup = max(dup_rates) if dup_rates else 0.0
    max_exact = max(exact_rates) if exact_rates else 0.0
    min_dcr = min(dcr_ratios) if dcr_ratios else 1.0

    quality_verdict = "PASS"
    if not inv_rates and not ks_vals:
        quality_verdict = "REVIEW REQUIRED"
        reasons.append("No quality/fidelity diagnostics recorded.")
    elif max_inv > cfg["fail_invalid_rate"]:
        quality_verdict = "FAIL"
        reasons.append(f"Invalid record rate {max_inv:.2%} exceeds fail threshold ({cfg['fail_invalid_rate']:.0%}).")
    elif max_inv > cfg["max_invalid_rate"]:
        quality_verdict = "REVIEW REQUIRED"
        reasons.append(f"Invalid record rate {max_inv:.2%} exceeds threshold ({cfg['max_invalid_rate']:.0%}).")

    privacy_verdict = "PASS"
    if not exact_rates and not dcr_ratios:
        privacy_verdict = "REVIEW REQUIRED"
        reasons.append("No empirical privacy diagnostics recorded.")
    else:
        if max_exact > cfg["fail_exact_match_rate"] or min_dcr < cfg["fail_dcr_ratio"]:
            privacy_verdict = "FAIL"
            if max_exact > cfg["fail_exact_match_rate"]:
                reasons.append(f"Exact training match rate {max_exact:.2%} exceeds fail threshold ({cfg['fail_exact_match_rate']:.0%}).")
            if min_dcr < cfg["fail_dcr_ratio"]:
                reasons.append(f"DCR train/test ratio {min_dcr:.3f} is below fail threshold ({cfg['fail_dcr_ratio']:.2f}).")
        elif max_exact > cfg["max_exact_match_rate"] or min_dcr < cfg["min_dcr_ratio"]:
            privacy_verdict = "CAUTION"
            if max_exact > cfg["max_exact_match_rate"]:
                reasons.append(f"Exact training match rate {max_exact:.2%} exceeds {cfg['max_exact_match_rate']:.0%}.")
            if min_dcr < cfg["min_dcr_ratio"]:
                reasons.append(f"DCR train/test ratio {min_dcr:.3f} is below {cfg['min_dcr_ratio']:.2f}.")

    overall_status = "PASS"
    if "FAIL" in (quality_verdict, privacy_verdict):
        overall_status = "FAIL"
    elif "REVIEW REQUIRED" in (quality_verdict, privacy_verdict):
        overall_status = "REVIEW REQUIRED"
    elif "CAUTION" in (quality_verdict, privacy_verdict):
        overall_status = "CAUTION"

    return {
        "overall_status": overall_status,
        "quality_verdict": quality_verdict,
        "privacy_verdict": privacy_verdict,
        "eligible": overall_status != "FAIL" and quality_verdict != "REVIEW REQUIRED",
        "reasons": reasons if reasons else ["Passed implemented schema, range, duplicate, and empirical DCR checks."],
        "metrics": {
            "max_invalid_rate": round(max_inv, 4),
            "max_internal_dup_rate": round(max_dup, 4),
            "max_exact_match_rate": round(max_exact, 4),
            "min_dcr_ratio": round(min_dcr, 4),
            "mean_ks_stat": round(mean(ks_vals), 4) if ks_vals else None,
            "mean_cat_tvd": round(mean(tvd_vals), 4) if tvd_vals else None,
            "mean_corr_mae": round(mean(corr_vals), 4) if corr_vals else None,
        },
    }


def select_candidates(
    run: dict[str, Any],
    jobs: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    mode: str = "augmentation",
    has_target: bool = True,
    primary_metric: str = "f1",
    preferred_classifier: str | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Deterministic Python candidate selection engine using validation-split results only."""
    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}

    # Index validation metrics by job_id (NEVER rank on final_test)
    job_metrics: dict[str, dict[str, float]] = {}
    for m in metrics:
        if m["metric_value"] is not None and m.get("evaluation_split") != "final_test":
            job_metrics.setdefault(m["run_job_id"], {})[m["metric_name"]] = float(m["metric_value"])

    # Index diagnostics by job_id (with run-level fallback if run_job_id is omitted)
    diag_by_job: dict[str, dict[str, list[dict[str, Any]]]] = {}
    run_level_diags: dict[str, list[dict[str, Any]]] = {"quality": [], "privacy": [], "fidelity": []}
    for d in diagnostics:
        if isinstance(d.get("value"), dict):
            jid = d.get("run_job_id")
            if jid:
                diag_by_job.setdefault(jid, {}).setdefault(d["dimension"], []).append(d["value"])
            else:
                run_level_diags.setdefault(d["dimension"], []).append(d["value"])

    # Index baseline metric by (scarcity_level, repetition_index, classifier_name)
    baseline_map: dict[tuple[float, int, str], float] = {}
    for j in jobs:
        if j["generator_name"] is None and j["status"] == "COMPLETED":
            val = job_metrics.get(j["id"], {}).get(primary_metric)
            if val is not None:
                baseline_map[(float(j["scarcity_level"]), int(j["repetition_index"]), j["classifier_name"])] = val

    # Group candidate diagnostics by (scarcity_level, generator, ratio)
    cand_diags: dict[tuple[float, str, float], dict[str, list[dict[str, Any]]]] = {}
    for j in jobs:
        if j["generator_name"] is not None and j["status"] == "COMPLETED":
            ckey = (float(j["scarcity_level"]), str(j["generator_name"]), float(j["synthetic_ratio"] or 1.0))
            jd = diag_by_job.get(j["id"], {})
            bucket = cand_diags.setdefault(ckey, {"quality": [], "privacy": [], "fidelity": []})
            for dim in ("quality", "privacy", "fidelity"):
                bucket[dim].extend(jd.get(dim, []))
                if not jd.get(dim) and run_level_diags.get(dim):
                    bucket[dim].extend(run_level_diags[dim])

    cand_assessment: dict[tuple[float, str, float], dict[str, Any]] = {
        ckey: _assess_candidate_quality_privacy(b["quality"], b["privacy"], b["fidelity"], cfg)
        for ckey, b in cand_diags.items()
    }

    rankings: list[dict[str, Any]] = []
    per_classifier: dict[str, dict[str, Any]] = {}

    if not has_target:
        # Targetless Standalone Studio: rank by statistical fidelity + eligibility
        for (sc, gen, ratio), assess in cand_assessment.items():
            m = assess["metrics"]
            ks = m["mean_ks_stat"] if m["mean_ks_stat"] is not None else 1.0
            tvd = m["mean_cat_tvd"] if m["mean_cat_tvd"] is not None else 0.0
            corr = m["mean_corr_mae"] if m["mean_corr_mae"] is not None else 0.0
            fid_err = round(ks + tvd + corr, 4)
            rankings.append({
                "scarcity_level": sc,
                "generator": gen,
                "synthetic_ratio": ratio,
                "classifier": None,
                "n_runs": 1,
                "baseline_mean": None,
                "augmented_mean": None,
                "delta_mean": None,
                "delta_std": None,
                "ci_low": None,
                "ci_high": None,
                "fidelity_error_score": fid_err,
                "eligible": assess["eligible"],
                "quality_status": assess["overall_status"],
                "quality_verdict": assess["quality_verdict"],
                "privacy_verdict": assess["privacy_verdict"],
                "reasons": assess["reasons"],
                "diagnostics_summary": m,
            })
        rankings.sort(key=lambda r: (not r["eligible"], r["fidelity_error_score"]))
        for idx, r in enumerate(rankings, start=1):
            r["rank"] = idx

        eligible = [r for r in rankings if r["eligible"]]
        selected = eligible[0] if eligible else None
        policy = "targetless_fidelity_and_quality_min_error"
        explanation = (
            f"Selected {selected['generator']} (fidelity error {selected['fidelity_error_score']:.4f}; "
            f"quality={selected['quality_verdict']}, privacy={selected['privacy_verdict']}). "
            "Predictive utility was not evaluated because no target column was provided."
            if selected
            else "No candidate currently meets the required quality criteria."
        )
        return {
            "mode": mode,
            "selection_policy": policy,
            "evaluation_version": EVALUATION_VERSION,
            "selected_candidate": selected,
            "per_classifier": {},
            "rankings": rankings,
            "explanation": explanation,
        }

    # Supervised mode (Augmentation Lab or Standalone Studio with TSTR)
    groups: dict[tuple[float, str, float, str], list[dict[str, Any]]] = {}
    for j in jobs:
        if j["generator_name"] is not None and j["status"] == "COMPLETED":
            key = (
                float(j["scarcity_level"]),
                str(j["generator_name"]),
                float(j["synthetic_ratio"] or 1.0),
                j["classifier_name"],
            )
            val = job_metrics.get(j["id"], {}).get(primary_metric)
            base_val = baseline_map.get((float(j["scarcity_level"]), int(j["repetition_index"]), j["classifier_name"]))
            if val is not None and base_val is not None:
                groups.setdefault(key, []).append({
                    "job_id": j["id"],
                    "repetition_index": j["repetition_index"],
                    "baseline": base_val,
                    "augmented": val,
                    "delta": val - base_val,
                })

    for (sc, gen, ratio, clf), items in groups.items():
        unc = compute_uncertainty([x["delta"] for x in items])
        aug_unc = compute_uncertainty([x["augmented"] for x in items])
        base_unc = compute_uncertainty([x["baseline"] for x in items])
        assess = cand_assessment.get((sc, gen, ratio), {
            "overall_status": "REVIEW REQUIRED",
            "quality_verdict": "REVIEW REQUIRED",
            "privacy_verdict": "REVIEW REQUIRED",
            "eligible": False,
            "reasons": ["Missing diagnostics."],
            "metrics": {},
        })
        rankings.append({
            "scarcity_level": sc,
            "generator": gen,
            "synthetic_ratio": ratio,
            "classifier": clf,
            "n_runs": len(items),
            "baseline_mean": base_unc["mean"],
            "augmented_mean": aug_unc["mean"],
            "delta_mean": unc["mean"],
            "delta_std": unc["std"],
            "ci_low": unc["ci_low"],
            "ci_high": unc["ci_high"],
            "eligible": assess["eligible"],
            "quality_status": assess["overall_status"],
            "quality_verdict": assess["quality_verdict"],
            "privacy_verdict": assess["privacy_verdict"],
            "reasons": assess["reasons"],
            "diagnostics_summary": assess["metrics"],
            "supporting_job_ids": [x["job_id"] for x in items],
        })

    def _score_key(r: dict[str, Any]) -> tuple[bool, float]:
        # In standalone TSTR, rank by highest synthetic-trained validation score (augmented_mean)
        # In augmentation, rank by highest delta_mean over real-only baseline
        primary_score = (r["augmented_mean"] if mode == "standalone" else r["delta_mean"])
        return (not r["eligible"], -(primary_score if primary_score is not None else -999.0))

    rankings.sort(key=_score_key)
    for idx, r in enumerate(rankings, start=1):
        r["rank"] = idx

    # Best eligible candidate per classifier
    for r in rankings:
        clf = str(r["classifier"])
        if r["eligible"] and clf not in per_classifier:
            per_classifier[clf] = r

    eligible_rows = [r for r in rankings if r["eligible"]]
    selected_candidate: dict[str, Any] | None = None
    if not eligible_rows:
        policy = f"{mode}_validation_{primary_metric}_constrained"
        explanation = "No candidate currently meets the required quality criteria."
    elif preferred_classifier and preferred_classifier in per_classifier:
        selected_candidate = per_classifier[preferred_classifier]
        policy = f"{mode}_preferred_classifier_{preferred_classifier}_{primary_metric}"
        explanation = (
            f"Selected {selected_candidate['generator']} ({selected_candidate['synthetic_ratio']}x) for {preferred_classifier} "
            f"based on validation {primary_metric.upper()} ({selected_candidate['augmented_mean']:.4f}, "
            f"delta {selected_candidate['delta_mean']:+.4f} vs real-only {selected_candidate['baseline_mean']:.4f})."
        )
    else:
        # Aggregate average validation rank across classifiers per (scarcity, generator, ratio)
        by_cand: dict[tuple[float, str, float], list[dict[str, Any]]] = {}
        for r in eligible_rows:
            by_cand.setdefault((r["scarcity_level"], r["generator"], r["synthetic_ratio"]), []).append(r)

        best_agg_score = float("inf")
        best_cand_key: tuple[float, str, float] | None = None
        for ckey, rows in by_cand.items():
            avg_rank = sum(x["rank"] for x in rows) / len(rows)
            if avg_rank < best_agg_score:
                best_agg_score = avg_rank
                best_cand_key = ckey

        if best_cand_key is not None:
            cand_rows = by_cand[best_cand_key]
            # Pick the top-ranked classifier row for display while noting aggregate rank
            selected_candidate = cand_rows[0]
            policy = f"{mode}_aggregate_validation_rank_{primary_metric}"
            explanation = (
                f"Selected {selected_candidate['generator']} ({selected_candidate['synthetic_ratio']}x) via aggregate validation rank "
                f"across {len(cand_rows)} classifier(s); best on {selected_candidate['classifier']} with "
                f"{primary_metric.upper()}={selected_candidate['augmented_mean']:.4f} (delta {selected_candidate['delta_mean']:+.4f})."
            )
        else:
            policy = f"{mode}_validation_{primary_metric}_constrained"
            explanation = "No candidate currently meets the required quality criteria."

    return {
        "mode": mode,
        "selection_policy": policy,
        "evaluation_version": EVALUATION_VERSION,
        "selected_candidate": selected_candidate,
        "per_classifier": per_classifier,
        "rankings": rankings,
        "explanation": explanation,
    }


def evaluate_recommendations(
    run: dict[str, Any],
    jobs: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    primary_metric: str = "f1",
    thresholds: dict[str, float] | None = None,
    mode: str = "augmentation",
    has_target: bool = True,
) -> dict[str, Any]:
    """Produce separate deterministic verdicts for utility, quality/fidelity, and privacy."""
    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    sel = select_candidates(
        run=run,
        jobs=jobs,
        metrics=metrics,
        diagnostics=diagnostics,
        mode=mode,
        has_target=has_target,
        primary_metric=primary_metric,
        thresholds=cfg,
    )
    strategy_summaries = sel["rankings"]
    best_strategy = sel["selected_candidate"]

    # Check overall quality & privacy diagnostics across completed jobs
    invalid_rates: list[float] = []
    exact_match_rates: list[float] = []
    dcr_ratios: list[float] = []
    ks_stats: list[float] = []

    for d in diagnostics:
        val = d["value"]
        if d["dimension"] == "quality" and isinstance(val, dict):
            if val.get("invalid_record_rate") is not None:
                invalid_rates.append(float(val["invalid_record_rate"]))
        elif d["dimension"] == "privacy" and isinstance(val, dict):
            if val.get("exact_real_match_rate") is not None:
                exact_match_rates.append(float(val["exact_real_match_rate"]))
            if val.get("dcr_train_to_test_ratio") is not None:
                dcr_ratios.append(float(val["dcr_train_to_test_ratio"]))
        elif d["dimension"] == "fidelity" and isinstance(val, dict):
            if val.get("mean_ks_stat") is not None:
                ks_stats.append(float(val["mean_ks_stat"]))

    if not invalid_rates and not ks_stats:
        quality_status = "INSUFFICIENT EVIDENCE"
        quality_reasons = ["No completed quality or fidelity diagnostics were recorded."]
    else:
        max_inv = max(invalid_rates) if invalid_rates else 0.0
        mean_ks = mean(ks_stats) if ks_stats else None
        if max_inv > cfg["max_invalid_rate"]:
            quality_status = "REVIEW REQUIRED"
            quality_reasons = [
                f"Maximum invalid/out-of-range record rate ({max_inv:.2%}) exceeded threshold ({cfg['max_invalid_rate']:.2%})."
            ]
        else:
            quality_status = "ACCEPTABLE FOR TESTED CHECKS"
            quality_reasons = [
                f"Invalid/out-of-range rate <= {max_inv:.2%} (threshold <= {cfg['max_invalid_rate']:.2%})."
                + (f" Mean univariate KS distance: {mean_ks:.4f}." if mean_ks is not None else "")
            ]

    if not exact_match_rates and not dcr_ratios:
        privacy_status = "INSUFFICIENT EVIDENCE"
        privacy_reasons = ["No empirical privacy diagnostics were recorded."]
    else:
        max_exact = max(exact_match_rates) if exact_match_rates else 0.0
        min_dcr = min(dcr_ratios) if dcr_ratios else 1.0
        concerns = []
        if max_exact > cfg["max_exact_match_rate"]:
            concerns.append(
                f"Exact training match rate ({max_exact:.2%}) exceeded threshold ({cfg['max_exact_match_rate']:.2%})."
            )
        if min_dcr < cfg["min_dcr_ratio"]:
            concerns.append(
                f"Minimum DCR train/reference ratio ({min_dcr:.3f}) is below threshold ({cfg['min_dcr_ratio']:.2f}), indicating at least one candidate sits closer to training rows than reference rows."
            )
        if concerns:
            privacy_status = "POTENTIAL PRIVACY CONCERN"
            privacy_reasons = concerns
        else:
            privacy_status = "NO MAJOR ISSUE DETECTED BY IMPLEMENTED CHECKS"
            privacy_reasons = [
                f"Exact training match rate <= {max_exact:.2%} and DCR ratio >= {min_dcr:.3f}. Note: empirical DCR and exact-match checks are not a formal differential-privacy guarantee."
            ]

    if not has_target:
        utility_verdict = "UNAVAILABLE (NO TARGET)"
        utility_reasons = ["No prediction target column was configured; predictive utility was not evaluated."]
    elif not strategy_summaries:
        utility_verdict = "INSUFFICIENT EVIDENCE"
        utility_reasons = ["No completed baseline-to-augmented comparison pairs were found."]
    elif best_strategy is None:
        utility_verdict = "DO NOT AUGMENT"
        utility_reasons = ["No candidate met the required quality and privacy criteria."]
    else:
        delta_m = best_strategy["delta_mean"] or 0.0
        ci_low = best_strategy["ci_low"]
        n_runs = best_strategy["n_runs"]

        if best_strategy["quality_verdict"] != "PASS":
            utility_verdict = "CAUTION"
            utility_reasons = [
                f"Top candidate ({best_strategy['generator']}) showed {delta_m:+.4f} {primary_metric.upper()}, but data quality checks require review."
            ]
        elif mode == "standalone":
            # In Standalone TSTR, synthetic-only is expected to approach real-only (>= -0.05 is strong)
            if delta_m >= -0.03:
                utility_verdict = "PROMISING"
                utility_reasons = [
                    f"Standalone TSTR {primary_metric.upper()} for {best_strategy['generator']} ({best_strategy['augmented_mean']:.4f}) closely tracks real-only ({best_strategy['baseline_mean']:.4f}, delta {delta_m:+.4f})."
                ]
            else:
                utility_verdict = "CAUTION"
                utility_reasons = [
                    f"Standalone TSTR {primary_metric.upper()} ({best_strategy['augmented_mean']:.4f}) trails real-only baseline ({best_strategy['baseline_mean']:.4f}) by {delta_m:+.4f}."
                ]
        elif delta_m <= 0.0:
            utility_verdict = "DO NOT AUGMENT"
            utility_reasons = [
                f"Best tested configuration ({best_strategy['generator']} on {best_strategy['classifier']}) yielded {delta_m:+.4f} {primary_metric.upper()}; real-only training performed as well or better."
            ]
        elif n_runs < cfg["min_repetitions"]:
            utility_verdict = "CAUTION"
            utility_reasons = [
                f"Single-repetition run ({n_runs} < {int(cfg['min_repetitions'])} minimum repetitions) observed {delta_m:+.4f} {primary_metric.upper()} for {best_strategy['generator']}. Repeat with multiple seeds before concluding robustness."
            ]
        elif delta_m >= cfg["min_practical_delta"] and (ci_low is None or ci_low > 0.0):
            utility_verdict = "PROMISING"
            utility_reasons = [
                f"{best_strategy['generator']} ({best_strategy['synthetic_ratio']}x) improved mean {primary_metric.upper()} by {delta_m:+.4f} on {best_strategy['classifier']} at {int(best_strategy['scarcity_level']*100)}% availability across {n_runs} repetitions (95% CI [{ci_low:+.4f}, {best_strategy['ci_high']:+.4f}])."
            ]
        else:
            utility_verdict = "CAUTION"
            utility_reasons = [
                f"Improvement of {delta_m:+.4f} {primary_metric.upper()} is small or its uncertainty interval spans zero (95% CI [{ci_low}, {best_strategy['ci_high']}])."
            ]

    if not has_target:
        narrative = (
            f"Standalone targetless synthesis completed. {sel['explanation']} "
            f"Quality status: {quality_status}. Privacy-risk status: {privacy_status}."
        )
    elif best_strategy:
        scarcity_pct = int(round(best_strategy["scarcity_level"] * 100))
        delta = best_strategy["delta_mean"] or 0.0
        if utility_verdict == "DO NOT AUGMENT":
            lead = (
                f"Recommendation: Do not augment. {best_strategy['generator']} ({best_strategy['synthetic_ratio']}x) on "
                f"{best_strategy['classifier']} at {scarcity_pct}% training-data availability lowered mean {primary_metric.upper()} by {delta:+.4f} "
                f"across {best_strategy['n_runs']} run(s), so real-only training performed better."
            )
        else:
            lead = (
                f"Recommendation: {utility_verdict}. {best_strategy['generator']} ({best_strategy['synthetic_ratio']}x) on "
                f"{best_strategy['classifier']} at {scarcity_pct}% availability achieved mean {primary_metric.upper()}={best_strategy['augmented_mean']:.4f} "
                f"({delta:+.4f} vs real-only) across {best_strategy['n_runs']} run(s)."
            )
        qual_phrase = (
            "Data quality/fidelity passed tested checks"
            if quality_status == "ACCEPTABLE FOR TESTED CHECKS"
            else "Data quality/fidelity flagged warnings"
        )
        priv_phrase = (
            "no major privacy issues were detected by implemented checks (not a formal privacy guarantee)"
            if privacy_status == "NO MAJOR ISSUE DETECTED BY IMPLEMENTED CHECKS"
            else "empirical privacy checks flagged a potential concern (not a formal privacy guarantee)"
        )
        narrative = f"{lead} {qual_phrase}, and {priv_phrase}."
    else:
        narrative = sel["explanation"]

    return {
        "mode": mode,
        "has_target": has_target,
        "primary_metric": primary_metric,
        "thresholds": cfg,
        "utility_verdict": utility_verdict,
        "utility_reasons": utility_reasons,
        "quality_fidelity_status": quality_status,
        "quality_reasons": quality_reasons,
        "privacy_risk_status": privacy_status,
        "privacy_reasons": privacy_reasons,
        "recommended_strategy": best_strategy,
        "per_classifier": sel["per_classifier"],
        "selection_policy": sel["selection_policy"],
        "evaluation_version": sel["evaluation_version"],
        "all_strategies": strategy_summaries,
        "conclusion_narrative": narrative,
        "is_demo": bool(run.get("is_demo")),
    }
