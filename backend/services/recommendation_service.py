"""Deterministic rule-based recommendation engine (Section 6 of guideline.md)."""

from statistics import mean, stdev
from typing import Any


DEFAULT_THRESHOLDS = {
    "min_practical_delta": 0.015,
    "min_repetitions": 2,
    "max_invalid_rate": 0.05,
    "max_exact_match_rate": 0.05,
    "min_dcr_ratio": 0.70,
}


def compute_uncertainty(values: list[float]) -> dict[str, Any]:
    """Compute mean, std, and 95% normal-approx CI for repeated runs."""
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


def evaluate_recommendations(
    run: dict[str, Any],
    jobs: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    primary_metric: str = "f1",
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Produce separate deterministic verdicts for utility, quality/fidelity, and privacy."""
    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}

    # Index metrics by job_id
    job_metrics: dict[str, dict[str, float]] = {}
    for m in metrics:
        if m["metric_value"] is not None:
            job_metrics.setdefault(m["run_job_id"], {})[m["metric_name"]] = float(m["metric_value"])

    # Index baseline metric by (scarcity_level, repetition_index, classifier_name)
    baseline_map: dict[tuple[float, int, str], float] = {}
    for j in jobs:
        if j["generator_name"] is None and j["status"] == "COMPLETED":
            val = job_metrics.get(j["id"], {}).get(primary_metric)
            if val is not None:
                baseline_map[(float(j["scarcity_level"]), int(j["repetition_index"]), j["classifier_name"])] = val

    # Group augmented jobs by (scarcity_level, generator_name, synthetic_ratio, classifier_name)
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
                groups.setdefault(key, []).append(
                    {
                        "job_id": j["id"],
                        "repetition_index": j["repetition_index"],
                        "baseline": base_val,
                        "augmented": val,
                        "delta": val - base_val,
                    }
                )

    strategy_summaries: list[dict[str, Any]] = []
    for (scarcity, gen, ratio, clf), items in groups.items():
        deltas = [x["delta"] for x in items]
        unc = compute_uncertainty(deltas)
        aug_unc = compute_uncertainty([x["augmented"] for x in items])
        base_unc = compute_uncertainty([x["baseline"] for x in items])
        strategy_summaries.append(
            {
                "scarcity_level": scarcity,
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
                "supporting_job_ids": [x["job_id"] for x in items],
            }
        )

    # Check data quality & privacy diagnostics across completed augmented jobs
    invalid_rates: list[float] = []
    exact_match_rates: list[float] = []
    dcr_ratios: list[float] = []
    ks_stats: list[float] = []

    for d in diagnostics:
        val = d["value"]
        if d["dimension"] == "quality" and isinstance(val, dict):
            if "invalid_record_rate" in val and val["invalid_record_rate"] is not None:
                invalid_rates.append(float(val["invalid_record_rate"]))
        elif d["dimension"] == "privacy" and isinstance(val, dict):
            if "exact_real_match_rate" in val and val["exact_real_match_rate"] is not None:
                exact_match_rates.append(float(val["exact_real_match_rate"]))
            if "dcr_train_to_test_ratio" in val and val["dcr_train_to_test_ratio"] is not None:
                dcr_ratios.append(float(val["dcr_train_to_test_ratio"]))
        elif d["dimension"] == "fidelity" and isinstance(val, dict):
            if "mean_ks_stat" in val and val["mean_ks_stat"] is not None:
                ks_stats.append(float(val["mean_ks_stat"]))

    # 1. Data quality / fidelity verdict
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

    # 2. Privacy-risk verdict (separate from utility!)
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
                f"Minimum DCR train/reference ratio ({min_dcr:.3f}) is below threshold ({cfg['min_dcr_ratio']:.2f}), indicating synthetic rows may sit closer to training rows than reference rows."
            )
        if concerns:
            privacy_status = "POTENTIAL PRIVACY CONCERN"
            privacy_reasons = concerns
        else:
            privacy_status = "NO MAJOR ISSUE DETECTED BY IMPLEMENTED CHECKS"
            privacy_reasons = [
                f"Exact training match rate <= {max_exact:.2%} and DCR ratio >= {min_dcr:.3f}. Note: empirical DCR and exact-match checks are not a formal differential-privacy guarantee."
            ]

    # 3. Utility verdict + best scoped strategy
    if not strategy_summaries:
        utility_verdict = "INSUFFICIENT EVIDENCE"
        utility_reasons = ["No completed baseline-to-augmented comparison pairs were found."]
        best_strategy = None
    else:
        strategy_summaries.sort(key=lambda s: (s["delta_mean"] if s["delta_mean"] is not None else -999.0), reverse=True)
        best = strategy_summaries[0]
        delta_m = best["delta_mean"] or 0.0
        ci_low = best["ci_low"]
        n_runs = best["n_runs"]

        if quality_status == "REVIEW REQUIRED":
            utility_verdict = "CAUTION"
            utility_reasons = [
                f"Top strategy ({best['generator']} @ {int(best['scarcity_level']*100)}% scarcity, {best['synthetic_ratio']}x) showed {delta_m:+.4f} {primary_metric.upper()}, but data quality checks require review."
            ]
        elif delta_m <= 0.0:
            utility_verdict = "DO NOT AUGMENT"
            utility_reasons = [
                f"Best tested configuration ({best['generator']} on {best['classifier']}) yielded {delta_m:+.4f} {primary_metric.upper()}; real-only training performed as well or better."
            ]
        elif n_runs < cfg["min_repetitions"]:
            utility_verdict = "CAUTION"
            utility_reasons = [
                f"Single-repetition run ({n_runs} < {int(cfg['min_repetitions'])} minimum repetitions) observed {delta_m:+.4f} {primary_metric.upper()} for {best['generator']}. Repeat with multiple seeds before concluding robustness."
            ]
        elif delta_m >= cfg["min_practical_delta"] and (ci_low is None or ci_low > 0.0):
            utility_verdict = "PROMISING"
            utility_reasons = [
                f"{best['generator']} ({best['synthetic_ratio']}x) improved mean {primary_metric.upper()} by {delta_m:+.4f} on {best['classifier']} at {int(best['scarcity_level']*100)}% scarcity across {n_runs} repetitions (95% CI [{ci_low:+.4f}, {best['ci_high']:+.4f}])."
            ]
        else:
            utility_verdict = "CAUTION"
            utility_reasons = [
                f"Improvement of {delta_m:+.4f} {primary_metric.upper()} is small or its uncertainty interval spans zero (95% CI [{ci_low}, {best['ci_high']}])."
            ]
        best_strategy = best

    # Deterministic plain-language conclusion
    if best_strategy:
        scarcity_pct = int(round(best_strategy["scarcity_level"] * 100))
        delta = best_strategy["delta_mean"]
        if utility_verdict == "DO NOT AUGMENT":
            lead = (
                f"Recommendation: Do not augment. {best_strategy['generator']} ({best_strategy['synthetic_ratio']}x) on "
                f"{best_strategy['classifier']} at {scarcity_pct}% real data lowered mean {primary_metric.upper()} by {delta:+.4f} "
                f"across {best_strategy['n_runs']} run(s), so real-only training performed better."
            )
        elif delta >= 0:
            lead = (
                f"Recommendation: {utility_verdict}. {best_strategy['generator']} ({best_strategy['synthetic_ratio']}x) on "
                f"{best_strategy['classifier']} at {scarcity_pct}% real data improved mean {primary_metric.upper()} by {delta:+.4f} "
                f"across {best_strategy['n_runs']} run(s)."
            )
        else:
            lead = (
                f"Recommendation: {utility_verdict}. {best_strategy['generator']} ({best_strategy['synthetic_ratio']}x) on "
                f"{best_strategy['classifier']} at {scarcity_pct}% real data changed mean {primary_metric.upper()} by {delta:+.4f} "
                f"across {best_strategy['n_runs']} run(s)."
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
        narrative = "Insufficient completed runs to form a scoped recommendation."

    return {
        "primary_metric": primary_metric,
        "thresholds": cfg,
        "utility_verdict": utility_verdict,
        "utility_reasons": utility_reasons,
        "quality_fidelity_status": quality_status,
        "quality_reasons": quality_reasons,
        "privacy_risk_status": privacy_status,
        "privacy_reasons": privacy_reasons,
        "recommended_strategy": best_strategy,
        "all_strategies": strategy_summaries,
        "conclusion_narrative": narrative,
        "is_demo": bool(run.get("is_demo")),
    }
