"""Experiment configuration validation, execution matrix calculation, and persistence."""

import hashlib
import json
from typing import Any

import pandas as pd

from backend.persistence.repository import Repository
from src.config import ExperimentConfig


SUPPORTED_GENERATORS = ("gaussian_copula", "ctgan", "tvae", "smote")
SUPPORTED_CLASSIFIERS = ("logistic_regression", "random_forest", "xgboost")
SUPPORTED_METRICS = ("f1", "pr_auc", "roc_auc", "accuracy", "precision", "recall")


class ExperimentValidationError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


class ExperimentService:
    """Validates and creates reproducible binary-classification scarcity experiments."""

    def __init__(self, repo: Repository, config: ExperimentConfig | None = None) -> None:
        self.repo = repo
        self.config = config or ExperimentConfig()

    def validate_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        version_id = str(payload.get("dataset_version_id", "")).strip()
        version = self.repo.get_dataset_version(version_id)
        if not version:
            raise ExperimentValidationError("VERSION_NOT_FOUND", "Selected dataset version does not exist.")

        name = str(payload.get("name", "")).strip()
        if not name:
            raise ExperimentValidationError("MISSING_NAME", "Experiment name is required.")

        target_col = str(payload.get("target_column", "")).strip()
        df = pd.read_csv(version["file_path"])
        if not target_col or target_col not in df.columns:
            raise ExperimentValidationError("INVALID_TARGET", f"Target column '{target_col}' is not in dataset.")

        unique_vals = df[target_col].dropna().unique().tolist()
        if len(unique_vals) != 2:
            raise ExperimentValidationError(
                "NOT_BINARY_TARGET",
                f"Release 1 supports binary classification only. '{target_col}' has {len(unique_vals)} unique values.",
                {"unique_count": len(unique_vals)},
            )

        positive_class = str(payload.get("positive_class", "")).strip()
        if positive_class not in [str(v) for v in unique_vals]:
            raise ExperimentValidationError(
                "INVALID_POSITIVE_CLASS",
                f"Positive class '{positive_class}' must match one of the target values: {[str(v) for v in unique_vals]}.",
            )

        excluded_cols = [str(c) for c in payload.get("excluded_columns", []) if c != target_col]
        detected_ids = [
            c for c in version.get("profile", {}).get("overview", {}).get("identifier_columns", [])
            if c != target_col and c not in excluded_cols
        ]
        auto_excluded_ids: list[str] = []
        if payload.get("auto_exclude_identifiers", True) and detected_ids:
            excluded_cols.extend(detected_ids)
            auto_excluded_ids = detected_ids

        scarcity_levels = sorted({round(float(x), 4) for x in payload.get("scarcity_levels", [0.1, 0.25, 0.5, 0.75])})
        if not scarcity_levels or any(s < 0.05 or s > 0.95 for s in scarcity_levels):
            raise ExperimentValidationError(
                "INVALID_SCARCITY",
                "Scarcity levels must be between 0.05 (5%) and 0.95 (95%).",
            )
        academic_default = [0.1, 0.25, 0.5, 0.75]
        scarcity_schedule_type = "academic_default" if scarcity_levels == academic_default else "custom"

        generators = list(dict.fromkeys(payload.get("generators", ["gaussian_copula"])))
        if not generators or any(g not in SUPPORTED_GENERATORS for g in generators):
            raise ExperimentValidationError(
                "INVALID_GENERATORS",
                f"Supported generators are {list(SUPPORTED_GENERATORS)}.",
            )

        ratios = sorted({round(float(x), 3) for x in payload.get("synthetic_ratios", [1.0])})
        if not ratios or any(r < 0.25 or r > 5.0 for r in ratios):
            raise ExperimentValidationError(
                "INVALID_RATIOS",
                "Synthetic-to-real ratios must be between 0.25x and 5.0x.",
            )

        classifiers = list(dict.fromkeys(payload.get("classifiers", ["random_forest"])))
        if not classifiers or any(c not in SUPPORTED_CLASSIFIERS for c in classifiers):
            raise ExperimentValidationError(
                "INVALID_CLASSIFIERS",
                f"Supported classifiers are {list(SUPPORTED_CLASSIFIERS)}.",
            )

        repetitions = int(payload.get("repetitions", 3))
        if repetitions < 1 or repetitions > 10:
            raise ExperimentValidationError("INVALID_REPETITIONS", "Repetitions must be between 1 and 10.")

        epochs = int(payload.get("epochs", 50))
        if epochs < 5 or epochs > 300:
            raise ExperimentValidationError("INVALID_EPOCHS", "Generator epochs must be between 5 and 300.")

        primary_metric = str(payload.get("primary_metric", "f1"))
        if primary_metric not in SUPPORTED_METRICS:
            raise ExperimentValidationError("INVALID_METRIC", f"Primary metric must be one of {list(SUPPORTED_METRICS)}.")

        balancing_mode = str(payload.get("balancing_mode", "preserve"))
        if balancing_mode not in ("preserve", "minority_50_50"):
            raise ExperimentValidationError("INVALID_BALANCING", "Balancing mode must be 'preserve' or 'minority_50_50'.")

        master_seed = int(payload.get("master_seed", 42))

        # Execution matrix calculation (real-only baselines are NOT multiplied by ratios)
        n_baseline = len(scarcity_levels) * len(classifiers) * repetitions
        n_augmented = len(scarcity_levels) * len(generators) * len(ratios) * len(classifiers) * repetitions
        total_jobs = n_baseline + n_augmented

        dev_rows = int(round(len(df) * 0.8 * 0.8))  # 80% dev, ~80% train fold
        expected_counts = []
        for s in scarcity_levels:
            n_real = max(2, int(round(dev_rows * s)))
            expected_counts.append(
                {
                    "scarcity_level": s,
                    "approx_real_train_rows": n_real,
                    "requested_synth_by_ratio": {str(r): max(1, int(round(r * n_real))) for r in ratios},
                }
            )

        warnings: list[str] = []
        if auto_excluded_ids:
            warnings.append(f"Auto-excluded identifier column(s) to prevent target/memorisation leakage: {', '.join(auto_excluded_ids)}.")
        if scarcity_schedule_type == "custom":
            warnings.append("Custom scarcity schedule selected (approved synopsis default is 10%, 25%, 50%, 75%).")
        if total_jobs > 60:
            warnings.append(f"Large execution matrix ({total_jobs} jobs). Consider fewer ratios or repetitions for quick feedback.")
        if ("ctgan" in generators or "tvae" in generators) and epochs >= 100 and n_augmented > 12:
            warnings.append("CTGAN/TVAE training at >=100 epochs across many conditions may take several minutes on CPU.")

        normalized_config = {
            "excluded_columns": excluded_cols,
            "scarcity_levels": scarcity_levels,
            "scarcity_schedule_type": scarcity_schedule_type,
            "split_composite_bp": bool(payload.get("split_composite_bp", True)),
            "generators": generators,
            "synthetic_ratios": ratios,
            "balancing_mode": balancing_mode,
            "classifiers": classifiers,
            "repetitions": repetitions,
            "epochs": epochs,
            "primary_metric": primary_metric,
            "master_seed": master_seed,
            "test_size": 0.20,
            "val_size_within_dev": 0.20,
            "threshold_policy": "fixed_0.5",
        }

        return {
            "valid": True,
            "dataset_version": version,
            "project_id": payload.get("project_id") or self.repo.get_dataset(version["dataset_id"])["project_id"],
            "name": name,
            "description": str(payload.get("description", "")).strip(),
            "target_column": target_col,
            "positive_class": positive_class,
            "configuration": normalized_config,
            "execution_matrix": {
                "baseline_jobs": n_baseline,
                "augmented_jobs": n_augmented,
                "total_jobs": total_jobs,
                "expected_counts": expected_counts,
                "protocol": "80% development / 20% sealed final test; repeated stratified 80/20 train/validation within development.",
            },
            "warnings": warnings,
        }

    def create_validated_experiment(self, payload: dict[str, Any]) -> dict[str, Any]:
        validated = self.validate_config(payload)
        cfg_json = json.dumps(validated["configuration"], sort_keys=True)
        cfg_hash = hashlib.sha256(cfg_json.encode("utf-8")).hexdigest()[:12]
        exp = self.repo.create_experiment(
            project_id=validated["project_id"],
            dataset_version_id=validated["dataset_version"]["id"],
            name=validated["name"],
            description=validated["description"],
            target_column=validated["target_column"],
            positive_class=validated["positive_class"],
            configuration=validated["configuration"],
            configuration_hash=cfg_hash,
        )
        return {
            "experiment": exp,
            "execution_matrix": validated["execution_matrix"],
            "warnings": validated["warnings"],
        }
