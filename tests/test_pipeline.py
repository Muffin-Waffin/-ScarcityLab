"""Unit and integration tests for the synthetic data scarcity pipeline."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data_loader import load_dataset
from src.evaluate_fidelity import evaluate_statistical_fidelity
from src.evaluate_privacy import evaluate_quality_and_privacy
from src.evaluate_utility import evaluate_classifier
from src.explainability import compute_shap_importance
from src.generators import generate_synthetic_data
from src.models import build_classifier
from src.preprocessing import (
    create_scarcity_splits,
    get_feature_types,
    impute_and_clip_for_generation,
)


@pytest.fixture(scope="module")
def breast_cancer_df(tmp_path_factory: pytest.TempPathFactory) -> tuple[pd.DataFrame, str]:
    """Load the offline breast_cancer dataset once for module-level tests."""
    raw_dir = tmp_path_factory.mktemp("raw_data")
    return load_dataset("breast_cancer", raw_dir)


@pytest.fixture(scope="module")
def mixed_df() -> tuple[pd.DataFrame, str]:
    """Create a small deterministic mixed-type binary classification dataset."""
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame(
        {
            "num_a": rng.normal(10.0, 2.5, size=n),
            "num_b": rng.uniform(0.0, 100.0, size=n),
            "cat_a": rng.choice(["low", "med", "high"], size=n, p=[0.5, 0.3, 0.2]),
            "target": rng.choice([0, 1], size=n, p=[0.7, 0.3]),
        }
    )
    return df, "target"


# ---------------------------------------------------------------------------
# 1. data_loader.py
# ---------------------------------------------------------------------------


def test_load_dataset_breast_cancer_offline_and_cached(tmp_path: Path) -> None:
    df1, target_col = load_dataset("breast_cancer", tmp_path)
    assert target_col == "target"
    assert not df1.empty
    assert set(df1[target_col].unique()) == {0, 1}
    # Minority class should be 1 (malignant ~37%)
    assert 0.2 < df1[target_col].mean() < 0.5

    cache_file = tmp_path / "breast_cancer.csv"
    assert cache_file.exists()

    # Second call should load from cache identically
    df2, target_col2 = load_dataset("breast_cancer", tmp_path)
    assert target_col2 == target_col
    assert df2.shape == df1.shape
    pd.testing.assert_frame_equal(df1, df2)


def test_load_dataset_unsupported_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported dataset"):
        load_dataset("nonexistent_dataset", tmp_path)


# ---------------------------------------------------------------------------
# 2. preprocessing.py
# ---------------------------------------------------------------------------


def test_create_scarcity_splits_stratification_and_no_overlap() -> None:
    rng = np.random.default_rng(123)
    n = 200
    df = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "feat": rng.normal(size=n),
            "target": np.array([0] * 140 + [1] * 60),
        }
    )
    split = create_scarcity_splits(
        df,
        target_col="target",
        test_size=0.20,
        scarcity_levels=(0.10, 0.25, 0.50, 0.75),
        random_seed=42,
    )

    assert len(split.test_df) == 40
    assert len(split.train_pool) == 160

    # Strictly no overlap between train_pool and test_df
    train_ids = set(split.train_pool["row_id"])
    test_ids = set(split.test_df["row_id"])
    assert train_ids.isdisjoint(test_ids)
    assert len(train_ids | test_ids) == n

    # Stratification preserved in train_pool, test_df, and every scarcity subset
    base_rate = df["target"].mean()
    assert abs(split.test_df["target"].mean() - base_rate) < 0.05
    assert abs(split.train_pool["target"].mean() - base_rate) < 0.05

    for frac, sub in split.subsets.items():
        expected_len = int(round(len(split.train_pool) * frac))
        assert abs(len(sub) - expected_len) <= 1
        assert set(sub["row_id"]).issubset(train_ids)
        assert set(sub["row_id"]).isdisjoint(test_ids)
        assert abs(sub["target"].mean() - base_rate) < 0.10


def test_impute_and_clip_for_generation_leak_free() -> None:
    train_df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, np.nan],
            "cat": ["a", "a", "b", "b"],
            "target": [0, 1, 0, 1],
        }
    )
    test_df = pd.DataFrame(
        {
            "x": [100.0, np.nan, 200.0],
            "cat": ["a", "b", "a"],
            "target": [0, 1, 0],
        }
    )

    train_clean, test_clean = impute_and_clip_for_generation(
        train_df, test_df, target_col="target"
    )

    # Original DataFrames must not be mutated
    assert train_df["x"].isna().sum() == 1
    assert test_df["x"].isna().sum() == 1

    # Train median is 2.0; test median would have been 150.0 if leaked
    assert train_clean["x"].isna().sum() == 0
    assert test_clean["x"].isna().sum() == 0
    assert train_clean.loc[3, "x"] == pytest.approx(2.0)
    assert test_clean.loc[1, "x"] == pytest.approx(2.0)
    assert pd.api.types.is_integer_dtype(train_clean["target"])
    assert pd.api.types.is_integer_dtype(test_clean["target"])


def test_get_feature_types(mixed_df: tuple[pd.DataFrame, str]) -> None:
    df, target_col = mixed_df
    num_cols, cat_cols = get_feature_types(df, target_col)
    assert set(num_cols) == {"num_a", "num_b"}
    assert set(cat_cols) == {"cat_a"}
    assert target_col not in num_cols
    assert target_col not in cat_cols


# ---------------------------------------------------------------------------
# 3. generators.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("generator_name", ["gaussian_copula", "ctgan", "tvae", "smote"])
def test_generate_synthetic_data_smoke(
    mixed_df: tuple[pd.DataFrame, str], generator_name: str
) -> None:
    df, target_col = mixed_df
    train_df = df.iloc[:80].copy()
    synth = generate_synthetic_data(
        train_df=train_df,
        target_col=target_col,
        generator_name=generator_name,
        num_samples=20,
        epochs=2,
        batch_size=20,
        random_seed=42,
    )
    assert len(synth) == 20
    assert list(synth.columns) == list(train_df.columns)
    assert pd.api.types.is_integer_dtype(synth[target_col])
    assert set(synth[target_col].unique()).issubset({0, 1})


def test_generate_synthetic_data_zero_and_invalid(
    mixed_df: tuple[pd.DataFrame, str],
) -> None:
    df, target_col = mixed_df
    empty_synth = generate_synthetic_data(
        train_df=df,
        target_col=target_col,
        generator_name="gaussian_copula",
        num_samples=0,
    )
    assert empty_synth.empty
    assert list(empty_synth.columns) == list(df.columns)

    with pytest.raises(ValueError, match="Unknown generator"):
        generate_synthetic_data(
            train_df=df,
            target_col=target_col,
            generator_name="invalid_gen",
            num_samples=10,
        )


# ---------------------------------------------------------------------------
# 4. models.py & evaluate_utility.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_name", ["logistic_regression", "random_forest", "xgboost"]
)
def test_build_and_evaluate_classifier(
    breast_cancer_df: tuple[pd.DataFrame, str], model_name: str
) -> None:
    df, target_col = breast_cancer_df
    split = create_scarcity_splits(
        df, target_col=target_col, test_size=0.2, scarcity_levels=(0.5,), random_seed=42
    )
    train_df = split.subsets[0.5]
    test_df = split.test_df

    pipe = build_classifier(model_name, train_df, target_col, random_seed=42)
    metrics = evaluate_classifier(pipe, train_df, test_df, target_col)

    expected_keys = {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"}
    assert set(metrics.keys()) == expected_keys
    for val in metrics.values():
        assert isinstance(val, float)
        assert 0.0 <= val <= 1.0
    assert metrics["roc_auc"] > 0.80


def test_build_classifier_unknown_raises(mixed_df: tuple[pd.DataFrame, str]) -> None:
    df, target_col = mixed_df
    with pytest.raises(ValueError, match="Unknown classifier"):
        build_classifier("unknown_model", df, target_col)


def test_evaluate_classifier_single_class_returns_nans(
    mixed_df: tuple[pd.DataFrame, str],
) -> None:
    df, target_col = mixed_df
    train_single = df.copy()
    train_single[target_col] = 0
    pipe = build_classifier("logistic_regression", train_single, target_col)
    metrics = evaluate_classifier(pipe, train_single, df, target_col)
    assert all(np.isnan(v) for v in metrics.values())


# ---------------------------------------------------------------------------
# 5. evaluate_fidelity.py & evaluate_privacy.py
# ---------------------------------------------------------------------------


def test_evaluate_statistical_fidelity_keys_and_ranges(
    mixed_df: tuple[pd.DataFrame, str],
) -> None:
    df, target_col = mixed_df
    train_df = df.iloc[:80].copy()
    synth_df = generate_synthetic_data(
        train_df, target_col, "gaussian_copula", num_samples=40, random_seed=42
    )

    assert evaluate_statistical_fidelity(train_df, train_df.iloc[0:0], target_col) == {}

    res = evaluate_statistical_fidelity(train_df, synth_df, target_col)
    expected_keys = {
        "mean_ks_stat",
        "mean_norm_wasserstein",
        "mean_norm_mean_diff",
        "mean_norm_std_diff",
        "mean_cat_tvd",
        "mean_cat_js_dist",
        "mean_missing_rate_diff",
        "corr_matrix_mae",
        "corr_matrix_frobenius",
        "synth_minority_rate",
        "real_minority_rate",
    }
    assert set(res.keys()) == expected_keys
    assert 0.0 <= res["mean_ks_stat"] <= 1.0
    assert res["mean_norm_wasserstein"] >= 0.0
    assert 0.0 <= res["mean_cat_tvd"] <= 1.0
    assert 0.0 <= res["mean_cat_js_dist"] <= 1.0
    assert res["corr_matrix_mae"] >= 0.0
    assert res["corr_matrix_frobenius"] >= 0.0
    assert 0.0 <= res["synth_minority_rate"] <= 1.0
    assert 0.0 <= res["real_minority_rate"] <= 1.0


def test_evaluate_quality_and_privacy_keys_and_ranges(
    mixed_df: tuple[pd.DataFrame, str],
) -> None:
    df, target_col = mixed_df
    train_df = df.iloc[:80].copy()
    test_df = df.iloc[80:].copy()
    synth_df = generate_synthetic_data(
        train_df, target_col, "gaussian_copula", num_samples=40, random_seed=42
    )

    assert (
        evaluate_quality_and_privacy(train_df, test_df, train_df.iloc[0:0], target_col)
        == {}
    )

    res = evaluate_quality_and_privacy(train_df, test_df, synth_df, target_col)
    expected_keys = {
        "total_synth_records",
        "valid_record_count",
        "invalid_record_count",
        "invalid_record_rate",
        "real_train_internal_dup_rate",
        "synth_internal_dup_rate",
        "exact_real_match_rate",
        "exact_feature_match_rate",
        "dcr_train_median",
        "dcr_train_p05",
        "dcr_test_median",
        "dcr_test_p05",
        "dcr_train_to_test_ratio",
    }
    assert set(res.keys()) == expected_keys
    assert 0.0 <= res["invalid_record_rate"] <= 1.0
    assert 0.0 <= res["synth_internal_dup_rate"] <= 1.0
    assert 0.0 <= res["exact_real_match_rate"] <= 1.0
    assert res["dcr_train_median"] >= 0.0
    assert res["dcr_test_median"] >= 0.0
    assert res["dcr_train_to_test_ratio"] >= 0.0

    # Exact copy of training set should yield exact_real_match_rate == 1.0 and 0 DCR to train
    exact_res = evaluate_quality_and_privacy(train_df, test_df, train_df.copy(), target_col)
    assert exact_res["exact_real_match_rate"] == pytest.approx(1.0)
    assert exact_res["invalid_record_rate"] == pytest.approx(0.0)
    assert exact_res["dcr_train_median"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 6. explainability.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_name", ["logistic_regression", "random_forest", "xgboost"]
)
def test_compute_shap_importance_shapes(
    mixed_df: tuple[pd.DataFrame, str], model_name: str
) -> None:
    df, target_col = mixed_df
    train_df = df.iloc[:80].copy()
    eval_df = df.iloc[80:].copy()

    pipe = build_classifier(model_name, train_df, target_col, random_seed=42)
    pipe.fit(train_df.drop(columns=[target_col]), train_df[target_col])

    imp_df = compute_shap_importance(
        fitted_pipeline=pipe,
        background_df=train_df,
        eval_df=eval_df,
        target_col=target_col,
        model_name=model_name,
        max_samples=30,
    )

    n_transformed = len(pipe.named_steps["preprocessor"].get_feature_names_out())
    assert list(imp_df.columns) == ["feature", "mean_abs_shap"]
    assert len(imp_df) == n_transformed
    assert (imp_df["mean_abs_shap"] >= 0.0).all()
    assert imp_df["mean_abs_shap"].is_monotonic_decreasing


# ---------------------------------------------------------------------------
# 7. pii_scanner.py & minority-only balancing
# ---------------------------------------------------------------------------


def test_pii_scanner_and_actions() -> None:
    from src.pii_scanner import apply_pii_actions, scan_dataframe_for_pii

    df = pd.DataFrame(
        {
            "customer_email": ["a@example.com", "b@example.com", "c@example.com", "d@example.com"],
            "phone_no": ["+15551234567", "+15551234568", "+15551234569", "+15551234570"],
            "age": [25, 34, 41, 29],
            "target": [0, 1, 0, 1],
        }
    )
    scan = scan_dataframe_for_pii(df, target_col="target")
    assert scan["pii_detected"] is True
    flagged_names = {c["column"] for c in scan["flagged_columns"]}
    assert {"customer_email", "phone_no"}.issubset(flagged_names)

    cleaned, logs = apply_pii_actions(
        df, {"customer_email": "drop", "phone_no": "mask"}, target_col="target"
    )
    assert "customer_email" not in cleaned.columns
    assert cleaned["phone_no"].str.startswith("PSEUDO_").all()
    assert len(logs) == 2


def test_smote_minority_only_balancing(mixed_df: tuple[pd.DataFrame, str]) -> None:
    df, target_col = mixed_df
    train_df = df.iloc[:80].copy()
    synth = generate_synthetic_data(
        train_df=train_df,
        target_col=target_col,
        generator_name="smote",
        num_samples=15,
        random_seed=42,
        minority_only=True,
    )
    assert len(synth) == 15
    assert (synth[target_col] == 1).all()
