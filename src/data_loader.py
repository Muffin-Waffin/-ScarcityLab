"""Dataset loading and caching utilities for public tabular classification datasets."""

from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer


SUPPORTED_DATASETS = {
    "credit_g": {"openml_name": "credit-g", "version": 1, "positive_label": "bad"},
    "churn": {"openml_name": "churn", "version": 1, "positive_label": "1"},
    "breast_cancer": {"sklearn_loader": True},
}


def load_dataset(dataset_name: str, raw_dir: Path) -> tuple[pd.DataFrame, str]:
    """Load a public tabular classification dataset and return (df, target_col).

    The target column is standardized to 'target' with binary integers {0, 1},
    where 1 represents the minority/positive class. Results are cached to CSV
    in `raw_dir` for offline reproducibility.
    """
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. Choose from {list(SUPPORTED_DATASETS)}"
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / f"{dataset_name}.csv"
    target_col = "target"

    if cache_path.exists():
        df = pd.read_csv(cache_path)
        return df, target_col

    spec = SUPPORTED_DATASETS[dataset_name]
    if spec.get("sklearn_loader"):
        bunch = load_breast_cancer(as_frame=True)
        df = bunch.frame.copy()
        # In sklearn breast_cancer: 0 = malignant (minority ~37%), 1 = benign.
        # Flip so 1 = minority (malignant) for consistent imbalanced classification.
        df[target_col] = (1 - df["target"]).astype(int)
    else:
        openml = fetch_openml(
            name=spec["openml_name"],
            version=spec["version"],
            as_frame=True,
            parser="auto",
        )
        df = openml.frame.copy()
        orig_target = openml.target.name
        pos_label = str(spec["positive_label"])
        df[target_col] = (df[orig_target].astype(str) == pos_label).astype(int)
        if orig_target != target_col:
            df = df.drop(columns=[orig_target])

    df.to_csv(cache_path, index=False)
    return df, target_col
