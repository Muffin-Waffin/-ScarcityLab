"""Central configuration for the synthetic data scarcity study."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    """Reproducible experimental configuration matching the project synopsis."""

    project_root: Path = Path(__file__).resolve().parent.parent
    data_raw_dir: Path = project_root / "data" / "raw"
    data_processed_dir: Path = project_root / "data" / "processed"
    results_dir: Path = project_root / "results"
    figures_dir: Path = project_root / "results" / "figures"
    synthetic_dir: Path = project_root / "results" / "synthetic_data"

    # Dataset settings
    dataset_name: str = "credit_g"  # Default: OpenML German Credit (mixed-type, imbalanced)
    test_size: float = 0.20
    random_seed: int = 42

    # Controlled real-data scarcity levels (fraction of the real training pool)
    scarcity_levels: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75)

    # Synthetic-to-real augmentation ratios (multiple of the real subset size)
    synthetic_ratios: tuple[float, ...] = (0.5, 1.0, 2.0)

    # Generators to compare (Section 5.3 + classic SMOTE baseline)
    generators: tuple[str, ...] = ("gaussian_copula", "ctgan", "tvae", "smote")

    # Downstream classifiers (Section 5.4)
    classifiers: tuple[str, ...] = ("logistic_regression", "random_forest", "xgboost")

    # Generator hyperparameters (kept moderate for reproducible CPU runs; increase for final paper)
    ctgan_epochs: int = 100
    tvae_epochs: int = 100
    batch_size: int = 200

    def ensure_dirs(self) -> None:
        """Create required output directories if they do not exist."""
        for d in (
            self.data_raw_dir,
            self.data_processed_dir,
            self.results_dir,
            self.figures_dir,
            self.synthetic_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
