"""Dataset registration, versioning, validation, and safe preview service."""

import hashlib
import io
from pathlib import Path
from typing import Any
import uuid

import pandas as pd

from backend.persistence.repository import Repository
from backend.services.profiling_service import profile_dataframe
from src.config import ExperimentConfig
from src.data_loader import load_dataset


SAMPLE_METADATA: dict[str, dict[str, str]] = {
    "credit_g": {
        "title": "German Credit (credit_g)",
        "source": "OpenML (credit-g, v1) / UCI Statlog",
        "licence": "Public research benchmark",
        "description": "1,000 credit applications with 20 mixed numeric and categorical attributes and binary credit-risk target (30% minority class).",
    },
    "breast_cancer": {
        "title": "Breast Cancer Wisconsin (breast_cancer)",
        "source": "scikit-learn / UCI ML Repository",
        "licence": "CC BY 4.0 / Public research benchmark",
        "description": "569 diagnostic records with 30 numeric cell-nucleus features and binary malignancy target (37.3% minority class).",
    },
}


class DatasetValidationError(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


class DatasetService:
    """Manages immutable dataset versions, uploads, and sample datasets."""

    def __init__(self, repo: Repository, config: ExperimentConfig | None = None) -> None:
        self.repo = repo
        self.config = config or ExperimentConfig()
        self.storage_dir = self.config.results_dir / "dataset_versions"
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def register_csv_bytes(
        self,
        raw_bytes: bytes,
        original_filename: str,
        project_id: str,
        source_type: str = "upload",
        dataset_name: str | None = None,
        description: str = "",
    ) -> dict[str, Any]:
        settings = self.repo.get_settings()
        max_bytes = int(settings.get("max_upload_mb", 20)) * 1024 * 1024
        if len(raw_bytes) == 0:
            raise DatasetValidationError("EMPTY_FILE", "The uploaded CSV file is empty.")
        if len(raw_bytes) > max_bytes:
            raise DatasetValidationError(
                "FILE_TOO_LARGE",
                f"File exceeds maximum allowed size of {settings.get('max_upload_mb', 20)} MB.",
            )

        ext = Path(original_filename).suffix.lower()
        if ext != ".csv":
            raise DatasetValidationError("INVALID_FILE_TYPE", "Only .csv files are supported in Release 1.")

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DatasetValidationError(
                "INVALID_ENCODING",
                "CSV must be UTF-8 (or UTF-8 with BOM) encoded.",
            ) from exc

        try:
            df = pd.read_csv(io.StringIO(text))
        except Exception as exc:
            raise DatasetValidationError(
                "MALFORMED_CSV",
                f"Could not parse CSV: {exc}",
            ) from exc

        if len(df) < 30 or len(df.columns) < 2:
            raise DatasetValidationError(
                "INSUFFICIENT_DIMENSIONS",
                "Dataset must contain at least 30 rows and 2 columns.",
                {"rows": int(len(df)), "columns": int(len(df.columns))},
            )
        if len(df.columns) > 200:
            raise DatasetValidationError(
                "TOO_MANY_COLUMNS",
                "Dataset exceeds the 200-column limit.",
                {"columns": int(len(df.columns))},
            )

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        safe_name = f"{uuid.uuid4().hex}.csv"
        dest_path = (self.storage_dir / safe_name).resolve()
        dest_path.write_bytes(raw_bytes)

        name = (dataset_name or Path(original_filename).stem).strip() or "dataset"
        existing_ds = self.repo.get_dataset_by_name(project_id, name)
        if existing_ds is None:
            ds = self.repo.create_dataset(project_id, name, source_type, description)
        else:
            ds = existing_ds

        binary_cols = [c for c in df.columns if df[c].nunique(dropna=True) == 2]
        default_target = "target" if "target" in binary_cols else (binary_cols[-1] if binary_cols else None)
        prof = profile_dataframe(df, target_col=default_target)

        default_pii_actions = {
            fc["column"]: fc["recommended_action"]
            for fc in prof["pii_scan"]["flagged_columns"]
        }

        version = self.repo.create_dataset_version(
            dataset_id=ds["id"],
            file_path=str(dest_path),
            sha256=sha256,
            size_bytes=len(raw_bytes),
            row_count=int(len(df)),
            column_count=int(len(df.columns)),
            inferred_schema=prof["schema"],
            confirmed_schema=prof["schema"],
            profile=prof["profile"],
            pii_scan=prof["pii_scan"],
            pii_actions=default_pii_actions,
        )
        return {"dataset": ds, "version": version}

    def register_sample(self, sample_name: str, project_id: str) -> dict[str, Any]:
        if sample_name not in SAMPLE_METADATA:
            raise DatasetValidationError(
                "UNKNOWN_SAMPLE",
                f"Sample '{sample_name}' is not supported. Choose from {list(SAMPLE_METADATA)}.",
            )
        df, _ = load_dataset(sample_name, self.config.data_raw_dir)
        raw_bytes = df.to_csv(index=False).encode("utf-8")
        meta = SAMPLE_METADATA[sample_name]
        desc = f"{meta['description']} Source: {meta['source']} ({meta['licence']})."
        return self.register_csv_bytes(
            raw_bytes=raw_bytes,
            original_filename=f"{sample_name}.csv",
            project_id=project_id,
            source_type="sample",
            dataset_name=sample_name,
            description=desc,
        )

    def preview_version(self, version_id: str, page: int = 1, page_size: int = 20) -> dict[str, Any] | None:
        version = self.repo.get_dataset_version(version_id)
        if not version:
            return None
        df = pd.read_csv(version["file_path"])
        total = int(len(df))
        offset = max(0, (page - 1) * page_size)
        slice_df = df.iloc[offset : offset + page_size]
        rows = slice_df.where(pd.notnull(slice_df), None).to_dict(orient="records")
        return {
            "version_id": version_id,
            "page": page,
            "page_size": page_size,
            "total_rows": total,
            "columns": list(df.columns),
            "rows": rows,
        }

    def delete_dataset_and_files(self, dataset_id: str) -> bool:
        ds = self.repo.get_dataset(dataset_id)
        if not ds:
            return False
        paths = self.repo.delete_dataset(dataset_id)
        for p in paths:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass
        return True
