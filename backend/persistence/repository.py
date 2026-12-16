"""Typed repository operations over the ScarcityLab SQLite database."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

from backend.persistence.database import get_connection


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


class Repository:
    """Data-access layer for projects, datasets, experiments, runs, and settings."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path

    # ---- Projects ----
    def list_projects(self, owner_id: str | None = None) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            sql = """
                SELECT p.*,
                       (SELECT COUNT(*) FROM datasets d WHERE d.project_id = p.id) AS dataset_count,
                       (SELECT COUNT(*) FROM experiments e WHERE e.project_id = p.id) AS experiment_count
                FROM projects p
            """
            params: tuple[Any, ...] = ()
            if owner_id is not None:
                sql += " WHERE p.owner_id = ?"
                params = (owner_id,)
            sql += " ORDER BY p.updated_at DESC"
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def create_project(self, name: str, description: str = "", owner_id: str = "default") -> dict[str, Any]:
        pid = new_id("proj")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                "INSERT INTO projects (id, name, description, owner_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (pid, name.strip(), description.strip(), owner_id, now, now),
            )
        return self.get_project(pid)  # type: ignore[return-value]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            return dict(row) if row else None

    def update_project(self, project_id: str, name: str | None = None, description: str | None = None) -> dict[str, Any] | None:
        proj = self.get_project(project_id)
        if not proj:
            return None
        new_name = name.strip() if name is not None else proj["name"]
        new_desc = description.strip() if description is not None else proj["description"]
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE projects SET name = ?, description = ?, updated_at = ? WHERE id = ?",
                (new_name, new_desc, utc_now(), project_id),
            )
        return self.get_project(project_id)

    def delete_project(self, project_id: str) -> bool:
        with get_connection(self.db_path) as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            return cur.rowcount > 0

    def ensure_default_project(self, owner_id: str = "default") -> dict[str, Any]:
        projects = self.list_projects(owner_id=owner_id)
        if projects:
            return projects[0]
        return self.create_project(
            "Default Scarcity Research",
            "Primary workspace for tabular synthetic data & scarcity experiments.",
            owner_id=owner_id,
        )

    # ---- Datasets & Versions ----
    def list_datasets(self, project_id: str | None = None, owner_id: str | None = None) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            sql = """
                SELECT d.*,
                       dv.id AS latest_version_id,
                       dv.version_number AS latest_version_number,
                       dv.row_count,
                       dv.column_count,
                       dv.pii_scan_json
                FROM datasets d
                JOIN projects p ON p.id = d.project_id
                LEFT JOIN dataset_versions dv
                  ON dv.id = (
                    SELECT id FROM dataset_versions
                    WHERE dataset_id = d.id
                    ORDER BY version_number DESC LIMIT 1
                  )
            """
            clauses: list[str] = []
            params_list: list[Any] = []
            if project_id:
                clauses.append("d.project_id = ?")
                params_list.append(project_id)
            if owner_id is not None:
                clauses.append("p.owner_id = ?")
                params_list.append(owner_id)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY d.created_at DESC"
            rows = conn.execute(sql, tuple(params_list)).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                if item.get("pii_scan_json"):
                    item["pii_scan"] = json.loads(item.pop("pii_scan_json"))
                out.append(item)
            return out

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            return dict(row) if row else None

    def get_dataset_by_name(self, project_id: str, name: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM datasets WHERE project_id = ? AND name = ?",
                (project_id, name),
            ).fetchone()
            return dict(row) if row else None

    def create_dataset(
        self,
        project_id: str,
        name: str,
        source_type: str,
        description: str = "",
    ) -> dict[str, Any]:
        did = new_id("ds")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                "INSERT INTO datasets (id, project_id, name, source_type, description, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (did, project_id, name, source_type, description, now),
            )
        return self.get_dataset(did)  # type: ignore[return-value]

    def list_dataset_versions(self, dataset_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM dataset_versions WHERE dataset_id = ? ORDER BY version_number DESC",
                (dataset_id,),
            ).fetchall()
            return [self._hydrate_version(dict(r)) for r in rows]

    def get_dataset_version(self, version_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM dataset_versions WHERE id = ?", (version_id,)
            ).fetchone()
            return self._hydrate_version(dict(row)) if row else None

    def create_dataset_version(
        self,
        dataset_id: str,
        file_path: str,
        sha256: str,
        size_bytes: int,
        row_count: int,
        column_count: int,
        inferred_schema: list[dict[str, Any]],
        confirmed_schema: list[dict[str, Any]],
        profile: dict[str, Any],
        pii_scan: dict[str, Any],
        pii_actions: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        vid = new_id("dsv")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            max_ver = conn.execute(
                "SELECT COALESCE(MAX(version_number), 0) FROM dataset_versions WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()[0]
            conn.execute(
                """
                INSERT INTO dataset_versions (
                    id, dataset_id, version_number, file_path, sha256, size_bytes,
                    row_count, column_count, inferred_schema_json, confirmed_schema_json,
                    profile_json, pii_scan_json, pii_actions_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    vid,
                    dataset_id,
                    int(max_ver) + 1,
                    file_path,
                    sha256,
                    size_bytes,
                    row_count,
                    column_count,
                    json.dumps(inferred_schema),
                    json.dumps(confirmed_schema),
                    json.dumps(profile),
                    json.dumps(pii_scan),
                    json.dumps(pii_actions or {}),
                    now,
                ),
            )
        return self.get_dataset_version(vid)  # type: ignore[return-value]

    def update_version_schema_or_pii(
        self,
        version_id: str,
        confirmed_schema: list[dict[str, Any]] | None = None,
        pii_actions: dict[str, str] | None = None,
    ) -> dict[str, Any] | None:
        existing = self.get_dataset_version(version_id)
        if not existing:
            return None
        with get_connection(self.db_path) as conn:
            if confirmed_schema is not None:
                conn.execute(
                    "UPDATE dataset_versions SET confirmed_schema_json = ? WHERE id = ?",
                    (json.dumps(confirmed_schema), version_id),
                )
            if pii_actions is not None:
                conn.execute(
                    "UPDATE dataset_versions SET pii_actions_json = ? WHERE id = ?",
                    (json.dumps(pii_actions), version_id),
                )
        return self.get_dataset_version(version_id)

    def delete_dataset(self, dataset_id: str) -> list[str]:
        """Delete dataset and return file paths of versions to remove from disk."""
        versions = self.list_dataset_versions(dataset_id)
        paths = [v["file_path"] for v in versions]
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        return paths

    @staticmethod
    def _hydrate_version(row: dict[str, Any]) -> dict[str, Any]:
        row["inferred_schema"] = json.loads(row.pop("inferred_schema_json"))
        row["confirmed_schema"] = json.loads(row.pop("confirmed_schema_json"))
        row["profile"] = json.loads(row.pop("profile_json"))
        row["pii_scan"] = json.loads(row.pop("pii_scan_json"))
        row["pii_actions"] = json.loads(row.pop("pii_actions_json"))
        return row

    # ---- Experiments ----
    def list_experiments(self, project_id: str | None = None, owner_id: str | None = None) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            sql = """
                SELECT e.*,
                       p.name AS project_name,
                       p.owner_id AS owner_id,
                       d.name AS dataset_name,
                       dv.version_number AS dataset_version_number,
                       (SELECT id FROM experiment_runs r WHERE r.experiment_id = e.id ORDER BY r.created_at DESC LIMIT 1) AS latest_run_id,
                       (SELECT status FROM experiment_runs r WHERE r.experiment_id = e.id ORDER BY r.created_at DESC LIMIT 1) AS latest_run_status
                FROM experiments e
                JOIN projects p ON p.id = e.project_id
                JOIN dataset_versions dv ON dv.id = e.dataset_version_id
                JOIN datasets d ON d.id = dv.dataset_id
            """
            clauses: list[str] = []
            params_list: list[Any] = []
            if project_id:
                clauses.append("e.project_id = ?")
                params_list.append(project_id)
            if owner_id is not None:
                clauses.append("p.owner_id = ?")
                params_list.append(owner_id)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY e.updated_at DESC"
            rows = conn.execute(sql, tuple(params_list)).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["configuration"] = json.loads(item.pop("configuration_json"))
                out.append(item)
            return out

    def create_experiment(
        self,
        project_id: str,
        dataset_version_id: str,
        name: str,
        description: str,
        target_column: str,
        positive_class: str,
        configuration: dict[str, Any],
        configuration_hash: str,
        mode: str = "augmentation",
    ) -> dict[str, Any]:
        eid = new_id("exp")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    id, project_id, dataset_version_id, name, description,
                    target_column, positive_class, configuration_json,
                    configuration_hash, mode, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'validated', ?, ?)
                """,
                (
                    eid,
                    project_id,
                    dataset_version_id,
                    name.strip(),
                    description.strip(),
                    target_column,
                    str(positive_class),
                    json.dumps(configuration),
                    configuration_hash,
                    mode,
                    now,
                    now,
                ),
            )
        return self.get_experiment(eid)  # type: ignore[return-value]

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT e.*, p.name AS project_name, d.name AS dataset_name, dv.version_number AS dataset_version_number
                FROM experiments e
                JOIN projects p ON p.id = e.project_id
                JOIN dataset_versions dv ON dv.id = e.dataset_version_id
                JOIN datasets d ON d.id = dv.dataset_id
                WHERE e.id = ?
                """,
                (experiment_id,),
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["configuration"] = json.loads(item.pop("configuration_json"))
            return item

    # ---- Runs, Jobs, Metrics, Diagnostics, Events, Artifacts, Reports ----
    def create_run(
        self,
        experiment_id: str,
        master_seed: int,
        protocol: dict[str, Any],
        software_versions: dict[str, str],
        is_demo: bool = False,
    ) -> dict[str, Any]:
        rid = new_id("run")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO experiment_runs (
                    id, experiment_id, master_seed, protocol_json,
                    software_versions_json, status, progress_stage, is_demo, created_at
                ) VALUES (?, ?, ?, ?, ?, 'QUEUED', 'queued', ?, ?)
                """,
                (
                    rid,
                    experiment_id,
                    master_seed,
                    json.dumps(protocol),
                    json.dumps(software_versions),
                    1 if is_demo else 0,
                    now,
                ),
            )
        return self.get_run(rid)  # type: ignore[return-value]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM experiment_runs WHERE id = ?", (run_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            item["protocol"] = json.loads(item.pop("protocol_json"))
            item["software_versions"] = json.loads(item.pop("software_versions_json"))
            item["is_demo"] = bool(item["is_demo"])
            item["cancel_requested"] = bool(item["cancel_requested"])
            return item

    def list_runs(self, experiment_id: str | None = None, owner_id: str | None = None) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            sql = """
                SELECT er.*
                FROM experiment_runs er
                JOIN experiments e ON e.id = er.experiment_id
                JOIN projects p ON p.id = e.project_id
            """
            clauses: list[str] = []
            params_list: list[Any] = []
            if experiment_id:
                clauses.append("er.experiment_id = ?")
                params_list.append(experiment_id)
            if owner_id is not None:
                clauses.append("p.owner_id = ?")
                params_list.append(owner_id)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY er.created_at DESC"
            rows = conn.execute(sql, tuple(params_list)).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["protocol"] = json.loads(item.pop("protocol_json"))
                item["software_versions"] = json.loads(item.pop("software_versions_json"))
                item["is_demo"] = bool(item["is_demo"])
                item["cancel_requested"] = bool(item["cancel_requested"])
                out.append(item)
            return out

    def update_run_status(
        self,
        run_id: str,
        status: str,
        progress_stage: str | None = None,
        error_summary: str | None = None,
        started: bool = False,
        completed: bool = False,
    ) -> None:
        with get_connection(self.db_path) as conn:
            fields = ["status = ?"]
            vals: list[Any] = [status]
            if progress_stage is not None:
                fields.append("progress_stage = ?")
                vals.append(progress_stage)
            if error_summary is not None:
                fields.append("error_summary = ?")
                vals.append(error_summary)
            if started:
                fields.append("started_at = COALESCE(started_at, ?)")
                vals.append(utc_now())
            if completed:
                fields.append("completed_at = ?")
                vals.append(utc_now())
            vals.append(run_id)
            conn.execute(f"UPDATE experiment_runs SET {', '.join(fields)} WHERE id = ?", vals)

    def request_cancel_run(self, run_id: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("UPDATE experiment_runs SET cancel_requested = 1 WHERE id = ?", (run_id,))

    def create_run_jobs(self, run_id: str, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            for j in jobs:
                conn.execute(
                    """
                    INSERT INTO run_jobs (
                        id, run_id, scarcity_level, repetition_index,
                        generator_name, synthetic_ratio, classifier_name, status, progress_stage
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        j["id"],
                        run_id,
                        j["scarcity_level"],
                        j["repetition_index"],
                        j.get("generator_name"),
                        j.get("synthetic_ratio"),
                        j["classifier_name"],
                        j.get("status", "QUEUED"),
                        j.get("progress_stage", "queued"),
                    ),
                )
        return self.list_run_jobs(run_id)

    def list_run_jobs(self, run_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM run_jobs WHERE run_id = ? ORDER BY scarcity_level, repetition_index, generator_name, classifier_name",
                (run_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_job_status(
        self,
        job_id: str,
        status: str,
        progress_stage: str | None = None,
        error_code: str | None = None,
        error_details_safe: str | None = None,
        started: bool = False,
        completed: bool = False,
    ) -> None:
        with get_connection(self.db_path) as conn:
            fields = ["status = ?"]
            vals: list[Any] = [status]
            if progress_stage is not None:
                fields.append("progress_stage = ?")
                vals.append(progress_stage)
            if error_code is not None:
                fields.append("error_code = ?")
                vals.append(error_code)
            if error_details_safe is not None:
                fields.append("error_details_safe = ?")
                vals.append(error_details_safe)
            if started:
                fields.append("started_at = COALESCE(started_at, ?)")
                vals.append(utc_now())
            if completed:
                fields.append("completed_at = ?")
                vals.append(utc_now())
            vals.append(job_id)
            conn.execute(f"UPDATE run_jobs SET {', '.join(fields)} WHERE id = ?", vals)

    def insert_metric_results(self, rows: list[dict[str, Any]]) -> None:
        now = utc_now()
        with get_connection(self.db_path) as conn:
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO metric_results (id, run_id, run_job_id, evaluation_split, metric_name, metric_value, support_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id("met"),
                        r["run_id"],
                        r["run_job_id"],
                        r["evaluation_split"],
                        r["metric_name"],
                        r["metric_value"],
                        json.dumps(r.get("support", {})),
                        now,
                    ),
                )

    def list_metric_results(self, run_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM metric_results WHERE run_id = ?", (run_id,)
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["support"] = json.loads(item.pop("support_json"))
                out.append(item)
            return out

    def insert_diagnostic_results(self, rows: list[dict[str, Any]]) -> None:
        now = utc_now()
        with get_connection(self.db_path) as conn:
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO diagnostic_results (id, run_id, run_job_id, dimension, diagnostic_name, value_json, interpretation_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id("diag"),
                        r["run_id"],
                        r["run_job_id"],
                        r["dimension"],
                        r["diagnostic_name"],
                        json.dumps(r["value"]),
                        json.dumps(r.get("interpretation", {})),
                        now,
                    ),
                )

    def list_diagnostic_results(self, run_id: str, dimension: str | None = None) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            sql = "SELECT * FROM diagnostic_results WHERE run_id = ?"
            params: list[Any] = [run_id]
            if dimension:
                sql += " AND dimension = ?"
                params.append(dimension)
            rows = conn.execute(sql, params).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["value"] = json.loads(item.pop("value_json"))
                item["interpretation"] = json.loads(item.pop("interpretation_json"))
                out.append(item)
            return out

    def add_run_event(
        self,
        run_id: str,
        level: str,
        stage: str,
        message_safe: str,
        run_job_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO run_events (run_id, run_job_id, timestamp, level, stage, message_safe, details_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, run_job_id, utc_now(), level, stage, message_safe, json.dumps(details or {})),
            )

    def list_run_events(self, run_id: str, after_id: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM run_events WHERE run_id = ? AND id > ? ORDER BY id ASC LIMIT ?",
                (run_id, after_id, limit),
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["details"] = json.loads(item.pop("details_json"))
                out.append(item)
            return out

    def create_artifact(
        self,
        run_id: str | None,
        artifact_type: str,
        storage_path: str,
        filename: str,
        mime_type: str,
        size_bytes: int,
        sha256: str,
        metadata: dict[str, Any] | None = None,
        run_job_id: str | None = None,
    ) -> dict[str, Any]:
        aid = new_id("art")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO artifacts (
                    id, run_id, run_job_id, artifact_type, storage_path,
                    filename, mime_type, size_bytes, sha256, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    run_id,
                    run_job_id,
                    artifact_type,
                    storage_path,
                    filename,
                    mime_type,
                    size_bytes,
                    sha256,
                    json.dumps(metadata or {}),
                    now,
                ),
            )
        return self.get_artifact(aid)  # type: ignore[return-value]

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM artifacts WHERE id = ?", (artifact_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            return item

    def list_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM artifacts WHERE run_id = ? ORDER BY created_at DESC", (run_id,)
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["metadata"] = json.loads(item.pop("metadata_json"))
                out.append(item)
            return out

    def create_report(self, run_id: str, title: str, storage_path: str, fmt: str = "html") -> dict[str, Any]:
        rep_id = new_id("rep")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                "INSERT INTO reports (id, run_id, title, storage_path, format, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (rep_id, run_id, title, storage_path, fmt, now),
            )
        return self.get_report(rep_id)  # type: ignore[return-value]

    def get_report(self, report_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
            return dict(row) if row else None

    def list_reports(self, owner_id: str | None = None) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            sql = """
                SELECT rep.*, er.experiment_id, e.name AS experiment_name
                FROM reports rep
                JOIN experiment_runs er ON er.id = rep.run_id
                JOIN experiments e ON e.id = er.experiment_id
                JOIN projects p ON p.id = e.project_id
            """
            params: tuple[Any, ...] = ()
            if owner_id is not None:
                sql += " WHERE p.owner_id = ?"
                params = (owner_id,)
            sql += " ORDER BY rep.created_at DESC"
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    # ---- Settings ----
    def get_settings(self) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "theme": "system",
            "default_metric": "f1",
            "default_repetitions": 3,
            "max_upload_mb": 20,
        }
        with get_connection(self.db_path) as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
            for r in rows:
                defaults[r["key"]] = json.loads(r["value_json"])
        return defaults

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with get_connection(self.db_path) as conn:
            for k, v in updates.items():
                conn.execute(
                    """
                    INSERT INTO settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (k, json.dumps(v), now),
                )
        return self.get_settings()

    # ---- Conversations, Messages & Approvals ----
    def list_conversations(self, project_id: str | None = None, owner_id: str | None = None) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            sql = """
                SELECT c.*, p.name AS project_name,
                       (SELECT COUNT(*) FROM conversation_messages m WHERE m.conversation_id = c.id) AS message_count
                FROM conversations c
                JOIN projects p ON p.id = c.project_id
            """
            clauses: list[str] = []
            params_list: list[Any] = []
            if project_id:
                clauses.append("c.project_id = ?")
                params_list.append(project_id)
            if owner_id is not None:
                clauses.append("p.owner_id = ?")
                params_list.append(owner_id)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY c.updated_at DESC"
            rows = conn.execute(sql, tuple(params_list)).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["state"] = json.loads(item.pop("state_json"))
                out.append(item)
            return out

    def create_conversation(self, project_id: str, title: str = "New Research Session") -> dict[str, Any]:
        cid = new_id("conv")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, project_id, title, state_json, created_at, updated_at)
                VALUES (?, ?, ?, '{}', ?, ?)
                """,
                (cid, project_id, title.strip() or "New Research Session", now, now),
            )
        return self.get_conversation(cid)  # type: ignore[return-value]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT c.*, p.name AS project_name
                FROM conversations c
                JOIN projects p ON p.id = c.project_id
                WHERE c.id = ?
                """,
                (conversation_id,),
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["state"] = json.loads(item.pop("state_json"))
            return item

    def update_conversation(
        self,
        conversation_id: str,
        title: str | None = None,
        active_dataset_id: str | None = None,
        active_version_id: str | None = None,
        active_experiment_id: str | None = None,
        active_run_id: str | None = None,
        state: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        conv = self.get_conversation(conversation_id)
        if not conv:
            return None
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE conversations
                SET title = ?,
                    active_dataset_id = ?,
                    active_version_id = ?,
                    active_experiment_id = ?,
                    active_run_id = ?,
                    state_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    title.strip() if title is not None else conv["title"],
                    active_dataset_id if active_dataset_id is not None else conv["active_dataset_id"],
                    active_version_id if active_version_id is not None else conv["active_version_id"],
                    active_experiment_id if active_experiment_id is not None else conv["active_experiment_id"],
                    active_run_id if active_run_id is not None else conv["active_run_id"],
                    json.dumps(state if state is not None else conv["state"]),
                    utc_now(),
                    conversation_id,
                ),
            )
        return self.get_conversation(conversation_id)

    def delete_conversation(self, conversation_id: str) -> bool:
        with get_connection(self.db_path) as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cur.rowcount > 0

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        artifacts: list[dict[str, Any]] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        mid = new_id("msg")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO conversation_messages (id, conversation_id, role, content, artifacts_json, tool_calls_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    conversation_id,
                    role,
                    content,
                    json.dumps(artifacts or []),
                    json.dumps(tool_calls or []),
                    now,
                ),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        return {
            "id": mid,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "artifacts": artifacts or [],
            "tool_calls": tool_calls or [],
            "created_at": now,
        }

    def list_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM conversation_messages WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC",
                (conversation_id,),
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["artifacts"] = json.loads(item.pop("artifacts_json"))
                item["tool_calls"] = json.loads(item.pop("tool_calls_json"))
                out.append(item)
            return out

    def create_approval_event(
        self,
        conversation_id: str,
        action_type: str,
        payload: dict[str, Any],
        experiment_id: str | None = None,
    ) -> dict[str, Any]:
        aid = new_id("appr")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO approval_events (id, conversation_id, experiment_id, action_type, status, payload_json, created_at)
                VALUES (?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (aid, conversation_id, experiment_id, action_type, json.dumps(payload), now),
            )
        return self.get_approval_event(aid)  # type: ignore[return-value]

    def get_approval_event(self, approval_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM approval_events WHERE id = ?", (approval_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            return item

    def resolve_approval_event(self, approval_id: str, status: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE approval_events SET status = ?, resolved_at = ? WHERE id = ?",
                (status, utc_now(), approval_id),
            )
        return self.get_approval_event(approval_id)

    # ---- Candidate Selections ----
    def save_candidate_selection(
        self,
        run_id: str,
        mode: str,
        selection_policy: str,
        selected_candidate: dict[str, Any] | None,
        per_classifier: dict[str, Any],
        rankings: list[dict[str, Any]],
        explanation: str,
        evaluation_version: str = "v1",
    ) -> dict[str, Any]:
        sid = new_id("sel")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM candidate_selections WHERE run_id = ?", (run_id,))
            conn.execute(
                """
                INSERT INTO candidate_selections (
                    id, run_id, mode, selection_policy, evaluation_version,
                    selected_candidate_json, per_classifier_json, rankings_json,
                    explanation, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    run_id,
                    mode,
                    selection_policy,
                    evaluation_version,
                    json.dumps(selected_candidate),
                    json.dumps(per_classifier),
                    json.dumps(rankings),
                    explanation,
                    now,
                ),
            )
        return self.get_candidate_selection(run_id)  # type: ignore[return-value]

    def get_candidate_selection(self, run_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM candidate_selections WHERE run_id = ?", (run_id,)
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["selected_candidate"] = json.loads(item.pop("selected_candidate_json"))
            item["per_classifier"] = json.loads(item.pop("per_classifier_json"))
            item["rankings"] = json.loads(item.pop("rankings_json"))
            return item

    # ---- Users & Sessions ----
    def create_user(
        self, email: str, name: str, password_hash: str, salt: str, oauth_provider: str = "local"
    ) -> dict[str, Any]:
        uid = new_id("usr")
        now = utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                "INSERT INTO users (id, email, name, password_hash, salt, oauth_provider, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (uid, email.strip().lower(), name.strip(), password_hash, salt, oauth_provider, now),
            )
        return self.get_user_by_id(uid)  # type: ignore[return-value]

    def save_oauth_state(self, state: str, provider: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "INSERT INTO oauth_states (state, provider, created_at) VALUES (?, ?, ?)",
                (state, provider, utc_now()),
            )

    def consume_oauth_state(self, state: str, provider: str) -> bool:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT state FROM oauth_states WHERE state = ? AND provider = ?",
                (state, provider),
            ).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM oauth_states WHERE state = ?", (state,))
            return True

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT id, email, name, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def create_user_session(self, token: str, user_id: str, expires_at: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "INSERT INTO user_sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, user_id, utc_now(), expires_at),
            )

    def get_user_by_session_token(self, token: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT u.id, u.email, u.name, u.created_at, s.expires_at
                FROM user_sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            if item["expires_at"] < utc_now():
                conn.execute("DELETE FROM user_sessions WHERE token = ?", (token,))
                return None
            return {"id": item["id"], "email": item["email"], "name": item["name"], "created_at": item["created_at"]}

    def delete_user_session(self, token: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM user_sessions WHERE token = ?", (token,))
