"""Database connection (SQLite or PostgreSQL via DATABASE_URL), schema initialization, and startup reconciliation."""

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from src.config import ExperimentConfig


DEFAULT_DB_PATH = ExperimentConfig().results_dir / "scarcitylab.db"

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN ('upload', 'sample')),
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_versions (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL,
    file_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    row_count INTEGER NOT NULL,
    column_count INTEGER NOT NULL,
    inferred_schema_json TEXT NOT NULL,
    confirmed_schema_json TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    pii_scan_json TEXT NOT NULL,
    pii_actions_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    dataset_version_id TEXT NOT NULL REFERENCES dataset_versions(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    target_column TEXT NOT NULL,
    positive_class TEXT NOT NULL,
    configuration_json TEXT NOT NULL,
    configuration_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    master_seed INTEGER NOT NULL,
    protocol_json TEXT NOT NULL,
    software_versions_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'QUEUED',
    progress_stage TEXT NOT NULL DEFAULT 'queued',
    is_demo INTEGER NOT NULL DEFAULT 0,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    started_at TEXT,
    completed_at TEXT,
    error_summary TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_jobs (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES experiment_runs(id) ON DELETE CASCADE,
    scarcity_level REAL NOT NULL,
    repetition_index INTEGER NOT NULL,
    generator_name TEXT,
    synthetic_ratio REAL,
    classifier_name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'QUEUED',
    progress_stage TEXT NOT NULL DEFAULT 'queued',
    started_at TEXT,
    completed_at TEXT,
    error_code TEXT,
    error_details_safe TEXT
);

CREATE TABLE IF NOT EXISTS metric_results (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES experiment_runs(id) ON DELETE CASCADE,
    run_job_id TEXT NOT NULL REFERENCES run_jobs(id) ON DELETE CASCADE,
    evaluation_split TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL,
    support_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS diagnostic_results (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES experiment_runs(id) ON DELETE CASCADE,
    run_job_id TEXT NOT NULL REFERENCES run_jobs(id) ON DELETE CASCADE,
    dimension TEXT NOT NULL,
    diagnostic_name TEXT NOT NULL,
    value_json TEXT NOT NULL,
    interpretation_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    id TEXT PRIMARY KEY,
    run_id TEXT REFERENCES experiment_runs(id) ON DELETE CASCADE,
    run_job_id TEXT REFERENCES run_jobs(id) ON DELETE CASCADE,
    artifact_type TEXT NOT NULL,
    storage_path TEXT NOT NULL,
    filename TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES experiment_runs(id) ON DELETE CASCADE,
    run_job_id TEXT REFERENCES run_jobs(id) ON DELETE CASCADE,
    timestamp TEXT NOT NULL,
    level TEXT NOT NULL,
    stage TEXT NOT NULL,
    message_safe TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES experiment_runs(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    storage_path TEXT NOT NULL,
    format TEXT NOT NULL DEFAULT 'html',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    active_dataset_id TEXT,
    active_version_id TEXT,
    active_experiment_id TEXT,
    active_run_id TEXT,
    state_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    artifacts_json TEXT NOT NULL DEFAULT '[]',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approval_events (
    id TEXT PRIMARY KEY,
    conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,
    experiment_id TEXT,
    action_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED')),
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE TABLE IF NOT EXISTS langgraph_checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint BLOB NOT NULL,
    metadata BLOB NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);

CREATE TABLE IF NOT EXISTS langgraph_writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    value BLOB,
    task_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_sessions (
    token TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS oauth_states (
    state TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidate_selections (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES experiment_runs(id) ON DELETE CASCADE,
    mode TEXT NOT NULL DEFAULT 'augmentation',
    selection_policy TEXT NOT NULL,
    evaluation_version TEXT NOT NULL DEFAULT 'v1',
    selected_candidate_json TEXT NOT NULL,
    per_classifier_json TEXT NOT NULL DEFAULT '{}',
    rankings_json TEXT NOT NULL DEFAULT '[]',
    explanation TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


def get_database_url(db_path: Path | None = None) -> str:
    """Return PostgreSQL URL when db_path is unset and DATABASE_URL is configured."""
    if db_path is not None:
        return ""
    raw = os.environ.get("DATABASE_URL", "").strip()
    if not raw:
        return ""
    if raw.startswith("postgres://"):
        return "postgresql://" + raw[len("postgres://"):]
    return raw


def is_postgres(db_path: Path | None = None) -> bool:
    """Return True when the active persistence backend is PostgreSQL."""
    url = get_database_url(db_path)
    return url.startswith("postgresql://")


def get_db_path(db_path: Path | None = None) -> Path:
    path = db_path or DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class DualRow(dict):
    """Row mapping supporting both column-name and positional integer indexing like sqlite3.Row."""

    def __init__(self, columns: list[str], values: tuple[Any, ...]):
        super().__init__(zip(columns, values))
        self._values = values

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)


def _translate_qmark_to_pg(sql: str) -> str:
    """Convert SQLite '?' placeholders to PostgreSQL '%s', preserving single-quoted literals."""
    out: list[str] = []
    in_single_quote = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single_quote and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single_quote = not in_single_quote
        elif ch == "?" and not in_single_quote:
            out.append("%s")
        elif ch == "%" and not in_single_quote:
            out.append("%%")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


class _PgCursorWrapper:
    """Wrap a psycopg cursor to return DualRow objects matching sqlite3.Row."""

    def __init__(self, cursor: Any):
        self._cursor = cursor

    def _wrap_row(self, row: tuple[Any, ...] | None) -> DualRow | None:
        if row is None:
            return None
        cols = [desc.name for desc in (self._cursor.description or ())]
        return DualRow(cols, row)

    def fetchone(self) -> DualRow | None:
        return self._wrap_row(self._cursor.fetchone())

    def fetchall(self) -> list[DualRow]:
        rows = self._cursor.fetchall()
        if not rows:
            return []
        cols = [desc.name for desc in (self._cursor.description or ())]
        return [DualRow(cols, r) for r in rows]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)


class _PgConnectionWrapper:
    """Wrap a psycopg connection with sqlite3-compatible execute/executemany semantics."""

    def __init__(self, conn: Any):
        self._conn = conn

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] | None = None) -> _PgCursorWrapper:
        pg_sql = _translate_qmark_to_pg(sql)
        cur = self._conn.cursor()
        if params is None:
            cur.execute(pg_sql)
        else:
            cur.execute(pg_sql, tuple(params))
        return _PgCursorWrapper(cur)

    def executemany(self, sql: str, seq_of_params: Any) -> _PgCursorWrapper:
        pg_sql = _translate_qmark_to_pg(sql)
        cur = self._conn.cursor()
        cur.executemany(pg_sql, seq_of_params)
        return _PgCursorWrapper(cur)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


def _to_postgres_schema(schema_sql: str) -> list[str]:
    """Convert SCHEMA_SQL DDL into PostgreSQL-compatible statements."""
    pg_sql = (
        schema_sql.replace("PRAGMA foreign_keys = ON;", "")
        .replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY")
        .replace(" BLOB ", " BYTEA ")
        .replace(" BLOB,", " BYTEA,")
    )
    return [stmt.strip() for stmt in pg_sql.split(";") if stmt.strip()]


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[Any]:
    """Yield a database connection (PostgreSQL if DATABASE_URL is set, else SQLite)."""
    pg_url = get_database_url(db_path)
    if pg_url:
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "DATABASE_URL is configured for PostgreSQL, but 'psycopg' is not installed. "
                "Install it with: pip install 'psycopg[binary]>=3.2.0'"
            ) from exc

        connect_kwargs: dict[str, Any] = {}
        if "sslmode=" not in pg_url and "localhost" not in pg_url and "127.0.0.1" not in pg_url:
            connect_kwargs["sslmode"] = os.environ.get("SCARCITYLAB_PG_SSLMODE", "require")

        raw_conn = psycopg.connect(pg_url, **connect_kwargs)
        conn = _PgConnectionWrapper(raw_conn)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return

    resolved = get_db_path(db_path)
    conn = sqlite3.connect(str(resolved), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create tables if missing, apply idempotent migrations, and reconcile interrupted runs."""
    use_pg = is_postgres(db_path)
    with get_connection(db_path) as conn:
        if use_pg:
            for stmt in _to_postgres_schema(SCHEMA_SQL):
                conn.execute(stmt)
            conn.execute("ALTER TABLE experiments ADD COLUMN IF NOT EXISTS mode TEXT NOT NULL DEFAULT 'augmentation'")
            conn.execute("ALTER TABLE projects ADD COLUMN IF NOT EXISTS owner_id TEXT NOT NULL DEFAULT 'default'")
            conn.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS oauth_provider TEXT NOT NULL DEFAULT 'local'")
        else:
            conn.executescript(SCHEMA_SQL)
            # Non-destructive migrations
            cols = {r[1] for r in conn.execute("PRAGMA table_info(experiments)").fetchall()}
            if "mode" not in cols:
                conn.execute("ALTER TABLE experiments ADD COLUMN mode TEXT NOT NULL DEFAULT 'augmentation'")
            proj_cols = {r[1] for r in conn.execute("PRAGMA table_info(projects)").fetchall()}
            if "owner_id" not in proj_cols:
                conn.execute("ALTER TABLE projects ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'default'")
            user_cols = {r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
            if "oauth_provider" not in user_cols:
                conn.execute("ALTER TABLE users ADD COLUMN oauth_provider TEXT NOT NULL DEFAULT 'local'")
        # Reconcile any runs/jobs left RUNNING or QUEUED after an unexpected restart
        conn.execute(
            """
            UPDATE experiment_runs
            SET status = 'FAILED',
                error_summary = COALESCE(error_summary, 'Interrupted by server restart. Retry or launch a new run.')
            WHERE status IN ('RUNNING', 'QUEUED')
            """
        )
        conn.execute(
            """
            UPDATE run_jobs
            SET status = 'FAILED',
                error_code = COALESCE(error_code, 'INTERRUPTED'),
                error_details_safe = COALESCE(error_details_safe, 'Job interrupted by server restart.')
            WHERE status IN ('RUNNING', 'QUEUED')
            """
        )
