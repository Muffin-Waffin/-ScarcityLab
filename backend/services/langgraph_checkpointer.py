"""Durable SQLite-backed LangGraph checkpointer using ScarcityLab's SQLite database."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

from backend.persistence.database import get_connection


class SQLiteCheckpointSaver(BaseCheckpointSaver[str]):
    """Persists LangGraph thread checkpoints and pending writes in SQLite."""

    def __init__(self, db_path: Path | None = None) -> None:
        super().__init__()
        self.db_path = db_path

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config.get("configurable", {})
        thread_id = str(configurable.get("thread_id", ""))
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)
        if not thread_id:
            return None

        with get_connection(self.db_path) as conn:
            if checkpoint_id:
                row = conn.execute(
                    """
                    SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata
                    FROM langgraph_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata
                    FROM langgraph_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()

            if not row:
                return None

            cid = row["checkpoint_id"]
            write_rows = conn.execute(
                """
                SELECT task_id, channel, type, value
                FROM langgraph_writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                ORDER BY task_id, idx
                """,
                (thread_id, checkpoint_ns, cid),
            ).fetchall()

        raw_type = row["type"] or "msgpack|msgpack"
        if "|" in raw_type:
            ckpt_type, meta_type = raw_type.split("|", 1)
        else:
            ckpt_type, meta_type = raw_type, raw_type
        checkpoint = self.serde.loads_typed((ckpt_type, bytes(row["checkpoint"])))
        metadata = self.serde.loads_typed((meta_type, bytes(row["metadata"])))
        pending_writes = [
            (
                w["task_id"],
                w["channel"],
                self.serde.loads_typed((w["type"] or "json", bytes(w["value"]))),
            )
            for w in write_rows
        ]
        parent_cfg = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": row["parent_checkpoint_id"],
                }
            }
            if row["parent_checkpoint_id"]
            else None
        )
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": cid,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_cfg,
            pending_writes=pending_writes,
        )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        parent_checkpoint_id = configurable.get("checkpoint_id")

        ckpt_type, ckpt_bytes = self.serde.dumps_typed(checkpoint)
        meta_type, meta_bytes = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))
        stored_type = f"{ckpt_type}|{meta_type}"

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO langgraph_checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE SET
                    parent_checkpoint_id = excluded.parent_checkpoint_id,
                    type = excluded.type,
                    checkpoint = excluded.checkpoint,
                    metadata = excluded.metadata
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    parent_checkpoint_id,
                    stored_type,
                    ckpt_bytes,
                    meta_bytes,
                ),
            )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = str(configurable["checkpoint_id"])

        with get_connection(self.db_path) as conn:
            for idx, (channel, value) in enumerate(writes):
                write_idx = WRITES_IDX_MAP.get(channel, idx)
                val_type, val_bytes = self.serde.dumps_typed(value)
                conflict_clause = (
                    "ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx) DO NOTHING"
                    if write_idx >= 0
                    else """ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx) DO UPDATE SET
                        channel = excluded.channel,
                        type = excluded.type,
                        value = excluded.value,
                        task_path = excluded.task_path"""
                )
                conn.execute(
                    f"""
                    INSERT INTO langgraph_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value, task_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    {conflict_clause}
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        write_idx,
                        channel,
                        val_type,
                        val_bytes,
                        task_path,
                    ),
                )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        if not config:
            return
        configurable = config.get("configurable", {})
        thread_id = str(configurable.get("thread_id", ""))
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        before_id = get_checkpoint_id(before) if before else None
        if not thread_id:
            return

        sql = """
            SELECT checkpoint_id FROM langgraph_checkpoints
            WHERE thread_id = ? AND checkpoint_ns = ?
        """
        params: list[Any] = [thread_id, checkpoint_ns]
        if before_id:
            sql += " AND checkpoint_id < ?"
            params.append(before_id)
        sql += " ORDER BY checkpoint_id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))

        with get_connection(self.db_path) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

        for row in rows:
            tup = self.get_tuple(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": row["checkpoint_id"],
                    }
                }
            )
            if tup:
                yield tup

    def delete_thread(self, thread_id: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM langgraph_writes WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM langgraph_checkpoints WHERE thread_id = ?", (thread_id,))
