"""Vectors in DATA_DIR/knowledge/vectors.db with sqlite-vec.

A separate file from app.db: the vec0 table needs the extension, and app.db must open (and
migrate) without the rag extra. One vec0 table per vector size, so changing the embedding model
never mixes vectors of different sizes; chunk ids link back to app.db `chunks`.
"""

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from . import deps


class VectorStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()  # one writer at a time; searches are short

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A connection with sqlite-vec loaded; committed and closed afterwards."""
        deps.require()
        import sqlite_vec

        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _table(dims: int) -> str:
        if not isinstance(dims, int) or not 1 <= dims <= 16384:
            raise ValueError(f"bad vector size {dims}")
        return f"vec_{dims}"  # the size is an int, so this name is safe to put in SQL

    def _ensure(self, conn: sqlite3.Connection, dims: int) -> str:
        table = self._table(dims)
        conn.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING vec0("
            f"chunk_id TEXT PRIMARY KEY, embedding float[{dims}] distance_metric=cosine)"
        )
        return table

    def add(self, chunk_ids: list[str], vectors: list[list[float]]) -> None:
        if not chunk_ids:
            return
        import sqlite_vec

        dims = len(vectors[0])
        with self._lock, self._connect() as conn:
            table = self._ensure(conn, dims)
            conn.executemany(
                f"INSERT OR REPLACE INTO {table}(chunk_id, embedding) VALUES (?, ?)",
                [(cid, sqlite_vec.serialize_float32(v)) for cid, v in zip(chunk_ids, vectors, strict=True)],
            )

    def delete(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        with self._lock, self._connect() as conn:
            for (table,) in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'vec_[0-9]*'"
            ):
                if table.count("_") == 1:  # vec_<dims>, not vec0 shadow tables (vec_<dims>_chunks...)
                    conn.executemany(f"DELETE FROM {table} WHERE chunk_id = ?", [(c,) for c in chunk_ids])

    def search(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        """(chunk_id, cosine distance) nearest first; empty when nothing of this size is stored."""
        import sqlite_vec

        table = self._table(len(vector))
        with self._connect() as conn:
            exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (table,)).fetchone()
            if not exists:
                return []
            rows = conn.execute(
                f"SELECT chunk_id, distance FROM {table} WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (sqlite_vec.serialize_float32(vector), k),
            ).fetchall()
        return [(cid, float(d)) for cid, d in rows]
