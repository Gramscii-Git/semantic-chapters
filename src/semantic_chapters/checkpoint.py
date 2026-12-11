"""Store verified topic build stages and resume only an identical build."""

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TypeVar

from filelock import FileLock

from .index import Record

T = TypeVar("T", bound=Record)


class Checkpoint:
    def __init__(self, database: sqlite3.Connection):
        self.database = database

    def remember(
        self, key: str, schema: type[T], produce: Callable[[], T], *, keep: Callable[[T], bool] = lambda value: True,
    ) -> T:
        """The stage saved under `key`, else the one `produce` makes, saved unless `keep` refuses it: a refused stage,
        such as an unverified section, is produced again by the next build on this checkpoint."""
        row = self.database.execute("SELECT payload FROM stages WHERE key = ?", (key,)).fetchone()
        if row is not None:
            return schema.model_validate_json(row[0])
        value = produce()
        if not keep(value):
            return value
        with self.database:
            self.database.execute("INSERT INTO stages VALUES (?, ?)", (key, value.model_dump_json()))
        return value


@contextmanager
def open_checkpoint(path: Path, manifest: dict) -> Iterator[Checkpoint]:
    path = path.resolve()
    fingerprint = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    with FileLock(f"{path}.lock", timeout=0), closing(sqlite3.connect(path, timeout=0)) as database:
        with database:
            database.execute("CREATE TABLE IF NOT EXISTS metadata (fingerprint TEXT NOT NULL)")
            database.execute("CREATE TABLE IF NOT EXISTS stages (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            existing = database.execute("SELECT fingerprint FROM metadata").fetchone()
            if existing is None:
                database.execute("INSERT INTO metadata VALUES (?)", (fingerprint,))
            elif existing[0] != fingerprint:
                raise ValueError("checkpoint belongs to a different build; choose a different checkpoint path")
        yield Checkpoint(database)
