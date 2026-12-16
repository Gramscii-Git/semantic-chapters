"""Store verified topic build stages, and resume a build whose stages would come out the same."""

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


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _parts(manifest: dict) -> dict[str, str]:
    """A digest for each part of the manifest, and for each entry of a part that is a mapping: a checkpoint of another
    build can then name the setting, prompt or model that differs. The part `format` says what the stages hold."""
    parts = {}
    for name, value in manifest.items():
        entries = {f"{name}.{key}": item for key, item in value.items()} if isinstance(value, dict) else {name: value}
        parts.update({part: _digest(item) for part, item in entries.items()})
    return parts


@contextmanager
def open_checkpoint(path: Path, manifest: dict) -> Iterator[Checkpoint]:
    path = path.resolve()
    parts = _parts(manifest)
    with FileLock(f"{path}.lock", timeout=0), closing(sqlite3.connect(path, timeout=0)) as database:
        with database:
            database.execute("CREATE TABLE IF NOT EXISTS metadata (fingerprint TEXT NOT NULL)")
            database.execute("CREATE TABLE IF NOT EXISTS parts (name TEXT PRIMARY KEY, digest TEXT NOT NULL)")
            database.execute("CREATE TABLE IF NOT EXISTS stages (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            existing = database.execute("SELECT fingerprint FROM metadata").fetchone()
            saved = dict(database.execute("SELECT name, digest FROM parts"))
            if existing is None:
                database.execute("INSERT INTO metadata VALUES (?)", (_digest(parts),))
                database.executemany("INSERT INTO parts VALUES (?, ?)", parts.items())
            elif not saved or saved.get("format") != parts.get("format"):  # before 0.5.2 a checkpoint held no parts
                raise ValueError(
                    "checkpoint was written by another version of semantic-chapters: finish its build with that"
                    " version, or choose a different checkpoint path"
                )
            elif saved != parts:
                differing = sorted(name for name in saved.keys() | parts.keys() if saved.get(name) != parts.get(name))
                raise ValueError(
                    f"checkpoint belongs to a different build ({', '.join(differing)}); choose a different checkpoint"
                    " path"
                )
        yield Checkpoint(database)
