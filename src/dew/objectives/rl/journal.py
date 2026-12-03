"""Durable episode boundaries and pending actions in a per-rank SQLite WAL."""

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np

from dew._files import Unlocking, locked
from dew._hashing import array_fingerprint
from dew.batch import Variables
from dew.inference.rollouts import Draw

from .episodes import Episode, EpisodeId
from .records import draw_record, episode_from_record, record_json


def policy_digest(variables: Variables) -> str:
    """Hash local policy shards for recovery checks without gathering a model."""
    digest = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_flatten_with_path(variables)[0]:
        digest.update(str(path).encode())
        shards = leaf.addressable_shards if isinstance(leaf, jax.Array) else ()
        values = [(str(shard.index), np.asarray(shard.data)) for shard in shards]
        if not shards:
            values = [("local", np.asarray(leaf))]
        for index, value in values:
            digest.update(index.encode())
            # Each shard by its named dtype, shape and bytes, so a float8 variant's equal bytes differ.
            array_fingerprint(digest, value)
    return digest.hexdigest()


def _cohort(connection: sqlite3.Connection, cohort: str, signature: str, binding: str) -> str:
    """Create the journal's tables and settle which binding this cohort has.

    A cohort already recorded has to present the same signature, and the
    binding it was recorded under is the one the run adopts.
    """
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS cohorts (id TEXT PRIMARY KEY, signature TEXT, binding TEXT)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS turns (cohort TEXT, sample INTEGER, episode TEXT, "
        "pending TEXT, snapshot BLOB, PRIMARY KEY(cohort, sample))"
    )
    with connection:
        row = connection.execute("SELECT signature, binding FROM cohorts WHERE id=?", (cohort,)).fetchone()
        if row is None:
            connection.execute("INSERT INTO cohorts VALUES (?, ?, ?)", (cohort, signature, binding))
        elif row[0] != signature:
            raise ValueError(
                "journal recovery requires the same policy, tasks, topology and sampling controls"
            )
        else:
            binding = row[1]
    return binding


@dataclass(frozen=True)
class SavedTurn:
    """One committed turn: the episode so far, any pending draw, the snapshot."""

    episode: Episode
    pending: Draw | None
    snapshot: bytes


class JournalRun:
    """Read and write one cohort's turns in an open journal connection.

    Every write commits before the next tool call, so a run that dies
    between turns resumes from the last committed one.
    """

    def __init__(self, connection: sqlite3.Connection, cohort: str, binding: str):
        self.connection, self.cohort, self.binding = connection, cohort, binding

    def align(self, binding: str) -> None:
        """Adopt `binding` as this cohort's collection origin.

        A cohort that already holds turns keeps the binding it was
        recorded under, so ranks cannot disagree about which snapshot the
        stored actions were drawn from.
        """
        if binding == self.binding:
            return
        if self.connection.execute("SELECT 1 FROM turns WHERE cohort=? LIMIT 1", (self.cohort,)).fetchone():
            raise ValueError("journal ranks retain different collection bindings")
        with self.connection:
            self.connection.execute("UPDATE cohorts SET binding=? WHERE id=?", (binding, self.cohort))
        self.binding = binding

    def load(self, identity: EpisodeId) -> SavedTurn | None:
        """Read one sample's saved turn, or None when it has none yet."""
        row = self.connection.execute(
            "SELECT episode, pending, snapshot FROM turns WHERE cohort=? AND sample=?",
            (self.cohort, identity.sample),
        ).fetchone()
        if row is None:
            return None
        episode = episode_from_record(json.loads(row[0]))
        if episode.identity != identity or episode._binding_id != self.binding:
            raise ValueError("journal episode identity or policy binding differs")
        return SavedTurn(
            episode, None if row[1] is None else draw_record(json.loads(row[1]), episode.sampling),
            bytes(row[2]))

    def save(self, episode: Episode, pending: Draw | None, snapshot: bytes) -> None:
        """Commit one sample's episode, its pending draw and the environment snapshot."""
        if episode._binding_id != self.binding:
            raise ValueError("journal cannot mix collection bindings")
        encoded = record_json(episode)
        action = None if pending is None else record_json(pending)
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO turns VALUES (?, ?, ?, ?, ?)",
                                    (self.cohort, episode.identity.sample, encoded, action, snapshot))


@dataclass(frozen=True)
class EpisodeJournal:
    """Saves each completed turn to disk before the next tool call or trainer update.

    `directory` belongs to one run. Each rank writes its own SQLite file, and
    an flock keeps out a second writer. The database runs in WAL mode with
    `synchronous=FULL`. Recovery needs the same cohort layout, controls,
    policy shards and key. An environment snapshot must hold all the state
    needed to continue, and the environment must make the external effects
    of a pending call idempotent. A completed turn that was committed never
    runs again.
    """

    directory: str

    @contextmanager
    def open(self, cohort: str, signature: str, binding: str) -> Iterator[JournalRun]:
        """Open this rank's journal file and yield the run for one cohort.

        The file stays locked for the caller until the context exits, and
        opening a file someone else holds fails at once. A cohort that is
        already recorded must present the same signature, and its stored
        binding replaces the caller's.
        """
        directory = Path(self.directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"rank-{jax.process_index()}.sqlite"
        # The rank's lock file holds no bytes, which a Windows lock would keep from other readers (`locked`);
        # its close releases the lock first (`Unlocking`).
        with Unlocking(path.with_suffix(".lock"), "a+") as lock:
            locked(lock, wait=False)
            connection = sqlite3.connect(path)
            try:
                yield JournalRun(connection, cohort, _cohort(connection, cohort, signature, binding))
            finally:
                connection.close()
