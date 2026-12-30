"""Training reads whose positions a main saved before Dew read them otherwise (tests/fixtures/positions,
written by tools/positions_saved_by_main.py at that main), with what that main read next (`NEXT`): a corpus
shuffled whole and filtered, a read cut per share whose share that main repeated under its shuffle
(`dew.data.plan.PASSES`); two packed corpora joined and balanced, one packed along `ids` and renamed to
`text`, whose rows' work that main read along `text` (`dew.data.balance.arriving_work`); two joined whose
layouts were renamed apart, and a pack of two fields whose first's layout was renamed, each read along `text`
by its size."""

import numpy as np

from dew.data import Memory, concat
from dew.data.compile import compile
from dew.data.dataset import Loader, Loading
from dew.data.pipeline import Pipeline, WorkBalance

READ = Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1)


def kept(row) -> bool:
    """Every row kept: a filter past the shuffle, which cuts the read per share."""
    return True


def cut_share() -> Loader:
    """Twelve rows shuffled whole and filtered, in batches of four."""
    rows = Pipeline(Memory([{"i": np.int64(index)} for index in range(12)]))
    return compile(rows.shuffle(seed=1).filter(kept, reason="none", identity="saved-kept@1").batch(4),
                   read="indexed", seed=0, loading=READ)


def renamed_join() -> Pipeline:
    """Documents packed along `ids` into windows of 16 tokens and renamed to `text`, its layout with it,
    joined with documents packed along `text`, in batches of four balanced by their windows' work."""
    ids = Pipeline(Memory([{"ids": np.full(3 + index % 5, 100 + index, np.int32)} for index in range(12)]))
    text = Pipeline(Memory([{"text": np.full(2 + index % 6, 200 + index, np.int32)} for index in range(12)]))
    renamed = ids.pack(16, fields=("ids",)).rename_columns(
        {"ids": "text", "ids_segment_ids": "text_segment_ids", "ids_positions": "text_positions"})
    return concat([renamed, text.pack(16, fields=("text",))]).batch(4, balance=WorkBalance(steps=2))


def renamed_packs() -> Loader:
    """`renamed_join` read."""
    return compile(renamed_join(), seed=0, loading=READ)


def apart_join() -> Pipeline:
    """Two corpora packed along `text` into windows of 16 tokens, each beside an `extra` entry a document,
    joined, in batches of four balanced by their windows' work: each keeps `text` and renames the layouts
    apart, one `text`'s to `a_` and `extra`'s to `b_`, the other the reverse, so both hold `text`, `a_`
    and `b_` alike, and `text` alone is the token field they hold in common."""
    def packed(origin: int, layout: str, beside: str) -> Pipeline:
        rows = Pipeline(Memory([{"text": np.full(2 + index % 6, origin + index, np.int32),
                                 "extra": np.full(1, origin + index, np.int32)} for index in range(12)]))
        return rows.pack(16, fields=("text",), along=(("extra", 16),)).rename_columns(
            {f"{field}_{part}": f"{name}_{part}" for field, name in (("text", layout), ("extra", beside))
             for part in ("segment_ids", "positions")})
    joined = concat([packed(100, "a", "b"), packed(200, "b", "a")])
    return joined.batch(4, balance=WorkBalance(steps=2))


def two_fields() -> Pipeline:
    """Documents packed along `text` and `ids` into windows of 16 tokens, `text`'s layout renamed to `x_`, in
    batches of four balanced by their windows' work: both fields reach the batch, and that main read the
    first's work along `text`, by the size of its column."""
    rows = Pipeline(Memory([{"text": np.full(2 + index % 6, 200 + index, np.int32),
                             "ids": np.full(2 + index % 6, 300 + index, np.int32)} for index in range(12)]))
    packed = rows.pack(16, fields=("text", "ids")).rename_columns(
        {"text_segment_ids": "x_segment_ids", "text_positions": "x_positions"})
    return packed.batch(4, balance=WorkBalance(steps=2))


def seen(batch) -> dict:
    """What a batch of these reads holds: each row's index, or the documents each packed row holds in order,
    each document's tokens one value of its own."""
    if "i" in batch:
        return {"i": np.asarray(batch["i"]).tolist()}
    return {"text": [[int(token) for token in dict.fromkeys(row.tolist()) if token]
                     for row in np.asarray(batch["text"])]}


SAVED = {"cut_share": (cut_share, 3), "renamed_packs": (renamed_packs, 2),
         "apart_join": (lambda: compile(apart_join(), seed=0, loading=READ), 2),
         "two_fields": (lambda: compile(two_fields(), seed=0, loading=READ), 2)}
"""Each read whose position a main saved, and the steps it read before."""

NEXT = {
    "cut_share": [{"i": [6, 3, 0, 5]}, {"i": [2, 3, 4, 5]}, {"i": [2, 7, 4, 9]}],
    "renamed_packs": [
        {"text": [[211], [200, 201, 202, 203, 206], [100, 101, 102, 105], [109, 111]]},
        {"text": [[106, 107, 108], [208, 209, 210], [103, 104, 110], [204, 205, 207]]},
        {"text": [[211], [200, 201, 202, 203, 206], [100, 101, 102, 105], [109, 111]]}],
    "apart_join": [
        {"text": [[100, 101, 102, 103, 106], [104, 105, 107], [108, 109, 110], [111]]},
        {"text": [[200, 201, 202, 203, 206], [204, 205, 207], [208, 209, 210], [211]]},
        {"text": [[100, 101, 102, 103, 106], [104, 105, 107], [108, 109, 110], [111]]}],
    "two_fields": [
        {"text": [[200, 201, 202, 203, 206], [204, 205, 207], [208, 209, 210], [211]]},
        {"text": [[200, 201, 202, 203, 206], [204, 205, 207], [208, 209, 210], [211]]},
        {"text": [[200, 201, 202, 203, 206], [204, 205, 207], [208, 209, 210], [211]]}]}
"""The batches a main read next of each read past its position (`seen`): main 07214f13f70 a share it drew
with replacement under its shuffle's endless repeat, and windows it dealt by their work along `text`; main
6b3f5b9af the windows of the joined layouts renamed apart and of the two fields, dealt by `text`'s size."""
