"""Training reads whose positions a main saved before Dew read them otherwise (tests/fixtures/positions,
written by tools/positions_saved_by_main.py at that main), with what that main read next (`NEXT`): a corpus
shuffled whole and filtered, a read cut per share whose share that main repeated under its shuffle
(`dew.data.plan.PASSES`); two packed corpora joined and balanced, one packed along `ids` and renamed to
`text`, whose rows' work that main read along `text` (`dew.data.balance.arriving_work`); two joined whose
layouts were renamed apart, and a pack of two fields whose first's layout was renamed, each read along `text`
by its size; layouts renamed over others', read by the names a main carried them under, as it took a pack's
columns to be (`inventoried`) and as it read a field's layout by its name (`masked_apart`); a run's
packed stream repeated before its batch, each pass of which a main read in its first's order
(`run_packed`); a stream given a draw a row and repeated as written, each pass of which a main drew as its
first (`drawn_stream`); and a stream given a draw a row by a program's Grain step and one by Dew's random
step, repeated as written, each pass of which main f708a04cd drew the Grain step's as its first and Dew's
anew (`drawn_grain_stream`)."""

import hashlib

import jax
import numpy as np

from dew.data import Memory, concat
from dew.data.compile import compile, fitted
from dew.data.dataset import Loader, Loading
from dew.data.pipeline import ObjectiveData, Pipeline, WorkBalance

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


def overwritten() -> Pipeline:
    """Documents packed along `text` into windows of 16 tokens, each beside an `extra` entry, `text`'s segment
    ids renamed to `x_segment_ids` and then `extra`'s renamed over them, in batches of four balanced by their
    windows' work: main 6d8bbaa51 read `x`, the segment ids `extra`'s rename left, by the name it carried
    `text`'s under; `text`, whose own were overwritten, is read by its size."""
    rows = Pipeline(Memory([{"text": np.full(2 + index % 6, 200 + index, np.int32),
                             "extra": np.full(1 + index % 3, 300 + index, np.int32)} for index in range(12)]))
    packed = rows.pack(16, fields=("text",), along=(("extra", 16),))
    renamed = packed.rename_columns({"text_segment_ids": "x_segment_ids"})
    overwritten = renamed.rename_columns({"extra_segment_ids": "x_segment_ids"})
    return overwritten.batch(4, balance=WorkBalance(steps=2))


def renamed_overwritten() -> Pipeline:
    """Documents packed along `text` into windows of 16 tokens, each beside an `ids` entry of another length,
    `text` renamed to `tokens` and its segment ids to `x_segment_ids`, then `ids`' renamed over them, in
    batches of four balanced by their windows' work: main 6d8bbaa51 read `x`, the segment ids `ids`' rename
    left, and named no rule, as no column of `text` was left by that name; read as records are projected,
    `tokens` is read by its size."""
    rows = Pipeline(Memory([{"text": np.full(2 + index % 6, 200 + index, np.int32),
                             "ids": np.full(1 + index % 3, 300 + index, np.int32)} for index in range(12)]))
    packed = rows.pack(16, fields=("text",), along=(("ids", 16),))
    renamed = packed.rename_columns({"text": "tokens", "text_segment_ids": "x_segment_ids"})
    overwritten = renamed.rename_columns({"ids_segment_ids": "x_segment_ids"})
    return overwritten.batch(4, balance=WorkBalance(steps=2))


def overwritten_validity() -> Pipeline:
    """Rows of one document each, unequal, held in memory with `text`'s segment ids and validity (its
    attention mask) beside another layout's segment ids: `text`'s mask renamed to `v_attention_mask`, its
    segment ids to `x_segment_ids`, and the other's renamed over them, in batches of four balanced by their
    work. Main 6d8bbaa51 read `x`, the other layout's, and named the carried rule; read as records are
    projected, `text` is read by its mask, as `v`, the carried rule named too: one name over two readings."""
    def row(index: int) -> dict:
        length, other = 1 + index % 8, 1 + (index * 5) % 8
        return {"index": np.asarray(index), "text": np.ones(8, np.int32),
                "text_segment_ids": np.asarray([1] * length + [0] * (8 - length), np.int32),
                "text_attention_mask": np.asarray([True] * length + [False] * (8 - length)),
                "other_segment_ids": np.asarray([1] * other + [0] * (8 - other), np.int32)}

    rows = Pipeline(Memory([row(index) for index in range(16)]))
    renamed = rows.rename_columns({"text_attention_mask": "v_attention_mask",
                                   "text_segment_ids": "x_segment_ids"})
    overwritten = renamed.rename_columns({"other_segment_ids": "x_segment_ids"})
    return overwritten.batch(4, balance=WorkBalance(steps=2))


def inventoried() -> Pipeline:
    """Documents packed along `text` and `ids` into windows of 16 tokens, each beside an `extra` entry, `text`
    and its layout removed, `ids` renamed to `tokens`, `extra` to `text` and its segment ids to `ids`', in
    batches of four balanced by their windows' work: main 6d8bbaa51, which took the windows to hold segment
    ids of `ids` too, read `ids` by those, `extra`'s, and named the carried names; `tokens` holds no segment
    ids of its own, and is read by its size."""
    rows = Pipeline(Memory([{"text": np.full(2 + index % 6, 200 + index, np.int32),
                             "ids": np.full(2 + index % 6, 400 + index, np.int32),
                             "extra": np.full(1 + index % 3, 300 + index, np.int32)} for index in range(12)]))
    packed = rows.pack(16, fields=("text", "ids"), along=(("extra", 16),))
    moved = packed.remove_columns("text", "text_segment_ids", "text_positions").rename_columns(
        {"ids": "tokens", "extra": "text", "extra_segment_ids": "ids_segment_ids"})
    return moved.batch(4, balance=WorkBalance(steps=2))


def masked_apart() -> Pipeline:
    """Rows of one document each, unequal, held in memory with `text`'s segment ids and validity beside
    another's validity: `text`'s segment ids renamed to `x_segment_ids`, its mask to `v_attention_mask` and
    the other's to `x_attention_mask`, in batches of four balanced by their work. Main 117412657 read `x` by
    the columns named after it, the other's mask among them, and named the projected names; `x`'s own are
    `text`'s segment ids and mask."""
    def row(index: int) -> dict:
        length, other = 1 + index % 8, 1 + (index * 5) % 8
        return {"index": np.asarray(index), "text": np.ones(8, np.int32),
                "text_segment_ids": np.asarray([1] * length + [0] * (8 - length), np.int32),
                "text_attention_mask": np.asarray([True] * length + [False] * (8 - length)),
                "other_attention_mask": np.asarray([True] * other + [False] * (8 - other))}

    rows = Pipeline(Memory([row(index) for index in range(16)]))
    moved = rows.rename_columns({"text_segment_ids": "x_segment_ids",
                                 "text_attention_mask": "v_attention_mask",
                                 "other_attention_mask": "x_attention_mask"})
    return moved.batch(4, balance=WorkBalance(steps=2))


def even(row) -> bool:
    """Documents whose first token is even."""
    return int(np.asarray(row["text"]).ravel()[0]) % 2 == 0


def run_packed() -> Loader:
    """Sixteen documents shuffled whole, those of an even first token kept, packed into windows of 8 tokens,
    read as a run reads it (`fitted`): the pack ends each pass with what it holds, so the run's read repeats
    its packed rows before the batch, each pass of which main 32634ba0f read in the first pass's order."""
    rows = Pipeline(Memory([{"text": np.full(2 + index % 3, 10 + index, np.int32)} for index in range(16)]))
    chain = rows.shuffle(seed=7).filter(even, reason="odd", identity="saved-even@1").pack(8).batch(1)
    return fitted(chain.read("indexed").loading(READ), None, objective=ObjectiveData())[0]


LENGTHS = (3, 8, 1, 5, 2, 7, 4, 6, 8, 1, 6, 3, 5, 2, 7, 4, 1, 8, 2, 6, 3, 7, 5, 4, 6, 1, 8, 3, 2, 5, 7, 4)
"""The lengths of `renamed_alone`'s documents, in order."""


def renamed_alone() -> Pipeline:
    """Rows of one document each, unequal, held in memory, the first slot missing, `text` renamed to `tokens`
    alone, its segment ids keeping their name, in batches of four balanced by their work. Main 117412657
    named no rule and read `text`'s work by the segment ids named after it, which needs no `text` column."""
    rows = [{"index": np.asarray(index), "text": np.ones(8, np.int32),
             "text_segment_ids": np.asarray([1] * length + [0] * (8 - length), np.int32)}
            for index, length in enumerate(LENGTHS)]
    return Pipeline(Memory([None, *rows])).rename_columns({"text": "tokens"}).batch(
        4, balance=WorkBalance(steps=2))


def labels_left() -> Pipeline:
    """Three token fields packed together, `text`, `ids` and `labels`, the first's column and layout and the
    second's column removed: `labels` alone reaches the batch, in batches of four balanced by its size. Main
    117412657 named no rule and read `labels`, the columns its packs made (`Pack.columns`)."""
    rows = Pipeline(Memory([{"text": np.full(2 + index % 6, 200 + index, np.int32),
                             "ids": np.full(2 + index % 6, 400 + index, np.int32),
                             "labels": np.full(2 + index % 6, 600 + index, np.int32)}
                            for index in range(12)]))
    packed = rows.pack(16, fields=("text", "ids", "labels"))
    left = packed.remove_columns("text", "text_segment_ids", "text_positions", "ids")
    return left.batch(4, balance=WorkBalance(steps=2))


class DropText:
    """Drops `text` and its layout from each record, and says so of the fields it is given: their mapping
    filtered, as a program's own step states what it makes (`dew.data.pipeline.Declares`)."""

    DROPPED = ("text", "text_segment_ids", "text_positions")

    def __call__(self, record):
        return {name: value for name, value in record.items() if name not in self.DROPPED}

    def declared(self, facts):
        fields = facts.get("fields", {})
        kept = {name: shape for name, shape in fields.items() if name not in self.DROPPED}
        return {**facts, "fields": kept}


def dropped_text() -> Pipeline:
    """Documents packed along `text` and `x` into windows of 16 tokens, `text` and its layout then dropped by
    a step of the program's own that filters the fields its facts map (`DropText`), in batches of four
    balanced by their windows' work: main 117412657 read `x`'s, by the names it carried past the step, and
    named that reading (`WorkBalance.PROJECTED`)."""
    rows = Pipeline(Memory([{"text": np.full(2 + index % 6, 200 + index, np.int32),
                             "x": np.full(2 + index % 6, 300 + index, np.int32)} for index in range(12)]))
    packed = rows.pack(16, fields=("text", "x"))
    return packed.map(DropText(), identity="saved-drop-text@1").batch(4, balance=WorkBalance(steps=2))


class Unmasked:
    """Keeps each record, and says its `v_attention_mask` holds values of no fixed shape
    (`dew.data.facts.unshaped`), as a program's own step that asserts no shape of a mask might."""

    def __call__(self, record):
        return record

    def declared(self, facts):
        from dew.data.facts import unshaped

        return unshaped(facts, "v_attention_mask")


def unmasked() -> Pipeline:
    """Rows of one document each, eight tokens wide, its validity marking how many hold one (`text` and
    `text_attention_mask`), renamed to `tokens` and `v_attention_mask`, then a step of the program's own that
    leaves the mask of no fixed shape (`Unmasked`), in batches of four balanced by their work: main 517d5a7d0
    read the mask as gone, dealt the rows by the size of `tokens`, and named that reading
    (`WorkBalance.LAYOUTS`)."""
    def row(index: int) -> dict:
        valid = 1 + (index * 3) % 8
        return {"index": np.asarray(index), "text": np.full(8, 100 + index, np.int32),
                "text_attention_mask": np.asarray([True] * valid + [False] * (8 - valid))}

    rows = Pipeline(Memory([row(index) for index in range(16)]))
    renamed = rows.rename_columns({"text": "tokens", "text_attention_mask": "v_attention_mask"})
    return renamed.map(Unmasked(), identity="saved-unmasked@1").batch(4, balance=WorkBalance(steps=2))


def drawn(row, rng) -> dict:
    """`row` with a draw of its own (`draw`)."""
    return {**row, "draw": np.int64(rng.integers(0, 1 << 30))}


def drawn_stream() -> Loader:
    """Four rows read as a stream, each given a draw (`drawn`), repeated as written, in batches of one: main
    7cb5d7ee3 drew each pass's rows as its first pass drew them (`dew.data.plan.STREAM_DRAWS`)."""
    rows = Pipeline(Memory([{"i": np.int64(index)} for index in range(4)]))
    return compile(rows.random_map(drawn, identity="saved-drawn@1").repeat().batch(1), read="streamed",
                   seed=0, loading=READ)


def native_drawn(row, rng) -> dict:
    """`row` with a draw a program's own Grain step gives it (`native`)."""
    return {**row, "native": np.int64(rng.integers(0, 1 << 30))}


def drawn_grain_stream() -> Loader:
    """Four rows read as a stream, each given a draw by a program's own Grain step (`native_drawn`, under a
    `map`) and then one by Dew's random step (`drawn`), repeated as written, in batches of one: main
    f708a04cd drew each pass's Grain draws as its first pass drew them, and Dew's anew
    (`dew.data.plan.NATIVE_DRAWS`, `STREAM_DRAWS`)."""
    rows = Pipeline(Memory([{"i": np.int64(index)} for index in range(4)]))
    native = rows.grain(lambda read: read.random_map(native_drawn).map(dict), identity="saved-native@1")
    return compile(native.random_map(drawn, identity="saved-drawn-after@1").repeat().batch(1),
                   read="streamed", seed=0, loading=READ)


def whole(batch) -> str:
    """A digest of every leaf of a batch, each by its path, its type, its shape and its bytes."""
    digest = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_leaves_with_path(dict(batch)):
        held = np.asarray(leaf)
        digest.update(f"{jax.tree_util.keystr(path)}:{held.dtype.str}:{held.shape}".encode())
        digest.update(np.ascontiguousarray(held).tobytes())
    return digest.hexdigest()[:16]


def seen(batch) -> dict:
    """What a batch of these reads holds: each row's index and its draw, or the documents each packed row
    holds in order, each document's tokens one value of its own."""
    if "i" in batch or "index" in batch:
        return {key: np.asarray(batch[key]).tolist() for key in ("i", "index", "draw", "native")
                if key in batch}
    field = next(name for name in ("text", "tokens", "labels", "x") if name in batch)
    return {field: [[int(token) for token in dict.fromkeys(row.tolist()) if token]
                    for row in np.asarray(batch[field])]}


SAVED = {"cut_share": (cut_share, 3), "renamed_packs": (renamed_packs, 2),
         "apart_join": (lambda: compile(apart_join(), seed=0, loading=READ), 2),
         "two_fields": (lambda: compile(two_fields(), seed=0, loading=READ), 2),
         "two_fields_carried": (lambda: compile(two_fields(), seed=0, loading=READ), 2),
         "overwritten": (lambda: compile(overwritten(), seed=0, loading=READ), 2),
         "renamed_overwritten": (lambda: compile(renamed_overwritten(), seed=0, loading=READ), 2),
         "overwritten_validity": (
             lambda: compile(overwritten_validity(), read="indexed", seed=0, loading=READ), 2),
         "inventoried": (lambda: compile(inventoried(), seed=0, loading=READ), 2),
         "masked_apart": (lambda: compile(masked_apart(), read="indexed", seed=0, loading=READ), 2),
         "run_packed": (run_packed, 5),
         "renamed_alone": (lambda: compile(renamed_alone(), read="indexed", seed=0, loading=READ), 2),
         "labels_left": (lambda: compile(labels_left(), seed=0, loading=READ), 2),
         "dropped_text": (lambda: compile(dropped_text(), seed=0, loading=READ), 2),
         "unmasked": (lambda: compile(unmasked(), read="indexed", seed=0, loading=READ), 2),
         "drawn_stream": (drawn_stream, 2), "drawn_grain_stream": (drawn_grain_stream, 2)}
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
        {"text": [[200, 201, 202, 203, 206], [204, 205, 207], [208, 209, 210], [211]]}],
    "two_fields_carried": [
        {"text": [[211], [211], [200, 201, 202, 203, 206], [200, 201, 202, 203, 206]]},
        {"text": [[208, 209, 210], [208, 209, 210], [204, 205, 207], [204, 205, 207]]},
        {"text": [[211], [211], [200, 201, 202, 203, 206], [200, 201, 202, 203, 206]]}],
    "overwritten": [
        {"text": [[211], [211], [208, 209, 210], [208, 209, 210]]},
        {"text": [[200, 201, 202, 203, 206], [200, 201, 202, 203, 206], [204, 205, 207], [204, 205, 207]]},
        {"text": [[211], [211], [208, 209, 210], [208, 209, 210]]}],
    "renamed_overwritten": [
        {"tokens": [[211], [211], [208, 209, 210], [208, 209, 210]]},
        {"tokens": [[200, 201, 202, 203, 206], [200, 201, 202, 203, 206], [204, 205, 207], [204, 205, 207]]},
        {"tokens": [[211], [211], [208, 209, 210], [208, 209, 210]]}],
    "overwritten_validity": [
        {"index": [8, 13, 10, 15]},
        {"index": [12, 9, 14, 11]},
        {"index": [0, 5, 2, 7]}],
    "inventoried": [
        {"text": [[311], [311], [308, 309, 310], [308, 309, 310]]},
        {"text": [[300, 301, 302, 303, 306], [300, 301, 302, 303, 306], [304, 305, 307], [304, 305, 307]]},
        {"text": [[311], [311], [308, 309, 310], [308, 309, 310]]}],
    "masked_apart": [
        {"index": [8, 9, 13, 10]},
        {"index": [11, 15, 12, 14]},
        {"index": [0, 1, 5, 2]}],
    "run_packed": [{"text": [[16, 20, 10]]}, {"text": [[18, 24]]}, {"text": [[22]]}, {"text": [[14, 12]]},
                   {"text": [[16, 20, 10]]}, {"text": [[18, 24]]}],
    "renamed_alone": [
        {"index": [9, 13, 11, 15]},
        {"index": [12, 10, 14, 8]},
        {"index": [16, 18, 20, 23]}],
    "labels_left": [{"labels": [[600, 601, 602, 603, 606], [604, 605, 607], [608, 609, 610], [611]]}] * 3,
    "dropped_text": [{"x": [[300, 301, 302, 303, 306], [304, 305, 307], [308, 309, 310], [311]]}] * 3,
    "unmasked": [{"index": [8, 9, 10, 11]}, {"index": [12, 13, 14, 15]}, {"index": [0, 1, 2, 3]}],
    "drawn_stream": [{"i": [2], "draw": [1020206307]}, {"i": [3], "draw": [1046844838]},
                     {"i": [0], "draw": [668646694]}, {"i": [1], "draw": [1067426152]},
                     {"i": [2], "draw": [1020206307]}, {"i": [3], "draw": [1046844838]}],
    "drawn_grain_stream": [
        {"i": [2], "draw": [257686067], "native": [1028276356]},
        {"i": [3], "draw": [845834252], "native": [521982283]},
        {"i": [0], "draw": [1041905429], "native": [541004530]},
        {"i": [1], "draw": [412745163], "native": [261038461]},
        {"i": [2], "draw": [450179821], "native": [1028276356]},
        {"i": [3], "draw": [203867111], "native": [521982283]}]}
"""The batches a main read next of each read past its position (`seen`): main 07214f13f70 a share it drew
with replacement under its shuffle's endless repeat, and windows it dealt by their work along `text`; main
6b3f5b9af the windows of the joined layouts renamed apart and of the two fields, dealt by `text`'s size; main
6d8bbaa51 the two fields' and the overwritten layouts' windows and rows, dealt by the names it carried, and
the inventoried layout's by the segment ids it took to be `ids`'; main 117412657 the rows whose masks were
renamed apart, dealt by the columns named after `x`, and the rows whose `text` alone was renamed, dealt by
`text`'s segment ids, and the windows whose `text` a step of the program's own dropped, dealt by `x`'s; main
32634ba0f a run's packed windows, each pass in the first pass's order; main 517d5a7d0 the rows whose mask a
step of the program's own left of no fixed shape, dealt by the size of `tokens`; main 7cb5d7ee3 a stream's
draws, each pass's its first pass's."""

WHOLE = {
    "apart_join": ["c7cd345f29567c57", "356c8c88fe45270c", "c7cd345f29567c57"],
    "two_fields": ["e3903fdd2c5422ca", "e3903fdd2c5422ca", "e3903fdd2c5422ca"],
    "two_fields_carried": ["6d51f9db7cbe9f07", "9fc45596a91db97b", "6d51f9db7cbe9f07"],
    "overwritten": ["dfa617aff9fcef51", "1a67790bbc7abac5", "dfa617aff9fcef51"],
    "renamed_overwritten": ["4a448cf9a201ef39", "55cb53ac1014abe6", "4a448cf9a201ef39"],
    "overwritten_validity": ["a7d327ff5939dbf0", "4b81f71cf07b0acc", "95c09bd33c7fd6fe"],
    "inventoried": ["80ab780965578257", "14d3b752eb56734d", "80ab780965578257"],
    "masked_apart": ["8ae450218af01c6e", "414183fd35860480", "af5ae95353564c80"],
    "run_packed": ["f14c678ebacf4fcf", "61b69582a8a2e6b9", "bcc30df3486d11d8", "120f5700c9ef78a9",
                   "f14c678ebacf4fcf", "61b69582a8a2e6b9"],
    "renamed_alone": ["0fd70e5450303cee", "4844a45ff79f1873", "42bec15da7965725"],
    "labels_left": ["c474dc2227b83a4c"] * 3,
    "unmasked": ["f4e8a7393ef846e4", "aa8a5114808a8a70", "a2dcd40fe5796216"],
    "drawn_stream": ["7caf5297e6082c39", "eae0752dc7bab4ab", "b434d999100c5ed5", "cd846fd917dcbd3d",
                     "7caf5297e6082c39", "eae0752dc7bab4ab"],
    "drawn_grain_stream": ["f852a7839cd6957e", "be530b7e4eed2c18", "d3708d839bf70bd0", "93a8f0af75dfaf53",
                           "5946210bbf53ee79", "2dd52081be60dfa4"]}
"""The digests (`whole`) of every leaf of the batches those mains read next, where recorded."""
