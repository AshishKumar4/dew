"""The chains whose positions a main saved (`tools/positions_saved_by_main.py`, `tests/fixtures/positions`),
their steps declaring their identity or in `saved_steps`, so an edit elsewhere in the tests leaves the
positions resumable: phases on their own streams; a bounded mixture laid out and shuffled; phases and a mix
whose steps depend on a condition encoder (`Conditioned`); and an elastic ramped read whose shuffle moves its
batches (`elastic_ramped_moved`)."""

import numpy as np
from saved_steps import Conditioned, Tokens

from dew.data import Memory, Phase, Steps, phases
from dew.data.compile import compile
from dew.data.dataset import Loading
from dew.data.pipeline import Pipeline, mix

READ = Loading(workers=0, threads=1, read_buffer=1)

LENGTHS = (3, 11, 5, 17, 2, 9, 4, 13, 6, 8, 3, 21)
"""Documents' lengths, several longer than a window, so a layout cuts them across two, three or more."""


def fits(row) -> bool:
    """Whether a row fits its window: one in five of the lengths does not."""
    return int(row["length"]) % 5 != 0


def source(tag: int):
    """48 rows of the `tag`th source, of uneven lengths, some dropped, batched by 128 tokens: read per
    share."""
    rows = [{"id": np.int32(1000 * tag + index), "length": np.int32(3 + index % 11)} for index in range(48)]
    return (Memory(rows).map(Tokens(), identity="saved-tokens@1")
            .filter(fits, reason="too_long", identity="saved-fits@1").repeat().batch(tokens=128))


def step_phases(*steps):
    """Two sources read in two phases on the step clock, the first's to step 3, its rows through `steps`."""
    first = source(1)
    for step in steps:
        first = first.map(step)
    return compile(phases(Phase(first, Steps(3)), Phase(source(2))), read="indexed", loading=READ)


def bounded_mixture(layout: str):
    """Two corpora of documents mixed, laid out by `layout` (`strided` windows shuffled in a window, read
    streamed, or `held` packing shuffled whole, read into memory), read to two of each's examples."""
    pieces = [{"id": np.arange(length, dtype=np.int32) + 1000 * (index + 1)}
              for index, length in enumerate(LENGTHS)]
    corpora = [Pipeline(Memory([{"id": piece["id"] + offset} for piece in pieces], shard_rows=3)).named(name)
               for name, offset in (("left", 0), ("right", 100_000))]
    if layout == "strided":
        laid, read = mix(corpora).windows(4, stride=2, fields=("id",)).shuffle(seed=8, window=5), "streamed"
    else:
        laid, read = mix(corpora).pack(8, fields=("id",), policy="concat").shuffle(seed=4), "memory"
    return compile(laid.read(read).batch(2), read=read, examples=2 * len(LENGTHS))


def named(name: str, tag: int) -> Pipeline:
    """A corpus of 16 ids named `name`, each the `tag`th corpus's, read on without end."""
    return Pipeline(Memory({"id": np.arange(tag * 100, tag * 100 + 16, dtype=np.int32)}, shard_rows=4),
                    name=name).repeat()


def conditioned_phases():
    """`step_phases` with the first phase's rows through a step that depends on an encoder."""
    return step_phases(Conditioned())


def conditioned_mixture():
    """Two named corpora mixed by a seed, streamed, the first's rows through a step that depends on an
    encoder: a member of a streamed mix, kept by its digest."""
    return compile(mix([named("a", 1).map(Conditioned()), named("b", 2)], seed=4).batch(2), read="streamed",
                   loading=READ)


def kept_whole(row) -> bool:
    """Every row kept: a filter, which each reader of an elastic read runs over its whole order."""
    return True


def elastic_ramped_moved():
    """64 rows of uneven work read elastically, its filter read per share, balanced eight a batch and ramped
    from 4 records a step, its batches shuffled two at a time after its batch with no count held there: its
    batches moved whole (`dew.data.balance._delivered_stream`)."""
    from dew.data import WorkBalance
    from dew.data.dataset import Ramp
    from dew.data.ramp import ramped

    rows = [{"id": np.int32(index), "text": np.ones(8, np.int32),
             "text_segment_ids": np.asarray([1] * (1 + index % 8) + [0] * (7 - index % 8), np.int32)}
            for index in range(64)]
    chain = (Pipeline(Memory(rows)).repeat().filter(kept_whole, identity="saved-kept@1")
             .batch(8, balance=WorkBalance(steps=1)).shuffle(9, window=2).elastic())
    return ramped(compile(chain, loading=READ), Ramp(start=4, increment=4, samples=8))


SAVED = {"step_phases": (step_phases, 2), "step_phases_later": (step_phases, 5),
         "bounded_mixture_strided": (lambda: bounded_mixture("strided"), 2),
         "bounded_mixture_held": (lambda: bounded_mixture("held"), 3),
         "conditioned_phases": (conditioned_phases, 5), "conditioned_mixture": (conditioned_mixture, 3),
         "elastic_ramped_moved": (elastic_ramped_moved, 3)}
"""Each saved position's loader and the steps read before it was saved."""
