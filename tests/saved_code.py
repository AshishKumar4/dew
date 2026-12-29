"""The steps the positions a main saved before a plan held what a step reads of annotations, or a mix's code
by its members, run (tests/fixtures/positions, one for each Python, whose bytecode a plan holds), and nothing
else, as `saved_steps`: an edit here is a change of what those positions ran."""

import typing
from collections.abc import Callable

import numpy as np

from dew.data import Memory
from dew.data.compile import compile
from dew.data.dataset import Loading
from dew.data.pipeline import Configured, Pipeline, mix

READ = Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1)

type Resume = typing.Literal["exact", "relaxed"]


class RowSchema:
    """What a row's fields are, which `typed` reads."""

    id: int


def typed(row):
    """`row` with each field its schema types converted."""
    return {**row, **{name: hint(row[name]) for name, hint in typing.get_type_hints(RowSchema).items()}}


def ids(start: int, name: str = "rows") -> Pipeline:
    """Eight rows of the corpus `name`, their ids from `start`."""
    return Pipeline(Memory(tuple({"id": np.int32(start + index)} for index in range(8)), identity=name)
                    ).named(name)


def typed_rows(resume: Resume = "exact"):
    """Eight rows through `typed`, shuffled and read on without end."""
    return compile(ids(0).map(typed).shuffle(0).repeat().batch(2), read="indexed", resume=resume,
                   loading=READ)


def shifting(by: int) -> Callable:
    """A step made inside a function: each id shifted by `by`, the same step whatever that is."""
    def shift(row):
        return {**row, "id": row["id"] + by}
    return shift


def shifting_as(metadata):
    """A factory of the step `shifting` makes, which a read measures ahead of its rows."""
    return shifting(5)


type Members = dict[str, typing.Callable | None]
"""A mix's members by name, each the step its corpus's rows go through, or none."""

MEMBERS: Members = {"a": shifting(1), "b": shifting(2), "c": shifting(3)}


def mixed(members: Members, weights: list[float] | None = None, *, repeated: bool = True,
          read: typing.Literal["streamed", "memory"] = "streamed", resume: Resume = "exact"):
    """A mix of `members`, each corpus's ids from a hundred times its name's place in the alphabet."""
    chains = []
    for name, step in members.items():
        chain = ids(100 * (ord(name) - ord("a")), name)
        chain = chain if step is None else chain.map(step)
        chains.append(chain.repeat() if repeated else chain)
    whole = mix(chains, **({} if weights is None else {"weights": weights}))
    return compile((whole.workers(1) if read == "memory" else whole).batch(2), read=read, resume=resume,
                   loading=READ)


CONFIGURED: Members = {"a": Configured(shifting_as, needs=()), "b": shifting(2)}

SAVED = {"typed_rows": typed_rows, "mixed": lambda: mixed(MEMBERS),
         "mixed_bare": lambda: mixed({**MEMBERS, "d": None, "e": shifting(4)}, repeated=False),
         "mixed_in_memory": lambda: mixed(CONFIGURED, read="memory")}
"""Each saved position's loader, by its name but for the Python it was saved on."""
