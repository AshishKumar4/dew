"""Balanced reads of windows a step lays out itself, whose positions a main saved before a plan stated the
work a balance deals them by (`dew.data.pipeline.WorkBalance.LAID`; tests/fixtures/positions, written by
tools/positions_saved_by_main.py at that main), with the batches that main read next (`NEXT`)."""

from collections.abc import Callable

import numpy as np
from saved_balance_steps import Laid, every

from dew.data import Memory
from dew.data.compile import compile
from dew.data.dataset import Loader, Loading
from dew.data.pipeline import Phases, Pipeline, WorkBalance

READ = Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1)
LENGTHS = (3, 8, 1, 6, 2, 7, 5, 4)
"""The tokens each window's first document holds, of the 8 its two documents fill."""


def windows(count: int, *, streamed: bool = False, name: str = "windows") -> Pipeline:
    """`count` windows laid out by their own step, read again without end."""
    records = [{"index": np.asarray(index), "length": np.asarray(LENGTHS[index * 5 % len(LENGTHS)])}
               for index in range(count)]
    chain = Pipeline(Memory(records), name=name).repeat()
    if streamed:
        chain = chain.filter(every, reason="none", identity="saved-every@1")
    return chain.map(Laid(), identity="saved-laid@1")


def balanced(chain: Pipeline) -> Loader:
    """`chain` in batches of four, each three steps dealt by their windows' work."""
    return compile(chain.batch(4, balance=WorkBalance(steps=3)), read="indexed", seed=0, loading=READ)


def in_phases(*, streamed: bool = False) -> Loader:
    """Two phases that read one corpus on, the first to its fifth step."""
    corpus = windows(40, streamed=streamed)
    return balanced(Pipeline(Phases((corpus, corpus), (5, None))))


def decided() -> Loader:
    """A decision run's tickets, one to three a unit whose rows train together, packed into windows its own
    step lays out (`dew.decision.rows.PackedRows`), each unit's rows documents of their own."""
    from decision_support import TICKETS
    from test_decision_packing import ROWS, SPECIALS, TOKENIZER, attention_decoder

    from dew.decision import DecisionObjective, GroupedExamples, LogLoss, decisions
    from dew.decision.head import DecisionHead

    units = [{"example": GroupedExamples(tuple(TICKETS[(at + each) % len(TICKETS)]
                                               for each in range(at % 3 + 1)))} for at in range(24)]
    objective = DecisionObjective(attention_decoder(ROWS.max_len), tokenizer=TOKENIZER, specials=SPECIALS,
                                  layout=ROWS, head=DecisionHead(32, layers=1), loss=LogLoss(),
                                  shuffle_options=False, consistency=0.5)
    return compile(Memory(units).pipe(decisions).batch(2, balance=WorkBalance(steps=2)), read="memory",
                   objective=objective.data(), seed=0, loading=READ)


SAVED: dict[str, tuple[Callable[[], Loader], int]] = {
    "balanced_order": (lambda: balanced(windows(40)), 1),
    "balanced_share": (lambda: balanced(windows(40, streamed=True)), 1),
    "balanced_phases": (in_phases, 4),
    "balanced_phases_later": (in_phases, 7),
    "balanced_own_phases": (lambda: in_phases(streamed=True), 7),
    "balanced_decision": (decided, 1),
}
"""Each read, and the steps it had read when a main saved its position."""


def told(batch: dict) -> list[int]:
    """Which windows `batch` holds: each by its index, a decision's by the sum of its tokens."""
    return np.asarray(batch["index"] if "index" in batch else batch["tokens"].sum(-1)).tolist()


NEXT: dict[str, list[list[int]]] = {
    "balanced_order": [
        [0, 1, 2, 3], [4, 5, 6, 7], [20, 21, 22, 23], [12, 13, 14, 15], [16, 17, 18, 19], [32, 33, 34, 35],
        [28, 29, 30, 31]],
    "balanced_share": [
        [0, 1, 2, 3], [4, 5, 6, 7], [20, 21, 22, 23], [12, 13, 14, 15], [16, 17, 18, 19], [32, 33, 34, 35],
        [28, 29, 30, 31]],
    "balanced_phases": [
        [12, 13, 14, 15], [28, 29, 30, 31], [16, 17, 18, 19], [24, 25, 26, 27], [0, 1, 2, 3],
        [32, 33, 34, 35], [36, 37, 38, 39]],
    "balanced_phases_later": [
        [24, 25, 26, 27], [0, 1, 2, 3], [32, 33, 34, 35], [36, 37, 38, 39], [12, 13, 14, 15],
        [8, 9, 10, 11], [4, 5, 6, 7]],
    "balanced_own_phases": [
        [24, 25, 26, 27], [0, 1, 2, 3], [32, 33, 34, 35], [36, 37, 38, 39], [12, 13, 14, 15],
        [8, 9, 10, 11], [4, 5, 6, 7]],
    "balanced_decision": [
        [17869, 18353], [18426, 18474], [18494, 17869], [17844, 18426], [18302, 18494], [18068, 17844],
        [18353, 18302]],
}
"""The batches that main's own read gave next, as `told` tells them: it read each window as one document of
work, so it dealt them in the order they stand."""
