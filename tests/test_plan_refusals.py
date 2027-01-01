"""A plan search's walk past a fit and its refusals (`dew.training.planning.FitSearch`,
`dew.training.refused`): the coarsest split asked first past a fit, the closest place asked without its copies
where they hold what it missed by, and a search that found no plan kept, judged by the next start, which
compiles none of it where its devices have no more room (row 20727)."""


import numpy as np
from test_plan import BATCH, LIMIT, ROWS, free, lm

from dew.telemetry.compiles import Compiles
from dew.training.planning import PlanRefused


def test_a_search_that_found_no_plan_is_judged_by_the_next_start_which_compiles_none_of_it(monkeypatch,
                                                                                              tmp_path):
    """A fit whose devices hold no plan of its step keeps what each compile its search made asked of them. The
    next start of that step reads those on its own devices: as tight, it is refused by the same candidates and
    compiles none; with room, it searches and trains (row 20727: a 4B run compiled the same five refused steps
    at every start, 210 s, before the plan it had recorded)."""
    from affine_run import Replaying

    from dew.data.dataset import Loader
    from dew.nn.kernels import options

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    rows = Replaying(lambda position: {"text": np.asarray(BATCH["text"])})

    def started(room: int) -> tuple[int, PlanRefused | None]:
        options.release()  # As another process, holding no program of the start before.
        free(monkeypatch, room)
        with Compiles("step") as compiles:
            try:
                lm(split=1).fit(Loader(lambda partition: rows, None, None, ROWS), steps=1)
            except PlanRefused as refused:
                return compiles.count, refused
        return compiles.count, None

    searched, found = started(1 << 10)
    read, again = started(1 << 10)
    assert searched and found is not None and again is not None and read == 0, (searched, read)
    assert [(probe.split, probe.rung, probe.headroom) for probe in again.probes] == [
        (probe.split, probe.rung, probe.headroom) for probe in found.probes]
    trained, refused = started(LIMIT)
    assert trained and refused is None
