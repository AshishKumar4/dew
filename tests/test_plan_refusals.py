"""A plan search's walk past a fit and its refusals (`dew.training.planning.FitSearch`,
`dew.training.refused`): the coarsest split asked first past a fit, the closest place asked without its copies
where they hold what it missed by, and a search that found no plan kept, judged by the next start, which
compiles none of it where its devices have no more room (row 20727)."""

import dataclasses

import numpy as np
import pytest
from test_plan import BATCH, LIMIT, ROWS, free, lm

from dew.distributed.placement import MeshSpec
from dew.telemetry.compiles import Compiles
from dew.training.memory import local_devices
from dew.training.planning import PlanRefused


def test_a_walk_past_a_fit_asks_the_coarsest_split_first():
    """A step that fits at the finest split is asked next at the coarsest, whose fit ends the walk: a 4B step
    that fit at 4 compiled at 2 before the 1 it ran at. Past the coarsest's miss it descends from the fit, so
    it settles at the coarsest split that fits, each asked once."""
    from dew.training.ladder import walked

    def asked(coarsest_fit: int) -> tuple[int | None, list[int]]:
        seen: list[int] = []

        def fits(split: int) -> bool:
            seen.append(split)
            return split >= coarsest_fit

        return walked((1, 2, 4, 8), 3, fits, lambda index: None, coarsest=0), seen

    assert asked(1) == (1, [8, 1])
    assert asked(2) == (2, [8, 1, 4, 2])
    assert asked(4) == (4, [8, 1, 4, 2])
    assert asked(8) == (8, [8, 1, 4])


@pytest.mark.parametrize("held", [7, 1], ids=["covering", "too-few"])
def test_the_closest_place_is_asked_without_its_copies_where_they_hold_what_it_missed_by(held):
    """A start short of far more than its narrow copies hold, whose closest place misses by a little: that
    place is asked without its copies where a release could free the miss, and its start never is, no release
    clearing it. A 4B step 389 GiB short at no recomputation missed by 4.1 GiB at full, its copies holding
    7.0: only the start was asked without them, twice, and the run moved its optimizer state to the host."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.training.ladder import Jump
    from dew.training.memory import MemoryMiss
    from dew.training.planning import FitSearch, Probe

    class Stated(FitSearch):
        """A search whose compiles' verdicts are stated: the start short by 389, full recomputation by 4 with
        its copies and fitting without them, each rung's copies freeing at most `held`."""

        compiled: list[tuple[int, bool, bool]]

        def fits_here(self, split: int) -> bool:
            rung = self.rung_now()
            full, narrow = rung.modules != start.modules, rung.narrow
            self.compiled.append((split, full, narrow))
            headroom = 1 if full and not narrow else -4 if full else -389
            self.probes.append(Probe(split, 4 // split, self.current(), headroom > 0, headroom, 0, 0,
                                     copies=held if narrow else 0))
            if headroom < 0:
                self.misses[(self.rung(), split)] = MemoryMiss(1, 1, -headroom)
                return False
            self.fits_at[self.rung()] = (split, (self.rung(), None, None), None, None, None)
            return True

        def kept(self, place, candidate, room, ratio):
            return []

        def gathered_beside(self, place, split: int) -> int:
            return split

        def jumped(self, *_):
            full = dataclasses.replace(start, modules=(model.clone(remat=REMAT_POLICIES["full"]),))
            self.unproven, self.jump = [dataclasses.replace(start, narrow=False)], {"jumped": True}
            return Jump(full, 2, 385, 389, 0, closest=True, defaults=())

    trainer = lm(policy="auto")
    search = Stated(lambda *args, **kwargs: pytest.fail("a stated search lowers nothing"), lambda _: None,
                    trainer.objective, trainer.device_mesh, xla_defaults=False, narrow=True, ns_group=None,
                    base=None, resumed=None)
    search.compiled, start = [], search.rung_now()
    (model,) = start.modules
    if held > 4:
        planned, _ = search.admitted([1, 2, 4], 0)
        assert planned.split == 1 and not planned.at.narrow and planned.at.modules != start.modules
        assert search.compiled == [(1, False, True), (4, True, True), (4, True, False), (1, True, False)]
    else:
        with pytest.raises(PlanRefused) as refused:
            search.admitted([1, 2, 4], 0)
        assert search.compiled == [(1, False, True), (4, True, True)]
        assert [refused.value.releasable(probe) for probe in refused.value.probes] == [held, held]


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


def test_a_kept_refusal_is_raised_again_only_where_no_room_since_could_reach_what_its_search_skipped(
        monkeypatch):
    """A kept refusal stands for the next start only as a placed search's would (`refused.measured_whole`,
    `refused.beyond`): its search asked every rung at every split, and each candidate still misses the
    devices, at their ceilings now, by more than its rung frees without the narrow copies no compile of it
    released. Devices of the same limit with more free bytes, where a candidate misses by less than its
    copies, search afresh, as does a record whose search left a split unasked."""
    from dew.training.memory import ceiling_headroom
    from dew.training.refused import past_refusal

    mesh = MeshSpec().build()
    devices, copies, temporaries, room = local_devices(mesh), 1 << 20, 1 << 30, 1 << 29
    probe = {"split": 1, "rows": ROWS, "copies": copies, "temp": temporaries, "argument": 0, "beside": 0,
             "stopped": True, "admitted": [0, 0, temporaries],
             "rung": {"head_fused": False, "head_tile": None, "narrow": True, "ns_group": None,
                      "pipelined": True, "remat": None, "xla_defaults": False}}

    def kept(*candidates: int) -> dict:
        held = {"probes": [probe], "candidates": list(candidates), "variants": False, "alone": {}}
        return {"refused": held}

    def short(by: int) -> None:
        # The devices' free bytes at which the candidate misses by `by`, the limit as it was.
        free(monkeypatch, room)
        headroom = ceiling_headroom(devices, 0, 0, temporaries)
        assert headroom is not None
        free(monkeypatch, room - headroom - by)
        assert ceiling_headroom(devices, 0, 0, temporaries) == -by

    short(2 * copies)
    with pytest.raises(PlanRefused):
        past_refusal(kept(1), mesh, None, unplaced=True)
    assert past_refusal(kept(1, 2), mesh, None, unplaced=True) is None
    short(copies // 2)
    assert past_refusal(kept(1), mesh, None, unplaced=True) is None


def test_a_split_lowered_beside_a_compile_is_untried_and_a_place_is_screened_by_the_steps_floor():
    """A split lowered beside a compile (`FitSearch.beside_start`) and never compiled is no split measured: a
    jump's walk of the splits it left (`FitSearch.untried`) asks it, here the only one that fits, where a
    forecast passed over it. And a place is screened by the step's floor alone (`FitSearch.cheaper`,
    `repricing.Floor`), lowering nothing: asked where its floor at its split, a call's gathers once at a
    split that folds them, is below the fit's update, or where no floor is read; not where it is not (row
    21183: screened by its uncompiled roofline, an estimate, a faster place was never compiled)."""
    from types import SimpleNamespace

    from dew.nn.kernels import generation
    from dew.training.planning import FitSearch
    from dew.training.repricing import Floor, Priced

    trainer = lm(policy="auto")
    search = FitSearch(lambda *args, **kwargs: pytest.fail("the search lowers nothing here"),
                       lambda _: None, trainer.objective, trainer.device_mesh, xla_defaults=False,
                       narrow=True, ns_group=None, base=None, resumed=None)
    start, tried = search.rung_now(), []
    search.lowered[2, search.rung()] = SimpleNamespace(program=object())
    search.lowered[4, search.rung()] = SimpleNamespace(program=None)

    def fits(split: int) -> bool:
        tried.append(split)
        return split == 2

    assert search.untried([1, 2, 4], [start], fits) == 2 and tried == [1, 2], tried
    target = generation.gpu_target("NVIDIA H100 80GB HBM3")
    # An update no faster than 1 s of FLOPs, nor than 0.3 s of a call's gathers a call.
    floor = Floor(1.0, 0.3, 0.1)
    priced, tighter = Priced(target, 1, 1.5, floor), Priced(target, 1, 1.0, floor)
    assert [search.cheaper(split, priced) for split in (2, 4, 8)] == [True, True, False]
    search.folded[8] = None  # Its gathers folded: once an update.
    assert search.cheaper(8, priced) and not search.cheaper(8, tighter)
    assert search.cheaper(4, Priced(target, 1, 0.0, None))
