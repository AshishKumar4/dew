"""A plan's release of a Muon step's joined Newton-Schulz stacks (`ns_group` 1) as its search orders it
against each rung's miss (`dew.training.planning.FitSearch.searched`, `Parting`, row 12463)."""

import functools
import json
from collections.abc import Callable

import jax
import numpy as np
import pytest
from test_plan import LONG_BATCH, free_until_placed, needs, one_device

from dew._records import JSON
from dew.data import Memory
from dew.data.pipeline import Pipeline
from dew.distributed.placement import MeshSpec
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import REMAT_POLICIES
from dew.objectives.lm import LMObjective
from dew.optim import Muon, OptimConfig
from dew.training import Trainer
from dew.training.memory import MemoryMiss, recompute_more, recompute_record
from dew.training.planning import FitSearch, Probe

MUON_ROW = 512
"""The tokens a row of `muon_long`'s holds."""


def muon_long(remat: str | None = None, **opts) -> Trainer:
    """A four-layer LM trained by Muon over one microbatch a step of eight rows of MUON_ROW tokens: narrow
    enough that its joined Newton-Schulz stacks hold far less than the activations its forward keeps for
    its backward (its attention's scores among them), which recomputing frees; recomputing as `remat` names
    where given."""
    recomputing = {} if remat is None else {"remat": REMAT_POLICIES[remat]}
    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=4, num_heads=2, mlp_features=64,
                              max_seq_len=MUON_ROW, **recomputing)
    config = OptimConfig(optimizer=Muon(**opts), lr=1e-2)
    return one_device(Trainer(LMObjective(model, seq_len=MUON_ROW), config, key=jax.random.key(0), split=1))


MUON_SEQ = 32
"""Row length of `muon_lm`: two scanned runs of two layers over 32 tokens give eight square projection
stacks so `ns_group=4` joins half of them and recomputing saves beside the update's peak."""


def muon_lm(remat: str | None = None, **opts) -> Trainer:
    """A four-layer hybrid LM (two scanned runs of two layers) trained by Muon over one microbatch a step
    of two rows: its runs' matrices of one shape are eight stacks its Newton-Schulz joins where `opts` states
    no group, wide enough beside the rows' activations that the update's iteration holds the step's peak;
    recomputing as `remat` names where given."""
    model = CausalTransformer(
        vocab_size=64, emb_features=128, num_layers=4, num_heads=2, mlp_features=256,
        max_seq_len=MUON_SEQ,
        layer_types=("sliding_attention", "sliding_attention", "full_attention", "full_attention"),
        kinds={"sliding_attention": {"window": 4}},
        **({} if remat is None else {"remat": REMAT_POLICIES[remat]}))
    config = OptimConfig(optimizer=Muon(**opts), lr=1e-2)
    return one_device(Trainer(LMObjective(model, seq_len=MUON_SEQ), config, key=jax.random.key(0),
                              split=1))


def fitted_once(trainer: Trainer) -> None:
    """`trainer` fit one step of two of LONG_BATCH's rows cut to `MUON_SEQ`, its plan made as a fit makes
    it."""
    rows = np.asarray(LONG_BATCH["text"][:2, :MUON_SEQ + 1])
    trainer.fit(Pipeline(Memory({"text": rows})).repeat().batch(2), steps=1)


@functools.cache
def muon_needs() -> tuple[int, int, JSON]:
    """The rooms the cells below free for the Muon step (`muon_lm`) before its state is placed
    (`free_until_placed`), and the parted step's remat. Each holds the bytes of the arguments the devices
    hold none of yet, which a fit plans its step beside before placing them, and lies past what the step
    needs beside what a device holds with its Newton-Schulz stacks parted (`ns_group` 1): the first half way
    from there to what it needs with them joined, the second half way from the most of that and of what it
    needs with them grouped by four recomputing 'minimal', the first rung of that group's climb that frees
    anything, to what it needs grouped by four. Freed as `free` frees, without the arguments and never taken
    by them, no rung of that plan fitted and the placed devices' room passed the joined step: the fit
    searched its ladder again once placed (row 8606: 129 s a cell). Measured once."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        joined = needs(monkeypatch, trainer := muon_lm(), lambda: fitted_once(trainer))
        grouped = needs(monkeypatch, trainer := muon_lm(ns_group=4), lambda: fitted_once(trainer))
        recomputing = needs(monkeypatch, trainer := muon_lm("minimal", ns_group=4),
                            lambda: fitted_once(trainer))
        parted = needs(monkeypatch, trainer := muon_lm(ns_group=1), lambda: fitted_once(trainer))
    assert parted < joined and max(parted, recomputing) < grouped, (parted, recomputing, grouped, joined)
    arguments = trainer.plan["probes"][0]["argument"]
    return ((joined + parted) // 2 + arguments, (grouped + max(parted, recomputing)) // 2 + arguments,
            trainer.plan["remat"])


@pytest.mark.shared_setup("muon_needs")
def test_a_muon_step_that_fits_only_with_its_stacks_parted_parts_them_before_recomputing(monkeypatch):
    """A Muon step whose joined Newton-Schulz stacks' copies leave it short of the devices' room, and which
    fits with them parted, its split fixed: its plan parts them, joining one at a time (`ns_group` 1, the
    climb's release after the narrow copies, `FitSearch.searched`), and recomputes nothing more, where it
    climbed the remat rungs (row 5889: the joined copies held 11.3 GB of a 4B step's peak for 82 ms a
    step)."""
    room, _, remat = muon_needs()
    free_until_placed(monkeypatch, room)
    planned = muon_lm()
    fitted_once(planned)
    assert planned.plan["ns_group"] == 1, planned.plan
    assert planned.plan["remat"] == remat, planned.plan


@pytest.mark.shared_setup("muon_needs")
def test_a_muon_run_that_states_its_stacks_group_keeps_it(monkeypatch):
    """A Muon run that states its Newton-Schulz group keeps it, in the room where an unstated run's plan
    parts its stacks, and its own step fits recomputing: its group joins every stack, as the joined step
    does, and the planner asks no step of it to join them one at a time (`FitSearch.searched`), recomputing
    instead (row 8696: in all of the room no release was ever asked, so a stated group overridden failed
    nothing)."""
    _, room, _ = muon_needs()
    free_until_placed(monkeypatch, room)
    stated = muon_lm(ns_group=4)
    fitted_once(stated)
    groups = [probe["ns_group"] for probe in stated.plan["probes"]]
    assert stated.plan["ns_group"] is None and stated.plan["remat"] is not None, stated.plan
    assert groups and 1 not in groups, groups


class Scripted(FitSearch):
    """A search over a small LM's ladder whose compiles are a table (`need`: the bytes a rung needs, by its
    place among the remat rungs a climb visits and whether it parts its stacks), judged against `room`, a
    miss short by the difference, a need of None a miss that measured nothing (an allocation failure XLA
    reports no figure for); its stacks holding `count` bytes by count; where `by_split`, `need` takes the
    split too. Every rung it compiled, in order (`compiled`), as `(place, ns_group)`."""

    def __init__(self, need: Callable[..., int | None], room: int, count: int, *, by_split: bool = False):
        model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=2, num_heads=2, mlp_features=64,
                                  max_seq_len=16)
        climber = LMObjective(model, seq_len=16)
        self.places = [json.dumps(recompute_record(climber), sort_keys=True)]
        while recompute_more(climber, None):
            self.places.append(json.dumps(recompute_record(climber), sort_keys=True))
        super().__init__(lower=None, options=lambda candidate: None, objective=LMObjective(model, seq_len=16),
                         mesh=MeshSpec().build(jax.devices()[:1]), xla_defaults=False, narrow=False,
                         ns_group=None, base=None, resumed=None)
        self.need, self.room, self.count, self.by_split = need, room, count, by_split
        self.compiled: list[tuple[int, int | None]] = []

    def stacks_held(self) -> int:
        return self.count

    def place(self) -> tuple[int, int | None]:
        rung: JSON = json.loads(self.rung())
        assert isinstance(rung, dict)
        return self.places.index(json.dumps(rung["remat"], sort_keys=True)), self.ns_group

    def fits_here(self, split: int) -> bool:
        place = self.place()
        self.compiled.append(place)
        need = self.need(*place, split) if self.by_split else self.need(*place)
        if need is None:
            self.probes.append(Probe(split, 1, self.current(), fits=False, headroom=None, temp=0, argument=0))
            return False
        short = need - self.room
        self.probes.append(Probe(split, 1, self.current(), short <= 0, -short, 0, 0))
        if short > 0:
            # Its temporaries all a microbatch's, so a split it doubles may fit (`FitSearch.after`).
            self.misses[(self.rung(), split)] = MemoryMiss(split, need * self.factor, short * self.factor,
                                                           self.factor)
        return short <= 0


def test_a_refused_search_that_measured_every_lighter_form_of_its_rungs_says_so():
    """A search refused with every rung's parted form measured, parting futile or not, says a search on
    more room could reach no form it did not measure (`FitSearch.unmeasured_lighter`), which lets a start
    refuse before it places its state rather than search the placed devices again (owner, 2026-11-25: a 4B
    start on two H100s measured every form of its rungs, each 10.98 GiB short, and its placed search asked
    them all again, 49 minutes); one that left a rung's parted form unmeasured says it could, whatever
    another rung's parting measured."""
    futile = Scripted(lambda place, group: 100, room=90, count=20)
    assert futile.searched([1], 0) is None
    assert not futile.unmeasured_lighter(), futile.compiled
    deferred = Scripted(lambda place, group: 200, room=90, count=20)
    assert deferred.searched([1], 0) is None
    assert any(group == 1 for _, group in deferred.compiled) and not deferred.unmeasured_lighter(), (
        deferred.compiled)
    walked = Scripted(lambda place, group: 100, room=90, count=20)
    walked.probes.append(Probe(1, 1, {**walked.current(), "head_tile": 4}, fits=False, headroom=-10, temp=0,
                               argument=0))
    assert walked.searched([1], 0) is None and walked.unmeasured_lighter(), walked.compiled
