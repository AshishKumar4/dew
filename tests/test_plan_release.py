"""A plan's release of a Muon step's joined Newton-Schulz stacks (`ns_group` 1) as its search orders it
against each rung's miss (`dew.training.planning.FitSearch.searched`, `Parting`, row 12463)."""

import functools
import json
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_plan import LONG_BATCH, free_until_placed, needs, one_device

from dew import newton_schulz
from dew._records import JSON
from dew.data import Memory
from dew.data.pipeline import Pipeline
from dew.distributed.placement import MeshSpec
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import REMAT_POLICIES
from dew.objectives.lm import LMObjective
from dew.optim import Muon, OptimConfig, ParamGroup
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


def fitted_long(trainer: Trainer) -> None:
    """`trainer` fit one step of eight rows of MUON_ROW tokens, its plan made as a fit makes it."""
    text = (np.arange(8 * (MUON_ROW + 1)).reshape(8, MUON_ROW + 1) * 7 % 64).astype(np.int32)
    trainer.fit(Pipeline(Memory({"text": text})).repeat().batch(8), steps=1)


def test_a_muon_step_short_of_more_than_parting_frees_recomputes_without_parting_first(monkeypatch):
    """A Muon step whose start falls short of the devices' room by far more than parting its joined
    Newton-Schulz stacks frees, and which fits at the first remat rung of its climb that recomputes its
    layers' insides ('minimal', the rungs below it its attention's same program), its split fixed: its plan
    settles there with its stacks joined, asking
    no step of them parted, where it parted them first, a compile no parting could fit (owner, 2026-11-23,
    row 12463: a 4B cold start's climb parted its stacks before the remat rung its miss needed, three
    compiles where two were its contract)."""
    with pytest.MonkeyPatch.context() as measuring:
        whole = needs(measuring, trainer := muon_long(), lambda: fitted_long(trainer))
        arguments = trainer.plan["probes"][0]["argument"]
        parted = needs(measuring, trainer := muon_long(ns_group=1), lambda: fitted_long(trainer))
        recomputing = needs(measuring, trainer := muon_long("minimal"), lambda: fitted_long(trainer))
        settled = trainer.plan["remat"]
    assert whole - parted < (parted - recomputing) // 2, (whole, parted, recomputing)
    free_until_placed(monkeypatch, (parted + recomputing) // 2 + arguments)
    planned = muon_long()
    fitted_long(planned)
    groups = [probe["ns_group"] for probe in planned.plan["probes"]]
    plan = planned.plan
    assert plan["ns_group"] is None and plan["remat"] == settled, (plan["ns_group"], plan["remat"], settled)
    assert 1 not in groups, groups


def test_a_runs_param_groups_count_every_muon_transforms_joined_stacks():
    """The joined stacks a step's update holds by count are every Muon transform's together: a run whose
    param groups split four matrices of one shape between two Muon transforms counts what the same four
    joined under one transform count (`newton_schulz.joined_held`), not one group's (review of row 12463:
    a step of several param groups read the largest group's alone)."""
    params = {name: {"w1": jnp.zeros((64, 64)), "w2": jnp.zeros((64, 64))} for name in ("a", "b")}
    grouped = OptimConfig(optimizer=Muon(), lr=1e-2, param_groups=(
        ParamGroup("a", patterns=("a/*",)), ParamGroup("b", patterns=("b/*",))))

    def held(config: OptimConfig) -> int:
        solver = config.build(4)
        state = solver.init(params)
        return newton_schulz.joined_held(lambda: jax.eval_shape(solver.update, params, state, params))[1]

    assert held(grouped) == held(OptimConfig(optimizer=Muon(), lr=1e-2)) > 0


MUON_SEQ = 32
"""Row length of `muon_lm`: two scanned runs of two layers over 32 tokens give eight square projection
stacks, whose joined Newton-Schulz holds the step's peak, so parting them frees it."""

STATED_SEQ = 48
"""Row length of the stated group's cell (`stated_needs`): rows long enough that a step grouping its
stacks by four holds its peak in its forward's activations, which recomputing frees, where at `MUON_SEQ`
its update's iteration holds it (XLA:CPU's exact dots widen the iteration's products to float32, pk post6's
`-individual_dot`)."""


def muon_lm(remat: str | None = None, *, seq: int = MUON_SEQ, **opts) -> Trainer:
    """A four-layer hybrid LM (two scanned runs of two layers) trained by Muon over one microbatch a step
    of two rows of `seq` tokens: its runs' matrices of one shape are eight stacks its Newton-Schulz joins
    where `opts` states no group; recomputing as `remat` names where given."""
    model = CausalTransformer(
        vocab_size=64, emb_features=128, num_layers=4, num_heads=2, mlp_features=256,
        max_seq_len=seq,
        layer_types=("sliding_attention", "sliding_attention", "full_attention", "full_attention"),
        kinds={"sliding_attention": {"window": 4}},
        **({} if remat is None else {"remat": REMAT_POLICIES[remat]}))
    config = OptimConfig(optimizer=Muon(**opts), lr=1e-2)
    return one_device(Trainer(LMObjective(model, seq_len=seq), config, key=jax.random.key(0), split=1))


def fitted_once(trainer: Trainer) -> None:
    """`trainer` fit one step of two of LONG_BATCH's rows cut to its objective's length, its plan made as a
    fit makes it."""
    objective = trainer.objective
    assert isinstance(objective, LMObjective)
    rows = np.asarray(LONG_BATCH["text"][:2, :objective.seq_len + 1])
    trainer.fit(Pipeline(Memory({"text": rows})).repeat().batch(2), steps=1)


@functools.cache
def muon_needs() -> tuple[int, JSON]:
    """The room the parting cell frees for the Muon step (`muon_lm`) before its state is placed
    (`free_until_placed`), and the parted step's remat: the bytes of the arguments the devices hold none of
    yet, which a fit plans its step beside before placing them, and half way from what the step needs beside
    what a device holds with its Newton-Schulz stacks parted (`ns_group` 1) to what it needs with them joined.
    Freed as `free` frees, without the arguments and never taken by them, no rung of that plan fitted and
    the placed devices' room passed the joined step: the fit searched its ladder again once placed (row
    8606: 129 s a cell). Measured once."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        joined = needs(monkeypatch, trainer := muon_lm(), lambda: fitted_once(trainer))
        parted = needs(monkeypatch, trainer := muon_lm(ns_group=1), lambda: fitted_once(trainer))
    assert parted < joined, (parted, joined)
    return (joined + parted) // 2 + trainer.plan["probes"][0]["argument"], trainer.plan["remat"]


def stated_needs() -> int:
    """The room the stated group's cell frees (`free_until_placed`), at `STATED_SEQ`: the arguments' bytes
    and half way from what the step grouping its stacks by four needs recomputing 'minimal', the first rung
    of that group's climb that frees anything, to what it needs at no recomputation."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        grouped = needs(monkeypatch, trainer := muon_lm(seq=STATED_SEQ, ns_group=4),
                        lambda: fitted_once(trainer))
        recomputing = needs(monkeypatch, trainer := muon_lm("minimal", seq=STATED_SEQ, ns_group=4),
                            lambda: fitted_once(trainer))
    assert recomputing < grouped, (recomputing, grouped)
    return (grouped + recomputing) // 2 + trainer.plan["probes"][0]["argument"]


@pytest.mark.shared_setup("muon_needs")
def test_a_muon_step_that_fits_only_with_its_stacks_parted_parts_them_before_recomputing(monkeypatch):
    """A Muon step whose joined Newton-Schulz stacks' copies leave it short of the devices' room, and which
    fits with them parted, its split fixed: its plan parts them, joining one at a time (`ns_group` 1, the
    climb's release after the narrow copies, `FitSearch.searched`), and recomputes nothing more, where it
    climbed the remat rungs (row 5889: the joined copies held 11.3 GB of a 4B step's peak for 82 ms a
    step)."""
    room, remat = muon_needs()
    free_until_placed(monkeypatch, room)
    planned = muon_lm()
    fitted_once(planned)
    assert planned.plan["ns_group"] == 1, planned.plan
    assert planned.plan["remat"] == remat, planned.plan


def test_a_muon_run_that_states_its_stacks_group_keeps_it(monkeypatch):
    """A Muon run that states its Newton-Schulz group keeps it in a room its own step fits only recomputing,
    where its stacks parted one at a time would fit too: the planner asks no step of it to join them one at a
    time (`FitSearch.searched`), recomputing instead (row 8696: in all of the room no release was ever asked,
    so a stated group overridden failed nothing)."""
    room = stated_needs()
    free_until_placed(monkeypatch, room)
    stated = muon_lm(seq=STATED_SEQ, ns_group=4)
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


def test_a_search_compiles_no_parted_step_its_measures_do_not_call_for():
    """The search's budget of parted compiles: a start whose parted step freed nothing of its miss (parting
    measured futile) compiles one parted step more at most, where only a parted step fits, and none where a
    joined rung fits higher up; a start whose miss measured nothing, at its only split or at the last split
    after a measured one, compiles none (owner, 2026-11-25: a 4B cold start on two H100s compiled a parted
    step at every rung of its climb after such misses; review of train 1544: a search that did so passed)."""
    def parted(search: Scripted) -> int:
        return [group for _, group in search.compiled].count(1)

    futile_joined = Scripted(lambda place, group: 100 if place in (0, 1) else 90, room=90, count=20)
    assert futile_joined.searched([1], 0) == 1 and parted(futile_joined) == 1, futile_joined.compiled
    futile_parted = Scripted(lambda place, group: 100 if place == 0 or group is None else 90, room=90,
                             count=20)
    assert futile_parted.searched([1], 0) == 1 and parted(futile_parted) == 2, futile_parted.compiled
    assert futile_parted.compiled[-1][1] == 1, futile_parted.compiled
    unmeasured = Scripted(lambda place, group: None if place == 0 else 90, room=90, count=20)
    assert unmeasured.searched([1], 0) == 1 and parted(unmeasured) == 0, unmeasured.compiled
    last_unmeasured = Scripted(lambda place, group, split: (100 if split == 1 else None) if place == 0
                               else 90, room=90, count=20, by_split=True)
    assert last_unmeasured.searched([1, 2], 0) is not None and parted(last_unmeasured) == 0, (
        last_unmeasured.compiled)


def test_a_search_whose_only_fitting_step_is_a_deferred_parted_one_settles_it():
    """Every rung asked joined missing by more than the stacks hold by count, the search asks their parted
    steps before it gives up, and settles the one that fits, parted, past its start: the count orders the
    asks and rules none out, as XLA's buffers can hold more than it counts (review of row 12463: a spectral
    preconditioning's SVD wrote eighty times the count)."""
    search = Scripted(lambda place, group: 40 if group == 1 and place > 0 else 100, room=50, count=5)
    assert search.searched([1], 0) == 1
    place, group = search.place()
    assert group == 1 and place > 0, search.compiled


def test_a_frontier_below_a_plan_settled_joined_reads_the_parted_steps_beneath_it():
    """A search that settles joined on a higher rung, its start's parted step deferred (its miss past the
    stacks' count), leaves that parted step, which fits, to the frontier a plan made offline reads beneath
    it (`FitSearch.below`, `dew.training.ahead.compile_ahead(frontier=True)`'s lighter plans): the run's
    speed is chosen among them (review of row 12463: the frontier read the joined rungs alone)."""
    search = Scripted(lambda place, group: {(0, None): 100, (0, 1): 90}.get((place, group), 90), room=90,
                      count=5)
    origin = search.rung_now()
    assert search.searched([1], 0) == 1
    settled, place = search.rung_now(), search.place()
    assert search.compiled == [(0, None), place] and place[0] > 0, search.compiled
    lighter = search.below([1], origin, settled)
    # The configured rung's parted step read first, and every lighter plan found a parted one: each place
    # beneath the plan (its head's tiles, XLA's defaults) misses joined and fits parted.
    assert search.compiled[2] == (0, 1) and lighter, search.compiled
    assert all(probe.rung["ns_group"] == 1 and probe.fits for probe in lighter), search.compiled


def test_a_process_whose_trace_noted_no_stacks_reads_the_frontier_its_peers_read():
    """A process whose step's trace JAX's cache answered notes no joined stacks (`joined_held`'s 0), where a
    peer's trace noted them: the frontier it reads beneath a plan settled joined is its peer's, the parted
    steps among it, so every process compiles the same programs in the same order and none waits alone in
    a compile's collectives (review of row 12463: the frontier branched on a process's own count)."""
    search = Scripted(lambda place, group: {(0, None): 100, (0, 1): 90}.get((place, group), 90), room=90,
                      count=0)
    # Its peer answers each gathered verdict as it does, but for the stacks' count: 5 where it read 0.
    search.gather = lambda value: [value, 5 if type(value) is int and value == 0 else value]
    origin = search.rung_now()
    assert search.searched([1], 0) == 1
    settled = search.rung_now()
    lighter = search.below([1], origin, settled)
    # The configured rung's parted step read first, and every lighter plan found a parted one: each place
    # beneath the plan (its head's tiles, XLA's defaults) misses joined and fits parted.
    assert search.compiled[2] == (0, 1) and lighter, search.compiled
    assert all(probe.rung["ns_group"] == 1 and probe.fits for probe in lighter), search.compiled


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
