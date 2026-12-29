"""A step's plan: the fewest microbatches at the least recomputation that fit.

Splitting a step's batch must be invisible to everything except memory use:
the update pools the same rows, the clocks count the same steps, and a
resumed run reads its batches as the run it continues did.
"""

import collections
import contextlib
import dataclasses
import functools
import gc
import itertools
import json
import logging
import math
import struct
import types
import weakref
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import FEATURES, Affine, Regression
from arm_arithmetic import float64_held
from jax.extend.backend import get_backend
from port_support import row_names_port
from reference_error import as_given, assert_as_exact
from token_support import write_token_corpus

from dew import _cache
from dew.checkpoints import Checkpoints
from dew.data import Loading, Memory, presets
from dew.data.compile import compile
from dew.data.pipeline import Pipeline
from dew.data.sources.tokens import TokenFiles
from dew.distributed.placement import Layout, MeshSpec, placed_bytes
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import DECODER_REMAT, REMAT_POLICIES, remat_record
from dew.nn.kernels import options
from dew.objectives.lm import LMObjective
from dew.registry import mixers
from dew.state import TrainState, apart
from dew.telemetry.compiles import Compiles, Ledger
from dew.training import Trainer, TrainerAdvanced
from dew.training.compiler import UNPLACED_REFUSED
from dew.training.guided import Trials
from dew.training.memory import FirstRunFailed, first_run, local_devices, memory_record, step_fits
from dew.training.planning import SEARCHED, Companion, PlanRefused

pytestmark = pytest.mark.greedy_extraction
"""A fit search's plans, its kernels' derivations extracted greedily as a run's are."""

ROWS, SEQ = 32, 16
BATCH = {"text": jnp.asarray((np.arange(ROWS * (SEQ + 1)).reshape(ROWS, SEQ + 1) * 7) % 64, jnp.int32)}


def test_a_plan_no_rung_compiled_for_says_what_its_last_compile_refused(monkeypatch):
    """A plan whose every rung its compile refused for the devices' memory, so none read any headroom (row
    20732: a PJRT plugin's compile refused all of a 4B step's rungs for memory), is refused with a probe for
    each compile it asked, each holding its own compile's refusal (`Probe.refusal`), and says the last, the
    compiler's own reason, which the allocator's numbers beside it do not give."""
    class Refused(jax.errors.JaxRuntimeError):
        """A compile its device refused for its memory, as XLA states it: an allocation of the device's."""

        error_code_string = "RESOURCE_EXHAUSTED"
        payloads = property(lambda self: allocation(host=False))

    told: list[str] = []
    compile_ = jax.stages.Lowered.compile

    def refusing(lowered, *args, **options):
        # The step, the program donating the state it updates, alone refused: every other compiles.
        if not any(info.donated for info in jax.tree.leaves(lowered.args_info)):
            return compile_(lowered, *args, **options)
        told.append(f"compile {len(told)} of the step asked more than the device holds")
        raise Refused(told[-1])

    trainer = lm()
    state, _, _ = trainer.place()
    monkeypatch.setattr(jax.stages.Lowered, "compile", refusing)
    with pytest.raises(PlanRefused) as refused:
        trainer.compile(state, BATCH)
    probes = refused.value.probes
    assert len(told) > 1 and not any(probe.fits or probe.headroom is not None for probe in probes), probes
    # A probe a refused compile of the step, in the order the search asked them, each holding its compile's
    # own refusal: none dropped, none merged.
    for probe, asked in zip(probes, told, strict=True):
        assert probe.refusal == f"OutOfDeviceMemory: {asked}", (probe, asked)
    assert probes[-1].refusal in str(refused.value)


def test_a_walk_past_a_fit_asks_the_coarsest_split_first():
    """A step that fits at the finest split is asked next at the coarsest, whose fit ends the walk: a 4B step
    that fit at 4 compiled at 2 before the 1 it ran at. Past the coarsest's miss it descends from the fit, so
    it settles at the coarsest split that fits, each asked once."""
    from dew.training.planning import walked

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
    from dew.training.planning import FitSearch, PlanRefused, Probe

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


def test_every_process_keeps_or_drops_the_narrow_copies_together():
    """A rank that sees no saving keeps the copies for the entire pool."""
    from types import SimpleNamespace

    from dew.training.memory import MemoryMiss
    from dew.training.planning import FitSearch

    for without, peer_kept, drop in ((40, True, False), (40, False, True), (60, False, False)):
        misses = {("with", 1): MemoryMiss(1, 50, 50), ("without", 1): MemoryMiss(1, 50, without)}
        search = SimpleNamespace(misses=misses, gather=lambda held, peer=peer_kept: [held, peer])
        assert FitSearch.freed(search, "with", "without") is drop


def test_a_miss_its_copies_casts_cannot_clear_keeps_its_copies_whatever_their_bank():
    """Dropping a step's narrow copies frees the casts its update makes them by (`COPIES_SCOPE`) alone: the
    step reads each master through a cast held whole in the bank's place (`NARROW_READ`), so a miss short of
    more than those casts is one the release cannot clear (`FitSearch.copies_short`), however large the bank
    beside them; one the casts cover the release may clear. A miss of the batch's preparation beside a
    fitting step frees the bank its state holds resident there whole (`FitSearch.banked`, row 20352)."""
    from types import SimpleNamespace

    from dew.nn.protocols import COPIES_SCOPE
    from dew.training.memory import LiveSet
    from dew.training.planning import FitSearch

    def short(miss: int, prepared: bool = False) -> bool:
        probe = SimpleNamespace(rung_key="start", split=1, headroom=-miss, fits=False)
        live = LiveSet(0, 0, made=((30, f"jit(step)/{COPIES_SCOPE}/convert_element_type", (), "fusion.1"),
                                   (500, "jit(step)/transpose(jvp(dot_general))", (), "fusion.2")))
        search = SimpleNamespace(probes=[probe], live={} if prepared else {("start", 1): live},
                                 banked={("start", 1): 800} if prepared else {})
        return FitSearch.copies_short(search, "start")

    assert short(100), "an 800-byte bank beside 30 bytes of casts clears no 100-byte miss"
    assert not short(20)
    assert not short(100, prepared=True), "a preparation's 100-byte miss beside an 800-byte bank it holds"


def test_a_release_its_miss_priced_at_nothing_is_deferred_only_where_its_step_reads_a_resident_bank():
    """A copy-free release the start's miss priced at nothing (`copies_measured`) is asked last (`unproven`)
    only where the start's lowerings hold a bank of narrow copies (`Candidate.copies`): a step holding none
    (an fp32 model's) lowers one program either way, asked once (row 14129), and defers no second ask."""
    from types import SimpleNamespace

    from dew.training.planning import FitSearch, Rung

    model = lm(policy="auto").objective.model
    start = Rung((model,), None, fused=False, xla_defaults=False, narrow=True)
    for copies, measured, deferred in ((True, True, True), (False, True, False), (True, False, False)):
        lowered = SimpleNamespace(copies={("w",): "bfloat16"} if copies else {})
        search = SimpleNamespace(copies=True, lowered={(1, "start"): lowered}, unproven=[],
                                 copies_measured=lambda begun, read=measured: read)
        search.bank = functools.partial(FitSearch.bank, search)
        assert FitSearch.deferred_release(search, start, "start") is deferred, (copies, measured)
        assert search.unproven == ([dataclasses.replace(start, narrow=False)] if deferred else []), search


def test_a_jump_past_a_missed_release_of_the_copies_prices_its_next_place_with_them():
    """A tight start's first jump, to its compute copies' release alone, misses (a GPU's step casts its
    weights whole without them): its next jump is priced from the start holding them and takes the remat place
    keeping them, where one priced from the release charged that place their whole bank and took it without
    them (an H100 MoE step's expert casts, about 6.5 ms a step). A jump to the place priced closest where none
    cleared asks the start's Newton-Schulz stacks parted first, where its miss reads parting as clearing it,
    before that place (row 19659: the closest place's miss refused a Muon run its parting cleared)."""
    from types import SimpleNamespace

    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.training.planning import FitSearch, Rung

    model = lm(policy="auto").objective.model
    start = Rung((model,), None, fused=False, xla_defaults=False, narrow=True)
    release = dataclasses.replace(start, narrow=False)
    recomputing = dataclasses.replace(start, modules=(model.clone(remat=REMAT_POLICIES["minimal"]),))
    fake = SimpleNamespace(asked=[start])

    def jumped(source, narrow, group, candidates, begun):
        # Priced from a source holding the copies: their release first, then the remat place keeping them.
        # Priced from the release, the place keeping them is charged their bank: the one without them clears.
        rung = (dataclasses.replace(recomputing, narrow=False) if not source.narrow
                else release if release not in fake.asked else recomputing)
        return SimpleNamespace(rung=rung, closest=False, defaults=(), first=0)

    def asked_jump(jump, candidates, named, ask):
        fake.asked.append(jump.rung)
        named.append(f"asked {len(named)}")
        return None if jump.rung == release else 1

    fake.jumped, fake.asked_jump = jumped, asked_jump
    # A single device's search: its start asks no other effort.
    fake.at, fake.at_default_effort = (lambda rung: None), (lambda place, ask: None)
    fake.asked_closest = lambda *asked: FitSearch.asked_closest(fake, *asked)
    split, _ = FitSearch.jumps(fake, start, narrow=True, group=None, candidates=(1,), named=["start"],
                               ask=None, parted=lambda rung, first=0, *, once=False: None)
    assert split == 1 and fake.asked == [start, release, recomputing], fake.asked
    parted, fake.asked = [], [start]
    fake.jumped = lambda *_: SimpleNamespace(rung=recomputing, closest=True, defaults=(), first=0)
    split, _ = FitSearch.jumps(fake, start, narrow=True, group=None, candidates=(1,), named=["start"],
                               ask=None, parted=lambda rung, first=0, *, once=False: parted.append(rung) or 1)
    assert split == 1 and parted == [start] and fake.asked == [start], (parted, fake.asked)


def test_a_fit_at_xla_effort_moves_to_the_lightest_remat_its_default_effort_fits_while_faster():
    """A fit at XLA's effort (`Rung.pipelined`) recomputing more than its start: the lighter places, each at
    XLA's default effort, which holds no pipelined collectives' or twice-unrolled loops' buffers, are asked at
    the fit's split, the lightest first, whose miss measures the default effort's schedule, then the lightest
    that miss's live set reads as fitting, none lighter than that one asked (a looped 9B hybrid over eight
    B300s fit 'minimal' at the default effort, 86 GiB under XLA's, where its O1 jump stood on
    'save_dot_except_mlpwi'). A miss that prices none of the rest (no live set stated) leaves them asked in
    the ladder's order. The fit is priced at its fewest seconds, its exposed gathers beside the longer of
    its roofline and its hideable gathers (`Updated.least`); each place is asked while its roofline alone is
    under that, and the first that fits is taken only where its update with none of its gathers hidden is
    (`Updated.most`): bounds that overlap claim no speedup. Where the lightest's miss reads none of the rest
    as fitting, or the next is no faster, the search stands at the fit."""
    from types import SimpleNamespace

    from dew.training.planning import Rung, Shortfall
    from dew.training.repricing import Priced, Updated, unpipelined

    model = lm(policy="auto").objective.model
    fit = Rung((model.clone(remat=REMAT_POLICIES["save_dot_except_mlpwi"]),), None, fused=False,
               xla_defaults=False, narrow=True)
    lighter = [dataclasses.replace(fit, modules=(model.clone(remat=REMAT_POLICIES[name]),), pipelined=False)
               for name in ("minimal_with_scan_and_conv", "minimal_with_conv", "minimal")]
    fake = SimpleNamespace(asked=[], current=fit)
    fake.at = lambda rung: setattr(fake, "current", rung)
    fake.rung_now = lambda: fake.current
    fake.rung = lambda: remat_record(fake.current.modules[0].remat)
    fake.short = lambda rung: (1, rung)
    fake.gather = lambda value: [value]

    # The fit at two microbatches: its roofline 0.8 s, a microbatch's gathers 0.1 s exposed and 0.5 s
    # hideable, at fewest 0.2 s beside the longer of 0.8 s and 1 s.
    fitted = Updated(0.8, (0.1, 0.1), (0.5, 0.5))

    def asked(reads, roofline=0.4, gathers=(0.2, 0.0)):
        named, compiled = [], []
        fake.asked, fake.current = [], fit
        # Each place's roofline and a microbatch's gathers its compile reads, exposed and hideable.
        fake.cheaper = lambda split, priced: roofline < priced.fewest
        fake.update_priced = lambda split, target: Updated(roofline, *((each, each) for each in gathers))
        # The lightest's miss reads the last as the lightest fitting, past the one between, or prices them
        # and reads none, or prices none.
        fake.by_shortfall = lambda rungs, missed: Shortfall(rungs, rungs[-1] if reads == "last" else None,
                                                            reads != "unpriced")

        def fits(split):
            compiled.append(fake.rung())
            return fake.rung() == "minimal"

        fake.fits_here = fits
        priced = Priced(None, 2, fitted.least(2))
        return unpipelined(fake, lighter, 2, named, priced), compiled, named, fake.current

    split, compiled, named, standing = asked("last")
    assert split == 2 and compiled == named == ["minimal_with_scan_and_conv", "minimal"], compiled
    assert standing == lighter[-1] and not standing.pipelined
    split, compiled, named, standing = asked("unpriced")
    assert split == 2 and compiled == named == ["minimal_with_scan_and_conv", "minimal_with_conv", "minimal"]
    assert standing == lighter[-1]
    assert asked("none") == (None, ["minimal_with_scan_and_conv"], ["minimal_with_scan_and_conv"], fit)
    # Its roofline alone no faster than the fit's update: none asked.
    assert asked("last", roofline=1.2) == (None, [], [], fit)
    # At most 0.4 s and 2 x 0.3 s hideable, 1 s, under the fit's fewest 1.2 s: taken.
    assert asked("last", gathers=(0.0, 0.3))[0] == 2
    # At fewest 1 s, its 0.5 s hideable hidden, but at most 1.4 s: the bounds overlap, the search stands at
    # the fit, as where its exposed gathers leave it slower.
    # A gather on a link of no stated rate, unbounded at most, alike.
    for gathers in ((0.0, 0.5), (0.5, 0.0), (0.0, math.inf)):
        assert asked("last", gathers=gathers) == (None, ["minimal_with_scan_and_conv", "minimal"],
                                                  ["minimal_with_scan_and_conv", "minimal"], fit)


@pytest.mark.mesh(devices=8)
def test_an_update_prices_a_weight_gather_on_the_link_its_device_groups_cross():
    """On a mesh of FSDP and tensor axes, a weight gather's device groups (by device index in the mesh's
    order) name its link: within FSDP's groups (each a tensor place's FSDP devices), whole or in part, the
    FSDP link's; within the tensor axis's, the tensor link's (`StepCompiler.links`, stated or measured);
    across both, or over every device (no groups stated), no one link's. A microbatch's gathers are priced
    each on its own link at its rate, at its fewest and most runs, the exposed apart from those a launch may
    hide; one on no link of a rate none at fewest and unbounded at most (row 21048: the FSDP link alone was
    priced, every other gather refused)."""
    from dew.mesh import FSDP_AXIS, TENSOR_AXIS
    from dew.telemetry.instrumentation import WeightGather
    from dew.training.repricing import axis_groups, crossings, priced_gathers, within

    mesh = jax.make_mesh((4, 2), (FSDP_AXIS, TENSOR_AXIS), devices=jax.devices()[:8])
    fsdp, tensor = axis_groups(mesh, FSDP_AXIS), axis_groups(mesh, TENSOR_AXIS)
    assert sorted(map(sorted, fsdp)) == [[0, 2, 4, 6], [1, 3, 5, 7]]
    assert sorted(map(sorted, tensor)) == [[0, 1], [2, 3], [4, 5], [6, 7]]

    def on(links, *groups: tuple[int, ...]) -> bool:
        return within(WeightGather("forward", 64, (1.0, 1.0), hidden=False, groups=groups), links, mesh.size)

    assert on(fsdp, (0, 2, 4, 6), (1, 3, 5, 7)) and on(fsdp, (0, 4), (2, 6), (1, 5), (3, 7))
    assert on(tensor, (0, 1), (2, 3), (4, 5), (6, 7)) and not on(fsdp, (0, 1), (2, 3), (4, 5), (6, 7))
    assert not any(on(links, (0, 1, 2, 3), (4, 5, 6, 7)) or on(links) for links in (fsdp, tensor))

    def gather(runs: tuple[float, float], groups: list[frozenset[int]], *, hidden: bool = False
               ) -> WeightGather:
        return WeightGather("forward", 1024, runs, hidden=hidden,
                            groups=tuple(tuple(sorted(group)) for group in groups))

    # A 1 KiB gather a run: over FSDP's four devices each takes 768 bytes, over the tensor axis's two 512.
    gathered = [gather((1.0, 1.0), fsdp), gather((0.0, 2.0), tensor), gather((3.0, 3.0), fsdp, hidden=True)]
    rates = {FSDP_AXIS: 256.0, TENSOR_AXIS: 1024.0}
    assert priced_gathers(crossings(gathered, mesh), mesh, rates) == ((3.0, 4.0), (9.0, 9.0))
    assert priced_gathers(crossings(gathered, mesh), mesh, {FSDP_AXIS: 256.0}) == (
        (3.0, math.inf), (9.0, 9.0))
    across = gather((1.0, 1.0), [frozenset(range(8))], hidden=True)
    assert priced_gathers(crossings([*gathered, across], mesh), mesh, rates) == ((3.0, 4.0), (9.0, math.inf))


@pytest.mark.mesh(devices=2)
def test_a_link_stated_nowhere_is_read_at_its_placements_figure():
    """An FSDP link a run states nowhere is read at its figure for the placement it spans
    (`StepCompiler.link_rate`: a resumed run's by `link_topology`), and a stated one as stated."""
    from test_compile_ahead import fine_tune

    from dew.distributed.placement import link_topology
    from dew.mesh import FSDP_AXIS
    from dew.nn.sharding import Link

    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    resumed = fine_tune(mesh)._compiler
    resumed._resumed_links = {link_topology(mesh, FSDP_AXIS): 2.0e9}
    stated = fine_tune(mesh, links={FSDP_AXIS: Link(1.0e11, None)})._compiler
    assert (resumed.link_rate(mesh, FSDP_AXIS), stated.link_rate(mesh, FSDP_AXIS)) == (2.0e9, 1.0e11)


def test_a_walk_past_a_miss_keeps_in_the_compile_it_makes_what_that_miss_reads_room_for():
    """Choose residuals before compiling the finer split, retrying without them only on a miss."""
    from types import SimpleNamespace

    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.training.memory import MemoryMiss
    from dew.training.planning import FitSearch, Rung

    model = lm(policy="auto").objective.model.clone(remat=REMAT_POLICIES["minimal"])
    place = Rung((model,), None, fused=False, xla_defaults=False, narrow=True)

    def walked(*, measured=True, accept_kept=True, stated=None):
        asked, compiled = [], []
        fake = SimpleNamespace(misses={}, lowered={}, current=place, remat_set=stated is not None)
        fake.at = lambda rung: setattr(fake, "current", rung)
        fake.rung = lambda: str(id(fake.current))

        def fits(split):
            policy = fake.current.modules[0].remat
            compiled.append((split, policy))
            if split == 1 and measured:
                fake.misses[(fake.rung(), 1)] = MemoryMiss(1, scaled=100, shortfall=30)
            return split > 1 and (accept_kept or policy == model.remat)

        def kept(base, candidate, room, ratio):
            asked.append((room, ratio))
            return [("attention_output", 10)] if room > 0 else []

        fake.fits_here, fake.kept = fits, kept
        walk = FitSearch.kept_walk(fake, stated or place, {})
        assert walk(1) is False and walk(2) is True
        return asked, compiled

    asked, compiled = walked()
    assert asked == [(20, 0.5)]  # Half the scaled bytes freed, less the shortfall.
    assert compiled[0] == (1, model.remat) and "attention_output" in compiled[1][1].save
    # Retry the bare rung when a kept program misses.
    _, retried = walked(accept_kept=False)
    assert [(split, policy == model.remat) for split, policy in retried] == [
        (1, True), (2, False), (2, True)]
    # A rank without a measurement must still join the offer round.
    assert walked(measured=False)[0] == [(0, 0.5)]
    pinned = model.clone(remat=REMAT_POLICIES["save_qkv_proj"])
    assert walked(stated=dataclasses.replace(place, modules=(pinned,))) == (
        [], [(1, pinned.remat), (2, pinned.remat)])


def test_a_climb_past_a_walk_whose_gathered_fold_missed_names_each_rung_it_asked():
    """A walk that asked its looped block gathered at a step down (`FitSearch.fits_folded`) and missed there,
    gathered and sharded, leaves the climb its start alone among the rungs it asked: each rung the climb asks
    is named at its place in that history (`asked`, `named`), which a jump reads by its index, where the
    folded rung in it named none and the next jump read past the names."""
    from types import SimpleNamespace

    from dew.training.planning import FitSearch, Rung

    model = lm(policy="auto").objective.model
    start = Rung((model,), None, fused=False, xla_defaults=False, narrow=True)
    gathered = dataclasses.replace(start, loop_gathered=True)
    seen = []
    fake = SimpleNamespace(rung_now=lambda: start, remat_set=True, loop_gathered=False, asked=[],
                           rung=lambda: "start", ruled_out=lambda split: False, said=lambda named: None)

    def start_walked(candidates, first, named):
        fake.folded[2] = gathered  # Asked gathered at two, which missed, as did the block where it lies.
        return None, None, False

    def climbed(candidates, rung, resumed, named):
        seen.append((list(fake.asked), list(named)))

    fake.start_walked, fake.climbed = start_walked, climbed
    assert FitSearch.searched(fake, (1, 2, 4), 0) is None
    assert seen == [([start], ["start"])], seen


@pytest.mark.parametrize(("priced", "expected"), [("none", 4), ("remat", 4), ("all", 2)])
def test_an_unpriced_finer_head_cannot_make_a_coarse_miss_refuse_the_batch(priced, expected):
    """A tiled head has a product quote only at the split that was traced. Another
    candidate fits with a row per microbatch despite the first schedule's forecast."""
    from dew.training.memory import LiveProfile, LiveSet, MemoryMiss
    from dew.training.planning import FitSearch

    class Measured(FitSearch):
        def fits_here(self, split):
            key = self.rung()
            if self.rung_now().tile and split >= expected:
                self.fits_at[key] = (split, (key, None, None), None, None, None)
                return True
            self.misses[key, split] = MemoryMiss(split, 0, 100)
            self.live[key, split] = LiveSet(0, 0, profile=LiveProfile(()))
            return False

        def quoted(self, start, places, profiles, candidates, begun):
            # A tile frees 40 bytes at the whole batch, a remat 20 at any split.
            return {}, {(at, i): (40 if place.tile else 20, 1, 100)
                        for at, place in enumerate(places) if place.options == start.options
                        for i in range(len(candidates))
                        if not i or priced == "all" or (priced == "remat" and not place.tile)}

    trainer = lm()
    search = Measured(lambda *args: pytest.fail("compilation reads the measured amounts"), lambda _: None,
                      trainer.objective, trainer.device_mesh, xla_defaults=False, narrow=False,
                      ns_group=None, base=None, resumed=None)
    assert search.searched([1, 2, 4], 0) == expected


def test_a_search_admits_the_plan_its_walk_fitted_past_a_coarser_probe_that_missed():
    """A coarser miss must leave the chosen four-way split and its saved residual installed."""
    from dew.nn.residuals import Residual
    from dew.training import keeping
    from dew.training.memory import MemoryMiss
    from dew.training.planning import FitSearch

    kept = Residual.ATTENTION_OUTPUT  # saved by no rung of the ladder

    class Stated(FitSearch):
        """A search whose compiles' verdicts are stated: a miss at one reading room for its kept value at
        four and none at two, a fit at four where that value is kept; and whose step's trace names that
        value alone (`kept`), offered where there is room and the place saves by a list."""

        compiled: list[tuple[int, bool]]

        def fits_here(self, split: int) -> bool:
            keeping_it = kept in (keeping.saved(self.rung_now().modules) or ())
            self.compiled.append((split, keeping_it))
            if split == 1:
                self.misses[(self.rung(), 1)] = MemoryMiss(1, 100, 60)
            if split == 4 and keeping_it:
                self.fits_at[self.rung()] = (split, (self.rung(), None, None), None, None, None)
                return True
            return False

        def kept(self, place, candidate, room, ratio):
            return [(kept, 1)] if room > 0 and keeping.saved(place.modules) is not None else []

    trainer = lm(policy="auto")
    search = Stated(lambda *args, **kwargs: pytest.fail("a stated search lowers nothing"), lambda _: None,
                    trainer.objective, trainer.device_mesh, xla_defaults=False, narrow=False, ns_group=None,
                    base=None, resumed=None)
    search.compiled = []
    planned, _ = search.admitted([1, 2, 4], 0)
    assert planned.split == 4 and kept in (keeping.saved(planned.at.modules) or ()), planned.at
    assert planned.candidate == search.rung() and kept in (keeping.saved(search.rung_now().modules) or ())
    # The walk that settled: missing whole, fitting at four kept, its probe at two bare and missing.
    assert search.compiled[-3:] == [(1, False), (4, True), (2, False)], search.compiled


def test_a_rung_keeping_a_fused_named_value_is_priced_holding_it():
    """A start's projection, unnamed, a residual its readers made a named value from inside their fusions
    (`Held.fused`: a short convolution XLA fused into them, no buffer of its own), priced at a rung that
    recomputes the projection: where the rung saves that name, it holds the value from the projection's
    last forward read to its end in its place, so its price frees the projection less the value; where it
    saves none, the value is recomputed too (row 15547). At a finer split the value is held at its share
    where the rows scale it by its own provenance, and whole where they do not (a batch reduction's), however
    the projection it is made from shrinks. Either rung's backward replays the projection, its one layer's
    recomputed buffer, at its share (`ladder._replayed`, row 19633), charged against what the rung frees."""
    from dew.nn.protocols import RUNG_SCOPE
    from dew.training.live_buffers import Fused
    from dew.training.memory import Held, LiveProfile, MemoryMiss
    from dew.training.planning import Rung, priced

    model = lm().objective.model

    def at(remat):
        return Rung((model.clone(remat=remat),), None, fused=False, xla_defaults=False, narrow=False)

    scope = f"jit(step)/jvp(step)/layers_0/{RUNG_SCOPE}"
    def profile(scaled: bool) -> LiveProfile:
        conv = Fused("conv", 400, "fusion.7", None)
        projection = Held(1000, f"{scope}/in_proj", (), scaled=True, residual=True, trace=0, start=0, end=10,
                          buffer=0, storage=0, until=2, fused=((conv, scaled),))
        backward = Held(1500, f"jit(step)/transpose(jvp(step))/layers_0/{RUNG_SCOPE}/in_proj", (),
                        scaled=False, residual=False, trace=0, start=5, end=8, buffer=1, storage=1)
        return LiveProfile((projection, backward))

    start, keeping = at(None), at(REMAT_POLICIES["minimal_with_conv"])
    # The start's peak, both at once: 2500; the conv-saving rung's, the backward beside the conv kept, made at
    # the projection's last forward read (position 1) and held to its end: 1900; the projection replayed.
    assert priced(keeping, start, profile(scaled=True), None) == 2500 - 1900 - 1000
    # A rung saving no conv holds the backward alone: 1500.
    assert priced(at(REMAT_POLICIES["minimal"]), start, profile(scaled=True), None) == 2500 - 1500 - 1000
    # At twice the microbatches, against the start's 2500: the conv kept at its share, 200, where the rows
    # scale it, whole where they do not; the projection replayed at its share.
    assert priced(keeping, start, profile(scaled=True), None, ratio=2) == 2500 - 1700 - 500
    assert priced(keeping, start, profile(scaled=False), None, ratio=2) == 2500 - 1900 - 500

    # Beside a frozen module stating no remat (a distillation's teacher, whose forward keeps no residual),
    # each place is priced by the trained module's statement, as alone (row 19703: none was priced).
    def beside(rung):
        return dataclasses.replace(rung, modules=(*rung.modules, model), frozen=frozenset({1}))

    assert priced(beside(keeping), beside(start), profile(scaled=True), None) == 2500 - 1900 - 1000
    # A later fixed peak limits the relief the forecast can claim, even at a finer split.
    projection, backward = profile(scaled=True).held
    later = dataclasses.replace(backward, bytes=2100, start=10, end=12)
    measured = LiveProfile((projection, backward, later))
    miss = MemoryMiss(1, 1000, 450, measured)
    assert miss.room_at(2) == miss.room_at(4) == -50


def one_device(trainer):
    """`trainer` on one device, whose row shards every split divides."""
    trainer.device_mesh = MeshSpec().build(jax.devices()[:1])
    return trainer


EXECUTED: list[int] = []
"""One entry for each time a compiled program ran a `Counted` objective's loss."""


class Counted(LMObjective):
    """An `LMObjective` whose loss reports each run of a program over it (`jax.debug.callback`): a
    step's microbatch, or a trial's, counts once, which a compile alone does not."""

    def loss(self, variables, batch, step):
        jax.debug.callback(lambda: EXECUTED.append(1))
        return super().loss(variables, batch, step)


def lm(split="auto", accumulation=1, objective=LMObjective, *, seq=SEQ, width=16, layers=1, vocab=64,
       policy="auto", optimizer=None, **fields):
    """A tiny LM's trainer on one device: its step's batch read in `split` microbatches, `accumulation`
    steps an update, recomputing as its fit `policy` asks (`FitPolicy.remat`), its model's `fields` given,
    updated by `optimizer` (SGD at 1e-2 where none is given)."""
    model = CausalTransformer(vocab_size=vocab, emb_features=width, num_layers=layers, num_heads=2,
                              mlp_features=2 * width, max_seq_len=seq, **fields)
    optimizer = optax.sgd(1e-2) if optimizer is None else optimizer
    return one_device(Trainer(objective(model, seq_len=seq), optimizer, key=jax.random.key(0),
                              accumulation=accumulation,
                              split=split, remat=policy))


@pytest.mark.skipif(not jax.config.jax_enable_compilation_cache,
                    reason="reads its step back from the persistent compilation cache, off in this run")
def test_a_second_trainer_of_one_step_reads_its_step_back_from_the_persistent_cache():
    """A second trainer of a process, its step the same program on the same devices as an earlier one's that
    is dropped, the process's own executables and JAX's in-process caches let go between: no executable of
    the first is held past it (row 12131: a process-wide store kept a dropped run's device code and its
    collectives' room), and the second's step compile reads its step back from the persistent compilation
    cache, compiling nothing anew (`compilation_cache_counts` across the compile alone, its state placed
    before: hits, and no miss, the cache writing every compile, where row 6995's store answered it from
    memory; row 12417); it steps as the first."""
    from dew.telemetry.instrumentation import compilation_cache_counts, count_compilation_cache

    threshold = jax.config.jax_persistent_cache_min_compile_time_secs
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    count_compilation_cache()
    try:
        first = trained(lm(split=1), steps=1)
        gc.collect()
        options.release()
        jax.clear_caches()
        second = lm(split=1)
        state, _, _ = second.place()
        before = compilation_cache_counts()
        step = second.compile(state, BATCH)
        after = compilation_cache_counts()
        state, *_ = step(state, BATCH)
    finally:
        jax.config.update("jax_persistent_cache_min_compile_time_secs", threshold)
    read = {name: after.get(f"train/cache_{name}", 0) - before.get(f"train/cache_{name}", 0)
            for name in ("hits", "misses")}
    assert read["hits"] >= 1 and read["misses"] == 0, read
    for one, other in zip(jax.tree.leaves(first.variables), jax.tree.leaves(state.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(one), np.asarray(other))


def trained(trainer, steps=3, batch=None):
    """The state after `steps` steps of `batch`, BATCH where None."""
    return stepped(trainer, steps, batch=BATCH if batch is None else batch)[0]


LIMIT = 2 ** 40
"""The bytes every device reports it holds: one size, which a step's rung record names, whatever is free."""


def free(monkeypatch, room):
    """Every device reports `room` bytes of its LIMIT free (`Device.memory_stats`), the one reading of
    the devices the fit check takes; what a step needs is XLA's memory analysis of the step."""
    monkeypatch.setattr(jax.Device, "memory_stats",
                        lambda device: {"bytes_limit": LIMIT, "bytes_in_use": LIMIT - room})


def free_until_placed(monkeypatch, room, limit=LIMIT):
    """Every device reports `room` bytes of its `limit` free, less the arrays this process places on it after:
    the reading a device gives a fit that plans its step before placing its state, beside that state's
    bytes (`Trainer._planned_unplaced`), and judges it again once the state holds them, where `free`'s
    reading holds still. A `limit` of `room` is a device of that capacity, empty but for what is placed."""
    def held(device) -> int:
        return sum(array.nbytes for array in jax.live_arrays() if device in array.devices())

    gc.collect()
    before = {device: held(device) for device in jax.devices()}
    monkeypatch.setattr(jax.Device, "memory_stats", lambda device: {
        "bytes_limit": limit, "bytes_in_use": limit - room + max(0, held(device) - before[device])})


def test_a_search_handed_to_a_compile_that_refuses_is_released_with_no_winner(monkeypatch):
    """A failed handoff releases its search, including a sampled program whose earlier fit no longer holds."""
    from dew.training import Inspection

    trainer = lm()
    state, _, _ = trainer.place()
    released: list[object] = []
    trainer._compiler.settle_with(released.append)
    free(monkeypatch, 1 << 10)
    with pytest.raises(PlanRefused):
        trainer.compile(state, BATCH)
    assert released == [None], released

    free(monkeypatch, LIMIT)
    observed = TrainerAdvanced(inspection=Inspection(paths=("*",), histogram=True))
    trainer = one_device(Trainer(lm().objective, optax.sgd(.01), key=0, remat="none", split=1,
                                 advanced=observed))
    state = trainer.place()[0]
    trainer.compile(state, BATCH)
    plan = trainer._compiled.planned
    sampled = plan.sampled.executable
    table = trainer._compiler._executables
    sample_key = next(key for key in table if table[key] is sampled)
    # The ordinary program can age out before the later inspection program.
    table.pop(next(key for key in table if table[key] is plan.executable), None)
    step, watched = (step_fits(program, trainer.device_mesh, plan.candidate.held)[1]
                     for program in (plan.executable, sampled))
    assert watched < step
    free(monkeypatch, LIMIT - watched - 1)
    try:
        trainer.compile(state, BATCH)
    except PlanRefused as refused:
        assert not refused.probes[0].fits
    else:
        assert not trainer.plan["probes"][0]["fits"]
    assert sample_key not in table


def test_a_fresh_fit_whose_placed_devices_hold_its_step_trains_after_its_unplaced_search_refused(monkeypatch,
                                                                                                   caplog):
    """A fresh fit whose devices read, before its state is placed, room for its state and for no plan of its
    step, and once it is placed room enough: its search before placing refuses every candidate, the start
    places the state, and the search on the placed devices plans the step, which trains (row 11712's
    review: a refusal before placing is final only where a placed search could reach nothing more)."""
    from affine_run import Replaying
    from test_layout_validation import INITIALIZED, Watched

    from dew.data.dataset import Loader

    rows = Replaying(lambda position: {"text": np.asarray(BATCH["text"])})
    roomy = lm()
    free(monkeypatch, LIMIT)
    roomy.fit(Loader(lambda partition: rows, None, None, ROWS), steps=1)
    assert roomy.validation is not None
    state = max(roomy.validation.device_bytes.values())

    def held(device) -> int:
        return sum(array.nbytes for array in jax.live_arrays() if device in array.devices())

    gc.collect()
    before = {device: held(device) for device in jax.devices()}

    def memory_stats(device):
        # Room for the state alone until most of it lies on the device, then all of the limit.
        placed = held(device) - before[device] > state // 2
        return {"bytes_limit": LIMIT, "bytes_in_use": held(device) if placed else LIMIT - state - 1024}

    monkeypatch.setattr(jax.Device, "memory_stats", memory_stats)
    INITIALIZED.clear()
    trainer = lm(objective=Watched)
    with caplog.at_level(logging.INFO, logger="dew.training.compiler"):
        trained = trainer.fit(Loader(lambda partition: rows, None, None, ROWS), steps=1)
    jax.effects_barrier()
    # Refused before the state was placed, then planned on the placed devices: its plan's probes theirs, one
    # fitting (`StepCompiler.compile`'s own search).
    assert any(record.msg == UNPLACED_REFUSED for record in caplog.records)
    plan = trainer.plan
    assert isinstance(plan, dict) and any(probe["fits"] for probe in plan["probes"]), plan
    assert int(trained.step) == 1 and INITIALIZED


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


@pytest.mark.parametrize("peak, logged", [(-1, None), (3 << 30, 3.0)], ids=["no peak", "a peak"])
def test_a_pool_that_states_no_free_block_gives_all_its_free_bytes_as_one(monkeypatch, peak, logged):
    """CUDA's own pool, which Rime's plugin allocates from, states its size and not its largest free block,
    which JAX gives as -1: its free bytes hold a program that takes all of them, one allocation or several,
    where a block of -1 left it under half of what the pool may grow by. A peak it does not state is no
    peak a run logs."""
    from dew._devices import device_memory
    from dew.telemetry.room import placeable, placeable_in_turn
    from dew.training.memory import admitted, peak_memory_gib

    limit, used, beside = 64 << 30, 8 << 30, 6 << 30
    # Another run's device beside it, whose peak is none of this run's.
    ours = jax.devices()[0]
    monkeypatch.setattr(jax.Device, "memory_stats", lambda device: {
        "bytes_limit": limit, "bytes_in_use": used, "pool_bytes": 10 << 30,
        "peak_bytes_in_use": peak if device == ours else limit, "peak_bytes_reserved": 0,
        "largest_free_block_bytes": -1, "bytes_reserved": -1})
    spare = limit - used
    assert admitted(jax.devices()[:1], 0, beside, spare - beside) == 0
    memory = device_memory(jax.devices()[0])
    assert placeable(memory) == spare
    assert placeable_in_turn(memory, None, [spare - beside, beside])
    assert not placeable_in_turn(memory, None, [spare - beside, beside + 1])
    assert peak_memory_gib([ours]) == logged


def test_a_workspace_a_device_holds_for_its_programs_is_room_for_their_temporaries_and_for_no_array(
        monkeypatch):
    """A device whose programs run one at a time in one workspace it keeps, as Rime's plugin's do, states
    those bytes beside its arrays' (`bytes_reserved`): a program whose temporaries lie within them has the
    rest for what it places beside, one that needs more takes the more, and no array lies there. Counted as
    free, a decision pass beside a larger program's workspace placed arrays where that is; counted with
    what is in use, a pass that already holds its own was refused for it."""
    from dew._devices import device_memory
    from dew.telemetry.room import available, placeable
    from dew.training.memory import admitted

    limit, used, held = 64 << 30, 8 << 30, 10 << 30
    monkeypatch.setattr(jax.Device, "memory_stats", lambda device: {
        "bytes_limit": limit, "bytes_in_use": used, "pool_bytes": used, "bytes_reserved": held})
    device = jax.devices()[0]
    rest = limit - used - held
    assert placeable(device_memory(device)) == available(device_memory(device)) == rest
    for temporaries in (0, held // 2, held):
        assert admitted([device], 0, rest, temporaries) == 0
    assert admitted([device], 0, 0, held + rest) == 0
    assert admitted([device], 0, 1, held + rest) == -1


@pytest.mark.parametrize("platform", ["rime_cuda", "gpu"])
def test_a_pool_that_grows_gives_no_more_than_its_gpu_has_free(monkeypatch, platform):
    """A GPU whose pool grows gives what the pool holds free and what the CUDA driver says is free now, on
    XLA's plugin and on Rime's: a trainer beside a server on Rime's took memory after the server opened, whose
    limit was read as it did, and steps were admitted into it that failed as they were placed (row 20112)."""
    import ctypes
    from types import SimpleNamespace

    from dew.telemetry.room import available, placeable, placeable_in_turn, spare_bytes, unclaimed

    limit, used, pool, held, free = 64 << 30, 8 << 30, 10 << 30, 4 << 30, 3 << 30

    def told(unused, whole) -> int:
        unused._obj.value, whole._obj.value = free, limit
        return 0

    class Driver:
        """A CUDA driver with one GPU, another program holding all but `free` bytes of it."""

        def __getattr__(self, name):
            return told if name == "cuMemGetInfo_v2" else lambda *given: 0

    monkeypatch.setattr(ctypes, "CDLL", lambda library: Driver())
    device = SimpleNamespace(platform=platform, local_hardware_id=0)
    memory = {"bytes_limit": limit, "bytes_in_use": used, "pool_bytes": pool, "bytes_reserved": held}
    grows, rest = unclaimed(device, memory), pool - used + free
    assert grows == free and available(memory, grows) == placeable(memory, grows) == rest
    assert placeable_in_turn(memory, grows, [rest]) and not placeable_in_turn(memory, grows, [rest + 1])
    assert spare_bytes([device], [memory], 0, held + rest) == 0


def needs(monkeypatch, trainer, run=None):
    """The bytes the step `trainer` compiles first needs beside what a device holds: the headroom that
    compile left of all of LIMIT free, taken from LIMIT. `run` compiles it; None compiles it for BATCH."""
    free(monkeypatch, LIMIT)
    if run is None:
        trained(trainer, steps=0)
    else:
        run()
    return LIMIT - trainer.plan["probes"][0]["headroom"]


def test_a_provisional_plans_search_is_released_where_the_placed_search_after_it_refuses(monkeypatch):
    """A failed placed search releases the preliminary executables and their lowerings."""
    from affine_run import Replaying

    from dew.data.dataset import Loader
    from dew.training import _candidates

    options.release()
    gc.collect()

    def held(device) -> int:
        return sum(array.nbytes for array in jax.live_arrays() if device in array.devices())

    before = {device: held(device) for device in jax.devices()}
    # Room for every plan until the state is placed, none once it is.
    monkeypatch.setattr(jax.Device, "memory_stats", lambda device: {
        "bytes_limit": LIMIT, "bytes_in_use": 0 if held(device) <= before[device] else LIMIT - (1 << 10)})
    rows = Replaying(lambda position: {"text": np.asarray(BATCH["text"])})
    trainer = lm(split=1, policy="full")
    with pytest.raises(PlanRefused):
        trainer.fit(Loader(lambda partition: rows, None, None, ROWS), steps=1)
    gc.collect()
    assert not _candidates._CANDIDATES, list(_candidates._CANDIDATES)
    assert not trainer._compiler._executables, list(trainer._compiler._executables)


def test_a_scope_letting_go_its_steps_keeps_an_equal_step_another_thread_kept_at_their_key():
    """A scope that kept a step at a key (`keeping_last`) and lets it go as it ends, another thread having
    kept an equal step at that key since (an equal trainer's compile): the other thread's step stays kept
    under it, the scope letting go only the lowering it kept there (row 16614: it read the key alone and let
    the other thread's step go)."""
    import threading

    from dew.training import _candidates
    from dew.training.candidate import Candidate

    def step(program: jax.stages.Lowered) -> Candidate:
        return Candidate(micro={}, shapes=None, copies={}, shardings=None, prepared=None, held=0, built=0,
                         program=program, kernels=None)

    key = ("test_plan", "an equal step's key")
    ours, theirs = (jax.jit(function).lower(1.0) for function in (jnp.sin, jnp.cos))

    def made() -> None:
        _candidates._kept(key, step(ours), None)
        # Kept from a thread of its own, outside the scope, as another trainer's compile keeps it.
        other = threading.Thread(target=_candidates._kept, args=(key, step(theirs), None))
        other.start()
        other.join()

    try:
        _candidates.keeping_last(made, lambda _: None)
        assert _candidates._CANDIDATES[key].candidate.program is theirs
    finally:
        _candidates._dropped(key)


def test_a_walk_past_a_fit_finds_a_coarser_split_its_miss_forecast_short(monkeypatch):
    """A predicted miss gets a back-check. An allocator unable even to hold the prefetch does not."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.distributed.batches import batch_shardings
    from dew.training._candidates import candidate_for
    from dew.training.planning import FitSearch, walked

    assert walked((1, 2, 4, 8), 0, lambda split: split >= 2, lambda index: 2) == 2
    free(monkeypatch, LIMIT)
    run = lm()
    state, mesh = run.place()[0], run.device_mesh
    with run._traced_on(mesh) as schedule:
        def lower(split, narrow, *_):
            return candidate_for(run._stepping(), state, BATCH, schedule, batch_shardings(mesh, BATCH),
                                 NamedSharding(mesh, PartitionSpec()), split, narrow)

        search = FitSearch(lower, lambda _: None, run.objective, mesh,
                           xla_defaults=False, narrow=True, ns_group=None, base=None, resumed=None)
        assert search.fits_here(2)
        free(monkeypatch, 1)
        with Compiles("step") as compiles:
            assert not search.fits_here(1)
        assert compiles.count == 0 and len(search.probes) == 1


def rows_of(x):
    """`x` as a step's microbatch, named as the step names it where it forms it (`distributed.microbatch`)."""
    from jax import ad_checkpoint

    from dew.training.keeping import MICROBATCH_ROWS

    return ad_checkpoint.checkpoint_name(x, MICROBATCH_ROWS)


def _mx_projection_step(retained: tuple[str, ...], generation: str = "sm100"):
    """An MX projection's step (its product and both gradients) over a B200's shapes, traced for a GPU of
    `generation` with `retained` the names its rung keeps (`recomputing`)."""
    from dew.nn.kernels import generation as gpus, projections
    from dew.nn.residuals import recomputing

    shapes = ((384, 256), (1, 256, 128), (384, 128))
    blocks = jnp.asarray([3], jnp.int32)

    def step(x, w, cotangent):
        project = functools.partial(projections.mxfp8_projection, group_blocks=blocks, out_dtype=jnp.bfloat16)
        out, pull = jax.vjp(project, rows_of(x), w)
        return out, pull(cotangent)

    with (recomputing((), retained=retained), gpus.assumed(generation),
          jax.default_device(gpus.compile_only_gpus(generation)[0])):
        return jax.make_jaxpr(step)(*(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes)).jaxpr


def _mx_chain_step(retained: tuple[str, ...], generation: str = "sm100"):
    """An MX gated chain's step (its value and every gradient) over a B200's shapes, traced for a
    `generation` GPU (a B200's by default) with `retained` the names its rung keeps (`recomputing`)."""
    from dew.nn.kernels import generation as gpus, projections
    from dew.nn.residuals import Residual, recomputing

    shapes = ((384, 256), (1, 256, 512), (1, 256, 512), (1, 512, 128), (384, 128))

    def chain(rows, gate, up, down):
        return projections._chained(
            "mxfp8", rows, up, down, lambda g, u: jax.nn.silu(g) * u, out_dtype=jnp.bfloat16, gate=gate,
            live=rows.shape[0], interpret=False, names=(Residual.GATE_PROJ, Residual.UP_PROJ), grouped=False,
            group_blocks=jnp.asarray([3], jnp.int32))

    def step(x, gate, up, down, cotangent):
        out, pull = jax.vjp(chain, rows_of(x), gate, up, down)
        return out, pull(cotangent)

    with (recomputing((), retained=retained), gpus.assumed(generation),
          jax.default_device(gpus.compile_only_gpus(generation)[0])):
        return jax.make_jaxpr(step)(*(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes)).jaxpr


def test_a_planner_offers_the_codes_an_mx_projection_makes_only_where_its_rung_keeps_them():
    """An MX projection's step at a rung keeping nothing codes none of its operands for its backward in its
    forward (`projections._held_codes`), so its trace marks no codes; its producer offers them as it traces
    (`residuals.offer`, a step keeping them offering none), priced off that trace as a rung keeping them
    prices them (`keeping.priced_saves`): the rows' codes at a split's share, the matrix's whole. A planner
    keeping beside a place's saves chooses them within its room off the offer, lowering no step to price
    them (`FitSearch.kept`, rows 19320, 19329, 19356), asking nothing where no producer offered; over a
    pool, the names every process keeps, a peer without room offering none."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from dew.nn.residuals import Residual
    from dew.training.keeping import named_saves, priced_saves
    from dew.training.ladder import Rung
    from dew.training.planning import FitSearch

    model = CausalTransformer(vocab_size=8, emb_features=8, num_layers=1, num_heads=1, mlp_features=8,
                              max_seq_len=4, remat=REMAT_POLICIES["full"])
    place = Rung((model,), None, fused=False, xla_defaults=False, narrow=False)
    plain, keeping_codes = (_mx_projection_step(names) for names in ((), (Residual.MX_CODES,)))
    named, offers = priced_saves(plain, 1.0)
    assert Residual.MX_CODES not in named and Residual.MX_CODES in offers, (named, offers)
    assert Residual.MX_CODES not in priced_saves(keeping_codes, 1.0)[1]
    # An H100's MX product decodes its gradient's operands off the template, holding no codes at any rung,
    # so it offers none, its route asked of shapes alone (row 19329); a gated chain's alike (row 19429).
    for offering in (_mx_projection_step((), "sm90"), _mx_chain_step((), "sm90")):
        assert Residual.MX_CODES not in priced_saves(offering, 1.0)[1]
    # The offer holds what keeping them holds, at every split's share of the rows; a gated chain's, every
    # operand's codes its forward's plan holds, its down matrix's among them (row 19385).
    chained, keeping_chain = (_mx_chain_step(names) for names in ((), (Residual.MX_CODES,)))
    for ratio in (1.0, 0.5):
        assert (priced_saves(plain, 1.0, ratio)[1][Residual.MX_CODES][0]
                == named_saves(keeping_codes, 1.0, ratio)[Residual.MX_CODES][0])
        assert (priced_saves(chained, 1.0, ratio)[1][Residual.MX_CODES][0]
                == named_saves(keeping_chain, 1.0, ratio)[Residual.MX_CODES][0])
    held = offers[Residual.MX_CODES][0]

    def kept(gather, room: int, traced=plain) -> list[tuple[str, int]]:
        # A search holding no lowering: one priced off another step would raise.
        search = SimpleNamespace(gather=gather)
        return FitSearch.kept(search, place, SimpleNamespace(traced=traced, share=1.0), room, 1.0)

    assert kept(lambda value: [value], 1 << 40) == [(Residual.MX_CODES, held)]
    assert kept(lambda value: [value], held - 1) == []
    # A step no producer offered a name of (row 19329): nothing asked.
    unoffered = jax.make_jaxpr(lambda x: x * 2)(jax.ShapeDtypeStruct((4, 4), jnp.float32)).jaxpr
    assert kept(lambda value: [value], 1 << 40, unoffered) == []

    meeting, said, rooms = threading.Barrier(2), [None, None], (1 << 40, 0)

    def of(rank: int) -> list[tuple[str, int]]:
        def gather(value):
            said[rank] = value
            meeting.wait(timeout=60)
            heard = list(said)
            meeting.wait(timeout=60)
            return heard
        return kept(gather, rooms[rank])

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(of, range(2))) == [[], []]


def test_a_swiglu_feed_forward_offers_its_gated_product_and_a_short_room_lowers_nothing_to_price_it():
    """A SwiGLU feed-forward's step at a rung keeping nothing names no gated product; its producer offers it
    as it traces (`residuals.offer`), priced off that trace as a rung keeping it prices the name
    (`keeping.priced_saves`). A planner whose room a miss left short of the product keeps nothing and lowers
    no step to price it; one with the room keeps it at that price (row 19356: a lowering, certified whole,
    made to price a residual and discarded where the room was smaller than it)."""
    from types import SimpleNamespace

    from dew.nn.mlp import GatedMLP
    from dew.nn.residuals import Residual, recomputing
    from dew.training.keeping import named_saves, priced_saves, saving
    from dew.training.ladder import Rung
    from dew.training.planning import FitSearch

    layer = GatedMLP(hidden_features=16, out_features=8, dtype=jnp.bfloat16)
    rows = jax.ShapeDtypeStruct((32, 8), jnp.bfloat16)
    params = jax.eval_shape(lambda: layer.init(jax.random.key(0), jnp.zeros(rows.shape, rows.dtype)))

    def step(retained: tuple[str, ...]):
        def loss(weights, x):
            return jnp.asarray(layer.apply(weights, rows_of(x)), jnp.float32).sum()
        with recomputing((), retained=retained):
            return jax.make_jaxpr(jax.grad(loss))(params, rows).jaxpr

    plain, keeping_product = step(()), step((Residual.GATED_PRODUCT,))
    named, offers = priced_saves(plain, 1.0)
    assert Residual.GATED_PRODUCT not in named and Residual.GATED_PRODUCT in offers, (named, offers)
    assert Residual.GATED_PRODUCT not in priced_saves(keeping_product, 1.0)[1]
    held = named_saves(keeping_product, 1.0)[Residual.GATED_PRODUCT][0]
    assert offers[Residual.GATED_PRODUCT][0] == held == 32 * 16 * 2, (offers, held)
    # A place already saving each name the step marks, the product the one value left to keep beside them.
    model = CausalTransformer(vocab_size=8, emb_features=8, num_layers=1, num_heads=1, mlp_features=8,
                              max_seq_len=4, remat=REMAT_POLICIES["full"])
    place = Rung(saving((model,), list(named)), None, fused=False, xla_defaults=False, narrow=False)
    # A search holding no lowering: one made to price the product would raise.
    search = SimpleNamespace(gather=lambda value: [value])
    candidate = SimpleNamespace(traced=plain, share=1.0)
    assert FitSearch.kept(search, place, candidate, held - 1, 1.0) == []
    assert FitSearch.kept(search, place, candidate, held, 1.0) == [(Residual.GATED_PRODUCT, held)]


def test_a_step_keeps_what_saves_the_most_work_in_its_room_and_every_process_keeps_the_same():
    """What a step keeps is the best of every choice its room holds: taken by most operations a byte first,
    the first case's room went to one value where two saving more fit it. Two processes holding different
    shares of a step's rows, in different rooms, keep the same names, each at its own bytes."""
    from types import SimpleNamespace

    from jax.ad_checkpoint import checkpoint_name

    from dew.nn.residuals import RESIDUALS, Residual
    from dew.training import keeping
    from dew.training.ladder import Rung
    from dew.training.planning import FitSearch

    up, down, gate = Residual.UP_PROJ, Residual.DOWN_PROJ, Residual.GATE_PROJ

    def chosen(offers, *rooms: int) -> list[str]:
        return keeping.chosen([keeping.Offer(*offer) for offer in offers], rooms)

    assert chosen([(up, 66, (6,)), (down, 50, (5,)), (gate, 50, (5,))], 10) == [down, gate]
    # Each process's bytes count against its own room, not the most of any against the least.
    halved = [(up, 528, (96, 48)), (down, 400, (80, 40)), (gate, 400, (80, 40))]
    assert chosen(halved, 256, 128) == [up, down, gate]
    # A policy names no value of a layer's own, and no room refuses a value of no bytes.
    assert chosen([("a layer's own", 5, (1,)), (up, 5, (0,))], 10) == []
    rng = np.random.default_rng(0)
    for processes in (1, 2) * 20:
        offers = [(name, int(rng.integers(1, 1 << 44)), tuple(map(int, rng.integers(1, 1 << 33, processes))))
                  for name in RESIDUALS[:9]]
        rooms = tuple(map(int, rng.integers(0, 1 << 35, processes)))
        fitting = [some for count in range(10) for some in itertools.combinations(offers, count)
                   if all(sum(held[at] for *_, held in some) <= room for at, room in enumerate(rooms))]
        kept = tuple(offer for offer in offers if offer[0] in chosen(offers, *rooms))
        assert kept in fitting, (offers, rooms, kept)
        assert sum(work for _, work, _ in kept) == max(sum(work for _, work, _ in some) for some in fitting)

    def loss(wide, rows, widened, narrowed, gated):
        wide, rows = rows_of(wide), rows_of(rows)
        return (checkpoint_name(wide @ widened, up).sum() + checkpoint_name(rows @ narrowed, down).sum()
                + checkpoint_name(rows @ gated, gate).sum())

    # `up` holds 96 bytes and saves 528 operations, the others 80 and 400 each.
    step = jax.make_jaxpr(loss)(*(jax.ShapeDtypeStruct(shape, jnp.float32) for shape in (
        (4, 11), (4, 10), (11, 6), (10, 5), (10, 5)))).jaxpr
    model = lm(policy="auto").objective.model.clone(remat=REMAT_POLICIES["full"])
    place = Rung((model,), None, fused=False, xla_defaults=False, narrow=False)

    def keeps(share: float, room: int, gather) -> list[tuple[str, int]]:
        candidate = SimpleNamespace(traced=step, share=share)
        return FitSearch.kept(SimpleNamespace(gather=gather), place, candidate, room, 1.0)

    said: list = []

    def alone(value) -> list:
        said.append(json.loads(json.dumps(value)))
        return [value]

    # Alone, neither process keeps a value the other does; together both keep the one worth the most to them.
    processes = ((0.5, 80), (1.0, 100))
    apart = [keeps(share, room, alone) for share, room in processes]
    assert apart == [[(down, 40), (gate, 40)], [(up, 96)]]
    assert [keeps(share, room, lambda _: said) for share, room in processes] == [[(up, 48)], [(up, 96)]]


def test_a_launchs_results_lead_with_the_rows_their_tags_state():
    """A Rime launch states its results' dimensions by a tag on each, its own operation stating none, and the
    batch's rows lead them so. Read off the launch alone, a step's first norm lost its rows and no value past
    it was proven: a cold search forecast 0 bytes from every trace, and nothing was kept in spare room (row
    21101)."""
    from jax import ad_checkpoint

    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.nn.norms import RMSNorm
    from dew.training.keeping import named_saves

    norm = RMSNorm(dtype=jnp.bfloat16, implementation="rime")
    tokens = jax.ShapeDtypeStruct((8, 4, 256), jnp.bfloat16)
    params = jax.eval_shape(norm.init, jax.random.key(0), tokens)
    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(lambda params, x: ad_checkpoint.checkpoint_name(
            norm.apply(params, rows_of(x)), "normed").astype(jnp.float32).sum())(params, tokens)
    launched = {each.params["name"] for each in programs.equations(traced.jaxpr)
                if each.primitive.name == "composite"}
    assert "rime.row_norm_fwd" in launched, launched
    saves = named_saves(traced.jaxpr, 0.5)
    assert saves["normed"][0] == 8 * 4 * 256 * 2 // 2, saves


def test_a_names_rows_are_proven_by_each_operation_that_keeps_them_leading():
    """The rows' provenance through the operations a layer makes its named values by (`keeping._rows_out`): a
    projection's tokens merged outermost with their sequence and split back, an embedding read by the rows'
    tokens, a broadcast scale's product, a stack, a placement, an argsort of each row's keys and a high-level
    operation's search of each row's, each priced at the rows'; a reshape moving the rows' axis, a product
    over a state's value as long as the rows and a sort along the rows themselves, not (rows 15751, 15853,
    15861, 21101)."""
    from jax import ad_checkpoint

    from dew.nn import programs
    from dew.training.keeping import named_saves

    # The rows lead a projection's tokens, merged outermost with their sequence, and the value split back.
    merged = jax.make_jaxpr(lambda x, weight: ad_checkpoint.checkpoint_name(
        (rows_of(x).reshape(16, 4) @ weight).reshape(8, 2, 4), "unflattened").sum())(
        jnp.ones((8, 2, 4), jnp.float32), jnp.ones((4, 4), jnp.float32)).jaxpr
    assert named_saves(merged, 0.5) == {"unflattened": (8 * 2 * 4 * 4 // 2, 8 * 2 * 4)}

    # A product broadcasting a scale of a row a batch row (`[8, 1, 1]`) over the rows' values (`[8, 4, 2]`),
    # or over a fill alike along its rows (a bias broadcast to their shape), leads with the rows, as a stack
    # of row values along another axis does; over a value the rows do not lead, as long (a state's), it
    # leads with nothing, that value's leading extent a finer split leaves as it is.
    def scaled(x, y, state):
        rows, values = rows_of(x), rows_of(y)
        bias = jnp.broadcast_to(jnp.arange(8.0).reshape(1, 4, 2), (8, 4, 2))
        return (ad_checkpoint.checkpoint_name(jax.lax.mul(values, rows), "scaled").sum()
                + ad_checkpoint.checkpoint_name(jax.lax.mul(bias, rows), "biased").sum()
                + ad_checkpoint.checkpoint_name(jax.lax.mul(state, rows), "pinned").sum()
                + ad_checkpoint.checkpoint_name(jax.lax.stack([rows, rows + 1.0], axis=3),
                                                "stacked").sum())

    shaped = jnp.ones((8, 4, 2), jnp.float32)
    traced = jax.make_jaxpr(scaled)(jnp.ones((8, 1, 1), jnp.float32), shaped, shaped).jaxpr
    scaling = named_saves(traced, 0.5)
    assert set(scaling) == {"scaled", "biased", "stacked"}, scaling
    assert scaling["scaled"][0] == scaling["biased"][0] == 8 * 4 * 2 * 4 // 2, scaling
    # At half the rows the product of the rows' values halves; the one beside a fill, whose leading extent
    # may be the rows' or a fixed one alike in a trace, is charged whole.
    halved = named_saves(traced, 0.5, ratio=0.5)
    assert (halved["scaled"][0], halved["biased"][0]) == (8 * 4 * 2 * 4 // 4, 8 * 4 * 2 * 4 // 2), halved

    # A reshape that moves the rows' axis from first before merging leads with them no more: its [8, 8]
    # result is as large at a finer split, the rows its last factor (row 15853).
    def moving(x):
        return ad_checkpoint.checkpoint_name(jax.lax.reshape(rows_of(x), (8, 8), dimensions=(1, 2, 0)),
                                             "moved").sum()

    moved = jax.make_jaxpr(moving)(jnp.ones((8, 4, 2), jnp.float32)).jaxpr
    assert named_saves(moved, 0.5) == {}

    # A placement hands the rows on as they are: a sharding constraint, which a step on an explicit mesh puts
    # on its values (row 21101: a two-device hybrid's every named value passed one, and none was proven).
    one = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)),
                                     jax.sharding.PartitionSpec())
    placed = jax.make_jaxpr(lambda x: ad_checkpoint.checkpoint_name(
        jax.lax.with_sharding_constraint(rows_of(x), one) * 2.0, "placed").sum())(
        jnp.ones((8, 4), jnp.float32)).jaxpr
    assert "sharding_constraint" in {each.primitive.name for each in programs.equations(placed)}, placed
    assert named_saves(placed, 0.5) == {"placed": (8 * 4 * 4 // 2, 8 * 4)}
    # One placement of several values hands each on as its own: the rows' value as the rows', and a bias
    # broadcast along them as a fill, whose sum with the rows' is charged whole at half the rows
    # (`_leans_on_fill`).

    def mixed(x):
        rows, bias = jax.device_put((rows_of(x), jnp.broadcast_to(jnp.arange(4.0), (8, 4))), jax.devices()[0])
        return (ad_checkpoint.checkpoint_name(rows * 2.0, "rows").sum()
                + ad_checkpoint.checkpoint_name(rows + bias, "biased").sum())

    together = jax.make_jaxpr(mixed)(jnp.ones((8, 4), jnp.float32)).jaxpr
    puts = [each for each in programs.equations(together) if each.primitive.name == "device_put"]
    assert [len(each.invars) for each in puts] == [2], puts
    halved = named_saves(together, 0.5, ratio=0.5)
    assert halved == {"rows": (8 * 4 * 4 // 4, 8 * 4), "biased": (8 * 4 * 4 // 2, 8 * 4)}, halved

    # An embedding read by the rows' tokens leads with the rows, as its indices do.
    embedded = jax.make_jaxpr(lambda ids, table: ad_checkpoint.checkpoint_name(table[rows_of(ids)],
                                                                               "embedded").sum())(
        jnp.zeros((8, 2), jnp.int32), jnp.ones((16, 4), jnp.float32)).jaxpr
    assert named_saves(embedded, 0.5) == {"embedded": (8 * 2 * 4 * 4 // 2, 8 * 2 * 4)}

    # Each row's keys sorted along their own axis carry that row's order (an argsort, its indices `lax.sort`'s
    # iota, a fill of the keys' shape): the values gathered by it lead with the rows. A sort along the rows
    # orders them by each other's keys, a fixed extent's mix as long as the rows, and leads with nothing.
    def ordering(keys, x):
        rows = rows_of(x)
        order = jnp.argsort(rows_of(keys), axis=1)
        across = jnp.argsort(rows_of(keys), axis=0)
        return (ad_checkpoint.checkpoint_name(jnp.take_along_axis(rows, order, axis=1), "ordered").sum()
                + ad_checkpoint.checkpoint_name(jnp.take_along_axis(rows, across, axis=0), "across").sum())

    ordered = named_saves(jax.make_jaxpr(ordering)(jnp.ones((8, 4), jnp.float32),
                                                   jnp.ones((8, 4), jnp.float32)).jaxpr, 0.5)
    assert set(ordered) == {"ordered"} and ordered["ordered"][0] == 8 * 4 * 4 // 2, ordered

    # A high-level operation reads as the program it lowers to (`programs.high_expansion`): each row's queries
    # found among its own sorted keys (`jnp.searchsorted` batched over the rows) lead with the rows.
    def searching(keys, queries):
        found = jax.vmap(lambda row, wanted: jnp.searchsorted(row, wanted, side="right", method="sort"))(
            jnp.sort(rows_of(keys), axis=1), rows_of(queries))
        return ad_checkpoint.checkpoint_name(found.astype(jnp.float32), "found").sum()

    searched = jax.make_jaxpr(searching)(jnp.ones((8, 4), jnp.float32), jnp.ones((8, 4), jnp.float32)).jaxpr
    assert "call_hi_primitive" in {equation.primitive.name for equation in programs.equations(searched)}
    assert named_saves(searched, 0.5) == {"found": (8 * 4 * 4 // 2, 8 * 4)}, named_saves(searched, 0.5)


def test_a_names_rows_are_proven_through_a_steps_control_flow():
    """The rows' provenance through a conditional (`branched`: a projection's route a branch chooses), a
    while loop (`looped`: a launch folded once inside one) and a ref a kernel writes in place, each read for
    provenance alone, its names none of the step's, a value led by the rows only beside a fill charged whole
    past a loop or a scan as before it (rows 15751, 15861)."""
    from jax import ad_checkpoint

    from dew.training.keeping import named_saves

    # A carry a loop of unknown trips keeps leading with the rows leads with them past it; one it reads
    # whole into a sum, not.
    def trip(carry):
        return jnp.tanh(carry[0]) + 1.0, carry[1] + carry[0].sum()

    def looping(x):
        kept, summed = jax.lax.while_loop(lambda carry: carry[0].sum() < 4.0, trip,
                                          (rows_of(x), jnp.zeros((8, 4), jnp.float32)))
        return (ad_checkpoint.checkpoint_name(kept, "looped").sum()
                + ad_checkpoint.checkpoint_name(summed, "summed").sum())

    looped = named_saves(jax.make_jaxpr(looping)(jnp.ones((8, 4), jnp.float32)).jaxpr, 0.5)
    assert set(looped) == {"looped"} and looped["looped"][0] == 8 * 4 * 4 // 2, looped

    # A carry led by the rows only beside a fill, as it enters a loop (an argsort's indices beside its count)
    # or as a trip returns it (shifted by a fill), and a scan's carry a step shifts so, are charged whole at
    # half the rows, as before the loop.
    def shifting(carry):
        return carry[0], carry[1] + jnp.broadcast_to(jnp.arange(4.0), (8, 4))

    def leaning(x):
        order = jnp.argsort(rows_of(x), axis=1).astype(jnp.float32)
        carried, shifted = jax.lax.while_loop(lambda carry: carry[0].sum() < 0.0, shifting,
                                              (order, rows_of(x)))
        scanned, _ = jax.lax.scan(lambda carry, _: (shifting((carry, carry))[1], None), rows_of(x), length=2)
        return (ad_checkpoint.checkpoint_name(carried, "carried").sum()
                + ad_checkpoint.checkpoint_name(shifted, "shifted").sum()
                + ad_checkpoint.checkpoint_name(scanned, "scanned").sum())

    whole = named_saves(jax.make_jaxpr(leaning)(jnp.ones((8, 4), jnp.float32)).jaxpr, 0.5, ratio=0.5)
    assert {name: held for name, (held, _) in whole.items()} == dict.fromkeys(
        ("carried", "shifted", "scanned"), 8 * 4 * 4 // 2), whole

    # A product a conditional routes (a projection whose route a branch chooses) leads with the rows where a
    # branch's result does, every branch's result one shape: the other branch's, a fill of it, alike. A value
    # made a ref and frozen again, as a kernel writing it in place leaves it, keeps them too. A conditional
    # each branch of which broadcasts a bias (a platform's choice of how: a broadcast, or a product of a fill
    # of ones, its bits reinterpreted, with it) makes a fill, which the rows' values shifted by it lead with
    # them beside.
    def routing(x, weight, which):
        rows = rows_of(x)
        routed = jax.lax.cond(which, lambda x: x @ weight, lambda x: jnp.zeros((8, 4), jnp.float32), rows)
        # A fill of ones, its bits read and written again as an exact widening reads them.
        bits = jax.lax.bitcast_convert_type(jnp.ones((8, 1), jnp.float32), jnp.int32)
        ones = jax.lax.bitcast_convert_type(bits, jnp.float32)
        bias = jax.lax.cond(which, lambda shift: jnp.broadcast_to(shift, (8, 4)),
                            lambda shift: jax.lax.dot_general(ones, shift[None], (((1,), (0,)), ((), ()))),
                            weight[0])
        return (ad_checkpoint.checkpoint_name(routed, "routed").sum()
                + ad_checkpoint.checkpoint_name(jax.freeze(jax.new_ref(rows @ weight)), "frozen").sum()
                + ad_checkpoint.checkpoint_name(rows + bias, "shifted").sum())

    routes = named_saves(jax.make_jaxpr(routing)(jnp.ones((8, 4), jnp.float32), jnp.ones((4, 4), jnp.float32),
                                                 np.ones((), bool)).jaxpr, 0.5)
    assert routes["routed"][0] == routes["frozen"][0] == routes["shifted"][0] == 8 * 4 * 4 // 2, routes

    # A scan adding to its carry a bias it reads unchanged every step (a constant, a fill of the carry's
    # shape): the sum it names leads with the rows as its carry does, the bias's fill carried in with it
    # (row 15901), and is offered, charged whole beside the fill.
    def biased_scan(x):
        bias = jnp.broadcast_to(jnp.arange(4.0), (8, 4))
        def step(carry, _):
            return ad_checkpoint.checkpoint_name(carry + bias, "biased"), None

        carried, _ = jax.lax.scan(step, rows_of(x), length=2)
        return carried.sum()

    biased = named_saves(jax.make_jaxpr(biased_scan)(jnp.ones((8, 4), jnp.float32)).jaxpr, 0.5, ratio=0.5)
    assert biased["biased"][0] == 2 * (8 * 4 * 4 // 2), biased


def test_a_resumed_kept_save_list_restores_itself_and_climbs_from_its_base():
    """A decoder at the save list a jump kept beside its rung (`minimal` and the attention output) as a
    checkpoint records it: a fresh decoder restored from that record compiles that save list, not the bare
    rung; one that does not fit climbs from its base, which holds less; and a record naming a residual this
    Dew does not know, or recomputing by name beside its saves, leaves the decoder as it is (row 15751's
    review: the record named no rung and the run resumed at none)."""
    from dew.nn.backbones import decoder_recompute
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.residuals import Residual

    base = REMAT_POLICIES["minimal"]
    kept = RematPolicy(save=(*base.save, Residual.ATTENTION_OUTPUT), offload=base.offload)
    decoder = lm(width=16).objective.model.clone(remat=None)
    resumed = decoder_recompute.restored(decoder, remat_record(kept))
    assert resumed.remat == kept, resumed.remat
    # Its base or, where this decoder marks nothing that tells them apart (`more`), the rung above it.
    climbed = decoder_recompute.more(resumed)
    assert climbed is not None and climbed.remat != kept
    assert DECODER_REMAT.index(climbed.remat) >= DECODER_REMAT.index(base), climbed.remat
    record = remat_record(kept)
    assert isinstance(record, dict)
    saves = record["save"]
    assert isinstance(saves, list)
    for unknown in ({**record, "save": [*saves, "a_later_residual"]},
                    {**record, "recompute": [str(Residual.DELTA_MEMORY)]}):
        assert decoder_recompute.restored(decoder, unknown).remat is None, unknown


def test_a_batch_that_does_not_fit_whole_is_split_before_anything_is_recomputed(monkeypatch, caplog):
    """Log each admission as it happens and train the same update at the reduced memory limit."""
    free(monkeypatch, LIMIT)
    baseline = lm(split=1)
    unsplit = trained(baseline)
    whole = LIMIT - baseline.plan["probes"][0]["headroom"]
    halves = needs(monkeypatch, lm(split=2))
    assert halves < whole, (halves, whole)
    free(monkeypatch, (whole + halves) // 2)
    trainer = lm()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="dew.training.planning"):
        state = trained(trainer)
    split = trainer.plan["split"]
    assert split > 1 and trainer.objective.model.remat is None
    # Whatever it compiled whole did not fit, and the split it trains at did.
    probes = trainer.plan["probes"]
    assert not any(probe["fits"] for probe in probes if probe["split"] == 1), probes
    assert any(probe["fits"] for probe in probes if probe["split"] == split), probes
    assert (int(state.step), int(state.microstep), int(state.updates)) == (3, 3 * split, 3)
    for planned_leaf, whole_leaf in zip(jax.tree.leaves(state.variables), jax.tree.leaves(unsplit.variables),
                                        strict=True):
        np.testing.assert_allclose(np.asarray(planned_leaf), np.asarray(whole_leaf), rtol=1e-4, atol=1e-5)
    records = [record for record in caplog.records if record.msg is SEARCHED]
    said = [record.args for record in records]
    assert [(split, verdict.kind) for _, split, _, _, verdict in said] == [
        (probe["split"], "fits" if probe["fits"] else "short") for probe in probes]
    # A miss is a warning, so a run logging at its default level says why each compile it paid was refused.
    assert [record.levelno for record in records] == [
        logging.INFO if probe["fits"] else logging.WARNING for probe in probes]
    for *_, verdict in said:
        if verdict.kind == "short":
            assert verdict.headroom < 0 and verdict.temp is not None and verdict.admitted is not None


def first_probe(monkeypatch, split) -> dict:
    """The first probe of a tiny LM's step read in `split` microbatches, compiled with all of LIMIT free
    (`needs`)."""
    trainer = lm(split=split)
    needs(monkeypatch, trainer)
    return trainer.plan["probes"][0]


def test_argument_shortfalls_rule_out_only_splits_that_exceed_capacity(monkeypatch):
    """A window adds unavoidable bytes: where only the unsplit argument tree fits, each split is ruled out
    once across every rung its search probes."""
    whole, split = first_probe(monkeypatch, 1), first_probe(monkeypatch, 2)
    argument = whole["argument"]
    assert argument < split["argument"]
    capacity = argument + (split["argument"] - argument) // 8
    free_until_placed(monkeypatch, capacity, capacity)
    with pytest.raises(PlanRefused) as refused:
        trained(lm(), steps=0)
    alone = refused.value.alone
    assert alone and 1 not in alone, alone
    splits = [probe.split for probe in refused.value.probes]
    assert all(splits.count(split) == 1 for split in alone), splits
    assert len({json.dumps(probe.rung, sort_keys=True) for probe in refused.value.probes}) > 1, splits


def test_a_state_past_capacity_rules_out_the_whole_batch_alone(monkeypatch):
    """Where even the whole batch's state exceeds capacity, no further compile can help: the search probes
    the unsplit step alone, and rules it out."""
    free(monkeypatch, LIMIT)
    trainer = lm()
    state, _, _ = trainer.place()
    held = sum(np.asarray(leaf).nbytes for leaf in jax.tree.leaves(state.variables))
    monkeypatch.setattr(jax.Device, "memory_stats",
                        lambda device: {"bytes_limit": held // 2, "bytes_in_use": 0})
    with pytest.raises(PlanRefused) as refused:
        trainer.compile(state, BATCH)
    assert 1 in refused.value.alone, refused.value.alone
    assert [probe.split for probe in refused.value.probes] == [1], refused.value.probes


def test_a_temporary_lack_of_free_space_rules_out_no_split(monkeypatch):
    """The allocator can hold the arguments but has only half that space free during planning: no split is
    ruled out alone, and the search probes more than one recomputation."""
    from affine_run import Replaying

    from dew.data.dataset import Loader

    whole = first_probe(monkeypatch, 1)
    argument = whole["argument"]
    capacity = argument + 3 * whole["temp"] // 4
    monkeypatch.setattr(jax.Device, "memory_stats", lambda device: {
        "bytes_limit": capacity, "bytes_in_use": capacity - argument // 2})
    rows = Replaying(lambda position: {"text": np.asarray(BATCH["text"])})
    trainer = lm(split=1)
    try:
        trainer.fit(Loader(lambda partition: rows, None, None, ROWS), steps=1)
        probes = trainer.plan["probes"]
    except PlanRefused as refused:
        assert not refused.alone, refused.alone
        probes = [probe.record() for probe in refused.probes]
    assert len({json.dumps(probe["remat"], default=str) for probe in probes}) > 1, probes


def a_recorded_plan_settles_its_kernel_launches_without_lowering_the_step_for_them():
    """A step's lowering records its kernel launches as it traces them (`tune`), with its plan,
    so each run lowers its step once: the first again only where settling the launches changed
    a config its trace read, and a later run, which settles them from the record first, never."""
    lowered = []

    def lowering(event, seconds, *, fun_name=None, **_):
        if event == "/jax/core/compile/jaxpr_to_mlir_module_duration" and fun_name == "jit(step)":
            lowered.append(seconds)

    counts = []
    settled = _cache.KERNEL_TUNES.get_global()
    jax.monitoring.register_event_duration_secs_listener(lowering)
    try:
        for _ in range(2):
            trained(lm(), steps=0)
            counts.append(len(lowered))
            lowered.clear()
            changed, settled = _cache.KERNEL_TUNES.get_global() != settled, _cache.KERNEL_TUNES.get_global()
            assert counts[-1] == 1 + changed
    finally:
        jax.monitoring.unregister_event_duration_listener(lowering)
    assert counts[1] == 1


@contextlib.contextmanager
def autopgle(runs: int) -> Iterator[None]:
    """JAX's AutoPGLE on for the block, profiling a program's first `runs` runs before compiling it
    again guided by them (`jax_enable_pgle`, `jax_pgle_profiling_runs`)."""
    before = jax.config.jax_enable_pgle, jax.config.jax_pgle_profiling_runs
    jax.config.update("jax_enable_pgle", val=True)
    jax.config.update("jax_pgle_profiling_runs", val=runs)
    try:
        yield
    finally:
        jax.config.update("jax_enable_pgle", val=before[0])
        jax.config.update("jax_pgle_profiling_runs", val=before[1])


@dataclasses.dataclass
class Handed(Trials):
    """Trials that profile the plan admitted, keep a weak reference to the executable it was admitted with
    (`unguided`) and the executables the backend holds then, it among them, those it held `before` aside
    (`live`, by module), and hand back `profile` where given in place of the profile they measured."""
    profile: bytes | None = None
    unguided: weakref.ref | None = None
    live: collections.Counter | None = None
    before: list | None = None

    def profiled(self, step, planned, mesh, runs):
        measured = super().profiled(step, planned, mesh, runs)
        self.unguided = weakref.ref(planned.executable)
        self.live = live_executables(since=self.before)
        return measured if self.profile is None else self.profile


def held_executables() -> list:
    """The executables the backend holds once the garbage they are part of is collected."""
    gc.collect()
    return list(get_backend().live_executables())


def live_executables(since: list | None = None) -> collections.Counter:
    """The executables the backend holds once the garbage they are part of is collected, by their module's
    name, those it held `since` (`held_executables`) aside: two counts' difference names what one holds
    the other does not."""
    held = {id(executable) for executable in since or ()}
    return collections.Counter(executable.hlo_modules()[0].name for executable in held_executables()
                               if id(executable) not in held)


COST = b"\x0a\x0c\x0a\x01x\x11" + struct.pack("<d", 1.0)
"""A profile of one instruction, `x`, at a microsecond, as XLA's ProfiledInstructionsProto writes it: what
an NVIDIA GPU's profile holds, which a CPU's compile takes and does not read."""


def stepped(trainer, steps: int = 3, trials: Callable[[TrainState], Trials] | None = None, *, batch=BATCH):
    """Compile the placed state, then advance the trial's state when the compile ran a trial."""
    state, _, _ = trainer.place()
    held = None if trials is None else trials(state)
    if held is not None:
        gc.collect()  # Drop earlier programs before the trial measures live executables.
    step = trainer.compile(state, batch, held)
    state = state if held is None else held.state
    for _ in range(steps):
        state, *_ = step(state, batch)
    return state, held


@pytest.mark.parametrize("split", [1, 2], ids=["whole-batch", "two-microbatches"])
def test_a_step_compiled_ahead_is_profiled_on_a_trial_under_autopgle(tmp_path, split):
    """Under JAX's AutoPGLE the step a plan compiles ahead of its run, which no jit call profiles, runs as
    many times as AutoPGLE profiles, each over the step's microbatches, on a trial: a copy of the state
    beside it, where its compile is given no trials, which the caller then steps as a run without
    AutoPGLE does; and under `fit`, whose admission keeps its first fitting plan
    and profiles it all the same. XLA's profile of a CPU holds nothing, so each plan keeps the executable
    it admitted and steps as the run without AutoPGLE does, bit for bit; a GPU's holds its program's
    timings, some bytes whose count is the profile's own (89 and 278 on an H100, row 4990), and its run
    steps through the program the profile guides, another program."""
    unguided, _ = stepped(lm(split=split))
    with autopgle(2):
        trainer, fitted = lm(split=split), windowed(tmp_path, split)
        guided, _ = stepped(trainer)
        fitted.fit(windows(token_files(tmp_path)), steps=1, checkpoint_every=None)
    profiles = [trainer.plan["pgle"], fitted.plan["pgle"]]
    assert [profile["runs"] for profile in profiles] == [2, 2], profiles
    assert int(guided.step) == 3
    if jax.default_backend() != "cpu":
        assert all(profile["bytes"] for profile in profiles), profiles
        return
    assert [profile["bytes"] for profile in profiles] == [0, 0], profiles
    for guided_leaf, unguided_leaf in zip(jax.tree.leaves(guided.variables),
                                          jax.tree.leaves(unguided.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(guided_leaf), np.asarray(unguided_leaf))


def test_a_waiting_window_reports_in_a_run_that_cannot_create_a_process(tmp_path):
    """A window that waits (`ProfileWindow.wait`) converts its capture's reports in the run's own process as
    it stops: a fit in a program its sandbox forbids to create processes (the live site's guest policy, a
    seccomp filter on fork and clone, `site/live/container/guest_limits.py`) finishes with its window's
    reports written, where an exporter's process of its own could not start. The guest holds a uid of its
    own, as each of the site's kernels does (`site/live/container/gateway_manager.py`), here a user
    namespace's, so the policy's 256 threads are its own, beside another process of the test's uid holding
    300 threads, as a host's neighbouring runs do (row 4869: sharing their uid, its threads failed to start,
    pthread_create's EAGAIN, and the run aborted). On a host whose kernel gives it no such namespace, it
    shares the test's uid and keeps the host's thread cap, the policy's filter and other limits held."""
    pytest.importorskip("xprof.convert.raw_to_tool_data", reason="optional profile extra")
    import os
    import subprocess
    import sys
    from pathlib import Path

    import dew

    root = Path(dew.__file__).resolve().parents[2]
    # A uid of its own, mapped to the test's, so the threads the policy counts are this guest's alone.
    own_uid = ("uid = os.getuid()\n"
               "os.unshare(os.CLONE_NEWUSER)\n"
               "with open('/proc/self/uid_map', 'w') as handle:\n"
               "    handle.write(f'{uid} {uid} 1\\n')\n")
    source = str(root / "src")
    path = os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])])
    # A neighbour of the test's uid holding 300 threads, past the policy's 256 for a uid.
    neighbour = subprocess.Popen([sys.executable, "-c", "import threading, time, sys\n"
                                  "for _ in range(300): threading.Thread(target=time.sleep, args=(600,), "
                                  "daemon=True).start()\nprint(flush=True)\ntime.sleep(600)"],
                                 stdout=subprocess.PIPE, text=True)
    try:
        neighbour.stdout.readline()
        # A kernel may refuse an unprivileged process its user namespace (Ubuntu 24.04's AppArmor restriction,
        # GitHub's runners) or count RLIMIT_NPROC by uid across them (gVisor): the guest's uid is its own
        # where a process that takes one as the guest does starts a thread under the policy's cap beside the
        # neighbour.
        isolated = subprocess.run([sys.executable, "-c", "import os, resource, threading\n" + own_uid
                                   + "resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))\n"
                                   "t = threading.Thread(target=lambda: None); t.start(); t.join()\n"],
                                  capture_output=True).returncode == 0
        if not isolated:
            neighbour.kill()
            neighbour.wait()
        # Sharing the test's uid, the guest would have its 256 threads counted with every other thread of the
        # uid, this host's other runs' among them (row 4869): it keeps the host's cap.
        capped = "" if isolated else ("limits.PROFILES['train']['processes'] = "
                                      "resource.getrlimit(resource.RLIMIT_NPROC)[1]\n")
        script = f"""
import importlib.util, os, resource, sys
sys.path.insert(0, {str(root / "tests")!r})
{own_uid if isolated else ""}import jax, jax.numpy as jnp, numpy as np, optax
from affine_run import Replaying
from dew.data.dataset import Loader
from dew.distributed.placement import MeshSpec
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.training import ProfileWindow, Trainer, TrainerAdvanced
spec = importlib.util.spec_from_file_location("guest_limits",
                                              {str(root / "site/live/container/guest_limits.py")!r})
limits = importlib.util.module_from_spec(spec)
spec.loader.exec_module(limits)
{capped}limits.install("train")
model = CausalTransformer(vocab_size=64, emb_features=16, num_layers=1, num_heads=2, mlp_features=32,
                          max_seq_len={SEQ})
trainer = Trainer(LMObjective(model, seq_len={SEQ}), optax.sgd(1e-2), key=jax.random.key(0),
                  advanced=TrainerAdvanced(profile=ProfileWindow({str(tmp_path / "trace")!r}, steps=2,
                                                         warmup=0, wait=True)))
trainer.device_mesh = MeshSpec().build(jax.devices()[:1])
text = np.asarray((np.arange({ROWS} * {SEQ + 1}).reshape({ROWS}, {SEQ + 1}) * 7) % 64, np.int32)
rows = Replaying(lambda position: dict(text=text))
trainer.fit(Loader(lambda partition: rows, None, None, {ROWS}), steps=3)
"""
        subprocess.run([sys.executable, "-"], input=script, text=True, check=True,
                       env={**os.environ, "PYTHONPATH": path})
    finally:
        if neighbour.poll() is None:
            neighbour.kill()
            neighbour.wait()
    (capture,) = (tmp_path / "trace").glob("capture-*")
    record = json.loads((capture / "manifest.json").read_text())
    assert record["capture_status"] == record["export_status"] == "completed"
    assert any(report["status"] == "completed" for report in record["reports"])


def test_a_borrowed_compile_under_autopgle_profiles_beside_the_state_only_where_the_devices_hold_both(
        monkeypatch):
    """Under AutoPGLE a compile given no trials profiles its step on a copy of the state beside the
    caller's, which it never steps. With room for the step and its state alone, it is refused before it
    copies anything, where trials that own the state (`fit`'s), which step it and restore it, profile at
    that room; with room for the copy too, it profiles and leaves the devices holding the caller's state
    alone, the copy freed. Both profile the step alike: no profile on a backend XLA profiles none of
    (CPU), one on a GPU (89 bytes on an H100, its timings' encoding varying)."""
    need = needs(monkeypatch, lm())
    state, _, _ = lm().place()
    copy = placed_bytes(apart(state)[0])

    def copies(state) -> int:
        """The arrays the backend holds shaped as the state's widest moving leaf, its own among them, the
        garbage an earlier test left collected first."""
        gc.collect()
        widest = max(jax.tree.leaves(apart(state)[0]), key=lambda leaf: leaf.size)
        return sum(live.shape == widest.shape and live.dtype == widest.dtype and not live.is_deleted()
                   for live in jax.live_arrays())

    free(monkeypatch, need + copy // 2)
    with autopgle(2):
        refused = lm()
        state, _, _ = refused.place()
        held = copies(state)
        with pytest.raises(RuntimeError):
            refused.compile(state, BATCH)
        assert copies(state) == held
        owned = lm()
        stepped(owned, trials=functools.partial(Trials, batch=BATCH))
        assert owned.plan["pgle"]["runs"] == 2
        free(monkeypatch, need + 2 * copy)
        borrowed = lm()
        state, _, _ = borrowed.place()
        held = copies(state)
        borrowed.compile(state, BATCH)
        profiled = borrowed.plan["pgle"]
        assert profiled["runs"] == 2 and bool(profiled["bytes"]) == bool(owned.plan["pgle"]["bytes"])
        assert copies(state) == held and not any(leaf.is_deleted() for leaf in jax.tree.leaves(state))

    # The profiler can run a separate commit. A sampled program of the same size is irrelevant.
    class Stepped(Exception):
        pass

    def step(state, batch):
        raise Stepped

    free(monkeypatch, LIMIT)
    planned, mesh = borrowed._compiled.planned, borrowed.device_mesh
    need = LIMIT - step_fits(planned.executable, mesh, planned.candidate.held)[1]
    wide = Companion(None, jax.jit(lambda: jnp.ones((4096, 4096), jnp.float32)).lower().compile())
    free(monkeypatch, need + placed_bytes(apart(state)[0]))
    for program, outcome in (("commit", RuntimeError), ("sampled", Stepped)):
        trial = dataclasses.replace(planned, **{program: wide})
        with pytest.raises(outcome):
            Trials(state, BATCH, owned=False).profiled(step, trial, mesh, 2)


def regression_steps(x, *, pgle: bool):
    """The losses of four steps of SGD on `Regression` over `x`'s rows, eight a step, and its weights
    after them, the step compiled ahead and, with `pgle`, guided by a profile of its first runs."""
    trainer = one_device(Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0)))
    rows = [{"x": x[start:start + 8], "y": 2 * x[start:start + 8, :2]} for start in range(0, len(x), 8)]
    with autopgle(2) if pgle else contextlib.nullcontext():
        state, _, _ = trainer.place()
        trials = Trials(state, rows[0])
        step = trainer.compile(state, rows[0], trials)
    state, losses = trials.state, []
    for batch in rows:
        state, loss, *_ = step(state, batch)
        losses.append(loss)
    return {"loss": jnp.stack(losses), "params": state.variables["params"]}


def regression_truth() -> Callable:
    """`regression_steps`' run in float64, a function of its rows: from the weights its trainer draws, held
    in float64 here, each step's affine map, squared error and SGD step at 0.1 over its eight rows computed
    in float64 (check 1's truth, which the gate traces and compiles)."""
    trainer = one_device(Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0)))
    state, _, _ = trainer.place()
    start = float64_held(state.variables["params"])

    def loss(params, rows):
        return jnp.mean((Affine().apply({"params": params}, rows) - 2 * rows[:, :2]) ** 2)

    def truth(x):
        params, losses = start, []
        for begin in range(0, x.shape[0], 8):
            value, gradient = jax.value_and_grad(loss)(params, x[begin:begin + 8])
            params = jax.tree.map(lambda param, step: param - 0.1 * step, params, gradient)
            losses.append(value)
        return {"loss": jnp.stack(losses), "params": params}
    return truth


def regression_rows(seed: int) -> tuple[np.ndarray]:
    """Four steps' rows of one draw: 32 rows of FEATURES coordinates from a unit normal."""
    return (np.random.default_rng(seed).normal(size=(32, FEATURES)).astype(np.float32),)


GUIDED_SEEDS = 256
"""Check 1's declared draws of a step guided by its profile against the unguided step (`seeds_for`, paired
with the guided step as Dew's arm): 256 where the profile is a GPU's own timing (an emulated H100 pair whose
CUPTI times its launches), whose guided schedule differs from the unguided one, the first layer's bias
gradient's ratio then resolving past PARITY at 8 draws ([0.709, 1.505] over 40); 8 on a GH200, whose guided
and unguided steps compiled alike. A GPU tier's prepare compiles a declared site's truths, and refuses a
sizing at its run (rows 7988, 8293)."""


def a_step_guided_by_its_profile_is_the_step_the_run_takes_and_trains_as_exactly():
    """On an NVIDIA GPU the profile of the admitted step's runs holds its instructions' times, its
    program compiles again guided by it, and the run steps the guided executable alone: the one the plan
    was admitted with is freed, the backend holding one step and no executable it did not hold with it
    alive, as it would where the handoff is discarded; the programs the search passed over are freed since
    (row 12131). The guided steps' losses and weights are as exact as the unguided
    step's (check 1)."""
    # The executables the process held before this run: a flow's earlier cells' steps, which JAX's lowering
    # cache may keep in one process, are none of this trainer's (row 13284).
    before = held_executables()
    with autopgle(2):
        trainer = lm()
        _, trials = stepped(trainer, trials=functools.partial(Handed, batch=BATCH, before=before))
    assert trainer.plan["pgle"]["runs"] == 2 and trainer.plan["pgle"]["bytes"] > 0
    assert trials.unguided is not None and trials.unguided() is None
    live = live_executables(since=before)
    # The guided step the run's one: the plan's own freed beside it, and every program its search passed
    # over too (row 12131), none held that was not held at its handoff.
    assert live["jit_step"] == 1 and not live - trials.live, (live, trials.live)
    guided = as_given(functools.partial(regression_steps, pgle=True))
    unguided = as_given(functools.partial(regression_steps, pgle=False))
    label, truth = "a step guided by its profile", regression_truth()
    assert_as_exact(guided, unguided, regression_rows, label, truth_fn=truth, seeds=GUIDED_SEEDS)


def token_files(directory):
    """A token corpus written once, so a resume reads the files its checkpoint names: the same
    tokens to train and to validate on."""
    tokens = (np.arange(97, dtype=np.uint16) * 7) % 32
    return write_token_corpus(directory / "tokens", tokens, tokens, vocab_size=32)


def windows(corpus, *, seq_len: int = 4):
    """Windows of `seq_len` tokens a token apart in a run's order, in batches of eight, validating on the
    first 32 windows a window apart."""
    train = TokenFiles(corpus.train).shuffle(7).repeat().pipe(presets.token_windows, seq_len=seq_len,
                                                               stride=1, batch=8)
    held = TokenFiles(corpus.val).pipe(presets.token_windows, seq_len=seq_len, batch=8, records=32)
    return compile(train, validation=held, read="memory", seed=7,
                   loading=Loading(workers=0, threads=1, read_buffer=1))


class _TemplatedHead(LMObjective):
    """An LM whose whole head's tiled gradients take the template, as a GPU's plain bf16 head's do
    (`chunked.templated_heads`), which no CPU's selector takes."""

    def tiles_first(self, templated: Callable[[], bool]) -> bool:
        return super().tiles_first(lambda: True)


@pytest.mark.parametrize(("objective", "tiled", "ahead"), [
    (_TemplatedHead, True, None), (functools.partial(_TemplatedHead, head_tile="whole"), False, None),
    (LMObjective, False, None), (LMObjective, True, jnp.bfloat16), (LMObjective, False, jnp.float32)],
    ids=["templated", "named whole", "untemplated", "bf16 ahead", "fp32 ahead"])
def test_a_cold_plan_starts_a_head_at_its_tile_where_its_tiled_gradients_take_the_template(objective, tiled,
                                                                                           ahead):
    """A cold fit search reads its start's loss trace, and where the head that start scores whole would
    take the template's gradients tiled (`memory.tiled_start`: the objective's say, `Objective.tiles_first`,
    of what that trace noted), its first compile is the head at its tile, never its whole logits (row
    16822), and no step it lowers scores the head whole (row 16062: it lowered the whole head's step to read
    it, then let it go); a head its run named whole stays whole, and one whose tiled gradients take no
    template (a CPU's) starts whole. A search compiled ahead for a GPU, whose forecast lowers its start first
    (`FitSearch.prospective`), starts there alike: a bf16 model's plain head, whose tiled gradients the GPU's
    own selector puts on the template (`linear_ce.takes_head_gradients`), at its tile, an fp32 one's whole.
    Each step it lowers is a probe's: none lowered to be let go."""
    from dew.objectives.lm import chunked
    from dew.telemetry.compiles import Ledger

    steps = Ledger("step")
    if ahead is not None:
        from token_support import token_rows

        from dew.nn.kernels.generation import compile_only_gpus
        from dew.training.ahead import compile_ahead

        model = CausalTransformer(vocab_size=128, emb_features=64, num_layers=1, num_heads=2,
                                  mlp_features=128, max_seq_len=SEQ, dtype=ahead)
        trainer = Trainer(objective(model, seq_len=SEQ), optax.sgd(1e-2), key=jax.random.key(0),
                          mesh=MeshSpec().build(compile_only_gpus("sm90", 1, 2**36)))
        # At the precision a run's products take by default, a bf16 head's its own (the suite runs at the
        # highest, whose head product reads fp32 and takes no template).
        with steps, jax.default_matmul_precision("default"):
            compile_ahead(trainer, token_rows(128, 2, SEQ + 1))
    else:
        trainer = lm(objective=objective)
        with steps:
            stepped(trainer, steps=1)
    heads = [probe["head_tile"] for probe in trainer.plan["probes"]]
    assert heads[0] == (list(chunked.chunked_tile()) if tiled else None), heads
    lowered = [program.where for program in steps.programs if program.kind == "lowered"]
    assert len(lowered) == len(heads), (lowered, heads)


def windowed(directory, split, remat=None, objective=LMObjective, accumulation=1, *,
             seq_len: int = 4, num_layers: int = 2):
    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=num_layers, num_heads=1,
                              mlp_features=16, max_seq_len=max(8, seq_len), remat=remat)
    return one_device(Trainer(objective(model, seq_len=seq_len), optax.adam(1e-2), key=jax.random.key(0),
                              accumulation=accumulation, split=split,
                              advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)),
                              checkpoints=Checkpoints(str(directory / "run"))))


def asked(trainer) -> list[tuple[int, str | None, bool]]:
    """The compiles a plan's search made, as (split, remat, fits)."""
    return [(probe["split"], probe["remat"], probe["fits"]) for probe in trainer.plan["probes"]]


def assert_searched(trainer, chosen):
    """`trainer`'s plan, a search that settled on `chosen` (split, remat): the batch whole asked first, no
    compile asked twice (a split at a rung, its head and options), and no split asked at the plan's rung
    below the plan's but missed. Which splits are asked follows the memory each compile that missed read,
    which differs between devices: ascending from each miss to the first its figures leave room at
    (`after`)."""
    probes = trainer.plan["probes"]
    keys = [tuple(probe[name] for name in ("split", "remat", "head_tile", "head_fused", "xla_defaults",
                                            "narrow")) for probe in probes]
    assert keys[0][:2] == (1, None) and not probes[0]["fits"]
    assert len(set(keys)) == len(keys), keys
    assert (trainer.plan["split"], trainer.plan["remat"]) == chosen
    fitted = next(key for key, probe in zip(keys, probes, strict=True)
                  if probe["fits"] and key[:2] == chosen)
    assert not any(probe["fits"] for key, probe in zip(keys, probes, strict=True)
                   if key[1:] == fitted[1:] and key[0] < chosen[0])


DELTA = {"mixer": mixers.build("gated_delta_net", linear_num_key_heads=2, linear_num_value_heads=2,
                               linear_key_head_dim=8, linear_value_head_dim=8)}
"""A decoder of one gated delta net layer, whose ladder's first rung above none is 'all_but_delta_memory'."""

HALVED = {"seq": 256, "width": 64, "layers": 2, **DELTA}
"""A decoder of two gated delta net layers over 256 tokens, the delta rule's memory a share of the step
that that rung saves: at four microbatches of 32 rows the rung needs 3.4 to 3.7 MB less than no
recomputation on an A100 and an H100, where the one-layer, sixteen-token decoder's needs 512 bytes more
(row 3341's GPU cell)."""
HALVED_BATCH = {"text": jnp.asarray((np.arange(ROWS * 257).reshape(ROWS, 257) * 7) % 64, jnp.int32)}


def a_step_that_fails_on_its_first_run_states_the_room_outside_xla_s_pool():
    """A newly compiled step whose first run fails on its devices is raised as the step's, from the
    devices' own error, which its message states, so a reader of the message alone tells an out-of-memory
    from any other failure, with the record of the check that said it fits and what each device holds now,
    each GPU's bytes free outside XLA's pool among it: a collective's communicators (NCCL) take their
    buffers there, beside cuBLAS's workspaces and the kernels loaded (row 2901). A first run that
    succeeds tells each GPU's free bytes there at the check and after it. Run on a GPU by its tier
    (tests/test_gpu_training.py), where the room outside XLA's pool is a GPU's own."""
    class Refused:
        """A step's loss whose run the devices refused, as a GPU reports it once it is awaited."""

        def block_until_ready(self):
            raise jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: the devices refused the step")

    mesh = MeshSpec().build(jax.devices()[:1])
    devices = local_devices(mesh)
    gpus = [device.id for device in devices if device.platform == "gpu"]
    compiled = jax.jit(lambda value: value * 2).lower(jnp.float32(0)).compile()
    record = memory_record(compiled, devices, 0, fits=True)
    assert [device["id"] for device in record["devices"] if device["outside"] is not None] == gpus
    loss = compiled(jnp.float32(1))
    observed = first_run(loss, 0, record, mesh)
    assert observed["checked"] == {device["id"]: device["outside"] for device in record["devices"]
                                   if device["outside"] is not None}
    assert list(observed["now"]) == gpus and all(free >= 0 for free in observed["now"].values())
    with pytest.raises(FirstRunFailed) as raised:
        first_run(Refused(), 0, record, mesh)
    assert isinstance(raised.value.__cause__, jax.errors.JaxRuntimeError)
    assert str(raised.value.__cause__) in str(raised.value)
    assert raised.value.fitted == record
    assert [(device["id"], device["outside"] is not None) for device in raised.value.now] == [
        (device.id, device.id in gpus) for device in devices]


def a_step_under_its_room_without_recomputation_plans_a_step_that_fits_there(monkeypatch):
    """With room for four microbatches when the delta rule recomputes its memory, less than four need
    without recomputation (the premise, checked first), the plan the walk derives fits that room by its own
    compile's figures (its probe's headroom), keeps the walk's contract (`assert_searched`: the batch whole
    asked first, no compile asked twice, none skipped at its rung below it that fit), and steps. Which plan
    is the device's to derive: a CPU's XLA fits no finer split
    without recomputation, and plans four microbatches at 'all_but_delta_memory'; a GH200's fits a finer
    one at none (row 6720). The delta rule runs its port (`port_support.row_names_port`), whatever
    the generation's row names: the rung recomputes the memory the port names (`checkpoint_name`), and the
    portable route, an A10's, names none. What a split or the rung computes is check 1's at their own sites
    (test_memory_composition's recomputed delta memory, test_algebra_carry's split sums)."""
    rung = "all_but_delta_memory"
    with row_names_port("gated_delta_rule", "fla"):
        def measured(**fields) -> int:
            trainer = lm(split=4, **HALVED, **fields)
            return needs(monkeypatch, trainer, lambda: trained(trainer, steps=0, batch=HALVED_BATCH))

        room = measured(remat=rung)
        assert room < measured(), "the rung saves memory at four microbatches"
        free(monkeypatch, room)
        trainer = lm(**HALVED)
        state = trained(trainer, steps=1, batch=HALVED_BATCH)
    plan = trainer.plan
    chosen = (plan["split"], plan["remat"])
    own = [probe for probe in plan["probes"] if probe["fits"] and (probe["split"], probe["remat"]) == chosen]
    assert own and all(probe["headroom"] >= 0 for probe in own), (room, plan["probes"])
    assert_searched(trainer, chosen)
    assert int(state.step) == 1


LONG = 64
"""Rows of 64 tokens: a four-layer decoder's activations, which recomputation frees, outweigh its state."""
LONG_BATCH = {"text": jnp.asarray((np.arange(ROWS * (LONG + 1)).reshape(ROWS, LONG + 1) * 7) % 64, jnp.int32)}


@dataclasses.dataclass(frozen=True)
class Displayed:
    """A module configuration whose display is its instance's own, as a custom repr may make it."""

    width: int
    held: object = None

    def __repr__(self) -> str:
        return f"Displayed at {id(self):#x}"


def test_a_rung_key_states_its_modules_configuration_not_their_display():
    """Equal settings share a record. A changed value, precision or forced route must search separately."""
    from dew.nn.kernels.generation import assumed, chosen, run_precision
    from dew.nn.kernels.targets import TARGETS
    from dew.nn.numerics import MXFP8, NVFP4, Numerics
    from dew.training.rungs import rung_key

    trainer = lm()
    state, _, _ = trainer.place()

    def key(module):
        return rung_key([module], (state, BATCH), [1, 2], trainer.device_mesh, settings=trainer._settings())

    baseline = key(Displayed(4))
    with run_precision(Numerics(MXFP8.dtypes)):
        assert baseline == key(Displayed(4)) != key(Displayed(8))
    programs = [baseline]
    for setting in (run_precision(MXFP8), run_precision(NVFP4), chosen(narrow_copies="off")):
        with setting:
            programs.append(key(Displayed(4)))
    assert len({entry["program"] for entry in programs if entry is not None}) == len(programs)
    with jax.default_matmul_precision("highest"):
        higher = key(Displayed(4))
    with run_precision(Numerics(matmul="float32")):
        assert higher is not None and key(Displayed(4)) == higher
    with jax.default_matmul_precision("default"):
        assert key(Displayed(4)) != higher
    zeros, ones = (key(Displayed(4, held=values)) for values in (jnp.zeros(2), jnp.ones(2)))
    assert zeros is not None and zeros == key(Displayed(4, held=jnp.zeros(2))) != ones
    first, second = (key(Displayed(4, held=jax.random.key(seed))) for seed in (0, 1))
    assert first is not None and first == key(Displayed(4, held=jax.random.key(0))) != second

    h100_full = TARGETS["sm90"]
    h100_114 = h100_full.replace(multiprocessors=114)
    with assumed(h100_full):
        key_full = key(Displayed(4))
    with assumed(h100_114):
        key_114 = key(Displayed(4))
    assert key_full is not None and key_114 is not None and key_full["program"] != key_114["program"]
    key_ex_none = rung_key([Displayed(4)], (state, BATCH), [1, 2], trainer.device_mesh,
                           settings=trainer._settings(), examples=None)
    key_ex_100 = rung_key([Displayed(4)], (state, BATCH), [1, 2], trainer.device_mesh,
                          settings=trainer._settings(), examples=100)
    key_ex_200 = rung_key([Displayed(4)], (state, BATCH), [1, 2], trainer.device_mesh,
                          settings=trainer._settings(), examples=200)
    assert (key_ex_none is not None and key_ex_100 is not None and key_ex_200 is not None
            and len({key_ex_none["program"], key_ex_100["program"], key_ex_200["program"]}) == 3)

    # `rime-canon` ConfigKey refuses non-portable unordered cyclic ties and rung record keys preserve
    # XLA flag token boundaries (`--a` + `--b` != `--a --b`).
    import rime

    from dew import _stated

    assert _stated.config_key("dew.test.cfg", {"a": 1, "b": 2}, "cfg") == _stated.config_key(
        "dew.test.cfg", {"b": 2, "a": 1}, "cfg"
    )
    val_a: list[object] = []
    val_a.append(["a", val_a])
    val_b: list[object] = []
    val_b.append(["b", val_b])
    with pytest.raises(ValueError):
        _stated.config_key("dew.test.cfg", {float("nan"): val_a, float("nan"): val_b}, "cfg")
    assert rime.derive_rung_record_key(
        str(key_full["program"]), ["H100"], ["--a", "--b"]
    ) != rime.derive_rung_record_key(str(key_full["program"]), ["H100"], ["--a --b"])


HELD_KEY = """
import json
from test_plan import BATCH, lm
from dew.data.text import ByteTokenizer
from dew.objectives.lm import LMObjective
from dew.objectives.lm.objective import Samples
from dew.training.rungs import rung_key
samples = Samples(prompt=[1, 2], max_new_tokens=2, decode=ByteTokenizer().decode)
trainer = lm(objective=lambda model, seq_len: LMObjective(model, seq_len=seq_len, samples=samples))
state, _, _ = trainer.place()
print(json.dumps(rung_key(trainer.objective.program_key(), (state, BATCH), [1, 2], trainer.device_mesh,
                          settings=trainer._settings())))
"""


def test_a_rung_key_reads_the_code_its_steps_callables_run_not_every_file(tmp_path):
    """A callback keys on its reachable code. Unrelated source edits leave the record usable."""
    import shutil
    from pathlib import Path

    from process_support import REPO_ROOT, fresh

    tree = tmp_path / "src"
    for name in ("dew", "_dew_torch"):
        shutil.copytree(REPO_ROOT / "src" / name, tree / name, ignore=shutil.ignore_patterns("__pycache__"))
    spare = tree / "dew" / "_spare.py"
    spare.write_text("")

    def keyed(edited: Path | None = None):
        if edited is not None:
            edited.write_text(edited.read_text() + "\n# edited\n")
        return fresh(HELD_KEY, source=tree, platforms="cpu", cache_dir=tmp_path / "xla",
                     variables={"XDG_CACHE_HOME": str(tmp_path), "PYTHONHASHSEED": "17" if edited else "31"})

    before = keyed()
    assert before is not None
    assert keyed(spare) == before
    assert keyed(tree / "dew" / "data" / "text.py") != before


def shifted_once(batch):
    """Shift each token one place inside the compiled step."""
    return {**batch, "text": (batch["text"] + 1) % 64}


def shifted_twice(batch):
    """`shifted_once`, two places on."""
    return {**batch, "text": (batch["text"] + 2) % 64}


def test_two_runs_of_one_batch_shape_under_two_device_steps_keep_two_rung_records(monkeypatch, tmp_path):
    """Separate two device transforms over the same input layout, then reuse the first record. A record its
    path holds for another key (a stale or copied file) is a miss: the fit decides its rung again and keeps
    it, never refused. Clocked runs with distinct `examples` bounds also produce distinct rung records,
    pre-trace digests, and reject cross-bound AOT admission; `AheadOfTime.artifact_key` distinguishes mesh
    axis order, build compatibility, and startup bundles."""
    from affine_run import Replaying

    from dew.data.dataset import Loader
    from dew.nn.kernels.generation import gpu_target
    from dew.training.ahead import AheadOfTime, BuildTarget, Executable, pretrace_key_for

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    rows = Replaying(lambda position: {"text": np.asarray(BATCH["text"])})
    for step in (shifted_once, shifted_twice, shifted_once):
        lm().fit(Loader(lambda partition: rows, None, None, ROWS, device=(step,)), steps=1)
    records = sorted(tmp_path.glob("*.json"))
    assert len(records) == 2
    kept = [json.loads(path.read_text()) for path in records]
    records[0].write_text(json.dumps({**kept[0], "key": {"another": "step"}}))
    for step in (shifted_once, shifted_twice):
        lm().fit(Loader(lambda partition: rows, None, None, ROWS, device=(step,)), steps=1)
    assert [json.loads(path.read_text())["key"] for path in records] == [held["key"] for held in kept]

    # Production clocked runs with identical batch shape but distinct `examples` bounds keep distinct rung
    # records and pre-trace digests so an AOT artifact from one bound hits for the same bound and rejects
    # another bound.
    from dew.data import Memory
    from dew.data.pipeline import Pipeline

    clocked_dir = tmp_path / "clocked"
    clocked_dir.mkdir()
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(clocked_dir))
    docs = [{"text": np.asarray(BATCH["text"][i % ROWS])} for i in range(ROWS * 4)]
    stream = Pipeline(Memory(docs)).read("streamed").batch(ROWS)
    trainers = []
    for bound in (ROWS, ROWS * 2):
        trainer = lm()
        with trainer._compiler.recording_pretrace():
            trainer.fit(stream, examples=bound, log_every=1)
        trainers.append(trainer)
    assert len(list(clocked_dir.glob("*.json"))) == 2
    t1, t2 = trainers
    info1, info2 = t1._compiler._last_pretrace, t2._compiler._last_pretrace
    assert info1 is not None and info2 is not None and info1.digest != info2.digest
    t_base = lm()
    t_base._shape = t1._shape
    with t_base._compiler.recording_pretrace():
        t_base.compile(t_base.place()[0], BATCH)
    base_info = t_base._compiler._last_pretrace
    assert base_info is not None and t_base.executable is not None and t_base._shape.split is not None
    mesh = t_base.device_mesh
    devs = list(mesh.devices.flat)
    target = gpu_target()
    links = t_base._compiler.links(mesh)
    key1 = pretrace_key_for(
        base_info.digest, target=target, devices=devs, mesh_shape=mesh.shape, links=links,
        gathered=base_info.gathered, inspection=base_info.inspection,
        sampled_passes=base_info.sampled_passes, staging_sites=base_info.staging_sites,
        split=t_base._shape.split, rung=base_info.rung, examples=base_info.examples,
    )
    ahead1 = AheadOfTime(
        target.generation, len(devs), dict(mesh.shape), "a" * 64,
        Executable.of(t_base.executable, target=devs),
        flops=t_base.step_flops, argument_bytes=0, output_bytes=0, alias_bytes=0, temp_bytes=0,
        code_bytes=0, links=dict(links), target=target, plan=t_base.plan,
        built=BuildTarget.of(devs), pretrace_key=key1, copies=(),
    )
    with monkeypatch.context() as mp:
        mp.setattr(Executable, "loaded", lambda self, _devices: t_base.executable)
        t_same = lm()
        t_same._compiler.ahead = ahead1
        t_same._shape = t1._shape
        same_state, _, _ = t_same.place()
        assert t_same._compiler.pretrace_admit(
            t_same._stepping(), same_state, BATCH, same_state.variables
        ) is not None
        t_other = lm()
        t_other._compiler.ahead = ahead1
        t_other._shape = t2._shape
        other_state, _, _ = t_other.place()
        assert t_other._compiler.pretrace_admit(
            t_other._stepping(), other_state, BATCH, other_state.variables
        ) is None

    # `AheadOfTime.artifact_key` binds ordered mesh axes, build-target compatibility, and bundle digests.
    ordered_a = dataclasses.replace(ahead1, mesh={"tp": 2, "fsdp": 4})
    ordered_b = dataclasses.replace(ahead1, mesh={"fsdp": 4, "tp": 2})
    assert ordered_a.artifact_key() != ordered_b.artifact_key()
    assert ahead1.built is not None
    alt_flags = dataclasses.replace(ahead1, built=dataclasses.replace(ahead1.built, flags=("--xla_alt=1",)))
    alt_bundle = dataclasses.replace(ahead1, starts={"b" * 64: ahead1.executable})
    assert ahead1.artifact_key() != alt_flags.artifact_key()
    assert ahead1.artifact_key() != alt_bundle.artifact_key()
    other_code = dataclasses.replace(ahead1.executable, executable=b"another tuned binary")
    assert ahead1.artifact_key() != dataclasses.replace(ahead1, executable=other_code).artifact_key()


def test_a_build_states_the_compiler_that_made_it_and_one_an_earlier_dew_saved_was_xlas():
    """Programs XLA's CUDA backend compiled are refused on Rime's plugin for the same GPU, and Rime's on XLA's
    (`BuildTarget.compiler`), though both read one generation; a build an earlier Dew pickled, which states no
    compiler, was XLA's and loads as one."""
    import copy
    import pickle

    from dew.training.ahead import BuildTarget

    class Device:
        device_kind, compute_capability, local_hardware_id = "NVIDIA B200", "10.0", None

        def __init__(self, platform: str, version: str):
            self.platform = platform
            self.client = types.SimpleNamespace(runtime_type="compile_only_runtime", platform_version=version)

    cuda = Device("gpu", "cuda 13")
    first, second = (Device("rime_cuda", f"cuda 13 (build {digest})") for digest in ("a", "b"))
    xla, rime, rebuilt = (BuildTarget.of([device]) for device in (cuda, first, second))
    rime.held([first])
    for other in (cuda, second):
        with pytest.raises(ValueError):
            rime.held([other])
    with pytest.raises(ValueError):
        xla.held([first])
    assert len({build.compatibility_digest() for build in (xla, rime, rebuilt)}) == 3
    earlier = copy.copy(xla)
    vars(earlier).pop("compiler")
    earlier = pickle.loads(pickle.dumps(earlier))
    assert earlier.compiler == "xla" and not xla.differences(earlier) and earlier.differences(rime)


@pytest.mark.parametrize("default", ["rime_cuda", "cpu"])
def test_a_build_loads_onto_the_devices_of_the_backend_that_compiled_it(monkeypatch, default):
    """A process holding both CUDA backends, Rime's plugin or the host's CPU its default, loads XLA's build
    onto its CUDA devices and Rime's onto the plugin's (`BuildTarget.own_devices`)."""
    from dew.nn.kernels.generation import built_target
    from dew.training.ahead import BuildTarget

    target = built_target("sm100")
    xla = BuildTarget.built(target, 1)
    rime = dataclasses.replace(xla, compiler="rime")
    found = {"cpu": ["a CPU"], "cuda": ["a CUDA device"], "rime_cuda": ["a device of Rime's plugin"]}
    monkeypatch.setattr(jax, "devices", lambda backend=None: found[backend or default])
    monkeypatch.setattr(jax, "default_backend", lambda: default)
    assert (xla.own_devices(), rime.own_devices()) == (found["cuda"], found["rime_cuda"])


SCALE = 2
"""A module setting the wrapped function below reads."""


def autotuned(*candidates: tuple[str, bool]) -> dict[str, bytes]:
    """A GPU GEMM autotuner's NOT_FOUND payloads, each config it tried by its outcome and whether it ran out
    of device memory (XLA's `AutotuneExhausted`, as `PickBestConfig` states it)."""
    from dew.nn.kernels import compiling

    exhausted = compiling.payload_type(compiling.AUTOTUNE_EXHAUSTED)()
    for outcome, out_of_memory in candidates:
        exhausted.candidates.add(config=f"config {len(exhausted.candidates)}",
                                 outcome=exhausted.Outcome.Value(outcome), out_of_memory=out_of_memory)
    return {compiling.AUTOTUNE_EXHAUSTED: exhausted.SerializeToString()}


def allocation(*, host: bool) -> dict[str, bytes]:
    """XLA's RESOURCE_EXHAUSTED payloads for an allocation that failed for want of the device's memory, or the
    host's (`MemoryAllocationFailure`; the CUDA driver's out of memory states one of the device)."""
    from dew.nn.kernels import compiling

    failure = compiling.payload_type(compiling.MEMORY_ALLOCATION_FAILURE)(
        device_ordinal=-1, requested_bytes=0, host=host, allocator="CUDA driver")
    return {compiling.MEMORY_ALLOCATION_FAILURE: failure.SerializeToString()}


def block_exceeded() -> dict[str, bytes]:
    """XLA's RESOURCE_EXHAUSTED payloads for a kernel asking more shared memory than a block holds
    (`KernelResourceExceeded`)."""
    from dew.nn.kernels import compiling

    exceeded = compiling.payload_type(compiling.KERNEL_RESOURCE_EXCEEDED)()
    exceeded.needs.add(resource=exceeded.SHARED_MEMORY_BYTES, requested=300_000, available=232_448)
    return {compiling.KERNEL_RESOURCE_EXCEEDED: exceeded.SerializeToString()}


OUT_OF_MEMORY = ("EXECUTION_FAILED", True)
"""A GPU GEMM autotuner's config that ran out of device memory as it ran."""


@pytest.mark.parametrize("platform, code, payloads, refused", [
    ("gpu", "RESOURCE_EXHAUSTED", allocation(host=False), True),
    ("gpu", "NOT_FOUND", autotuned(OUT_OF_MEMORY, OUT_OF_MEMORY), True),
    ("tpu", "RESOURCE_EXHAUSTED", {}, True),
    ("rime_cuda", "RESOURCE_EXHAUSTED", {}, True),
    ("rime_cuda", "UNIMPLEMENTED", {}, False),
    ("gpu", "RESOURCE_EXHAUSTED", {}, False),
    ("gpu", "RESOURCE_EXHAUSTED", allocation(host=True), False),
    ("gpu", "RESOURCE_EXHAUSTED", block_exceeded(), False),
    ("gpu", "NOT_FOUND", autotuned(OUT_OF_MEMORY, ("COMPILATION_FAILED", False)), False),
    ("gpu", "NOT_FOUND", autotuned(OUT_OF_MEMORY, ("BACKEND_EXCLUDED", False)), False),
    ("gpu", "NOT_FOUND", autotuned(), False),
    ("gpu", "NOT_FOUND", {}, False),
], ids=["the device's allocation", "every autotuned config out of memory", "a TPU past its HBM",
        "Rime's plugin past the device's memory", "an operation Rime's plugin lacks",
        "a GPU kernel's registers", "the host's allocation", "a kernel past a block",
        "an autotuned config that failed to compile", "a backend excluded", "no config tried",
        "no autotuner's"])
def test_a_compile_refused_for_device_memory_is_a_miss_and_any_other_failure_is_not(
        platform, code, payloads, refused):
    """A fit candidate's compile refused for device memory is a miss, which the search keeps and goes on
    from (`compiled_if_it_fits`): an allocation of the device that failed, a GPU GEMM autotuner whose every
    config ran out of it, or a TPU's or Rime's plugin's RESOURCE_EXHAUSTED, whose runtimes state no cause. Any
    other failure is raised: a GPU kernel's registers (RESOURCE_EXHAUSTED, no allocation stated), the host's
    allocation, a kernel asking more of a block than its GPU holds. Each is read from the causes XLA states
    beside its message (`JaxRuntimeError.payloads`), never the message, and from the refused program's own
    devices."""
    from dew.nn.kernels import compiling

    devices = [types.SimpleNamespace(platform=platform)]
    assert compiling.out_of_device_memory(code, payloads, devices) is refused


@pytest.mark.parametrize("width, between", [
    # Its temporaries scaled by its rows (a narrow layer).
    (16, (1, 2)),
    # They fall faster than its rows.
    (16, (2, 4)),
    # Mostly fixed (a wide layer over few tokens: the gradients of its weights).
    (1024, (2, 4)),
])
def test_a_tight_start_settles_the_split_beside_one_that_missed_and_compiles_once_warm(monkeypatch, tmp_path,
                                                                                        width, between):
    """Warm starts compile the recorded split once. Reuse it only under the policy that measured it."""
    from dew.nn.kernels.generation import chosen

    measured = {split: needs(monkeypatch, lm(split=split, width=width)) for split in {1, *between}}
    missing, fewest = min(measured[1], measured[between[0]]), measured[between[1]]
    assert fewest < missing, measured
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    free(monkeypatch, (missing + fewest) // 2)
    cold_run, warm = lm(width=width), lm(width=width)
    with Compiles("step") as compiles, Compiles("committing") as commits:
        trained(cold_run, steps=0)
    probes = cold_run.plan["probes"]
    assert cold_run.plan["split"] == between[1], probes
    assert any(probe["split"] == between[0] and not probe["fits"] for probe in probes), probes
    asked = [probe["split"] for probe in probes]
    assert len(set(asked)) == len(asked) <= ROWS and compiles.count <= len(asked), (compiles.count, probes)
    forecast = probes[0]["work"]["forecast"]
    assert forecast["split"] == asked[1]
    predicted = forecast["scaled"] - forecast["scaled"] // asked[1]
    assert forecast["headroom"] == probes[0]["headroom"] + predicted
    assert forecast["fits"] == (forecast["headroom"] >= 0)
    for role, observer in (("step", compiles), ("commit", commits)):
        rows = [probe["work"]["backend"].get(role, {}) for probe in probes]
        assert sum(row.get("built", 0) + row.get("hits", 0) for row in rows) == observer.count
        assert sum(row.get("seconds", 0) for row in rows) == sum(observer.seconds)
    for probe in probes:
        roles = probe["work"]["backend"].values()
        assert sum(row["hits"] for row in roles) == probe["work"]["cache_hits"]
        assert sum(row["misses"] for row in roles) == probe["work"]["cache_misses"]
    with Compiles("step") as compiles:
        trained(warm, steps=0)
    assert compiles.count == 1 and warm.plan["split"] == between[1]
    if between == (1, 2):
        from dew.telemetry.compiles import Costs

        free(monkeypatch, LIMIT)
        # Replan on the same placed batch without the disk record. Only this trainer knows the split.
        monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "empty"))
        cold_run._planned_afresh()
        state = cold_run.place()[0]
        with Costs() as reuse:
            cold_run.compile(state, BATCH)
        assert cold_run.plan["probes"][0]["split"] == between[1]
        assert not reuse.built and not reuse.hits, reuse.totals
        assert not cold_run.plan["probes"][0]["work"]["backend"]
        with chosen(narrow_copies="off"):
            cold_run._planned_afresh()
            trained(cold_run, steps=1)
        assert cold_run.plan["probes"][0]["split"] == 1


def lowered_and_compiled(run: Callable[[], object]) -> tuple[int, int]:
    """How many times `run` lowered the step (JAX's lowering of `jit(step)`) and compiled it (`Ledger`)."""
    with Ledger("step") as ledger:
        run()
    kinds = [program.kind for program in ledger.programs]
    return kinds.count("lowered"), kinds.count("compiled")


def test_a_fit_whose_step_fits_only_recomputing_searches_it_once_and_compiles_its_plan_once(monkeypatch):
    """Measure a tight allocator once. Test both a pinned and an automatic remat policy against it."""
    fields = {"seq": LONG, "width": 32, "layers": 4, "split": 4}
    minimal = {"remat": REMAT_POLICIES["minimal"]}

    def measured(**more) -> int:
        trainer = lm(**fields, **more)
        return needs(monkeypatch, trainer, lambda: trained(trainer, steps=0, batch=LONG_BATCH))

    # Pre-placement sees the bytes that the state will occupy. Lose them once they are placed.
    room = (measured(**minimal) + measured()) // 2 + placed_bytes(lm(**fields).place()[0])

    def fit(**more):
        free_until_placed(monkeypatch, room)
        trainer = lm(**fields, **more)
        data = Pipeline(Memory({"text": np.asarray(LONG_BATCH["text"])})).repeat().batch(ROWS)
        lowered, compiled = lowered_and_compiled(lambda: trainer.fit(data, steps=1))
        probes = trainer.plan["probes"]
        assert trainer.plan["remat"] is not None and probes[-1]["fits"]
        assert lowered <= len(probes) and compiled <= len(probes), (lowered, compiled, probes)
        if more:
            assert (lowered, compiled, len(probes)) == (1, 1, 1), probes
        return trainer.plan

    fit(**minimal)
    plan = fit()
    probes = plan["probes"]
    assert probes[0]["remat"] is None and not probes[0]["fits"]
    fields_read = ("split", "remat", "head_tile", "head_fused", "xla_defaults", "narrow")
    keys = [tuple(json.dumps(probe[name]) for name in fields_read) for probe in probes]
    assert len(set(keys)) == len(keys), keys
    order = [None, *(remat_record(policy) for policy in DECODER_REMAT[1:])]
    assert all(order.index(probe["remat"]) <= order.index(plan["remat"]) for probe in probes), probes


@pytest.mark.parametrize("earlier", [False, True])
def test_the_executable_a_profile_replaces_goes_with_its_program(earlier):
    """Under AutoPGLE a profile of the admitted step's runs compiles its program again, and the run keeps
    the guided executable alone: once the compile returns, the one the plan was admitted with is freed
    and the backend holds as many executables as it did with that one alive, though JAX keeps every
    executable it compiled of a program while the program's lowering lives. A handoff that kept the
    admitted executable, or kept both, would hold one more. Where an `earlier` trainer of the same program
    compiled the unguided step and was dropped, its executable goes with it: nothing the earlier trainer
    kept holds it alive beside the guided one (rows 7988, 8293: three steps live where two were, on a GH200;
    row 12131: no executable held past its run)."""
    if earlier:
        trained(lm(), steps=0)
        gc.collect()
    with autopgle(2):
        trainer = lm()
        state, trials = stepped(trainer, trials=functools.partial(Handed, batch=BATCH, profile=COST))
    assert trainer.plan["pgle"] == {"runs": 2, "bytes": len(COST)}
    assert trials.unguided is not None and trials.unguided() is None
    live = live_executables()
    # Nothing live past what the trial held with the admitted step alive: the earlier trainer's, which no
    # store keeps (row 12131), may be freed with the unguided lowering the two shared.
    assert not live - trials.live and int(state.step) == 3, (live, trials.live)


@pytest.mark.parametrize(("fits", "admitted"), [
    (lambda loop: True, None),
    (lambda loop: loop.checkpoints, "spanned"),
    (lambda loop: loop.planned_remat == "whole", "whole")],
    ids=["generous", "tighter", "tight"])
def test_a_search_moves_an_auto_loops_passes_on_its_stated_rung_and_settles_where_they_fit(fits, admitted):
    """A run stating its layers' rung whose loop leaves its passes' recomputation to the search
    (`Loop(remat="auto")`): the search asks its passes kept whole first, a generous step settling there at its
    first compile; then each pass recomputed with its sub-blocks spanned, then whole, its layers' rung as
    stated at each (`FitSearch.ladder`, `keeping.same_rungs`), a step fitting only where the passes recompute
    settling at the first of them it fits (row 17771)."""
    from dew.nn.backbones import decoder_recompute
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.backbones.decoder_stack import Loop
    from dew.training.planning import FitSearch

    minimal = REMAT_POLICIES["minimal"]
    spanned = dataclasses.replace(minimal, spanned_local=True)
    # Each policy asked by its name, a policy past them as itself.
    named = {minimal: "minimal", spanned: "spanned"}

    class Stated(FitSearch):
        """A search whose compiles' verdicts are stated by the place its loop's passes stand at (`fits`)."""

        witnessed: list

        def fits_here(self, split: int) -> bool:
            (decoder,) = self.rung_now().modules
            layers = decoder_recompute.layer_policy(decoder)
            self.witnessed.append((decoder.loop.planned_remat, named.get(layers, layers)))
            if fits(decoder.loop):
                self.fits_at[self.rung()] = (split, (self.rung(), None, None), None, None, None)
                return True
            return False

        def kept(self, place, candidate, room, ratio):
            return []

    trainer = lm(policy="auto", layers=2, remat=minimal, loop=Loop(steps=2, remat="auto"))
    search = Stated(lambda *args, **kwargs: pytest.fail("a stated search lowers nothing"), lambda _: None,
                    trainer.objective, trainer.device_mesh, xla_defaults=False, narrow=False, ns_group=None,
                    base=None, resumed=None)
    search.witnessed = []
    planned, _ = search.admitted([1], 0)
    (decoder,) = planned.at.modules
    assert decoder.loop.planned_remat == admitted, search.witnessed
    # Each place as it was first asked, a place asked again under other options once.
    places = [place for index, place in enumerate(search.witnessed) if place not in search.witnessed[:index]]
    assert places == [(None, "minimal"), ("spanned", "spanned"), ("whole", "minimal")][
        :1 + (None, "spanned", "whole").index(admitted)], search.witnessed
