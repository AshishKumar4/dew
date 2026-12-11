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
import json
import logging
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
from dew.training.memory import (
    FirstRunFailed,
    first_run,
    local_devices,
    memory_record,
    recompute_more,
    step_fits,
)
from dew.training.planning import SEARCHED, CommitStep, PlanRefused, SampledStep, Trials

ROWS, SEQ = 32, 16
BATCH = {"text": jnp.asarray((np.arange(ROWS * (SEQ + 1)).reshape(ROWS, SEQ + 1) * 7) % 64, jnp.int32)}


def test_every_process_keeps_or_drops_the_narrow_copies_together():
    """Whether the ladder keeps the narrow copies (`FitSearch.freed`) is every process's verdict
    gathered: a process whose step without them fell less short, beside one whose fell no less short,
    keeps them as that one does, so no two processes lower different steps and enter different compiles'
    collectives; and where every process's drop freed bytes, every one keeps them dropped."""
    from types import SimpleNamespace

    from dew.training.memory import MemoryMiss
    from dew.training.planning import FitSearch

    def search(without: int, others: bool):
        misses = {("with", 1): MemoryMiss(1, 50, 50, 1), ("without", 1): MemoryMiss(1, 50, without, 1)}
        return SimpleNamespace(misses=misses, gather=lambda held: [held, others])

    # This process's drop helped (40 short, where 50 with them); another's did not: both keep the copies.
    assert FitSearch.freed(search(40, others=True), "with", "without") is False
    # Neither process's drop left it no less short: both keep them dropped.
    assert FitSearch.freed(search(40, others=False), "with", "without") is True
    # This process's drop did not help: it keeps them, whatever another's did.
    assert FitSearch.freed(search(60, others=False), "with", "without") is False


def test_a_walk_past_a_miss_keeps_in_the_compile_it_makes_what_that_miss_reads_room_for():
    """A walk of a save-list place over its splits (`FitSearch.kept_walk`): its first compile is the place
    as given; past its miss at one microbatch, the compile at two keeps beside the place's saves what that
    miss reads room for at two (`MemoryMiss.room_at`, the step's rows halved), chosen before that compile,
    which fits: two compiles, the last its keeps', none after the fit (row 15751: a walk settled with room
    to spare and kept nothing); where that kept program misses, the bare place at that split; and a run's
    own remat, which it compiles at alone, as it stands at every split, nothing kept beside it."""
    from types import SimpleNamespace

    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.training.memory import MemoryMiss
    from dew.training.planning import FitSearch, Rung

    model = lm(policy="auto").objective.model.clone(remat=REMAT_POLICIES["minimal"])
    place = Rung((model,), None, fused=False, xla_defaults=False, narrow=True)
    asked, compiled = [], []

    def fits_here(split: int) -> bool:
        compiled.append((split, fake.current.modules[0].remat))
        if split == 1:
            fake.misses[(fake.rung(), 1)] = MemoryMiss(1, scaled=100, shortfall=30, factor=1)
        return split > 1

    def kept(base, candidate, room, ratio):
        asked.append((room, ratio))
        return [("attention_output", 10)] if room > 0 else []

    fake = SimpleNamespace(misses={}, lowered={}, factor=1, current=place, kept=kept, fits_here=fits_here,
                           remat_set=False)
    fake.at = lambda rung: setattr(fake, "current", rung)
    fake.rung = lambda: str(id(fake.current))
    walk = FitSearch.kept_walk(fake, place, {})
    assert walk(1) is False and walk(2) is True
    # Two compiles; at two, half the scaled bytes freed: 100 - 50 - 30 = 20 bytes of room, at half the rows.
    assert asked == [(20, 0.5)], asked
    assert compiled[0][1] == REMAT_POLICIES["minimal"]
    assert "attention_output" in compiled[1][1].save, compiled[1][1]

    # A kept program that misses asks its split again as its base before the walk goes on: at two, only
    # the bare place fits.
    def only_bare(split: int) -> bool:
        fits_here(split)
        return split > 1 and compiled[-1][1] == REMAT_POLICIES["minimal"]

    compiled.clear()
    fake.misses.clear()
    fake.fits_here = only_bare
    walk = FitSearch.kept_walk(fake, place, {})
    assert walk(1) is False and walk(2) is True
    assert [(split, remat == REMAT_POLICIES["minimal"]) for split, remat in compiled] == [
        (1, True), (2, False), (2, True)], compiled

    # A process whose compile read no memory of the miss still asks the keeper, whose choice every process
    # gathers, offering nothing: no process waits in that gather for one that skipped it.
    asked.clear()
    fake.misses.clear()
    fake.fits_here = lambda split: split > 1
    walk = FitSearch.kept_walk(fake, place, {})
    assert walk(1) is False and walk(2) is True
    assert asked == [(0, 0.5)], asked

    # A run's own save list off the ladder (`save_qkv_proj`, whose standing base recomputes everything) is
    # compiled as it stands past a miss: neither stripped to a base nor kept beside.
    stated = dataclasses.replace(place, modules=(model.clone(remat=REMAT_POLICIES["save_qkv_proj"]),))
    compiled.clear()
    asked.clear()
    fake.misses.clear()
    fake.fits_here, fake.remat_set = fits_here, True
    walk = FitSearch.kept_walk(fake, stated, {})
    assert walk(1) is False and walk(2) is True
    assert asked == [] and [remat for _, remat in compiled] == [REMAT_POLICIES["save_qkv_proj"]] * 2, compiled


def test_a_search_admits_the_plan_its_walk_fitted_past_a_coarser_probe_that_missed():
    """A search (`FitSearch.admitted`) whose step fits at four microbatches alone, and there only keeping
    beside a save-list place's saves what its miss at one reads room for (`kept_walk`), each compile's
    verdict stated and every choice the search's own: its climb walks that place, missing whole, fitting at
    four kept, its descent's probe at two (no room left there to keep) asking the bare place and missing;
    the plan admitted is the four the walk found, at the kept place it fitted at, the objective left there
    (row 15914: the walk left the bare place installed, and the plan was read there)."""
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
                self.misses[(self.rung(), 1)] = MemoryMiss(1, 100, 60 * self.factor, self.factor)
            if split == 4 and keeping_it:
                self.fits_at[self.rung()] = (split, (self.rung(), None, None), None, None)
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
    the projection it is made from shrinks."""
    from dew.nn.protocols import RUNG_SCOPE
    from dew.training.live_buffers import Fused
    from dew.training.memory import Held, LiveProfile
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
    # the projection's last forward read (position 1) and held to its end: 1900.
    assert priced(keeping, start, profile(scaled=True), 0, None) == 600
    # A rung saving no conv holds the backward alone: 1500.
    assert priced(at(REMAT_POLICIES["minimal"]), start, profile(scaled=True), 0, None) == 1000
    # At twice the microbatches, against the start's 2500: the conv kept at its share, 200, where the rows
    # scale it, whole where they do not.
    assert priced(keeping, start, profile(scaled=True), 0, None, ratio=2) == 2500 - 1700
    assert priced(keeping, start, profile(scaled=False), 0, None, ratio=2) == 2500 - 1900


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
    batch = BATCH if batch is None else batch
    state, _, _ = trainer.place()
    step = trainer.compile(state, batch)
    for _ in range(steps):
        state, *_ = step(state, batch)
    return state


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
    """A search made off the loop for the step a compile plans next (a later phase's,
    `dew.training.ahead.LaterPlans`) is handed to the compile (`StepCompiler.settle_with`): a compile whose
    plan is refused releases it with no winner (its every program dropped), never leaving it held with the
    run's executables and their admission (review of row 12131's P0: a boundary's refusal leaked it)."""

    trainer = lm()
    state, _, _ = trainer.place()
    released: list[object] = []
    trainer._compiler.settle_with(released.append)
    free(monkeypatch, 1 << 10)
    with pytest.raises(PlanRefused):
        trainer.compile(state, BATCH)
    assert released == [None], released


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
    """A fresh fit plans its step before placing its state (`Trainer._planned_unplaced`), its search
    keeping the programs it compiled; where the devices, once the state is placed, hold no plan and the
    placed search refuses, every program the provisional search kept is dropped with it, none outliving the
    refused compile (review of row 12131's P0: the plan taken out of the compiler before the placed search
    leaked its programs where that search raised). The run states its split and its remat, so the placed
    search refuses past its head's rungs alone (row 14114: the whole ladder at every split, 48 compiles,
    took 148 s)."""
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


def test_a_walk_past_a_fit_finds_a_coarser_split_its_miss_forecast_short():
    """A step whose whole batch misses, its miss computing four microbatches the first that fit, which XLA
    fits at two all the same: past the fit at four the walk compiles two, which fits, and takes it, as
    the run trains on it for hours where the forecast's split would cost it microbatches every step; no
    forecast is a proof a split misses (row 15751's review: a walk that skipped the forecast-short split
    settled on four)."""
    from dew.training.planning import walked

    assert walked((1, 2, 4, 8), 0, lambda split: split >= 2, lambda index: 2) == 2


def rows_of(x):
    """`x` as a step's microbatch, named as the step names it where it forms it (`distributed.microbatch`)."""
    from jax import ad_checkpoint

    from dew.training.keeping import MICROBATCH_ROWS

    return ad_checkpoint.checkpoint_name(x, MICROBATCH_ROWS)


@pytest.mark.mesh(devices=2)
def test_a_steps_named_values_are_priced_off_its_trace_as_a_remat_policy_reads_them():
    """A forward over eight rows naming a matrix product's output in each of a scan's four steps; a tanh
    inside a jitted body two calls run, and named again on one call's result outside it; and a value of
    another layout under a name a row value also carries: the walk's keep reads the scan's named value as
    its four steps' bytes at a device's half of the rows, the product's multiply-adds as its making, the
    tanh once a call (twice), its result named outside it no second value, and the name of mixed layouts
    not at all, as a policy saving it would save the unpriced value too (row 15751 and its review)."""
    from jax import ad_checkpoint

    from dew.training.keeping import named_saves

    def layer(hidden, weight):
        return ad_checkpoint.checkpoint_name(hidden @ weight, "hidden"), None

    inner = jax.jit(lambda x: ad_checkpoint.checkpoint_name(jnp.tanh(x), "squashed"))

    def forward(rows, weights):
        hidden, _ = jax.lax.scan(layer, rows_of(rows), weights)
        first = ad_checkpoint.checkpoint_name(inner(hidden), "squashed")
        mixed = ad_checkpoint.checkpoint_name(hidden * 2, "mixed").sum() + ad_checkpoint.checkpoint_name(
            weights[0], "mixed").sum()
        return first.sum() + inner(hidden * 3).sum() + mixed

    jaxpr = jax.make_jaxpr(forward)(jnp.ones((8, 16), jnp.float32), jnp.ones((4, 16, 16), jnp.float32)).jaxpr
    found = named_saves(jaxpr, 0.5)
    assert found == {"hidden": (4 * 8 * 16 * 4 // 2, 4 * 2 * 8 * 16 * 16),
                     "squashed": (2 * 8 * 16 * 4 // 2, 2 * 8 * 16)}, found

    # A value inside a shard_map's body is a device's own, priced held whole where the batch's rows lead it
    # (the attention rule's residuals, whose launch runs there; the keeper never offered them); a matrix
    # made there of a replicated weight, and four fixed rows gathered of a device's four, neither of which a
    # split's rows scale, are not priced, though each has a device's row value's shape ([4, 4]).
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("x",))
    split, whole = jax.sharding.PartitionSpec("x"), jax.sharding.PartitionSpec()

    def body(x, weight):
        weighed = ad_checkpoint.checkpoint_name(weight @ weight, "weighed")
        taken = ad_checkpoint.checkpoint_name(jnp.take(x, jnp.arange(4), axis=0, mode="clip"), "taken")
        return ad_checkpoint.checkpoint_name(jnp.tanh(x), "kept_inside") @ weighed + taken

    local = jax.shard_map(body, mesh=mesh, in_specs=(split, whole), out_specs=split)
    jaxpr = jax.make_jaxpr(lambda x, weight: local(rows_of(x), weight).sum())(
        jnp.ones((8, 4), jnp.float32), jnp.ones((4, 4), jnp.float32)).jaxpr
    assert named_saves(jaxpr, 0.5) == {"kept_inside": (4 * 4 * 4, 4 * 4)}

    # Only the microbatch the step names leads with its rows: an argument as long as the rows that is no
    # part of it (a state leaf of a row's length) leads with nothing.
    state = jax.make_jaxpr(lambda x, held: ad_checkpoint.checkpoint_name(jnp.tanh(held), "state").sum()
                           + rows_of(x).sum())(jnp.ones((8, 4), jnp.float32), jnp.ones((8, 4), jnp.float32))
    state = state.jaxpr
    assert named_saves(state, 0.5) == {}


def test_a_names_rows_are_proven_by_each_operation_that_keeps_them_leading():
    """The rows' provenance through the operations a layer makes its named values by (`keeping._rows_out`): a
    projection's tokens merged outermost with their sequence and split back, an embedding read by the rows'
    tokens, a broadcast scale's product, a stack, an argsort of each row's keys and a high-level operation's
    search of each row's, each priced at the rows'; a reshape moving the rows' axis, a product over a state's
    value as long as the rows and a sort along the rows themselves, not (rows 15751, 15853, 15861)."""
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


def test_a_split_steps_named_values_are_priced_from_the_microbatch_it_slices():
    """A step read in two microbatches takes its whole batch and slices the microbatch it steps inside
    (`distributed.microbatch`, every second row): the names its forward marks are priced from the
    microbatch's rows, which the step names where it slices them (row 15841: the batch's leaves, twice a
    microbatch's rows, seeded nothing, and a walk past a miss kept nothing at any split but the whole)."""
    from jax import ad_checkpoint

    from dew.training.distributed import microbatch
    from dew.training.keeping import named_saves

    def step(batch, weight, part):
        return ad_checkpoint.checkpoint_name(microbatch(batch, part, 2)["text"] @ weight, "hidden").sum()

    jaxpr = jax.make_jaxpr(step)({"text": jnp.ones((8, 4), jnp.float32)}, jnp.ones((4, 4), jnp.float32),
                                 jnp.int32(0)).jaxpr
    assert named_saves(jaxpr, 0.5) == {"hidden": (4 * 4 * 4 // 2, 2 * 4 * 4 * 4)}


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


def test_a_batch_that_does_not_fit_whole_is_split_before_anything_is_recomputed(monkeypatch):
    """With room for the step at two microbatches and not at one, the plan
    reads the batch in microbatches under no recomputation, and the run
    trains as the whole batch does: the update pools the same rows, `step`
    counts steps and `microstep` microbatches."""
    whole, halves = needs(monkeypatch, lm(split=1)), needs(monkeypatch, lm(split=2))
    assert halves < whole, (halves, whole)
    unsplit = trained(lm(split=1))
    free(monkeypatch, (whole + halves) // 2)
    trainer = lm()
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


def test_a_split_whose_arguments_alone_miss_is_compiled_at_no_rung_again(monkeypatch):
    """A split step holds its update window's sums beside its state, which no remat or parting frees. With
    room past the whole batch's arguments, a little, short of its temporaries and of a split step's
    arguments alone, the search compiles each split step once, at no later rung again, and refuses; its
    refusal names the split steps' arguments (row 15669: a split step, short by its arguments alone,
    compiled again at every rung)."""
    def arguments(split):
        # XLA's arguments of the step on a device: its state, its batch and, split, its window's sums.
        trainer = lm(split=split)
        needs(monkeypatch, trainer)
        return trainer.plan["probes"][0]["argument"]

    whole, split = arguments(1), arguments(2)
    assert whole < split, (whole, split)
    # A device of that capacity, holding what is placed on it.
    capacity = whole + (split - whole) // 8
    free_until_placed(monkeypatch, capacity, capacity)
    trainer = lm()
    with pytest.raises(PlanRefused) as refused:
        trained(trainer, steps=0)
    # Its splits ruled out by their arguments alone (`PlanRefused.alone`), the whole batch not.
    alone = refused.value.alone
    assert alone and 1 not in alone, alone
    splits = [probe.split for probe in refused.value.probes]
    assert all(splits.count(split) == 1 for split in alone), splits
    assert len({json.dumps(probe.rung, sort_keys=True) for probe in refused.value.probes}) > 1, splits


def test_a_step_whose_whole_batch_arguments_alone_miss_is_refused_after_its_one_compile(monkeypatch):
    """Where a device cannot hold even the whole batch's arguments, no remat, split or parting fits: the
    search refuses after the one compile that read so, naming its arguments, however many rungs its remat
    ladder holds (a search that skipped those rungs unrecorded raised a ValueError past them)."""
    trainer = lm()
    state, _, _ = trainer.place()
    # Planned on devices whose capacity is half the state already placed on them.
    held = sum(np.asarray(leaf).nbytes for leaf in jax.tree.leaves(state.variables))
    monkeypatch.setattr(jax.Device, "memory_stats",
                        lambda device: {"bytes_limit": held // 2, "bytes_in_use": 0})
    with pytest.raises(PlanRefused) as refused:
        trainer.compile(state, BATCH)
    assert 1 in refused.value.alone, refused.value.alone
    assert [probe.split for probe in refused.value.probes] == [1], refused.value.probes


def test_a_search_before_placing_rules_out_nothing_by_room_its_devices_hold_now(monkeypatch):
    """A fresh fit plans its step before placing its state, while the devices may still hold buffers that
    placing frees (a start's initializer, `Start.freed`). Read against that live room, the whole batch's
    arguments would pass for an arguments miss: the search would end at its one compile and stand as
    exhaustive, a refusal that placing could not lift (`StepCompiler.refuse_unplaced`, the batch's one
    split). Read against the devices' capacity, which holds the arguments, the search rules nothing out and
    climbs its remat ladder, whatever it then finds."""
    from affine_run import Replaying

    from dew.data.dataset import Loader

    probe = (lambda trainer: (needs(monkeypatch, trainer), trainer.plan["probes"][0])[1])(lm(split=1))
    argument, temp = probe["argument"], probe["temp"]
    # A device of capacity for the arguments and most of the temporaries, holding a buffer that leaves room
    # for half its arguments.
    capacity = argument + 3 * temp // 4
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


def test_each_candidate_the_search_refuses_is_logged_with_why_as_it_is_refused(monkeypatch, caplog):
    """The search logs each compile's verdict as it reaches it (`SEARCHED`, `Verdict`): the whole batch that
    misses is short, with its headroom, XLA's temporaries and the terms its fit check admitted by, as a
    warning; the split that fits says so, as information; one line a compile, in the order of the probes the
    plan keeps (a search stopped before its end said nothing of the rungs it had refused, 2026-12-03)."""
    whole, halves = needs(monkeypatch, lm(split=1)), needs(monkeypatch, lm(split=2))
    free(monkeypatch, (whole + halves) // 2)
    trainer = lm()
    with caplog.at_level(logging.INFO, logger="dew.training.planning"):
        trained(trainer, steps=0)
    records = [record for record in caplog.records if record.msg is SEARCHED]
    said = [record.args for record in records]
    probes = trainer.plan["probes"]
    assert [(split, verdict.kind) for _, split, _, _, verdict in said] == [
        (probe["split"], "fits" if probe["fits"] else "short") for probe in probes]
    # A miss is a warning, so a run logging at its default level says why each compile it paid was refused.
    assert [record.levelno for record in records] == [
        logging.INFO if probe["fits"] else logging.WARNING for probe in probes]
    for *_, verdict in said:
        if verdict.kind == "short":
            assert verdict.headroom < 0 and verdict.temp is not None and verdict.admitted is not None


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


def _chains(held, depth: int) -> list[list[str]]:
    """The chains of objects that keep `held`, from it out to a module's namespace or a class, each named by
    its type (a namespace by its module's name)."""
    chains: list[list[str]] = []
    frontier, seen = [(held, [type(held).__name__])], {id(held)}
    for _ in range(depth):
        reached = []
        for kept, chain in frontier:
            for referrer in gc.get_referrers(kept):
                # The walk's own lists and frames hold what it walks, and keep nothing past it.
                if (id(referrer) in seen or isinstance(referrer, types.FrameType)
                        or referrer is frontier or referrer is reached):
                    continue
                seen.add(id(referrer))
                namespace = isinstance(referrer, dict) and "__name__" in referrer
                named = f"({referrer['__name__']})" if namespace else ""
                step = [*chain, type(referrer).__name__ + named]
                if namespace or isinstance(referrer, type):
                    chains.append(step)
                else:
                    reached.append((referrer, step))
        frontier = reached
    return chains


def holding(modules: collections.Counter, depth: int = 8) -> dict[str, list[list[str]]]:
    """For each live executable of `modules`' names, the chains of objects that keep it, the first four
    found; and, for a module JAX's lowering caches name (`jax._src.util`'s weakref LRU caches, each entry
    kept while its weakly held key lives), the chains that keep each such key, under `<name> cache key`:
    what a test of an executable's release reads where one outlives its step, past the cache that holds it
    (row 13284: five steps held by pjit's cache, what kept their keys unread)."""
    from jax._src import util

    gc.collect()
    found: dict[str, list[list[str]]] = {}
    held: list = []
    for executable in get_backend().live_executables():
        name = executable.hlo_modules()[0].name
        if name in modules:
            held.append(executable)
            found.setdefault(name, []).extend(_chains(executable, depth)[:4])
    # Each cache that holds one of them in a key (`cache_keys`), by the name its module binds it under.
    from jax._src.interpreters import partial_eval

    caches = {id(cache): f"{module.__name__}.{name}" for module in (partial_eval, util)
              for name, cache in vars(module).items() if hasattr(cache, "cache_keys")}
    for executable in held:
        for referrer in gc.get_referrers(executable):
            if id(referrer) in caches:
                found.setdefault("executable held by", []).append([caches[id(referrer)]])
    # A weakref LRU cache's key (jaxlib's `cache_keys`): its weakly held object, its context, the call's
    # arguments (pjit's lowering takes its program's name among them) and keyword arguments.
    names = {name.removeprefix("jit_"): name for name in modules}
    # The weakref LRU caches among JAX's registered caches, which state their keys (`functools`' state none).
    for cache in [cache for cache in list(util._caches) if hasattr(cache, "cache_keys")]:
        try:
            keys = cache.cache_keys()
        except SystemError as unread:
            # jaxlib's `StrongKey::args` sizes a key's positional arguments as its arguments less its keyword
            # names, unsigned: a multi-weakref cache's key whose keyword value holds only weak leaves holds
            # its name and no argument, and the difference underflows (Python's `tuple_alloc` refuses it).
            found.setdefault("cache keys unread", []).append([repr(cache), repr(unread)])
            continue
        for key in keys:
            if not (isinstance(key, tuple) and len(key) == 4 and isinstance(key[2], tuple)):
                continue
            parts = [*key[2], *dict(key[3] or {}).values()]
            if any(part is executable for part in parts for executable in held):
                found.setdefault("executable in a cache key", []).append([caches.get(id(cache), repr(cache))])
            named = next((names[part] for part in key[2] if isinstance(part, str) and part in names), None)
            weak = key[0]() if isinstance(key[0], weakref.ref) else key[0]
            if named is not None and weak is not None:
                found.setdefault(f"{named} cache key", []).extend(_chains(weak, depth)[:4])
    return found


COST = b"\x0a\x0c\x0a\x01x\x11" + struct.pack("<d", 1.0)
"""A profile of one instruction, `x`, at a microsecond, as XLA's ProfiledInstructionsProto writes it: what
an NVIDIA GPU's profile holds, which a CPU's compile takes and does not read."""


def stepped(trainer, steps: int = 3, trials: Callable[[TrainState], Trials] | None = None):
    """The state after `steps` steps of BATCH from the trainer's placed state, its step compiled on the
    `trials` of that state, from which it steps on, or on none, stepping that state itself; and the
    trials."""
    state, _, _ = trainer.place()
    held = None if trials is None else trials(state)
    # The garbage of the steps before collected, which the plan search would hold frozen while it runs
    # (`dew.training.planning.held_objects`) where an executable counted inside it is part of it.
    gc.collect()
    step = trainer.compile(state, BATCH, held)
    state = state if held is None else held.state
    for _ in range(steps):
        state, *_ = step(state, BATCH)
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
    pthread_create's EAGAIN, and the run aborted)."""
    pytest.importorskip("xprof.convert.raw_to_tool_data", reason="optional profile extra")
    import os
    import subprocess
    import sys
    from pathlib import Path

    import dew

    root = Path(dew.__file__).resolve().parents[2]
    script = f"""
import importlib.util, os, sys
sys.path.insert(0, {str(root / "tests")!r})
# A uid of its own, mapped to the test's, so the threads the policy counts are this guest's alone.
uid = os.getuid()
os.unshare(os.CLONE_NEWUSER)
with open("/proc/self/uid_map", "w") as handle:
    handle.write(f"{{uid}} {{uid}} 1\\n")
import jax, jax.numpy as jnp, numpy as np, optax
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
limits.install("train")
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
    source = str(root / "src")
    path = os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])])
    # A neighbour of the test's uid holding 300 threads, past the policy's 256 for a uid.
    neighbour = subprocess.Popen([sys.executable, "-c", "import threading, time, sys\n"
                                  "for _ in range(300): threading.Thread(target=time.sleep, args=(600,), "
                                  "daemon=True).start()\nprint(flush=True)\ntime.sleep(600)"],
                                 stdout=subprocess.PIPE, text=True)
    try:
        neighbour.stdout.readline()
        # Some container kernels (e.g. gVisor) count RLIMIT_NPROC per UID across user namespaces;
        # keep the 300-thread neighbour alive only where CLONE_NEWUSER actually isolates it.
        isolated = subprocess.run([sys.executable, "-c",
            "import os, resource, threading\n"
            "uid = os.getuid(); os.unshare(os.CLONE_NEWUSER)\n"
            "open('/proc/self/uid_map', 'w').write(f'{uid} {uid} 1\\n')\n"
            "resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))\n"
            "t = threading.Thread(target=lambda: None); t.start(); t.join()\n"],
            capture_output=True).returncode == 0
        if not isolated:
            neighbour.kill()
            neighbour.wait()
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
        """The arrays the backend holds shaped as the state's widest moving leaf, its own among them."""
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


class Stepped(Exception):
    """A borrowed trial's step was called: the admission before it let the trial run."""


@dataclasses.dataclass
class Seen(Trials):
    """Trials that keep each plan they profile and the mesh it runs on (`seen`)."""
    seen: list = dataclasses.field(default_factory=list)

    def profiled(self, step, planned, mesh, runs):
        self.seen.append((planned, mesh))
        return super().profiled(step, planned, mesh, runs)


def profiled_plan(monkeypatch, trainer):
    """The plan `trainer` compiles for BATCH on its owned trials under AutoPGLE, its mesh, its placed state
    and the bytes a device needs for its step (`step_fits` with all of LIMIT free) beside the state."""
    free(monkeypatch, LIMIT)
    state, _, _ = trainer.place()
    trials = Seen(state, BATCH)
    with autopgle(2):
        trainer.compile(state, BATCH, trials)
    ((planned, mesh),) = trials.seen
    need = LIMIT - (step_fits(planned.executable, mesh, planned.candidate.held)[1] or 0)
    return planned, mesh, trials.state, need


def raise_stepped(state, batch):
    raise Stepped


@pytest.mark.parametrize("program", ["commit", "sampled"])
def test_a_borrowed_trial_holds_room_for_the_programs_it_runs_beside_the_copy(monkeypatch, program):
    """A trial a compile given none borrows steps a copy of the state beside the caller's, running the
    step and its window's commit, never its sampled step (`Trials.profiled`, row 15985). With room for the
    step and the copy, it is refused where its commit and the copy overflow it; a sampled step that would
    overflow it, which the trial never runs, refuses nothing. Each is a program of 64 MiB of outputs in the
    plan's own, which no room for the step holds."""
    planned, mesh, state, need = profiled_plan(monkeypatch, lm())
    wide = jax.jit(lambda: jnp.ones((4096, 4096), jnp.float32)).lower().compile()
    if program == "commit":
        planned = dataclasses.replace(planned, commit=CommitStep(None, wide))
    else:
        planned = dataclasses.replace(planned, sampled=SampledStep(None, wide))
    free(monkeypatch, need + placed_bytes(apart(state)[0]))
    with pytest.raises(RuntimeError if program == "commit" else Stepped):
        Trials(state, BATCH, owned=False).profiled(raise_stepped, planned, mesh, 2)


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


GUIDED_SEEDS = 8
"""Check 1's declared draws of a step guided by its profile against the unguided step, sized on a GH200
(`seeds_for`): a GPU tier's prepare compiles a declared site's truths, and refuses a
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
    assert live["jit_step"] == 1, (live, trials.live, holding(live))
    assert not live - trials.live, (live - trials.live, trials.live - live, holding(live - trials.live))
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


H100 = 2 ** 40
"""The allocator limit of the compile-only H100 a census shape's need at each rung is read on: past any."""


def _census_planned(monkeypatch, target: str, fields: dict, batch: dict, room: int, moves: int = 0):
    """A census shape's step at four microbatches planned in `room` on `target` ('cpu', its devices' memory
    stated through `free`; 'h100', a compile-only H100 compiled ahead, what a GPU start plans for), its
    objective `moves` rungs up the fit ladder (`recompute_more`)."""

    if target == "cpu":
        free(monkeypatch, room)
    trainer = lm(split=4, **fields)
    for _ in range(moves):
        assert recompute_more(trainer.objective)
    if target == "cpu":
        state, _, _ = trainer.place()
        trainer.compile(state, batch, Trials(state, batch))
        return trainer
    from model_support import memory_limited_to

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training.ahead import compile_ahead

    trainer.device_mesh = MeshSpec().build(compile_only_gpus("sm90", 1, memory_limited_to(room)))
    compile_ahead(trainer, batch)
    return trainer


CENSUS = {
    # Four attention layers over 64 tokens, room between what 'minimal' and no rung need: past the start's
    # need where its split step pools its scanned gradient in its backward (10.94 MB on main to 4.85 MB on
    # a CPU, 'minimal' 5.08 MB), which then settles at its own rung.
    "decoder": ({"seq": LONG, "width": 32, "layers": 4}, LONG_BATCH,
                lambda need: (need(None) + need("minimal")) // 2),
    # Two scanned gated delta net layers over 256 tokens, room for what 'minimal' needs.
    "delta-scanned": ({**HALVED}, HALVED_BATCH, lambda need: need("minimal")),
}
"""The census shapes: their decoders' fields, batches, and the room each start is given of their needs by
remat at their own head (`_census_planned`)."""


KEY = """
import json, sys
sys.path.insert(0, "tests")
from test_plan import BATCH, lm
from dew.training.rungs import rung_key
trainer = lm()
state, _, _ = trainer.place()
print(json.dumps(rung_key(trainer.objective.program_key(), (state, BATCH), [1, 2], trainer.device_mesh,
                          settings=trainer._settings())))
"""


@dataclasses.dataclass(frozen=True)
class Displayed:
    """A module configuration whose display is its instance's own, as a custom repr may make it."""

    width: int
    held: object = None

    def __repr__(self) -> str:
        return f"Displayed at {id(self):#x}"


def test_a_rung_key_states_its_modules_configuration_not_their_display():
    """A rung record's key states its modules as plain data (`dew._stated.stated`), not as they print: two
    equal configurations whose displays differ name one record, another width another; a module holding an
    array of JAX's, or a typed PRNG key, by its values, the same values one record and others another."""
    from dew.training.rungs import rung_key

    trainer = lm()
    state, _, _ = trainer.place()

    def key(module):
        return rung_key([module], (state, BATCH), [1, 2], trainer.device_mesh, settings=trainer._settings())

    assert key(Displayed(4)) == key(Displayed(4)) != key(Displayed(8))
    zeros, ones = (key(Displayed(4, held=values)) for values in (jnp.zeros(2), jnp.ones(2)))
    assert zeros is not None and zeros == key(Displayed(4, held=jnp.zeros(2))) != ones
    # A typed PRNG key by its key data, its key type beside it (train 1019's review, F1).
    first, second = (key(Displayed(4, held=jax.random.key(seed))) for seed in (0, 1))
    assert first is not None and first == key(Displayed(4, held=jax.random.key(0))) != second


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
    """An LM whose previews decode through a byte tokenizer's bound `decode`, as `dew train` builds one, keys
    its rung record on the code its step's values run (`dew._code.reached`): an edit of a module none of it
    imports keeps its key, one of the tokenizer's module changes it. Keyed on every file of Dew's (the bound
    method no class of Dew's states), any edit changed it, and every test that trains read every file
    (train 1598: 1,823 rows ran again for one kernel's edit)."""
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
                     variables={"XDG_CACHE_HOME": str(tmp_path)})

    before = keyed()
    assert before is not None
    assert keyed(spare) == before
    assert keyed(tree / "dew" / "data" / "text.py") != before


def shifted_once(batch):
    """A device step of a user's (`dew.data.pipeline.DeviceStep`'s contract): each token one place on in the
    vocabulary, inside the compiled step."""
    return {**batch, "text": (batch["text"] + 1) % 64}


def shifted_twice(batch):
    """`shifted_once`, two places on."""
    return {**batch, "text": (batch["text"] + 2) % 64}


def test_two_runs_of_one_batch_shape_under_two_device_steps_keep_two_rung_records(monkeypatch, tmp_path):
    """A rung record states the device steps its step runs over its batch first (the phase's,
    `PhasePasses.device`): two fits reading one raw batch shape under two device steps keep a record each,
    and a third under the first's steps reads its record (row 15197: the compiler's lookup named no device
    step, so either started at the rung the other recorded)."""
    from affine_run import Replaying

    from dew.data.dataset import Loader

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    rows = Replaying(lambda position: {"text": np.asarray(BATCH["text"])})
    for step in (shifted_once, shifted_twice, shifted_once):
        lm().fit(Loader(lambda partition: rows, None, None, ROWS, device=(step,)), steps=1)
    assert len(list(tmp_path.glob("*.json"))) == 2


SCALE = 2
"""A module setting the wrapped function below reads."""


def autotuned(*failures: str) -> str:
    """A GPU GEMM autotuner's NOT_FOUND message listing `failures`, as XLA's `PickBestConfig` writes it."""
    return ("All configs failed during profiling or were excluded from selection.\n"
            f"Failures ({len(failures)}):\n" + "\n".join(failures))


OUT_OF_MEMORY = "EXECUTION FAILED: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 7.83GiB."
"""A GPU GEMM autotuner's config that ran out of device memory, as XLA's `ConfigRunner` lists it."""


@pytest.mark.parametrize("code, message, refused", [
    ("RESOURCE_EXHAUSTED", "Out of memory while trying to allocate 7.83GiB.", True),
    ("NOT_FOUND", autotuned(OUT_OF_MEMORY, OUT_OF_MEMORY), True),
    # Protobuf's ceiling on the executable's proto, which a compile's audit reached (row 16010).
    ("RESOURCE_EXHAUSTED", "Failed to serialize message: GpuExecutableProto is 2.28GiB, past 2GiB", False),
    ("NOT_FOUND", autotuned(OUT_OF_MEMORY, "COMPILATION FAILED: INTERNAL: ptxas exited non-zero"), False),
], ids=["out of memory", "every autotuned config out of memory", "too large to serialize",
        "an autotuned config that failed to compile"])
def test_a_compile_refused_for_device_memory_is_a_miss_and_any_other_failure_is_not(code, message, refused):
    """A fit candidate's compile XLA refuses for device memory (RESOURCE_EXHAUSTED, or a GPU GEMM autotuner
    whose every config ran out of it) is a miss, which the search keeps and goes on from
    (`compiled_if_it_fits`); any other failure is raised, a program too large to serialize among them, which
    holds no less memory at a rung that holds less (row 16010: it sent a search down the remat ladder)."""
    from dew.training.memory import refused_for_memory

    assert refused_for_memory(code, message) is refused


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
    """What a run pays at its start where its batch does not fit whole (the contract: a single
    trace and compile most often): cold, the plan is the split seen to fit beside the next coarser seen
    to miss, those `between`, each split compiled once at most, no more than the splits there are; warm,
    the plan its cold start recorded (`keep_rung`, beside the compilation cache) is the first candidate,
    one compile, its step the one it runs. The devices' memory lies between the fewest's need and the least
    of the whole batch's and the first's, so both miss: the whole batch's need, its accumulator absent, is
    not the most of every split's."""
    whole, fewer, fewest = (needs(monkeypatch, lm(split=split, width=width)) for split in (1, *between))
    missing = min(whole, fewer)
    assert fewest < missing, (fewest, whole, fewer)
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    free(monkeypatch, (missing + fewest) // 2)
    cold_run, warm = lm(width=width), lm(width=width)
    with Compiles("step") as compiles:
        trained(cold_run, steps=0)
    probes = cold_run.plan["probes"]
    assert cold_run.plan["split"] == between[1], probes
    assert any(probe["split"] == between[0] and not probe["fits"] for probe in probes), probes
    asked = [probe["split"] for probe in probes]
    assert len(set(asked)) == len(asked) <= ROWS and compiles.count <= len(asked), (compiles.count, probes)
    # A warm process: the cold one's record, none of its executables, which no trainer holds past itself.
    with Compiles("step") as compiles:
        trained(warm, steps=0)
    assert compiles.count == 1 and warm.plan["split"] == between[1]


def lowered_and_compiled(run: Callable[[], object]) -> tuple[int, int]:
    """How many times `run` lowered the step (JAX's lowering of `jit(step)`) and compiled it (`Ledger`)."""
    with Ledger("step") as ledger:
        run()
    kinds = [program.kind for program in ledger.programs]
    return kinds.count("lowered"), kinds.count("compiled")


@pytest.mark.parametrize("stated", [False, True], ids=["planned", "remat-stated"])
def test_a_fit_whose_step_fits_only_recomputing_searches_it_once_and_compiles_its_plan_once(monkeypatch,
                                                                                           stated):
    """A 9B decision run's start on two H100s (2026-11-14), and on four (11-15): a step no
    recomputation fits, and 'minimal' does, with room for the state beside it. A fit searches its step
    once, before its state is placed, and its first compile takes that plan: each candidate the search
    asked is lowered once and compiled once, and the plan's executable, compiled once, is the step the
    run takes. It searched twice, the second time from the ladder's foot over the placed state, every
    candidate lowered again (seven candidates, fourteen lowerings; the 9B run's 18 compiles, 71 minutes). A
    run that states the rung its search ends on lowers and compiles its step once."""
    fields = {"seq": LONG, "width": 32, "layers": 4, "split": 4}

    def measured(**more) -> int:
        trainer = lm(**fields, **more)
        return needs(monkeypatch, trainer, lambda: trained(trainer, steps=0, batch=LONG_BATCH))

    recomputing, whole = measured(remat=REMAT_POLICIES["minimal"]), measured()
    # The search runs before the state is placed, beside the step, so the devices hold its bytes free then
    # and lose them as it is placed (`free_until_placed`): 'minimal' fits and no recomputation misses by
    # half their needs' difference either way (JAX 0.12.1's XLA left 123 KB between them, short of the
    # state's 174 KB a reading that holds still counts twice before placing it).
    state, _, _ = lm(**fields).place()
    room = (recomputing + whole) // 2 + placed_bytes(state)
    del state
    free_until_placed(monkeypatch, room)
    trainer = lm(**fields, **({"remat": REMAT_POLICIES["minimal"]} if stated else {}))
    data = Pipeline(Memory({"text": np.asarray(LONG_BATCH["text"])})).repeat().batch(ROWS)
    lowered, compiled = lowered_and_compiled(lambda: trainer.fit(data, steps=1))
    probes = trainer.plan["probes"]
    assert trainer.plan["remat"] is not None and probes[-1]["fits"]
    # Each candidate asked lowered and compiled once at most, the plan's executable the step the run takes;
    # a run that states its rung compiles that alone.
    assert lowered <= len(probes) and compiled <= len(probes), (lowered, compiled, probes)
    assert not stated or (lowered, compiled, len(probes)) == (1, 1, 1), probes
    if not stated:
        assert probes[0]["remat"] is None and not probes[0]["fits"]
        # Only the rungs at or below the plan's recomputation are asked: a step that fits one remat rung
        # up asks what a climb to it asks, no heavier rung that fits and is not taken.
        keys = [tuple(json.dumps(probe[name]) for name in ("split", "remat", "head_tile", "head_fused",
                                                        "xla_defaults", "narrow")) for probe in probes]
        assert len(set(keys)) == len(keys), keys
        order = [None, *(remat_record(policy) for policy in DECODER_REMAT[1:])]
        assert all(order.index(probe["remat"]) <= order.index(trainer.plan["remat"]) for probe in probes), (
            [probe["remat"] for probe in probes])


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
    assert not live - trials.live and int(state.step) == 3, (live - trials.live, trials.live - live,
                                                              holding(live - trials.live))
