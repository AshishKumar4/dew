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
from dew._records import record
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
from dew.state import TrainState
from dew.telemetry.compiles import Compiles, Ledger
from dew.training import Trainer
from dew.training.guided import Trials
from dew.training.memory import FirstRunFailed, first_run, local_devices, memory_record
from dew.training.planning import SEARCHED

ROWS, SEQ = 32, 16
BATCH = {"text": jnp.asarray((np.arange(ROWS * (SEQ + 1)).reshape(ROWS, SEQ + 1) * 7) % 64, jnp.int32)}


def one_device(trainer):
    """`trainer` on one device, whose row shards every split divides."""
    trainer.device_mesh = MeshSpec().build(jax.devices()[:1])
    return trainer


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


def needs(monkeypatch, trainer, run=None):
    """The bytes the step `trainer` compiles first needs beside what a device holds: the headroom that
    compile left of all of LIMIT free, taken from LIMIT. `run` compiles it; None compiles it for BATCH."""
    free(monkeypatch, LIMIT)
    if run is None:
        trained(trainer, steps=0)
    else:
        run()
    return LIMIT - trainer.plan["probes"][0]["headroom"]


def rows_of(x):
    """`x` as a step's microbatch, named as the step names it where it forms it (`distributed.microbatch`)."""
    from jax import ad_checkpoint

    from dew.training.keeping import MICROBATCH_ROWS

    return ad_checkpoint.checkpoint_name(x, MICROBATCH_ROWS)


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


def a_recorded_plan_settles_its_kernel_launches_without_lowering_the_step_for_them():
    """A step's lowering records its kernel launches as it traces them (`tune`), with its plan,
    so each run lowers its step once: the first again only where settling the launches changed
    a config its trace read, and a later run, which settles them from the record first, never.
    A cold start lowers its next split beside its compile, as its plan states (`lowered_beside`,
    row 21339: the cell counted that lowering, another split's, as the step's again)."""
    lowered = []

    def lowering(event, seconds, *, fun_name=None, **_):
        if event == "/jax/core/compile/jaxpr_to_mlir_module_duration" and fun_name == "jit(step)":
            lowered.append(seconds)

    counts, besides = [], []
    settled = _cache.KERNEL_TUNES.get_global()
    jax.monitoring.register_event_duration_secs_listener(lowering)
    try:
        for _ in range(2):
            trained(trainer := lm(), steps=0)
            counts.append(len(lowered))
            lowered.clear()
            changed, settled = _cache.KERNEL_TUNES.get_global() != settled, _cache.KERNEL_TUNES.get_global()
            besides.append(beside := (plan := record(trainer.plan, "plan")).get("lowered_beside"))
            assert beside is None or record(beside, "beside")["split"] != plan["split"], (beside, plan)
            assert counts[-1] == 1 + changed + (beside is not None), (counts, changed, beside)
    finally:
        jax.monitoring.unregister_event_duration_listener(lowering)
    assert counts[1] == 1 and besides[1] is None, (counts, besides)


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


def windowed(directory, split, remat=None, objective=LMObjective, accumulation=1, *,
             seq_len: int = 4, num_layers: int = 2):
    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=num_layers, num_heads=1,
                              mlp_features=16, max_seq_len=max(8, seq_len), remat=remat)
    return one_device(Trainer(objective(model, seq_len=seq_len), optax.adam(1e-2), key=jax.random.key(0),
                              accumulation=accumulation, split=split,
                              layout=Layout(min_shard=1, tolerance=1.0),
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
