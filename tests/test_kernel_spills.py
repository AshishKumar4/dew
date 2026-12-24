"""`compiling.compiled`'s step-down (row 2384): a spilling launch's config refused and its program lowered
afresh at the next, what the run keeps the program lowered then; a program of no template launch
compiles as jit does."""


import collections
import contextlib
import contextvars
import dataclasses
import functools
import gc
import logging
import os
import subprocess
import tempfile
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from lane_environment import DETERMINISTIC_OPS
from generation_support import lowers
from jax.experimental import pallas as pl
from jax.experimental.layout import Format, Layout
from jax.experimental.pallas import triton as pltriton
from jax.sharding import NamedSharding, PartitionSpec
from kernel_compile import Uncounted, _device, paired_inputs, paired_projection
from model_support import attending
from process_support import fresh, keeping_picks

from dew import _devices
from dew.inputs import Field, InputSpec
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation, grouped_matmul, tuning, verdict_store
from dew.nn.kernels.generation import compile_only_gpus, routes
from dew.nn.kernels.options import Fetched, compiled_with, owned_program, program, program_digest, taking
from dew.nn.kernels.templates import assembled, compiling, kernel_names, launch_names, refusals, report, sass
from dew.nn.kernels.templates.gemm.hooks import Hooks
from dew.nn.norms import stream_rms_normalized
from dew.nn.numerics import Numerics
from dew.objectives.lm import LMObjective
from dew.objectives.supervised import Supervised
from dew.telemetry.compiles import Compiles
from dew.training import Layout as StepLayout, Trainer, TrainerAdvanced

ROWS, FEATURES, WIDTH, EXPERTS = 2048, 1024, 2048, 8
"""The experts layer's step (`Experts`, `_paired_step`): its first derived tile, an H100's 128 x 256 x 64,
spills, and its step compiled ahead fits a GPU tier process's pool."""


class Experts(nn.Module):
    """An MoE layer's paired SwiGLU up projection through a launch whose register model misses
    (`kernel_compile.Uncounted`), and a trained scale, so the step differentiates the scale alone. `nonce`
    keeps its step out of every compilation cache, so its compile runs ptxas and reports what it finds."""

    nonce: float = 0.0

    @nn.compact
    def __call__(self, x):
        drawn = nn.initializers.normal(0.02)
        gate, up = (jax.lax.stop_gradient(self.param(name, drawn, (EXPERTS, FEATURES, WIDTH), jnp.bfloat16))
                    for name in ("gate", "up"))
        scale = self.param("scale", nn.initializers.ones, (WIDTH,), jnp.float32)
        if self.is_initializing():
            return jnp.zeros((x.shape[0], WIDTH), jnp.bfloat16) * scale
        inputs = jax.lax.stop_gradient((x + self.nonce).astype(jnp.bfloat16))
        return paired_projection(Uncounted(), inputs, gate, up) * scale


def squared(outputs, batch):
    return jnp.square(outputs.astype(jnp.float32)).mean(axis=-1)


def experts(mesh, nonce: float, ahead=None) -> Trainer:
    """A trainer of `Experts` on `mesh` with a stated layout, its step a device step on any GPU (rows
    8093, 8095: a fresh run streamed a GH200's parameters from the host, its launch holding no config)."""
    return Trainer(Supervised(Experts(nonce), squared, inputs=InputSpec(Field("x", (FEATURES,)))),
                   optax.adam(1e-3), key=0, mesh=mesh, advanced=TrainerAdvanced(ahead=ahead,
                                                                                layout=StepLayout()))


BATCH = {"x": np.zeros((ROWS, FEATURES), np.float32)}


ALIKE_ON_EVERY_BACKEND = pytest.mark.cpu(
    reason="a program's mechanics, alike on every backend: the CPU lane holds it, no GPU part compiles it")
"""A test of how a program compiles, keys and keeps its executables, which JAX does alike on every backend:
the CPU lane runs it, and a GPU tier part skips it, its prepare and its run (rows 8241-8264)."""


COMPILE_ONLY = pytest.mark.cpu(
    reason="compiles for a compile-only GPU, as the CPU lane does: no GPU part holds a GPU to compile it")
"""Compiles for a compile-only GPU, as any host's CPU does: the CPU lane runs it, a GPU tier part skips it
(rows 8300-8308)."""


CERTIFIES_AT_RUN = pytest.mark.compiles_at_run(
    reason="certifies its launches as its call traces, beside or on this host's own GPU, no check-1 site")
"""Certifies its launches as its call traces, on or beside this host's GPU, so no prepare can hold its
compiles (rows 8246, 8247, 8252, 8259, 8260, 8302)."""


@pytest.fixture(name="nonce")
def fresh_compilation_nonce() -> float:
    """A value no earlier run's step was compiled with (`Experts.nonce`)."""
    return float(time.time_ns() % 10**9) / 10**12


def spilled(tmp_path, script: str, *arguments: str):
    """`script`'s last printed JSON from a fresh interpreter over a cache of its own: a process's
    `KernelHash` cache or a warm compilation cache runs ptxas for nothing, so only a cold first compile
    reports a spill."""
    cache = tmp_path / f"cache-{len(list(tmp_path.glob('cache-*')))}"
    return fresh(script, *arguments, cache_dir=cache, flags=os.environ.get("XLA_FLAGS", ""))


AHEAD = """
import json, sys
from test_kernel_spills import BATCH, compile_only_gpus, experts, generation, refusals, report
from dew.training import MeshSpec
from dew.training.ahead import AheadOfTime, compile_ahead, handed

nonce, path, mode, *limits = sys.argv[1:]
previous = AheadOfTime.load(path) if mode == "refused" else None
if previous:
    identity, config, _ = previous.refusals[0]
    foreign = (identity, config, frozenset({("another kernel", None)}))
    refusals.refuse([foreign])
    with generation.assumed(previous.target), handed(previous):
        assert sorted(map(repr, refusals.refused_launches())) == sorted(map(repr, previous.refusals))
    assert foreign in refusals.refusal_snapshot()
    path += ".again"

with refusals.scope():
    if previous:
        refusals.refuse(previous.refusals)
    memory, share = (int(limits[0]), float(limits[1])) if limits else (80 * 2**30, None)
    devices = compile_only_gpus("sm90", 1, memory, share=share)
    ahead = compile_ahead(experts(MeshSpec().build(devices), float(nonce)), BATCH)
    ahead.save(path)
    read = AheadOfTime.load(path).plan
    # Every field must survive serialization. Configs are text on disk.
    misses = [{**vars(miss), "config": repr(miss.config)} for miss in refusals.misses()]
    print(json.dumps([len(ahead.refusals), misses, read["spills"], read["refused"]]))
"""


@COMPILE_ONLY
@lowers("sm90")
def test_a_step_whose_launch_spills_is_compiled_ahead_at_its_next_config(tmp_path, nonce):
    """The plan owns its refusals. A fresh process handed the plan steps past them without
    recording them as misses of its own, then restores that process's earlier refusals."""
    step = str(tmp_path / "step.dew-aot")
    count, misses, read, refused = spilled(tmp_path, AHEAD, str(nonce), step, "fresh")
    assert count == len(refused) > 0 and read == misses and read[0]["stepped"]
    first = read[0]["config"]
    assert refused[0]["config"] == first
    _, again, _, added = spilled(tmp_path, AHEAD, str(nonce), step, "refused")
    assert all(entry["config"] != first for entry in (*again, *added))


def recurrent_ahead(kind: str) -> dict:
    """Qwen3.5-4B's gated delta net layer compiled ahead in a fresh process (`RECURRENT_AHEAD`) for the
    compile-only GPU `kind` names: each program it lowered, each Mosaic GPU kernel lowered afresh, the
    device kind, and whether each certification read its stored verdict."""
    import hashlib

    from jax._src.pallas.mosaic_gpu import lowering as pallas_lowering
    from test_certified_capture import lowering_events
    from token_support import token_rows

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels.generation import chosen
    from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer
    from dew.training import MeshSpec, Trainer
    from dew.training.ahead import compile_ahead

    modules = []
    # The unpipelined entry recurses to install the provider's lowering inputs.
    # Count the actual module builder once per execution, including repeated builds of the same body.
    afresh = pallas_lowering.lower_jaxpr_to_module

    def lowered_afresh(*args, **kwargs):
        lowered = afresh(*args, **kwargs)
        modules.append(hashlib.sha256(str(lowered.module).encode()).hexdigest())
        return lowered

    pallas_lowering.lower_jaxpr_to_module = lowered_afresh
    # Qwen3.5-4B's linear attention: 16 key heads and 32 value heads, each 128 wide, over a row of 4,096
    # tokens (a row of 12,288 certifies the same launches and steps the same config down).
    model = CausalTransformer(vocab_size=64, emb_features=512, num_layers=1, num_heads=4, head_dim=128,
                              mlp_features=512, max_seq_len=4096, dtype="bfloat16",
                              mixer=GatedDeltaNetMixer())
    devices = compile_only_gpus(kind, 1, 80 * 2**30)
    trainer = Trainer(LMObjective(model, 4096), optax.adam(1e-3), key=jax.random.key(0),
                      mesh=MeshSpec().build(devices))
    # Its dense products, norms, SwiGLU and loss on XLA: the launches it certifies are its recurrence's.
    with (chosen(grouped_matmul="xla", rms_norm="xla", swiglu="xla", linear_ce="xla"),
          lowering_events() as (events, reused, _)):
        compile_ahead(trainer, token_rows(64, 1, 4097))
    return {"events": events, "modules": modules, "reused": reused, "kind": devices[0].device_kind,
            "stored": [certification.stored for certification in report.certifications()]}


RECURRENT_AHEAD = """
import json, sys
from test_kernel_spills import recurrent_ahead
print(json.dumps(recurrent_ahead(sys.argv[1])))
"""
"""`recurrent_ahead` in a process of its own, for the compile-only GPU argv[1] names."""


@COMPILE_ONLY
@lowers("sm90")
def test_a_recurrent_step_is_lowered_once_cold_and_once_warm(tmp_path):
    """Cold, the step is lowered once and each launch's configs certified once; warm, over the same cache
    (a GH200's process), the stored verdicts are read and nothing certified (rows 6717, 7308, 7322)."""
    cache = tmp_path / "cache"
    flags = f"{keeping_picks()} {DETERMINISTIC_OPS}"
    warm_on = "NVIDIA GH200 480GB"
    runs = [fresh(RECURRENT_AHEAD, kind, cache_dir=cache, flags=flags) for kind in ("sm90", warm_on)]
    cold, warm = (run["events"] for run in runs)
    modules = runs[0]["modules"]
    assert modules and len(set(modules)) == len(modules), collections.Counter(modules).most_common(3)
    assert [run.count("jit(step)") for run in (cold, warm)] == [1, 1], (cold, warm)
    assert "jit(step)" in runs[0]["reused"], runs[0]["reused"]
    certified = [name for name in cold if name.startswith("jit(certified_")]
    assert certified and len(set(certified)) == len(certified), certified
    assert not [name for name in warm if name.startswith("jit(certified_")], warm
    # Certification's verdicts are the compile target's (`report.verdict_target`): the warm start reads each
    # the cold one compiled, another kind of sm90 (a compile-only GH200) the H100's (rows 6717, 7322: a
    # GH200's run read none of a compile-only H100's verdicts and certified each launch again).
    assert runs[0]["kind"] != runs[1]["kind"] == warm_on, [run["kind"] for run in runs]
    assert runs[0]["stored"] and not any(runs[0]["stored"]), runs[0]["stored"]
    assert runs[1]["stored"] and all(runs[1]["stored"]), runs[1]["stored"]


HANDED = """
import json, sys
import jax
from test_kernel_spills import BATCH, experts
from dew._records import listed, record
from dew.nn.kernels.templates import refusals, report
from dew.training import MeshSpec
from dew.training.ahead import AheadOfTime

nonce, handed = float(sys.argv[1]), sys.argv[2]
here = MeshSpec().build(jax.devices()[:1])
with refusals.scope():
    run = experts(here, nonce, ahead=AheadOfTime.load(handed) if handed else None)
    state = run.fit(BATCH, steps=1, log_every=1)
    first, *_ = listed(record(run.plan, "plan")["probes"], "probes", read=record, what="probes")
    print(json.dumps({"step": int(state.step), "ahead": first["ahead"],
                      "stepped": [miss.stepped for miss in refusals.misses()]}))
"""
"""A run on this host's GPU, in a registry of its own, handed the step compiled ahead at argv[2], or
none where it is empty."""


def a_cached_spilling_run_trains_its_stepped_program(tmp_path, nonce):
    """A restart over the same cache finds the cached spill again and runs the stepped program; other
    compiler flags judge their own program, inheriting no refusal."""
    shared, flags = tmp_path / "cache", os.environ.get("XLA_FLAGS", "")
    first = fresh(HANDED, str(nonce), "", cache_dir=shared, flags=flags)
    again = fresh(HANDED, str(nonce), "", cache_dir=shared, flags=flags)
    assert first["step"] == again["step"] == 1
    assert first["stepped"][:1] == again["stepped"][:1] == [True]
    other = fresh(HANDED, str(nonce), "", cache_dir=shared,
                  flags=f"{flags} --xla_gpu_enable_latency_hiding_scheduler=true")
    assert other["step"] == 1 and other["stepped"][:1] == [True]


@CERTIFIES_AT_RUN
@pytest.mark.gpu(reason="trains a step whose launch spills on this host's H100")
@lowers("sm90")
def test_a_run_steps_its_spilling_launch_down_and_trains(tmp_path, nonce):
    """On an H100, a run whose launch's derived tile spills steps it down once, the miss recorded, and
    trains (row 2384's proof)."""
    trained = spilled(tmp_path, HANDED, str(nonce), "")
    assert trained["step"] == 1 and trained["stepped"][:1] == [True]


@CERTIFIES_AT_RUN
@pytest.mark.gpu(reason="hands a step compiled ahead for the canonical H100 to a run on this host's H100")
@lowers("sm90")
def test_a_run_handed_a_step_compiled_ahead_for_the_canonical_h100_takes_it_on_one_of_its_multiprocessors(
        tmp_path, nonce):
    """A run handed a step compiled ahead for the canonical H100 trains from it where this H100 counts 132
    multiprocessors (ledger 2453); one counting others refuses it (row 3606), as does a plan of more
    memory than its GPU holds (row 12193)."""
    from dew._devices import allocator_limit, pool_share

    step = str(tmp_path / "step.dew-aot")
    # The memory and share whose allocator limit is this GPU's own at the run's share, at most.
    limit, share = jax.devices()[0].memory_stats()["bytes_limit"], pool_share()
    memory = int(limit / share)
    assert allocator_limit(memory, share) <= limit
    spilled(tmp_path, AHEAD, str(nonce), step, "fresh", str(memory), str(share))
    canonical = generation.gpu_target("sm90").multiprocessors
    if generation.device_target(jax.devices()[0]).multiprocessors != canonical:
        from dew.training.ahead import AheadOfTime, handed

        with pytest.raises(ValueError), handed(AheadOfTime.load(step)):
            pass
        return
    handed = spilled(tmp_path, HANDED, str(nonce), step)
    assert handed["step"] == 1 and handed["ahead"] is True


@ALIKE_ON_EVERY_BACKEND
def test_a_program_runs_the_executable_its_calls_kernel_choice_traces():
    """A program keys its executables as jit does: under the fast forms and then the accurate ones
    (`generation.run_precision`) it compiles each on its first call (a spilling launch a step down, as on
    a GH200) and nothing on its second, each computing what jit does."""
    query = jax.random.normal(jax.random.key(0), (1, 16, 2, 8))

    def attend(query):
        return scaled_dot_product_attention(query, query, query, causal=True)

    run, reference = program(attend), jax.jit(attend)
    outputs = {}
    for form in ("fast", "accurate", "fast", "accurate"):
        with generation.run_precision(Numerics(forms=form)):
            with Compiles("attend") as compiles:
                actual = run(query)
            if form not in outputs:
                assert compiles.count
                outputs[form] = reference(query)
            else:
                assert not compiles.count
            np.testing.assert_array_equal(actual, outputs[form])


@ALIKE_ON_EVERY_BACKEND
def test_a_released_program_drops_its_executables_and_compiles_again():
    """A release retires live and pending programs without removing subsequent reservations."""
    from dew.nn.kernels import options

    run = program(lambda x: jnp.sin(x) * 2)
    x = jnp.arange(8.0)
    first = run(x)
    held = weakref.ref(run.executable(x))
    options.release()
    gc.collect()
    assert held() is None
    np.testing.assert_array_equal(run(x), first)

    run.released()
    with options.keeping(lambda *_: run.released()), options.collecting():
        run(x)
    assert not run.keeps()

    def warm():
        with options.compiled_together():
            run(x)

    with pytest.raises(InterruptedError), options.compiled_together():
        run(x)
        run.released()
        contextvars.Context().run(warm)
        raise InterruptedError
    with Compiles(None) as reused:
        np.testing.assert_array_equal(run(x), first)
    assert not reused.count


@ALIKE_ON_EVERY_BACKEND
def test_a_programs_calls_of_two_shapes_compile_at_once_from_two_threads():
    """A lock over the full compile would stop both traces reaching the barrier."""
    met = threading.Barrier(2, timeout=30)

    def doubled(x):
        met.wait()
        return x * 2

    with ThreadPoolExecutor(2) as pool:
        outputs = list(pool.map(program(doubled), (jnp.ones(2), jnp.ones(3))))
    np.testing.assert_array_equal(outputs[1], jnp.full(3, 2.0))


@refusals.scope()
def _competing(two, *, reselect, spill):
    """A peer stages A while the batch owns B and the process changes back to B before publication."""
    from dew import _cache, _facts
    from dew.nn.kernels.options import compiled_passes

    current = 1

    @_facts.traced_fact
    def offset():
        return current

    def subtract(x):
        amount = offset()
        if spill and amount == 2:
            refusals._refused_launch("second", "tile", {"kernel"})
        return x - amount

    shift = owned_program(subtract)
    staged, enter = threading.Barrier(2, timeout=30), _cache.carried()
    joining = contextvars.copy_context()

    def borrow():
        with enter():
            shift(two)
        staged.wait()

    def alternate():
        nonlocal current
        current = 2
        # Only B sees its own refusal. The peer joins the original reservation.
        with refusals.scope():
            shift(two)
        current = 1
        waiting.append(pool.submit(joining.run, compiled_passes, [borrow]))
        staged.wait()
        if reselect:
            shift(two)
        current = 2  # A late trace of the peer's call would get B.

    waiting = []
    with ThreadPoolExecutor(1) as pool:
        [original], [middle, *last] = compiled_passes((lambda: shift(two), alternate))
        [peer], = waiting[0].result()
    for call in (original, *last, peer):
        np.testing.assert_array_equal(call.executable(two), two - 1)
    np.testing.assert_array_equal(middle.executable(two), two - 2)
    if reselect:
        current = 1
        assert original.executable is last[0].executable is peer.executable is shift.executable(two)
    else:
        assert shift.executable(two) is middle.executable


@ALIKE_ON_EVERY_BACKEND
def test_calls_compiled_together_run_their_executables_after_and_compile_nothing_more():
    """Only identical signatures with matching facts share a warm-up and its executable."""
    from dew.nn.kernels.options import collecting, compiled_passes, compiled_together, keeping, shapes_of

    run, other = program(lambda x: x * 2 + 1), program(jnp.sin)
    nested = program(lambda x: x - 1)
    two, three, four, five = (jnp.ones(n) for n in range(2, 6))

    with Compiles(None) as compiles, compiled_together():
        shapes = [run(two), run(three), other(four), run(two)]
    assert [(s.shape, s.dtype) for s in shapes] == [((n,), jnp.float32) for n in (2, 3, 4, 2)]
    assert compiles.count == 3
    committed = jax.device_put(two, jax.devices()[0])
    reference = run(committed)
    repeated = []
    with Compiles(None) as again:
        outputs = [run(two), run(three), other(four)]
        with keeping(lambda held, *_: repeated.append(held.called)):
            first, second = compiled_passes((lambda: run(two), lambda: run(shapes_of(committed))))
    assert first[0].executable is not second[0].executable
    warmed = second[0].outputs
    assert isinstance(warmed, jax.ShapeDtypeStruct)
    assert not repeated and not again.count and warmed.sharding == reference.sharding
    np.testing.assert_array_equal(outputs[1], jnp.full(3, 3.0))
    np.testing.assert_array_equal(outputs[2], jnp.sin(jnp.ones(4)))
    with Compiles(None) as joined, compiled_together():
        with pytest.raises(ValueError):
            compiled_passes((lambda: nested(five),))
        nested(five)
        with compiled_together():
            nested(five)
    assert joined.count == 1

    _competing(two, reselect=True, spill=False)
    _competing(two, reselect=True, spill=True)
    _competing(two, reselect=False, spill=False)

    # A fact reader can resolve another call, as a peer would, between looking
    # for the exact snapshot and checking variants under the new refusals.
    from dew import _facts

    reading = []

    @_facts.traced_fact
    def amount():
        if reading:
            reading.pop()
            shift(two)
        return current

    shift = owned_program(lambda x: x + amount())
    with refusals.scope():
        refusals.refuse([("unrelated", "tile", {"other"})])
        current = 2
        with collecting():
            shift(two)
        current = 1
        with refusals.scope(), collecting() as fresh:
            shift(two)
        reading.append(True)
        with collecting() as reused:
            shift(two)
        assert not reading and list(reused.live.values()) == list(fresh.live.values())

    def update(cell):
        cell[...] += 1

    def read(cell):
        update(cell)
        return cell[...] * 2

    cell = jax.new_ref(two)
    write, step = program(update), program(read)
    assert write(cell) is None
    lowered = step.lower(cell)
    sent = lowered.compile()
    with taking({program_digest(lowered, step.options): lambda: sent}), compiled_together():
        assert write(cell) is None
        assert step(cell).shape == two.shape and not step.keeps()
    assert step.resolved(cell)[0] is sent
    np.testing.assert_array_equal(step(cell), jnp.full(2, 6.0))
    with collecting():
        assert write(cell) is None
        assert step(cell).shape == two.shape
    np.testing.assert_array_equal(cell[...], jnp.full(2, 3.0))


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class Slots:
    """A state of two arrays, as a server's resident slots are, placed by a tree of its own shape."""

    rows: jax.Array
    columns: jax.Array


@ALIKE_ON_EVERY_BACKEND
def test_a_program_donates_its_state_and_places_it_by_a_tree_of_formats():
    """A server's state program (row 3327) donates its state (`donate_argnums`, `donate_argnames`) and places
    arguments and results by a tree of formats of the state's structure, each array in its format's layout."""
    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    formats = Slots(Format(Layout((0, 1)), sharding), Format(Layout((1, 0)), sharding))

    def stepped(slots: Slots, scale):
        return Slots(slots.rows + scale, slots.columns * scale)

    run = program(stepped, donate_argnums=0, in_shardings=(formats, None), out_shardings=formats)
    slots = Slots(jax.device_put(jnp.ones((2, 3)), formats.rows),
                  jax.device_put(jnp.ones((2, 3)), formats.columns))
    stepped_slots = run(slots, 2.0)
    assert slots.rows.is_deleted() and slots.columns.is_deleted()
    assert [leaf.format.layout.major_to_minor for leaf in (stepped_slots.rows, stepped_slots.columns)] == [
        (0, 1), (1, 0)]
    np.testing.assert_array_equal(np.asarray(stepped_slots.rows), np.full((2, 3), 3.0))
    named = program(lambda scale, slots: stepped(slots, scale), donate_argnames="slots",
                    out_shardings=formats)
    again = named(2.0, slots=stepped_slots)
    assert stepped_slots.rows.is_deleted() and stepped_slots.columns.is_deleted()
    np.testing.assert_array_equal(np.asarray(again.columns), np.full((2, 3), 4.0))


@ALIKE_ON_EVERY_BACKEND
def test_a_program_is_its_jit_within_another_trace_and_keys_its_statics_as_jit_does():
    """Within `jax.grad`, `jax.vmap` or an enclosing jit a program is its jit, and under `jax.disable_jit`
    Python; alone it keys a static argument by type and value as jit does (True and 1 are two programs),
    and keeps dynamic an argument its jit takes as one though named both static position and name."""
    squared = program(lambda x: x * x)
    assert jax.grad(squared)(3.0) == 6.0
    np.testing.assert_array_equal(jax.vmap(squared)(jnp.arange(3.0)), jnp.arange(3.0) ** 2)
    assert jax.jit(lambda x: squared(x) + 1)(2.0) == 5.0
    assert jax.jit(lambda x: program(lambda: x * x)())(2.0) == 4.0
    with jax.disable_jit():
        assert program(lambda x: x if x > 0 else -x)(-1.0) == 1.0

    def scaled(x, flag):
        return x * 2 if type(flag) is bool else x * 3

    keyed = program(scaled, static_argnums=1)
    named = program(scaled, static_argnums=(), static_argnames="flag")
    x, flag = jnp.ones(2), True
    np.testing.assert_array_equal(keyed(x, flag), x * 2)
    np.testing.assert_array_equal(keyed(x, 1), x * 3)
    np.testing.assert_array_equal(named(x, 2.0), x * 3)
    # An array in another layout is another program's argument, as jit keys it.
    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    rows, columns = (jax.device_put(jnp.arange(6.0).reshape(2, 3), Format(Layout(order), sharding))
                     for order in ((0, 1), (1, 0)))
    doubled = program(lambda x: x * 2)
    np.testing.assert_array_equal(doubled(rows), doubled(columns))
    # A typed key array, which states no layout, keys by its sharding.
    drawn = program(lambda key: jax.random.normal(key, (2,)))
    np.testing.assert_array_equal(drawn(jax.random.key(0)), jax.random.normal(jax.random.key(0), (2,)))


def _field(number: int, value: bytes | int) -> bytes:
    """One protobuf field: a varint, or bytes length-delimited."""
    def varint(n: int) -> bytes:
        out = b""
        while True:
            out += bytes([(n & 0x7F) | (0x80 if n > 0x7F else 0)])
            n >>= 7
            if not n:
                return out

    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    return varint(number << 3 | 2) + varint(len(value)) + value


def _cubin(registers: int, frame: int) -> bytes:
    """An ELF holding one `.nv.info` section stating a kernel's registers and stack frame, as a cubin does."""
    import struct

    names = b"\0.shstrtab\0.nv.info\0"
    info = b"".join(struct.pack("<BBHII", 0x04, attribute, 8, 0, value)
                    for attribute, value in ((0x2F, registers), (0x11, frame)))
    sections_at = 64 + len(names) + len(info)
    header = (b"\x7fELF\x02\x01\x01" + b"\0" * 9
              + struct.pack("<HHIQQQIHHHHHH", 2, 190, 1, 0, 0, sections_at, 0, 64, 0, 0, 64, 3, 1))
    sections = [struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, 64, len(names), 0, 0, 1, 0),
                struct.pack("<IIQQQQIIQQ", 11, 0x70000000, 0, 0, 64 + len(names), len(info), 0, 0, 4, 0)]
    return header + names + info + b"".join(sections)


def _kernel_proto(name: str, registers: int, frame: int) -> bytes:
    """MosaicGpuKernelProto wire fixture (jaxlib/mosaic/gpu/mosaic_gpu.proto). The reader accepts
    the same record on builds with a Python descriptor and ones exposing only a native reader."""
    return (_field(1, 4) + _field(8, _cubin(registers, frame))
            + _field(9, f"{name}_mosaic_gpu_kernel".encode()) + _field(10, 1024))



def _thunk(calls: int, kernels: list[bytes]) -> bytes:
    """A thunk's proto naming `calls` Mosaic GPU custom calls, each kernel proto in a message of its own."""
    return b"".join(_field(2, _field(1, b"mosaic_gpu_v2")) for _ in range(calls)) + b"".join(
        _field(3, _field(5, kernel)) for kernel in kernels)


def _templated(**fields):
    """A one-layer decoder in bfloat16, its attention the template's under its tests (`attending`): its
    forward selects and reports kernels, a draw's premise."""
    from dew.registry import models

    return models.build("causal_transformer", **{"vocab_size": 260, "emb_features": 128, "num_layers": 1,
                                                  "num_heads": 2, "num_kv_heads": 1, "head_dim": 64,
                                                  "mlp_features": 256, "max_seq_len": 32, "dtype": "bfloat16",
                                                  **fields})


def _drawn_objectives():
    """Every objective with its decoder and the decoder's share of its initialized variables."""
    from dew.data.text import ByteTokenizer
    from dew.decision import DecisionObjective, Specials
    from dew.decision.layout import SegmentLayout
    from dew.objectives.distillation import DistillationObjective
    from dew.objectives.rl import PPOObjective, ValueHead

    model = _templated()
    lm = LMObjective(model, 31)
    teacher = LMObjective(_templated(emb_features=256, mlp_features=512, head_dim=128), 31)
    for objective in (lm, PPOObjective(model, 31, critic=ValueHead(_templated())),
                      DistillationObjective(lm, teacher, features=((0, 0),), beta=0.5)):
        yield objective, model, objective.model_variables
    layout = SegmentLayout.state_first_row(max_len=32, head_max_len=24, option_tokens=6)
    specials = Specials(None, 10, 0, "\x00", 255)
    decision = DecisionObjective(model, tokenizer=ByteTokenizer(), specials=specials, layout=layout)
    yield decision, model, lambda tree: {name: part["backbone"] for name, part in tree.items()}


def _check_draw(model, draw):
    with routes() as drawn_routes:
        variables = jax.eval_shape(lambda: draw(jax.random.key(0)))
    with routes() as applied_routes:
        jax.eval_shape(model.apply, variables, jax.ShapeDtypeStruct((2, 32), jnp.int32))
    assert not drawn_routes, drawn_routes
    assert applied_routes, "the same decoder must select kernels when applied"


@attending("template")
def test_an_objectives_draw_of_its_variables_selects_no_kernel():
    """Drawing variables and reading their axes must bypass kernel selection for each objective."""
    for objective, model, decoder in _drawn_objectives():
        _check_draw(model, lambda key, obj=objective, take=decoder: take(obj.initializer(key)))
        with routes() as axes_routes:
            axes = objective.parameter_axes
        assert axes and not axes_routes, (type(objective), axes_routes)


@attending("template")
def test_a_models_abstract_draw_selects_no_kernel():
    """Abstract initialization of a pretrained model must not certify launches (row 15392)."""
    from dew.interop.drawn import initialized

    model = _templated()
    _check_draw(model, functools.partial(initialized, model))


@ALIKE_ON_EVERY_BACKEND
def test_a_draw_within_a_draw_takes_the_draws_program():
    """A nested draw is the outer draw to JAX's caches, which key on whether a thread draws, not how deep:
    a probe's draw and a trainer start's take one program (row 12092; row 12256: the CPU lane's)."""
    from dew.nn.kernels.generation import drawing
    from dew.telemetry import compiles

    def drawn_scale(x):
        return x * 2.0 + 1.0

    draw = jax.jit(drawn_scale)
    with drawing():
        cold = draw(jnp.arange(3.0))
    with compiles.Compiles("drawn_scale") as again, drawing(), drawing():
        warm = draw(jnp.arange(3.0))
    assert not again.programs, again.programs
    np.testing.assert_array_equal(np.asarray(warm), np.asarray(cold))


def test_a_thunk_whose_kernel_binary_is_missing_refuses_rather_than_reading_as_no_spill(capfd):
    """A valid envelope carries binary bytes in field five. No native UTF-8 parser should read them."""
    kernels = [_kernel_proto("dew_gmm__l0123456789", 168, 0), _kernel_proto("dew_tgmm", 255, 344)]
    both = assembled.carried_entries([("", _thunk(2, kernels))])
    errors = capfd.readouterr().err
    assert not errors, errors
    read = [(k.kernel, k.launch, k.registers, k.frame, k.shared) for k, _ in both]
    assert read == [("dew_gmm", "0123456789", 168, 0, 1024), ("dew_tgmm", None, 255, 344, 1024)]
    with pytest.raises(ValueError):
        assembled.carried_entries([("", _thunk(2, [_kernel_proto("dew_gmm", 168, 0)]))])


@COMPILE_ONLY
def test_a_programs_spilling_triton_launch_is_recorded_with_no_mosaic_kernel_beside_it():
    """A program of one Pallas-Triton launch, no Mosaic GPU kernel in it, compiled for a compile-only H100:
    its launch's spill (a row softmax of a 64 x 512 block at one warp, 1024 values a thread) is read from its
    binary and recorded as any template launch's is (`refusals.misses`), whatever kernels share its program
    (row 3960: the compile read binaries only beside a Mosaic kernel). The 9B's stream norm, 4096 wide, and
    its reverse at their derived configs spill nothing (row 16057: its reverse's four warps spilled)."""

    def softmax(x_ref, o_ref):
        x = x_ref[...]
        exponentials = jnp.exp(x - jnp.max(x, axis=1, keepdims=True))
        o_ref[...] = exponentials / jnp.sum(exponentials, axis=1, keepdims=True)

    def normed(*operands):
        return sum(jnp.sum(out.astype(jnp.float32)) for out in stream_rms_normalized(
            *operands, 1e-6, jnp.bfloat16, scale_offset=False, scale_after_cast=False, fp32_statistics=True,
            implementation="pallas"))

    lowered, devices = _triton_launch(softmax, (64, 512), "dew_softmax__l0123456789", warps=1)
    rows, scale = (jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=NamedSharding(devices, PartitionSpec()))
                   for shape in ((4128, 4096), (4096,)))

    def norm():
        return jax.jit(jax.grad(normed, argnums=(0, 1, 2))).trace(rows, rows, scale).lower()

    with _on_an_h100(devices, certifying=False):
        compiling.compiled(lowered(), relower=lowered)
        compiling.compiled(norm(), relower=norm)
        missed = [(miss.kernel, miss.spilled > 0) for miss in refusals.misses()]
    assert missed == [("dew_softmax", True)]


@COMPILE_ONLY
def test_a_compiled_program_whose_binaries_cannot_be_read_is_uninspected():
    """A program whose binaries cannot be read (XLA refusing to serialize past protobuf's 2 GiB) raises
    `report.Uninspected`, its cause the reading's error and no miss recorded: neither spilling nothing
    nor refused, as `compiling.out_of_device_memory` reads it."""
    def doubled(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 2

    lower, devices = _triton_launch(doubled, (64, 128), "dew_doubled__l0123456789", warps=4)
    refusal = jax.errors.JaxRuntimeError(
        "RESOURCE_EXHAUSTED: Failed to serialize message xla.gpu.GpuExecutableProto: larger than 2GiB")

    def unreadable(executable):
        raise refusal

    with _on_an_h100(devices, certifying=False):
        lowered = lower()
        with pytest.raises(report.Uninspected) as raised:
            report.kept(lowered, relower=lambda: lowered, read=unreadable)
        assert raised.value.__cause__ is refusal and not isinstance(raised.value, jax.errors.JaxRuntimeError)
        assert not refusals.misses()


def _triton_launch(kernel, shape: tuple[int, int], name: str, *, warps: int):
    from kernel_compile import lowered_for

    block = jax.ShapeDtypeStruct(shape, jnp.float32)
    program = pl.pallas_call(kernel, out_shape=block, grid=(1,), name=name,
                             compiler_params=pltriton.CompilerParams(num_warps=warps, num_stages=1))
    return functools.partial(lowered_for, program, (block,), "sm90"), _device("sm90")


def _paired(launch):
    devices = _device("sm90")
    return (devices, functools.partial(paired_projection, launch),
            paired_inputs(devices, ROWS, FEATURES, WIDTH, EXPERTS))


def _paired_step(launch):
    """A fresh jit for each relowering so JAX sees the current refusal snapshot."""
    devices, step, operands = _paired(launch)

    def lower():
        def stepped(x, gate, up):
            return step(x, gate, up)
        return jax.jit(stepped).lower(*operands)

    return devices, lower


@contextlib.contextmanager
def _on_an_h100(devices, *, certifying: bool = True, store: bool = False):
    """A refusals scope of its own on `devices`' compile-only H100 mesh, its launches certified on that GPU
    where `certifying`, over a verdict store of its own where `store` (row 12915: a host's store answers)."""
    with contextlib.ExitStack() as stack:
        if store:
            apart = stack.enter_context(tempfile.TemporaryDirectory())
            stack.enter_context(verdict_store.verdicts_kept_in(apart))
        stack.enter_context(refusals.scope())
        stack.enter_context(generation.assumed("sm90"))
        if certifying:
            stack.enter_context(refusals.certifying(devices.devices.flat[0]))
        stack.enter_context(jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90")))
        yield


class TwiceUncounted(Uncounted):
    """`Uncounted`, its widest tiles its only ones until a compile has refused two of its configs: a launch
    whose model misses at two configs in turn."""

    misses = 2


@COMPILE_ONLY
@lowers("sm90")
def test_a_launch_spilling_at_two_configs_steps_down_alone_and_its_program_compiles_whole_once_more():
    """A program of one launch whose kernel spills at its first two configs, compiled for a compile-only H100
    (`compiling.compiled`) with its launches certified there (`refusals.certifying`, as a process on an H100
    certifies them on its own): each config is refused as the launch compiles alone before its program
    traces (`report.certified`), and the program compiles whole once, at the config that holds, where a
    step-down after its compile compiled it whole each step (row 5359: most of a step-down's time on an
    sm100 step); the program kept spills nothing, as the launch's last step alone did not: a kernel's code
    alone is its code in the program, the fact certification rests on."""
    devices, lowered = _paired_step(TwiceUncounted())
    with _on_an_h100(devices), Compiles("stepped") as compiles:
        compiling.compiled(lowered(), relower=lowered)
        misses = refusals.misses()
    assert [miss.stepped for miss in misses] == [True, True], misses
    assert len({miss.config for miss in misses}) == 2 and all(miss.spilled for miss in misses), misses
    assert compiles.count == 1


class UncountedTwice(Uncounted):
    """`Uncounted` as a launch of its own identity: a process certifies a launch once (`report._CERTIFIED`),
    so one an earlier test certified would read its verdict, its retry never taken."""


@COMPILE_ONLY
@lowers("sm90")
def test_a_launch_taken_in_two_recordings_of_one_aside_block_records_its_miss_in_each():
    """A program lowered twice in one aside block, each in its own recording, takes the queued launch's
    replay the second time and records its stepped miss in both (row 12007). Its launch is its own
    (`UncountedTwice`), as `Uncounted` was certified by the test before."""
    devices, lowered = _paired_step(UncountedTwice())
    queued: list[refusals.Recorded] = []

    def twice():
        for _ in range(2):
            with refusals.recording() as recorded:
                queued.append(recorded)
                value = lowered()
        return value

    retries = []

    def retraced():
        retries.append(1)
        return lowered()

    with _on_an_h100(devices, store=True):
        refusals.lowered_aside(twice, retraced, lambda value: value)
        misses = refusals.misses()
    assert misses and all(miss.stepped for miss in misses) and retries, (misses, retries)
    assert [tuple(recorded.missed) for recorded in queued] == [misses, misses], queued


class SpillingOnly(Uncounted):
    """`Uncounted`'s first tile alone, which spills in every compile, and no tile once a compile refused it: a
    launch whose every legal config spills."""

    def candidate(self, ba, config, target):
        return Uncounted.candidate(self, ba, config, target) and not refusals.refused_launches()


@COMPILE_ONLY
@lowers("sm90")
def test_a_program_whose_launch_spills_at_every_config_left_is_refused_not_kept():
    """A program whose launch spills at every config its derivation has, compiled for a compile-only H100
    (`compiling.compiled`) with its launches certified there (`refusals.certifying`, as a process on an H100
    certifies them on its own): the compile raises (`refusals.Exhausted`) and keeps no executable, as a
    derived kernel never spills (docs/design/kernel-templates.md), its misses recorded as not stepped, its
    launch having no config to step to (row 6162)."""
    devices, lowered = _paired_step(SpillingOnly())
    with _on_an_h100(devices):
        with pytest.raises(refusals.Exhausted):
            compiling.compiled(lowered(), relower=lowered)
        misses = refusals.misses()
    assert misses and not any(miss.stepped for miss in misses), misses


class Unread(Uncounted):
    """`Uncounted` reading none of its refusals, stating none it offers again: one not taken (row 16057)."""

    def remaining(self, ba):
        # Its offer read under no refusal: the first, spilling tile, whatever a compile refused.
        with refusals.reading(()):
            return super().remaining(ba)


class Reoffered(Unread):
    """`Unread`, as a block no refusal is read for (`norm_swiglu._Rows`'): past its first tile's refusal it
    offers that tile again (`tuning.KernelOp.keeps`)."""

    def keeps(self, ba, config):
        # Its tiles derived from its operands' shapes alone, as a row block's are.
        return self.offered_again(ba, config)


class ReofferedUntilAnother(Reoffered):
    """Only read refusals once a second tile has also been refused."""

    def remaining(self, ba):
        if len(refusals.refused_launches()) < 2:
            return super().remaining(ba)
        return Uncounted.remaining(self, ba)


@COMPILE_ONLY
@lowers("sm90")
def test_a_kept_refusal_is_kept_no_longer_once_its_launch_is_refused_at_another_tile():
    """A program whose launch's first tile spills and whose derivation offers it again
    (`ReofferedUntilAnother`), lowered with its launches certified aside on a compile-only H100: the refusal
    is kept, so the program is not lowered afresh past it (`refusals.refused_in`); once the launch is refused
    at another tile too (a handed plan's refusal, `refusals.refuse`), after which its derivation steps past
    both, the program launching the first tile is lowered afresh past it again (row 5556)."""
    devices, lowered = _paired_step(ReofferedUntilAnother())
    with _on_an_h100(devices, store=True):
        program = refusals.lowered_aside(lowered, lowered, lambda value: value)
        [(identity, tile, kernels)] = refusals.refusal_snapshot()
        assert not refusals.refused_in(program)
        refusals.refuse([(identity, dataclasses.replace(tile, block_n=128), kernels)])
        assert refusals.refused_in(program) == {(identity, tile)}


class UncountedOwned(Uncounted):
    """`Uncounted` as a launch of its own identity, certified first by its own test."""


@COMPILE_ONLY
@lowers("sm90")
@pytest.mark.parametrize("launch", [Reoffered(), UncountedOwned(), Unread()],
                         ids=["offered-again", "stepping", "untaken"])
def test_a_launch_whose_derivation_offers_its_refused_tile_again_traces_its_program_once(launch, caplog):
    """Where a spilling launch's derivation offers its refused tile again (`Reoffered`), the refusal is kept
    and its function traced once, its spill the program's one miss (row 5556); where it steps past it
    (`Uncounted`), its fresh trace takes the next tile; where it reads its refusal not (`Unread`), the
    refusal is kept and named once, a second program launching it traced once (row 16057)."""
    devices, stepped, operands = _paired(launch)
    traced = []

    def counted(x, gate, up):
        traced.append(1)
        return stepped(x, gate, up)

    caplog.set_level(logging.WARNING)
    with _on_an_h100(devices, store=True):
        owned_program(counted).compiled(*operands)
        first = len(traced)
        if type(launch) is Unread:
            owned_program(lambda x, gate, up: jax.tree.map(lambda each: 2 * each, counted(x, gate, up))
                          ).compiled(*operands)
        misses = refusals.misses()
    # The first tile's misses alone, each spilling.
    assert misses and len({repr(miss.config) for miss in misses}) == 1, misses
    assert all(miss.spilled for miss in misses), misses
    untaken = [record for record in caplog.records if "did not take" in record.getMessage()]
    stepped = [miss.stepped for miss in misses]
    if isinstance(launch, Reoffered):
        assert len(traced) == 1 and not any(stepped) and not untaken, (traced, misses, untaken)
    elif isinstance(launch, Unread):
        assert first > 1 and len(traced) == first + 1 and len(untaken) == 1 and not any(stepped), traced
    else:
        assert len(traced) > 1 and all(stepped), (traced, misses)


class UncountedStepped(Uncounted):
    """`Uncounted` as a launch of its own identity, certified first by its own test."""


@pytest.fixture(scope="module")
def stepped_projection(tmp_path_factory):
    """Both traces start from the same compiled spill. Build under the test's active oracle settings."""
    @functools.cache
    def prepare():
        store = str(tmp_path_factory.mktemp("stepped"))
        op = UncountedStepped()
        devices, step, operands = _paired(op)
        with verdict_store.verdicts_kept_in(store), _on_an_h100(devices):
            owned_program(step).compiled(*operands)
            [(_, tile, _)] = refusals.refusal_snapshot()
        pinned = functools.partial(paired_projection, op.replace(config=tile))
        return store, devices, operands, step, pinned

    return prepare


@COMPILE_ONLY
@lowers("sm90")
@pytest.mark.parametrize("given", [False, True], ids=["derived", "given-then-derived"])
def test_a_trace_stepping_past_its_own_launchs_refusal_is_traced_once_unless_it_launched_it(
        given, stepped_projection):
    """Reading an earlier refusal needs no retrace unless this program launched the refused tile."""
    store, devices, operands, step, pinned = stepped_projection()
    traced = []

    def added(x_ref, o_ref):
        o_ref[...] = x_ref[...] + 1.0

    def counted(x, gate, up):
        traced.append(1)
        # Give the refused tile first, then derive a tile beside an unrelated Pallas call.
        launched = pinned(x, gate, up) if given else 0
        unlaunched = pl.pallas_call(added, out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32),
                                    compiler_params=pltriton.CompilerParams(num_warps=1, num_stages=1))(
            jnp.zeros((16, 128), jnp.float32))
        return launched + step(x, gate, up), unlaunched

    with verdict_store.verdicts_kept_in(store), _on_an_h100(devices):
        with pytest.raises(tuning.Unpinnable) if given else contextlib.nullcontext():
            owned_program(counted).trace(*operands)
        refused = refusals.refusal_snapshot()
    assert len(refused) == 1 and len(traced) == (2 if given else 1), (refused, traced)


@ALIKE_ON_EVERY_BACKEND
def test_a_refusal_another_thread_records_as_a_trace_reads_it_retraces_the_program_though_it_launches_none():
    """A trace reading a launch's refusals to choose a path that launches nothing of it
    (`refusals.refusals_of`, as a fusion reads legality) is traced again under another thread's refusal and
    runs the path it chooses: only a trace answers it (`refusals.refusals_held`)."""
    identity = "a launch the program reads and never launches"
    traced, asked, refused = [], threading.Event(), threading.Event()

    def other(context):
        if asked.wait(60):
            context.run(refusals._refused_launch, identity, "tile", {"kernel"})
            refused.set()

    def stepped(x):
        traced.append(1)
        chosen = bool(refusals.refusals_of(identity))
        if not asked.is_set():
            asked.set()
            assert refused.wait(60), "the other thread recorded no refusal"
        return x + 1.0 if chosen else x * 2.0

    with refusals.scope():
        thread = threading.Thread(target=other, args=(contextvars.copy_context(),))
        thread.start()
        result = owned_program(stepped)(jnp.full(4, 3.0, jnp.float32))
        thread.join(60)
    assert (len(traced), float(result[0])) == (2, 4.0), (traced, result)


class TwoKernels(grouped_matmul.MosaicGmm):
    """The grouped forward launching its kernel again over half its rows: one launch of two Mosaic GPU
    kernels of the one name its launch gives them (`launch_names.named`)."""

    @functools.wraps(grouped_matmul.MosaicGmm._fwd)  # its binding reads its forward's signature
    def _fwd(self, tokens, kernel, sizes, *args, **kwargs):
        whole, residuals = super()._fwd(tokens, kernel, sizes, *args, **kwargs)
        half, _ = super()._fwd(tokens[: tokens.shape[0] // 2], kernel, sizes // 2, *args, **kwargs)
        # One output: no several outputs' forms (`Hooks.out_forms`) bound.
        assert isinstance(whole, jax.Array) and isinstance(half, jax.Array)
        return whole.at[: half.shape[0]].add(half), residuals


@COMPILE_ONLY
@lowers("sm90")
def test_two_kernels_of_one_launch_are_two_names_each_certified_on_its_own(tmp_path):
    """A launch of two kernels its template names alike (the grouped forward and its re-launch over half its
    rows, both `dew_gmm`, as a training call's keys-alone re-forming beside its weighted launch were both
    `recurrence_weighted`) is two names, each kernel's form apart (`refusals.forming`: the half call's shape),
    so a start certifying it on a compile-only H100 reads each kernel's evidence on its own
    (`report.certified`, whose read of one, the names alike, missed the other's 8-byte spill) and a step-down
    compiles each alone (`lowered.compiled_alone`)."""
    from jax._src.pallas.mosaic_gpu import lowering_provider

    from dew.algebra import terms
    from dew.nn.kernels.lowered import compiled_alone, kernel_calls
    from dew.nn.kernels.templates.kept_lowerings import PallasLowerings

    written = []

    class Capture:
        def lookup(self, request):
            return None

        def store(self, request, artifact):
            written.append((request, artifact))
    devices, lowered = _paired_step(TwoKernels())
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90")):
        previous = lowering_provider.set_provider(Capture())
        try:
            with refusals.certifying(devices.devices.flat[0]):
                program = lowered()
        finally:
            lowering_provider.set_provider(previous)
        names = [kernel_names.launch_name(call.name, call.launch)
                 for call in kernel_calls(program, unrun=True)
                 if call.kind == "mosaic_gpu"]
        alone = compiled_alone(program, None, lambda call: True)
    # Certification lowers the launch in a program of its own, whose launch it names by its own placement.
    [certified] = [each for each in report.certifications() if each.op == TwoKernels.__name__]
    assert len(set(names)) == len(names) == len(certified.kernels) == 2, (names, certified.kernels)
    assert set(alone) == set(names), alone

    # The same kernel compiled for an operand laid out differently cannot read this lowering.
    request, artifact = next(pair for pair in written if pair[0].name in names)
    first, *rest = request.in_shapes
    changed = first.update(layout=Layout(tuple(reversed(range(first.ndim)))))
    # TwoKernels is defined outside Dew. Fix its code identity for the isolated store,
    # leaving the actual program's types, device facts and artifact unchanged.
    stored = PallasLowerings(str(tmp_path), identity=str)
    stored.store(request, artifact)
    assert stored.lookup(request) == artifact
    assert stored.lookup(dataclasses.replace(request, in_shapes=(changed, *rest))) is None
    # Keyed by what its module is made for (its inputs' architecture, below), never the devices or the mesh
    # its operands name: an operand on a mesh of other axes (a lowering worker's own), made outside any (a
    # grouped GEMM's constant group table) or typed on another GPU's devices reads it (rows 17284, 19820).
    def placed(aval, mesh):
        return aval.update(sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))

    def launch_mesh(chip: str):
        return generation.gpu_mesh(jax.sharding.AbstractMesh((1,), ("launch",)), chip)

    for operand in (placed(first, launch_mesh("sm90")), placed(first, jax.sharding.AbstractMesh((), ()))):
        assert stored.lookup(dataclasses.replace(request, in_shapes=(operand, *rest))) == artifact
    elsewhere = tuple(placed(aval, launch_mesh("sm100")) for aval in request.in_shapes)
    assert stored.lookup(dataclasses.replace(request, in_shapes=elsewhere)) == artifact
    sized = terms.plain_key(first)
    with terms.unsized():
        assert sized is not None and terms.plain_key(first, sized=True) == sized
        assert stored.lookup(request) == artifact
        other = dataclasses.replace(request.inputs, arch=(10, 0))
        assert stored.lookup(dataclasses.replace(request, inputs=other)) is None
    # Padded calls share a kernel at one placement, but pricing outside a manual map
    # must not alias the body inside it.
    def two(x, narrow, wide):
        sizes = jnp.full((1,), ROWS, jnp.int32)
        return [grouped_matmul.MosaicGmm()(x, matrix, sizes, out_dtype="bfloat16", trans_rhs=False,
                                           hooks=Hooks(), interpret=False) for matrix in (narrow, wide)]

    bodies = []
    for target in ("sm90", "sm100"):
        mesh = _device(target)
        placed = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        operands = [jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=placed)
                    for shape in ((ROWS, 32), (1, 32, 16), (1, 32, 32))]
        abstract = generation.gpu_mesh(mesh, target)
        mapped = jax.shard_map(two, mesh=abstract, in_specs=PartitionSpec(), out_specs=PartitionSpec(),
                               check_vma=False)
        # A concrete mesh would also certify each unplaced caller here, adding a
        # second replay to the measurement of the two padded calls' one shared trace.
        with generation.assumed(target), jax.sharding.use_abstract_mesh(abstract):
            for function in (two, mapped):
                with launch_names.naming() as rebound:
                    lowered_two = jax.jit(function).trace(*operands).lower()
                assert len(rebound) == 1, (target, rebound)
                calls = [c for c in kernel_calls(lowered_two, unrun=True) if c.kind == "mosaic_gpu"]
                body, = {(c.name, c.launch) for c in calls}
                assert len({refusals.called(c).identity for c in calls}) == 2
                bodies.append(body)
    assert len(set(bodies)) == len(bodies), bodies


@CERTIFIES_AT_RUN
@lowers("sm90")
@pytest.mark.parametrize("placed", ["its mesh", "its run's target"])
def test_a_launch_is_certified_on_the_compile_only_gpu_its_trace_is_placed_on(placed):
    """A launch traced under a compile-only H100's mesh, or in a run targeting it (`refusals.targeting`), is
    certified once, on that mesh's GPU, wherever the process runs (rows 6791, 6824: a host's own GPU
    certified a GH200's recurrent step twice, and a host of none certified nothing)."""
    # `TwoKernels`, a launch of its own each placement, by its name: certified here, whatever this process
    # certified before, the other placement's case among it (row 10853: run after the file's other tests,
    # `TwoKernels` was certified already and this saw none, as were both placements in one process).
    op = type(f"Placed{'OnMesh' if placed == 'its mesh' else 'ByTarget'}", (TwoKernels,), {})()
    devices, lowered = _paired_step(op)
    before = {id(each) for each in report.certifications()}
    placing = jax.set_mesh(devices) if placed == "its mesh" else refusals.targeting(devices)
    with generation.assumed("sm90"), placing:
        lowered()
    [certified] = [each for each in report.certifications()
                   if id(each) not in before and each.op == type(op).__name__]
    assert certified.kernels and certified.device == devices.devices.flat[0], certified


def test_a_launch_placed_on_an_explicit_mesh_replays_on_its_explicit_axes():
    """A launch replays each mesh axis as `Explicit` where any of its operands is placed on it so, though
    another operand of the same shape is placed on it as `Auto`, or the run targets an `Auto` mesh, whose
    devices it then takes (row 16549: a captured launch of an Explicit-mesh step replayed on its run's Auto
    mesh)."""
    from jax.sharding import AxisType

    from dew.nn.kernels.templates.replay import replay_mesh

    explicit, auto = AxisType.Explicit, AxisType.Auto
    first, second, plain = (jax.make_mesh((1, 1), ("data", "model"), axis_types=kinds)
                            for kinds in ((explicit, auto), (auto, explicit), (auto, auto)))
    placed = [jax.ShapeDtypeStruct((8,), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec()))
              for mesh in (first, second)]
    beside = jax.make_jaxpr(lambda *operands: operands)(*placed)
    alone = jax.make_jaxpr(lambda operand: operand)(placed[0])
    device = jax.devices()[0]
    assert replay_mesh(beside, device).axis_types == (explicit, explicit)
    with refusals.targeting(plain):
        replayed = replay_mesh(alone, device)
    assert replayed.axis_types == (explicit, auto) and replayed.devices.tolist() == plain.devices.tolist()


@lowers("sm90")
@pytest.mark.parametrize("implementation", ["template", "cudnn_inference"])
def test_a_gated_call_traced_under_remat_lowers_alone_with_its_own_arguments(implementation):
    """A gradient through a document-packed call with an output gate, traced inside a remat once and then
    again, lowers with its own arguments alone: no tracer of the first trace rides the second as an argument
    hoisted ahead of them (row 16549: a gated, document-packed decoder's step lowered with one more argument
    than its tree, and its compile ahead failed). The template's own launch zeroes a row that sees no key
    (no rows read); a split route's arms (cuDNN's inference, the template's gradient), and the shape its
    unlowered primal takes from them, read the rows that see a key from its documents, the operand whose
    closure carried the stale tracer."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import attention as template, attention_route
    from dew.nn.kernels.templates.hooks import Hook, Side

    gate = attention_route.epilogue_hook(lambda out, side: out * jax.nn.sigmoid(side))

    def gated(q, k, v, g, documents):
        return scaled_dot_product_attention(q, k, v, causal=True, implementation=implementation,
                                            segment_ids=documents,
                                            output_hook=Hook(gate, (Side(g, template.Kind.OUTPUT),)))

    shapes = (*(jax.ShapeDtypeStruct((2, 64, heads, 64), jnp.bfloat16) for heads in (4, 2, 2, 4)),
              jax.ShapeDtypeStruct((2, 64), jnp.int32))
    def loss(*arguments):
        return gated(*arguments).astype(jnp.float32).sum()

    stepped = jax.grad(jax.checkpoint(loss), argnums=(0, 1, 2, 3))
    with generation.assumed("sm90"):
        jax.jit(stepped).trace(*shapes)
        lowered = lowered_for(stepped, shapes, "sm90")
    assert len(jax.tree.leaves(lowered.in_avals)) == len(shapes)


def test_a_launch_outside_any_mesh_is_certified_on_its_own_processs_device(tmp_path):
    """Outside any mesh and target, each process of a two-process run certifies on its own first local device,
    never process 0's, which another process cannot address (rows 7211, 7224)."""
    import sys
    from pathlib import Path

    from process_support import ProcessGroup, coordinator_port, pool_reports, start_process

    worker = Path(__file__).with_name("certifying_device_worker.py")
    coordinator = f"127.0.0.1:{coordinator_port()}"
    outs = [tmp_path / f"process{rank}.json" for rank in range(2)]
    with ProcessGroup() as pool:
        for rank, out in enumerate(outs):
            pool.running.append(start_process([sys.executable, str(worker), str(rank), coordinator, str(out)],
                                              devices=1, environment={"JAX_PLATFORMS": "cpu"}))
        reports = pool_reports(pool.running, outs, timeout=300)
    assert [(report["devices"], report["certifying"]) for report in reports] == [(2, 0), (2, 1)], reports


@CERTIFIES_AT_RUN
@pytest.mark.gpu(reason="certifies and runs a kernel on this host's GPU")
def test_a_plain_jit_on_this_gpu_certifies_its_launch_there_and_runs():
    """A Dew kernel called under a plain jit on this GPU, no mesh and no run naming a target, is certified
    on the device the call runs on (JAX's default device) and runs there: a target a run names
    (`refusals.targeting`) leaves a plain call's certification where it was. Its arithmetic is
    test_norm_swiglu's."""
    # Rows of no other test's, so this process certifies the launch here.
    x = jax.random.normal(jax.random.key(0), (232, 384), jnp.bfloat16)
    scale = jnp.ones((384,), jnp.bfloat16)
    before = {id(each) for each in report.certifications()}
    jax.jit(lambda x, scale: stream_rms_normalized(
        x, None, scale, 1e-6, jnp.bfloat16, scale_offset=False, scale_after_cast=False, fp32_statistics=True,
        implementation="pallas")[1])(x, scale).block_until_ready()
    certified = [each for each in report.certifications() if id(each) not in before]
    assert certified and {each.device for each in certified} == {jax.devices()[0]}, certified


@CERTIFIES_AT_RUN
@lowers("sm90")
def test_a_launchs_rungs_traced_under_a_compile_only_gpus_mesh_are_certified_on_that_gpu():
    """A launch's configs certified in turn (`report.certified`, a ladder's rungs past its first) under a
    compile-only H100's mesh, no device named to certify on: each certified on that mesh's GPU
    (`Certification.device`), which the certifying thread reads, and none on another: never the host's own
    GPU, nor nothing on a host of none, a config no assembler checked kept (row 6791)."""
    op = TwoKernels()
    devices = _device("sm90")
    operands = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in (
        ((ROWS, FEATURES), jnp.bfloat16), ((EXPERTS, FEATURES, WIDTH), jnp.bfloat16),
        ((EXPERTS,), jnp.int32))]
    before = {id(each) for each in report.certifications()}
    with generation.assumed("sm90"), jax.set_mesh(devices):
        bound = op.bind(*operands, out_dtype="bfloat16", trans_rhs=False, interpret=False)
        first = bound.heuristics_config
        configs = [first, dataclasses.replace(first, stages=first.stages - 1)]
        answers = [report.certified(op, bound, config) for config in configs]
    assert all(answer is not None for answer in answers), answers
    found = [each for each in report.certifications() if id(each) not in before]
    assert sorted(map(repr, (each.config for each in found))) == sorted(map(repr, configs)), found
    assert {each.device for each in found} == set(devices.devices.flat) and all(
        each.kernels for each in found), found


@COMPILE_ONLY
@lowers("sm90")
@pytest.mark.parametrize("constant", [False, True], ids=["no-constant", "a-constant"])
def test_an_executable_carries_each_mosaic_and_triton_kernels_binary_once(constant):
    """An XLA fusion's cubin is unrelated to either Pallas launch, even beside a constant."""
    from kernel_compile import lowered_for, staged_copy

    def added(x_ref, y_ref, o_ref):
        o_ref[...] = x_ref[...] + y_ref[...]

    copy = staged_copy((128, 128), jnp.float32)
    shape = jax.ShapeDtypeStruct((128, 128), jnp.float32)
    table = np.arange(128 * 128, dtype=np.float32).reshape(128, 128) if constant else 0

    def program(x, y):
        launched = pl.pallas_call(added, out_shape=shape, grid=(1,), name="dew_added__l0123456789",
                                  compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=1))(x, y)
        return jnp.concatenate([copy(launched), jnp.sin(x) + table]).sum(axis=1)

    compiled = lowered_for(program, (shape, shape), "sm90").compile()
    found = assembled.binaries(compiled)
    assert len(found) == 2 and all(binary.registers > 0 and not binary.spills for binary in found)
    launched = [(binary.kernel, binary.launch) for binary in found if binary.launch]
    assert launched == [("dew_added", "0123456789")]


@ALIKE_ON_EVERY_BACKEND
def test_a_program_its_caller_owns_is_released_with_its_caller():
    """Neither an owned closure, a bound method nor a derived hook may keep its owner alive."""
    class Owner:
        def __init__(self):
            self.held = jnp.arange(4.0)

        def scaled(self, x):
            return x * self.held

        def times(self, acc):
            return acc * self.held[1]

    def use():
        owner = Owner()
        closure, bound = owned_program(lambda x: x + owner.held), owned_program(owner.scaled)
        np.testing.assert_array_equal(closure(jnp.ones(4)), np.arange(4.0) + 1)
        np.testing.assert_array_equal(bound(jnp.ones(4)), np.arange(4.0))
        bf16 = functools.partial(jnp.ones, dtype=jnp.bfloat16)
        op = grouped_matmul.MosaicGmm()
        call = op.bind(bf16((128, 64)), bf16((1, 64, 128)), jnp.asarray([128], jnp.int32),
                       out_dtype="bfloat16", trans_rhs=False, interpret=False,
                       hooks=Hooks(epilogue=owner.times))
        with generation.assumed("sm90"):
            assert op.derived(call, generation.gpu_target()) is not None
        return weakref.ref(owner)

    released = use()
    gc.collect()
    assert released() is None
    assert program(jnp.sum) is program(jnp.sum)


@ALIKE_ON_EVERY_BACKEND
def test_a_fetched_program_runs_the_executable_of_its_first_call():
    """`Fetched` answers as the program does at its first call's shapes and dtypes; other shapes are refused
    where the program would compile, and a program of a static argument is refused at once."""
    doubled = owned_program(lambda x: x * 2.0)
    fetched = Fetched(doubled)
    for value in (1.0, 3.0):
        np.testing.assert_array_equal(np.asarray(fetched(jnp.full(3, value))), np.full(3, 2 * value))
    with pytest.raises(TypeError):
        fetched(jnp.ones(4))
    np.testing.assert_array_equal(np.asarray(doubled(jnp.ones(4))), np.full(4, 2.0))
    with pytest.raises(ValueError):
        Fetched(owned_program(lambda scale, x: scale * x, static_argnums=0))


@ALIKE_ON_EVERY_BACKEND
def test_a_fetched_step_called_in_another_trace_context_runs_that_contexts_program():
    """`Fetched` keeps an executable a trace context, as the program compiles one each: 64-bit types on, it
    runs the program that context traces, not the one fetched first."""
    # `float`, the default float: float32 with x64 off, float64 with it on (no float64 asked for).
    widened = Fetched(owned_program(lambda x: jnp.asarray(x, float) * 3.0))
    narrow = jnp.ones(3, jnp.float32)
    assert widened(narrow).dtype == jnp.float32
    with jax.enable_x64(new_val=True):
        assert widened(narrow).dtype == jnp.float64


@ALIKE_ON_EVERY_BACKEND
def test_concurrent_compiles_use_each_calls_own_jax_effort(monkeypatch):
    """The same program staged at two effort levels needs two actual compiler requests."""
    from jax._src import compiler, config

    from dew.nn.kernels import options
    from dew.nn.kernels.templates import compiling

    run, x = owned_program(lambda x: x + 3), jnp.ones(11)
    make, requests = compiler.get_compile_options, []

    def opened(*args, **kwargs):
        built = make(*args, **kwargs)
        plan = built.executable_build_options
        requests.append((plan.optimization_level, plan.memory_fitting_level,
                         "rematerialization" in plan.debug_options.xla_disable_hlo_passes.split(",")))
        return built

    def staged():
        with config.optimization_level("O1"):
            run(x)
        with config.memory_fitting_level("O3"):
            run(x)

    monkeypatch.setattr(compiler, "get_compile_options", opened)
    level = compiler.CompilerEffortLevel
    with config.optimization_level("O2"), config.memory_fitting_level("O1"), compiling.compiled_once():
        (calls,) = options.compiled_passes([staged])
        assert {(level.O1.value, level.O1.value), (level.O2.value, level.O3.value)} <= {
            (opt, fit) for opt, fit, _ in requests}
        with config.optimization_level("O1"):
            assert run.executable(x) is calls[0].executable
        with config.memory_fitting_level("O3"):
            assert run.executable(x) is calls[1].executable
        assert calls[0].executable is not calls[1].executable

    requests.clear()
    with config.optimization_level("O3"), config.memory_fitting_level("O1"):
        begun = options.compiling(run, x)
        digest = program_digest(begun.lowered)
        built = begun.attempt.result().executable
    assert built is not None and (level.O3.value, level.O1.value) in {(o, m) for o, m, _ in requests}
    with config.optimization_level("O1"), options.attempting(begun), taking({digest: lambda: built}):
        changed = run.compiled(x)
        assert changed is not built
        np.testing.assert_array_equal(changed(x), x + 3)

    # A planner retains one lowering across fits. JAX can also cache its executable internally.
    retained = jax.jit(lambda x: x * 7).lower(x)
    requests.clear()
    with compiling.compiled_once(), config.memory_fitting_level("O1"):
        with config.optimization_level("O1"):
            one = compiling.xla_compiled(retained, None)
        with config.optimization_level("O3"):
            other = compiling.xla_compiled(retained, None)
            assert compiling.xla_compiled(retained, {"optimization_level": "O1"}) is one
            with config.enable_remat_opt_pass(new_val=False):
                changed = compiling.xla_compiled(retained, None)
            with pytest.raises(jax.errors.JaxRuntimeError):
                compiling.xla_compiled(retained, {"jax_compiler_enable_remat_pass": False})
    assert one is not other and changed is not other
    assert [entry[0] for entry in requests[:3]] == [level.O1.value, level.O3.value, level.O3.value]
    assert requests[2][2]


@ALIKE_ON_EVERY_BACKEND
def test_a_program_within_another_takes_the_enclosing_programs_options():
    """Within another trace a program is that program's part and takes its options, as JAX takes options on
    the outermost jit alone."""
    with compiled_with({"xla_cpu_enable_fast_math": False}):
        inner = owned_program(lambda x: x * 2.0)
        outer = owned_program(lambda x: inner(x) + 1.0)
        np.testing.assert_array_equal(np.asarray(outer(jnp.ones(3))), np.full(3, 3.0))


@ALIKE_ON_EVERY_BACKEND
def test_a_program_under_an_eager_transformation_compiles_under_its_own_options():
    """A jit keeps its options under transforms and cannot borrow a different jit's executable."""
    from dew.nn.kernels import options
    from dew.nn.kernels.templates import compiling

    def double(x):
        return x * 2.0

    plain, rows = owned_program(double), jnp.ones((2, 3))
    with compiled_with({"xla_dew_no_such_option": True}):
        unknown = owned_program(double)
    with compiling.compiled_once():
        sent = plain.compiled(rows)
        with pytest.raises(jax.errors.JaxRuntimeError):
            unknown.compiled(rows)
    with options.attempting(options.compiling(plain, rows)), pytest.raises(jax.errors.JaxRuntimeError):
        unknown.compiled(rows)
    held = {program_digest(plain.lower(rows)): lambda: sent}
    with taking(held):
        assert plain.compiled(rows) is sent
        with pytest.raises(jax.errors.JaxRuntimeError):
            unknown.compiled(rows)
    assert program_digest(unknown.lower(rows)) != program_digest(plain.lower(rows))
    for called in (lambda: unknown(rows), lambda: jax.vmap(unknown)(rows),
                   lambda: jax.grad(lambda x: jnp.sum(unknown(x)))(rows)):
        with pytest.raises(jax.errors.JaxRuntimeError):
            called()
    enclosing = owned_program(lambda x: unknown(x) + 1.0)
    np.testing.assert_array_equal(np.asarray(enclosing(rows)), np.full((2, 3), 3.0))


def test_the_compile_gate_reads_machine_code_or_fails_a_kernel_it_could_not_read():
    """The gate's disassembler (nvdisasm, the ci extra's) is in every suite lock, and a kernel whose machine
    code went unread fails the gate as an unread register count does (row 4071)."""
    import kernel_compile as kc

    assert _devices.nvdisasm() is not None
    unread = assembled.Binary("gemm_mosaic_gpu_kernel", None, 168, 0, "mosaic_gpu", 1024, sass=None)
    (found,) = kc.reports({}, [unread])
    assert "machine code" in found.unread
    assert found.failure(232448, 0) is not None


def test_an_older_disassembler_is_passed_over_and_one_reading_no_cubin_fails(tmp_path, monkeypatch):
    """The SASS rules read machine code through the newest nvdisasm installed (`dew._devices.nvdisasm`, found
    without JAX), the CUDA toolkit Mosaic GPU's root names over a host's older one on the PATH (row 16549: an
    older host nvdisasm failed a Blackwell Ultra compile); where the only one predates a kernel's
    architecture (CUDA 12.8's of an sm_103a cubin) its failure raises, as one stating no release does and a
    cubin no nvdisasm reads (no ELF): every lock installs a release that reads every architecture Dew compiles
    for (the `ci` extra's), so no kernel's machine code goes unread unsaid."""
    import importlib.util

    def tool(directory, script):
        directory.mkdir(parents=True)
        (found := directory / "nvdisasm").write_text(f"#!/bin/sh\n{script}\n")
        found.chmod(0o755)
        return found

    def stating(release):
        return f"[ \"$1\" = --version ] && echo 'Cuda compilation tools, V{release}.0' && exit 0"

    refusal = "echo \"nvdisasm fatal   : Cannot decode architecture 'SM103'\" >&2; exit 1"
    older, newer = tool(tmp_path / "bin", f"{stating('12.8')}\n{refusal}"), tool(tmp_path / "cuda" / "bin",
                                                                                stating("13.4"))
    broken = tool(tmp_path / "broken", "exit 1")
    elf = b"\x7fELF" + os.urandom(60)
    try:
        with monkeypatch.context() as hidden:
            hidden.setenv("PATH", str(older.parent))
            hidden.setattr(importlib.util, "find_spec", lambda name: None)
            for name in (*_devices.CUDA_ROOTS, "PYTHON_RUNFILES"):
                hidden.delenv(name, raising=False)
            hidden.setenv("MOSAIC_GPU_CUDA_ROOT", str(newer.parent.parent))
            _devices.nvdisasm.cache_clear()
            assert _devices.nvdisasm() == newer.resolve()
            hidden.delenv("MOSAIC_GPU_CUDA_ROOT")
            _devices.nvdisasm.cache_clear()
            with pytest.raises(subprocess.CalledProcessError):
                sass.sass_listing(elf)
            hidden.setenv("PATH", str(broken.parent))
            _devices.nvdisasm.cache_clear()
            with pytest.raises(subprocess.CalledProcessError):
                _devices.nvdisasm()
    finally:
        _devices.nvdisasm.cache_clear()
    with pytest.raises(subprocess.CalledProcessError):
        sass.sass_listing(elf)


RECONFIGURING_PTX = """
.version 8.8
.target sm_90a
.address_size 64

.visible .entry reconfiguring() .maxntid 384, 1, 1 .maxnreg 168
{
	.reg .b32 %r<2>;
	.reg .pred %p<2>;
	mov.u32 %r1, %tid.x;
	setp.lt.u32 %p1, %r1, 128;
	@%p1 bra PRODUCER;
	setmaxnreg.inc.sync.aligned.u32 232;
	ret;
PRODUCER:
	setmaxnreg.dec.sync.aligned.u32 40;
	ret;
}
"""


def test_a_binary_states_its_threads_and_the_registers_its_roles_reconfigure_to(tmp_path):
    """A 384-thread kernel whose producer lowers to 40 registers and consumers raise to 232 (`setmaxnreg`):
    its decoded binary states its threads (`.nv.info`) and both counts (USETMAXREG), what the gate reads
    where no PTX was dumped (row 7105)."""
    from kernel_compile import assemblers

    source = tmp_path / "reconfiguring.ptx"
    source.write_text(RECONFIGURING_PTX)
    cubin = tmp_path / "reconfiguring.cubin"
    subprocess.run([str(assemblers("sm90")[0]), "-arch=sm_90a", str(source), "-o", str(cubin)], check=True)
    binary = assembled.binary_of("reconfiguring", cubin.read_bytes(), decoded=True)
    assert (binary.threads, binary.decreased, binary.raised) == (384, 40, 232), binary


def test_a_trial_certifies_none_of_the_launches_it_traces():
    """A trace no program emits as traced (`_cache.trial`: a pass weighing a region's forms, a
    recognizer's probe of a call) certifies none of its launches, where each was lowered and assembled (a
    cold hybrid step's 20 grouped launches no program held); the program tracing the same call certifies its
    launch."""
    from kernel_compile import lowered_for

    from dew import _cache
    from dew.nn.kernels import gemm

    shapes = (jax.ShapeDtypeStruct((512, 1024), jnp.bfloat16),
              jax.ShapeDtypeStruct((1, 1024, 512), jnp.bfloat16))

    def product(rows, matrix):
        return gemm.gemm(rows, matrix, jnp.asarray([512], jnp.int32), out_dtype=jnp.bfloat16)

    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          refusals.certifying(compile_only_gpus("sm90")[0])):
        before = len(report.certifications())
        with _cache.trial():
            jax.eval_shape(product, *shapes)
        tried = len(report.certifications())
        lowered_for(product, shapes, "sm90")
        emitted = len(report.certifications())
    assert tried == before < emitted, (before, tried, emitted)
