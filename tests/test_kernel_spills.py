"""`compiling.compiled`'s step-down (row 2384): a spilling launch's config refused and its program lowered
afresh at the next, what the run keeps the program lowered then; a program of no template launch
compiles as jit does."""


import contextlib
import contextvars
import dataclasses
import functools
import gc
import os
import subprocess
import tempfile
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import lowers
from jax.experimental import pallas as pl
from jax.experimental.layout import Format, Layout
from jax.experimental.pallas import triton as pltriton
from jax.sharding import NamedSharding, PartitionSpec
from kernel_compile import _device
from model_support import attending

from dew import _devices
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import assembled, begun, compiling, generation, refusals, report, sass, verdict_store
from dew.nn.kernels.generation import routes
from dew.nn.kernels.options import Fetched, compiled_with, owned_program, program, program_digest, taking
from dew.nn.numerics import Numerics
from dew.objectives.lm import LMObjective
from dew.telemetry.compiles import Compiles


def squared(outputs, batch):
    return jnp.square(outputs.astype(jnp.float32)).mean(axis=-1)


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


@attending("rime")
def test_an_objectives_draw_of_its_variables_selects_no_kernel():
    """Drawing variables and reading their axes must bypass kernel selection for each objective."""
    for objective, model, decoder in _drawn_objectives():
        _check_draw(model, lambda key, obj=objective, take=decoder: take(obj.initializer(key)))
        with routes() as axes_routes:
            axes = objective.parameter_axes
        assert axes and not axes_routes, (type(objective), axes_routes)


@attending("rime")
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


@COMPILE_ONLY
def test_a_programs_spilling_triton_launch_is_recorded_with_no_mosaic_kernel_beside_it():
    """A program of one Pallas-Triton launch, no Mosaic GPU kernel in it, compiled for a compile-only H100:
    its launch's spill (a row softmax of a 64 x 512 block at one warp, 1024 values a thread) is read from its
    binary and recorded as any template launch's is (`refusals.misses`), whatever kernels share its program
    (row 3960: the compile read binaries only beside a Mosaic kernel)."""

    def softmax(x_ref, o_ref):
        x = x_ref[...]
        exponentials = jnp.exp(x - jnp.max(x, axis=1, keepdims=True))
        o_ref[...] = exponentials / jnp.sum(exponentials, axis=1, keepdims=True)

    lowered, devices = _triton_launch(softmax, (64, 512), "dew_softmax__l0123456789", warps=1)
    with _on_an_h100(devices, certifying=False):
        compiling.compiled(lowered(), relower=lowered)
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


def test_a_launch_placed_on_an_explicit_mesh_replays_on_its_explicit_axes():
    """A launch replays each mesh axis as `Explicit` where any of its operands is placed on it so, though
    another operand of the same shape is placed on it as `Auto`, or the run targets an `Auto` mesh, whose
    devices it then takes (row 16549: a captured launch of an Explicit-mesh step replayed on its run's Auto
    mesh)."""
    from jax.sharding import AxisType

    from dew.nn.kernels.replay import replay_mesh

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


def test_a_launch_outside_any_mesh_is_certified_on_its_own_processs_device(tmp_path):
    """Outside any mesh and target, each process of a two-process run certifies on its own first local device,
    never process 0's, which another process cannot address (rows 7211, 7224)."""
    import sys
    from pathlib import Path

    from process_support import ProcessGroup, pool_reports, start_process

    from dew._cli.launch import coordinator_port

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
    (`refusals.targeting`) leaves a plain call's certification where it was. Its launch is the gated delta
    rule's chunk solve, a Pallas Triton launch (`fla_gdn.kkt_solve`)."""
    from dew.nn.kernels import fla_gdn

    # A length of no other test's, so this process certifies the launch here.
    keys = jax.random.normal(jax.random.key(0), (1, 232, 2, 64), jnp.bfloat16)
    decay = jnp.full((1, 232, 2), -0.02, jnp.float32)
    beta = jnp.full((1, 232, 2), 0.5, jnp.bfloat16)
    before = {id(each) for each in report.certifications()}
    jax.block_until_ready(jax.jit(fla_gdn.kkt_solve)(keys, decay, beta))
    certified = [each for each in report.certifications() if id(each) not in before]
    assert certified and {each.device for each in certified} == {jax.devices()[0]}, certified


@COMPILE_ONLY
@lowers("sm90")
@pytest.mark.parametrize("constant", [False, True], ids=["no-constant", "a-constant"])
def test_an_executable_carries_each_triton_kernel_binary_once(constant):
    """An XLA fusion's cubin is unrelated to either Pallas launch, even beside a constant."""
    from kernel_compile import lowered_for, triton_kernel

    def added(x_ref, y_ref, o_ref):
        o_ref[...] = x_ref[...] + y_ref[...]

    shape = jax.ShapeDtypeStruct((128, 128), jnp.float32)
    doubled = triton_kernel(lambda x: x * 2, shape, "dew_doubled__l0123456789")
    table = np.arange(128 * 128, dtype=np.float32).reshape(128, 128) if constant else 0

    def program(x, y):
        launched = pl.pallas_call(added, out_shape=shape, grid=(1,), name="dew_added__l0123456789",
                                  compiler_params=pltriton.CompilerParams(num_warps=4, num_stages=1))(x, y)
        return jnp.concatenate([doubled(launched), jnp.sin(x) + table]).sum(axis=1)

    compiled = lowered_for(program, (shape, shape), "sm90").compile()
    found = assembled.binaries(compiled)
    assert len(found) == 2 and all(binary.registers > 0 and not binary.frame for binary in found)
    launched = [(binary.kernel, binary.launch) for binary in found if binary.launch]
    assert set(launched) == {("dew_added", "0123456789"), ("dew_doubled", "0123456789")}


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

    from dew.nn.kernels import compiling, options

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
        started = begun.compiling(run, x)
        digest = program_digest(started.lowered)
        built = started.attempt.result().executable
    assert built is not None and (level.O3.value, level.O1.value) in {(o, m) for o, m, _ in requests}
    with config.optimization_level("O1"), begun.attempting(started), taking({digest: lambda: built}):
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
    from dew.nn.kernels import compiling, options

    def double(x):
        return x * 2.0

    plain, rows = owned_program(double), jnp.ones((2, 3))
    with compiled_with({"xla_dew_no_such_option": True}):
        unknown = owned_program(double)
    with compiling.compiled_once():
        sent = plain.compiled(rows)
        with pytest.raises(jax.errors.JaxRuntimeError):
            unknown.compiled(rows)
    with begun.attempting(begun.compiling(plain, rows)), pytest.raises(jax.errors.JaxRuntimeError):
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
    # Prebuilt program called under a late `compiled_with` scope must honor it directly and under
    # eager transforms (vmap/grad), and conflicting ambient overrides must agree across `taken`,
    # `collecting`, background `compiling`, `compiled_passes`, and `Keeping.heard` (row 20544).
    with compiled_with({"xla_dew_no_such_option": True}):
        for called in (lambda: plain(rows), lambda: plain.lower(rows).compile(),
                       lambda: jax.vmap(plain)(rows),
                       lambda: jax.grad(lambda x: jnp.sum(plain(x)))(rows)):
            with pytest.raises(jax.errors.JaxRuntimeError):
                called()
    np.testing.assert_array_equal(np.asarray(jax.vmap(plain)(rows)), np.full((2, 3), 2.0))
    built_true = owned_program(double, step={"xla_cpu_enable_fast_math": True})
    true_exe = built_true.compiled(rows)
    true_lowered = built_true.lower(rows)
    true_digest = program_digest(true_lowered, None)
    true_placed = options.placed(true_digest, options.lowered_devices(true_lowered))
    with compiled_with({"xla_cpu_enable_fast_math": False}):
        false_lowered = built_true.lower(rows)
        false_digest = program_digest(false_lowered, None)
        false_placed = options.placed(false_digest, options.lowered_devices(false_lowered))
        assert false_digest != true_digest and false_placed != true_placed
        with taking({true_digest: lambda: true_exe}):
            assert built_true.compiled(rows) is not true_exe
            assert begun.compiling(built_true, rows).attempt.result().executable is not true_exe
            assert options.compiled_passes([lambda: built_true(rows)])[0][0].executable is not true_exe
        with options.collecting() as collected_false:
            built_true(rows)
        assert false_digest in collected_false and true_digest not in collected_false
        from dew.training.ahead import Keeping

        keeper = Keeping()
        with options.keeping(keeper.heard):
            built_true.compiled(rows)
        assert false_placed in keeper.kept and true_placed not in keeper.kept
    # F5/F6/F7: direct `.lower()` retains ambient options after leaving scope; `targeted` preserves
    # explicit/ambient `CUDNN_DEVICELESS`; `autotuned` & `compiled_as_here` honor ambient autotune=0.
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels import compiling, generation

    assert compiling.overrides(false_lowered, None)["xla_cpu_enable_fast_math"] is False
    # Tracing inside `jax.eval_shape` must not touch tracer `.sharding` or `get_mesh()`.
    from dew import kernels

    assert jax.eval_shape(lambda x: plain.trace(x).out_info, rows).shape == rows.shape
    with generation.assumed("sm103"), kernels.use(grouped_matmul="xla"):
        assert jax.eval_shape(lambda x: plain.trace(x).out_info, rows).shape == rows.shape
    gpus = generation.compile_only_gpus("sm103", 1)
    gpu_x = jax.ShapeDtypeStruct((16, 16), jnp.bfloat16,
                                 sharding=NamedSharding(Mesh(np.array(gpus), ("d",)), PartitionSpec()))
    gpu_low = owned_program(double).lower(gpu_x)
    uncommitted_a = jnp.ones((16, 16), jnp.bfloat16)
    mm_prog = owned_program(lambda a, b: a @ b)
    with kernels.use(grouped_matmul="xla"):
        mm_low = mm_prog.lower(uncommitted_a, gpu_x)
    assert "rime-fusion-rewriter" in compiling.overrides(mm_low, None).get(
        options.DISABLED_PASSES, "")
    disabled = "CUDNN_DEVICELESS_COMPILATION_DISABLED"
    assert compiling.targeted(gpu_low, {compiling.CUDNN_DEVICELESS: disabled})[
        compiling.CUDNN_DEVICELESS] == disabled
    with compiled_with({compiling.CUDNN_DEVICELESS: disabled}):
        assert compiling.targeted(gpu_low, None)[compiling.CUDNN_DEVICELESS] == disabled
    with compiling.for_devices():
        assert compiling.autotuned(gpus)
        assert not compiling.compiled_as_here(gpus, tuned=False, at_run=False)
        with compiled_with({"xla_gpu_autotune_level": 0}):
            assert not compiling.autotuned(gpus)
            assert compiling.compiled_as_here(gpus, tuned=False, at_run=False)
            tgt = compiling.targeted(gpu_low, None) or {}
            assert "xla_gpu_require_complete_aot_autotune_results" not in tgt


def test_the_compile_gate_reads_machine_code_or_fails_a_kernel_it_could_not_read():
    """The gate's disassembler (nvdisasm, the ci extra's) is in every suite lock, and a kernel whose machine
    code went unread fails the gate as an unread register count does (row 4071)."""
    import kernel_compile as kc

    assert _devices.nvdisasm() is not None
    unread = assembled.Binary("product", None, 168, 0, "triton", 1024, sass=None, uses_tmem=False)
    assert kc.resource_failures([unread], 232448)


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


def test_compiled_together_with_collecting_compiles_in_parallel_preserves_mesh_shardings_and_defers_untuned():
    """`collecting()` inside `compiled_together()` lowers on the calling thread, compiles distinct programs
    concurrently, registers multiple distinct empty collectors for the same pending program by identity,
    preserves Shardy-propagated multi-device output shardings across chained calls, runs
    `on_compiled_together` callbacks after settlement, and defers only `Untuned` programs under
    `picks_read()`."""
    import secrets

    import kernel_compile as kc

    from dew.nn.kernels import options
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.options import RIME_REWRITER_PASS, without_pass
    from dew.telemetry.compiles import BACKEND

    f1 = owned_program(lambda x: x * 2.0 + 1.0)
    f2 = owned_program(lambda x: jnp.sin(x) + 3.0)
    chained = owned_program(lambda y: y - 5.0)
    # Distinct per-run constants ensure the two parallel witnesses miss any warm persistent XLA cache.
    salt_a = 1.0 + (secrets.randbelow(1_000_000) + 1) * 1e-6
    salt_b = 2.0 + (secrets.randbelow(1_000_000) + 1) * 1e-6
    f_par_a = owned_program(lambda x: x * salt_a + 1.0)
    f_par_b = owned_program(lambda x: jnp.cos(x) + salt_b)
    devices = jax.devices()[:min(2, len(jax.devices()))]
    mesh = jax.sharding.Mesh(np.array(devices), ("data",))
    placed = jax.ShapeDtypeStruct((8,), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec("data")))

    with jax.set_mesh(mesh), options.collecting() as serial:
        y_serial = f1(placed)
        chained(y_serial)
    f1.released()
    chained.released()

    met = threading.Barrier(2, timeout=10.0)
    overlapped: list[bool] = []

    def heard(event: str, _duration: float, **_) -> None:
        if event == BACKEND and threading.current_thread().name.startswith("dew-compile_"):
            with contextlib.suppress(threading.BrokenBarrierError):
                party = met.wait()
                overlapped.append(True)
                if party == 0:
                    met.abort()

    from dew.nn.kernels import admission

    jax.monitoring.register_event_duration_secs_listener(heard)
    try:
        with (admission.using_slots(admission.CompileSlots(lambda: 2)),
              jax.set_mesh(mesh), options.compiled_together()):
            with options.collecting() as parallel:
                y_par = f1(placed)
                chained(y_par)
                f2(placed)
                f_par_a(placed)
                f_par_b(placed)
            # Second fresh empty collector staging the same pending program must also receive its executable.
            with options.collecting() as second:
                f2(placed)
    finally:
        jax.monitoring.unregister_event_duration_listener(heard)
    assert overlapped, "expected concurrent XLA compiles under compiled_together+collecting"
    assert set(serial) <= set(parallel), (set(serial), set(parallel))
    assert len(second) == 1 and set(second) <= set(parallel), (set(second), set(parallel))
    assert y_par.sharding == y_serial.sharding, (y_par, y_serial)

    hook_ran: list[set[str]] = []
    f3 = owned_program(lambda x: x * 3.0 - 1.0)
    with jax.set_mesh(mesh), options.compiled_together():
        with options.collecting() as third:
            f3(placed)
        options.on_compiled_together(lambda: hook_ran.append(set(third)))
        assert not hook_ran, "callback must wait until the parallel batch settles"
    assert hook_ran == [set(third)] and len(third) == 1, (hook_ran, third)

    # Under picks_read(), a real untuned sm90 matmul defers while a sibling elementwise program compiles.
    gpu_mesh = jax.sharding.Mesh(compile_only_gpus("sm90", 1), ("x",))
    gpu_sharding = NamedSharding(gpu_mesh, PartitionSpec())
    lhs = jax.ShapeDtypeStruct((1000, 1016), jnp.bfloat16, sharding=gpu_sharding)
    rhs = jax.ShapeDtypeStruct((1016, 1032), jnp.bfloat16, sharding=gpu_sharding)
    vec = jax.ShapeDtypeStruct((16,), jnp.float32, sharding=gpu_sharding)
    ok_prog = owned_program(lambda x: jnp.sin(x) + 7.0, step={"xla_gpu_autotune_level": 0})
    untuned_prog = owned_program(jnp.matmul, step=without_pass(None, RIME_REWRITER_PASS))
    with (kc.compiling_for("sm90", gpu_mesh), compiling.for_devices(), compiling.picks_read() as deferred,
          options.compiled_together(), options.collecting() as picked):
        ok_prog(vec)
        untuned_prog(lhs, rhs)
    assert len(picked) == 1 and deferred == [untuned_prog.called], (picked, deferred)
    assert ok_prog.keeps() and not untuned_prog.keeps()


