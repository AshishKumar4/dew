"""A split decode step's slices merged where its launch wrote them (`merged.merged_padded`): its
derivatives the law's path's (`merged._value`), which its JVP rule takes; it and its state on par with the
plain merge from float64, here and on a GPU's one launch (tests/test_gpu_attention.py)."""
import contextlib
import contextvars
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import plain_merged
from generation_support import COMPILES_ON_CPU
from kernel_compile import compile_kernels
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, assert_computes_the_oracle

from dew.algebra import windows
from dew.nn import programs
from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
    cost,
    emission,
    emitted,
    merged,
    merged_mosaic,
)
from dew.nn.kernels.templates.hooks import Hook, Side

SPECS = {"natural": algebra.finished_form(algebra.Forward("full", 3, ids=False, scale=1.0, natural=True)),
         "fold": algebra.finished_form(algebra.Forward("full", 3, ids=False, scale=0.125, natural=False,
                                                       subtracted=True))}
"""A decode merge's two forms: the accurate form's natural maxima, and the raw fold a decode step's split
selects (`attention_decode._spec`: its raw products' maxima, `subtracted`, in its fold's units), each
qualified against its own float64 reference."""


QUERIES, WIDTH = 4, 64
"""A drawn split's real rows and columns, within its launch's padding (`_drawn`)."""

_CTX_HOOK_MODE: contextvars.ContextVar[str] = contextvars.ContextVar("merge_ctx_hook_mode", default="add")


def _drawn(seed):
    """Padded split slices `[2, 8, 8, 4, 64]` (8 slices, `QUERIES` of 8 rows real), their maxima and
    denominators stacked `[2, 2, 4, 8, 8]` (`[B, 2, H, S, R]`) with a slice of zero total in each row, a
    direction for each and a cotangent of the merged output."""
    rng = np.random.default_rng([7124, seed])
    padded = rng.standard_normal((2, 8, 8, 4, WIDTH)).astype(np.float32)
    stacked = np.stack([rng.standard_normal((2, 4, 8, 8)), np.abs(rng.standard_normal((2, 4, 8, 8)))],
                       axis=1).astype(np.float32)
    stacked[:, 1, :, 3, :] = 0.0
    along = tuple(rng.standard_normal(x.shape).astype(np.float32) for x in (padded, stacked))
    return padded, stacked, *along, rng.standard_normal((2, QUERIES, 4, WIDTH)).astype(np.float32)


def _plain(spec):
    """The plain merge (`attention_oracle.plain_merged`) at a drawn split's rows and columns: check 1's
    reference, independent of the law."""
    return functools.partial(plain_merged, rate=_rate(spec), queries=QUERIES, width=WIDTH)


def _top(stacked):
    """Each row's largest maximum `[B, Q, H]` over its slices, held: the anchor a state's mass is read at."""
    return jax.lax.stop_gradient(jnp.max(jnp.moveaxis(stacked[:, 0, ..., :QUERIES], 1, 3), axis=1))


def _rate(spec) -> float:
    """The factor a maximum's units take to natural ones."""
    return 1.0 if spec.natural else spec.scale


def _plain_state(spec):
    """The plain merge's state: `_plain`'s output beside the slices' mass at their largest maximum (`_top`),
    check 1's reference for a merge's state, independent of the law."""
    output = _plain(spec)

    def state(padded, stacked):
        maxima, totals = (jnp.moveaxis(x[..., :QUERIES], 1, 3) for x in (stacked[:, 0], stacked[:, 1]))
        mass = jnp.sum(jnp.exp((maxima - _top(stacked)[:, None]) * _rate(spec)) * totals, axis=1)
        return output(padded, stacked), mass
    return state


def state_orders(state):
    """`state`'s output and mass, the output's gradient as a cotangent's pullback and that gradient's
    derivative along the draw's directions, of one draw's operands: a merge's returned state with the orders
    a training step and a second-order method take."""
    def orders(padded, stacked, along_padded, along_stacked, cotangent):
        def loss(padded, stacked):
            return jnp.vdot(cotangent, state(padded, stacked)[0])

        # A differentiated merge gets even its primal from the law's JVP. Take the two state leaves
        # from an ordinary call, so the test still judges the forward kernel it actually launches.
        gradient = jax.grad(loss, argnums=(0, 1))
        gradients, changes = jax.jvp(gradient, (padded, stacked), (along_padded, along_stacked))
        return *state(padded, stacked), *gradients, *changes
    return orders


def finished_state(merge, spec):
    """`merge`'s state as `_plain_state` gives it: its output finished, normalized, and its total read at the
    slices' largest maximum, the meaning of its maximum and total together, whichever anchor it lands at."""
    def state(padded, stacked):
        partial = algebra.Partial(*merge(padded, stacked))
        output = _finished(spec, partial)
        return output, partial.total * jnp.exp((partial.m - _top(stacked)) * _rate(spec))
    return state


def _finished(spec, partial):
    """The normalized output of an already merged state."""
    return algebra.finish(spec, partial, initial=True, normalized=True)[0]


def _merges(form):
    spec = SPECS[form]

    def ours(padded, stacked):
        part = merged.merged_padded(spec, padded, stacked, queries=QUERIES, width=WIDTH)
        return part.acc, part.m, part.total

    return (spec, ours,
            functools.partial(merged._value, units=algebra.units_of(spec), queries=QUERIES, width=WIDTH))


MERGE_SEEDS = 32
"""The padded merge's check-1 draws, sized by `seeds_for` (DEW_CHECK1_QUALIFY)."""


@pytest.mark.parametrize("form", [
    pytest.param("fold", id="fold"),
    pytest.param("natural", id="natural", marks=pytest.mark.check1_shards(seeds=32, per_task=16)),
])
def test_a_padded_merge_and_its_derivatives_are_on_par(form):
    """The padded merge's finished output, its state's mass, the output's gradient and that gradient's
    derivative along a direction on par with the plain merge's (`_plain_state`, JAX's differentiation of it,
    independent of the law) against float64 (check 1), both jitted and op by op (`as_given`) sharing one
    reference and float64 truth per draw."""
    spec, ours, _ = _merges(form)
    plain = state_orders(_plain_state(spec))
    eager = state_orders(finished_state(ours, spec))
    jitted = jax.jit(eager)
    arms = ("jitted", "op-by-op")
    program = as_given(lambda *inputs: {"jitted": jitted(*inputs), "op-by-op": eager(*inputs)})
    reference = as_given(lambda *inputs: dict.fromkeys(arms, plain(*inputs)))
    assert_as_exact(program, reference, _drawn, f"a padded merge, {form}", seeds=MERGE_SEEDS)


def test_a_differentiated_padded_merge_runs_only_its_law():
    """An undifferentiated `merged_padded` or `merged_finished` call emits one `merged_padded_p` launch;
    under `jax.jvp` or `jax.value_and_grad`, it opts into `Realization.differentiated_meaning`, so the
    primal comes from the law's JVP with zero backend merge launches beside it and matches the law's
    primal, tangent, and gradients."""
    spec, padded_merge, padded_law = _merges("natural")
    units = algebra.units_of(spec)
    raw_padded, raw_stacked, raw_dp, raw_ds, _ = _drawn(0)
    padded, stacked = jnp.asarray(raw_padded), jnp.asarray(raw_stacked)
    along_padded, along_stacked = jnp.asarray(raw_dp), jnp.asarray(raw_ds)

    def finished_merge(p, s):
        return (merged.merged_finished(spec, p, s, queries=QUERIES, width=WIDTH,
                                       out_dtype=jnp.bfloat16, out_heads=8),)

    finished_law = functools.partial(merged._value, units=units, queries=QUERIES, width=WIDTH,
                                     out_dtype=jnp.dtype(jnp.bfloat16), out_heads=8)

    def launches(fn, *args) -> int:
        closed = jax.make_jaxpr(fn)(*args)
        return sum(eqn.primitive is merged.merged_padded_p for eqn in programs.equations(closed.jaxpr))

    def tangent(fn, p, s):
        return jax.jvp(fn, (p, s), (along_padded, along_stacked))

    def gradients(fn, p, s):
        def loss(values, stats):
            return fn(values, stats)[0].astype(jnp.float32).sum()

        return jax.value_and_grad(loss, argnums=(0, 1))(p, s)

    for ours, law in ((padded_merge, padded_law), (finished_merge, finished_law)):
        assert launches(ours, padded, stacked) == 1
        for evaluate in (tangent, gradients):
            assert launches(functools.partial(evaluate, ours), padded, stacked) == 0
            results = (jax.tree.leaves(evaluate(fn, padded, stacked)) for fn in (ours, law))
            for got, ref in zip(*results, strict=True):
                np.testing.assert_array_equal(got, ref)
        # Map a non-leading dimension of the values while sharing row statistics.
        values = jnp.stack((padded, along_padded), axis=1)
        batched = jax.vmap(ours, in_axes=(1, None))
        assert launches(batched, values, stacked) == 1
        for pair, first, second in zip(batched(values, stacked), ours(padded, stacked),
                                       ours(along_padded, stacked), strict=True):
            np.testing.assert_array_equal(pair, jnp.stack((first, second)))


@contextlib.contextmanager
def _mosaic_served(name: str):
    """Mosaic GPU serving `name`'s unhooked merges as they lower: named (`generation.chosen(merge=...)`)
    where Pallas Triton serves the generation's unhooked merge (`merged.MOSAIC_SLOWER`), its config pinned
    at 16 channels a program, which every width and split here takes; else nothing held."""
    if name not in merged.MOSAIC_SLOWER:
        yield
        return
    with generation.chosen(merge="mosaic"), tuning.pinned({merged.MergedPadded: merged.MergeConfig(16)}):
        yield


@COMPILES_ON_CPU
@pytest.mark.parametrize("name", ["sm90", "sm100"])
def test_a_padded_merge_compiles_as_one_launch(name):
    """The padded merge's one Mosaic GPU launch (`merged_mosaic.launch`, row 9795) compiles spill-free for
    a compile-only B200, whose merge it serves, and an H100, pinned where Pallas Triton serves it unpinned
    (`_mosaic_served`), in one process per GPU, across: value widths 100 and 192, an unaligned and a
    multi-chunk one (predicated coalesced GMEM loads/stores); a `jax.vmap` batch of three splits (beside
    nothing but the one transpose that folds it, every launch typed by `assembled.executable_thunks`);
    `merged_finished` with and without `Initial`, and of a call that reads a row of no mass NaN (row 14204);
    and a long split of 256 slices (row 8439)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    def operands(batch, slices, rows, heads, width, *, mapped=()):
        return (jax.ShapeDtypeStruct((*mapped, batch, slices, rows, heads, width), jnp.float32),
                jax.ShapeDtypeStruct((*mapped, batch, 2, heads, slices, rows), jnp.float32))

    def plain(slices, width):
        merge = functools.partial(merged.merged_padded, SPECS["natural"], queries=4, width=width)
        return merge, operands(2, slices, 16, 8, width)

    def batched(padded, stacked):
        return tuple(merged.merged_padded(SPECS["natural"], padded, stacked, queries=4, width=64))

    def finish(spec, slices=16, *, initial=False, small=False):
        rows, heads, queries, width, out_heads, dtype = (
            (4, 1, 2, 16, 2, jnp.float32) if small else (16, 8, 4, 128, 32, jnp.bfloat16))
        args = operands(1, slices, rows, heads, width)
        if initial:
            shape = (1, heads, queries)
            state = jax.ShapeDtypeStruct(shape, jnp.float32)
            args = (*args, state, state, jax.ShapeDtypeStruct((*shape, width), jnp.float32))

        def run(p, s, *saved):
            return merged.merged_finished(spec, p, s, queries=queries, width=width, out_dtype=dtype,
                                          out_heads=out_heads,
                                          initial=template.Initial(*saved) if saved else None)
        return run, args

    natural, fold = SPECS["natural"], SPECS["fold"]
    all_cases = [
        *(KernelCase(f"width-{w}", lambda w=w: plain(16, w)) for w in (100, 192)),
        KernelCase("batched", lambda: (jax.vmap(batched), operands(2, 16, 16, 8, 64, mapped=(3,)))),
        KernelCase("finished", lambda: finish(natural)),
        KernelCase("finished-fold", lambda: finish(fold)),
        KernelCase("finished-fold-single", lambda: finish(fold, 8)),
        KernelCase("finished-massless", lambda: finish(dataclasses.replace(natural, excluded=False))),
        KernelCase("finished-initial", lambda: finish(natural, initial=True)),
        KernelCase("small-finished-initial", lambda: finish(natural, 2, initial=True, small=True)),
        KernelCase("slices-256", lambda: plain(256, 128)),
    ]

    with generation.assumed(name), _mosaic_served(name):
        records = compile_mosaic_kernels(all_cases, name)
    assert not mosaic_failures(records), "\n".join(mosaic_failures(records))
    for record in records:
        assert "error" not in record and len(record["thunks"]) == 1, record
        # A pinned config is taken uncertified (`tuning.pinned`): certified where it serves unpinned.
        assert name in merged.MOSAIC_SLOWER or (
            record["modules"] and record["modules"].items() <= record["certified"].items()), record
        (kernel,) = record["kernels"]
        assert (kernel["kind"], kernel["kernel"]) == ("mosaic_gpu", "merged_padded"), record
        assert kernel["spilled"] == kernel["shared"] == 0, record

@COMPILES_ON_CPU
@pytest.mark.parametrize("where", [*sorted(merged.MOSAIC_SLOWER), "sm90-mosaic"])
def test_a_padded_merge_lowers_on_triton_where_mosaic_measured_slower(where):
    """Compile plain, resumed and hooked merges on the measured Triton routes and forced Mosaic
    past the choice's scope (rows 9795, 12398, 12480). Check the backend's own executable evidence."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    spec = algebra.finished_form(algebra.Forward(form="full", ids=False, keys=16, scale=1.0))
    padded = jax.ShapeDtypeStruct((2, 16, 16, 8, 128), jnp.float32)
    stacked = jax.ShapeDtypeStruct((2, 2, 8, 16, 16), jnp.float32)
    init_m = jax.ShapeDtypeStruct((1, 1, 2), jnp.float32)
    init_acc = jax.ShapeDtypeStruct((1, 1, 2, 16), jnp.float32)
    small = (jax.ShapeDtypeStruct((1, 2, 4, 1, 16), jnp.float32),
             jax.ShapeDtypeStruct((1, 2, 1, 2, 4), jnp.float32))

    def plain(p, s):
        return tuple(merged.merged_padded(SPECS["natural"], p, s, queries=4, width=128))

    def resumed(p, s, im, it, ia):
        return merged.merged_finished(spec, p, s, queries=2, width=16, out_dtype=jnp.bfloat16, out_heads=2,
                                      initial=template.Initial(im, it, ia))

    def hooked(p, s):
        return merged.merged_finished(spec, p, s, queries=2, width=16, out_dtype=jnp.bfloat16, out_heads=2,
                                      output=Hook(jax.nn.sigmoid))

    if where in merged.MOSAIC_SLOWER:
        with generation.assumed(where):
            with tuning.pinned({merged.MergedPadded: merged.MergeConfig(16)}):
                records = compile_kernels([
                    KernelCase("plain", lambda: (plain, (padded, stacked))),
                    KernelCase("resumed", lambda: (resumed, (*small, init_m, init_m, init_acc)))], where)
            records += compile_kernels([KernelCase("hooked", lambda: (hooked, small))], where)
        assert len(records) == 3
        for record in records:
            assert "error" not in record and (len(record["thunks"]), record["launches"]) == (
                1, {"merged_padded": 1}), record
        return
    with generation.assumed("sm90"):
        def named_hooked(p, s):
            with generation.chosen(merge="mosaic"):
                return hooked(p, s)

        def named(p, s):
            # Named as it traces, inside the jitted body: its lowering, past the block, takes it.
            with generation.chosen(merge="mosaic"):
                return plain(p, s)

        records = compile_mosaic_kernels([
            KernelCase("hooked", lambda: (named_hooked, small)),
            KernelCase("named", lambda: (named, (padded, stacked)))], "sm90")
    assert len(records) == 2
    for record in records:
        assert not mosaic_failures([record]), record
        assert [kernel["kernel"] for kernel in record["kernels"]] == ["merged_padded"], record


def _triton_roles(spec, padded, stacked, queries, width, block):
    """Count the real references at the first and a later program, where only values are stored."""
    from jax.extend import core

    launch = functools.partial(merged._launch, units=algebra.units_of(spec), queries=queries, width=width,
                               block=block)
    (kernel,) = (eq for eq in jax.make_jaxpr(launch)(padded, stacked).jaxpr.eqns if programs.opaque(eq))
    body = kernel.params["jaxpr"]
    ids = {eq.outvars[0] for eq in body.eqns if eq.primitive.name == "program_id" and eq.params["axis"] == 3}
    for index in (0, 1):
        def at(v, index=index):
            return core.Literal(np.int32(index), v.aval) if isinstance(v, core.Var) and v in ids else v

        fixed = body.replace(eqns=[eq.replace(invars=list(map(at, eq.invars))) for eq in body.eqns])
        yield emission.emitted(fixed, 1, None, device=range(len(fixed.invars))).roles[0]


def _mosaic_kernel_body(spec, padded: jax.ShapeDtypeStruct, stacked: jax.ShapeDtypeStruct,
                        queries: int, width: int, block: int, *, target: targets.GpuTarget,
                        out_dtype=None, out_heads: int | None = None, output_mod=None,
                        output_kinds: tuple[template.Kind, ...] = (),
                        output_specs: tuple[jax.ShapeDtypeStruct, ...] = ()):
    """Trace `merged_mosaic.launch` and return its kernel equation and body jaxpr."""
    family = targets.family(target.generation) or "mma.sync"
    launch = functools.partial(
        merged_mosaic.launch, units=algebra.units_of(spec), queries=queries, width=width, block=block,
        out_dtype=out_dtype, out_heads=out_heads, output_mod=output_mod, output_kinds=output_kinds,
        family=family)
    with generation.as_target(target):
        (kernel,) = (eq for eq in programs.equations(
            jax.make_jaxpr(launch)(padded, stacked, *output_specs).jaxpr) if programs.opaque(eq))
    body = kernel.params["jaxprs"][0] if "jaxprs" in kernel.params else kernel.params["jaxpr"]
    return kernel, body


def _mosaic_emitted_roles(spec, padded: jax.ShapeDtypeStruct, stacked: jax.ShapeDtypeStruct,
                          queries: int, width: int, block: int, *, target: targets.GpuTarget,
                          out_dtype=None, out_heads: int | None = None, output_mod=None,
                          output_kinds: tuple[template.Kind, ...] = (),
                          output_specs: tuple[jax.ShapeDtypeStruct, ...] = ()) -> tuple[emitted.Role, ...]:
    """Emitted Mosaic GPU roles across block indices (`c_block == 0` vs `c_block >= 1`) from `emission`."""
    channels = 1 << (width - 1).bit_length()
    blocks = channels // block
    kernel, body = _mosaic_kernel_body(
        spec, padded, stacked, queries, width, block, target=target, out_dtype=out_dtype,
        out_heads=out_heads, output_mod=output_mod, output_kinds=output_kinds, output_specs=output_specs)
    return emission.emitted(body, min(blocks, 2), "block", device=range(len(body.invars)),
                            forms=emission.forms_of(kernel.params.get("compiler_params"))).roles


def _state_launch(spec, slices, width, *, batch=2, heads=8, queries=4, physical=None, rows=16):
    padded = jax.ShapeDtypeStruct((batch, slices, rows, heads, physical or width), jnp.float32)
    stacked = jax.ShapeDtypeStruct((batch, 2, heads, slices, rows), jnp.float32)
    return merged.merge_launch(spec, padded, stacked, queries=queries, width=width)


def test_a_gh200s_triton_merge_prices_its_slots_at_its_own_step():
    """A GH200's merge of one row's 64 channels over 16 slices against 8 and 24 against 16: its waited path
    grows by its slots' at the GH200's own in-kernel step (`_triton_slot_span`: one pass on single-chunk fast
    fold, two dependent stats-then-values passes on multi-chunk fast fold, and three on compensated natural,
    `GpuTarget.kernel_step_seconds`), priced beside its copies' path and never dropped; a chunk's padded slots
    priced as its others."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    assert target.kernel_step_seconds is not None

    def plan(spec, slices):
        launch = _state_launch(spec, slices, 64, batch=1, heads=1, queries=1, rows=1)
        return merged._planned_block(launch, target, merge="triton")

    def waited(spec, slices):
        return cost.chained(plan(spec, slices)[1], target)

    for spec, single_passes, multi_passes in ((SPECS["fold"], 1, 2), (SPECS["natural"], 3, 3)):
        block, *_ = plan(spec, 16)
        held = block * windows.chunk_width(16) / merged.TRITON_THREADS
        step = target.kernel_step_seconds * (held / 4 if held >= 4 else (held / 4) ** 0.27)
        jump = np.float64((16 * multi_passes - 8 * single_passes) * step)
        assert_computes_the_oracle(np.float64(waited(spec, 16) - waited(spec, 8)), jump,
                                   f"16 vs 8 slots' steps ({single_passes}->{multi_passes} passes)",
                                   roundings=8)
        eight = np.float64(8 * multi_passes * step)
        assert_computes_the_oracle(np.float64(waited(spec, 24) - waited(spec, 16)), eight,
                                   f"eight multi-chunk slots' steps ({multi_passes} passes)", roundings=8)
    # Nine slices fill whole chunks (`windows.chunk_width`'s), their padded slots priced as the others: the
    # same slot-bound wait as the slots those chunks hold.
    width = windows.chunk_width(9)
    assert waited(SPECS["fold"], 9) == waited(SPECS["fold"], -(-9 // width) * width)


def test_a_padded_merges_launch_work_counts_common_passes_unmasked_bytes_and_span():
    """Each row writes one pair of stats. Blocks read each slice's stats on every pass,
    and the values once per fast fold or three times for the compensated mean.
    """
    mosaic = generation.gpu_target("sm100")
    triton = generation.gpu_target("sm75")
    for form, fast in (("fold", True), ("natural", False)):
        spec = SPECS[form]
        for slices, width, chunk_count in ((8, 128, 1), (32, 128, 4), (9, 96, 2), (16, 80, 2)):
            physical = 128 if width == 80 else width
            launch = _state_launch(spec, slices, width, physical=physical)
            reads = (2 if chunk_count > 1 else 1) if fast else 3
            for target, columns in ((mosaic, width), (triton, physical)):
                block, work, grid = merged._planned_block(launch, target, merge=None)
                rows = 2 * 4 * 8
                assert grid == rows * (128 // block)
                assert work.kernels == 1 and work.span == reads * chunk_count
                assert work.operations > 0 and work.exponentials > 0
                stats = grid * 2 * reads * slices
                values = rows * columns * slices * (1 if fast else 3)
                assert work.device_bytes == 4 * (stats + values + rows * (width + 2))

    # Hold the model to the emitted accesses, independent of which block wins.
    launch = _state_launch(SPECS["fold"], 8, 128, batch=1, heads=1, queries=1, rows=8)
    for roles in (_triton_roles(SPECS["fold"], launch.padded, launch.stacked, 1, 128, 64),
                  _mosaic_emitted_roles(SPECS["fold"], launch.padded, launch.stacked, 1, 128, 64,
                                         target=mosaic)):
        first, other = roles
        assert first.fixed.device_bytes - other.fixed.device_bytes == 8
    single, split = (merged._launch_for_block(launch, block, mosaic, "tcgen05", None)[0]
                     for block in (128, 64))
    assert split.device_bytes - single.device_bytes == 8 * 2 * 4
    assert split.operations > single.operations
    tail = _state_launch(SPECS["fold"], 16, 80, physical=128)
    for roles, active in (
            (_mosaic_emitted_roles(SPECS["fold"], tail.padded, tail.stacked, 4, 80, 64, target=mosaic),
             (64, 16)), (_triton_roles(SPECS["fold"], tail.padded, tail.stacked, 4, 80, 64), (64, 64))):
        # The fast path walks stats once before reading both the values and their statistics.
        for role, columns in zip(roles, active, strict=True):
            assert [walk.device_bytes for walk in role.walks] == [8 * 2 * 4, 8 * (columns + 2) * 4]
    assert merged._planned_block(tail, mosaic, merge=None)[1].device_bytes < merged._planned_block(
        tail, triton, merge=None)[1].device_bytes


def test_a_finished_split_merge_preserves_subnormal_initial_mass():
    """When key slices are empty and `initial` carries subnormal mass (`2^-127`, row 10778), both
    `merged.merged_finished` (`_value`) and the Pallas merge kernel (`_launch`) preserve the merge law's
    normalized output `1.0` instead of flushing `state.total > 0` to `0.0`, while truly empty rows stay
    `0.0`."""
    batch, slices, rows, kv_heads, width, queries, out_heads = 1, 2, 4, 1, 16, 2, 2
    spec = algebra.finished_form(algebra.Forward(form="full", ids=False, keys=16, scale=1.0))

    def draw(_seed: int):
        padded = np.zeros((batch, slices, rows, kv_heads, width), np.float32)
        maxima = np.full((batch, kv_heads, slices, rows), -np.inf, np.float32)
        totals = np.zeros((batch, kv_heads, slices, rows), np.float32)
        stacked = np.stack([maxima, totals], axis=1)
        sub = np.float32(2.0 ** -127)
        init_m = np.zeros((batch, kv_heads, queries), np.float32)
        init_t = np.array([[[sub, 0.0]]], np.float32)
        init_acc = np.stack([np.full((batch, kv_heads, width), sub, np.float32),
                             np.zeros((batch, kv_heads, width), np.float32)], axis=2)
        return padded, stacked, init_m, init_t, init_acc

    def ours(p, s, im, it, ia):
        return merged.merged_finished(spec, p, s, queries=queries, width=width, out_dtype=jnp.bfloat16,
                                      out_heads=out_heads, initial=template.Initial(im, it, ia))

    def reference(p, s, im, it, ia):
        del p, s, im, it, ia
        return np.concatenate([np.ones((1, 1, 1, width), np.float64),
                               np.zeros((1, 1, 1, width), np.float64)], axis=2)

    assert_as_exact(jax.jit(ours), as_given(reference), draw,
                    "finished split merge preserves subnormal initial mass", seeds=FEWEST_SEEDS)


def test_a_merges_price_is_held_by_its_hook_as_its_epilogue_calls_it_for_its_target():
    """Row 12420. Price each visible gate in the launch's context and operand dtype."""
    spec = algebra.finished_form(algebra.Forward("spans", 128, ids=False, scale=1.0, natural=True,
                                                initial=True))
    def ctx_hook(o, g):
        return o * jax.nn.sigmoid(g) if _CTX_HOOK_MODE.get() == "sigmoid" else o + g

    assert tuning.holdable(ctx_hook)
    # A B200's, whose merge Mosaic GPU serves (`merged.MOSAIC_SLOWER`); width 16 tests a single candidate
    # block per hook (multi-block pricing is covered above), avoiding 4x redundant traces per hook.
    mosaic = generation.gpu_target("sm100")
    width = 16
    p_s = jax.ShapeDtypeStruct((1, 8, 16, 2, width), jnp.float32)
    s_s = jax.ShapeDtypeStruct((1, 2, 2, 8, 16), jnp.float32)
    g_s = jax.ShapeDtypeStruct((1, 1, 8, width), jnp.bfloat16)

    def price(hook):
        output = Hook(hook, (Side(g_s, template.Kind.OUTPUT),))
        launch = merged.merge_launch(spec, p_s, s_s, queries=4, width=width, out_dtype=jnp.bfloat16,
                                     out_heads=8, output=output)
        return merged._planned_block(launch, mosaic, merge=None)[1]

    w_off = price(ctx_hook)
    token = _CTX_HOOK_MODE.set("sigmoid")
    try:
        w_on = price(ctx_hook)
    finally:
        _CTX_HOOK_MODE.reset(token)
    assert w_on.exponentials > w_off.exponentials, (w_off, w_on)
    # A merge's plan is held by its hook as the epilogue calls it: its 16-bit gate widened to fp32 (a bf16 key
    # held the gated hook's plan for the subtracting one, its exponentials unpriced; a hook holding its gate
    # to fp32 raised as it was priced).

    def strict(o, g):
        assert g.dtype == jnp.float32, g.dtype
        return o * g

    def gating(o, g):
        return o * jax.nn.sigmoid(g) if g.dtype == jnp.float32 else o + g

    def subtracting(o, g):
        return o - g if g.dtype == jnp.float32 else o + g

    worked = {hook: price(hook) for hook in (strict, gating, subtracting)}
    assert worked[gating].exponentials > worked[subtracting].exponentials, worked
    # Keyed as traced for the launch's target, not the ambient one: hooks alike on an A100 and apart on a
    # B200 hold their own B200 plans.

    def on_b200(alike, apart):
        def hook(o, g):
            return apart(o, g) if generation.gpu_target().generation == "sm100" else alike(o, g)
        return hook

    with generation.assumed("sm80"):
        gated, subtracted = (price(on_b200(lambda o, g: o + g, apart)) for apart in (gating, subtracting))
    assert gated.exponentials > subtracted.exponentials, (gated, subtracted)
    # A merge's plan is held by what its hook computes (`hook_program`): a hook closing over an
    # array is planned once for its program, as one that holds none is.
    captured = jnp.ones((), jnp.float32)

    def closing(o, g):
        return o + g + captured

    def newest():
        # The plan last read and what holds it: a plan made again is held anew.
        key = next(reversed(merged._PLANNED))
        return key, merged._PLANNED[key]

    held = []
    for _ in range(2):
        price(closing)
        held.append(newest())
    assert held[0][0] == held[1][0] and held[0][1] is held[1][1]
    # Real `MergedPadded` wraps holdable hooks in `tuning.Prepared`; its pricing reads the held plan.
    op_prep = merged.MergedPadded(
        units=algebra.units_of(spec), queries=4, width=width, out_dtype=jnp.dtype(jnp.bfloat16), out_heads=8,
        output_mod=ctx_hook, output_kinds=(template.Kind.OUTPUT,),
        output_dtypes=(template.kept_dtype(jnp.bfloat16),), family="tcgen05")
    with generation.assumed("sm100"):
        ba_prep = op_prep.bind(p_s, s_s, (g_s,))
        op_prep._get_heuristics_config(ba_prep)
        made = newest()
        op_prep._get_heuristics_config(ba_prep)
        assert newest()[0] == made[0] and newest()[1] is made[1]


def test_a_mosaic_merge_reuses_inline_bodies_and_matches_two_role_pricing():
    """`merged_mosaic.launch` reuses cached `inline_mgpu` body callables across passes and repeated traces
    for the same operand signature (partitioning distinct batch shapes at the bounded `lru_cache` boundary so
    `inline_work._held` stays bounded), and finished multi-block pricing (`merged._launch_for_block`) skips
    the second emission role only where `2 * block <= min(width, read_width)`, matching 2-role emission on
    all emitted work counters and `Work.chains`."""
    mosaic = generation.gpu_target("sm100")
    spec = SPECS["fold"]
    padded = jax.ShapeDtypeStruct((1, 8, 16, 2, 128), jnp.float32)
    stacked = jax.ShapeDtypeStruct((1, 2, 2, 8, 16), jnp.float32)
    gate = jax.ShapeDtypeStruct((1, 1, 8, 128), jnp.bfloat16)
    head = jax.ShapeDtypeStruct((8,), jnp.float32)

    def hooked(o, g, h):
        return o * jax.nn.sigmoid(g) + h

    def inline_fns(p_s=padded, s_s=stacked, *, finished: bool = True):
        if finished:
            _, body = _mosaic_kernel_body(
                spec, p_s, s_s, 4, 128, 64, target=mosaic, out_dtype=jnp.bfloat16, out_heads=8,
                output_mod=hooked, output_kinds=(template.Kind.OUTPUT, template.Kind.HEAD),
                output_specs=(gate, head))
        else:
            _, body = _mosaic_kernel_body(spec, p_s, s_s, 4, 128, 64, target=mosaic)
        return [eq.params["mgpu_fn"] for eq in programs.equations(body) if eq.primitive.name == "inline_mgpu"]

    def role_work(role: emitted.Role, chunks: int) -> cost.Work:
        return role.fixed + sum((emission.repeated(w, chunks - 1) for w in role.walks), cost.Work())

    def emitted_fields(work: cost.Work, template_work: cost.Work) -> cost.Work:
        return dataclasses.replace(
            work, device_bytes=template_work.device_bytes, l2_bytes=template_work.l2_bytes,
            kernels=template_work.kernels, span=template_work.span, chains=work.chains[:-1])

    first, second = inline_fns(), inline_fns()
    assert first and first == second and len(set(first)) < len(first)
    # Unfinished stats-storing merges reuse bodies at identical shape and partition distinct batch shapes.
    stats_b1 = inline_fns(finished=False)
    assert stats_b1 and stats_b1 == inline_fns(finished=False)
    padded_b2 = jax.ShapeDtypeStruct((2, 8, 16, 2, 128), jnp.float32)
    stacked_b2 = jax.ShapeDtypeStruct((2, 2, 2, 8, 16), jnp.float32)
    assert set(stats_b1).isdisjoint(inline_fns(padded_b2, stacked_b2, finished=False))
    # Finished `width=128, block=64` has identical block-0 and block-1 roles; padded tail `width=80` differs.
    roles_full = _mosaic_emitted_roles(
        spec, padded, stacked, 4, 128, 64, target=mosaic, out_dtype=jnp.bfloat16, out_heads=8,
        output_mod=hooked, output_kinds=(template.Kind.OUTPUT, template.Kind.HEAD),
        output_specs=(gate, head))
    assert roles_full[0] == roles_full[1]
    output = Hook(hooked, (Side(gate, template.Kind.OUTPUT), Side(head, template.Kind.HEAD)))
    full = merged.merge_launch(spec, padded, stacked, queries=4, width=128, out_dtype=jnp.bfloat16,
                               out_heads=8, output=output)
    key = merged._hook_program(hooked, full.call.output_kinds, full.sides, 2, 64)
    work_full, launched_full = merged._launch_for_block(full, 64, mosaic, "tcgen05", key)
    expected_full = emission.repeated(role_work(roles_full[0], 1) + role_work(roles_full[1], 1), 8)
    assert launched_full == 16
    assert emitted_fields(work_full, expected_full) == expected_full
    assert work_full.chains[-1].whole_copies == 1.0
    roles_tail = _mosaic_emitted_roles(
        spec, padded, stacked, 4, 80, 64, target=mosaic, out_dtype=jnp.bfloat16, out_heads=8)
    assert roles_tail[0].fixed.device_bytes > roles_tail[1].fixed.device_bytes
    tail = merged.merge_launch(spec, padded, stacked, queries=4, width=80, out_dtype=jnp.bfloat16,
                               out_heads=8)
    work_tail, _ = merged._launch_for_block(tail, 64, mosaic, "tcgen05", None)
    expected_tail = emission.repeated(role_work(roles_tail[0], 1) + role_work(roles_tail[1], 1), 8)
    assert emitted_fields(work_tail, expected_tail) == expected_tail
    assert work_tail.chains[-1].whole_copies == 1.0


def test_merge_role_cache_matches_uncached_across_split_counts():
    """`merged._launch_for_block` caches emitted body roles in `_MERGE_ROLES` across split counts sharing
    `(chunk_width, multi_chunk)` and produces bit-exact `(Work, launched)` against uncached emission on both
    Mosaic GPU (`tcgen05`) and Pallas Triton (`sm90`)."""
    spec = SPECS["fold"]
    for target_name, family in (("sm100", "tcgen05"), ("sm90", None)):
        target = generation.gpu_target(target_name)
        merged._PLANNED.clear()
        merged._MERGE_ROLES.clear()
        def priced(slices, target=target, family=family):
            padded = jax.ShapeDtypeStruct((1, slices, 16, 2, 128), jnp.float32)
            stacked = jax.ShapeDtypeStruct((1, 2, 2, slices, 16), jnp.float32)
            launch = merged.merge_launch(spec, padded, stacked, queries=4, width=128,
                                         out_dtype=jnp.bfloat16, out_heads=8)
            return merged._launch_for_block(launch, 64, target, family, None)

        cached = {slices: priced(slices) for slices in (2, 4, 8, 16, 32, 64)}
        assert 1 <= len(merged._MERGE_ROLES) < len(cached), target_name
        for slices, expected in cached.items():
            merged._MERGE_ROLES.clear()
            fresh = priced(slices)
            assert fresh == expected, (target_name, slices, fresh, expected)
            chunks = -(-slices // windows.chunk_width(slices))
            pass_count = 2 if chunks > 1 else 1
            work = fresh[0]
            assert work.span == float(pass_count * chunks), (target_name, slices, work.span)
            waited = work.chains[-1] if family is not None else work.chains[-2]
            assert waited.whole_copies == float(pass_count * chunks), (target_name, slices, waited)
            if family is None:
                expected_slot = merged._triton_slot_span(64, slices, passes=pass_count)
                assert work.chains[-1].span == expected_slot, (slices, work.chains[-1].span, expected_slot)


def _assert_multi_chunk_cancellation(units) -> None:
    """Multi-chunk cancellation (folded exponent args `0, -25, 0` and double cancellation `0, -20, -40, 0,
    -20`) matches `means.merged_state_chunked` bit-for-bit and preserves the small surviving term."""
    from dew.algebra import means

    scale = units.scale * algebra.LOG2E
    cases = (
        (3, (1.0, 1.0, -1.0), (0.0, np.float32(-25.0 / scale), 0.0)),
        (5, (1.0, 1.0, 1.0, -1.0, -1.0),
         (0.0, np.float32(-20.0 / scale), np.float32(-40.0 / scale), 0.0, np.float32(-20.0 / scale))),
    )
    for chunks, vals, mags in cases:
        o_mc = jnp.zeros((chunks, 2, 1, 4), jnp.float32)
        m_mc = jnp.zeros((chunks, 2, 1), jnp.float32)
        t_mc = jnp.zeros((chunks, 2, 1), jnp.float32)
        v_mc = jnp.ones((chunks, 2, 1), bool)
        for idx, (val, mag) in enumerate(zip(vals, mags, strict=True)):
            o_mc = o_mc.at[idx, 0].set(np.float32(val))
            m_mc = m_mc.at[idx, 0].set(np.float32(mag))
            t_mc = t_mc.at[idx, 0].set(np.float32(1.0))

        def run_mc(o, mx, tot, v, *, n=chunks):
            return algebra.finished_merged_chunked(
                units, lambda c: (o[c], mx[c], tot[c], v[c]), n,
                load_stats=lambda c: (mx[c], tot[c], v[c]))

        def load_ref(c, *, o=o_mc, tot=t_mc, mx=m_mc, v=v_mc):
            return o[c], tot[c], mx[c], v[c]

        got_mc = jax.jit(run_mc)(o_mc, m_mc, t_mc, v_mc)
        ref_mc = means.merged_state_chunked(load_ref, chunks, units, 0)
        for leaf_g, leaf_r in zip(got_mc[:3], (ref_mc[0], ref_mc[2], ref_mc[1]), strict=True):
            np.testing.assert_array_equal(np.asarray(leaf_g), np.asarray(leaf_r))
        assert float(np.asarray(got_mc.acc)[0, 0]) > 0.0


def test_fast_merged_chunked_matches_law_on_ordinary_and_extreme_states():
    """Guarded single-pass `finished_merged_chunked` on folded units matches the plain merge on ordinary
    single- and multi-chunk states (check 1, calling `load_stats` iff `chunks > 1`) and falls back cleanly on
    every extreme boundary: tiny outputs under negative exponent gaps, huge outputs, extreme underflow gaps
    where peak outputs cancel, massless rows, subnormal totals, and NaN held outputs."""
    from dew.algebra import means

    spec = SPECS["fold"]
    units = algebra.units_of(spec)
    assert algebra.fast_merge_eligible(units)

    def run_chunked(out, m, t, valid, *, chunks: int):
        chunk = out.shape[0] // chunks
        out_c, m_c, t_c, v_c = (x.reshape(chunks, chunk, *x.shape[1:]) for x in (out, m, t, valid))
        stats_calls = 0

        def load_stats(c):
            nonlocal stats_calls
            stats_calls += 1
            return m_c[c], t_c[c], v_c[c]

        got = algebra.finished_merged_chunked(
            units, lambda c: (out_c[c], m_c[c], t_c[c], v_c[c]), chunks, load_stats=load_stats)
        ref = means.merged_state_chunked(
            lambda c: (out_c[c], jnp.where(t_c[c] >= 0, t_c[c], 0.0), m_c[c], v_c[c]), chunks, units, 0)
        return got, algebra.Partial(ref[0], ref[2], ref[1]), stats_calls

    def plain(out, m, t, valid=None):
        holds = (t > 0) if valid is None else (t > 0) & valid
        top = jnp.max(jnp.where(holds, m, -jnp.inf), axis=0, keepdims=True)
        weights = jnp.where(holds, t * jnp.exp((m - top) * units.scale), 0.0)
        total = jnp.sum(weights, axis=0)
        w_laid = weights if out.ndim == weights.ndim else weights[..., None]
        weighted = jnp.sum(w_laid * out, axis=0)
        total_laid = total if weighted.ndim == total.ndim else total[:, None]
        return weighted / total_laid, total

    # Ordinary single-chunk (Triton 3D layout `[S, R, C]`) and multi-chunk (Mosaic 2D layout `[S, C]`), the
    # last a partial chunk: 11 valid slices over two chunks of 8.
    for slices, chunks, layout_3d, held in ((8, 1, True, 8), (16, 2, False, 16), (16, 2, False, 11)):
        chunk = slices // chunks

        def draw(seed, *, slices=slices, layout_3d=layout_3d):
            rng = np.random.default_rng([1796, slices, seed])
            out = rng.standard_normal((slices, 4, 16) if layout_3d else (slices, 16)).astype(np.float32)
            rows = 4 if layout_3d else 1
            m_row = rng.standard_normal((slices, rows)).astype(np.float32)
            t_row = (0.5 + np.abs(rng.standard_normal((slices, rows)))).astype(np.float32)
            t_row[3] = 0.0
            m = m_row if layout_3d else np.broadcast_to(m_row, (slices, 16)).copy()
            t = t_row if layout_3d else np.broadcast_to(t_row, (slices, 16)).copy()
            return out, m, t

        def valid(m, *, held=held):
            rows = (jnp.arange(m.shape[0]) < held).reshape(-1, *(1,) * (m.ndim - 1))
            return jnp.broadcast_to(rows, m.shape)

        def ours(out, m, t, *, chunks=chunks, chunk=chunk):
            out_c, m_c, t_c, v_c = (x.reshape(chunks, chunk, *x.shape[1:]) for x in (out, m, t, valid(m)))
            got = algebra.finished_merged_chunked(
                units, lambda c: (out_c[c], m_c[c], t_c[c], v_c[c]), chunks,
                load_stats=lambda c: (m_c[c], t_c[c], v_c[c]))
            return got.acc, got.total

        assert_as_exact(jax.jit(ours), as_given(lambda out, m, t, valid=valid: plain(out, m, t, valid(m))),
                        draw, f"fast merged chunked ({chunks} chunks, {held} held)", seeds=MERGE_SEEDS)
        out0, m0, t0 = draw(0)
        got, ref, stats_calls = run_chunked(jnp.asarray(out0), jnp.asarray(m0), jnp.asarray(t0),
                                            jnp.ones(m0.shape, bool), chunks=chunks)
        assert (stats_calls > 0) == (chunks > 1), (chunks, stats_calls)
        np.testing.assert_array_equal(np.asarray(got.m), np.asarray(ref.m))

    # Extreme edge cases must trigger fallback and match `means.merged_state_chunked` bit-for-bit.
    zeros = jnp.zeros((8, 1, 4), jnp.float32)
    z1, o1 = jnp.zeros((8, 1), jnp.float32), jnp.ones((8, 1), jnp.float32)
    ones_v = jnp.ones((8, 1), bool)
    extreme_cases = [
        (zeros.at[0].set(np.float32(2.0 ** -120)), jnp.full((8, 1), -300.0, jnp.float32).at[1].set(0.0), o1),
        (zeros.at[0].set(np.float32(3e38)).at[1].set(np.float32(3e38)), z1, o1),
        (zeros.at[0].set(1.0), jnp.full((8, 1), -1000.0, jnp.float32).at[1].set(0.0), o1),
        (zeros.at[0].set(1.0), z1, z1),
        (zeros.at[0].set(1.0), z1, jnp.full((8, 1), np.float32(2.0 ** -130), jnp.float32)),
        (zeros.at[0].set(1.0).at[1].set(np.float32(2.0 ** 120)), z1,
         z1.at[0].set(1.0).at[1].set(np.float32(2.0 ** -130))),
        (zeros.at[0].set(1.0).at[1].set(1.0).at[2].set(-1.0),
         z1.at[1].set(np.float32(-25.0 / (units.scale * algebra.LOG2E))), z1.at[:3].set(1.0)),
        (zeros.at[0].set(jnp.nan), z1, o1),
    ]
    @jax.jit
    def one_chunk(o, mx, tot, v):
        got = algebra.finished_merged_chunked(units, lambda c: (o[c], mx[c], tot[c], v[c]), 1)
        ref = means.merged_state_chunked(
            lambda c: (o[c], jnp.where(tot[c] >= 0, tot[c], 0.0), mx[c], v[c]), 1, units, 0)
        return got, algebra.Partial(ref[0], ref[2], ref[1])

    for case_index, (out, m, t) in enumerate(extreme_cases):
        got_jit, ref = one_chunk(out[None], m[None], t[None], ones_v[None])
        candidates = (got_jit,) if case_index else (run_chunked(out, m, t, ones_v, chunks=1)[0], got_jit)
        for candidate in candidates:
            for leaf_g, leaf_r in zip(candidate, ref, strict=True):
                np.testing.assert_array_equal(np.asarray(leaf_g), np.asarray(leaf_r))

    _assert_multi_chunk_cancellation(units)
