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
from reference_error import as_given, assert_as_exact, assert_computes_the_oracle, assert_rows_near

from dew._rime import facts as cost
from dew.nn import programs
from dew.nn.kernels import generation, targets, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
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
    pytest.param("natural", id="natural", marks=pytest.mark.check1_shards(seeds=64, per_task=16)),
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
    # The natural form's second derivative spreads its draws' ratios past the judge's tail (the anchors' own
    # exponential beside the masses'), which twice the draws resolve.
    seeds = MERGE_SEEDS if form == "fold" else 2 * MERGE_SEEDS
    assert_as_exact(program, reference, _drawn, f"a padded merge, {form}", seeds=seeds)


def test_a_differentiated_padded_merge_runs_only_its_law():
    """An undifferentiated `merged_padded` or `merged_finished` call emits one `merged_padded_p` launch;
    under `jax.jvp` or `jax.value_and_grad`, it opts into `Realization.differentiated_meaning`, so the
    primal comes from the law's JVP with zero backend merge launches beside it and matches the law's
    primal, tangent, and gradients to within their roundings (`_alike`): the merge's sums are plain, so a
    program that fuses them rounds as it orders them."""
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
                _alike(got, ref)
        # Map a non-leading dimension of the values while sharing row statistics.
        values = jnp.stack((padded, along_padded), axis=1)
        batched = jax.vmap(ours, in_axes=(1, None))
        assert launches(batched, values, stacked) == 1
        for pair, first, second in zip(batched(values, stacked), ours(padded, stacked),
                                       ours(along_padded, stacked), strict=True):
            _alike(pair, jnp.stack((first, second)))


def _alike(got, ref) -> None:
    """`got` equal to `ref` within a few roundings of its dtype, each row by its own magnitude
    (`assert_rows_near`): two programs of one plain merge, each summing in its own order."""
    eps = float(jnp.finfo(jnp.asarray(got).dtype).eps)
    assert_rows_near(np.atleast_1d(np.asarray(got, np.float64)), np.atleast_1d(np.asarray(ref, np.float64)),
                     "a differentiated merge against its law", scaled=4 * eps)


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
    """A GH200's merge of one row's 64 channels over two chunks' slices against one's and three chunks'
    against two's (`merged_mosaic.TRITON_SLICES` a chunk): its waited path
    grows by its slots' at the GH200's own in-kernel step (`_triton_slot_span`: one pass on one chunk, two
    dependent stats-then-values passes on several, fold and natural units alike,
    `GpuTarget.kernel_step_seconds`), priced beside its copies' path and never dropped; a chunk's padded slots
    priced as its others."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    assert target.kernel_step_seconds is not None
    kernel_step = target.kernel_step_seconds

    def plan(spec, slices):
        launch = _state_launch(spec, slices, 64, batch=1, heads=1, queries=1, rows=1)
        return merged._planned_candidate(launch, target, merge="triton")

    def waited(spec, slices):
        return cost.chained(plan(spec, slices).work, target)

    single_passes, multi_passes = 1, 2
    chunk = merged_mosaic.TRITON_SLICES

    def step_of(block: int) -> float:
        held = block * chunk / merged.TRITON_THREADS
        return kernel_step * (held / 4 if held >= 4 else (held / 4) ** 0.27)
    for spec in (SPECS["fold"], SPECS["natural"]):
        p1, p2, p3 = plan(spec, chunk), plan(spec, 2 * chunk), plan(spec, 3 * chunk)
        w1, w2, w3 = (cost.chained(p.work, target) for p in (p1, p2, p3))
        jump = np.float64(
            2 * chunk * multi_passes * step_of(p2.block) - chunk * single_passes * step_of(p1.block)
        )
        assert_computes_the_oracle(
            np.float64(w2 - w1), jump,
            f"two chunks' slots vs one's ({single_passes}->{multi_passes} passes)", roundings=8,
        )
        further = np.float64(
            3 * chunk * multi_passes * step_of(p3.block) - 2 * chunk * multi_passes * step_of(p2.block)
        )
        assert_computes_the_oracle(
            np.float64(w3 - w2), further,
            f"a further chunk's slots' steps ({multi_passes} passes)", roundings=8,
        )
    # Slices short of a whole chunk fill it (`merged_mosaic.chunk_slices`), their padded slots priced as the
    # others: the same slot-bound wait as the slots that chunk holds.
    width = merged_mosaic.chunk_slices(chunk + 1, mosaic=False)
    assert waited(SPECS["fold"], chunk + 1) == waited(SPECS["fold"], -(-(chunk + 1) // width) * width)


def test_a_padded_merges_launch_work_counts_common_passes_unmasked_bytes_and_span(tmp_path):
    """Each row writes one pair of stats. Blocks read each slice's stats on every pass, and its values once,
    fold and natural units alike.
    """
    mosaic = generation.gpu_target("sm100")
    triton = generation.gpu_target("sm75")
    # Each family's chunks: Mosaic's eight slices a pass (`windows.chunk_width`), Triton's thirty-two
    # (`merged_mosaic.TRITON_SLICES`).
    for form in ("fold", "natural"):
        spec = SPECS[form]
        for slices, width, chunks in ((8, 128, (1, 1)), (32, 128, (4, 1)), (64, 128, (8, 2)), (9, 96, (2, 1)),
                                      (16, 80, (2, 1))):
            physical = 128 if width == 80 else width
            launch = _state_launch(spec, slices, width, physical=physical)
            for target, columns, chunk_count in ((mosaic, width, chunks[0]), (triton, physical, chunks[1])):
                reads = 2 if chunk_count > 1 else 1
                cand = merged._planned_candidate(launch, target, merge=None)
                block, work, grid = cand.block, cand.work, cand.programs
                rows = 2 * 4 * 8
                assert grid == rows * (128 // block)
                assert work.kernels == 1 and work.span == reads * chunk_count
                assert work.operations > 0 and work.exponentials > 0
                stats = grid * 2 * reads * slices
                values = rows * columns * slices
                assert work.device_bytes == 4 * (stats + values + rows * (width + 2))

    # Hold the model to the emitted accesses, independent of which block wins.
    launch = _state_launch(SPECS["fold"], 8, 128, batch=1, heads=1, queries=1, rows=8)
    for roles in (_triton_roles(SPECS["fold"], launch.padded, launch.stacked, 1, 128, 64),
                  _mosaic_emitted_roles(SPECS["fold"], launch.padded, launch.stacked, 1, 128, 64,
                                         target=mosaic)):
        first, other = roles
        assert first.fixed.device_bytes - other.fixed.device_bytes == 8
    single, split = (merged._block_work(launch, block, mosaic, "tcgen05", None)[0]
                     for block in (128, 64))
    assert split.device_bytes - single.device_bytes == 8 * 2 * 4

    # Row 18914/18917 review: `launch_work` and `priced_launch` honor Mosaic pins, in-process refusals,
    # persisted certification verdicts (zero in-process refusals), and explicit exhaustion (`None`).
    from dew._rime import facts as cost
    from dew.nn import programs
    from dew.nn.kernels import tuning, verdict_store
    from dew.nn.kernels.templates import assembled, refusals, report

    base_block = merged._planned_candidate(launch, mosaic, merge="mosaic").block
    alt_block = 64 if base_block == 128 else 128
    alt_work, _, _ = merged._block_work(launch, alt_block, mosaic, "tcgen05", None)
    alt_warps = float(merged.merged_mosaic.THREADS // merged.mgpu_utils.WARP_SIZE)
    alt_cand = merged._candidate_for_block(
        launch, alt_block, mosaic, "tcgen05", None,
        calibrated=cost.calibration_active(mosaic, "rows"), warps=alt_warps)
    alt_analytical = merged._candidate_for_block(
        launch, alt_block, mosaic, "tcgen05", None, calibrated=False, warps=alt_warps)
    with generation.assumed(mosaic):
        traced = jax.make_jaxpr(lambda p, s: merged.merged_padded(
            SPECS["fold"], p, s, queries=1, width=128))(launch.padded, launch.stacked).jaxpr
    (eq,) = [e for e in programs.equations(traced) if e.primitive is merged.merged_padded_p]
    with tuning.pinned({merged.MergedPadded: merged.MergeConfig(alt_block)}):
        assert merged.launch_work(eq, mosaic) == alt_work
        assert merged.priced_launch(launch, mosaic) == alt_cand.seconds
        assert merged.priced_launch(launch, mosaic, calibrated=False) == alt_analytical.seconds
    with generation.assumed(mosaic):
        op = merged._mosaic_op(launch, mosaic)
        ba = op.bind(launch.padded, launch.stacked, ())
        with refusals.scope():
            refusals.refuse_launch(op, ba, merged.MergeConfig(base_block), ("merged_padded",))
            assert merged.launch_work(eq, mosaic) == alt_work
            assert merged.priced_launch(launch, mosaic) == alt_cand.seconds
        # Warm restarted worker: persisted spill verdict alone (no in-process refusals) steps to `alt_block`.
        sm100_dev = generation.compile_only_gpus("sm100")[0]
        spilled = {"merged_padded": ("mod", assembled.Binary(
            "merged_padded", "launch", 168, 0, "mosaic_gpu", spilled=64))}
        with verdict_store.verdicts_kept_in(str(tmp_path)), refusals.certifying(sm100_dev):
            identity = refusals._identity(op, ba, mosaic)
            v_target = report.verdict_target(sm100_dev)
            v_key = report._verdict_key(identity, merged.MergeConfig(base_block), refusals._reversed(op),
                                        report.op_provenance(op, ba.arguments), v_target)
            verdict_store.store_verdict(v_target, v_key, spilled)
            with refusals.scope():
                assert merged.launch_work(eq, mosaic) == alt_work
                assert merged.priced_launch(launch, mosaic) == alt_cand.seconds
        # Exhausting every candidate block keeps exhaustion explicit (`None`) rather than resurrecting argmin,
        # and `attention_decode._priced_slices` / `plan` exclude unavailable native merges across both priced
        # and unpriced selection (including deferred one-slice output).
        with refusals.scope():
            for blk in merged._candidate_blocks(launch.call.width, launch.slices, mosaic=True):
                refusals.refuse_launch(op, ba, merged.MergeConfig(blk), ("merged_padded",))
            assert merged.launch_work(eq, mosaic) is None
            assert merged.priced_launch(launch, mosaic) is None
            _check_exhausted_decode_merges(mosaic)
    assert split.operations > single.operations
    # A tail of several chunks in both families, each walk a chunk of its family's width.
    tail = _state_launch(SPECS["fold"], 40, 80, physical=128)
    for roles, active, chunk in (
            (_mosaic_emitted_roles(SPECS["fold"], tail.padded, tail.stacked, 4, 80, 64, target=mosaic),
             (64, 16), 8),
            (_triton_roles(SPECS["fold"], tail.padded, tail.stacked, 4, 80, 64), (64, 64),
             merged_mosaic.TRITON_SLICES)):
        # The merge walks stats once before reading both the values and their statistics.
        for role, columns in zip(roles, active, strict=True):
            assert [walk.device_bytes for walk in role.walks] == [chunk * 2 * 4, chunk * (columns + 2) * 4]
    assert merged._planned_candidate(tail, mosaic, merge=None).work.device_bytes < merged._planned_candidate(
        tail, triton, merge=None).work.device_bytes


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
        return merged._planned_candidate(launch, mosaic, merge=None).work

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


def test_a_hooked_mosaic_merges_kernel_keeps_its_program_every_process_states():
    """A gated, head-biased finished Mosaic GPU merge (`merged_mosaic.launch`, its `output_mod` beside it)
    traced for a B200: its kernel's program is one every process states, so a hooked launch of it is kept
    (`kept_lowerings`), each of its `inline_mgpu` bodies a frozen form keyed by its geometry. Its bodies
    closures local to cached factories, its launch was keyed by none and lowered again in every process."""
    from dew.nn.kernels.templates import kept_lowerings

    padded = jax.ShapeDtypeStruct((1, 8, 16, 2, 128), jnp.float32)
    stacked = jax.ShapeDtypeStruct((1, 2, 2, 8, 16), jnp.float32)
    sides = (jax.ShapeDtypeStruct((1, 1, 8, 128), jnp.bfloat16), jax.ShapeDtypeStruct((8,), jnp.float32))

    def hooked(o, g, h):
        return o * jax.nn.sigmoid(g) + h

    _, body = _mosaic_kernel_body(
        SPECS["fold"], padded, stacked, 4, 128, 64, target=generation.gpu_target("sm100"),
        out_dtype=jnp.bfloat16, out_heads=8, output_mod=hooked,
        output_kinds=(template.Kind.OUTPUT, template.Kind.HEAD), output_specs=sides)
    assert kept_lowerings.hooked_program(body)[1]


def test_a_mosaic_merge_reuses_inline_bodies_and_matches_two_role_pricing():
    """`merged_mosaic.launch` reuses its `inline_mgpu` bodies' forms across passes and repeated traces, one
    form a geometry whatever its operands' batch (`inline_work.body_work` keys their shapes beside it), and
    finished multi-block pricing (`merged._launch_for_block`) skips the second emission role only where
    `2 * block <= min(width, read_width)`, matching 2-role emission on all emitted work counters and
    `Work.chains`."""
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

    def emitted_fields(work: cost.Work, template_work: cost.Work) -> cost.Work:
        return work.replace(
            device_bytes=template_work.device_bytes, l2_bytes=template_work.l2_bytes,
            kernels=template_work.kernels, span=template_work.span, chains=work.chains[:-1])

    first, second = inline_fns(), inline_fns()
    assert first and first == second
    # A two-chunk merge's passes read its stats and its values through one body each, chunk by chunk.
    passes = inline_fns(jax.ShapeDtypeStruct((1, 16, 16, 2, 128), jnp.float32),
                        jax.ShapeDtypeStruct((1, 2, 2, 16, 16), jnp.float32))
    assert len(set(passes)) < len(passes)
    # Unfinished stats-storing merges take the same forms at another batch, its shapes their counts' keys.
    stats_b1 = inline_fns(finished=False)
    padded_b2 = jax.ShapeDtypeStruct((2, 8, 16, 2, 128), jnp.float32)
    stacked_b2 = jax.ShapeDtypeStruct((2, 2, 2, 8, 16), jnp.float32)
    assert stats_b1 and stats_b1 == inline_fns(padded_b2, stacked_b2, finished=False)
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
    work_full, launched_full, _ = merged._block_work(full, 64, mosaic, "tcgen05", key)
    expected_full = emission.repeated(
        merged._merge_role_work(roles_full[0], 1) + merged._merge_role_work(roles_full[1], 1), 8)
    assert launched_full == 16
    assert emitted_fields(work_full, expected_full) == expected_full
    assert work_full.chains[-1] == cost.Chain(
        whole_copies=1.0, whole_copy_bytes=(8 * 8 * 128 * 4 + 8 * 8 * 2 * 2 * 4) / 16)
    roles_tail = _mosaic_emitted_roles(
        spec, padded, stacked, 4, 80, 64, target=mosaic, out_dtype=jnp.bfloat16, out_heads=8)
    assert roles_tail[0].fixed.device_bytes > roles_tail[1].fixed.device_bytes
    tail = merged.merge_launch(spec, padded, stacked, queries=4, width=80, out_dtype=jnp.bfloat16,
                               out_heads=8)
    work_tail, _, _ = merged._block_work(tail, 64, mosaic, "tcgen05", None)
    expected_tail = emission.repeated(
        merged._merge_role_work(roles_tail[0], 1) + merged._merge_role_work(roles_tail[1], 1), 8)
    assert emitted_fields(work_tail, expected_tail) == expected_tail
    assert work_tail.chains[-1] == cost.Chain(
        whole_copies=1.0, whole_copy_bytes=(8 * 8 * 80 * 4 + 8 * 8 * 2 * 2 * 4) / 16)


def test_merge_role_cache_matches_uncached_across_split_counts():
    """`merged._block_work` caches emitted body roles in `_MERGE_ROLES` across split counts sharing
    `(chunk_width, multi_chunk)` and produces bit-exact `(Work, launched)` against uncached emission on both
    Mosaic GPU (`tcgen05`) and Pallas Triton (`sm90`)."""
    spec = SPECS["fold"]
    for target_name, family in (("sm100", "tcgen05"), ("sm90", None)):
        target = generation.gpu_target(target_name)
        merged._PLANNED.clear()
        merged._MERGE_ROLES.clear()
        def launch_of(slices):
            padded = jax.ShapeDtypeStruct((1, slices, 16, 2, 128), jnp.float32)
            stacked = jax.ShapeDtypeStruct((1, 2, 2, slices, 16), jnp.float32)
            return merged.merge_launch(spec, padded, stacked, queries=4, width=128,
                                       out_dtype=jnp.bfloat16, out_heads=8)

        def priced(slices, target=target, family=family):
            return merged._block_work(launch_of(slices), 64, target, family, None)[:2]

        cached = {slices: priced(slices) for slices in (2, 4, 8, 16, 32, 64, 128)}
        quotes: dict[int, float] = {}
        for slices, expected in cached.items():
            merged._MERGE_ROLES.clear()
            fresh = priced(slices)
            assert fresh == expected, (target_name, slices, fresh, expected)
            chunks = -(-slices // merged_mosaic.chunk_slices(slices, mosaic=family is not None))
            pass_count = 2 if chunks > 1 else 1
            work, launched = fresh
            assert work.span == float(pass_count * chunks), (target_name, slices, work.span)
            launch = launch_of(slices)
            quoted = merged.priced_launch(launch, target, calibrated=False)
            assert quoted is not None and quoted > 0.0, (target_name, slices, quoted)
            quotes[slices] = quoted
            # Dependent waited-copy / slot-path chains must actively contribute to `launch_seconds`
            # whenever multi-chunk / waited latency chains are priced (row 19187).
            with_chains = cost.launch_seconds(work, launched, target)
            no_chains = cost.launch_seconds(work.replace(chains=()), launched, target)
            assert with_chains > no_chains, (target_name, slices, with_chains, no_chains)
        if family is not None:
            assert quotes[128] > quotes[64] > quotes[32] > quotes[16], (target_name, quotes)
        else:
            assert quotes[128] > quotes[64], (target_name, quotes)


@pytest.mark.parametrize("axis", ["fsdp", "tensor"])
@pytest.mark.parametrize("name", ["sm90", "sm100"])
def test_a_merge_is_priced_on_a_mesh_as_off_it(name, axis):
    """A decode step's plan prices its split walks' merges before the step's map, under the caller's mesh,
    whose axis is automatic: a finished merge on Pallas Triton (sm90) and on Mosaic GPU (sm100) costs there
    what it costs with no mesh. Its launch, traced under that mesh, was refused (`sharding.per_shard`), so a
    server over two GPUs raised as it started."""
    target = generation.gpu_target(name)
    padded = jax.ShapeDtypeStruct((1, 16, 16, 2, 128), jnp.float32)
    stacked = jax.ShapeDtypeStruct((1, 2, 2, 16, 16), jnp.float32)
    launch = merged.merge_launch(SPECS["fold"], padded, stacked, queries=4, width=128,
                                 out_dtype=jnp.bfloat16, out_heads=8)
    mesh = jax.sharding.AbstractMesh((2,), (axis,), axis_types=(jax.sharding.AxisType.Auto,))
    with generation.assumed(target):
        with jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, target)):
            split = merged.priced_launch(launch, target)
        assert split is not None and split == merged.priced_launch(launch, target)


def _check_exhausted_decode_merges(mosaic: targets.GpuTarget) -> None:
    """Verify `_priced_slices` and `plan` exclude exhausted merges in both priced and unpriced selection,
    falling back to single-slice non-merging or `None` when even deferred one-slice output is refused."""
    from dew.nn.kernels.templates import attention_decode

    q_s = jax.ShapeDtypeStruct((1, 1, 8, 128), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((1, 4096, 8, 128), jnp.bfloat16)
    sp_s = template.spans(1, 4096, 1)
    bind_s = functools.partial(attention_decode._stream_op, q_s, k_s, k_s, scale=None, table=None,
                               sources=None, scales=None, in_key=False, accurate=False)
    op1, ba1 = bind_s(sp_s, None, partial=False)
    t1 = op1.streaming(ba1, op1.remaining(ba1), mosaic)
    bound_s = functools.partial(bind_s, sp_s, None, partial=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(merged, "priced_launch",
                   lambda cur, tgt, **_kw: None if cur.slices == 2 else 1e-4)
        picked = attention_decode._priced_slices(
            q_s, k_s, sp_s, None, t1, [2, 4], scale=None, target=mosaic,
            bound=bound_s, proxy=None, single_launch=(op1, ba1), finished=None, alone=False)
    assert isinstance(picked, tuple) and picked[0] == 4, picked
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(merged, "priced_launch", lambda *_a, **_kw: None)
        picked_all = attention_decode._priced_slices(
            q_s, k_s, sp_s, None, t1, [2, 4], scale=None, target=mosaic,
            bound=bound_s, proxy=None, single_launch=(op1, ba1), finished=None, alone=False)
        assert isinstance(picked_all, tuple) and picked_all[0] == 1, picked_all
        q_d = jax.ShapeDtypeStruct((1, 4, 2, 128), jnp.bfloat16)
        k_d = jax.ShapeDtypeStruct((1, 4096, 2, 128), jnp.bfloat16)
        sp_d = template.spans(4, 4096, 1)
        plan_plain = attention_decode.plan(q_d, k_d, k_d, sp_d, None, scale=None, target=mosaic)
        assert plan_plain is not None and plan_plain.slices == 1 and plan_plain.finish.kind == "direct"
        # Unfinished 1-slice decode uses `algebra.merged_state` (never `MergedPadded`), so refusing native
        # merges must keep the 1-slice resumable state plan instead of rejecting it.
        plan_unfin = attention_decode.plan(
            q_d, k_d, k_d, sp_d, None, scale=None, target=mosaic, defer_output=True, finished=None)
        assert plan_unfin is not None and plan_unfin.slices == 1
        assert plan_unfin.finish.kind == "algebra_state", plan_unfin
        out_hook = Hook(lambda y: y * 1.5, ())
        plan_def = attention_decode.plan(
            q_d, k_d, k_d, sp_d, None, scale=None, target=mosaic,
            defer_output=True, finished=(out_hook, 8))
        assert plan_def is None, plan_def
    # Unpriced dispatch with a refusal on only the preferred split count reselects an alternate legal split
    # instead of dropping straight to `slices == 1`.
    from dew.nn.kernels.templates import attention_mosaic

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(attention_mosaic.MosaicForward, "price_config", lambda *_a, **_kw: None)
        base_unpriced = attention_decode.plan(q_d, k_d, k_d, sp_d, None, scale=None, target=mosaic)
        assert base_unpriced is not None and base_unpriced.slices > 1, base_unpriced
        blocked = base_unpriced.slices
        mp.setattr(merged, "priced_launch",
                   lambda launch, *_a, **_kw: None if launch.slices == blocked else 1e-6)
        alt_unpriced = attention_decode.plan(q_d, k_d, k_d, sp_d, None, scale=None, target=mosaic)
        assert alt_unpriced is not None and alt_unpriced.slices > 1 and alt_unpriced.slices != blocked, (
            blocked, alt_unpriced)


def test_a_chunked_merge_is_on_par_with_the_plain_merge():
    """`finished_merged_chunked` (`means.merged_state_chunked`) on folded units is on par with the plain
    merge on ordinary single- and multi-chunk states, a partial last chunk among them (check 1), and reads a
    chunk's stats alone (`load_stats`) where it walks several chunks, one chunk's loads once."""
    spec = SPECS["fold"]
    units = algebra.units_of(spec)

    def stats_read(out, m, t, *, chunks: int) -> int:
        chunk = out.shape[0] // chunks
        out_c, m_c, t_c = (x.reshape(chunks, chunk, *x.shape[1:]) for x in (out, m, t))
        v_c = jnp.ones(m_c.shape, bool)
        calls = 0

        def load_stats(c):
            nonlocal calls
            calls += 1
            return m_c[c], t_c[c], v_c[c]

        algebra.finished_merged_chunked(units, lambda c: (out_c[c], m_c[c], t_c[c], v_c[c]), chunks,
                                        load_stats=load_stats)
        return calls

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
                        draw, f"merged chunked ({chunks} chunks, {held} held)", seeds=MERGE_SEEDS)
        calls = stats_read(*map(jnp.asarray, draw(0)), chunks=chunks)
        assert (calls > 0) == (chunks > 1), (chunks, calls)
