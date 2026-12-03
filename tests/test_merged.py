"""A split decode step's slices merged where its launch wrote them (`merged.merged_padded`): its
derivatives the law's path's (`merged._value`), which its JVP rule takes; it and its state on par with the
plain merge from float64, here and on a GPU's one launch (tests/test_gpu_attention.py)."""
import contextlib
import contextvars
import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import plain_merged
from generation_support import COMPILES_ON_CPU
from kernel_compile import compile_kernels
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, dew_path

from dew.algebra import windows
from dew.nn import programs
from dew.nn.kernels import generation, tuning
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
    denominators stacked `[2, 2, 4, 8, 8]` with a slice of zero total in each row, a direction for each and a
    cotangent of the merged output."""
    rng = np.random.default_rng([7124, seed])
    padded = rng.standard_normal((2, 8, 8, 4, WIDTH)).astype(np.float32)
    stacked = np.stack([rng.standard_normal((2, 4, 8, 8)), np.abs(rng.standard_normal((2, 4, 8, 8)))])
    stacked = stacked.astype(np.float32)
    stacked[1, :, :, 3, :] = 0.0
    along = tuple(rng.standard_normal(x.shape).astype(np.float32) for x in (padded, stacked))
    return padded, stacked, *along, rng.standard_normal((2, QUERIES, 4, WIDTH)).astype(np.float32)


def _plain(spec):
    """The plain merge (`attention_oracle.plain_merged`) at a drawn split's rows and columns: check 1's
    reference, independent of the law."""
    return functools.partial(plain_merged, rate=_rate(spec), queries=QUERIES, width=WIDTH)


def _top(stacked):
    """Each row's largest maximum `[B, Q, H]` over its slices, held: the anchor a state's mass is read at."""
    return jax.lax.stop_gradient(jnp.max(jnp.moveaxis(stacked[0][..., :QUERIES], 1, 3), axis=1))


def _rate(spec) -> float:
    """The factor a maximum's units take to natural ones."""
    return 1.0 if spec.natural else spec.scale


def _plain_state(spec):
    """The plain merge's state: `_plain`'s output beside the slices' mass at their largest maximum (`_top`),
    check 1's reference for a merge's state, independent of the law."""
    output = _plain(spec)

    def state(padded, stacked):
        maxima, totals = (jnp.moveaxis(x[..., :QUERIES], 1, 3) for x in (stacked[0], stacked[1]))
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
    return (spec, lambda padded, stacked: tuple(merged.merged_padded(spec, padded, stacked, queries=QUERIES,
                                                                     width=WIDTH)),
            functools.partial(merged._value, units=algebra.units_of(spec), queries=QUERIES, width=WIDTH))


@pytest.mark.parametrize("argnums", [0, 1], ids=["outputs", "states"])
@pytest.mark.parametrize("form", sorted(SPECS))
def test_a_padded_merges_gradient_along_one_operand_alone_is_on_par(form, argnums):
    """The padded merge's finished output's pullback along its outputs alone and along its states alone
    (the other operand's tangent a symbolic zero) on par with the plain merge's (`_plain`, JAX's
    differentiation of it) against float64 (check 1), jitted. Asked for one operand alone, its declared
    tangent instantiated the other's zero and the law's ratio refused it, a TypeError (the base review of
    9bc8a9da1, F1)."""
    spec, ours, _ = _merges(form)

    def alone(finished):
        def pullback(padded, stacked, along_padded, along_stacked, cotangent):
            del along_padded, along_stacked
            return jax.grad(lambda *operands: jnp.vdot(cotangent, finished(*operands)), argnums=argnums)(
                padded, stacked)
        return pullback

    def finished(padded, stacked):
        return _finished(spec, algebra.Partial(*ours(padded, stacked)))

    assert_as_exact(jax.jit(alone(finished)), as_given(alone(_plain(spec))), _drawn,
                    f"a padded merge's pullback along one operand, {form}", seeds=MERGE_SEEDS)


def _held_as_each_alone(program, each_alone, operands: tuple, label: str) -> None:
    """A merged state `program` of `operands` (on a mesh, or batched) held to each row's merge run alone
    (`each_alone`, one of Dew's own paths): its output and total on par from float64 (check 1; two programs,
    which XLA promises no common bits, the merge P0's base review of aeae18f07, F5), and its maxima, which a
    merge moves and never rounds, the same bit for bit."""
    def value(*args):
        return tuple(program(*args)[i] for i in (0, 2))

    assert_as_exact(value, dew_path(lambda *args: tuple(each_alone(*args)[i] for i in (0, 2))),
                    lambda seed: operands, label, seeds=FEWEST_SEEDS)
    maxima = (program(*operands)[1], jax.jit(each_alone)(*operands)[1])
    assert np.asarray(maxima[0]).tolist() == np.asarray(maxima[1]).tolist()


@pytest.mark.mesh(devices=2)
def test_a_padded_merge_of_states_varying_alone_carries_their_axes():
    """The padded merge in `jax.shard_map` over two devices whose outputs are replicated and whose states
    (maxima and totals) are each device's own: its results vary along the mesh's axis as the states do, so a
    scan whose carry starts as the law's output takes the merge's. Typed from the outputs alone, the merged
    output lost the states' varying axis (the base review of 7bf35ac55, F1: totals [1, 1] and [1, 3] beside
    outputs [0, 1])."""
    from jax.sharding import AxisType, PartitionSpec

    _, ours, law = _merges("natural")
    padded, stacked, *_ = _drawn(0)
    mesh = jax.make_mesh((2,), ("rows",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])

    def scanned(padded, stacked):
        # A carry that starts as a value of each device's own states, as the merge's results are: the
        # law's state plus nothing of the device's totals (varying along the mesh as they do).
        own = jnp.sum(stacked[1]) * 0
        start = tuple(value + own.astype(value.dtype) for value in law(padded, stacked)[:3])
        return jax.lax.scan(lambda carry, _: (tuple(ours(padded, stacked)[:3]), None), start, length=1)[0]

    # One row's outputs on both devices, each device its own row of states.
    replicated, states = PartitionSpec(), PartitionSpec(None, "rows")
    inner = jax.shard_map(scanned, mesh=mesh, in_specs=(replicated, states),
                          out_specs=(PartitionSpec("rows"),) * 3)

    # An automatic mesh's jit places the caller's arrays, whatever placement they have.
    mapped = jax.jit(inner)

    whole = padded[:1]

    def each_alone(whole, stacked):
        return tuple(jnp.concatenate(parts) for parts in zip(*(
            tuple(ours(whole, stacked[:, k:k + 1])[:3]) for k in range(2)), strict=True))

    _held_as_each_alone(mapped, each_alone, (whole, stacked), "a padded merge of states varying alone")


def test_a_padded_merge_batched_over_no_splits_is_empty():
    """The padded merge mapped over a batch of no splits (`jax.vmap` at size 0), jitted: a state of no
    entries a split, each split's rows kept (the merge P0's base review of aeae18f07, F2: the batch's
    unfold named both its size, 0, and an inferred extent, and raised)."""
    _, ours, _ = _merges("fold")

    def state(padded, stacked):
        return tuple(ours(padded, stacked)[:3])

    padded, stacked = _drawn(0)[:2]
    empty = jax.jit(jax.vmap(state))(padded[None][:0], stacked[None][:0])
    alone = jax.eval_shape(state, padded, stacked)
    assert [got.shape for got in empty] == [(0, *split.shape) for split in alone]


MERGE_SEEDS = 32
"""The padded merge's check-1 draws, sized by `seeds_for` (DEW_CHECK1_QUALIFY)."""


def test_a_split_merged_with_a_subnormal_initial_mass_keeps_its_output():
    """A split's two slices of outputs 1 and 0, totals 2^-126 and 0, merged (`merged.merged_split`) with an
    initial state of total and sums 2^-127, all at one maximum: every state that holds mass has output 1, so
    the merge's is 1, where the initial state's output read as zero beside the mass the law weighs, its
    total compared on a lane that flushes it, and the merge was 2/3 (the merge P0's head review 3)."""
    spec = SPECS["natural"]
    padded = jnp.zeros((1, 2, 1, 1, 1), jnp.float32).at[0, 0].set(1.0)
    stacked = jnp.stack([jnp.zeros((1, 1, 2, 1), jnp.float32),
                         jnp.asarray([2.0 ** -126, 0.0], jnp.float32).reshape(1, 1, 2, 1)])
    tiny = 2.0 ** -127
    initial = template.Initial(jnp.zeros((1, 1, 1), jnp.float32), jnp.full((1, 1, 1), tiny, jnp.float32),
                               jnp.full((1, 1, 1, 1), tiny, jnp.float32))
    state = merged.merged_split(spec, padded, stacked, queries=1, width=1, initial=initial)
    out = algebra.finish(spec, state, initial=True, normalized=True)[0]
    assert float(out.reshape(())) == 1.0


CHECK1_SHARDS = {
    "test_a_padded_merge_and_its_derivatives_are_on_par[natural-op-by-op]": {"seeds": 32, "per_task": 8},
}
"""The cells whose draws run as CI's map tasks (`check1_shards`), by node id: the natural merge's 32 draws
op by op, each derivative order's every operation a dispatch of its own, took 123 s in one task in train
1191's CI, 8 a task (row 11921)."""


def _merge_cases() -> list:
    """Every form's merge jitted and op by op as parameters, each marked from `CHECK1_SHARDS` by its node
    id (`form-run`, its run's spaces hyphens, as a site's id holds none)."""
    test = "test_a_padded_merge_and_its_derivatives_are_on_par"
    marked = {name: [pytest.mark.check1_shards(**counts)] for name, counts in CHECK1_SHARDS.items()}
    cases = [(form, run, f"{form}-{run.replace(' ', '-')}") for form in sorted(SPECS)
             for run in ("jitted", "op by op")]
    return [pytest.param(form, run, id=named, marks=marked.get(f"{test}[{named}]", []))
            for form, run, named in cases]


@pytest.mark.parametrize(("form", "run"), _merge_cases())
def test_a_padded_merge_and_its_derivatives_are_on_par(form, run):
    """The padded merge's finished output, its state's mass, the output's gradient and that gradient's
    derivative along a direction on par with the plain merge's (`_plain_state`, JAX's differentiation of it,
    independent of the law) against float64 (check 1), jitted or op by op (`as_given`), each a case (both
    in one took 225 s over the two forms), the reference run op by op."""
    spec, ours, _ = _merges(form)
    reference = as_given(state_orders(_plain_state(spec)))
    orders = state_orders(finished_state(ours, spec))
    program = jax.jit(orders) if run == "jitted" else as_given(orders)
    assert_as_exact(program, reference, _drawn, f"a padded merge, {form}, {run}", seeds=MERGE_SEEDS)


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
@pytest.mark.parametrize("cases", ["widths-narrow", "widths-wide", "shapes-finished", "shapes-resumed",
                                   "shapes-long-64", "shapes-long-256"])
@pytest.mark.parametrize("name", ["sm80", "sm90", "sm100"])
def test_a_padded_merge_compiles_as_one_launch(name, cases):
    """The padded merge's one Mosaic GPU launch (`merged_mosaic.launch`, row 9795) compiles spill-free for
    compile-only Ampere, Hopper and Blackwell GPUs in one process per GPU, pinned where Pallas Triton serves
    a generation unpinned (`_mosaic_served`), across: value widths 80, 96,
    100, 128 and 192 (predicated coalesced GMEM loads/stores); a `jax.vmap` batch of three splits (beside
    nothing but the one transpose that folds it, every launch typed by `assembled.launched_thunks`);
    `merged_finished` with and without `Initial`, and of a call that reads a row of no mass NaN (row 14204);
    and long splits of 64 and 256 slices (row 8439)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    def one_case(label: str, *, slices: int, width: int) -> KernelCase:
        padded = jax.ShapeDtypeStruct((2, slices, 16, 8, width), jnp.float32)
        stacked = jax.ShapeDtypeStruct((2, 2, 8, slices, 16), jnp.float32)
        merge = functools.partial(merged.merged_padded, SPECS["natural"], queries=4, width=width)
        return KernelCase(
            label, lambda merge=merge, padded=padded, stacked=stacked: (merge, (padded, stacked)))
    batched_padded = jax.ShapeDtypeStruct((3, 2, 16, 16, 8, 64), jnp.float32)
    batched_stacked = jax.ShapeDtypeStruct((3, 2, 2, 8, 16, 16), jnp.float32)
    batched = jax.vmap(lambda padded, stacked: tuple(merged.merged_padded(SPECS["natural"], padded, stacked,
                                                                          queries=4, width=64)))
    finished_padded = jax.ShapeDtypeStruct((1, 16, 16, 8, 128), jnp.float32)
    finished_stacked = jax.ShapeDtypeStruct((2, 1, 8, 16, 16), jnp.float32)
    finished = functools.partial(merged.merged_finished, SPECS["natural"], queries=4, width=128,
                                 out_dtype=jnp.bfloat16, out_heads=32)
    # A call that reads a row of no mass NaN (`algebra.Forward.massless_nan`): its launch marks the row before
    # it stores (`algebra.merged_massless`, row 14204).
    unexcluded = dataclasses.replace(SPECS["natural"], excluded=False)
    massless = functools.partial(merged.merged_finished, unexcluded, queries=4, width=128,
                                 out_dtype=jnp.bfloat16, out_heads=32)
    init_m = jax.ShapeDtypeStruct((1, 8, 4), jnp.float32)
    init_t = jax.ShapeDtypeStruct((1, 8, 4), jnp.float32)
    init_acc = jax.ShapeDtypeStruct((1, 8, 4, 128), jnp.float32)

    def finished_with_initial(queries: int, width: int, out_dtype, out_heads: int):
        def _run(p, s, im, it, ia):
            return merged.merged_finished(
                SPECS["natural"], p, s, queries=queries, width=width, out_dtype=out_dtype,
                out_heads=out_heads, initial=template.Initial(im, it, ia))
        return _run

    # Row 11857 shape: 2 slices + Initial, width 16 (single chunk, sub-warp channel block).
    small_p = jax.ShapeDtypeStruct((1, 2, 4, 1, 16), jnp.float32)
    small_s = jax.ShapeDtypeStruct((2, 1, 1, 2, 4), jnp.float32)
    small_m = jax.ShapeDtypeStruct((1, 1, 2), jnp.float32)
    small_a = jax.ShapeDtypeStruct((1, 1, 2, 16), jnp.float32)

    named = {
        "widths-narrow": [one_case(f"width-{width}", slices=16, width=width) for width in (80, 96, 100)],
        "widths-wide": [one_case(f"width-{width}", slices=16, width=width) for width in (128, 192)],
        "shapes-finished": [
            KernelCase("batched", lambda: (batched, (batched_padded, batched_stacked))),
            KernelCase("finished", lambda: (finished, (finished_padded, finished_stacked))),
            KernelCase("finished-massless", lambda: (massless, (finished_padded, finished_stacked))),
            KernelCase("finished-initial",
                       lambda: (finished_with_initial(4, 128, jnp.bfloat16, 32),
                                (finished_padded, finished_stacked, init_m, init_t, init_acc))),
        ],
        "shapes-resumed": [
            KernelCase("small-finished-initial",
                       lambda: (finished_with_initial(2, 16, jnp.float32, 2),
                                (small_p, small_s, small_m, small_m, small_a))),
        ],
        # Each long split and the resumed shape a case of its own: together a Blackwell's took 151 s, and the
        # two long splits 145 s (row 12698).
        **{f"shapes-long-{slices}": [one_case(f"slices-{slices}", slices=slices, width=128)]
           for slices in (64, 256)},
    }
    with generation.assumed(name), _mosaic_served(name):
        records = compile_mosaic_kernels(named[cases], name)
    assert not mosaic_failures(records), "\n".join(mosaic_failures(records))
    for record in records:
        assert "error" not in record, record
        expected = (["thunk", "wrapped_transpose"] if record["name"] == "batched" else ["thunk"])
        assert sorted(record["thunks"]) == expected, record
        # A pinned config is taken uncertified (`tuning.pinned`): certified where it serves unpinned.
        assert name in merged.MOSAIC_SLOWER or (
            record["modules"] and record["modules"].items() <= record["certified"].items()), record
        kernels = record["kernels"]
        assert len(kernels) == 1 and kernels[0]["kernel"] == "merged_padded", record
        assert kernels[0]["spilled"] == 0 and kernels[0]["shared"] == 0, record

@COMPILES_ON_CPU
@pytest.mark.parametrize("where", [*sorted(merged.MOSAIC_SLOWER), "hooked", "named"])
def test_a_padded_merge_lowers_on_triton_where_mosaic_measured_slower(where):
    """Rows 9795, 12398, 12480: the generations where Mosaic GPU's merge measured slower
    (`merged.MOSAIC_SLOWER`, an A100's and a GH200's) merge on Pallas Triton's launch, as their compiled
    executables carry it: a plain merge, and a finished one with a resumed state (`Initial`, the form row
    11857's GPU run found Pallas Triton refusing), each unhooked as the measured one was, a held config's pin
    moving none (it flipped the lowering unseen), and a hooked one named Triton
    (`generation.chosen(merge=...)`). Mosaic serves there a hooked merge (a sigmoid output hook) and one
    named Mosaic, as its executable carries its kernel; Pallas Triton lowers no Mosaic GPU primitive rule's
    `platform_index`. A merge named Mosaic as it traces lowers on it past the block that names it (row
    13170). Each generation's Triton compiles, and the Hopper's hooked and named Mosaic ones, a case of its
    own (`where`: together 189 s, the two Mosaic compiles 161 s, row 12698)."""
    from fla_gdn_support import KernelCase
    from jax._src.pallas.mosaic_gpu import core as plgpu_core, lowering as mosaic_lowering
    from jax.extend import core as jcore
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels import launches

    spec = algebra.finished_form(algebra.Forward(form="full", ids=False, keys=16, scale=1.0))
    padded = jax.ShapeDtypeStruct((2, 16, 16, 8, 128), jnp.float32)
    stacked = jax.ShapeDtypeStruct((2, 2, 8, 16, 16), jnp.float32)
    init_m = jax.ShapeDtypeStruct((1, 1, 2), jnp.float32)
    init_acc = jax.ShapeDtypeStruct((1, 1, 2, 16), jnp.float32)
    small = (jax.ShapeDtypeStruct((1, 2, 4, 1, 16), jnp.float32),
             jax.ShapeDtypeStruct((2, 1, 1, 2, 4), jnp.float32))

    def plain(p, s):
        return tuple(merged.merged_padded(SPECS["natural"], p, s, queries=4, width=128))

    def resumed(p, s, im, it, ia):
        return merged.merged_finished(spec, p, s, queries=2, width=16, out_dtype=jnp.bfloat16, out_heads=2,
                                      initial=template.Initial(im, it, ia))

    def hooked(p, s):
        return merged.merged_finished(spec, p, s, queries=2, width=16, out_dtype=jnp.bfloat16, out_heads=2,
                                      output=Hook(jax.nn.sigmoid))

    launches._register_mosaic_gpu_lowerings()
    assert jcore.primitives.platform_index_p not in mosaic_lowering.mosaic_lowering_rules[
        plgpu_core.WGxWG_SEMANTICS]
    if where in merged.MOSAIC_SLOWER:
        with generation.assumed(where):
            with tuning.pinned({merged.MergedPadded: merged.MergeConfig(16)}):
                records = compile_kernels([
                    KernelCase("plain", lambda: (plain, (padded, stacked))),
                    KernelCase("resumed", lambda: (resumed, (*small, init_m, init_m, init_acc)))], where)
            with generation.chosen(merge="triton"):
                records += compile_kernels([KernelCase("hooked", lambda: (hooked, small))], where)
        for record in records:
            assert "error" not in record and sorted(record["thunks"]) == ["merged_padded"], record
        return
    with generation.assumed("sm90"):
        if where == "hooked":
            records = compile_mosaic_kernels([KernelCase("hooked", lambda: (hooked, small))], "sm90")
        else:
            def named(p, s):
                # Named as it traces, inside the jitted body: its lowering, past the block, takes it.
                with generation.chosen(merge="mosaic"):
                    return plain(p, s)

            records = compile_mosaic_kernels(
                [KernelCase("named", lambda: (named, (padded, stacked)))], "sm90")
    for record in records:
        assert not mosaic_failures([record]), record
        assert [kernel["kernel"] for kernel in record["kernels"]] == ["merged_padded"], record


def _jaxpr_has_load(jaxpr) -> bool:
    """Whether `jaxpr` or any nested scan/while/cond executes a Pallas `get` load."""
    from jax import lax

    for eq in jaxpr.eqns:
        if eq.primitive.name == "get":
            return True
        if eq.primitive is lax.scan_p and _jaxpr_has_load(eq.params["jaxpr"].jaxpr):
            return True
        if eq.primitive is lax.while_p and _jaxpr_has_load(eq.params["body_jaxpr"].jaxpr):
            return True
        if eq.primitive is lax.cond_p and any(_jaxpr_has_load(b.jaxpr) for b in eq.params["branches"]):
            return True
    return False


def _eval_block_predicate(jaxpr, pred_var, block_id: int) -> bool | None:
    """Evaluate a scalar predicate depending on `program_id(axis=3)` at `block_id`, or None if dynamic."""
    from jax import lax

    env: dict[int, int | bool] = {}
    for eq in jaxpr.eqns:
        if eq.primitive.name == "program_id" and eq.params.get("axis") == 3:
            env[id(eq.outvars[0])] = block_id
            continue
        if eq.primitive in (lax.eq_p, lax.ne_p, lax.lt_p, lax.le_p, lax.gt_p, lax.ge_p):
            vals = [int(v.val) if hasattr(v, "val") else env.get(id(v)) for v in eq.invars]
            if all(val is not None for val in vals):
                a, b = vals
                ops = {lax.eq_p: a == b, lax.ne_p: a != b, lax.lt_p: a < b,
                       lax.le_p: a <= b, lax.gt_p: a > b, lax.ge_p: a >= b}
                env[id(eq.outvars[0])] = ops[eq.primitive]
        elif eq.primitive is lax.convert_element_type_p and len(eq.invars) == 1:
            val = env.get(id(eq.invars[0]))
            if val is not None:
                env[id(eq.outvars[0])] = int(val)
        if id(pred_var) in env:
            return bool(env[id(pred_var)])
    return None

def _live_vars(jaxpr) -> set[int]:
    """Variable ids that reach a side-effecting store or control-flow input, ignoring `sub(v, v)`
    type-carrying zero probes (which LLVM folds to 0 and DCEs)."""
    from jax import lax

    needed = {id(v) for v in jaxpr.outvars}
    for eq in reversed(jaxpr.eqns):
        if eq.primitive is lax.sub_p and len(eq.invars) == 2 and eq.invars[0] is eq.invars[1]:
            continue
        side_effect = (eq.primitive.name in ("swap", "run_scoped")
                       or (eq.primitive.name == "inline_mgpu" and not eq.outvars)
                       or eq.primitive in (lax.scan_p, lax.while_p, lax.cond_p))
        if side_effect or any(id(v) in needed for v in eq.outvars):
            needed.update(id(v) for v in eq.invars)
    return needed

def _sub_ref_kinds(parent_kinds: dict[int, str], sub_jaxpr, outer_invars) -> dict[int, str]:
    return {id(inner): parent_kinds[id(outer)]
            for inner, outer in zip(sub_jaxpr.invars, outer_invars, strict=False)
            if id(outer) in parent_kinds}


def _emitted_device_bytes(body, *, rows: int, blocks: int, slices: int, read_width: int,
                          width: int) -> float:
    """Device bytes transferred on the common one-window path of a traced Pallas `merged_padded` body,
    counted independently from its emitted `get` and `swap` equations (`body` is `kernel.params['jaxpr']`),
    evaluating `program_id(3)` guards per channel block and clipping masked tail accesses to physical
    ref bounds (`slices`, `read_width`, `width`)."""
    from jax import lax

    chunk = windows.chunk_width(slices)
    chunks = -(-slices // chunk)
    channels = 1 << (width - 1).bit_length()
    slice_frac = slices / (chunks * chunk)
    root_kinds = {
        id(body.invars[0]): "out",
        id(body.invars[1]): "stat",
        id(body.invars[2]): "stat",
        id(body.invars[3]): "merged",
    }
    scale_by_kind = {
        ("get", "out"): slice_frac * (read_width / channels),
        ("get", "stat"): slice_frac,
        ("swap", "merged"): width / channels,
    }

    def walk(jaxpr, kinds: dict[int, str]) -> float:
        live = _live_vars(jaxpr)
        total = 0.0
        for eq in jaxpr.eqns:
            if eq.primitive.name == "get" and id(eq.outvars[0]) in live:
                aval = eq.outvars[0].aval
                frac = scale_by_kind.get(("get", kinds.get(id(eq.invars[0]), "")), 1.0)
                total += math.prod(aval.shape) * aval.dtype.itemsize * frac
            elif eq.primitive.name == "swap":
                aval = eq.invars[1].aval
                frac = scale_by_kind.get(("swap", kinds.get(id(eq.invars[0]), "")), 1.0)
                total += math.prod(aval.shape) * aval.dtype.itemsize * frac
            elif eq.primitive is lax.scan_p:
                sub = eq.params["jaxpr"].jaxpr
                total += eq.params["length"] * walk(sub, _sub_ref_kinds(kinds, sub, eq.invars))
            elif eq.primitive is lax.while_p:
                sub = eq.params["body_jaxpr"].jaxpr
                total += walk(sub, _sub_ref_kinds(kinds, sub, eq.invars))
            elif eq.primitive is lax.cond_p:
                b0, b1 = (walk(b.jaxpr, _sub_ref_kinds(kinds, b.jaxpr, eq.invars[1:]))
                          for b in eq.params["branches"])
                taken = [_eval_block_predicate(jaxpr, eq.invars[0], bid) for bid in range(blocks)]
                if all(flag is not None for flag in taken):
                    true_count = sum(bool(flag) for flag in taken)
                    total += (true_count * b1 + (blocks - true_count) * b0) / blocks
                elif not _jaxpr_has_load(eq.params["branches"][1].jaxpr):
                    total += max(b0, b1)
                else:
                    total += min(b0, b1)
        return total

    return walk(body, root_kinds) * rows * blocks


def _traced_merge_bytes(spec, padded: jax.ShapeDtypeStruct, stacked: jax.ShapeDtypeStruct,
                        queries: int, width: int, block: int, *, out_dtype=None,
                        out_heads: int | None = None) -> float:
    """Independent device-byte count for `merged._launch` at `block` from its emitted Pallas body."""
    batch, slices, _, heads, read_width = padded.shape
    channels = 1 << (width - 1).bit_length()
    launch = functools.partial(merged._launch, units=algebra.units_of(spec), queries=queries, width=width,
                               block=block, out_dtype=out_dtype, out_heads=out_heads)
    (kernel,) = (eq for eq in jax.make_jaxpr(launch)(padded, stacked).jaxpr.eqns if programs.opaque(eq))
    return _emitted_device_bytes(kernel.params["jaxpr"], rows=batch * queries * heads,
                                 blocks=channels // block, slices=slices, read_width=read_width, width=width)


def _mosaic_kernel_body(spec, padded: jax.ShapeDtypeStruct, stacked: jax.ShapeDtypeStruct,
                        queries: int, width: int, block: int, *, target: generation.GpuTarget,
                        out_dtype=None, out_heads: int | None = None, output_mod=None,
                        output_kinds: tuple[template.Kind, ...] = (),
                        output_specs: tuple[jax.ShapeDtypeStruct, ...] = ()):
    """Trace `merged_mosaic.launch` and return its kernel equation and body jaxpr."""
    family = generation.family(target.generation) or "mma.sync"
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
                          queries: int, width: int, block: int, *, target: generation.GpuTarget,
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


def _mosaic_expected_bytes(*, rows: int, slices: int, width: int, read_width: int, block: int,
                           itemsize: int = 4) -> float:
    """Expected valid device traffic for one Mosaic GPU `merged_padded` launch (`block` channels/program,
    row stats written once by block 0)."""
    channels = 1 << (width - 1).bit_length()
    blocks = channels // block
    read_cols = min(width, read_width)
    return float(rows * ((3 * slices * read_cols + width) * itemsize
                         + (blocks * 3 * slices + 1) * 2 * itemsize))


@pytest.mark.parametrize("backend", ["mosaic", "triton"])
def test_a_merges_three_passes_reuse_only_its_resident_slices(backend):
    """A channel tail, unused padded query rows and scalar stats shared by several channel blocks.
    Enumerate the distinct input sectors, independently of the cost model. The initial state and final
    stores still count even though the slice reads can be reused."""
    batch, slices, pq, heads, queries, width, block = 2, 7, 9, 3, 4, 17, 16
    padded = jax.ShapeDtypeStruct((batch, slices, pq, heads, 25), jnp.float32)
    stacked = jax.ShapeDtypeStruct((2, batch, heads, slices, pq), jnp.float32)
    target = generation.gpu_target("NVIDIA A100-SXM4-40GB")
    rows = batch * queries * heads
    cols = width if backend == "mosaic" else 25
    blocks = 2

    def sectors(addresses):
        return 32 * len(np.unique(addresses // 32))

    v = np.arange(math.prod(padded.shape)).reshape(padded.shape)[:, :, :queries, :, :cols] * 4
    s = np.arange(math.prod(stacked.shape)).reshape(stacked.shape)[:, :, :, :, :queries] * 4
    cold = sectors(v) + sectors(s)
    issued = 3 * (v.size + blocks * s.size) * 4
    # Three initial inputs (maximum, total, accumulator) plus one finished bf16 output.
    extras = (4 * rows, 4 * rows, 4 * rows * width, 2 * rows * width)
    capacity = cold + sum(32 * -(-size // 32) for size in extras)
    other = 4 * rows * (width + 2 * blocks) + 2 * rows * width

    def work(cache):
        part = dataclasses.replace(target, l2_bytes=cache)
        family = "mma.sync" if backend == "mosaic" else None
        work, _ = merged._launch_for_block(algebra.units_of(SPECS["fold"]), padded, stacked, queries, width,
                                           block, part, has_initial=True, out_dtype=jnp.bfloat16,
                                           out_heads=heads, family=family)
        return work

    fits, exceeds = work(capacity), work(capacity - 1)
    assert (fits.device_bytes, fits.l2_bytes) == (cold + other, issued - 4 * (v.size + s.size))
    assert (exceeds.device_bytes, exceeds.l2_bytes) == (issued + other, 0)


def test_a_padded_merges_launch_work_counts_common_passes_unmasked_bytes_and_span():
    """`merged.launch_work` prices a native `merged_padded` launch on the common one-window path (rows 8845,
    9795, 10533, 12222): one kernel, span `3 * chunks`, non-zero stated arithmetic work, emitted single-stats
    writer (`c_block == 0`), and predicated padded-column loads on Mosaic GPU vs Triton."""
    # A B200's, whose merge Mosaic GPU serves (`merged.MOSAIC_SLOWER`).
    mosaic = generation.gpu_target("sm100")
    sm75 = generation.gpu_target("sm75")
    spec = SPECS["fold"]

    cases = [
        (2, 8, 16, 8, 4, 128, 1),
        (2, 32, 16, 8, 4, 128, 4),
        (2, 9, 16, 8, 4, 96, 2),
        (1, 8, 8, 1, 1, 128, 1),
    ]
    for batch, slices, padded_q, heads, queries, width, chunks in cases:
        padded = jax.ShapeDtypeStruct((batch, slices, padded_q, heads, width), jnp.float32)
        stacked = jax.ShapeDtypeStruct((2, batch, heads, slices, padded_q), jnp.float32)
        block = merged._channel_block(spec, padded, stacked, queries, width, mosaic)
        work = merged.launch_work(spec, padded, stacked, queries, width, mosaic)
        assert work.kernels == 1.0
        assert work.span == float(3 * chunks)
        assert work.operations > 0 and work.exponentials > 0
        assert work.device_bytes == _mosaic_expected_bytes(
            rows=batch * queries * heads, slices=slices, width=width, read_width=width, block=block)
        triton_block = merged._channel_block(spec, padded, stacked, queries, width, sm75)
        triton_work = merged.launch_work(spec, padded, stacked, queries, width, sm75)
        assert triton_work.device_bytes == _traced_merge_bytes(
            spec, padded, stacked, queries, width, triton_block)
    # Padded input (`read_width=128 > width=80`): Mosaic predicates loads at `width`, observed both on
    # multi-chunk emitted walk bytes and `launch_work`, while Triton reads `read_width` columns (row 9795).
    pad_p = jax.ShapeDtypeStruct((2, 16, 16, 8, 128), jnp.float32)
    pad_s = jax.ShapeDtypeStruct((2, 2, 8, 16, 16), jnp.float32)
    mosaic_block = merged._channel_block(spec, pad_p, pad_s, 4, 80, mosaic)
    mosaic_work = merged.launch_work(spec, pad_p, pad_s, 4, 80, mosaic)
    assert mosaic_work.device_bytes == _mosaic_expected_bytes(
        rows=2 * 4 * 8, slices=16, width=80, read_width=128, block=mosaic_block)
    # Each block's chunk loads its own valid columns and its maxima and totals: at 64-channel blocks over
    # 80 columns, the first block's 64 and the tail block's 16, never the 128 padded ones.
    roles_pad = _mosaic_emitted_roles(spec, pad_p, pad_s, 4, 80, 64, target=mosaic)
    assert [role.walks[0].device_bytes for role in roles_pad] == [8.0 * (64 * 4 + 2 * 4),
                                                                   8.0 * (16 * 4 + 2 * 4)]
    triton_block = merged._channel_block(spec, pad_p, pad_s, 4, 80, sm75)
    triton_work = merged.launch_work(spec, pad_p, pad_s, 4, 80, sm75)
    assert triton_work.device_bytes == _traced_merge_bytes(
        spec, pad_p, pad_s, 4, 80, triton_block)
    assert mosaic_work.device_bytes < triton_work.device_bytes, (mosaic_work, triton_work)
    # Explicit multi-block schedule (`block=64`, 2 blocks for `width=128`) vs single-block (`block=128`):
    # emitted `c_block == 0` role writes the 8 B row stats while `c_block == 1` writes none.
    small_p = jax.ShapeDtypeStruct((1, 8, 8, 1, 128), jnp.float32)
    small_s = jax.ShapeDtypeStruct((2, 1, 1, 8, 8), jnp.float32)
    units = algebra.units_of(spec)
    roles_2blk = _mosaic_emitted_roles(spec, small_p, small_s, 1, 128, 64, target=mosaic)
    assert roles_2blk[0].fixed.device_bytes - roles_2blk[1].fixed.device_bytes == float(
        2 * small_s.dtype.itemsize)
    work_1blk, _ = merged._launch_for_block(units, small_p, small_s, 1, 128, 128, mosaic, family="tcgen05")
    work_2blk, _ = merged._launch_for_block(units, small_p, small_s, 1, 128, 64, mosaic, family="tcgen05")
    assert work_1blk.device_bytes == _mosaic_expected_bytes(
        rows=1, slices=8, width=128, read_width=128, block=128)
    assert work_2blk.device_bytes == _mosaic_expected_bytes(
        rows=1, slices=8, width=128, read_width=128, block=64)
    assert work_2blk.device_bytes - work_1blk.device_bytes == float(3 * 8 * 2 * 4)
    assert work_2blk.operations > work_1blk.operations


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
        stacked = np.stack([maxima, totals])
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


def test_a_finished_split_merge_vmaps_query_params_and_keys_hooks_by_dtype():
    """Row 5385: `merged_padded` vmap folds shared and unshared `Kind.QUERY` parameters by their logical
    batch extent, and `MergedPadded.traced` fingerprints bf16/fp16 hooks at the fp32 dtype passed
    in-kernel."""
    spec = algebra.Forward("spans", 128, ids=False, scale=1.0, natural=True, initial=True)
    batch, slices, rows, kv_heads, group, tokens, width = 2, 4, 16, 2, 4, 2, 16
    queries, out_heads = tokens * group, kv_heads * group
    k1, k2, k3, k4 = jax.random.split(jax.random.key(5386), 4)
    padded = jax.random.normal(k1, (batch, slices, rows, kv_heads, width), jnp.float32)
    stacked = jnp.stack([
        jax.random.normal(k2, (batch, kv_heads, slices, rows), jnp.float32),
        jax.random.uniform(k3, (batch, kv_heads, slices, rows), jnp.float32, minval=0.1, maxval=2.0),
    ])
    query_scale = jax.random.normal(k4, (batch, out_heads, tokens), jnp.float32)
    shared_query = jax.random.normal(k4, (1, 1, tokens), jnp.bfloat16)
    q_shared_v = jnp.stack([shared_query, shared_query * 2.0], axis=0)
    p2, s2 = jnp.stack([padded, padded * 0.5], axis=0), jnp.stack([stacked, stacked], axis=0)
    got_sh = jax.vmap(lambda p, s, q: merged.merged_finished(
        spec, p, s, queries=queries, width=width, out_dtype=jnp.bfloat16, out_heads=out_heads,
        output=Hook(lambda o, x: o + x, (Side(q, template.Kind.QUERY),))))(
        p2, s2, q_shared_v)
    for idx in range(2):
        ref_i = merged.merged_finished(
            spec, p2[idx], s2[idx], queries=queries, width=width, out_dtype=jnp.bfloat16,
            out_heads=out_heads,
            output=Hook(lambda o, x: o + x, (Side(q_shared_v[idx], template.Kind.QUERY),)))
        np.testing.assert_array_equal(np.asarray(got_sh[idx]), np.asarray(ref_i))
    got_unsh = jax.vmap(lambda p, s, q: merged.merged_finished(
        spec, p, s, queries=queries, width=width, out_dtype=jnp.bfloat16, out_heads=out_heads,
        output=Hook(lambda o, x: o * x, (Side(q, template.Kind.QUERY),))))(
        padded[None], stacked[None], query_scale[None])
    ref_unsh = merged.merged_finished(
        spec, padded, stacked, queries=queries, width=width, out_dtype=jnp.bfloat16, out_heads=out_heads,
        output=Hook(lambda o, x: o * x, (Side(query_scale, template.Kind.QUERY),)))
    np.testing.assert_array_equal(np.asarray(got_unsh[0]), np.asarray(ref_unsh))
    # A gate shared across the batch (`Kind.OUTPUT`, `[1, T, H, Dv]` a mapped element) reads as each row's.
    shared_gate = jax.random.normal(k4, (1, tokens, out_heads, width), jnp.bfloat16)
    gates = jnp.stack([shared_gate, shared_gate * 2.0], axis=0)

    def gated(p, s, g):
        return merged.merged_finished(
            spec, p, s, queries=queries, width=width, out_dtype=jnp.bfloat16, out_heads=out_heads,
            output=Hook(lambda o, x: o * x, (Side(g, template.Kind.OUTPUT),)))

    got_gated = jax.vmap(gated)(p2, s2, gates)
    for idx in range(2):
        np.testing.assert_array_equal(np.asarray(got_gated[idx]), np.asarray(
            gated(p2[idx], s2[idx], jnp.broadcast_to(gates[idx], (batch, *gates.shape[2:])))))

    def branch_a(o, g):
        return o * g if g.dtype == jnp.float32 else o + g

    def branch_b(o, g):
        return o - g if g.dtype == jnp.float32 else o + g

    op_a = merged.MergedPadded(
        units=algebra.units_of(spec), queries=queries, width=width, out_dtype=jnp.dtype(jnp.bfloat16),
        out_heads=out_heads, output_mod=branch_a, output_kinds=(template.Kind.OUTPUT,),
        output_dtypes=(template.kept_dtype(jnp.bfloat16),))
    op_b = dataclasses.replace(op_a, output_mod=branch_b)
    assert op_a.traced("output_mod", op_a.output_mod) != op_b.traced("output_mod", op_b.output_mod)


def test_a_merges_price_is_held_by_its_hook_as_its_epilogue_calls_it_for_its_target():
    """Row 12420: a merge's priced work (`launch_work`) is held by its output hook as its epilogue calls it on
    the launch's target (`merged._epilogue_programs`): its 16-bit gate widened to fp32, at each candidate
    block, traced for the B200 it is priced for whatever the ambient GPU, under the trace context a hook
    reads; a hook closing over an array held once for its program."""
    spec = algebra.Forward("spans", 128, ids=False, scale=1.0, natural=True, initial=True)
    def ctx_hook(o, g):
        return o * jax.nn.sigmoid(g) if _CTX_HOOK_MODE.get() == "sigmoid" else o + g

    assert tuning.holdable(ctx_hook)
    # A B200's, whose merge Mosaic GPU serves (`merged.MOSAIC_SLOWER`).
    mosaic = generation.gpu_target("sm100")
    p_s = jax.ShapeDtypeStruct((1, 8, 16, 2, 128), jnp.float32)
    s_s = jax.ShapeDtypeStruct((2, 1, 2, 8, 16), jnp.float32)
    g_s = jax.ShapeDtypeStruct((1, 1, 8, 128), jnp.bfloat16)
    w_off = merged.launch_work(spec, p_s, s_s, 4, 128, mosaic, out_dtype=jnp.bfloat16, out_heads=8,
                               output_mod=ctx_hook, output_kinds=(template.Kind.OUTPUT,), output_specs=(g_s,))
    token = _CTX_HOOK_MODE.set("sigmoid")
    try:
        w_on = merged.launch_work(spec, p_s, s_s, 4, 128, mosaic, out_dtype=jnp.bfloat16, out_heads=8,
                                  output_mod=ctx_hook, output_kinds=(template.Kind.OUTPUT,),
                                  output_specs=(g_s,))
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

    worked = {hook: merged.launch_work(spec, p_s, s_s, 4, 128, mosaic, out_dtype=jnp.bfloat16, out_heads=8,
                                       output_mod=hook, output_kinds=(template.Kind.OUTPUT,),
                                       output_specs=(g_s,))
              for hook in (strict, gating, subtracting)}
    assert worked[gating].exponentials > worked[subtracting].exponentials, worked
    # Keyed as traced for the launch's target, not the ambient one: hooks alike on an A100 and apart on a
    # B200 hold their own B200 plans.

    def on_b200(alike, apart):
        def hook(o, g):
            return apart(o, g) if generation.gpu_target().generation == "sm100" else alike(o, g)
        return hook

    with generation.assumed("sm80"):
        gated, subtracted = (merged.launch_work(
            spec, p_s, s_s, 4, 128, mosaic, out_dtype=jnp.bfloat16, out_heads=8,
            output_mod=on_b200(lambda o, g: o + g, apart), output_kinds=(template.Kind.OUTPUT,),
            output_specs=(g_s,)) for apart in (lambda o, g: o * jax.nn.sigmoid(g), lambda o, g: o - g))
    assert gated.exponentials > subtracted.exponentials, (gated, subtracted)
    # A merge's plan is held by what its hook computes (`hook_program`, row 12420): a hook closing over an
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
        merged.launch_work(spec, p_s, s_s, 4, 128, mosaic, out_dtype=jnp.bfloat16, out_heads=8,
                           output_mod=closing, output_kinds=(template.Kind.OUTPUT,), output_specs=(g_s,))
        held.append(newest())
    assert held[0][0] == held[1][0] and held[0][1] is held[1][1]
    # Real `MergedPadded` wraps holdable hooks in `tuning.Prepared`; its pricing reads the held plan.
    op_prep = merged.MergedPadded(
        units=algebra.units_of(spec), queries=4, width=128, out_dtype=jnp.dtype(jnp.bfloat16), out_heads=8,
        output_mod=ctx_hook, output_kinds=(template.Kind.OUTPUT,),
        output_dtypes=(template.kept_dtype(jnp.bfloat16),), family="tcgen05")
    with generation.assumed("sm100"):
        ba_prep = op_prep.bind(p_s, s_s, (g_s,))
        op_prep._get_heuristics_config(ba_prep)
        made = newest()
        op_prep._get_heuristics_config(ba_prep)
        assert newest()[0] == made[0] and newest()[1] is made[1]


@COMPILES_ON_CPU
@pytest.mark.parametrize(("target_name", "hook"),
                         [("sm80", "output"), ("sm90", "bool-int"), ("sm100", "query")])
def test_a_finished_split_merge_with_output_hooks_compiles_spill_free_and_matches_emitted_bytes(target_name,
                                                                                               hook):
    """Row 5385: `merged.merged_finished` with fused `output_mod` (`Kind.OUTPUT` bf16 gate + `Kind.HEAD`
    scale) lowers as a single spill-free zero-SMEM Mosaic GPU `merged_padded` launch on sm80/sm90/sm100/sm120
    (no post-merge XLA hook fusion), and `merged.launch_work` device bytes agree with the emitted Mosaic body
    to the exact byte; on sm90 a bool gate with an int head, and a query hook, each lower so too. Each hook's
    compile a cell of its own (row 12437: sm90's three in one cell took 617 s of a train's bound)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    target = generation.gpu_target(target_name)
    spec = SPECS["fold"]
    batch, slices, rows, kv_heads, group, tokens, width = 1, 8, 16, 2, 4, 1, 128
    queries, out_heads = tokens * group, kv_heads * group
    padded = jax.ShapeDtypeStruct((batch, slices, rows, kv_heads, width), jnp.float32)
    stacked = jax.ShapeDtypeStruct((2, batch, kv_heads, slices, rows), jnp.float32)
    gate = jax.ShapeDtypeStruct((batch, tokens, out_heads, width), jnp.bfloat16)
    head = jax.ShapeDtypeStruct((out_heads,), jnp.bfloat16)

    def mod(o, g, h):
        assert h.shape == ()
        return o * jax.nn.sigmoid(g) + h

    kinds = (template.Kind.OUTPUT, template.Kind.HEAD)

    def call(p, s, *extra_p, fn=mod, param_kinds=kinds):
        return merged.merged_finished(
            spec, p, s, queries=queries, width=width, out_dtype=jnp.bfloat16, out_heads=out_heads,
            output=Hook(fn, tuple(
                Side(val, k) for val, k in zip(extra_p, param_kinds, strict=True))))

    bool_gate = jax.ShapeDtypeStruct((batch, tokens, out_heads, width), jnp.bool_)
    int_head = jax.ShapeDtypeStruct((out_heads,), jnp.int32)
    q_param = jax.ShapeDtypeStruct((batch, out_heads, tokens), jnp.bfloat16)

    def int_bool_mod(o, m, k):
        assert k.shape == ()
        return jnp.where(m, o + k.astype(jnp.float32), 0.0)

    def query_mod(o, q_p):
        assert o.ndim == 2 and q_p.ndim == 2 and q_p.shape == (o.shape[0], 1)
        return o * q_p[:, :1]

    case = {"output": KernelCase("finished-output-hook", lambda: (call, (padded, stacked, gate, head))),
            "bool-int": KernelCase(
                "finished-bool-int-hook",
                lambda: (functools.partial(call, fn=int_bool_mod), (padded, stacked, bool_gate, int_head))),
            "query": KernelCase(
                "finished-query-hook",
                lambda: (functools.partial(call, fn=query_mod, param_kinds=(template.Kind.QUERY,)),
                         (padded, stacked, q_param)))}[hook]
    with generation.assumed(target_name):
        records = compile_mosaic_kernels([case], target_name)
        assert not (failed := mosaic_failures(records)), "\n".join(failed)
        for record in records:
            assert "error" not in record and sorted(record["thunks"]) == ["thunk"], record
            assert record["modules"] and record["modules"].items() <= record["certified"].items(), record
            kernels = record["kernels"]
            assert len(kernels) == 1 and kernels[0]["kernel"] == "merged_padded", record
            assert kernels[0]["spilled"] == 0 and kernels[0]["shared"] == 0, record
        if hook != "output":
            return
        work = merged.launch_work(spec, padded, stacked, queries, width, target, out_dtype=jnp.bfloat16,
                                  out_heads=out_heads, output_mod=mod, output_kinds=kinds,
                                  output_specs=(gate, head))
        with _mosaic_served(target_name):
            base_work = merged.launch_work(spec, padded, stacked, queries, width, target,
                                           out_dtype=jnp.bfloat16, out_heads=out_heads)
        block, *_ = merged._planned_block(
            algebra.units_of(spec), padded, stacked, queries, width, target, out_dtype=jnp.bfloat16,
            out_heads=out_heads, output_mod=mod, output_kinds=kinds, output_specs=(gate, head))
        rows = padded.shape[0] * queries * padded.shape[3]
        blocks = (1 << (width - 1).bit_length()) // block
        hook_bytes = float(rows * (width * gate.dtype.itemsize + blocks * head.dtype.itemsize))
        assert work.device_bytes - base_work.device_bytes == hook_bytes, (
            work.device_bytes, base_work.device_bytes, hook_bytes)
        roles_hooked = _mosaic_emitted_roles(
            spec, padded, stacked, queries, width, block, target=target, out_dtype=jnp.bfloat16,
            out_heads=out_heads, output_mod=mod, output_kinds=kinds, output_specs=(gate, head))
        roles_base = _mosaic_emitted_roles(
            spec, padded, stacked, queries, width, block, target=target, out_dtype=jnp.bfloat16,
            out_heads=out_heads)
        # Block 0's hook reads its own valid columns of the gate and the head's one word, which every lane
        # reads at one address.
        first_block_hook = float(min(block, width) * gate.dtype.itemsize + head.dtype.itemsize)
        assert roles_hooked[0].fixed.device_bytes - roles_base[0].fixed.device_bytes == first_block_hook


