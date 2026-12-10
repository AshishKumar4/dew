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
from dew.nn.kernels.templates.hooks import Hook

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

    cases = (("padded", padded_merge, padded_law), ("finished", finished_merge, finished_law))
    for label, ours, law in cases:
        assert launches(ours, padded, stacked) == 1, label
        assert launches(lambda p, s, dp, ds, fn=ours: jax.jvp(fn, (p, s), (dp, ds)),
                        padded, stacked, along_padded, along_stacked) == 0, label

        def loss(p, s, fn=ours):
            return fn(p, s)[0].astype(jnp.float32).sum()

        def law_loss(p, s, fn=law):
            return fn(p, s)[0].astype(jnp.float32).sum()

        assert launches(jax.value_and_grad(loss, argnums=(0, 1)), padded, stacked) == 0, label
        for got, ref in zip(jax.tree.leaves(jax.jvp(ours, (padded, stacked), (along_padded, along_stacked))),
                            jax.tree.leaves(jax.jvp(law, (padded, stacked), (along_padded, along_stacked))),
                            strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
        for got, ref in zip(jax.tree.leaves(jax.value_and_grad(loss, argnums=(0, 1))(padded, stacked)),
                            jax.tree.leaves(jax.value_and_grad(law_loss, argnums=(0, 1))(padded, stacked)),
                            strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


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
@pytest.mark.parametrize("name", ["sm80", "sm90", "sm100"])
def test_a_padded_merge_compiles_as_one_launch(name):
    """The padded merge's one Mosaic GPU launch (`merged_mosaic.launch`, row 9795) compiles spill-free for
    compile-only Ampere, Hopper and Blackwell GPUs in one process per GPU, pinned where Pallas Triton serves
    a generation unpinned (`_mosaic_served`), across: value widths 80, 96,
    100, 128 and 192 (predicated coalesced GMEM loads/stores); a `jax.vmap` batch of three splits (beside
    nothing but the one transpose that folds it, every launch typed by `assembled.executable_thunks`);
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
    finished_stacked = jax.ShapeDtypeStruct((1, 2, 8, 16, 16), jnp.float32)
    finished_padded_8 = jax.ShapeDtypeStruct((1, 8, 16, 8, 128), jnp.float32)
    finished_stacked_8 = jax.ShapeDtypeStruct((1, 2, 8, 8, 16), jnp.float32)
    finished = functools.partial(merged.merged_finished, SPECS["natural"], queries=4, width=128,
                                 out_dtype=jnp.bfloat16, out_heads=32)
    finished_fold = functools.partial(merged.merged_finished, SPECS["fold"], queries=4, width=128,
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
    small_s = jax.ShapeDtypeStruct((1, 2, 1, 2, 4), jnp.float32)
    small_m = jax.ShapeDtypeStruct((1, 1, 2), jnp.float32)
    small_a = jax.ShapeDtypeStruct((1, 1, 2, 16), jnp.float32)

    all_cases = [
        *(one_case(f"width-{width}", slices=16, width=width) for width in (80, 96, 100, 128, 192)),
        KernelCase("batched", lambda: (batched, (batched_padded, batched_stacked))),
        KernelCase("finished", lambda: (finished, (finished_padded, finished_stacked))),
        KernelCase("finished-fold", lambda: (finished_fold, (finished_padded, finished_stacked))),
        KernelCase("finished-fold-single",
                   lambda: (finished_fold, (finished_padded_8, finished_stacked_8))),
        KernelCase("finished-massless", lambda: (massless, (finished_padded, finished_stacked))),
        KernelCase("finished-initial",
                   lambda: (finished_with_initial(4, 128, jnp.bfloat16, 32),
                            (finished_padded, finished_stacked, init_m, init_t, init_acc))),
        KernelCase("small-finished-initial",
                   lambda: (finished_with_initial(2, 16, jnp.float32, 2),
                            (small_p, small_s, small_m, small_m, small_a))),
        *(one_case(f"slices-{slices}", slices=slices, width=128) for slices in (64, 256)),
    ]
    with generation.assumed(name), _mosaic_served(name):
        records = compile_mosaic_kernels(all_cases, name)
    assert not mosaic_failures(records), "\n".join(mosaic_failures(records))
    for record in records:
        assert "error" not in record, record
        assert sorted(record["thunks"]) == ["thunk"], record
        # A pinned config is taken uncertified (`tuning.pinned`): certified where it serves unpinned.
        assert name in merged.MOSAIC_SLOWER or (
            record["modules"] and record["modules"].items() <= record["certified"].items()), record
        kernels = record["kernels"]
        assert len(kernels) == 1 and kernels[0]["kernel"] == "merged_padded", record
        assert kernels[0]["spilled"] == 0 and kernels[0]["shared"] == 0, record

@COMPILES_ON_CPU
@pytest.mark.parametrize("where", [*sorted(merged.MOSAIC_SLOWER), "sm90-mosaic"])
def test_a_padded_merge_lowers_on_triton_where_mosaic_measured_slower(where):
    """Rows 9795, 12398, 12480: the generations where Mosaic GPU's merge measured slower
    (`merged.MOSAIC_SLOWER`, an A100's, a GH200's and an RTX PRO 6000's) merge on Pallas Triton's launch,
    as their compiled executables carry it: a plain merge, a finished one with a resumed state (`Initial`),
    each unhooked with a held config's pin moving none, and a hooked one (a sigmoid output hook). Mosaic
    serves there a merge named Mosaic, hooked or not (`generation.chosen(merge=...)`), as its executable
    carries its kernel; Pallas Triton lowers no Mosaic GPU primitive rule's `platform_index`. A merge named
    Mosaic as it traces lowers on it past the block that names it. Each generation's Triton compiles, and
    the Hopper's hooked and named Mosaic ones run as separate cases (`where`)."""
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
             jax.ShapeDtypeStruct((1, 2, 1, 2, 4), jnp.float32))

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
            records += compile_kernels([KernelCase("hooked", lambda: (hooked, small))], where)
        for record in records:
            assert "error" not in record and sorted(record["thunks"]) == ["merged_padded"], record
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
            KernelCase("named", lambda: (named, (padded, stacked))),
        ], "sm90")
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


def _int_val(atom, env: dict[int, int | bool]) -> int | None:
    """Scalar integer value of a literal or `env` entry, or None for floats, non-scalars, and unknowns."""
    if hasattr(atom, "val"):
        arr = np.asarray(atom.val)
        return int(arr.item()) if arr.ndim == 0 and np.issubdtype(arr.dtype, np.integer) else None
    got = env.get(id(atom))
    return None if got is None else int(got)


def _eval_block_predicate(jaxpr, pred_var, block_id: int) -> bool | None:
    """Evaluate a scalar predicate depending on `program_id(axis=3)` at `block_id`, or None if dynamic."""
    from jax import lax

    env: dict[int, int | bool] = {}
    for eq in jaxpr.eqns:
        if eq.primitive.name == "program_id" and eq.params.get("axis") == 3:
            env[id(eq.outvars[0])] = block_id
            continue
        if eq.primitive in (lax.eq_p, lax.ne_p, lax.lt_p, lax.le_p, lax.gt_p, lax.ge_p):
            a, b = (_int_val(v, env) for v in eq.invars)
            if a is not None and b is not None:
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


def _while_trips(eq, consts: dict[int, int | bool]) -> int:
    """Static trip count for a range `while_p` (`counter < stop`), or 1 for a general data-decided loop."""
    from jax import lax

    cond = eq.params["cond_jaxpr"].jaxpr
    if len(cond.eqns) == 1 and cond.eqns[0].primitive is lax.lt_p:
        counter, stop = cond.eqns[0].invars
        carry = cond.invars[eq.params["cond_nconsts"]:]
        base = eq.params["cond_nconsts"] + eq.params["body_nconsts"]
        if counter in carry:
            lo = _int_val(eq.invars[base + carry.index(counter)], consts)
            hi = (_int_val(stop, consts) if hasattr(stop, "val")
                  else (_int_val(eq.invars[base + carry.index(stop)], consts) if stop in carry else None))
            if lo is not None and hi is not None:
                return max(0, hi - lo)
    return 1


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
        consts: dict[int, int | bool] = {}
        for eq in jaxpr.eqns:
            if (eq.primitive is lax.convert_element_type_p and len(eq.invars) == 1
                    and (val := _int_val(eq.invars[0], consts)) is not None):
                consts[id(eq.outvars[0])] = val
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
                total += _while_trips(eq, consts) * walk(
                    sub, _sub_ref_kinds(kinds, sub, eq.invars[eq.params["cond_nconsts"]:]))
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


def _mosaic_expected_bytes(*, rows: int, slices: int, width: int, read_width: int, block: int,
                           itemsize: int = 4, fast: bool = False) -> float:
    """Expected valid device traffic for one Mosaic GPU `merged_padded` launch (`block` channels/program,
    row stats written once by block 0): one value pass (plus a stats pass when `chunks > 1`) on the guarded
    fast fold path, three passes on compensated `means.merged_state_chunked`."""
    channels = 1 << (width - 1).bit_length()
    blocks = channels // block
    read_cols = min(width, read_width)
    chunks = -(-slices // windows.chunk_width(slices))
    val_passes = 1 if fast else 3
    stat_passes = (2 if chunks > 1 else 1) if fast else 3
    return float(rows * ((val_passes * slices * read_cols + width) * itemsize
                         + (blocks * stat_passes * slices + 1) * 2 * itemsize))


def test_a_gh200s_triton_merge_prices_its_slots_at_its_own_step():
    """A GH200's merge of one row's 64 channels over 16 slices against 8 and 24 against 16: its waited path
    grows by its slots' at the GH200's own in-kernel step (`_triton_slot_span`: one pass on single-chunk fast
    fold, two dependent stats-then-values passes on multi-chunk fast fold, and three on compensated natural,
    `GpuTarget.kernel_step_seconds`), priced beside its copies' path and never dropped; a chunk's padded slots
    priced as its others."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    assert target.kernel_step_seconds is not None

    def waited(spec, slices: int) -> float:
        padded = jax.ShapeDtypeStruct((1, slices, 1, 1, 64), jnp.float32)
        stacked = jax.ShapeDtypeStruct((1, 2, 1, slices, 1), jnp.float32)
        # Force the Pallas Triton merge regardless of the default selector.
        with generation.chosen(merge="triton"):
            return cost.chained(merged.launch_work(spec, padded, stacked, 1, 64, target), target)

    for spec, single_passes, multi_passes in ((SPECS["fold"], 1, 2), (SPECS["natural"], 3, 3)):
        block, *_ = merged._planned_block(algebra.units_of(spec),
                                          jax.ShapeDtypeStruct((1, 16, 1, 1, 64), jnp.float32),
                                          jax.ShapeDtypeStruct((1, 2, 1, 16, 1), jnp.float32), 1, 64, target,
                                          merge="triton")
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
    """`merged.launch_work` prices a native `merged_padded` launch on the common path: one kernel, span
    `chunks` on single-chunk fast fold (`1` pass), `2 * chunks` on multi-chunk fast fold (`2` dependent
    stats-then-values passes), and `3 * chunks` on compensated natural (`3` passes), non-zero stated
    arithmetic work, emitted single-stats writer (`c_block == 0`), and predicated padded-column loads on
    Mosaic GPU vs Triton."""
    # A B200's, whose merge Mosaic GPU serves (`merged.MOSAIC_SLOWER`).
    mosaic = generation.gpu_target("sm100")
    sm75 = generation.gpu_target("sm75")
    cases = [
        (2, 8, 16, 8, 4, 128, 1),
        (2, 32, 16, 8, 4, 128, 4),
        (2, 9, 16, 8, 4, 96, 2),
    ]
    for spec, fast in ((SPECS["fold"], True), (SPECS["natural"], False)):
        for batch, slices, padded_q, heads, queries, width, chunks in cases:
            padded = jax.ShapeDtypeStruct((batch, slices, padded_q, heads, width), jnp.float32)
            stacked = jax.ShapeDtypeStruct((batch, 2, heads, slices, padded_q), jnp.float32)
            block = merged._channel_block(spec, padded, stacked, queries, width, mosaic)
            work = merged.launch_work(spec, padded, stacked, queries, width, mosaic)
            assert work.kernels == 1.0
            pass_count = (2 if chunks > 1 else 1) if fast else 3
            assert work.span == float(pass_count * chunks)
            assert work.operations > 0 and work.exponentials > 0
            assert work.device_bytes == _mosaic_expected_bytes(
                rows=batch * queries * heads, slices=slices, width=width, read_width=width, block=block,
                fast=fast)
            triton_block = merged._channel_block(spec, padded, stacked, queries, width, sm75)
            triton_work = merged.launch_work(spec, padded, stacked, queries, width, sm75)
            assert triton_work.device_bytes == _traced_merge_bytes(
                spec, padded, stacked, queries, width, triton_block)
    spec = SPECS["fold"]
    # Padded input (`read_width=128 > width=80`): Mosaic predicates loads at `width`, observed both on
    # multi-chunk emitted walk bytes and `launch_work`, while Triton reads `read_width` columns (row 9795).
    pad_p = jax.ShapeDtypeStruct((2, 16, 16, 8, 128), jnp.float32)
    pad_s = jax.ShapeDtypeStruct((2, 2, 8, 16, 16), jnp.float32)
    mosaic_block = merged._channel_block(spec, pad_p, pad_s, 4, 80, mosaic)
    mosaic_work = merged.launch_work(spec, pad_p, pad_s, 4, 80, mosaic)
    assert mosaic_work.device_bytes == _mosaic_expected_bytes(
        rows=2 * 4 * 8, slices=16, width=80, read_width=128, block=mosaic_block, fast=True)
    # On the fast fold path, walk 0 is stats-only (`2 * 4` B/slice) and walk 1 is values+stats.
    roles_pad = _mosaic_emitted_roles(spec, pad_p, pad_s, 4, 80, 64, target=mosaic)
    assert [role.walks[1].device_bytes for role in roles_pad] == [8.0 * (64 * 4 + 2 * 4),
                                                                  8.0 * (16 * 4 + 2 * 4)]
    triton_block = merged._channel_block(spec, pad_p, pad_s, 4, 80, sm75)
    triton_work = merged.launch_work(spec, pad_p, pad_s, 4, 80, sm75)
    assert triton_work.device_bytes == _traced_merge_bytes(
        spec, pad_p, pad_s, 4, 80, triton_block)
    assert mosaic_work.device_bytes < triton_work.device_bytes, (mosaic_work, triton_work)
    # Explicit multi-block schedule (`block=64`, 2 blocks for `width=128`) vs single-block (`block=128`):
    # emitted `c_block == 0` role writes the 8 B row stats while `c_block == 1` writes none.
    small_p = jax.ShapeDtypeStruct((1, 8, 8, 1, 128), jnp.float32)
    small_s = jax.ShapeDtypeStruct((1, 2, 1, 8, 8), jnp.float32)
    units = algebra.units_of(spec)
    roles_2blk = _mosaic_emitted_roles(spec, small_p, small_s, 1, 128, 64, target=mosaic)
    assert roles_2blk[0].fixed.device_bytes - roles_2blk[1].fixed.device_bytes == float(
        2 * small_s.dtype.itemsize)
    work_1blk, _ = merged._launch_for_block(units, small_p, small_s, 1, 128, 128, mosaic, family="tcgen05")
    work_2blk, _ = merged._launch_for_block(units, small_p, small_s, 1, 128, 64, mosaic, family="tcgen05")
    assert work_1blk.device_bytes == _mosaic_expected_bytes(
        rows=1, slices=8, width=128, read_width=128, block=128, fast=True)
    assert work_2blk.device_bytes == _mosaic_expected_bytes(
        rows=1, slices=8, width=128, read_width=128, block=64, fast=True)
    assert work_2blk.device_bytes - work_1blk.device_bytes == float(1 * 8 * 2 * 4)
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
    """Row 12420: a merge's priced work (`launch_work`) is held by its output hook as its epilogue calls it on
    the launch's target (`merged._epilogue_programs`): its 16-bit gate widened to fp32, at each candidate
    block, traced for the B200 it is priced for whatever the ambient GPU, under the trace context a hook
    reads; a hook closing over an array held once for its program."""
    spec = algebra.Forward("spans", 128, ids=False, scale=1.0, natural=True, initial=True)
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
    w_off = merged.launch_work(spec, p_s, s_s, 4, width, mosaic, out_dtype=jnp.bfloat16, out_heads=8,
                               output_mod=ctx_hook, output_kinds=(template.Kind.OUTPUT,), output_specs=(g_s,))
    token = _CTX_HOOK_MODE.set("sigmoid")
    try:
        w_on = merged.launch_work(spec, p_s, s_s, 4, width, mosaic, out_dtype=jnp.bfloat16, out_heads=8,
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

    worked = {hook: merged.launch_work(spec, p_s, s_s, 4, width, mosaic, out_dtype=jnp.bfloat16, out_heads=8,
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
            spec, p_s, s_s, 4, width, mosaic, out_dtype=jnp.bfloat16, out_heads=8,
            output_mod=on_b200(lambda o, g: o + g, apart), output_kinds=(template.Kind.OUTPUT,),
            output_specs=(g_s,)) for apart in (lambda o, g: o * jax.nn.sigmoid(g), lambda o, g: o - g))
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
        merged.launch_work(spec, p_s, s_s, 4, width, mosaic, out_dtype=jnp.bfloat16, out_heads=8,
                           output_mod=closing, output_kinds=(template.Kind.OUTPUT,), output_specs=(g_s,))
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
    units = algebra.units_of(spec)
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
    work_full, launched_full = merged._launch_for_block(
        units, padded, stacked, 4, 128, 64, mosaic, out_dtype=jnp.bfloat16, out_heads=8, family="tcgen05",
        output_mod=hooked, output_kinds=(template.Kind.OUTPUT, template.Kind.HEAD),
        output_specs=(gate, head))
    expected_full = emission.repeated(role_work(roles_full[0], 1) + role_work(roles_full[1], 1), 8)
    assert launched_full == 16
    assert emitted_fields(work_full, expected_full) == expected_full
    assert work_full.chains[-1].whole_copies == 1.0
    roles_tail = _mosaic_emitted_roles(
        spec, padded, stacked, 4, 80, 64, target=mosaic, out_dtype=jnp.bfloat16, out_heads=8)
    assert roles_tail[0].fixed.device_bytes > roles_tail[1].fixed.device_bytes
    work_tail, _ = merged._launch_for_block(
        units, padded, stacked, 4, 80, 64, mosaic, out_dtype=jnp.bfloat16, out_heads=8, family="tcgen05")
    expected_tail = emission.repeated(role_work(roles_tail[0], 1) + role_work(roles_tail[1], 1), 8)
    assert emitted_fields(work_tail, expected_tail) == expected_tail
    assert work_tail.chains[-1].whole_copies == 1.0


def test_merge_role_cache_matches_uncached_across_split_counts():
    """`merged._launch_for_block` caches emitted body roles in `_MERGE_ROLES` across split counts sharing
    `(chunk_width, multi_chunk)` and produces bit-exact `(Work, launched)` against uncached emission on both
    Mosaic GPU (`tcgen05`) and Pallas Triton (`sm90`)."""
    spec = SPECS["fold"]
    units = algebra.units_of(spec)
    for target_name, family in (("sm100", "tcgen05"), ("sm90", None)):
        target = generation.gpu_target(target_name)
        merged._PLANNED.clear()
        merged._MERGE_ROLES.clear()
        cached_results = {}
        for slices in (2, 4, 8, 16, 32, 64):
            p_s = jax.ShapeDtypeStruct((1, slices, 16, 2, 128), jnp.float32)
            s_s = jax.ShapeDtypeStruct((1, 2, 2, slices, 16), jnp.float32)
            cached_results[slices] = merged._launch_for_block(
                units, p_s, s_s, 4, 128, 64, target, out_dtype=jnp.bfloat16, out_heads=8, family=family)
        # Several split counts share `(chunk_width, multi_chunk)`, so fewer than 6 traces populate the cache.
        assert 1 <= len(merged._MERGE_ROLES) < 6, (target_name, len(merged._MERGE_ROLES))
        for slices, expected in cached_results.items():
            merged._MERGE_ROLES.clear()
            p_s = jax.ShapeDtypeStruct((1, slices, 16, 2, 128), jnp.float32)
            s_s = jax.ShapeDtypeStruct((1, 2, 2, slices, 16), jnp.float32)
            fresh = merged._launch_for_block(
                units, p_s, s_s, 4, 128, 64, target, out_dtype=jnp.bfloat16, out_heads=8, family=family)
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
