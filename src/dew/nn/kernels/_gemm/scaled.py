"""A scaled product's selector (`gemm.BLOCKWISE_FP8`, `gemm.MXFP8`, `gemm.NVFP4_BLOCK_OP`): the case it reads
(`ScaledCase`) and its kernels, Rime's launch with its epilogue in it, Rime's launch storing its fp32 sums for
XLA's epilogue, and XLA's product (`scaled_op`)."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.kernels import bits, formats, generation, selection
from dew.nn.kernels._gemm import quantized, sides as hook_sides
from dew.nn.kernels._gemm.hooks import ColumnLocal
from dew.nn.kernels.hooks import Hook, Side
from dew.nn.kernels.product import DECLARED

LAUNCHED = 'rime'
"""A scaled selector's first kernel, Rime's launch with its epilogue in it (`gemm.STEP_SCALED`)."""

SUMMED_KERNEL = 'rime_sums'
"""A scaled selector's second kernel, Rime's launch storing its fp32 sums for XLA's epilogue."""

SUMMED = Hook(ColumnLocal(jnp.asarray, rows_local=True))
"""An epilogue returning a product's fp32 sums as they are (`nvfp4_block_product`, `scaled_plan`)."""


@dataclasses.dataclass(frozen=True)
class ScaledCase:
    """A scaled product as its selector reads it (`gemm`'s `BLOCKWISE_FP8`, `MXFP8`, `NVFP4_BLOCK_OP`): why
    Rime's planner on an SM declines its launch (`declined`, its epilogue's program in it), and the refusal
    Rime's GEMMs give it where it is traced (`refusal`, asked once and only where its selector weighs them: no
    Rime lowering, no target naming Rime's GPU, or the planner's decline, `rows_dispatch.plan_refused`), None
    where they take it; why Rime's element programs do not say its epilogue (`untranslated`,
    `gemm._scaled_program`), None where they do or it has none; why the planner declines the launch storing
    its fp32 sums for XLA's epilogue (`summed`, `gemm.STEP_SCALED_SUMS`'s, its refusal `summed_refusal`), None
    where that launch is `declined`'s, no program in it; whether a launch sees its operands `whole`; and why
    Rime's launches compute no product the call declares (`declared`, `product.packed_declared`), None where
    they do."""

    declined: Callable[[str], str | None]
    untranslated: str | None = None
    summed: Callable[[str], str | None] | None = None
    whole: bool = True
    declared: str | None = None

    @functools.cached_property
    def refusal(self) -> selection.Refusal | None:
        from dew._rime import rows_dispatch

        return rows_dispatch.plan_refused(self.declined, "GEMM")

    @functools.cached_property
    def summed_refusal(self) -> selection.Refusal | None:
        from dew._rime import rows_dispatch

        return self.refusal if self.summed is None else rows_dispatch.plan_refused(self.summed, "GEMM")


def rime_declined(launch: Callable, *operands) -> Callable[[str], str | None]:
    """Why Rime's planner on an SM declines `launch` at `operands` (abstract, `gemm._abstract`), asked when
    called (`ScaledCase.declined`, `composites.common.verdict`, keyed by the launch itself: every layer's call
    alike asks once); None where it takes it."""
    from dew._rime.composites import common as rime_common

    return lambda sm: rime_common.verdict(sm, launch, launch, *operands)


def _rime_takes(product: str, kind: str = 'capability', *, summed: bool = False
                ) -> selection.Requirement[ScaledCase]:
    """A scaled selector's Rime kernel's one requirement: Rime's GEMMs take its launch, or the launch storing
    the fp32 sums where `summed`, its refusal Rime's (`ScaledCase.refusal`, `ScaledCase.summed_refusal`: its
    row the GEMM plan's where the planner declines) naming the `product`; `kind`, `selection.Requirement`'s
    (a 'handoff' passes a call naming Rime on to the op's next kernel, a 'capability' refuses it)."""
    def refused(case: ScaledCase) -> selection.Refusal | None:
        if not case.whole:
            return selection.Refusal('placement', f"a mesh axis splits {product}'s operands", 'ledger 1306')
        found = case.summed_refusal if summed else case.refusal
        return None if found is None else dataclasses.replace(
            found, detail=f"Rime's GEMMs do not take {product} here: {found.detail}")

    return selection.analysed('rime', refused, generation.INHERENT, kind)


_PROGRAM_SAID = selection.Requirement[ScaledCase](
    'program', lambda case: case.untranslated is None,
    lambda case: f"an epilogue Rime's element programs do not say, taken in XLA on the launch's fp32 sums: "
                 f"{case.untranslated}", 'ledger 19967', kind='handoff')
"""A scaled product's epilogue is Rime's element program in its launch (`ScaledCase.untranslated`), else
the launch stores its fp32 sums for XLA's epilogue (`gemm.STEP_SCALED_SUMS`, a handoff)."""


def scaled_op(choice: generation.Choice, product: str, kind: str = 'capability') -> selection.Op[ScaledCase]:
    """A scaled selector: its kernels, in order, Rime's launch, its epilogue in it (`gemm.STEP_SCALED`);
    Rime's launch storing its fp32 sums, XLA's epilogue on them (`gemm.STEP_SCALED_SUMS`); XLA's product.
    `product` and `kind` are its launches' requirement's (`_rime_takes`). It prefers the first, so a call its
    epilogue hands to the second, or that XLA takes, reports why in its route (`_launch_first`)."""
    kernels = (
        selection.Kernel[ScaledCase](LAUNCHED, (DECLARED, _rime_takes(product, kind), _PROGRAM_SAID),
                                     rime=True),
        selection.Kernel[ScaledCase]('rime_sums', (DECLARED, _rime_takes(product, kind, summed=True)),
                                     rime=True),
        selection.Kernel('xla', (), generic=True, portable=True))
    return selection.Op(choice, kernels, _launch_first)


def _launch_first(_: ScaledCase) -> str:
    """A scaled selector's preference (`scaled_op`), whose refusal another kernel's route then states."""
    return LAUNCHED


def rime_scaled(route: generation.Route) -> bool:
    """Whether `route` runs Rime's scaled launch (`LAUNCHED`, or `SUMMED_KERNEL` beside XLA's epilogue)."""
    return route.kernel in (LAUNCHED, SUMMED_KERNEL)


@functools.lru_cache(maxsize=16)
def _gathered_tiled_b_on(sm: str, mode: str) -> bool:
    """Whether the installed Rime planner on `sm` accepts rank-5 pre-tiled B scales alongside flat A scales
    for gathered block-scaled `rime_gemm.grouped_gmm`."""
    from dew._rime.composites import common as rime_common, gemm as rime_gemm

    code = jnp.float4_e2m1fn if mode == 'block_scaled_nvfp4' else jnp.float8_e4m3fn
    lhs = formats.Laid.of(jax.ShapeDtypeStruct((128, 128), jnp.bfloat16), code, transpose=False)
    rhs = formats.Laid.of(jax.ShapeDtypeStruct((1, 128, 128), jnp.bfloat16), code, transpose=True)
    rhs_tiled = jax.eval_shape(formats.scales_in_tiles, rhs.scales)
    off = jax.ShapeDtypeStruct((2,), jnp.int32)
    gi = jax.ShapeDtypeStruct((128,), jnp.int32)

    def probe(a_in, w_in, off_in, asc_in, wsc_in, gi_in):
        return rime_gemm.grouped_gmm(a_in, w_in, off_in, asc_in, wsc_in, gi_in, scale_mode=mode,
                                     gather_mode='gathered_rows', output_dtype=jnp.dtype(jnp.bfloat16))

    launched = rime_common.launch(probe, lhs.codes, rhs.codes, off, lhs.scales, rhs_tiled, gi)
    return launched.declined(sm) is None


def gathered_tiled_b(mode: str) -> bool:
    """Whether the active GPU target's Rime planner accepts pre-tiled B scales on gathered `mode`."""
    from dew._rime import rows_dispatch

    sm = rows_dispatch.target_sm()
    return sm is not None and _gathered_tiled_b_on(sm, mode)


def laid_alike(lhs, lhs_scales, *rhs_pairs, gathered: bool = False, tiled_rhs: bool = True) -> tuple:
    """Block-scaled operands' scales as Rime's launch reads them, alike across paired banks: in tcgen05
    tiles where every non-gathered operand is tiled or tileable on its devices (`formats.tiled_on_devices`),
    else flat in rows. With `gathered=True` (gathered `GroupedGmm`), `lhs` stays flat for indexed row reads
    while all `rhs_pairs` (`(operand, scales)` for `w` and optional `w1`) keep pre-tiled scales when
    `tiled_rhs` and flat scales otherwise."""
    if gathered:
        lhs_out = formats.scales_in_rows(lhs_scales, formats.scale_extents(lhs)) if lhs.tiled else lhs_scales
        rhs_tiled = tiled_rhs and all(op.tiled or formats.tiled_on_devices(sc) for op, sc in rhs_pairs)
        rhs_out = tuple(
            (sc if op.tiled else formats.scales_in_tiles(sc)) if rhs_tiled
            else (formats.scales_in_rows(sc, formats.scale_extents(op)) if op.tiled else sc)
            for op, sc in rhs_pairs)
        return lhs_out, *rhs_out
    pairs = ((lhs, lhs_scales), *rhs_pairs)
    if all(op.tiled or formats.tiled_on_devices(sc) for op, sc in pairs):
        return tuple(sc if op.tiled else formats.scales_in_tiles(sc) for op, sc in pairs)
    return tuple(formats.scales_in_rows(sc, formats.scale_extents(op)) if op.tiled else sc
                 for op, sc in pairs)


class ScaledPlan(NamedTuple):
    """The selected product or gradient owns every concrete operand. Only abstract slots
    take execution arguments, in order, including any deferred epilogue sides."""

    route: generation.Route
    operands: tuple
    run: Callable

    @property
    def tiled(self) -> bool:
        """Whether the plan's launch is Rime's, which reads its operands' block scales in their tiles where
        they lie so (`laid_alike`): its quantizations lay them so as they form them (`formats.laid`)."""
        return rime_scaled(self.route)

    def __call__(self, *values):
        inputs = list(self.operands)
        slots = (i for i, v in enumerate(inputs) if isinstance(v, (formats.Laid, jax.ShapeDtypeStruct)))
        for i, value in zip(slots, values, strict=True):
            inputs[i] = value
        return self.run(*inputs)


def scaled_epilogue_setup(
    rows: tuple[int, ...], *, tensor_scaled: bool, native_scales: bool, epilogue: Hook | None,
    scalars: tuple, weight_factors: Side | None,
) -> tuple[Callable | None, tuple, tuple, tuple]:
    """Resolve the epilogue hook, tile operands, side specs, and axes for `scaled_plan`."""
    if native_scales:
        return None, (), (), ()
    if tensor_scaled:
        row = Side(jax.ShapeDtypeStruct(rows, jnp.float32), ("rows",))
        factors = (row, weight_factors or row, *(row for _ in scalars))
        scale_axes = tuple(hook_sides.LAUNCH_AXES['epilogue'].index(side.axes[0]) for side in factors)
        finish, tiles, axes = quantized.nvfp4_finish(SUMMED if epilogue is None else epilogue, scale_axes)
        sides = tiles + tuple(side.value for side in factors)
        if weight_factors is not None:
            tiles += (weight_factors.value,)
        return finish, tiles, sides, axes
    finish, tiles = (None, ()) if epilogue is None else hook_sides.finished(epilogue)
    return finish, tiles, tiles, (hook_sides.LAUNCH_AXES['epilogue'],) * len(tiles)


def scaled_epilogue_operands(
    lhs, matrices, sides: tuple, rows: tuple[int, ...], *, tensor_scaled: bool, native_scales: bool,
    scalars: tuple, weight_factors: Side | None,
) -> tuple[tuple, tuple]:
    """Split tensor scale operands into native `F32[1]` device scales or broadcast hook sides."""
    if native_scales:
        return (bits.nvfp4_given_scale(lhs.scale).reshape(1),
                bits.nvfp4_given_scale(matrices.scale).reshape(1)), sides
    if not tensor_scaled:
        return (), sides

    def row_scale(scale):
        return jnp.broadcast_to(bits.nvfp4_given_scale(scale), rows)

    if weight_factors is None:
        weight = row_scale(matrices.scale)
    else:
        weight = sides[-1] * bits.nvfp4_given_scale(matrices.scale)
        sides = sides[:-1]
    return (), (*sides, row_scale(lhs.scale), weight, *map(row_scale, scalars))


def paired_grouped_gmm(
    lhs_codes: jax.Array, mat_codes: jax.Array, w1_codes: jax.Array, offsets: jax.Array,
    lhs_sc: jax.Array, mat_sc: jax.Array, mat1_sc: jax.Array,
    tail: tuple[jax.Array, ...], *, gather_mode: str, stated: dict,
) -> jax.Array | tuple[jax.Array, ...]:
    """Emit paired `b_parts=2` `rime_gemm.grouped_gmm`, aligning asymmetric Explicit halves with
    `placed_alike` and running equal Explicit N-sharded halves locally per shard under `manual_map` when
    admitted."""
    from dew._rime import rows_dispatch
    from dew._rime.composites import common as rime_common, gemm as rime_gemm
    from dew.mesh import explicit_placement, mesh_axes, spec_axes, spec_partitions
    from dew.nn.contracted import replicated_over
    from dew.nn.sharding import manual_map, mapped_part, placed_alike

    mat_codes, w1_codes = placed_alike((mat_codes, w1_codes), whole={1})
    mat_sc, mat1_sc = placed_alike((mat_sc, mat1_sc), whole={1})
    placed = explicit_placement(jax.typeof(mat_codes))
    n_entry = (None if placed is None or placed.spec.unreduced
               else spec_partitions(placed.spec, mat_codes.ndim)[1])
    if n_entry is not None:
        assert placed is not None
        n_axes = mesh_axes(n_entry)
        n_set = frozenset(n_axes)
        others = (lhs_codes, offsets, lhs_sc, *tail)
        sc_placed = explicit_placement(jax.typeof(mat_sc))
        sc_split = (sc_placed is not None and not sc_placed.spec.unreduced
                    and spec_partitions(sc_placed.spec, mat_sc.ndim)[1] == n_entry)
        disjoint = all(n_set.isdisjoint(spec_axes(p.spec) | p.spec.reduced | p.spec.unreduced)
                       for arr in others if (p := explicit_placement(jax.typeof(arr))) is not None)
        if sc_split and disjoint and stated.get("hook") is None:
            assert sc_placed is not None
            w_spec = mapped_part(placed.spec, n_axes)
            sc_spec = mapped_part(sc_placed.spec, n_axes)
            other_specs = (jax.sharding.PartitionSpec(),) * len(others)
            in_specs = (other_specs[0], w_spec, w_spec, other_specs[1], other_specs[2],
                        sc_spec, sc_spec, *other_specs[3:])

            def raw_local(a, w, w1, off, asc, wsc, w1sc, *rest):
                return rime_gemm.grouped_gmm(a, w, off, asc, wsc, w1sc, *rest, w1=w1,
                                             gather_mode=gather_mode, **stated)

            def local_gmm(a, w, w1, off, asc, wsc, w1sc, *rest):
                made = raw_local(a, w, w1, off, asc, wsc, w1sc, *rest)
                assert isinstance(made, jax.Array)
                return made.reshape((*made.shape[:-1], 2, made.shape[-1] // 2))

            sm = rows_dispatch.target_sm()
            admitted = True
            if sm is not None:
                sub = jax.sharding.AbstractMesh(tuple(placed.mesh.shape[a] for a in n_axes), n_axes)
                args = (lhs_codes, mat_codes, w1_codes, offsets, lhs_sc, mat_sc, mat1_sc, *tail)
                local_abs = tuple(
                    jax.ShapeDtypeStruct(jax.sharding.NamedSharding(sub, sp).shard_shape(arr.shape),
                                         arr.dtype)
                    for arr, sp in zip(args, in_specs, strict=True))
                admitted = rime_common.verdict(sm, raw_local, raw_local, *local_abs) is None
            if admitted:
                out_spec = jax.sharding.PartitionSpec(None, None, n_entry)
                mesh_ctx = (jax.sharding.use_abstract_mesh(placed.mesh.abstract_mesh)
                            if jax.sharding.get_abstract_mesh().empty else contextlib.nullcontext())
                with mesh_ctx:
                    out = manual_map(local_gmm, in_specs, out_spec, over=n_axes)(
                        lhs_codes, mat_codes, w1_codes, offsets, lhs_sc, mat_sc, mat1_sc, *tail)
                return jnp.concatenate([out[..., 0, :], out[..., 1, :]], axis=-1)
        mat_codes, _ = replicated_over(mat_codes, n_axes)
        w1_codes, _ = replicated_over(w1_codes, n_axes)
        mat_sc, _ = replicated_over(mat_sc, n_axes)
        mat1_sc, _ = replicated_over(mat1_sc, n_axes)
    return rime_gemm.grouped_gmm(lhs_codes, mat_codes, offsets, lhs_sc, mat_sc, mat1_sc, *tail,
                                 w1=w1_codes, gather_mode=gather_mode, **stated)
