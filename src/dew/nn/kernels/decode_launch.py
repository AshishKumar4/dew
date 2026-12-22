"""Paged decode attention Pallas-Triton kernel (`PagedDecodeAttention`, loaded lazily by `attend_paged`)."""

import dataclasses
import functools
import math
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import launches
from dew.nn.kv_formats import ScalePair

from . import tuning
from .decode_attention import WARPS, Split, _spans, page_steps, step_block, step_pages
from .generation import gpu_target, numerics
from .templates.attention import Capped, kernel_dot, prescaled

if TYPE_CHECKING:
    # Named in quotes: tokamax reads its ops' `_fwd` annotations as types, which postponed ones are not.
    from .templates import attention_algebra as algebra


def _spec(scale: float, power: float, softcap: float | None, dtype, sinks: bool, stored) -> "algebra.Forward":
    """Forward algebra spec for paged decode (natural logits on fp32; subtracted fold on 16-bit)."""
    from .templates import attention_algebra as algebra

    return algebra.Forward("spans", 0, ids=False, scale=scale,
                           score_mod=None if softcap is None else Capped(softcap),
                           natural=jnp.dtype(dtype) == jnp.float32,
                           accurate=numerics().forms == "accurate",
                           headroom=algebra.headroom(dtype), initial=sinks,
                           prescale=power, subtracted=True,
                           largest=dtype, narrowed=algebra.narrowed_of(stored))


def _run_slice(spans_ref, query_ref, read, block: int, refs, *, spec: "algebra.Forward", splits: int,
               interpret: bool, sinks: bool):
    """Run one decode slice over its even share of `block`-key steps (counts cast to the span's integer type
    for `pl.cdiv` under x64), carrying `sinks` on slice 0 alone so a merge counts them once, and write the
    finished output (1 slice) or the slice's exported state (`_combined`)."""
    from .templates import attention_algebra as algebra, attention_program

    sinks_ref, out_refs = (refs[0], refs[1:]) if sinks else (None, refs)
    span = spans_ref[0], spans_ref[1]
    stride, slices = (jnp.asarray(count, span[1].dtype) for count in (block, splits))
    first, last = span[0] // stride, pl.cdiv(span[1], stride)
    per = pl.cdiv(last - first, slices)
    begin = first + pl.program_id(2) * per
    end = jnp.minimum(begin + per, last)
    sink = None if sinks_ref is None else jnp.where(pl.program_id(2) == 0, sinks_ref[...], -jnp.inf)
    query = query_ref[...]
    held = query.shape[0]
    rows = jnp.arange(held)
    spans = ((jnp.full((held,), span[0]), jnp.full((held,), span[1])),)

    def keys_at(step):
        key, value = read(step)
        coords = algebra.Coords(rows[:, None], step * block + jnp.arange(block)[None, :], spans)
        logits = algebra.modify(spec, kernel_dot(query, key.T, interpret), coords)
        return algebra.Keys(coords, logits, algebra.Operand(value.shape, value.dtype, lambda: value),
                            functools.partial(kernel_dot, interpret=interpret))

    start = algebra.empty(held, query.shape[-1], scaled=spec.headroom)
    if sink is not None:
        start = algebra.resumed(spec, sink, (sink > -jnp.inf).astype(jnp.float32), start.acc)
    # Rows' sums scale in the walk where they could pass fp32's largest (`algebra.SCALED_WALK`); a merge of
    # slices joins them at their joined scale (`algebra.merge`).
    state = attention_program.plain_walk(spec, begin, end, keys_at, start)
    if len(out_refs) == 1:
        out_refs[0][...] = algebra.finish(spec, state, initial=True)[0].astype(out_refs[0].dtype)
    else:
        for ref, value in zip(out_refs, algebra.exported(state), strict=True):
            ref[...] = value


def _combined(spec: "algebra.Forward", *parts, axis: int):
    """Merge split slice states along `axis` and normalize to fp32 output."""
    from .templates import attention_algebra as algebra

    return algebra.finish(spec, algebra.merged(spec, algebra.imported(parts), axis), initial=True)[0]


@dataclasses.dataclass(frozen=True)
class PagedDecodeAttention(tuning.Relieved[Split]):
    """`attend_paged`'s launch: programs a row, a key head and a slice."""

    config_cls: ClassVar[type[Split]] = Split
    calibration_family: ClassVar[str | None] = "attention"

    ROWS: ClassVar[tuple[str, ...]] = ('query', 'table', 'spans')

    def operands(self, specs: list[jax.ShapeDtypeStruct], seed: int) -> list[jax.Array]:
        """Normal floats, each row's table naming pages of the pool in turn and its span the whole
        table."""
        arrays = super().operands(specs, seed)
        (rows, per_row), count, page_size = specs[3].shape, specs[1].shape[1], specs[1].shape[2]
        table = (jnp.arange(rows * per_row, dtype=jnp.int32) % count).reshape(rows, per_row)
        spans = _spans(jnp.full((rows,), per_row * page_size, jnp.int32), None)
        return [*arrays[:3], table, spans, *arrays[5:]]

    def _fwd(self, query: jax.Array, key_pages: jax.Array, value_pages: jax.Array, table: jax.Array,
             spans: jax.Array, sinks: jax.Array | None = None, *, scales: ScalePair | None = None,
             interpret: bool, softcap: float | None = None, config: Split,
             return_residuals: bool = False):
        from jax.experimental.pallas import triton as plgpu

        from dew.nn.kernels.formats import decode_mx_tile

        rows, kv_heads, held, width = query.shape
        count, page_size = key_pages.shape[1:3]
        query, scale, power = prescaled(query, 1 / math.sqrt(width))
        splits, pages, sliced = config.splits, step_pages(value_pages), page_steps(value_pages)
        block = step_block(value_pages)
        pooled = pl.BlockSpec((None, count, page_size, width), lambda row, head, split: (head, 0, 0, 0))
        scale_ops = () if scales is None else (scales.keys, scales.values)
        scale_specs = [
            pl.BlockSpec((None, count, page_size, s.shape[-1]), lambda row, head, split: (head, 0, 0, 0))
            for s in scale_ops
        ]
        queried = pl.BlockSpec((None, None, held, width), lambda row, head, split: (row, head, 0, 0))
        sunk = [] if sinks is None else [pl.BlockSpec((None, held), lambda row, head, split: (head, 0))]
        compute_dt = query.dtype if scales is not None else value_pages.dtype
        spec = _spec(scale, power, softcap, compute_dt, sinks is not None, query.dtype)
        if splits == 1:
            out_shape = jax.ShapeDtypeStruct(query.shape, query.dtype)
            out_specs = queried
        else:
            from .templates import attention_algebra as algebra

            count_rows = algebra.exported_rows(spec.headroom)
            shape = (rows, kv_heads, splits, held)
            out_shape = [jax.ShapeDtypeStruct((*shape, width), jnp.float32),
                         *[jax.ShapeDtypeStruct(shape, jnp.float32)] * count_rows]
            summed = pl.BlockSpec((None, None, None, held, width),
                                  lambda row, head, split: (row, head, split, 0, 0))
            reduced = pl.BlockSpec((None, None, None, held),
                                   lambda row, head, split: (row, head, split, 0))
            out_specs = [summed, *[reduced] * count_rows]

        def body(spans_ref, table_ref, query_ref, key_ref, value_ref, *refs):
            k_scale_ref, v_scale_ref, tail = (
                (refs[0], refs[1], refs[2:]) if scales is not None else (None, None, refs))
            width_r = key_ref.shape[-1]

            def read(step):
                if sliced > 1:
                    # A page of more keys than a step reads, a slice of it a step.
                    page, keys = table_ref[step // sliced], pl.ds((step % sliced) * block, block)
                    k_tile, v_tile = key_ref[page, keys], value_ref[page, keys]
                    if k_scale_ref is not None and v_scale_ref is not None:
                        k_tile = decode_mx_tile(k_tile, k_scale_ref[page, keys], compute_dt)
                        v_tile = decode_mx_tile(v_tile, v_scale_ref[page, keys], compute_dt)
                    return k_tile, v_tile
                read_pages = table_ref[pl.ds(step * pages, pages)]
                k_tile = key_ref[read_pages].reshape(block, width_r)
                v_tile = value_ref[read_pages].reshape(block, width_r)
                if k_scale_ref is not None and v_scale_ref is not None:
                    s_w = k_scale_ref.shape[-1]
                    k_tile = decode_mx_tile(k_tile, k_scale_ref[read_pages].reshape(block, s_w), compute_dt)
                    v_tile = decode_mx_tile(v_tile, v_scale_ref[read_pages].reshape(block, s_w), compute_dt)
                return k_tile, v_tile

            _run_slice(spans_ref, query_ref, read, block, tail, spec=spec, splits=splits,
                       interpret=interpret, sinks=sinks is not None)

        out = launches.pallas_call(
            body,
            grid=(rows, kv_heads, splits),
            in_specs=[pl.BlockSpec((None, 2), lambda row, head, split: (row, 0)),
                      pl.BlockSpec((None, table.shape[1]), lambda row, head, split: (row, 0)),
                      queried, pooled, pooled, *scale_specs, *sunk],
            out_specs=out_specs,
            out_shape=out_shape,
            compiler_params=plgpu.CompilerParams(num_warps=WARPS, num_stages=2),
            interpret=interpret,
            name="paged_decode_attention",
        )(spans, table, query, key_pages, value_pages, *scale_ops, *([] if sinks is None else [sinks]))
        return (out if splits == 1 else _combined(spec, *out, axis=2).astype(query.dtype)), None

    def _get_heuristics_config(self, ba) -> Split:
        return self.variants(ba)[0]

    def relief(self, ba, config: Split) -> tuple[Split, ...]:
        """`config` alone, its shape-derived heuristic: past a compile's refusal the split is kept
        (`tuning.Relieved`), its program not relowered to launch it again. A split sets the grid and whether
        a program writes partials or the finished output, not the step over keys a spill would sit in."""
        del ba
        return (config,)

    def variants(self, ba) -> tuple[Split, ...]:
        """The largest resident power-of-two split count and its immediate neighbors, each slice walking
        more key and value bytes than the partials it hands the merge (`_combined`: its query rows' sums and
        statistics in fp32, as many as `_fwd` exports, `algebra.exported_rows`), at most a step a slice and a
        multiprocessor a slice."""
        from .templates import attention_algebra as algebra, resources

        target = gpu_target()
        query, pages = ba.arguments["query"], ba.arguments["value_pages"]
        programs = pl.next_power_of_2(query.shape[0]) * query.shape[1]
        processors = target.multiprocessors
        if not processors or programs >= 0.8 * processors:
            return (Split(1),)
        per_step = step_pages(pages)
        steps = pl.cdiv(ba.arguments["table"].shape[1], per_step) * page_steps(pages)
        held, width = query.shape[2:]
        scales = ba.arguments.get("scales")
        scale_bytes = (0 if scales is None
                       else scales.values.shape[-1] * jnp.dtype(scales.values.dtype).itemsize)
        step_bytes = step_block(pages) * (width * jnp.dtype(pages.dtype).itemsize + scale_bytes)
        headroom_dt = query.dtype if scales is not None else pages.dtype
        statistics = algebra.exported_rows(algebra.headroom(headroom_dt))
        merged = steps * 2 * step_bytes // (held * (width + statistics) * jnp.dtype(jnp.float32).itemsize)
        limit = max(1, min(steps, processors, merged))
        resident = resources.thread_programs(target, WARPS * target.multiprocessor.warp_threads, 0)
        if target.shared_limit:
            resident = resources.shared_programs(resident, 4 * step_bytes, target.shared_limit)
        fitting = min(limit, max(1, resident) * processors // programs)
        best = 1 << max(0, fitting.bit_length() - 1)
        return tuple(Split(n) for n in (best, best // 2, best * 2) if n == best or 1 <= n <= limit)


PAGED_DECODE = PagedDecodeAttention()
