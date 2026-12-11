"""Paged decode attention Pallas-Triton kernel (`PagedDecodeAttention`, loaded lazily by `attend_paged`)."""

import dataclasses
import functools
import math
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import launches

from . import tuning
from .decode_attention import MAX_SPLITS, QUERIES, WARPS, Split, step_keys
from .generation import gpu_target
from .targets import GpuTarget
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
                           headroom=algebra.headroom(dtype), initial=sinks,
                           compensated=algebra.compensates(dtype), prescale=power, subtracted=True,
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
    rows = jnp.arange(QUERIES)
    spans = ((jnp.full((QUERIES,), span[0]), jnp.full((QUERIES,), span[1])),)

    def keys_at(step):
        key, value = read(step)
        coords = algebra.Coords(rows[:, None], step * block + jnp.arange(block)[None, :], spans)
        logits = algebra.modify(spec, kernel_dot(query, key.T, interpret), coords)
        return algebra.Keys(coords, logits, algebra.Operand(value.shape, value.dtype, lambda: value),
                            functools.partial(kernel_dot, interpret=interpret))

    start = algebra.empty(QUERIES, query.shape[-1], scaled=spec.headroom)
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


def _outputs(shape: tuple[int, ...], dtype, splits: int, at: int, spec, summed, reduced, *, scaled: bool):
    """Output shapes and BlockSpecs for 1-slice output or split fp32 state export."""
    if splits == 1:
        return jax.ShapeDtypeStruct(shape, dtype), spec
    split = (*shape[:at], splits, *shape[at:])
    from .templates import attention_algebra as algebra

    sums, rows = jax.ShapeDtypeStruct(split, jnp.float32), jax.ShapeDtypeStruct(split[:-1], jnp.float32)
    count = algebra.exported_rows(scaled)
    return [sums, *[rows] * count], [summed, *[reduced] * count]


def _counts(programs: int, steps: int, processors: int | None) -> list[int]:
    """Sorted candidate split counts (1 when programs >= 0.8 * SMs, else powers of two up to `MAX_SPLITS`)."""
    if not processors or programs >= 0.8 * processors:
        return [1]
    limit = min(steps, processors, MAX_SPLITS)
    return [1 << shift for shift in range(limit.bit_length())] if limit >= 1 else [1]


def _variants(programs: int, steps: int, step_bytes: int, target: GpuTarget) -> tuple[Split, ...]:
    """Heuristic split count plus its immediate neighbors in `_counts`."""
    counts = _counts(programs, steps, target.multiprocessors)
    chosen = _heuristic(programs, steps, step_bytes, target, counts=counts)
    at = counts.index(chosen.splits)
    return (chosen, *(Split(count) for count in counts[max(at - 1, 0):at + 2] if count != chosen.splits))


def _heuristic(programs: int, steps: int, step_bytes: int, target: GpuTarget, *,
               counts: list[int] | None = None) -> Split:
    """Largest split count in `_counts` fitting SM residency (threads, blocks, and `4 * step_bytes`)."""
    processors = target.multiprocessors
    counts = _counts(programs, steps, processors) if counts is None else counts
    if processors is None:
        return Split(counts[0])
    mp = target.multiprocessor
    by_threads = min(mp.resident_threads // (WARPS * 32), mp.resident_blocks)
    if not target.shared_limit or not step_bytes:
        resident = max(1, by_threads)
    else:
        resident = max(1, min(by_threads, (target.shared_limit + mp.reserved_shared)
                              // (4 * step_bytes + mp.reserved_shared)))
    return Split(max((splits for splits in counts if programs * splits <= resident * processors),
                     default=counts[0]))


def _whole(rows: int, keys: int) -> jax.Array:
    """`rows` spans of every one of `keys` keys."""
    return jnp.stack([jnp.zeros(rows, jnp.int32), jnp.full(rows, keys, jnp.int32)], axis=1)


@dataclasses.dataclass(frozen=True)
class PagedDecodeAttention(tuning.KernelOp):
    """`attend_paged`'s launch: programs a row, a key head and a slice."""

    config_cls: ClassVar[type[Split]] = Split

    ROWS: ClassVar[tuple[str, ...]] = ('query', 'table', 'spans')

    def operands(self, specs: list[jax.ShapeDtypeStruct], seed: int) -> list[jax.Array]:
        """Normal floats, each row's table naming pages of the pool in turn and its span the whole
        table."""
        arrays = super().operands(specs, seed)
        (rows, per_row), count, page_size = specs[3].shape, specs[1].shape[1], specs[1].shape[2]
        table = (jnp.arange(rows * per_row, dtype=jnp.int32) % count).reshape(rows, per_row)
        return [*arrays[:3], table, _whole(rows, per_row * page_size), *arrays[5:]]

    def _fwd(self, query: jax.Array, key_pages: jax.Array, value_pages: jax.Array, table: jax.Array,
             spans: jax.Array, sinks: jax.Array | None = None, *, interpret: bool,
             softcap: float | None = None, config: Split,
             return_residuals: bool = False):
        from jax.experimental.pallas import triton as plgpu

        rows, kv_heads, _, width = query.shape
        count, page_size = key_pages.shape[1:3]
        query, scale, power = prescaled(query, 1 / math.sqrt(width))
        splits, pages = config.splits, max(step_keys(value_pages.dtype, width) // page_size, 1)
        pooled = pl.BlockSpec((None, count, page_size, width), lambda row, head, split: (head, 0, 0, 0))
        queried = pl.BlockSpec((None, None, QUERIES, width), lambda row, head, split: (row, head, 0, 0))
        summed = pl.BlockSpec((None, None, None, QUERIES, width),
                              lambda row, head, split: (row, head, split, 0, 0))
        reduced = pl.BlockSpec((None, None, None, QUERIES), lambda row, head, split: (row, head, split, 0))
        sunk = [] if sinks is None else [pl.BlockSpec((None, QUERIES), lambda row, head, split: (head, 0))]

        spec = _spec(scale, power, softcap, value_pages.dtype, sinks is not None, query.dtype)
        out_shape, out_specs = _outputs(query.shape, query.dtype, splits, 2, queried, summed, reduced,
                                        scaled=spec.headroom)

        def body(spans_ref, table_ref, query_ref, key_ref, value_ref, *refs):
            page_size_r, width_r = key_ref.shape[-2:]

            def read(step):
                held = table_ref[pl.ds(step * pages, pages)]
                return (key_ref[held].reshape(pages * page_size_r, width_r),
                        value_ref[held].reshape(pages * page_size_r, width_r))

            _run_slice(spans_ref, query_ref, read, pages * page_size_r, refs, spec=spec, splits=splits,
                       interpret=interpret, sinks=sinks is not None)

        out = launches.pallas_call(
            body,
            grid=(rows, kv_heads, splits),
            in_specs=[pl.BlockSpec((None, 2), lambda row, head, split: (row, 0)),
                      pl.BlockSpec((None, table.shape[1]), lambda row, head, split: (row, 0)),
                      queried, pooled, pooled, *sunk],
            out_specs=out_specs,
            out_shape=out_shape,
            compiler_params=plgpu.CompilerParams(num_warps=WARPS, num_stages=2),
            interpret=interpret,
            name="paged_decode_attention",
        )(spans, table, query, key_pages, value_pages, *([] if sinks is None else [sinks]))
        return (out if splits == 1 else _combined(spec, *out, axis=2).astype(query.dtype)), None

    def _get_heuristics_config(self, ba) -> Split:
        return _heuristic(*self._launch(ba))

    def variants(self, ba) -> tuple[Split, ...]:
        return _variants(*self._launch(ba))

    @staticmethod
    def _launch(ba) -> tuple[int, int, int, GpuTarget]:
        """Its programs a slice at its rows' next power of two, a row's steps of the loop over its table, a
        step's key-tile bytes, and the GPU target."""
        query, pages = ba.arguments['query'], ba.arguments['value_pages']
        pages_per_step = max(step_keys(pages.dtype, query.shape[-1]) // pages.shape[2], 1)
        steps = pl.cdiv(ba.arguments['table'].shape[1], pages_per_step)
        step_bytes = pages_per_step * pages.shape[2] * query.shape[-1] * jnp.dtype(pages.dtype).itemsize
        return pl.next_power_of_2(query.shape[0]) * query.shape[1], steps, step_bytes, gpu_target()


PAGED_DECODE = PagedDecodeAttention()
