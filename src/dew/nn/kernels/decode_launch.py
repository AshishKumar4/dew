"""The decode kernels' launches (`DecodeAttention` over a contiguous cache, `PagedDecodeAttention` over a
paged one): their Pallas bodies, the slices a launch cuts a row's keys into (`Split`, derived from the GPU's
multiprocessors and what each holds) and the tuner's ops, which `dew.nn.kernels.decode_attention`'s entries
launch (`attend`, `attend_paged`). The front door's requirements and constants are read as a model loads
(the decode selector's, `dew.nn.attention_kernels.DECODE`); these load where a decode step launches, so a
model that never decodes on a GPU loads no launch machinery (row 5556)."""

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


def _spec(scale: float, power: float, softcap: float | None, natural: bool | None, dtype, sinks: bool,
          stored) -> "algebra.Forward":
    """The algebra's facts for a decode launch: each query block's keys its row's span (`spans`), no
    documents, the cap as its score hook, the logits `natural` or not (`algebra.Forward.base2`; None:
    natural for fp32 operands, whose edge logit's base-2 conversion rounded before exp2 moves its normal
    weight by several ppm, which a large value carries into the output, ledger 2151), and in either form
    whether a row's sums of `dtype` values are scaled in the walk (`algebra.headroom`,
    `algebra.SCALED_WALK`) and keep their additions' rounding (`algebra.compensates`), folded logits a
    difference of raw products scaled after it is taken (`algebra.Forward.subtracted`: no fold's divergence
    past its reach, row 1955, on a walk the memory bounds). A decode block's rows are a key head's query
    heads and positions (`grouped_query`), so the hook takes no query positions. Its output stored in
    `stored`, the query's dtype, which its narrowing settles for (`algebra.Forward.narrowed`)."""
    from .templates import attention_algebra as algebra

    return algebra.Forward("spans", 0, ids=False, scale=scale,
                           score_mod=None if softcap is None else Capped(softcap),
                           natural=jnp.dtype(dtype) == jnp.float32 if natural is None else natural,
                           headroom=algebra.headroom(dtype), initial=sinks,
                           compensated=algebra.compensates(dtype), prescale=power, subtracted=True,
                           largest=dtype, narrowed=algebra.narrowed_of(stored))


def _attend(query: jax.Array, span: tuple, read, block: int, spec: "algebra.Forward", steps,
            interpret: bool, sink: jax.Array | None = None) -> "algebra.Partial":
    """The decode mainloop: `query` `[QUERIES, D]` over the keys of `steps`, a range of the loop's steps
    of `block` keys, those of the row's `span` (its first key and its length) alone, `read(step)` giving
    a step's keys and values `[block, D]`, as a softmax state (`algebra.Partial`). A `sink` `[QUERIES]`
    (each query row's value-free logit, -inf for a slice that does not carry it) starts the softmax as
    its first term."""
    from .templates import attention_algebra as algebra, attention_program

    first_key, length = span
    rows = jnp.arange(QUERIES)
    spans = ((jnp.full((QUERIES,), first_key), jnp.full((QUERIES,), length)),)

    def keys_at(step):
        key, value = read(step)
        coords = algebra.Coords(rows[:, None], step * block + jnp.arange(block)[None, :], spans)
        logits = algebra.modify(spec, kernel_dot(query, key.T, interpret), coords)
        return algebra.Keys(coords, logits, algebra.Operand(value.shape, value.dtype, lambda: value),
                            functools.partial(kernel_dot, interpret=interpret))

    start = algebra.empty(QUERIES, query.shape[-1], scaled=spec.headroom)
    if sink is not None:
        real = sink > -jnp.inf
        start = algebra.resumed(spec, sink, real.astype(jnp.float32), start.acc)
    first, last = steps
    # Its rows' sums scaled in the walk where they could pass fp32's largest (`algebra.SCALED_WALK`), each
    # tile's values' largest magnitude read from the loaded tile beside its product, which the memory bounds;
    # a merge of slices joins them at their joined scale (`algebra.merge`).
    return attention_program.plain_walk(spec, first, last, keys_at, start)


def _slice(span: tuple, block: int, split, splits: int) -> tuple:
    """The loop's steps of slice `split` of `splits` over a row's `span` of keys (its first and its
    length): whole steps of `block` keys, as even as they cut, the last slices empty where the span
    holds fewer steps than slices. The counts take the span's integer type, as `pl.cdiv` asks of both
    its operands, which a Python int is not where x64 is on."""
    step, slices = (jnp.asarray(count, span[1].dtype) for count in (block, splits))
    first, last = span[0] // step, pl.cdiv(span[1], step)
    per = pl.cdiv(last - first, slices)
    begin = first + split * per
    return begin, jnp.minimum(begin + per, last)


def _write(out_refs, spec: "algebra.Forward", state: "algebra.Partial"):
    """The row's output normalized where one slice reads it all, else the slice's state, which
    `_combined` merges."""
    from .templates import attention_algebra as algebra

    if len(out_refs) == 1:
        out = algebra.finish(spec, state, initial=True)[0]
        out_refs[0][...] = out.astype(out_refs[0].dtype)
    else:
        # The state's sums, maxima and totals, and its rows' scale on the scaled walk, which the merge reads
        # (`algebra.merge`).
        for ref, value in zip(out_refs, algebra.exported(state), strict=True):
            ref[...] = value


def _first_slice_sink(sinks_ref) -> jax.Array | None:
    """The block's sinks where this program reads the row's first slice, which alone carries them, so a
    merge of the slices counts each once (`_combined`); -inf in every other."""
    if sinks_ref is None:
        return None
    return jnp.where(pl.program_id(2) == 0, sinks_ref[...], -jnp.inf)


def _kernel(spans_ref, query_ref, key_ref, value_ref, *refs, spec: "algebra.Forward", splits: int,
            interpret: bool, sinks: bool):
    sinks_ref, out_refs = (refs[0], refs[1:]) if sinks else (None, refs)
    block = step_keys(value_ref.dtype, key_ref.shape[-1], key_ref.shape[0])

    def read(step):
        keys = pl.ds(step * block, block)
        return key_ref[keys, :], value_ref[keys, :]

    span = spans_ref[0], spans_ref[1]
    steps = _slice(span, block, pl.program_id(2), splits)
    _write(out_refs, spec, _attend(query_ref[...], span, read, block, spec, steps, interpret,
                                   _first_slice_sink(sinks_ref)))


def _paged_kernel(spans_ref, table_ref, query_ref, key_ref, value_ref, *refs, pages: int,
                  spec: "algebra.Forward", splits: int, interpret: bool, sinks: bool):
    sinks_ref, out_refs = (refs[0], refs[1:]) if sinks else (None, refs)
    page_size, width = key_ref.shape[-2:]

    def read(step):
        held = table_ref[pl.ds(step * pages, pages)]
        return (key_ref[held].reshape(pages * page_size, width),
                value_ref[held].reshape(pages * page_size, width))

    span = spans_ref[0], spans_ref[1]
    steps = _slice(span, pages * page_size, pl.program_id(2), splits)
    _write(out_refs, spec, _attend(query_ref[...], span, read, pages * page_size, spec, steps, interpret,
                                   _first_slice_sink(sinks_ref)))


def _combined(spec: "algebra.Forward", *parts, axis: int):
    """The slices' states (`[..., splits, ..., QUERIES, D]` sums along `axis`, their maxima and totals, and
    their rows' scale on the scaled walk, `algebra.exported`) merged at once (`algebra.merged`), as the
    normalized output in fp32: an empty slice's state (a maximum of -inf) merges as nothing."""
    from .templates import attention_algebra as algebra

    return algebra.finish(spec, algebra.merged(spec, algebra.imported(parts), axis), initial=True)[0]


def _outputs(shape: tuple[int, ...], dtype, splits: int, at: int, spec, summed, reduced, *, scaled: bool):
    """The launch's outputs and their blocks: the output `shape` in `dtype` for one slice, else the
    slices' fp32 states (`algebra.exported`: sums, maxima and totals, and the rows' exponents and bounds
    where the walk is `scaled`) with a slices axis at `at` (`spec`, `summed` and `reduced` the blocks)."""
    if splits == 1:
        return jax.ShapeDtypeStruct(shape, dtype), spec
    split = (*shape[:at], splits, *shape[at:])
    from .templates import attention_algebra as algebra

    sums, rows = jax.ShapeDtypeStruct(split, jnp.float32), jax.ShapeDtypeStruct(split[:-1], jnp.float32)
    count = algebra.exported_rows(scaled)
    return [sums, *[rows] * count], [summed, *[reduced] * count]


def _resident(step_bytes: int, target: GpuTarget) -> int:
    """Programs of `WARPS` warps staging two double-buffered key and value tiles (`4 * step_bytes`) plus each
    block's `reserved_shared` a multiprocessor of `target` holds at once (`GpuTarget.multiprocessor`,
    `GpuTarget.shared_limit`; row 1954): 6 on an H100, 4 on an A100 and 3 on a 99 KB sm86/sm89 block."""
    mp = target.multiprocessor
    by_threads = min(mp.resident_threads // (WARPS * 32), mp.resident_blocks)
    if not target.shared_limit or not step_bytes:
        return max(1, by_threads)
    sm_shared = target.shared_limit + mp.reserved_shared
    per_block = 4 * step_bytes + mp.reserved_shared
    return max(1, min(by_threads, sm_shared // per_block))


def _space(programs: int, steps: int, processors: int | None) -> set[Split]:
    """The slices a launch of `programs` programs a slice over `steps` steps of the loop may take on a
    GPU of `processors` multiprocessors (`GpuTarget.multiprocessors`): one where the programs already
    fill most of them or none are known, as FlashAttention 2 rules (csrc/flash_attn/flash_api.cpp,
    `num_splits_heuristic`), else the powers of two up to `min(steps, processors, MAX_SPLITS)` (row 1954)."""
    if not processors or programs >= 0.8 * processors:
        return {Split(1)}
    limit = min(steps, processors, MAX_SPLITS)
    return {Split(1 << shift) for shift in range(limit.bit_length())} if limit >= 1 else {Split(1)}


def _variants(programs: int, steps: int, step_bytes: int, target: GpuTarget) -> tuple[Split, ...]:
    """The rule's slices (`_heuristic`), then the counts of its space either side of them (`_space`): the
    configs an opt-in tuning run times beside it (`tuning.KernelOp.variants`)."""
    chosen = _heuristic(programs, steps, step_bytes, target)
    counts = sorted(split.splits for split in _space(programs, steps, target.multiprocessors))
    at = counts.index(chosen.splits)
    return (chosen, *(Split(count) for count in counts[max(at - 1, 0):at + 2] if count != chosen.splits))


def _heuristic(programs: int, steps: int, step_bytes: int, target: GpuTarget) -> Split:
    """The most slices a launch may take (`_space`) whose programs fill at most `_resident(step_bytes,
    target)`
    a multiprocessor (derived from `GpuTarget.multiprocessor` and `GpuTarget.shared_limit`, row 1954). Over
    60 shapes of Qwen3-0.6B's and Qwen3.5-0.8B's dense and paged decode (1 to 32 rows, 8K to 128K keys), 5 to
    7 resident programs a multiprocessor ran within 1.010x of the fastest on an H100 and 1.037x on an A100."""
    processors = target.multiprocessors
    counts = sorted(split.splits for split in _space(programs, steps, processors))
    if processors is None:
        return Split(counts[0])
    resident = _resident(step_bytes, target)
    return Split(max((splits for splits in counts if programs * splits <= resident * processors),
                     default=counts[0]))


def _whole(rows: int, keys: int) -> jax.Array:
    """`rows` spans of every one of `keys` keys."""
    return jnp.stack([jnp.zeros(rows, jnp.int32), jnp.full(rows, keys, jnp.int32)], axis=1)


@dataclasses.dataclass(frozen=True)
class DecodeAttention(tuning.KernelOp):
    """`attend`'s launch over a contiguous cache: programs a row, a head and a slice."""

    config_cls: ClassVar[type[Split]] = Split

    ROWS: ClassVar[tuple[str, ...]] = ('query', 'key', 'value', 'spans')

    def operands(self, specs: list[jax.ShapeDtypeStruct], seed: int) -> list[jax.Array]:
        """Normal floats, each row's span its whole capacity."""
        arrays = super().operands(specs, seed)
        return [*arrays[:3], _whole(specs[3].shape[0], specs[1].shape[1]), *arrays[4:]]

    def _fwd(self, query: jax.Array, key: jax.Array, value: jax.Array, spans: jax.Array,
             sinks: jax.Array | None = None, *, interpret: bool, softcap: float | None = None,
             natural: bool | None = None, config: Split, return_residuals: bool = False):
        from jax.experimental.pallas import triton as plgpu

        batch, _, heads, width = query.shape
        splits = config.splits
        # The query taken by its scale's power of two before its products, as the template takes it.
        query, scale, power = prescaled(query, 1 / math.sqrt(width))
        keyed = pl.BlockSpec((None, key.shape[1], None, width), lambda row, head, split: (row, 0, head, 0))
        queried = pl.BlockSpec((None, QUERIES, None, width), lambda row, head, split: (row, 0, head, 0))
        sunk = [] if sinks is None else [pl.BlockSpec((None, QUERIES), lambda row, head, split: (head, 0))]
        summed = pl.BlockSpec((None, None, QUERIES, None, width),
                              lambda row, head, split: (row, split, 0, head, 0))
        reduced = pl.BlockSpec((None, None, QUERIES, None), lambda row, head, split: (row, split, 0, head))
        def launch(spec: "algebra.Forward", spans: jax.Array, splits: int = splits) -> jax.Array:
            out_shape, out_specs = _outputs(query.shape, query.dtype, splits, 1, queried, summed, reduced,
                                            scaled=spec.headroom)
            out = launches.pallas_call(
                lambda *refs: _kernel(*refs, spec=spec, splits=splits, interpret=interpret,
                                      sinks=sinks is not None),
                grid=(batch, heads, splits),
                in_specs=[pl.BlockSpec((None, 2), lambda row, head, split: (row, 0)), queried, keyed, keyed,
                          *sunk],
                out_specs=out_specs,
                out_shape=out_shape,
                compiler_params=plgpu.CompilerParams(num_warps=WARPS, num_stages=2),
                interpret=interpret,
                name="decode_attention",
            )(spans, query, key, value, *([] if sinks is None else [sinks]))
            return out if splits == 1 else _combined(spec, *out, axis=1).astype(query.dtype)

        spec = _spec(scale, power, softcap, natural, value.dtype, sinks is not None, query.dtype)
        return launch(spec, spans), None

    def _get_heuristics_config(self, ba) -> Split:
        return _heuristic(*self._launch(ba))

    def variants(self, ba) -> tuple[Split, ...]:
        return _variants(*self._launch(ba))

    @staticmethod
    def _launch(ba) -> tuple[int, int, int, GpuTarget]:
        """Its programs a slice at its rows' next power of two (`_rows`), a row's steps of the loop, a step's
        key-tile bytes, and the GPU target."""
        query, key, value = ba.arguments['query'], ba.arguments['key'], ba.arguments['value']
        step = step_keys(value.dtype, key.shape[-1], key.shape[1])
        step_bytes = step * key.shape[-1] * jnp.dtype(value.dtype).itemsize
        return _rows(query) * query.shape[2], pl.cdiv(key.shape[1], step), step_bytes, gpu_target()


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
             softcap: float | None = None, natural: bool | None = None, config: Split,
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

        def launch(spec: "algebra.Forward", spans: jax.Array, splits: int = splits) -> jax.Array:
            out_shape, out_specs = _outputs(query.shape, query.dtype, splits, 2, queried, summed, reduced,
                                            scaled=spec.headroom)
            out = launches.pallas_call(
                lambda *refs: _paged_kernel(*refs, pages=pages, spec=spec, splits=splits,
                                            interpret=interpret, sinks=sinks is not None),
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
            return out if splits == 1 else _combined(spec, *out, axis=2).astype(query.dtype)

        spec = _spec(scale, power, softcap, natural, value_pages.dtype, sinks is not None, query.dtype)
        return launch(spec, spans), None

    def _get_heuristics_config(self, ba) -> Split:
        return _heuristic(*self._launch(ba))

    def variants(self, ba) -> tuple[Split, ...]:
        return _variants(*self._launch(ba))

    @staticmethod
    def _launch(ba) -> tuple[int, int, int, GpuTarget]:
        """Its programs a slice at its rows' next power of two (`_rows`), a row's steps of the loop over
        its table, a step's key-tile bytes, and the GPU target."""
        query, pages = ba.arguments['query'], ba.arguments['value_pages']
        pages_per_step = max(step_keys(pages.dtype, query.shape[-1]) // pages.shape[2], 1)
        steps = pl.cdiv(ba.arguments['table'].shape[1], pages_per_step)
        step_bytes = pages_per_step * pages.shape[2] * query.shape[-1] * jnp.dtype(pages.dtype).itemsize
        return _rows(query) * query.shape[1], steps, step_bytes, gpu_target()


DECODE = DecodeAttention()
PAGED_DECODE = PagedDecodeAttention()


def _rows(query: jax.Array) -> int:
    """The query's rows at the next power of two, where a launch's slices are read (`_heuristic`), so one
    count of slices serves every batch up to it."""
    return pl.next_power_of_2(query.shape[0])
