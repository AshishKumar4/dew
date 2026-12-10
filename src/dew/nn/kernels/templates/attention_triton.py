"""The attention template's Pallas Triton implementations (`dew.nn.kernels.templates.attention`): the
forward (`TritonForward`, `forward`) and the backward (`TritonBackward`, `backward`), over any
`KeySpans` and hooks, query heads grouped over their key heads.

A program takes `block_q` queries of one batch row and query head and walks the key blocks its query
block visits (`BlockMap`): the edges with the visibility predicate, the whole tiles between without it
(their ids still compared where the call packs documents). Its online softmax starts from the hooks'
initial state, `score_mod` traces into the score tile and `output_mod` into the normalized output tile,
so a hook adds its own ops and nothing else. Heads narrower than a power of two ride in zero-padded,
and the call's queries and keys pad to whole blocks, which their spans leave unread.
"""

import dataclasses
import functools
from collections.abc import Callable
from typing import Literal, overload

import jax
import jax.numpy as jnp
import tokamax
from jax.experimental import pallas as pl
from jax.typing import DTypeLike

from dew.nn.kernels import generation, launches, targets, tuning
from dew.nn.kernels.selection import Refusal
from dew.nn.kernels.templates import (
    attention_algebra as algebra,
    attention_gradient as gradient,
    attention_program as program,
    axes,
    band,
    outputs,
    resources,
)
from dew.nn.kernels.templates.attention import (
    ACCURATE,
    BLOCK,
    DKV_GRADS,
    DQ_GRADS,
    DTYPES,
    NATURAL,
    TILED,
    WARPS,
    Gradients,
    Hooks,
    Kept,
    KeySpans,
    Kind,
    Split,
    band_origins_of,
    block_map,
    blocked,
    by_power,
    gradients,
    interpreted_dot,
    kept_dtype,
    kernel_dot,
    kernel_rows,
    key_tiles,
    kinds_of,
    launch_arguments,
    launch_cotangent,
    output_split,
    padded_call,
    prescaled,
    prologues_taken,
    scored,
    shared_place,
    walked_initial,
    within,
)
from dew.nn.kernels.templates.attention_launch import AttentionLaunch
from dew.nn.kernels.templates.base import Template
from dew.nn.kernels.templates.hooks import TRACED_TILE
from dew.nn.precision import power2


@dataclasses.dataclass(frozen=True, order=True)
class Tiles:
    """A forward program's tile, `block_q` queries by `block_k` keys, its `warps` and the pipeline's
    `stages`."""

    block_q: int
    block_k: int
    warps: int
    stages: int


STAGES = 2
"""A launch's pipeline stages: one tile loading beside the one consumed (`resources.Launch.floor`)."""
LEAST = 16
"""The fewest rows, and keys, a tile takes: one mma.sync instruction's sixteen, for a launch no tile of a
warp's rows holds (a scaled fp32 training walk at width 256, its small weights fp32 and their products' sums
beside its compensated sums: 272 registers a thread at 32 by 32, 136 at 16 by 32)."""

EXTENTS = tuple(LEAST << power for power in range((BLOCK // LEAST).bit_length()))[::-1]
"""The extents a tile takes along its queries or its keys, largest first: powers of two from `BLOCK` down to
`LEAST`, the extents the algebra's laws hold at (tests/test_algebra_laws.py's `ROWS` and `KEYS`)."""

WARPGROUP_ROWS = WARPS * 16
"""The rows a warpgroup's product takes at least (PTX ISA: wgmma's and tcgen05's M of 64, four warps of 16
rows), and the rows four warps' mma.sync products tile (sixteen a warp)."""

MBARRIER_BYTES = 8
"""An mbarrier object's bytes in shared memory (PTX ISA: a 64-bit opaque object)."""


@dataclasses.dataclass(frozen=True)
class _Staged:
    """How Triton stages a launch's products on a target, matching compiled shared-memory allocations across
    sm80-sm120 GPUs: a product of 16-bit operands of
    `WARPGROUP_ROWS` rows at least on warpgroup MMA where the target issues it (`warpgroup`: Hopper's wgmma,
    Blackwell's tcgen05, `tensor_memory`), each stream's tiles loaded by TMA a buffer every stage; else on
    mma.sync, loaded by cp.async a buffer every stage but the one in use; fp32 operands on mma.sync's tf32
    form (`fp32`)."""

    warpgroup: bool
    tensor_memory: bool
    fp32: bool

    @classmethod
    def of(cls, target: targets.GpuTarget, dtype, rows: int) -> "_Staged":
        issuer = (target.architecture.issuers or ("",))[0]
        fp32 = jnp.dtype(dtype).itemsize == 4
        warpgroup = not fp32 and rows >= WARPGROUP_ROWS and issuer in ("wgmma", "tcgen05")
        return cls(warpgroup, warpgroup and issuer == "tcgen05", fp32)

    def buffers(self, stages: int) -> int:
        """The tiles a stream of `stages` holds in shared memory."""
        return stages if self.warpgroup else stages - 1

    def barrier_bytes(self, products: int) -> int:
        """The bytes of the barriers a program's `products` wait on: tcgen05's two a product."""
        return 2 * MBARRIER_BYTES * products if self.tensor_memory else 0


@dataclasses.dataclass(frozen=True)
class Staging:
    """A launch's shared memory as its model counts it: its `bytes`, equal to what Triton allocates where
    `whole` is False, and where True at or above it, some tile of it counted whole that Triton's allocator
    overlaps with others by their liveness."""

    bytes: int
    whole: bool = False


def _eligible(ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
    """Whether a launch runs on `target`: a CUDA GPU, one dtype of `DTYPES` on the queries, keys and
    values, and bf16 only from `generation.BF16_GPU` on, where Triton compiles its products."""
    query, key, value = (ba.arguments[name] for name in ("query", "key", "value"))
    capability = targets.capability(target.generation)
    return (capability is not None and query.dtype == key.dtype == value.dtype and query.dtype in DTYPES
            and (query.dtype != jnp.bfloat16 or 10 * capability[0] + capability[1] >= generation.BF16_GPU))


def refused(spans: KeySpans, hooks: Hooks | None = None) -> Refusal | None:
    """Why this mainloop takes no call over `spans` under `hooks`, or None: probability dropout
    (`Hooks.drop`), which the plain-JAX mainloop handles instead; and a quantized call's rounding
    (`Hooks.rounds`). A call's runs, several key intervals a query (`KeySpans`), walk their block map's
    envelope with each entry masked by its runs (`within`), holding the rows' runs as a block's whole
    (`_run_spec`)."""
    del spans
    if hooks is not None and hooks.drop is not None:
        return Refusal('dropout', "the Pallas-Triton mainloop takes no probability dropout (the route runs a "
                       "dropping call on the reference path)")
    if hooks is not None and hooks.rounds is not None:
        return Refusal('rounds', "the Pallas-Triton mainloop walks no maximum before its weights, so rounds "
                       "none (`Hooks.rounds`); the Mosaic and plain-JAX mainloops do")
    return None


def unfitted(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
             *, scale: float | None = None, natural: bool = NATURAL, residuals: bool | Kept = False,
             certified: bool = False, out_dtype=None) -> Refusal | None:
    """Why no config of `forward`'s launch, bound as it binds this call (`_forward_call`), fits the GPU: its
    own fitting (`Template.fits`: its padding, the configs dividing it, the registers they hold and the
    shared memory they stage), and where `certified` (the route's selected mainloop alone,
    `attention_route._mainloop`) every config it derives, of its common op or the scaled one the call can
    launch (`_fwd`), spilling as the GPU's assembler builds it (`_holding`), or None. The route then takes
    another mainloop rather than a launch that cannot run; the backward's own launches hold the same tiles'
    operands."""
    op, args, _ = _forward_call(query, key, value, spans, hooks, scale=scale, natural=natural,
                                out_dtype=out_dtype)
    # A scaled op before the common op whose walk launches it (`_fwd`'s `rare`), whatever order
    # `launched_ops` lists them in: certifying the common op traces the scaled op's call, which would raise
    # Exhausted where every config of it spilled before its own refusal was read.
    ops = sorted(op.launched_ops(value.dtype), key=lambda each: not each.scaled)
    for each in ops if certified else (op,):
        refused = _holding(each, each.bind(*args, residuals=_kept(residuals), interpret=False), "forward",
                           certified=certified)
        if refused is not None:
            return refused
    return None


def _holding(op: Template, ba: tokamax.BoundArguments, launch: str, *, certified: bool) -> Refusal | None:
    """Why `op` runs no call of `ba` on the GPU in effect: no config its model fits, or where `certified`
    every config it derives spilling as the GPU's assembler builds it alone (`tuning`'s `_certified`: each
    refused, the next derived, to `LEAST` over four warps and eight), or None; a call it does not run at all
    (`_eligible`: its operands of one dtype among them, a banded call's mixed ones the plain-JAX mainloop's,
    whose backward would narrow the wider one) refused first."""
    target = generation.gpu_target()
    if not _eligible(ba, target):
        return Refusal('dtype', f"the Triton mainloop's {launch} takes queries, keys and values of one dtype "
                       "of its own on a GPU that compiles it")
    if not op.fits(ba, target):
        return Refusal('resources', f"no config of the Triton mainloop's {launch} fits the GPU's block and "
                       "registers")
    # The launch's certified answer (`Template.holds`: its call's own taking, none where every config spills),
    # the one decision its call reads back.
    if certified and not op.holds(ba):
        return Refusal('resources', f"every config of the Triton mainloop's {launch} spills as "
                       f"{target.generation}'s assembler builds it")
    return None


def _tile_param(ref, kind: Kind, head, *, rows: pl.Slice | None = None, keys: pl.Slice | None = None,
                origins=None):
    """A hook parameter's values for a tile, as `kind` lays them out (`_param_spec`): the head's scalar, the
    tile's entries over `keys` (forward/dQ) or `rows` (dK/dV), a singleton along an axis it does not vary on
    (`scored`), or its output rows; a band's at `keys`'s column from `origins`, zeros past its band."""
    if kind is Kind.HEAD:
        return ref[head]
    if kind is Kind.OUTPUT and rows is not None:
        raise ValueError("an output hook's parameter has no score tile")
    if kind is Kind.BAND:
        assert keys is not None and origins is not None, "a band's tile is read at its keys by its origins"
        row_slice = slice(None) if rows is None else rows
        origin = origins[0] if rows is None else origins[rows.start]
        column, inside = band.band_column(origin, keys.start, keys.size, ref.shape[-1])
        return jnp.where(inside, ref[row_slice, pl.ds(column, keys.size)], 0.0)
    held = tuple(axis for axis in kind if axis not in ("batch", "heads"))
    sliced = {"queries": rows} if rows is not None else ({} if keys is None else {"keys": keys})
    tile = ref[axes.placed(held, sliced)]
    return tile if kind is Kind.OUTPUT else scored(tile, kind)


def _tile_params(refs, kinds: tuple[Kind, ...], head, keys: pl.Slice, *, rows: pl.Slice | None = None,
                 pairs: dict[int, int] | None = None) -> list:
    """Each score hook parameter's values for a tile (`_tile_param`), a band's read by its origins, the side
    after it (`band_origins_of`)."""
    pairs = band_origins_of(kinds) if pairs is None else pairs
    return [_tile_param(ref, kind, head, rows=rows, keys=keys,
                        origins=refs[pairs[index]] if index in pairs else None)
            for index, (ref, kind) in enumerate(zip(refs, kinds, strict=True))]


def _forward_kernel(*refs, spec: algebra.Forward, score_kinds: tuple[Kind, ...],
                    output_kinds: tuple[Kind, ...], initial: bool, residuals: Kept, output_mod, block_k: int,
                    interpret: bool, maxima: bool):
    """The forward's Triton mainloop: one program a query block and head walks the key tiles its form
    gives it (every tile, the causal diagonal's, or the spans' block map), issuing the tile's two
    products and calling the algebra between them (`attention_algebra`), its rows' sums scaled where its
    spec is (`algebra.SCALED_WALK`, the scaled op's, `TritonForward.scaled`); with `maxima` it also writes
    each row's running maximum, which the fold's guard over whole launches reads
    (`algebra.walked_launches`)."""
    refs = list(refs)
    spans = bounds = ids = None
    if spec.form == "spans":
        # Only spans read their block map's bounds and their queries' intervals.
        bounds_ref = refs.pop(0)
        bounds = bounds_ref[0], bounds_ref[1]
        spans = _intervals(refs.pop(0), refs.pop(0))
    if spec.ids:
        # The queries' ids, and the keys' ref a tile reads its own from.
        ids = refs.pop(0)[...], refs.pop(0)
    query_ref, key_ref, value_ref = refs.pop(0), refs.pop(0), refs.pop(0)
    score_refs = [refs.pop(0) for _ in score_kinds]
    output_refs = [refs.pop(0) for _ in output_kinds]
    initial_refs = [refs.pop(0) for _ in range(3 if initial else 0)]
    out_ref, *residual_refs = refs
    # A plain launch's rows' running maxima follow its outputs.
    maxima_ref = residual_refs.pop() if maxima else None
    block_q = query_ref.shape[0]
    head = pl.program_id(2)
    first_query = pl.program_id(0) * block_q
    lo, hi = bounds if bounds is not None else key_tiles(spec.form, first_query, block_q, block_k, spec.keys)
    query = query_ref[...]
    q_pos = first_query + jnp.arange(block_q)[:, None]

    def keys_at(form: algebra.Forward, index) -> algebra.Keys:
        # A key tile's logits in `form` (the call's, or the fold's rewalk's); its values load where the step
        # calls for them, after the softmax, where jax's mha loads them.
        tile = pl.ds(index * block_k, block_k)
        coords = algebra.Coords(q_pos, index * block_k + jnp.arange(block_k)[None, :],
                                spans,
                                None if ids is None else (ids[0], ids[1][tile]))
        params = tuple(_tile_params(score_refs, score_kinds, head, tile))
        logits = algebra.modify(form, kernel_dot(query, key_ref[tile, :].T, interpret), coords, params)
        values = algebra.Operand((block_k, value_ref.shape[-1]), value_ref.dtype, lambda: value_ref[tile, :])
        return algebra.Keys(coords, logits, values, functools.partial(kernel_dot, interpret=interpret))

    def rows(keys):
        # Each row's value row at its key (the anchor's).
        return value_ref[keys, :]

    resumed = (initial_refs[0][...], initial_refs[1][...], initial_refs[2][...]) if initial else None
    training = residuals is Kept.SPLIT
    output_params = tuple(_tile_param(ref, kind, head)
                          for ref, kind in zip(output_refs, output_kinds, strict=True))
    walked = program.walk(spec, lo, hi, functools.partial(keys_at, spec), rows, resumed, block_q,
                          value_ref.shape[-1], training=training)
    if maxima_ref is not None:
        maxima_ref[...] = (walked if isinstance(walked, algebra.Partial) else walked[0]).m
    out, m, denominator, *kept = program.finished(spec, walked, rows=rows, resumed=resumed,
                                                  training=training, output_mod=output_mod,
                                                  output_params=output_params)
    out_ref[...] = out.astype(out_ref.dtype)
    if residuals is not Kept.NONE:
        residual_refs[0][...] = m
        residual_refs[1][...] = denominator
    for ref, part in zip(residual_refs[2:7], kept, strict=True):
        ref[...] = part


@dataclasses.dataclass(frozen=True)
class TritonForward(AttentionLaunch, Template[Tiles]):
    """The template's forward in Pallas Triton over padded operands (`forward` pads them): queries
    `[B, Qp, H, Dp]` over keys `[B, Kp, Hk, Dp]` and values `[B, Kp, Hk, Dvp]`, each query's keys
    `start` to `end` `[B, Qp]` and, with documents, its id `[B, Qp]` against the keys' `[B, Kp]`; the
    score and output hooks' parameters (`score_params`, `output_params`, laid out by `score_kinds` and
    `output_kinds`) and the softmax's initial state. Returns the output `[B, Qp, H, Dvp]` and, with
    `residuals`, each query's running maximum and denominator `[B, H, Qp]`, fp32, and the first key
    holding the keys' maximum `[B, H, Qp]` int32, the backward's anchor (`algebra.Argmax`). `natural`
    keeps the logits natural (`algebra.Forward.base2`)."""

    HOOKS = ("score_mod", "output_mod")
    name = "triton"
    config_cls = Tiles
    score_mod: Callable | None = None
    output_mod: Callable | None = None
    form: str = "spans"
    keys: int | None = None
    score_kinds: tuple[Kind, ...] = ()
    output_kinds: tuple[Kind, ...] = ()
    score_dtypes: tuple[str, ...] = ()
    output_dtypes: tuple[str, ...] = ()
    output_width: int = TRACED_TILE
    scale: float = 1.0
    natural: bool = NATURAL
    scaled: bool = False
    """Whether its kernel walks scaled (`algebra.SCALED_WALK`): the op a call some row of which can be scaled
    launches in its common op's place (`_fwd`, `algebra.may_scale`), its own tiles derived from its own
    registers and shared memory (`registers`, `staged_bytes`)."""
    largest: DTypeLike | None = None
    """The dtype whose largest its output is within, held there (`algebra.largest_of`, derived where the
    call's hooks are known, `_forward_call`); None where its output may pass it."""
    excluded: bool = True
    """Whether its spans exclude a row of no mass, which then reads zero, else NaN (`KeySpans.excluded`)."""
    out_dtype: str | None = None
    """Its output's dtype, the query's where None."""

    def launched_ops(self, dtype) -> tuple["TritonForward", ...]:
        """The ops a call of values `dtype` launches (`_fwd`): this op, and where it walks unscaled and the
        values can pass fp32's largest (`algebra.headroom`), the scaled op a call some row of which can be
        scaled launches in its place (`algebra.may_scale`), its own tiles (`scaled`)."""
        if self.scaled or not algebra.headroom(dtype):
            return (self,)
        return self, dataclasses.replace(self, scaled=True)

    def _fwd(self, query, key, value, start, end, query_ids, key_ids, score_params, output_params, m0, total0,
             acc0, *, residuals: bool | Kept, interpret: bool, config: Tiles, return_residuals: bool = False):
        residuals = _kept(residuals)
        arguments = (query, key, value, start, end, query_ids, key_ids, score_params, output_params, m0,
                     total0, acc0)
        walk = functools.partial(self._walk, *arguments, residuals=residuals, interpret=interpret,
                                 config=config)
        ops = self.launched_ops(value.dtype)
        if len(ops) == 1:
            return walk(scaled=self.scaled), None
        # A call some row of which can be scaled (`algebra.may_scale`) launches the scaled op's kernel (its
        # own tiles, `scaled`), every other call, every ordinary input's, this op's unscaled one, bit for bit
        # the scaled walk's there.
        scaled_op = ops[1]

        def rare():
            # A pin of this op's where the scaled op can take it, else its own tiles
            # (`tuning.pinned_where_taken`): its registers and shared memory are not the common op's.
            with tuning.pinned_where_taken(scaled_op, scaled_op.bind(*arguments, residuals=residuals,
                                                                     interpret=interpret)) as taken:
                return taken(*arguments, residuals=residuals, interpret=interpret)

        return jax.lax.cond(algebra.may_scale(value, keys_axis=1, initial=acc0), rare,
                            functools.partial(walk, scaled=False)), None

    def _walk(self, query, key, value, start, end, query_ids, key_ids, score_params, output_params, m0,
              total0, acc0, *, residuals: Kept, interpret: bool, config: Tiles, scaled: bool):
        """The call's launch at `config`, its walk `scaled` where its values can pass fp32's largest."""
        from jax.experimental.pallas import triton as plgpu

        # The query taken by its scale's power of two before its products (`prescale`).
        query, scale, power = prescaled(query, self.scale)
        batch, queries, heads, width, keys, value_width, group = _geometry(query, key, value)
        block_q, block_k = config.block_q, config.block_k
        ids = query_ids is not None
        initial = m0 is not None
        per_query = pl.BlockSpec((None, block_q), lambda i, b, h: (b, i))
        whole_keys = pl.BlockSpec((None, keys), lambda i, b, h: (b, 0))
        in_specs, arrays = [], []
        if self.form == "spans":
            # Only spans read their bounds, which the block map gives each query block.
            blocks = block_map(KeySpans(start, end, query_ids, key_ids, keys), block_q, block_k)
            bounds = jnp.stack([blocks.lo, blocks.hi, blocks.full_lo, blocks.full_hi],
                               axis=-1).astype(jnp.int32)
            bounded = per_query if start.ndim == 2 else _run_spec(per_query, start.shape[2])
            in_specs += [pl.BlockSpec((None, None, 4), lambda i, b, h: (b, i, 0)), bounded, bounded]
            arrays += [bounds, start, end]
        if ids:
            in_specs += [per_query, whole_keys]
            arrays += [query_ids, key_ids]
        in_specs += [pl.BlockSpec((None, block_q, None, width), lambda i, b, h: (b, i, h, 0)),
                     pl.BlockSpec((None, keys, None, width), lambda i, b, h: (b, 0, h // group, 0)),
                     pl.BlockSpec((None, keys, None, value_width), lambda i, b, h: (b, 0, h // group, 0))]
        arrays += [query, key, value]
        for param, kind in [*zip(score_params, self.score_kinds, strict=True),
                            *zip(output_params, self.output_kinds, strict=True)]:
            in_specs.append(_param_spec(kind, param, block_q, keys))
            arrays.append(param)
        per_row = pl.BlockSpec((None, None, block_q), lambda i, b, h: (b, h, i))
        per_value = pl.BlockSpec((None, None, block_q, value_width), lambda i, b, h: (b, h, i, 0))
        if initial:
            in_specs += [per_row, per_row, per_value]
            arrays += [m0, total0, acc0]
        # Its outputs as its query's and value's axes (`outputs.Output`).
        rows, positions, heads_of = (outputs.axis(query, index) for index in range(3))
        columns = outputs.axis(value, -1)
        stored = query.dtype if self.out_dtype is None else jnp.dtype(self.out_dtype)
        out_shape = [outputs.output(stored, rows, positions, heads_of, columns)]
        out_specs = [pl.BlockSpec((None, block_q, None, value_width), lambda i, b, h: (b, i, h, 0))]
        if residuals is not Kept.NONE:
            out_shape += [outputs.output(jnp.float32, rows, heads_of, positions)] * 2
            out_specs += [per_row, per_row]
        if residuals is Kept.SPLIT:
            out_shape += [outputs.output(jnp.int32, rows, heads_of, positions),
                          outputs.output(jnp.float32, rows, heads_of, positions, columns),
                          *[outputs.output(jnp.float32, rows, heads_of, positions)] * 3]
            out_specs += [per_row, per_value, per_row, per_row, per_row]
        # A call's own key count, none included; an op built without one counts its launch's keys. A scaled
        # walk scales its rows' sums where they can pass fp32's largest (`algebra.Forward.headroom`,
        # `algebra.SCALED_WALK`).
        headroom = scaled and algebra.headroom(value.dtype)
        spec = algebra.Forward(self.form, keys if self.keys is None else self.keys, ids, scale,
                               self.score_mod, self.natural, headroom, initial,
                               compensated=algebra.compensates(value.dtype), prescale=power,
                               largest=self.largest, narrowed=algebra.narrowed_of(stored),
                               excluded=self.excluded)
        kernel = functools.partial(
            _forward_kernel, score_kinds=self.score_kinds, output_kinds=self.output_kinds, initial=initial,
            residuals=residuals, output_mod=self.output_mod, block_k=block_k, interpret=interpret)
        launch = functools.partial(
            launches.pallas_call, grid=(queries // block_q, batch, heads), interpret=interpret,
            compiler_params=plgpu.CompilerParams(num_warps=config.warps, num_stages=config.stages))
        rowed = outputs.output(jnp.float32, rows, heads_of, positions)
        def named(form: algebra.Forward) -> str:
            # Each form's launch named apart, as the Mosaic mainloop's are: the fold's natural rewalk
            # (`algebra.unfolded`) beside the call's own form, and a scaled walk beside its unscaled form
            # (`scaled`), so no two bodies share a name (`lowered.kernel_bodies`).
            rewalk = form.natural and not spec.natural
            return f"attention_forward{'_natural' if rewalk else ''}{'_scaled' if form.headroom else ''}"

        def launched(form: algebra.Forward, live: jax.Array | None, into=None):
            # The call in `form` (`algebra.walked_launches`' launch): its outputs and its rows' running
            # maxima, which the fold's guard reads.
            del live, into
            *out, maxima = launch(functools.partial(kernel, spec=form, maxima=True), in_specs=in_specs,
                                  out_specs=[*out_specs, per_row], out_shape=[*out_shape, rowed],
                                  name=named(form))(*arrays)
            return tuple(out), maxima, None

        if spec.reaches:
            def select(mask: jax.Array, natural: tuple, folded: tuple) -> tuple:
                return (algebra.select_row(mask, natural[0], folded[0], (0, 2, 1)),
                        *(algebra.select_row(mask, n, f, (0, 1, 2))
                          for n, f in zip(natural[1:], folded[1:], strict=True)))

            out = algebra.walked_launches(spec, launched, select=select)
        else:
            out = launch(functools.partial(kernel, spec=spec, maxima=False), in_specs=in_specs,
                         out_specs=out_specs, out_shape=out_shape, name=named(spec))(*arrays)
        return tuple(out) if residuals is not Kept.NONE else out[0]


    def certified_walk(self, ba: tokamax.BoundArguments, config
                       ) -> Callable[[tuple, dict], jax.Array | tuple[jax.Array, ...]] | None:
        """Its common op's walk alone at a call launching both, never `rare()`'s scaled op traced inside the
        common op's certification; none for a call of one op."""
        if len(self.launched_ops(ba.arguments["value"].dtype)) == 1 or not isinstance(config, Tiles):
            return None

        def walk_only(args: tuple, kwargs: dict):
            walk_kwargs = {k: v for k, v in kwargs.items()
                           if k not in ("residuals", "interpret", "return_residuals")}
            return self._walk(*args, **walk_kwargs, residuals=_kept(kwargs.get("residuals")),
                              interpret=False, config=config, scaled=self.scaled)

        return walk_only

    def derived(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> Tiles | None:
        """Its tile from the facts (`_derived`): its queries held, its keys walked."""
        return _derived(self, ba, target, lambda rows, walk, warps: Tiles(rows, walk, warps, STAGES),
                        held=ba.arguments["query"].shape[1], walked=ba.arguments["key"].shape[1])
    def staged_bytes(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget) -> int:
        return self.staging(ba, config, target).bytes

    def staging(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget) -> Staging:
        """The shared memory Triton gives a program, as its compiles allocate it (`_Staged`): the key and
        value tiles a stream buffers (an fp32 call's keys every stage, its tf32 products reading them where
        they land), the query tile, and the weights' tile where it reaches the second product through shared
        memory: an fp32 call's, and on mma.sync where Triton gives the two chained products their warps
        along the values (the values' product's, converted first, along its longer side: fewer query rows
        than value columns), the weights otherwise staying in registers; tcgen05's barriers. A training
        walk converts its anchor's value row `[bq, Dv]` through shared memory, Triton's tile of it at most
        four warps' rows (warpgroup MMA's at most 64 columns; tcgen05 stages a query tile a buffered stage
        and a row's word). Each equal to the bytes Triton asked on every launch compiled but one form: a
        training walk on mma.sync with fewer query rows than value columns, whose row's tile Triton
        allocates in part, counted whole. Counted whole too, where Triton's allocator overlaps them with
        other buffers by their liveness (a conservative upper bound): a scaled walk's small
        weights' parts and its weights at the scale fp32, a per-key and a per-tile score parameter's tile
        on its way to the logits' layout. tcgen05 stages a head's and a query's parameters, a word a row."""
        query, value = ba.arguments["query"], ba.arguments["value"]
        size = jnp.dtype(query.dtype).itemsize
        width, value_width = query.shape[-1], value.shape[-1]
        rows, keys, stages = config.block_q, config.block_k, config.stages
        staged = _Staged.of(target, query.dtype, rows)
        held = staged.buffers(stages)
        elements = (stages if staged.fp32 else held) * keys * width + held * keys * value_width + rows * width
        if staged.fp32 or (not staged.warpgroup and rows < value_width):
            elements += rows * keys
        extra, whole = staged.barrier_bytes(2), False
        if _kept(ba.arguments.get("residuals")) is Kept.SPLIT and not staged.fp32:
            if staged.tensor_memory:
                elements += (stages - 1) * rows * width
                extra += rows * 4
            elif staged.warpgroup:
                elements += WARPGROUP_ROWS * min(value_width, WARPGROUP_ROWS)
            else:
                elements += min(rows, WARPGROUP_ROWS) * value_width
                whole = rows < value_width
        if self._scaled(ba):
            small_parts = len(jax.eval_shape(lambda small: algebra.small_parts(small, value.dtype),
                                             jax.ShapeDtypeStruct((8, 8), jnp.float32)))
            extra += (small_parts * size + 4) * rows * keys
            whole = True
        for kind in self.score_kinds:
            extra += _param_staged(kind, rows, keys, stages, tensor_memory=staged.tensor_memory)
            whole |= kind in (Kind.KEY, *TILED)
        return Staging(elements * size + extra, whole)

    def registers(self, ba: tokamax.BoundArguments, config: Tiles) -> int:
        """Live fp32 words a thread holds across the walk: weighted values `[block_q, Dv]` (doubled when
        compensated), materialized `weights @ V` product (tripled when fp32 `blocked(block_k)` runs
        `_compensated_blocks`), logits and weights `[block_q, block_k]`, resident query `[block_q, D]`,
        streamed fp32 key/value tiles, plus split-sum and scaled-walk live tiles."""
        rows, keys = config.block_q, config.block_k
        query, value = ba.arguments["query"], ba.arguments["value"]
        width, value_width = query.shape[-1], value.shape[-1]
        size = jnp.dtype(query.dtype).itemsize
        fp32 = size == 4
        sums = 2 if algebra.compensates(value.dtype) else 1
        product = 3 if fp32 and blocked(keys) else 1
        words = (sums + product) * rows * value_width + 2 * rows * keys + (rows * width * size) // 4
        if fp32:
            words += keys * (width + value_width)
        if _kept(ba.arguments.get("residuals")) is Kept.SPLIT:
            words += rows * value_width
        if self._scaled(ba):
            words += rows * keys + (3 if fp32 else 1) * rows * value_width
        return words // (32 * config.warps)

    def _scaled(self, ba: tokamax.BoundArguments) -> bool:
        """Whether its kernel walks scaled (`scaled`, values that can pass fp32's largest), which its
        resources price."""
        return self.scaled and algebra.headroom(ba.arguments["value"].dtype)

    def eligible(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        return _eligible(ba, target)


def _param_staged(kind: Kind, rows: int, keys: int, stages: int, *, tensor_memory: bool,
                  summed: bool = False) -> int:
    """The shared memory a score parameter of `kind` takes in a program of `rows` by `keys` streamed at
    `stages`, its fp32 words (`TritonForward.staging`): a per-key one its keys' vector and a per-tile one its
    tile, each on its way to the logits' layout, counted whole; where its gradient is `summed` in the
    program (dK/dV's), a key's its tile and a tile's two, its gradient's beside it. On tcgen05
    (`tensor_memory`) a head's word and a query's rows' each buffered stage (a dK/dV program streams its
    queries' with its rows, `_dkv_staging`)."""
    if kind is Kind.KEY:
        return 4 * (rows * keys if summed else keys)
    if kind in TILED:
        return 4 * rows * keys * (2 if summed else 1)
    if tensor_memory and kind is Kind.HEAD:
        return 4 * (stages - 1)
    if tensor_memory and kind is Kind.QUERY and not summed:
        return 4 * rows * (stages - 1)
    return 0


def _kept(residuals: bool | Kept | None) -> Kept:
    """What a forward keeps (`Kept`): True the training walk's split sums, False or None nothing."""
    return residuals if isinstance(residuals, Kept) else (Kept.SPLIT if residuals else Kept.NONE)


def _derived[T: (Tiles, BackwardTiles)](launch: Template[T], ba: tokamax.BoundArguments,
                                       target: targets.GpuTarget, tiles: Callable[[int, int, int], T], *,
                                       held: int, walked: int) -> T | None:
    """A launch's tile from the facts (design §7, as the Mosaic mainloop's
    `attention_mosaic_derivation._derived`), no space ranked: the tile a program holds whole (a forward's
    queries, a backward's keys, the dK/dV launch's accumulated rows) `BLOCK`, four warps of `ROWS` each,
    FlashAttention 2's 128 a program, and the tile it walks the largest of `EXTENTS` whose program holds
    (`legal`: the block's shared memory and a thread's registers), stepping down the held tile only where no
    walked one does; each dividing the call's padded extent it lies along (`held`, `walked`; a longer tile
    holds padding alone). `tiles(held, walked, warps)` builds the config. Where products issue on the FMA
    pipes rather than tensor cores (an fp32 call's IEEE products, `kernel_dot`), prefer the largest tile
    allowing at least two resident programs per multiprocessor (`_resident`) to hide latency; tensor-core
    launches keep the largest legal tile. A launch where every four-warp tile down to `LEAST` spills falls
    back to eight warps; returns None if neither holds."""
    fp32 = _Staged.of(target, ba.arguments["query"].dtype, held).fp32
    for warps in (WARPS, 2 * WARPS):
        legal = [config for rows in (extent for extent in EXTENTS if held % extent == 0)
                 for config in (tiles(rows, walk, warps) for walk in EXTENTS if walked % walk == 0)
                 if launch.takes(ba, config, target)]
        if legal:
            return (next((c for c in legal if _resident(launch, ba, c, target) >= 2), legal[0])
                    if fp32 else legal[0])
    return None


def _resident[T: (Tiles, BackwardTiles)](launch: Template[T], ba: tokamax.BoundArguments, config: T,
                                        target: targets.GpuTarget) -> int:
    """The programs of a launch at `config` a multiprocessor holds at once: its threads' registers
    (`registers`, at the allocator's step) and warps within its register file, as many as it
    holds blocks, and its shared memory (`staged_bytes`) within the multiprocessor's, each program's
    reservation its own (`resources.shared_programs`)."""
    held = target.multiprocessor
    step = held.register_step
    warps = config.warps if isinstance(config, Tiles) else max(config.dq_warps, config.dkv_warps)
    allocated = axes.whole(launch.registers(ba, config) or step, step) * warps * held.warp_threads
    most = min(held.registers // allocated, held.resident_blocks)
    return resources.shared_programs(most, launch.staged_bytes(ba, config, target),
                                     targets.shared_budget(target))


def _param_spec(kind: Kind, param: jax.Array, queries: int, keys: int, *,
                walked: str = "queries") -> pl.BlockSpec:
    """How a program reads a hook parameter of `kind` (`Kind`), stepping along `walked` ('queries' for
    forward/dQ, 'keys' for dK/dV): a head's scalar from the whole `[H]`, else its batch row's and head's
    block (`_block_of`) of `queries` by `keys` and full width/band."""
    if walked == "keys" and kind is Kind.OUTPUT:
        raise ValueError("an output hook's parameter has no score tile")
    if kind is Kind.HEAD:
        return pl.BlockSpec(param.shape, lambda i, b, h: (0,))
    extents = {"batch": None, "heads": None, "queries": queries, "keys": keys, "width": param.shape[-1],
               "band": param.shape[-1]}
    return pl.BlockSpec(axes.named(kind, extents),
                        lambda i, b, h: _block_of(kind, param, b, h, **{walked: i}))


def _block_of(kind: Kind, param: jax.Array, row, head, **walked) -> tuple:
    """The block a program of batch row `row` and query head `head` reads of a parameter of `kind`, at its
    `walked` axes' blocks and every other's first: a query's, key's or tile's `[B or 1, H or 1, ...]` at the
    row and head it shares where it holds one for every row or head (`shared_place`: T5's `[1, H, Q, K]`
    table read by every row, never broadcast), an output's at its own."""
    if kind in (Kind.QUERY, Kind.KEY, Kind.TILE, Kind.BAND):
        row, head = shared_place(param.shape, row, head)
    return axes.placed(kind, {"batch": row, "heads": head, **walked}, 0)


@overload
def forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
            *, scale: float | None = None, residuals: Literal[False] = False, natural: bool = NATURAL,
            interpret: bool = False, out_dtype=None) -> jax.Array:
    ...


@overload
def forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
            *, scale: float | None = None, residuals: Literal[True] | Kept, natural: bool = NATURAL,
            interpret: bool = False, out_dtype=None
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, Split]:
    ...


def forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
            *, scale: float | None = None, residuals: bool | Kept = False, natural: bool = NATURAL,
            interpret: bool = False, out_dtype=None):
    """The template's forward (`TritonForward`) on `query` `[B, Q, H, D]` over `key` and `value`
    `[B, K, Hk, D]` and `[B, K, Hk, Dv]` and the keys `spans` leaves each query: as
    `dew.nn.kernels.templates.attention.reference` computes it, with `residuals` its running maxima and
    denominators `[B, H, Q]` too, and each query's anchor key `[B, H, Q]` int32 (`backward` reads them
    all): `True` or `Kept.SPLIT` the training walk's anchor and split sums, `Kept.OUTPUT` the plain walk's
    output in their place (`output_split`, `takes_output_residuals`: no anchor key, as the Mosaic training
    forward keeps where the call takes it). The operands pad to whole blocks of the largest tile and to
    power-of-two head widths (`padded_call`). `natural` keeps the logits natural (`algebra.Forward.base2`).
    `interpret` runs it on the CPU. Its output in `out_dtype`, the query's where None. A call over runs or
    under dropout is refused (`refused`)."""
    if reason := refused(spans, hooks):
        raise NotImplementedError(reason)
    # The prologues taken as XLA's program before the launch (`prologues_taken`).
    query, key, hooks = prologues_taken(query, key, hooks)
    op, args, queries = _forward_call(query, key, value, spans, hooks, scale=scale, natural=natural,
                                      out_dtype=out_dtype)
    value_width = value.shape[-1]
    kept = _kept(residuals)
    out = op(*args, residuals=kept, interpret=interpret)
    if kept is Kept.NONE:
        return out[:, :queries, :, :value_width]
    if kept is Kept.OUTPUT:
        out, peak, total = out
        out, peak, total = out[:, :queries, :, :value_width], peak[:, :, :queries], total[:, :, :queries]
        return out, peak, total, jnp.full(peak.shape, -1, jnp.int32), output_split(out)
    out, peak, total, anchors, others, own, others_total, shift = out
    return (out[:, :queries, :, :value_width], peak[:, :, :queries], total[:, :, :queries],
            anchors[:, :, :queries],
            Split(others[:, :, :queries, :value_width], own[:, :, :queries], others_total[:, :, :queries],
                  shift[:, :, :queries]))


def _forward_call(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None,
                  *, scale: float | None, natural: bool, out_dtype=None) -> tuple[TritonForward, tuple, int]:
    """`forward`'s launch, its padded operands (`padded_call`) and the call's queries before padding."""
    hooks = Hooks() if hooks is None else hooks
    call = padded_call(query, key, value, spans, hooks, BLOCK)
    initial = walked_initial(hooks.initial)
    m0 = total0 = acc0 = None
    if initial is not None:
        m0, total0 = call.rows(initial.m, algebra.LEAST), call.rows(initial.total)
        acc0 = jnp.pad(call.rows(initial.acc),
                       ((0, 0),) * 3 + ((0, call.value.shape[-1] - value.shape[-1]),))
    op = TritonForward(score_mod=hooks.score.fn, output_mod=hooks.output.fn,
                       score_kinds=kinds_of(hooks.score.sides),
                       output_kinds=kinds_of(hooks.output.sides),
                       score_dtypes=tuple(kept_dtype(param.value.dtype) for param in hooks.score.sides),
                       output_dtypes=tuple(kept_dtype(param.value.dtype) for param in hooks.output.sides),
                       output_width=call.value.shape[-1],
                       scale=query.shape[3] ** -0.5 if scale is None else scale, form=spans.form,
                       keys=spans.keys, natural=natural,
                       largest=algebra.largest_of(value.dtype, hooks), excluded=spans.excluded,
                       out_dtype=None if out_dtype is None else jnp.dtype(out_dtype).name)
    return op, (call.query, call.key, call.value, call.start, call.end, call.query_ids, call.key_ids,
                call.score_params, call.output_params, m0, total0, acc0), call.queries


def _issued(a: jax.Array, b: jax.Array, *, interpret: bool, accurate: bool = False) -> jax.Array:
    """A product the backward's derived forms issue (`Derived.step`'s `product`) as a tensor-core dot takes
    it, `a @ b` summed in fp32: a float32 left operand (the forms' weights and cotangents) against a 16-bit
    one narrowed by its parts, each scaled into the other's range and taken back after its product
    (`algebra.cotangent_product`: a cotangent past a 16-bit dtype's largest stays finite), as the hand steps
    narrowed theirs, the `accurate` form's in its three parts (one bf16 part loses resolution on dK's
    cotangents); a dQ walk's accurate form issues its parts itself (`attention_program.accurate_sums`), each
    of the other's dtype already."""
    def dot(x: jax.Array, y: jax.Array) -> jax.Array:
        if not interpret:
            return kernel_dot(x, y, interpret=False)
        # The CPU runs no 16-bit product into fp32 of a transposed tile (XLA's DotThunk, as the forms' rows
        # walk forms them): its operands taken to fp32, where 16-bit products are exact, summed in fp32.
        return interpreted_dot(x.astype(jnp.float32), y.astype(jnp.float32))
    if jnp.dtype(a.dtype).itemsize > jnp.dtype(b.dtype).itemsize:
        return algebra.cotangent_product(a, b, dot, accurate=accurate)
    return dot(a, b.astype(a.dtype))


def _dq_kernel(bounds_ref, start_ref, end_ref, *refs, ids: bool, score_kinds: tuple[Kind, ...], score_mod,
               scale: float, prescale: float, grad_scale: float, how: algebra.Recompute, block_k: int,
               split: bool, accurate: bool, interpret: bool):
    refs = list(refs)
    id_refs = [refs.pop(0), refs.pop(0)] if ids else []
    (query_ref, key_ref, value_ref, dout_ref, peak_ref, total_ref, initial_ref, maximum_ref, index_ref,
     anchor_value_ref, shift_ref) = (refs.pop(0) for _ in range(11))
    # The forward's split sums and denominator, where it gives them (`gradient.split_delta`).
    split_refs = [refs.pop(0) for _ in range(4 if split else 0)]
    score_refs = [refs.pop(0) for _ in score_kinds]
    (dq_ref, delta_ref, anchor_ref, peak_out_ref, total_out_ref, mass_ref, lost_ref, index_out_ref,
     *outputs) = refs
    grad_refs = {place: outputs.pop(0) for place, kind in enumerate(score_kinds) if kind in DQ_GRADS}
    block_q = query_ref.shape[0]
    head = pl.program_id(2)
    q_pos = pl.program_id(0) * block_q + jnp.arange(block_q)[:, None]
    # The logits from the query taken by its power, as the forward took them (`prescale`).
    query, dout = by_power(query_ref[...], prescale), dout_ref[...]
    peak, total = peak_ref[...], total_ref[...]
    product = functools.partial(_issued, interpret=interpret)
    # D's and the anchor's products with dO, summed as `product` sums dP (`gradient.off_anchor_delta`).
    row_products = functools.partial(kernel_rows, interpret=interpret)
    intervals = _intervals(start_ref, end_ref)
    query_ids = [ref[...] for ref in id_refs[:1]]

    def tile(index):
        keys = pl.ds(index * block_k, block_k)
        k_pos = index * block_k + jnp.arange(block_k)[None, :]
        seen = _seen(k_pos, intervals, (query_ids[0][:, None], id_refs[1][keys][None, :]) if ids else None)
        params = _tile_params(score_refs, score_kinds, head, keys)
        return keys, k_pos, seen, params

    maximum = maximum_ref[...]

    def formed(index):
        # Every weight against the forward's maximum m, so no running maximum rescales a sum
        # (`gradient.OffAnchor`); the weights are this launch's own, exp(s - m) over its logits, so they
        # sum to one over them whatever logits the forward took.
        keys, k_pos, seen, params = tile(index)
        logits, _ = gradient.tile_logits(score_mod, kernel_dot(query, key_ref[keys, :].T, interpret), seen,
                                        q_pos, k_pos, params, scale=scale if how.factor is None else 1.0)
        return k_pos, logits, value_ref[keys, :]

    # From the softmax's initial state (`gradients`): its maximum, denominator and share of D's numerator.
    key_index = index_ref[...]
    peak0, shares = peak, (total, initial_ref[...])
    shift = shift_ref[...]
    before, state_total = gradient.off_anchor_start(peak, total, maximum, value_ref.shape[-1], shift)
    if split:
        # The forward took the first pass (`algebra.training_step`).
        others_ref, own_ref, others_total_ref, forward_total_ref = split_refs
        prior = forward_total_ref[...]
        anchor, delta, key_index = gradient.split_delta(
            others_ref[...], own_ref[...], others_total_ref[...], prior, state_total, anchor_value_ref[...],
            dout, key_index, shift, rows=row_products)
    else:
        state = program.off_anchor_pass(bounds_ref[0], bounds_ref[1], formed, before, maximum, key_index,
                                        shift, how, product)
        prior = power2(state.total, shift)
        anchor, delta, key_index = gradient.off_anchor_delta(state, anchor_value_ref[...], dout, state_total,
                                                            shares[1], key_index, shift,
                                                            rows=row_products)
    peak = maximum
    index_out_ref[...] = key_index
    summed = tuple(kind in DQ_GRADS for kind in score_kinds)

    def weighed(index):
        # A key tile's operands as the derived dQ walk reads them (`attention_program.dq_sums`).
        keys, k_pos, seen, params = tile(index)
        key = key_ref[keys, :]
        logits, slopes = gradient.tile_logits(score_mod, kernel_dot(query, key.T, interpret), seen, q_pos,
                                             k_pos, params, scale=scale if how.factor is None else 1.0,
                                             slopes=True)
        return k_pos, seen, key, value_ref[keys, :], logits, slopes

    # Each cotangent over the prior denominator, taken to the pass's own at the end (`gradient.dq_finish`),
    # at the call's whole scale, its logits at the scale its query's power left (`prescale`).
    sums = program.dq_sums(weighed, query, dout, peak, anchor, delta, prior, bounds_ref[0], bounds_ref[1],
                           key_index, None, hooked=score_mod is not None, score_kinds=score_kinds,
                           summed=summed, prescale=prescale, grad_scale=grad_scale, how=how,
                           accurate=accurate, dot=product)
    dq, delta, lost, total, mass, grads = gradient.dq_finish(sums, prior, state_total, peak0, shares, peak,
                                                            anchor, delta, accurate=accurate)
    dq_ref[...] = dq
    delta_ref[...] = delta
    lost_ref[...] = lost
    anchor_ref[...] = anchor
    peak_out_ref[...] = peak
    total_out_ref[...] = total
    # The keys' share of the weights, which tells a query that read only its initial state.
    mass_ref[...] = mass
    for place, (grad, kind) in enumerate(zip(grads, score_kinds, strict=True)):
        if kind == Kind.HEAD:
            grad_refs[place][...] = jnp.broadcast_to(jnp.sum(grad), grad_refs[place].shape)
        elif kind == Kind.QUERY:
            grad_refs[place][...] = grad


def _dkv_kernel(ranges_ref, start_ref, end_ref, *refs, ids: bool, score_kinds: tuple[Kind, ...], score_mod,
                scale: float, prescale: float, grad_scale: float, how: algebra.Recompute, block_q: int,
                accurate: bool, interpret: bool):
    refs = list(refs)
    id_refs = [refs.pop(0), refs.pop(0)] if ids else []
    query_ref, key_ref, value_ref, dout_ref, peak_ref, total_ref, anchor_ref, delta_ref, index_ref = (
        refs.pop(0) for _ in range(9))
    score_refs = [refs.pop(0) for _ in score_kinds]
    # A tile parameter's gradient enters as its zeros, aliased to its output (`_dkv_launch`).
    for _ in (kind for kind in score_kinds if kind in TILED):
        refs.pop(0)
    dk_ref, dv_ref, *outputs = refs
    grad_refs = {place: outputs.pop(0) for place, kind in enumerate(score_kinds) if kind in DKV_GRADS}
    block_k = key_ref.shape[0]
    head = pl.program_id(2)
    k_pos = pl.program_id(0) * block_k + jnp.arange(block_k)[None, :]
    keys = pl.ds(pl.program_id(0) * block_k, block_k)
    key, value = key_ref[...], value_ref[...]
    key_ids = [ref[...] for ref in id_refs[1:]]
    pairs = band_origins_of(score_kinds)

    def formed(index):
        # A query tile's operands as the derived dK/dV walk reads them (`attention_program.dkv_sums`).
        rows = pl.ds(index * block_q, block_q)
        query, dout = query_ref[rows, :], dout_ref[rows, :]
        q_pos = index * block_q + jnp.arange(block_q)[:, None]
        seen = _seen(k_pos, _intervals(start_ref, end_ref, rows),
                     (id_refs[0][rows][:, None], key_ids[0][None, :]) if ids else None)
        params = _tile_params(score_refs, score_kinds, head, keys, rows=rows, pairs=pairs)
        # The logits from the queries taken by the power; dK at the call's whole scale against the call's
        # own queries (`attention_program.dkv_sums`'s `grad_scale`).
        products = kernel_dot(by_power(query, prescale), key.T, interpret)
        logits, slopes = gradient.tile_logits(score_mod, products, seen, q_pos, k_pos, params,
                                             scale=scale if how.factor is None else 1.0, slopes=True)
        tiles = {"logits": logits, "q": query, "dout": dout, "peak": peak_ref[rows], "total": total_ref[rows],
                 "anchor": anchor_ref[rows], "delta": delta_ref[rows], "seen": seen,
                 "at_anchor": k_pos == index_ref[rows][:, None]}
        if slopes is not None:
            tiles["slope"] = slopes[0]
        return tiles, slopes, seen

    def pulled(index, grads, pieces):
        # A query tile's hook pieces (`gradient.pulled`): a tile parameter's entries written at its rows,
        # a key parameter's summed.
        rows = pl.ds(index * block_q, block_q)
        for place, (kind, piece) in enumerate(zip(score_kinds, pieces, strict=True)):
            if kind == Kind.TILE:
                grad_refs[place][rows, :] = piece
            elif kind is Kind.BAND:
                # At the keys' column of the rows' band, where the tile lies within it; past it the band
                # holds no entry to write.
                origins = score_refs[pairs[place]]
                column, inside = band.band_column(origins[rows.start], keys.start, block_k,
                                                  grad_refs[place].shape[-1])

                @pl.when(inside)
                def _(place=place, piece=piece, column=column):
                    grad_refs[place][rows, pl.ds(column, block_k)] = piece
        return tuple(grad + piece if kind == Kind.KEY else grad
                     for grad, kind, piece in zip(grads, score_kinds, pieces, strict=True))

    sums = tuple(jnp.zeros((block_k,), jnp.float32) if kind == Kind.KEY else jnp.zeros((), jnp.float32)
                 for kind in score_kinds)
    dk, dv, grads = program.dkv_sums(formed, key, value, ranges_ref[0], ranges_ref[1], pulled, sums,
                                     hooked=score_mod is not None, dropped=False, grad_scale=grad_scale,
                                     how=how, accurate=accurate, score_kinds=score_kinds,
                                     dot=functools.partial(_issued, interpret=interpret, accurate=accurate))
    dk_ref[...] = dk
    dv_ref[...] = dv
    for place, (grad, kind) in enumerate(zip(grads, score_kinds, strict=True)):
        if kind == Kind.KEY:
            grad_refs[place][...] = grad


def _spans_specs(per_rows, whole, ids: bool, runs: int | None = None) -> list:
    """The specs of the spans' starts and ends, each query's `runs` intervals a row where it has them
    (`_run_spec`), and, with documents, the queries' and keys' ids."""
    bounds = per_rows if runs is None else _run_spec(per_rows, runs)
    return [bounds, bounds, *([per_rows, whole] if ids else [])]


def _run_spec(per_rows, runs: int):
    """`per_rows`' spec with an axis of `runs` more, taken whole: a call's runs' starts or ends, `[.., R]`,
    which `within` reads run by run."""
    return pl.BlockSpec((*per_rows.block_shape, runs), lambda *grid: (*per_rows.index_map(*grid), 0))


def _intervals(start_ref, end_ref, rows: pl.Slice | None = None) -> tuple[tuple[jax.Array, jax.Array], ...]:
    """The queries' intervals at `rows` (every one where None) as `Coords.spans` holds them
    (`algebra.intervals`): their starts and ends `[rows]`, one interval, or each of a call's runs loaded from
    its own column (`_run_spec`), as no Pallas Triton lowering slices a loaded value."""
    taken = slice(None) if rows is None else rows
    if len(start_ref.shape) == 1:
        return ((start_ref[taken], end_ref[taken]),)
    return tuple((start_ref[taken, run], end_ref[taken, run]) for run in range(start_ref.shape[-1]))


def _seen(k_pos: jax.Array, intervals: tuple[tuple[jax.Array, jax.Array], ...], ids) -> jax.Array:
    """Whether each query sees each key of `k_pos` `[1, bk]`: in an interval of its own (`within`), their
    union where it has runs, of its document with `ids`."""
    return functools.reduce(jnp.logical_or, (within(k_pos, start[:, None], end[:, None], ids)
                                             for start, end in intervals))


@dataclasses.dataclass(frozen=True, order=True)
class BackwardTiles:
    """The backward's config: the tile both its launches take (`block_q` by `block_k`, so the dK/dV
    launch's logits are the dQ launch's to the bit), and each launch's own warps and pipeline stages."""

    block_q: int
    block_k: int
    dq_warps: int
    dq_stages: int
    dkv_warps: int
    dkv_stages: int


@dataclasses.dataclass(frozen=True)
class TritonBackward(AttentionLaunch, Template[BackwardTiles]):
    """The template's backward over padded operands (`backward` pads them), one tuning decision for its
    two launches: the dQ launch (`_dq_launch`), then the dK/dV launch (`_dkv_launch`) under its softmax.
    Returns the dQ launch's outputs, then the dK/dV launch's."""

    HOOKS = ("score_mod",)
    DIFFERENTIATED = True
    SPANS = 15
    """Its arrays' spans after the queries, keys, values, the output's cotangent and the forward's eleven
    residual and state arrays (`_fwd`)."""
    name = "triton"
    config_cls = BackwardTiles
    score_mod: Callable | None = None
    score_kinds: tuple[Kind, ...] = ()
    score_dtypes: tuple[str, ...] = ()
    scale: float = 1.0
    split: bool = True
    how: algebra.Recompute = algebra.PLAIN
    accurate: bool = ACCURATE
    prescale: float = 1.0

    def _fwd(self, query, key, value, dout, peak, total, initial_term, maximum, key_index, anchor_value,
             shift, others, own, others_total, forward_total, start, end, query_ids, key_ids, score_params, *,
             interpret: bool, config: BackwardTiles, return_residuals: bool = False):
        shared = {"score_mod": self.score_mod, "score_kinds": self.score_kinds, "scale": self.scale,
                  "prescale": self.prescale, "grad_scale": self.scale * self.prescale, "how": self.how,
                  "block_q": config.block_q,
                  "block_k": config.block_k,
                  "accurate": self.accurate, "interpret": interpret}
        spans = start, end, query_ids, key_ids, score_params
        # The spans' block map at the tiles, one for both launches: the dQ launch's key blocks a query
        # block, the dK/dV launch's query blocks a key block.
        shared["blocks"] = block_map(KeySpans(start, end, query_ids, key_ids, key.shape[1]), config.block_q,
                                     config.block_k)
        sums = (others, own, others_total, forward_total) if self.split else None
        # The accurate form's dQ launch at its cotangents' unit scale (`gradient.unit_exponents`, row 6639),
        # its dO-linear outputs taken back; the dK/dV launch the call's own dO's.
        unit = gradient.unit_exponents(dout, value, self.scale * self.prescale, accurate=self.accurate,
                                       keys=key.dtype, per_head=Kind.HEAD in self.score_kinds)
        queried = dout if unit is None else gradient.unit_scaled(dout, unit)
        dq_out = _dq_launch(query, key, value, queried, peak, total, initial_term, maximum, key_index,
                            anchor_value, shift, sums, *spans, warps=config.dq_warps,
                            stages=config.dq_stages, **shared)
        if unit is not None:
            dq_out = _unit_restored(dq_out, unit, self.score_kinds)
        delta, anchor, peak, total = dq_out[1:5]
        # Each query's anchor key as the dQ launch chose it, -1 where it took D about 0.
        dkv_out = _dkv_launch(query, key, value, dout, peak, total, anchor, delta, dq_out[7], *spans,
                              warps=config.dkv_warps, stages=config.dkv_stages, **shared)
        return (*dq_out, *dkv_out), None


    def derived(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> BackwardTiles | None:
        """Its tiles from the facts (`_derived`): the dK/dV launch's keys held, the queries both launches
        walk, a program of either launch holding them."""
        return _derived(self, ba, target,
                        lambda rows, walk, warps: BackwardTiles(walk, rows, warps, STAGES, warps, STAGES),
                        held=ba.arguments["key"].shape[1], walked=ba.arguments["query"].shape[1])

    def staged_bytes(self, ba: tokamax.BoundArguments, config: BackwardTiles,
                     target: targets.GpuTarget) -> int:
        """The shared memory Triton gives a program of either launch, the larger, as its compiles allocate
        it (`_dq_staging`, `_dkv_staging`)."""
        return max(_dq_staging(ba, config, target, self.score_kinds).bytes,
                   _dkv_staging(ba, config, target, self.score_kinds).bytes)

    def registers(self, ba: tokamax.BoundArguments, config: BackwardTiles) -> int:
        """The larger of the two launches' live fp32 words a thread across the walk: gradient accumulators,
        three score/weight/cotangent tiles, resident operands (`q`/`dO` in dQ, `k`/`v` in dKV), streamed
        operand tiles, and materialized `kernel_dot` products (tripled when fp32 `blocked`)."""
        rows, keys = config.block_q, config.block_k
        query, value = ba.arguments["query"], ba.arguments["value"]
        width, value_width = query.shape[-1], value.shape[-1]
        tile = 3 * rows * keys
        if jnp.dtype(query.dtype) == jnp.float32:
            dq_prod = 3 if blocked(keys) else 1
            dkv_prod = 3 if blocked(rows) else 1
            dq_words = (rows * (2 * width + value_width) + keys * (width + value_width)
                        + dq_prod * rows * width + tile)
            dkv_words = (3 * keys * (width + value_width) + rows * (width + value_width)
                         + dkv_prod * keys * max(width, value_width) + tile)
        else:
            dq_words = 2 * rows * width + (rows + keys) * (width + value_width) // 2 + tile
            dkv_words = 3 * keys * (width + value_width) // 2 + tile
        return max(dq_words // (32 * config.dq_warps), dkv_words // (32 * config.dkv_warps))

    def eligible(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        return _eligible(ba, target)


def _dq_staging(ba: tokamax.BoundArguments, config: BackwardTiles, target: targets.GpuTarget,
                score_kinds: tuple[Kind, ...]) -> Staging:
    """The shared memory Triton gives a dQ program (`_Staged`, `Staging`): the key and value tiles a stream
    buffers, the query and output-gradient tiles, and the score cotangents' tile where it reaches dQ's
    product through shared memory (an fp32 call's; on mma.sync where the chained products' warps run along
    the values, as the forward's weights do, `TritonForward.staging`); tcgen05's barriers. Matches compiled
    bytes on bf16 and fp32 launches on mma.sync and wgmma. Counted
    whole where Triton's allocator overlaps them by liveness (at or above every compile): an fp16 call's
    cotangents' tile, which Triton stages in part; tcgen05's key tile and cotangents' tile beside its
    streams; a per-key and per-tile score parameter's."""
    query, value = ba.arguments["query"], ba.arguments["value"]
    size = jnp.dtype(query.dtype).itemsize
    width, value_width = query.shape[-1], value.shape[-1]
    rows, keys, stages = config.block_q, config.block_k, config.dq_stages
    staged = _Staged.of(target, query.dtype, rows)
    elements = (staged.buffers(stages) * keys * (width + value_width) + rows * (width + value_width))
    if staged.fp32 or (not staged.warpgroup and rows < value_width):
        elements += rows * keys
    if staged.fp32 and blocked(width) and blocked(keys):
        # The key tile staged again for dQ's product, its blocks along the keys where the logits' product took
        # them along the width (`kernel_dot`).
        elements += keys * width
    fp16 = jnp.dtype(query.dtype) == jnp.dtype(jnp.float16)
    if fp16:
        elements += rows * keys
    if staged.tensor_memory:
        elements += keys * width + rows * keys
    extra = staged.barrier_bytes(3) + sum(
        _param_staged(kind, rows, keys, stages, tensor_memory=staged.tensor_memory) for kind in score_kinds)
    whole = fp16 or staged.tensor_memory or any(kind in (Kind.KEY, *TILED) for kind in score_kinds)
    return Staging(elements * size + extra, whole)


def _dkv_staging(ba: tokamax.BoundArguments, config: BackwardTiles, target: targets.GpuTarget,
                 score_kinds: tuple[Kind, ...]) -> Staging:
    """The shared memory Triton gives a dK/dV program (`_Staged`, its products' rows its keys): the query and
    output-gradient tiles a stream buffers, the key and value tiles, the weights' tile on its way to dV's
    product, and its query rows' words a buffered stage (`_dkv_launch`'s per-query operands: the spans'
    start and end, the forward's five rows, a query's ids and per-query score parameters, a word each).
    Matches compiled bytes on bf16 launches on mma.sync before Hopper and on Blackwell. An fp16 or fp32 call,
    Hopper and warpgroup MMA stage additional walk tiles that Triton's allocator overlaps by liveness; these
    are counted whole as the walk's widest fp32 tile (for fp16, four score tiles and two widest tiles), plus
    per-key and per-tile score parameters and their gradients."""
    query, value = ba.arguments["query"], ba.arguments["value"]
    size = jnp.dtype(query.dtype).itemsize
    width, value_width = query.shape[-1], value.shape[-1]
    rows, keys, stages = config.block_q, config.block_k, config.dkv_stages
    staged = _Staged.of(target, query.dtype, keys)
    # The spans' start and end, the forward's peak, total, anchor, delta and key index, a query's ids and
    # each per-query score parameter.
    words = 7 + (ba.arguments.get("query_ids") is not None) + sum(kind is Kind.QUERY for kind in score_kinds)
    streamed = staged.buffers(stages) * rows * (width + value_width)
    elements = streamed + keys * (width + value_width) + rows * keys
    extra = 4 * words * (stages - 1) * rows
    issuers = target.architecture.issuers
    whole = jnp.dtype(query.dtype) != jnp.dtype(jnp.bfloat16) or staged.warpgroup or "wgmma" in issuers
    if whole:
        # The walk's widest tile between its products, its query rows by its keys or its widths, fp32 (an
        # fp16 call's four score tiles and two of it), and a query row's word a buffered stage.
        widest = rows * max(width, value_width, keys)
        fp16 = jnp.dtype(query.dtype) == jnp.dtype(jnp.float16)
        extra += 4 * ((4 * rows * keys + 2 * widest) if fp16 else widest) + 4 * 2 * (stages - 1) * rows
    # A head's parameter staged where a product of its query rows issues on tcgen05.
    queried = _Staged.of(target, query.dtype, rows).tensor_memory
    extra += sum(_param_staged(kind, rows, keys, stages, tensor_memory=queried, summed=True)
                 for kind in score_kinds)
    whole |= any(kind in (Kind.KEY, *TILED) for kind in score_kinds)
    return Staging(elements * size + extra, whole)


def _per_row(query: jax.Array, param: jax.Array) -> outputs.Output:
    """A score hook parameter's gradient, fp32, a batch row's and query head's apiece (`outputs.Output`):
    the query's rows and heads, then the parameter's own axes, whatever rows and heads it shares
    (`template.gradients` sums those, `hook_gradient`)."""
    return outputs.output(jnp.float32, outputs.axis(query, 0), outputs.axis(query, 2),
                          *(outputs.axis(param, index) for index in range(2, param.ndim)))


def _geometry(query, key, value):
    """A backward launch's sizes: rows, padded queries, query heads, widths, padded keys, a key head's
    group."""
    batch, queries, heads, width = query.shape
    keys, kv_heads, value_width = key.shape[1], key.shape[2], value.shape[-1]
    return batch, queries, heads, width, keys, value_width, heads // kv_heads


def _unit_restored(dq_out: tuple, unit: jax.Array, score_kinds: tuple[Kind, ...]) -> tuple:
    """A dQ launch's outputs (`_dq_launch`) at its call's dO from its unit scale (`gradient.unit_exponents`'s
    `unit`, `[B, Qp, H]`): dQ, `D - c`, `c`, what the refinement's rounding lost and the hooks' gradients a
    query's power each, a head's partials its head's (`per_head`); the softmax's rows and anchors as they
    are."""
    rows = jnp.swapaxes(unit, 1, 2)
    dq, refined, anchor, peak, total, mass, lost, chosen, *grads = dq_out
    back = functools.partial(gradient.unit_scaled, sign=1)
    grads = gradient.unit_restored_grads(grads, [kind for kind in score_kinds if kind in DQ_GRADS], rows)
    return (back(dq, unit), back(refined, rows), back(anchor, rows), peak, total, mass, back(lost, rows),
            chosen, *grads)


def _dq_launch(query, key, value, dout, peak, total, initial_term, maximum, key_index, anchor_value, shift,
               sums, start, end, query_ids, key_ids, score_params, *, blocks, score_mod,
               score_kinds: tuple[Kind, ...], scale: float, prescale: float, grad_scale: float,
               how: algebra.Recompute, block_q: int, block_k: int, warps: int, stages: int, accurate: bool,
               interpret: bool) -> tuple[jax.Array, ...]:
    """The backward's dQ launch over padded operands (`backward` pads them): a program per query block
    and query head takes each query's D about 0 or about the anchor key `key_index`'s `anchor_value · dO`,
    whichever is nearer, from the forward's split sums (`sums`, `gradient.split_delta`), or where None from
    a first walk of the key blocks the block map gives it, weighed at the forward's `maximum` from the
    initial state's maximum, denominator and its values' mean's term (`peak`, `total`, `initial_term`;
    `gradient.off_anchor_start`, `gradient.off_anchor_delta`); then walks them for dQ under the weights
    `exp(s - m)`, normalized at the end by their own sum `T`, refining `D - c` from its own sums. Returns dQ
    `[B, Qp, H, Dp]` fp32, `D - c`, `c`, `m`, `T`, the keys' mass and what `D - c`'s rounding lost
    (`gradient.dq_finish`) `[B, H, Qp]`, the anchor key it took
    (-1 where about 0) `[B, H, Qp]` int32, and the gradients of the score hook's head (`[nQb, B, H, 1]`
    partials) and query (`[B, H, Qp]`) parameters."""
    from jax.experimental.pallas import triton as plgpu

    batch, queries, heads, width, keys, value_width, group = _geometry(query, key, value)
    bounds = jnp.stack([blocks.lo, blocks.hi], axis=-1).astype(jnp.int32)
    ids = query_ids is not None
    per_query = pl.BlockSpec((None, block_q), lambda i, b, h: (b, i))
    per_head = pl.BlockSpec((None, None, block_q), lambda i, b, h: (b, h, i))
    in_specs = [pl.BlockSpec((None, None, 2), lambda i, b, h: (b, i, 0)),
                *_spans_specs(per_query, pl.BlockSpec((None, keys), lambda i, b, h: (b, 0)), ids,
                              start.shape[2] if start.ndim == 3 else None),
                pl.BlockSpec((None, block_q, None, width), lambda i, b, h: (b, i, h, 0)),
                pl.BlockSpec((None, keys, None, width), lambda i, b, h: (b, 0, h // group, 0)),
                pl.BlockSpec((None, keys, None, value_width), lambda i, b, h: (b, 0, h // group, 0)),
                pl.BlockSpec((None, block_q, None, value_width), lambda i, b, h: (b, i, h, 0)),
                per_head, per_head, per_head, per_head, per_head,
                pl.BlockSpec((None, block_q, None, value_width), lambda i, b, h: (b, i, h, 0)), per_head]
    arrays = [bounds, start, end, *([query_ids, key_ids] if ids else []), query, key, value, dout, peak,
              total, initial_term, maximum, key_index, anchor_value, shift]
    if sums is not None:
        # The forward's split sums `[B, H, Qp, Dvp]` and `[B, H, Qp]` twice, and its denominator.
        in_specs += [pl.BlockSpec((None, None, block_q, value_width), lambda i, b, h: (b, h, i, 0)),
                     per_head, per_head, per_head]
        arrays += list(sums)
    for param, kind in zip(score_params, score_kinds, strict=True):
        in_specs.append(_param_spec(kind, param, block_q, keys))
        arrays.append(param)
    # Its outputs as its query's and parameters' axes (`outputs.Output`).
    rows, positions, heads_of, depth = (outputs.axis(query, index) for index in range(4))
    out_shape = [outputs.output(jnp.float32, rows, positions, heads_of, depth),
                 *[outputs.output(jnp.float32, rows, heads_of, positions)] * 6,
                 outputs.output(jnp.int32, rows, heads_of, positions)]
    out_specs = [pl.BlockSpec((None, block_q, None, width), lambda i, b, h: (b, i, h, 0)),
                 *[per_head] * 7]
    for param, kind in zip(score_params, score_kinds, strict=True):
        match kind:
            case Kind.HEAD:
                out_shape.append(outputs.output(jnp.float32, positions // block_q, rows, heads_of, 1))
                out_specs.append(pl.BlockSpec((None, None, None, 1), lambda i, b, h: (i, b, h, 0)))
            case Kind.QUERY:
                out_shape.append(_per_row(query, param))
                out_specs.append(per_head)
    kernel = functools.partial(_dq_kernel, ids=ids, score_kinds=score_kinds,
                               score_mod=score_mod, scale=scale, prescale=prescale, grad_scale=grad_scale,
                               how=how,
                               block_k=block_k,
                               split=sums is not None, accurate=accurate, interpret=interpret)
    out = launches.pallas_call(
        kernel, grid=(queries // block_q, batch, heads), in_specs=in_specs, out_specs=out_specs,
        out_shape=out_shape, interpret=interpret, name="attention_dq",
        compiler_params=plgpu.CompilerParams(num_warps=warps, num_stages=stages),
    )(*arrays)
    return tuple(out)


def _dkv_launch(query, key, value, dout, peak, total, anchor, delta, key_index, start, end, query_ids,
                key_ids, score_params, *, blocks, score_mod, score_kinds: tuple[Kind, ...], scale: float,
                prescale: float, grad_scale: float, how: algebra.Recompute, block_q: int, block_k: int,
                warps: int, stages: int, accurate: bool, interpret: bool) -> tuple[jax.Array, ...]:
    """The backward's dK/dV launch over padded operands: a program per key block and query head walks the
    query blocks the block map gives it, under the dQ launch's softmax at the dQ launch's tiles (a
    product rounds by its shape, so the logits it weighs each entry by are the very ones the dQ launch
    normalized); returns the query head's dK and dV `[B, Kp, H, Dp]` fp32, which `backward` sums over
    each key head's group, and the gradients of the score hook's key (`[B, H, Kp]`) and tile
    (`[B, H, Qp, Kp]`) parameters."""
    from jax.experimental.pallas import triton as plgpu

    batch, queries, heads, width, keys, value_width, group = _geometry(query, key, value)
    ranges = jnp.stack([blocks.q_lo, blocks.q_hi], axis=-1).astype(jnp.int32)
    ids = query_ids is not None
    whole_queries = pl.BlockSpec((None, queries), lambda j, b, h: (b, 0))
    whole_head = pl.BlockSpec((None, None, queries), lambda j, b, h: (b, h, 0))
    in_specs = [pl.BlockSpec((None, None, 2), lambda j, b, h: (b, j, 0)),
                *_spans_specs(whole_queries, pl.BlockSpec((None, block_k), lambda j, b, h: (b, j)), ids,
                              start.shape[2] if start.ndim == 3 else None),
                pl.BlockSpec((None, queries, None, width), lambda j, b, h: (b, 0, h, 0)),
                pl.BlockSpec((None, block_k, None, width), lambda j, b, h: (b, j, h // group, 0)),
                pl.BlockSpec((None, block_k, None, value_width), lambda j, b, h: (b, j, h // group, 0)),
                pl.BlockSpec((None, queries, None, value_width), lambda j, b, h: (b, 0, h, 0)),
                *[whole_head] * 5]
    arrays = [ranges, start, end, *([query_ids, key_ids] if ids else []), query, key, value, dout, peak,
              total, anchor, delta, key_index]
    for param, kind in zip(score_params, score_kinds, strict=True):
        in_specs.append(_param_spec(kind, param, queries, block_k, walked="keys"))
        arrays.append(param)
    # Its outputs as its operands' axes (`outputs.Output`): each query head's dK and dV over the keys.
    rows, heads_of, padded = outputs.axis(query, 0), outputs.axis(query, 2), outputs.axis(key, 1)
    out_shape = [outputs.output(jnp.float32, rows, padded, heads_of, outputs.axis(query, 3)),
                 outputs.output(jnp.float32, rows, padded, heads_of, outputs.axis(value, 3))]
    out_specs = [pl.BlockSpec((None, block_k, None, width), lambda j, b, h: (b, j, h, 0)),
                 pl.BlockSpec((None, block_k, None, value_width), lambda j, b, h: (b, j, h, 0))]
    aliases = {}
    for param, kind in zip(score_params, score_kinds, strict=True):
        if kind == Kind.KEY:
            out_shape.append(_per_row(query, param))
            out_specs.append(pl.BlockSpec((None, None, block_k), lambda j, b, h: (b, h, j)))
        elif kind in TILED:
            # Entries no program visits keep their zeros: the output aliases a zero input.
            spec = (pl.BlockSpec((None, None, queries, block_k), lambda j, b, h: (b, h, 0, j))
                    if kind is Kind.TILE
                    else pl.BlockSpec((None, None, queries, param.shape[-1]), lambda j, b, h: (b, h, 0, 0)))
            aliases[len(arrays)] = len(out_shape)
            in_specs.append(spec)
            arrays.append(launches.filled((query.shape[0], query.shape[2], *param.shape[2:]), jnp.float32,
                                          query, dout))
            out_shape.append(_per_row(query, param))
            out_specs.append(spec)
    kernel = functools.partial(_dkv_kernel, ids=ids, score_kinds=score_kinds,
                               score_mod=score_mod, scale=scale, prescale=prescale, grad_scale=grad_scale,
                               how=how,
                               block_q=block_q, accurate=accurate, interpret=interpret)
    out = launches.pallas_call(
        kernel, grid=(keys // block_k, batch, heads), in_specs=in_specs, out_specs=out_specs,
        out_shape=out_shape, input_output_aliases=aliases, interpret=interpret,
        name="attention_dkv",
        compiler_params=plgpu.CompilerParams(num_warps=warps, num_stages=stages),
    )(*arrays)
    return tuple(out)


def _backward_op(*, score_mod, score_kinds: tuple[Kind, ...], score_dtypes: tuple[str, ...], scale: float,
                 prescale: float, split: bool, natural: bool, accurate: bool,
                 initial: bool) -> TritonBackward:
    """The Triton mainloop's two launches under one tuning decision (`TritonBackward`), recomputing the
    weights as a forward of the call's form computed them (`algebra.recompute`), from the call's own query
    taken by `prescale` (`attention.prescale`) for its logits alone."""
    how = algebra.recompute(algebra.Forward("full", 0, ids=False, scale=scale, score_mod=score_mod,
                                            natural=natural, initial=initial, prescale=prescale))
    return TritonBackward(score_mod=score_mod, score_kinds=score_kinds, scale=scale,
                          score_dtypes=score_dtypes, split=split, how=how, accurate=accurate,
                          prescale=prescale)


def backward_unfitted(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                      hooks: Hooks | None, dout: jax.Array, *, residuals: tuple, scale: float | None = None,
                      natural: bool = NATURAL, accurate: bool = ACCURATE, certified: bool = False
                      ) -> Refusal | None:
    """Why no config of `backward`'s launches, bound as `gradients` binds this call (`launch_arguments`),
    fits the GPU (`Template.fits`), and where `certified` holds as its assembler builds it (`_holding`), or
    None: the route then takes another mainloop (`attention_route`)."""
    hooks = Hooks() if hooks is None else hooks
    walked_initial(hooks.initial)
    dout = launch_cotangent(dout, query.dtype, hooks, residuals[1])
    call = padded_call(query, key, value, spans, hooks, BLOCK)
    arrays, params, _ = launch_arguments(query, key, value, call, hooks, dout, residuals, scale=scale)
    op = _backward_op(**params, split=True, natural=natural, accurate=accurate,
                      initial=hooks.initial is not None)
    return _holding(op, op.bind(*arrays, interpret=False), "backward", certified=certified)


def backward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None,
             dout: jax.Array, *, residuals: tuple[jax.Array, jax.Array, jax.Array, Split] | None = None,
             split: bool = True, scale: float | None = None, natural: bool = NATURAL,
             accurate: bool = ACCURATE, interpret: bool = False, rounded: bool = True) -> Gradients:
    """The template's backward on the Triton mainloop (`gradients`, `TritonBackward`), from the forward's
    `residuals`: its maxima, denominators, anchor keys and split sums (`forward`'s, which it takes again
    where None). With `split`, D comes from the split sums; without, the dQ launch takes its own first pass
    over the keys (`gradient.off_anchor`). `natural` keeps the forward's logits natural; `accurate` takes
    the backward's accurate form (`ACCURATE`). `interpret` runs it on the CPU. A call over runs or under
    dropout is refused (`refused`). Its query's and key's gradients are under their prologues
    (`attention_route._pulled` takes them back)."""
    if reason := refused(spans, hooks):
        raise NotImplementedError(reason)
    # The prologues taken as XLA's program before the launch (`prologues_taken`).
    query, key, hooks = prologues_taken(query, key, hooks)
    if residuals is None:
        plain = Hooks() if hooks is None else Hooks(score=hooks.score, initial=hooks.initial)
        _, maxima, totals, anchors, sums = forward(query, key, value, spans, plain, scale=scale,
                                                   residuals=Kept.SPLIT, natural=natural, interpret=interpret)
        residuals = maxima, totals, anchors, sums
    initial = hooks is not None and hooks.initial is not None
    # Values whose sums the forward may scale (`algebra.headroom`, `algebra.SCALED_WALK`) take D from the
    # split sums at their rows' scale (`attention_gradient.split_delta`), the pass their tiles are derived
    # for, in either form; so does a call whose row of no mass reads NaN (`KeySpans.excluded`), whose
    # forward denominator carries it (a first pass recomputes it 0).
    split = split or algebra.headroom(value.dtype) or not spans.excluded

    def launch(*arrays, **params):
        return _backward_op(**params, split=split, natural=natural, accurate=accurate,
                            initial=initial)(*arrays, interpret=interpret)

    return gradients(launch, query, key, value, spans, hooks, dout, residuals, block=BLOCK, scale=scale,
                     rounded=rounded)
