"""Pallas-Triton attention mainloop (`dew.nn.kernels.templates.attention`): forward (`TritonForward`,
`forward`) and backward (`TritonBackward`, `backward`) over `KeySpans` and hooks with GQA."""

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
    accurate_form,
    band_origins_of,
    block_map,
    by_power,
    interpreted_dot,
    kernel_dot,
    kernel_rows,
    key_tiles,
    padded_call,
    prescaled,
    prologues_taken,
    scored,
    shared_place,
    within,
)
from dew.nn.kernels.templates.attention_launch import AttentionLaunch
from dew.nn.kernels.templates.base import Template
from dew.nn.kernels.templates.hooks import TRACED_TILE


@dataclasses.dataclass(frozen=True, order=True)
class Tiles:
    """A forward program's tile, `block_q` queries by `block_k` keys, its `warps` and the pipeline's
    `stages`."""

    block_q: int
    block_k: int
    warps: int
    stages: int


STAGES = 2
LEAST = 16
"""Smallest tile extent (one `mma.sync` 16-row step) for high-register scaled fp32 walks."""

EXTENTS = tuple(LEAST << power for power in range((BLOCK // LEAST).bit_length()))[::-1]
WARPGROUP_ROWS = WARPS * 16
MBARRIER_BYTES = 8


@dataclasses.dataclass(frozen=True)
class _Staged:
    """Triton shared-memory staging mode on a target (`wgmma`/`tcgen05` warpgroup MMA vs `mma.sync`)."""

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
        return stages if self.warpgroup else stages - 1

    def barrier_bytes(self, products: int) -> int:
        return 2 * MBARRIER_BYTES * products if self.tensor_memory else 0


@dataclasses.dataclass(frozen=True)
class Staging:
    """Modelled Triton shared-memory bytes (`whole=True` marks a liveness-overlap upper bound)."""

    bytes: int
    whole: bool = False


def _eligible(ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
    """Whether `target` compiles a Triton launch for `ba`'s operand dtypes."""
    query, key, value = (ba.arguments[name] for name in ("query", "key", "value"))
    capability = targets.capability(target.generation)
    return (capability is not None and query.dtype == key.dtype == value.dtype and query.dtype in DTYPES
            and (query.dtype != jnp.bfloat16 or 10 * capability[0] + capability[1] >= generation.BF16_GPU))


def refused(spans: KeySpans, hooks: Hooks | None = None) -> Refusal | None:
    """Refusal reason for packed keys' bits or unsupported `hooks` (dropout or quantized rounding), or
    None."""
    if spans.bits is not None:
        return Refusal('spans', "the Pallas-Triton mainloop unrolls a call's runs and reads no packed keys' "
                       "bits (`KeyBits`); the Mosaic and plain-JAX mainloops do")
    if hooks is not None and hooks.drop is not None:
        return Refusal('dropout', "the Pallas-Triton mainloop takes no probability dropout (the route runs a "
                       "dropping call on the reference path)")
    if hooks is not None and hooks.rounds is not None:
        return Refusal('rounds', "the Pallas-Triton mainloop walks no maximum before its weights, so rounds "
                       "none (`Hooks.rounds`); the Mosaic and plain-JAX mainloops do")
    return None


def _holding(op: Template, ba: tokamax.BoundArguments, launch: str, *, certified: bool) -> Refusal | None:
    """Check target eligibility, resource fit, and optional ptxas certification for `op`."""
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
    """Read a hook parameter tile for `kind` over `keys` (forward/dQ) or `rows` (dK/dV)."""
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
    """Read all score hook parameter tiles, pairing band sides with their origins."""
    pairs = band_origins_of(kinds) if pairs is None else pairs
    return [_tile_param(ref, kind, head, rows=rows, keys=keys,
                        origins=refs[pairs[index]] if index in pairs else None)
            for index, (ref, kind) in enumerate(zip(refs, kinds, strict=True))]


def _tensor_spec(seq: int, width: int, *, fixed: bool = False, group: int = 1) -> pl.BlockSpec:
    if fixed:
        return pl.BlockSpec((None, seq, None, width),
                            (lambda i, b, h: (b, 0, h, 0)) if group == 1
                            else (lambda i, b, h: (b, 0, h // group, 0)))
    return pl.BlockSpec((None, seq, None, width),
                        (lambda i, b, h: (b, i, h, 0)) if group == 1
                        else (lambda i, b, h: (b, i, h // group, 0)))


def _forward_kernel(*refs, spec: algebra.Forward, score_kinds: tuple[Kind, ...],
                    output_kinds: tuple[Kind, ...], initial: bool, residuals: Kept, output_mod, block_k: int,
                    interpret: bool, maxima: bool):
    """Pallas-Triton forward kernel body over one `(query_block, batch, head)`."""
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
    """Pallas-Triton forward template over padded `[B, Qp, H, Dp]` and `[B, Kp, Hk, ...]` operands."""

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
    accurate: bool = False
    """Whether the call states the accurate form (`algebra.Forward.accurate`)."""
    scaled: bool = False
    largest: DTypeLike | None = None
    excluded: bool = True
    out_dtype: str | None = None

    def launched_ops(self, dtype) -> tuple["TritonForward", ...]:
        """Return `(self,)` or `(self, scaled_op)` when `dtype` may require scaled walks."""
        if self.scaled or not algebra.headroom(dtype):
            return (self,)
        return self, dataclasses.replace(self, scaled=True)

    def _fwd(self, query, key, value, start, end, query_ids, key_ids, score_params, output_params, m0, total0,
             acc0, *, residuals: bool | Kept, interpret: bool, config: Tiles, return_residuals: bool = False):
        residuals = _kept(residuals)
        arguments = (query, key, value, start, end, query_ids, key_ids, score_params, output_params, m0,
                     total0, acc0)
        ops = self.launched_ops(value.dtype)
        if len(ops) == 1:
            return self._walk(*arguments, residuals=residuals, interpret=interpret, config=config,
                              scaled=self.scaled), None
        # A call some row of which can be scaled (`algebra.may_scale`) launches the scaled op's kernel (its
        # own tiles, `scaled`), every other call, every ordinary input's, this op's unscaled one, bit for bit
        # the scaled walk's there. Both branches take the call's arrays as the conditional's operands: a
        # branch closing over them, JAX's cache of its trace holds them as constants while the branch lives.
        scaled_op = ops[1]

        def rare(*operands):
            # A pin of this op's where the scaled op can take it, else its own tiles
            # (`tuning.pinned_where_taken`): its registers and shared memory are not the common op's.
            with tuning.pinned_where_taken(scaled_op, scaled_op.bind(*operands, residuals=residuals,
                                                                     interpret=interpret)) as taken:
                return taken(*operands, residuals=residuals, interpret=interpret)

        def common(*operands):
            return self._walk(*operands, residuals=residuals, interpret=interpret, config=config,
                              scaled=False)

        rarely = algebra.may_scale(value, keys_axis=1, initial=acc0)
        return jax.lax.cond(rarely, rare, common, *arguments), None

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
            bounds = jnp.stack([blocks.lo, blocks.hi], axis=-1).astype(jnp.int32)
            runs = start.shape[2] if start.ndim == 3 else None
            in_specs += [pl.BlockSpec((None, None, 2), lambda i, b, h: (b, i, 0)),
                         *_spans_specs(per_query, whole_keys, ids, runs)]
            arrays += [bounds, start, end, *([query_ids, key_ids] if ids else [])]
        elif ids:
            in_specs += [per_query, whole_keys]
            arrays += [query_ids, key_ids]
        in_specs += [_tensor_spec(block_q, width), _tensor_spec(keys, width, fixed=True, group=group),
                     _tensor_spec(keys, value_width, fixed=True, group=group)]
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
        out_specs = [_tensor_spec(block_q, value_width)]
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
                               self.score_mod, self.natural, headroom, initial, prescale=power,
                               accurate=self.accurate,
                               largest=self.largest, narrowed=algebra.narrowed_of(stored),
                               excluded=self.excluded, kept_rows=residuals is not Kept.NONE)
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
            out = algebra.walked_launches(spec, launched, select=program.select_forward)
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
        """Charge whole tiles where Triton can reuse storage across the two products."""
        query, value = ba.arguments["query"], ba.arguments["value"]
        size = jnp.dtype(query.dtype).itemsize
        width, value_width = query.shape[-1], value.shape[-1]
        rows, keys, stages = config.block_q, config.block_k, config.stages
        staged = _Staged.of(target, query.dtype, rows)
        elements = staged.buffers(stages) * keys * (width + value_width) + rows * width
        split = _kept(ba.arguments.get("residuals")) is Kept.SPLIT
        # tcgen05 inference and per-query hooks can use fewer slots and barriers
        # than two full product rings. Admission still budgets both rings.
        whole = staged.tensor_memory and (not split or Kind.QUERY in self.score_kinds)
        if staged.fp32:
            # The weights staged for their product, `[rows, keys]`, and the rows' statistics' changes of
            # layout, a word a row, share one region with the sums' change of layout, `[rows, Dv]`, which
            # Triton keeps in some walks and not in others: the region budgeted whole.
            elements += rows * max(keys + 1, value_width)
            whole = True
        elif not staged.warpgroup and rows < value_width:
            elements += rows * keys
        extra = staged.barrier_bytes(2)
        if split and not staged.fp32:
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
        """Live fp32 words a thread holds across the walk: weighted values `[block_q, Dv]`, materialized
        `weights @ V` product (one dot over the tile's keys, `kernel_dot`), logits and weights
        `[block_q, block_k]`, resident query `[block_q, D]`, streamed fp32 key/value tiles, plus split-sum and
        scaled-walk live tiles."""
        rows, keys = config.block_q, config.block_k
        query, value = ba.arguments["query"], ba.arguments["value"]
        width, value_width = query.shape[-1], value.shape[-1]
        size = jnp.dtype(query.dtype).itemsize
        fp32 = size == 4
        words = 2 * rows * value_width + 2 * rows * keys + (rows * width * size) // 4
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
    """Shared-memory bytes for a score parameter of `kind` (`summed=True` in dK/dV)."""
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
    """Derive the largest legal `(held, walked)` tile dividing padded extents (preferring `>= 2` resident
    programs on fp32 FMA launches, falling back from 4 to 8 warps)."""
    fp32 = _Staged.of(target, ba.arguments["query"].dtype, held).fp32
    for warps in (WARPS, 2 * WARPS):
        legal = (config for rows in EXTENTS if held % rows == 0
                 for walk in EXTENTS if walked % walk == 0
                 if launch.takes(ba, config := tiles(rows, walk, warps), target))
        if (first := next(legal, None)) is not None:
            if not fp32 or _resident(launch, ba, first, target) >= 2:
                return first
            return next((c for c in legal if _resident(launch, ba, c, target) >= 2), first)
    return None


def _resident[T: (Tiles, BackwardTiles)](launch: Template[T], ba: tokamax.BoundArguments, config: T,
                                        target: targets.GpuTarget) -> int:
    """Resident programs per SM at `config` under register and shared-memory budgets."""
    warps = config.warps if isinstance(config, Tiles) else max(config.dq_warps, config.dkv_warps)
    threads = warps * target.multiprocessor.warp_threads
    most = resources.thread_programs(target, threads, launch.registers(ba, config) or 0)
    return resources.shared_programs(most, launch.staged_bytes(ba, config, target),
                                     targets.shared_budget(target))


def _param_spec(kind: Kind, param: jax.Array, queries: int, keys: int, *,
                walked: str = "queries") -> pl.BlockSpec:
    """BlockSpec for a hook parameter of `kind` stepping along `walked`."""
    if walked == "keys" and kind is Kind.OUTPUT:
        raise ValueError("an output hook's parameter has no score tile")
    if kind is Kind.HEAD:
        return pl.BlockSpec(param.shape, lambda i, b, h: (0,))
    extents = {"batch": None, "heads": None, "queries": queries, "keys": keys, "width": param.shape[-1],
               "band": param.shape[-1]}
    return pl.BlockSpec(axes.named(kind, extents),
                        lambda i, b, h: _block_of(kind, param, b, h, **{walked: i}))


def _block_of(kind: Kind, param: jax.Array, row, head, **walked) -> tuple:
    """Block index map for a parameter of `kind`, preserving broadcast axes via `shared_place`."""
    if kind in (Kind.QUERY, Kind.KEY, Kind.TILE, Kind.BAND):
        row, head = shared_place(param.shape, row, head)
    return axes.placed(kind, {"batch": row, "heads": head, **walked}, 0)


@overload
def forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
            *, scale: float | None = None, residuals: Literal[False] = False, natural: bool = NATURAL,
            interpret: bool = False, out_dtype=None, accurate: bool | None = None) -> jax.Array:
    ...


@overload
def forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
            *, scale: float | None = None, residuals: Literal[True] | Kept, natural: bool = NATURAL,
            interpret: bool = False, out_dtype=None, accurate: bool | None = None
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, Split]:
    ...


def forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
            *, scale: float | None = None, residuals: bool | Kept = False, natural: bool = NATURAL,
            interpret: bool = False, out_dtype=None, accurate: bool | None = None):
    """Run forward attention on the Pallas-Triton mainloop (`TritonForward`); `accurate`, the call's
    resolved form where it states one, else the run's (`bind_forward`)."""
    if reason := refused(spans, hooks):
        raise NotImplementedError(reason)
    _, run = bind_forward(query, key, value, spans, hooks, scale=scale, natural=natural,
                          out_dtype=out_dtype, residuals=_kept(residuals), interpret=interpret,
                          accurate=accurate)
    return run()


def bind_forward(query, key, value, spans, hooks, *, scale, natural, out_dtype, residuals: Kept,
                 interpret: bool = False, accurate: bool | None = None):
    """Bind the ordinary walk once for both admission and execution; `accurate`, the call's resolved form
    where it states one, else the run's (`generation.numerics`)."""
    query, key, hooks = prologues_taken(query, key, hooks)
    op, args, queries = _forward_call(query, key, value, spans, hooks, scale=scale, natural=natural,
                                     out_dtype=out_dtype)
    op = dataclasses.replace(op, accurate=accurate_form(accurate))
    bound = op.bind(*args, residuals=residuals, interpret=interpret)

    def unfitted(*, certified: bool):
        # A rare scaled walk must certify before tracing the common op.
        if certified:
            for rare in op.launched_ops(value.dtype)[1:]:
                ba = rare.bind(*args, residuals=residuals, interpret=interpret)
                if reason := _holding(rare, ba, "forward", certified=True):
                    return reason
        return _holding(op, bound, "forward", certified=certified)

    def run():
        return program.unpad_forward(op.run_bound(bound), residuals, queries, value.shape[-1])

    return unfitted, run


def _forward_call(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None,
                  *, scale: float | None, natural: bool, out_dtype=None) -> tuple[TritonForward, tuple, int]:
    """Build `(TritonForward, padded_args, queries)` for `bind_forward`."""
    hooks = Hooks() if hooks is None else hooks
    call = padded_call(query, key, value, spans, hooks, BLOCK)
    m0, total0, acc0 = call.initial(hooks.initial, algebra.LEAST) or (None, None, None)
    op = TritonForward(**program.forward_options(query, spans, hooks, scale, natural, out_dtype,
                                                  call.value.shape[-1]),
                       largest=algebra.largest_of(value.dtype, hooks))
    return op, (call.query, call.key, call.value, call.start, call.end, call.query_ids, call.key_ids,
                call.score_params, call.output_params, m0, total0, acc0), call.queries


def _issued(a: jax.Array, b: jax.Array, *, interpret: bool, accurate: bool = False) -> jax.Array:
    """Issue a backward tensor-core product, narrowing fp32 weights/cotangents via `cotangent_product`."""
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
               split: bool, accurate: bool, interpret: bool, offset: bool = False):
    refs = list(refs)
    id_refs = [refs.pop(0), refs.pop(0)] if ids else []
    (query_ref, key_ref, value_ref, dout_ref, peak_ref, total_ref, initial_ref, maximum_ref, index_ref,
     anchor_value_ref, shift_ref) = (refs.pop(0) for _ in range(11))
    # The forward's split sums and denominator, where it gives them (`gradient.split_delta`).
    split_refs = [refs.pop(0) for _ in range(4 if split else 0)]
    offset_ref = refs.pop(0) if offset else None
    score_refs = [refs.pop(0) for _ in score_kinds]
    block_q = query_ref.shape[0]
    head = pl.program_id(2)
    q_pos = pl.program_id(0) * block_q + jnp.arange(block_q)[:, None]
    # The logits from the query taken by its power, as the forward took them (`prescale`).
    query, dout = by_power(query_ref[...], prescale), dout_ref[...]
    intervals = _intervals(start_ref, end_ref)
    query_ids = [ref[...] for ref in id_refs[:1]]

    def formed(index, *, slopes: bool = False):
        keys = pl.ds(index * block_k, block_k)
        k_pos = index * block_k + jnp.arange(block_k)[None, :]
        seen = _seen(k_pos, intervals, (query_ids[0][:, None], id_refs[1][keys][None, :]) if ids else None)
        return program.scored_keys(
            query, key_ref[keys, :], value_ref[keys, :], q_pos, k_pos, seen,
            _tile_params(score_refs, score_kinds, head, keys), dot=functools.partial(kernel_dot,
                                                                                     interpret=interpret),
            scale=scale if how.factor is None else 1.0, score_mod=score_mod, slopes=slopes)

    # The forward's split sums and denominator, where it gives them (`gradient.split_delta`).
    sums = tuple(ref[...] for ref in split_refs) if split else None
    found = program.dq_program(
        program.DqRows(query, dout, peak_ref[...], total_ref[...], initial_ref[...], maximum_ref[...],
                       index_ref[...], shift_ref[...], anchor_value_ref[...], sums,
                       None if offset_ref is None else offset_ref[...]),
        bounds_ref[0], bounds_ref[1], formed, score_mod=score_mod, score_kinds=score_kinds,
        prescale=prescale, grad_scale=grad_scale, how=how, accurate=accurate,
        dot=functools.partial(_issued, interpret=interpret),
        row_products=functools.partial(kernel_rows, interpret=interpret), keys=key_ref.shape[0],
        value_width=value_ref.shape[-1])
    for ref, part in zip(refs, (*found[:8], *found.written(score_kinds)), strict=True):
        ref[...] = part


def _dkv_kernel(ranges_ref, start_ref, end_ref, *refs, ids: bool, score_kinds: tuple[Kind, ...], score_mod,
                scale: float, prescale: float, grad_scale: float, how: algebra.Recompute, block_q: int,
                accurate: bool, interpret: bool):
    refs = list(refs)
    id_refs = [refs.pop(0), refs.pop(0)] if ids else []
    query_ref, key_ref, value_ref, dout_ref, peak_ref, total_ref, anchor_ref, delta_ref, index_ref = (
        refs.pop(0) for _ in range(9))
    score_refs = [refs.pop(0) for _ in score_kinds]
    # A tile parameter's gradient aliases a zero-filled input.
    dk_ref, dv_ref, *outputs = refs[sum(kind in TILED for kind in score_kinds):]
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
        stats = peak_ref[rows], total_ref[rows], anchor_ref[rows], delta_ref[rows]
        return program.scored_query(
            query, dout, key, q_pos, k_pos, seen, params, stats, index_ref[rows], score_mod=score_mod,
            dot=functools.partial(kernel_dot, interpret=interpret), prescale=prescale,
            scale=scale if how.factor is None else 1.0)

    def write(index, place, unused, piece):
        rows = pl.ds(index * block_q, block_q)
        ref = grad_refs[place]
        if score_kinds[place] is Kind.TILE:
            ref[rows, :] = piece
        else:
            origins = score_refs[pairs[place]]
            column, inside = band.band_column(origins[rows.start], keys.start, block_k, ref.shape[-1])

            @pl.when(inside)
            def store():
                ref[rows, pl.ds(column, block_k)] = piece

    dk, dv, grads = program.dkv_sums(
        formed, key, value, ranges_ref[0], ranges_ref[1], write, None,
        hooked=score_mod is not None, dropped=False, grad_scale=grad_scale, how=how, accurate=accurate,
        score_kinds=score_kinds, dot=functools.partial(_issued, interpret=interpret, accurate=accurate))
    dk_ref[...] = dk
    dv_ref[...] = dv
    for ref, grad in zip(grad_refs.values(), grads, strict=True):
        if grad is not None:
            ref[...] = grad


def _spans_specs(per_rows, whole, ids: bool, runs: int | None = None) -> list:
    """BlockSpecs for span starts/ends (with optional multi-run axis) and document ids."""
    bounds = per_rows if runs is None else _run_spec(per_rows, runs)
    return [bounds, bounds, *([per_rows, whole] if ids else [])]


def _run_spec(per_rows, runs: int):
    return pl.BlockSpec((*per_rows.block_shape, runs), lambda *grid: (*per_rows.index_map(*grid), 0))


def _intervals(start_ref, end_ref, rows: pl.Slice | None = None) -> tuple[tuple[jax.Array, jax.Array], ...]:
    """Read `(start, end)` span intervals for `rows` (each run loaded from its own column)."""
    taken = slice(None) if rows is None else rows
    if len(start_ref.shape) == 1:
        return ((start_ref[taken], end_ref[taken]),)
    return tuple((start_ref[taken, run], end_ref[taken, run]) for run in range(start_ref.shape[-1]))


def _seen(k_pos: jax.Array, intervals: tuple[tuple[jax.Array, jax.Array], ...], ids) -> jax.Array:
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
    two launches, dQ then dK/dV using the same softmax statistics.
    Returns the dQ launch's outputs, then the dK/dV launch's."""

    HOOKS = ("score_mod",)
    DIFFERENTIATED = True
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

    def _fwd(self, query, key, value, dout, start, end, query_ids, key_ids, score_params, peak, total,
             initial_term, maximum, key_index, anchor_value, shift, others, own, others_total, forward_total,
             offset, *, interpret: bool, config: BackwardTiles, return_residuals: bool = False):
        return program.backward_program(
            query, key, value, dout, start, end, query_ids, key_ids, score_params, peak, total,
            initial_term, maximum, key_index, anchor_value, shift, others, own, others_total, forward_total,
            offset, block_q=config.block_q, block_k=config.block_k, score_mod=self.score_mod,
            score_kinds=self.score_kinds, scale=self.scale, prescale=self.prescale, how=self.how,
            accurate=self.accurate, keep_sums=self.split,
            dq=functools.partial(_backward_launch, config=config, dq=True, interpret=interpret),
            dkv=functools.partial(_backward_launch, config=config, dq=False, interpret=interpret)), None

    def derived(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> BackwardTiles | None:
        """Its tiles from the facts (`_derived`): the dK/dV launch's keys held, the queries both launches
        walk, a program of either launch holding them."""
        return _derived(self, ba, target,
                        lambda rows, walk, warps: BackwardTiles(walk, rows, warps, STAGES, warps, STAGES),
                        held=ba.arguments["key"].shape[1], walked=ba.arguments["query"].shape[1])

    def staged_bytes(self, ba: tokamax.BoundArguments, config: BackwardTiles,
                     target: targets.GpuTarget) -> int:
        """Peak shared memory of the two independently scheduled launches."""
        return max(_backward_staging(ba, config, target, self.score_kinds, dq=dq).bytes
                   for dq in (True, False))

    def registers(self, ba: tokamax.BoundArguments, config: BackwardTiles) -> int:
        """The larger of the two launches' live fp32 words a thread across the walk: gradient accumulators,
        three score/weight/cotangent tiles, resident operands (`q`/`dO` in dQ, `k`/`v` in dKV), streamed
        operand tiles, and materialized `kernel_dot` products."""
        rows, keys = config.block_q, config.block_k
        query, value = ba.arguments["query"], ba.arguments["value"]
        width, value_width = query.shape[-1], value.shape[-1]
        tile = 3 * rows * keys
        if jnp.dtype(query.dtype) == jnp.float32:
            dq_words = rows * (3 * width + value_width) + keys * (width + value_width) + tile
            dkv_words = (3 * keys * (width + value_width) + rows * (width + value_width)
                         + keys * max(width, value_width) + tile)
        else:
            dq_words = 2 * rows * width + (rows + keys) * (width + value_width) // 2 + tile
            dkv_words = 3 * keys * (width + value_width) // 2 + tile
        return max(dq_words // (32 * config.dq_warps), dkv_words // (32 * config.dkv_warps))

    def eligible(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        return _eligible(ba, target)


def _backward_staging(ba: tokamax.BoundArguments, config: BackwardTiles, target: targets.GpuTarget,
                      score_kinds: tuple[Kind, ...], *, dq: bool) -> Staging:
    """Both walks stream the other operand and keep their own rows resident."""
    query, value = ba.arguments["query"], ba.arguments["value"]
    width, value_width = query.shape[-1], value.shape[-1]
    rows, keys = config.block_q, config.block_k
    held, step, stages = (rows, keys, config.dq_stages) if dq else (keys, rows, config.dkv_stages)
    staged = _Staged.of(target, query.dtype, held)
    elements = (held + staged.buffers(stages) * step) * (width + value_width)
    fp16 = jnp.dtype(query.dtype) == jnp.float16
    tiled = rows * keys
    if dq:
        if staged.fp32 or (not staged.warpgroup and rows < value_width):
            elements += tiled
        if fp16:
            elements += tiled
        if staged.tensor_memory:
            elements += keys * width + tiled
        whole = fp16 or staged.tensor_memory
        extra = staged.barrier_bytes(3)
    else:
        elements += tiled
        # Two interval bounds, five softmax rows, optional ids and per-query score parameters.
        words = 7 + (ba.arguments.get("query_ids") is not None) + score_kinds.count(Kind.QUERY)
        extra = 4 * words * (stages - 1) * rows
        whole = (jnp.dtype(query.dtype) != jnp.bfloat16 or staged.warpgroup
                 or "wgmma" in target.architecture.issuers)
        if whole:
            widest = rows * max(width, value_width, keys)
            extra += 4 * ((4 * tiled + 2 * widest) if fp16 else widest) + 8 * (stages - 1) * rows
    queried = _Staged.of(target, query.dtype, rows).tensor_memory
    extra += sum(_param_staged(kind, rows, keys, stages, tensor_memory=queried, summed=not dq)
                 for kind in score_kinds)
    return Staging(elements * jnp.dtype(query.dtype).itemsize + extra,
                   whole or any(kind in (Kind.KEY, *TILED) for kind in score_kinds))


def _per_row(query: jax.Array, param: jax.Array) -> outputs.Output:
    """A score hook parameter's gradient, fp32, a batch row's and query head's apiece (`outputs.Output`):
    the query's rows and heads, then the parameter's own axes, whatever rows and heads it shares
    (`template.gradients` sums those, `hook_gradient`)."""
    return outputs.output(jnp.float32, outputs.axis(query, 0), outputs.axis(query, 2),
                          *(outputs.axis(param, index) for index in range(2, param.ndim)))


def _geometry(query, key, value):
    batch, queries, heads, width = query.shape
    keys, kv_heads, value_width = key.shape[1], key.shape[2], value.shape[-1]
    return batch, queries, heads, width, keys, value_width, heads // kv_heads


def _backward_launch(query, key, value, dout, *statistics, spans, score_params, blocks, score_kinds,
                     block_q: int, block_k: int, config: BackwardTiles, dq: bool, interpret: bool,
                     offset=None, **options):
    """Tile one axis and expose the full other axis to the resident program."""
    from jax.experimental.pallas import triton as plgpu

    batch, queries, heads, width, keys, value_width, group = _geometry(query, key, value)
    # Its spans' bits none: the mainloop refuses a call of packed keys (`refused`).
    start, end, query_ids, key_ids, _ = spans
    ids = query_ids is not None
    q, k = (block_q, keys) if dq else (queries, block_k)
    bounds = (blocks.lo, blocks.hi) if dq else (blocks.q_lo, blocks.q_hi)
    q_span = pl.BlockSpec((None, q), lambda i, b, h: (b, i if dq else 0))
    k_span = pl.BlockSpec((None, k), lambda i, b, h: (b, 0 if dq else i))
    per_head = pl.BlockSpec((None, None, q), lambda i, b, h: (b, h, i if dq else 0))
    q_value = _tensor_spec(q, value_width, fixed=not dq)
    inputs = [pl.BlockSpec((None, None, 2), lambda i, b, h: (b, i, 0)),
              *_spans_specs(q_span, k_span, ids, start.shape[2] if start.ndim == 3 else None),
              _tensor_spec(q, width, fixed=not dq), _tensor_spec(k, width, fixed=dq, group=group),
              _tensor_spec(k, value_width, fixed=dq, group=group), q_value, *[per_head] * 5]
    arrays = [jnp.stack(bounds, axis=-1).astype(jnp.int32), start, end,
              *([query_ids, key_ids] if ids else []), query, key, value, dout]
    rows, positions, heads_of, depth = (outputs.axis(query, index) for index in range(4))
    aliases = {}
    if dq:
        *stats, sums = statistics
        arrays.extend(stats)
        inputs.extend((q_value, per_head))
        if sums is not None:
            inputs.extend((pl.BlockSpec((None, None, q, value_width), lambda i, b, h: (b, h, i, 0)),
                           per_head, per_head, per_head))
            arrays.extend(sums)
        if offset is not None:
            inputs.append(per_head)
            arrays.append(offset)
        shapes = [outputs.output(jnp.float32, rows, positions, heads_of, depth),
                  *[outputs.output(jnp.float32, rows, heads_of, positions)] * 6,
                  outputs.output(jnp.int32, rows, heads_of, positions)]
        specs = [_tensor_spec(q, width), *[per_head] * 7]
        options.update(block_k=block_k, split=sums is not None, offset=offset is not None)
        count, warps, stages = queries // q, config.dq_warps, config.dq_stages
    else:
        arrays.extend(statistics)
        shapes = [outputs.output(jnp.float32, rows, outputs.axis(key, 1), heads_of, outputs.axis(x, 3))
                  for x in (query, value)]
        specs = [_tensor_spec(k, width), _tensor_spec(k, value_width)]
        options.update(block_q=block_q)
        count, warps, stages = keys // k, config.dkv_warps, config.dkv_stages
    arrays.extend(score_params)
    inputs.extend(_param_spec(kind, param, q, k, walked="queries" if dq else "keys")
                  for param, kind in zip(score_params, score_kinds, strict=True))
    for param, kind in zip(score_params, score_kinds, strict=True):
        if kind not in (DQ_GRADS if dq else DKV_GRADS):
            continue
        if kind is Kind.HEAD:
            shapes.append(outputs.output(jnp.float32, positions // q, rows, heads_of, 1))
            specs.append(pl.BlockSpec((None, None, None, 1), lambda i, b, h: (i, b, h, 0)))
            continue
        shapes.append(_per_row(query, param))
        if kind in TILED:
            # Each key program writes only the query rows it reaches.
            spec = (pl.BlockSpec((None, None, q, k), lambda i, b, h: (b, h, 0, i)) if kind is Kind.TILE
                    else pl.BlockSpec((None, None, q, param.shape[-1]), lambda i, b, h: (b, h, 0, 0)))
            aliases[len(arrays)] = len(specs)
            inputs.append(spec)
            arrays.append(launches.filled((batch, heads, *param.shape[2:]), jnp.float32, query, dout, rows=0))
        else:
            spec = per_head if dq else pl.BlockSpec((None, None, k), lambda i, b, h: (b, h, i))
        specs.append(spec)
    kernel = functools.partial(_dq_kernel if dq else _dkv_kernel, ids=ids, score_kinds=score_kinds,
                               interpret=interpret, **options)
    return tuple(launches.pallas_call(
        kernel, grid=(count, batch, heads), in_specs=inputs, out_specs=specs, out_shape=shapes,
        input_output_aliases=aliases, interpret=interpret, name="attention_dq" if dq else "attention_dkv",
        compiler_params=plgpu.CompilerParams(num_warps=warps, num_stages=stages))(*arrays))


def bind_backward(query, key, value, spans, hooks, dout, *, residuals, scale, natural, accurate,
                  rounded, interpret, offset, split=True):
    """Bind exactly the launch whose fit the route checks, including optional row offsets."""
    arrays, params, finish = program.bind_backward(
        functools.partial(forward, scale=scale, residuals=Kept.SPLIT, natural=natural, interpret=interpret,
                          accurate=accurate),
        query, key, value, spans, hooks, dout, residuals, block=BLOCK, scale=scale, rounded=rounded,
        offset=offset, accurate=accurate)
    how = program.recompute_for(params["scale"], params["score_mod"], natural=natural,
                                initial=hooks is not None and hooks.initial is not None,
                                prescale=params["prescale"])
    split = split or algebra.headroom(value.dtype) or not spans.excluded
    op = TritonBackward(**params, split=split, how=how, accurate=accurate)
    bound = op.bind(*arrays, interpret=interpret)
    return functools.partial(_holding, op, bound, "backward"), lambda: finish(op.run_bound(bound))


def backward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None,
             dout: jax.Array, *, residuals: tuple[jax.Array, jax.Array, jax.Array, Split] | None = None,
             split: bool = True, scale: float | None = None, natural: bool = NATURAL,
             accurate: bool = ACCURATE, interpret: bool = False, rounded: bool = True,
             offset: jax.Array | None = None) -> Gradients:
    """Run backward attention on the Pallas-Triton mainloop (`TritonBackward`)."""
    if reason := refused(spans, hooks):
        raise NotImplementedError(reason)
    _, run = bind_backward(query, key, value, spans, hooks, dout, residuals=residuals, split=split,
                           scale=scale, natural=natural, accurate=accurate, interpret=interpret,
                           rounded=rounded, offset=offset)
    return run()
