"""A `CausalTransformer`'s head: the modules it builds past the final norm (`build`: `lm_head`, the
head transform, the head bias and the continuum levels), the fp32 logits over final states, the matrix
they contract (`head_table`, `output_table`, `vocabulary_rows`) and what bounds a slot loss's curvature
in them (`bounds`). The decoder's methods of these names read them here, within its scope."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.nn.continuum import HeadTerms, HeadTransform, _head_growth, _squared_norm, continuum_modules
from dew.nn.dense import Dense, packed_ternary, watched_or_owned

from ..activations import _SLOPES, UNGATED, ungated_activation
from ..blocks import normal_kernel
from ..copies import copied, read_narrow, stored as is_stored
from ..kernels import projections
from ..ngpt import gain
from ..norms import NormSite
from ..numerics import output_dtype
from ..precision import (
    at_least_fp32,
    capped_logits,
    float32_dot_general,
    head_dot_general,
    head_product,
    read_codes,
    rounds_to_bf16,
    scaled_logits,
)
from ..protocols import COPIES, BoundedNorm, OutputTable, Projection, QuantizesInputs
from ..sharding import LogicalAxes, declared
from .decoder_block import decoder_norm

if TYPE_CHECKING:
    from .causal_transformer import CausalTransformer

HEAD_AXES: dict[str, LogicalAxes] = {"lm_head": ("embed", "vocab"), "head_bias": ("vocab",)}
"""The logical axes of the head's own parameters, by name, as `build` declares them where it makes them."""


def build(decoder: CausalTransformer, projections) -> None:
    """The head's modules past the final norm, which the decoder's setup builds: `lm_head` where the
    embeddings are not tied, the continuum levels, the head transform's map and norm, and the head bias."""
    if not decoder.tie_embeddings and decoder.vocab_head:
        decoder.lm_head = Dense(
            features=projections['lm_head'][1], use_bias=False, dtype=at_least_fp32(decoder.dtype),
            precision=decoder.precision,
            dot_general=head_dot_general(decoder.dtype, decoder.precision),
            kernel_axes=HEAD_AXES['lm_head'], name='lm_head', **normal_kernel(decoder.initializer_range))
    if decoder.continuum is not None:
        decoder.continuum_level = continuum_modules(decoder.continuum, decoder.emb_features, decoder.dtype,
                                                 decoder.precision)
    if decoder.head_transform is not None:
        decoder.head_dense = Dense(
            projections['head_dense'][1], use_bias=False, dtype=decoder.dtype, precision=decoder.precision,
            name='head_dense', **normal_kernel(decoder.initializer_range), dot_general=float32_dot_general)
        decoder.head_norm = decoder_norm(
            decoder.norm_type, epsilon=decoder.norm_eps, bias=decoder.norm_bias,
            scale_offset=decoder.scale_offset, scale_after_cast=decoder.scale_after_cast,
            dtype=decoder.dtype, precision=decoder.precision, specs=decoder.norms)(name=NormSite.HEAD)
    if decoder.head_bias:
        decoder.head_bias_value = decoder.param(
            'head_bias', declared(nn.initializers.zeros_init(), HEAD_AXES['head_bias']),
            (decoder.vocab_size,), jnp.float32)


def token_gains(decoder: CausalTransformer) -> jax.Array | None:
    """nGPT's fp32 per-token gain on the logits, past the head's product; None without one."""
    return None if decoder.ngpt is None else gain(decoder.logit_scale, decoder.ngpt.logits, decoder.dtype)


def bounds(decoder: CausalTransformer, states) -> HeadTerms:
    """What bounds a slot loss's curvature and slope in the `states` `head_logits` reads (`HeadTerms`):
    the bound rows (`vocabulary_rows`), softcap and transform, its norm read at the states
    (`BoundedNorm`), each kernel as Qwix's rounding can grow it (`_head_growth`)."""
    table = head_table(decoder)
    projection = table.projection
    maps = {None if decoder.tie_embeddings else "lm_head": jnp.shape(table.rows())[-1],
            **({} if projection is None else {"project_out": jnp.shape(projection.kernel)[0]}),
            **({} if decoder.head_transform is None else {"head_dense": decoder.emb_features})}
    growth = _head_growth(decoder, maps, decoder.dtype or states.dtype)
    logits = growth[None if decoder.tie_embeddings else "lm_head"]
    squared = jnp.square(logits) * _squared_norm(jnp.asarray(vocabulary_rows(decoder)))
    if projection is not None and logits * growth["project_out"] > 1:
        # Two rounded matrices' product, bounded by their norms'.
        squared = (jnp.square(logits * growth["project_out"]) * _squared_norm(table.rows())
                   * _squared_norm(projection.kernel))
    if decoder.head_transform is None:
        return HeadTerms.of(squared, decoder.final_logit_softcap, jnp.zeros_like(states[..., 0]))
    if not isinstance(decoder.head_norm, BoundedNorm):
        raise ValueError(f"a damped step bounds a head transform's curvature through its norm's "
                         f"derivatives, which {type(decoder.head_norm).__name__} bounds none of")
    dense = decoder.applied_kernel("head_dense")
    spread = decoder.head_norm.spread(ungated_activation(decoder.head_transform, decoder.head_dense(states)))
    return HeadTerms.of(squared, decoder.final_logit_softcap, spread, HeadTransform.of(
        _SLOPES[UNGATED[decoder.head_transform]], growth["head_dense"] * jnp.sqrt(_squared_norm(dense)),
        decoder.head_norm.derivative_bounds(dense.shape[-1])))


def head_logits(decoder: CausalTransformer, x):
    """The fp32 head over states past the continuum levels (`continuum_states`), or final states: its
    scores (`head_scores`) under the final logit cap, in the run's output dtype."""
    logits, computed = _scored_logits(decoder, x)
    # Returned in the run's output dtype (`output_dtype`), past the fp32 gains, bias and cap.
    return capped_logits(logits, decoder.final_logit_softcap).astype(
        output_dtype(computed if decoder.dtype is None else decoder.dtype))


def head_scores(decoder: CausalTransformer, x) -> jax.Array:
    """The head's scores of `x` before the final logit cap, in at least fp32: what a drafter sums its own
    scores with before it caps them (`dew.nn.block_draft.draft`)."""
    return _scored_logits(decoder, x)[0]


HEADLESS = ("this decoder keeps no vocabulary head (its release reads its final states by a readout of its "
            "own, `CausalTransformer.vocab_head`): it scores no vocabulary")
"""Why a decoder keeping no vocabulary head scores none, generates nothing and is written in no format."""


def _headed(decoder: CausalTransformer) -> None:
    """Refuse a decoder keeping no vocabulary head (`vocab_head`) whatever reads one."""
    if not decoder.vocab_head:
        raise ValueError(HEADLESS)


def _scored_logits(decoder: CausalTransformer, x) -> tuple[jax.Array, jnp.dtype]:
    """The head's scores of `x` with its gains and bias, before the cap, and the dtype its product
    computed in."""
    _headed(decoder)
    # A stream-width transform reads the final states before `project_out` takes them to the table's.
    if decoder.head_transform is not None:
        x = decoder.head_norm(ungated_activation(decoder.head_transform, decoder.head_dense(x)))
    if decoder.embedding_features is not None:
        x = decoder.project_out(x)
    # fp32 logits whose product follows the compute dtype
    # (`dew.nn.precision.head_product`, the chunked loss's arithmetic).
    width = decoder.logits_width
    scales = None
    if decoder.tie_embeddings:
        # The table as the product contracts it: a table held as its rows' codes, the codes, widened where
        # the product reads them (`read_codes`), each row's scale past it (`TokenEmbedding.contracted`,
        # `_gains`).
        table, scales = decoder.embed_tokens.contracted()
        # The product's operands the model's compute dtype's, whatever the states arrive in (a loop's wide
        # final states), as the untied head's and the output table's (`head_table`) take them.
        compute = x.dtype if decoder.dtype is None else decoder.dtype
        if scales is not None:
            table = read_codes(table)
        elif rounds_to_bf16(compute, decoder.precision):
            # The product's bf16 operand, through the step's copy where it holds one (`copies.read_narrow`).
            table = read_narrow(decoder.embed_tokens, 'embedding', table, jnp.bfloat16)
        logits = head_product('...d,vd->...v', x, table[:width], decoder.precision, compute=compute)
    elif decoder.lm_head.features == width or not _scored_alone(decoder):
        # Every column the head stores, its first `width` scored (`output_vocab`).
        logits = decoder.lm_head(x)[..., :width]
    else:
        # Its first `width` columns alone contracted, by the layer's own promotion and product (its
        # `dot_general`): a stored column past them, finite in fp32 and inf in the bf16 product's operands,
        # would meet its zero cotangent in the states' pullback as inf times zero (row 13135).
        head = decoder.lm_head
        kernel = decoder.applied_kernel("lm_head")
        if head.dtype is not None:
            kernel = read_narrow(head, 'kernel', kernel, head.dtype)
        states, kernel, _ = head.promote_dtype(x, kernel[:, :width], None, dtype=head.dtype)
        logits = head.dot_general(states, kernel, (((states.ndim - 1,), (0,)), ((), ())),
                                  precision=head.precision)
    # The head's own dtype stands for the compute's where the model states none (a float64 truth's).
    computed, logits = logits.dtype, logits.astype(at_least_fp32(logits.dtype))
    return scaled_logits(logits, _scored(_gains(decoder, scales), width),
                         _scored(decoder.head_bias_value if decoder.head_bias else None, width)), computed


def _gains(decoder: CausalTransformer, scales: jax.Array | None) -> jax.Array | None:
    """Each token's factor on its logit past the head's product: nGPT's gain (`token_gains`), times, where a
    tied table is held as its rows' codes, its row's scale (`scales`, `TokenEmbedding.contracted`)."""
    gains = token_gains(decoder)
    return gains if scales is None else scales if gains is None else gains * scales


def _scored_alone(decoder: CausalTransformer) -> bool:
    """Whether the untied head's call is its kernel's plain product, which `head_logits` takes over the
    scored columns alone: not at init, which creates the kernel, nor where the layer holds more than its
    kernel (an adapter's factors, a packed kernel's codes, a recipe's amax history) or another computes or
    watches the call (`watched_or_owned`: an adapter's or a checkpoint quantization's interceptor, Qwix, a
    capture of its output), nor over rounded operands (`linear_product`)."""
    if decoder.is_initializing():
        return False
    head = decoder.lm_head
    # The step's compute copy of the kernel (`COPIES`) is the kernel's, read where the call reads it.
    held = {collection: set(leaves) for collection, leaves in head.variables.items() if collection != COPIES}
    return (held == {"params": {"kernel"}} and not watched_or_owned(head)
            and decoder.linear_product("lm_head"))


def head_layer_names(decoder: CausalTransformer) -> tuple[str, ...]:
    """The dense submodules `output_table` reads as a single matrix product."""
    return (
        *([] if decoder.tie_embeddings else ["lm_head"]),
        *([] if decoder.embedding_features is None else ["project_out"]),
    )


def static_output_table(decoder: CausalTransformer) -> bool:
    """Whether `decoder`'s architecture and static wrappers admit an `OutputTable` matrix head
    (shared by `output_table` and `decoder_counts.selected_logits_flops`)."""
    if not decoder.vocab_head or decoder.head_transform is not None or decoder.continuum is not None:
        return False
    names = head_layer_names(decoder)
    if not names:
        return True
    for cls in type(decoder).__mro__:
        if "_dew_input_quantization" in vars(cls):
            wrapper = cls._dew_wrapper()
            if any(name in wrapper.frozen_fp8 for name in names):
                return False
    return True


def variables_admit_output_table(decoder: CausalTransformer, variables: Mapping) -> bool:
    """Whether `variables` keeps `decoder`'s head layers as plain `params/<layer>/kernel` matrices
    (not frozen FP8, packed ternary, or adapted), matching `output_table`'s runtime check."""
    from dew.batch import FROZEN
    from dew.nn.kernels.formats import TernaryWeights
    from dew.quantization import QUANTIZATION

    if not static_output_table(decoder):
        return False
    params = variables.get("params", {})
    frozen = variables.get(FROZEN, {})
    quant = variables.get(QUANTIZATION, {})
    for name in head_layer_names(decoder):
        keys: set[str] = set()
        if isinstance(params, Mapping) and isinstance(params.get(name), Mapping):
            keys.update(params[name])
        if isinstance(frozen, Mapping) and isinstance(frozen.get(name), Mapping):
            keys.update(frozen[name])
        if keys != {"kernel"}:
            return False
        layer_quant = quant.get(name) if isinstance(quant, Mapping) else None
        if isinstance(layer_quant, Mapping) and isinstance(layer_quant.get("kernel"), TernaryWeights):
            return False
    return True


def output_table(decoder: CausalTransformer) -> OutputTable | None:
    """Return the head as the matrix `logits_from_hidden` contracts, read from the bound variables
    (`head_table`). None where no matrix alone is the head: no head (`vocab_head`), past a `head_transform`
    or a continuum
    level, or where `lm_head`'s or `project_out`'s parameters are not its kernel alone: `dew.lora`'s
    factors beside it, which its interceptor adds, or no kernel, a frozen FP8 layer's; or where it serves a
    packed ternary kernel (`dense.packed_ternary`)."""
    if not static_output_table(decoder):
        return None
    layers = [getattr(decoder, name) for name in head_layer_names(decoder)]
    if any(set(layer.variables.get("params", {})) != {"kernel"} or packed_ternary(layer)
           for layer in layers):
        return None
    return head_table(decoder)


def vocabulary_rows(decoder: CausalTransformer) -> jax.Array:
    """Each vocabulary token's `[features]` row of the head (`OutputTable.rows`) where no exact
    table is: past a `head_transform` the matrix's, with an adapter on the head as it updates them
    (`applied_kernel`), and past an embedding's own width in the stream's, through `project_out`."""
    _headed(decoder)
    table = head_table(decoder)
    rows = table.rows()
    return rows if table.projection is None else rows @ table.projection.kernel.T.astype(rows.dtype)


def quantizer(decoder: CausalTransformer, layer: nn.Module):
    """A checkpoint's quantizer of `layer`'s input, None where the model computes under none."""
    return decoder.input_quantizer(layer) if isinstance(decoder, QuantizesInputs) else None


def head_table(decoder: CausalTransformer) -> OutputTable:
    """The head's matrix, as `lm_head`'s call multiplies by it (`applied_kernel`) or the tied
    embeddings, whole (`OutputTable.scored` its first `logits_width` rows where it scores fewer), with
    `logits_from_hidden`'s scale, bias, softcap, precision and compute dtype, a checkpoint's quantizer of its
    input, and `project_out` before it past an embedding's own width (`Projection`)."""
    width = decoder.logits_width
    matrix, scales = (decoder.embed_tokens.contracted() if decoder.tie_embeddings
                      else (decoder.applied_kernel("lm_head"), None))
    stored = matrix.shape[0 if decoder.tie_embeddings else 1]
    projection = None if decoder.embedding_features is None else Projection(
        decoder.applied_kernel("project_out"), decoder.precision, compute=decoder.dtype,
        input_quantizer=quantizer(decoder, decoder.project_out),
        path=projections.kernel_path(decoder.project_out))
    narrowed = _narrowed(decoder) if scales is None else None
    copy = None if narrowed is None or decoder.dtype is None else copied(*narrowed, matrix, decoder.dtype)
    return OutputTable(matrix, decoder.tie_embeddings,
                       _scored(decoder.head_bias_value if decoder.head_bias else None, width),
                       decoder.final_logit_softcap, decoder.precision, compute=decoder.dtype,
                       input_quantizer=(None if decoder.tie_embeddings
                                        else quantizer(decoder, decoder.lm_head)),
                       scale=_scored(_gains(decoder, scales), width), projection=projection,
                       scored=None if width == stored else width, copy=copy,
                       stored=narrowed is not None and is_stored(*narrowed, matrix))


def _narrowed(decoder: CausalTransformer) -> tuple[nn.Module, str] | None:
    """The module and name of the head's matrix where its output table's product reads it narrowed to its
    bf16 operands (`copies.read_narrow`: the step's copy where it holds one, else its cast under
    `NARROW_READ`, its gradient rounded at the read as the cast's), as the scores read it (`_scored_logits`):
    the tied embeddings', read in the decoder's compute dtype. None for an untied head, whose layer computes
    in at least fp32 (`build`): its product rounds its fp32 table to bf16 operands itself and sums the
    table's gradient at fp32 (`precision.bf16_dot_general`), the master's own with a copy or without, in its
    call (`lm_head`), its scored columns' product and a chunked or fused loss's table alike (row 16777)."""
    return (decoder.embed_tokens, 'embedding') if decoder.tie_embeddings else None


def _scored(per_token: jax.Array | None, width: int) -> jax.Array | None:
    """A per-token term of the head (its bias, its gains) over the tokens it scores, its first `width`."""
    return None if per_token is None else per_token[..., :width]
