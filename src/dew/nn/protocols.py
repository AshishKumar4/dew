"""What a model can be asked for, as structural protocols.

An objective, a task or a server reads a model through these capabilities
instead of asking which class it is. A model has a capability by defining
the method; there is no Dew base class to inherit and no wrapper around a
model. A caller checks one with `isinstance(model, Logits)` and calls it
through Flax's own `apply`, with `rngs` and `mutable` passed to `apply`:

    logits = model.apply(variables, tokens, method='logits')
    states = model.apply(variables, tokens, train=True, method='hidden_states',
                         rngs={'dropout': key})
    table = model.apply(variables, method='output_table')

`Logits` and `HiddenStates` are token models' full-sequence reads, with no
cache: a call writes no `cache` collection, and `TokenModel` says whether
those states attend causally and names the id masked diffusion corrupts
tokens to. `DenoisingModel` is the call every image and video
denoiser already has, the raw network that `dew.diffusion.process.Denoiser`
wraps into a prediction a solver steps with. `AffineHead` and
`LogitsFromHidden` let a loss score the vocabulary without a second trunk
pass: `output_table` gives the matrix a tiled loss contracts in place of the
logits, and `logits_from_hidden` is the exact head for a head no matrix alone
gives.
`DenoisingModel` is an annotation only: every Flax module has a `__call__`, so
an `isinstance` check on it would hold for any model. `RequiresText`,
`IntervalModel` and `TimeScaled` are what a denoiser declares about the
text and time it reads.

The serving and training hooks are read off the model itself, not through
`apply`, from the layers it declares; a wrapper answers for its decoder.

The keywords a model takes past its tokens are `ModelKwarg` values:
`ModelInputs.kwargs()` gives a request's token fields and conditioning, and
callers add flags and absent values.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Literal, NamedTuple, Protocol, Self, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct
from flax.typing import Dtype, PrecisionLike, VariableDict
from jax.typing import DTypeLike

from dew.batch import thaw
from dew.layout import Coordinates
from dew.nn.inputs import ModelKwarg
from dew.nn.kernels.formats import CodedRows
from dew.nn.precision import (
    capped_logits,
    exact_float32,
    head_product,
    rounds_to_bf16,
    scaled_logits,
    widened,
)

if TYPE_CHECKING:
    from flax.core import FrozenDict
    from flax.linen.module import Interceptor

    from dew._records import JSON
    from dew.lora import _Bound
    from dew.nn.attention_residuals import AttentionResiduals
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.backbones.decoder_stack import DecoderBank, Loop, StackView
    from dew.nn.coded_rows import ExpertForms
    from dew.nn.continuum import HeadTerms, LevelTerms
    from dew.nn.cross_attention import CrossBlocks
    from dew.nn.cross_pass import CrossPass
    from dew.nn.dex import DifferentialExtension
    from dew.nn.dit import TextContext
    from dew.nn.flops import ConditionWork
    from dew.nn.hyper_connections import HyperConnections
    from dew.nn.inputs import DenoisingCondition
    from dew.nn.kv_cache import KVCache
    from dew.nn.norms import NormBounds
    from dew.quantization import InputQuantizer

__all__ = [
    "Adapted",
    "AffineHead",
    "BlockDenoiser",
    "BlockDrafting",
    "Bounded",
    "CacheCapacity",
    "Capability",
    "Counted",
    "CountedCondition",
    "CountedConditionLayout",
    "CountedConditionedSpatial",
    "CountedDecisions",
    "CountedImages",
    "CountedLogits",
    "CountedLogitsTraining",
    "CountedMatrixUsage",
    "CountedMultimodal",
    "CountedParameters",
    "CountedPredictionParameters",
    "CountedPredictionTraining",
    "CountedPredictions",
    "CountedSelectedLogits",
    "CountedSelectedLogitsTraining",
    "CountedSequences",
    "CountedSpatial",
    "CountedTraining",
    "CountedVideo",
    "DecoderTraining",
    "Decoding",
    "DenoisingModel",
    "DrawsAlone",
    "Exposing",
    "Generating",
    "HiddenStates",
    "HiddenWidth",
    "HookedDecoder",
    "IntervalModel",
    "Lacks",
    "LayerScalars",
    "LayerStates",
    "Layered",
    "Logits",
    "LogitsFromHidden",
    "Looping",
    "MediaWrapper",
    "MergedCapacity",
    "ModelKwarg",
    "OutputTable",
    "Predicting",
    "PredictsSparsely",
    "ProjectionGroup",
    "ProjectsParameters",
    "QuantizesInputs",
    "ReadsClips",
    "ReadsReference",
    "ReadsRows",
    "ReadsTrain",
    "Recomputing",
    "RematChoosing",
    "RequiresText",
    "Selective",
    "Serving",
    "StagedStacks",
    "TimeScaled",
    "TokenModel",
    "TritonGemm",
    "VisitDrafting",
    "VocabularyRows",
    "label_logits",
]


type Capability = Literal["logits", "causal", "bidirectional", "packing", "cache", "interval", "guided",
                          "features", "canvas"]
"""What a consumer can need of a model past its protocols' presence: its logits (`Logits`, or states
through a head), causal or bidirectional attention (`TokenModel.causal`), packed rows apart, a token
by token decode cache (`Decoding`), an interval's duration (`IntervalModel`), a guidance input, block
outputs a discriminator reads, or a canvas against a committed cache (`BlockDenoiser`)."""


class Lacks(TypeError, ValueError):
    """A consumer's refusal of a model for a capability it lacks, raised where the consumer first
    reads it: as it admits the model, or in the step that reads it. `capability` names what it
    lacks, so a caller tells the refusal from any other error by that and not by the message. A
    TypeError, as a model of the wrong kind, and a ValueError, as one configured otherwise, as numpy's
    `AxisError` is both of its errors."""

    def __init__(self, capability: Capability, message: str):
        super().__init__(message)
        self.capability = capability

    def __reduce__(self):
        # Rebuilt from its own fields, as a pickle or a process boundary carries it.
        return type(self), (self.capability, self.args[0])


@struct.dataclass
class Projection:
    """A bias-free linear map the final states take before a vocabulary matrix meets them
    (`OutputTable.projection`): an embedding of its own width's `project_out` (OPT-350m's), its
    `kernel` `[features, width]` as the layer multiplies by it (an adapter's update included), after a
    checkpoint's quantizer of the layer's input, its operands promoted to `compute` as the layer
    promotes them and multiplied at `precision` by the layer's own plain product (`dense.plain_product`:
    the GEMM template's route, the fp32 sum taken in float64 on a CPU under Dew's tests)."""

    kernel: jax.Array
    precision: PrecisionLike = struct.field(pytree_node=False, default=None)
    compute: DTypeLike | None = struct.field(pytree_node=False, default=None)
    input_quantizer: InputQuantizer | None = None
    path: tuple | None = struct.field(pytree_node=False, default=None)
    """The variables path of the layer's kernel (`projections.kernel_path`), by which a mesh splitting the
    rows places it per shard (`dense.plain_product`)."""

    def __call__(self, hidden: jax.Array) -> jax.Array:
        """`hidden` `[..., features]` projected to `[..., width]`."""
        from dew.nn.coded_rows import rows_dot_general
        from dew.nn.dense import plain_product

        product, rounds = plain_product(self.path), self.input_quantizer
        if rounds is not None and rounds.kind == "fp8_rows":
            product = functools.partial(rows_dot_general, rounds.rows, None)
        elif rounds is not None:
            hidden = rounds.qdq(hidden)
        dtype = jnp.result_type(hidden, self.kernel) if self.compute is None else self.compute
        return product(hidden.astype(dtype), self.kernel.astype(dtype),
                       (((jnp.ndim(hidden) - 1,), (0,)), ((), ())), precision=self.precision)


@struct.dataclass
class OutputTable:
    """A vocabulary head as a matrix a loss contracts: `matrix` as the tree
    stores it, `[vocab, features]` when `vocab_major` and `[features, vocab]`
    otherwise, an optional fp32 `[vocab]` `scale` multiplying the product
    (nGPT's per-token logit gain) and `bias` added after it, the `softcap`
    applied last, and the `precision` the product runs at. `compute`, the
    model's compute dtype, decides the product's operands
    (`dew.nn.precision.head_product`; the states' dtype where None), a bf16
    product's logits its fp32 sums where `wide`, else rounded to bf16, and an
    `input_quantizer` rounds the states first as a checkpoint's head input
    quantization does. Where the matrix is an embedding's own width, the states
    reach it through a `projection` first (`Projection`), so every reader of
    the states the product takes (`states`) reads them at the matrix's width.

    Contracting the model's final states with it (`logits`) reproduces the
    model's own logits, scale, bias, softcap and any adapter on the head
    included. Where no matrix does, `output_table` returns None, and the
    logits come from `logits_from_hidden` or `logits` instead. A head scoring
    the first `scored` of the matrix's rows alone (`CausalTransformer.output_vocab`)
    keeps the matrix whole, the stored parameter itself, and contracts those rows
    alone (`scored_matrix`); its `scale` and `bias` are theirs. A tied table held as its rows' codes
    (`formats.CodedRows`, a frozen table's) stays so, where it lies: a read of some columns decodes those
    rows alone (`columns`), a product over every row decodes the table once (`decoded`), its operands then
    the decoded rows' rounding (row 19631).
    """

    matrix: jax.Array | CodedRows
    vocab_major: bool = struct.field(pytree_node=False)
    bias: jax.Array | None = None
    softcap: float | None = struct.field(pytree_node=False, default=None)
    precision: PrecisionLike = struct.field(pytree_node=False, default=None)
    compute: DTypeLike | None = struct.field(pytree_node=False, default=None)
    input_quantizer: InputQuantizer | None = None
    scale: jax.Array | None = None
    projection: Projection | None = None
    scored: int | None = struct.field(pytree_node=False, default=None)
    wide: bool = struct.field(pytree_node=False, default=False)
    copy: jax.Array | None = None
    """The step's compute copy of `matrix` where it holds one (`dew.nn.copies.copied`), which a product
    rounding the matrix to its dtype reads in its place (`product_matrix`): a head's that reads its matrix
    narrowed (a tied embedding's, `dew.nn.backbones.decoder_head._narrowed`); None for one that reads it as
    stored, its product's gradient the master's at fp32 (an untied head's)."""
    stored: bool = struct.field(pytree_node=False, default=False)
    """Whether `matrix` is its parameter as stored (`dew.nn.copies.stored`) in a head that reads it narrowed,
    which a product rounding it reads narrowed as a copy would be made of it (`NARROW_READ`), where it holds
    no copy."""

    def with_matrix(self, matrix: jax.Array) -> Self:
        """The table over `matrix` in place of its own: no copy of its own matrix is `matrix`'s (`copy`),
        nor is `matrix` its parameter as stored (`stored`), so no product reads its old matrix's copy."""
        return dataclasses.replace(self, matrix=matrix, copy=None, stored=False)

    def decoded(self) -> Self:
        """The table as its products over every row read it (`decoded_matrix`): a matrix held as its rows'
        codes, or in host memory, brought to the device whole once, so a pass's reads of it share one decode
        or fetch; itself otherwise."""
        matrix = self.decoded_matrix()
        return self if matrix is self.matrix else dataclasses.replace(self, matrix=matrix)

    def decoded_matrix(self) -> jax.Array:
        """Its matrix, every stored row, on the device: one held as its rows' codes decoded whole in float32
        (`host_memory.decoded_whole`), one in host memory brought whole (`host_memory.fetched`), the matrix
        itself otherwise."""
        from dew.nn.host_memory import decoded_whole, fetched

        return decoded_whole(self.matrix) if isinstance(self.matrix, CodedRows) else fetched(self.matrix)

    def _held_apart(self) -> bool:
        """Whether a read of some of its rows reads them where its matrix lies (`_held_rows`), which a product
        over every row brings whole (`decoded_matrix`): one held as its rows' codes, or vocabulary-major in
        host memory (a tied table's)."""
        from dew.nn.host_memory import on_host

        return isinstance(self.matrix, CodedRows) or (self.vocab_major and on_host(self.matrix))

    @property
    def dtype(self) -> jnp.dtype:
        """The dtype its products read its matrix in: the matrix's own, float32 for one held as its rows'
        codes (`CodedRows.decoded`)."""
        return jnp.dtype(jnp.float32 if isinstance(self.matrix, CodedRows) else self.matrix.dtype)

    def states(self, hidden: jax.Array) -> jax.Array:
        """`hidden` as the product reads it: through the `projection` where the head has one, then the
        input quantizer's QDQ."""
        if self.projection is not None:
            hidden = self.projection(hidden)
        return hidden if self.input_quantizer is None else self.input_quantizer.qdq(hidden)

    def logits(self, hidden: jax.Array, *, temperature: float = 1.0) -> jax.Array:
        """`hidden`'s `[..., vocab]` logits, at least fp32: the states through
        the input quantizer, the product (`head_product`), the scale and the
        bias (`scaled_logits`), the softcap, then `temperature`, which a
        sampler applies to the head's logits."""
        states = self.states(hidden)
        logits = head_product('...d,vd->...v' if self.vocab_major else '...d,dv->...v',
                              states, self.product_matrix(states), self.precision, compute=self.compute,
                              wide=self.wide)
        return capped_logits(scaled_logits(logits, self.scale, self.bias), self.softcap, temperature)

    def columns(self, hidden: jax.Array, ids: Sequence[int] | jax.Array, *, temperature: float = 1.0,
                exact: bool = False) -> jax.Array:
        """`hidden`'s logits at the vocabulary columns `ids` alone, `[..., len(ids)]`: `logits`
        restricted to them by construction, the same states (the input quantizer's QDQ), product
        (`head_product`) at the table's precision and compute, scale and bias at `ids`
        (`scaled_logits`) and softcap, so a fixed set of a few columns costs no full-vocabulary
        product. `exact` computes the product in fp32 or wider at the run's precision for a product
        whose rounding decides what follows (`exact_float32`), whatever the table's compute, as a
        readout that reads a label's logit does. (`dew.objectives.lm
        .chunked`'s support log probabilities restrict each position to its own ids, another
        contraction.) Static `ids` outside the vocabulary are refused (IndexError); traced ids are
        the caller's to bound."""
        index = self._index(ids)
        states = self.states(hidden)
        matrix = self._selected(index, None if exact else states)
        subscripts = '...d,vd->...v'
        if exact:
            wide = jnp.promote_types(states.dtype, jnp.float32)
            logits = head_product(subscripts, states.astype(wide),
                                  widened(matrix),
                                  exact_float32(None), compute=wide)
        else:
            logits = head_product(subscripts, states, matrix, self.precision, compute=self.compute,
                                  wide=self.wide)
        scale = None if self.scale is None else jnp.take(self.scale, index)
        bias = None if self.bias is None else jnp.take(self.bias, index)
        return capped_logits(scaled_logits(logits, scale, bias), self.softcap, temperature)

    def _index(self, ids: Sequence[int] | jax.Array) -> jax.Array | np.ndarray:
        """`ids` as an index of its scored rows: traced ids as they are, the caller's to bound, and static ids
        refused (IndexError) where any lies outside the vocabulary."""
        if isinstance(ids, jax.Array):
            return ids
        index = np.asarray(ids, np.int64)
        vocab = self.vocab
        if index.size and (index.min() < 0 or index.max() >= vocab):
            raise IndexError(f"columns {index.tolist()} reach past a vocabulary of {vocab}")
        return index

    def _selected(self, index: jax.Array | np.ndarray, states: jax.Array | None = None) -> jax.Array:
        """Its scored rows at `index` alone, `[len(index), features]` whatever its layout, as a product over
        `states` reads them (`product_matrix`), as stored where none: a matrix held apart (`_held_apart`)
        those rows alone read where they lie (`_held_rows`), a stored one in host memory narrowed as the
        product narrows the whole (`narrows`; a copy's bits are its cast's), any other's rows taken from it.
        `columns`' product reads these, and `rows` of some tokens, so no reader of a few rows decodes or reads
        the whole table (row 19652: a decision head's two label rows decoded a 151,936-row coded table whole;
        row 19660: a tied table in host memory crossed whole)."""
        if not self._held_apart():
            matrix = self.scored_matrix() if states is None else self.product_matrix(states)
            return jnp.take(matrix, index, axis=0) if self.vocab_major else jnp.take(matrix, index, axis=1).T
        rows = self._held_rows(index)
        # Their cast alone, outside `NARROW_READ`'s scope: a plan gives no copy of the whole for a few rows.
        narrowed = states is not None and not isinstance(self.matrix, CodedRows) and self.narrows(states)
        return rows.astype(jnp.bfloat16) if narrowed else rows

    def _held_rows(self, index: jax.Array | np.ndarray) -> jax.Array:
        """Its scored rows at `index` of a matrix held apart (`_held_apart`: a tied table's, vocabulary-
        major), those rows alone read where they lie, by the host's own gather in host memory, a coded table's
        codes and scales decoded (`host_memory.rows_at`), as stored. An index past the scored rows reads NaN,
        as `jnp.take`'s of the scored matrix does."""
        from dew.nn.host_memory import rows_at

        vocab, held = self.vocab, self.matrix.shape[0]
        places = jnp.where(index < 0, index + vocab, index)
        return rows_at(self.matrix, jnp.where((places >= 0) & (places < vocab), places, held))

    def rows(self, ids: Sequence[int] | jax.Array | None = None) -> jax.Array:
        """Each vocabulary token's `[vocab, features]` row, or those of the tokens `ids` alone (`_selected`,
        static ids refused past the vocabulary as `columns` refuses them): the matrix's, times the token's
        scale, whose dot product with a state as the product reads it (`states`) is the token's logit before
        its bias and softcap, in the wider of the two dtypes. A reader of tokens' vectors (a decision head's
        lexical prior, its labels' rows) takes these."""
        if ids is None:
            rows = self.scored_matrix() if self.vocab_major else self.scored_matrix().T
            return rows if self.scale is None else rows * self.scale[:, None]
        index = self._index(ids)
        rows = self._selected(index)
        return rows if self.scale is None else rows * jnp.take(self.scale, index)[:, None]

    def scored_matrix(self) -> jax.Array:
        """The matrix over the tokens it scores (`vocab`), in its stored layout: the stored matrix itself
        where it scores every row, its first rows (columns, `vocab_major` False) otherwise, which every
        product takes, so no unscored row enters a product or its pullback."""
        return self._scored(self.decoded_matrix())

    def product_matrix(self, states: jax.Array) -> jax.Array:
        """`scored_matrix` as a product over `states` reads it: through the step's compute copy (`copy`,
        `dew.nn.copies.compute_read`) where that product rounds its operands to the copy's dtype
        (`rounds_to_bf16`), the copy's bits read and the cast's derivative its pullback, or, the parameter as
        stored with no copy (`stored`), its cast under `NARROW_READ`; the stored matrix otherwise, an exact
        product's widening of it among them."""
        matrix, copy = self.decoded_matrix(), self.copy
        if not self.narrows(states):
            return self._scored(matrix)
        if copy is not None and copy.dtype == jnp.bfloat16:
            from dew.nn.copies import compute_read

            return self._scored(compute_read(matrix, copy))
        # The product's own rounding of the stored matrix, read where a plan finds a copy's place.
        with jax.named_scope(NARROW_READ):
            return self._scored(matrix.astype(jnp.bfloat16))

    def narrows(self, states: jax.Array) -> bool:
        """Whether a product over `states` reads the matrix narrowed to bf16 (`product_matrix`): rounding its
        operands to bf16 (`rounds_to_bf16`), through the step's bf16 copy or the parameter as stored."""
        compute, copy = states.dtype if self.compute is None else self.compute, self.copy
        return rounds_to_bf16(compute, self.precision) and (
            (copy is not None and copy.dtype == jnp.bfloat16) or self.stored)

    def _scored(self, matrix: jax.Array) -> jax.Array:
        if self.scored is None:
            return matrix
        return matrix[:self.scored] if self.vocab_major else matrix[:, :self.scored]

    @property
    def vocab(self) -> int:
        """The tokens it scores: its `scored` rows, else every row of its matrix."""
        return self.matrix.shape[0 if self.vocab_major else 1] if self.scored is None else self.scored


@runtime_checkable
class ComputesIn(Protocol):
    """A model that states the dtype it computes in (`dtype`), a field of its own or its decoder's
    (DiffusionGemma's); None computes in its parameters' dtype (`computes_in`)."""

    @property
    def dtype(self) -> Dtype | None: ...


def computes_in(stated: DTypeLike | None, params) -> jnp.dtype:
    """The dtype a module computes in: `stated` where given (its `dtype`, `ComputesIn`), else what Flax
    promotes its float parameters (`params`, arrays or their shapes) to, as its products with an input of
    theirs give, float32 where it holds none. A quantized store's codes (floats of one byte or less: fp8,
    fp6, fp4) are no dtype a product computes in, their scales the store's: the one rule a cache's dtype
    (`dew.nn.kv_cache.compute_dtype`), a streamed step's price (`dew.training.streaming.compute_dtype`) and
    a release's (`dew.interop.release.computed_in`) read."""
    if stated is not None:
        return jnp.dtype(stated)
    floats = [leaf.dtype for leaf in jax.tree.leaves(params)
              if jnp.issubdtype(leaf.dtype, jnp.floating) and jnp.dtype(leaf.dtype).itemsize > 1]
    return jnp.dtype(jnp.result_type(*floats)) if floats else jnp.dtype(jnp.float32)


@runtime_checkable
class InputSites(Protocol):
    """A token mixer whose projections read its input at more than one site (attention's query, key and
    value), each of which a looped pass's message merges into apart (`dew.nn.cross_pass`): its
    `input_sites`, the first the input its call reads as `x`, the rest the call's `site_inputs`
    (`MixerCall`). A mixer that is no `InputSites` reads one site."""

    @property
    def input_sites(self) -> tuple[str, ...]: ...


@runtime_checkable
class AttendsPassWindow(Protocol):
    """A token mixer whose later passes read their own window's keys beside their first pass's
    (`MixerContext.pass_kv`, `Loop.pass_kv_window`): what a later pass's attention computes beyond what each
    of its calls counts (`dew.nn.backbones.decoder_counts.later_pass_flops`)."""

    def later_pass_flops(self, lengths) -> float: ...


@runtime_checkable
class ReadsReference(Protocol):
    """A token mixer that differences its attention against a looped pass's reference
    (`dew.nn.inputs.MixerCall.reference`, `ResidualReads.differential_attention`): the reference's queries
    taken beside its own over its keys and values, each of its `reference_heads` heads less `λ` times its
    reference's, the reference's work beside its own its `reference_flops`. A mixer that is not one (a linear
    or recurrent mixer) is called with none."""

    @property
    def reference_heads(self) -> int: ...

    def reference_flops(self, lengths, *, trained: bool = False) -> float: ...


@runtime_checkable
class ReadsTrain(Protocol):
    """A module whose call takes `train`, for a stochastic layer of its own (a token mixer's or a
    feed-forward's dropout, a vision tower's drop path): its owner passes `train` where `reads_train`
    says the call reads it, whatever the module's family."""

    @property
    def reads_train(self) -> bool: ...


@runtime_checkable
class ReadsClips(Protocol):
    """An encoder that says whether it reads a clip's frames, (B, T, H, W, C), or an image: a run over
    clips takes one that does, and a run over images one that doesn't."""

    @property
    def reads_clips(self) -> bool: ...


@runtime_checkable
class SteppedInContext(Protocol):
    """A model whose head reads parameters an objective steps in context, a window at a time
    (`dew.nn.continuum`, `LMObjective(adaptation=...)`): the level's parameters within a tree of its
    variables, None without a level (a chain's levels' trees in order, `dew.nn.continuum`); the tree
    with others in their place; and the two halves of the head the steps run between, the levels on
    final states (`continuum_states`, each level alone by its index) and the head past them
    (`head_logits`). Its owner keeps the levels' place in its tree, so an objective never reads it;
    `in_context_levels` counts them.
    `in_context` says whether the model holds a level, and what a damped step's rate reads
    (`ChunkAdaptation.damped`): `head_bounds`, read from the bound model at the states `head_logits`
    reads, what bounds the curvature and slope of a slot's loss in them (`HeadTerms`); `level_terms`, for
    the parts that step, a level's terms at the states it reads (`LevelTerms`), a level after a stepped
    one `passed` through."""

    @property
    def in_context(self) -> bool: ...

    @property
    def in_context_levels(self) -> int: ...

    def head_bounds(self, states: jax.Array) -> HeadTerms: ...

    def level_terms(self, states: jax.Array, parts: tuple[str, ...], index: int = 0,
                    passed: bool = False) -> LevelTerms: ...

    def in_context_level(self, variables: VariableDict) -> VariableDict | None: ...

    def with_in_context_level(self, variables: VariableDict, level: VariableDict) -> VariableDict: ...

    def continuum_states(self, hidden: jax.Array, index: int | None = None) -> jax.Array: ...

    def head_logits(self, states: jax.Array) -> jax.Array: ...


@runtime_checkable
class SteppedFeedForward(Protocol):
    """A decoder whose own feed-forward blocks an objective steps in context, chunk by chunk through its
    decode cache (`dew.objectives.lm.stacking`, Nested Learning's ad-hoc level stacking): how a tree of its
    variables stores its layer stack (`stored_view`), where the blocks of some layers are read and written
    (`dew.nn.continuum.feedforward_levels`), its cache (`init_cache`) and a cached call's states and
    logits (`states_and_logits`)."""

    def stored_view(self, store: VariableDict) -> StackView: ...

    def init_cache(self, batch_size: int): ...

    def states_and_logits(self, tokens: jax.Array, **kwargs): ...


@runtime_checkable
class BoundedNorm(Protocol):
    """A norm whose derivatives in its input a curvature bound through it reads (a damped in-context
    step's under a head transform, `CausalTransformer.head_bounds`): `spread(x)`, per row the root mean
    square its statistic reads (of `x` centered for a layer norm, the least of its groups' for a grouped
    RMS norm), and `derivative_bounds(width, dtype=x.dtype)`, its bounds at a floor of that spread. A norm
    that bounds none of its derivatives declares neither, and a bound through it is refused."""

    def spread(self, x: jax.Array) -> jax.Array: ...

    def derivative_bounds(self, width: int, *, dtype: Dtype = jnp.float32) -> NormBounds: ...


@runtime_checkable
class Logits(Protocol):
    """A token model's `[B, S, vocab]` fp32 logits over the whole sequence."""

    def logits(self, tokens: jax.Array, *, train: bool = False, **fields: ModelKwarg) -> jax.Array: ...


_FORWARDLESS = frozenset(nn.Module.__mro__)
"""Flax's module base and its own bases, whose methods are no model's forward (`forward_method`)."""


def forward_method(model: nn.Module, output: str) -> str | None:
    """The method a caller reads `model`'s `output` by (`logits`, `hidden_states`): the model's own method
    of that name where the model has one, its class's or one it exposes (a bridge's `__getattr__` over
    the module it wraps), else its own forward (`__call__`), so a native Flax module whose call returns
    that output is read as it is, with no method that only forwards to it (row 171); None where it has
    neither. Flax's own module classes declare no forward of a model's."""
    if callable(getattr(model, output, None)):
        return output
    declared = [vars(klass) for klass in type(model).__mro__ if klass not in _FORWARDLESS]
    return "__call__" if any(callable(names.get("__call__")) for names in declared) else None


@runtime_checkable
class Counted(Protocol):
    """Analytical forward FLOPs summed over real row lengths, on the host.

    A token backbone counts its hidden states, excluding the vocabulary
    head, which an LM objective adds through `CountedLogits`; a decision
    objective instead adds its decision head's work. Lookup embeddings,
    rematerialization and padded tokens are excluded. Geometry beyond one
    sequence is supplied by the objective through a family's named count.
    A family that cannot count it raises `MissingFlopsCount`, never HLO.
    """

    def model_flops(self, lengths: np.ndarray) -> float: ...


@runtime_checkable
class CountedParameters(Protocol):
    """Forward work of learned matrix maps, separately from state/attention MACs.

    An adapter freezes these base matrices: their training work is twice
    forward work, while its trainable factors cost three times their own
    forward work. Nonparameter attention/state contractions remain separate.
    """

    def parameter_flops(self, lengths: np.ndarray) -> float: ...


@runtime_checkable
class CountedMatrixUsage(Protocol):
    """A model's declared call geometry for an adapted native matrix path."""

    def matrix_usage(self, path: tuple[str, ...], lengths: np.ndarray, *,
                      logits: bool = False) -> np.ndarray: ...


@runtime_checkable
class CountedTraining(Protocol):
    """An adapted backbone's training work, including its factors, not 3*forward."""

    def training_flops(self, lengths: np.ndarray) -> float: ...


@runtime_checkable
class CountedLogitsTraining(CountedTraining, Protocol):
    """An adapted LM head's training work, separately from its backbone."""

    def logits_training_flops(self, lengths: np.ndarray) -> float: ...


@runtime_checkable
class CountedLogits(Counted, Protocol):
    """A counted token backbone with separate vocabulary-head work.

    `lengths` counts predicted real tokens. A plain head contributes
    2*width*vocabulary per token, whether its matrix is tied or tiled.
    """

    def logits_flops(self, lengths: np.ndarray) -> float: ...


@runtime_checkable
class CountedSelectedLogits(Protocol):
    """Optional capability for selected-column vocabulary projections (`2*width` per selected column plus
    any shared output projection over `lengths`, or full `logits_flops(lengths)` when no `OutputTable`
    matrix serves the head)."""

    def selected_logits_flops(self, lengths: np.ndarray, columns: np.ndarray) -> float: ...

    def admits_output_table(self, variables: Mapping | None = None) -> bool: ...


@runtime_checkable
class CountedSelectedLogitsTraining(Protocol):
    """Training work for selected-column vocabulary projections on adapted heads."""

    def selected_logits_training_flops(self, lengths: np.ndarray, columns: np.ndarray) -> float: ...


@runtime_checkable
class CountedCondition(Protocol):
    """A condition encoder owns its work and the geometry its denoiser reads."""

    def conditioning_flops(self, tokens: Mapping[str, np.ndarray]) -> ConditionWork: ...


@runtime_checkable
class CountedConditionLayout(Protocol):
    """A denoiser selects the valid keys or physical positions its forward reads."""

    def condition_lengths(self, lengths: np.ndarray, spans: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class CountedPredictions(Protocol):
    """The extra decoder depths and heads trained beside a language model's trunk."""

    num_nextn_predict_layers: int

    def prediction_flops(self, lengths: np.ndarray, *,
                          prediction_lengths: Sequence[tuple[np.ndarray, np.ndarray]] | None = None
                          ) -> float: ...


@runtime_checkable
class CountedPredictionParameters(CountedPredictions, Protocol):
    """Prediction depths declare their learned maps and adapted scopes separately."""

    def prediction_parameter_flops(self, lengths: np.ndarray, *,
                                    prediction_lengths: Sequence[tuple[np.ndarray, np.ndarray]] | None = None
                                    ) -> float: ...

    def prediction_matrix_usage(self, path: tuple[str, ...], lengths: np.ndarray, *,
                                  prediction_lengths: Sequence[tuple[np.ndarray, np.ndarray]] | None = None
                                  ) -> np.ndarray: ...


@runtime_checkable
class CountedPredictionTraining(CountedPredictions, Protocol):
    """An adapted prediction stack's frozen-base and trainable-factor training work."""

    def prediction_training_flops(self, lengths: np.ndarray, *,
                                   prediction_lengths: Sequence[tuple[np.ndarray, np.ndarray]] | None = None
                                   ) -> float: ...


@runtime_checkable
class CountedImages(Protocol):
    """A patch-token model's forward work with channel/conditioning geometry.

    Models whose patch projection infers its channels at init cannot derive
    that map's input width from token lengths alone. The objective supplies
    `input_channels` and the pooled text width (None for no text).
    """

    def image_flops(self, lengths: np.ndarray, input_channels: int,
                    text_features: int | None = None) -> float: ...

    def image_lengths(self, sample_shape: tuple[int, ...], rows: int) -> np.ndarray: ...


@runtime_checkable
class CountedSequences(Protocol):
    """A joint/cross-attention backbone with separate image and text geometry.

    The objective supplies independent lengths and the actual image, context
    and pooled widths, because Dense input axes are inferred from the arrays.
    """

    def multisequence_flops(self, lengths: np.ndarray, context_lengths: np.ndarray, *,
                            input_channels: int, text_features: int,
                            pooled_features: int | None = None) -> float: ...

    def image_lengths(self, sample_shape: tuple[int, ...], rows: int) -> np.ndarray: ...


@runtime_checkable
class CountedMultimodal(Protocol):
    """A joint-stream model whose input maps infer their widths at init."""

    def multimodal_flops(self, lengths: np.ndarray, context_lengths: np.ndarray,
                         input_channels: int, text_features: int) -> float: ...

    def image_lengths(self, sample_shape: tuple[int, ...], rows: int) -> np.ndarray: ...


@runtime_checkable
class CountedSpatial(Protocol):
    """A convolutional denoiser with a resolution-specific stage walk."""

    def spatial_flops(self, sample_shape: tuple[int, ...], rows: int,
                       context_lengths: np.ndarray | None = None,
                       text_features: int | None = None) -> float: ...


@runtime_checkable
class CountedConditionedSpatial(Protocol):
    """A spatial model also consumes the encoder's pooled and time-id geometry."""

    def conditioned_spatial_flops(self, sample_shape: tuple[int, ...], rows: int,
                                   condition: ConditionWork) -> float: ...


@runtime_checkable
class CountedVideo(Protocol):
    """A factorized video model with independent frame and spatial axes."""

    def video_lengths(self, sample_shape: tuple[int, ...], rows: int) -> tuple[np.ndarray, np.ndarray]: ...

    def spatiotemporal_flops(self, frames: np.ndarray, patches: np.ndarray, input_channels: int,
                             text_features: int | None = None) -> float: ...


@runtime_checkable
class CountedDecisions(Protocol):
    """A decision head counts the layout's real questions and options with its rows."""

    def decision_flops(self, lengths: np.ndarray, questions: np.ndarray, options: np.ndarray, *,
                       pooled: np.ndarray | None = None) -> float:
        """The head's work over rows of `lengths` tokens, their real questions and options, its spans
        pooled over `pooled` tokens a row where they are not the row's (a context's)."""
        ...


@runtime_checkable
class MediaWrapper(Protocol):
    """A multimodal wrapper: media towers and their projectors around the language model it holds
    (`language_model`), its release a wrapper of its `family`'s (`dew.interop.wrappers`)."""

    @property
    def language_model(self) -> nn.Module: ...

    @property
    def family(self) -> str: ...


@runtime_checkable
class ReplacesTokens(Protocol):
    """A model that replaces some of its token ids before its embedding table reads them, as it states
    (`dew.nn.multimodal.MultimodalTransformer`, `dew.nn.diffusion_gemma.DiffusionGemma`): the ids it
    replaces wherever they occur (`replaced_ids`), and whether it replaces the id at each slot a call's
    media fill (`replaces_media`, `dew.nn.inputs.media_slots`), whose embedding its towers give; every
    other id reads its table."""

    @property
    def replaced_ids(self) -> frozenset[int]: ...

    @property
    def replaces_media(self) -> bool: ...


@runtime_checkable
class WrapsDecoder(Protocol):
    """A module around one decoder, which it holds in the field `wraps` names
    (`dew.nn.wrapping.DecoderWrapper`)."""

    wraps: ClassVar[str]


@runtime_checkable
class HiddenStates(Protocol):
    """A token model's `[B, S, features]` final states, the head's input."""

    def hidden_states(self, tokens: jax.Array, *, train: bool = False,
                      **fields: ModelKwarg) -> jax.Array: ...


@runtime_checkable
class TokenModel(Protocol):
    """Whether a token model's `hidden_states` attend causally (each position
    to itself and the ones before it) or to the whole sequence, and the
    vocabulary id masked diffusion corrupts tokens to, None without one."""

    @property
    def causal(self) -> bool: ...

    @property
    def mask_token_id(self) -> int | None: ...


class DenoisingModel(Protocol):
    """A diffusion network's output for `sample` at `time`, given its conditions: arrays, encoded text
    (`TextContext`) or a denoiser's conditioning inputs (`dew.nn.inputs.DenoisingCondition`)."""

    def __call__(self, sample: jax.Array, time: jax.Array, *, train: bool = False,
                 **conditions: ModelKwarg | TextContext | DenoisingCondition) -> jax.Array: ...


@runtime_checkable
class AffineHead(Protocol):
    """A model whose logits may be one matrix product of its final states.

    It reads the variables `apply` binds, so an adapter's frozen base weights
    are there too, and `apply` copies nothing: under a gradient the matrix is
    the caller's parameter, which a loss keeps for its backward pass.
    """

    def output_table(self) -> OutputTable | None: ...


def head_table(model: nn.Module, variables) -> OutputTable | None:
    """`model`'s head over `variables` as one matrix (`AffineHead.output_table`),
    or None for a model whose head no matrix alone is, or that names none: the
    one checked read of a model's output table, which a loss and a readout share.
    A run's frozen leaves are read among its parameters (`dew.batch.thaw`): a
    frozen tied embedding is the head, as a frozen untied head is (row 19372:
    read apart from them, a tied head's read failed and an untied one's whole
    logits were taken)."""
    table = (model.apply(thaw(variables), method="output_table") if isinstance(model, AffineHead)
             else None)
    if table is not None and not isinstance(table, OutputTable):
        raise TypeError(f"{type(model).__name__}.output_table gives a {type(table).__name__}, "
                        f"not an OutputTable")
    return table


def label_logits(model: nn.Module, variables, answers: jax.Array, ids: Sequence[Sequence[int]]) -> jax.Array:
    """`model`'s own logits `[B, N, K, V]` at each of the `[K, V]` label `ids` of each answer state of
    `answers` `[B, N, features]`, a class read as its label's tokens' logits (a verbalizer): its output
    table at the labels' columns alone, computed in fp32 (`OutputTable.columns`), where one matrix is
    its head (`head_table`); else its exact head over the answer states, a few rows
    (`LogitsFromHidden`), the labels' columns taken. No product is rebuilt from the vocabulary's rows,
    which carry no bias and no softcap."""
    held = np.asarray(ids, np.int64)
    variables = thaw(variables)
    table = head_table(model, variables)
    if table is not None:
        return table.columns(answers, held.reshape(-1).tolist(), exact=True).reshape(
            *answers.shape[:2], *held.shape)
    if not isinstance(model, LogitsFromHidden):
        raise TypeError(f"a readout of labels reads its backbone's exact head, which a "
                        f"{type(model).__name__} does not give (AffineHead, LogitsFromHidden)")
    full = jnp.asarray(model.apply(variables, answers, method="logits_from_hidden"))
    picked = jnp.take(full, jnp.asarray(held.reshape(-1)), axis=-1)
    return widened(picked).reshape(
        *answers.shape[:2], *held.shape)


@runtime_checkable
class VocabularyRows(Protocol):
    """A model whose head scores its final states against one row per vocabulary token: each
    token's `[vocab, features]` row as `OutputTable.rows` gives it, read from the bound variables,
    where no matrix alone is the head too (an `AffineHead` returning None): past a nonlinear head
    transform the matrix's rows, with an adapter on the head its rows as the adapter updates them.
    A reader of tokens' vectors, a decision head's lexical prior, takes these."""

    def vocabulary_rows(self) -> jax.Array: ...


@runtime_checkable
class QuantizesInputs(Protocol):
    """A model computing under a checkpoint's input quantization
    (`dew.quantization.InputQuantization`): the quantizer a bound
    module's input takes, which a head read as a table (`OutputTable`) applies
    as the module's own call does."""

    def input_quantizer(self, module: nn.Module) -> InputQuantizer | None: ...


@runtime_checkable
class LogitsFromHidden(Protocol):
    """The exact head from final states, for scoring states a loss already holds."""

    def logits_from_hidden(self, hidden: jax.Array) -> jax.Array: ...


@runtime_checkable
class CacheCapacity(Protocol):
    """A decoder at another decode-cache capacity: the same variables, and
    the same draws for a request that fits."""

    def with_cache_capacity(self, capacity: int) -> Self:
        """This model with a decode cache of `capacity` slots a row, its own."""
        ...


@runtime_checkable
class MergedCapacity(Protocol):
    """A decoder at another decode-cache capacity whose rows merge into its own cache (a server's prompt
    prefilled at its width into its resident rows): a `CacheCapacity` whose capacity-dependent leaves follow
    the cache its rows merge into, which a cache of its own keeps none of (a QSA layer's window state). A
    decoder stating none keeps the same leaves at every capacity (`CacheCapacity` alone)."""

    def with_merged_capacity(self, capacity: int) -> Self:
        """This model with a decode cache of `capacity` slots a row merging into this model's own, its
        leaves as that cache holds them."""
        ...


@runtime_checkable
class BankedStacks(Protocol):
    """A model whose stacks of like layers a store may hold banked, each run's layers one array under the
    run's name (`layers_3_7`, `dew.inference.banks`): where in `store` each stack lies and the runs it is
    banked by (`DecoderBank`)."""

    def bank_sites(self, store: VariableDict) -> tuple[DecoderBank, ...]: ...


@runtime_checkable
class StagedStacks(Protocol):
    """A model whose stacks of like layers a pipeline over the stage axis runs: where in `store`, the
    variables a stage-local state is made from, each stack's run lies and how the pipeline over
    `stages` stages stacks it (`DecoderBank`), so a trainer keeps that run stacked by stage on the
    stage's own devices (`dew.training.stages`). A stack that runs whole on every stage has none."""

    def stage_sites(self, store: VariableDict, stages: int) -> tuple[DecoderBank, ...]: ...


EXITS = "exits"
"""The collection a looped decoder gathers its passes' exits in, where a caller opens it (`Looped`)."""

REFINEMENT = "refinement"
"""The collection a residual-read loop (`pass_rules.ResidualReads`) sows its walk's ends into, once a
forward, where a caller opens it: `anchor`, the block's input, and `first` and `last`, the first pass's and
the last estimate's sub-block offsets (`[blocks, B, S, D]`, at least float32), each cut from the gradient, so
an objective reads the walk its own forward ran, its model's `refined` query evaluating the field at a point
between them; and a fixed walk's `before`, the estimate its last evaluation read, where the walk holds it
(no count given per call, no stop), how far its last step moved it."""

GATHERED_COPY = "gathered_copy"
"""The collection a caller hands a gathered loop's step copies of its block's matrices in
(`loop_gathering.handed_copy`), each at its parameter's path, stacked `[n, *leaf]` whole on each of the
gathered axes' `n` devices: the passes read them in place of gathering their own (`Loop.gathered`), and the
step's gradient of each is every device's own partial sum, stacked as the copy is, for the caller to add up
over its steps and reduce once (`sharding.handed_over`)."""

EXIT_PASSES = "exit_passes"
"""The collection a looped decoder under an exit threshold (`Loop.exit_threshold`) writes each token's
1-based exit pass in, `[B, L]` int32, where a caller opens it: the pass the threshold chose, the one whose
state the forward hands on (row 11714). A caller that opens `EXITS` reads every pass's exit instead, the
threshold's choice made by none, and so finds nothing here."""

class ExitPasses(NamedTuple):
    """What a looped decoder's forward gathered of its exits (`Looped.exit_passes`): the states the head
    reads of each pass before the last, every pass's exit-gate logit (none without a gate), and whether
    each exit's pass ran (`ran`, one each, beside the states): `True` each where the forward ran all its
    loop's passes, known as it traces; a traced bool scalar each where a count of passes given per call
    may have skipped some
    (`dew.nn.backbones.looping.run_loop`'s `passes`), whose exit is a zero state's, which a reader of the
    exits leaves out."""

    states: tuple[jax.Array, ...]
    logits: tuple[jax.Array, ...]
    ran: tuple[jax.Array | bool, ...]


@runtime_checkable
class Headed(Protocol):
    """A decoder that may keep no vocabulary head (`CausalTransformer.vocab_head`): its release's readout
    reads its final states, and no writer holds it without one."""

    @property
    def vocab_head(self) -> bool: ...


@runtime_checkable
class Looped(Protocol):
    """A decoder whose layer stack may run a block of its layers over its own output (`Loop`), None
    where it runs it once, and, where every pass of its loop exits (`Loop.exiting`), what a forward with
    the `exits` collection open gathered of them: the states the head reads of each pass before the
    last, and every pass's exit-gate logit under a gate, as its own scope holds them in `collections`."""

    @property
    def loop(self) -> Loop | None: ...

    def exit_passes(self, collections: Mapping[str, Mapping]) -> ExitPasses: ...


@runtime_checkable
class WalksInPieces(Protocol):
    """A looped decoder whose inference call runs its loop a piece at a time (`looping.LoopPiece`, its
    forward's `loop_piece`), a scorer driving the passes between pieces (`dew.decision.walking`): Dew's own
    stack, whose loop walks fixed. A decoder that only describes its loop (a tier-3 source's, `Looped`)
    runs it whole."""

    def walks_in_pieces(self) -> bool: ...


@runtime_checkable
class ReadsRows(Protocol):
    """A decoder some layer of whose block `layers` ([first, end)) may compute a token from tokens of its row
    beyond its own document: a capacity bounding each expert's slots by the row's tokens routed before each
    (`dew.nn.moe.capacity_positions`). A stopping pass runs each of its rows whole
    (`dew.nn.backbones.loop_stopping.Stopping.whole_rows`), a document moved beside another row's admitted
    otherwise than in its own."""

    def reads_rows(self, layers: tuple[int, int]) -> bool: ...


@runtime_checkable
class MixesDepth(Protocol):
    """A decoder whose residual may be Kimi K3's depth mixture of its blocks (`AttentionResiduals`), None
    where it is the plain stream."""

    @property
    def attention_residuals(self) -> AttentionResiduals | None: ...


@runtime_checkable
class Looping(Protocol):
    """A model whose layer stack can run a block of it several times over its own output,
    and the same model at `steps` passes of its block (None keeps its count), or of the block
    `layers`, [first, end), which gives a model with no loop one; None where they cannot.
    `backprop_steps` trains through the final passes, `remat` checkpoints each pass, `implicit`
    takes each later pass by the θ-method, `exit_gate` weighs each pass's exit, `exit_threshold`
    exits each token where they reach it, `exits` gives every pass its exit, `theta_passes` gives an
    implicit loop a θ row for each later pass of that many (`Loop.theta_passes`) and `messages` couples
    the passes through their block summaries (`Loop.messages`); None keeps an existing loop's value, or a
    fresh loop's default."""

    def with_passes(self, steps: int | None = None, layers: tuple[int, int] | None = None, *,
                    backprop_steps: int | None = None, remat: bool | Literal["auto"] | None = None,
                    implicit: bool | None = None, exit_gate: bool | None = None,
                    exit_threshold: float | None = None, exits: bool | tuple[int, ...] | None = None,
                    theta_passes: int | None = None, messages: CrossPass | None = None) -> Self | None: ...

    def with_loop(self, loop: Loop | None) -> Self:
        """The same model running `loop` in place of its own, whole (`dew.config.DecoderRunConfig.loop`); None
        runs its stack once."""
        ...


@runtime_checkable
class RematChoosing(Protocol):
    """A decoder whose layers start at a chosen `RematPolicy`, or None for no remat.

    CausalTransformer and the multimodal and DiffusionGemma models that wrap
    it answer this capability. Image diffusion models choose a `RematChoice`
    instead of named decoder residuals, so they do not. A policy outside
    `DECODER_REMAT` is valid, but `Recomputing.recompute_more` cannot climb
    from it.
    """

    def with_remat(self, policy: RematPolicy | None) -> Self: ...


@runtime_checkable
class LoopGathering(Protocol):
    """A looped decoder whose passes can read its block's parameters gathered once (`Loop.gathered`): a
    planner's choice (`dew.training.plan`), the step's FSDP axis splitting what they read and its memory
    holding a whole copy of it and its gradient's partial sum beside the step. CausalTransformer answers
    this capability."""

    def loop_gathered(self) -> bool | None:
        """Whether its loop reads its block gathered, None where it loops no one block."""
        ...

    def gathered_span(self) -> tuple[int, int]:
        """The layers [first, end) its gathered passes run, whose runs a store banking them refuses
        (`banked_collections`): the block's, and the coda's where every pass exits through it."""
        ...

    def gathered_reads(self, path: tuple[str, ...], ndim: int) -> bool:
        """Whether its gathered passes read the parameter at `path` (its keys below the decoder's params,
        `('layers_14', 'mlp', 'up_proj', 'kernel')`), of `ndim` dimensions, gathered whole: not where they
        read it where it lies (`reads_in_place`)."""
        ...

    def reads_in_place(self, path: tuple[str, ...], ndim: int) -> bool:
        """Whether its gathered passes read the parameter at `path`, of `ndim` dimensions, where it lies: a
        table its layer looks rows up in (`dew.nn.sharding.looked_up`), never one a head multiplies by."""
        ...

    def summed_reads(self, path: tuple[str, ...], ndim: int) -> bool:
        """Whether its gathered passes read the parameter at `path`, of `ndim` dimensions, as a copy whose
        gradient stays each device's partial sum until their loop ends: the leaves a plan prices a partial
        sum of and a caller may hand a copy of (`GATHERED_COPY`)."""
        ...


@runtime_checkable
class CrossAttending(Protocol):
    """A decoder whose layers can read a conditioning sequence through gated
    cross-attention (`dew.nn.cross_attention`): CausalTransformer answers this."""

    cross_attention: CrossBlocks | None

    @property
    def context_width(self) -> int:
        """The width of the tokens of a context its cross-attention layers read."""
        ...

    @property
    def context_dtype(self) -> jnp.dtype:
        """The dtype a context's tokens enter its cross-attention layers in."""
        ...

    def cross_flops(self, lengths, context_lengths) -> float:
        """The cross-attention layers' forward work over rows of `lengths` tokens reading contexts
        of `context_lengths` tokens."""
        ...

    def held_cross_flops(self, lengths, context_lengths) -> float:
        """The part of `cross_flops` done by the decoder's own matrices, which train as its trunk does."""
        ...

    def stream_embeddings(self, tokens: jax.Array) -> jax.Array:
        """Each token's row of the model's own table at its stream's width, unscaled and without
        positions: a context's tokens as a cross-attention reads them by the table
        (`dew.nn.cross_attention.encode_context`)."""
        ...

    def with_cross_attention(self, cross: CrossBlocks | None) -> Self: ...


@runtime_checkable
class Differential(Protocol):
    """A decoder whose softmax layers can take DEX's differential on chosen heads (`dew.nn.dex`):
    CausalTransformer, and a wrapper over one."""

    @property
    def dex(self) -> DifferentialExtension | None: ...

    def with_dex(self, extension: DifferentialExtension | None) -> Self: ...

    def dex_sites(self) -> tuple[tuple[str, ...], frozenset[int]]:
        """Where the decoder's parameters sit under `params` (`()` for its own, a wrapper's deeper), and
        its softmax attention layers, by index: what DEX extends and its recipe trains."""
        ...

    def dex_exported(self, variables: Mapping[str, Mapping]) -> dict[str, Mapping]:
        """`variables` as an export writes them, its DEX folded into its layers' output projections
        (`dew.nn.dex.folded`); `ValueError` where a layer's does not fold."""
        ...


@runtime_checkable
class ProjectsParameters(Protocol):
    """A model whose training keeps a constraint on the parameters it stores.

    `projected` returns the stored parameters a training step reads and
    updates. The trainer calls it at each optimizer commit: first with
    `updated=False` on the parameters the step's update applies to, which
    the optimizer sees (Gemma 3n's AltUp clamps its prediction coefficients
    there, as the reference clamps the stored weight in place before its
    forward); then with `updated=True` on the updated parameters, which the
    step stores (a normalized transformer puts its matrices back on the unit
    sphere there). The tree a run starts from is projected once with
    `updated=True`, drawn or held, so a projection leaves a tree that already
    satisfies the constraint as it is. `params` is the trainable tree,
    which may hold a part of the model's parameters (an adapter's frozen
    base is absent): a model projects the leaves present and keeps the rest.
    """

    def projected(self, params: VariableDict, *, updated: bool) -> VariableDict: ...


@runtime_checkable
class Recomputing(Protocol):
    """A model one remat rung up (None at the top), its rung as a checkpoint
    records it, and the model at a record's rung where that is above its
    own: a resumed run never compiles a lighter rung than it trained on."""

    def recompute_record(self) -> JSON: ...

    def recompute_more(self) -> Self | None: ...

    def restore_recompute(self, record: JSON) -> Self: ...


HEAD_SCOPE = "dew_whole_head"
"""The name scope of a language model head's whole logits and their cotangent (`chunked._whole_head`): the
buffers a tiled head makes none of, its per-token results and gradients its own as much, which a fit
search reads off a compile's live intervals by the `op_name` of the op that made each
(`dew.training.planning.priced`)."""

WHOLE_LOGITS = "dew_whole_logits"
"""The checkpoint name of a language model head's whole logits (`chunked._whole_head_terms`), `[tokens,
columns]` on a device: the buffer whose shape a fit search prices a tile of them by
(`dew.training.planning.priced`)."""

COPIES_SCOPE = "dew_narrow_copies"
"""The name scope of a step's narrow copies of its parameters (`dew.training.narrow.narrowed`): the buffers a
step reading none of them makes none of, read off a compile's live intervals as `HEAD_SCOPE`'s are."""

COPIES = "copies"
"""The collection of a step's compute copies of its parameters (`dew.nn.copies`): beside `params`, at their
paths, each the master's shape in the dtype a layer reads it in, which the layer reads in place of its cast
(`dew.nn.copies.compute_read`)."""

NARROW_READ = "dew_narrow_read"
"""The name scope of a layer's cast of a parameter to its narrower compute dtype where the step holds no copy
of it (`dew.nn.copies.read_narrow`): the reads a trainer's plan gives copies (`dew.training.narrow`)."""

UPDATE_SCOPE = "dew_update"
"""The name scope a step's optimizer update runs under (`dew.training.transaction.optimizer_update`): the
values its update makes (a Newton-Schulz iteration's joined stacks among them), read off a compile's live
intervals as `COPIES_SCOPE`'s are (`dew.training.memory.LiveSet.updating`)."""

RUNG_SCOPE = "dew_rung"
"""The name scope each decoder block's forward runs under at every rung, none included (`DecoderBlock`): the
values a remat rung's checkpoint keeps or recomputes by its policy's names, which a compile's live set tells
by the `op_name` of the op that made each."""

FIXED_SCOPE = "dew_fixed_remat"
"""The name scope of the body of a checkpoint whose policy no rung sets (`fixed_remat`: a scanned layer read
from host memory and an in-backward run's layer, `dew.nn.backbones.decoder_stack`; a looped pass,
`dew.nn.backbones.looping`): values made within it no rung keeps or drops by its names, whatever blocks they
sit in."""


def fixed_remat[**Given, Value](function: Callable[Given, Value]) -> Callable[Given, Value]:
    """`function` run under `FIXED_SCOPE`: the body of a checkpoint whose policy no rung sets."""
    @functools.wraps(function)
    def marked(*args: Given.args, **kwargs: Given.kwargs) -> Value:
        with jax.named_scope(FIXED_SCOPE):
            return function(*args, **kwargs)
    return marked


@dataclasses.dataclass(frozen=True)
class RecomputeStatement:
    """What a model's remat rung recomputes in place of keeping it, as a compile's live set names it
    (`dew.training.live_buffers.Assignment.live`): within its blocks (`scope`, a part of the `op_name` of each
    value its blocks' forward makes, `RUNG_SCOPE`), but under a checkpoint no rung sets (`FIXED_SCOPE`), every
    value `save` names none of where its rung keeps names (`save`, a checkpoint policy keeping those alone:
    the unnamed ones too), else only the values it names `recompute` (a rung that recomputes those alone and
    keeps the rest); no remat keeps all."""

    scope: str
    save: frozenset[str] | None
    recompute: frozenset[str] = frozenset()

    def drops(self, op_name: str, names: tuple[str, ...]) -> bool:
        """Whether this rung keeps no value made by `op_name` that carries `names` for its backward."""
        if self.scope not in op_name or FIXED_SCOPE in op_name:
            return False
        if self.save is None:
            return bool(self.recompute.intersection(names))
        return not self.save.intersection(names)


@runtime_checkable
class StatesRecompute(Protocol):
    """A model that states what its remat rung recomputes (`RecomputeStatement`), which a fit search reads
    a miss's live set by, to ask first the rung that recomputes what the miss was short of."""

    def recompute_statement(self) -> RecomputeStatement: ...


@runtime_checkable
class OffloadsResiduals(Protocol):
    """A model at the top of its remat ladder with a sibling that keeps the residuals a lighter rung saves
    in pinned host memory in place of recomputing them (`recompute_offloaded`), else None: no fit rung, as
    it keeps as many device bytes as the top, but another speed, which only the GPUs' timing chooses
    (`dew.training.ahead.compile_ahead`'s frontier)."""

    def recompute_offloaded(self) -> Self | None: ...


@runtime_checkable
class KeepsOnHost(Protocol):
    """A model whose training step keeps something in pinned host memory: residuals its rung offloads, or
    its loop's recomputed passes (`dew.nn.backbones.spanned.offloads`), whose transfers a step's compile
    pipelines (`dew.training.memory.step_compiler_options`); a module around a decoder answers as its
    decoder does (`dew.nn.wrapping.DecoderWrapper`)."""

    def keeps_on_host(self) -> bool: ...


@runtime_checkable
class DerivesServedTables(Protocol):
    """A model whose serving reads tables of its weights alone (a block drafter's readout folded into its
    head, `dew.nn.block_draft.MARKOV_FOLDED`; its passes' merges packed a layer,
    `dew.nn.cross_pass.SERVED_MERGES`), which a server derives once a snapshot of the weights it serves, at
    its start and within a reload's agreement, and hands every call beside them (`dew.inference.serving`)."""

    def served_tables(self, *, drafts: bool = True) -> Callable[[VariableDict], VariableDict] | None:
        """The function of its weights that derives the tables, those its `drafts` read among them where the
        server draws by the model's own drafter, read of the model's structure alone, so a server makes none
        where it returns None; None where the model reads none."""
        ...


@dataclasses.dataclass(frozen=True)
class ProjectionGroup:
    """Projections under `path` in `params` that read one input: `members`,
    `widths` wide, concatenate on the output axis into `packed`, which their
    module reads in their place, one product for a decode step."""

    path: tuple[str, ...]
    packed: str
    members: tuple[str, ...]
    widths: tuple[int, ...]

    @classmethod
    def of(cls, path: tuple[str, ...], packed: str, members: tuple[str, ...],
           projections: Mapping[str, tuple[int, int]]) -> Self:
        """The group of `members`, their widths read from the module's own
        `projections()`, `{name: (inputs, outputs)}`, the geometry its setup builds."""
        return cls(path, packed, members, tuple(projections[name][1] for name in members))

    def split(self, out: jax.Array) -> tuple[jax.Array, ...]:
        """The members' outputs from the packed projection's `out`, in member order, each its slice."""
        ends = np.cumsum(self.widths)
        return tuple(out[..., int(end - width):int(end)]
                     for end, width in zip(ends, self.widths, strict=True))

    def held(self, params: Mapping) -> bool:
        """Whether `params`, the parameters at `path`, hold the group packed or every member."""
        return self.packed in params or all(member in params for member in self.members)


type Routes = tuple[jax.Array, jax.Array | None]
"""A routing replay for one layer: `[..., top_k]` expert ids the rollout
engine used, and `[...]` booleans marking the tokens its record covers (None
for all of them).

Routing replay (R3, arXiv 2510.11370; verl 12ebe0c `router_replay_patch.py`)
trains a mixture on the engine's experts, so a top-k flip between the
engine's numerics and the trainer's cannot move a token to experts that
never produced its sample. Only the selection is replayed; the gate weights
come from this forward's scores, so the router keeps its gradient. An
uncovered token keeps the router's choice, as verl's replay mask does, and
the sown `indices` are the replayed ones, so a balancing bias counts where
the tokens went. The stack hands each layer its slice of a `[B, S, layers,
top_k]` record (`CausalTransformer.hidden_states`)."""


@runtime_checkable
class RoutingEntries(Protocol):
    """A model replaying an engine's routing record (`Routes`) an entry each time one of its layers runs,
    which states the stack layer each entry runs (`looping.routed_physical`): a record of one entry a stack
    layer reads as one an entry (`looping.per_entry`), as a rollout's records are packed
    (`dew.objectives.rl.sessions.per_entry_routing`); None where it replays none so (a wrapper's over a
    decoder stating none, `dew.nn.wrapping.DecoderHooks`)."""

    def routing_entries(self, steps: int | None = None) -> tuple[int, ...] | None: ...


@runtime_checkable
class RoutesBlocks(Protocol):
    """A routed feed-forward that chooses experts block by block (LLaDA2.2's), each block of
    `routing_block` places sharing a shortlist when that is set: its caller hands it each token's
    block (`dew.nn.inputs.routing_blocks`)."""

    @property
    def routing_block(self) -> int | None: ...


@runtime_checkable
class RoutesExperts(Protocol):
    """A module whose call takes `routes`, a layer's replayed experts, because
    it routes over experts: a routed feed-forward, or a token mixer holding one
    (an MLP in the mixer's slot)."""

    @property
    def routes_experts(self) -> bool: ...

    def __call__(self, x: jax.Array, *, routes: Routes | None = None) -> jax.Array: ...


@runtime_checkable
class RoutesBySite(Protocol):
    """A token mixer composed of routed sites (a parallel layer's branches, `dew.nn.mixers.parallel`):
    `routed_sites` are their paths below it, `/`-joined branch names, and its call takes `routes` as each
    site's own record by its path (`dew.nn.inputs.LayerInputs.experts`) beside the coverage."""

    @property
    def routed_sites(self) -> frozenset[str]: ...


def routed_children(children: Mapping[str, object]) -> dict[str, tuple[str, ...]]:
    """Those of a composite's named `children` that route over experts (`RoutesExperts`), by name, each with
    its routed sites' paths below the composite: its name, or a composed child's (`RoutesBySite`) sites
    below its name."""
    return {name: (tuple(f'{name}/{site}' for site in sorted(child.routed_sites))
                   if isinstance(child, RoutesBySite) else (name,))
            for name, child in children.items() if isinstance(child, RoutesExperts) and child.routes_experts}


def partitioned_routes(routed: Mapping[str, tuple[str, ...]], records, covered: jax.Array | None
                       ) -> dict[str, tuple]:
    """A composite's routing replay, `records` beside their `covered` tokens, as each routed child's own
    (`routed_children`), by its name: a leaf site's record, or a composed child's records by their paths
    below it, each beside the coverage as it is. `records` is a layer's one record, which replays its
    one routed site, or records keyed by site path (`dew.nn.inputs.LayerInputs.experts`); a record for
    several sites, or one that names not every routed site, raises `ValueError`. The one partition a
    decoder's layer (its mixer and its feed-forward) and a parallel mixer (its branches) make."""
    if records is None:
        return {}
    sites = [site for paths in routed.values() for site in paths]
    if not isinstance(records, Mapping):
        if len(sites) != 1:
            raise ValueError(f"a layer's one routing record replays one routed site, and sites "
                             f"{sorted(sites)} route; key the record by site path")
        records = {sites[0]: records}
    if missing := sorted(set(sites) - set(records)):
        raise ValueError(f"the routing record names {sorted(records)}, not the routed sites {missing}")
    return {name: (records[name] if paths == (name,)
                   else {site[len(name) + 1:]: records[site] for site in paths}, covered)
            for name, paths in routed.items()}


@runtime_checkable
class ProjectionSites(Protocol):
    """A bound module's packed groups, its own and its children's."""

    def projection_groups(self) -> tuple[ProjectionGroup, ...]: ...


def held_groups(inner: Serving, name: str, variables: Mapping[str, Mapping]) -> tuple[ProjectionGroup, ...]:
    """The groups `inner`, held under `name` in a wrapper's variables, declares
    (`Serving.inference_projection_groups`), at their paths in the wrapper's tree: what a module
    around a decoder answers as its own groups, a multimodal model's around its language model or
    a user's around Dew's decoder."""
    held = {collection: tree[name] for collection, tree in variables.items() if name in tree}
    return tuple(dataclasses.replace(group, path=(name, *group.path))
                 for group in inner.inference_projection_groups(held))


def declared_groups(*modules: nn.Module) -> tuple[ProjectionGroup, ...]:
    """The groups the bound `modules` declare, in order; a module declaring none adds none."""
    return tuple(group for module in modules if isinstance(module, ProjectionSites)
                 for group in module.projection_groups())


@runtime_checkable
class Serving(Protocol):
    """What a server reads off a decoder. `inference_projection_groups` names
    the packed groups `variables` hold, packed or as every member (the packer
    checks the members concatenate; a model that does not decode
    autoregressively names none). It reads which parameters the tree holds and
    their shapes, never their values or placement, and the model is an unbound,
    hashable module, so its answer is kept per model and tree shape
    (`dew.nn.projections`) and is called over `jax.ShapeDtypeStruct`
    leaves. `cache_rebuild_position` is where cached
    keys go stale and the prefix is recomputed (LongRoPE's long factors,
    Phi-3), or None. `mixed_admission_refusal` says why its layers would not
    run a mixed call (`dew.nn.inputs.Admitted`) as separate decode and
    prefill calls would, or None. `split_prefill_refusal` says why it
    prefills each prompt whole, a prompt taken in pieces or after a prefix
    another request cached computing something its whole prefill does not,
    and what serves those modes instead, or None."""

    def inference_projection_groups(self, variables: Mapping[str, Mapping]
                                    ) -> tuple[ProjectionGroup, ...]: ...

    @property
    def cache_rebuild_position(self) -> int | None: ...

    def mixed_admission_refusal(self) -> str | None: ...

    def split_prefill_refusal(self) -> str | None: ...


@runtime_checkable
class BlockReading(Protocol):
    """A decoder whose trunk layers may read a block whole (`AttentionMixer.bidirectional_blocks`: a block's
    tokens see each other both ways). `block_chunks` lists each trunk layer that reads blocks by its attention
    chunk, None where it has none. A prefix run needs one: its blocks reach a model call as `block_groups`,
    and a layer that reads none computes them causally."""

    def block_chunks(self) -> tuple[int | None, ...]: ...


def whole_block(chunks: tuple[int | None, ...]) -> bool:
    """Whether a layer that reads blocks reads every block whole: one with no attention chunk. A chunk is
    a run of places counted from 0 (`chunk_mask`), and a block's places start wherever its tokens sit in
    their document, a window that continues a document or a prompt after cached tokens included, so a
    chunk of any length cuts a block that crosses one of its multiples. The loss drops every target inside
    a block, so a layer must read the block's every token for its targets to be ones its source saw."""
    return any(chunk is None for chunk in chunks)


def refuse_block_reading(model: nn.Module, reading: str) -> None:
    """Refuse `reading` blocks (a prefix run's, a batch's) where `model` cannot read them whole: it needs a
    trunk layer that reads blocks (`block_chunks_of`) with no attention chunk (`whole_block`). The loss drops
    the targets inside a block, which the trunk sees only where a layer reads the whole block. A prefix run
    and a batch that carries its own blocks are both admitted by this one rule."""
    chunks = block_chunks_of(model)
    if not chunks:
        raise ValueError(f"{reading} needs a trunk layer that reads blocks "
                         f"(MixerBase.reads_blocks), and {type(model).__name__} has none")
    if not whole_block(chunks):
        raise ValueError(f"{reading} is read whole only by a layer with no attention chunk, and every layer "
                         f"of {type(model).__name__} that reads blocks has one ({list(chunks)}), which cuts "
                         "a block that crosses its multiples")


def refuse_prefix(model: nn.Module, prefix: int | Literal["prompt"] | None, *, longest: int | None) -> None:
    """Refuse a prefix run the model or its values cannot take. A prefix is "prompt" or a positive number of
    tokens, at most `longest` where a longest row is declared, and its blocks are read as a batch's are
    (`refuse_block_reading`)."""
    if prefix is None:
        return
    if prefix != "prompt" and (type(prefix) is not int or prefix < 1):
        raise ValueError(f"prefix is 'prompt' or a positive number of tokens, got {prefix!r}")
    if isinstance(prefix, int) and longest is not None and prefix > longest:
        raise ValueError(f"prefix {prefix} is more tokens than the longest row, {longest}")
    refuse_block_reading(model, "a prefix's blocks")


@runtime_checkable
class ShiftsLogits(Protocol):
    """A masked-diffusion model that declares how its logits line up with its inputs: with
    `shifted_logits`, position i's prediction is position i-1's logits (Dream-v0's). A model that
    declares nothing predicts each position's own."""

    @property
    def shifted_logits(self) -> bool: ...


@runtime_checkable
class PositionCapacity(Protocol):
    """A model that declares the most places a row may hold that its positions cover, which a row longer
    than that would read past (a learned table's rows), None where its positions cover any (rotary,
    ALiBi): what a training row's length is checked against, apart from its decode cache's capacity
    (`Bounded.max_seq_len`). A model that declares none is checked for none."""

    @property
    def position_capacity(self) -> int | None: ...


@runtime_checkable
class StatesVocabulary(Protocol):
    """A model that declares its vocabulary, the rows of the table its token ids index, which the host
    checks read to refuse an id outside it (`dew.nn.blocks.token_table`), whether or not it declares a
    cache's capacity (`Bounded`)."""

    @property
    def vocab_size(self) -> int: ...


@runtime_checkable
class HiddenWidth(Protocol):
    """A token backbone that exposes its residual hidden width (`emb_features`)."""

    @property
    def emb_features(self) -> int: ...


@runtime_checkable
class LogitsWidth(Protocol):
    """A model whose head scores fewer tokens than its table holds rows: its logits' width (Inkling 2's
    200058 of 201024 rows, `CausalTransformer.output_vocab`)."""

    @property
    def logits_width(self) -> int: ...


def logits_width(model: StatesVocabulary | LogitsWidth) -> int:
    """The width of `model`'s logits: its own where it states one (`LogitsWidth`), else its vocabulary's."""
    return model.logits_width if isinstance(model, LogitsWidth) else model.vocab_size


@runtime_checkable
class Bounded(StatesVocabulary, Protocol):
    """A model that declares its vocabulary and cache capacity, which the host
    checks read to refuse an id outside the vocabulary or a request that would
    overflow the cache; a model that declares neither is checked for neither."""

    @property
    def max_seq_len(self) -> int | None: ...


@runtime_checkable
class StatesContext(Protocol):
    """A decoder whose largest cache may pass the one it opens by default (`Bounded.max_seq_len`): the
    context its checkpoint states, below which a loader opens its default cache
    (`dew.interop.decoder_parts.context_lengths`), and which a request's cache may take
    (`cache_ceiling`), the decoder resized to it (`CacheCapacity.with_cache_capacity`); None where it
    states no cache."""

    @property
    def longest_cache(self) -> int | None: ...


def cache_ceiling(model) -> int | None:
    """The largest cache `model` admits: the longest it states (`StatesContext`), else its default one
    (`Bounded`), None where it declares neither; a wrapper answers for the decoder it holds. A request's
    cache is sized within it (`dew.inference.tasks`, `dew.inference.serving`), and
    `dew.sampling.text` refuses one past the cache it is given."""
    if isinstance(model, StatesContext):
        return model.longest_cache
    declared = model.max_seq_len if isinstance(model, Bounded) else None
    return declared if type(declared) is int else None


@runtime_checkable
class Decoding(Protocol):
    """A decoder that continues its rows token by token: `init_cache` opens the
    cache its decode calls (`decode=True`) write, a position a call, as its
    holders state it (`dew.nn.kv_cache.HoldsCache`), tracing no forward; a
    tier-3 model's external graph states its cache only through its step's
    trace (`dew.interop.torchax_fallback`). A caller that appends with those
    calls itself, past `generate`'s and the server's host checks, reads
    `dew.nn.kv_cache.overflowed` after them."""

    def init_cache(self, batch_size: int) -> None: ...


@runtime_checkable
class Layered(Protocol):
    """A decoder that declares its decode cache's layout, as `CausalTransformer` does, and gives
    the same model over another (`with_kv_cache`): a wrapper answers for the decoder that holds
    the cache."""

    @property
    def kv_cache(self) -> KVCache: ...

    def with_kv_cache(self, layout: KVCache) -> Self: ...


@runtime_checkable
class RoundsExperts(Protocol):
    """A decoder whose routed experts can round their input rows to a narrow format, as `CausalTransformer`
    does: a quantized release's load states each layer's."""

    @property
    def expert_inputs(self) -> ExpertForms | tuple[ExpertForms, ...]: ...

    def with_expert_inputs(self, forms: Mapping[int, str | Mapping[str, str | None] | None]) -> Self: ...

    def projection_inputs(self) -> Mapping[int, FrozenDict[str, str]]: ...


class HookedDecoder(Bounded, CacheCapacity, Layered, Protocol):
    """A decoder a module around it forwards its hooks to (`dew.nn.wrapping.DecoderHooks`): its vocabulary
    and bounds, its cache's layout and the same decoder at another layout or capacity. The rest the module
    reads through the protocol the decoder states, where it states one."""


def block_chunks_of(model: nn.Module | HookedDecoder) -> tuple[int | None, ...]:
    """The attention chunk of each trunk layer that reads blocks whole, None where a layer has none; empty for
    a model that says nothing, or whose layers read none (`BlockReading`)."""
    return model.block_chunks() if isinstance(model, BlockReading) else ()


@runtime_checkable
class Exposing(Protocol):
    """A decoder that hands back its hidden states beside its logits, which a
    drafting strategy seeds from; without them a model decodes but cannot draft."""

    def states_and_logits(self, tokens: jax.Array, **kwargs: ModelKwarg) -> tuple[jax.Array, jax.Array]: ...


@runtime_checkable
class Selective(Protocol):
    """A decoder that scores one position per row instead of them all, so its
    prefill runs the head only on the slot the first draw reads; its prediction
    states beside the logits, or None for a decoder that keeps none, whose decode
    steps carry none (`dew.sampling.strategies.DecoderState.hidden`)."""

    def states_and_logits_at(self, tokens: jax.Array, slots: jax.Array, **kwargs: ModelKwarg
                             ) -> tuple[jax.Array | None, jax.Array]: ...


@runtime_checkable
class Predicting(Protocol):
    """A decoder that declares how many multi-token prediction depths it carries."""

    @property
    def num_nextn_predict_layers(self) -> int: ...


def prediction_depths(model: nn.Module) -> int:
    """How many multi-token prediction depths the model declares; none unless it is `Predicting`. Its
    shortest call reads one token more: each depth pairs a state with the token after it."""
    return model.num_nextn_predict_layers if isinstance(model, Predicting) else 0


@runtime_checkable
class PredictsSparsely(Protocol):
    """A decoder that says whether its prediction depths choose the keys each query reads (QSA's do), a choice
    the steps of one draft can share (`dew.sampling.strategies.Speculative.share_selection`)."""

    @property
    def prediction_selects(self) -> bool: ...


def predicts_sparsely(model: nn.Module) -> bool:
    """Whether the model's prediction depths choose the keys each query reads; none's unless it says so
    (`PredictsSparsely`)."""
    return isinstance(model, PredictsSparsely) and model.prediction_selects


@runtime_checkable
class BlockDrafting(Protocol):
    """A decoder that may carry a block drafter: DeepSeek's DSpark (V4.1, V4-Flash-0731) or a Markov
    block drafter (Inkling 2's, `dew.nn.block_draft`), which drafts a whole block per pass from the context
    its target layers record instead of chaining prediction depths."""

    @property
    def drafts_blocks(self) -> bool: ...


@runtime_checkable
class VisitDrafting(Protocol):
    """A looped decoder whose block drafter reads the visits its loop's passes record (a Markov block
    drafter's, `dew.nn.block_draft`), apart from `BlockDrafting`, which a drafter of no loop (DSpark's)
    meets without it (row 17708: required there, it refused every such drafter)."""

    @property
    def drafted_passes(self) -> int:
        """The fewest passes of its loop whose forward records every visit its drafter's taps name (a Markov
        block drafter's, `CausalTransformer.visits`), one where they name none (a DSpark drafter's layers)."""
        ...


@runtime_checkable
class Generating(Protocol):
    """A decoder that says, after examining the layers it builds, why a
    generation loop cannot continue its rows token by token, or None; a
    sampler refuses with that reason without knowing where a family keeps
    the layers that cause it."""

    def generation_refusal(self) -> str | None: ...


@runtime_checkable
class ForkedCalls(Protocol):
    """A decoder that says, after examining the layers it builds, why a call over forks
    (`dew.layout.Forks`: documents that continue another, a shared prefix computed once) would not compute
    each document as its own row of its ancestors and itself does, or None (`fork_refusal`; with `train`,
    as a training step runs it, its dropout drawing at random), such a call refused; and why rows that
    begin alike should not be packed over their shared prefixes (`prefix_sharing_refusal`): that reason,
    or a layer that computes a call over forks at more work than the rows laid whole (an in-context memory
    off its shared recurrence). A caller that packs rows over their shared prefixes
    (`dew.data.forked_rows.ForkedRows`) lays them whole where the second says why; a model that does not
    state it is laid whole too."""

    def fork_refusal(self, train: bool = False) -> str | None: ...

    def prefix_sharing_refusal(self, train: bool = False) -> str | None: ...


@runtime_checkable
class DecoderTraining(Predicting, Protocol):
    """What a decoder trains beside its next token: its multi-token prediction
    depths (arXiv 2412.19437, section 2.2; `apply`'s `method='mtp_hidden_states'`
    and `'mtp_logits'`, `Predicting`), which with `mtp_hyper_connections` set
    read the residual streams a forward sows under `prediction_inputs/states`,
    and the mixers it declares with an indexer an objective trains (`IndexedMixer`)."""

    @property
    def mtp_hyper_connections(self) -> HyperConnections | None: ...

    @property
    def indexed_mixers(self) -> tuple[IndexedMixer, ...]: ...


class IndexedMixer(Protocol):
    """A mixer kind carrying an indexer an objective trains (`MixerBase.indexed_mixers`): DeepSeek's lightning
    indexer (`MLAMixer`), MSA's index branch (`BlockSparseAttentionMixer`); `sparse` where its selection
    picks the keys each query attends, its indexer trained beside dense attention where not."""

    @property
    def sparse(self) -> bool: ...


@runtime_checkable
class LayerStates(Protocol):
    """A model whose forward keeps its layers' residual states, each layer's output before the
    final norm, for a reader of a middle layer's features: applied with
    `capture_intermediates=model.capture_layers` and `model.layer_collections` mutable, the
    collections it returns hold them, and `model.layer_state(collections, index)` reads layer
    `index`'s (0-based; -1 is the last). A layer a loop runs more than once is read at its last
    pass, the state the layers after it read."""

    layer_collections: tuple[str, ...]

    def capture_layers(self, module: nn.Module, method: str) -> bool: ...

    def layer_state(self, collections: Mapping[str, Mapping], index: int) -> jax.Array: ...


@runtime_checkable
class TritonGemm(Protocol):
    """Whether a mixer of a model keeps XLA's Triton GEMM fusions (`MixerBase.keeps_triton_gemm`)."""

    @property
    def keeps_triton_gemm(self) -> bool: ...


@runtime_checkable
class WorksBySlot(Protocol):
    """Whether a mixer of a model works over every slot of the cache a call is handed
    (`MixerBase.works_by_slot`), or `drafting`, its block drafter, which attends a row's whole context under a
    mask: a server's steps over a dense cache then stop at their rows' reach."""

    def works_by_slot(self, *, drafting: bool) -> bool: ...


@runtime_checkable
class LaneStates(Protocol):
    """A decoder whose layers hand a row's own state from one lane of a prompt to the next in a mixed call
    (`dew.nn.lanes`): `lane_states` names the cache leaves that hold such a state
    (`MixerBase.lane_states`) over its parameters, arrays or their shapes, whose dtype it computes in where
    it states none (`computes_in`); none where some layer takes each piece as a row's own."""

    def lane_states(self, params: Mapping) -> frozenset[str]: ...


@runtime_checkable
class BlockDenoiser(Protocol):
    """A diffusion language model that generates a canvas at a time, as
    DiffusionGemma does. `init_cache` allocates `batch_size` rows of a
    prefix cache, and `encode` appends clean tokens to it: a prompt, with its
    `ModelInputs` fields, or a committed canvas. Calling the model refines a
    `canvas_length` canvas against that frozen cache and returns its `[B,
    canvas_length, vocab_size]` logits, self-conditioned on the previous step's
    (`self_conditioning_logits`, a zero signal in rows whose
    `self_conditioning_mask` is false); `max_seq_len` bounds the prompt and
    its canvases. A canvas is refined at the logical `positions` that continue
    its prompt's, None where the prompt gives none and the cache's cursor
    places it, and committed at them laid out as its `coordinates`, the one
    layout a method past `__call__` reads (ledger 1122). A causal language
    model scores tokens too, but runs none of these, so it is not one."""

    @property
    def canvas_length(self) -> int: ...

    @property
    def vocab_size(self) -> int: ...

    @property
    def max_seq_len(self) -> int: ...

    def init_cache(self, batch_size: int) -> None: ...

    def encode(self, tokens: jax.Array, *, coordinates: Coordinates | None = None) -> jax.Array: ...

    def __call__(self, tokens: jax.Array, *, self_conditioning_logits: jax.Array | None = None,
                 self_conditioning_mask: jax.Array | None = None,
                 positions: jax.Array | None = None) -> jax.Array: ...


@runtime_checkable
class LayerScalars(Protocol):
    """A model with per-layer output scalars that a fine-tune trains, as
    DiffusionGemma's published SFT does: `with_trainable_layer_scalars` is
    the model that trains them, and `trainable_variables` the source's tree
    as that model reads it."""

    def with_trainable_layer_scalars(self) -> Self: ...

    def trainable_variables(self, variables: VariableDict) -> VariableDict: ...


@runtime_checkable
class RequiresText(Protocol):
    """A denoising model that cannot run without text, which reaches it under
    the keyword `text_keyword` on every call. Any other runs unconditionally."""

    @property
    def text_keyword(self) -> str: ...


@runtime_checkable
class IntervalModel(Protocol):
    """A denoising model that, with its `interval` field set
    (`model.clone(interval=True)`), embeds the `duration` an interval process
    hands it beside its time, a missing one as zero; unset, it refuses one."""

    @property
    def interval(self) -> bool: ...


@runtime_checkable
class DrawsAlone(Protocol):
    """A decoder whose decode state moves with every token it reads, past what a cache's cursor rewinds
    (an in-context level's chain, `dew.objectives.lm.adaptation.InContextDecoder`): it draws one token a
    row at a time (`dew.sampling.strategies.Sample`), and a strategy that reads tokens it then rejects or
    reorders (a speculative block's, a beam's) is refused, naming `draws_alone`'s reason."""

    @property
    def draws_alone(self) -> str: ...


@runtime_checkable
class TimeScaled(Protocol):
    """A denoising model whose `time_scale` field is its time's unit: at scale
    s on time t (and duration d) it computes what it does at s / k on k t (and
    k d). A loss that differentiates it in time needs the scale small
    (`dew.objectives.diffusion.few_step.SMOOTH_TIME_SCALE`). A table of time
    features in the variables, as `FourierEmbedding`'s, is drawn at `init`'s
    scale and loaded variables keep theirs."""

    @property
    def time_scale(self) -> float: ...


@runtime_checkable
class Adapted(Protocol):
    """Marks a module class an adapter already wrapped, at any depth of its wrappers (`dew.lora`): the
    interceptor its `apply` and `init` run under and the names it binds.

    The wrapper subclass declares the interceptor its `apply` and `init` run
    under, which is the whole record that a class was adapted: a second
    adapter over it would run one branch inside the other. Declared here, below
    the adapters, so a reader of a model's tree asks it without importing them.
    """

    _dew_lora_interceptor: ClassVar[Interceptor]
    _dew_lora_bound: ClassVar[_Bound]

    @staticmethod
    def _dew_layer_tree(variables: VariableDict) -> VariableDict:
        """The adapted store a layer at a time with every group apart, its base's own tree (`model_tree`),
        each factor beside its layer's projection: what a pass that calls the model's modules directly and
        writes a tree of its own reads (a quantization's annotation, `dew.quantization`, whose rules name
        each projection)."""
        ...
