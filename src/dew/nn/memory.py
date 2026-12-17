"""In-context memory: a layer whose inner network's parameters update over the sequence (ledger 1645).

A token's views of the stream, `k_t`, `v_t`, `q_t`, train the inner network `f(W; .)` on an objective
of its own, and the token reads the updated network:

    g_t = grad_W objective(f(W_t'; k_t), target_t)      gradients at the chunk's start state W_t'
    S_t = mu_t S_{t-1} - theta_t g_t                     momentum (mu = 0 without it)
    W_t = a_t W_{t-1} + S_t                              retention (a = 1 - alpha; 1 without it)
    y_t = f(W_t; q_t)                                    or f(W_t'; q_t) where a chunk commits at its end

(Titans, arXiv 2501.00663, Eq 8-15; TTT, arXiv 2407.04620, Eq 2-6; Miras, arXiv 2504.13173, Eq 10, 13,
28; Nested Learning, arXiv 2512.24695, Eq 71, 84-90.) The target is the value view (`given`) or the
network's own image of it at the chunk's start, `f(W_t'; v_t)` (`self_generated`, Nested Learning
Eq 84). A chunk of `chunk` tokens takes every gradient at the state it starts from, counted from its
document's first real token; `chunk=1` is online gradient descent. Each token reads the network its
own step updated, or, where the chunk commits its steps at its end (`commit`), the network its chunk
started from (a continuum-memory level, Nested Learning Eq 71). A document's first token starts from
W_0, the network's meta-learned parameters, with no momentum; the parameters the inner loop never
steps (`slow`) stay at W_0 throughout.

The state (W, S and the chunk's start) is held in at least float32 whatever the compute dtype, and
the inner gradients and the scans run there: a bfloat16 state drops every step below its ulp. The
readout runs the network at the layer's dtype over the state cast to it, so at a zero step size a
network reads exactly as its W_0 does.

Two computations give the one function. A row of one document runs chunk by chunk: its real tokens
compacted to the front (`valid_order`), each chunk's gradients one `vmap` at the chunk's start, the
momentum and retention across the chunk one associative scan of their affine steps over every leaf at
once (the leaves laid side by side, `_flattened`), and the chunk's readouts one `vmap` over its states.
A packed row, and a cached call, run token by token (`_stepped`), which is the definition. The state is
the network's parameters, a traced carry. Each head's network is this layer's child (`head_0`, ...),
whose parameters are its W_0, and every application runs that child at its own scope over the weights
the step holds, read-only (`_substituted`), so the layer composes with a scanned layer stack and remat,
and a method interceptor the model computes under finds each head's sites at their paths, as at any
child; the chunk's carry is named (`CARRY`) for a remat policy, and where the run's rung recomputes the
chunks (`CHUNK`) it is all the scan keeps of a chunk for its derivative, which recomputes the chunk from it.
The heads run one after another, each vectorized over its rows and tokens, and may hold different trees
(an adapter on one head alone).

An adapter on an inner kernel (`dew.lora`) adds its branch, s drop(x) A B, at every application, as it
does at any Dense, its dropout drawing from each token's key in a forward that carries the dropout
stream. Its update is W_0's: the B factor rides the state with no step of its own, so a retention
forgets it as it forgets W_0, and the memory computes what the adapter's merge computes. A checkpoint's
input quantization at an inner site (`dew.quantization`) rounds that site's input at every application
alike, and Qwix's quantized training quantizes every product of the moving weights, its stochastic
rounding drawing from each token's key. A frozen FP8 record's codes at an inner kernel stand for W_0's
kernel, as they decode: in a memory only W_0 is frozen, and each application multiplies the state the
steps move from it. Qwix's serving quantization stores W_0 quantized, which the steps start from as the
float it decodes to (`dew.quantization.decoded_stored`); each product of the moving weights rounds as
quantized training rounds it (`dew.quantization.moving_weights`), so a served memory computes what the
quantized memory computes from the stored W_0.

A linear memory (`LinearMemory`) on its given target, with no momentum, no orthogonalized or slow
weights and each token reading its own step, whose heads each compute the linear map of their input by
the kernel its state moves (no wrapper rounds or drops their inputs or quantizes their products,
`_route`), is a row of the shared linear recurrence (`dew.nn.kernels.recurrence`), and runs there: on the dot
objective its step writes theta k v^T, its retention the decay, at any chunk (the gradient is the same
at every state); on the l2 objective at chunk 1 without retention it is the delta rule with beta theta
(Titans takes the gradient before the retention, the gated delta rule after it, so those differ). A
call runs the recurrence's chunked op (`recurrence_chunk.chunk`, on its kernels where they take the
call) and a cached token its decode step (`recurrence.step`). The recurrence starts each document from
zero, so W_0 enters as its own term: the delta rule's state is W - W_0, written with the values
v - W_0^T k, and the dot rule's W - P_t W_0, P_t the product of the shares the document kept; each
readout adds P_t W_0^T q (P_t one for the delta rule). That readout is computed in at least float32 and
rounded once to the layer's dtype. Its decode cache holds the recurrence's state whichever route a call
takes, as a call's wrappers may take it off the recurrence (an adapter's dropout on a training
forward), whose general path steps the weights that state makes (`_stepped_from_recurrence`).

A linear residual memory with its layer norm (`ResidualMemory`, the norm slow, on the l2 objective, each
token reading its own step) runs a call of rows of one document on its mini-batched form
(`recurrence_inner.chunk`, `_mini_batch`): TTT-Linear's with its bias and no momentum or retention
(`recurrence_inner.TTT`), Titans' without its bias, with or without them (`recurrence_inner.Titans`, rows 1449
and 14199). The rows are compacted as the chunked path compacts them, each mini-batch its chunk, the form's
whole computation in at least float32, a mini-batch's steps composed apart from the state it entered as the
chunked path composes a chunk's. A packed row, a cached call, a call over forks and a head a wrapper computes
otherwise take the general path.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping
from typing import ClassVar, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, traverse_util
from flax.core import lift
from flax.linen.transforms import lift_direct_transform
from flax.typing import Dtype, PrecisionLike

from dew.layout import Coordinates, prefix_sum, valid_order
from dew.newton_schulz import NEWTON_SCHULZ, newton_schulz
from dew.nn import linear
from dew.nn.activations import logistic
from dew.nn.dense import Dense
from dew.nn.documents import within_documents
from dew.nn.kernels import generation, recurrence, recurrence_chunk, recurrence_inner, selection
from dew.nn.kv_cache import (
    ROUNDING_KEYS,
    AdmittedRows,
    Opened,
    admitted_rows,
    cache_variables,
    is_staged,
    kept,
    stated,
)
from dew.nn.precision import softplus
from dew.nn.residuals import DELTA_RESIDUALS, MEMORY_RESIDUALS, memory_chunks
from dew.nn.scatter import gather_positions
from dew.nn.sharding import LOW_RANK_FACTORS, rows_like
from dew.quantization import (
    LinearProducts,
    decoded_frozen_fp8,
    decoded_stored,
    moving_weights,
    quantized_products,
)

from .inputs import PLAIN_CALL, MixerCall, coordinates_of, counted_places, sequence_blocks
from .mlp import GatedMLP
from .norms import LayerNorm
from .precision import at_least_fp32, l2norm

CARRY = MEMORY_RESIDUALS[0]
CHUNK = MEMORY_RESIDUALS[1]
"""The name of the state a chunk hands the next (`checkpoint_name`), for a remat policy to save
(`dew.nn.residuals.RESIDUALS`), and of a chunk's own values, which a rung naming it recomputes from that
state (`residuals.RECOMPUTED`: the heaviest rung's, `decoder_block.recomputed_inside`)."""

STATE, MOMENTUM, START, COUNT = "memory_state", "memory_momentum", "memory_start", "memory_count"
"""The decode cache's variables: the network's fast parameters now, the momentum, the parameters at the
chunk's start, and the real tokens of each row's current document seen, rows first. A row that has
seen none starts from W_0."""
GRADIENT, TARGET, READ = range(3)
"""The uses of a token's network, which its dropout key folds in apart: the gradient's prediction at
its key, a self-generated target at its value, and its readout at its query."""

ADAPTER_A, ADAPTER_B = LOW_RANK_FACTORS
"""An adapter's factors beside an inner kernel (`dew.lora`): A held as W_0 holds it, B riding the state
with no step of its own (`InContextMemory._gradient`)."""

KEPT = "memory_kept"
"""A linear memory's decode cache beside its recurrence state (`STATE`): the log of the share of W_0
each row's current document keeps, the sum of its log retentions, rows first."""


@dataclasses.dataclass(frozen=True)
class Objective:
    """The loss a token's prediction `f(W; k)` takes against its target, summed over the features:
    `dot`, -<p, v> (linear attention's, Nested Learning Eq 17); `l2`, 1/2 ||p - v||^2 (Titans Eq 12
    with Appendix C's 1/2); `lp`, ||p - v||_p^p (Miras Eq 10); `huber`, Huber's loss of each feature's
    error at `delta` (Miras Eq 13); `l2_or_l1`, the l2 loss while the whole error's norm is at most
    `delta`, else `delta` times its l1 norm (Miras Eq 16, Yaad's Eq 26), so past `delta` every feature
    steps `delta` times its error's sign, however small its own error."""

    kind: Literal["dot", "l2", "lp", "huber", "l2_or_l1"] = "l2"
    p: float = 3.0
    delta: float = 1.0

    def __post_init__(self):
        if self.kind not in ("dot", "l2", "lp", "huber", "l2_or_l1"):
            raise ValueError(f"an objective is dot, l2, lp, huber or l2_or_l1, not {self.kind!r}")
        if self.kind == "lp" and self.p < 1:
            raise ValueError(f"an lp objective takes p >= 1, got {self.p}")
        if self.kind in ("huber", "l2_or_l1") and self.delta <= 0:
            raise ValueError(f"a {self.kind} objective takes a positive delta, got {self.delta}")

    def __call__(self, prediction: jax.Array, target: jax.Array) -> jax.Array:
        error = prediction - target
        if self.kind == "dot":
            return -jnp.sum(prediction * target, axis=-1)
        squares = 0.5 * jnp.sum(jnp.square(error), axis=-1)
        if self.kind == "l2":
            return squares
        size = jnp.abs(error)
        if self.kind == "lp":
            return jnp.sum(size ** self.p, axis=-1)
        if self.kind == "l2_or_l1":
            # ||p - v|| <= delta, squared on both sides.
            return jnp.where(2 * squares <= self.delta ** 2, squares, self.delta * jnp.sum(size, axis=-1))
        return jnp.sum(jnp.where(size <= self.delta, 0.5 * jnp.square(error),
                                 self.delta * (size - 0.5 * self.delta)), axis=-1)


@dataclasses.dataclass(frozen=True)
class Gate:
    """A per-token scalar a head: `value` itself, or, without one, `scale * sigmoid(x w + b)` of the
    token's stream (TTT's eta(x) = eta_base sigmoid(theta_lr x), Sec 2.7), `b` starting at `bias`."""

    value: float | None = None
    scale: float = 1.0
    bias: float = 0.0


class LinearMemory(nn.Module):
    """`W k`, `W` square over the view's width: a linear memory (TTT-Linear's f_lin without its norm and
    residual, Titans' linear case)."""

    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return Dense(x.shape[-1], use_bias=False, dtype=self.dtype, precision=self.precision,
                     name="kernel")(x)


class ResidualMemory(nn.Module):
    """`x + N(f_res(x))`: f_res linear (`hidden` None) or `Dense(D) . activation . Dense(hidden)`, the
    ungated `GatedMLP` (`up`, `down`), N a layer norm of `epsilon` or none. TTT's f (Sec 2.7: LN and
    residual, f_lin or a 4x GELU MLP), Titans' linear memory with its layer norm (a linear f_res without
    its `bias`, fla's `chunk_titans_linear_ref`), Nested Learning's memories (Eq 89, no norm) and Miras'
    (Sec 5.3). `activation` names one of `dew.nn.activations.UNGATED`; `bias` is the linear f_res's."""

    hidden: int | None = None
    activation: Literal["gelu", "silu", "relu"] = "gelu"
    norm: bool = True
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    # After every field a caller may give by position, so `ResidualMemory(None, "gelu", True, None)` reads its
    # fourth as its dtype (a bias ahead of it read the dtype's None).
    bias: bool = True
    epsilon: float = 1e-6

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        if self.hidden is None:
            branch = Dense(x.shape[-1], use_bias=self.bias, dtype=self.dtype, precision=self.precision,
                           name="down")(x)
        else:
            mlp = GatedMLP(self.hidden, x.shape[-1], self.activation, use_bias=True, linear=Dense,
                           names=("up", "down"), dtype=self.dtype, precision=self.precision)
            nn.share_scope(self, mlp)
            branch = mlp(x)
        if self.norm:
            branch = LayerNorm(epsilon=self.epsilon, dtype=self.dtype, name="norm")(branch)
        return x + branch


class MLPMemory(nn.Module):
    """Titans' deep memory: dense layers of the `hidden` widths, then one back to the view's width,
    `activation` between them (Sec 3.1), `layers_{i}` each: each two layers in turn an ungated
    `GatedMLP`, a last odd one a `Dense`. `activation` names one of `dew.nn.activations.UNGATED`."""

    hidden: tuple[int, ...]
    activation: Literal["gelu", "silu", "relu"] = "silu"
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        widths = (*self.hidden, x.shape[-1])
        for first in range(0, len(widths), 2):
            if first + 1 == len(widths):
                return Dense(widths[first], dtype=self.dtype, precision=self.precision,
                             name=f"layers_{first}")(x)
            # A pair before further layers applies the activation after its second map too.
            mlp = GatedMLP(widths[first], widths[first + 1], self.activation, use_bias=True, linear=Dense,
                           in_features=x.shape[-1], activation_after=first + 2 < len(widths),
                           names=(f"layers_{first}", f"layers_{first + 1}"), dtype=self.dtype,
                           precision=self.precision)
            nn.share_scope(self, mlp)
            x = mlp(x)
        return x


class InContextMemory(LinearProducts):
    """The in-context memory layer `[B, S, D] -> [B, S, D]` (the module docstring).

    `network` is the inner network, any module that maps one vector of the view's width to one of the
    same width and takes a `dtype` (`LinearMemory`, `ResidualMemory`, `MLPMemory`, an existing block
    such as `GatedMLP`); it runs as each head's scope stores it, at the dtype each use asks, and its
    parameters, drawn at init, are W_0. `heads` memories run side by side over the views split into
    heads of `head_features`. A view is projected from the stream, or the stream itself where its
    `project_*` is off, as a continuum-memory level reads its block's input (one head). `gates` are the
    step size theta (`learning_rate`), the momentum mu (None: none) and the retention alpha (None: none).
    `output` projects the heads' readouts back to the stream's width.
    """

    network: nn.Module
    heads: int = 1
    head_features: int | None = None
    objective: Objective = Objective()
    target: Literal["given", "self_generated"] = "given"
    learning_rate: Gate = Gate()
    momentum: Gate | None = None
    retention: Gate | None = None
    chunk: int = 16
    commit: Literal["token", "chunk"] = "token"
    """When a step becomes the network a token reads: each token's at once (`token`, TTT and Titans,
    which read the state their own step updated), or a chunk's at its end (`chunk`): the network stays
    as it is between those scheduled updates, so every token of a chunk reads the network its chunk
    started from, a continuum-memory level's (Nested Learning Eq 71)."""
    orthogonalize: int = 0
    """Newton-Schulz steps orthogonalizing each matrix of a token's gradient before its step, Muon's own
    iteration (`dew.newton_schulz.newton_schulz`, Nested Learning Sec 4.2's Muon-style inner
    update); 0 steps the gradient as it is. Vectors (biases, norm scales) step as they are."""
    slow: tuple[str, ...] = ()
    """The network's parameters, by their top-level names (a submodule's or a parameter's), that the
    inner loop reads at W_0 and never steps: meta-learned by the outer loop alone, as TTT's layer norm
    is (the authors' ttt.py updates only `ttt_param_names`, W1 and b1, and W2 and b2). The rest are
    the fast weights the sequence updates."""
    project_query: bool = True
    project_key: bool = True
    project_value: bool = True
    normalize: bool = False
    output: bool = True
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    # A call over forks, and a server's mixed call, each row's state its own (`dew.nn.kv_cache.AdmittedRows`).
    reads: ClassVar[frozenset[str]] = frozenset({"forks", "admitted"})
    """A call's forks: its shared recurrence carries each document's state and share over them
    (`_recurrent`), and off it each document's chain is a row of its own (`_unfolded`)."""

    def __post_init__(self):
        if self.chunk < 1:
            raise ValueError(f"a memory updates every chunk of one token or more, got {self.chunk}")
        if self.orthogonalize < 0:
            raise ValueError(f"orthogonalize counts Newton-Schulz steps, got {self.orthogonalize}")
        if self.target not in ("given", "self_generated"):
            raise ValueError(f"a memory's target is given or self_generated, not {self.target!r}")
        if self.commit not in ("token", "chunk"):
            raise ValueError(f"a memory commits its steps every token or chunk, not {self.commit!r}")
        if self.heads > 1 and not (self.project_query and self.project_key and self.project_value):
            raise ValueError("a view read as the stream itself is one head's; project it to split heads")
        super().__post_init__()

    def setup(self):
        # Each head's network, a child at its own scope (`head_0`, ...) whose parameters are that head's
        # W_0, computing at the dtype each use's operands carry (`_applied`).
        for head in range(self.heads):
            setattr(self, f"head_{head}", self.network.copy(dtype=None))

    def _views(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, int]:
        """The queries, keys and values `[B, S, H, F]` and the views' width F."""
        features = (self.head_features or x.shape[-1] // self.heads) if self.project_key else x.shape[-1]

        def view(name: str, projected: bool) -> jax.Array:
            if not projected:
                return x[:, :, None, :]
            out = Dense(self.heads * features, use_bias=False, dtype=self.dtype, precision=self.precision,
                        kernel_axes=("embed", "heads" if name == "q_proj" else "kv"), name=name)(x)
            return out.reshape(*x.shape[:2], self.heads, features)

        query, key, value = (view(name, projected) for name, projected in (
            ("q_proj", self.project_query), ("k_proj", self.project_key), ("v_proj", self.project_value)))
        if self.normalize:
            query, key = l2norm(query), l2norm(key)
        return query, key, value, features

    def _logit(self, name: str, gate: Gate, x: jax.Array) -> jax.Array:
        """A projected gate's logit a token and head `[B, S, H]`, in at least float32."""
        logit = Dense(self.heads, dtype=self.dtype, precision=self.precision, name=name,
                      bias_init=nn.initializers.constant(gate.bias))(x)
        return logit.astype(at_least_fp32(self.dtype))

    def _gate(self, name: str, gate: Gate, x: jax.Array) -> jax.Array:
        """The gate's value a token and head `[B, S, H]`, in at least float32."""
        if gate.value is not None:
            return rows_like(jnp.full((*x.shape[:2], self.heads), gate.value, at_least_fp32(self.dtype)), x)
        return gate.scale * logistic(self._logit(name, gate, x))

    def _kept(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """The share `a = 1 - alpha` of the network each token keeps `[B, S, H]` and its log, in at least
        float32: one and zero without a retention."""
        wide = at_least_fp32(self.dtype)
        gate = self.retention
        if gate is None:
            nothing = rows_like(jnp.zeros((*x.shape[:2], self.heads), wide), x)
            return nothing + 1, nothing
        if gate.value is not None:
            alpha = rows_like(jnp.full((*x.shape[:2], self.heads), gate.value, wide), x)
            return 1 - alpha, jnp.log1p(-alpha)
        logit = self._logit("retention", gate, x)
        # log(1 - s sigmoid(z)) = log((1 - s) + e^-z) - log(1 + e^-z): finite wherever s is at most one,
        # where the sigmoid rounds to one included.
        log_kept = jnp.logaddexp(jnp.log1p(-gate.scale), -logit) - softplus(-logit)
        return 1 - gate.scale * logistic(logit), log_kept

    def _heads(self, features: int) -> tuple[_Head, ...]:
        """Each head's network as this call computes it (`_Head`).

        A head's network is its own child, so its parameters are its network's own (`head_0/...`): a
        matrix is one an optimizer steps on its own (Muon orthogonalizes it apart from the other heads')
        and a vector a vector, as its network declares them, and the heads may hold different trees (an
        adapter or an input quantization on one head alone). The first call of an initialization runs
        each network once at its scope over a zero vector of the view's width, so whatever draws there
        draws as at any child: W_0, an adapter's factors, a quantization's annotations. A head's
        frozen FP8 kernel is W_0's as its codes decode (`dew.quantization.decoded_frozen_fp8`): in a
        memory only W_0 is frozen, and every application multiplies the state the steps move from it.

        A weight stored quantized for serving (Qwix's, `dew.quantization.quantize_for_serving`) decodes
        to the float its values and scales hold (`decoded_stored`), the W_0 the steps move from."""
        networks = [getattr(self, f"head_{head}") for head in range(self.heads)]
        if self.is_initializing():
            for network in networks:
                network(jnp.zeros((features,), jnp.float32))
        return tuple(_Head(network, *self._split(dict(nn.meta.unbox(network.variables))))
                     for network in networks)

    @nn.nowrap
    def _split(self, variables: dict) -> tuple[dict, dict, dict]:
        """A head's network's `variables` as a call computes with them (`_Head`): its held weights (its slow
        ones and its adapters' A factors), its other variables, and its moving weights, every weight in at
        least float32 and decoded (frozen FP8 codes, stored quantized kernels). A function of the
        variables alone, which `cache_spec` reads the moving weights' shapes through."""
        wide = at_least_fp32(self.dtype)
        variables = dict(decoded_stored(decoded_frozen_fp8(variables)))
        # Every inner weight is an array now: frozen FP8 codes and stored quantized kernels decoded.
        weights = {path: jnp.asarray(leaf) for path, leaf
                   in traverse_util.flatten_dict(dict(variables.pop("params", {}))).items()}
        unknown = sorted(set(self.slow) - {path[0] for path in weights})
        if unknown:
            raise ValueError(f"slow names {unknown}, which are none of the network's parameters "
                             f"{sorted({path[0] for path in weights})}")
        held = {path for path in weights if path[0] in self.slow or path[-1] == ADAPTER_A}
        return (traverse_util.unflatten_dict({path: weights[path].astype(wide) for path in held}), variables,
                traverse_util.unflatten_dict({path: leaf.astype(wide) for path, leaf in weights.items()
                                              if path not in held}))

    @nn.compact
    def __call__(self, x: jax.Array, call: MixerCall = PLAIN_CALL) -> jax.Array:
        batch, length, _ = x.shape
        query, key, value, features = self._views(x)
        theta = self._gate("learning_rate", self.learning_rate, x)
        mu = (jnp.zeros_like(theta) if self.momentum is None else self._gate("momentum", self.momentum, x))
        a, log_kept = self._kept(x)
        wide = at_least_fp32(self.dtype)
        heads = self._heads(features)
        tokens = coordinates_of(call.metadata, batch, length)
        # Every array of rows this call makes is placed as the stream's rows are (`rows_like`), so an
        # Explicit axis that splits them splits these alike, a scan's carry and a cache among them.
        real = (rows_like(jnp.ones((batch, length), bool), x) if tokens.valid is None
                else jnp.asarray(tokens.valid, bool))
        if tokens.segments is not None:
            real = real & (tokens.segments != 0)
        # Each token's rank among its document's real tokens, which the chunks count from whatever
        # logical positions the call gives, as the chunked path compacts the real tokens from 0.
        places = counted_places(tokens.segments, tokens.valid)
        if places is None:
            places = rows_like(jnp.broadcast_to(jnp.arange(length)[None], (batch, length)), x)
        # A place is an int32 count, as the cache counts a document's tokens (`COUNT`), x64 or not.
        places = places.astype(jnp.int32)
        steps = _Steps(query.astype(wide), key.astype(wide), value.astype(wide), theta, mu, a, real, places,
                       self._keys(x))
        # A call of rows of one document chosen onto the general path (`generation.Choice.MEMORY_FORM`'s
        # "general", which decides such a call alone) takes it, a linear memory's off the shared recurrence
        # too (it ran the recurrence chosen so). A cached call keeps the
        # recurrence's state and a call over forks or packed documents the recurrence's walk of them, as the
        # shared-prefix planner reads a linear memory (`recurrent`): off it, a cached call rounded its update
        # into the baseline weights (`_stepped_from_recurrence`) and a forked one walked a whole row a branch.
        choice = generation.chosen_kernel(generation.Choice.MEMORY_FORM, "derived")
        segments = tokens.max_segments
        general = choice == "general" and not call.decode and tokens.forks is None and segments <= 1
        hooks = None if general else self._route()
        # A call chosen onto the mini-batched form that its route never takes there (a linear memory's on the
        # shared recurrence, a cached call, one over forks or packed documents) is refused before any of it
        # runs, its cache untouched, not run elsewhere unasked.
        if choice == "form" and (
                hooks is not None or call.decode or tokens.forks is not None or segments > 1):
            raise _form_refused("a call its mini-batched form takes none of: a linear memory's on the "
                                "shared recurrence, a cached call, one over forks or over packed documents")
        # A server's mixed call runs its rows apart, each from its own state (`_admitted_read`).
        admitted = admitted_rows(self, call.metadata, length, COUNT) if call.decode else None
        # A cached call's tokens at their places in the row's document, which the cache counts, and its
        # rounding stream from the row's key where the call brings none (`_cached`).
        cached, counted = self._cached(steps, tokens) if call.decode and admitted is None else (None, None)
        if admitted is not None:
            read = self._admitted_read(admitted, hooks, heads, steps, log_kept)
        elif tokens.forks is not None and hooks is None:
            read = self._unfolded(heads, steps if cached is None else cached, tokens, log_kept,
                                  decoded=cached is not None)
        elif cached is not None and self._recurrence() is not None:
            # A linear memory's cache holds the recurrence's state on either route: the route may change
            # between the calls one cache serves, as an adapter's dropout does with the dropout stream.
            read = self._recurrent_decoded(hooks, heads, steps._replace(keys=cached.keys), log_kept, segments,
                                           tokens)
        elif hooks is not None:
            read = self._recurrent(hooks, heads, steps, log_kept, max_segments=segments,
                                   coordinates=tokens)[0]
        elif cached is not None:
            read = self._decoded(heads, cached)
        elif tokens.max_segments > 1:
            read = self._stepped(heads, steps)[0]
        else:
            read = self._one_document(heads, steps, features)
        # A call over forks leaves the cache as it was, its count too (`_recurrent`).
        if counted is not None and tokens.forks is None:
            counted()
        # In the dtype its projections compute in: the layer's, or its query's (an unprojected one's the
        # stream's).
        read = read.astype(self.dtype or query.dtype)
        if self.output:
            read = Dense(x.shape[-1], use_bias=False, dtype=self.dtype, precision=self.precision,
                         kernel_axes=("attention", "embed"), name="o_proj")(read.reshape(batch, length, -1))
        else:
            read = read.reshape(batch, length, -1)
        return read

    def _keys(self, x: jax.Array) -> dict[tuple, jax.Array] | None:
        """Each token and head's key data `[B, S, H, ...]` of every RNG stream the call carries, by the
        stream's name and its key's implementation, each split from its own stream, so the streams stay
        as apart as the call holds them: a training forward's `dropout` and `stochastic_rounding`
        (`training_rngs`), and an initialization's `params`, which a stream the network asks for and the
        call lacks falls back to, as at any child; None without any. An application rewraps each token's
        data in its stream's implementation, a typed rbg key's as rbg, and folds its use in (`_applied`)."""
        assert self.scope is not None, "a bound memory has a scope"
        streams = sorted(self.scope.rngs)
        batch, length = x.shape[:2]
        split = {name: jax.random.split(self.make_rng(name), (batch, length, self.heads)) for name in streams}
        return {(name, jax.random.key_impl(keys)): rows_like(jax.random.key_data(keys), x)
                for name, keys in split.items()} or None

    @property
    def residuals(self) -> tuple[str, ...]:
        """The residuals this layer may mark for a remat policy (`dew.nn.residuals.RESIDUALS`): those of
        every path its configuration can take, as the call's wrappers decide between them and the
        configuration does not see the wrappers (`_route`). A linear memory on the shared recurrence
        marks its rule's (the delta rule's port saves its decay, inverse and memory; the dot rule's
        portable math marks none), and on the general path, as any other memory, its chunk scan's
        carry."""
        hooks = self._recurrence()
        return (*(DELTA_RESIDUALS if hooks is not None and hooks.delta else ()), *MEMORY_RESIDUALS)

    @property
    def recurrent(self) -> bool:
        """Whether its configuration is a row of the shared linear recurrence (`_recurrence`), the path of
        it that reads a call's forks at no more work than one row; a call's wrappers may still take its
        heads off it (`_route`), where it unfolds them (`_unfolded`)."""
        return self._recurrence() is not None

    def _route(self) -> recurrence.Hooks | None:
        """This call's row of the shared linear recurrence (`_recurrence`), or None where its
        configuration is none or a head computes other than the linear map of its input by the kernel
        its state moves: not linear in its input (`nonlinear_input`: an input's quantizer, Qwix's
        quantized activations, an adapter's dropout on a training forward), or multiplying by its kernel
        quantized (Qwix's quantized weights, `dew.quantization.quantized_products`)."""
        hooks = self._recurrence()
        names = [f"head_{head}" for head in range(self.heads)]
        if hooks is None or not all(self.linear_product(name) for name in names):
            return None
        return hooks

    # A linear memory on the shared recurrence.

    def _recurrence(self) -> recurrence.Hooks | None:
        """This memory's form as a row of the shared linear recurrence (the module docstring), or None
        where it is none: a linear network on its given target, stepping each matrix as its gradient
        with no momentum and every weight fast, each token reading its own step, on the dot objective
        (any chunk, its gradient the same at every state) or on the l2 objective at chunk 1 without
        retention (the delta rule, whose gradient Titans takes before the retention and the gated rule
        after it), a retention keeping a share of the network in (0, 1]."""
        gate = self.retention
        kept = gate is None or (0 <= gate.scale <= 1 if gate.value is None else 0 <= gate.value < 1)
        rows = {"dot": True, "l2": self.chunk == 1 and gate is None}
        linear = (isinstance(self.network, LinearMemory) and self.target == "given" and self.momentum is None
                  and not self.orthogonalize and not self.slow and self.commit == "token")
        if not (linear and kept and rows.get(self.objective.kind, False)):
            return None
        # The l2 rule's log decay is zero: with a decay the delta rule takes the port's kernels.
        return recurrence.Hooks(decay="scalar", delta=self.objective.kind == "l2", write_gate=True, scale=1.0)

    def _recurrent(self, hooks: recurrence.Hooks, heads: tuple[_Head, ...], steps: _Steps,
                   log_kept: jax.Array, *, max_segments: int, held: jax.Array | None = None,
                   kept: jax.Array | None = None, coordinates: Coordinates | None = None,
                   every: bool = False) -> tuple[jax.Array, jax.Array, jax.Array]:
        """The readouts `[B, S, H, F]` of a linear memory through the shared recurrence, its state after
        them `[B, H, F, F]` and each token's log of the share of W_0 its document keeps `[B, S, H]`: the
        recurrence's chunked op, or its decode step for a cached call of one token, continuing the state
        `held` and the share `kept` `[B, H]` a cache holds. The recurrence starts each document from
        zero, so W_0 enters as its own term (the module docstring), each head's network at its W_0 over
        a token's views: an adapter's branch on its kernel included, which the recurrence's state never
        holds. A call over forks (`coordinates`' `Forks`) runs each document from the state its parent's
        tokens leave and its share past theirs, a root from the row's (`held` and `kept`, else zero), as
        its own row of its ancestors and itself runs (`linear.forked_scan`, `_forked_shares`); it leaves
        the cache as it was, its state after `held`. With `every` (a staged call's, `kv_cache.staged`) a
        cached call's tokens each take the decode step, the state after each a leading axis of them."""
        real = steps.real
        # A padding token neither steps nor decays the memory.
        beta = jnp.where(real[..., None], steps.theta, 0.0)
        log_decay = jnp.where(real[..., None], log_kept, 0.0)

        def read_w0(view: jax.Array, use: int) -> jax.Array:
            return jnp.stack([jax.vmap(jax.vmap(functools.partial(
                self._applied, head, head.initial, wide=True, use=use)))(
                    view[:, :, index], _at(steps.keys, index, 2))
                for index, head in enumerate(heads)], axis=2)

        value = steps.value - read_w0(steps.key, GRADIENT) if hooks.delta else steps.value
        begins, continued = _documents(steps)
        wide = at_least_fp32(self.dtype)
        if coordinates is not None and coordinates.forks is not None:
            def forked_rule(views, *, valid, starts, state, loads, stores, held):
                queries, keys, values = views
                return recurrence_chunk.chunk(hooks, recurrence_chunk.Chunk(
                    queries, keys, values, log_decay=jnp.where(valid[..., None], log_decay, 0.0),
                    beta=jnp.where(valid[..., None], beta, 0.0), state=state, starts=starts, loads=loads,
                    stores=stores, held=held), max_segments=max_segments)

            features = steps.key.shape[-1]
            start = linear.fork_start(held, (real.shape[0], self.heads, features, features), wide)
            out = linear.forked_scan((steps.query, steps.key, value), forked_rule, coordinates, start)
            share = _forked_shares(log_decay, real, begins, coordinates,
                                   jnp.zeros((real.shape[0], self.heads), wide) if kept is None else kept)
            return out.astype(wide) + jnp.exp(share)[..., None] * read_w0(steps.query, READ), start, share
        if held is not None and (real.shape[1] == 1 or every):
            # The shared decode dispatch a token at a time: its step kernel where it takes the state, else the
            # portable step in the memory's own precision; a document the call starts from zero.
            def one(state, given):
                query, key, value, log_decay, beta, real, fresh = given
                state = jnp.where(_lead(fresh, state), 0.0, state).astype(state.dtype)
                out, state = linear.decode_step(hooks, state, query, key, value, log_decay, beta, real)
                return state, (out, state)

            tokens = jax.tree.map(lambda field: jnp.moveaxis(field, 1, 0), (
                steps.query, steps.key, value, log_decay, beta, real, begins & ~continued))
            last, (out, states) = jax.lax.scan(one, held, tokens)
            out, state = jnp.moveaxis(out, 0, 1), states if every else last
        else:
            out, state = recurrence_chunk.chunk(hooks, recurrence_chunk.Chunk(
                steps.query, steps.key, value, log_decay=log_decay, beta=beta, state=held,
                starts=begins & ~continued), max_segments=max_segments)
        share = within_documents(log_decay, begins)
        if kept is not None:
            share = share + jnp.where(continued[..., None], kept[:, None], 0.0)
        return out.astype(wide) + jnp.exp(share)[..., None] * read_w0(steps.query, READ), state, share

    def _recurrent_decoded(self, hooks: recurrence.Hooks | None, heads: tuple[_Head, ...], steps: _Steps,
                           log_kept: jax.Array, max_segments: int, coordinates: Coordinates) -> jax.Array:
        """A linear memory's cached call, the cache holding the recurrence's state (`STATE`) and the log
        of W_0's share each row's document keeps (`KEPT`), zero for a fresh row, on either route: the
        recurrence's (`_recurrent`), or, where this call takes a head off it (`hooks` None), the
        general token path over each head's weights as that state makes them
        (`_stepped_from_recurrence`)."""
        batch, features, wide = steps.real.shape[0], steps.key.shape[-1], at_least_fp32(self.dtype)
        spec = self.cache_spec(batch, heads)
        stated(spec, STATE, (batch, self.heads, features, features), wide)
        cache = cache_variables(self, {name: spec[name] for name in (STATE, KEPT)})
        # The cache's rows placed as the stream's, so an Explicit axis that splits them splits these alike.
        held, share_kept = (rows_like(cache[name].value, steps.real) for name in (STATE, KEPT))
        # A staged call (`kv_cache.staged`, row 17289) keeps the state and share after each token it feeds,
        # from the one pass that reads them.
        every = is_staged() and coordinates.forks is None
        if hooks is None:
            reads, state, share = self._stepped_from_recurrence(heads, steps, log_kept, held, share_kept,
                                                                every=every)
        else:
            reads, state, share = self._recurrent(hooks, heads, steps, log_kept, max_segments=max_segments,
                                                  held=held, kept=share_kept, coordinates=coordinates,
                                                  every=every)
        # A call over forks leaves the cache as it was (`_recurrent`): no document's share is the row's.
        kept_share = (share_kept if coordinates.forks is not None
                      else _each_last(share, steps.real, share_kept) if every
                      else _at_last(share, steps.real, share_kept))
        kept(cache[STATE], state, STATE)
        kept(cache[KEPT], kept_share, KEPT)
        return reads

    def _unfolded(self, heads: tuple[_Head, ...], steps: _Steps, coordinates: Coordinates,
                  log_kept: jax.Array, *, decoded: bool) -> jax.Array:
        """The readouts `[B, S, H, F]` of a call over forks (`Coordinates.forks`) off the shared recurrence,
        whose path steps each document's weights from its own start: each of a row's `D` documents' chain,
        its ancestors' real tokens then its own (`Forks.ancestors`), a row of its own of one document,
        counted from its root, through the call's own path, a cached call's from the row's cache (its
        weights, or a linear memory's recurrence state and kept share), the cache left as it was; each
        token read from its own document's row. So each document computes as the rows laid whole compute
        it, at `D` times the layer's work over a packed row (`prefix_sharing_refusal` lays such rows whole
        where a caller packs them)."""
        forks = coordinates.forks
        assert forks is not None and coordinates.segments is not None
        documents = jnp.asarray(coordinates.segments, jnp.int32)
        batch, count = documents.shape[0], forks.count
        numbers = jnp.arange(1, count + 1, dtype=jnp.int32)
        own = jnp.broadcast_to(numbers[None, :, None], (batch, count, 1))
        chains = jnp.concatenate([own, forks.ancestors()], axis=2)
        real = steps.real[:, None] & jnp.any(documents[:, None, :, None] == chains[:, :, None, :], axis=-1)

        def unfolded(field: jax.Array) -> jax.Array:
            """`field` `[B, S, ...]` once for each document's row `[B * D, S, ...]`."""
            return jnp.broadcast_to(field[:, None], (batch, count, *field.shape[1:])).reshape(
                batch * count, *field.shape[1:])

        # Each token's place along its chain (`Forks.positions`), a cached call's from the row's count
        # (`_cached`), the same in every chain that holds it.
        places = steps.places if decoded else forks.positions(documents, valid=steps.real)
        laid = jax.tree.map(unfolded, steps._replace(places=places))._replace(
            real=real.reshape(batch * count, -1))
        if not decoded:
            reads = self._one_document(heads, laid)
        elif self._recurrence() is not None:
            # The recurrence's state and kept share the cache holds, the chain its row's document continued
            # (`_stepped_from_recurrence`, as `_recurrent_decoded` reads it).
            spec = self.cache_spec(batch, heads)
            cache = cache_variables(self, {name: spec[name] for name in (STATE, KEPT)})
            held, share_kept = (unfolded(rows_like(cache[name].value, steps.real)) for name in (STATE, KEPT))
            reads = self._stepped_from_recurrence(heads, laid, unfolded(log_kept), held, share_kept)[0]
        else:
            # The weights the cache holds (`_decoded`).
            spec = self.cache_spec(batch, heads)
            cache = cache_variables(self, {name: spec[name] for name in (START, STATE, MOMENTUM)})
            held = tuple(jax.tree.map(lambda leaf: unfolded(rows_like(leaf, steps.real)), cache[name].value)
                         for name in (START, STATE, MOMENTUM))
            reads = self._stepped(heads, laid, held)[0]
        reads = reads.reshape(batch, count, *reads.shape[1:])
        read = jnp.take_along_axis(reads, jnp.maximum(documents - 1, 0)[:, None, :, None, None], axis=1)[:, 0]
        return jnp.where(steps.real[..., None, None], read, 0)

    def _stepped_from_recurrence(self, heads: tuple[_Head, ...], steps: _Steps, log_kept: jax.Array,
                                 held: jax.Array, kept: jax.Array, *, every: bool = False
                                 ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """A linear memory's cached call off the recurrence, from and to the recurrence's state `held`
        `[B, H, F, F]` and W_0's kept share `kept` `[B, H]`: the readouts `[B, S, H, F]`, the state
        after them and each token's log share `[B, S, H]`, as `_recurrent` gives them. A head's weights
        are W_0's every leaf times the share (a retention keeps the kernel and an adapter's B factor
        alike) with the state added to its kernel (`LINEAR_KERNEL`), the recurrence's `[F_in, F_out]`;
        the general path steps them token by token with no momentum, as a linear memory on the
        recurrence has none, its chunk's start of no account (the dot rule's gradient is the same at
        every state, and the delta rule's chunk one token). The row's document continues, a fresh row's
        weights being W_0; a later document of the call starts from W_0. The state after is the kernel
        less the share of W_0's, and a row with no real token keeps its own; with `every`, the state after
        each token, a leading axis of them (a staged call's, `kv_cache.staged`), from the one pass."""
        real = steps.real
        begins, continued = _documents(steps)
        share = (within_documents(jnp.where(real[..., None], log_kept, 0.0), begins)
                 + jnp.where(continued[..., None], kept[:, None], 0.0))
        rows = tuple(_weights_from(head.initial, held[:, index], jnp.exp(kept[:, index]), real)
                     for index, head in enumerate(heads))
        reads, (_, state, _) = self._stepped(heads, steps._replace(places=steps.places + continued),
                                             (rows, rows, jax.tree.map(jnp.zeros_like, rows)), every=every)

        def after(state, share, seen):
            last = jnp.exp(share)
            moved = jnp.stack([_kernel(state[index]) - _lead(last[:, index], _kernel(head.initial)[None])
                               * _kernel(head.initial)[None] for index, head in enumerate(heads)], axis=1)
            return jnp.where(_lead(seen, held), moved, held)

        if every:
            seen = jnp.moveaxis(jnp.cumsum(real, axis=1) > 0, 1, 0)
            return reads, jax.vmap(after)(state, _each_last(share, real, kept), seen), share
        return reads, after(state, _at_last(share, real, kept), jnp.any(real, axis=1)), share

    # A linear residual memory on its mini-batched form.

    def _mini_batched(self, heads: tuple[_Head, ...], features: int, widths: tuple[int, int, int]) -> \
            recurrence_inner.TTT | recurrence_inner.Titans | None:
        """The mini-batched form this call of rows of one document runs on (`_mini_batch`), None for the
        general path: Dew's own linear residual memory with its layer norm (`ResidualMemory(hidden=None,
        norm=True)`, no subclass, whose function the form states) on Dew's own l2 objective (no subclass) and
        its given target, its layer norm slow and its linear map fast, each token reading its own step, no
        orthogonalized step: TTT-Linear's form with its bias and no momentum or retention
        (`recurrence_inner.TTT`), Titans' without its bias (`recurrence_inner.Titans`, its momentum and
        retention the layer's or none, its write the half loss's, coefficient 1), neither with a bias and
        momentum or retention. The form computes in at least float32, so the layer's readout must too (its
        `dtype` None or that wide: a narrower one reads the state rounded to it), its linear map at the run's
        precision and in no projection recipe (`recipe_takes`). Each head computes the plain network: its
        weights its network's own (no adapter, no other collection) and its product the linear map of its
        input by the kernel its state moves (`linear_product`), which draws from no RNG stream a call may
        carry. Its views' `widths` (queries', keys', values') are ones the form reads: the queries' the keys',
        each the memory's input, and the values' theirs or one, a target the general path's loss broadcasts
        to them; a target of another width, which the loss broadcasts the memory's output against (one
        feature over a stream of two, its values unprojected), the general path computes alone."""
        from dew.nn.kernels import projections

        query, key, value = widths
        if query != key or value not in (1, key):
            return None

        network = self.network
        own = (type(network) is ResidualMemory and network.hidden is None and network.norm
               and network.precision is None and type(self.objective) is Objective)
        if not (own and self.objective.kind == "l2" and self.target == "given" and self.commit == "token"
                and not self.orthogonalize and tuple(self.slow) == ("norm",)
                and (self.dtype is None or jnp.dtype(self.dtype) == at_least_fp32(self.dtype))
                and not projections.recipe_takes(features, features)):
            return None
        assert isinstance(network, ResidualMemory)
        if not network.bias:
            form = recurrence_inner.Titans(mini_batch=self.chunk, epsilon=network.epsilon, coefficient=1.0)
        elif self.momentum is None and self.retention is None:
            form = recurrence_inner.TTT(mini_batch=self.chunk, epsilon=network.epsilon)
        else:
            return None
        from dew.nn.dense import watched_or_owned

        # No call of a head a wrapper must see (`dense.watched_or_owned`, as a joined projection asks): a
        # Flax method interceptor that may intercept it, a capture of its outputs, a quantization scope of
        # Dew's or a direct Qwix provider, whose rules may name its `down` (`head_0/down`): the form reads
        # its weights, never its call (an interceptor zeroing `head_0`'s call, the
        # general path read zeros and the kernel the weights; a direct Qwix rule on
        # `head_0/down` left unused).
        moving = {("down", "kernel"), ("down", "bias")} if network.bias else {("down", "kernel")}
        plain = all(set(traverse_util.flatten_dict(head.initial)) == moving
                    and set(traverse_util.flatten_dict(head.held)) == {("norm", "scale"), ("norm", "bias")}
                    and not head.collections and self.linear_product(f"head_{index}")
                    and not watched_or_owned(getattr(self, f"head_{index}"))
                    for index, head in enumerate(heads))
        return form if plain else None

    def _mini_batch(self, heads: tuple[_Head, ...], steps: _Steps,
                    form: recurrence_inner.TTT | recurrence_inner.Titans) -> jax.Array:
        """The readouts `[B, S', H, F]` of compacted rows of one document (`_compacted`) on its mini-batched
        `form` (`_mini_batched`): its mini-batches its chunks, counted from its first real token, the
        compacted tail absent (`valid`), each head's W_0 and its bias (TTT-Linear's) or a zero momentum
        (Titans') the state it enters, its layer norm's affine the inner loss's. The form takes each gradient
        at its mini-batch's start and steps it at its own token's rate, as the general path does, and names
        and recomputes its mini-batches as `_chunk`'s (`CARRY`, `CHUNK`)."""
        rows = [_rows(head.initial, steps.real)["down"] for head in heads]
        weight, bias = (jnp.stack([head.held["norm"][name] for head in heads]) for name in ("scale", "bias"))
        memory = jnp.stack([row["kernel"] for row in rows], axis=1)
        titans = isinstance(form, recurrence_inner.Titans)
        second = (jnp.zeros_like(memory) if titans
                  else jnp.stack([row["bias"] for row in rows], axis=1)[:, :, None])
        # Every head's queries, keys and values at the views' width, as the general path's reads and loss
        # broadcast an unprojected view's one head and a stream's width of one (a plain
        # memory of two features over a stream of width one, its values unprojected, refused).
        shape = (*steps.theta.shape, steps.key.shape[-1])
        query, key, value = (jnp.broadcast_to(x, shape) for x in (steps.query, steps.key, steps.value))
        operands = recurrence_inner.MiniBatch(
            query, key, value, weight, bias, steps.theta, momentum=steps.mu if titans else None,
            kept=steps.a if titans else None, state=(memory, second), valid=steps.real)
        return recurrence_inner.chunk(form, operands)[0]

    # The function, token by token and chunk by chunk.

    def _applied(self, head: _Head, fast: dict, x: jax.Array, keys: dict[tuple, jax.Array] | None = None, *,
                 wide: bool, use: int) -> jax.Array:
        """`head`'s network at its moving weights `fast` and the ones it holds over one token's vector
        `x`, at the state's precision where `wide` (the gradients) and else the layer's dtype (a
        readout), run at its own scope (`_substituted`): so a method interceptor the model computes
        under finds its sites there, an adapter's branch and a quantization among them, each RNG stream
        drawing from the token's `keys` (key data, None without any) folded with this `use`."""
        params = _joined(head.held, fast)
        if not wide:
            dtype = self.dtype or x.dtype
            params = jax.tree.map(lambda leaf: leaf.astype(dtype) if self.dtype is not None else leaf, params)
            x = x.astype(dtype)
        rngs = {} if keys is None else {
            name: jax.random.fold_in(jax.random.wrap_key_data(key, impl=impl), use)
            for (name, impl), key in keys.items()}
        # The weights move from W_0 each call, so a serving quantization rounds their products as quantized
        # training does, no stored copy of them existing.
        with moving_weights():
            out = _substituted(head.network, {**head.collections, "params": params}, rngs, x)
        if not isinstance(out, jax.Array):
            raise TypeError(f"an in-context memory's network maps a vector to one, got {type(out).__name__}")
        return out

    def _gradient(self, head: _Head, state: dict, key: jax.Array, target: jax.Array,
                  keys: dict[tuple, jax.Array] | None) -> dict:
        """One head's gradient of the objective at the moving weights `state` for one token, in the
        state's precision, each matrix orthogonalized where `orthogonalize` asks. An adapter's B factor
        rides the state, so a retention forgets the adapter's update s A B as it forgets W_0's, and the
        memory computes what the adapter's merge computes; it takes no step of its own, which goes to the
        kernel it updates, whose gradient is the whole map's."""
        gradient = jax.grad(lambda fast: self.objective(
            self._applied(head, fast, key, keys, wide=True, use=GRADIENT), target))(state)

        def stepped(path: tuple, leaf: jax.Array) -> jax.Array:
            if path[-1].key == ADAPTER_B:
                return jnp.zeros_like(leaf)
            if self.orthogonalize and leaf.ndim == 2:
                return newton_schulz(leaf, NEWTON_SCHULZ, self.orthogonalize, 1e-8)
            return leaf

        return jax.tree_util.tree_map_with_path(stepped, gradient)

    def _target(self, head: _Head, state: dict, value: jax.Array, keys: dict[tuple, jax.Array] | None
                ) -> jax.Array:
        """A token's target: its value view, or the network's image of it at `state` (Nested Learning
        Eq 84). The inner gradient holds it fixed (`_gradient` differentiates the prediction alone); the
        outer one runs through it, to the value projection and the state that made it."""
        if self.target == "given":
            return value
        return self._applied(head, state, value, keys, wide=True, use=TARGET)

    def _step(self, head: _Head, state: dict, key: jax.Array, value: jax.Array,
              keys: dict[tuple, jax.Array] | None) -> dict:
        """One head's gradient for one token at `state`, of the objective against its target there."""
        return self._gradient(head, state, key, self._target(head, state, value, keys), keys)

    def _read(self, head: _Head, state: dict, query: jax.Array, keys: dict[tuple, jax.Array] | None
              ) -> jax.Array:
        """One head's readout of a token at `state`, at the layer's dtype."""
        return self._applied(head, state, query, keys, wide=False, use=READ)

    def _token(self, carry: tuple, step: _Steps, heads: tuple[_Head, ...]) -> tuple:
        """One token's update and readout over every row and head: the definition. The carry holds each
        head's start, state and momentum, rows first."""
        start, state, momentum = carry
        query, key, value, theta, mu, a, real, place, keys = step
        first, boundary = real & (place == 0), real & (place % self.chunk == 0)

        def reset(fresh, held):
            return jax.tree.map(lambda f, h: jnp.where(_lead(first, h), f, h), fresh, held)

        def keep(new, old):
            return jax.tree.map(lambda n, o: jnp.where(_lead(real, n), n, o), new, old)

        initial = tuple(_rows(head.initial, real) for head in heads)
        state = reset(initial, state)
        momentum = reset(jax.tree.map(jnp.zeros_like, initial), momentum)
        start = reset(initial, jax.tree.map(lambda s, w: jnp.where(_lead(boundary, s), w, s), start, state))
        gradient = tuple(jax.vmap(functools.partial(self._step, head))(
            start[index], key[:, index], value[:, index], _at(keys, index, 1))
            for index, head in enumerate(heads))
        moved = tuple(jax.tree.map(functools.partial(_momentum_step, mu[:, index], theta[:, index]),
                                   momentum[index], gradient[index]) for index in range(self.heads))
        stepped = tuple(jax.tree.map(functools.partial(_state_step, a[:, index]), state[index], moved[index])
                        for index in range(self.heads))
        state, momentum = keep(stepped, state), keep(moved, momentum)
        read = state if self.commit == "token" else start
        reads = [jax.vmap(functools.partial(self._read, head))(
            read[index], query[:, index], _at(keys, index, 1)) for index, head in enumerate(heads)]
        return (start, state, momentum), jnp.stack(reads, axis=1)

    def _stepped(self, heads: tuple[_Head, ...], steps: _Steps, carry: tuple | None = None, *,
                 every: bool = False) -> tuple[jax.Array, tuple]:
        """The readouts `[B, S, H, F]` token by token, and the carry after the last token, or with `every`
        after each token, a leading axis of them (a staged call's, `kv_cache.staged`)."""
        if carry is None:
            rows = tuple(_rows(head.initial, steps.real) for head in heads)
            carry = (rows, rows, jax.tree.map(jnp.zeros_like, rows))
        sequence = jax.tree.map(lambda field: jnp.moveaxis(field, 1, 0), steps)

        def token(held, step):
            after, read = self._token(held, step, heads)
            return after, (read, after if every else None)

        last, (reads, afters) = jax.lax.scan(token, carry, sequence)
        return jnp.moveaxis(reads, 0, 1), last if afters is None else afters

    def _one_document(self, heads: tuple[_Head, ...], steps: _Steps,
                      features: int | None = None) -> jax.Array:
        """The readouts `[B, S, H, F]` of rows of one document: their real tokens compacted to the front
        (`valid_order`), so a chunk counts from its row's first real token, run on its mini-batched form where
        the memory is one (`_mini_batched`, the views' width `features` given: a call's own rows, not a
        fork's) and chunk by chunk otherwise (`_chunked`), each readout read back at its token: as the
        choice of its route names (`generation.Choice.MEMORY_FORM`), "form" refusing a call its form cannot
        take and "general" taking the general path."""
        order, _ = valid_order(steps.real)
        compacted = jax.tree.map(lambda field: gather_positions(field, order), steps)
        choice = generation.chosen_kernel(generation.Choice.MEMORY_FORM, "derived")
        widths = (steps.query.shape[-1], steps.key.shape[-1], steps.value.shape[-1])
        form = (None if features is None or choice == "general"
                else self._mini_batched(heads, features, widths))
        if form is None and choice == "form":
            raise _form_refused("a memory its mini-batched form does not compute: Dew's linear residual "
                                "memory with its layer norm, its heads computed plainly, views of widths "
                                "the form reads")
        # The path the call takes reported as a dispatch's (`generation.route`), so a run's routes name it
        # beside its kernels': derived, the path it resolves to its own preference
        # (no fallback where `derived` is named), chosen, the choice forced. A fork's rows (no `features`)
        # take no choice of form, the general path theirs alone (`__call__`'s guard): unforced whatever the
        # choice.
        ran = "general" if form is None else "form"
        chosen = choice != "derived" and features is not None
        generation.route(generation.Choice.MEMORY_FORM, kernel=ran, preferred=choice if chosen else ran,
                         forced=choice if chosen else None)
        reads = self._chunked(heads, compacted) if form is None else self._mini_batch(heads, compacted, form)
        inverse = jnp.argsort(order, axis=1)
        return jnp.take_along_axis(reads, inverse.reshape(*inverse.shape, 1, 1), axis=1)

    def _chunked(self, heads: tuple[_Head, ...], steps: _Steps) -> jax.Array:
        """The readouts `[B, S, H, F]` of compacted rows of one document (`_one_document`), chunk by chunk
        (the module docstring)."""
        batch, length = steps.real.shape

        def laid(steps: _Steps):
            # The steps' layout into chunks, inside the driver's recompute region (`memory_chunks`), then the
            # entering carry.
            blocks = jax.tree.map(lambda field: sequence_blocks(field, self.chunk, leading=True), steps)
            rows = tuple(_rows(head.initial, steps.real) for head in heads)
            carry = (rows, jax.tree.map(jnp.zeros_like, rows))
            return functools.partial(self._chunk, heads=heads), carry, blocks

        # Where the run's remat recomputes the chunks (`CHUNK`), each chunk's work is recomputed from the
        # carry it entered with, the scan stacking that carry alone, the chunks laid out again from the
        # steps; elsewhere it stacks every value of a chunk's gradients and steps, as fast as the step that
        # fits them runs (row 6577: recomputed always, a Titans step that fit ran 31-41% slower): the one
        # driver of every memory's chunks (`residuals.memory_chunks`), the mini-batched kernel's too.
        _, reads = memory_chunks(laid, steps)
        laid_out = jnp.moveaxis(reads, 0, 1)
        return laid_out.reshape(batch, reads.shape[0] * self.chunk, *reads.shape[3:])[:, :length]

    def _chunk(self, carry: tuple, step: _Steps, *, heads: tuple[_Head, ...]) -> tuple:
        """One chunk of every row: its gradients at its start, its states, its readouts `[B, C, H, F]`.
        The carry holds each head's state and momentum, rows first; its names are its driver's
        (`residuals.memory_chunks`)."""
        state, momentum = carry
        # A padding token steps nothing: its rate zero, and its affine step the identity (`momentum_walk`).
        theta = jnp.where(step.real[..., None], step.theta, 0.0)
        laid = [self._chunk_head(head, state[index], momentum[index], step, theta[:, :, index], index)
                for index, head in enumerate(heads)]
        lasts, moments, reads = zip(*laid, strict=True)
        return (lasts, moments), jnp.stack(reads, axis=2)

    def _chunk_head(self, head: _Head, state: dict, momentum: dict, step: _Steps, theta: jax.Array,
                    index: int) -> tuple[dict, dict, jax.Array]:
        """One head's chunk of every row (`_chunk`), from its state and momentum `[B, ...]` and its step
        sizes `[B, C]`: its state and momentum after the chunk and its readouts `[B, C, F]`."""
        keys = _at(step.keys, index, 2)
        gradient = jax.vmap(jax.vmap(functools.partial(self._step, head), in_axes=(None, 0, 0, 0)))(
            state, step.key[:, :, index], step.value[:, :, index], keys)
        update = _flattened(jax.tree.map(lambda g: -_lead(theta, g) * g, gradient), 2)
        # One walk, each step's arithmetic per entry as it would be per leaf, whatever the network's tree:
        # Titans' form's own (`recurrence_inner.momentum_walk`).
        moment, states = recurrence_inner.momentum_walk(
            step.mu[:, :, index] if self.momentum is not None else None,
            step.a[:, :, index] if self.retention is not None else None,
            step.real, update, _flattened(momentum, 1), _flattened(state, 1))
        # Each token reads its own state, or with commit per chunk the state the chunk entered.
        read, mapped = (_unflattened(states, state), 0) if self.commit == "token" else (state, None)
        reads = jax.vmap(jax.vmap(functools.partial(self._read, head), in_axes=(mapped, 0, 0)))(
            read, step.query[:, :, index], keys)
        return _unflattened(states[:, -1], state), _unflattened(moment[:, -1], momentum), reads

    def _decoded(self, heads: tuple[_Head, ...], steps: _Steps) -> jax.Array:
        """A cached call: the cache's state continued token by token. The call's first document continues
        the row's, whose real tokens the cache has counted; a document that starts in the call starts from
        W_0, and the cache then counts that document's."""
        spec = self.cache_spec(steps.real.shape[0], heads)
        cache = cache_variables(self, {name: spec[name] for name in (START, STATE, MOMENTUM)})
        # The cache's rows placed as the stream's, so an Explicit axis that splits them splits these alike.
        held = tuple(jax.tree.map(lambda leaf: rows_like(leaf, steps.real), cache[name].value)
                     for name in (START, STATE, MOMENTUM))
        reads, carry = self._stepped(heads, steps, held, every=is_staged())
        for name, value in zip((START, STATE, MOMENTUM), carry, strict=True):
            kept(cache[name], value, name)
        return reads

    @nn.nowrap
    def _counts(self, rows: int) -> dict[str, Opened]:
        """The cache's count of each row's document's real tokens (`COUNT`), and where a head rounds its
        gradients stochastically (`dew.quantization.quantized_products`) each row's rounding key
        (`ROUNDING_KEYS`), zeros where no server writes one."""
        spec = {COUNT: Opened((rows,), jnp.int32)}
        if any(quantized_products(self, f"head_{head}").stochastic for head in range(self.heads)):
            default = jax.random.key_data(jax.random.key(0))
            spec[ROUNDING_KEYS] = Opened((rows, *default.shape), default.dtype)
        return spec

    @nn.nowrap
    def cache_spec(self, rows: int, heads: tuple[_Head, ...] | None = None) -> Mapping[str, object]:
        """The memory's decode cache for `rows` rows, in at least float32: its counts (`_counts`) and, on
        the shared recurrence (`_recurrence`), its state `[rows, heads, F, F]` and W_0's kept share
        `[rows, heads]`, F its linear network's width; else each head's moving weights, a row's each, as
        the steps' start, now and momentum, zeros at first (`_decoded`). `heads` are the call's own
        (`_heads`), its networks' weights read for their shapes alone where None (`_split`), whatever holds
        them: a banked store's layer is bound to their shapes."""
        wide = at_least_fp32(self.dtype)
        spec: dict[str, object] = dict(self._counts(rows))
        if heads is None:
            trees = tuple(dict(nn.meta.unbox(getattr(self, f"head_{head}").variables))
                          for head in range(self.heads))
            moving = jax.eval_shape(lambda trees: tuple(self._split(tree)[2] for tree in trees), trees)
        else:
            moving = tuple(head.initial for head in heads)
        if self._recurrence() is not None:
            kernel = traverse_util.flatten_dict(moving[0])[LINEAR_KERNEL]
            assert isinstance(kernel, jax.Array | jax.ShapeDtypeStruct), "a linear memory's kernel"
            features = kernel.shape[0]
            return {**spec, STATE: Opened((rows, self.heads, features, features), wide),
                    KEPT: Opened((rows, self.heads), wide)}
        weights = tuple(jax.tree.map(lambda leaf: Opened((rows, *leaf.shape), wide), initial)
                        for initial in moving)
        return {**spec, START: weights, STATE: weights, MOMENTUM: weights}

    def _cached(self, steps: _Steps, coordinates: Coordinates) -> tuple[_Steps, Callable[[], None]]:
        """A cached call's steps at their places in the row's document, counted from the real tokens of
        it the cache has seen (`COUNT`): the call's first document continues the row's, one that starts
        in the call counts from 0, and in a call over forks each token at its place along its chain from
        the row's count, as its path decoded alone counts it (`Forks.positions`); and the count's update
        past this call's tokens, which the caller runs once its read is done. Where the call's quantization
        rounds a
        head's gradients stochastically (`dew.quantization.quantized_products`), the steps'
        `stochastic_rounding` stream is the row's key in the cache (`ROUNDING_KEYS`) folded with each
        token's place and head (`_rounding_keys`), unless the call brings its own; a memory that rounds
        deterministically keeps no key, so its state is its tokens' alone."""
        rows = steps.real.shape[0]
        cache = cache_variables(self, self._counts(rows))
        seen = cache[COUNT]
        placed = self._placed(steps, coordinates, rows_like(seen.value, steps.real),
                              rows_like(cache[ROUNDING_KEYS].value, steps.real) if ROUNDING_KEYS in cache
                              else None)

        def counted() -> None:
            count = rows_like(seen.value, steps.real)
            # A staged call's count after each token it feeds (`kv_cache.staged`), any other's after the call.
            last = _each_last if is_staged() else _at_last
            kept(seen, last(placed.places + 1, steps.real, count), COUNT)

        return placed, counted

    def _placed(self, steps: _Steps, coordinates: Coordinates | None, count: jax.Array,
                rounding: jax.Array | None) -> _Steps:
        """`steps` at their places in each row's document, counted from the real tokens of it the row has
        seen (`count` `[B]`): the call's first document continues the row's, one that starts in the call
        counts from 0, and in a call over forks each token at its place along its chain (`_cached`'s); its
        rounding stream from each row's key (`rounding` `[B, words]`) where the call brings none."""
        if coordinates is not None and coordinates.forks is not None:
            places = coordinates.forks.positions(coordinates.segments, base=count, valid=steps.real)
        else:
            places = steps.places + jnp.where(_documents(steps)[1], count[:, None], 0)
        keys = dict(steps.keys or {})
        if rounding is not None and not any(name == "stochastic_rounding" for name, _ in keys):
            keys.update(_rounding_keys(rounding, places, self.heads))
        return steps._replace(places=places, keys=keys)

    def _admitted_read(self, admitted: AdmittedRows, hooks: recurrence.Hooks | None, heads: tuple[_Head, ...],
                       steps: _Steps, log_kept: jax.Array) -> jax.Array:
        """A server's mixed call (`dew.nn.kv_cache.AdmittedRows`): its decoding rows and its admitted pieces
        apart, each a cached call of its own over the state its row holds or a fresh row's (a count of 0,
        zero weights or state read from W_0 as a document starts, its request's rounding key:
        `Admitted.keys`), its tokens placed from that count (`_placed`), read on the route a cached call
        takes (`_recurrent_decoded`'s, `_decoded`'s), each row's state written as the one policy writes
        it. The readouts `[1, rows + A * W, H, F]` in the call's order."""
        recurrent = self._recurrence() is not None
        spec = self.cache_spec(admitted.rows, heads)
        names = (*self._counts(admitted.rows), *((STATE, KEPT) if recurrent else (START, STATE, MOMENTUM)))
        cache = cache_variables(self, {name: spec[name] for name in names})
        opened: dict[str, object] = {name: spec[name] for name in names}
        if ROUNDING_KEYS in opened:
            if admitted.admitted.keys is None:
                raise ValueError(f"{self.name} rounds by each request's key, which this mixed call does not "
                                 "carry (`Admitted.keys`)")
            opened[ROUNDING_KEYS] = admitted.admitted.keys

        def run(operands, valid, state):
            side, side_kept = operands
            real = jnp.asarray(valid, bool)
            # Each side's tokens ranked along its rows as its own call ranks them (`__call__`'s places), their
            # documents' places counted from its rows' counts.
            ranks = counted_places(None, real)
            assert ranks is not None, "a side's tokens state their reality"
            placed = self._placed(side._replace(real=real, places=ranks.astype(jnp.int32)), None,
                                  state[COUNT], state.get(ROUNDING_KEYS))
            left = dict(state)
            if recurrent:
                if hooks is None:
                    reads, memory, share = self._stepped_from_recurrence(
                        heads, placed, side_kept, state[STATE], state[KEPT])
                else:
                    reads, memory, share = self._recurrent(hooks, heads, placed, side_kept, max_segments=1,
                                                           held=state[STATE], kept=state[KEPT],
                                                           coordinates=None)
                left.update({STATE: memory, KEPT: _at_last(share, real, state[KEPT])})
            else:
                reads, carry = self._stepped(heads, placed, tuple(state[name] for name in (START, STATE,
                                                                                         MOMENTUM)))
                left.update(zip((START, STATE, MOMENTUM), carry, strict=True))
            left[COUNT] = _at_last(placed.places + 1, real, state[COUNT])
            return reads, left

        held = {name: cache[name].value for name in names}
        reads, written = admitted.held(run, (steps, log_kept), steps.real, held, opened)
        for name in names:
            kept(cache[name], written[name], name)
        return reads


def _rounding_keys(rows: jax.Array, places: jax.Array, heads: int) -> dict[tuple, jax.Array]:
    """A cached call's `stochastic_rounding` stream, each token and head's key data `[B, S, H, words]`:
    its row's key (`ROUNDING_KEYS`) folded with the token's place in its document and with the head, so
    a row's rounding is its request's key's and its places' alone, whatever batch, slot or call holds
    it, and a token verified and replayed at one place rounds alike."""
    def token(row: jax.Array, place: jax.Array) -> jax.Array:
        key = jax.random.fold_in(jax.random.wrap_key_data(row), place)
        return jax.random.key_data(jax.vmap(lambda head: jax.random.fold_in(key, head))(jnp.arange(heads)))

    words = jax.vmap(jax.vmap(token, in_axes=(None, 0)))(rows, places)
    return {("stochastic_rounding", jax.random.key_impl(jax.random.key(0))): rows_like(words, rows)}


class _Head(NamedTuple):
    """One head's network as a call computes it: the child at its scope (`network`), the parameters it
    holds at W_0 (`held`: the `slow` ones and an adapter's A factors), its other collections as stored
    (an input's scale), and the W_0 of its moving weights (`initial`), all in the state's precision."""

    network: nn.Module
    held: dict
    collections: dict
    initial: dict


def _substituted(network: nn.Module, variables: dict, rngs: dict[str, jax.Array], x: jax.Array) -> jax.Array:
    """The bound `network` over `x` at its own scope, its variables `variables` and its RNG streams
    `rngs` in place of the ones it stores, every collection read-only: one lifted transform on Flax's
    `lift.pack`. A method interceptor finds the network at its path, as at any child. `nn.map_variables`
    substitutes the variables alone: its `rngs` filters the enclosing scope's streams, whose keys Flax
    draws by trace-time counters, so inside the memory's scans and vmaps every token and row would draw
    one key; here each call's streams are the token's own (`InContextMemory._keys`)."""
    def transform(fn, scopes, *args):
        def run(scope_fn, repack, variable_groups, rng_groups, *args):
            (group,) = variable_groups
            if len(group) != 1:
                raise ValueError("an in-context memory's network runs at its one scope, sharing no module")
            inner = scope_fn(((variables,),), ((rngs,),), mutable_filter=False)
            return fn(inner, *args), repack(inner)
        return lift.pack(run, (True,), (False,), (True,), name="memory")(scopes, *args)

    return lift_direct_transform(transform, (_call,), network, x)


def _call(network: nn.Module, x: jax.Array) -> jax.Array:
    return network(x)


class _Steps(NamedTuple):
    """A call's per-token fields, rows then tokens first: the views `[B, S, H, F]`, the gates
    `[B, S, H]`, the real tokens `[B, S]`, each one's rank among its document's real tokens `[B, S]`,
    its first at 0, from which its chunks count, and each token and head's key data of every RNG stream
    `[B, S, H, ...]`, None without any (`InContextMemory._keys`)."""

    query: jax.Array
    key: jax.Array
    value: jax.Array
    theta: jax.Array
    mu: jax.Array
    a: jax.Array
    real: jax.Array
    places: jax.Array
    keys: dict[tuple, jax.Array] | None


def _documents(steps: _Steps) -> tuple[jax.Array, jax.Array]:
    """Each document's first real token `[B, S]`, and the tokens of a call's first document `[B, S]`,
    every one up to its second document's first: in a cached call, the document its row holds."""
    begins = steps.real & (steps.places == 0)
    return begins, prefix_sum(begins, dtype=jnp.int32) <= 1


def _forked_shares(log_decay: jax.Array, real: jax.Array, begins: jax.Array, coordinates: Coordinates,
                   start: jax.Array) -> jax.Array:
    """Each token's log of the share of W_0 its document keeps `[B, S, H]` in a call over forks
    (`Coordinates.forks`): its own document's log decays `log_decay` `[B, S, H]` up to it from its first
    real token (`begins` `[B, S]`), past every real token of each document its chain continues
    (`Forks.ancestors`), whole, and the row's start's share `start` `[B, H]` (a cached call's kept share,
    zero in an uncached one), as the token's own row of its ancestors and itself keeps it."""
    forks = coordinates.forks
    assert forks is not None and coordinates.segments is not None
    documents = jnp.asarray(coordinates.segments, jnp.int32)
    rows = jnp.arange(documents.shape[0])[:, None]
    # Each document's whole log decay, by its number (0, padding, none), and each one's entering share.
    totals = jnp.zeros((documents.shape[0], forks.count + 1, log_decay.shape[-1]), log_decay.dtype).at[
        rows, documents].add(jnp.where(real[..., None], log_decay, 0.0)).at[:, 0].set(0.0)
    entering = start[:, None] + jnp.sum(totals[rows[..., None], forks.ancestors()], axis=2)
    return (within_documents(log_decay, begins)
            + jnp.take_along_axis(entering, jnp.maximum(documents - 1, 0)[..., None], axis=1))


def _each_last(values: jax.Array, real: jax.Array, held: jax.Array) -> jax.Array:
    """`_at_last` of each prefix of the tokens `[S, B, ...]`: `values` `[B, S, ...]` at each row's last real
    token up to each, and `held` `[B, ...]` before its first (a staged call's, `kv_cache.staged`)."""
    def step(last, given):
        value, here = given
        last = jnp.where(_lead(here, last), value, last)
        return last, last

    return jax.lax.scan(step, held, (jnp.moveaxis(values, 1, 0), jnp.moveaxis(real, 1, 0)))[1]


def _at_last(values: jax.Array, real: jax.Array, held: jax.Array) -> jax.Array:
    """`values` `[B, S, ...]` at each row's last real token, and `held` `[B, ...]` in a row with none."""
    last = jnp.max(jnp.where(real, jnp.arange(real.shape[1]), 0), axis=1)
    at = jnp.take_along_axis(values, _lead(last, values), axis=1)[:, 0]
    return jnp.where(_lead(jnp.any(real, axis=1), held), at, held)


def _rows(initial: dict, real: jax.Array) -> dict:
    """A head's W_0 for every row `[B, ...]`, placed as the rows of `real` `[B, S]` are."""
    return jax.tree.map(lambda leaf: rows_like(jnp.broadcast_to(leaf, (real.shape[0], *leaf.shape)), real),
                        initial)


def _at(keys: dict[tuple, jax.Array] | None, head: int, axis: int) -> dict[tuple, jax.Array] | None:
    """Each stream's key data in `keys` at head `head` of its `axis`; None stays None."""
    return None if keys is None else {name: jnp.take(key, head, axis=axis) for name, key in keys.items()}


def _joined(held: dict, moving: dict) -> dict:
    """One network's parameters from its held leaves and its moving ones, which name different leaves."""
    return traverse_util.unflatten_dict({**traverse_util.flatten_dict(held),
                                         **traverse_util.flatten_dict(moving)})


def _lead(scalars: jax.Array, leaf: jax.Array) -> jax.Array:
    """`scalars` broadcast against `leaf`, whose leading dimensions they are."""
    return scalars.reshape(*scalars.shape, *(1,) * (leaf.ndim - scalars.ndim))


LINEAR_KERNEL = ("kernel", "kernel")
"""The path of a linear memory's matrix in its head's weights (`LinearMemory`'s Dense, named kernel)."""


def _kernel(weights: dict) -> jax.Array:
    """A linear memory head's matrix in its `weights`."""
    return jnp.asarray(traverse_util.flatten_dict(weights)[LINEAR_KERNEL])


def _weights_from(initial: dict, state: jax.Array, share: jax.Array, real: jax.Array) -> dict:
    """A linear memory head's weights `[B, ...]` from the recurrence's state `[B, F, F]` and W_0's kept
    share `[B]`: W_0's every leaf times the share, the state added to its matrix (`LINEAR_KERNEL`)."""
    rows = _rows(initial, real)
    kept = traverse_util.flatten_dict(jax.tree.map(lambda leaf: _lead(share, leaf) * leaf, rows))
    return traverse_util.unflatten_dict({**kept, LINEAR_KERNEL: jnp.asarray(kept[LINEAR_KERNEL]) + state})


def _momentum_step(mu: jax.Array, theta: jax.Array, momentum: jax.Array, gradient: jax.Array) -> jax.Array:
    """`mu S - theta g` for a head's leaf `[B, ...]` and its rows' gates `[B]`."""
    return _lead(mu, momentum) * momentum - _lead(theta, gradient) * gradient


def _state_step(a: jax.Array, state: jax.Array, momentum: jax.Array) -> jax.Array:
    """`a W + S` for a head's leaf `[B, ...]` and its rows' kept shares `[B]`."""
    return _lead(a, state) * state + momentum


def _flattened(tree: dict, lead: int) -> jax.Array:
    """A network's leaves `[..., *shape]` laid side by side, each flattened past its `lead` axes, along
    one last axis: `[*lead axes, entries]`."""
    return jnp.concatenate([leaf.reshape(*leaf.shape[:lead], -1) for leaf in jax.tree.leaves(tree)], axis=-1)


def _unflattened(flat: jax.Array, like: dict) -> dict:
    """`flat` `[..., entries]` (`_flattened`) as `like`'s tree, whose leaves `[B, *shape]` lead with their
    rows: each leaf `[..., *shape]` in its own dtype."""
    leaves, structure = jax.tree.flatten(like)
    ends = np.cumsum([math.prod(leaf.shape[1:]) for leaf in leaves])[:-1]
    pieces = jnp.split(flat, ends, axis=-1)
    return jax.tree.unflatten(structure, [piece.reshape(*flat.shape[:-1], *leaf.shape[1:]).astype(leaf.dtype)
                                          for piece, leaf in zip(pieces, leaves, strict=True)])


def _form_refused(detail: str) -> selection.KernelRefused:
    """The refusal of a call chosen onto an in-context memory's mini-batched form that the form does not take
    (`generation.Choice.MEMORY_FORM`, its kernel "form"), Dew's forced-kernel contract (`KernelRefused`)."""
    return selection.KernelRefused(generation.Choice.MEMORY_FORM.value, "form",
                                   selection.Refusal("memory_form", detail), iter(()))


__all__ = ["CARRY", "Gate", "InContextMemory", "LinearMemory", "MLPMemory", "Objective",
           "ResidualMemory"]
