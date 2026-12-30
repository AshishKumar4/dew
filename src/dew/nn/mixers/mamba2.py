"""Mamba-2: the structured state-space duality mixer (Dao & Gu 2024).

An SSD layer is a linear recurrence over a `[P, N]` state per head:

    S_t <- a_t S_t-1 + dt_t x_t B_t^T          y_t = S_t C_t + D x_t

`a_t = exp(dt_t * A)` is a scalar decay per head and step. `x_t` is `[P]`,
the head's channels. `B_t` and `C_t` are `[N]`, shared by the `H // G` heads
of a group. `dt_t = softplus(dt_raw + dt_bias)` is the selective step.

`A = -exp(A_log)` is one scalar per head, so the decay is a scalar times the
identity. That is what makes the chunked form a masked matmul: within a
chunk the output is the "attention" `(C B^T * L) x` with
`L[i, j] = exp(sum_{j<k<=i} dt_k A)`, and the chunk's state crosses to the
next through one decayed rank-N write.

dew computes transformers 5.16.1's `mamba2_chunk_scan` (modeling_mamba2.py:254-357)
as the recurrence's chunked op (`chunk_ssd`, `recurrence_chunk.chunk`): no
delta rule, a rated decay `A dt`, the `D` skip added in fp32, and the whole scan
in at least fp32 as the reference casts its operands. The decode step is
`mamba2_selective_state_update` (192-251, `recurrent_ssd`). tests/test_mamba2.py
holds both to the reference's numbers.

On a GPU the chunked scan is Rime's linear rule where its planner takes it
(`recurrence_chunk.SCAN`), which multiplies `x`, `B` and `C` in their own dtype
into fp32 sums as mamba_ssm does; on a TPU whose tiling covers the geometry
`dew.nn.kernels.ssd`'s Pallas kernel; elsewhere the portable math, chosen at
trace time.
Decoding stays on the recurrent form
either way. The conv sums in at least fp32 and hands the scan its output in
the model's compute dtype, as mamba_ssm's `causal_conv1d_fn` hands its scan
(`mamba_split_conv1d_scan_combined`); the step, the decay and the states
stay in at least fp32.

Around the scan: `in_proj` yields `[z, x, B, C, dt]` in that order
(`projected_states.split([intermediate, conv_dim, num_heads])`, 484-486,
with `conv_dim = intermediate + 2 G N`), the depthwise causal conv with its
bias runs over `[x, B, C]` with silu after (496-520), the gated norm
multiplies by `silu(z)` before it normalises over the whole intermediate
width (`MambaRMSNormGated`, 105-121, the `norm_before_gate=False` form),
and `out_proj` brings the width back. Parameter names are the
checkpoint's: in_proj, conv1d/{weight,bias}, A_log, dt_bias, D, norm,
out_proj.

Mamba-2's block has no feed-forward (`Mamba2Block`, 608-632: norm, mixer,
residual), which `CausalTransformer` spells as an `mlp_features` of 0.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import ClassVar, Literal

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike

from dew.mesh import SEQUENCE_AXIS
from dew.nn.activations import silu
from dew.nn.blocks import normal_kernel
from dew.nn.dense import Dense, intercepting, observed
from dew.nn.flops import conv_flops, projection_flops, ssd_flops
from dew.nn.inputs import PLAIN_CALL, MixerCall
from dew.nn.joined import projected_output
from dew.nn.kernels import recurrence, recurrence_algebra
from dew.nn.kernels.decays import RESET_DECAY
from dew.nn.kernels.generation import cuda_at_least
from dew.nn.kernels.recurrence import Hooks
from dew.nn.kernels.recurrence_chunk import Chunk, chunk
from dew.nn.kv_cache import Opened, compute_dtype, decode_tokens, is_staged
from dew.nn.linear import (
    DepthwiseConv1d,
    Heads,
    SteppedToken,
    decode_kernel,
    decode_step,
    fused_token,
    held_call,
    held_scan,
    over_sequence,
    scan_cache,
    sequence_conv,
    sequence_split,
)
from dew.nn.mixer_base import MixerBase, MixerContext
from dew.nn.mixers.mamba import inverse_softplus_step, log_index
from dew.nn.norms import OutputNorm, RmsRead, gated_rows, weighted_rows
from dew.nn.precision import (
    accurate_exp,
    at_least_fp32,
    biased,
    float32_dot_general,
    rms_statistics,
    softplus,
)
from dew.nn.residuals import Residual, recurrence_output

CHUNK_SIZE = 256
"""The reference's default `chunk_size` (configuration_mamba2.py). The
chunked and the recurrent form agree at any size."""

def chunk_ssd(x, dt, A, B, C, D, state=None, chunk_size: int = CHUNK_SIZE, starts=None):
    """The chunked SSD scan, `mamba2_chunk_scan` (modeling_mamba2.py:254-357), as the recurrence's
    chunked op (`recurrence_chunk.chunk`): no delta rule, a rated decay `A dt` with `dt`
    the write gate, `x` the values, `B` the keys, `C` the queries and the skip `D x`.

    `x` `[B, S, H, P]`, `dt` `[B, S, H]` through softplus and the limit, `A` `[H]`, `B` and `C`
    `[B, S, G, N]`, `D` `[H]`; returns `(output [B, S, H, P], state [B, H, P, N])` in
    `at_least_fp32` of the operands' common dtype, the output unrounded for what a caller adds to it
    (the earlier shards' state, `_ssd`). `starts` `[B, S]` marks packed documents' first tokens,
    whose entering state drops. The op runs it on Rime's linear rule where its planner takes the
    call (`recurrence_chunk.SCAN`), on `x`, `B` and `C` in their common dtype; else in
    `at_least_fp32` of it, on the TPU's Pallas kernel where it takes the geometry, else the portable
    math.
    """
    held = None if state is None else jnp.swapaxes(state, -1, -2)
    out, final = _chunked(x, dt, A, B, C, D, held, chunk_size, starts=starts)
    return out, jnp.swapaxes(final, -1, -2)


def _chunked(x, dt, A, B, C, D, held=None, chunk_size: int = CHUNK_SIZE, starts=None, forked=None,
             dtype=None, normed: OutputNorm | None = None, gate=None, weight=None):
    """`chunk_ssd` with its state `[B, H, N, P]`, keys by values, as the recurrence holds it
    (`recurrence.Step`'s): the layer's own, which its decode cache holds so (`Mamba2`), the output in `dtype`
    (`at_least_fp32` of the operands' where None). A forked call's documents from its table (`forked` its
    `Walked`, `held` its given states `[B, S', H, N, P]`, `recurrence_chunk.Chunk.loads`).
    With `normed`, the output leaves through the gated norm over `gate` `[B, S, H, P]` and `weight` `[H, P]`
    (`recurrence.Hooks.output`, `Mamba2._in_scan`)."""
    operand = jnp.result_type(x, B, C)
    work = at_least_fp32(operand)
    x, B, C = (jnp.asarray(t, operand) for t in (x, B, C))
    dt, A, D = (jnp.asarray(t, work) for t in (dt, A, D))
    held = None if held is None else jnp.asarray(held, work)
    hooks = SSD if normed is None else dataclasses.replace(SSD, output=normed)
    return chunk(hooks, Chunk(C, B, x, beta=dt, rate=A, skip=D, state=held, starts=starts, z=gate,
                              weight=weight, **({} if forked is None else forked._asdict())),
                 chunk_size=chunk_size, dtype=work if dtype is None else dtype)


SSD = Hooks(decay='scalar', rated=True, delta=False, skip=True)
"""The SSD as the recurrence's form: a rated decay a head, no delta rule, the skip."""


def recurrent_ssd(x, dt, A, B, C, D, state=None, starts=None):
    """One token at a time, `mamba2_selective_state_update`
    (modeling_mamba2.py:192-251) as a scan over time, each token the shared
    recurrence's decode step (`recurrence.step_reference` under `SSD`), in fp32
    (the input's own dtype where it is wider). Operands and results as
    `chunk_ssd`'s; a token `starts` marks sees a zero state."""
    work = at_least_fp32(jnp.result_type(x, B, C))
    x, dt, A, B, C, D = (jnp.asarray(t, work) for t in (x, dt, A, B, C, D))
    batch, length, heads, head_dim = x.shape
    if state is None:
        state = jnp.zeros((batch, heads, head_dim, B.shape[-1]), work)
    if starts is None:
        starts = jnp.zeros((batch, length), jnp.bool_)

    def one_token(s, step):
        x_t, dt_t, B_t, C_t, start = step                   # [B, H, P], [B, H], [B, G, N], [B]
        # `C` the query, `B` the key (a group's heads reading it), `x` the
        # value, `dt` the write and `A dt` the log decay (`Hooks.rated`), `D` the skip; a document's
        # first token enters a zero memory.
        s = jnp.where(start[:, None, None, None], jnp.zeros((), s.dtype), s)
        out, _, s = recurrence.step_reference(SSD, recurrence.Step(
            state=s, query=C_t, key=B_t, value=x_t, beta=dt_t, rate=A, skip=D), dtype=work)
        return s, out

    # The SSD's memory is `[P, N]`, values by keys: the step's `[N, P]` transposed.
    final, out = jax.lax.scan(
        one_token, jnp.swapaxes(jnp.asarray(state, work), -1, -2),
        tuple(jnp.moveaxis(t, 1, 0) for t in (x, dt, B, C, starts)))
    return jnp.moveaxis(out, 0, 1), jnp.swapaxes(final, -1, -2)


FUSED = Hooks(conv=recurrence.Conv('silu', order='vkq', bias=True), decay='scalar', delta=False, skip=True)
"""Mamba2's decode token in the recurrence's step but its gated norm: its conv over x, B and C with their
bias and silu (C the queries, B the keys, x the values: `ssd_as_delta`'s reading), the step's gates
(`Mamba2._fused_token`) and the skip; its norm groups heads, so it runs after."""


def decoded_ssd(x, dt, A, B, C, D, held=None, starts=None):
    """`recurrent_ssd` for one decode token through the recurrence's decode step (`linear.decode_step`):
    the step kernel where the decode selector gives it (`linear.DELTA_DECODE`), the state read and
    written once, else the portable step. Operands as `recurrent_ssd`'s, the state `[B, H, N, P]` as the
    step holds it (`_chunked`'s): moved to and from `[P, N]` about each token, the transposes took two
    thirds of an H100's 0.73 ms token at 128 rows of Mamba-2 2.7B (decode-h100-e6b761042-boundary)."""
    work = at_least_fp32(jnp.result_type(x, B, C))
    x, dt, B, C = (jnp.asarray(t[:, 0], work) for t in (x, dt, B, C))
    batch, heads, head_dim = x.shape
    held = (jnp.zeros((batch, heads, B.shape[-1], head_dim), work) if held is None
            else jnp.asarray(held, work))
    if starts is not None:
        held = jnp.where(jnp.asarray(starts, bool)[:, 0, None, None, None], jnp.zeros((), work), held)
    out, final = decode_step(SSD, held, C, B, x, None, dt, None, rate=jnp.asarray(A, work),
                             skip=jnp.asarray(D, work))
    return out[:, None], final


class MambaRMSNormGated(nn.Module):
    """`MambaRMSNormGated` (modeling_mamba2.py:105-121): the gate first, the
    norm over the whole width after, both in fp32 (`at_least_fp32`), the weight applied to the
    cast-back values. `gate_after` norms first and gates the weighted norm, and `scale_wide` applies the
    weight in at least fp32 before the one cast, Falcon-H1's `FalconH1RMSNormGated` in either order
    (`norm_before_gate`, modeling_falcon_h1.py:256-282). The norm is the RMS norm's one arithmetic
    (`rms_statistics`, and the recurrence's output norm's `weighted_rows`) over each group, the gate
    broadcast over the norm's output."""

    epsilon: float = 1e-5
    groups: int = 1
    """Nemotron-H normalizes each B/C group's channels separately after the gate."""
    gate_after: bool = False
    scale_wide: bool = False
    dtype: Dtype | None = None

    @nn.compact
    def weight(self, width: int) -> jax.Array:
        """The norm's weight over its `width` features, its parameter's one statement (`__call__`'s, and a
        scan's whose output launch takes the norm, `Mamba2._in_scan`)."""
        return self.param('weight', nn.initializers.ones, (width,), jnp.float32)

    def __call__(self, x, gate):
        dtype = self.dtype if self.dtype is not None else x.dtype
        wide = at_least_fp32(x.dtype)
        scale = self.weight(x.shape[-1])

        def grouped(value):
            return value.reshape(*value.shape[:-1], self.groups, -1)

        # The recurrence's output norm's one arithmetic (`norms.gated_norm_rows`) over each group:
        # weighted wide, or the normalized values cast back before the weight multiplies them.
        # The gate first broadcasts the rows its product makes; after, the input's own features are normed and
        # the gate broadcast over the weighted norm.
        norm = OutputNorm(self.epsilon, gate_first=not self.gate_after, rounded=not self.scale_wide)
        x, gate = x.astype(wide), gate.astype(wide)
        y = gated_rows(norm, x, gate, activate=silu)
        rows = grouped(y)
        y = weighted_rows(norm, rows, rms_statistics(rows, self.epsilon)[1], grouped(scale),
                          dtype).reshape(y.shape)
        if self.gate_after:
            y = y.astype(wide) * silu(gate)
        return y.astype(dtype)


class Mamba2(nn.Module):
    """The token mixer of a Mamba-2 layer, `Mamba2Mixer` (modeling_mamba2.py:360-588).

    `intermediate = num_heads * head_dim` (the config's `expand *
    hidden_size`), `state_size` each head's `N`, `n_groups` the distinct B and
    C. `time_step_limit` is the reference's `dt_limit`, by default no clamp.

    The decode state is `ssm_state` `[B, H, N, P]` (keys by values, as the recurrence holds it) and
    `conv_state` `[B, K-1, conv_dim]` in the `cache` collection; a one-token call runs the recurrent step
    and a longer one the chunked scan from the held state.
    Padded rows (`attention_metadata.valid`) are zeroed before the projection
    (`apply_mask_to_padding_states`) and take a zero step. Packed documents
    (`segment_ids`) run as if alone, as mamba_ssm's `seq_idx` does.

    Under a mesh sequence axis above one, training and scoring run the conv and
    scan in a `shard_map` (`_sequence_mix`): the conv reads the previous shard's
    last `K-1` tokens by `ppermute` and the scan adds the earlier shards' state
    (`recurrence_algebra.entering`); a decode call runs whole there, its state replicated over the axis
    (`linear.sequence_split`).
    """

    # A call over forks and a server's mixed call (`dew.nn.kv_cache.AdmittedRows`), each row its own state.
    reads: ClassVar[frozenset[str]] = frozenset({"forks", "admitted"})
    """Of the call's `MIXING` fields (`dew.nn.inputs.MixerCall`), the documents that continue another
    (`dew.layout.Forks`), each read from the state and the conv history its parent leaves
    (`dew.nn.linear.forked_conv`, `forked_scan`); no mask, runs or bias, which a recurrence reading every
    earlier token of its document has no way to narrow."""

    emb_features: int
    num_heads: int
    head_dim: int
    state_size: int = 128
    n_groups: int = 1
    conv_kernel: int = 4
    chunk_size: int = CHUNK_SIZE
    use_bias: bool = False
    use_conv_bias: bool = True
    norm_groups: int = 1
    time_step_limit: tuple[float, float] = (0.0, float('inf'))
    norm_eps: float = 1e-5
    norm_order: Literal['gate_first', 'norm_first'] | None = 'gate_first'
    """Where the output's gate falls about its norm (`MambaRMSNormGated`): gated then normed, Mamba-2's;
    normed then gated, Falcon-H1's `mamba_norm_before_gate`; or None, gated alone with no norm, Falcon-H1's
    `mamba_rms_norm=False` (`y * silu(z)`, in at least fp32)."""
    norm_scale_wide: bool = False
    """Whether the norm's weight applies in at least fp32 before its one cast, Falcon-H1's."""
    section_multipliers: tuple[float, ...] | None = None
    """Where set, the in projection's output times a factor per section, its z, x, B, C and dt in that
    order (Falcon-H1's `mup_vector` of its `ssm_multipliers`), the product in the projection's dtype as
    its buffer is held."""
    out_bias: bool | None = None
    """Whether the out projection adds a bias, where it differs from the in projection's `use_bias`
    (Falcon-H1's `projectors_bias` beside its `mamba_proj_bias`); None follows `use_bias`."""
    init_std: float | None = None
    """Normal std of in_proj and the conv taps (lm-engine draws both from the
    same std); None keeps lecun normal."""
    output_init_std: float | None = None
    """Normal std of out_proj; None follows init_std."""
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @property
    def intermediate_size(self) -> int:
        return self.num_heads * self.head_dim

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Projected SSD, conv and its recurrent state write/read, independent of chunk size."""
        projected = 3 * self.intermediate_size + 2 * self.n_groups * self.state_size + self.num_heads
        return (projection_flops(lengths, self.emb_features, projected)
                + conv_flops(lengths, self.conv_features, self.conv_features,
                             self.conv_kernel, groups=self.conv_features)
                + ssd_flops(lengths, self.num_heads, self.state_size, self.head_dim))

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """Frozen learned maps and conv, excluding the scan's state contractions (`ssd_flops`)."""
        return self.model_flops(lengths) - ssd_flops(lengths, self.num_heads, self.state_size, self.head_dim)

    @property
    def conv_features(self) -> int:
        return self.intermediate_size + 2 * self.n_groups * self.state_size

    def setup(self):
        if self.num_heads % self.n_groups:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be a multiple of n_groups ({self.n_groups})")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size counts tokens per chunk, got {self.chunk_size}")
        dense = functools.partial(
            Dense, use_bias=self.use_bias, dtype=self.dtype, precision=self.precision,
            dot_general=float32_dot_general
        )
        self.in_proj = dense(
            2 * self.intermediate_size + 2 * self.n_groups * self.state_size + self.num_heads,
            name="in_proj",
            kernel_axes=("embed", "linear"),
            **normal_kernel(self.init_std),
        )
        self.conv1d = DepthwiseConv1d(features=self.conv_features, kernel=self.conv_kernel,
                                      use_bias=self.use_conv_bias, init_std=self.init_std, name='conv1d')
        # The reference's init: A_log = log(1..H), dt_bias the inverse
        # softplus of a step drawn between its default time_step_min and
        # max, D ones (init_mamba2_weights, modeling_mamba2.py:428-442).
        self.A_log = self.param('A_log', log_index, (self.num_heads,))
        self.dt_bias = self.param('dt_bias', inverse_softplus_step, (self.num_heads,))
        self.D = self.param('D', nn.initializers.ones, (self.num_heads,), jnp.float32)
        if self.section_multipliers is not None and len(self.section_multipliers) != 5:
            raise ValueError(f"section_multipliers scale the z, x, B, C and dt sections, five factors, got "
                             f"{self.section_multipliers}")
        if self.norm_order not in ('gate_first', 'norm_first', None):
            raise ValueError(f"norm_order is 'gate_first', 'norm_first' or None, got {self.norm_order!r}")
        if self.norm_order is not None:
            self.norm = MambaRMSNormGated(
                epsilon=self.norm_eps, groups=self.norm_groups, gate_after=self.norm_order == 'norm_first',
                scale_wide=self.norm_scale_wide, dtype=self.dtype, name='norm')
        self.out_proj = dense(self.emb_features, name='out_proj', kernel_axes=('attention', 'embed'),
                              use_bias=self.use_bias if self.out_bias is None else self.out_bias,
                              **normal_kernel(self.init_std if self.output_init_std is None
                                              else self.output_init_std))

    def _in_scan(self, compute) -> tuple[OutputNorm | None, jax.Array | None]:
        """The gated norm the scan's output leaves through, with its weight `[H, P]` (`_ssd`'s `normed`):
        where a norm group spans several heads (Nemotron-H's eight groups of twelve), its statistic no
        program of the output launch holds whole, so the launch emits each head's sums of squares and the
        group's norm is finished from them (`norms.OutputNorm.heads`). None where the norm runs after the
        scan (`_gated`): no norm, a norm a head (its weight a head's own, which the launch's row hook reads as
        every head's), groups that split heads, an initialization, which makes the norm's parameters, or a
        norm whose call a caller watches (a Flax method interceptor, `dense.intercepting`, or a capture of its
        outputs, `dense.observed`), which a norm in the scan bypasses: a training inspection naming the norm
        lost its activation and cotangent, and an interceptor on its output changed nothing (row 15592)."""
        if self.norm_order is None or self.is_initializing() or self.num_heads % self.norm_groups:
            return None, None
        if intercepting(self.norm) or observed(self.norm):
            return None, None
        heads = self.num_heads // self.norm_groups
        if heads == 1:
            return None, None
        norm = OutputNorm(self.norm_eps, 'silu', read_in=jnp.dtype(compute).name,
                          gate_first=self.norm_order == 'gate_first', rounded=not self.norm_scale_wide,
                          heads=heads)
        return norm, self.norm.weight(self.num_heads * self.head_dim).reshape(self.num_heads, self.head_dim)

    def _gated(self, out, gate):
        """The scan's output gated by z: through the norm, or, with none, times silu(z) in at least
        fp32, cast back."""
        if self.norm_order is not None:
            return self.norm(out, gate)
        wide = at_least_fp32(out.dtype)
        return (out.astype(wide) * silu(gate.astype(wide))).astype(out.dtype)

    @nn.nowrap
    def cache_spec(self, rows: int) -> dict[str, Opened]:
        """The layer's decode cache for `rows` rows (`scan_cache`): the conv's history of x, B and C and the
        state, both in at least fp32."""
        wide = at_least_fp32(compute_dtype(self, self.dtype))
        return scan_cache(rows, self.conv_kernel, self.conv_features, 'ssm_state',
                          (self.num_heads, self.state_size, self.head_dim), wide, wide)

    def _sectioned(self, projected):
        """The in projection's output times its sections' factors (`section_multipliers`)."""
        if self.section_multipliers is None:
            return projected
        groups = self.n_groups * self.state_size
        widths = (self.intermediate_size, self.intermediate_size, groups, groups, self.num_heads)
        factors = jnp.concatenate([jnp.full((width,), factor, projected.dtype)
                                   for width, factor in zip(widths, self.section_multipliers, strict=True)])
        return projected * factors

    def _fused_token(self, taps, bias, dtype):
        """A decode token's conv, step and skip in one launch (`linear.fused_token` under `FUSED`),
        `held_scan`'s `token` over a token's own step (its `sides`): its x, B and C convolved, with their
        bias where the module has one (`use_conv_bias`), the step through softplus with its bias and limit,
        the decay `exp(A dt)`; the gated norm over its groups after (`_gated`). Its output in `dtype`, the
        layer's compute dtype, as the scan's (`_ssd`); its history and state in their cache's, as
        `held_scan` keeps them."""
        assert FUSED.conv is not None, "the fused step convolves its token"
        conv = dataclasses.replace(FUSED.conv, bias=self.use_conv_bias)
        hooks = dataclasses.replace(FUSED, conv=conv,
                                    gates=recurrence.Gates(write='step', limit=self.time_step_limit))

        def built(dt, valid, starts):
            return fused_token(hooks, taps, heads=(self.n_groups, self.n_groups, self.num_heads),
                               widths=(self.state_size, self.state_size, self.head_dim),
                               per_row={'gate': dt},
                               per_head={'log_a': self.A_log, 'bias': self.dt_bias, 'skip': self.D},
                               weight=None, valid=valid, dtype=dtype, starts=starts, conv_bias=bias)
        return built

    def _stepped_token(self, taps, bias, heads, dtype):
        """Decode tokens on Rime's decode step between the layer's own conv and gated norm (`SteppedToken`,
        the decode selector's 'rime'), `held_scan`'s `token` over a token's own step (its `sides`): its x, B
        and C (the step's values, keys and queries, unscaled, B and C read by their groups) convolved with
        their bias where the module has one, in `dtype` as the scan reads them, the step through softplus with
        its bias and limit (a padded token's zero, writing nothing), its decay's rate `A` and skip `D` a
        head's (`heads`, `__call__`'s). A staged call's tokens (a verify's, a fold's) step in one launch, as
        the fused token's, not the chunked scan (row 19980)."""
        dt_bias, rate, skip = heads
        width, groups = self.num_heads * self.head_dim, self.n_groups * self.state_size

        def built(dt, valid, starts):
            step = jnp.clip(softplus(biased(dt, dt_bias)), *self.time_step_limit)
            if valid is not None:
                step = jnp.where(valid[:, :, None], step, 0.0)
            return SteppedToken(SSD, taps, {'beta': step}, valid, starts,
                                parts=((width, None), (groups, None), (groups, None)),
                                heads=(self.num_heads, self.n_groups, self.n_groups),
                                widths=(self.head_dim, self.state_size, self.state_size),
                                dtype=jnp.dtype(dtype), several=is_staged(), kernel='rime',
                                per_head={'rate': rate, 'skip': skip},
                                conv_bias=bias, pieces=('value', 'key', 'query'), scaled=False, grouped=True)
        return built

    @property
    def writes_squares(self) -> bool:
        """Whether the mixer returns its output projection's rows unchanged."""
        return type(self).__call__ is Mamba2.__call__

    @nn.compact
    def __call__(self, x, call: MixerCall = PLAIN_CALL, *, _squares: RmsRead | None = None):
        decode = call.decode
        batch, length, _ = x.shape
        # A server's mixed call runs its rows' conv and scan apart, its projections and norm on its one row.
        x, tokens, admitted = held_call(self, x, call, 'conv_state')
        valid = tokens.valid
        projected = self._sectioned(self.in_proj(x))
        gate, mixed, dt = jnp.split(
            projected, [self.intermediate_size, self.intermediate_size + self.conv_features], axis=-1)
        # The conv sums in at least fp32 and hands the scan the compute
        # dtype, as mamba_ssm's conv hands its scan; the step, the decay and
        # the states stay in at least fp32 (`at_least_fp32`).
        compute = mixed.dtype
        wide = at_least_fp32(compute)
        dt = dt.astype(wide)
        taps, bias = self.conv1d()
        heads = (jnp.asarray(self.dt_bias, wide), -accurate_exp(self.A_log.astype(wide)),
                 jnp.asarray(self.D, wide))
        scan = functools.partial(
            _ssd, num_heads=self.num_heads, head_dim=self.head_dim, n_groups=self.n_groups,
            state_size=self.state_size, chunk_size=self.chunk_size,
            time_step_limit=self.time_step_limit)
        shards = sequence_split(decode, tokens)
        if shards > 1:
            # Wide across the shards, so a halo's gradient and its shard's own add before rounding.
            # Its x, B and C channels apart, each split by its heads (B and C by their groups, `Heads`), as
            # are the conv's taps and bias and the heads' parameters.
            width = self.num_heads * self.head_dim
            edges = [width, width + self.n_groups * self.state_size]
            weights = (*jnp.split(taps, edges, axis=0), *(jnp.split(bias, edges) if bias is not None
                                                          else (None,) * 3), *heads)
            operands = (*jnp.split(mixed.astype(wide), edges, axis=-1), dt, tokens.segments, tokens.starts,
                        valid)
            heads_at = range(len(operands), len(operands) + len(weights))
            at = dict.fromkeys(range(4), 2) | dict.fromkeys(heads_at, 0)
            out = over_sequence(functools.partial(_sequence_mix, scan=scan, state_size=self.state_size,
                                                  dtype=compute), shards, operands, weights,
                                heads=Heads(self.num_heads, self.n_groups, at))
            if valid is not None:
                out = jnp.where(valid[:, :, None], out, 0)
            return projected_output(self.out_proj, self._gated(out, gate).astype(gate.dtype), None, _squares)
        state = (self.num_heads, self.state_size, self.head_dim)
        token = None
        # An initialization runs the general path, where the layer makes its parameters. Rime's staged step
        # takes the conv and the step in its launch (the fused token, its form as its launch would take it);
        # else Rime's decode steps a staged call's tokens whole between the layer's own conv and norm.
        fed = decode_tokens(decode, length, forks=tokens.forks, admitted=admitted)
        if fed and not self.is_initializing():
            form = self._fused_token(taps, bias, compute)(dt, None, None).form(compute, wide)
            held = jax.ShapeDtypeStruct((batch if admitted is None else admitted.rows, *state), wide)
            kernel = decode_kernel(held, groups=self.n_groups, fused=form, normed=False, tokens=fed,
                                   hooks=SSD)
            token = (self._fused_token(taps, bias, compute) if kernel == 'fused'
                     else self._stepped_token(taps, bias, heads, compute) if kernel == 'rime' else None)

        # The gated norm in the scan where it takes the whole sequence (`_in_scan`: a prefill or a training
        # step of more than a token, which the chunked scan's output launch takes, no forks, no decode or
        # admitted rows) and no masked row (its readout masked before the norm
        # reads it, `_gated`'s), its gate a token's own beside its step.
        plain = not decode and length > 1 and admitted is None and tokens.forks is None and valid is None
        normed, weight = self._in_scan(compute) if plain else (None, None)

        def scanned(convolved, *, sides, **given):
            # Each token's step its own operand beside its convolved channels (`held_scan`'s `sides`).
            step, z = sides if normed is not None else (sides, None)
            return scan(convolved, step, heads, normed=normed, gate=z, weight=weight, **given)

        out = held_scan(self, mixed, taps, bias, scanned, state, decode=decode, coordinates=tokens,
                        spec=self.cache_spec(admitted.rows if admitted else batch) if decode else None,
                        state_dtype=wide, conv_dtype=wide, dtype=compute, token=token,
                        sides=dt if normed is None else (dt, gate), admitted=admitted,
                        named=normed is None)
        if valid is not None:
            out = jnp.where(valid[:, :, None], out, 0)
        return projected_output(self.out_proj,
                                (self._gated(out, gate) if normed is None else out).astype(gate.dtype),
                                None, _squares)



def _ssd(convolved, dt, heads, *, num_heads: int, head_dim: int, n_groups: int,
         state_size: int, chunk_size: int, time_step_limit, starts=None, valid=None, held=None,
         axis: str | None = None, forked=None, normed: OutputNorm | None = None, gate=None, weight=None):
    """The scan after the conv: `convolved` `[B, S, conv_dim]` split into
    `x`, `B` and `C`, the step through softplus with its bias and the limit,
    then the recurrent step for one token and the chunked scan otherwise.
    Returns the output `[B, S, H * P]` in the operands' dtype, as mamba_ssm's kernels return it (rounded once:
    an fp32 output's write and its gradient's read cost an SSD training step more than its narrower dtype's),
    and the zero-start state leaving it, `[B, H, N, P]` as `held` is. With `normed` (`Mamba2._in_scan`), the
    output is the gated norm's over `gate` `[B, S, H * P]` and `weight` `[H, P]`: the chunked scan's
    (`_chunked`), a decode token's after its step.

    Under `axis` the scan runs from zero and the output gains `C_t . exp(acs_t)
    h` for the state `h` the earlier shards leave, `acs_t` the inclusive sum of
    this shard's `A dt` (a `RESET_DECAY` in it zeroes the term), the scan's output in at least fp32 until
    it is added, then rounded once. The shard's span
    is affine in the state entering it, `exp(A_r) h + B_r` (`recurrence_algebra.Span`):
    `A_r` its summed log decay `[B, H]`, a decay never expanded to a matrix, and
    `B_r` its zero-start final state, whose exclusive prefix over the shards
    (`recurrence_algebra.entering`) is the state each enters."""
    dt_bias, A, D = heads
    batch, length, _ = convolved.shape
    intermediate = num_heads * head_dim
    xs, B, C = jnp.split(convolved, [intermediate, intermediate + n_groups * state_size], axis=-1)
    xs = xs.reshape(batch, length, num_heads, head_dim)
    B = B.reshape(batch, length, n_groups, state_size)
    C = C.reshape(batch, length, n_groups, state_size)
    # The step's bias spread through Dew's one broadcast (`precision.biased`), its gradient summed at fp32 or
    # wider over every token, as Mamba's (row 14320), not JAX's implicit broadcast's sum.
    step = jnp.clip(softplus(biased(dt, dt_bias)), *time_step_limit)
    if valid is not None:
        # A zero step neither decays nor writes the state.
        step = jnp.where(valid[:, :, None], step, 0.0)
    operand = jnp.result_type(xs, B, C)
    if normed is not None:
        assert axis is None, "a sharded scan's output gains the earlier shards' state before its norm"
        assert gate is not None and weight is not None, "a scan's norm reads its gate and weight"
        gate = gate.reshape(batch, length, num_heads, head_dim)
    if length == 1 and axis is None and forked is None:
        assert normed is None, "a token's step has no output launch to take its norm (`Mamba2._in_scan`)"
        out, final = decoded_ssd(xs, step, A, B, C, D, held, starts)
    else:
        out, final = _chunked(xs, step, A, B, C, D, held, chunk_size, starts=starts, forked=forked,
                              dtype=operand if axis is None else None, normed=normed, gate=gate,
                              weight=weight)
    if axis is not None:
        log_decay = A * step                                # [B, S, H]
        if starts is not None:
            log_decay = jnp.where(starts[..., None], RESET_DECAY, log_decay)
        span = recurrence_algebra.Span(jnp.sum(log_decay, axis=1), final)
        entering = recurrence_algebra.entering(span, axis)
        entering = entering.reshape(batch, n_groups, num_heads // n_groups, state_size, head_dim)
        decayed = accurate_exp(jnp.cumsum(log_decay, axis=1)).reshape(
            batch, length, n_groups, num_heads // n_groups)
        carried = recurrence_algebra.portable_einsum('bsgn,bgknp,bsgk->bsgkp', C, entering, decayed)
        out = out + carried.reshape(batch, length, num_heads, head_dim)
    return out.astype(operand).reshape(batch, length, intermediate), final


def _sequence_mix(xs, B, C, dt, segments, starts, valid, *weights, scan, state_size: int, dtype):
    """The conv and the scan over this shard's slice of whole training
    sequences and its share of the heads, inside a `shard_map` that holds the sequence axis manual
    (`over_sequence`); a single shard runs `held_scan` instead.

    `xs`, `B` and `C` `[B, S, ...]` the projection's channels, its heads' and their groups', convolved in at
    least fp32 and handed to the scan in `dtype`, the model's compute dtype, `dt`
    `[B, S, H]` in fp32, `segments` `[B, S]` and their documents' `starts` or None, `valid` `[B, S]`
    the real tokens or None, `weights` the conv's taps and bias, each of the three's, and the heads'
    `dt_bias`, `A` and `D`. The conv reads the real tokens before each shard's first from the earlier shards
    (`sequence_conv`) and the scan is corrected for the earlier shards' state (`_ssd`), at the shard's heads
    and groups (`state_size` a group's B and C width). A segment change resets both wherever it falls; a
    padded slot's step is zero."""
    taps, bias, (dt_bias, A, D) = weights[:3], weights[3:6], weights[6:]
    bias = None if bias[0] is None else jnp.concatenate(bias)
    convolved = sequence_conv(jnp.concatenate((xs, B, C), axis=-1), jnp.concatenate(taps, axis=0), bias,
                              segments, valid, dtype=dtype)
    out, _ = scan(convolved, dt, (dt_bias, A, D), starts=starts, valid=valid, axis=SEQUENCE_AXIS,
                  num_heads=dt.shape[2], n_groups=B.shape[-1] // state_size)
    # The scan's output as `held_scan` names it, a mixer's 'context' and a recurrence's 'scan'
    # (a remat policy's `RESIDUALS`).
    return recurrence_output(out)


@dataclasses.dataclass(frozen=True)
class Mamba2Mixer(MixerBase):
    """The `mamba2` kind, by the reference config's field names
    (configuration_mamba2.py). It ignores the context's attention geometry: an
    SSM has no keys to cache or positions to rotate, and its `num_heads` and
    `head_dim` are the checkpoint's own.
    """

    residuals = (Residual.CONTEXT, Residual.SCAN, Residual.CONV)
    # Each document from the state and conv history its parent leaves (`dew.nn.linear.forked_scan`).
    reads_forks = True
    # Its cached prefill resets its state at each packed document's start (`dew.nn.linear`).
    packed_cache = True
    # A server's mixed call: its rows' recurrences apart (`dew.nn.kv_cache.AdmittedRows`), its projections
    # on the call's one row.
    mixed_step = True
    draws_init_std = True

    @property
    def keeps_triton_gemm(self) -> bool:
        """Where the scan runs on XLA (no CUDA GPU Dew's Triton kernels run on, the
        port's, `recurrence_chunk.SCAN`), its small batched dots gain from the
        fusions, 7.7% on an A100; on the port a Mamba-2 130M step ran 3% faster
        without them."""
        return not cuda_at_least(8, 0)

    num_heads: int = 128
    head_dim: int = 64
    state_size: int = 128
    n_groups: int = 8
    conv_kernel: int = 4
    chunk_size: int = CHUNK_SIZE
    use_bias: bool = False
    use_conv_bias: bool = True
    norm_groups: int = 1
    """One for Mamba-2's whole-width norm; n_groups for Nemotron-H's grouped norm."""
    time_step_limit: tuple[float, float] = (0.0, float('inf'))
    norm_order: Literal['gate_first', 'norm_first'] | None = 'gate_first'
    norm_scale_wide: bool = False
    section_multipliers: tuple[float, ...] | None = None
    out_bias: bool | None = None
    """Falcon-H1's gated norm, its section multipliers and its out projection's own bias
    (`Mamba2.norm_order`, `norm_scale_wide`, `section_multipliers`, `out_bias`)."""

    def build(self, ctx: MixerContext):
        if not ctx.causal:
            raise ValueError("mamba2 requires causal=True; its recurrence has no bidirectional mode")
        return functools.partial(
            Mamba2,
            emb_features=ctx.emb_features,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            state_size=self.state_size,
            n_groups=self.n_groups,
            conv_kernel=self.conv_kernel,
            chunk_size=self.chunk_size,
            use_bias=self.use_bias,
            use_conv_bias=self.use_conv_bias,
            norm_groups=self.norm_groups,
            time_step_limit=(float(self.time_step_limit[0]), float(self.time_step_limit[1])),
            norm_order=self.norm_order,
            norm_scale_wide=self.norm_scale_wide,
            section_multipliers=(None if self.section_multipliers is None
                                 else tuple(float(factor) for factor in self.section_multipliers)),
            out_bias=self.out_bias,
            norm_eps=ctx.norm_eps,
            init_std=ctx.init_std,
            output_init_std=ctx.output_init_std,
            dtype=ctx.dtype,
            precision=ctx.precision)
