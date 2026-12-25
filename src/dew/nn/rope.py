"""Rotary position embeddings: the angles of one axis or several, Qwen's
interleaved M-RoPE, the one rotation every model applies (half-split or
adjacent pairs, leading or trailing), Llama 3.1's frequency ramp, and
YaRN's frequency ramp and attention factor. Beside them the absolute
sinusoidal tables share their frequencies (`sinusoid_frequencies`) and their
sines and cosines (`sinusoids`, `sincos_grid`): a timestep's, a patch grid's
and audio's relative positions.

YaRN's ramp is transformers 5.16.1's `_compute_yarn_parameters` and its
scale `yarn_apply_mscale` (models/deepseek_v3), with `dim` at the rope
width. The inverse-frequency tables are static, built on the host in NumPy
as transformers builds them on the CPU, in the dtype the angles are computed
in (`at_least_fp32` of the rotated activations'). The one transcendental,
`theta ** x`, rounds once from float64 (`_base_powers`), within one ulp of
transformers' float32 `pow`.
"""

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from dew.registry import from_record

from .derivative_kinds import FieldHook
from .precision import at_least_fp32, rounding_alone

if TYPE_CHECKING:
    from dew._rime import composites

    from .kernels.templates.hooks import Hook
    from .norms import RowNorm


def sinusoid_frequencies(count: int, divisor: float, *, dtype: DTypeLike, exponential: bool = False,
                         powered: bool = False) -> np.ndarray:
    """`10000 ** (-i / divisor)` for i below `count`, an absolute sinusoidal table's frequencies, on the
    host in `dtype`: rounded once from float64 (`_base_powers`), or, `exponential`, as the published
    timestep embeddings form them, the whole exponent `i * -ln(10000)` in `dtype` before it is divided
    (the other order moves a sine by 1e-5 near timestep 1000) and its exp taken in float64 and rounded
    once; or, `powered`, in `dtype` throughout, as MAE's `get_1d_sincos_pos_embed_from_grid` forms them
    in float32 (MoonViT's time table)."""
    if powered:
        exponents = np.arange(count, dtype=dtype)
        exponents /= divisor
        return 1.0 / 10000**exponents
    if not exponential:
        return (1.0 / _base_powers(10000.0, np.arange(count, dtype=np.float64) / divisor)).astype(dtype)
    width = np.dtype(dtype).type
    exponent = np.arange(count, dtype=width) * width(-math.log(10000.0)) / width(divisor)
    return np.exp(exponent.astype(np.float64)).astype(width)


def sinusoids(angles, *, cosine_first: bool = False, xp=jnp):
    """Each angle's sine and cosine side by side, `[..., n]` to `[..., 2n]`, the sines first or, where
    `cosine_first`, the cosines. `xp` is the array module: `numpy` for a host table built while a model
    traces, which JAX would otherwise stage into the trace."""
    first, second = (xp.cos(angles), xp.sin(angles)) if cosine_first else (xp.sin(angles), xp.cos(angles))
    return xp.concatenate([first, second], axis=-1)


def sincos_grid(frequencies: np.ndarray, first: np.ndarray, second: np.ndarray, *, dtype: DTypeLike
                ) -> np.ndarray:
    """A 2D sinusoidal table on the host, `[positions, 4 * len(frequencies)]`: the `first` axis's
    coordinate of each position, then the `second`'s, each as its sines then cosines at `frequencies`,
    computed in the frequencies' dtype and rounded once to `dtype` (the caller's axis order: a patch
    grid's rows first, SD3's columns). Each axis's distinct coordinates are computed once and gathered
    into the one output, so a wide grid holds no full-width table in the wider dtype."""
    width = 2 * len(frequencies)
    table = np.empty((first.size, 2 * width), dtype)
    for half, coordinates in enumerate((first, second)):
        values, where = np.unique(coordinates.reshape(-1), return_inverse=True)
        angles = values.astype(frequencies.dtype)[:, None] * frequencies[None, :]
        table[:, half * width:(half + 1) * width] = sinusoids(angles, xp=np).astype(dtype)[where]
    return table


def inverse_frequencies(theta: float, dim: int, pairs: int | None = None, *,
                        dtype: DTypeLike) -> np.ndarray:
    """`1 / theta ** (2i / dim)` for i below `pairs` (all of `dim // 2` by
    default), transformers' `compute_default_rope_parameters` table, built on
    the host in `dtype` (`_base_powers`)."""
    count = dim // 2 if pairs is None else pairs
    return 1.0 / _base_powers(theta, np.arange(0, 2 * count, 2, dtype=dtype) / dim)


def _base_powers(theta: float, exponents: np.ndarray) -> np.ndarray:
    """`theta ** exponents` correctly rounded to the exponents' dtype,
    whatever the backend: computed in float64 and rounded once."""
    return np.power(np.float64(theta), exponents.astype(np.float64)).astype(exponents.dtype)


@dataclasses.dataclass(frozen=True)
class RopeScaling:
    """Scales rotary frequencies by Llama 3.1's ramp, under the reference's names.

    `_compute_llama3_parameters` (modeling_rope_utils.py:580) divides a
    frequency by `factor` when its wavelength exceeds
    original_max_position_embeddings / low_freq_factor, keeps it below
    original_max_position_embeddings / high_freq_factor, and interpolates
    linearly on (original_max_position_embeddings / wavelength -
    low_freq_factor) / (high_freq_factor - low_freq_factor) between. Only
    `rope_type` 'llama3' is this ramp.
    """

    factor: float
    low_freq_factor: float
    high_freq_factor: float
    original_max_position_embeddings: int
    rope_type: str = 'llama3'

    def __post_init__(self):
        if self.rope_type != 'llama3':
            raise ValueError(
                f"rope_scaling applies the llama3 ramp, got rope_type {self.rope_type!r}")
        if self.factor < 1.0:
            raise ValueError(f"rope_scaling factor is at least 1, got {self.factor}")
        if self.high_freq_factor <= self.low_freq_factor:
            raise ValueError(
                f"rope_scaling needs high_freq_factor above low_freq_factor, got "
                f"{self.high_freq_factor} and {self.low_freq_factor}")
        if self.original_max_position_embeddings < 1:
            raise ValueError(
                "rope_scaling original_max_position_embeddings is the pretraining "
                f"context, got {self.original_max_position_embeddings}")

    def apply(self, inv_freq: np.ndarray) -> np.ndarray:
        """Return the scaled inverse frequencies, the reference's arithmetic
        on the host in the table's own dtype."""
        old_context_len = float(self.original_max_position_embeddings)
        wavelen = 2 * math.pi / inv_freq
        divided = np.where(wavelen > old_context_len / self.low_freq_factor,
                           inv_freq / self.factor, inv_freq)
        smooth = ((old_context_len / wavelen - self.low_freq_factor)
                  / (self.high_freq_factor - self.low_freq_factor))
        smoothed = (1 - smooth) * divided / self.factor + smooth * divided
        medium = np.logical_and(wavelen >= old_context_len / self.high_freq_factor,
                                wavelen <= old_context_len / self.low_freq_factor)
        return np.where(medium, smoothed, divided).astype(inv_freq.dtype)


@dataclasses.dataclass(frozen=True)
class LongRopeScaling:
    """Phi-3's short/long inverse-frequency factors and cos/sin amplitude.

    Each row selects its table at its own largest position. This matches
    transformers at batch one and on uniform batches, while independent
    served requests cannot change one another's frequencies. Cached keys
    retain their table until the shared decode operation rebuilds the row.
    """

    short_factor: tuple[float, ...]
    long_factor: tuple[float, ...]
    original_max_position_embeddings: int
    factor: float = 1.0
    attention_factor: float | None = None
    rope_type: str = 'longrope'

    def __post_init__(self):
        for name in ('short_factor', 'long_factor'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.rope_type != 'longrope' or self.original_max_position_embeddings < 2:
            raise ValueError('longrope requires an original context of at least two positions')
        if not self.short_factor or len(self.short_factor) != len(self.long_factor):
            raise ValueError('longrope short_factor and long_factor must have the same positive length')
        if any(value <= 0 for value in (*self.short_factor, *self.long_factor)) or self.factor <= 0:
            raise ValueError('longrope frequency factors must be positive')
        if self.attention_factor is not None and self.attention_factor <= 0:
            raise ValueError('longrope attention_factor must be positive')

    @property
    def amplitude(self) -> float:
        """The reference's explicit amplitude, or its context-ratio formula."""
        if self.attention_factor is not None:
            return self.attention_factor
        return (1.0 if self.factor <= 1 else
                math.sqrt(1 + math.log(self.factor) / math.log(self.original_max_position_embeddings)))


def rope_scaling_from_record(record: Mapping[str, object]) -> "Scaling":
    """The scaling a record holds, read by the registry's one rule for a union field (`from_record`): a
    class record (`{"class", "fields"}`) by its class, else the one member that builds from it, its own
    `rope_type` check passing (a second reader dispatched by `rope_type` alone
    would refuse what the registry built). A record no member builds from is refused."""
    built = from_record(Scaling, record)
    if not isinstance(built, RopeScaling | LongRopeScaling | YarnScaling):
        raise ValueError(f"rope_scaling {dict(record)!r} is the record of no scaling: Llama 3.1's ramp, "
                         f"LongRoPE's factors or YaRN's")
    return built


@dataclasses.dataclass(frozen=True)
class YarnScaling:
    """YaRN rope scaling, the reference's `rope_parameters` fields.

    Both released DeepSeek configs carry this spelling (rope_type yarn,
    factor 40 off 4096 base positions), so the record keeps the reference's
    names and a translation renames nothing. The ramp transforms the base of
    the layer it rides on (`MixerContext.rope_theta`), which it does not
    repeat; the mscale is applied in the attention as a query pre-scale.
    """

    rope_type: str = 'yarn'
    factor: float = 40.0
    original_max_position_embeddings: int = 4096
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    mscale: float | None = None
    mscale_all_dim: float | None = None
    truncate: bool = True
    # An explicit cos/sin amplitude, which the reference applies instead of
    # deriving one; None derives it from factor and the mscales above.
    attention_factor: float | None = None

    def __post_init__(self) -> None:
        if self.rope_type != 'yarn':
            raise ValueError(f"rope_scaling applies YaRN's ramp, got rope_type {self.rope_type!r}")


type Scaling = RopeScaling | LongRopeScaling | YarnScaling
"""A rotary's one frequency scaling: Llama 3.1's ramp, LongRoPE's factors or YaRN's (`rotary_freqs`)."""


def rotary_freqs(positions, head_dim: int, theta: float, rot_dim: int | None = None,
                 partial_rotary_type: str = 'proportional',
                 rope_scaling: Scaling | None = None, *,
                 dtype: DTypeLike, reach=None, section: Sequence[int] | None = None):
    """Return cos and sin of the rotary angles at absolute `positions`: [P, pairs].

    `positions` is [P], or [B, P] for a packed batch whose documents restart at
    0. The angles are computed in `dtype` (at least fp32), so a token rotates
    the same in prefill and decode.

    With `section`, Qwen's interleaved M-RoPE, `positions` is [B, S, 3]: each
    token's temporal, height and width ids. Pair i turns by the height id
    when `i % 3 == 1` and `i < 3 * section[1]`, by the width id when
    `i % 3 == 2` and `i < 3 * section[2]`, and by the temporal id otherwise
    (Qwen3-VL's `apply_interleaved_mrope`), each at the frequency and
    amplitude the rope and its ramp give that pair (Llama 3.1's or YaRN's,
    the same at every position), as Qwen3_5TextRotaryEmbedding builds them
    through `ROPE_INIT_FUNCTIONS` (modeling_qwen3_5.py:143-213).

    LongRoPE picks its short or long factors by how far a sequence reaches: a
    row's furthest position, or `reach` `[B, P]`, each token's document's
    furthest place (`dew.nn.inputs.document_reach`), so a packed document
    rotates as it does alone.

    `rot_dim` narrows the rotation to the first rot_dim dimensions, under one
    of two published conventions that rotate different angles:

    - 'proportional' (Gemma 4, `_compute_proportional_rope_parameters`):
      `theta ** (2i / head_dim)` for the rot_dim // 2 rotated pairs, the rest at
      frequency zero; head_dim // 2 wide.
    - 'default' (Qwen3.5, modeling_qwen3_5.py:117-124): a rot_dim-wide rope,
      `theta ** (2i / rot_dim)`, rot_dim // 2 wide; `rotate` passes the
      rest through, the reference's `q_rot, q_pass` split.

    `rope_scaling` (Llama 3.1's ramp) applies before a proportional rope pads
    its zero-frequency tail, as the reference's `dim = head_dim *
    partial_rotary_factor` does. YaRN (`YarnScaling`) replaces the inverse
    frequencies of the rotated width with its ramp (`yarn_inv_freq`) and
    scales cos and sin by its attention factor, as the reference's rotary
    embedding does: over the whole head, or over `rot_dim` under 'default',
    the reference's `dim = head_dim * partial_rotary_factor`
    (`_compute_yarn_parameters`). A proportional rope has no YaRN form, so
    YaRN beside a proportional `rot_dim` is refused.
    """
    if partial_rotary_type not in ('proportional', 'default'):
        raise ValueError(
            "partial_rotary_type names the convention of a partial rotary, "
            f"'proportional' or 'default', got {partial_rotary_type!r}")
    pairs = head_dim // 2 if rot_dim is None else rot_dim // 2
    divisor = head_dim if rot_dim is None or partial_rotary_type == 'proportional' else rot_dim
    inv_freq = inverse_frequencies(theta, divisor, pairs, dtype=dtype)
    if isinstance(rope_scaling, LongRopeScaling):
        if len(rope_scaling.short_factor) != pairs:
            raise ValueError(f'longrope factors must have {pairs} entries for the rotated width')
        powers = _base_powers(theta, np.arange(0, 2 * pairs, 2, dtype=dtype) / divisor)
        short = 1.0 / (np.asarray(rope_scaling.short_factor, dtype=dtype) * powers)
        long = 1.0 / (np.asarray(rope_scaling.long_factor, dtype=dtype) * powers)
        rows = jnp.asarray(positions)
        furthest = jnp.max(rows, axis=-1, keepdims=rows.ndim > 1) if reach is None else jnp.asarray(reach)
        expanded = furthest + 1 > rope_scaling.original_max_position_embeddings
        inv_freq = jnp.where(expanded[..., None], long, short)
    elif isinstance(rope_scaling, YarnScaling):
        if rot_dim is not None and partial_rotary_type == 'proportional':
            raise ValueError(f"YaRN ramps the rotated width at its own frequencies and has no "
                             f"proportional form, so it takes no proportional rot_dim, got {rot_dim}")
        inv_freq = yarn_inv_freq(divisor, theta, rope_scaling, dtype=dtype)
    elif rope_scaling is not None:
        inv_freq = rope_scaling.apply(inv_freq)
    if rot_dim is not None and partial_rotary_type == 'proportional':
        padding = head_dim // 2 - pairs
        if isinstance(rope_scaling, LongRopeScaling):
            inv_freq = jnp.pad(inv_freq, (*((0, 0),) * (inv_freq.ndim - 1), (0, padding)))
        else:
            inv_freq = np.concatenate([inv_freq, np.zeros((padding,), inv_freq.dtype)])
    if section is None:
        angles = jnp.asarray(positions, inv_freq.dtype)[..., None] * inv_freq
    else:
        if positions.shape[-1] != 3:
            raise ValueError(f"M-RoPE reads three coordinates per position, got {positions.shape[-1]}")
        indices = jnp.arange(inv_freq.shape[-1])
        axes = jnp.zeros(indices.shape, jnp.int32)
        for axis in (1, 2):
            axes = jnp.where((indices % 3 == axis) & (indices < section[axis] * 3), axis, axes)
        selected = jnp.take_along_axis(positions, axes[None, None, :], axis=-1)
        angles = selected.astype(inv_freq.dtype) * inv_freq
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    if isinstance(rope_scaling, LongRopeScaling):
        cos, sin = cos * rope_scaling.amplitude, sin * rope_scaling.amplitude
    elif isinstance(rope_scaling, YarnScaling):
        factor = yarn_attention_factor(rope_scaling)
        cos, sin = cos * factor, sin * factor
    return cos, sin


def axis_tables[P: (np.ndarray, jax.Array)](positions: P, axes: Sequence[int], theta: float, *,
                                            dtype: DTypeLike, stored: DTypeLike | None = None,
                                            interleaved: bool = False) -> tuple[P, P]:
    """cos and sin of the rotary angles of ids on several axes: `[..., sum(axes) // 2]`.

    `positions` is `[..., len(axes)]`. Axis i turns its id at
    `inverse_frequencies(theta, axes[i])`, `axes[i] // 2` pairs, and the axes'
    angles concatenate in order: Flux's `EmbedND`, Wan's three-axis rope and
    the vision towers' patch grids; `interleaved` takes them in turn instead,
    each axis's k-th angle beside the others' k-th, over axes of one width
    (MoonViT's `Rope2DPosEmbRepeated`: a column's angle, then a
    row's). The angles are computed in `dtype`. NumPy
    ids compute on the host, where `dtype` may be float64, as
    `FluxPosEmbed` computes its static grid; JAX ids compute on the device.

    `stored` is the dtype a source keeps its angles and tables in: the
    angles round to it before their cosine and sine, and those round to it
    after, as Z-Image's `precompute_freqs_cis` stores the float32 angles of
    float64 products and takes their float32 cosine and sine.
    """
    angles = [positions[..., axis, None].astype(dtype) * inverse_frequencies(theta, dim, dtype=dtype)
              for axis, dim in enumerate(axes)]
    if interleaved and len(set(axes)) > 1:
        raise ValueError(f"interleaved axes take their angles in turn, so they are one width, not {axes}")
    if stored is not None:
        angles = [angle.astype(stored).astype(dtype) for angle in angles]
    table = dtype if stored is None else stored
    if isinstance(positions, np.ndarray):
        joined = (np.stack(angles, axis=-1).reshape(*angles[0].shape[:-1], -1) if interleaved
                  else np.concatenate(angles, axis=-1))
        return np.cos(joined).astype(table), np.sin(joined).astype(table)
    joined = (jnp.stack(angles, axis=-1).reshape(*angles[0].shape[:-1], -1) if interleaved
              else jnp.concatenate(angles, axis=-1))
    return jnp.cos(joined).astype(table), jnp.sin(joined).astype(table)


def rotate(x, cos, sin, *, pairs: Literal['half', 'adjacent'] = 'half',
           span: Literal['leading', 'trailing'] = 'leading', scale: float | None = None,
           kernel: bool = False):
    """Rotate the channel pairs of `[B, S, H, D]` heads or `[B, S, D]` rows.

    `cos` and `sin` hold one angle a pair, `[S, P]` for one sequence or
    `[B, S, P]` when each row has its own positions (a packed batch, an
    image's grid). The `2 * P` rotated channels lead the last axis or, with
    `span='trailing'`, end it (DeepSeek V4's nope-then-rope heads), and the
    rest pass through: the sliced partial rotary of
    `rotary_freqs(partial_rotary_type='default')`. 'half' pairs channel i
    with i + P, the rotate-half convention of the HF decoders. 'adjacent'
    pairs 2i with 2i + 1, the complex numbers of Flux, Llama 4's vision and
    DeepSeek V4, and each pair lands back in place, so a rotation by `-sin`
    undoes it. The arithmetic runs in at least fp32 and rounds once to x's
    dtype; `scale` multiplies the whole of x inside it, so a query's
    attention scale narrows once, with the product.

    Each rotated channel is a sum of two products (`_turned`), each step
    rounded on its own where a CPU traces it (`precision.rounding_alone`), so
    two programs rotating the same channels round them alike however
    XLA:CPU fuses them (0.12.2.post9 contracted the sum into a fused
    multiply-add in one program and not in another). `kernel` states a
    kernel's body (a template prologue's tile, a hook): its portable
    arithmetic as written.

    The halves rotate as `x1 cos - x2 sin` and `x2 cos + x1 sin`, which is
    `x cos + rotate_half(x) sin` without the rotated copy. On a TPU v6e the
    copy's slice-and-negate ran as separate passes: without it Qwen3-0.6B's
    training step at 8 x 1024 took 140.6 against 145.6 ms, and Qwen3-1.7B's
    at 4 x 1024 150.0 against 153.8 (docs/performance.md).
    """
    if x.ndim == 4:
        cos, sin = cos[..., None, :], sin[..., None, :]
    wide = x.astype(at_least_fp32(x.dtype))
    count = cos.shape[-1]
    start = 0 if span == 'leading' else wide.shape[-1] - 2 * count
    lead, tail = wide[..., :start], wide[..., start + 2 * count:]
    if pairs == 'half':
        first, second = wide[..., start:start + count], wide[..., start + count:start + 2 * count]
        rotated = list(_turned(first, second, cos, sin, kernel=kernel))
    else:
        turned = wide[..., start:start + 2 * count]
        split = turned.reshape(*turned.shape[:-1], count, 2)
        rotated = [jnp.stack(_turned(split[..., 0], split[..., 1], cos, sin, kernel=kernel),
                             axis=-1).reshape(turned.shape)]
    out = jnp.concatenate([part for part in (lead, *rotated, tail) if part.shape[-1]], axis=-1)
    return (out if scale is None else out * scale).astype(x.dtype)


def _turned(first, second, cos, sin, *, kernel: bool) -> tuple[jax.Array, jax.Array]:
    """A pair's halves turned: `first cos - second sin` and `second cos + first sin` (`rotate`), the cosine's
    products formed before the sine is read, so a kernel's prologue holds fewer tiles at once.
    Outside a kernel's body (`kernel`) each product and
    sum rounds on its own where a CPU traces it (`precision.rounding_alone`): no fusion contracts a product
    into its sum, so every program rotating the same channels rounds them alike."""
    def written():
        first_cos, second_cos = first * cos, second * cos
        return first_cos - second * sin, second_cos + first * sin

    if kernel:
        return written()
    with rounding_alone():
        return written()


def rotation_prologue(cos: jax.Array, sin: jax.Array, width: int, tokens: int, *,
                      norm: "RowNorm | None" = None, weight: jax.Array | None = None,
                      span: Literal['leading', 'trailing'] = 'leading', scale: float | None = None,
                      after: float | None = None):
    """An attention call's query or key prologue (`dew.nn.attention.scaled_dot_product_attention`'s
    `query_prologue`, `key_prologue`: a call's query and key prologues) of heads `width` wide:
    each row normed by `norm` (`dew.nn.norms.RowNorm`, `weight` its stored weight `[width]` beside it, a
    `Kind.WIDTH` side) where given, then rotated as `rotate` rotates it (its halves, its `span`, `scale`
    inside the rotation), then times `after` in the operand's dtype where given (a latent attention's
    YaRN scale on its rotated query), at the angles `cos` and `sin` (`[S, P]` or `[B, S, P]`, one a pair,
    a sequence of one broadcast over the call's `tokens`), its sides `[B or 1, tokens, 1, P]` (`Kind.OUTPUT`,
    the angles at their own `P` columns, which a kernel holds beside its row tile, not padded to the head's
    width; a row's every head reading its own row's). Plain jnp, so a kernel taking it where it loads its
    operand runs it as written and JAX differentiates it."""
    from .kernels.templates.hooks import Hook, Kind, Side

    count = cos.shape[-1]

    def side(table: jax.Array) -> Side:
        rows = table if table.ndim == 3 else table[None]
        return Side(jnp.broadcast_to(rows, (rows.shape[0], tokens, count))[:, :, None, :], Kind.OUTPUT)

    weights = () if norm is None or weight is None else (Side(weight[None, :], Kind.WIDTH),)
    return Hook(_RotatedRows(norm, bool(weights), count, span, scale, after),
                (*weights, side(cos), side(sin)))


@dataclasses.dataclass(frozen=True)
class _RotatedRows(FieldHook):
    """`rotation_prologue`'s function, equal where its arithmetic is one, so a call's hooks compare equal: a
    row tile `[rows, D]` normed (its weight the first side where `weighted`), then rotated at the `count`
    angles its last two sides lead with, then times `after`; `whole` the same over the whole operand
    `[B, T, H, D]` as the model's eager program computes it (its norm module's own call, `RowNorm.whole`, and
    `rotate` over the heads), which a call taking its prologues before it runs."""

    norm: "RowNorm | None"
    weighted: bool
    count: int
    span: Literal['leading', 'trailing']
    scale: float | None
    after: float | None

    def __call__(self, tile, positions, *sides):
        del positions
        *weight, cos, sin = sides
        normed = tile if self.norm is None else self.norm(tile, *weight)
        return self._rotated(normed, cos[..., :self.count], sin[..., :self.count], kernel=True)

    def whole(self, operand, *sides):
        *weight, cos, sin = sides
        # Its weight `[D]` as its module stores it (the side `[1, D]` it handed the kernels).
        normed = operand if self.norm is None else self.norm.whole(operand, *(row[0] for row in weight))
        # Its angles `[B or 1, T, 1, P]` as `rotate` reads a row's: `[B or 1, T, P]`.
        return self._rotated(normed, cos[:, :, 0, :self.count], sin[:, :, 0, :self.count])

    def _rotated(self, x, cos, sin, *, kernel: bool = False):
        turned = rotate(x, cos, sin, span=self.span, scale=self.scale, kernel=kernel)
        return turned if self.after is None else turned * self.after


@dataclasses.dataclass(frozen=True)
class RotaryPullback:
    """Linear inverse-rotary and scale pullback extracted from a `_RotatedRows` prologue hook
    (`rotary_pullback`) for fusion into an attention backward store."""

    pairs: int
    span: Literal['leading', 'trailing']
    scale: float
    cos: jax.Array
    sin: jax.Array


def rotary_pullback(hook: "Hook", *, angles_live: bool = False) -> RotaryPullback | None:
    """Return the linear rotary+scale pullback for `hook` when it is a `_RotatedRows` hook whose angle
    tables are not differentiated (`not angles_live`), else None."""
    fn = hook.fn
    if angles_live or not isinstance(fn, _RotatedRows) or fn.count <= 0 or len(hook.sides) < 2:
        return None
    cos, sin = hook.sides[-2].value, hook.sides[-1].value
    if (cos.ndim != 4 or sin.shape != cos.shape or cos.shape[2] != 1 or cos.shape[3] != fn.count):
        return None
    scale = (1.0 if fn.scale is None else float(fn.scale)) * (1.0 if fn.after is None else float(fn.after))
    return RotaryPullback(fn.count, fn.span, scale, cos, sin)


class RimePrologued(NamedTuple):
    """A call's operands and prologues as Rime's launch takes them (`rime_prologues`): its queries and keys,
    each prologue step the launch computes none of applied before it; the queries' `composites.Prologue`
    (None where the launch computes no step of theirs), the keys' angles and their pairing and span (the
    launch rotates the keys at them), the factor the prologues' scales multiply the logits by, and whether
    the keys reach the launch as given, rotated alone (`keys_as_given`)."""

    query: jax.Array
    key: jax.Array
    prologue: "composites.Prologue | None"
    key_angles: tuple[jax.Array, jax.Array] | None
    key_rope: tuple[str, str]
    factor: float
    keys_as_given: bool


def rime_prologues(query_hook: "Hook", key_hook: "Hook", query: jax.Array, key: jax.Array) -> RimePrologued:
    """A call's query and key prologues as Rime's launch takes them (`attention_rime.attend`). A hook of
    `rotation_prologue`'s runs in the launch: the queries' norm (its weight, ones for a norm of none, Gemma's
    offset added to it, its epsilon) and angles as their `composites.Prologue`, the keys normed as their
    model norms them before it and rotated at their angles as it is launched, the prologues' scales the
    logits'. A queries' norm the launch's arithmetic does not compute, one weighing rows its cast rounded
    (`RowNorm.scale_after_cast` in a narrower dtype than fp32), runs before it as the model's eager program
    runs it (`RowNorm.whole`), its rotation still the launch's; a site of no hook (`NO_HOOK`) is its operand
    as given, and a hook of another function runs before the launch (`hooks.prologued`)."""
    from dew._rime import composites

    from .kernels.templates.hooks import prologued

    def weight(fn: _RotatedRows, hook: "Hook") -> jax.Array | None:
        return hook.sides[0].value[0] if fn.norm is not None and fn.weighted else None

    def angles(fn: _RotatedRows, hook: "Hook") -> tuple[jax.Array, jax.Array] | None:
        if fn.count <= 0:
            return None
        return tuple(side.value[:, :, 0, :fn.count].astype(jnp.float32) for side in hook.sides[-2:])

    def rotated(hook: "Hook") -> _RotatedRows | None:
        return hook.fn if isinstance(hook.fn, _RotatedRows) else None

    query_fn, key_fn = rotated(query_hook), rotated(key_hook)
    if query_fn is None:
        query = prologued(query, query_hook.fn, query_hook.sides)
    if key_fn is None:
        key = prologued(key, key_hook.fn, key_hook.sides)
    prologue = None
    if query_fn is not None:
        stated, norm, row_norm = weight(query_fn, query_hook), None, query_fn.norm
        if row_norm is not None and _rounds_before_weight(row_norm, query_fn.weighted, query.dtype):
            query = row_norm.whole(query, stated)
        elif row_norm is not None:
            norm = jnp.ones((query.shape[-1],), jnp.float32) if stated is None else stated.astype(jnp.float32)
            norm = norm + 1.0 if row_norm.scale_offset else norm
        if norm is not None or query_fn.count > 0:
            prologue = composites.Prologue(norm, 1e-6 if row_norm is None else row_norm.epsilon,
                                           angles(query_fn, query_hook), "half", query_fn.span)
    key_angles, key_rope = None, ("half", "leading")
    if key_fn is not None:
        if key_fn.norm is not None:
            key = key_fn.norm.whole(key, weight(key_fn, key_hook))
        key_angles, key_rope = angles(key_fn, key_hook), ("half", key_fn.span)
    factor = math.prod(each for fn in (query_fn, key_fn) if fn is not None
                       for each in (fn.scale, fn.after) if each is not None)
    as_given = key_hook.fn is None or (key_fn is not None and key_fn.norm is None)
    return RimePrologued(query, key, prologue, key_angles, key_rope, factor, as_given)


def _rounds_before_weight(norm: "RowNorm", weighted: bool, dtype) -> bool:
    """Whether `norm`, `weighted`, rounds rows of `dtype` it normed to a dtype narrower than fp32 before
    weighing them (`RowNorm.scale_after_cast`), a cast Rime's prologue, which weighs them in fp32 and rounds
    once after its rotation (`composites.Prologue.applied`), does not take."""
    return weighted and norm.scale_after_cast and jnp.dtype(norm.dtype or dtype).itemsize < 4


def yarn_inv_freq(head_dim: int, theta: float, yarn: YarnScaling, *,
                  dtype: DTypeLike) -> np.ndarray:
    """YaRN inverse frequencies over the rope width, `[head_dim // 2]`, in `dtype`.

    Mirrors `modeling_rope_utils._compute_yarn_parameters` with `dim` at
    `head_dim`, the rotated width: a whole head's, as DeepSeek's configs point
    `head_dim` at the rope slice, or a partial rotary's `head_dim *
    partial_rotary_factor`. Low dims interpolate towards `1 / (factor * pos_freqs)`,
    high dims keep extrapolating, and the linear ramp between the correction
    bounds blends them.
    """
    dim = head_dim
    pairs = dim // 2
    pos_freqs = _base_powers(theta, np.arange(0, dim, 2, dtype=dtype) / dim)
    inv_extrapolation = 1.0 / pos_freqs
    inv_interpolation = 1.0 / (yarn.factor * pos_freqs)

    def correction_dim(rotations: float) -> float:
        """The dimension seeing `rotations` turns over the original context."""
        return (dim * math.log(yarn.original_max_position_embeddings
                               / (rotations * 2 * math.pi))
                / (2 * math.log(theta)))

    low = correction_dim(yarn.beta_fast)
    high = correction_dim(yarn.beta_slow)
    if yarn.truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    span = high - low
    if span == 0:
        # The reference nudges a degenerate bound to keep the division finite.
        span = 0.001
    ramp = np.clip((np.arange(pairs, dtype=dtype) - low) / span, 0, 1)
    return (inv_interpolation * ramp + inv_extrapolation * (1 - ramp)).astype(dtype)

def yarn_mscale(scale: float, weight: float) -> float:
    """YaRN's attention magnitude at a context `scale` under `weight` (`get_mscale`): `0.1 weight ln(scale)
    + 1`, 1 at no extension."""
    return 1.0 if scale <= 1 else 0.1 * weight * math.log(scale) + 1.0


def yarn_attention_factor(yarn: YarnScaling) -> float:
    """The cos/sin multiplier of `_compute_yarn_parameters`.

    Both released configs set mscale and mscale_all_dim to 1.0, so this is
    1.0 for them; a config that sets them apart rotates at a different
    amplitude.
    """
    if yarn.attention_factor is not None:
        return float(yarn.attention_factor)
    if yarn.mscale and yarn.mscale_all_dim:
        return float(yarn_mscale(yarn.factor, yarn.mscale) / yarn_mscale(yarn.factor, yarn.mscale_all_dim))
    return float(yarn_mscale(yarn.factor, 1.0))


def yarn_query_scale(yarn: YarnScaling) -> float:
    """The attention-scale multiplier of `yarn_apply_mscale`, squared.

    The reference folds this into the softmax scale, while dew's kernels
    scale by `1 / sqrt(head_dim)` themselves, so the query carries the
    ratio, the same way `attention_scale` does on the standard mixer. For
    the released configs this is `(0.1 * ln(40) + 1) ** 2`.
    """
    if not yarn.mscale_all_dim:
        return 1.0
    mscale = yarn_mscale(yarn.factor, yarn.mscale_all_dim)
    return mscale * mscale


def axis_halves(x, axes: Sequence[int]):
    """`x` with each axis's channels split in halves and gathered: every
    axis's first half, then every axis's second half. Gemma 4's vision rope
    turns each axis's channels in halves of their own
    (`apply_multidimensional_rope`); moved so, a query and key turn with
    `rotate`'s 'half' pairs over angles laid out by `axis_tables`, and their
    dot product is the reference's. Channels past the axes stay last."""
    starts = np.cumsum((0, *axes))
    spans = list(zip(starts[:-1], axes, strict=True))
    firsts = [x[..., start:start + width // 2] for start, width in spans]
    seconds = [x[..., start + width // 2:start + width] for start, width in spans]
    return jnp.concatenate([*firsts, *seconds, x[..., starts[-1]:]], axis=-1)


def deinterleaved(x):
    """`x`'s even channels, then its odd ones: the half layout
    `modeling_deepseek_v3.apply_rotary_pos_emb_interleave` moves adjacent
    pairs into before it rotates them, and leaves them in. A query and key
    in that layout rotate with `rotate`'s 'half' pairs, and their dot product
    keeps the complex structure."""
    return jnp.concatenate([x[..., 0::2], x[..., 1::2]], axis=-1)
