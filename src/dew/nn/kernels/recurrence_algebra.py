"""The recurrences' algebra (docs/design/kernel-templates.md §3): the chunked form of the update as named,
pure functions on a chunk's tiles, which the ports' and the portable math's walks call and none rewrites. A
token updates and reads, per head over a state `S` `[Dk, Dv]`,

    S' = (I - delta beta k k^T) Gamma S + iota k v^T,    o = S'^T q

(`recurrence.update` is its one-token form). The portable route is the same forms derived from that update
(`dew.algebra.scan`, run by the plain-JAX mainloop, `recurrence_mainloop.xla_mainloop`), which issue their
products through `portable` and read a chunk's memory through `remembered`. Across a sequence's shards,
`compose(first, second)` joins two spans' transitions `S -> T S + W` (`Span`) associatively, and
`entering(span, axis)` gives the memory each shard of a sequence enters its span with, their exclusive prefix
across the mesh axis. Packed documents restart the decays at each document's first position (varlen).

The algebra declares its products and issues none (the design's layering): every product goes through the
caller's `issue(name, left, right)`, the mainloop's, by its name, which its launch's issuer dispatches to the
buffers it stages that product's operands in; the portable math's issuer is XLA's (`portable`), a kernel's its
own dot."""

import functools
import inspect
import itertools
import math
import operator
from collections.abc import Callable
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from dew._devices import on_cuda
from dew.nn import derivatives
from dew.nn.float_bits import TWO_FACTOR_REACH, exact_power2
from dew.nn.kernels import generation
from dew.nn.kernels.generation import linear_map
from dew.nn.kernels.options import program
from dew.nn.kernels.templates.product import Exact, Support, Transposed
from dew.nn.precision import (
    EXACT_FLOAT32,
    accurate_exp,
    at_least_fp32,
    biased,
    compensated_add,
    compensated_sum,
    exact_float32,
    float32_einsum,
    float64_summed,
    power2,
    renormalized_add,
    rounding_alone,
    softplus,
    two_product,
    two_sum,
    uncontracted,
)
from dew.nn.precision_values import effective_precision
from dew.nn.sharding import unbroadcast

Issue = Callable[[str, "Operand", "Operand"], jax.Array]
"""A mainloop's product: `issue(name, left, right)` is `left @ right` over the last two axes, in the
mainloop's own dot, `name` the product its launch's issuer stages it as."""

def state_precision() -> jax.lax.PrecisionLike:
    """The precision the portable math's products take, read at the call (`precision.exact_float32`) and
    resolved (`precision_values.effective_precision`): under the run's fast forms at the default precision
    HIGH, TF32 on a GPU, whose reads of the recurrent state round it to 10 bits where fla's chunk kernels
    round it to bf16's 8 before every product that reads it; under the accurate forms IEEE float32; under a
    configured precision above the default the configured one (the test lane's 'highest', where the template's
    forms are held to it), so a form derived at one (`dew.algebra.scan._derived_form`) is never another's. A
    `Precision`, not a dot algorithm derived for it (`dew.nn.kernels.dot_precisions.product_precision`): XLA
    routes a dot to an emitter by its shape, and its CPU's elemental emitter takes no named algorithm (row
    5473)."""
    return effective_precision(exact_float32(None))


def exp2(x) -> jax.Array:
    """`2^x` of a decay's exponent to fp32's rounding on the device the program runs for
    (`precision.accurate_exp`): its backend's own where that is so (a GPU's, a CPU's), else Dew's polynomial
    on the vector unit (a TPU core's, whose own exp2 held the template's accurate forms far past the fp32
    recurrence's distance from float64), the one exp2 of every exact decay form here (`plain_decay`, the fast
    forms', takes the device's own)."""
    return accurate_exp(x, base2=True)


EXACT_ON_GPU = frozenset({"readout_memory", "readout_local", "merge"})
"""The portable math's products a GPU takes at IEEE float32 (`portable`), those fla's forward kernels take
exactly: its readouts (`dew.algebra.carry.EMIT_ROLES`, the memory a chunk entered read through its decayed
queries and its corrected values through its scores), fla's output kernel's at its `ieee` (`fla_gdn`'s
chunk_fwd_o); and its inverse's merges (`doubled`), whose levels within a 16-row block fla's solve takes as
fp32 forward substitution. Their gradients' products (`remembered`'s transposes) take the run's, as fla's
backward kernels take theirs."""


def portable(name: str, left, right):
    """XLA's product, the portable math's issuer: `left @ right` at `state_precision`, a CPU's float32
    products summed in float64 and rounded once in every process (`float64_summed`); the portable math takes
    its operands in at least float32 (`recurrence_mainloop.xla_mainloop`), a `Transposed` one transposed.
    Summed in XLA:CPU's float32 order, its state and readout contractions put the delta rule's final memory
    under aligned keys past check 1's bound from the token recurrence's error on an AVX2 CPU, where no
    blocked or tree order of float32 sums held it (row 15976). Every accelerator takes the one product. A
    GPU takes the products `name`d in `EXACT_ON_GPU` at IEEE float32, where fla's kernels take TF32 for the
    rest: through the run's TF32, the readouts and the inverse's merges put the delta rule's gradient under
    aligned keys past fla's port's distance from float64 on an H100, whose XLA takes the run's TF32 exactly
    where cuBLAS had given these narrow products fp32 (row 20312)."""
    left, right = (jnp.swapaxes(x.value, -1, -2) if isinstance(x, Transposed) else
                   x.value if isinstance(x, Exact) else x for x in (left, right))

    def product(left, right):
        return float64_summed(functools.partial(jnp.matmul, precision=state_precision()), left, right)

    if name not in EXACT_ON_GPU:
        return product(left, right)

    def ieee(left, right):
        # The exact boundary fla's forward kernels take (`EXACT_ON_GPU`), the bar the portable math holds.
        return jnp.matmul(left, right, precision=EXACT_FLOAT32)

    return jax.lax.platform_dependent(left, right, **on_cuda(ieee), rocm=ieee, default=product)


def portable_einsum(subscripts: str, *operands):
    """`portable`'s product written as an einsum (`float32_einsum`) at `state_precision`: the portable math's
    contractions that carry or read the recurrent state (the derived scan's pairs, a selective scan's read, a
    sharded span's entering memory) where no `left @ right` states them."""
    return float32_einsum(subscripts, *operands, precision=state_precision())


def suffix_sums(x: jax.Array) -> jax.Array:
    """Each position's sum over its chunk's positions at and after it, along `x`'s second-last axis (a chunk's
    tokens), in at least float32 (a float64 truth's own): a reversed cumulative sum, a term no position's sum
    takes meeting no arithmetic of it, where a product with the chunk's upper triangle of ones multiplied it
    by zero, a nonfinite one NaN in every sum (a turned gradient's entering-memory term of 2^126 times its
    cotangent, `recurrence_turned`). Kimi delta attention's decay gradient's sums run in its own
    pairs' launch (`own_pairs._suffix_summed`)."""
    x = _wide(x)
    return jnp.flip(jnp.cumsum(jnp.flip(x, -2), axis=-2), -2)


def sums_before(x: jax.Array) -> jax.Array:
    """Each position's sum over its chunk's positions before it, along `x`'s second-last axis, in at least
    float32 (`suffix_sums`' exclusive prefix twin): a cumulative sum shifted a position, each
    sum of the earlier terms alone, a later term meeting none of its arithmetic, where an inclusive sum less
    its own term lost a small sum beside a large term to its rounding (a chunk's last writer's whole weight
    beside its earlier ones' exp(-30) each, Mamba-3's turns' gradient's worst row 3.75 from float64 over its
    size)."""
    summed = jnp.cumsum(_wide(x), axis=-2)
    return jnp.concatenate([jnp.zeros_like(summed[..., :1, :]), summed[..., :-1, :]], axis=-2)


def _wide(x: jax.Array) -> jax.Array:
    """`x` in at least float32, a float64 truth's own."""
    return x.astype(at_least_fp32(x.dtype))


LOG2_E = math.log2(math.e)
"""log2(e) to double precision, the prefix's base-2 scale (fla's RCP_LN2 is 1.93e-8 short of it)."""


@program
def prefix(g):
    """The decay's prefix within each chunk, compensated, in base 2: `g` `[..., C, H]` (natural log) to `(hi,
    lo)`, each token's `g log2(e)` an exact pair (its product with log2(e)'s fp32 rounding error-free,
    `precision.two_product`, plus its product with the rounding's remainder) summed compensated
    (`precision.renormalized_add` over the terms fenced once), so a difference of two positions is as precise
    as its own range. One variadic reduce-window over each position's chunk so far, which XLA fuses into the
    launches' layout of the pair, where an associative scan's log-depth levels are XLA launches of their own,
    the pair as precise either way. One program JAX traces once for `g`'s type, not its exact sums traced
    afresh at each layer's forward, kept forward and gradient (row 3142)."""
    scale = np.float32(LOG2_E)
    scaled, error = two_product(g, jnp.full_like(g, scale), bit_split=True)
    error = error + g * float(np.float32(LOG2_E - float(scale)))
    axis, size = g.ndim - 2, g.shape[g.ndim - 2]
    window = tuple(size if dim == axis else 1 for dim in range(g.ndim))
    padding = tuple((size - 1, 0) if dim == axis else (0, 0) for dim in range(g.ndim))
    zero = jnp.zeros((), g.dtype)
    # As the one compensated pair reduction sums (`precision.summed_pairs`): each term's hi read as one value
    # where it is made (`uncontracted`), the window's additions marked to round alone, and the pairs combined
    # by `renormalized_add`, where a combine fencing its operands at every step (`compensated_add`) was a
    # second way of the same sum (row 10722).
    with rounding_alone():
        (scaled,) = uncontracted(scaled)
        return jax.lax.reduce_window((scaled, error), (zero, zero), renormalized_add, window,
                                     (1,) * g.ndim, padding)


def raised(whole, part: jax.Array | float = 0.0):
    """`exp2(whole + part)` of a compensated base-2 exponent (`part` zero where it is one fp32: a decay a key
    dimension's rounded prefix, `intra._prefix`) to fp32's resolution at any size: its integer
    `n = floor(whole)` an exact power of two (`precision.power2`) and its
    fraction `(whole - n) + part`, near [0, 1), through exp2: the exponent rounded to one fp32 loses up to
    half its ulp at its size, which loses the decay gradient under decays near zero the token recurrence's
    precision, and exp2 of a whole exponent, which a CPU takes as `exp(x ln 2)`, rounds its product with ln 2
    the same way. Its power of two within `TWO_FACTOR_REACH` (`power2`'s two factors, both normal powers): the
    fraction's exp2 lies in [1, 2), so `n` past fp32's exponents gives zero or infinity at any reach, and two
    factors spill no launch where three do (ledger 2519), each set from `n` as a float (`power2`'s
    `integral`)."""
    n = _floor(whole)
    return power2(exp2(whole - n + part), n, reach=TWO_FACTOR_REACH, integral=True)


def _floor(x):
    """`floor(x)` of fp32 `x` from its truncation toward zero, the same value (a zero's sign aside): every
    fp32 of magnitude 2^23 or more is an integer, and infinities and NaNs are their own floor, so their
    truncation, whatever its conversion gives past an int32 or of a NaN, is never taken: the conversion's
    own clamps bound it, where a clip to 2^23 before it issues two more an element. Mosaic GPU lowers
    `jnp.floor` too (one cvt.rmi), but its register allocation differs from this form's and ptxas is not
    monotone between them: launches certified at this form spill at that one."""
    truncated = x.astype(jnp.int32).astype(x.dtype)
    floor = jnp.where(truncated > x, truncated - 1.0, truncated)
    return jnp.where(jnp.abs(x) < 2.0 ** 23, floor, x)


def decayed(rows: tuple, columns: tuple, *, plain: bool = False):
    """`exp2(rows - columns)` `[R, C]` of a decay a head's prefix at the tile's rows and columns, each its
    limbs' vectors (a compensated pair's `(hi, lo)`, a rounded call's one sum `(hi,)`,
    `fla_gdn.prefix_limbs`): where `plain` (the run's fast forms), each pair's one fp32
    exponent (`plain_decay`), fla's and mamba_ssm's `exp(g_s - g_t)`; else each side separated (`separated`,
    `between`): the tile takes the wholes' difference, exact, the fractions', and one exp2 scaled by a power
    of two."""
    if plain:
        return plain_decay(tuple(limb[:, None] for limb in rows), tuple(limb[None, :] for limb in columns))
    (row_whole, row_fraction), (column_whole, column_fraction) = separated(*rows), separated(*columns)
    return between((row_whole[:, None], row_fraction[:, None]),
                   (column_whole[None, :], column_fraction[None, :]))


def prefix_difference(later: tuple, earlier: tuple) -> tuple:
    """`later - earlier` of a decay's prefix at two positions (broadcasting), each its limbs (`(hi, lo)` a
    compensated pair's, `(hi,)` a decay a key dimension's rounded sum alone, `fla_gdn.prefix_limbs`), as a
    pair whose sum it is exactly: one limb's difference rounded and what the rounding dropped (`two_sum`), a
    pair's compensated (`compensated_add`), so no rounding of the difference reaches what it raises."""
    if len(later) == 1:
        (left,), (right,) = later, earlier
        return two_sum(left, -right)
    return compensated_add(later, tuple(-half for half in earlier))


PAIR_CEILING = 120.0
"""The largest power of two `between` scales by, where it holds: the pairs past a token (a decay's inverse,
which every caller masks) stay finite."""


def separated(hi, lo: jax.Array | float = 0.0):
    """A compensated base-2 exponent `(hi, lo)` as its whole part and fraction `(n, f)`: `n` the integer
    `floor(hi)` (`hi` itself past 2^23, where every fp32 is one), `f` what `hi` holds past it and `lo` (zero
    where the exponent is one fp32, a decay a key dimension's rounded prefix), the form whose differences are
    exact at any size (`between`). Once a call, where its prefix is cumulated."""
    whole = _floor(hi)
    return whole, (hi - whole) + lo


def between(later, earlier):
    """`exp2(later - earlier)` of two separated exponents (`separated`, broadcasting), to fp32's resolution:
    exp2 of the fractions' difference times the wholes' difference's exact power of two (`exact_power2`), zero
    where the wholes differ by -127 or less (its zero exponent bits; at -126 and -125 the product may lie
    among fp32's subnormals, which a GPU's fast math flushes) and the difference held at `PAIR_CEILING` above.
    A difference of the rounded sums loses the fraction's last bits at the exponent's size, and with them
    the decay gradient under decays near zero (ledger 2098). The fractions' difference stays within two, its
    exp2 within [1/4, 4), for exponents under 2^24, where a fraction's remainder `lo` is at most one: a
    chunk's prefix (its 64 tokens' at most 2^18 each), not truncated into the scale for any size, which
    costs every pair's decay time. Every pair's decay whose exponent may be either sign, the ports' of their
    separated prefix and the template's of its limbs under the accurate forms (`decayed`; the fast forms'
    `plain_decay`), and the ports' ranges; a decay whose exponent is at most zero is `decay`'s; the
    template's ranges (`range_decay`) and a decay from the prefix's start are `raised`'s."""
    (whole, fraction), (other, its_fraction) = later, earlier
    return exp2(fraction - its_fraction) * exact_power2(jnp.clip(whole - other, -127.0, PAIR_CEILING))


def decay(later, earlier, *, plain: bool = False):
    """`between` of a `later` exponent at most `earlier` (a decay, its exponent at most zero: a log decay at
    most zero a token, the chunked forms' contract), held below alone: no ceiling a decay never reaches. The
    intra walk's factored pairs and own bands and their gradients' (`key_block_pairs`, `key_diagonal_bands`,
    `key_decayed_pairs_back`, `key_diagonal_pairs_back`), where the exponent's two clips and a zero's select
    would issue on every pair. Where `plain`, each side its limbs (`decay_form`) and the decay their one fp32
    exponent (`plain_decay`), fla_kda's `exp2(g_i - g_j)`."""
    if plain:
        return plain_decay(later, earlier)
    (whole, fraction), (other, its_fraction) = later, earlier
    return exp2(fraction - its_fraction) * exact_power2(jnp.maximum(whole - other, -127.0))


def first_decays(dg, entered, d_entered, first, memory, takes, live, passed=None):
    """`dg` `[N, ...]`, a decay a key dimension's gradient summed back over each chunk (a token or a laid
    row a row), with each sequence's first token's taken from the memory its decay scales: the memory it
    enters (`entered` `[M, ..., Dv]`, its index `memory` among them) against that memory's gradient
    (`d_entered`), summed over the values, where the sequence takes a memory (`takes`), exactly zero where it
    enters none; a sequence's first token at row `first`, one with no tokens (not `live`) dropped. Summed
    back, that token's gradient is every term of its chunk, which cancel to fp32's residue where the memory
    is zero: rows of float64 zero further from it than fla's (row 5194), and nearer on a zero initial
    memory, as a float64 recurrence holds it exactly. fla_kda's port reads it so. Where `passed` (`dg`'s
    shape) is given, a token's value only where it holds: a clamped log decay's derivative zero
    (`fla_gdn.clamped`)."""
    shared = jnp.sum(entered.astype(jnp.float32) * d_entered, axis=-1).reshape(-1, *dg.shape[1:])
    taking = takes.reshape(-1, *(1,) * (dg.ndim - 1))
    value = jnp.where(taking, shared[memory], 0.0)
    index = jnp.where(live, first, dg.shape[0])
    if passed is not None:
        value = jnp.where(passed[jnp.minimum(index, dg.shape[0] - 1)], value, 0.0)
    return dg.at[index].set(value.astype(dg.dtype), mode="drop")


@derivatives.contracted("test_the_chunked_delta_rule_holds_every_order")
def remembered(decayed, entered, issue: Issue = portable, name: str = "memory"):
    """A chunk's tokens reading through their decays, `decayed @ entered` (the product `name`): the memory the
    chunk entered read through its decayed queries ('memory'), or its corrected values through its scores
    ('local'). Bilinear: a linear map of `entered` (its transpose `_remembered_transpose`) inside a linear map
    of `decayed` (its transpose `_remembered_left`), so its tangent is the two maps of their tangents and
    each operand's cotangent its own transpose's, at every order, the product `f"{name}_gradient"`. The
    gradient in `entered` sums the chunk's tokens from its last: `decayed` falls along the chunk with its
    decay, so the smallest terms add first, as the recurrence a token at a time adds them; summed from the
    first, the memory's and the values' gradients lose the token recurrence's precision
    (tests/test_recurrence_stability.py)."""
    gradient = f"{name}_gradient"

    def read(decayed, entered):
        return linear_map(lambda decayed, entered: issue(name, decayed, entered),
                          functools.partial(_remembered_transpose, issue=issue, name=gradient), decayed,
                          entered)

    return linear_map(lambda entered, decayed: read(decayed, entered),
                      functools.partial(_remembered_left, issue=issue, name=gradient, shape=decayed.shape),
                      entered, decayed)


def _remembered_transpose(decayed, cotangent, issue: Issue, name: str):
    """`decayed^T @ cotangent`, the chunk's tokens summed from its last."""
    return issue(name, jnp.swapaxes(jnp.flip(decayed, -2), -1, -2), jnp.flip(cotangent, -2))


LEFT_CHUNK = 8
"""The read width each piece of a readout's gradient in its decayed operand sums (`_remembered_left`)."""


def _remembered_left(entered, cotangent, issue: Issue, name: str, shape: tuple[int, ...]):
    """`cotangent @ entered^T`, the readout's gradient in its decayed operand: under the fast forms one
    product issued; under the accurate forms (`generation.exact_sums`) over the read width in pieces of
    LEFT_CHUNK, each piece's product issued and the pieces summed rounded once (`compensated_sum`), so its
    rounding is a piece's whatever order a backend's product sums in, not XLA:CPU's order over the whole
    width, which loses C's gradient under deep decays (row 4543). Summed back to the decayed operand's
    `shape` where `entered`'s batch axes broadcast it (`unbroadcast`)."""
    width = entered.shape[-1]
    piece = LEFT_CHUNK if generation.exact_sums() else width
    pieces = [issue(name, cotangent[..., start:start + piece],
                    jnp.swapaxes(entered[..., start:start + piece], -1, -2))
              for start in range(0, width, piece)]
    left = pieces[0] if len(pieces) == 1 else compensated_sum(jnp.stack(pieces), (0,))
    return left if left.shape == shape else unbroadcast(left, shape)


class Span(NamedTuple):
    """A span's affine map of the memory entering it, `S -> T S + W`: its `write` `W` `[..., Dk, Dv]` and its
    `transfer` `T`, a dense one `[..., Dk, Dk]` (the delta rule's, `transition`, or a rule's final memory from
    the identity, `recurrence_chunk.entering_memory`) or a head's decay as its log `[...]`, never expanded to
    a matrix: it scales the whole memory, which then may be laid either way round (Mamba-2's `[..., P,
    N]`)."""

    transfer: jax.Array
    write: jax.Array

    @property
    def dense(self) -> bool:
        return self.transfer.ndim == self.write.ndim

    def decayed(self, memory, issue: Issue = portable) -> jax.Array:
        """`T S`."""
        if self.dense:
            return issue("compose", self.transfer, memory)
        return jnp.exp(self.transfer)[..., None, None] * memory

    def applied(self, memory, issue: Issue = portable) -> jax.Array:
        """`T S + W`: the memory the span leaves from the memory `S` entering it."""
        return self.decayed(memory, issue) + self.write


def compose(first: Span, second: Span, issue: Issue = portable) -> Span:
    """Two spans' transitions as one (`Span`, each of the same form): `second` after `first` is `(T2 T1, T2 W1
    + W2)`, a decay's logs summed, associative, so a scan over spans may run as a tree."""
    first, second = Span(*first), Span(*second)
    transfer = (issue("compose", second.transfer, first.transfer) if second.dense
                else first.transfer + second.transfer)
    return Span(transfer, second.applied(first.write, issue))


def entering(span: Span, axis: str, initial=None) -> jax.Array:
    """The memory each shard of a sequence the mesh axis `axis` splits enters its `span` with, inside a
    `shard_map` that holds `axis` manual: the shards' spans before it composed (`compose`) and applied to
    `initial`, the memory the first shard enters (zero where None). A Kogge-Stone scan: shifts 1, 2, 4, ...
    for `ceil(log2 n)` rounds, one span a shard a round, each shard composing the one it is handed where a
    shard that far back exists, then one shift more to make the prefix exclusive; autodiff transposes each
    `ppermute`. A dense span's prefix composes its transfers too (`T2 T1`), where gathering every shard's
    summaries and applying them in turn (fla's context-parallel states) held n of them a shard."""
    shards, index = jax.lax.axis_size(axis), jax.lax.axis_index(axis)

    def shifted(value, shift: int):
        return jax.lax.ppermute(value, axis, [(r, r + shift) for r in range(shards - shift)])

    span, shift = Span(*span), 1
    while shift < shards:
        composed = compose(shifted(span, shift), span, portable)
        span = jax.tree.map(functools.partial(jnp.where, index >= shift), composed, span)
        shift *= 2
    before = shifted(span, 1)
    if initial is None:
        return jnp.where(index > 0, before.write, 0.0)
    return jnp.where(index > 0, before.applied(initial.astype(before.write.dtype), portable), initial)


# A chunk's tiles. The functions below are the same algebra on one chunk of one head, as a mainloop's
# program holds it: sub-chunks of SUB rows and column blocks, each operand a tile or a `Load`, which a
# GPU mainloop reads from memory where it is used and the portable mainloop slices. Every mainloop calls
# them as they are, so two mainloops at the same tiles compute the same values.

SUB = 16
"""Rows of a sub-chunk: the diagonal blocks the triangular inverse is built from, the reduction contract's,
not a tile's: fla's BC, whose substitution order the template's and the portable math's inverse take on every
GPU and every family, so check 1 pairs their numbers with the port's and the mainloops with each other (a
family's product rows set its tiles, not this: wgmma takes 64 rows, mma.sync 16)."""

class Staged(Protocol):
    """A tile staged once in shared memory (`key_block_pairs`' and `key_decayed_pairs_back`' `staged`), a
    block of whose rows a product reads at a time."""

    def rows(self, start, count: int) -> "Tile": ...


class Tile(Protocol):
    """A tile a mainloop holds in memory: an operand its products take as it is, transposed or read in
    another dtype, whose registers `value()` loads where the algebra needs them elementwise."""

    @property
    def shape(self) -> tuple: ...

    @property
    def T(self) -> "Tile": ...

    def astype(self, dtype) -> "Tile": ...

    def value(self) -> jax.Array: ...


Load = Callable[..., jax.Array] | Callable[..., Tile]
"""A tile read where it is used: `load(i, c)` sub-chunk `i`'s column block `c`, or `load(c)` a chunk's; the
backward's loads a `Tile`."""


Operand = jax.Array | Tile | Transposed | Exact
"""A product's operand (`Issue`'s): registers, a tile in memory, or registers taken transposed."""


def apart(rows, rows_lo, columns, columns_lo):
    """A compensated prefix's difference between positions, `rows - columns` `[R, C]` from each side's `(hi,
    lo)` halves (`recurrence.cumulated`, its 'compensated' form): the his' difference and the los', so the
    exponent is as precise as its own range."""
    return (rows[:, None] - columns[None, :]) + (rows_lo[:, None] - columns_lo[None, :])


def _lags(shape) -> jax.Array:
    """A tile's row index less its column index `[R, C]`, how far each column's token lags its row's (its
    column 0 the row index): the one int tile a mask comparing a row with its column holds (`lag > 0` strictly
    lower), where `tile_indices`'s two stay live."""
    rows, cols = tile_indices(shape)
    return rows - cols


def tile_indices(shape) -> tuple[jax.Array, jax.Array]:
    """A tile's row and column indices `[R, C]` each, two iotas, so a mainloop lays each as its tile (a vector
    broadcast both ways is one value Mosaic GPU's layout inference cannot lay twice)."""
    return jax.lax.broadcasted_iota(jnp.int32, shape, 0), jax.lax.broadcasted_iota(jnp.int32, shape, 1)


def tril_inverse(diagonal, index):
    """`(I + D)^-1` of a strictly lower square block `D`, row by row: forward substitution. `index` is the
    block's `arange` of rows, which the caller's other masks share."""
    sub = diagonal.shape[0]
    # The block's row and column numbers as tiles, no mask reshaped from a vector's (Mosaic TPU lays out no
    # reshape of a boolean).
    rows = jax.lax.broadcasted_iota(jnp.int32, (sub, sub), 0)
    columns = jax.lax.broadcasted_iota(jnp.int32, (sub, sub), 1)
    inverse = -diagonal
    for i in range(2, sub):
        row = jnp.sum(jnp.where(rows == i, -diagonal, 0.0), axis=0)
        row = jnp.where(index < i, row, 0.0)
        row = row + jnp.sum(row[:, None] * inverse, axis=0)
        inverse = jnp.where(rows == i, row[None, :], inverse)
    return inverse + (rows == columns)


def system(keys: Load, decay: Callable[[int, int], jax.Array], betas, count: int, columns: int,
           issue: Issue) -> dict:
    """The blocks `{(i, j): [SUB, SUB]}` for `j <= i` of one chunk's `A = tril(beta_s (k_s . k_t) exp2(g_s -
    g_t), -1)` over its `count` sub-chunks, a decay a head: `keys(i, c)` sub-chunk `i`'s key column block `c`
    of `columns`, `decay(i, j)` the pairs' decays from sub-chunk `j` to `i` and `betas` each sub-chunk's
    write gates, fp32. Every block of `k k^T` sums its column blocks' products ('intra'): fla's kkt (the
    GDN port's solve)."""

    def block(i, j):
        product = sum(issue("intra", keys(i, c), keys(j, c).T) for c in range(columns))
        pairs = decay(i, j)
        if i == j:
            pairs = jnp.where(_lags(pairs.shape) > 0, pairs, 0.0)
        return product * pairs * betas[i][:, None]

    return {(i, j): block(i, j) for i in range(count) for j in range(i + 1)}


def keyed(product, prefix: tuple, beta, laid: tuple, *, plain: bool = False):
    """One chunk's `A = tril(beta_s (k_s . k_t) exp2(g_s - g_t), -1)` `[C, C]`, a decay a head, from its keys'
    products `product` (`k k^T`), its prefix's limbs and write gates as a row's vectors (`prefix`, `beta`)
    and the limbs as a column's (`laid`), where a mainloop's layouts keep the two apart. The decays are the
    prefix's (`decayed`, a representation the template keeps; `plain`, its one fp32 exponent a pair); the
    tile's algebra over them is its declaration's derived forms (`derived_tile`, `pairs_of`)."""
    decays = decayed(prefix, laid, plain=plain)
    return derived_tile("pairs").mapped({"products": product, "decays": decays, "scales": beta})


def pairs_of(products, decays, scales):
    """A chunk's strictly lower pairs `tril(products decays scales_s, -1)` `[C, C]` (theme A's tile
    declaration of the delta rule's system, `derived_tile`): each pair's product times its decay, its row's
    token's scale (its write gate), zero on and above the diagonal."""
    return jnp.where(_lags(products.shape) > 0, products * decays * scales[:, None], 0.0)


def score_products(products, decays, kept, scales=None):
    """Apply decay, then a column's write gate, then the causal mask before storage."""
    weighted = products * decays
    if scales is not None:
        weighted = weighted * scales[None, :]
    return jnp.where(kept, weighted, 0.0)


def scores_of(products, decays, scales, apart: int = 0, behind: int = 0):
    """A chunk's own pairs' scores `tril(products decays scales_t)` `[R, C]` (theme A's tile declaration of
    the readout's scores, `derived_tile`): each pair's product times its decay and its column's token's scale
    (the keys' side's write gate, or 1), zero above the diagonal, the tile's rows `behind` rows past its
    columns' first (a block of a chunk's pairs: zero on the diagonal block, the whole
    tile kept below it); a readout `apart` from its group's writes (`chunk_scores`') keeps the pairs of later
    groups of `apart` tokens alone (`_later_groups`)."""
    kept = _later_groups(products.shape, apart) if apart else _lags(products.shape) + behind >= 0
    return score_products(products, decays, kept, scales)


def gated(word, strength):
    """One rounded product on arrays or a native kernel's emitted words."""
    return word * strength


def band_term(row, key, pair):
    """A row and key can have opposite exponents. Apply the decay to their product."""
    return gated(gated(row, key), pair)


TILES = {"pairs": pairs_of, "scores": scores_of, "key": gated, "band": band_term}
"""Pair and score tiles for scalar decays, gate and band tiles for per-key decays."""


def _later_groups(shape, group: int, *, columns_later: bool = False) -> jax.Array:
    """Whether each row of a tile `[R, C]` is in a later group of `group` consecutive tokens than its column
    (its column in a later one than its row where `columns_later`, the transposed tile's, formed as it is,
    no tile transposed): the pairs a readout apart from its token's own writes keeps
    (`recurrence.Hooks.reads` 'apart', a token's ranks `group` tokens, mamba_ssm's Mamba-3 MIMO `i // R > j
    // R`, `mamba3_mimo_fwd.py`; strictly lower at one). `group` a power of two (the template's, dividing
    its role's rows, `template.Mosaic.eligible`): each index's group its bits past the group's, shifted, no
    division."""
    shift = group.bit_length() - 1
    if group != 1 << shift:
        raise ValueError(f"a group of {group} tokens is no power of two")
    rows, cols = (index >> shift for index in tile_indices(shape))
    return cols > rows if columns_later else rows > cols


def tile_declaration(name: str, apart: int = 0, behind: int = 0):
    """The axes of a recurrence tile, shared by the mainloop and the algebra laws."""
    from dew.algebra import derive

    declared = TILES[name]
    if name in ("band", "key"):
        axes: dict[str, tuple[str, ...]] = dict.fromkeys(inspect.signature(declared).parameters,
                                                         ("rows", "columns"))
    else:
        axes = {"products": ("rows", "columns"), "decays": ("rows", "columns"),
                "scales": ("rows",) if name == "pairs" else ("columns",)}
    if apart:
        if "apart" not in inspect.signature(declared).parameters:
            raise ValueError(f"the {name} tile declares no readout apart from its group's writes")
        declared = functools.partial(declared, apart=apart)
    if behind:
        declared = functools.partial(declared, behind=behind)
    return derive.Reduction(declared, axes, walked="columns")


@functools.cache
def derived_tile(name: str, apart: int = 0, behind: int = 0):
    """Derive the map once. Each launch owns its compensated exponents and contraction order."""
    from dew.algebra import SATURATION, walks

    return walks.derive(tile_declaration(name, apart, behind), accurate=False, saturation=SATURATION)


Supported = Callable[[str, "Operand", "Operand", Support], jax.Array]
"""A product of a `Support`'s terms alone (`operands.Issuer.supported`): `doubled`'s merges, whose terms lie
in its blocks."""


def doubled_level(a, inverse, rows, cols, level, issue: Issue, *, supported: Supported | None = None):
    """Join the width-`s` blocks of `X_s` at `s = 2**level`: `X_2s = X_s + (M_s * (X_s A)) X_s`.

    `M_s` takes each odd block's rows over the preceding block's columns: `factor`'s `X2 A21 X1` there,
    zero elsewhere. The two `"merge"` products use the cached supports when `supported`: `X_s` block
    diagonal, `A` strictly lower, and joins inside their blocks.
    """
    row_block, col_block = rows >> level, cols >> level
    lower = ((row_block & 1) == 1) & (col_block == row_block - 1)
    if supported is None:
        return inverse + issue("merge", jnp.where(lower, issue("merge", inverse, a), 0.0), inverse)
    joining, joined = _merges_support(a.shape[-1], 1 << level)
    joins = jnp.where(lower, supported("merge", inverse, a, joining), 0.0)
    return inverse + supported("merge", joins, inverse, joined)


def doubled(a, issue: Issue, *, supported: Supported | None = None):
    """`factor`'s whole-tile inverse `(I - A)^-1` of a strictly lower `A`, starting at two-wide blocks and
    calling `doubled_level` until they span the tile. A mainloop stages `A` once. A Mosaic warpgroup's 64
    rows hold no block of their own; elementwise steps take 32 entries a thread, so the 16 steps of
    forward substitution within each 16-row block cost more than the three product levels that replace
    those steps. Each level uses `factor`'s same terms.
    """
    rows, cols = tile_indices(a.shape)
    inverse = jnp.where(rows == cols, 1.0, 0.0) + jnp.where((rows % 2 == 1) & (cols == rows - 1), a, 0.0)
    for level in range(1, (a.shape[-1] - 1).bit_length()):
        inverse = doubled_level(a, inverse, rows, cols, level, issue, supported=supported)
    return inverse


@functools.cache
def _merges_support(size: int, width: int) -> tuple[Support, Support]:
    """`doubled`'s two merges' supports at blocks of `width` (`Support`): the inverse `X_s` lower-triangular
    in its `width`-blocks, `A` strictly lower, the joins `M_s * (X_s A)` read in each odd block's rows over
    the block before's columns; then those joins against the inverse, every output read (the sum's). Formed
    once a size and width, so every trace and part of a merge reads one support and its tiles
    (`Support.tiles`)."""
    rows, cols = np.indices((size, size))
    held = (rows // width == cols // width) & (rows >= cols)
    joins = ((rows // width) % 2 == 1) & (cols // width == rows // width - 1)
    masks = (held, rows > cols, joins, np.ones((size, size), bool))
    for mask in masks:
        mask.setflags(write=False)
    held, lower, joins, every = masks
    return Support(held, lower, joins), Support(joins, held, every)


def solved(system, issue: Issue, *, supported: Supported | None = None):
    """`(I + A)^-1 - I` `[C, C]` of a chunk's strictly lower system `A`: `doubled`'s inverse of `-A`, its unit
    diagonal taken off after the last level, as `weighted` takes it (it adds the diagonal outside its
    product), its merges of their supports alone where `supported` (`doubled`'s)."""
    rows, cols = tile_indices(system.shape)
    return doubled(-system, issue, supported=supported) - jnp.where(rows == cols, 1.0, 0.0)


def inverted(blocks: dict, issue: Issue, *, neighbours_first: bool = False) -> dict:
    """`(I + A)^-1`'s blocks `{(i, j): [SUB, SUB]}` for `j <= i` from `A`'s strictly lower blocks `blocks`
    (the diagonal ones strictly lower themselves): forward substitution inverts each diagonal block
    (`tril_inverse`), and neighbouring inverses merge as `X_ij = -X_ii sum_m A_im X_mj` ('merge'), nearest the
    diagonal first: fla's solve (chunk_fwd.py's for the gated delta rule). With `neighbours_first`, a pair of
    neighbours merges as `-(X_ii A_ij) X_jj`, the product order fla's chunk_intra.py takes for Kimi delta
    attention."""
    count = max(i for i, _ in blocks) + 1
    index = jnp.arange(blocks[0, 0].shape[0])
    inverse = {(i, i): tril_inverse(blocks[i, i], index) for i in range(count)}
    for distance in range(1, count):
        for i in range(distance, count):
            j = i - distance
            if distance == 1 and neighbours_first:
                inverse[i, j] = -issue("merge", issue("merge", inverse[i, i], blocks[i, j]), inverse[j, j])
                continue
            inner = functools.reduce(jnp.add, (issue("merge", blocks[i, m], inverse[m, j])
                                               for m in range(j, i)))
            inverse[i, j] = -issue("merge", inverse[i, i], inner)
    return inverse


def weighted(name: str, lower, tile, beta, issue: Issue, decay=None):
    """`(I + L) (tile beta [decay])` of the inverse's strictly lower part `lower` (`L`, the inverse less its
    unit diagonal), the scaled operand rounded to `tile`'s dtype for the product and kept fp32 on the
    diagonal: 'apply_u' on the values, 'apply_w' on the keys under their decay `exp2(g)` (`[C, 1]` a head's,
    `[C, BK]` a key dimension's). The diagonal outside the product leaves it the off-diagonal terms alone,
    where a tensor core's truncating sum (mma.sync's) loses no more than their last bit. Without the delta
    rule (`lower` None) nothing is corrected and there is no product: the gated tile, fp32 (`apply`'s)."""
    scaled = write_gated(tile, beta) if decay is None else write_gated(tile, beta) * decay
    if lower is None:
        return scaled.astype(jnp.float32)
    return scaled.astype(jnp.float32) + issue(name, lower, scaled.astype(tile.dtype))


def corrected(values, weights: Load | None, state, dtype, issue: Issue, *, state_scale=None):
    """A chunk's corrected values `u - w S` `[C, BV]`, fp32: `values` its `u`, `weights(i)` its `w`'s key
    slice `i` of the memory's (`state`, fp32), each slice cast to `w`'s `dtype` for its product; without the
    delta rule (`weights` None) `u` itself. `state_scale`, where given, restores a power-of-two load scale."""
    if weights is None:
        return values.astype(jnp.float32)
    predicted = sum(issue("corrected", weights(i), part.astype(dtype)) for i, part in enumerate(state))
    if state_scale is not None:
        predicted = predicted * state_scale
    return values.astype(jnp.float32) - predicted

def advance(state, decay, write: Callable) -> list:
    """A chunk boundary and its adjoint each add one update to the decayed state slices."""
    return [part * decay[i] + write(i) for i, part in enumerate(state)]


def carried(state, keys: Load, values, decay, dtype, issue: Issue, last: tuple | None = None) -> list:
    """The memory leaving a chunk, slice by key slice: `state[i] decay[i] + keys(i)^T values` ('write'), the
    values cast to the keys' `dtype`; `decay[i]` scales each slice's rows `[K_i, 1]` or the whole. `last`,
    `(key_rows, value_row, row)`, takes the chunk's last real token's write, its row `row`, out of the
    product, its key slice `key_rows(i)` as a row's vector and its values `value_row` as a column's: the
    write that weighs most under steep decays, added on its own where a tensor core's truncating sum
    (mma.sync's) would lose its last bit."""
    values = values.astype(dtype)
    if last is None:
        return advance(state, decay, lambda i: issue("write", keys(i).T, values))
    key_rows, value_row, row = last
    rows, _ = tile_indices(values.shape)
    earlier = jnp.where(rows != row, values, jnp.zeros((), values.dtype))
    return advance(state, decay, lambda i: issue("write", keys(i).T, earlier)
                   + key_rows(i)[:, None] * value_row[None, :])


def plain_decay(later: tuple, earlier: tuple = ()):
    """`exp2(later - earlier)` of a decay's prefix at two positions (broadcasting), each its limbs (an
    absent one zero), their differences summed into one fp32 exponent: fla's and mamba_ssm's `exp(g_i -
    g_j)` of their chunks' one fp32 cumulative sum (the run's fast forms), to
    the exponent's fp32 rounding at a chunk's span of it,
    where `range_decay`'s, `between`'s and `raised`'s exact exponents serve the accurate forms. Its range is
    theirs where a caller's exponent is a decay's, at most zero: it flushes where they flush. A pair past
    its token (a tile's upper triangle) may overflow to infinity, which every caller selects away; a factor
    past one (a pair split at an anchor, `own_anchored`) keeps its guarded form. The device's own exp2, as
    the references' (fla's, mamba_ssm's, and the portable math's on a TPU core, whose own exp2 is no
    closer): the accurate forms' exponents alone take fp32's rounding (`exp2`), whose polynomial on a TPU
    core slowed the template's 16-bit SSD forward by more than a third. A GPU's exp2 in a Mosaic launch
    flushes a result below fp32's least normal to zero (`ex2.approx.ftz`, one instruction), as fla's
    kernels' exp2 does: kept subnormal, each decay took four more (a compare, a lift, a select and a
    multiply), a fifth of Kimi delta attention's weighted and output launches on an A100. A decay past fp32's
    normals is the accurate forms' to keep, their exact exponents' power of two (`raised`)."""
    differences = [high - low for high, low in itertools.zip_longest(later, earlier, fillvalue=0.0)]
    return jnp.exp2(functools.reduce(operator.add, differences))


def chunk_scores(queries: Load, keys: Load, columns: int, prefix: tuple, dtype, issue: Issue, *,
                 laid: tuple | None = None, column_scale=None, apart: int = 0, behind: int = 0,
                 plain: bool = False):
    """A chunk's own pairs' scores `[C, C]` under a decay a head, `tril((q k^T) exp2(g_s - g_t))`, the key
    column blocks `queries(c)` and `keys(c)` summed into fp32 ('scores'), in `dtype` for `chunk_output`'s
    'local', which every value block of the chunk takes. `prefix` is its prefix's limbs as a row's vectors
    (`fla_gdn.prefix_limbs`), `laid` the limbs as a column's where a mainloop's layouts keep them
    apart from a row's (`system`'s). The pairs' decays
    come before the products, their exponents' working tiles done before the products' sum is live.
    `column_scale` `[C]`, where given, scales each key token's column before the scores are rounded (the
    write gate on the keys' side, mamba_ssm's `CB exp(dA_i - dA_j) dt_j`, `_chunk_scan_fwd`). A readout
    `apart` from its token's own writes (`recurrence.Hooks.reads` 'apart', its token's ranks `apart`
    consecutive tokens) keeps the pairs of later tokens alone (`_later_groups`). A block of a chunk's pairs
    takes its rows' prefix and its columns' (`laid`), its rows `behind` rows past its
    columns' first (`scores_of`). `plain`, the pairs' decays `plain_decay`'s (`decayed`)."""
    laid = prefix if laid is None else laid
    decay = decayed(prefix, laid, plain=plain)
    scores = jnp.zeros((prefix[0].shape[0], laid[0].shape[0]), jnp.float32)
    for c in range(columns):
        scores += issue("scores", queries(c), keys(c).T)
    scales = jnp.ones((laid[0].shape[0],), jnp.float32) if column_scale is None else column_scale
    return scores_tile(scores, decay, scales, apart, behind).astype(dtype)


def scores_tile(products, decays, scales, apart: int = 0, behind: int = 0) -> jax.Array:
    """The scores tile's algebra over a chunk's products, their decays and the key columns' scales, its
    declaration's derived forms (`derived_tile("scores", apart)`, `scores_of`)."""
    return derived_tile("scores", apart, behind).mapped({"products": products, "decays": decays,
                                                        "scales": scales})


def chunk_output(queries: Load, entered: Load, columns: int, decays, local: Callable,
                 issue: Issue, *, memory_scale=None):
    """Read the entering state in key slices and decay the sum once, then add the local read.
    The caller owns the accumulator. A loop over local scores may accumulate in place,
    while a separately rounded product scales its own sum before joining the memory.
    """
    out = functools.reduce(operator.add, (issue("memory", queries(c), entered(c)) for c in range(columns)))
    if memory_scale is not None:
        decays = decays * memory_scale
    return local(out * decays[:, None])


def readout(memory, scores, values, scale, issue: Issue):
    """The scalar delta rule stores local scores in the values' dtype before the product."""
    return memory * scale + issue("local", scores, values) * scale


def _gated(tile, factor):
    """A per-key gate is its own transpose. Forward and reverse use the same map."""
    return derived_tile("key").mapped({"word": tile, "strength": factor})


def _band(row, key, pair):
    return derived_tile("band").mapped({"row": row, "key": key, "pair": pair})


def write_gated(tile: jax.Array, strengths: jax.Array) -> jax.Array:
    """A tile `[C, D]` each row scaled by its token's write strength (`strengths` `[C]`, the delta rule's
    beta): the keys and values the delta rule writes, as their products take them (fla's `k * beta` before
    its `k k^T`, `v * beta` before its `A v`), gated on the operand, which scaling after the product is not
    at finite precision (kernel-templates.md §3). `gated` its one word's rounding, a native kernel's too."""
    return gated(tile, strengths[:, None])


# The fast backward of a decay a head under the delta rule, fla's arithmetic on a chunk's tiles (the port's
# `dew.nn.kernels.fla_gdn` backward kernels): the transposes of the forward launches' products, each taken as
# a product of tiles a mainloop holds as they are or reads transposed, no register tile transposed. A
# decay's gradient leaves as its terms, the pairs `[C, C]` (each `(i, j)` a term through the prefix's range
# `(j, i]`) and each token's terms through the range from its chunk's start `[C]`, which `summed_pairs`
# and `summed_ranges` sum token by token.


def selective_step(pre, bias):
    """Mamba's step from its pre-activation `pre` (`dt_proj`'s product, in its own dtype) and its bias `[D]`
    (broadcast over `pre`'s leading axes): `softplus(pre + bias)`, `pre` widened to at least fp32 and the bias
    added there as a layer adds it (`precision.biased`: its gradient summed over every token in fp32, row
    14320), then Dew's one softplus, as mamba_ssm's kernels take `delta_bias` with `delta_softplus`. The one
    form of the step every path takes: the portable scan's and a sequence-sharded layer's before their scan,
    whose backward pulls the step's gradient back through this function's derivatives, the binder's
    (`precision.softplus`'s derived tangent, `biased`'s), not a slope of its own (row 15663); Rime's walk
    forms the same law in its launch (`rime.selective_scan`'s `biased`)."""
    wide = at_least_fp32(jnp.result_type(pre))
    return softplus(biased(pre.astype(wide), jnp.asarray(bias).astype(wide)))


def selective_decay(step, rate, kept=None):
    """Mamba's selective scan's decay of a state by a token, `exp(dt A)` of its `rate` `A`, zero at a
    document's first token (`kept` 0, where given): the one decay form of the scan's every path (Rime's
    walk's meaning, the portable scan), the token and adjoint functions' `a`
    (`selective_token`, `selective_adjoint`), which the scan's schedules take a token or a block of tokens at
    a time. The step multiplies the rate before the exponential reads it,
    so a rate past float32's range times a padded token's zero step is zero, not `0 * -inf` (row 8491: A = -3
    2^126 made `A log2(e)` -inf and a padded token's decay NaN), and a step past it times a small rate its
    decay (`dt = 3 2^126` with `A = -2^-126` is `exp(-3)`). Natural `exp`, not `exp2` of `dt A log2(e)`,
    whose rounded argument loses a decay the same at every token the recurrence's precision; a Mosaic GPU
    kernel
    compiled with approx_math lowers both to the hardware's `ex2.approx` of `x log2(e)` alike, and one without
    to libdevice's expf (`selective.Scan.approx_math`: a forked call's, row 14282)."""
    decay = jnp.exp(jnp.multiply(step, rate))
    return decay if kept is None else decay * kept


def _summed(terms) -> jax.Array:
    """`terms`' sum in their order."""
    return functools.reduce(jnp.add, terms)


def summed_pairs(pairs, issue: Issue = portable, columns: Callable[[jax.Array], jax.Array] | None = None, *,
                 before=None, diagonal: bool = True):
    """A chunk's per-token decays' gradient from the terms through ranges of its prefix, its pairs' part
    (beside `summed_ranges`): `pairs` `[R, C]` fp32, each `(i, j)` a term through `(j, i]` (strictly lower),
    each token summing only those whose range holds it, `sum_{j < t <= i} pairs`: each row's pairs before
    `t` a product with the strictly upper ones ('summed', an `Exact` triangle: no pair added and taken back),
    and each token's sum its column's (`columns`, a kernel's own reduction across its rows' warps, where
    given). A block of a chunk's rows' terms against a block of its columns takes each
    row's terms before the block's first column (`before` `[R]`, the earlier column blocks' row sums; none at
    the first), and keeps its rows at or past each column (`diagonal`) or every row (a block of rows past its
    columns')."""
    lag = _lags(pairs.shape)
    terms = issue("summed", pairs, Exact(jnp.where(lag < 0, 1.0, 0.0)))
    if before is not None:
        terms = terms + before[:, None]
    if diagonal:
        terms = jnp.where(lag >= 0, terms, 0.0)
    return jnp.sum(terms, axis=0) if columns is None else columns(terms)
