"""The recurrences' algebra (docs/design/kernel-templates.md §3): the chunked form of the update as named,
pure functions on a chunk's tiles, which the ports' and the portable math's walks call and none rewrites. A
token updates and reads, per head over a state `S` `[Dk, Dv]`,

    S' = (I - delta beta k k^T) Gamma S + iota k v^T,    o = S'^T q

(`recurrence.update` is its one-token form). The portable route is the same forms written from that update's
affine map (`recurrence_forms`, run by the plain-JAX mainloop, `recurrence_mainloop.xla_mainloop`), which
issue their products through `issued`. Across a sequence's shards,
`compose(first, second)` joins two spans' transitions `S -> T S + W` (`Span`) associatively, and
`entering(span, axis)` gives the memory each shard of a sequence enters its span with, their exclusive prefix
across the mesh axis. Packed documents restart the decays at each document's first position (varlen).

The algebra declares its products and issues none (the design's layering): every product goes through the
caller's `issue(name, left, right)`, the mainloop's, by its name, which its launch's issuer dispatches to the
buffers it stages that product's operands in; the portable math's issuer is XLA's (`portable`), a kernel's its
own dot."""

import functools
import itertools
import math
import operator
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew._devices import on_cuda
from dew.nn import derivatives
from dew.nn.float_bits import TWO_FACTOR_REACH, exact_power2
from dew.nn.kernels import generation
from dew.nn.kernels.generation import linear_map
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
    softplus,
    two_sum,
    widened,
)
from dew.nn.precision_values import effective_precision
from dew.nn.sharding import unbroadcast

Issue = Callable[[str, jax.Array, jax.Array], jax.Array]
"""A mainloop's product: `issue(name, left, right)` is `left @ right` over the last two axes, in the
mainloop's own dot, `name` the product its launch's issuer stages it as."""

def state_precision() -> jax.lax.PrecisionLike:
    """The precision the portable math's products take, read at the call (`precision.exact_float32`) and
    resolved (`precision_values.effective_precision`): under the run's fast forms at the default precision
    HIGH, TF32 on a GPU, whose reads of the recurrent state round it to 10 bits where fla's chunk kernels
    round it to bf16's 8 before every product that reads it; under the accurate forms IEEE float32; under a
    configured precision above the default the configured one (the test lane's 'highest', where the template's
    forms are held to it). A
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


READOUTS = frozenset({"readout_memory", "readout_local"})
"""A chunk form's readouts (`issued`): the memory a chunk entered read through its decayed readers, and its
corrected values through its scores."""

EXACT_ON_GPU = READOUTS | {"merge"}
"""The portable math's products a GPU takes at IEEE float32 (`portable`), those fla's forward kernels take
exactly: its readouts (`READOUTS`, the memory a chunk entered read through its decayed
queries and its corrected values through its scores), fla's output kernel's at its `ieee` (`fla_gdn`'s
chunk_fwd_o); and its inverse's merges (`doubled`), whose levels within a 16-row block fla's solve takes as
fp32 forward substitution. Their gradients' products (`remembered`'s transposes) take the run's, as fla's
backward kernels take theirs."""


def portable(name: str, left, right):
    """XLA's product, the portable math's issuer: `left @ right` at `state_precision`, a CPU's float32
    products summed in float64 and rounded once in every process (`float64_summed`); the portable math takes
    its operands in at least float32 (`recurrence_mainloop.xla_mainloop`).
    Summed in XLA:CPU's float32 order, its state and readout contractions put the delta rule's final memory
    under aligned keys past check 1's bound from the token recurrence's error on an AVX2 CPU, where no
    blocked or tree order of float32 sums held it (row 15976). Every accelerator takes the one product. A
    GPU takes the products `name`d in `EXACT_ON_GPU` at IEEE float32, where fla's kernels take TF32 for the
    rest: through the run's TF32, the readouts and the inverse's merges put the delta rule's gradient under
    aligned keys past fla's port's distance from float64 on an H100, whose XLA takes the run's TF32 exactly
    where cuBLAS had given these narrow products fp32 (row 20312)."""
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
    x = widened(x)
    return jnp.flip(jnp.cumsum(jnp.flip(x, -2), axis=-2), -2)


def sums_before(x: jax.Array) -> jax.Array:
    """Each position's sum over its chunk's positions before it, along `x`'s second-last axis, in at least
    float32 (`suffix_sums`' exclusive prefix twin): a cumulative sum shifted a position, each
    sum of the earlier terms alone, a later term meeting none of its arithmetic, where an inclusive sum less
    its own term lost a small sum beside a large term to its rounding (a chunk's last writer's whole weight
    beside its earlier ones' exp(-30) each, Mamba-3's turns' gradient's worst row 3.75 from float64 over its
    size)."""
    summed = jnp.cumsum(widened(x), axis=-2)
    return jnp.concatenate([jnp.zeros_like(summed[..., :1, :]), summed[..., :-1, :]], axis=-2)


LOG2_E = math.log2(math.e)
"""log2(e) to double precision, the prefix's base-2 scale (fla's RCP_LN2 is 1.93e-8 short of it)."""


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


def issued(name: str, left, right):
    """A chunk form's product as the portable math issues it (`portable`, `name` picking its precision): a
    readout (`READOUTS`) read through `remembered`, its gradient in what it reads summed from the chunk's
    last token (row 4466: from the first, the entering memory's gradient past the portable math's distance
    from float64)."""
    if name in READOUTS:
        return remembered(left, right, portable, name)
    return portable(name, left, right)


def _remembered_transpose(decayed, cotangent, issue: Issue, name: str):
    """`decayed^T @ cotangent`, the chunk's tokens summed from its last."""
    return issue(name, jnp.swapaxes(jnp.flip(decayed, -2), -1, -2), jnp.flip(cotangent, -2))


LEFT_CHUNK = 8
"""The read width each piece of a readout's gradient in its decayed operand sums (`_remembered_left`)."""


def _remembered_left(entered, cotangent, issue: Issue, name: str, shape: tuple[int, ...]):
    """`cotangent @ entered^T`, the readout's gradient in its decayed operand: under the fast forms one
    product issued; under the accurate forms (`Numerics.accurate`) over the read width in pieces of
    LEFT_CHUNK, each piece's product issued and the pieces summed rounded once (`compensated_sum`), so its
    rounding is a piece's whatever order a backend's product sums in, not XLA:CPU's order over the whole
    width, which loses C's gradient under deep decays (row 4543). Summed back to the decayed operand's
    `shape` where `entered`'s batch axes broadcast it (`unbroadcast`)."""
    width = entered.shape[-1]
    piece = LEFT_CHUNK if generation.numerics().accurate else width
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

Load = Callable[..., jax.Array]
"""A tile read at its point of use by the caller's implementation."""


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


def score_products(products, decays, kept, scales=None):
    """Apply decay, then a column's write gate, then the causal mask before storage."""
    weighted = products * decays
    if scales is not None:
        weighted = weighted * scales[None, :]
    return jnp.where(kept, weighted, 0.0)


def doubled(a, issue: Issue):
    """Invert a unit lower triangular system by doubling the solved block width.

    At width `s`, each adjacent pair of solved diagonal blocks receives the cross term
    `X₂ A₂₁ X₁`. The two products use the caller's contraction order.
    """
    rows, cols = tile_indices(a.shape)
    inverse = jnp.where(rows == cols, 1.0, 0.0) + jnp.where((rows % 2 == 1) & (cols == rows - 1), a, 0.0)
    for level in range(1, (a.shape[-1] - 1).bit_length()):
        row_block, col_block = rows >> level, cols >> level
        lower = ((row_block & 1) == 1) & (col_block == row_block - 1)
        joins = jnp.where(lower, issue("merge", inverse, a), 0.0)
        inverse = inverse + issue("merge", joins, inverse)
    return inverse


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
