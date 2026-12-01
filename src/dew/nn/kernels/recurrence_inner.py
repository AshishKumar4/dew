"""Memories learned at test time a mini-batch at a time (docs/design/kernel-templates.md, Table 3's C class):
their chunked forms (`chunk`, a form and its operands `MiniBatch`), on the portable math, each mini-batch's
inner gradients taken at the memory entering it and its steps composed apart from that memory, as the
in-context memory's general path composes a chunk's (`dew.nn.memory`'s chunk, one associative scan), each
step taken as the token recurrence takes it so no query meets a key.

TTT-Linear (`TTT`, row 1448), as Dew's in-context memory computes it (`dew.nn.memory.InContextMemory`, a
`ResidualMemory` whose norm is slow, on the l2 objective): a memory `W` `[D, D]` and its bias `b` `[1, D]`
learned a mini-batch of `TTT.mini_batch` tokens at a time, each token stepping them by its own gradient at
its own learning rate `eta` and reading what its step leaves through the residual (`read_out`),

    W_t = W_0 - sum_{s <= t} eta_s k_s^T u_s,    b_t = b_0 - sum_{s <= t} eta_s u_s,
    o_t = q_t + (LN(q_t W_t + b_t) w + c),

`u_s` half the gradient of the LayerNorm reconstruction loss `|k + (LN(k W + b) w + c) - v|^2` at the memory
entering the mini-batch (`inner_gradient`). fla's reference (`chunk_ttt_linear_ref`, fla/ops/ttt/naive.py)
rates a token's whole prefix by the reading token's rate and reads `Z + LN(Z)` around its readout: the TTT
paper's residual is the query's (Sec 2.7), as Dew's memory's.

Titans' linear memory (`Titans`, rows 1449 and 14199; fla's `chunk_titans_linear_ref`, fla/ops/titans/
naive.py, which has no kernel): a memory `M` `[D, D]` learned by gradient descent with momentum `S`,

    S_t = mu_t S_{t-1} - c theta_t k_t^T u_t,    M_t = a_t M_{t-1} + S_t,
    o_t = q_t + (LN(q_t M_t) w + b),

its rate `theta`, momentum `mu` and kept share `a` (`1 - alpha`, Titans' forgetting) a token's, `c` the
write's coefficient (`Titans.coefficient`: 2 the squared loss's, 1 the in-context memory's half of it).
fla's reference reads `q M + LN(q M)` and writes the LayerNorm's backward `D g - sum g / (D sigma) - x sum(g
x) / (D sigma)`, its first term undivided, which no loss's gradient is; this form takes TTT's, autodiff's.

A mini-batch's gradients at once, then its steps: each rated step one exact product rounded once
(`aligned_sum`), the rate meeting its key and update before they multiply (keys of 2^70 and updates of 2^69
under a rate of 2^-20 write 2^119: train 1470's review), their composition apart from the entering state
(TTT's a prefix sum, Titans' the affine maps of `(S, M)` the general path composes, `composed`), each token
reading the entering state through its prefix: a step below the entering state's last place is kept rather
than rounded away token by token (79g's review: four steps of 0.98 into a memory of 2^25 left it as it was),
and steps that cancel are summed as that path sums them. Documents are not packed: a mini-batch is the
sequence's `mini_batch` tokens, which a document starting within one would split (fla's references take none
either). A partial last mini-batch's absent tokens write nothing and leave the state its last real token does,
as the token recurrence (fla's Titans reference pads it with the last real token's gates, decaying the state
again: fla/ops/titans/naive.py:332-342 at 413ad2c). Two range corners of TTT's order are open (row 14200): the
grouped prefix adds two adjacent bias steps of 2^127 to infinity where a serial prefix stays finite, and the
norm's folded order forms a cotangent of 2^110 times a centered 2^32 before its quotient."""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn import sharding
from dew.nn.aligned import aligned_sum
from dew.nn.inputs import sequence_blocks
from dew.nn.norms import row_shift
from dew.nn.precision import at_least_fp32
from dew.nn.residuals import memory_chunks


@dataclasses.dataclass(frozen=True)
class TTT:
    """TTT-Linear's form (the module docstring): `mini_batch` the tokens whose gradients are taken at one
    state, `epsilon` its LayerNorm's, taken as given as the memory's general path takes it (an epsilon of
    zero or below a layer's own). Its state the memory `[B, H, D, D]` and its bias `[B, H, 1, D]`; its
    operands no momentum or kept share."""
    mini_batch: int = 16
    epsilon: float = 1e-6

    def __post_init__(self):
        if self.mini_batch < 1:
            raise ValueError(f"a mini-batch is a token or more, not {self.mini_batch}")

    def shapes(self, width: int) -> tuple[tuple[int, int], ...]:
        """Its states' shapes past their rows and heads at the width `D`: the memory's and its bias's."""
        return (width, width), (1, width)


@dataclasses.dataclass(frozen=True)
class Titans:
    """Titans' linear memory's form (the module docstring): `mini_batch` and `epsilon` as `TTT`'s, and
    `coefficient` the write's factor before its rate, `coefficient theta k u`, one factor of the exact
    product, so no rate is halved or doubled first. Its state the memory and its momentum `[B, H, D, D]`
    each."""
    mini_batch: int = 16
    epsilon: float = 1e-6
    coefficient: float = 2.0

    def __post_init__(self):
        if self.mini_batch < 1:
            raise ValueError(f"a mini-batch is a token or more, not {self.mini_batch}")

    def shapes(self, width: int) -> tuple[tuple[int, int], ...]:
        """Its states' shapes past their rows and heads at the width `D`: the memory's and its momentum's."""
        return (width, width), (width, width)


class MiniBatch(NamedTuple):
    """A mini-batched memory's operands (`chunk`): its queries, keys and values `[B, T, H, D]`, each head's
    own and of one width (the inner loss and the output each a residual around a key or a query), the
    inner loss's LayerNorm affine `weight` and `bias` `[H, D]`, each token's learning `rate` `[B, T, H]`
    (TTT's `eta`, Titans' `theta`), Titans' `momentum` `mu` and `kept` share `a` `[B, T, H]` (none and all
    where None; TTT takes neither), the entering `state` (the form's two leaves, zeros where None), a token
    mask `valid` `[B, T]` (every token where None) and the queries' `scale` (a traced value or not, a
    differentiable operand the form reads once, as a product; none where None)."""
    query: jax.Array
    key: jax.Array
    value: jax.Array
    weight: jax.Array
    bias: jax.Array
    rate: jax.Array
    momentum: jax.Array | None = None
    kept: jax.Array | None = None
    state: tuple[jax.Array, jax.Array] | None = None
    valid: jax.Array | None = None
    scale: jax.Array | float | None = None


def checked(form: TTT | Titans, operands: MiniBatch) -> None:
    """`operands` as `form` reads them, each of its own shape (`MiniBatch`), else a ValueError: no momentum
    or kept share TTT's, the states its own (`TTT.shapes`, `Titans.shapes`)."""
    value = operands.value
    if value.ndim != 4:
        raise ValueError(f"a memory learned a mini-batch at a time reads values [B, T, H, D], not "
                         f"{value.shape}")
    if isinstance(form, TTT) and (operands.momentum is not None or operands.kept is not None):
        raise ValueError("TTT-Linear's memory takes no momentum or kept share: Titans' does (`Titans`)")
    rows, tokens, heads, width = value.shape
    gate = (rows, tokens, heads)
    wanted = {'query': value.shape, 'key': value.shape, 'weight': (heads, width), 'bias': (heads, width),
              'rate': gate, 'momentum': gate, 'kept': gate, 'valid': (rows, tokens)}
    shapes = {name: jnp.shape(x) for name, x in operands._asdict().items()
              if name in wanted and x is not None}
    if operands.state is not None:
        wanted |= {f'state {index}': (rows, heads, *shape) for index, shape in enumerate(form.shapes(width))}
        shapes |= {f'state {index}': jnp.shape(x) for index, x in enumerate(operands.state)}
    wrong = {name: shape for name, shape in shapes.items() if shape != wanted[name]}
    if wrong:
        raise ValueError(f"a memory learned a mini-batch at a time reads {wanted}: not {wrong}")


def chunk(form: TTT | Titans, operands: MiniBatch, *, dtype=None):
    """A memory learned at test time a mini-batch at a time (`form`, the module docstring) over its operands
    (`MiniBatch`, `checked`): `(output [B, T, H, D] in dtype, the operands' where None, final state)`, the
    state's two leaves in `at_least_fp32` of the operands' dtype, which every step computes in. A token
    `operands.valid` marks absent is none: its operands zero before any product, its readout and output zero,
    the state as it was (`prepared_operands`, `read_out`)."""
    checked(form, operands)
    query, key, value = operands.query, operands.key, operands.value
    dtype = jnp.result_type(query, key, value) if dtype is None else dtype
    step = _ttt if isinstance(form, TTT) else _titans

    def laid(given: MiniBatch):
        # The operands' layout into mini-batches, inside the driver's recompute region (`memory_chunks`).
        gates = (given.rate,) if isinstance(form, TTT) else tuple(
            jnp.full_like(given.rate, fill) if gate is None else gate
            for gate, fill in ((given.rate, 0), (given.momentum, 0), (given.kept, 1)))
        q, k, v, affine, gates, states = prepared_operands(
            given.query, given.key, given.value, given.weight, given.bias, gates, given.state,
            form.shapes(given.key.shape[-1]), given.scale, valid=given.valid)
        keys, *rest = mini_batches(form.mini_batch, k, q, v, *gates, valid=given.valid)
        return functools.partial(step, form, affine), states, (rest[0], keys, *rest[1:])

    final, out = memory_chunks(laid, operands)
    return assembled(out, query.shape[1], dtype), final


def _ttt(form: TTT, affine, entering, at):
    """TTT-Linear's mini-batch (`chunk`'s step): its tokens' gradients at the `entering` memory and bias, its
    steps' prefix sums apart from them, each token's output; `(the states it leaves, its outputs)`."""
    weight, bias = affine
    q, k, v, eta, real = at
    # Each real token's gradient at the memory entering the mini-batch.
    update = real_gradients(k, v, k @ entering[0] + entering[1], real, weight, bias, form.epsilon)
    # Each real token's step one exact product of its rate, key and update rounded once, the bias's its
    # rate's; an absent token steps nothing.
    live = real[..., None, None]
    rated = aligned_sum([[eta[..., None, None], k[..., :, None], update[..., None, :]]])
    steps = (jnp.where(live, -rated, 0), jnp.where(live, -(eta[..., None] * update)[..., None, :], 0))
    # The mini-batch's steps summed apart from the entering state, which each read and the outgoing state
    # alone add, grouped as the memory's general path groups a chunk's (one associative scan over its
    # tokens): bias steps of 2^24, 0, 1 and -2^24 summed left to right lost the 1.
    prefixes = tuple(jax.lax.associative_scan(jnp.add, summed, axis=2) for summed in steps)
    states = tuple(held[:, :, None] + prefix for held, prefix in zip(entering, prefixes, strict=True))
    readout = jnp.einsum('bhck,bhckv->bhcv', q, states[0]) + states[1][:, :, :, 0]
    return tuple(state[:, :, -1] for state in states), read_out(readout, q, weight, bias, form.epsilon, real)


def _titans(form: Titans, affine, entering, at):
    """Titans' mini-batch (`chunk`'s step): its tokens' gradients at the `entering` memory, its steps walked
    from the entering pair as the general path walks a chunk's (`momentum_walk`), each token's output; `((M,
    S) it leaves, its outputs)`."""
    weight, bias = affine
    q, k, v, theta, mu, a, real = at
    memory, momentum = entering
    gradient = real_gradients(k, v, k @ memory, real, weight, bias, form.epsilon)
    # The write `c theta k u` one exact product of the coefficient, the rate, the key and the gradient,
    # rounded once (`aligned_sum`), its transpose's alike: no partial product leaves the range its value does
    # not, in either direction (weighed onto the gradient first, one of `3 2^126` overflowed, train 1430's
    # review; doubled onto a key of 2^127 first, a zero gradient wrote NaN, train 1455's; doubled onto a
    # cotangent of 2^127 first, the transpose overflowed, a head review; the rate of 2^127 doubled first
    # overflowed, train 1461's). An absent token writes nothing.
    live = real[..., None, None]
    write = aligned_sum([[jnp.asarray(form.coefficient, theta.dtype), theta[..., None, None], k[..., :, None],
                          gradient[..., None, :]]])
    moments, memories = momentum_walk(mu, a, real, jnp.where(live, -write, 0), momentum, memory)
    reads = jnp.einsum('bhck,bhckv->bhcv', q, memories)
    return (memories[:, :, -1], moments[:, :, -1]), read_out(reads, q, weight, bias, form.epsilon, real)


def momentum_walk(mu, a, real, update, momentum, weights):
    """Each token's momentum and weights `(S, W)` of a memory stepped with momentum `mu` and kept share `a`
    a token (`[..., C]`, the tokens last), a token's affine step `S' = mu S + u`, `W' = a W + mu S + u` by its
    `update` `u` (`[..., C, *shape]`), from the entering `momentum` and `weights` (`[..., *shape]`): the
    steps composed apart from the entering pair (`composed`, one associative scan over the tokens), each
    token's states the pair through its prefix, an absent token's (`real` False) step the identity. The in-
    context memory's general path walks a chunk by it (`dew.nn.memory`), as Titans' form walks a mini-batch
    (`_titans`): one walk, one order of arithmetic. Its offsets sum the steps before the entering pair joins
    them, so two of `2^126` meeting a third over four tokens overflow where a walk a token at a time stays
    finite (row 14200)."""
    mu, a = (jnp.where(real, gate, jnp.ones((), gate.dtype)) for gate in (mu, a))
    c = jnp.where(real, mu, jnp.zeros((), mu.dtype))
    matrices = jnp.stack([jnp.stack([mu, jnp.zeros_like(mu)], -1), jnp.stack([c, a], -1)], -2)
    axis = mu.ndim - 1
    paired, (moved, offset) = jax.lax.associative_scan(composed, (matrices, (update, update)), axis=axis)

    def weighed(row: int, column: int, held):
        scalars = paired[..., row, column]
        return scalars.reshape(*scalars.shape, *(1,) * (held.ndim - axis)) * jnp.expand_dims(held, axis)

    return weighed(0, 0, momentum) + moved, weighed(1, 0, momentum) + weighed(1, 1, weights) + offset


def composed(first: tuple, second: tuple) -> tuple:
    """Two affine steps of a memory's momentum and weights `(S, W)` as one, the first applied first: `(M2 M1,
    M2 b1 + b2)`, each step's matrix `[..., 2, 2]` (`S' = m00 S + m01 W + b_S`, `W' = m10 S + m11 W + b_W`)
    and its offsets a tree of leaves `[..., *shape]` each, the matrix's leading axes theirs. The in-context
    memory's general path composes a chunk's steps by it (`dew.nn.memory`), as Titans' form does
    (`_titans`): one composition, one order of arithmetic."""
    matrix_1, (s_1, w_1) = first
    matrix_2, (s_2, w_2) = second
    matrix = jnp.einsum("...ij,...jk->...ik", matrix_2, matrix_1)

    def weigh(row: int, column: int, leaf: jax.Array) -> jax.Array:
        scalars = matrix_2[..., row, column]
        return scalars.reshape(*scalars.shape, *(1,) * (leaf.ndim - scalars.ndim)) * leaf

    s = jax.tree.map(lambda s1, w1, s2: weigh(0, 0, s1) + weigh(0, 1, w1) + s2, s_1, w_1, s_2)
    w = jax.tree.map(lambda s1, w1, w2: weigh(1, 0, s1) + weigh(1, 1, w1) + w2, s_1, w_1, w_2)
    return matrix, (s, w)


def layer_normed(x, weight, bias, eps: float, live=None):
    """`x`'s LayerNorm over its last axis under the affine `weight` and `bias`, `(x - mean x) / sqrt(var +
    eps) w + b`: its rows less their shift first (`norms.row_shift`, Dew's layer norm's own, which the
    memory's general path reads: train 1484's review, `[2^24, 2^24 + 2]` normalized unshifted to `[0, 1.15]`
    where it is `[-1, 1] / 1.41` at an epsilon of one), then the formula over the shifted rows, its
    derivatives autodiff's (the shift a constant, whose term a layer norm's invariance makes zero), so every
    order is finite wherever the formula's is (docs/design/testing.md, the derivative contract). An entry
    whose weight and row's root both pass one takes its weight into the inverse root first, as flax's layer
    norm takes its scale, `x (w / root)`, whose every step, the pullback's `g (w / root)` too, stays within
    the range its result is in: the plain order `(x / root) w` there rounded a centered `2^-100` under an
    epsilon of `2^100` to zero before a weight of `2^100` (79g's review), and its pullback's `g w` overflowed
    at a cotangent of `2^50` (its second). Every other entry keeps fla's reference's order, `(x / root) w`,
    whose steps stay in range there (`x / root` at most the row width's root, `g w` at most the result where
    the root is at most one), where `w / root` alone would leave it: a weight of `2^-101` over a root of
    `2^50` underflows, a weight of `2^100` over a small root overflows (its third). Each order's operands are
    held at zero in the other's entries, so no derivative meets a range its value does not reach. A quotient
    by the root, not a product by `rsqrt`, whose derivative `rsqrt(v) / v` passes the range first (2^150 at
    `eps` 2^-100, its product with a zero NaN). A row `live` (`[..., 1]`, where given) marks absent takes a
    root of one: its zero row's root, `sqrt(eps)`, is zero or NaN at an epsilon of zero or below (the layer's
    own, `ResidualMemory(epsilon=...)`), which its caller's masked result's zero cotangent met as NaN."""
    shifted = x - row_shift(x, -1)
    centered = shifted - jnp.mean(shifted, axis=-1, keepdims=True)
    variance = jnp.mean(centered * centered, axis=-1, keepdims=True) + eps
    root = jnp.sqrt(variance if live is None else jnp.where(live, variance, jnp.ones((), variance.dtype)))
    folds = (root > 1) & (jnp.abs(weight) > 1)
    folded = jnp.where(folds, centered, 0) * (jnp.where(folds, weight, 0) / jnp.where(folds, root, 1))
    plain = (jnp.where(folds, 0, centered) / jnp.where(folds, 1, root)) * jnp.where(folds, 0, weight)
    return jnp.where(folds, folded, plain) + bias


def inner_gradient(k, v, km, weight, bias, eps: float, live=None):
    """Half the inner loss's gradient at the memory's readout `km` (`k M`), `[..., D]`: the memory's output
    `k + (LN(km) w + b)` (the residual around its key, as `dew.nn.memory`'s `ResidualMemory`) against the
    value `v`, through the affine LayerNorm's pullback (autodiff's, `layer_normed`). The residual first, as
    the memory computes its output: against `v - k`, a key of 2^100 beside a value of 1 rounded the target and
    erased the error (a head review). `live` is `layer_normed`'s."""
    normed, pullback = jax.vjp(functools.partial(layer_normed, weight=weight, bias=bias, eps=eps, live=live),
                               km)
    (gradient,) = pullback((k + normed) - v)
    return gradient


def mini_batches(chunk: int, keys, *operands, valid=None):
    """`keys` and each of `operands` `[B, H, T, ...]` as `[N, B, H, chunk, ...]`, their tokens past the last
    whole chunk zero (`inputs.sequence_blocks`), and which tokens are real, `[N, B, H, chunk]`, placed and
    varying as the keys, which write the states (an Explicit mesh's rows; a checked `shard_map`'s axes: a
    mask of the queries' varied the states where only the queries did, train 1455's review), a token
    `valid` (`[B, T]`) marks absent none."""
    def batched(x):
        return jnp.moveaxis(sequence_blocks(jnp.moveaxis(x, 2, 1), chunk, leading=True), 3, 2)

    real = jnp.ones_like(keys[..., 0], dtype=bool)
    if valid is not None:
        real = real & jnp.asarray(valid, bool)[:, None]
    return (*map(batched, (keys, *operands)), batched(real))


def real_gradients(k, v, readout, real, weight, bias, eps: float):
    """Each real token's inner gradient at its `readout` (`inner_gradient`), an absent one's zero, its
    readout zero before the LayerNorm sees it (an entering bias of 2^127 overflowed its variance, NaN)."""
    live, zeros = real[..., None], jnp.zeros_like(readout)
    gradient = inner_gradient(k, v, jnp.where(live, readout, zeros), weight, bias, eps, live)
    return jnp.where(live, gradient, zeros)


def read_out(reads, queries, weight, bias, eps: float, real):
    """A mini-batch's outputs `[B, H, C, D]`: each query (as the walk read it) plus its readout's (`reads`,
    `[B, H, C, D]`) LayerNorm under the inner loss's affine, the memory's residual around its input (Dew's
    `ResidualMemory`, the TTT paper's Sec 2.7), formed in the mini-batch's own step (`memory_chunks`), so a
    run that recomputes its chunks (`CHUNK`) recomputes the norm's intermediates with them and none lives
    across the sequence (train 1495's review). The affine whole before the residual, as the memory's norm
    applies it: `q + (LN w + c)`, where `(q + LN w) + c` lost the query to an affine its bias cancels. A token
    `real` (`[B, H, C]`) marks absent outputs zero, its cotangent reaching no operand: its readout zero before
    the LayerNorm reads it (TTT's kept bias of 2^127 overflowed its variance, NaN through the absent output's
    zero cotangent), whose LayerNorm is the affine's bias, which it output and pulled its cotangent back to
    (the 2026-11-28 audit's C5)."""
    live = real[..., None]
    out = queries + layer_normed(jnp.where(live, reads, jnp.zeros((), reads.dtype)), weight, bias, eps, live)
    return jnp.where(live, out, jnp.zeros((), out.dtype))


def assembled(outputs, length: int, dtype):
    """The mini-batches' outputs `[N, B, H, C, D]` (`read_out`'s, as the walk stacks them) as the call's
    output `[B, T, H, D]` in `dtype`, the padding past its `length` tokens dropped."""
    out = jnp.moveaxis(outputs, 0, 2)
    out = out.reshape(*out.shape[:2], -1, out.shape[-1])[:, :, :length]
    return jnp.moveaxis(out, 1, 2).astype(dtype)


def placed_alike(affine, *operands):
    """`operands` `[B, H, ...]` and the inner loss's `affine` `[H, 1, D]` each placed alike where an Explicit
    axis splits one: the operands with the rows and heads of the first operand split there
    (`sharding.explicit_spec`), or the heads of the affine where it alone is split, and the affine with
    those heads, the rest whole, so the walk's products and selects meet one placement and its scans' seeds
    are placed as its steps leave them: a replicated query, or a zero seed, beside batch-split keys, values
    and rates was refused (train 1409's review and a head review), as were replicated states beside writes
    a head-split affine placed (train 1430's)."""
    placed = next(filter(None, map(sharding.explicit_spec, operands)), None)
    if placed is not None:
        mesh, rows, heads = placed.mesh, *placed.spec[:2]
    else:
        split = next(filter(None, map(sharding.explicit_spec, affine)), None)
        if split is None:
            return affine, operands
        mesh, rows, heads = split.mesh, None, split.spec[0]

    def placed_as(x, *axes):
        spec = jax.sharding.PartitionSpec(*axes, *(None,) * (x.ndim - len(axes)))
        return jax.sharding.reshard(x, jax.sharding.NamedSharding(mesh, spec))
    return tuple(placed_as(x, heads) for x in affine), tuple(placed_as(x, rows, heads) for x in operands)


def prepared_operands(query, key, value, weight, bias, gates, state, shapes, scale=None, valid=None):
    """A mini-batched memory's operands (`chunk`'s) in `at_least_fp32` of their
    dtype, heads before tokens (`[B, H, T, D]`; `gates` each `[B, H, T]`), the inner loss's affine `[H, 1, D]`
    and the entering states (zeros `[B, H, *shape]` of each of `shapes` where `state` is None), placed alike,
    the state-writing keys' rows and heads first (an Explicit mesh's; `placed_alike`), and the states typed as
    every operand writing them varies (a checked `shard_map`'s manual axes), as every step's states are, the
    queries, which read them alone, apart (a state left as it entered, replicated beside queries split, was
    typed split: train 1455's review); `(q, k, v, affine, gates, states)`, the queries times `scale` where
    given. A token `valid` (`[B, T]`) marks absent zero in every operand before any product (its scale's among
    them: an absent query of inf times its zero cotangent was NaN in the scale's gradient), and the states
    typed as the mask varies too (one device's tokens absent, the other's live). One preparation for both
    memories (train 1439's review)."""
    work = at_least_fp32(jnp.result_type(query, key, value))
    present = None if valid is None else jnp.asarray(valid, bool)

    def heads(x):
        x = jnp.asarray(x, work)
        if present is not None:
            x = jnp.where(present.reshape(*present.shape, *(1,) * (x.ndim - 2)), x, jnp.zeros((), work))
        return jnp.moveaxis(x, 2, 1)

    q, k, v = heads(query), heads(key), heads(value)
    q = q if scale is None else q * scale
    affine = tuple(jnp.asarray(x, work)[:, None] for x in (weight, bias))
    gates = tuple(heads(x) for x in gates)
    states = (tuple(jnp.zeros((*k.shape[:2], *shape), work) for shape in shapes) if state is None
              else tuple(jnp.asarray(x, work) for x in state))
    affine, (k, q, v, *rest) = placed_alike(affine, k, q, v, *gates, *states)
    gates, states = tuple(rest[:len(gates)]), tuple(rest[len(gates):])
    masks = () if present is None else (present,)
    states = tuple(sharding.varying_like(x, k, v, *gates, *affine, *states, *masks) for x in states)
    return q, k, v, affine, gates, states
