"""The linear recurrence every recurrent mixer runs, as one Op whose hooks select its form.

Per head, over a state `S` `[Dk, Dv]`, a token updates and reads

    S' = (I - delta beta k k^T) Gamma S + iota k v^T,    o = S'^T q (+ D v)

where `Gamma` is the decay (none, one per head or one per key dimension), `delta` turns the delta
rule on, and `iota` is the write gate (beta under the delta rule, an input gate or one otherwise).
The gated delta rule (Qwen3.5, Qwen3-Next), Kimi's delta attention and Mamba2's SSD are rows of
it, and a short conv over the token's projections, the queries' and keys' l2 norm, the gates'
activations and a gated RMS norm of the output are its prologue and epilogue.

This module holds the decode token, the chunk of one (`step`): one program a row and value head
reads the state once and writes it once, with its hooks inlined, which is the decode step and the
fused decode step it replaces. Its arithmetic is the XLA reference's (`step_reference`), which is
also its CPU path and, on float64 operands, the float64 truth. Of the chunked form it holds the first
stage every row of it shares, the decay's prefix within each chunk (`cumulated`).
"""

import dataclasses
import functools
import math
from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import jax.numpy as jnp

from dew import _cache
from dew._hashing import fmix32
from dew.algebra.scan import Reads, turned
from dew.nn.activations import logistic, silu
from dew.nn.aligned import aligned_sum
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed
from dew.nn.norms import OutputNorm, output_normed
from dew.nn.precision import (
    accurate_exp,
    at_least_fp32,
    computed_einsum,
    fp32_sum,
    l2norm,
    softplus,
    stochastic_bf16,
)

from ..sharding import grouped_heads, manual_map, placed_like
from . import generation, short_conv

if TYPE_CHECKING:
    from dew._rime.rows_dispatch import StagedStep

    from . import chunked_launch


CHUNK_SIZE = 64
"""Tokens per chunk of the chunked form, the reference's default
(`torch_chunk_gated_delta_rule(..., chunk_size=64)`). The chunked and the
recurrent form agree at any size; the size only trades memory for
parallelism, and 64 is what the reference's kernels assume."""


@dataclasses.dataclass(frozen=True)
class Conv:
    """The prologue's short conv: a token's channels `[C]`, its queries, keys and values head by head in
    the `order` its layer projects them ('qkv', a delta rule's; 'vkq', Mamba2's x, B and C), over `held`
    `[K - 1, C]` history with `taps` `[C, K]`, its `bias` `[C]` added where it has one (`Step.conv_bias`),
    then `activation` ('silu' or None). The history is read rounded to the token's dtype, as the layer's
    conv reads it."""
    activation: str | None = 'silu'
    order: str = 'qkv'
    bias: bool = False

    def __post_init__(self):
        if sorted(self.order) != ['k', 'q', 'v']:
            raise ValueError(f"a conv's order is a permutation of 'qkv', not {self.order!r}")



Erase = Literal['tied', 'read', 'untied', 'additive', 'values']
"""What the delta rule erases a token (`Hooks.erase`)."""

@dataclasses.dataclass(frozen=True)
class Gates:
    """The gates from their pre-activations, a head's or, under a decay a key dimension (`Hooks.decay`
    'vector'), each key dimension's (`gate` and `bias` `[..., Hv, Dk]`, `log_a` a head's): the step
    `softplus(gate + bias)`, clipped to `limit` where one is given, the log decay `-exp(log_a)` times it (the
    gated delta rule's and Mamba2's), or with a negative `bound` the log decay `bound sigmoid(exp(log_a) (gate
    + bias))` (Kimi delta attention's lower bound, its layer's `lower_bound`), and the write gate `write`:
    'sigmoid' of a raw `beta` (the gated delta rule's and Kimi's), or 'step', the step itself (Mamba2's
    discretized input). Without it the step takes the log decay and beta as they are."""
    write: str = 'sigmoid'
    limit: tuple[float, float] | None = None
    bound: float | None = None

    def __post_init__(self):
        if self.write not in ('sigmoid', 'step'):
            raise ValueError(f"a write gate is 'sigmoid' or 'step', not {self.write!r}")
        if self.bound is not None and (self.bound >= 0 or self.limit is not None or self.write != 'sigmoid'):
            raise ValueError(f"a bounded decay's bound is negative, its write gate a sigmoid's and its "
                             f"step unclipped, not bound {self.bound}, limit {self.limit}, write "
                             f"{self.write!r}")


@dataclasses.dataclass(frozen=True)
class Hooks:
    """A step's static form, which enters its launch's key: the prologue's conv, the queries' and
    keys' l2 norm, the queries' `scale` (in working precision; under the l2 norm `Dk^-1/2` where None,
    else none where None), the decay's kind ('none', 'scalar' a head, 'vector' a key dimension), the
    gates, the delta rule, whether a write gate `beta` scales what the token writes (always under the
    delta rule or the gates; without them, an input gate, else one), whether a scalar decay is
    `rated`: the write gate times the head's `rate` (Mamba's discretization, `A dt` with `dt` the
    write gate), a value kind defined on a contraction, `rate <= 0` and the write gate `>= 0`, which
    its callers hold and a port may take as given (mamba_ssm's kernels clamp each decay to at most
    one); a skip `D v`, and the epilogue; and `write_bound`, the largest write gate
    a layer declares of l2-normalized keys (its config's: 1 for a sigmoid's, 2 for twice a sigmoid's, the
    negative-eigenvalue delta rule's), which bounds the delta rule's chunk inverse (`inverse_bound`).
    `unit_queries` declares the queries a layer hands the op l2-normalized, each of at most unit norm (an
    epsilon's normalization gives less), as `write_bound` declares its keys: with both, and write gates at
    most one, every row of the template's own pairs is at most one in size, so it may decay each key once for
    every product (`templates.recurrence.mainloop.Call.unit_pairs`). `unit_reads` declares so the reads a
    read erase's keys erase along (`erase` 'read'), which the template's read erase takes alone: its own
    pairs' factors at most one, a read of `2^100` across a pair's decay of `2^-128` lost its terms.
    `decay_bound`, a finite negative number where given, is the least log decay a token a layer proves
    (Kimi delta attention's `lower_bound` times a sigmoid), which a decay a key dimension's template prefix
    reads (`templates.recurrence.mainloop.Call.prefix_limbs`); None where it proves none. The
    readout reads the state after the token's update (`reads` 'after'), the state entering it ('before',
    RWKV6's, `o = q^T S`), or the state after the update less the token's own write ('apart', `o = (g
    q)^T S`, mamba_ssm's Mamba-3, whose own write its caller weighs apart: its intra-chunk scores strictly
    lower, the diagonal `gamma q . k` added apart "to prevent non-causal numerical leakage",
    `mamba3_siso_fwd.py`); `own_weight` adds the token's own write to it weighted a key dimension, `o += ((q
    * own * beta k) . 1) v` (`own` `[Hv, Dk]`, RWKV6's bonus `u` read before the update), each alone a form
    of any recurrence. The chunked op (`recurrence_chunk.chunk`) takes the same form. `turns`, where past
    zero, turns the state's first `2 turns` key rows each token, `turns` adjacent pairs each multiplied as a
    complex number by `e^{-i turn}` (`Gated.turn`) before the decay, a head's (Mamba-3's rotating basis; the
    chunked op's every kernel reads it through frames, `templates.recurrence.turned`, each token's in its
    turn's), unrated, without the delta rule or an own write's weight, its readout after the token's turn
    ('after' or 'apart'; base review fbb1c2f71 F1). `erase` is the delta rule's transition beside its decay
    (kernel-templates.md §3's erase kinds): 'tied', its keys' own, `S' = (I - beta k k^T) D S + beta k v^T`;
    'read', its keys erasing along a read of its own (`Gated.erase_read` `b`: the preconditioned delta rules',
    their keys preconditioned, `preconditioned.preconditioned_delta_rule`), `S' = (I - beta k b^T) D S + beta
    k v^T`, the correction `v - b^T D S` one write; 'untied', erase vectors of their own (`Gated.erase_key`
    `a`, `erase_read` `b`: GDN-2's, Comba's), `S' = (I - beta a b^T) D S + beta k v^T`; 'additive', RWKV7's
    diagonal plus low rank, `S' = (D - a b^T) S + beta k v^T`; 'values', Oja's rule's, erasing along the
    values under a decay along them (`log_decay` `[..., Hv, Dv]`), `S' = S D (I - beta v v^T) + beta k v^T`.
    `value_decay`, without the delta rule, decays the values' side too (two-sided GLA's value gates,
    `Gated.value_decay` `[..., Hv, Dv]`), `S' = D S E + beta k v^T`."""
    conv: Conv | None = None
    l2norm: bool = False
    scale: float | None = None
    decay: str = 'vector'
    gates: Gates | None = None
    delta: bool = True
    write_gate: bool = False
    rated: bool = False
    skip: bool = False
    output: OutputNorm | None = None
    write_bound: float | None = None
    unit_queries: bool = False
    unit_reads: bool = False
    decay_bound: float | None = None
    reads: Reads = 'after'
    own_weight: bool = False
    ranks: int = 1
    """The op's tokens a token's writes take, its ranks laid in turn (mamba_ssm's Mamba-3 MIMO), whose
    readout 'apart' reads none of them: its scores keep the pairs of later tokens alone (`i // R > j //
    R`, `mamba3_mimo_fwd.py`)."""
    turns: int = 0
    erase: Erase = 'tied'
    value_decay: bool = False
    substeps: int = 1
    """The delta rule's updates a token takes in turn (DeltaProduct's, fla's `chunk_gated_delta_product`): its
    keys, values and write gates `substeps` of each a token, the chunked op's laid in turn (`[B, S m, ...]`)
    and a decode token's on an axis of their own (`[rows, m, ...]`), its decay taken before the first and its
    query read after the last (the readout's row selector, kernel-templates.md §5); its queries and decays a
    token's."""
    coupled: str | None = None
    """A second state coupled to the memory, None for none: 'momentum', Momentum DeltaNet's (fla's
    momentum_delta_rule), the delta rule's error gathered into a momentum `M` the memory steps along, `w =
    p^T S - v`, `M' = mu M + k w^T`, `S' = alpha S - beta M'`, read `q^T S'`: its decay a head's `alpha =
    exp(log_decay)`, the momentum's `mu = exp(Gated.momentum_decay)`, the write gate `beta` at most
    `write_bound` (which its chunks' forms are bounded by, `dew.algebra.coupled_scan`), and its erase key `p`
    the keys (`erase` 'tied') or its own (`erase` 'untied', `Gated.erase_key`, its caller's to normalize and
    to scale, fla's by alpha); the state `[..., 2, Dk, Dv]`, the memory then the momentum. Its forms are the
    portable math's alone, derived from the pair's token update (`recurrence_mainloop._delta_forms`)."""

    @property
    def inverse_bound(self) -> float | None:
        """The largest entry of the delta rule's chunk inverse `(I + A)^-1` its form proves, None where it
        proves none: keys of unit norm (the op's `l2norm`, or as `write_bound` declares) and write gates at
        most `b` (a sigmoid's from the `gates`, else the declared `write_bound`) with `b` at most two. Each
        transition `I - beta k k^T` then has its eigenvalues in [1 - b, 1], within [-1, 1], and a decay
        at most one scales it, so a product of them is no expansion; an entry below the diagonal is
        `-beta_i k_i^T (T_{i-1} ... T_{j+1}) k_j` (decays included), at most `b`, and a product of a chunk's
        partial inverse and its system, `w_i . k_j` with `|w_i| <= b`, too. Unnormalized keys with
        `beta |k|^2` past two grow it geometrically (an eigenvalue past -1)."""
        if not self.delta or self.erase != 'tied' or self.coupled is not None:
            return None
        sigmoid = self.gates is not None and self.gates.write == 'sigmoid'
        bound = 1.0 if self.l2norm and sigmoid else self.write_bound
        return bound if bound is not None and bound <= 2.0 else None

    @property
    def group(self) -> int:
        """The op tokens a readout groups (a token's `ranks` read apart from their writes), whole in every
        chunk a walk cuts (`recurrence_chunk._turned_or_plain`'s, `_portable`'s): one where it reads the
        whole state."""
        return self.ranks if self.reads == 'apart' else 1

    @property
    def apart(self) -> int:
        """The op tokens of a group whose writes a readout apart from them leaves out (`ranks`) that the
        template forms (`mainloop.Call.apart`: a decay a head or none, no delta rule, no own weight), zero
        where it reads the whole state or the portable math alone forms it."""
        formed = self.reads == 'apart' and not self.own_weight and self.decay != 'vector' and not self.delta
        return self.group if formed else 0

    @property
    def gated_write(self) -> bool:
        """Whether the step reads a write gate `beta`."""
        return self.delta or self.write_gate or self.gates is not None or self.rated

    def __post_init__(self):
        if self.reads not in ('after', 'before', 'apart'):
            raise ValueError(f"a readout reads the state 'after' its token's update, 'before' it or 'apart' "
                             f"from its own write, not {self.reads!r}")
        if self.ranks < 1 or (self.ranks > 1 and (self.reads != 'apart' or self.delta)):
            raise ValueError(f"a token's ranks are one or more, more only where its readout reads apart from "
                             f"their writes without the delta rule (whose writes are corrected values a "
                             f"group's read would take), not {self.ranks} reading {self.reads!r} with "
                             f"delta={self.delta}")
        if self.own_weight and self.delta:
            raise ValueError("a readout weighs a token's own write without the delta rule: the delta rule's "
                             "write is its corrected value, which reads the state its readout does not")
        if self.decay not in ('none', 'scalar', 'vector'):
            raise ValueError(f"a decay is 'none', 'scalar' or 'vector', not {self.decay!r}")
        decay_bound(self.decay_bound)
        for name in ('unit_queries', 'unit_reads'):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} declares its operand normalized or not, a bool: not "
                                f"{getattr(self, name)!r}")
        if self.gates is not None and (self.decay == 'none'
                                       or (self.decay == 'vector' and self.gates.write != 'sigmoid')):
            raise ValueError(f"the gates form a log decay a head or a key dimension, a key dimension's "
                             f"beside a sigmoid's write gate (Kimi's): not {self}")
        if self.rated and (self.decay != 'scalar' or self.gates is not None):
            raise ValueError('a rated decay is one a head without the gates, which rate their own')
        if self.erase not in ('tied', 'read', 'untied', 'additive', 'values'):
            raise ValueError(f"an erase is 'tied', 'read', 'untied', 'additive' or 'values', not "
                             f"{self.erase!r}")
        if self.erase != 'tied' and not self.delta:
            raise ValueError(f"an erase of its own is the delta rule's: not {self}")
        if self.value_decay and (self.delta or self.erase != 'tied'):
            raise ValueError(f"a decay along the values is the plain recurrence's, without the delta rule or "
                             f"an erase of its own: not {self}")
        transition = self.erase != 'tied' or self.value_decay
        if self.substeps < 1 or (self.substeps > 1 and (not self.delta or self.reads != 'after' or self.rated
                                                        or self.gates is not None or self.skip
                                                        or self.conv is not None or transition)):
            raise ValueError(f"a token's delta-rule updates are one or more, more read after the last, its "
                             f"decay a given log decay's, unrated, without a skip, a conv or a transition of "
                             f"its own: not {self.substeps} under {self}")
        if transition and (self.reads != 'after' or self.ranks > 1 or self.own_weight or self.turns
                           or self.rated):
            raise ValueError(f"an erase of its own or a decay along the values is read after its token, "
                             f"without ranks, turns, an own write's weight or a rated decay: not {self}")
        if self.erase == 'values' and (self.skip or self.conv is not None or self.gates is not None):
            raise ValueError(f"an erase along the values takes no skip, conv or gates: not {self}")
        uncoupled = (not self.delta or self.decay != 'scalar' or self.gates is not None or self.rated
                     or self.reads != 'after' or self.ranks > 1 or self.own_weight or self.turns
                     or self.value_decay or self.substeps > 1 or self.skip
                     or self.erase not in ('tied', 'untied') or self.write_bound is None)
        if self.coupled is not None and (self.coupled != 'momentum' or uncoupled):
            raise ValueError(f"a coupled momentum ('momentum') is the delta rule's under a decay a head's, "
                             f"read after its token, of one update, its erase key the keys' or its own, its "
                             f"write gate bounded (`write_bound`), without gates, a rate, ranks, turns, an "
                             f"own write's weight, a decay along the values or a skip: not {self}")
        if self.turns < 0 or (self.turns and (self.delta or self.own_weight or self.rated
                                              or self.decay != 'scalar' or self.reads == 'before')):
            raise ValueError(f"a state turns its key pairs under a decay a head's, unrated, without the "
                             f"delta rule or an own write's weight, read after its token's turn, a count of "
                             f"none or more: not {self.turns} under {self}")


def decay_bound(bound: float | None) -> float | None:
    """`bound`, a least log decay a token (`Hooks.decay_bound`), where it is one: None, or a finite negative
    number; else ValueError, so no misstated bound (positive, zero, NaN or infinite) reads as a proof."""
    if bound is not None and not (math.isfinite(bound) and bound < 0):
        raise ValueError(f"a decay bound is the least log decay a token, finite and negative, or None where "
                         f"none is proven: not {bound!r}")
    return bound


def round_to_bf16(state, key, value):
    """`state` `[..., Dk, Dv]` fp32 rounded to bf16 stochastically: up in
    magnitude with the probability of the dropped low 16 bits, so a decay
    smaller than half a bf16 step still moves the state on average, where
    rounding to nearest would hold it. The noise is a hash of the value's
    bits and the token's `key` `[..., Dk]` and `value` `[..., Dv]`, so it is
    deterministic and differs from token to token (`fmix32`, the mixer every Dew noise takes;
    `precision.stochastic_bf16`, its rounding)."""
    return salted_bf16(state, key[..., :, None], value[..., None, :])


def salted_bf16(state, key, value):
    """`round_to_bf16` of `state` with its `key` and `value` broadcast to it as they are (a decode program's
    column of the state, a key's entry and the column's values: `templates.recurrence.step`)."""
    bits = jax.lax.bitcast_convert_type(state, jnp.uint32)
    salt = (jax.lax.bitcast_convert_type(key, jnp.uint32) * jnp.uint32(0x9E3779B1)
            + jax.lax.bitcast_convert_type(value, jnp.uint32) * jnp.uint32(0x85EBCA77))
    return stochastic_bf16(state, fmix32(bits ^ salt))


def update(state, query, key, value, decay, write, *, delta: bool, reads: Reads = 'after', own=None,
           turn=None, erase=None, additive: bool = False, across=None, reader=None):
    """One token over a state `[..., Dk, Dv]` in its working dtype, `decay` its decay per key dimension `[...,
    Dk]` or a head's `[..., 1]` (`exp(g)`) and `write` the write gate `[..., 1]`, a head's one: its output
    `[..., Dv]` and the updated state `S' = g S + (beta k) c^T`, `c = v - (g k)^T S` the delta rule's
    correction.
    The output reads the state before its update and the write apart, `(g q)^T S + q^T ((beta k) c^T)`,
    `q^T S'` as the chunked form reads it (`recurrence_algebra.chunk_output`): from `S'`, each entry's own
    rounding of `g S` put a gated delta net's decode tokens 1.30 to 1.38 times the chunked form's distance
    from float64 through its gated RMS norm, its draws to 6.3 times (qwen35-tiny's widths,
    probes/decode_vs_chunk.py; 1.00 so). The decay scales the query and key before their sums, and the
    query reads the write's every entry, so each sum's terms are `S'`'s parts': the write read as
    `(q . (beta k)) c` put `q . k` past fp32's largest at keys and queries of 2^63 where `q^T S'` stays
    finite, an infinite value gradient where float64's are normal (the decode step's contract).
    The write gate scales the key before any sum it enters (`beta k`, as the chunk form and fla write it):
    the one-pass form `(q decay)^T S + (q . k) write (v - (k decay)^T S)` overflowed where `q^T S'` stays
    finite, its `q . k` past fp32's largest at keys and queries of 2^80 against a write of 2^-80 (rows 1859
    and 1962). The write formed `[Dv, Dk]` and transposed, so its second order's sum over the keys runs
    along their last axis: formed `[Dk, Dv]`, a grad of grad's value gradient summed 128 keys past fp32's
    largest at its prefix (4.4e38) where float64's sum was 3.0e38 (the decode step's contract near the
    largest, 128-wide heads).
    Read `reads` 'before', the output is the state entering the token's, `q^T S`, the decay and the write
    after it; 'apart', the state after the update less the token's own write, `(g q)^T S`; `own` `[...,
    Dk]`, where given, adds the token's own write to the output weighed a key
    dimension, `(q * own)^T ((beta k) c^T)`, RWKV6's bonus (`Hooks.own_weight`), beside the query's whole
    read of it where it reads the state after the update, as the chunked form adds it. `turn` `[..., A]`,
    where given, turns the state's first `A` key pairs by `e^{-i turn}` before its decay (`Hooks.turns`,
    `scan.turned`), which a readout of the state entering the token reads none of. `erase` `(a, b)`, where
    given, erases with vectors of its own (`Hooks.erase` 'untied': `-(beta a) (b^T D S)`; with `additive`,
    'additive': `-a (b^T S)`) where the delta rule's correction takes its keys', the token writing its values
    as they are; `across` `[..., Dv]`, where given, decays the state's values' side too (`Hooks.value_decay`,
    `D S E`); `reader` `[..., Dk]`, where given, the vector the delta rule's correction reads the state along
    in place of its key (`Hooks.erase` 'read', `v - (g b)^T S`)."""
    def read(x, rows):
        return jnp.sum(x[..., :, None] * rows, axis=-2)

    entering = state
    if turn is not None:
        state = turned(state, turn[..., None, :], axis=-2)
    if across is not None:
        state = state * across[..., None, :]
    corrected = (value - read((key if reader is None else reader) * decay, state) if delta and erase is None
                 else value)
    outer = jnp.swapaxes(corrected[..., :, None] * (key * write)[..., None, :], -1, -2)
    if erase is not None:
        target, reader = erase
        weight = target if additive else target * write
        # Read as the delta rule's correction reads (`k^T D S`), the plain formula's order: the erase's
        # contract is its read's (`contract_support.assert_contract`: finite where the plain formula is).
        erased = read(reader if additive else reader * decay, state)
        outer = outer - weight[..., :, None] * erased[..., None, :]
    reading = query if reads == 'before' else query * decay
    out = read(reading, entering if reads == 'before' else state)
    # Read after the update, the token's write is the query's; its own weight, where given, adds to it.
    if reads == 'after':
        out = out + read(query, outer)
    if own is not None:
        out = out + read(query * own, outer)
    return out, state * decay[..., :, None] + outer


def _held(updated, key, value, dtype):
    """The updated state as it is held: bf16 rounded stochastically (`round_to_bf16`), else cast."""
    return round_to_bf16(updated, key, value) if dtype == jnp.bfloat16 else updated.astype(dtype)


def gate_law(gates: Gates, gate, log_a, bias, beta, *, exp, softplus_of, logistic_of):
    """The log decay and the write gate `gates` forms from its pre-activations, the one law every form takes
    (`gated`'s in XLA, a decode token's launch's in its registers, `templates.recurrence.step`), given its
    `exp`, softplus and logistic: the gated delta rule's `-exp(log_a) softplus(gate + bias)` and
    `sigmoid(beta)`, a bounded decay's `bound sigmoid(exp(log_a) (gate + bias))` (Kimi's), the step's
    (Mamba2's) `-exp(log_a)` times the step clipped to `limit` where given, its write the step itself.
    `beta` is read where the write gate is a sigmoid's alone; None where it is not given (a layer forming its
    decay alone, Kimi delta attention's)."""
    rate = exp(log_a)
    if gates.bound is not None:
        decay, step = gates.bound * logistic_of(rate * (gate + bias)), None
    else:
        step = softplus_of(gate + bias)
        if gates.limit is not None:
            step = jnp.clip(step, *gates.limit)
        decay = -rate * step
    if gates.write == 'step':
        return decay, step
    return decay, None if beta is None else logistic_of(beta)


def gated(gates: Gates, gate, log_a, bias, beta, valid=None):
    """The log decay and the write gate `gates` forms from its pre-activations, in their dtype (`gate_law`
    in XLA: its exp accurate, torch's softplus Dew's one). `log_a` broadcasts against `gate` as it is given
    (a decay a key dimension's `[Hv, 1]`). Where `valid` marks a token or row absent (`gate`'s leading axes),
    its gates are formed from zeros, its head's rate and bias among them, each in its own dtype, so no absent
    one forms the rate's exponential (a rate of `exp(100)` beside an absent token's zero cotangent was NaN in
    its gradient: trains 1473's and 1474's reviews); its caller keeps its memory."""
    if valid is not None:
        def kept(x, like):
            present = jnp.reshape(valid, (*jnp.shape(valid), *(1,) * (jnp.ndim(like) - jnp.ndim(valid))))
            return jnp.where(present, x, jnp.zeros((), x.dtype))

        log_a, gate, bias = (kept(x, gate) for x in (log_a, gate, bias))
        beta = None if beta is None else kept(beta, beta)
    return gate_law(gates, gate, log_a, bias, beta, exp=accurate_exp, softplus_of=softplus,
                    logistic_of=logistic)


ROW = {"rows": True}
"""A field's metadata where it holds an entry a row (`Step`'s; the decode step shards those over the rows,
`step`)."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class Gated:
    """The operands the hooks read beside the queries, keys and values, a decode token's (`Step`) and a
    chunked sequence's (`recurrence_chunk.Chunk`) alike, each None where its hook is off: the log decay, the
    gates' pre-activations, the write gate, the skip's `D`, the epilogue's gate and weight, a rated decay's
    rate, the readout's weight of the token's own write (`Hooks.own_weight`), and the state's turn of its key
    pairs (`Hooks.turns`, `[..., Hv, turns]`). A value kind the hooks gain is a field here, an entry a row
    where its metadata says so (`ROW`)."""
    log_decay: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    gate: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    log_a: jax.Array | None = None
    bias: jax.Array | None = None
    beta: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    skip: jax.Array | None = None
    z: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    weight: jax.Array | None = None
    rate: jax.Array | None = None
    own: jax.Array | None = None
    turn: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    erase_key: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    erase_read: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    value_decay: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    momentum_decay: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    """A coupled momentum's log decay a value head's (`Hooks.coupled`), `[..., Hv]`."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Step(Gated):
    """A decode token's operands, each `[rows, ...]`; a hook's are None where it is off.

    Without a conv, `query` and `key` `[rows, Hk, Dk]` and `value` `[rows, Hv, Dv]` (the query scaled unless
    the hooks' l2 norm scales it); with one, `token` `[rows, C]`, `held` `[rows, K - 1, C]` and `taps` `[C,
    K]`, and `conv_bias` `[C]` where the conv has a bias. `log_decay` is `[rows, Hv]` (scalar) or `[rows, Hv,
    Dk]` (vector), or with the gates `gate` `[rows, Hv]`, `log_a` and `bias` `[Hv]`. `beta` `[rows, Hv]` is
    the write gate (a raw beta with the gates), `skip` `[Hv]` the skip's `D`, `z` `[rows, Hv, Dv]` and
    `weight` `[Dv]` the epilogue's, `rate` `[Hv]` a rated decay's, at most zero (`Hooks.rated`), `own`
    `[Hv, Dk]` the readout's weight of the token's own write (`Hooks.own_weight`). Under `Hooks.substeps`
    (DeltaProduct's) `key`, `value` and `beta` hold the token's `m` updates on an axis of their own, `[rows,
    m, ...]`. `state` is
    `[rows, Hv, Dk, Dv]`, fp32 or bf16 (rounded by `round_to_bf16`), or wider for the reference. `active`
    `[rows]` marks the rows that draw. A pytree of its arrays, so it crosses `jit` and a transformation as a
    token's operands do; the `Hooks` are its static form. Its fields are the decode launch's operands
    (`templates.recurrence.step`), those an entry a row marked (`ROW`)."""
    state: jax.Array = dataclasses.field(metadata=ROW)
    query: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    key: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    value: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    token: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    held: jax.Array | None = dataclasses.field(default=None, metadata=ROW)
    taps: jax.Array | None = None
    conv_bias: jax.Array | None = None
    active: jax.Array | None = dataclasses.field(default=None, metadata=ROW)


def _pieces(value_heads: int, key_width: int, value_width: int, channels: int):
    """The key heads a conv token holds, from its channels: queries and keys `Hk Dk` each, values
    `Hv Dv`."""
    key_heads = (channels - value_heads * value_width) // (2 * key_width)
    whole = 2 * key_heads * key_width + value_heads * value_width
    if key_heads <= 0 or value_heads % key_heads or whole != channels:
        raise ValueError(f'{channels} conv channels are not queries and keys of {key_width} and values of '
                         f'{value_width} over {value_heads} value heads')
    return key_heads


def _names(hooks: Hooks) -> tuple[str, ...]:
    """The `Step` operands a launch reads, in its order, after `active`; `state` last."""
    streams = (('token', 'held', 'taps', *('conv_bias',) * hooks.conv.bias) if hooks.conv is not None
               else ('query', 'key', 'value'))
    if hooks.gates is not None:
        gates = ('gate', *('beta',) * (hooks.gates.write == 'sigmoid'), 'log_a', 'bias')
    elif hooks.rated:
        gates = ('rate', 'beta')
    else:
        gates = ('log_decay',) * (hooks.decay != 'none') + ('beta',) * hooks.gated_write
    erasing = (('erase_key', 'erase_read') if hooks.erase in ('untied', 'additive')
               else ('erase_read',) if hooks.erase == 'read' else ())
    if hooks.coupled is not None:
        erasing = (*('erase_key',) * (hooks.erase == 'untied'), 'momentum_decay')
    return (*streams, *gates, *erasing, *('value_decay',) * hooks.value_decay, *('turn',) * bool(hooks.turns),
            *('own',) * hooks.own_weight,
            *('skip',) * hooks.skip,
            *('z', 'weight') * (hooks.output is not None), 'state')


def read(hooks: Hooks, operands, *, optional: tuple[str, ...] = ()) -> dict:
    """The operands `hooks` read (`_names`) from a `Step` or a chunked op's operands
    (`recurrence_chunk.Chunk`), by name, each held but those `optional` leaves out, else a ValueError
    naming those it lacks."""
    given = {name: getattr(operands, name) for name in _names(hooks)}
    missing = [name for name, array in given.items() if array is None and name not in optional]
    if missing:
        raise ValueError(f"{hooks} reads {', '.join(missing)}, which its operands do not hold")
    return {name: array for name, array in given.items() if array is not None}


def _activated(pre, conv: Conv):
    """The conv's sums `pre` activated as `conv` says: SiLU, or as they are."""
    return pre if conv.activation is None else silu(pre)


def conv_pieces(conv: Conv, key_heads: int, value_heads: int, key_width: int,
                value_width: int) -> dict[str, tuple[int, int, int]]:
    """Each stream's `(first channel, heads, width)` in a conv's channels, in its `order`: the queries and
    keys `Hk` heads of `Dk`, the values `Hv` of `Dv`."""
    shapes = {'q': (key_heads, key_width), 'k': (key_heads, key_width), 'v': (value_heads, value_width)}
    found, first = {}, 0
    for name in conv.order:
        heads, width = shapes[name]
        found[name] = (first, heads, width)
        first += heads * width
    return found


def _split(convolved, conv: Conv, key_heads: int, value_heads: int, key_width: int, value_width: int):
    """A conv's channels `[rows, C]` as the queries and keys `[rows, Hk, Dk]` and the values `[rows, Hv,
    Dv]` they hold (`conv_pieces`): the one splitter the reference's conv and its one-tap form share."""
    leading = convolved.shape[:-1]
    pieces = conv_pieces(conv, key_heads, value_heads, key_width, value_width)
    return tuple(convolved[..., first:first + heads * width].reshape(*leading, heads, width)
                 for first, heads, width in (pieces[name] for name in 'qkv'))


def _prologue(hooks: Hooks, given: dict, work):
    """The reference's queries `[rows, Hv, Dk]`, keys, values `[rows, Hv, Dv]`, each in `work`, and
    the moved history (None without a conv): the conv's sums in `work` over the history rounded to
    the token's dtype, the activation, the l2 norm, the key heads repeated over their value heads."""
    value_heads, key_width, value_width = given['state'].shape[1:]
    history = None
    if hooks.conv is not None:
        token, held = given['token'], given['held']
        key_heads = _pieces(value_heads, key_width, value_width, token.shape[-1])
        window = jnp.concatenate([held.astype(token.dtype), token[:, None]], axis=1).astype(work)
        taps, width = given['taps'].astype(work), window.shape[1]
        # Each tap's inputs a slice of the window and its weights a column of the taps, the conv's one
        # multiply and add a tap.
        # A conv's bias spread at each row's token (`short_conv.conv_bias`).
        bias = (short_conv.conv_bias(given['conv_bias'].astype(work), (token.shape[0], 1))
                if hooks.conv.bias else None)
        pre = short_conv.preactivation([window[:, tap:tap + 1] for tap in range(width)],
                                       [taps[:, tap] for tap in range(width)], bias)[:, 0]
        query, key, value = _split(_activated(pre, hooks.conv), hooks.conv, key_heads, value_heads,
                                   key_width, value_width)
        # The history and the token, then all but the oldest: a one-tap conv holds none.
        history = jnp.concatenate([held, token[:, None].astype(held.dtype)], axis=1)[:, 1:]
    else:
        query, key, value = (given[name].astype(work) for name in ('query', 'key', 'value'))
    if hooks.l2norm:
        query, key = (l2norm(x) for x in (query, key))
        query = query * (key_width ** -0.5 if hooks.scale is None else hooks.scale)
    elif hooks.scale is not None:
        query = query * hooks.scale
    group = value_heads // query.shape[1]
    query, key = (jnp.repeat(x, group, axis=1) for x in (query, key))
    return query, key, value, history


def log_gates(hooks: Hooks, given: dict, work, valid=None):
    """The log decay and the write gate, each in `work`, from the operands `given` by name (`read`): the
    gates' (`gated`), a rated decay's (the rate times the write gate), or as given; None for a decay
    or a write gate the hooks have not, an absent token's or row's (`valid`) gates formed from zeros
    (`gated`)."""
    if hooks.gates is not None:
        beta = given['beta'].astype(work) if hooks.gates.write == 'sigmoid' else None
        # A head's rate over each of its key dimensions' gates, in `work` as every gate operand.
        log_a = given['log_a'].astype(work)
        log_a = log_a[..., None] if hooks.decay == 'vector' else log_a
        gate, bias = given['gate'].astype(work), given['bias'].astype(work)
        return gated(hooks.gates, gate, log_a, bias, beta, valid)
    if hooks.rated:
        beta = given['beta'].astype(work)
        return given['rate'].astype(work) * beta, beta
    return (None if hooks.decay == 'none' else given['log_decay'].astype(work),
            given['beta'].astype(work) if hooks.gated_write else None)


def skipped(hooks: Hooks, out, value, given: dict, work):
    """An output `[..., Hv, Dv]` in `work` with the skip `D v` added where the hooks have one
    (`skip_added`)."""
    return skip_added(out, given['skip'], value, work) if hooks.skip else out


def skip_added(out, skip, value, work):
    """An output `[..., Hv, Dv]` in `work` with the skip `D v` added (`_skip`), `D` `[Hv]` against values
    `[..., Hv, Dv]`, each in `work`: the chunked op's epilogue's and a layer's adding its own skip
    (Mamba-3's), one owner of the skip's product and its gradient's sum."""
    return out + _skip(skip.astype(work), value.astype(work))


def _skip_product(skip, value):
    """`D v`: the skip `D` `[Hv]` against values `[..., Hv, Dv]`."""
    return skip[:, None] * value


def _skip_forward(skip, value):
    return _skip_product(skip, value), (skip, value)


def _skip_backward(saved, operands, grad, live):
    del operands
    skip, value = saved
    # Each token's products summed over its values, then over the tokens; placed as `D` is where an Explicit
    # axis splits the rows it sums (a data-parallel layout's hybrid).
    tokens = jnp.sum(grad * value, axis=-1)
    summed = placed_like(fp32_sum(tokens, tuple(range(value.ndim - 2))), skip)
    # `D`'s gradient formed in its dtype before the value's cotangent leaves (row 6027).
    d_value, d_skip = with_gradients_formed((grad * skip[:, None]).astype(value.dtype),
                                            summed.astype(skip.dtype))
    return tuple((d_skip, d_value)[index] for index in live)


_skip = bind(Statement("test_the_decode_step_holds_every_order", meaning=_skip_product),
             Realization(_skip_product, forward=_skip_forward, pulled=_skip_backward))
"""`D v` (`_skip_product`) bound by its meaning (`derivatives.bind`), its first-order reverse its own
(`_skip_backward`), forward mode and every higher order the product's: its gradient in `D` a bias's, each
token's products summed over its values and those sums over the tokens by the backend's reduction
(`precision.fp32_sum`, a CPU's in float64 where Dew's tests widen its arithmetic), the template's own form
(`mainloop_backward._summed_skip`: a token's value columns, then its tokens, by the backend's reduction
under the fast forms and in two bands joined compensated under the accurate forms): neither held to
a finer sum than its own. XLA:CPU's reduction of every product at once, or a contraction of them in fp32,
rounds with the tokens summed (Mamba2's rated decay, test_recurrence_stability; a MIMO call through the TPU
route, test_ssd_kernel's turned calls). A custom VJP alone refused `jax.jvp` through a decode step's
reference."""


def normed(hooks: Hooks, out, given: dict, work, *, dtype=None, axes=None):
    """An output `[..., Hv, Dv]` in `work` through the epilogue's gated RMS norm where the hooks have one
    (`output_normed`), in `dtype` (`work` where None), `axes` its logical axes (`output_normed`'s)."""
    dtype = work if dtype is None else dtype
    if hooks.output is None:
        return out.astype(dtype)
    return output_normed(hooks.output, out, given['z'], given['weight'], dtype, work, axes=axes)


def _gates(hooks: Hooks, given: dict, work, key_width: int, active=None):
    """The reference's decay `[rows, Hv, Dk]` per key dimension, `[rows, Hv, 1]` a head's (none's one), and
    write gate `[rows, Hv]`, an idle row's (`active`) gates formed from zeros (`log_gates`)."""
    g, beta = log_gates(hooks, given, work, valid=None if active is None else jnp.asarray(active, bool))
    rows, heads = given['state'].shape[:2]
    if g is None:
        decay = jnp.ones((rows, heads, 1), work)
    else:
        decay = accurate_exp(g)
        decay = (decay[..., None] if hooks.decay == 'scalar'
                 else jnp.broadcast_to(decay, (rows, heads, key_width)))
    write = jnp.ones((rows, heads), work) if beta is None else beta
    return decay, write


def step_reference(hooks: Hooks, operands: Step, *, dtype=None):
    """`(output [rows, Hv, Dv], history' or None, state')` of a decode token, in XLA: each piece of
    arithmetic in at least fp32 (float64 operands in float64), the state held as it came (bf16
    rounded by `round_to_bf16`), the output in `dtype` (the value's or the token's without it)."""
    if hooks.ranks > 1:
        raise NotImplementedError(f"a decode token of {hooks.ranks} ranks: a token's step takes one op "
                                  "token, its ranks the caller's (Mamba-3's `step_mamba3`)")
    given = read(hooks, operands)
    state = given['state']
    operand = given['token' if hooks.conv is not None else 'value'].dtype
    work = at_least_fp32(jnp.promote_types(operand, state.dtype))
    key_width = state.shape[2]
    if hooks.substeps > 1:
        out, key, value, updated = _substeps(hooks, given, work)
        history = None
    elif hooks.coupled is not None:
        out, updated, key, value, history = _momentum_step(hooks, given, work)
    elif hooks.erase == 'values':
        query, key, value, history = _prologue(hooks, given, work)
        out, updated = _values_erased(hooks, given, state.astype(work), query, key, value, work)
    else:
        query, key, value, history = _prologue(hooks, given, work)
        decay, write = _gates(hooks, given, work, key_width, operands.active)
        own = given['own'].astype(work) if hooks.own_weight else None
        turn = given['turn'].astype(work) if hooks.turns else None
        out, updated = update(state.astype(work), query, key, value, decay, write[..., None],
                              delta=hooks.delta, reads=hooks.reads, own=own, turn=turn,
                              erase=_erasing(hooks, given, work), additive=hooks.erase == 'additive',
                              across=accurate_exp(given['value_decay'].astype(work)) if hooks.value_decay
                              else None, reader=_reader(hooks, given, work))
    # A form rounding its normalized rows rounds them to the token's output dtype, as the launch does.
    rounding = hooks.output is not None and hooks.output.rounded
    out = normed(hooks, skipped(hooks, out, value, given, work), given, work,
                 dtype=(operand if dtype is None else dtype) if rounding else None)
    # A pair's keys and values salt both its states alike (`round_to_bf16`).
    paired = hooks.coupled is not None
    held = _held(updated, key[:, :, None] if paired else key, value[:, :, None] if paired else value,
                 state.dtype)
    if operands.active is not None:
        active = jnp.asarray(operands.active, bool)
        held = jnp.where(active.reshape(-1, *([1] * (held.ndim - 1))), held, state)
        out = jnp.where(active[:, None, None], out, 0.0)
        if history is not None:
            history = jnp.where(active[:, None, None], history, given['held'])
    return out.astype(operand if dtype is None else dtype), history, held


def _substeps(hooks: Hooks, given: dict, work):
    """A decode token's `hooks.substeps` delta-rule updates in turn (`Hooks.substeps`, DeltaProduct's) in
    `work`, the state held there between them (`_substep`). `(output, last keys, last values, state)`, the
    output the state after the last read by the query."""
    counts = {name: given[name].shape[1] for name in ('key', 'value', 'beta') if name in given}
    if any(count != hooks.substeps for count in counts.values()):
        raise ValueError(f"a token of {hooks.substeps} updates takes keys, values and write gates of "
                         f"{hooks.substeps} each, not {counts}")
    found = _substep(hooks, given, work, given['state'].astype(work), 0)
    for substep in range(1, hooks.substeps):
        found = _substep(hooks, given, work, found[3], substep)
    return found


def _substep(hooks: Hooks, given: dict, work, state, substep: int):
    """One of a decode token's delta-rule updates (`_substeps`) on `state`: its keys, values and write gates
    `given`'s at `substep`, its decay the token's on the first alone. `(output, keys, values, state)`."""
    taken = {**given, **{name: given[name][:, substep] for name in ('key', 'value', 'beta') if name in given}}
    if substep and 'log_decay' in given:
        taken['log_decay'] = jnp.zeros_like(given['log_decay'])
    query, key, value, _ = _prologue(hooks, taken, work)
    decay, write = _gates(hooks, taken, work, state.shape[2])
    out, state = update(state, query, key, value, decay, write[..., None], delta=True, reads='after')
    return out, key, value, state


def _momentum_step(hooks: Hooks, given: dict, work):
    """A decode token of a coupled momentum (`Hooks.coupled` 'momentum') in `work` on its pair `[rows, Hv, 2,
    Dk, Dv]`, the memory then the momentum: the erase key's read of the memory less the values, `w = p^T S -
    v`, gathered into the momentum, `M' = mu M + k w^T`, the memory stepping along it, `S' = alpha S - beta
    M'`, read `q^T S'` (fla's recurrent_momentum_delta_rule_ref). `(output, state', keys, values,
    history)`."""
    state = given['state'].astype(work)
    memory, momentum = state[:, :, 0], state[:, :, 1]
    query, key, value, history = _prologue(hooks, {**given, 'state': given['state'][:, :, 0]}, work)
    erase = key
    if hooks.erase == 'untied':
        group = value.shape[1] // given['erase_key'].shape[1]
        erase = jnp.repeat(given['erase_key'].astype(work), group, axis=1)
    alpha, mu = (accurate_exp(given[name].astype(work))[..., None, None]
                 for name in ('log_decay', 'momentum_decay'))
    error = jnp.sum(erase[..., :, None] * memory, axis=-2) - value
    momentum = mu * momentum + key[..., :, None] * error[..., None, :]
    memory = alpha * memory - given['beta'].astype(work)[..., None, None] * momentum
    out = jnp.sum(query[..., :, None] * memory, axis=-2)
    return out, jnp.stack([memory, momentum], axis=2), key, value, history


def _erasing(hooks: Hooks, given: dict, work):
    """A decode token's erase vectors `(a, b)` `[rows, Hv, Dk]` (`Hooks.erase` 'untied' or 'additive'), in
    `work`, each key head's over its value heads as the keys are (`_prologue`); None for the keys' own."""
    if hooks.erase not in ('untied', 'additive'):
        return None
    group = given['state'].shape[1] // given['erase_key'].shape[1]
    return tuple(jnp.repeat(given[name].astype(work), group, axis=1) for name in ('erase_key', 'erase_read'))


def _reader(hooks: Hooks, given: dict, work):
    """A decode token's read vector `b` `[rows, Hv, Dk]` (`Hooks.erase` 'read'), in `work`, each key head's
    over its value heads as the keys are; None for the keys' own."""
    if hooks.erase != 'read':
        return None
    group = given['state'].shape[1] // given['erase_read'].shape[1]
    return jnp.repeat(given['erase_read'].astype(work), group, axis=1)


def _values_erased(hooks: Hooks, given: dict, state, query, key, value, work):
    """A decode token of Oja's rule (`Hooks.erase` 'values'), in `work`: on the transposed state `S^T`, the
    delta rule of keys `v`, values `k` and a decay along its keys, the token's `log_decay` `[rows, Hv, Dv]`
    (a head's `[rows, Hv]` where scalar), read along the transposed state's values, `S'^T q`.
    `(output, state')`. The gated correction `beta k - beta (v^T D S^T)`, `S D` read once as the token reads
    it: under the fast forms the gate times one difference, its read at the run's precision summed in fp32
    (`precision.computed_einsum`); under the accurate forms
    (`generation.exact_sums`) one exact sum of its exact terms (`aligned.aligned_sum`), rounded once:
    corrected ungated, `k - v^T D S^T` passed fp32's largest at a memory of -2^127 and a key of 2^127 under a
    gate of 1/4, whose memory and output stay -2^126; gated before its sum, `beta v` lost a value of 2^-60
    under a gate of 2^-100 to underflow; gated after it, four values of 1/2 read a memory of 2^127 as 2^128,
    where the gated read of 1/4 is 2^126. There the gate's gradient sums its write's and its erase's exactly:
    apart, each rounded, a key of 2^30 and a read of 2^30 + 1 cancelled to zero where it is -1/2."""
    if hooks.decay == 'none':
        decay = jnp.ones(value.shape, work)
    else:
        decay = accurate_exp(given['log_decay'].astype(work))
        decay = jnp.broadcast_to(decay[..., None] if hooks.decay == 'scalar' else decay, value.shape)
    decayed = decay[..., :, None] * jnp.swapaxes(state, -1, -2)
    gate = given['beta'].astype(work)[..., None, None]
    if generation.exact_sums():
        # The gate one factor of both terms, so its gradient is one aligned sum of theirs.
        terms = [(gate, key[..., None, :]), (gate, -value[..., :, None], decayed)]
        corrected = aligned_sum(terms, axis=-2)[..., 0, :]
    else:
        read = computed_einsum('...v,...vk->...k', value, decayed, dtype=work)
        corrected = gate[..., 0] * (key - read)
    transposed = decayed + value[..., :, None] * corrected[..., None, :]
    return jnp.sum(transposed * query[..., None, :], axis=-1), jnp.swapaxes(transposed, -1, -2)


def _untapped(hooks: Hooks, conv: Conv, operands: Step, given: dict) -> tuple[Hooks, Step]:
    """A one-tap `conv`'s tokens (a decode token's `[rows, C]`, or a staged call's `[rows, S, C]`) scaled
    by the taps and activated in at least fp32, as the launch's prologue sums one term, kept in that
    precision as the prologue keeps it: the hooks and operands of the launch without a conv that steps
    them, their history none, no token's depending on another's."""
    token = given['token']
    value_heads, key_width, value_width = given['state'].shape[1:]
    key_heads = _pieces(value_heads, key_width, value_width, token.shape[-1])
    work = at_least_fp32(token.dtype)
    pre = token.astype(work) * given['taps'][:, 0].astype(work)
    if conv.bias:
        pre = pre + short_conv.conv_bias(given['conv_bias'].astype(work), token.shape[:-1])
    query, key, value = _split(_activated(pre, conv), conv, key_heads, value_heads, key_width, value_width)
    return dataclasses.replace(hooks, conv=None), dataclasses.replace(
        operands, token=None, held=None, taps=None, conv_bias=None, query=query, key=key, value=value)


def _one_tap(hooks: Hooks, conv: Conv, operands: Step, given: dict, dtype, *, outputs: bool = True):
    """`step` of a one-tap `conv` (`_untapped`), then the launch without a conv, the output in the token's
    dtype unless `dtype` names another, the empty history returned as it came; without `outputs` (a fold's),
    the state-only launch and no output."""
    bare, unconvolved = _untapped(hooks, conv, operands, given)
    # The launch alone: the outer binding (`step`, `steps`) owns its meaning.
    out, _, state = _launched(bare, unconvolved, dtype=given['token'].dtype if dtype is None else dtype,
                              outputs=outputs)
    return out, given['held'], state


def step(hooks: Hooks, operands: Step, *, dtype=None, kernel: str | None = None):
    """`(output [rows, Hv, Dv], history' or None, state')` of a decode token in one launch
    (`templates.recurrence.step` or `rime.recurrence_step`), `step_reference`'s arithmetic: the output in
    `dtype` (the value's, or the token's with a conv), the history in its dtype, the state as it is held
    and updated in place where the caller lets it go. A row `active` marks False keeps its history and
    state, its output zeros. A one-tap conv holds no history, so its token is a channel-wise scale: it is
    taken here and the launch steps the queries, keys and values it makes. Bound as a launch of
    `step_reference` (`derivatives.bind`), the launch having no derivative of its own: its every derivative
    the reference's, however a jit, a scan or a remat staged it (row 2395), its reverse mode the binder's
    (its parameters read once the cotangent has arrived, the rows' cotangents leaving with the parameters'
    gradients formed, its routes' sums wide), its operands the token's rows and its parameters (`_parted`)."""
    if hooks.ranks > 1:
        raise NotImplementedError(f"a decode token of {hooks.ranks} ranks: a token's step takes one op "
                                  "token, its ranks the caller's (Mamba-3's `step_mamba3`)")
    if _referenced(hooks):
        launched = functools.partial(step_reference, hooks, dtype=dtype)
    else:
        launched = functools.partial(_launched, hooks, dtype=dtype, kernel=kernel)

    def portable(rows, parameters):
        return step_reference(hooks, _joined(rows, parameters), dtype=dtype)

    stepped = bind(Statement("test_the_decode_step_holds_every_order", meaning=portable),
                   Realization(lambda rows, parameters: launched(_joined(rows, parameters)), launch=True))
    return stepped(*_parted(operands))


ENTERING = ('state', 'held')
"""The operands of a token that enter it from the ones before, not its own: its state and its history."""


def steps(hooks: Hooks, operands: Step, *, dtype=None, last: bool = False, outputs: bool = True,
          kernel: str | None = None):
    """`(output [rows, S, Hv, Dv], histories [S, rows, K - 1, C] or None, states [S, rows, Hv, Dk, Dv])` of
    `S` decode tokens in turn, a speculative block's one verify (`kv_cache.staged`): `step`'s operands, each
    token's own on an axis after the rows (its `active` `[rows, S]`) and the first's `ENTERING` as `step`
    takes them, the history and the state after each token as the cache holds them, which the next enters
    with; with `last`, those after the last token alone (`[rows, K - 1, C]`, `[rows, Hv, Dk, Dv]`), an idle
    token's leaving them as they were: what a row keeps of its accepted tokens (`folded`). One launch where
    a program of the template's step holds its block of the state in shared memory
    (`templates.recurrence.step.steps`), the state read once whatever `S` and, with `last`, written once,
    else a launch a token, each token's bits `step`'s either way; without `outputs` (a fold, `last`), the
    output None, which the launch neither norms nor stores. Rime's staged step takes them first where it
    admits them, unless the template is named (`kernel` 'step', as `step` names it); with Rime's decode named
    (`kernel` 'rime') a call its staged step does not take steps a token at a time on Rime's plain step, the
    form its selector admitted (a width-one verify's), not the template. Bound as `step` is, its meaning
    `step_reference` a token at a time."""
    if hooks.ranks > 1:
        raise NotImplementedError(f"decode tokens of {hooks.ranks} ranks: a token's step takes one op token, "
                                  "its ranks the caller's (Mamba-3's `step_mamba3`)")

    def portable(rows, parameters):
        return _in_turn(functools.partial(step_reference, hooks, dtype=dtype), _joined(rows, parameters),
                        last=last, outputs=outputs)

    def launched(rows, parameters):
        given = _joined(rows, parameters)
        if _referenced(hooks):
            return portable(rows, parameters)
        held = given.held
        if hooks.conv is not None and held is not None and held.shape[1] == 0:
            # A one-tap conv's every token scaled first (`_untapped`), no history between them: the call's
            # tokens stepped as one call without a conv, in one launch where it holds (row 19462: each token
            # a launch of its own, its state read and written a token).
            taken = read(hooks, given)
            bare, unconvolved = _untapped(hooks, hooks.conv, given, taken)
            out, _, state = _stepped_tokens(bare, unconvolved, dtype=taken['token'].dtype if dtype is None
                                            else dtype, last=last, outputs=outputs, kernel=kernel)
            histories = held if last else jnp.broadcast_to(held, (state.shape[0], *held.shape))
            return out, histories, state
        return _stepped_tokens(hooks, given, dtype=dtype, last=last, outputs=outputs, kernel=kernel)

    stepped = bind(Statement("test_the_decode_step_holds_every_order", meaning=portable),
                   Realization(launched, launch=True))
    return stepped(*_parted(operands))


def _stepped_tokens(hooks: Hooks, given: Step, *, dtype, last: bool, outputs: bool,
                    kernel: str | None) -> tuple[jax.Array | None, jax.Array | None, jax.Array]:
    """`steps`' launches of `given`: one over every token where Rime's staged step takes them
    (`_rime_staged`, unless the template is named, `kernel` 'step') or, Rime's decode not named, a program's
    shared memory holds its block of the state (`_held_whole`), else a launch a token (`_in_turn`) on the
    named kernel."""
    staged = None if kernel == 'step' else _rime_staged(hooks, _staged_call(hooks, given), dtype, last=last,
                                                         outputs=outputs)
    if staged is not None or (kernel != 'rime' and _held_whole(hooks, given)):
        return _launched(hooks, given, dtype=dtype, tokens=True, last=last, outputs=outputs, staged=staged)
    # A token at a time on the named kernel: Rime's plain step writes its token's output whatever the call
    # reads of it (a fold reads none).
    one = functools.partial(_launched, hooks, dtype=dtype, outputs=outputs or kernel == 'rime', kernel=kernel)
    return _in_turn(one, given, last=last, outputs=outputs)


def _in_turn(stepped, operands: Step, *, last: bool = False,
             outputs: bool = True) -> tuple[jax.Array | None, jax.Array | None, jax.Array]:
    """`steps`' outputs of `operands`, `stepped` a token at a time from what the one before it left: the
    history and the state after each token, or after the last alone (`last`), carried and not stacked; the
    output None without `outputs`."""
    own = {field.name: jnp.moveaxis(operand, 1, 0) for field in dataclasses.fields(operands)
           if field.metadata == ROW and field.name not in ENTERING
           and (operand := getattr(operands, field.name)) is not None}

    def one(entering, token):
        state, held = entering
        out, held, state = stepped(dataclasses.replace(operands, state=state, held=held, **token))
        each = {'out': out} if outputs else {}
        return (state, held), (each if last else {**each, 'held': held, 'state': state})

    (state, held), stacked = jax.lax.scan(one, (operands.state, operands.held), own)
    out = jnp.moveaxis(stacked['out'], 0, 1) if outputs else None
    return (out, held, state) if last else (out, stacked['held'], stacked['state'])


def _held_whole(hooks: Hooks, operands: Step) -> bool:
    """Whether several tokens run in one launch (`templates.recurrence.step.holds`): over a state whose block
    a program's shared memory holds, a conv's history beside it (a one-tap conv's scaled before, none)."""
    from .templates.recurrence import mainloop, step as template

    _, interpret = mainloop.issued(jnp.float32)
    return template.holds(hooks, operands.state.shape, operands.state.dtype, interpret=interpret)


def _referenced(hooks: Hooks) -> bool:
    """Whether a decode token's launch is the reference (`step_reference`): the template's step turns no
    state (`Hooks.turns`), takes one update a token (`Hooks.substeps`) and the delta rule's own erase beside
    a decay along the keys alone (`Hooks.erase`, `Hooks.value_decay`)."""
    return bool(hooks.turns or hooks.substeps > 1 or hooks.erase != 'tied' or hooks.value_decay
                or hooks.coupled is not None)


def _parted(operands: Step) -> tuple[Step, Step]:
    """A token's operands as a launch takes them (`derivatives.bind`'s, its parameters last): its rows' (each
    field a row marks, `ROW`) and its parameters' (the taps, the gates' `log_a` and bias, the skip's `D`, the
    epilogue's weight, a rate), each the token's fields with the other's None."""
    rows = {field.name for field in dataclasses.fields(operands) if field.metadata == ROW}
    return (dataclasses.replace(operands, **{field.name: None for field in dataclasses.fields(operands)
                                             if field.name not in rows}),
            dataclasses.replace(operands, **dict.fromkeys(rows)))


def _joined(rows: Step, parameters: Step) -> Step:
    """A token's operands from its rows' and its parameters' (`_parted`)."""
    return dataclasses.replace(rows, **{field.name: getattr(parameters, field.name)
                                        for field in dataclasses.fields(parameters)
                                        if field.metadata != ROW})


def _rime_update(hooks: Hooks) -> bool:
    """Whether Rime's decode steps state `hooks`' update: one a token of the delta rule's own erase (or none)
    beside a decay along the keys alone, its readout after it, of one rank and no own write's weight. A write
    gate without the delta rule (Mamba-2's step) the staged step reads (`StagedStep.has_write_gate`), the
    plain step none (`rime_step_declined`)."""
    return not (_referenced(hooks) or hooks.reads != 'after' or hooks.own_weight or hooks.ranks != 1)


def _rime_decay(hooks: Hooks) -> str:
    """The decay's kind as Rime's recurrences name it."""
    return {'none': 'none', 'scalar': 'per_head', 'vector': 'per_key_dim'}[hooks.decay]


def _base2(log_decay: jax.Array) -> jax.Array:
    """A natural log decay as Rime's recurrences take it, base 2 in fp32 (their `ex2.approx.f32`)."""
    return (log_decay * jnp.float32(1.0 / math.log(2.0))).astype(jnp.float32)


def rime_token_declined(hooks: Hooks, state_shape: tuple[int, ...], state_dtype, io_dtype, sm: str, *,
                        tokens: int = 1) -> str | None:
    """Why Rime's staged step on `sm` does not take a call of `tokens` decode tokens of `hooks` without a conv
    over a state of `state_shape` and `state_dtype`, its queries, keys and values in `io_dtype` (its last
    state kept, a verify's); None where it does: its form where `rime.recurrence_step` plans none (a bf16
    state's, several tokens')."""
    rows, heads, key_width, value_width = state_shape
    token = (rows, tokens, heads)
    streams = tuple(jax.ShapeDtypeStruct((*token, width), io_dtype)
                    for width in (key_width, key_width, value_width))
    call = _StagedCall(streams, jax.ShapeDtypeStruct(state_shape, state_dtype))
    form = _rime_staged_form(hooks, call, None, last=True, outputs=True)
    return "its hooks form no staged step" if form is None else _staged_declined(call, form, sm)


def rime_step_declined(hooks: Hooks, state_shape: tuple[int, ...], state_dtype, io_dtype,
                       sm: str) -> str | None:
    """Why `rime.recurrence_step` does not step a token of `hooks` over a state of `state_shape` and
    `state_dtype` on `sm`, its queries, keys and values in `io_dtype`: a form it states none of, or its
    planner's reason (`rows_dispatch.recurrence_step_declined`); None where it does."""
    from dew._rime import rows_dispatch as _rime_rows

    if (hooks.conv is not None or hooks.output is not None or not _rime_update(hooks)
            or (hooks.gated_write and not hooks.delta)):
        return "its hooks are no update the plain step states"
    if jnp.dtype(state_dtype) != jnp.float32 or len(state_shape) != 4:
        return f"its state {state_shape} of {jnp.dtype(state_dtype)} is no fp32 [rows, heads, keys, values]"
    step_dtype = jnp.float32 if (hooks.l2norm or hooks.scale is not None) else io_dtype
    tag = _rime_rows.io_dtype_tag(step_dtype)
    if tag is None:
        return f"its tokens' {jnp.dtype(step_dtype)} is no dtype the step reads"
    batch, heads, key_dim, value_dim = state_shape
    return _rime_rows.recurrence_step_declined(
        sm, batch, heads, key_dim, value_dim, tag,
        decay=_rime_decay(hooks), delta_rule=hooks.delta, has_skip=hooks.skip)


type _Shaped = jax.Array | jax.ShapeDtypeStruct
"""An operand or its shape alone (`_StagedCall`)."""


class _StagedCall(NamedTuple):
    """What `rime.recurrence_step_staged`'s form reads of a call (`_rime_staged_form`), each operand an array
    or its shape: its streams `[rows, S, ...]` (a conv's token, else the queries, keys and values), its
    state, a conv's history, taps and bias, the gated norm's gate and weight, whether it marks its tokens'
    activity, and the gates' pre-activation and write gate."""

    streams: tuple[_Shaped, ...]
    state: _Shaped
    held: _Shaped | None = None
    taps: _Shaped | None = None
    conv_bias: _Shaped | None = None
    z: _Shaped | None = None
    weight: _Shaped | None = None
    active: bool = False
    gate: _Shaped | None = None
    beta: _Shaped | None = None


def _staged_call(hooks: Hooks, operands: Step) -> _StagedCall | None:
    """`operands`' tokens, each on an axis after the rows (`steps`'), as Rime's staged step's form reads
    them, None where they hold no stream the hooks read."""
    if hooks.conv is not None:
        if operands.token is None:
            return None
        streams: tuple[_Shaped, ...] = (operands.token,)
    elif operands.query is None or operands.key is None or operands.value is None:
        return None
    else:
        streams = (operands.query, operands.key, operands.value)
    return _StagedCall(streams, operands.state, operands.held, operands.taps, operands.conv_bias, operands.z,
                       operands.weight, operands.active is not None, operands.gate, operands.beta)


def _rime_tag(operand: _Shaped | None) -> str | None:
    """`operand`'s dtype as Rime's emitters tag it, None for none or one they take none of."""
    from dew._rime import rows_dispatch as _rime_rows

    return None if operand is None else _rime_rows.io_dtype_tag(operand.dtype)


def _rime_staged_form(hooks: Hooks, call: _StagedCall, dtype, *, last: bool,
                      outputs: bool) -> "StagedStep | None":
    """`rime.recurrence_step_staged`'s form of a `call` under `hooks`, the output in `dtype` (the tokens'
    where None): its operands' dtype tags and its attributes (`rows_dispatch.StagedStep`), which its emission
    and its planner's admission read alike; the state and history written once after the last token where
    the call keeps the last alone (`last`, a verify's and a commit's, `last_only`), and no output or norm
    where it reads none (a fold's, `outputs`, `has_output`). None where those state none of the call: an
    update Rime's step does not take (`_rime_update`), a conv's activation other than a silu, a gated norm
    other than a head's, read back in the tokens' dtype or not at all, or streams and an output of other
    dtypes than the tokens', which Rime reads and writes in one. The gates' pre-activations are read in
    their own dtype, one for the gate and a sigmoid's write gate, and formed in the launch by the gate law
    (row 19765); its readout, own write's weight and write gate are the hooks' (`Hooks.reads`, `own_weight`,
    `gated_write`)."""
    from dew._rime.rows_dispatch import StagedStep

    conv, norm = hooks.conv, hooks.output if outputs else None
    stream = call.streams[0]
    if not _rime_update(hooks) or (conv is not None and conv.activation not in (None, 'silu')):
        return None
    io = jnp.dtype(stream.dtype)
    gates = hooks.gates
    alike = (*call.streams, *((call.z,) if norm is not None else ()))
    raw = [x for x in (call.gate, call.beta if gates is not None and gates.write == 'sigmoid' else None)
           if x is not None]
    if (any(x is None or jnp.dtype(x.dtype) != io for x in alike)
            or len({jnp.dtype(x.dtype) for x in raw}) > 1
            or (outputs and dtype is not None and jnp.dtype(dtype) != io)
            or (norm is not None and (norm.activation not in ('silu', 'sigmoid') or norm.heads != 1
                                      or norm.read_in not in (None, io.name)))):
        return None
    io_tag, state_tag = _rime_tag(stream), _rime_tag(call.state)
    hist_tag, taps_tag = _rime_tag(call.held), _rime_tag(call.taps)
    bias_tag, weight_tag = _rime_tag(call.conv_bias), _rime_tag(call.weight)
    gate_tag = _rime_tag(raw[0]) if raw else None
    conv_tagged = conv is None or None not in (hist_tag, taps_tag, *((bias_tag,) if conv.bias else ()))
    if (io_tag is None or state_tag is None or not conv_tagged or (norm is not None and weight_tag is None)
            or (raw and gate_tag is None)):
        return None
    value_heads, key_width, value_width = call.state.shape[1:]
    scale = (key_width ** -0.5 if hooks.scale is None else hooks.scale) if hooks.l2norm else (
        1.0 if hooks.scale is None else hooks.scale)
    form = StagedStep(io_tag, state_tag, _rime_decay(hooks), hooks.delta, hooks.skip, call.active,
                      hooks.l2norm, float(scale), state_tag == 'bf16',
                      generation.numerics().forms == "accurate", readout=hooks.reads,
                      has_own=hooks.own_weight, has_write_gate=hooks.gated_write and not hooks.delta,
                      last_only=last, has_output=outputs)
    if gates is not None:
        lower, upper = (None, None) if gates.limit is None else gates.limit
        form = dataclasses.replace(
            form, gates='law', gate_bound=None if gates.bound is None else float(gates.bound),
            gate_limit_lo=None if lower is None or not math.isfinite(lower) else float(lower),
            gate_limit_hi=None if upper is None or not math.isfinite(upper) else float(upper),
            write_step=gates.write == 'step', gate_dtype=gate_tag)
    elif hooks.rated:
        form = dataclasses.replace(form, gates='rated')
    if conv is not None and call.taps is not None:
        form = dataclasses.replace(
            form, hist_dtype=hist_tag, taps_dtype=taps_tag, cbias_dtype=bias_tag if conv.bias else None,
            conv_width=call.taps.shape[1], conv_order=conv.order, has_bias=conv.bias,
            has_silu=conv.activation == 'silu',
            key_heads=_pieces(value_heads, key_width, value_width, stream.shape[-1]))
    if norm is not None:
        form = dataclasses.replace(form, out_weight_dtype=weight_tag, has_gated_rmsnorm=True,
                                   gate_first=norm.gate_first, norm_eps=float(norm.epsilon),
                                   norm_round_in=norm.read_in is not None, gate_activation=norm.activation,
                                   norm_rounded=norm.rounded)
    return form


def _rime_staged(hooks: Hooks, call: _StagedCall | None, dtype, *, last: bool,
                 outputs: bool) -> "StagedStep | None":
    """`rime.recurrence_step_staged`'s form (`_rime_staged_form`) of a `call` where Rime's planner takes it
    on the target GPU (`_staged_declined`), else None: their one launch (`steps`), a decode token's with its
    conv or its gated norm (`step`)."""
    from dew._rime import rows_dispatch as _rime_rows

    if call is None or not _rime_rows.rime_ready() or (sm := _rime_rows.target_sm()) is None:
        return None
    form = _rime_staged_form(hooks, call, dtype, last=last, outputs=outputs)
    return None if form is None or _staged_declined(call, form, sm) is not None else form


def _staged_declined(call: _StagedCall, form: "StagedStep", sm: str) -> str | None:
    """Why Rime's planner declines `call`'s staged step in its `form` on `sm`
    (`rows_dispatch.recurrence_step_staged_declined`, its reason); None where it takes it."""
    from dew._rime import rows_dispatch as _rime_rows

    batch, count = call.streams[0].shape[:2]
    heads, key_width, value_width = call.state.shape[1:]
    return _rime_rows.recurrence_step_staged_declined(sm, batch, count, heads, key_width, value_width, form)


def _rime_staged_local(hooks: Hooks, form: "StagedStep", operands: Step, *, dtype, outputs: bool,
                       in_place: bool = False) -> tuple[jax.Array | None, jax.Array | None, jax.Array]:
    """`steps`' launch of one shard's tokens through `rime.recurrence_step_staged` in its `form`
    (`_rime_staged`): the gates from their pre-activations (`gate_law`) or a rated decay's rate, the conv,
    the l2 norm, each update and the gated norm in its one launch, as the template fused them (row 19765:
    gates formed before it took launches of their own); the state and the history after each token, or
    after the last alone (`StagedStep.last_only`), that state written over the one it steps where
    `in_place`."""
    from dew._rime import composites

    given = read(hooks, operands)
    active = None if operands.active is None else jnp.asarray(operands.active, bool)
    written = composites.recurrence_step_staged(
        *_staged_operands(hooks, given, active, outputs=outputs),
        meaning=functools.partial(_staged_meaning, hooks), inplace=in_place, **form.attrs())
    del dtype  # The tokens' own, as its form states (`_rime_staged_form`).
    out, (states, *histories) = (written[0], written[1:]) if outputs else (None, written)
    return out, histories[0] if histories else None, states


def _staged_gates(hooks: Hooks) -> tuple[str, ...]:
    """The operands `rime.recurrence_step_staged` forms its decay and write gate of, in its order (its form's
    `gates`): the gates' pre-activation, its head's `log_a` and bias, and a sigmoid's write gate raw (the gate
    law's); a rated decay's rate and its write gate; or the log decay and the delta rule's write gate as
    given."""
    if hooks.gates is not None:
        return ('gate', 'log_a', 'bias', *('beta',) * (hooks.gates.write == 'sigmoid'))
    if hooks.rated:
        return ('rate', 'beta')
    return (*('log_decay',) * (hooks.decay != 'none'), *('beta',) * hooks.gated_write)


def _staged_names(hooks: Hooks, *, active: bool, outputs: bool) -> list[str]:
    """The operands of `rime.recurrence_step_staged` in its order, by their names in a `Step`: a conv's token,
    history, taps and bias or the queries, keys and values, the state, the gates' (`_staged_gates`), the
    skip's `D`, the own write's weight and the tokens' activity, each where the hooks read one, then the gated
    norm's gate and weight where the call reads its output (`outputs`)."""
    conv = hooks.conv
    return [*(('token', 'held', 'taps', *('conv_bias',) * conv.bias) if conv is not None
              else ('query', 'key', 'value')),
            'state', *_staged_gates(hooks), *('skip',) * hooks.skip, *('own',) * hooks.own_weight,
            *('active',) * active, *('z', 'weight') * (hooks.output is not None and outputs)]


def _staged_operands(hooks: Hooks, given: dict, active, *, outputs: bool) -> list[jax.Array]:
    """`rime.recurrence_step_staged`'s operands (`_staged_names`) of the tokens' operands `given` by name
    (`read`): a given log decay base 2; a head's `log_a`, the gates' bias, a rate, a write gate formed
    before the launch (a given or rated one's), the skip's `D` and the own write's weight in fp32; the
    activity int32; each other as given, the gates' pre-activation and a sigmoid's write gate in their own
    dtype (`_rime_staged_form`)."""
    wide = {'log_a', 'bias', 'rate', 'skip', 'own', *(('beta',) if hooks.gates is None else ())}

    def operand(name: str) -> jax.Array:
        if name == 'active':
            return active.astype(jnp.int32)
        if name == 'log_decay':
            return _base2(given[name])
        return given[name].astype(jnp.float32) if name in wide else given[name]

    return [operand(name) for name in _staged_names(hooks, active=active is not None, outputs=outputs)]


def _staged_meaning(hooks: Hooks, *operands: jax.Array, has_active: bool, last_only: bool, has_output: bool,
                    **form) -> tuple[jax.Array, ...]:
    """`rime.recurrence_step_staged`'s decomposition, of its operands (`_staged_operands`): `step_reference` a
    token at a time (`_in_turn`) of the gates as Rime takes them (`_staged_gates`: their pre-activations or
    a rate under `hooks`' gates, a given log decay base 2); its results Rime's: the output where it writes one
    (`has_output`, a fold's none, nor its norm), each token's state and, with a conv, history, or the last's
    alone (`last_only`). Its other attributes state `hooks`' form (`_rime_staged_form`)."""
    del form
    given = dict(zip(_staged_names(hooks, active=has_active, outputs=has_output), operands, strict=True))
    if 'log_decay' in given:
        given['log_decay'] = given['log_decay'] * jnp.float32(math.log(2.0))
    if not has_output:
        hooks = dataclasses.replace(hooks, output=None)
    out, held, state = _in_turn(functools.partial(step_reference, hooks), Step(**given), outputs=has_output)
    if last_only:
        state, held = state[-1], None if held is None else held[-1]
    kept = (state,) if held is None else (state, held)
    return kept if out is None else (out, *kept)


def _tokened(operands: Step) -> Step:
    """A decode token's operands as `steps` takes a call of that one token: each of its own (`ROW`, not
    `ENTERING`) on a token axis after the rows."""
    return dataclasses.replace(operands, **{
        field.name: operand[:, None] for field in dataclasses.fields(operands)
        if field.metadata == ROW and field.name not in ENTERING
        and (operand := getattr(operands, field.name)) is not None})


def _rime_staged_one(hooks: Hooks, form: "StagedStep", operands: Step, *, dtype,
                     outputs: bool) -> tuple[jax.Array | None, jax.Array | None, jax.Array]:
    """`step`'s launch of one shard's token through `rime.recurrence_step_staged`, a call of that token alone
    (`_rime_staged_local`), its state in place where the program gives it up (`_donated`)."""
    out, held, state = _rime_staged_local(hooks, form, _tokened(operands), dtype=dtype, outputs=outputs,
                                          in_place=_donated())
    return None if out is None else out[:, 0], held, state


def _rime_step_eligible(hooks: Hooks, operands: Step) -> bool:
    """Whether `step` maps directly onto `rime.recurrence_step` (`rime_step_declined`)."""
    from dew._rime import rows_dispatch as _rime_rows

    return (operands.value is not None and _rime_rows.rime_ready()
            and (sm := _rime_rows.target_sm()) is not None
            and rime_step_declined(hooks, operands.state.shape, operands.state.dtype,
                                   operands.value.dtype, sm) is None)


def _donated() -> bool:
    """Whether the program being traced gives up the states its tokens step
    (`templates.recurrence.step.donated_state`): Rime's step then writes the next over the one it reads, as
    the template's does, where written apart XLA copied it into the donated cache each step (row 14174). A
    verify's tokens keep theirs, which its commit steps again."""
    return _cache.DONATED_STATE.value > 0


def _rime_step_local(hooks: Hooks, local_operands: Step, *, dtype):
    """Run one shard's decode step through `rime.recurrence_step`, its state in place where the program gives
    it up (`_donated`)."""
    from dew._rime import composites

    given = read(hooks, local_operands)
    val_leaf = local_operands.value
    assert val_leaf is not None
    io_dtype = val_leaf.dtype
    work = jnp.float32
    query, key, value, _ = _prologue(hooks, given, work)
    log_g, beta = log_gates(hooks, given, work, local_operands.active)
    step_dtype = work if (hooks.l2norm or hooks.scale is not None) else io_dtype
    extra: list[jax.Array] = []
    if log_g is not None:
        extra.append(_base2(log_g))
    if hooks.delta and beta is not None:
        extra.append(beta.astype(jnp.float32))
    if hooks.skip:
        extra.append(given["skip"].astype(jnp.float32))
    has_active = local_operands.active is not None
    if has_active:
        extra.append(jnp.asarray(local_operands.active, jnp.bool_).astype(jnp.uint8))
    accurate = generation.numerics().forms == "accurate"
    formed = dataclasses.replace(hooks, l2norm=False, scale=None, gates=None, rated=False)
    decays, gated = log_g is not None, hooks.delta and beta is not None

    def meaning(query, key, value, state, *extra, **form):
        # The step's own arithmetic (`step_reference`) of the formed operands: its prologue taken, its decay
        # given (base 2 here) and its write gate formed; its attributes state `formed`'s form, as the
        # composite hands them to its decomposition.
        del form
        rest = iter(extra)
        given = {'log_decay': next(rest) * math.log(2) if decays else None,
                 'beta': next(rest) if gated else None, 'skip': next(rest) if hooks.skip else None,
                 'active': next(rest).astype(jnp.bool_) if has_active else None}
        out, _, updated = step_reference(formed, Step(state, query=query, key=key, value=value, **given))
        return out, updated

    out, state_out = composites.recurrence_step(
        query.astype(step_dtype), key.astype(step_dtype), value.astype(step_dtype),
        local_operands.state, *extra, meaning=meaning, decay=_rime_decay(hooks), delta_rule=hooks.delta,
        has_skip=hooks.skip, has_state_in=True, has_state_out=True,
        has_active=has_active, accurate=accurate, inplace=_donated())
    return out.astype(io_dtype if dtype is None else dtype), None, state_out


def _launched(hooks: Hooks, operands: Step, *, dtype, tokens: bool = False, last: bool = False,
              outputs: bool = True, kernel: str | None = None, staged: "StagedStep | None" = None):
    """`step`'s launch on its operands, or over `tokens` `steps`' (what the last alone leaves, `last`):
    Rime's unless the template is named (`kernel` 'step'), `rime.recurrence_step_staged` where its form
    admits the call (`_rime_staged`; a token a call of one; several tokens' its caller admitted, `staged`,
    `_stepped_tokens`), its gates, l2 norm and scale formed in its launch, else `rime.recurrence_step` on a
    single token with `outputs` where it plans one (row 19765: that step takes them formed before it, in
    launches of their own), else the recurrence template on Mosaic GPU
    (`templates.recurrence.step`, a state-only launch without `outputs`), interpreted off a GPU, on each
    shard of the rows (`manual_map`): a launch left to the partitioner gathers its operands to every
    device; a one-tap conv's token taken as a scale first."""
    from .templates.recurrence import mainloop, step as template

    given = read(hooks, operands)
    if hooks.conv is not None and given['held'].shape[1] == 0:
        return _one_tap(hooks, hooks.conv, operands, given, dtype, outputs=outputs)
    if not (tokens or kernel == 'step'):
        staged = _rime_staged(hooks, _staged_call(hooks, _tokened(operands)), dtype, last=True,
                              outputs=outputs)
    use_rime = (staged is None and not tokens and outputs and kernel != 'step'
                and _rime_step_eligible(hooks, operands))
    assert kernel != 'rime' or use_rime or staged is not None, "the decode selector's Rime step takes it"
    if use_rime:
        launch = functools.partial(_rime_step_local, hooks, dtype=dtype)
    elif staged is not None:
        launch = functools.partial(_rime_staged_local if tokens else _rime_staged_one, hooks, staged)
        launch = functools.partial(launch, dtype=dtype, outputs=outputs)
    else:
        family, interpret = mainloop.issued(jnp.float32)
        launch = functools.partial(functools.partial(template.steps, last=last) if tokens else template.step,
                                   hooks, dtype=dtype, family=family, interpret=interpret, outputs=outputs)
    batch, heads, _, width = operands.state.shape
    rows, _ = grouped_heads((batch, 1, heads, width), 1)
    names = [field.name for field in dataclasses.fields(Step) if getattr(operands, field.name) is not None]
    P = jax.sharding.PartitionSpec
    specs = tuple(P(rows) if field.metadata.get('rows') else P() for field in dataclasses.fields(Step)
                  if field.name in names)

    def local(*arrays):
        return launch(dataclasses.replace(operands, **dict(zip(names, arrays, strict=True))))

    # What each token leaves, the tokens leading where the launch takes several and keeps each's.
    left = P(None, rows) if tokens and not last else P(rows)
    moved = left if hooks.conv is not None else None
    return manual_map(local, specs, (P(rows), moved, left))(*(getattr(operands, name) for name in names))


def cumulated(g, *, chunk: int = 64, scale: float | None = None,
              form: "chunked_launch.Cumulation" = "float64", spans: "chunked_launch.Sequences | None" = None,
              interpret: bool = False):
    """The chunked recurrences' first stage, their decay's prefix: `g` `[B, T, H]`, or `[B, T, H, K]`
    per key dimension, cumulated within each chunk of `chunk` tokens of each sequence (`spans`, the
    rows where None), fp32: fla's `chunk_local_cumsum`
    (cumsum.py:262-341), `scale` RCP_LN2 for the forward's base-2 decay, its `form`
    (`chunked_launch.Cumulation`) its direction and outputs: the prefix summed and scaled in fp32 as fla's
    ('fp32', a call taking the fast forms' numbers, row 19562), in float64 and rounded once ('float64'), or
    its `(hi, lo)` halves, the remainder below the rounding too ('compensated', `algebra.apart`), whose
    difference between two positions every kernel takes as a range's exponent; or the gradient's sums from
    the end ('reverse') in fp32 as fla's, compensated and each rounded once under the run's accurate forms
    (`generation.exact_sums`). fla autotunes only `num_warps` over 1, 2, 4 and 8 here."""
    from . import chunked_launch

    batch, length = g.shape[:2]
    spans = chunked_launch.sequences(batch, length, chunk=chunk) if spans is None else spans
    return chunked_launch.CHUNK_LOCAL_CUMSUM(g, *spans, chunk=chunk, scale=scale, form=form,
                                             interpret=interpret)
