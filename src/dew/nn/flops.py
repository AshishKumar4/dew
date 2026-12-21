"""Analytical forward work on real tokens, independent of a compiled program.

A multiply-add is two FLOPs. Projections count every real token; attention
counts each row's own square, not the square of the padded batch length.
The trainer multiplies these forward counts by three for forward/backward
MFU. Rematerialization belongs only to the separate HLO hardware count, as
does work a wrapper adds that no static count infers (a packed projection's
call an interceptor owns, run on each distinct input: `joined.members_apart`).
"""

import collections
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Self

import jax
import numpy as np
from flax import linen as nn
from jax.core import ShapedArray
from jax.extend import core as jaxpr_core

from dew import _cache
from dew._facts import Held

from .programs import (
    bodies,
    branches,
    called,
    cumulative,
    generated,
    high_expansion,
    loop_programs,
    opaque,
    platform_branch,
    positionwise,
    rearranges,
    reduction,
    scan_body,
    scatter,
)
from .protocols import Counted, CountedParameters, CountedTraining


class MissingFlopsCount(ValueError):
    """The requested model work needs a capability or geometry not supplied."""


def real_lengths(lengths: np.ndarray) -> np.ndarray:
    """Nonnegative integer row lengths, widened before sums and squares."""
    lengths = np.asarray(lengths)
    if lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer) or np.any(lengths < 0):
        raise ValueError("model FLOPs need nonnegative integer lengths of shape [rows]")
    return lengths.astype(np.float64)


def matching_lengths(*lengths: np.ndarray) -> tuple[np.ndarray, ...]:
    """Independent real sequence lengths belonging to the same batch rows."""
    widened = tuple(real_lengths(column) for column in lengths)
    if not widened or any(column.shape != widened[0].shape for column in widened[1:]):
        raise ValueError("model FLOPs need matching [rows] sequence geometries")
    return widened


def patch_lengths(sample_shape: Sequence[int], patch: Sequence[int], rows: int) -> np.ndarray:
    """Token counts of a known image/video shape after its patch convolution."""
    if (len(sample_shape) != len(patch) + 1 or rows < 0 or any(step <= 0 for step in patch)
            or any(size <= 0 or size % step for size, step in zip(sample_shape[:-1], patch, strict=True))):
        raise MissingFlopsCount(f"sample shape {tuple(sample_shape)} is not whole {tuple(patch)} patches")
    count = math.prod(size // step for size, step in zip(sample_shape[:-1], patch, strict=True))
    return np.full((rows,), count, np.int64)


COUNTED = 256
"""The counts a process keeps of the modules and length signatures it last counted (`_declared`): a run's
batches repeat a few signatures, a packed window's rows filling it alike, so each is counted once."""

_counts: collections.OrderedDict[tuple[str, int, bytes], Held[tuple[object, float]]] = (
    collections.OrderedDict())
"""Each module's counted work by its lengths' signature, the module held beside it (`_declared`, through
`_cache.holding`)."""


def _declared(kind: str, module: Counted | CountedParameters, lengths: np.ndarray,
              count: Callable[[np.ndarray], float]) -> float:
    """`count(lengths)`, a module's declared work, kept for the module and the lengths' signature (their
    dtype, shape and values) among the last `COUNTED`: a module is immutable and its count a function of
    the lengths alone, and the module is held beside its count so no other takes its identity while the
    count is kept. A batch's host steps count its work before its step (`dew.training.model_flops`)."""
    held = np.asarray(lengths)
    key = (kind, id(module), held.dtype.str.encode() + repr(held.shape).encode() + held.tobytes())
    return _cache.holding(_counts, key, lambda: (module, float(count(held))), COUNTED)[1]


def document_fork_lengths(valid: np.ndarray, documents: np.ndarray | None,
                          parents: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Real token counts per packed document alongside each document's visible ancestor-chain length
    (0 for unshared/root documents), preserving row separation."""
    if documents is None:
        row_lengths = np.sum(valid, axis=-1, dtype=np.int64)
        return row_lengths, np.zeros_like(row_lengths)
    lengths: list[int] = []
    ancestors: list[int] = []
    for row_i, (row, visible) in enumerate(zip(documents, valid, strict=True)):
        docs, counts = np.unique(row[visible], return_counts=True)
        if parents is None:
            lengths.extend(counts.tolist())
            ancestors.extend([0] * len(counts))
            continue
        by_doc = {int(doc): int(count) for doc, count in zip(docs, counts, strict=True)}
        row_parents = parents[row_i]
        for doc, count in zip(docs, counts, strict=True):
            lengths.append(int(count))
            total, cur, seen = 0, int(doc), set()
            while 0 < cur <= len(row_parents):
                parent = int(row_parents[cur - 1])
                if parent <= 0 or parent in seen:
                    break
                seen.add(parent)
                total += by_doc.get(parent, 0)
                cur = parent
            ancestors.append(total)
    return np.asarray(lengths, np.int64), np.asarray(ancestors, np.int64)


def forked_flops(model, lengths: np.ndarray, ancestors: np.ndarray, *,
                 training: bool = False) -> float:
    """Trunk FLOPs over packed documents of `lengths` tokens whose fork ancestors hold `ancestors`
    visible prefix tokens: projections and recurrences run once per real token, while attention layers
    include each continuation's cross-prefix pairs without double-counting shared-prompt projections."""
    def count(seq: np.ndarray) -> float:
        if training:
            return (float(model.training_flops(seq)) if isinstance(model, CountedTraining)
                    else 3.0 * counted_flops(model, seq))
        return counted_flops(model, seq)

    base = count(lengths)
    forked = (lengths > 0) & (ancestors > 0)
    if not np.any(forked):
        return base
    cont, anc = lengths[forked], ancestors[forked]
    return base + max(0.0, count(anc + cont) - count(anc) - count(cont))


def counted_flops(module: nn.Module | Counted, lengths: np.ndarray) -> float:
    """Read a module's declaration, or refuse by name; never read its HLO. Kept for the lengths'
    signature (`_declared`)."""
    if not isinstance(module, Counted):
        raise MissingFlopsCount(f"{type(module).__name__} has no model_flops(lengths); "
                                "cannot report train/mfu")
    count = _declared("model", module, lengths, module.model_flops)
    if not math.isfinite(count) or count < 0:
        raise ValueError(f"{type(module).__name__}.model_flops returned {count}, "
                         "not finite nonnegative FLOPs")
    return count


@dataclass(frozen=True)
class ConditionWork:
    """A condition encoder's forward FLOPs and the sequence its denoiser reads.

    The output lengths may differ from encoded input (system prompts
    cropped, CLIP and T5 concatenated, or visible zero tokens retained).
    Keeping both under the encoder makes its geometry the encode contract.
    """

    flops: float
    lengths: np.ndarray
    spans: np.ndarray
    features: int
    pooled_features: int | None = None
    time_ids: int | None = None

    @classmethod
    def of_tokens(cls, tower: Counted, tokens: Mapping[str, np.ndarray], features: int) -> Self:
        """The work of a `tower` that reads each row's unmasked `tokens` and hands its denoiser the
        whole fixed-length sequence, `features` wide: its FLOPs over the real tokens, their lengths,
        and spans of the token budget."""
        lengths = np.sum(np.asarray(tokens["attention_mask"]) != 0, axis=-1, dtype=np.int64)
        spans = np.full(lengths.shape, np.shape(tokens["input_ids"])[1], np.int64)
        return cls(counted_flops(tower, lengths), lengths, spans, features)


def parameter_flops(module: nn.Module | CountedParameters, lengths: np.ndarray) -> float:
    """The declared learned-matrix contribution; no inference from parameter names. Kept for the
    lengths' signature (`_declared`)."""
    if not isinstance(module, CountedParameters):
        raise MissingFlopsCount(f"{type(module).__name__} has no parameter_flops for PEFT training work")
    return _declared("parameters", module, lengths, module.parameter_flops)


def projection_flops(lengths: np.ndarray, inputs: int, outputs: int) -> float:
    """One dense matrix: two operations per input/output pair per real token."""
    return float(2 * inputs * outputs * np.sum(real_lengths(lengths)))


def conv_flops(lengths: np.ndarray, inputs: int, outputs: int, taps: int, *, groups: int = 1) -> float:
    """Convolution MACs per real output position, with grouped input width."""
    return projection_flops(lengths, taps * inputs // groups, outputs)


def frozen_training_flops(forward: float, frozen: float, adapter: float = 0.0) -> float:
    """The forward and backward work of layers whose matrices doing `frozen` of their `forward`
    work take no weight gradient, with trainable adapter factors doing `adapter` forward work: three
    times the forward work (forward, input gradient, weight gradient), less the frozen matrices'
    weight gradients, plus the adapters' three passes."""
    return 3 * forward - frozen + 3 * adapter


def attention_flops(lengths: np.ndarray, heads: int, key: int, value: int, *, causal: bool,
                    window: int | None = None, chunk: int | None = None) -> float:
    """QK and AV, two FLOPs per multiply-add, causal attention halved.

    The conventional model count uses L squared (not L*(L+1)) for causal
    triangles: 2*h*d*L^2 for equal key/value widths, 4*h*d*L^2 for full
    attention. Masking, softmaxes and fused-kernel padding are not matmuls.
    """
    def pairs(length):
        if window is None:
            return np.square(length) * (0.5 if causal else 1)
        if window < 1:
            raise ValueError("an attention FLOP window must be positive")
        visible = np.minimum(length, window)
        return (length * visible - 0.5 * visible * visible) * (1 if causal else 2)

    length = real_lengths(lengths)
    if chunk is not None:
        if chunk < 1:
            raise ValueError("an attention FLOP chunk must be positive")
        work = np.floor(length / chunk) * pairs(chunk) + pairs(np.remainder(length, chunk))
    else:
        work = pairs(length)
    return _attention_products(work, heads, key, value)


def self_attention_flops(lengths: np.ndarray, projections: Mapping[str, tuple[int, int]], heads: int,
                         head_dim: int) -> float:
    """A bidirectional self-attention block over real rows: its `projections` (name to input and
    output width) and the full QK and AV products of `heads` heads `head_dim` wide."""
    return (sum(projection_flops(lengths, *shape) for shape in projections.values())
            + attention_flops(lengths, heads, head_dim, head_dim, causal=False))


def cross_attention_flops(lengths: np.ndarray, context_lengths: np.ndarray,
                           heads: int, key: int, value: int) -> float:
    """QK and AV over independent query/key rows, rather than a joined square."""
    query, context = matching_lengths(lengths, context_lengths)
    return _attention_products(query * context, heads, key, value)


def _attention_products(pairs: np.ndarray, heads: int, key: int, value: int) -> float:
    return float(2 * heads * (key + value) * np.sum(pairs))


def per_real_token(lengths: np.ndarray, flops: float) -> float:
    """`flops` for each real token of `lengths`' rows."""
    return float(np.sum(real_lengths(lengths)) * flops)


def delta_flops(lengths: np.ndarray, heads: int, key: int, value: int) -> float:
    """The delta rule's recurrent function, not one implementation's work.

    Per token, w*S predicts the stored value, k^T*delta writes its correction
    and q*S reads the updated state. Each is 2*H*Dk*Dv FLOPs under the
    multiply-add convention: 6*H*Dk*Dv total. Chunked prep/inversion, padding
    and remat are hardware work, not model work, just as FlashAttention's
    tiling changes no model attention count. GDN and KDA use this same rule.
    """
    return per_real_token(lengths, 6 * heads * key * value)


def ssd_flops(lengths: np.ndarray, heads: int, state: int, channels: int) -> float:
    """SSD's recurrent state write and read, 4*H*N*P per token, without chunk work.

    Unlike the delta rule, SSD has no value-correction read. Its scalar
    decay/scaling is pointwise work, excluded like GDN's decay and gates.
    """
    return per_real_token(lengths, 4 * heads * state * channels)


def log_linear_flops(lengths: np.ndarray, heads: int, state: int, channels: int, levels: int) -> float:
    """Log-linear attention's recurrent function, 2*H*N*P*(1 + levels) per token, without chunk work.

    SSD's write of each token's key-value product into its state, and a read
    of each of its `levels` Fenwick states, each 2*H*N*P (Guo et al. 2025's
    level-weighted readout, fla's log_linear_attn). Its level weights and
    decays are pointwise work, excluded as SSD's are.
    """
    return per_real_token(lengths, 2 * heads * state * channels * (1 + levels))


def traced_flops[**Arguments, Result](function: Callable[Arguments, Result], *arguments: Arguments.args,
                                      **keywords: Arguments.kwargs) -> float:
    """The forward work of `function` on `arguments` (arrays, or their `jax.ShapeDtypeStruct`s): two FLOPs a
    multiply-add of every matrix product and convolution its traced program runs (`dot_general`,
    `conv_general_dilated`), a scan's body times its length, a branch's the costliest of them, and the
    program an operation calls (a jitted call's, a rematerialized one's, a custom derivative's primal, a
    high-level operation's expansion: `programs.high_expansion`).
    Pointwise work is excluded, as the analytical counts exclude it. For a model whose work no closed form
    here counts (a world model's loss with its imagination). The program is traced as for a CPU, where every
    product is one the jaxpr shows (a GPU's kernels are custom calls, whose products it does not), and of a
    platform's choice (`jax.lax.platform_dependent`) the accelerator's branch counts, the model's own
    products (a CPU's sums them wide, `dew.nn.precision`). A grouped product (`ragged_dot_general`, a
    mixture's experts on a CPU) counts its rows' products, each against its own group's matrix. An
    operation that does no product (an entrywise or positionwise one, one that moves entries, a reduction,
    a cumulative one, a scatter, one that makes its value from no operand: `dew.nn.programs`' facts, as JAX
    states them)
    costs nothing here where no program it runs does a product (a scatter's updater), as does a while loop
    whose body and condition do none, whatever its trips. Any other is refused by name, never counted as
    nothing: a while loop's trips where it does a product, a scatter's updater's, a kernel launch's work
    (`opaque`), and an operation no fact states does no product (a linear solve, a factorization, a
    primitive of another library's)."""
    from dew.nn.kernels.generation import assumed

    # Counted under the CPU it is traced for, so a high-level operation's expansion (`high_expansion`) is the
    # one its trace staged.
    with assumed("cpu"):
        return _program_flops(jax.make_jaxpr(function)(*arguments, **keywords))


def _program_flops(program: jaxpr_core.Jaxpr) -> float:
    """`traced_flops` of a program."""
    total = 0.0
    for equation in program.eqns:
        primitive = equation.primitive
        if primitive is jax.lax.dot_general_p:
            (contracted, _), _ = equation.params["dimension_numbers"]
            left = _shape(equation.invars[0])
            products = math.prod(left[axis] for axis in contracted)
            total += 2 * math.prod(_shape(equation.outvars[0])) * products
        elif primitive is jax.lax.conv_general_dilated_p:
            # Each output entry's taps: the kernel's entries along every axis but its output features', so
            # an empty convolution (no output features) costs nothing, never a division by none.
            kernel = _shape(equation.invars[1])
            outputs = equation.params["dimension_numbers"].rhs_spec[0]
            taps = math.prod(size for axis, size in enumerate(kernel) if axis != outputs)
            total += 2 * math.prod(_shape(equation.outvars[0])) * taps
        elif primitive is jax.lax.scan_p:
            total += equation.params["length"] * _program_flops(scan_body(equation))
        elif primitive is jax.lax.cond_p:
            chosen = branches(equation)
            platforms = equation.params.get("branches_platforms")
            if platforms is not None:
                chosen = (chosen[platform_branch(platforms, "cuda")],)
            total += max(_program_flops(branch) for branch in chosen)
        elif primitive is jaxpr_core.primitives.ragged_dot_general_p:
            total += _grouped_flops(equation)
        elif primitive is jax.lax.reduce_p:
            step_flops = _program_flops(equation.params["jaxpr"].jaxpr)
            if step_flops:
                steps = math.prod(_shape(equation.invars[0])[axis] for axis in equation.params["dimensions"])
                total += max(steps - 1, 0) * math.prod(_shape(equation.outvars[0])) * step_flops
        elif primitive is jax.lax.while_p:
            # A loop doing no product costs nothing whatever its trips (an exact sum's walk of its digits,
            # `dew.nn.aligned`, in a softmax's derivative); one doing any is
            # refused.
            if any(_program_flops(program) for program in loop_programs(equation)):
                raise MissingFlopsCount("a while loop's trips are unknown to a traced count")
        elif (body := called(equation)) is not None:
            total += _program_flops(body)
        elif (expansion := high_expansion(equation)) is not None:
            # A high-level operation's work its expansion's, as it lowers (`linear_map`'s, a softmax's
            # tangent).
            total += _program_flops(expansion)
        elif opaque(equation):
            raise MissingFlopsCount(f"{primitive.name} launches a kernel whose work its trace does not show")
        elif not _productless(equation):
            raise MissingFlopsCount(f"{primitive.name} does work no traced count states: it is no product "
                                    "counted here, and no fact states it does none")
        elif any(_program_flops(body) for body in bodies(equation)):
            # A program it runs of its own, a scatter's updater (`jax.lax.scatter_apply`'s function), as
            # many times as its trace does not show.
            raise MissingFlopsCount(f"{primitive.name} runs a program of products its trace does not count")
    return total


def _productless(equation: jaxpr_core.JaxprEqn) -> bool:
    """Whether `equation` does no product, by what JAX states of its primitive (`dew.nn.programs`, each by
    its identity, never by its operands' types or count): an entrywise or positionwise
    operation (JAX's operations on PRNG keys among them), one that moves entries, a reduction, a cumulative
    one, a scatter, or one that makes its value from no operand (`generated`: an `iota`, never a host
    callback that reads none)."""
    primitive = equation.primitive
    return (positionwise(primitive) or rearranges(primitive) or reduction(primitive) or cumulative(primitive)
            or scatter(primitive) or generated(primitive))


def _grouped_flops(equation: jaxpr_core.JaxprEqn) -> float:
    """A grouped product's work (`ragged_dot_general`): every entry of its left operand meets one group's
    matrix alone, which the group sizes choose, so each multiplies the right operand's free entries once,
    two FLOPs a multiply-add: `2 x left entries x width` (a mixture's `2 x rows x depth x width`), its
    groups partitioning the rows or, a transpose's, the depth."""
    numbers = equation.params["ragged_dot_dimension_numbers"]
    (_, right_contracted), (_, right_batch) = numbers.dot_dimension_numbers
    right = _shape(equation.invars[1])
    bound = {*right_contracted, *right_batch, *numbers.rhs_group_dimensions}
    free = math.prod(size for axis, size in enumerate(right) if axis not in bound)
    return 2.0 * math.prod(_shape(equation.invars[0])) * free


def _shape(variable: jaxpr_core.Var | jaxpr_core.Literal) -> tuple[int, ...]:
    """The shape of an operand of a product or a convolution, an array's."""
    if not isinstance(variable.aval, ShapedArray):
        raise MissingFlopsCount(f"a product's operand is no array ({variable.aval})")
    return variable.aval.shape
