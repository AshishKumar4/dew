"""The elementwise activations, one arithmetic each, and the names that pick them.

The gelus and silu compute in at least float32 and round once to the input's
dtype, as torch's bf16 kernels do (docs/performance.md): a bf16 polynomial or
erf moves the negative tail before it rounds. The exact gelu has two forms,
each kept for a measured reason. `gelu_exact` is the erfc form, the closest
to float64, which the towers' 'gelu' and the gated 'geglu_exact' compute;
`gelu_exact_torch` is torch's `1 + erf`, which the decoders' ungated
'gelu_exact' and ModernBERT's head compute, since their converted
checkpoints were trained with its rounding, and DiT's exact MLP, where it
made an A100 training step 9.8% faster (`dew.nn.dit`). `gelu_tanh` is the tanh
approximation, torch's `gelu(approximate='tanh')`. `quick_gelu` stays in
the input's dtype, as transformers' `QuickGELUActivation` does, and relu and
relu2 are exact in any dtype but for relu2's one rounded product.

Two tables name them. `activation` reads Hugging Face's `hidden_act` names
(transformers 5.16.1 `activations.ACT2CLS`): 'gelu' is the erfc form there.
Every tower checks its own subset of names before asking, and refuses the
rest in its own words. `UNGATED` holds Dew's names for an ungated decoder
or encoder feed-forward, which saved run records store: 'gelu' is the tanh
form there and 'gelu_exact' torch's erf form. The gated names map onto these in
`gated_product`, which owns the product's rounding and its kernel choice, and which
the dense and the expert MLPs both take their product from.
"""

import dataclasses
import functools
import math
from collections.abc import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.typing import Dtype

from dew.nn.derived import tangents

from . import derivative_kinds
from .derivative_kinds import Protected
from .derivatives import Realization, Statement, bind, bound_kind, contracted, marked
from .precision import at_least_fp32, capped_logits, logistic_value, rounded_to, softplus, widened


def gelu_exact(x: jax.Array) -> jax.Array:
    """`jax.nn.gelu(approximate=False)`, `0.5 * x * erfc(-x / sqrt(2))`, in at least fp32, in
    `x`'s dtype. Over 2^20 normal fp32 inputs at scale 3 it lies 5.6e-8 RMS from float64 where
    the `1 + erf` form and torch's gelu lie 1.0e-7, and 4.5e-10 against 1.3e-7 below x = -3.
    In bf16 both forms lie 1.76e-3 RMS from float64."""
    return jax.nn.gelu(widened(x), approximate=False).astype(x.dtype)


def gelu_exact_torch(x: jax.Array) -> jax.Array:
    """Torch's `0.5 * x * (1 + erf(x / sqrt(2)))` in at least fp32, in `x`'s dtype, for converted
    decoders: in fp32 its `1 + erf` rounds to zero from x = -5.21 down (torch's from -5.54), where
    the erfc form keeps a tail that a trained layer amplifies (tests/test_hf_gpt_neox.py)."""
    work = widened(x)
    return (.5 * work * (1 + jax.lax.erf(work * math.sqrt(.5)))).astype(x.dtype)


def gelu_tanh(x: jax.Array) -> jax.Array:
    """`0.5 * x * (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))` in at least fp32, in `x`'s dtype, as
    its identity `x * sigmoid(sqrt(8 / pi) (x + 0.044715 x^3))`, which XLA:GPU leaves as written: the
    tanh form after a biased matmul becomes cuBLASLt's GELU epilogue, which lay 2.4e-6 from float64
    relative to its size on an A100 where this form lay 1.1e-7 (each alone 5.6e-8 and 4.9e-8). The
    sigmoid also keeps the tail `1 + tanh` cancels: on a CPU the form lies 3.5e-8 from float64 against
    `jax.nn.gelu`'s 4.5e-8 and torch's 2.8e-8, and 3.1e-7 against 1.3e-4 and 3.4e-5 below x = -3,
    over 2^22 normal inputs at scale 3. The sigmoid is Dew's one `logistic` of z itself, its value rounded
    once, called under the accurate forms (`run_precision`, bound where it is called, so a scanned or
    recomputed layer reads them too): its engine-derived slope is `s(z) s(-z)`, where the fast forms'
    `s (1 - s)` reads the rounded `s(z)`, whose `1 - s` past z near 5 cost the derivative's `x s'(z) z'` a
    fixed 6e-8 of an absolute error, which `x z'` multiplies, twice torch's `1 - tanh^2`'s (the gradient
    2.2 times torch's error from float64 over inputs at scale 4), and a value read at `-|z|` and reflected,
    `1 - s(-z)`, rounds once more, which Gemma 3n's vision tower's layer scales carried to 2.4 times the
    reference's error after one SGD step."""
    from dew.nn.kernels.generation import numerics, run_precision

    work = widened(x)
    inner = math.sqrt(8 / math.pi) * (work + 0.044715 * work ** 3)
    with run_precision(dataclasses.replace(numerics(), forms="accurate")):
        held = logistic(inner)
    return (work * held).astype(x.dtype)


def quick_gelu(x: jax.Array) -> jax.Array:
    """CLIP's activation, `x * sigmoid(1.702 x)`, ACT2FN's `quick_gelu`."""
    return x * logistic(1.702 * x)


def _logistic(x) -> jax.Array:
    given = jnp.asarray(x)
    return logistic_value(given).astype(given.dtype)


def logistic_meaning(x):
    """`1 / (1 + e^-x)` in at least float32, rounded once to `x`'s dtype: the one logistic's meaning, whose
    JAX derivative the engine derives `logistic`'s tangent from (`tools.algebra.tangent_cases`'
    `logistic`)."""
    wide = widened(x)
    return jax.nn.sigmoid(wide).astype(x.dtype)


LOGISTIC = Statement("test_silu_holds_every_order", derived="logistic")
"""Dew's one logistic's derivative: the engine's tangent (`tools.algebra.tangent_cases`' `logistic`), under
the numerics in force where it is called."""

_LOGISTIC_REALIZATION = Realization(_logistic, kind=Protected(computes=logistic_value))
"""The logistic's value (`_logistic`), in a span stating it computes `precision.logistic_value`, which the
algebra's normal form reads as that operation."""

LOGISTIC_KIND = bound_kind(LOGISTIC, _LOGISTIC_REALIZATION)
"""The span kind the binder binds the logistic in (`bound_kind`), which the generator reads as Dew's one
logistic (`tools.algebra.printed`)."""

_bound_logistic = bind(LOGISTIC, _LOGISTIC_REALIZATION)


def logistic(x: jax.Array) -> jax.Array:
    """Dew's one logistic, `1 / (1 + e^-x)` formed in at least float32 (`precision.logistic_value`) and
    rounded once to `x`'s dtype, its exp accurate (`precision.accurate_exp`: a target's own where it is,
    Dew's on one whose is not, a v5e's) and a true division: a backend's logistic is no part of it, a v5e's
    approximate even at HIGHEST. Every silu (`silu`), gelu (`gelu_tanh`), sigmoid and softplus's derivative
    (`precision.softplus`) of Dew's reads it; a kernel's body, which differentiates nothing, its arithmetic
    (`precision.logistic_value`). Its slope is the numerics' in force where it is called, wherever the rule
    runs (`dew.nn.derivatives._InContext`): a scan's or a checkpoint's body is differentiated past the scope
    it was traced in."""
    return _bound_logistic(x)


def silu(x: jax.Array) -> jax.Array:
    """`x * sigmoid(x)` as `x` times Dew's one `logistic`, in at least fp32 and rounded once to `x`'s dtype,
    its derivative through the logistic's declared tangent: a backend's logistic, a v5e's approximate even at
    HIGHEST, held Mamba-2's layer farther from float64 than its CPU float32 through its conv's and its gate's
    silus, where this holds it closer (row 7062). Every silu of Dew's, an MLP's and a mixer's alike."""
    work = widened(x)
    return (work * logistic(work)).astype(x.dtype)


def relu2(x: jax.Array) -> jax.Array:
    """The squared relu, Nemotron-H's and ACT2FN's `relu2`."""
    return jnp.square(jax.nn.relu(x))


Activation = Callable[[jax.Array], jax.Array]
HIDDEN_ACT: dict[str, Activation] = {'gelu': gelu_exact, 'gelu_pytorch_tanh': gelu_tanh,
                                     'quick_gelu': quick_gelu, 'silu': silu, 'relu': jax.nn.relu}
"""The activations Hugging Face's `hidden_act` names, as Dew computes them."""


GATE_ACTIVATIONS: dict[str, Activation] = {
    'sigmoid': logistic,
    'silu': silu,
    # torch's softplus at beta log 2, log(1 + exp(x log 2)) / log 2.
    'softplus2': lambda gate: softplus(gate * math.log(2)) / math.log(2),
    # torch's softplus in at least float32, Laguna's `F.softplus(g_proj(x).float())`, which the branch's
    # product casts back (modeling_laguna.py:410).
    'softplus': lambda gate: softplus(widened(gate)),
}
"""A gate's activations by name, as JAX differentiates them: an attention output gate's
(`MixerContext.output_gate_activation`) and a gated norm's, 'silu' or 'sigmoid' (`norms.gated_rms_norm`, the
recurrence's gated output norm; their kernels refuse the softplus gates), Dew's one logistic and its silu
their tangents declared, where a kernel's body takes their arithmetic (`precision.activation_and_slope`),
whose derivative JAX's autodiff makes no number where `e^-x` overflows."""


@dataclasses.dataclass(frozen=True)
class Gated(derivative_kinds.FieldHook):
    """An attention output gate's hook function: the output times its gate's activation
    (`GATE_ACTIVATIONS[activation]`) in the output's dtype, entrywise at every extent, so a kernel applies it
    in its epilogue, Rime's launch as its `gate` attribute (`dew.nn.attention_rime`)."""

    activation: str

    def __call__(self, output: jax.Array, gate: jax.Array) -> jax.Array:
        return output * GATE_ACTIVATIONS[self.activation](gate).astype(output.dtype)


def activation(name: str) -> Activation:
    """The activation Hugging Face's `hidden_act` `name` computes (`HIDDEN_ACT`)."""
    return HIDDEN_ACT[name]


UNGATED: dict[str, Activation] = {
    'gelu': gelu_tanh, 'gelu_exact': gelu_exact_torch, 'relu': jax.nn.relu, 'relu2': relu2,
    'quick_gelu': quick_gelu, 'silu': silu}
"""The activations an ungated feed-forward takes, by Dew's names."""


_SLOPES: dict[Activation, tuple[float, float | None]] = {
    gelu_exact: (1.1289122, 0.7978924), gelu_exact_torch: (1.1289122, 0.7978924),
    gelu_tanh: (1.1290011, 0.7978924), quick_gelu: (1.0998479, 0.851009), silu: (1.0998444, 0.5000031),
    jax.nn.relu: (1.0, None)}
"""Upper bounds on each activation's `sup |phi'|` and `sup |phi''|` over the reals, which a curvature bound
through it reads (`dew.objectives.lm.adaptation`): the exact GELU's are Phi(sqrt 2) + sqrt 2 phi(sqrt 2) and
2 phi(0), SiLU's sigma(x)(1 + x(1 - sigma(x))) at its root 2 + x(1 - 2 sigma(x)) = 0 and 1/2, quick GELU's
SiLU's at 1.702 x, and 1.702 / 2, each its float64 maximum on a grid of step 2e-5 plus half the step times
the next derivative's maximum there, rounded up at the seventh decimal (`tests/test_chunk_adaptation.py`).
ReLU's `phi''` is a point mass at zero, which no number bounds (None)."""


XIELU = 'xielu'
"""The ungated feed-forward's learned activation (`Xielu`), by the name a decoder's `mlp` gives it."""


class Xielu(nn.Module):
    """Apertus's xIELU (transformers' `XIELUActivation`, arXiv 2411.13010): `alpha_p * x**2 + beta * x` for
    a positive input, `(expm1(min(x, eps)) - x) * alpha_n + beta * x` otherwise, where `alpha_p` is the
    softplus of its learned `alpha_p` and `alpha_n` is `beta` plus the softplus of its own, each a `[1]`
    parameter, computed in the input's dtype as the reference's Python form computes it: Apertus holds
    the activation's parameters in the model's dtype (`XIELUActivation(dtype=config.dtype)`), which Dew's
    parameters, cast to the compute dtype as every layer's are, stand for; each softplus runs in at least
    float32 and rounds once, as torch's does. `beta` and `eps` are the reference's buffers, which its
    checkpoint stores and no step trains: Dew holds them as constants (`constants` collection), their
    defaults the reference's."""
    alpha_p_init: float = 0.8
    alpha_n_init: float = 0.8
    beta: float = 0.5
    eps: float = -1e-6
    param_dtype: Dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        def inverse_softplus(value: float):
            return lambda key, shape, dtype: jnp.full(shape, math.log(math.expm1(value)), dtype)

        alpha_p = self.param('alpha_p', inverse_softplus(self.alpha_p_init), (1,), self.param_dtype)
        alpha_n = self.param('alpha_n', inverse_softplus(self.alpha_n_init - self.beta), (1,),
                             self.param_dtype)
        beta = self.variable('constants', 'beta', lambda: jnp.asarray(self.beta, self.param_dtype)).value
        eps = self.variable('constants', 'eps', lambda: jnp.asarray(self.eps, self.param_dtype)).value
        alpha_p, alpha_n, beta, eps = (value.astype(x.dtype) for value in (alpha_p, alpha_n, beta, eps))
        wide = at_least_fp32(x.dtype)
        alpha_p = softplus(alpha_p.astype(wide)).astype(x.dtype)
        alpha_n = beta + softplus(alpha_n.astype(wide)).astype(x.dtype)
        return jnp.where(x > 0, alpha_p * x * x + beta * x,
                         (jnp.expm1(jnp.minimum(x, eps)) - x) * alpha_n + beta * x)


def ungated_activation(name: str, x: jax.Array) -> jax.Array:
    """`x` through the `UNGATED` activation `name`, in `x`'s dtype, one region
    (`derivative_kinds.Activation`); callers check `name` first."""
    return marked(derivative_kinds.Activation(name, gated=False), UNGATED[name])(x)


def _exact_gelu(x: jax.Array) -> jax.Array:
    """`dew.nn.activations.gelu_exact`, rounded once to `x`'s dtype in both
    differentiation directions: a bf16 gate's activation rounds once, wherever
    the compiler places it. A protected span (`exact_gelu`,
    `dew.nn.derivatives.declared_tangent`): its barriers hold the roundings the
    algebra pass must not move."""
    return gelu_exact(jax.lax.optimization_barrier(x))


exact_gelu = contracted("test_an_exact_gelu_holds_every_order")(tangents.derived(_exact_gelu, "gelu_exact"))


@dataclasses.dataclass(frozen=True)
class Situ:
    """Moonshot's SiTU gated product, `SituAndMul` (modeling_kimi_linear.py:64-82
    of moonshotai/Kimi-K3 at f831ab6): `beta * tanh(gate / beta) * sigmoid(gate)`
    times the up projection, which `linear_beta` soft-caps as `linear_beta *
    tanh(up / linear_beta)` when set. Both halves run in fp32 and the product
    returns in the gate's dtype, as the reference computes it. The released
    text config names the two `activation_situ_beta` and
    `activation_situ_linear_beta`. A gated MLP takes one of these as its
    activation in place of a name, since it transforms the up projection too.
    """
    beta: float = 1.0
    linear_beta: float | None = None

    def __call__(self, gate: jax.Array, up: jax.Array) -> jax.Array:
        wide = at_least_fp32(gate.dtype)
        work_gate, work_up = gate.astype(wide), up.astype(wide)
        activated = capped_logits(work_gate, self.beta) * logistic(work_gate)
        if self.linear_beta is not None:
            work_up = capped_logits(work_up, self.linear_beta)
        return (activated * work_up).astype(gate.dtype)


GatedActivation = str | Situ
"""A gated MLP's activation: 'swiglu', 'geglu' or 'geglu_exact' by name, or a `Situ`."""


def _gate_function(activation: str, implementation: str) -> Callable[[jax.Array], jax.Array]:
    """The gate's activation `activation` names, refusing an unknown name or implementation."""
    from .kernels import norm_swiglu

    norm_swiglu.named(norm_swiglu.SWIGLU, implementation)
    gates = {"swiglu": silu, "geglu": gelu_tanh, "geglu_exact": exact_gelu}
    if activation not in gates:
        raise ValueError(f"mlp must be 'swiglu', 'geglu', 'geglu_exact' or a Situ, got {activation!r}")
    return gates[activation]


def cast_rounded(x: jax.Array, dtype: Dtype) -> jax.Array:
    """Round a kernel value and its cotangent by casting there and back. Casts preserve the
    target format's subnormal and NaN semantics, which can differ from `reduce_precision`."""
    return x.astype(dtype).astype(x.dtype)


def gated_hook(activation: GatedActivation,
               limit: float | None = None) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """A gated MLP's product of its gate and up projections as a GEMM hook traces it (`dew.nn.gated_mlp`):
    the projections clamped by `limit` (`swiglu_clamped`), then `gated_product`'s arithmetic of
    `activation`'s gate ('swiglu', 'geglu', 'geglu_exact'), each rounding a cast pair (`cast_rounded`), or a
    `Situ`'s own, declared column-local (`templates.gemm.hooks.ColumnLocal`)."""
    from dew.nn.kernels._gemm.hooks import ColumnLocal

    # Entrywise in its operands, so a GEMM reads its tile, or its derivative's, out a chunk of columns at a
    # time (`ColumnLocal`: the paired backward's pulled d_hidden, row 1958).
    product = (activation if isinstance(activation, Situ)
               else _Gated(_gate_function(activation, 'xla'), cast_rounded))
    return ColumnLocal(_ClampedGated(product, limit), rows_local=True)


@dataclasses.dataclass(frozen=True)
class _ClampedGated:
    """`gated_hook`'s product: the projections clamped by `limit` (`swiglu_clamped`), then `product`'s."""

    product: Callable[[jax.Array, jax.Array], jax.Array]
    limit: float | None

    def __call__(self, gate: jax.Array, up: jax.Array) -> jax.Array:
        return self.product(*swiglu_clamped(gate, up, self.limit))


def rounded_gated(hook: Callable, dtype) -> Callable:
    """A paired product's epilogue (`gemm.gemm`'s): its two accumulators rounded to `dtype` and `hook`'s
    gated product of the rounded pair (`gated_hook`), the three a fused gated MLP keeps
    (`dew.nn.gated_mlp.fused_products`, `dew.nn.moe.gated_experts`), declared column-local as `hook` is.
    Read out whole, the three outputs' registers put a paired launch's 128-column tile over an H100
    consumer's budget, so its launch took 64 columns, gathering its rows twice as often."""
    from dew.nn.kernels._gemm.hooks import ColumnLocal

    # Entrywise in its two accumulators, so a GEMM reads its tile out a chunk of columns at a time.
    return ColumnLocal(_RoundedPair(hook, jnp.dtype(dtype)), rows_local=True)


@dataclasses.dataclass(frozen=True)
class _RoundedPair:
    """`rounded_gated`'s epilogue: the two accumulators rounded to `dtype`, and `hook`'s product of them."""

    hook: Callable[[jax.Array, jax.Array], jax.Array]
    dtype: jnp.dtype

    def __call__(self, first: jax.Array, second: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        first, second = first.astype(self.dtype), second.astype(self.dtype)
        return first, second, self.hook(first, second)


@dataclasses.dataclass(frozen=True)
class _Gated:
    """`gated_product`'s arithmetic of a gate and an up projection: `activate(gate) * up` at fp32 and wider,
    else rounded where torch rounds it, each rounding `rounding`'s (`rounded_to`, or a kernel's
    `cast_rounded`). A value, not a closure, as each gated hook of it is: a lowering keyed by it holds, and a
    worker process takes it (`tuning.lowered_once`, `dew-certify`)."""

    activate: Callable[[jax.Array], jax.Array]
    rounding: Callable = rounded_to

    def __call__(self, gate: jax.Array, up: jax.Array) -> jax.Array:
        if _wide(gate, up):
            return self.activate(gate) * up
        dtype = jnp.result_type(gate, up)
        gate_fp32 = self.rounding(gate.astype(jnp.float32), gate.dtype)
        up_fp32 = self.rounding(up.astype(jnp.float32), up.dtype)
        activated = self.rounding(self.activate(gate_fp32), gate.dtype)
        return self.rounding(activated * up_fp32, dtype).astype(dtype)


def _wide(*operands: jax.Array) -> bool:
    """Whether the operands' product is fp32 or wider, which rounds nowhere (`gated_product`)."""
    return jnp.finfo(jnp.result_type(*operands)).bits >= 32


# Recomputed in the backward pass, as the norms are (`normalized_in_fp32`):
# a scanned stack otherwise stores five fp32 copies of the MLP width per
# token (TPU v6e, scanned 12-layer 512-wide decoder: 10.51 ms against 9.06
# and 1.33x the memory).
_recomputed = functools.partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)


def swiglu_clamped(gate: jax.Array, up: jax.Array, limit: float | None) -> tuple[jax.Array, jax.Array]:
    """A gated MLP's gate and up projections clamped before their product, the gate from above and
    the up projection both ways by `limit` (GLM-5.3-Flash's, modeling_glm5_next.py:98-104, and
    DeepSeek V4's experts'); unclamped where `limit` is None."""
    if limit is None:
        return gate, up
    return jnp.minimum(gate, limit), jnp.clip(up, -limit, limit)


def gated_product(activation: GatedActivation, *, implementation: str = 'auto',
                  axes=None) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """The product a gated MLP takes of its gate and up projections, rounded
    where torch rounds `act_fn(gate) * up`: the activation (silu 'swiglu', tanh
    gelu 'geglu', erf gelu 'geglu_exact') runs in fp32 and rounds to the gate's
    dtype, and the product rounds again. Every rounding is explicit
    (`rounded_to`), the inputs' included: left to XLA, a third of Qwen3-0.6B's
    bf16 products differed from transformers' by up to 2 ulp. fp32 and wider
    round nowhere. A `Situ` computes its own product. SwiGLU's
    `implementation` defaults to the generation's measured kernel, Rime's
    launch where its planner takes the call; off a GPU, 'rime' too runs
    XLA's product. GeGLU and SiTU remain XLA products. `axes`, the
    operands' logical axes, place the kernel on a mesh. The kernels are imported where a product is
    asked, not with this module, which every activation's user imports (row 6740's cache warmth)."""
    if isinstance(activation, Situ):
        return activation
    _gate_function(activation, implementation)
    return _dispatched(activation, implementation, axes, packed=False)


def packed_gated_product(activation: str, *, implementation: str = 'auto',
                         axes=None) -> Callable[[jax.Array], jax.Array]:
    """`gated_product` of one packed projection's `[..., 2, H]` output, gate
    then up, read where the projection wrote them: SwiGLU's kernel reads and
    writes the packed layout (`norm_swiglu.packed_swiglu`), and XLA's product
    recomputes from the packed output itself, so neither copies a half out.
    `axes` are the product's logical axes, `[..., H]`'s."""
    from .sharding import whole_along

    _gate_function(activation, implementation)
    product = _dispatched(activation, implementation, axes, packed=True)
    # The pair whole on each device before either product reads it (`whole_along`, row 12224), its mesh axis
    # moved onto the hidden width where it divides it, so each device computes its share (row 12225).
    return lambda gate_up: product(whole_along(gate_up, -2, onto=-1))


def _pair_halves(gate: jax.Array, up: jax.Array) -> tuple[jax.Array, jax.Array]:
    return gate, up


def _packed_halves(gate_up: jax.Array) -> tuple[jax.Array, jax.Array]:
    return gate_up[..., 0, :], gate_up[..., 1, :]


def _portable(activate, halves):
    """The XLA product of a gate and up projection that `halves(*operands)` reads from the operands
    (the two projections, or one packed output's two halves): `activate(gate) * up` at fp32 and
    wider, else rounded where torch rounds it (`_Gated`) and recomputed from the operands
    themselves in the backward, so a packed output is never copied into halves."""
    product = _Gated(activate)
    rounded_product = _recomputed(lambda *operands: product(*halves(*operands)))

    def portable(*operands: jax.Array) -> jax.Array:
        return product(*halves(*operands)) if _wide(*operands) else rounded_product(*operands)

    return portable


@functools.cache
def _portable_gated(activation: str, implementation: str, *, packed: bool):
    return _portable(_gate_function(activation, implementation),
                     _packed_halves if packed else _pair_halves)


@functools.cache
def _gated_ingress():
    from .sharding import sums_first

    return sums_first(_gated_body)


def _gated_body(*operands: jax.Array, activation: str, implementation: str, axes,
                packed: bool) -> jax.Array:
    from .kernels import norm_swiglu

    portable = _portable_gated(activation, implementation, packed=packed)
    if activation == 'swiglu':
        if packed:
            return norm_swiglu.packed_swiglu(operands[0], portable, axes=axes, implementation=implementation)
        return norm_swiglu.swiglu(operands[0], operands[1], portable, axes=axes,
                                  implementation=implementation)
    return portable(*operands)


def _dispatched_gated(*operands: jax.Array, activation: str, implementation: str, axes,
                      packed: bool) -> jax.Array:
    """Module-level gated activation body routed through one cached `sharding.sums_first` ingress and
    cached portable checkpoint body so `marked` spans reuse one top-level leaf without taxing eager calls."""
    return _gated_ingress()(*operands, activation=activation, implementation=implementation,
                            axes=axes, packed=packed)


def _dispatched(activation: str, implementation: str, axes, *, packed: bool):
    """The product over the operands: SwiGLU's kernel chooses and runs one placement
    for its call (every order of its derivative is the portable product's;
    every level runs the kernels), else `portable`, which every other activation runs, on the operands'
    sums where they hold partial ones (`sharding.sums_first`, row 17929). Whichever runs is
    one region of `activation`'s gated product over the operands (`derivative_kinds.Activation`: its
    activation and the rounded product, `_gate_function`, `_gated`); inlined, it is what the dispatcher
    emits."""
    return marked(derivative_kinds.Activation(activation, gated=True),
                  functools.partial(_dispatched_gated, activation=activation,
                                    implementation=implementation, axes=axes, packed=packed))
