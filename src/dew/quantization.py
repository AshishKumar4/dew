"""Quantization of a model's matmuls through Qwix, for training, serving and loading.

Qwix (google/qwix, Apache 2.0) describes quantization as rules over module
paths and applies them without editing the model. One call wraps the module,
and the matmuls that run inside the wrapped methods run quantized.

In Dew that call is `Quantization.apply`. A caller builds its model as
usual, then wraps it before the objective ever sees it. A direct
`qwix.quantize_model` call works too: Dew's own GEMM kernels ask Qwix's
public rule query (`qwix.pallas.get_current_rule`) and leave a matched
product to Qwix. Quantize a model once, through either path. A direct
call's traces are not keyed apart from the plain model's as
`Quantization.apply`'s are (`dew._cache.QUANTIZED_TRACE`), so a jitted helper
the two share needs Qwix's `disable_jit=True`. A run that sets
`--trainer.quantization` passes the objective to `RunConfig.train` instead,
and the model the objective holds is wrapped there, before anything
initialises it (`dew.training.quantization.quantize_trunk`). This module is
the model's: loading, adapters, training and serving read it, and it reads
nothing of training.

Training is fake-quantized. The parameter tree keeps fp32 master weights
with the same structure, so the checkpoint layout, the sharding derivation,
the Muon parameter split and Hugging Face loading are unchanged. Only the
forward and backward matmuls are quantized, with a straight-through
estimator on the backward pass.

Serving stores the weights quantized. `quantize_for_serving` runs Qwix's
post-training quantization: the returned variables hold each matched kernel
as int8 or fp8 values with their scales, and the returned module's matmuls
read them. `TextGeneration.quantized` applies it to a language model and
`TextToImage.quantized` to an image task's denoiser.

The vocabulary head stays fp32, like the rest of Dew's fp32 zones. Its
einsum runs in the objective's chunked cross entropy, outside any model
method Qwix wraps.

The `Quantization` fields follow MaxText's quantization settings where Qwix
has an equivalent. `dtype` is MaxText's `quantization` for the dynamic-range
forms, and `patterns` is its `quant_cfg_path`, written inline as the regexes
Qwix matches. The backward fields are Qwix's finer-grained version of the
same idea.

Two MaxText settings have no equivalent, and `dtype` accepts neither.
Static activation scaling (`fp8_full`) needs a calibration pass that Dew
has no hook for, and `nanoo_fp8` uses AMD-only kernels. KV-cache
quantization is not a weight quantization: the cache's own layout stores
int8 or float8 keys and values (`dew.nn.kv_cache`).

Qwix comes with the `quantization` extra (`pip install "dewml[quantization]"`).
It is imported inside the calls that need it, and without the package those
calls raise an error that names the extra.
"""
from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import importlib
import inspect
import itertools
import math
import re
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import core, linen as nn
from flax.core import meta
from flax.traverse_util import flatten_dict, unflatten_dict
from jax._src import core as jax_core
from jax.custom_derivatives import SymbolicZero

from dew._cache import INTERCEPTED, QUANTIZED_TRACE, outside_pricing, qwix_module
from dew._records import scoped
from dew.batch import merge, unboxed
from dew.layout import Coordinates
from dew.nn.dense import (
    QUANTIZATION,
    STORED_COLUMNS,
    RowsInterceptor,
    _contractions,
    _linear_site,
    dense_entry,
    packed_matrix,
    packed_ternary,
    rounding_rows,
)
from dew.nn.derivatives import contracted, straight_through, surrogate, with_tangents_formed
from dew.nn.fake_quant import (
    E2M1_MAX,
    E4M3_MAX,
    FP8_ROWS,
    fp4_codes,
    fp8_block_cast,
    fp8_blocks_on_host,
    fp8_codes,
    fp8_rows_fit_bf16,
    mxfp8_on_host,
)
from dew.nn.host_memory import fetched
from dew.nn.kernels.formats import PACKED_BANKS, Bf16Window, CodedRows
from dew.nn.kernels.generation import linear_map
from dew.nn.kernels.options import owned_program
from dew.nn.precision import (
    at_least_fp32,
    exact_float32,
    float32_einsum,
    twice_scaled,
    uncontracted,
    unrounded_head,
)
from dew.nn.programs import on_host
from dew.nn.protocols import Adapted
from dew.nn.sharding import abstract, leading_row

if TYPE_CHECKING:
    from qwix import QArray, QtProvider, QuantizationProvider
    from qwix._src.core.qarray import HowToQuantize

    from dew.batch import Variables
    from dew.diffusion.process import Conditioning
    from dew.nn.kernels.formats import PackedBank

QuantizedDtype = Literal["int8", "fp8"]
"""The gemm dtypes a run trains with: int8 on any backend, fp8 where the
backend lowers it (measured in docs/performance.md)."""

Rounding = Literal["uniform", "low_bit_uniform"]
"""How a quantized gradient rounds: Qwix's two stochastic modes."""


UNQUANTIZED = {
    "dew.nn.ssm.diagonal_recurrence":
        "a diagonal recurrence's chunk products, powers of its pole compounded over every step",
    "dew.nn.attention_residuals.depth_mixed":
        "depth attention's fp32 softmax over earlier layers' outputs and their weighted sum",
    "dew.nn.quantizers.nearest_codewords":
        "a vector quantizer's codeword distances, whose argmax a rounded product reorders",
    "dew.nn.kernels.xla_products.small_product":
        "a small matrix's product no layer projects: a router's logits, whose top-k a rounded product "
        "reorders (row 21810: a served mixture's router stored its kernel quantized, whose read refused it), "
        "a loop read's adapter's",
    "dew.nn.kv_cache.rotated": "the rotation a quantized cache applies before it rounds keys and values",
    "dew.lora._updated": "an adapter's factor product merged into the kernel it updates, a weight and not an "
                         "activation",
    "dew.lora._low_rank": "an adapter's update beside its base's product, its factors trained in float and "
                          "served so, as QLoRA serves them: no quantized tree holds them, and its base's "
                          "product quantizes",
}
"""The functions whose products a quantized model keeps in float, at the precision they pin, each
with why. Every other product a rule matches quantizes, whatever precision it pins: a quantized
product has none to honour. The providers run each through Qwix's intercept map (`_providers`), as
Qwix runs `pallas_call`, and inside a handler Qwix leaves the products unintercepted."""

def entry_methods(model: nn.Module) -> tuple[str, ...]:
    """Every method of `model`'s class that a caller can enter it through,
    the ones Qwix wraps: `__call__` and each public function the class or
    its bases define below `nn.Module`, `setup` aside. Qwix's interception is
    non-recursive over dynamic extent, so `__call__` reaching
    `hidden_states` quantizes once."""
    owned = [vars(layer) for layer in type(model).__mro__
             if issubclass(layer, nn.Module) and layer is not nn.Module]
    names = {name for space in owned for name, value in space.items()
             if (name == "__call__" or not name.startswith("_")) and name != "setup"
             and inspect.isfunction(value)}
    return tuple(sorted(names))


# MaxText's quantization settings, which these fields follow, are in its
# configs/base.yml:128-167.
@dataclasses.dataclass(frozen=True)
class Quantization:
    """Says how a run quantizes its trunk matmuls, for Qwix's provider."""

    dtype: QuantizedDtype = "int8"
    """The dtype weights and activations quantize to, in the forward pass."""
    weight_only: bool = False
    """Whether to quantize only the weights and keep activations in the compute dtype.

    Convolutions stay unquantized when this is set, because Qwix's serving
    provider refuses a convolution whose activations stay in float."""
    patterns: tuple[str, ...] = (".*",)
    """Regexes over module paths that select what is quantized, in Qwix's precedence order.

    The first rule whose regex fully matches a module's `/`-joined scope path
    wins. `'.*mlp.*'` quantizes the feed-forward blocks and leaves attention
    in fp32; the default quantizes every matmul of the wrapped methods, each expert's of a mixture among
    them, as a Dense's of its rows and matrix (`dew.nn.expert_rules`)."""
    calibration: str = "absmax"
    """The weight calibration method, in the form Qwix parses (`absmax,0.8`,
    for example). Dew keeps no copy of its grammar: Qwix refuses a method it
    does not know where it first quantizes a matched weight, not when this
    spec is built."""
    tile_size: int | None = None
    """The number of elements per tile for sub-channel scales along the contraction axis.

    Unset keeps per-channel scales, which are coarser and cheaper."""
    bwd_qtype: QuantizedDtype | None = None
    """The dtype gradients quantize to in the backward pass; unset keeps
    them in the compute dtype."""
    # Qwix draws the stream in qwix/_src/providers/qt.py:361.
    bwd_stochastic_rounding: Rounding | None = None
    """The stochastic rounding mode for the quantized gradients; unset rounds deterministically.

    Qwix draws from the `stochastic_rounding` RNG stream, which Dew's
    objectives fold off each step's key (`dew.objectives.base.training_rngs`);
    a custom objective passes it the same way."""

    def __post_init__(self) -> None:
        if self.dtype not in ("int8", "fp8"):
            raise ValueError(
                f"quantization trains in int8 or fp8, got {self.dtype!r}")
        if not self.patterns:
            raise ValueError(
                "quantization with no patterns quantizes nothing; pass "
                "('.*',) for the whole trunk")
        for pattern in self.patterns:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(
                    f"quantization pattern {pattern!r} does not compile: "
                    f"{error}") from error
        if self.tile_size is not None and self.tile_size < 1:
            raise ValueError(
                f"tile_size counts elements per tile, got {self.tile_size}")
        if self.bwd_qtype is not None and self.bwd_qtype not in ("int8", "fp8"):
            raise ValueError(
                f"bwd_qtype is int8, fp8 or unset, got {self.bwd_qtype!r}")
        if (self.bwd_stochastic_rounding is not None
                and self.bwd_stochastic_rounding not in ("uniform", "low_bit_uniform")):
            raise ValueError(
                "bwd_stochastic_rounding is 'uniform', 'low_bit_uniform' or "
                f"unset, got {self.bwd_stochastic_rounding!r}")

    def rule_for(self, scope: Sequence[str]) -> int | None:
        """The index of the pattern that quantizes the module at `scope` (its path of names), the
        first whose regex fully matches the `/`-joined path as Qwix matches it, or None for a module
        no pattern selects: read at the scopes the model stores it at (`stored_rule`), as the providers
        read their rules."""
        def first(path: str) -> int | None:
            return next((index for index, pattern in enumerate(self.patterns) if re.fullmatch(pattern, path)),
                        None)

        return stored_rule(first, "/".join(scope))

    def apply(self, model: nn.Module) -> nn.Module:
        """Return a copy of `model` whose trunk matmuls train in this spec's dtype.

        The copy is an instance of Qwix's subclass of the model's class, with
        each of its `entry_methods` wrapped. Everything
        the registry, the objective and the checkpoint code read from the
        model therefore still works. Invalid settings were already refused
        when the spec was constructed, all but the calibration method, which
        Qwix parses where it first quantizes a matched weight. Without Qwix
        installed, the call raises an error that names the extra.
        """
        return _qwix_wrapped(model, _providers()[0](_rules(self, training=True)), self)

    def keeps_products_linear(self, train: bool) -> bool:
        """Never: its products round their operands (`dew.registry.Wrapper.keeps_products_linear`)."""
        return False


@runtime_checkable
class QuantizedClass(Protocol):
    """A model class Qwix made for a `Quantization` (`_quantized`), which `_dew_quantization` names for the
    programs that run it (`dew.nn.kernels.options.compiler_options` reads its dtypes,
    `dew.nn.projections` its rules); a wrapper's class over it inherits it."""

    _dew_quantization: ClassVar[Quantization]


def _qwix_wrapped(model: nn.Module, provider: QuantizationProvider, wrapper: Quantization) -> nn.Module:
    """`model` with the matmuls of its `entry_methods` under Qwix's `provider`, in
    the class Qwix makes for the call, which names `wrapper` and the class it
    wraps (`dew.registry.WrapperClass`) for the model's record.

    Qwix holds one provider per model: it makes its class over the class the
    model's last Qwix call wrapped (qwix/_src/model.py:116-119), so a second
    call would drop the first quantization and every wrapper made over it,
    an adapter included. A model that already computes under Qwix, through
    Dew or a direct `qwix.quantize_model` call (`qwix.is_quantized`), is
    refused.
    """
    if _qwix().is_quantized(model):
        raise ValueError(f"{type(model).__name__} already computes under a Qwix quantization, which a "
                         f"second one would replace; quantize the model once")
    wrapped = _quantized(model, provider, wrapper)
    layer: Any = type(wrapped)
    layer._dew_wrapped = type(model)
    layer._dew_wrapper = staticmethod(lambda: wrapper)
    return wrapped


def _quantized(model: nn.Module, provider: QuantizationProvider, spec: Quantization) -> nn.Module:
    """`model` with the matmuls of its `entry_methods` under Qwix's `provider`, in the class Qwix
    makes for the call, a `QuantizedClass` of `spec`,
    each method tracing what it calls under the provider's kind and `spec` in `QUANTIZED_TRACE`, which
    names `spec` as its policy for the layers that read its rules (`quantized_products`)."""
    quantized = quantize_with(model, provider, methods=entry_methods(model),
                              key=(type(provider).__name__, spec), policy=spec)
    layer: Any = type(quantized)
    layer._dew_quantization = spec
    return quantized


def quantize_with(model: nn.Module, provider: QuantizationProvider, *,
                  methods: Sequence[str] = ("__call__",), key: Hashable | None = None,
                  policy: Quantization | None = None) -> nn.Module:
    """Qwix's `quantize_model(model, provider, methods=methods)`, each of `methods` tracing what it
    calls under `key` in `QUANTIZED_TRACE` (by default the provider's kind and the provider): the
    way Dew runs a model Qwix quantizes with a provider of its own, so Qwix owns the products the
    thread tracing it forms (`dew.nn.precision.accumulated`) and no other thread's, and its traces
    stay apart from the plain model's. `key` is the caller's, opaque; `policy` is the `Quantization`
    the provider follows, whose rules a layer reads (`quantized_products`), or None for a provider whose
    rules Dew does not know."""
    quantized = _qwix().quantize_model(model, provider, methods=methods)
    layer = type(quantized)
    trace = QuantizedTrace((type(provider).__name__, provider) if key is None else key, policy)
    for name in methods:
        setattr(layer, name, _keyed(getattr(layer, name), trace))
    # The class's identity, which its model's name and module (Qwix's class carries them) do not state: the
    # classes it quantizes and what its methods trace under (`dew._stated`'s "made class").
    layer._dew_made = (quantize_with, (layer.__bases__, trace))
    return quantized


@dataclasses.dataclass(frozen=True)
class QuantizedTrace:
    """What a quantized model's methods trace under (`QUANTIZED_TRACE`, which jit's cache keys on): the
    caller's opaque cache `key`, and the `Quantization` its provider follows (`policy`), or None for a
    provider whose rules Dew does not know."""

    key: Hashable
    policy: Quantization | None

    @property
    def rounds_stochastically(self) -> bool:
        """Whether a product it quantizes may round its gradient stochastically, drawing the
        `stochastic_rounding` stream: any under a provider whose rules Dew does not know, else where the
        policy's gradients quantize and round so (`Quantization.bwd_stochastic_rounding`)."""
        policy = self.policy
        return policy is None or (policy.bwd_qtype is not None and policy.bwd_stochastic_rounding is not None)


def _keyed[**Arguments, Result](method: Callable[Arguments, Result],
                                 trace: QuantizedTrace) -> Callable[Arguments, Result]:
    """`method` run under `trace` in `QUANTIZED_TRACE`: a trace around the quantized model's call (a `dew.jit`
    step) keys on it and on what it reads itself, never on the rules its provider answers within the call
    (`dew.nn.qwix_rules.qwix_rule`, a fact of Qwix's interception alone)."""
    @functools.wraps(method)
    def keyed(*args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
        with QUANTIZED_TRACE(trace), INTERCEPTED(new_value=True):
            return method(*args, **kwargs)
    return keyed


@dataclasses.dataclass(frozen=True)
class QuantizedProducts:
    """How the Qwix quantization a call runs under changes the products of a submodule and of the
    modules under it (`quantized_products`). `inputs`: their activations quantize, or their gradients
    do, so the submodule is no linear map of its input, which a layer that applies it to another
    operand (MLA's absorbed kv_b_proj) needs it to be; a weight-only rule with float gradients leaves it
    linear, by its quantized matrix. `weights`: their weights quantize, so the submodule multiplies by
    no weight it holds, which a layer that moves its weights (an in-context memory's recurrence) needs
    it to. `stochastic`: their gradients quantize and round stochastically, so a call that runs their
    backward draws the `stochastic_rounding` stream (an in-context memory's inner steps)."""

    inputs: bool
    weights: bool
    stochastic: bool = False


def quantized_products(module: nn.Module, name: str | None = None) -> QuantizedProducts:
    """How the Qwix quantization the call runs under (`QUANTIZED_TRACE`) changes the products of the
    bound `module`'s submodule `name` and the modules under it (`QuantizedProducts`), as its policy's
    rules select their paths: the submodule's own, and the scope of each parameter it holds. Without a
    `name`, the products `module` forms in its own scope, which Qwix selects by that scope alone (a
    decoder's tied head, its table multiplied where the decoder runs)."""
    trace: QuantizedTrace | None = QUANTIZED_TRACE.value
    if trace is None:
        return QuantizedProducts(inputs=False, weights=False)
    policy = trace.policy
    if policy is None:
        # A trace that names no policy (a provider of the caller's own) may quantize anything.
        return QuantizedProducts(inputs=True, weights=True, stochastic=True)
    if name is None:
        scopes = {tuple(module.path)}
    else:
        scope = (*module.path, name)
        params = flatten_dict(dict(module.variables.get("params", {}).get(name, {})))
        scopes = {scope, *((*scope, *leaf[:-1]) for leaf in params)}
    if all(policy.rule_for(path) is None for path in scopes):
        return QuantizedProducts(inputs=False, weights=False)
    # Whether a product the rule selects rounds stochastically, a weight-only rule's matmuls among them,
    # is its operation's, which no parameter states: a rule that rounds stochastically counts as
    # drawing the stream (a weight-only rule over a convolution's products alone draws none).
    return QuantizedProducts(inputs=not policy.weight_only or policy.bwd_qtype is not None, weights=True,
                             stochastic=trace.rounds_stochastically)


class LinearProducts(nn.Module):
    """What a layer that reads its submodules' products asks of them, answered here for a plain call and
    by a method interceptor that changes it for itself (`dew.lora`'s, a checkpoint's input quantization's):
    the kernel each multiplies by (`applied_kernel`), whether it multiplies its input as a linear map
    (`nonlinear_input`), and whether it is that map by its own kernel (`linear_product`). A model's head
    and continuum level, MLA's absorbed projection and an in-context memory's heads read them."""

    def applied_kernel(self, name: str) -> jax.Array:
        """The kernel the submodule `name` multiplies its input by on this call: its own, a packed one's
        values decoded where it holds one (`dew.nn.dense.packed_matrix`: each code times its block's scale
        times the matrix's, `NvFp4.decoded` times its factor, held nowhere, row 11740). A method
        interceptor that changes that answers for itself: `dew.lora`'s adds its factors' update, and a
        frozen FP8 site's is its codes decoded. `get_variable` hands back the box the kernel was drawn in
        (`nn.with_logical_partitioning`)."""
        from dew.nn.kernels.formats import TernaryWeights

        module = getattr(self, name)
        kernel = packed_matrix(module, "kernel", lambda: module.get_variable("params", "kernel"))
        if isinstance(kernel, Bf16Window):
            # A lossless bfloat16 window's weights, each its bits again (row 5387), once the format admits
            # its window (`Bf16Window.admitted`, as every reader of it asks).
            return kernel.admitted().decoded()
        if isinstance(kernel, TernaryWeights):
            # A BitNet b1.58 matrix's codes times its scale (row 1464), once the format admits it.
            return kernel.admitted().decoded(jnp.float32)
        return packed_values(kernel) if isinstance(kernel, PACKED_BANKS) else meta.unbox(kernel)

    def nonlinear_input(self, name: str, qwix: bool = True, input_scales: bool = True) -> bool:
        """Whether this call computes the submodule `name`, or a module under it, other than as a linear
        map of its input: as the Qwix quantization the call runs under quantizes its activations or
        gradients (`quantized_products`; a weight-only rule leaves it linear, by its quantized matrix),
        read where `qwix`, and as a method interceptor answers for itself (a checkpoint's input
        quantization, read where `input_scales`, and frozen FP8 products, `dew.lora`'s dropout on a
        training forward). A packed BitNet b1.58 kernel's layer quantizes its input a token at a time, always
        (`dense.Dense._packed`, row 1464)."""
        if packed_ternary(getattr(self, name)):
            return True
        return qwix and quantized_products(self, name).inputs

    def linear_product(self, name: str) -> bool:
        """Whether this call computes the submodule `name` as the linear map of its input by the kernel it
        holds: neither its input (`nonlinear_input`) nor its kernel (Qwix's quantized weights) rounded."""
        return not (self.nonlinear_input(name) or quantized_products(self, name).weights)


QWIX_WEIGHT_CALIBRATIONS = ("absmax", "absmax,<scale>")
"""The weight calibrations whose rounding `rounding_growth` bounds: Qwix's absmax, scaled by a clip where
one is given; another's range is the data's in a way no norm of it bounds."""


def rounding_growth(module: nn.Module, name: str | None, contraction: int, dtype) -> tuple[float, float]:
    """How much the Qwix quantization the call runs under (`QUANTIZED_TRACE`, `quantized_products`) can
    grow the 2-norms of the two operands the bound `module`'s submodule `name` multiplies (without a
    `name`, a product `module` forms in its own scope), over a contraction of `contraction`, its operands
    of `dtype`: (its input's, its kernel's), 1 where that operand is not quantized.

    Qwix scales each operand per channel, its every non-contracted axis, over the contraction or each tile
    of `Quantization.tile_size` along it (qwix/_src/core/dot_general.py, `get_how_to_quantize`), so a
    group of g values whose largest is M rounds by step / 2 each: int8 by c M / 255 (absmax over Qwix's
    symmetric bound 127.5), fp8 e4m3fn by 2^-4 of the value and at most 2^-10 c M / 448 below its normal
    range, c the weight calibration's clip (an activation's 1, Qwix's default absmax, dynamic). As M is
    at most the group's 2-norm, the group's norm grows by at most 1 + sqrt(g) c / 255, or
    1 + 2^-4 + sqrt(g) c 2^-10 / 448, and the operand's, its groups', by the same; a value clipped moves
    toward zero. Qwix takes a scale below sqrt of the operands' dtype's least normal number as 1
    (qwix/_src/core/qarray.py, `compute_scale_zero_point`), where an operand rounds as itself does: a
    value below half the format's least step, q (int8's 1/2, e4m3fn's subnormal 2^-10), rounds to 0, and
    one above moves by at most q, at most its own size, or by 2^-4 of itself in fp8's normal range, so it
    grows to at most twice itself. Where c M / B < sqrt(tiny) can meet a value of q or more, B
    sqrt(tiny) / c > q (B, Qwix's symmetric bound: 127.5, 448), an operand's norm grows by at most 2:
    float16's operands, and float32's under a clip small enough. A clip is finite and positive.

    A weight calibration but `QWIX_WEIGHT_CALIBRATIONS` is refused: its clip is not one these read. A
    rule that quantizes the backward (`Quantization.bwd_qtype`) rounds the gradient a step follows, which
    can reverse a small one formed by cancellation, so no curvature bound makes the step a descent: refused.
    A provider of the caller's own (no `Quantization`) is refused too, its rounding unknown."""
    trace: QuantizedTrace | None = QUANTIZED_TRACE.value
    if trace is None or not quantized_products(module, name).weights:
        return 1.0, 1.0
    policy = trace.policy
    site = "/".join((*module.path, *([] if name is None else [name])))
    if policy is None:
        raise ValueError(f"{site} computes under a Qwix provider of the caller's own, whose rounding no "
                         "bound here reads")
    method, *arguments = policy.calibration.split(",")
    if method != "absmax" or len(arguments) > 1:
        raise ValueError(f"a bound through {site} reads how far its Qwix "
                         f"quantization rounds its kernel, which the weight calibration "
                         f"{policy.calibration!r} does not bound; the bounded ones are "
                         f"{', '.join(QWIX_WEIGHT_CALIBRATIONS)}")
    if policy.bwd_qtype is not None:
        raise ValueError(f"a damped step through {site} follows the gradient Qwix's rule rounds in the "
                         f"backward ({policy.bwd_qtype}), which can reverse a small gradient formed by "
                         f"cancellation, so no curvature bound makes the step a descent: quantize the "
                         f"forward alone, or step it undamped")
    clip = float(arguments[0]) if arguments else 1.0
    if not math.isfinite(clip) or clip <= 0:
        raise ValueError(f"a weight calibration's clip is finite and positive, not {policy.calibration!r}")
    group = contraction if policy.tile_size is None else min(policy.tile_size, contraction)
    bound, step = (127.5, 0.5) if policy.dtype == "int8" else (E4M3_MAX, 2.0 ** -10)
    tiny = math.sqrt(float(jnp.finfo(dtype).tiny))

    def growth(scale: float) -> float:
        if policy.dtype == "int8":
            grown = 1 + math.sqrt(group) * scale / 255
        else:
            grown = 1 + 2 ** -4 + math.sqrt(group) * scale * 2 ** -10 / E4M3_MAX
        # A scale Qwix takes as 1 (the docstring) can meet a value it rounds to nonzero.
        return max(grown, 2.0) if bound * tiny / scale > step else grown

    return (1.0 if policy.weight_only else growth(1.0)), growth(clip)


def intercepted_nonlinear(module: LinearProducts, name: str, input_scales: bool = True) -> bool:
    """Whether a method interceptor computes the bound `module`'s submodule `name` other than as a linear
    map of its input (`nonlinear_input`, read apart from Qwix's quantization, which `rounding_growth`
    bounds): a frozen FP8 product, an adapter's dropout, and a checkpoint's quantizer of its input where
    `input_scales` (a bound that reads the quantizer's own rounding passes False)."""
    return module.nonlinear_input(name, qwix=False, input_scales=input_scales)


def _quantized_array() -> type | None:
    """Qwix's `QArray` where Qwix is loaded, else None: a stored quantized array exists only then, so a tree
    without one never imports Qwix (`dew._cache.qwix_module`, which waits for an import another thread began,
    rows 11804, 21482)."""
    qwix = qwix_module("qwix")
    return None if qwix is None else qwix.QArray


@functools.cache
def stored_paths(path: str) -> tuple[str, ...]:
    """The `/`-joined module paths a model stores the module at `path` under: a scanned run's (a stack's
    module naming several layers or prediction depths, `layer_names.run_members`: `layers_3_7`) each of its
    members' own (`layers_3` … `layers_7`), as its initialization calls them, a checkpoint holds them and a
    rule names them; any other path itself."""
    from dew.nn.backbones.layer_names import run_members

    choices = []
    for part in path.split("/"):
        run = run_members(part)
        choices.append((part,) if run is None or len(run[1]) < 2
                       else tuple(f"{run[0]}{member}" for member in run[1]))
    return tuple("/".join(parts) for parts in itertools.product(*choices))


_APPLIED_AT: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("dew_rules_applied_at",
                                                                             default=())


@contextlib.contextmanager
def applied_at(path: Sequence[str]) -> Iterator[None]:
    """Within the block, a module applied afresh (its own root: a layer's shape probe,
    `CausalTransformer.residual_dtype`) reads each rule beneath `path`, the scope its model holds it at, as
    its products there do (`stored_rule`): from its own root a rule naming the layer matched nothing."""
    token = _APPLIED_AT.set(tuple(path))
    try:
        yield
    finally:
        _APPLIED_AT.reset(token)


def stored_rule(index: Callable[[str], int | None], path: str) -> int | None:
    """The rule `index` gives the module at `path` as the model stores it (`stored_paths`, beneath the scope a
    module applied afresh is held at, `applied_at`): a scanned run's its layers' one rule, which their
    initialization quantized them by (row 21804: a rule naming layers by index matched none of a run's, whose
    products then took none, a float product reading the banks stored quantized); a run whose layers read
    different rules is refused, one program running them all."""
    path = "/".join((*_APPLIED_AT.get(), *([path] if path else [])))
    found = {index(each) for each in stored_paths(path)}
    if len(found) > 1:
        raise ValueError(f"the layers of the scanned run at {path} read different quantization rules "
                         f"({', '.join(map(str, sorted(found, key=str)))}), where one program runs them all: "
                         "select every layer of a run alike")
    (rule,) = found
    return rule


def quantized_in(tree, dtype):
    """`tree` with each stored quantized array in it (Qwix's `QArray`) read in `dtype`, its scales cast and
    its codes as stored, every other leaf as it is: a served kernel's promotion to the dtype its module
    computes in (the serving provider's `promote_dtype`, a served expert bank's product,
    `expert_rules.ruled_product`), which Qwix's annotated wrapper's own `astype` refuses
    (`flax_util.update_boxed` takes boxes and arrays alone, not the QArray inside it)."""
    quantized = _quantized_array()
    if quantized is None:
        return tree

    def coded(leaf) -> bool:
        return isinstance(leaf, quantized)

    return jax.tree.map(lambda leaf: leaf.astype(dtype) if coded(leaf) else leaf, tree, is_leaf=coded)


def quantized_like(values: jax.Array, stored: Annotated) -> Annotated:
    """`values`, matrices of the shape of `stored`'s (a served bank's rows: a trained whole expert's,
    `dew.nn.kept_slices.with_slices`), rounded to the dtype `stored` was quantized from (its scales', Qwix's
    quantization keeping its input's) as a merge holds them, then quantized by `stored`'s own recipe, each
    matrix by its own columns as its storage quantized it: the rows of the bank `stored` and `values` make,
    quantized whole."""
    held = jnp.asarray(values).astype(stored.array.scale.dtype)
    coded = _qwix("qwix._src.core.qarray").quantize(held, stored.how)
    # The annotation's one array node: its leaves in the order its array's are.
    leaves = zip(jax.tree.leaves(coded), jax.tree.leaves(stored), strict=True)
    return jax.tree.unflatten(jax.tree.structure(stored), [new.astype(old.dtype) for new, old in leaves])


def dequantized(stored: Annotated) -> jax.Array:
    """`stored`'s values, each code times its scale in the dtype it was quantized from (its scales')."""
    return _qwix().dequantize(stored.array)


def holds_quantized(params: Mapping) -> bool:
    """Whether `params` holds a stored quantized array (`QArray`): its leaves' types read alone, no array
    touched."""
    quantized = _quantized_array()
    if quantized is None:
        return False
    leaves = jax.tree.leaves(params, is_leaf=lambda leaf: isinstance(leaf, quantized))
    return any(isinstance(leaf, quantized) for leaf in leaves)


def held_scales(params: Mapping) -> Mapping:
    """A layer's `params` with each stored quantized array's scale (and zero point, Qwix's `QArray`) behind
    an optimization barrier: a scanned run's layer, its params sliced from the scan's stacked rows, reads its
    served kernels' scales as the unrolled stack's layer does. The slice fused into a dequantizing
    projection's fusion with RoPE (XLA:CPU), which kept LLVM from sharing the scale across RoPE's halves and
    its rotation from contracting to fused multiply-adds: the served forward then rounded twice where the
    unrolled one and quantized training round once (row 12078)."""
    quantized = _quantized_array()
    if quantized is None:
        return params

    def held(leaf):
        if not isinstance(leaf, quantized):
            return leaf
        zero = leaf.zero_point
        return dataclasses.replace(leaf, scale=jax.lax.optimization_barrier(leaf.scale),
                                   zero_point=None if zero is None else jax.lax.optimization_barrier(zero))

    return jax.tree.map(held, params, is_leaf=lambda leaf: isinstance(leaf, quantized))


def _qwix(module: str = "qwix") -> ModuleType:
    """Qwix's `module`, imported when a call needs it; without Qwix, an error
    that names the extra which installs it."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        if error.name != "qwix":
            raise
        raise ModuleNotFoundError(
            'quantization runs on Qwix; install it with pip install "dewml[quantization]"', name="qwix"
        ) from error



InputKind = Literal["fp8", "nvfp4", "fp8_rows"]
"""A checkpoint input quantizer's format: ModelOpt's static FP8, NVFP4, or FP8 at scales formed of each row as
the model runs (`InputQuantization.rows`)."""

InputFormat = Literal["compressed-tensors", "modelopt"]
"""Whose NVFP4 local-scale arithmetic a checkpoint's inputs follow."""

INPUT_SCALES: dict[InputKind, str] = {"fp8": "fp8_input_scale", "nvfp4": "nvfp4_input_global_scale",
                                      "fp8_rows": "fp8_input_rows"}
"""Each input format's leaf in `QUANTIZATION`: ModelOpt's static FP8
multiplier (amax/448) or the NVFP4 global scale, one float32 scalar a site,
or the mark of a site whose rows form their own scales, a one nothing reads."""


FROZEN_FP8 = ("fp8_forward", "fp8_forward_scale", "fp8_dgrad", "fp8_dgrad_scale")
"""A frozen FP8 site's leaves in `QUANTIZATION`: its `[in, out]` kernel's E4M3
codes for the forward product, `[out, in]`, and for the input gradient,
`[in, out]`, each beside one float32 scale a row (`frozen_fp8_leaves`)."""


def frozen_fp8_leaves(kernel: jax.typing.ArrayLike) -> dict[str, jax.Array | np.ndarray]:
    """A frozen `[in, out]` kernel packed once for both products it takes part
    in, each direction's rows scaled on their own by the one FP8 block cast
    (`dew.nn.fake_quant.fp8_block_cast` over `(1, width)` blocks), on the
    kernel's resident devices without a host gather; a host input stays on the host: the
    forward's `[out, in]` rows contract the input, the input gradient's
    `[in, out]` rows the output's cotangent. A forward row's scale is a
    contracting-axis scale of the other direction, so the two are quantized
    apart. The two E4M3 copies replace the kernel in the train state
    (`frozen_fp8_kernel` decodes it back), two bytes a parameter, a bf16
    kernel's, so the gain over a bf16 base is the products' rate."""
    from jax import core

    resident = isinstance(kernel, (jax.Array, core.Tracer))
    kernel = jnp.asarray(kernel, jnp.float32) if resident else np.asarray(kernel, np.float32)
    if kernel.ndim != 2:
        raise ValueError(f"a frozen FP8 site packs a two-axis [in, out] kernel, got shape {kernel.shape}")
    cast = fp8_block_cast if resident else fp8_blocks_on_host
    forward, forward_scale = cast(kernel.T, (1, kernel.shape[0]))
    dgrad, dgrad_scale = cast(kernel, (1, kernel.shape[1]))
    return dict(zip(FROZEN_FP8, (forward, forward_scale, dgrad, dgrad_scale), strict=True))


def frozen_fp8_kernel(leaves: Mapping[str, jax.typing.ArrayLike]) -> jax.Array:
    """The `[in, out]` kernel a frozen FP8 site's `leaves` hold, in float32:
    each forward code widened times its row's scale (`frozen_fp8_leaves`), the
    rows the forward product multiplies by, for a merge, an export or a head's
    vocabulary rows (`CausalTransformer.applied_kernel`), traced or not."""
    forward, scale = fetched((leaves[FROZEN_FP8[0]], leaves[FROZEN_FP8[1]]))
    return (jnp.asarray(forward, jnp.float32) * jnp.asarray(scale, jnp.float32)).T


def decoded_frozen_fp8(variables: Variables) -> Variables:
    """`variables` with each frozen FP8 site's kernel decoded from its packed codes into `params`
    (`frozen_fp8_kernel`) and its codes gone: the float tree the record packed, which a merge sums an
    adapter into (`dew.lora.Adapter.merge`) and an in-context memory starts from as its W_0
    (`dew.nn.memory`). Every other `QUANTIZATION` leaf, an input's scale, stays; the collection goes
    when the codes were all it held."""
    held = flatten_dict(dict(variables.get(QUANTIZATION, {})))
    sites = {path[:-1] for path in held if path[-1] == FROZEN_FP8[0]}
    if not sites:
        return variables
    kernels = {(*site, "kernel"): frozen_fp8_kernel({leaf: jnp.asarray(held[(*site, leaf)])
                                                     for leaf in FROZEN_FP8}) for site in sites}
    rest = {path: leaf for path, leaf in held.items() if not (path[:-1] in sites and path[-1] in FROZEN_FP8)}
    decoded = {name: tree for name, tree in variables.items() if name != QUANTIZATION}
    decoded["params"] = unflatten_dict({**flatten_dict(dict(variables.get("params", {}))), **kernels})
    return {**decoded, QUANTIZATION: unflatten_dict(rest)} if rest else decoded


def coded_tables(variables: Variables, *, sites: Sequence[str]) -> Variables:
    """`variables` with each frozen lookup table of `sites` (`/`-joined paths of the modules holding one as
    their `embedding`, under `params` or a frozen base's `FROZEN`: an n-gram table's `layers_1/engram/embed`)
    held as its rows' codes (`formats.CodedRows`: one E4M3 block a row, `fake_quant.fp8_block_cast`, a host
    array's cast on the host) in `QUANTIZATION` at its module's path, its parameter gone, which its lookup
    reads by its rows and decodes where they land (`dew.nn.host_memory.rows_at`, row 19339), and a product
    over every row (a tied head's) reads its rows decoded where it reads them
    (`dew.nn.blocks.TokenEmbedding.contracted`, rows 19592 and 19623): a byte a weight where four were, a host
    table's codes and scales alone crossing. A site of no such table is refused by its name; frozen, its
    lookup takes no gradient in it."""
    from dew.batch import FROZEN

    trees = {name: flatten_dict(dict(variables[name])) for name in ("params", FROZEN) if name in variables}
    held = {}
    for site in sorted({tuple(part for part in site.split("/") if part) for site in sites}):
        path = (*site, "embedding")
        owner = next((name for name, tree in trees.items() if path in tree), None)
        if owner is None:
            raise ValueError(f"no lookup table at {'/'.join(site)}: its module holds no embedding under "
                             f"params or {FROZEN}")
        held[path] = _coded_table(meta.unbox(trees[owner].pop(path)))
    coded = {**flatten_dict(dict(variables.get(QUANTIZATION, {}))), **held}
    return {**variables, **{name: unflatten_dict(tree) for name, tree in trees.items()},
            QUANTIZATION: unflatten_dict(coded)}


def _coded_table(table: jax.Array | np.ndarray) -> CodedRows:
    """`table` `[..., D]` as its rows' codes (`formats.CodedRows`, `coded_tables`): each row one E4M3 block,
    cast where the table lies (a host array's on the host, `fp8_blocks_on_host`)."""
    width = table.shape[-1]
    if isinstance(table, jax.Array):
        codes, scales = fp8_block_cast(table.reshape(-1, width), (1, width))
    else:
        codes, scales = fp8_blocks_on_host(np.asarray(table).reshape(-1, width), (1, width))
    return CodedRows(codes.reshape(table.shape), scales.reshape(*table.shape[:-1], 1))


@dataclasses.dataclass(frozen=True)
class MatrixGeometry:
    """A target's matrix as its adapter reads it (row 19373): its shape as the module multiplies it (`[in,
    out]`, a bank's `[experts, in, out]`), and what holds it: the module's `kernel`, a frozen FP8 site's
    codes (`FROZEN_FP8`), or a load's packed codes (`dense.packed_matrix`), which only a merge would rewrite
    (`dew.lora.LoRA.merge` refuses them): a bind, a save and a call read its shape, the adapter's update
    added beside the module's product."""

    shape: tuple[int, ...]
    held: Literal["kernel", "fp8", "packed"]


def matrix_geometry(variables: Variables, path: tuple[str, ...]) -> MatrixGeometry:
    """The matrix of the module at `path` (under `params`) in `variables` (`MatrixGeometry`), read without
    decoding any codes."""
    from dew.nn.kernels.formats import PACKED_FORMATS

    site = variables.get(QUANTIZATION, {})
    for name in path[1:]:
        site = site.get(name, {}) if isinstance(site, Mapping) else {}
    if isinstance(site, Mapping) and FROZEN_FP8[0] in site:
        # A frozen FP8 site's codes are [out, in], its kernel's transpose.
        return MatrixGeometry(tuple(reversed(np.shape(site[FROZEN_FP8[0]]))), "fp8")
    if isinstance(site, Mapping) and isinstance(packed := site.get("kernel"), PACKED_FORMATS):
        return MatrixGeometry(tuple(packed.shape), "packed")
    held: Any = variables
    for name in (*path, "kernel"):
        held = held[name]
    return MatrixGeometry(tuple(np.shape(held)), "kernel")


def bf16_windows(variables: Variables, *, sites: Sequence[str]) -> Variables:
    """`variables` with each frozen bfloat16 `[in, out]` kernel of `sites` (`/`-joined paths of `dew.nn.Dense`
    layers under `params`, named, "" the root's: a kernel's rank and name do not say its layer reads a
    window, a one-axis DenseGeneral's reads its parameter) stored as its lossless window
    (`formats.Bf16Window`, row 5387) in `QUANTIZATION` at its layer's path, its parameter gone, which its
    Dense serves as it is (`dense.packed_matrix`): 13 bits a weight where 16 were, each weight its bits
    again decoded. A kernel no window holds (a group of more escapes than it stores) is refused by its
    site's name, as is a named site of no such kernel; frozen, its layer takes no gradient in it. A kernel
    resident on devices is encoded where it lives, its planes placed as its columns and depths are
    (`_resident_window`), so no process reads a value it does not hold (row 13702)."""
    params = flatten_dict(dict(variables.get("params", {})))
    # A kernel boxed with its logical axes (`nn.LogicallyPartitioned`, a Dense's `kernel_axes`) read as its
    # value, its window's planes placed as it is.
    values = {path: meta.unbox(leaf) for path, leaf in params.items() if path[-1] == "kernel"}
    kernels = {path[:-1]: leaf for path, leaf in values.items()
               if isinstance(leaf, (jax.Array, np.ndarray)) and jnp.ndim(leaf) == 2
               and jnp.result_type(leaf) == jnp.bfloat16}
    named = {tuple(part for part in site.split("/") if part) for site in sites}
    if missing := named - set(kernels):
        raise ValueError(f"no two-axis bfloat16 kernel at {sorted('/'.join(site) for site in missing)}")
    windows = {(*site, "kernel"): _window(kernels[site], "/".join(site)) for site in sorted(named)}
    held = {**flatten_dict(dict(variables.get(QUANTIZATION, {}))), **windows}
    rest = {path: leaf for path, leaf in params.items() if path not in windows}
    return {**variables, "params": unflatten_dict(rest), QUANTIZATION: unflatten_dict(held)}


def _window(kernel: jax.Array | np.ndarray, site: str):
    """`kernel`'s lossless window (`Bf16Window.of`): a host array's encoded whole, as is a resident one on a
    single process or one a process holds on a device of its own (its default's, no mesh's names). Under a
    pool of processes one placed by a mesh's names is encoded where it lives (`_resident_window`) on every
    process alike, its planes placed as its columns are, whichever processes hold it; every process agrees
    on it where the mesh spans the pool (`agreed` meets every process), and none waits on a peer where it
    does not (a mesh of one process's devices, which that process windows alone)."""
    from jax.sharding import NamedSharding

    from dew.nn.sharding import sums_taken

    if isinstance(kernel, jax.Array):
        kernel = sums_taken(kernel)
    if (isinstance(kernel, jax.Array) and jax.process_count() > 1
            and isinstance(sharding := kernel.sharding, NamedSharding)):
        processes = {device.process_index for device in sharding.device_set}
        return _resident_window(kernel, sharding, site, agree=len(processes) == jax.process_count())
    return Bf16Window.of(np.asarray(kernel), site=site)


def _resident_window(kernel: jax.Array, sharding: jax.sharding.NamedSharding, site: str, *, agree: bool):
    """A resident `[depth, width]` kernel's window encoded where it lives, as `frozen_fp8_leaves` packs one
    on its resident devices: each distinct shard's columns encoded from the shard its process holds by the
    window's own codec (`formats.window_planes`, at its served layout, `formats.WINDOW`), each plane
    `[width, groups * words]` placed on the kernel's devices as its columns are and in their memory (a
    column split the planes' rows; a kernel offloaded to the host keeps its planes there), a process
    holding none of them (one outside the kernel's devices) stating their dtype. With `agree`, every process
    of the kernel's mesh agrees on the encoding (`_coordination.agreed`): one holding a group no window
    holds refuses on every process, none left waiting. A kernel split by its depth is refused by the site's
    name: its window decodes each
    column's depths through one permutation across its groups (`Bf16Window.decoded`), which no device
    holding a part of them can take where it lives. `sharding`, the kernel's, names a mesh (`_window`)."""
    from jax.sharding import NamedSharding, make_single_device_sharding

    from dew._coordination import agreed
    from dew.nn.kernels.formats import WINDOW, column_axes, window_planes
    from dew.nn.sharding import spec_partitions, sums_taken, with_partitions

    kernel = sums_taken(kernel)
    if isinstance(kernel.sharding, NamedSharding):
        sharding = kernel.sharding
    depth, width = kernel.shape
    rows, columns = spec_partitions(sharding.spec, 2)[:2]
    # The depth's partition's size: a named axis of one device leaves each column whole.
    named = (rows,) if isinstance(rows, str) else rows or ()
    split = math.prod(sharding.mesh.shape[axis] for axis in named)
    if split > 1:
        raise ValueError(f"{site}'s kernel is split by its depth ({rows!r}), which its window's decode reads "
                         "whole for each column: window it split by its columns alone")
    # The planes placed by the columns alone: a depth name of one device, kept on them, would mark the
    # axis the window's decode permutes as split (an Explicit one's gather refuses it).
    planes = NamedSharding(sharding.mesh, with_partitions(sharding.spec, column_axes((rows, columns))),
                           memory_kind=sharding.memory_kind)

    def encoded() -> tuple[list[jax.Array], list[jax.Array]]:
        held: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        words, meta = [], []
        for shard in kernel.addressable_shards:
            key = shard.index[1].indices(width)[:2]
            if key not in held:
                held[key] = window_planes(np.asarray(shard.data), site=site)
            placed = make_single_device_sharding(shard.device, memory_kind=sharding.memory_kind)
            words.append(jax.device_put(held[key][0], placed))
            meta.append(jax.device_put(held[key][1], placed))
        return words, meta

    words, meta = agreed(f"{site}'s bfloat16 window", encoded) if agree else encoded()
    groups = depth // WINDOW.group
    return Bf16Window(
        jax.make_array_from_single_device_arrays((width, groups * WINDOW.words), planes, words,
                                                 dtype=np.uint32),
        jax.make_array_from_single_device_arrays((width, groups * WINDOW.meta_words), planes, meta,
                                                 dtype=np.uint32))


def bank_axes(table: Mapping[tuple[str, ...], tuple[str | None, ...]], variables: Variables
              ) -> dict[tuple[str, ...], tuple[str | None, ...]]:
    """Project declared dense axes onto the physical planes of packed
    weights. Fresh sources, trainer state and checkpoint reads use the
    same names, including a recorded dense table from an earlier run.
    """
    from dew.nn.kernels.formats import PACKED_FORMATS

    held = dict(table)
    for path, bank in flatten_dict(dict(variables)).items():
        if not isinstance(bank, (*PACKED_FORMATS, CodedRows)) or QUANTIZATION not in path:
            continue
        dense = dense_entry(table.get, path)
        if dense is None:
            continue
        for name, axes in bank.leaf_axes(dense).items():
            held[(*path, name)] = axes
    return held


def expert_leaf_axes(
    matrix: jax.Array | PackedBank | Annotated, axes: Sequence[str | None],
) -> list[tuple[str | None, ...]]:
    """The logical axes of each leaf of an expert bank's `matrix` (`dew.nn.dense.packed_matrix`), its own
    `[experts, in, out]` being `axes`: one leaf, the matrix; a packed bank's as its format lays them out
    (`formats.PACKED_BANKS`' `leaf_axes`); a served one's (stored quantized, `expert_rules.served_bank`, row
    21493) its codes the matrix's, and each scale's dimension the matrix's where it holds more than one entry
    along it (a column's, an expert's, a tile's), none where one."""
    if isinstance(matrix, PACKED_BANKS):
        return list(matrix.leaf_axes(axes).values())
    if isinstance(matrix, Annotated):
        _, *scales = jax.tree.leaves(matrix.array)
        return [tuple(axes), *(tuple(name if extent != 1 else None for name, extent in zip(
            axes, np.shape(scale), strict=True)) for scale in scales)]
    return [tuple(axes)]


def mxfp8_experts(variables: Variables, *, min_experts: int = 2) -> Variables:
    """`variables` with every routed expert bank kernel (`dew.nn.expert_parameters.expert_kernel`: unstacked
    `[experts, in, out]` or stacked `[layers, experts, in, out]` with `in % 32 == 0`) packed once as an
    `MxFp8Bank` in `QUANTIZATION`, leaving dense banked and shared MLP weights untouched."""
    from dew.nn.expert_parameters import expert_kernel
    from dew.nn.kernels.formats import MxFp8Bank
    from dew.nn.kernels.product import MXFP8

    params = flatten_dict(dict(variables.get("params", {})))
    packed: dict[tuple[str, ...], MxFp8Bank] = {}
    for path, leaf in params.items():
        if not expert_kernel(path):
            continue
        raw = meta.unbox(leaf)
        if not isinstance(raw, (jax.Array, np.ndarray)) or jnp.ndim(raw) not in (3, 4):
            continue
        if not jnp.issubdtype(jnp.result_type(raw), jnp.floating):
            continue
        experts, depth = raw.shape[-3], raw.shape[-2]
        if experts < min_experts or depth % MXFP8.depth != 0:
            continue
        packed[path] = MxFp8Bank.of(raw)
    if not packed:
        return variables
    held = {**flatten_dict(dict(variables.get(QUANTIZATION, {}))), **packed}
    rest = {path: leaf for path, leaf in params.items() if path not in packed}
    return {**variables, "params": unflatten_dict(rest), QUANTIZATION: unflatten_dict(held)}


def packed_values(matrix: PackedBank) -> jax.Array:
    """A packed matrix's values, float32 (`[..., depth, width]`): each code times its block's scale and,
    for NVFP4, its matrix scale (`NvFp4.decoded` owes `bits.NVFP4_OWED`), the exact
    product rounded once, a subnormal among them and an overflow an infinity (`float_bits.owed_product`). The
    one decode of a packed matrix's values, a Linear's applied kernel's (`LinearProducts.applied_kernel`, row
    11740) and an export's (`decoded_packed`)."""
    from dew.nn.kernels.formats import NvFp4

    # Its words read once the format admits them, an export's and a Linear's alike (`NvFp4.values`).
    return matrix.values() if isinstance(matrix, NvFp4) else matrix.admitted().decoded(jnp.float32)


def decoded_packed(variables: Variables) -> Variables:
    """`deferred_packed`'s tree, each packed leaf decoded now: the float tree a model call takes."""
    return jax.tree.map(lambda leaf: np.asarray(leaf) if isinstance(leaf, PackedDecode) else leaf,
                        deferred_packed(variables), is_leaf=lambda leaf: isinstance(leaf, PackedDecode))


LINEAR_FORMATS = (*PACKED_BANKS, Bf16Window, CodedRows)
"""Stored matrices that can be replaced by their weights. A ternary product also quantizes its
input per token, so it stays in the quantization collection even when averaging checkpoints."""


def deferred_packed(variables: Variables) -> Variables:
    """`variables` with each packed leaf of `QUANTIZATION` its parameter again in `params`, under its name,
    the leaf gone from the collection (and the collection where it held nothing else), each decoded as it
    is read (`PackedDecode`): the float tree an export or a save takes, holding one tensor's decode at a
    time under its shards' bound, as `decoded_frozen_fp8` decodes a frozen FP8 site. The one traversal of
    every packed format: a coded lookup table (`coded_tables`) decoded in float32
    at its original embedding path, a packed bank
    (`dew.nn.dense.packed_matrix`) decoded float32, an expert bank's `[..., experts, in, out]` (a scanned
    run's banks stacked on its layer axis before their experts) or a Linear's kernel `[..., in, out]`, each
    value its code times its block's scale, an NVFP4 one's times its matrix's, exactly (`packed_values`, on
    this host, `programs.on_host`; an MXFP8 one's `fake_quant.mxfp8_on_host`); a lossless bfloat16 window
    (`bf16_windows`) its kernel bitwise the one it stored, once its format admits it (`Bf16Window.admitted`,
    as every reader of it asks)."""
    memo: list = []
    return _decoded_matrices(variables, LINEAR_FORMATS, lambda _path, leaf: PackedDecode(leaf, memo))


def _decoded_matrices(variables: Variables, formats: tuple[type, ...], decode) -> Variables:
    """Move just the selected packed leaves back to their dense paths."""
    held = flatten_dict(dict(variables.get(QUANTIZATION, {})))
    leaves = {path: decode(path, leaf) for path, leaf in held.items() if isinstance(leaf, formats)}
    if not leaves:
        return variables
    rest = {path: leaf for path, leaf in held.items() if path not in leaves}
    decoded = {name: tree for name, tree in variables.items() if name != QUANTIZATION}
    decoded["params"] = unflatten_dict({**flatten_dict(dict(variables.get("params", {}))), **leaves})
    return {**decoded, QUANTIZATION: unflatten_dict(rest)} if rest else decoded


def _integer(index) -> bool:
    """Whether `index` is an integer as NumPy's basic indexing reads one (a boolean is none)."""
    return isinstance(index, int | np.integer) and not isinstance(index, bool | np.bool_)


class PackedDecode:
    """A packed leaf's parameter, decoded on this host (`programs.on_host`: its CPU, or its first device where
    JAX runs no CPU) as it is read (`np.asarray`, an export's `dew.interop.streaming.HostArray`), its shape
    and dtype known before, and an index of it (a layer's or an expert's row, a member's columns) a decode
    of it in turn: a packed bank float32, which holds its values exactly (`NvFp4` by `packed_values`,
    `MxFp8Bank` by `fake_quant.mxfp8_on_host`, as its source's load decodes it), a window (`Bf16Window`)
    bfloat16 once its format admits it, its planes read home first
    (`dew.collective.read_home`: a pool's export reads a leaf spanning its processes together, each
    process its whole; one on a mesh of some of the pool's processes read whole where it lives and refused
    where it does not, `read_home`). A row of its leading (stacked) axes is sliced from each plane before
    it is decoded, so an export decodes the row it writes, not the bank (`_rows`). The last row decoded is
    held in `memo`, which one tree's leaves share (`deferred_packed`), for its next index (a fused
    projection's members, each its columns of one row), and only it, released before the next is made: an
    export holds one row's decode at a time, and none once its tree is released."""

    def __init__(self, leaf, memo: list, index: tuple = ()):
        self.leaf, self.memo, self.index = leaf, memo, index
        whole = tuple(leaf.shape)
        self.dtype = np.dtype(jnp.bfloat16 if isinstance(leaf, Bf16Window) else np.float32)
        # Each index applied in turn, as a read applies them, to a shape held without its values.
        shaped = np.broadcast_to(np.zeros((), self.dtype), whole)
        for at in index:
            shaped = shaped[at]
        self.shape = tuple(shaped.shape)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __getitem__(self, index) -> PackedDecode:
        return PackedDecode(self.leaf, self.memo, (*self.index, index))

    def split(self, widths: Sequence[int]) -> list:
        """The parameter's last axis in runs of `widths` (a packed projection's members,
        `dew.nn.projections.unpacked`), each decoded as it is read, the leaf's one decode shared between
        them while it is the last one made (`memo`)."""
        if not widths or min(widths) < 1 or sum(widths) != self.shape[-1]:
            raise ValueError(f"members {list(widths)} do not partition an axis of {self.shape[-1]}")
        starts = np.cumsum([0, *widths[:-1]])
        return [self[..., int(start):int(start) + int(width)] for start, width in zip(
            starts, widths, strict=True)]

    def _rows(self) -> tuple[tuple[int, ...], tuple]:
        """Its index split in two: the leading integers that pick a row of the leaf's leading (stacked)
        axes, a mixed index's integer prefix among them (`leaf[1, :, :8]`), which every plane of the packed
        leaf shares and is sliced by before it is decoded (a layer's or an expert's row: audit 2026-11-27
        CC04, the whole bank no longer decoded for one row), and the rest, applied to that row's decode (a
        member's columns)."""
        lead = len(self.leaf.shape) - 2
        rows: list[int] = []
        for at, index in enumerate(self.index):
            taken = index if isinstance(index, tuple) else (index,)
            # Only a basic index (integers, slices, None, Ellipsis) has its integer prefix peeled: an advanced
            # one (an array, a list, a boolean, which Python counts an integer) joins its integers to its
            # arrays, its result's axes by NumPy's own rule, so it is applied whole to the decoded value.
            if not all(each is None or each is Ellipsis or isinstance(each, slice) or _integer(each)
                       for each in taken):
                return tuple(rows), self.index[at:]
            for place, each in enumerate(taken):
                if len(rows) == lead or not _integer(each):
                    return tuple(rows), (taken[place:], *self.index[at + 1:])
                rows.append(int(each))
        return tuple(rows), ()

    def _row(self, rows: tuple[int, ...]) -> np.ndarray:
        from dew.collective import read_home
        from dew.nn.kernels.formats import MxFp8Bank, NvFp4

        if self.memo and self.memo[0][0] is self.leaf and self.memo[0][1] == rows:
            return self.memo[0][2]
        # The last row's decode released before this one's is made.
        self.memo.clear()
        # The row sliced from each plane where it lives, then read home on this host, a pool's shards
        # read together: only that row's planes leave their devices, and only its decode is made.
        home = jax.tree.map(lambda plane: read_home(leading_row(plane, rows)), self.leaf)
        if isinstance(home, MxFp8Bank):
            bank = home.admitted()
            decoded = mxfp8_on_host(np.asarray(bank.codes), np.asarray(bank.scales)).swapaxes(-1, -2)
        else:
            with on_host():
                if isinstance(home, CodedRows):
                    decoded = np.asarray(home.decoded())
                else:
                    decoded = np.asarray(packed_values(home) if isinstance(home, NvFp4)
                                         else home.admitted().decoded())
        self.memo[:] = [(self.leaf, rows, decoded)]
        return decoded

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        del copy
        rows, rest = self._rows()
        value = self._row(rows)
        for index in rest:
            value = value[index]
        return np.asarray(value, dtype)

    def __jax_array__(self) -> jax.Array:
        return jnp.asarray(np.asarray(self))


MOVING: contextvars.ContextVar[bool] = outside_pricing(
    contextvars.ContextVar("dew.quantization.MOVING", default=False))
"""Whether the products a trace forms multiply by moving weights (`moving_weights`), which the rule reads as
it picks a product, no kernel."""


def moving_weights() -> contextlib.AbstractContextManager[None]:
    """Trace a module's products at weights a layer moves from their stored values each call (an
    in-context memory's network at the state its steps move from W_0): serving quantization multiplies
    them as quantized training does, each rounded to its rule's dtype at each product and its gradient
    rounded as the rule's backward fields ask (`_serving_provider`), as no stored quantized copy of a
    moving weight exists. The products of every other weight are as the provider forms them."""
    return scoped(MOVING, value=True)


def decoded_stored(variables: Variables) -> Variables:
    """`variables` with each weight serving quantization stores quantized (`Annotated`, Qwix's
    post-training annotation) decoded by Qwix's public `dequantize` into the float its values and
    scales hold: the stored weight a layer that moves its weights starts from (`dew.nn.memory`'s W_0),
    every other leaf as it is."""
    params = flatten_dict(dict(variables.get("params", {})),
                          is_leaf=lambda _, leaf: isinstance(leaf, Annotated))
    if not any(isinstance(leaf, Annotated) for leaf in params.values()):
        return variables
    dequantize = _qwix().dequantize
    decoded = {path: dequantize(leaf.array) if isinstance(leaf, Annotated) else leaf
               for path, leaf in params.items()}
    return {**variables, "params": unflatten_dict(decoded)}


def _fp8_rows(values: jax.Array, rows: jax.Array, row_scales: jax.Array) -> jax.Array:
    """`values @ rows.T`, `[M, K]` by E4M3 `[N, K]`, in float32: `values`' rows cast by the FP8 block cast
    and multiplied by `rows` as the GEMM template multiplies FP8 (`converted.fp8_codes_product`): on
    Hopper's FP8 tensor cores, each 128-deep step's product promoted into the fp32 sum apart, within the
    FP8 contract (testing.md, FP8 products, closer to float64 than cuBLASLt's FP8 GEMM); elsewhere the
    codes as exact bfloat16 values summed in fp32, held apart from XLA's FP8 GEMM, whose sum is narrower
    (ledger 1625), the matrix's converted in the template's stages where its selector takes them (row
    8548). Both rows' scales apply after (`_scaled`). Float64 `values` take the product the casts stand for
    in float64, the cast's codes times their scales (`_fp8_rows_exactly`)."""
    from dew.nn.kernels._gemm import converted

    codes, scales = fp8_block_cast(values, (1, values.shape[1]))
    if values.dtype == jnp.float64:
        return _fp8_rows_exactly(codes.astype(jnp.float64) * scales.astype(jnp.float64), rows, row_scales,
                                 jnp.float64)
    product = converted.fp8_codes_product(codes, rows, out_dtype=jnp.float32)
    return twice_scaled(product, scales, row_scales.T)


def _fp8_rows_exactly(left: jax.Array, rows: jax.Array, row_scales: jax.Array,
                      dtype: jax.typing.DTypeLike) -> jax.Array:
    """`left @ rows.T` against the FP8 rows decoded, `rows` times their `row_scales`, in `dtype` at the
    highest precision (no TF32) and with no FP8 cast of `left`. In float64, `_fp8_rows` of float64 values,
    every product and sum unrounded, so it rounds where the FP8 cast that formed `left` rounds (its float32
    input's, `fp8_block_cast`) and nowhere else: check 1's truth of a run over a frozen FP8 kernel, forward
    and for its input's gradient alike (row 14107), the packed rows, widened or as stored, standing for the
    same float64 values. In float64 or float32, the product's tangent along its direction
    (`_frozen_fp8_tangent`). Through XLA's dense product as the narrower product's portable route
    multiplies (`xla_dot`), so a contraction Explicit axes split on both sides lands where JAX asks to be
    told: a bare `jnp.dot` refuses activations and rows both split over a tensor axis."""
    from dew.nn.kernels.xla_products import xla_dot

    decoded = rows.astype(dtype) * row_scales.astype(dtype)
    return xla_dot(left.astype(dtype), decoded.T, precision=exact_float32(None), preferred_element_type=dtype)


def _frozen_fp8_value(x: jax.Array, forward: jax.Array, forward_scale: jax.Array, dgrad: jax.Array,
                      dgrad_scale: jax.Array) -> jax.Array:
    """`frozen_fp8_product`'s value: the FP8 rows' product."""
    return _fp8_rows(x, forward, forward_scale)


def _frozen_fp8_tangent(primals, tangents, value):
    """The product's tangent along `x`'s, the packed leaves frozen whatever their tangents: the
    direction times the decoded forward rows in float32 at the highest precision, a linear map whose
    transpose is the FP8 input gradient, in `x`'s dtype (`generation.linear_map`). Its residuals are
    the packed leaves and an empty array of `x`'s dtype, all a backward reads, so a staged pullback, a
    remat or a scan keeps no copy of `x`."""
    x, forward, forward_scale, dgrad, dgrad_scale = primals

    def tangent(residuals, direction):
        rows, row_scales = (jax.lax.stop_gradient(leaf) for leaf in residuals[:2])
        # In float64 where the direction is (check 1's truth), else float32, placed as the value's float64
        # product is.
        wide = jnp.promote_types(direction.dtype, jnp.float32)
        return _fp8_rows_exactly(direction, rows, row_scales, wide)

    def transposed(residuals, cotangent):
        _, _, rows, row_scales, like = residuals
        return _fp8_rows(cotangent, rows, row_scales).astype(like.dtype)

    residuals = (forward, forward_scale, dgrad, dgrad_scale, jnp.zeros((0,), x.dtype))
    return linear_map(tangent, transposed, residuals, tangents[0])


frozen_fp8_product = contracted("test_a_frozen_fp8_product_holds_every_order")(
    surrogate(_frozen_fp8_value, _frozen_fp8_tangent))
"""`x @ kernel` in float32, `[M, in]` by a frozen kernel packed as `frozen_fp8_leaves`: FP8 products
forward and for `x`'s gradient, and no gradient for the kernel, which is frozen. A surrogate
(`dew.nn.derivatives.surrogate`): forward mode (`jax.jvp`, MeanFlow's target) takes the input's tangent
times the decoded kernel (`frozen_fp8_kernel`) in float32, the map the FP8 products stand for, and
reverse mode runs the FP8 input gradient (`_frozen_fp8_tangent`)."""


def frozen_fp8_dense(module: nn.Module, inputs: jax.Array) -> jax.Array:
    """The bound Dense `module`'s output from its frozen FP8 leaves, its
    kernel unread: the product (`frozen_fp8_product`) over the input's
    trailing axis, its bias added in float32, in the dtype the Dense
    computes in."""
    leaves = fetched([module.get_variable(QUANTIZATION, leaf) for leaf in FROZEN_FP8])
    product = frozen_fp8_product(inputs.reshape(-1, inputs.shape[-1]), *leaves)
    if module.use_bias:
        product = product + fetched(meta.unbox(module.get_variable("params", "bias"))).astype(jnp.float32)
    dtype = module.dtype or jnp.result_type(inputs.dtype, module.param_dtype)
    return product.astype(dtype).reshape(*inputs.shape[:-1], product.shape[-1])


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class InputQuantizer:
    """One projection site's checkpoint input quantizer: its stored scale and
    the format's arithmetic, which `qdq` applies to the site's input.

    `fp8` and `nvfp4` build one from a file's value on the host and refuse
    an invalid one; a site builds one from the scale its variables hold,
    which is what traces under a scan or a jit.
    """

    scale: jax.Array
    kind: InputKind = dataclasses.field(metadata={"static": True})
    e4m3_scale: bool = dataclasses.field(default=True, metadata={"static": True})
    """Whether NVFP4 rounds its local scales to E4M3."""
    format: InputFormat = dataclasses.field(default="compressed-tensors", metadata={"static": True})
    """Whose NVFP4 local-scale arithmetic the input follows."""
    rows: str = dataclasses.field(default="fp8", metadata={"static": True})
    """The format `fp8_rows` rounds each row to (`InputQuantization.rows`)."""

    @classmethod
    def fp8(cls, scale: float) -> InputQuantizer:
        """ModelOpt's static E4M3 input multiplier, amax/448 in its exported files."""
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"ModelOpt FP8 input_scale must be positive and finite, got {scale}")
        return cls(jnp.asarray(scale, jnp.float32), "fp8")

    @classmethod
    def nvfp4(cls, global_scale: float, e4m3_scale: bool,
              format: InputFormat = "compressed-tensors") -> InputQuantizer:
        """One checkpoint Linear's stored global scale and published local-scale arithmetic."""
        if (not math.isfinite(global_scale) or global_scale < 0
                or (global_scale == 0 and format == "compressed-tensors")):
            raise ValueError(f"NVFP4 input_global_scale must be positive and finite, got {global_scale}")
        scheme = InputQuantization(e4m3_scale, format)
        return cls(jnp.asarray(global_scale, jnp.float32), "nvfp4", scheme.e4m3_scale, scheme.format)

    def scored_in(self, dtype: jax.typing.DTypeLike | None,
                  precision: jax.lax.PrecisionLike) -> jax.typing.DTypeLike | None:
        """The dtype a head of a model computing in `dtype` at `precision` computes in over the states it
        rounds: `dtype`, or for FP8 rows `precision.unrounded_head`'s."""
        if self.kind != "fp8_rows":
            return dtype
        return unrounded_head(dtype, precision, narrow=fp8_rows_fit_bf16(self.rows))

    def qdq(self, x: jax.Array) -> jax.Array:
        """`x` quantized to the format and back, FP8 rows' in at least fp32, which holds their values, with
        the straight-through gradient."""
        if self.kind == "fp8_rows":
            from dew.nn.coded_rows import coded_rows

            coded = coded_rows(x, self.rows, at_least_fp32(x.dtype))
            return coded.values if coded.scales is None else coded.values * coded.scales[..., None]
        return fp8_input_qdq(x, self) if self.kind == "fp8" else nvfp4_input_qdq(x, self)


def fp8_input_qdq(x: jax.Array, spec: InputQuantizer) -> jax.Array:
    """ModelOpt's static FP8 input QDQ using Qwix's E4M3 codes and stored scale.

    tensor_quant.py:_fp8_eager widens before scaling and returns the input
    dtype. The reference reconstructs amax from the file's amax/448,
    computes 448/amax and its reciprocal in fp32, casts directly to E4M3
    RN, and dequantizes by that reciprocal. Both divisions are the backend's.
    """

    qwix = _qwix()
    # A float64 reference still rounds the stored scale and dequantized product to float32.
    wide = jnp.promote_types(x.dtype, jnp.float32)

    def declared(value):
        return value.astype(jnp.float32).astype(wide)

    def reciprocal(value):
        return declared(jnp.asarray(1, wide) / value)

    values = jax.lax.stop_gradient(x).astype(wide)
    amax = declared(jnp.asarray(spec.scale, jnp.float32).astype(wide) * E4M3_MAX)
    safe = jnp.where(amax <= 2 ** -24, jnp.asarray(1, wide), amax)
    # torch's scalar/tensor reverse divide is reciprocal then multiply.
    multiplier = declared(reciprocal(safe) * E4M3_MAX)
    scale = reciprocal(multiplier)
    # The composed GPU forward must round this product before the FP8 cast.
    (quotients,) = uncontracted(values * multiplier)
    broadcast_shape = (1,) * values.ndim
    quantized = _cast(qwix, quotients, jnp.float8_e4m3fn)
    quantized = quantized.replace(scale=scale.reshape(broadcast_shape))
    rounded = declared(qwix.dequantize(quantized))
    return straight_through(x, rounded)


def _cast(qwix: ModuleType, quotients: jax.Array, qtype: jax.typing.DTypeLike):
    """`quotients`, already divided by their scales, rounded to the type's nearest values, ties to even,
    clamped to its bound (`dew.nn.fake_quant.fp8_codes`, `fp4_codes`), and cast to `qtype` as a Qwix
    QArray of unit scale: a fixed range of the type's own bound gives a scale of exactly one (448 over
    E4M3's 448, 6 over E2M1's 6), so the cast takes values the type holds, exactly on every backend, and
    the caller sets the real scale. The type's rounding is Dew's (`fake_quant`'s arithmetic, or on CUDA its
    E4M3 convert held by a barrier, bit for bit the same), not a bare cast's: XLA:CPU
    converts a hoisted small loop's float32 to E2M1 through float16, rounding twice (-0.25004873 to
    -0.25, then to -0, where E2M1's nearest is -0.5), and XLA GPU's default excess precision deletes a
    float32 -> narrow -> float32 convert pair (`dew.nn.fake_quant`). NVFP4 names its 16-wide blocks
    along the last axis, which Qwix requires of it and a fixed range, always per tensor, leaves
    unread."""
    if qtype == jnp.float8_e4m3fn:
        return qwix.quantize(fp8_codes(quotients), qtype, calibration_method=f"fixed,{E4M3_MAX:g}")
    return qwix.quantize(fp4_codes(quotients), qtype, tiled_axes={quotients.ndim - 1: 16},
                         calibration_method=f"fixed,{E2M1_MAX:g}")


def nvfp4_input_qdq(x: jax.Array, spec: InputQuantizer) -> jax.Array:
    """Quantize 16-channel groups with their checkpoint scales and an identity gradient.

    ModelOpt uses a reciprocal multiply and always rounds the block scale to E4M3
    (fp4_kernel_hopper.py:76-99). Compressed-tensors 0.17.1 divides directly, rounds
    the local scale to the input dtype before global scaling and optionally stores
    the result in E4M3. The order matters at E2M1 midpoints.
    """
    from dew.nn.precision import rounded_operand

    qwix = _qwix()
    if x.shape[-1] % 16:
        raise ValueError(f"NVFP4 input width must be divisible by 16, got {x.shape}")
    values = jax.lax.stop_gradient(x)
    modelopt = spec.format == 'modelopt'
    # The format stores fp32 quotients, each NVFP4's division (`bits.nvfp4_quotient`: the backend's own by
    # default, IEEE division's under the accurate forms, so a code on an E2M1 midpoint is the reference's). A
    # float64 reference divides at its own precision and rounds once.
    from dew.nn.kernels.bits import nvfp4_quotient

    compute = at_least_fp32(values.dtype)
    divide = nvfp4_quotient(jnp.float32) if compute == jnp.float32 else jnp.divide

    def quotient(a, b):
        return divide(a.astype(compute), b.astype(compute)).astype(jnp.float32)

    groups = (values.astype(jnp.float32) if modelopt else values).reshape(*x.shape[:-1], -1, 16)
    largest = jnp.max(jnp.abs(groups), -1).astype(jnp.float32)
    if modelopt:
        # A zero global scale puts every block below the small-scale guard.
        global_scale = jnp.where(spec.scale > 0, spec.scale, 1e-12).astype(jnp.float32)
        normalized = largest * quotient(jnp.float32(1), jnp.float32(E2M1_MAX) * global_scale)
        scale = fp8_codes(jnp.minimum(normalized, E4M3_MAX)) * global_scale
        scale = jnp.where(scale >= 1e-5, scale, 1)
    else:
        local = rounded_operand(quotient(largest, jnp.float32(E2M1_MAX)), x.dtype)
        overall = jnp.asarray(spec.scale, jnp.float32)
        scale = local.astype(jnp.float32) * overall
        if spec.e4m3_scale:
            scale = fp8_codes(scale)
        eps = jnp.finfo(jnp.float8_e4m3fn if spec.e4m3_scale else jnp.float32).eps
        scale = quotient(jnp.where(scale == 0, jnp.asarray(eps, jnp.float32), scale), overall)
    expanded = jnp.broadcast_to(scale[..., None], groups.shape).reshape(x.shape)
    wide = values.astype(jnp.float32)
    quotients = wide * quotient(jnp.float32(1), expanded) if modelopt else quotient(wide, expanded)
    rounded = qwix.dequantize(_cast(qwix, quotients, 'nvfp4').replace(scale=expanded))
    # ModelOpt's fused multiply-add clears every signed zero, CT adds zero to a zero input.
    zero = (rounded if modelopt else values) == 0
    return straight_through(x, jnp.where(zero, jnp.zeros_like(rounded), rounded))


class SiteCall(NamedTuple):
    """What an `InputQuantization` makes of a Linear's call: its input's `quantizer`, and whether its product
    is its `frozen` FP8 kernel's; neither where it leaves the call alone."""

    quantizer: InputQuantizer | None
    frozen: bool

    @property
    def untouched(self) -> bool:
        return self.quantizer is None and not self.frozen

    @property
    def rounds(self) -> str | None:
        """The format the call's input rows round to where that is all that is made of it, else None."""
        if self.frozen or self.quantizer is None or self.quantizer.kind != "fp8_rows":
            return None
        return self.quantizer.rows


@dataclasses.dataclass(frozen=True)
class InputQuantization:
    """The quantization at a model's Linear sites: a checkpoint's input
    quantization, which a model loaded from an FP8 or NVFP4 checkpoint
    computes under (`dew.interop.Pretrained`), and a LoRA run's frozen FP8
    base (`dew.lora.LoRA.fp8_base`); a run records it.

    Each quantized Linear holds its scale, the mark of one that forms its
    scales of its rows, or its frozen FP8 kernel (`FROZEN_FP8`), in its own
    `QUANTIZATION` variables, so a scanned, staged or packed view of the
    layers keeps it, and a site without one computes as it is. This record
    holds what the files declare (NVFP4's local-scale rounding and
    arithmetic, the rows' format, and which sites take their input in which
    format) and which frozen sites multiply in FP8, as measured on
    `measured_on`. It is not a `Quantization`: nothing trains quantized, and
    the weights already hold the values the source reader decoded.
    """

    e4m3_scale: bool = True
    """Whether NVFP4 sites round their local scales to E4M3."""
    format: InputFormat = "compressed-tensors"
    """Whose NVFP4 local-scale arithmetic the sites follow."""
    sites: tuple[tuple[str, InputKind], ...] = ()
    """Each quantized Linear's scope in the stored variables tree, `/`-joined,
    and its format: what `init` declares, so a model rebuilt from this record
    initializes the scales a checkpoint restores. The values live in the
    variables alone."""
    rows: str = "fp8"
    """The FP8 format the `fp8_rows` sites round each input row to (`fake_quant.FP8_ROWS`)."""
    frozen_fp8: tuple[str, ...] = ()
    """The frozen Dense sites whose products run in FP8 (`frozen_fp8_dense`),
    by their scope in the stored variables tree, `/`-joined: those whose FP8
    forward and input gradient measured faster than bf16's on `measured_on`
    (`measured_fp8_sites`). LoRA packs their kernels from the base it
    freezes, the one place a kernel is known never to train."""
    measured_on: str | None = None
    """The GPU generation `frozen_fp8` was measured on (`sm90`): where its
    sites measured faster in FP8, which another generation may not repeat.
    The product is ordinary arithmetic on the stored codes and scales and
    runs on any generation; measure that GPU's sites for its own speed
    (LoRA.fp8_base)."""

    def __post_init__(self) -> None:
        if self.format == "modelopt" and not self.e4m3_scale:
            raise ValueError("ModelOpt NVFP4 always rounds its local scales to E4M3")
        if not FP8_ROWS.fullmatch(self.rows):
            raise ValueError("rows is a format of FP8 rows ('fp8', 'fp8_128', 'fp8_128_ue8m0'), "
                             f"not {self.rows!r}")
        object.__setattr__(self, "frozen_fp8", tuple(self.frozen_fp8))
        if self.frozen_fp8 and self.measured_on is None:
            raise ValueError("frozen FP8 sites name the GPU generation they were measured on (measured_on)")

    def declared(self) -> Variables:
        """The `QUANTIZATION` collection `sites` declare, every scale 1 until
        a checkpoint's values replace it."""
        return unflatten_dict({(*path.split("/"), INPUT_SCALES[kind]): np.ones((), np.float32)
                               for path, kind in self.sites})

    def quantizer(self, module: nn.Module) -> InputQuantizer | None:
        """The bound `module`'s input quantizer, from the scale its variables
        hold, or None for a module that holds none."""
        held: list[InputKind] = [kind for kind, leaf in INPUT_SCALES.items()
                                 if module.has_variable(QUANTIZATION, leaf)]
        if not held:
            return None
        if len(held) > 1:
            raise ValueError(f"{'/'.join(module.path)} holds {held} input scales; a Linear reads one")
        scale = module.get_variable(QUANTIZATION, INPUT_SCALES[held[0]])
        return InputQuantizer(fetched(scale), held[0], self.e4m3_scale, self.format, self.rows)

    def made_of(self, module: nn.Module) -> SiteCall:
        """What the bound Linear `module`'s call becomes under this record."""
        return SiteCall(self.quantizer(module), module.has_variable(QUANTIZATION, FROZEN_FP8[0]))

    def joined(self, model: nn.Module) -> nn.Module:
        """`model` computing under this record's frozen FP8 sites, and under
        the input quantization it already computes under, if any: one
        wrapper, so one interceptor, serves both."""
        from dew.registry import rebuilt, wrapper_layers

        _, layers = wrapper_layers(type(model))
        held = layers[0]._dew_wrapper() if layers else None
        if not isinstance(held, InputQuantization):
            return self.apply(model)
        unwrapped = rebuilt(layers[0]._dew_wrapped, model)
        joined = dataclasses.replace(held, frozen_fp8=self.frozen_fp8, measured_on=self.measured_on)
        return joined.apply(unwrapped)

    def packed(self, frozen: Variables) -> Variables:
        """The `QUANTIZATION` leaves of `frozen_fp8`, packed from the kernels
        the `frozen` tree holds at their scopes (`frozen_fp8_leaves`)."""
        frozen = unboxed(frozen)
        return unflatten_dict({(*site.split("/"), leaf): value for site in self.frozen_fp8
                               for leaf, value in frozen_fp8_leaves(_site_kernel(frozen, site)).items()})

    def keeps_products_linear(self, train: bool) -> bool:
        """Never: its sites round their inputs or multiply by FP8 codes
        (`dew.registry.Wrapper.keeps_products_linear`)."""
        return False

    def apply(self, model: nn.Module) -> nn.Module:
        """Return `model` quantizing each Linear's input to its declared format
        and back with its scales, before the layer's dot, and computing each
        Linear that holds a frozen FP8 kernel from it (`frozen_fp8_dense`).

        Both run at the call of every module that holds a scale or a frozen
        kernel, under an interceptor `apply` installs, so every entry method
        of the model runs them, inside an adapter's branch. An input's dot
        is otherwise unchanged, so its dtype, accumulation precision, output
        sharding and the bias placement stay as the model defines them, but a
        bf16 head's of rounded rows, which are no bf16 numbers: its logits stay
        in fp32, in its own call and in its output table (`precision.SumsWide`).
        """
        from dew.registry import rebuilt

        base, record = type(model), self
        if any("_dew_input_quantization" in vars(layer) for layer in base.__mro__):
            raise ValueError(f"{base.__name__} already computes under its checkpoint's input quantization")

        def quantize_inputs(next_fun, args, kwargs, context):
            module = context.module
            if context.method_name == "applied_kernel":
                # A model reads the kernel its submodule multiplies by
                # (`CausalTransformer.applied_kernel`): a frozen FP8 site's
                # is its codes decoded, which an adapter's branch updates.
                child = getattr(module, args[0] if args else kwargs["name"])
                if not child.has_variable(QUANTIZATION, FROZEN_FP8[0]):
                    return next_fun(*args, **kwargs)
                return frozen_fp8_kernel({leaf: child.get_variable(QUANTIZATION, leaf)
                                          for leaf in FROZEN_FP8})
            if context.method_name == "nonlinear_input":
                # A layer asks whether its submodule is linear in its input
                # (`MultiHeadLatentAttention.nonlinear_input`): one that
                # rounds its input or multiplies in FP8, or holds a module
                # that does, is not.
                name = args[0] if args else kwargs["name"]
                held = flatten_dict(dict(getattr(module, name).variables.get(QUANTIZATION, {})))
                # A caller that reads the input quantizer's rounding itself asks of the rest alone.
                rounding = (*INPUT_SCALES.values(), FROZEN_FP8[0]) if kwargs.get("input_scales", True) else (
                    FROZEN_FP8[0],)
                return next_fun(*args, **kwargs) or any(path[-1] in rounding for path in held)
            if (context.method_name not in ("__call__", "_linear")
                    or (made := record.made_of(module)).untouched):
                return next_fun(*args, **kwargs)
            quantizer, frozen = made
            if not _linear_site(context, "/".join(module.path)):
                return next_fun(*args, **kwargs)
            # A Linear's input arrives first or by its parameter's name.
            inputs = args[0] if args else kwargs["inputs"]
            contracted, batch_dims = _contractions(module, inputs.ndim)
            if contracted != (inputs.ndim - 1,) or (frozen and batch_dims):
                raise ValueError(f"{'/'.join(module.path)} holds an input scale or a frozen FP8 kernel, "
                                 "which a Linear contracting its input's trailing axis alone reads, a frozen "
                                 "kernel's in no batches of its own")
            if (form := made.rounds) is not None:
                with rounding_rows(module, form):
                    return next_fun(*args, **kwargs)
            if quantizer is not None:
                inputs = quantizer.qdq(inputs).astype(inputs.dtype)
            if frozen:
                return frozen_fp8_dense(module, inputs)
            if args:
                return next_fun(inputs, *args[1:], **kwargs)
            return next_fun(**{**kwargs, "inputs": inputs})

        def reads(module: nn.Module, form: str | None) -> tuple[bool, str | None]:
            made = record.made_of(module)
            return (True, form) if made.untouched else (made.rounds is not None, made.rounds)

        interceptor = RowsInterceptor(quantize_inputs, reads)

        class InputQuantized(base):
            _dew_input_quantization: ClassVar[bool] = True
            _dew_wrapped: ClassVar[type[nn.Module]] = base

            @staticmethod
            def _dew_wrapper() -> InputQuantization:
                return record

            @nn.nowrap
            def input_quantizer(self, module: nn.Module) -> InputQuantizer | None:
                """The quantizer `module`'s input takes (`dew.nn.protocols.QuantizesInputs`)."""
                return record.quantizer(module)

            def apply(self, variables, *args, **kwargs):
                with INTERCEPTED(new_value=True), nn.intercept_methods(interceptor):
                    return super().apply(variables, *args, **kwargs)

            def init_with_output(self, *args, **kwargs):
                output, variables = super().init_with_output(*args, **kwargs)
                return output, ({**variables, QUANTIZATION: record.declared()} if record.sites else variables)

        InputQuantized.__name__ = InputQuantized.__qualname__ = base.__name__
        return rebuilt(InputQuantized, model)


def _site_kernel(tree: Variables, site: str) -> jax.typing.ArrayLike:
    """The kernel `tree` holds at the `/`-joined scope `site`, refused by name where it holds none."""
    node: object = tree
    for name in (*site.split("/"), "kernel"):
        if not isinstance(node, Mapping) or name not in node:
            raise ValueError(f"frozen FP8 site {site} is not a Dense of this model's frozen tree")
        node = node[name]
    if not isinstance(node, jax.Array | np.ndarray):
        raise ValueError(f"frozen FP8 site {site} holds no kernel array")
    return node


def measured_fp8_sites(variables: Variables, sites: Sequence[str], tokens: int) -> InputQuantization:
    """The record of the frozen `sites` whose products run faster in FP8 on
    the pool's GPUs, measured at `tokens` rows a step.

    Each distinct `[in, out]` kernel shape among `sites` (scopes in the
    stored tree, `/`-joined) is timed both ways, forward and input
    gradient, by `dew.telemetry.benchmark.samples` on a GPU the process holds
    alone: bf16 operands as a bf16 Dense multiplies them, and the FP8
    products `frozen_fp8_dense` runs, the GEMM template's on FP8 tensor cores
    (`_fp8_rows`). The record names the sites and the generation, so a run
    reproduces the choice; a GPU without FP8 tensor cores is refused by name.

    Process 0 measures and every process takes its record, as kernel picks
    are settled (`dew.nn.kernels.tuning`): the sites decide which kernels a
    rank's train state holds packed, so ranks timing their own would build
    different states. A process beside other work on its GPU measures
    unfairly (`dew._cache.measures_picks`) and is refused, where a recorded
    `InputQuantization` reproduces the choice instead. Every rank looks the
    sites up in its own tree first, and the pool agrees on what they found,
    so a rank whose tree lacks one is refused with its peers rather than
    leaving them at the measurement's agreement.
    """
    from dew import _cache, _coordination
    from dew.nn.kernels.generation import device_generation, fp8_tensor_cores

    variables = unboxed(variables)

    def planned() -> dict:
        return {"tokens": tokens,
                "shapes": {site: list(np.shape(_site_kernel(variables["params"], site))) for site in sites}}

    plan = _coordination.agreed_same("frozen FP8 sites to measure", planned)
    shapes = {site: tuple(shape) for site, shape in plan["shapes"].items()}

    def decided() -> dict | None:
        if jax.process_index() != 0:
            return None
        generation = device_generation()
        if not fp8_tensor_cores(generation):
            raise ValueError(f"{generation} has no FP8 tensor cores to run a frozen base in FP8 on")
        if not _cache.measures_picks():
            raise ValueError("frozen FP8 sites are measured on a GPU the process holds alone, and this "
                             "one shares its GPU (AUTOTUNE_CACHE_MODE_READ, as gpu-run -n 0.5 sets): "
                             "measure on a whole GPU, or pass the InputQuantization a run recorded")
        faster = {shape: _fp8_faster(shape, tokens) for shape in sorted(set(shapes.values()))}
        return {"sites": [site for site in sites if faster[shapes[site]]], "generation": generation}

    record = _coordination.broadcast_from_process_zero(
        _coordination.agreed("measuring frozen FP8 sites", decided))
    return InputQuantization(frozen_fp8=tuple(record["sites"]), measured_on=record["generation"])


def _fp8_faster(shape: tuple[int, ...], tokens: int) -> bool:
    """Whether a frozen `[in, out]` kernel's forward and input gradient at
    `tokens` rows run faster as FP8 products than as bf16 ones on this GPU."""
    import statistics

    from dew.telemetry.benchmark import samples

    inputs, outputs = shape
    keys = jax.random.split(jax.random.key(0), 3)
    x = jax.random.normal(keys[0], (tokens, inputs), jnp.bfloat16)
    cotangent = jax.random.normal(keys[1], (tokens, outputs), jnp.bfloat16)
    kernel = jax.random.normal(keys[2], shape, jnp.float32) * 0.02
    leaves = jax.device_put(frozen_fp8_leaves(kernel))

    def bf16(x, kernel, cotangent):
        def product(left, contracted):
            return jax.lax.dot_general(left, kernel, (((1,), (contracted,)), ((), ())),
                                       preferred_element_type=jnp.float32).astype(x.dtype)
        return product(x, 0), product(cotangent, 1)

    def fp8(x, cotangent, leaves):
        forward, forward_scale, dgrad, dgrad_scale = (leaves[leaf] for leaf in FROZEN_FP8)
        return (_fp8_rows(x, forward, forward_scale).astype(x.dtype),
                _fp8_rows(cotangent, dgrad, dgrad_scale).astype(x.dtype))

    # Each candidate's executable timed alone, past any dispatch of its own.
    plain = owned_program(bf16).executable(x, kernel.astype(jnp.bfloat16), cotangent)
    quantized = owned_program(fp8).executable(x, cotangent, leaves)
    timings = [statistics.median(samples(executable, *args, repeats=30))
               for executable, args in ((plain, (x, kernel.astype(jnp.bfloat16), cotangent)),
                                        (quantized, (x, cotangent, leaves)))]
    return timings[1] < timings[0]


def _qtype(dtype: QuantizedDtype) -> jax.typing.DTypeLike:
    """Return `dtype` as the JAX dtype Qwix quantizes to."""
    return jnp.int8 if dtype == "int8" else jnp.float8_e4m3fn


def _group_scales(lhs: jax.Array, dimension_numbers: jax.lax.ConvDimensionNumbers,
                  groups: int) -> jax.Array:
    """Each example's absolute maximum in each feature group of a
    convolution's input, `[batch, groups]`, with 1 standing in for an
    all-zero group."""
    batch, feature = dimension_numbers.lhs_spec[:2]
    moved = jnp.moveaxis(lhs, (batch, feature), (0, -1))
    grouped = moved.reshape(*moved.shape[:-1], groups, moved.shape[-1] // groups)
    peak = jnp.max(jnp.abs(grouped), axis=(*range(1, moved.ndim - 1), moved.ndim))
    return jax.lax.stop_gradient(jnp.where(peak > 0, peak, 1).astype(lhs.dtype))


def _per_feature(scales: jax.Array, ndim: int, batch: int, feature: int, features: int) -> jax.Array:
    """`[batch, groups]` scales repeated over each group's `features // groups`
    contiguous features, laid out to broadcast against an array of rank
    `ndim` with its batch and feature axes where the arguments say."""
    repeated = jnp.repeat(scales, features // scales.shape[1], axis=1)
    shape = [1] * ndim
    shape[batch], shape[feature] = repeated.shape
    return (repeated if batch < feature else repeated.T).reshape(shape)


def _widened(operands, preferred: jax.typing.DTypeLike | None) -> tuple:
    """`operands` with each float array narrower than `preferred` widened to
    it, which holds its values exactly; a quantized weight passes as it is."""
    if preferred is None:
        return tuple(operands)
    wide = jnp.dtype(preferred)
    return tuple(operand.astype(wide) if isinstance(operand, jax.Array | np.ndarray)
                 and jnp.issubdtype(operand.dtype, jnp.floating) and operand.dtype.itemsize < wide.itemsize
                 else operand for operand in operands)


def _honoured(out: jax.Array, preferred: jax.typing.DTypeLike | None, out_sharding) -> jax.Array:
    """A quantized product in the result dtype and sharding its call asked for."""
    out = out if preferred is None else out.astype(preferred)
    return out if out_sharding is None else jax.lax.with_sharding_constraint(out, out_sharding)


def _real(*dtypes: jax.typing.DTypeLike) -> bool:
    """Whether no dtype is complex; Qwix quantizes real values only."""
    return not any(jnp.issubdtype(dtype, jnp.complexfloating) for dtype in dtypes)


def _scaled_in_float32[**P](op: Callable[P, jax.Array]) -> Callable[P, jax.Array]:
    """Qwix's quantized `op` with the product of two quantized operands
    scaled in float32, then rounded once to the dtype Qwix returns it in.

    Qwix 0.1.8 scales it in the scales' dtype: a bf16 model's int32
    accumulators became bf16 before either scale multiplied in, and XLA:TPU
    then emitted its int8 and fp8 matmuls and convolutions with bf16
    results. On a v6e an int8 depthwise convolution scaled that way came out
    NaN in all but a few outputs in plain JAX, while the dense and attention
    forms of the 176M text-to-image model stayed finite on their own. Served
    in bf16 that model sampled NaN images, from its depthwise convolutions in
    int8 and from an attention block in fp8, and scaled in float32 it samples
    as well as unquantized (docs/performance.md). A weight-only product, one
    quantized operand, dequantizes before a float matmul and passes through.
    Qwix 0.1.8.post4 scales a convolution's integer product in at least
    float32 itself, so a served convolution passes through Qwix's own.

    Quantized training runs Qwix's own operations, with no hook for this.
    Its grouped convolutions quantize from float32 instead
    (`GroupScaledConvolution`); its matmuls keep Qwix's scaling, and whether
    a bf16 fp8 run on a TPU turns NaN the way the served fp8 model did is not
    measured."""
    qwix = _qwix()
    qarray = _qwix("qwix._src.core.qarray")

    def quantized(arg) -> bool:
        return isinstance(arg, qwix.QArray)

    def scaled(*args: P.args, **kwargs: P.kwargs) -> jax.Array:
        operands = [arg for arg in jax.tree.leaves(args, is_leaf=quantized) if quantized(arg)]
        if len(operands) < 2:
            return op(*args, **kwargs)
        # The product's dtype as Qwix's own rule gives it: its operands' scales'.
        dtype = qarray.get_accumulator_and_result_type(*operands, preferred_element_type=None)[1]
        rescaled = jax.tree.map(
            lambda arg: arg.astype(jnp.float32) if quantized(arg) else arg,
            args,
            is_leaf=quantized,
        )
        return op(*rescaled, **kwargs).astype(dtype)

    return scaled


def _qt_operand(operand, config, dimension_numbers, *, for_lhs: bool, collect: bool = True):
    """`operand` quantized as Qwix's training forward quantizes it (0.1.8
    `conv_general_qt_fwd`'s `_quantize_operand`), or as it is where its
    configuration quantizes nothing; its calibration recorded where its
    configuration collects it, unless `collect` is off (a derivative's
    recomputation, which records nothing: collecting records the calibration
    it is given)."""
    conv_general = _qwix("qwix._src.core.conv_general")
    qarray = _qwix("qwix._src.core.qarray")
    numerics = _qwix("qwix._src.core.numerics")
    side = "lhs" if for_lhs else "rhs"
    qtype = getattr(config, f"{side}_qtype")
    if not (qtype and numerics.should_quantize(operand.dtype)):
        return operand
    method = getattr(config, f"{side}_calibration_method")
    how = conv_general.get_how_to_quantize(dimension_numbers=dimension_numbers, for_lhs=for_lhs,
                                           qtype=qtype, calibration_method=method)
    if getattr(config, f"{side}_disable_channelwise_axes"):
        how = dataclasses.replace(how, channelwise_axes=[])
    calibration = qarray.calibrate(operand, how)
    if collect and (collected := getattr(config, f"{side}_collect_quant_stat")) is not None:
        calibration = collected(calibration)
    scale, zero_point = qarray.compute_scale_zero_point(calibration, qtype)
    return qarray.quantize_with_scale_zero_point(operand, qtype, scale, zero_point)

def _qt_forward(lhs, rhs, config, window_strides, padding, lhs_dilation, rhs_dilation, dimension_numbers,
                feature_group_count, batch_group_count, out_sharding):
    """Qwix's training forward: the product, its integer convolution exact on CUDA too (Qwix's own,
    from 0.1.8.post4), and the quantized operands the backward reads."""
    conv_general = _qwix("qwix._src.core.conv_general")
    numbers = jax.lax.conv_dimension_numbers(lhs.shape, rhs.shape, dimension_numbers)
    operands = (_qt_operand(lhs, config, numbers, for_lhs=True),
                _qt_operand(rhs, config, numbers, for_lhs=False))
    return conv_general.conv_general_dilated(*operands, window_strides, padding, lhs_dilation, rhs_dilation,
                                             numbers, feature_group_count, batch_group_count,
                                             out_sharding), operands


@functools.cache
def _grouped_convolution_gradient() -> type:
    """Qwix's quantized-training provider with Dew's quantized convolution;
    importing Qwix here keeps it optional."""
    qwix = _qwix()

    def straight_through(config, window_strides, padding, lhs_dilation, rhs_dilation, dimension_numbers,
                         feature_group_count, batch_group_count, out_sharding, primals, tangents, value):
        """The float convolution's tangent at the operands the forward dequantized (`_qt_forward`'s, read
        from its value, not quantized again), which reverse mode transposes into Qwix's float backward; and
        the quantized operands' own tangent, their codes' none and their scales' the calibration's
        derivative, so a derivative of this one goes through each operand's quantization, its scale
        included, as Qwix's computes it."""
        _, quantized = value
        numbers = jax.lax.conv_dimension_numbers(primals[0].shape, primals[1].shape, dimension_numbers)

        def quantize(lhs, rhs):
            return (_qt_operand(lhs, config, numbers, for_lhs=True, collect=False),
                    _qt_operand(rhs, config, numbers, for_lhs=False, collect=False))
        operands = [qwix.dequantize(operand) if isinstance(operand, qwix.QArray) else operand
                    for operand in quantized]

        def convolve(lhs, rhs):
            # A bf16 module's kernel meets Dew's float32 grouped input
            # (`GroupScaledConvolution`); its gradient returns as bf16.
            dtype = jnp.result_type(lhs, rhs)
            return jax.lax.conv_general_dilated(
                lhs.astype(dtype), rhs.astype(dtype), window_strides, padding, lhs_dilation, rhs_dilation,
                dimension_numbers, feature_group_count, batch_group_count)

        # The rule's dual (`with_tangents_formed`): the input's cotangent leaves only with the kernel's. An
        # operand no derivative moves takes zeros past it.
        tangents = with_tangents_formed(*tangents)
        tangents = tuple(jnp.zeros_like(operand) if isinstance(tangent, SymbolicZero) else tangent
                         for operand, tangent in zip(operands, tangents, strict=True))
        return jax.jvp(convolve, tuple(operands), tuple(tangents))[1], jax.jvp(quantize, tuple(primals),
                                                                              tuple(tangents))[1]

    # The integer convolution, differentiated as the float one at its dequantized operands: a surrogate,
    # whose value carries the quantized operands so the forward quantizes once (a static-scale
    # activation's running statistics update once a step).
    quantized_training = contracted("test_a_quantized_convolution_holds_every_order_it_takes")(
        surrogate(_qt_forward, straight_through, nondiff_argnums=tuple(range(2, 11)), symbolic_zeros=True))

    class GroupedConvolutionGradient(qwix.QtProvider):
        """Differentiates a quantized grouped convolution, which Qwix's
        quantized training (0.1.8 `conv_general_qt_bwd`) cannot: its backward
        convolves the gradient with the forward's `feature_group_count` and
        the kernel's grouped shape, which only fits one group, so `jax.grad`
        raised for the hybrid DiT's depthwise convolutions.

        The forward is Qwix's, for an ungrouped convolution too, whose
        integer convolution Qwix runs on CUDA too, exactly (0.1.8.post4). The
        backward is the one Qwix computes for an ungrouped convolution with
        float gradients: the float convolution's transpose at the dequantized
        operands the forward computed with, here JAX's own, which handles
        groups. Qwix's quantized gradients (`bwd_qtype`) run Qwix's own
        convolution, refused for a grouped convolution.

        An ungrouped convolution with quantized activations quantizes its
        operands in at least float32 (`at_least_fp32`, float64 for float64
        ones) and returns the input's dtype, so Qwix scales its 8-bit product
        in float32 as `GroupScaledConvolution` does a grouped one's, and a
        float64 run keeps float64 throughout. From bf16 operands Qwix scaled it in bf16, and XLA:GPU, which
        lowers an int8 convolution only with a float32 result, failed to
        compile a bf16 int8 convolution (`UNIMPLEMENTED: Can't lower one or
        more integer convolutions`, the RTX 4080)."""

        def conv_general_dilated(self, lhs: jax.Array, rhs: jax.Array, window_strides: Sequence[int],
                                 padding: str | Sequence[tuple[int, int]],
                                 lhs_dilation: Sequence[int] | None = None,
                                 rhs_dilation: Sequence[int] | None = None,
                                 dimension_numbers: jax.lax.ConvGeneralDilatedDimensionNumbers = None,
                                 feature_group_count: int = 1, batch_group_count: int = 1,
                                 precision: jax.lax.PrecisionLike = None,
                                 preferred_element_type: jax.typing.DTypeLike | None = None,
                                 out_sharding: jax.sharding.NamedSharding | None = None) -> jax.Array:
            rule, _ = self._get_current_rule_and_op_id("conv_general_dilated", only_rule=True)
            if (
                rule is None
                or rule.weight_qtype is None
                or (feature_group_count == 1 and rule.act_qtype is None)
            ):
                return super().conv_general_dilated(
                    lhs, rhs, window_strides, padding, lhs_dilation, rhs_dilation, dimension_numbers,
                    feature_group_count, batch_group_count, precision, preferred_element_type, out_sharding)
            if feature_group_count == 1 and rule.bwd_qtype is not None:
                wide = at_least_fp32(jnp.result_type(lhs, rhs))
                return super().conv_general_dilated(
                    lhs.astype(wide), rhs.astype(wide), window_strides, padding, lhs_dilation,
                    rhs_dilation, dimension_numbers, feature_group_count, batch_group_count, precision,
                    preferred_element_type, out_sharding).astype(lhs.dtype)
            if feature_group_count > 1 and rule.bwd_qtype is not None:
                raise ValueError(
                    "Qwix 0.1.8 cannot compute the quantized gradients of a grouped convolution, so Dew "
                    "refuses bwd_qtype for one; leave bwd_qtype unset, or leave the convolution out of "
                    "Quantization.patterns, as patterns=('^(?!.*spatial_fusion).*',) does for the hybrid "
                    "DiT's depthwise convolutions")
            if rule.tile_size:
                raise ValueError("subchannel is not supported for conv_general_dilated.")
            rule, op_id = self._get_current_rule_and_op_id("conv_general_dilated")
            if feature_group_count == 1:
                # Quantized from at least float32 and returned in the input's dtype, so the 8-bit product
                # is scaled in at least float32 (the class docstring), float64 where the operands are.
                wide = at_least_fp32(jnp.result_type(lhs, rhs))
                lhs, rhs, dtype = lhs.astype(wide), rhs.astype(wide), lhs.dtype
            else:
                dtype = None
            config = self._create_conv_general_qt_config(rule, op_id, lhs, rhs)
            convolved, _ = quantized_training(lhs, rhs, config, window_strides, padding, lhs_dilation,
                                              rhs_dilation, dimension_numbers, feature_group_count,
                                              batch_group_count, out_sharding)
            return convolved if dtype is None else convolved.astype(dtype)

    return GroupedConvolutionGradient


@functools.cache
def _group_scaled_convolution() -> type:
    """Qwix's provider base with Dew's grouped convolution, the base of both
    of Dew's providers; importing Qwix here keeps it optional."""
    qwix = _qwix()
    dew_conv = importlib.import_module("dew.nn.conv")

    class GroupScaledConvolution(qwix.QuantizationProvider):
        """Quantizes a grouped convolution's input with one scale per feature
        group, where Qwix (0.1.8 `conv_general.get_how_to_quantize`) takes one
        per example across every feature.

        A grouped convolution contracts each group's features on their own, so
        one group's range has no bearing on another's rounding. With one scale
        across all of them a depthwise convolution rounds each channel against
        the loudest. The hybrid DiT's spatial fusion, whose channel peaks span
        36x, came out 4.1% off in int8 against 1.0% with a scale per group, and
        quantizing it alone dropped the 176M text-to-image model's CLIP score
        from 0.248 to 0.124.
        Dividing each group by its own peak before Qwix quantizes, and
        multiplying each output group by it after, gives the per-group scales
        exactly: the convolution is linear and keeps groups apart, and every
        group then peaks at 1, so Qwix's single scale is each group's own.

        The divided input is float32, so Qwix scales the convolution's 8-bit
        product in float32 in training as well as in serving (Qwix
        0.1.8.post4 scales it so whatever its input), and the output returns
        to the input's dtype.
        From a bf16 input Qwix scaled it in bf16, a form XLA:TPU computes as
        NaN for an int8 depthwise convolution.
        """

        def get_intercept_map(self):
            # Dew's Conv convolves through dew.nn.conv._conv_general_dilated,
            # which on CUDA computes a dilated depthwise convolution as shifted
            # products and so reaches no lax convolution Qwix intercepts.
            return {**super().get_intercept_map(),
                    "dew.nn.conv._conv_general_dilated": self.dew_conv_general_dilated}

        def dew_conv_general_dilated(self, lhs: jax.Array, rhs: jax.Array, *args, **kwargs) -> jax.Array:
            """Dew's convolution, through this provider when a rule
            quantizes it, so that it keeps the per-group scales, and
            otherwise Dew's own, as the unwrapped model computes
            it (inside this handler Qwix calls the original). Sent through
            the provider unquantized, an excluded or weight-only dilated
            depthwise convolution took lax's path on CUDA, and quantized
            training of the hybrid DiT parted from Qwix's own and from the
            unwrapped model after its zero-initialized fusion kernels'
            first update (a Colab run on the RTX 4080)."""
            rule, _ = self._get_current_rule_and_op_id("conv_general_dilated", only_rule=True)
            if rule is None or rule.weight_qtype is None:
                return dew_conv._conv_general_dilated(lhs, rhs, *args, **kwargs)
            return self.conv_general_dilated(lhs, rhs, *args, **kwargs)

        def conv_general_dilated(self, lhs: jax.Array, rhs: jax.Array, window_strides: Sequence[int],
                                 padding: str | Sequence[tuple[int, int]],
                                 lhs_dilation: Sequence[int] | None = None,
                                 rhs_dilation: Sequence[int] | None = None,
                                 dimension_numbers: jax.lax.ConvGeneralDilatedDimensionNumbers = None,
                                 feature_group_count: int = 1, batch_group_count: int = 1,
                                 precision: jax.lax.PrecisionLike = None,
                                 preferred_element_type: jax.typing.DTypeLike | None = None,
                                 out_sharding: jax.sharding.NamedSharding | None = None) -> jax.Array:
            """The convolution under the call's contract, as `ComplexInFloat` keeps a matmul's: a
            quantized one returns the result dtype it asks for, its operands widened to it first,
            which is exact for the narrower floats it accumulates."""
            rule, _ = self._get_current_rule_and_op_id("conv_general_dilated", only_rule=True)
            quantized = rule is not None and rule.weight_qtype is not None
            returned = jnp.dtype(preferred_element_type or lhs.dtype)
            if quantized:
                lhs, rhs = _widened((lhs, rhs), preferred_element_type)
            convolve = functools.partial(
                super().conv_general_dilated,
                rhs=rhs, window_strides=window_strides, padding=padding, lhs_dilation=lhs_dilation,
                rhs_dilation=rhs_dilation, dimension_numbers=dimension_numbers,
                feature_group_count=feature_group_count, batch_group_count=batch_group_count,
                precision=precision, preferred_element_type=preferred_element_type, out_sharding=out_sharding)
            if feature_group_count == 1 or rule is None or rule.act_qtype is None:
                out = convolve(lhs=lhs)
                return _honoured(out, preferred_element_type, None) if quantized else out
            numbers = jax.lax.conv_dimension_numbers(lhs.shape, rhs.shape, dimension_numbers)
            scales = _group_scales(lhs, numbers, feature_group_count).astype(jnp.float32)
            batch, feature = numbers.lhs_spec[:2]
            out = convolve(lhs=lhs.astype(jnp.float32)
                           / _per_feature(scales, lhs.ndim, batch, feature, lhs.shape[feature]))
            batch, feature = numbers.out_spec[:2]
            return (out * _per_feature(scales, out.ndim, batch, feature, out.shape[feature])).astype(returned)

    return GroupScaledConvolution


@functools.cache
def _complex_in_float() -> type:
    """The providers' shared base (`ComplexInFloat`): a complex matmul unquantized, and the call's contract
    honoured on a quantized one (`_providers`)."""
    qwix = _qwix()

    class ComplexInFloat(qwix.QuantizationProvider):
        """Passes a matmul with a complex operand through unquantized, and
        honours the call's contract on a quantized one, which Qwix 0.1.8
        drops (qwix/_src/providers/qt.py:96-97,130-132, ptq.py:177-180,244):
        a result dtype by widening the operands to it, exact for the
        narrower floats it accumulates, and an output sharding by
        constraining the result where the provider drops it. The functions
        `UNQUANTIZED` names run unquantized, through the intercept map; any
        other matmul a rule matches quantizes, whatever precision it pins."""

        keeps_out_sharding: ClassVar[bool] = False

        def _rule_index(self, op_name: str, module_path: str) -> int | None:
            # Every rule query, a product's and a read's (`get_rule_at`), at the scopes the model stores the
            # module at: a scanned run's its layers' one rule (`stored_rule`, row 21804).
            index = super()._rule_index
            return stored_rule(lambda path: index(op_name, path), module_path)

        def get_intercept_map(self):
            # A handler that calls its function again runs the original with this provider's
            # interception off for the thread (qwix/_src/interception.py:361-387), so none of
            # its products quantize.
            functions = {name: getattr(importlib.import_module(module), function)
                         for name in UNQUANTIZED for module, _, function in [name.rpartition(".")]}
            return {**super().get_intercept_map(), **functions}

        def _matched(self, op: str) -> bool:
            rule, _ = self._get_current_rule_and_op_id(op, only_rule=True)
            return rule is not None and rule.weight_qtype is not None

        def dot_general(self, lhs, rhs, dimension_numbers, precision=None,
                        preferred_element_type=None, *, out_sharding=None, **options):
            # `options`: what JAX's dot_general takes beyond these (JAX 0.12.1's reduction_order, which
            # jnp.matmul passes), JAX's own where the product is not quantized, Qwix's to refuse where it
            # quantizes (Qwix 0.1.8.post5).
            if not _real(lhs.dtype, rhs.dtype):
                return jax.lax.dot_general(lhs, rhs, dimension_numbers, precision=precision,
                                           preferred_element_type=preferred_element_type,
                                           out_sharding=out_sharding, **options)
            if not self._matched("dot_general"):
                return super().dot_general(lhs, rhs, dimension_numbers, precision,
                                           preferred_element_type, out_sharding=out_sharding, **options)
            kept = out_sharding if self.keeps_out_sharding else None
            out = super().dot_general(*_widened((lhs, rhs), preferred_element_type), dimension_numbers,
                                      out_sharding=kept, **options)
            return _honoured(out, preferred_element_type, None if kept is not None else out_sharding)

        def einsum(self, einsum_str, *operands, **kwargs):
            # Qwix 0.1.8 quantizes a two-operand einsum alone and raises on any other
            # (qwix/_src/providers/qt.py:119-121), which stays float here and sums as the unwrapped
            # model sums it (`float32_einsum`: Dew's sums govern a product Qwix does not quantize).
            if len(operands) != 2 or not _real(*(operand.dtype for operand in operands)):
                return float32_einsum(einsum_str, *operands, **kwargs)
            if not self._matched("einsum"):
                return super().einsum(einsum_str, *operands, **kwargs)
            preferred = kwargs.pop("preferred_element_type", None)
            out_sharding = kwargs.pop("out_sharding", None)
            kwargs.pop("precision", None)
            out = super().einsum(einsum_str, *_widened(operands, preferred), **kwargs)
            return _honoured(out, preferred, out_sharding)

    return ComplexInFloat


@functools.cache
def _serving_provider() -> type:
    """The serving provider (`_providers`): Qwix's post-training quantization with Dew's grouped
    convolution, its matmuls' products scaled in float32 (`_scaled_in_float32`) and its convolutions' by
    Qwix's own (in at least float32 from 0.1.8.post4), a quantized kernel no rule matches
    multiplied by its own recorded recipe, and a quantized kernel's scales promoted with the module's."""
    qwix = _qwix()

    class PtqProvider(_group_scaled_convolution(), _complex_in_float(), qwix.PtqProvider):
        keeps_out_sharding: ClassVar[bool] = True  # ptq.py:180 passes it on

        def _dispatch_options(self) -> tuple:
            """Its routines are its class's own, Qwix's scaled in float32 (`_scaled_in_float32`), and a
            moving weight's products its training provider's over the moving rules (`_moved`), which it
            states (`dispatch_key`): a program made under it is held as under Qwix's own."""
            return (self._moving.dispatch_key(),)

        def __init__(self, rules: Sequence[object], moving: Sequence[object]) -> None:
            super().__init__(
                rules, _dot_general_fn=_scaled_in_float32(qwix.dot_general),
                _einsum_fn=_scaled_in_float32(qwix.einsum),
                _conv_general_dilated_fn=qwix.conv_general_dilated)
            # The training provider over the spec's training rules, which forms a moving weight's
            # products (`moving_weights`).
            self._moving = _providers()[0](moving)

        def _moved(self, op: str, weight) -> QtProvider | None:
            """The training provider that multiplies `weight` where it is a moving weight a rule matches
            (`moving_weights`), rounded at each product, as no stored copy of it exists; None for any
            other weight."""
            if not MOVING.get() or isinstance(weight, Annotated) or not self._matched(op):
                return None
            return self._moving

        def _recorded(self, op: str, weight) -> bool:
            """Whether `weight` is a stored quantized kernel that reaches `op` with no rule matching
            it, as an unpacked task's member does under a rule that names its packed group
            (`dew.nn.projections.unpacked`): it multiplies by the recipe it records, its
            activation unquantized, where every rule leaves activations so; a rule that quantizes
            them records no recipe a member could take, which refuses."""
            if not isinstance(weight, Annotated) or self._matched(op):
                return False
            if any(rule.act_qtype is not None for rule in self._rules):
                raise ValueError(f"a quantized kernel reached a {op} no rule matches, and the rules quantize "
                                 "activations, whose recipe the kernel does not record; name its members in "
                                 "the patterns")
            return True

        def dot_general(self, lhs, rhs, dimension_numbers, precision=None,
                        preferred_element_type=None, *, out_sharding=None, **options):
            if (moving := self._moved("dot_general", rhs)) is not None:
                return moving.dot_general(lhs, rhs, dimension_numbers, precision, preferred_element_type,
                                          out_sharding=out_sharding, **options)
            if not self._recorded("dot_general", rhs):
                return super().dot_general(lhs, rhs, dimension_numbers, precision, preferred_element_type,
                                           out_sharding=out_sharding, **options)
            # A recorded weight's product quantizes: an order of its sum is no Qwix product's to keep.
            if options.get("reduction_order") is not None:
                raise NotImplementedError("a quantized dot_general takes no reduction_order")
            out = self._dot_general_fn(*_widened((lhs, rhs.array), preferred_element_type),
                                       dimension_numbers, out_sharding=out_sharding)
            return _honoured(out, preferred_element_type, None)

        def ragged_dot(self, lhs, rhs, group_sizes, precision=None, preferred_element_type=None, **options):
            # A served expert bank no rule matches where its products are read multiplies by the recipe it
            # records (`_recorded`; `dew.nn.expert_rules.ruled`, row 21804), as Qwix's weight-only rule forms
            # it: its rows as given, in the caller's placement.
            if not self._recorded("ragged_dot", rhs):
                return super().ragged_dot(lhs, rhs, group_sizes, precision, preferred_element_type, **options)
            # A row's scale is its own, never its group's: the rows' places and splits change nothing here.
            options.pop("row_ordinals", None)
            options.pop("rows_split_over", None)
            out_sharding = options.pop("out_sharding", None)
            if any(value is not None for value in options.values()):
                raise NotImplementedError(f"a quantized ragged_dot takes none of {sorted(options)}")
            out = self._ragged_dot_fn(lhs, rhs.array, group_sizes, precision=precision,
                                      preferred_element_type=preferred_element_type)
            return _honoured(out, None, out_sharding)

        def conv_general_dilated(self, lhs, rhs, *args, **kwargs):
            if (moving := self._moved("conv_general_dilated", rhs)) is not None:
                return moving.conv_general_dilated(lhs, rhs, *args, **kwargs)
            return super().conv_general_dilated(lhs, rhs, *args, **kwargs)

        def einsum(self, einsum_str, *operands, **kwargs):
            if len(operands) == 2 and (moving := self._moved("einsum", operands[1])) is not None:
                return moving.einsum(einsum_str, *operands, **kwargs)
            if len(operands) != 2 or not self._recorded("einsum", operands[1]):
                return super().einsum(einsum_str, *operands, **kwargs)
            preferred = kwargs.pop("preferred_element_type", None)
            out_sharding = kwargs.pop("out_sharding", None)
            out = self._einsum_fn(einsum_str, *_widened((operands[0], operands[1].array), preferred))
            return _honoured(out, preferred, out_sharding)

        def promote_dtype(self, *args, **kwargs):
            # Qwix 0.1.8 passes a quantized kernel through: its scales take the dtype (`quantized_in`).
            promoted = super().promote_dtype(*args, **kwargs)
            dtype = kwargs.get("dtype")
            return promoted if dtype is None else quantized_in(promoted, dtype)

    return PtqProvider


@functools.cache
def _providers() -> tuple[type, type]:
    """Qwix's quantized-training and serving providers with Dew's grouped
    convolution; importing Qwix here keeps it optional.

    Both pass a matmul with a complex operand through unquantized, as the
    hybrid DiT's S5 scan needs: Qwix 0.1.8's serving raises on one, and its
    quantized training quantized the real operand of the scan's
    real-by-complex input projection, after which `jax.grad` failed on the
    complex gradient Qwix returned for it. The training provider
    differentiates a grouped convolution (`_grouped_convolution_gradient`).

    The serving provider casts a quantized kernel's scales to the dtype a
    module promotes its kernel to, where Qwix 0.1.8 passes the kernel
    through: a bf16 module then multiplied bf16 activations by fp32
    dequantized kernels, so its matmuls ran in fp32 (50.4 ms against 34.8 for
    the plain bf16 176M DiT forward at batch 24 on the RTX 4080). And it
    scales two quantized operands' product in float32
    (`_scaled_in_float32`)."""

    class QtProvider(_group_scaled_convolution(), _complex_in_float(), _grouped_convolution_gradient()):
        def _dispatch_options(self) -> tuple:
            """Its ops read its rules alone, its routines its class's own code (`dispatch_key`, whose kind
            names the class): a program made under it is held as under Qwix's own, never traced afresh at
            each call (`dew.nn.qwix_rules._stack`)."""
            return ()

    return QtProvider, _serving_provider()


@runtime_checkable
class Annotated(Protocol):
    """A serving tree's quantized kernel as Qwix's post-training quantization annotates it: the QArray
    (`array`) with the recipe it was quantized by (`how`), a dataclass of those fields."""

    array: QArray
    how: HowToQuantize


def stored_quantized(module: nn.Module, name: str, value: jax.Array, how: HowToQuantize) -> Annotated:
    """`module`'s parameter `name`, read as `value`, quantized by Qwix's recipe `how` and stored so in its
    place, its axes' box kept, as Qwix's post-training quantization stores a weight its product finds
    (`ptq.create_quantized_param`, which refuses a float one past initialization: a float model's variables
    handed to a served one): what the module's products then read, a served mixture's experts' banks
    (`dew.nn.expert_rules.served_bank`, row 21493). One an earlier call of the module stored already is
    read as stored (row 21805: a layer a model calls twice, whose setup holds the float it read first, stored
    it again over its annotation, which Qwix's store refuses)."""
    held = meta.unbox(module.get_variable("params", name))
    if isinstance(held, Annotated):
        return held
    return _qwix("qwix._src.providers.ptq").create_quantized_param(name, value, how)


def split_columns(leaf, widths: Sequence[int], *, axis: int = -1) -> list:
    """`leaf` split into one leaf a member along `axis` by `widths`, a packed projection's kernel
    taken back into its members' (`dew.nn.projections.unpacked`): a plain array, host or
    device, as `np.split` or `jnp.split` would; a Qwix QArray with its values split and each scale
    and zero point split as its own axis is, shared (one entry) kept whole by every member, per
    channel split at the same columns, per tile at the tiles' (a member that would cut a tile is
    refused); and the serving tree's wrapper of one (Qwix's annotated array, `array` its field) as
    the QArray inside it, its recipe kept, where no other field of it holds an array that would need
    a split of its own. A leaf this process can materialize whole (fully addressable, or replicated
    with an addressable copy) splits on the host and returns host arrays; any other splits where it
    lives, and so does a traced one, in the program that traces it (an adapted model's call over a store
    it holds packed, `dew.nn.projections.adapted_view`). The widths are positive and sum to `leaf`'s size
    along `axis`, or the split is refused."""
    edges = np.cumsum(widths)[:-1].tolist()

    def checked(size: int):
        if not widths or min(widths) < 1 or sum(widths) != size:
            raise ValueError(f"members {list(widths)} do not partition an axis of {size}")

    def arrays(value, ratio: int = 1):
        if value is None:
            return [None] * len(widths)
        if isinstance(value, jax_core.Tracer) or (isinstance(value, jax.Array) and not (
                value.is_fully_addressable or (value.is_fully_replicated
                                               and value.sharding.has_addressable_devices))):
            return jnp.split(value, [edge // ratio for edge in edges], axis=axis)
        return np.split(np.asarray(value), [edge // ratio for edge in edges], axis=axis)

    if isinstance(leaf, (jax.Array, np.ndarray)):
        checked(leaf.shape[axis])
        return arrays(leaf)
    if isinstance(leaf, jax.ShapeDtypeStruct):
        # A tree of shapes alone (a resume's, `ResumedStep.shapes`) splits into its members' shapes.
        checked(leaf.shape[axis])
        at = axis % leaf.ndim
        return [jax.ShapeDtypeStruct((*leaf.shape[:at], width, *leaf.shape[at + 1:]), leaf.dtype)
                for width in widths]
    qwix = _qwix()
    if isinstance(leaf, qwix.QArray):
        total = leaf.qvalue.shape[axis]
        checked(total)

        def scaled(value):
            if value is None or value.shape[axis] == 1:
                return [value] * len(widths)
            tile = total // value.shape[axis]
            if any(width % tile for width in widths):
                raise ValueError(f"members {list(widths)} cut the scales' tiles of {tile} columns")
            return arrays(value, tile)

        parts = zip(arrays(leaf.qvalue), scaled(leaf.scale), scaled(leaf.zero_point), strict=True)
        return [dataclasses.replace(leaf, qvalue=value, scale=scale, zero_point=zero)
                for value, scale, zero in parts]
    if (isinstance(leaf, Annotated) and isinstance(leaf.array, qwix.QArray) and dataclasses.is_dataclass(leaf)
            and not isinstance(leaf, type)):
        others = [field.name for field in dataclasses.fields(leaf) if field.name != "array"
                  and isinstance(getattr(leaf, field.name), (jax.Array, np.ndarray))]
        if others:
            raise TypeError(f"a {type(leaf).__name__} holds arrays beside its kernel ({', '.join(others)}), "
                            "whose split is not this one")
        return [dataclasses.replace(leaf, array=part)
                for part in split_columns(leaf.array, widths, axis=axis)]
    raise TypeError(f"a {type(leaf).__name__} is not a packed kernel this splits")


def kernel_columns(leaf, spans: Sequence[tuple[int, int]], *, axis: int = -1) -> list | None:
    """`leaf`'s columns along `axis` in each of `spans` (`[start, end)` each, disjoint), a leaf a span: a
    served projection's stored quantized kernel read at its members' columns (`Dense.read_columns`, row
    15047), as `split_columns` splits one (a Qwix QArray, its scales and zero points with it, a shared one
    whole; the serving tree's annotated one, its recipe kept), each column's values and scales its own. None
    where a span's edge cuts a scale's tile: no product of its columns is then the whole kernel's."""
    qarray = leaf.array if isinstance(leaf, Annotated) else leaf
    size = (qarray.qvalue if isinstance(qarray, _qwix().QArray) else jnp.asarray(qarray)).shape[axis]
    edges = sorted({0, size, *(edge for span in spans for edge in span)})
    if isinstance(qarray, _qwix().QArray):
        tiles = [size // held.shape[axis] for held in (qarray.scale, qarray.zero_point)
                 if held is not None and held.shape[axis] != 1]
        if any(edge % tile for tile in tiles for edge in edges):
            return None
    parts = split_columns(leaf, [end - start for start, end in itertools.pairwise(edges)], axis=axis)
    return [parts[edges.index(start)] for start, _ in spans]


STORED_COLUMNS.append(kernel_columns)


def _rules(spec: Quantization, training: bool) -> list:
    """One Qwix rule per pattern of `spec`, in its order: quantized-training
    rules with the backward fields, or serving rules. A weight-only rule
    names the matmul ops alone (`Quantization.weight_only`)."""
    qwix = _qwix()
    rule, fields = qwix.QuantizationRule, {}
    if training:
        rule, fields = qwix.QtRule, {
            "bwd_qtype": None if spec.bwd_qtype is None else _qtype(spec.bwd_qtype),
            "bwd_stochastic_rounding": spec.bwd_stochastic_rounding}
    if spec.weight_only:
        fields["op_names"] = ("dot_general", "einsum", "dot", "ragged_dot")
    return [rule(module_path=pattern, weight_qtype=_qtype(spec.dtype),
                 act_qtype=None if spec.weight_only else _qtype(spec.dtype),
                 tile_size=spec.tile_size, weight_calibration_method=spec.calibration, **fields)
            for pattern in spec.patterns]


def _serving_parameters(parameters: Variables, shaped: Variables, saved: Variables | None) -> Variables:
    """Quantize one kernel at a time, retaining its host or device placement. A parameter no rule quantizes
    (its shape a plain array's) stays as given: a run's row read as it is read (`layer_names.StoredRow`) is
    still that, read only where a rule quantizes it. Where `saved` holds the parameters at the precision
    their run saved them in (`quantize_saved_for_serving`'s `saved`), a kernel quantizes from its saved
    values, placed where the parameter lies while it quantizes."""
    from dew.nn.backbones.layer_names import StoredRow

    qwix = _qwix()
    shapes = flatten_dict(shaped)
    held = None if saved is None else flatten_dict(saved)
    quantized = {}
    for path, parameter in flatten_dict(parameters).items():
        if isinstance(shapes[path], jax.ShapeDtypeStruct):
            quantized[path] = parameter
            continue
        # A row read as it is read (`layer_names.StoredRow`) is where its bank is.
        host = isinstance(parameter.bank if isinstance(parameter, StoredRow) else parameter, np.ndarray)
        placed = parameter.sharding if isinstance(parameter, jax.Array | StoredRow) and not host else None
        weight = parameter
        if held is not None:
            weight = np.asarray(held[path])
            if placed is not None:
                weight = jax.device_put(weight, placed)
        converted = qwix.quantize_params(
            {"weight": weight if isinstance(weight, jax.Array) else jnp.asarray(weight)},
            {"weight": shapes[path]})["weight"]
        quantized[path] = jax.device_get(converted) if host else converted
        # Release a host kernel's device buffers, and a saved kernel's, before converting the next.
        del converted, weight
    return unflatten_dict(quantized)


def quantize_for_serving(model: nn.Module, variables: Variables, spec: Quantization,
                         *args: Conditioning, **kwargs: Conditioning | Mapping[str, jax.Array] | Coordinates
                         ) -> tuple[nn.Module, Variables]:
    """`model` and `variables` with the weights `spec` names stored quantized.

    This is Qwix's post-training quantization. The returned variables hold
    each matched kernel as int8 or fp8 values with their scales, in place of
    the float kernel, so the weights take about a quarter of fp32's memory, and the
    returned module computes with them. Unless `spec.weight_only`, its
    activations quantize at each matmul from their own range, as training
    under `Quantization.apply` does, and a matmul of two quantized operands
    runs in the quantized dtype. `args` and `kwargs` are one example call of
    the model, which Qwix traces abstractly to find the kernels its
    matmuls read. A weight a layer moves from its stored value each call (an in-context memory's
    W_0) is stored quantized too, and its moving products round as quantized training rounds them
    (`moving_weights`), its backward fields included: those are the only products they rule here.

    A mixture's experts a pattern names are stored quantized as a Linear's
    kernel is, each expert's matrix by its own columns, and each expert's rows
    multiply it as a Linear's would (Qwix 0.1.8.post13's grouped product,
    `ragged_dot`, row 21493); they stayed in float.

    A weight-only spec leaves convolutions in float: Qwix 0.1.8's serving
    provider quantizes a convolution's weights only together with its
    activations.

    Host NumPy kernels quantize one at a time on the default device and
    return to host storage, ready for placement. Temporary device storage is
    bounded by one kernel, not the whole model. If one kernel will not fit,
    place the weights with a mesh and layout before quantizing. Resident
    JAX parameters keep their placement through Qwix's operations.

    A loaded task's weights saved wider than it serves them quantize from
    those (`quantize_saved_for_serving`).
    """
    return quantize_saved_for_serving(model, variables, None, spec, *args, **kwargs)


def quantize_saved_for_serving(model: nn.Module, variables: Variables, saved: Variables | None,
                               spec: Quantization, *args: Conditioning,
                               **kwargs: Conditioning | Mapping[str, jax.Array] | Coordinates
                               ) -> tuple[nn.Module, Variables]:
    """`quantize_for_serving`, where `saved` holds `variables`' parameters on the host at the precision their
    run saved them in, wider than `variables` hold them (a loaded task's,
    `dew.inference.tasks.TextGeneration.quantized`): the kernels quantize from those, each placed where its
    parameter lies while it quantizes, and trace as those, so the quantization is the one the saved
    weights get; None quantizes `variables` themselves."""
    # A draw boxes the parameters its modules declare the axes of; Qwix quantizes their values, an adapted
    # model's a layer at a time with every group apart (`Adapted._dew_layer_tree`), as its rules name them.
    variables = unboxed(variables)
    if isinstance(model, Adapted):
        variables = model._dew_layer_tree(variables)
        saved = None if saved is None else model._dew_layer_tree(saved)
    rules = _rules(spec, training=False)
    served = _quantized(model, _providers()[1](rules, _rules(spec, training=True)), spec)
    def initialized(scope: core.Scope, supplied: Variables):
        # Initialization lets Qwix annotate each weight with its quantization
        # recipe. Seed the scope first so data-dependent module layouts, such
        # as packed inference projections, trace the weights they will read.
        for collection, values in core.unfreeze(dict(supplied)).items():
            for name, value in values.items():
                scope.put_variable(collection, name, value)
        return served.clone(parent=scope)(*args, **kwargs)

    # A leaf read as it is read (a run's row, `layer_names.StoredRow`) is traced by its shape alone, and
    # parameters a run saved wider than `variables` hold them as saved, any they hold apart (an adapter's
    # factors) as they are.
    traced = (variables if saved is None
              else {**variables, "params": merge(variables["params"], saved["params"])})
    shapes = jax.tree.map(lambda leaf: leaf if isinstance(leaf, jax.Array | np.ndarray | np.generic)
                          else jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), traced)
    _, abstracted = unboxed(abstract(core.init(initialized), jax.random.key(0), shapes))
    parameters = _serving_parameters(variables["params"], abstracted["params"],
                                     None if saved is None else saved["params"])
    return served, {**variables, "params": parameters}


__all__ = ["InputQuantization", "Quantization", "QuantizedProducts", "QuantizedTrace", "decoded_stored",
           "moving_weights", "mxfp8_experts", "quantize_with", "split_columns"]
