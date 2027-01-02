"""Flax's dense layers, with their bias gradients summed at fp32 (in float64 on a CPU under Dew's tests).

`Dense` and `DenseGeneral` are flax 0.12's layers, fields, parameter names,
shapes, initializers, promotion and product hooks alike, so checkpoints,
LoRA and Qwix see the layers they did, but for a batched `DenseGeneral`'s
kernel, which draws each batch member alone (`_members`). Their call is their own: the same
product (the GEMM template's dense product where a launch takes it, `projections.dot_general`, XLA's program
otherwise), rounded to its dtype as flax's is, then the bias added by `biased`,
which adds it in the dtype flax's addition gives them and broadcasts it at
fp32, so its gradient sums at fp32 as torch's addmm sums it, and in float64 on a CPU under
Dew's tests, as such a CPU sums every float32 product (`dew.nn.precision.accumulated`). A layer
computing in a 16-bit dtype whose bias is stored at fp32 rounds its product and bias once, as torch's
addmm does (`_rounds_once`, row 634). The bias is
added inside the layer's own managed call, so a method interceptor (an
adapter, an input quantization) and an intermediate capture see the
output as they saw flax's.

flax's own calls broadcast the bias in its storage dtype, where its gradient
then sums, and offer no step to widen it.
"""

import contextlib
import contextvars
import dataclasses
import functools
import importlib.util
import inspect
import math
import types
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.core import meta
from flax.linen.dtypes import promote_dtype
from flax.linen.module import InterceptorContext
from flax.typing import Array

from dew._cache import INPUT_ROWS, INTERCEPTED, PROJECTION_ROLE, qwix_module, unintercepted
from dew._records import scoped
from dew.batch import FROZEN
from dew.mesh import vocabulary_held

from .copies import copied, read_narrow
from .derivative_kinds import KernelGlue
from .derivatives import Realization, Statement, bind, with_tangents_formed
from .host_memory import fetched
from .kernels import projections
from .kernels.formats import (
    PACKED_FORMATS,
    WORD_PACKED_FORMATS,
    Bf16Window,
    CodedRows,
    Fp8Bank,
    MxFp8Bank,
    NvFp4,
    TernaryWeights,
    columns_of,
)
from .numerics import LowPrecision, refuse_recipe
from .parameters import drawn_types, stored_param
from .precision import accumulated, biased, float32_dot_general, plainly_summed
from .sharding import contracted_alike, declared, whole_first

QWIX = importlib.util.find_spec("qwix") is not None
"""Whether Qwix is installed (`dew.quantization`'s extra), whose rules a layer's product may fall under."""


QUANTIZATION = "quantization"
"""The collection that holds a projection site's checkpoint quantization, at
the site's own scope: every view of the variables (a scanned or staged
stack, a packed group, a pipeline) carries it with the weights it scales."""


def collection_index(path: tuple[str, ...]) -> int | None:
    """The collection at a weight's variables root. A teacher owns separate
    collections. A policy names a subtree within each one."""
    return next((at for at, part in enumerate(path) if part in (QUANTIZATION, "params", FROZEN)), None)


def dense_entry[T](read: Callable[[tuple[str, ...]], T | None], path: tuple[str, ...]) -> T | None:
    """Read the original entry of a dense or packed weight."""
    at = collection_index(path)
    if at is None:
        return None
    owner, weight = path[:at], path[at + 1:]
    held = read((*owner, "params", *weight))
    return read((*owner, FROZEN, *weight)) if held is None else held


_READS: contextvars.ContextVar[dict[tuple[str, ...], str] | None] = contextvars.ContextVar(
    "storage_reads", default=None)


def storage_reads(model: nn.Module, variables: Mapping, *inputs, **apply) -> Mapping[tuple[str, ...], str]:
    """Each leaf `model`'s forward over `inputs` (`model.apply(variables, *inputs, **apply)`, traced
    abstractly) reads through a packed reader, by its path under `params`: "matrix", a matrix
    `packed_matrix` reads (a Dense's kernel, an expert bank), or "table", a table `lookup_table` reads (a
    token embedding's, an n-gram table's). The sites a frozen storage can hold each as its reader takes it
    (`dew.quantization.frozen_storage`), the model's own declarations, whatever its leaves are named. A read
    within a scanned run of layers (a stack's or a loop's, `layers_1_2`) is each member layer's, at the path
    its tree stores it (`_stored_paths`)."""
    held: dict[tuple[str, ...], str] = {}
    with scoped(_READS, held):
        jax.eval_shape(functools.partial(model.apply, **apply), variables, *inputs)
    return {stored: reader for path, reader in held.items() for stored in _stored_paths(path)}


def _stored_paths(path: tuple[str, ...]) -> list[tuple[str, ...]]:
    """The stored paths of a leaf a forward read at `path`, its module path as the forward ran it: each
    scanned run's name in it (`layer_names.run_members`: `layers_1_2` runs layers 1 and 2, stacked) as each
    member's, every other name as it is."""
    from dew.nn.backbones.layer_names import run_members

    if not path:
        return [()]
    head, tails = path[0], _stored_paths(path[1:])
    run = run_members(head)
    heads = [head] if run is None or len(run[1]) == 1 else [f"{run[0]}{member}" for member in run[1]]
    return [(name, *tail) for name in heads for tail in tails]


def _read_through(module: nn.Module, name: str, reader: str) -> None:
    """Note `module`'s leaf `name` as `reader` reads it, where a storage inventory is taken
    (`storage_reads`)."""
    held, scope = _READS.get(), module.scope
    if held is not None and scope is not None:
        held[(*scope.path, name)] = reader


def packed_matrix(module: nn.Module, name: str, make: Callable[[], jax.Array]):
    """`module`'s matrix `name`: the packed matrix its `QUANTIZATION` collection holds under the name (a
    checkpoint's weight served as its codes: `dew.nn.kernels.formats.NvFp4`'s 4-bit, an expert bank's
    `[experts, in, out]`, row 4516, a Linear's kernel `[in, out]`, row 8550; a Linear's BitNet b1.58
    `TernaryWeights`, row 1464; a frozen bfloat16 kernel's lossless `Bf16Window`, row 5387), else its
    parameter, `make()`.
    The one reader of a packed matrix every layer that multiplies one takes (row 11641)."""
    _read_through(module, name, "matrix")
    matrix = module.get_variable(QUANTIZATION, name) if module.has_variable(QUANTIZATION, name) else make()
    return fetched(matrix)


def held_matrix(module: nn.Module, name: str) -> jax.Array | None:
    """`module`'s matrix `name` where its parameter holds it, as a kernel joining its product with others'
    reads it (`dew.nn.joined`): None where its storage holds it packed (`packed_matrix`'s `QUANTIZATION`: a
    frozen storage's window, a server's codes), which its own call alone reads, or where it holds none. A
    read of the matrix `packed_matrix` reads, noted as one where a storage inventory is taken
    (`storage_reads`): a layer's storage is its own whether its product runs alone or joined."""
    _read_through(module, name, "matrix")
    if module.has_variable(QUANTIZATION, name) or not module.has_variable("params", name):
        return None
    return module.get_variable("params", name)


def holds_group(module: nn.Module, name: str) -> bool:
    """Whether `module` holds its submodule `name`'s weights (a packed group's: a server's QKV, gate-up or
    input maps packed as one projection): as parameters, or its matrix stored packed where a frozen storage
    moved it (`QUANTIZATION`, `dew.quantization.frozen_storage`), its parameter gone. The one test a layer
    finds its packed group by."""
    return module.has_variable("params", name) or module.has_variable(QUANTIZATION, name)


def lookup_table(module: nn.Module, name: str, init: Callable, shape: tuple[int, ...], dtype
                 ) -> jax.Array | CodedRows:
    """`module`'s lookup table `name` of `shape`, read as `packed_matrix` reads a matrix: a parameter its
    placement holds padded past its own rows (`dew.distributed.held_rows`, row 19475), its rows past them
    addressed by no id, read as it is held, which Flax's check of a parameter's shape against its draw would
    refuse; else the parameter `init` draws. The rows it holds are its own rounded up to the devices the
    rules in context split its vocabulary over on the mesh in context (`dew.mesh.vocabulary_held`), the
    shape its placement holds it in."""
    _read_through(module, name, "table")
    # A lookup consumes selected rows. Keep both coded planes on their
    # original devices or host until that reader has the indices.
    if module.has_variable(QUANTIZATION, name):
        return module.get_variable(QUANTIZATION, name)
    if module.has_variable("params", name):
        held = meta.unbox(module.get_variable("params", name))
        if np.shape(held) != tuple(shape):
            box = drawn_types(init, shape, dtype)
            names = tuple(box.names) if isinstance(box, nn.Partitioned) else ()
            if np.shape(held) == vocabulary_held(tuple(shape), names):
                return held
    return stored_param(module, name, init, shape, dtype)


def packed_ternary(module: nn.Module, name: str = "kernel") -> bool:
    """Whether `module`'s matrix `name` is a packed BitNet b1.58 matrix (`packed_matrix`'s, row 1464): its
    layer quantizes its input a token at a time, so no matrix alone is its product, whatever its `params`
    hold (`quantization.LinearProducts.nonlinear_input`, `decoder_head.output_table`)."""
    return module.has_variable(QUANTIZATION, name) and isinstance(module.get_variable(QUANTIZATION, name),
                                                                   TernaryWeights)


def watched_or_owned(module: nn.Module) -> bool:
    """Whether `module`'s calls must run as Flax and a wrapper see them, no rule of Dew's standing in for its
    computation (`dew.nn.derivatives.bind`'s launch arm, which differentiates a function of arrays apart from
    the module's scope): a rule's owner (`owned`), a Flax method interceptor installed (`intercepting`: a
    watch's), or its caller capturing its calls' outputs (`observed`)."""
    return owned() or intercepting(module) or observed(module)


def owned() -> bool:
    """Whether a rule's owner runs the call: a quantization scope of Dew's (`INTERCEPTED`, an adapted model's
    among them) or a direct Qwix provider's (`providing`: any of its ops, at any path its rules name, may be
    a rule's). The model's own `apply` enters both, so they hold alike wherever it runs, its training passes
    and a stage-local store's layout read through it (`dew.nn.scoped.read_over`), where a watch's interceptor
    or a caller's capture (`watched_or_owned`'s other parts) holds in the pass alone."""
    return INTERCEPTED.value or providing()


def providing() -> bool:
    """Whether a direct Qwix provider's interception is on in this thread (`qwix.quantize_model`, its
    interception manager, qwix/_src/interception.py, as `dew._cache.unintercepted` reads it): read by turning
    it off and on again, no rule queried, so none counted as matched (`get_unused_rules`). False where Qwix is
    not loaded (`dew._cache.qwix_module`, which waits for an import another thread began, rows 11804,
    21482)."""
    interception = qwix_module()
    if interception is None:
        return False
    interceptions = interception.interception_manager
    providers = interceptions.disable_interception()
    try:
        return bool(providers)
    finally:
        interceptions.enable_interception(providers)


def intercepting(module: nn.Module | None = None) -> bool:
    """Whether a Flax method interceptor installed (`nn.intercept_methods`, Flax's own stack) may intercept
    `module`'s own call, which a rule standing in for the call would bypass (a joined projection's, base
    review 760be77fe F1: an interceptor zeroing `v_proj`'s output, the joined layer returned it; a recomputed
    merge's): one not a watch of Dew's (node perturbation's, a caller's own), or a watch naming `module`
    (`inspection.watched_by`; row 11820: a watch of the MLPs leaves a merge to its own rules). Without a
    module, any interceptor installed."""
    from flax.linen import module as flax_module

    from dew.nn import inspection

    installed = list(flax_module._global_interceptor_stack)
    if module is None:
        return bool(installed)
    return any(inspection.watched_by(interceptor, module) for interceptor in installed)


@dataclasses.dataclass(frozen=True)
class RowsInterceptor:
    """A Flax method interceptor that tells what it makes of a Linear's call: `reads(layer, form)`, whether a
    read past the call may stand in for it, and the format the layer's rows then round to where they round to
    `form` around the call: the interceptor's own where rounding them is all it does there (`rounding_rows`),
    `form` where it leaves the call alone."""

    intercept: Callable
    reads: Callable[[nn.Module, str | None], tuple[bool, str | None]]

    def __call__(self, next_fun, args, kwargs, context):
        return self.intercept(next_fun, args, kwargs, context)


def _read_apart(layer: nn.Module) -> tuple[bool, str | None]:
    """Whether a read past `layer`'s call (`column_product`) stands in for it, and the format its rows round
    to there: its caller's scope's (`INPUT_ROWS`), or that of an interceptor that tells it
    (`RowsInterceptor`). Any other interceptor's call is its own (`intercepting`)."""
    from flax.linen import module as flax_module

    from dew.nn import inspection

    apart, form = True, INPUT_ROWS.value
    for interceptor in flax_module._global_interceptor_stack:
        if apart and inspection.watched_by(interceptor, layer):
            apart, form = (interceptor.reads(layer, form) if isinstance(interceptor, RowsInterceptor)
                           else (False, None))
    return apart, form


STORED_COLUMNS: list[Callable] = []
"""How a stored quantized kernel (a served tree's, no array) gives its columns in spans, registered by the
module that stores one (`dew.quantization.kernel_columns`, a list of each span's or None where a span cuts a
scale's tile): what `Dense._wrapped_columns` reads of a kernel that is no array, this layer's module importing
none above it."""

PRE_CALL_CAPTURES: set[Callable] = set()
"""The `capture_intermediates` filters that decide from a module's name and method alone, before its call
runs (`pre_call_capture`): `observed` asks them; any other filter may read what the call sets up (its
parameters), which Flax asks after it, so a module under one is observed (row 11820's review)."""


def pre_call_capture(keep: Callable) -> Callable:
    """`keep`, a `capture_intermediates` filter that reads a module's name and method alone, registered
    as one `observed` may ask before the call (`PRE_CALL_CAPTURES`)."""
    PRE_CALL_CAPTURES.add(keep)
    return keep


def _capture(module: nn.Module) -> tuple[Callable[[nn.Module, str], bool] | None, bool]:
    """The filter of a caller's capture of `module`'s outputs (`capture_intermediates`, its `intermediates`
    collection open), None for none, and whether it takes modules' calls alone: Flax's own filter, or one of
    Dew's that reads what a call sets up (`PRE_CALL_CAPTURES`)."""
    from flax.linen import module as flax_module

    captures = flax_module._context.capture_stack if module.is_mutable_collection('intermediates') else ()
    if not (keep := captures[-1] if captures else None):
        return None, False
    # Matched by identity: a caller's filter may be an unhashable callable (row 11876).
    method = keep.__func__ if isinstance(keep, types.MethodType) else keep
    return keep, (method is flax_module.capture_call_intermediates
                  or any(method is each for each in PRE_CALL_CAPTURES))


def captures_any_method(module: nn.Module) -> bool:
    """Whether a caller's capture (`capture_intermediates`, `module`'s `intermediates` collection open) may
    keep the output of a method other than a call: a filter of the caller's own, which may take a helper
    method returning no array (a layer's resolved kind, a submodule), where Flax's call filter and Dew's
    pre-call filters (`PRE_CALL_CAPTURES`) keep modules' calls."""
    keep, of_calls = _capture(module)
    return keep is not None and not of_calls


def uncached_flax_hooks(module: nn.Module) -> bool:
    """Whether active Flax interception (`nn.intercept_methods`), caller-owned capture filtering
    (`captures_any_method`), or a callable `mutable` filter prevents reusing cached trace-time
    shape/read probes (`CausalTransformer.residual_dtype`, `loop_gathering.read_dtypes`)."""
    return (intercepting() or captures_any_method(module)
            or (module.scope is not None and callable(module.scope.mutable)))


def observed(module: nn.Module) -> bool:
    """Whether a caller keeps `module`'s own calls' outputs as Flax captures a module's (its
    `intermediates` collection open and the capture's filter, `capture_intermediates`', taking its call;
    row 11820: a capture of the layers' states leaves a merge to its own rules), a filter that may read what
    the call sets up taking it (`PRE_CALL_CAPTURES`); a caller intercepting them is `intercepting`'s (a
    watch's, node perturbation's)."""
    keep, of_calls = _capture(module)
    return keep is not None and (not of_calls or bool(keep(module, "__call__")))


def intercepted() -> bool:
    """Whether a wrapper owns the layer's product, which reaches it as a `jax.lax.dot_general` call: a Dew
    interception scope (`dew.quantization`, `dew.lora`: `dew._cache.INTERCEPTED`), or a Qwix rule matching
    the op at this module under a direct `qwix.quantize_model` call (`qwix.pallas.get_current_rule`, Qwix's
    public query for code that runs its own kernels, which every active provider answers)."""
    return INTERCEPTED.value or _ruled()


class RuleRefused(ValueError):
    """A quantization rule matches a layer whose product multiplies a checkpoint's packed codes
    (`refuse_rule`)."""


def refuse_rule(what: str, op: str) -> None:
    """Refuse a quantization rule over the module calling (Qwix's, `_ruled`) that matches `op`, the product
    of JAX's that `what`'s stands for, where it multiplies a checkpoint's packed codes: a rule quantizes a
    kernel, which they are not, and the product would pass it by."""
    if _ruled(op):
        raise RuleRefused(f"{what}'s kernel is packed (a checkpoint's codes, served as they are), and a "
                          "quantization rule owns its product: load it without packed_weights")


def trained_rule(op: str) -> bool:
    """Whether a Qwix rule that quantizes training matches `op` at the module calling (`_ruled`), whose
    provider then forms the product and its derivative, its statistics of the rows among them."""
    if not QWIX:
        return False
    from qwix import QtRule

    return isinstance(weight_rule(op), QtRule)


def weight_rule(op: str):
    """Qwix's rule that quantizes weights matching `op` at the module calling (`_ruled`), whose provider then
    forms the product, None where none does: a training one's (`trained_rule`), or a serving one's, a
    mixture's grouped product (`ragged_dot`) among them from Qwix 0.1.8.post13 (row 21493)."""
    if not QWIX:
        return None
    from dew.nn.qwix_rules import qwix_rule

    rule = qwix_rule(op)
    return rule if rule is not None and rule.weight_qtype is not None else None


def _ruled(op: str = "dot_general") -> bool:
    """Whether a Qwix rule matches `op` at this module under a direct `qwix.quantize_model` call, read
    through the rule's fact where Qwix intercepts the products (`dew.nn.qwix_rules.qwix_rule`)."""
    if not QWIX:
        return False
    from dew.nn.qwix_rules import qwix_rule

    return qwix_rule(op) is not None


def _product(layer: nn.Dense | nn.DenseGeneral, inputs: Array, kernel: Array, dimensions,
             bias: Array | None = None, tensor_scale: Array | None = None,
             columns: Callable[[Array], Array] | None = None,
             widened: Callable[[Array, Array], jax.Array] | None = None,
             master: Array | None = None) -> jax.Array:
    """The layer's product of `inputs` and `kernel` over `dimensions`, plus `bias` where given, shaped to
    broadcast over it (`biased`). The product is its `dot_general_cls` (an interceptor's: a quantized
    product), as flax picks it, else its `dot_general`, or lax's at its stated precision (`accumulated`: the
    plain product, its fp32 sum taken in float64 on a CPU under Dew's tests). A plain product (lax's or
    `float32_dot_general`: its operands' dtype out, at the layer's precision) goes through the GEMM
    template's dense product where a launch takes it (`projections.dot_general`; XLA's program wherever the
    template declares XLA faster), which takes the bias inside its own rule, but where a wrapper owns the
    products (`intercepted`: Qwix quantizes them as it intercepts `dot_general`). A product with a policy of
    its own (a head's fp32 result: `fp32_result_dot_general`, `head_dot_general`) is the layer's own: the
    template reads no policy from a callable, and the bias is added past it. `tensor_scale`, the rows' under
    a delayed-scaling NVFP4 recipe that takes the product (`history_scale`), which the template's product
    hands its recipe (`projections.recipe_general`). `columns`, where given, takes the columns the product
    keeps of the whole `kernel` (`column_product`), the template's product placing the whole kernel first
    (`projections.dot_general`'s `columns`): a plain product's alone, refused under any other."""
    extents = projections.extents(inputs.shape, kernel.shape, dimensions)
    product = layer.dot_general if layer.dot_general is not None else _accumulated_dot_general
    if columns is not None and (layer.dot_general_cls is not None or intercepted()
                                or layer.dot_general not in (None, float32_dot_general)):
        raise ValueError(f"{layer.name}'s product is a wrapper's or its own, which no column selection "
                         "stands in for")
    if layer.dot_general_cls is not None:
        refuse_recipe("a quantizer's product class", *extents)
        product = layer.dot_general_cls()
    elif intercepted():
        refuse_recipe(WRAPPER_OWNER, *extents)
        if INPUT_ROWS.value is not None:
            from .coded_rows import rows_dot_general

            product = functools.partial(rows_dot_general, INPUT_ROWS.value, layer.dot_general)
    elif layer.dot_general in (None, float32_dot_general):
        return projections.dot_general(product, projections.kernel_path(layer), columns)(
            inputs, kernel, dimensions, precision=layer.precision, bias=bias, tensor_scale=tensor_scale,
            widened=widened, master=master)
    out = product(inputs, kernel, dimensions, precision=layer.precision)
    return out if bias is None else biased(out, bias)


def plain_product(path: tuple | None = None):
    """The product a plain `Dense` multiplies by (`_product` of a layer naming no product of its own):
    the GEMM template's where a launch takes it, else lax's with its fp32 sum taken in float64 on a CPU
    under Dew's tests, and lax's where a wrapper's scope takes the products past the template
    (`intercepted`). A product read apart from its layer, as a vocabulary head's table reads
    `project_out` (`Projection`), takes it, its kernel the parameter at `path` (`projections.kernel_path`),
    which a mesh splitting the rows places per shard (`projections.mapped_shards`)."""
    plain = _accumulated_dot_general
    return plain if intercepted() else projections.dot_general(plain, path)


def _accumulated_dot_general(lhs, rhs, dimension_numbers, precision=None, preferred_element_type=None,
                             **kwargs) -> jax.Array:
    """`jax.lax.dot_general` as stated, its fp32 sum taken in float64 on a CPU under Dew's tests
    (`accumulated`), landing where a contraction Explicit axes split on both operands lands its sum
    (`contracted_alike`) where the call states no placement of its own."""
    if kwargs.get("out_sharding") is None:
        lhs, rhs, placed = contracted_alike(lhs, rhs, dimension_numbers)
        kwargs = kwargs if placed is None else {**kwargs, "out_sharding": placed}
    return accumulated(functools.partial(jax.lax.dot_general, dimension_numbers=dimension_numbers,
                                         precision=precision, **kwargs),
                       lhs, rhs, preferred_element_type=preferred_element_type)


def _biased(layer: nn.Dense | nn.DenseGeneral, inputs: Array, kernel: Array, dimensions, bias: Array | None,
            shaped, stored: Array | None = None, *, taken: Callable | None = None,
            tensor_scale: Array | None = None, columns: Callable[[Array], Array] | None = None,
            master: Array | None = None):
    """The layer's product of `inputs` and `kernel` over `dimensions` as flax takes it, plus `bias`
    reshaped by `shaped` to broadcast over it (`biased`: added as flax adds it, its gradient summed at fp32,
    in float64 on a CPU under Dew's tests); where the layer computes in a 16-bit dtype and its bias is
    `stored` at fp32, the product and that bias rounded once (`_rounds_once`). `taken`, where given, takes the
    product, `taken(product)` of `product(inputs, kernel, master=None)`, as its caller forms it (a joined
    projection's kernels joined on each device's rows, `dew.nn.joined.joined_dense`, and their masters
    likewise; `kernel` then one of them, its dtype the product's), the bias added past it as here.
    `tensor_scale`, `_product`'s. `columns`, where given,
    takes the columns the product keeps of the whole `kernel` (`column_product`: `bias` and `stored` given as
    those columns already), the kernel's placement read whole (`_product`). A bias rounded once with the
    product is the projection's dispatch's (`widened`, `projections.dot_general`): its launch's epilogue's
    where a launch takes it, else added to XLA's fp32 sums (`_summed`). `master`, the kernel as stored that
    the run's recipe reads in `kernel`'s place (`_promoted_read`)."""
    take = taken or (lambda product: product(inputs, kernel))
    if bias is not None and _rounds_once(layer, inputs, kernel, bias, stored):
        stored = fetched(stored)

        def summed(inputs, kernel, master=master):
            return _summed(inputs, kernel, dimensions, layer.precision, tensor_scale, columns, master)

        if taken is None:
            # The projection's dispatch adds the fp32 bias in the launch's epilogue where a launch takes
            # it, to its fp32 accumulator, else to these fp32 sums, the sum rounded once either way.
            return _product(layer, inputs, kernel, dimensions, shaped(stored), tensor_scale, columns=columns,
                            widened=summed)
        return biased(take(summed), shaped(stored)).astype(inputs.dtype)
    if taken is None:
        return _product(layer, inputs, kernel, dimensions, None if bias is None else shaped(bias),
                        tensor_scale, columns=columns, master=master)
    product = taken(lambda inputs, kernel, master=None: _product(layer, inputs, kernel, dimensions,
                                                                 tensor_scale=tensor_scale, master=master))
    return product if bias is None else biased(product, shaped(bias))


def _summed(inputs: Array, kernel: Array, dimensions, precision, tensor_scale: Array | None = None,
            columns: Callable[[Array], Array] | None = None, master: Array | None = None) -> jax.Array:
    """A biased layer's product left unrounded in fp32, its bias added past it (`_biased`): the run's
    low-precision recipe's where it takes the projection (`projections.recipe_general`: its fp32 sums and its
    own gradients, its rows at `tensor_scale` under delayed scaling), else XLA's (`_widened`); with `columns`,
    of the columns it keeps of `kernel`, at the recipe's scales of the whole (`projections.kept_columns`);
    the recipe's of the layer's `master` in `kernel`'s place (`_promoted_read`), read at `kernel`'s dtype,
    nothing of `kernel` read where the recipe takes it."""
    if master is None:
        kernel, whole = projections.kept_columns(kernel, columns)
        read = kernel
    else:
        read, whole = projections.kept_columns(master, columns, kernel.dtype)
        kernel = kernel if columns is None else columns(kernel)
    recipe = projections.recipe_general(inputs, read, dimensions, jnp.float32, tensor_scale=tensor_scale,
                                        **whole)
    return recipe if recipe is not None else _widened(inputs, kernel, dimensions, precision)


def _rounds_once(layer: nn.Dense | nn.DenseGeneral, inputs: Array, kernel: Array, bias: Array,
                 stored: Array | None) -> bool:
    """Whether a biased layer rounds its product and bias once, as torch's addmm does: its operands
    16-bit, its bias stored at fp32 and promoted to their dtype (flax's promotion, whose sum it rounds
    in that dtype; a promotion that keeps the bias wider adds it as it gives, row 4870), and its product
    the plain one (no product of its own, no wrapper owning the products: `_product`)."""
    narrow = jnp.result_type(inputs, kernel)
    plain = layer.dot_general is None and layer.dot_general_cls is None and not intercepted()
    return (narrow in (jnp.bfloat16, jnp.float16) and bias.dtype == narrow and plain and stored is not None
            and stored.dtype == jnp.float32)


def _tied_decoded(matrix, inputs: Array, *dtype) -> jax.Array:
    """A packed kernel decoded, once its format admits it, for its one product with `inputs`
    (`launches.tied`), its copy living for that product alone; the launches imported where a packed kernel is
    read, so a model's import loads none."""
    from .kernels import launches

    return launches.tied(matrix.admitted(), inputs).decoded(*dtype)


def _widened_value(inputs: Array, kernel: Array, dimensions, precision) -> jax.Array:
    """`_widened`'s value: XLA's product summed in fp32 and left unrounded (`_accumulated_dot_general`)."""
    return _accumulated_dot_general(inputs, kernel, dimensions, precision=precision,
                                    preferred_element_type=jnp.float32)


def _sixteen_bit_widened(inputs: Array, kernel: Array, dimensions, precision) -> jax.Array:
    """`_widened`'s meaning: the product in the operands' dtype, widened, whose derivative is each operand's
    direction's product in that dtype, which reverse mode transposes into the operands' dtype's products of
    the cotangent rounded to it (exact: the cotangent of a 16-bit output), as the layer's 16-bit products'
    are."""
    return jax.lax.dot_general(inputs, kernel, dimensions, precision=precision).astype(jnp.float32)


# A biased 16-bit layer's product summed in fp32 for its fp32 bias (`_rounds_once`): XLA's program, which
# fuses the bias's add and the rounding into its GEMM where the bias is a parameter (gemm_fusion.cc's
# epilogue rule; NSDIAG-BIAS: no fp32 product written), its tangent the layer's 16-bit products'.
# Its reverse mode returns the inputs' cotangent only with the kernel's gradient formed.
_widened = bind(Statement("test_a_once_rounded_biased_layer_holds_every_order", meaning=_sixteen_bit_widened,
                          nondiff_argnums=(2, 3)),
                Realization(_widened_value, kind=KernelGlue(), schedule=with_tangents_formed))


def _reshaped(init, flat_shape):
    """`init` drawn at `flat_shape` and reshaped to the shape asked of it, a boxed draw (a partitioned
    initializer's) reshaped inside its box, whose names are the reshaped kernel's: the reshape maps over
    the draw's values, so no constraint the names would apply meets the flat draw."""
    def drawn(rng, shape, dtype=jnp.float32):
        flat = init(rng, tuple(int(size) for size in flat_shape(shape)), dtype)
        return jax.tree.map(lambda value: jnp.reshape(value, shape), flat)
    return drawn



NVFP4_HISTORY = 'nvfp4'
"""The collection of a delayed-scaling NVFP4 run's amax histories (`LowPrecision.delayed`, row
12721): each projection the run's recipe takes holds one (a `Dense`'s `'amax_history'`, an expert layer's
each projection's by its name), float32 `[amax_history]` (`[layers, amax_history]` in a scanned stack), its
rows' largest magnitudes of its last steps, newest first; zeros until a step records one (the scale of an
all-zero history is 1). The forward reads it alone; a training step rolls it once per committed update with
the step's recorded largest (`rolled`), no optimizer seeing it."""
NVFP4_AMAX = 'nvfp4_amax'
"""The sown collection of each such projection's rows' largest magnitude a call (`nvfp4_amax`,
a float32 scalar, one a layer in a scanned stack), named and placed as its history (`NVFP4_HISTORY`), which
a training step takes the largest of across its calls and microbatches and rolls in (`rolled`)."""


NVFP4_PENDING = 'nvfp4_pending'
"""The collection of the largest magnitudes a delayed-scaling NVFP4 run recorded in calls an optimizer that
holds updates back (`optax.MultiSteps`) took in but applied no update in, which the call that applies one
rolls in with its own (`rolled_waiting`, row 12994): each history's (`NVFP4_HISTORY`) mirror, float32 `[]`
(`[layers]` in a scanned stack), -1 where nothing waits (a magnitude is never below zero, and zero is one). A
run whose optimizer applies every update holds none."""


def pending_amax(histories: Mapping) -> dict:
    """An `NVFP4_PENDING` collection for `histories` with nothing waiting: each history's newest place, -1."""
    return {name: pending_amax(value) if isinstance(value, Mapping) else jnp.full_like(value[..., 0], -1.0)
            for name, value in histories.items()}


def rolled_waiting(histories: Mapping, pending: Mapping, amaxes: Mapping, applied: jax.Array,
                   taken: jax.Array) -> tuple[dict, dict]:
    """`histories` and their `NVFP4_PENDING` collection `pending` after a step under an optimizer that holds
    updates back: each history `amaxes` holds a largest for waits on the larger of it and what waited where
    the optimizer `taken` the step's input (a skipped input's records wait for no update); where the step
    `applied` an update, every history something waits for rolls it in, newest (`rolled`), a projection an
    earlier call ran and this one did not among them, and nothing waits after."""
    def at(name, history):
        if isinstance(history, Mapping):
            return rolled_waiting(history, pending[name], amaxes.get(name, {}), applied, taken)
        waiting = pending[name]
        if name in amaxes:
            recorded = jnp.reshape(jnp.asarray(amaxes[name], waiting.dtype), waiting.shape)
            waiting = jnp.where(taken, jnp.maximum(waiting, recorded), waiting)
        newest = jnp.reshape(waiting.astype(history.dtype), (*history.shape[:-1], 1))
        moved = jnp.concatenate([newest, history[..., :-1]], axis=-1)
        rolls = jnp.reshape(applied & (waiting >= 0), (*history.shape[:-1], 1))
        return jnp.where(rolls, moved, history), jnp.where(applied, jnp.full_like(waiting, -1.0), waiting)

    pairs = {name: at(name, value) for name, value in histories.items()}
    return {name: pair[0] for name, pair in pairs.items()}, {name: pair[1] for name, pair in pairs.items()}


def amax_history(layer: nn.Module, name: str, shape: tuple[int, ...]) -> nn.Variable | None:
    """`layer`'s amax history for its projection `name` by a `shape` (`[..., depth, width]`, a product's
    extents as matrices) matrix, held at its path as `name` (`NVFP4_HISTORY`), where the run trains in a
    delayed-scaling NVFP4 recipe that takes the projection in the role traced (`projections.recipe_takes`);
    None elsewhere (row 12721). Declared where `layer` declares its variables (its `setup` or a compact
    method); a delayed run whose variables hold none, initialized under another recipe, is refused."""
    recipe = delayed(shape)
    if recipe is None:
        return None
    if not (layer.has_variable(NVFP4_HISTORY, name) or layer.is_mutable_collection(NVFP4_HISTORY)):
        raise ValueError(f"{layer.name}'s run trains in delayed-scaling NVFP4, whose projections read their "
                         f"amax histories (the {NVFP4_HISTORY!r} collection), and its variables hold none: "
                         "initialize the model under the run's recipe")
    assert recipe.delayed is not None
    length = recipe.delayed.history
    return layer.variable(NVFP4_HISTORY, name, lambda: jnp.zeros((length,), jnp.float32))


def delayed(shape: tuple[int, ...]) -> LowPrecision | None:
    """The run's delayed-scaling NVFP4 recipe (`dew.nn.numerics.LowPrecision`) where it takes a projection by
    a `shape` (`[..., depth, width]`) matrix in the role traced (`projections.recipe_takes`), its rows
    quantized at its amax history's scale (`amax_history`); None elsewhere."""
    from dew.nn.numerics import recipe_role

    held = recipe_role()
    if held is None or held[0].delayed is None or not projections.recipe_takes(*shape[-2:]):
        return None
    return held[0]


@whole_first
def nvfp4_amax(x: jax.Array) -> jax.Array:
    """`x`'s largest finite magnitude in fp32 (0 for none: an empty `x`, or one all NaN or infinite), no
    gradient through it: the value a delayed-scaling NVFP4 run records in its amax history for the
    projection `x` is the rows of (row 12721), the max over devices its state's to take."""
    return jax.lax.stop_gradient(_finite_largest(jnp.abs(x.astype(jnp.float32))))


@whole_first
def delayed_tensor_scale(history: jax.Array) -> jax.Array:
    """The NVFP4 tensor scale of an amax `history` (its last steps' largest magnitudes): the scale of their
    largest finite one (`bits.nvfp4_tensor_scale`, 1 for none), as Transformer Engine's delayed scaling
    takes it (row 12721): an empty history, or a step's NaN or infinite record, leaves the scale the other
    steps' rather than infinite or reset to 1."""
    from dew.nn.kernels import bits

    return bits.nvfp4_tensor_scale(_finite_largest(jnp.asarray(history, jnp.float32)))


def _finite_largest(values: jax.Array) -> jax.Array:
    """The largest of `values`' finite entries and 0: an amax's reduction, defined on none."""
    return jnp.max(jnp.where(jnp.isfinite(values), values, jnp.float32(0)), initial=jnp.float32(0))


def history_scale(layer: nn.Module, name: str, shape: tuple[int, ...]) -> jax.Array | None:
    """The tensor scale `layer`'s projection `name` quantizes its rows at: its amax history's
    (`amax_history`, `delayed_tensor_scale`), None where it holds none. Its rows' largest
    magnitude the caller records (`recorded`)."""
    history = amax_history(layer, name, shape)
    return None if history is None else delayed_tensor_scale(history.value)


def recorded(layer: nn.Module, name: str, rows: Array) -> None:
    """`rows`' largest magnitude (`nvfp4_amax`) sown as `layer`'s projection `name`'s this call
    (`noted_amax`)."""
    noted_amax(layer, name, nvfp4_amax(rows))


def noted_amax(layer: nn.Module, name: str, amax: Array) -> None:
    """`amax`, the largest magnitude among the rows `layer`'s projection `name` quantized this call, sown as
    its (`NVFP4_AMAX`) where the call keeps it, from `layer`'s own call (no transformation's body): what its
    history rolls in (`rolled`)."""
    layer.sow(NVFP4_AMAX, name, amax)


def rolled(histories: Mapping, amaxes: Mapping) -> dict:
    """`histories` (an `NVFP4_HISTORY` collection) with each history `amaxes` holds a largest magnitude for
    (a tree mirroring them, each leaf the largest over its projection's calls and a step's microbatches, a
    float32 scalar, or one a layer `[layers]` for a scanned stack's `[layers, steps]` history) shifted by one
    along its steps, that largest newest, its oldest dropped; every other history as it was (a
    projection no call of the step ran). A training step's update of a delayed-scaling NVFP4 run's state,
    once per committed update (row 12721)."""
    def roll(history, amax):
        # A scanned stack's history `[layers, steps]` and its amax `[layers]`: each layer's rolled.
        newest = jnp.reshape(jnp.asarray(amax, history.dtype), (*history.shape[:-1], 1))
        return jnp.concatenate([newest, history[..., :-1]], axis=-1)

    def at(name, value):
        if isinstance(value, Mapping):
            return rolled(value, amaxes.get(name, {}))
        return roll(value, amaxes[name]) if name in amaxes else value

    return {name: at(name, value) for name, value in histories.items()}


def _promoted(layer: nn.Dense | nn.DenseGeneral, inputs: Array, kernel: Array, bias: Array | None):
    """The layer's operands through its `promote_dtype`, as flax promotes them, its kernel read in its
    narrower `dtype` through the step's copy where it holds one (`copies.read_narrow`), under flax's own
    promotion alone: a promotion of the layer's own sees the kernel as stored."""
    return _promoted_read(layer, inputs, kernel, bias)[:3]


def _promoted_read(layer: nn.Dense | nn.DenseGeneral, inputs: Array, kernel: Array, bias: Array | None
                   ) -> tuple[Array, Array, Array | None, Array | None]:
    """`_promoted`'s operands and the master the run's low-precision recipe reads in the promoted kernel's
    place (`projections.recipe_general`'s `rounded_to`): the kernel as stored where the promotion narrows it
    to the layer's dtype and the step holds no copy of it (`copies.copied`), rounded as the recipe's
    quantization reads it, no copy made, its gradient the master's dtype, as an expert bank's
    (`moe._recipe_joined`); None where the product reads the promoted kernel."""
    # DenseGeneral and joined projections pass their stored parameters
    # directly. A cast or slice must run on the compute device too.
    kernel, bias = fetched((kernel, bias))
    master = None
    if layer.dtype is not None and layer.promote_dtype is promote_dtype:
        narrow = read_narrow(layer, 'kernel', kernel, layer.dtype)
        if narrow is not kernel and copied(layer, 'kernel', kernel, layer.dtype) is None:
            master = kernel
        kernel = narrow
    inputs, kernel, bias = layer.promote_dtype(inputs, kernel, bias, dtype=layer.dtype)
    if inputs is None or kernel is None:
        raise ValueError("a dense layer's promotion must return its input and kernel")
    return inputs, kernel, bias, master


def _axes(axes: Iterable[int] | int, ndim: int | None = None) -> tuple[int, ...]:
    """`axes` as a tuple, as flax canonicalizes them, and with `ndim` given, a negative axis
    counted from the end and the whole sorted; an axis out of range stays out of range."""
    axes = tuple(axes) if isinstance(axes, Iterable) else (axes,)
    return axes if ndim is None else tuple(sorted(axis if axis >= 0 else ndim + axis for axis in axes))


class _LinearEnvelope(nn.Module):
    """A managed arithmetic call inside an owner's input/output policy, at the same parameter scope."""

    @nn.compact
    def __call__(self, inputs: Array) -> jax.Array:
        return self._envelope(self._linear, inputs)

    @nn.nowrap
    def _envelope(self, linear: Callable[[Array], jax.Array], inputs: Array) -> jax.Array:
        return linear(inputs)

    def _linear(self, inputs: Array) -> jax.Array:
        raise NotImplementedError


PACKED_OWNER = "a checkpoint's packed codes (`packed_weights`)"
"""What holds a packed Linear's product where the run's recipe would take it (`refuse_recipe`)."""

WRAPPER_OWNER = "a wrapper's product (an adapter's, a quantizer's)"
"""What holds an intercepted layer's product (`intercepted`) where the run's recipe would take it."""


class Dense(_LinearEnvelope, nn.Dense):
    """Flax's Dense, its bias added by `biased` (the module docstring). `kernel_axes` are its kernel's
    logical axes, `[inputs, features]`, which its module declares where it builds it, and its bias takes
    the features' (`declared`); None declares none."""

    kernel_axes: tuple[str | None, ...] | None = None

    def product_owned(self) -> bool:
        """Whether a wrapper owns this layer's product (`intercepted`), asked within its own scope, so a
        Qwix rule over its module path answers: what a parent joining it with others reads (`joined`)."""
        return intercepted()

    def read_columns(self, inputs: Array, spans: Sequence[tuple[int, int]],
                     form: str | None) -> jax.Array | None:
        """`column_product` within the layer's own scope, as its whole call runs, so what a wrapper makes of
        the layer is asked at its own path; `form`, what its input's rows round to (`_read_apart`). Its
        kernel is the matrix `packed_matrix` reads, noted as one where a storage inventory is taken."""
        _read_through(self, "kernel", "matrix")
        depth = jnp.shape(inputs)[-1]
        if (self.promote_dtype is not promote_dtype or self.dot_general not in (None, float32_dot_general)
                or self.dot_general_cls is not None):
            return None
        bias = fetched(nn.meta.unbox(self.get_variable("params", "bias"))) if self.use_bias else None
        if self.use_bias and not _held(bias, (self.features,)):
            return None
        if self.has_variable(QUANTIZATION, "kernel"):
            matrix = self.get_variable(QUANTIZATION, "kernel")
            if not isinstance(matrix, PACKED_FORMATS) or tuple(matrix.shape) != (depth, self.features):
                return None
            matrix = fetched(matrix)
            if form is not None:
                from .coded_rows import codes_take

                # Rows whose blocks are no steps of the codes multiply its values, as its whole call does.
                if not isinstance(matrix, Fp8Bank) or not codes_take(form, depth):
                    return None
                kept = None if bias is None else columns_of(bias, spans, -1)
                return self._over_codes(self._coded, inputs, matrix.columns(spans), form, kept)
            read = functools.partial(Dense._columns, spans=spans)
            if isinstance(matrix, (MxFp8Bank, Fp8Bank)):
                return self._over_values(read, inputs, matrix, bias, self.dtype or jnp.bfloat16)
            if isinstance(matrix, Bf16Window) and not _windowed(self, depth, bias):
                # A window multiplied as its kernel (`_windowed`), decoded, as its whole call decodes it.
                return self._over_values(read, inputs, matrix, bias)
            # The packed product of the columns' codes and scales (`columns`), each column's its own.
            kept = None if bias is None else columns_of(bias, spans, -1)
            return self._over_codes(self._packed, inputs, matrix.columns(spans), kept,
                                    sum(end - start for start, end in spans))
        if form is not None:
            return None
        return self._columns(inputs, nn.meta.unbox(self.get_variable("params", "kernel")), bias, spans)

    @nn.nowrap
    def _columns(self, inputs: Array, kernel, bias: Array | None,
                 spans: Sequence[tuple[int, int]]) -> jax.Array | None:
        """`read_columns`' product of `kernel`'s columns in `spans`: a wrapper's where one owns the layer's
        product (`intercepted`), else the layer's own."""
        if intercepted():
            return self._wrapped_columns(inputs, kernel, bias, spans)
        return self._own_columns(inputs, kernel, bias, spans)

    @nn.nowrap
    def _wrapped_columns(self, inputs: Array, kernel, bias: Array | None,
                         spans: Sequence[tuple[int, int]]) -> jax.Array | None:
        """`read_columns` of a layer whose product a wrapper owns (`intercepted`): each span's columns of its
        `kernel` (its parameter, a packed one's decode, or a stored quantized kernel with its scales, each
        column's own, `STORED_COLUMNS`) multiplied as its whole call multiplies it (`_biased`: the rule's
        product, or lax's accumulated one where none matches), its `bias`'s columns added, side by side. The
        run's recipe is asked of the whole layer, as its call asks it: refused where it takes the layer, and
        where it leaves it, it takes no columns of it, whatever their widths. None where a training rule
        owns the product (its kernel is its parameter, an array; a served one's is stored quantized), or a
        span cuts a scale's tile."""
        array = isinstance(kernel, (jax.Array, np.ndarray))
        if array and _ruled():
            return None
        refuse_recipe(WRAPPER_OWNER, jnp.shape(inputs)[-1], self.features)
        kernel = fetched(kernel)
        if array:
            parts = [kernel[..., start:end] for start, end in spans]
        else:
            # A served kernel stored quantized, its scales with its columns (`STORED_COLUMNS`).
            parts = STORED_COLUMNS[0](kernel, spans) if STORED_COLUMNS else None
        if parts is None:
            return None
        outputs = []
        with PROJECTION_ROLE(None):
            for part, (start, end) in zip(parts, spans, strict=True):
                stored = None if bias is None else bias[start:end]
                rows, kernel, added = _promoted(self, inputs, part, stored)
                dimensions = (((rows.ndim - 1,), (0,)), ((), ()))
                outputs.append(_biased(self, rows, kernel, dimensions, added, lambda bias: bias, stored))
        return outputs[0] if len(outputs) == 1 else jnp.concatenate(outputs, axis=-1)

    @nn.nowrap
    def _own_columns(self, inputs: Array, kernel, bias: Array | None,
                     spans: Sequence[tuple[int, int]]) -> jax.Array | None:
        """`read_columns` of a layer whose product is its own: the launch's, or the run's recipe's where it
        takes the columns as it takes the whole (`projections.recipe_keeps`), its operands promoted whole,
        its kernel placed and scaled as its whole product's (`projections.dot_general`'s `columns`) and
        read as its master where the whole product reads it (`_promoted_read`)."""
        depth = jnp.shape(inputs)[-1]
        if (not _held(kernel, (depth, self.features))
                or not projections.recipe_keeps(depth, self.features, spans)):
            return None

        def columns(leaf: Array) -> Array:
            return columns_of(leaf, spans, -1)

        stored = None if bias is None else columns(bias)
        inputs, kernel, bias, master = _promoted_read(self, inputs, kernel, bias)
        dimensions = (((inputs.ndim - 1,), (0,)), ((), ()))
        kept = None if bias is None else columns(bias)
        # Under a delayed-scaling NVFP4 recipe, its rows at its history's scale, this call's amax recorded
        # (read where the layer holds it, as this method declares none; else its whole call refuses).
        scale = None
        if delayed(kernel.shape) is not None:
            if not self.has_variable(NVFP4_HISTORY, 'amax_history'):
                return None
            scale = delayed_tensor_scale(self.get_variable(NVFP4_HISTORY, 'amax_history'))
            recorded(self, 'amax_history', inputs)
        return _biased(self, inputs, kernel, dimensions, kept, lambda bias: bias, stored, tensor_scale=scale,
                       columns=columns, master=master)

    def _linear(self, inputs: Array) -> jax.Array:
        width = jnp.shape(inputs)[-1]
        axes = self.kernel_axes
        kernel = packed_matrix(self, 'kernel', lambda: stored_param(
            self, 'kernel', declared(self.kernel_init, axes), (width, self.features), self.param_dtype))
        bias = (stored_param(self, 'bias', declared(self.bias_init, None if axes is None else axes[-1:]),
                             (self.features,), self.param_dtype) if self.use_bias else None)
        if isinstance(kernel, PACKED_FORMATS) and tuple(kernel.shape) != (width, self.features):
            # Checked before any route reads it: a window decoded for the run's recipe takes its own shape.
            raise ValueError(f"{self.name}'s packed kernel is {list(kernel.shape)}, its layer "
                             f"[{width}, {self.features}]")
        if isinstance(kernel, Bf16Window) and not _windowed(self, width, bias):
            # A window's weights are its kernel's bits again: a layer whose product is not the window's
            # multiplies them as its kernel, promoted as any (its dtype not bfloat16, its own
            # `dot_general`'s: a float32 result, the run's recipe's, its bias stored fp32), once the format
            # admits its window (`Bf16Window.admitted`, as every reader of it asks), decoded for this product
            # alone (`_over_values`), as every decoded matrix is (`declared.held_values`).
            return self._over_values(Dense._multiplied, inputs, kernel, bias)
        if INPUT_ROWS.value is not None and isinstance(kernel, Fp8Bank):
            # A release's codes own the layer's product whichever arithmetic forms its sums, a rule or the
            # run's recipe over it refused first (row 21635): a launch over the codes where the layer's
            # product states no sums of its own (`plainly_summed`) and the rows' blocks are the codes' steps
            # (`coded_rows.codes_take`); else the codes decoded in its dtype for that product, a product of
            # FP8 rows taking a matrix (`coded_rows.rows_dot_general`), which may make anything of its sums,
            # run as the codes' owner's.
            from .coded_rows import codes_take

            if plainly_summed(self.dot_general) and codes_take(INPUT_ROWS.value, width):
                return self._over_codes(self._coded, inputs, kernel, INPUT_ROWS.value, fetched(bias))
            return self._over_codes(functools.partial(self._over_values, Dense._multiplied), inputs, kernel,
                                    bias, self.dtype or jnp.bfloat16)
        rounds = INPUT_ROWS.value is not None and isinstance(kernel, WORD_PACKED_FORMATS)
        if rounds or isinstance(kernel, (MxFp8Bank, Fp8Bank)):
            return self._over_values(Dense._multiplied, inputs, kernel, bias, self.dtype or jnp.bfloat16)
        if isinstance(kernel, WORD_PACKED_FORMATS):
            return self._over_codes(self._packed, inputs, kernel, fetched(bias))
        return self._multiplied(inputs, kernel, bias)

    @nn.nowrap
    def _over_values[Out](self, product: Callable[..., Out], inputs: Array, matrix, bias: Array | None,
                          *dtype) -> Out:
        """The layer's own `product(layer, inputs, kernel, bias)` (`_multiplied`, or `_columns` of some of its
        columns) of a packed kernel `matrix` decoded (in `dtype`, its own where none) for that product alone
        (`_tied_decoded`), inside it and again inside its derivative (`nn.checkpoint`, as
        `declared.held_values` holds a `gemm`'s): its derivative holds the matrix as it is packed, never its
        values, which a scanned run training adapters over a frozen packed layer stacked every layer's of
        (row 21651). Run forward alone, its own program."""
        def made(layer: Dense, inputs: Array, matrix, bias: Array | None) -> Out:
            return product(layer, inputs, _tied_decoded(matrix, inputs, *dtype), bias)

        return nn.checkpoint(made)(self, inputs, matrix, bias)

    @nn.nowrap
    def _multiplied(self, inputs: Array, kernel, bias: Array | None) -> jax.Array:
        """The layer's own product of its `kernel` (its parameter, or a packed one decoded) and its `bias`,
        promoted as flax promotes them, a delayed-scaling NVFP4 recipe's rows at its history's scale."""
        stored = bias
        inputs, kernel, bias, master = _promoted_read(self, inputs, kernel, bias)
        dimensions = (((inputs.ndim - 1,), (0,)), ((), ()))
        # Under a delayed-scaling NVFP4 recipe that takes the product, its rows' scale its amax history's.
        scale = history_scale(self, 'amax_history', kernel.shape)
        if scale is not None:
            recorded(self, 'amax_history', inputs)
        return _biased(self, inputs, kernel, dimensions, bias, lambda bias: bias, stored, tensor_scale=scale,
                       master=master)

    @nn.nowrap
    def _over_codes(self, product: Callable[..., jax.Array], inputs: Array, *operands) -> jax.Array:
        """`product(inputs, *operands)`, the layer's over its packed kernel's own codes (`_coded`, `_packed`)
        or some columns of them, refused where another would own it, asked of its whole extents: a
        quantization rule over it (`refuse_rule`) and the run's recipe (`refuse_recipe`). No rule's then, its
        operations are none for a provider over other layers to take (`unintercepted`): Qwix's own
        `ragged_dot` takes no output sharding, which a launch's meaning states. A packed kernel its layer
        decodes is multiplied as any kernel, by its owner's product."""
        refuse_rule(str(self.name), "dot_general")
        refuse_recipe(PACKED_OWNER, jnp.shape(inputs)[-1], self.features)
        return unintercepted(product)(inputs, *operands)

    @nn.nowrap
    def _coded(self, inputs: Array, matrix: Fp8Bank, form: str, bias: Array | None) -> jax.Array:
        """The layer over an FP8 release's own codes, its input's rows rounded to `form` as the release
        declares (`coded_rows.fp8_linear_product`), rounded as the layer's product rounds (`sums_of`), at the
        precision it declares, its `dot_general`'s policy's where it states one (row 21634), its bias added to
        the rounded product, as vLLM adds it."""
        from .coded_rows import fp8_linear_product, sums_of

        rows = jnp.asarray(inputs, self.dtype or jnp.bfloat16)
        sums = sums_of(self.dot_general, form, rows.dtype, self.precision)
        out = fp8_linear_product(rows, form, matrix, self.kernel_axes, out_dtype=sums.rounded_to,
                                 precision=sums.precision)
        out = sums.settled(out)
        return out if bias is None else biased(out, jnp.asarray(bias, out.dtype))

    @nn.nowrap
    def _packed(self, inputs: Array, matrix: NvFp4 | TernaryWeights | Bf16Window,
                bias: Array | None, features: int | None = None) -> jax.Array:
        """The layer over its packed kernel (`packed_matrix`, a checkpoint's weight served as its codes):
        an NVFP4 matrix's product (`gemm.nvfp4_product`, row 8550: the inputs rounded to bfloat16, each code
        times its block's scale exact, the sums in fp32 and the matrix's tensor scale after) or a BitNet
        b1.58 ternary matrix's (`gemm.ternary_weight_product`, row 1464: the inputs quantized a token at a
        time to int8, each {-1, 0, 1} code's product exact, the scales after) or a lossless bfloat16
        window's (`gemm.window_product`, row 5387: the inputs rounded to bfloat16 times its weights, each
        decoded exactly, in the template's stages where it runs), its fp32 sum plus its bias
        rounded once to the layer's dtype. Frozen, as the codes are a checkpoint's. A source's stored input
        scale at the site (a W4A4 NVFP4 weight's, row 11674) quantizes and dequantizes its input before the
        layer's call (`quantization.InputQuantization`), so the rows this product reads are those, in
        bfloat16 as a W4A4 load serves them (`Pretrained.load`).
        `features`, the width of `matrix` and `bias` where they are columns of the layer's (`column_product`),
        else its own."""
        from dew.nn.kernels.gemm import nvfp4_product, ternary_weight_product, window_product

        width = jnp.shape(inputs)[-1]
        dtype = self.dtype if self.dtype is not None else jnp.result_type(inputs)
        # The rows counted, not inferred: a packed matrix of no depth takes inputs of no width.
        rows = jnp.reshape(inputs, (math.prod(jnp.shape(inputs)[:-1]), width))
        if isinstance(matrix, Bf16Window):
            summed = window_product(rows, matrix, out_dtype=jnp.float32, precision=self.precision)
        elif isinstance(matrix, TernaryWeights):
            # Frozen, its scale too: the product differentiates in its scale (`ternary_weight_product`).
            frozen = dataclasses.replace(matrix, scale=jax.lax.stop_gradient(matrix.scale))
            summed = ternary_weight_product(rows, frozen, out_dtype=jnp.float32, precision=self.precision)
        elif isinstance(matrix, NvFp4):
            summed = nvfp4_product(rows, matrix, out_dtype=jnp.float32, precision=self.precision)
        else:
            raise TypeError(f"{self.name} received unsupported packed format {type(matrix).__name__}")
        if bias is not None and isinstance(matrix, Bf16Window):
            # A window's product as the layer's own (`_windowed`, whose bias is stored narrow): added to the
            # product rounded to the layer's dtype, as `_biased` adds it.
            out = biased(summed.astype(dtype), jnp.asarray(bias, dtype))
            return jnp.reshape(out, (*jnp.shape(inputs)[:-1], features or self.features))
        if bias is not None:
            summed = summed + jnp.asarray(bias, jnp.float32)
        return jnp.reshape(summed.astype(dtype), (*jnp.shape(inputs)[:-1], features or self.features))


def column_product(layer: nn.Module, inputs: Array, spans: Sequence[tuple[int, int]]) -> jax.Array | None:
    """`layer`'s output columns in `spans` (`[start, end)` each, side by side) of `inputs`, by its own
    arithmetic over those columns of its kernel and bias alone, where that is those columns of its whole call:
    a plain `Dense` (`_plain_dense`) promoting by flax's own `promote_dtype` on its default product, its bias
    the parameter it declares, held where it takes one, and its kernel its parameter, or a packed matrix over
    it (`packed_matrix`: its columns' codes and scales, `columns`, multiplied by its own product,
    `Dense._packed`; a window the layer decodes, its decode's), no interceptor or capture of a caller's
    watching its call (`intercepting`, `observed`: its call is the watcher's), a low-precision recipe taking
    the columns as it takes the whole (`projections.recipe_keeps`: each span on its blocks, an NVFP4 weight's
    tensor scale the whole kernel's), and inputs to multiply, all of it asked and run in the layer's own scope
    (`Dense.read_columns`). Where a quantization owns its product (`intercepted`) its columns are its kernel's
    columns multiplied so (`_wrapped_columns`: a served quantized kernel's with its stored scales), but where
    a training rule owns it (Qwix finds a quantized-training rule's weight by its parameter's identity, which
    no column of it is, and a backward quantization scales its transposed kernel across every column). Its
    operands are promoted whole, its kernel placed as its whole product places it (`projections.dot_general`'s
    `columns`), its product the recipe's or the template's over the columns, a delayed recipe's rows at the
    layer's history's scale, this call's amax recorded once (`history_scale`, `recorded`), as its whole call
    records it. A layer whose source rounds its rows (`_read_apart`) rounds them so here too, over an FP8
    bank's columns (`Dense._coded`). None elsewhere: its caller then takes its whole call (row 15047). What a
    packed group's member reads of its own input (`dew.nn.joined.members_apart`)."""
    if type(layer) is not Dense or jnp.size(inputs) == 0 or observed(layer):
        return None
    apart, form = _read_apart(layer)
    return layer.read_columns(inputs, spans, form) if apart else None


def _held(leaf: jax.Array | np.ndarray | None, shape: tuple[int, ...]) -> bool:
    """Whether `leaf` is an array of `shape`, as a layer's call holds its parameters (`column_product`)."""
    return isinstance(leaf, (jax.Array, np.ndarray)) and tuple(leaf.shape) == shape


def _windowed(layer: nn.Dense, width: int, bias: Array | None) -> bool:
    """Whether `layer`'s product over a `width`-deep bfloat16 window is the window's (`gemm.window_product`):
    its dtype bfloat16 under flax's own promotion (`promote_dtype`), which rounds inputs, kernel and bias
    there; its product Dense's own, no `dot_general` or `dot_general_cls` of its own, at a precision the
    window's product takes (`window.window_takes`, as `gemm`'s call of a window asks it: its own arithmetic,
    or a declared one its selector resolves before any decode, a launch named for it refusing it, row
    21625); no low-precision recipe of the run's taking it in its role (`projections.recipe_takes`, which a
    delayed-scaling one's amax history follows: the recipe's product and its history's, row 13699); and its
    `bias` not stored fp32, which Dense adds to its product summed in fp32 under the tangent its 16-bit
    products declare (`_widened`, row 13701)."""
    from .kernels._gemm.window import window_takes

    return (layer.dtype is not None and jnp.dtype(layer.dtype) == jnp.bfloat16
            and layer.promote_dtype is promote_dtype and layer.dot_general is None
            and layer.dot_general_cls is None
            and window_takes(jnp.bfloat16, layer.precision, jnp.bfloat16)
            and not projections.recipe_takes(width, layer.features)
            and not (bias is not None and jnp.dtype(bias.dtype) == jnp.float32))


def _members(init, batched: int, flat_shape):
    """`init` drawn for each member of a kernel's `batched` leading batch axes alone, at `flat_shape`
    of the rest, and stacked: each member's own fan-in, its inputs', where flax draws the whole kernel
    at `[batch * inputs, features]` and a variance-scaling initializer counts the batch members as
    inputs (DeepSeek V4's grouped `o_a_proj`, eight groups, would start sqrt(8) narrower than one
    group's lecun init). A boxed draw (a partitioned initializer's) is reshaped inside its box, as
    `_reshaped` reshapes it."""
    def drawn(rng, shape, dtype=jnp.float32):
        member = tuple(int(size) for size in flat_shape(shape[batched:]))
        keys = jax.random.split(rng, int(np.prod(shape[:batched])))
        stacked = jax.vmap(lambda key: init(key, member, dtype))(keys)
        return jax.tree.map(lambda value: jnp.reshape(value, shape), stacked)
    return drawn


class DenseGeneral(_LinearEnvelope, nn.DenseGeneral):
    """Flax's DenseGeneral, its bias added by `biased` (the module docstring), and a batched kernel
    drawn a batch member at a time (`_members`). `kernel_axes` are its kernel's logical axes, `[batch
    dims, contracted, features]`, and its bias takes the batch dims' and the features' (`declared`);
    None declares none."""

    kernel_axes: tuple[str | None, ...] | None = None

    def _linear(self, inputs: Array) -> jax.Array:
        features, batch_dims = _axes(self.features), _axes(self.batch_dims)
        if batch_dims and set(batch_dims) != set(range(max(batch_dims) + 1)):
            raise ValueError(f'batch_dims {batch_dims} must be consecutive leading dimensions '
                             'starting from 0.')
        axis, batch_dims = _contractions(self, inputs.ndim)
        batched = len(batch_dims)
        batch_shape = tuple(inputs.shape[dim] for dim in batch_dims)

        def flat(shape):
            """`shape` as `[inputs, features]`, the contracted axes and the features each flattened."""
            return np.prod(shape[:len(shape) - len(features)]), np.prod(shape[-len(features):])

        axes = self.kernel_axes
        init = declared(self.kernel_init, axes)
        drawn = _members(init, batched, flat) if batched else _reshaped(init, flat)
        shape = batch_shape + tuple(inputs.shape[dim] for dim in axis) + features
        kernel = stored_param(self, 'kernel', drawn, shape, self.param_dtype)
        bias_axes = None if axes is None else (*axes[:batched], *axes[len(axes) - len(features):])
        bias = stored_param(
            self, 'bias', _reshaped(declared(self.bias_init, bias_axes),
                              lambda shape: (np.prod(shape[:batched]) * np.prod(shape[-len(features):]),)),
            batch_shape + features, self.param_dtype) if self.use_bias else None
        stored = bias
        inputs, kernel, bias, master = _promoted_read(self, inputs, kernel, bias)
        contracted = tuple(range(batched, batched + len(axis)))
        # The product is [batch dims, kept dims, features]; the bias broadcasts over the kept dims.
        kept = tuple(inputs.shape[dim] if dim in batch_dims else 1
                     for dim in range(inputs.ndim) if dim not in axis)
        dimensions = ((axis, contracted), (batch_dims, tuple(range(batched))))
        # Under a delayed-scaling NVFP4 recipe that takes the product (its depth by width as matrices), its
        # rows' scale its amax history's.
        extents = projections.extents(inputs.shape, kernel.shape, dimensions)
        scale = history_scale(self, 'amax_history', extents)
        if scale is not None:
            recorded(self, 'amax_history', inputs)
        return _biased(self, inputs, kernel, dimensions, bias,
                       lambda bias: jnp.reshape(bias, kept + features), stored, tensor_scale=scale,
                       master=master)


def _contractions(module: nn.Dense | nn.DenseGeneral, ndim: int
                   ) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Normalized input contraction and batch axes, shared with adapters and input quantization."""
    if isinstance(module, nn.DenseGeneral):
        return _axes(module.axis, ndim), _axes(module.batch_dims, ndim)
    return (ndim - 1,), ()


@contextlib.contextmanager
def rounding_rows(layer: nn.Dense | nn.DenseGeneral, form: str) -> Iterator[None]:
    """Within the block the Linear `layer` multiplies its input's rows rounded to `form`
    (`coded_rows.rows_dot_general`). Dew's read the format where they take their product (`_product`); flax's
    take theirs from their `dot_general`, which holds it for the call, so flax's own arithmetic runs and
    every other interceptor sees the call. A quantizer's product class beside it is two roundings of one
    product, which no source states an order for, and is refused."""
    from .coded_rows import rows_dot_general

    if layer.dot_general_cls is not None:
        raise ValueError(f"{layer.name} multiplies by a quantizer's product class, and its source rounds its "
                         f"input rows to {form!r}: one of the two owns the product")
    with INPUT_ROWS(form):
        if isinstance(layer, (Dense, DenseGeneral)):
            yield
            return
        held = layer.dot_general
        object.__setattr__(layer, "dot_general", functools.partial(rows_dot_general, form, held))
        try:
            yield
        finally:
            object.__setattr__(layer, "dot_general", held)


def _plain_dense(module: nn.Module) -> bool:
    """A bare Dense call, with no subclass envelope for a joined projection to bypass."""
    return type(module) is Dense


def _linear_site(context: InterceptorContext, target: str) -> bool:
    """Whether this targeted call is the managed linear arithmetic, rather than its envelope.

    Flax exposes the original method publicly. Its partial binding and decorators are inspected,
    never called here: execution through next_fun must retain every other interceptor.
    """
    module = context.module
    original = context.orig_method
    while isinstance(original, functools.partial):
        original = original.func
    original = inspect.unwrap(original)
    if isinstance(module, (Dense, DenseGeneral)):
        owner = DenseGeneral if isinstance(module, DenseGeneral) else Dense
        arithmetic = context.method_name == "_linear"
        expected = owner._linear if arithmetic else owner.__call__
        if original is not inspect.unwrap(expected):
            raise TypeError(f"{target} overrides its linear {context.method_name}; put input/output policy "
                            "in _envelope so adapters and quantizers can reach its arithmetic")
        return arithmetic
    if isinstance(module, (nn.Dense, nn.DenseGeneral)):
        owner = nn.DenseGeneral if isinstance(module, nn.DenseGeneral) else nn.Dense
        if context.method_name == "__call__" and original is inspect.unwrap(owner.__call__):
            return True
    raise TypeError(f"{target} does not execute a supported Dense or DenseGeneral arithmetic call")
