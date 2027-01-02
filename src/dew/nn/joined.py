"""Projections of one input run as one GEMM.

A layer's projections that read one input stay separate parameters, as its
checkpoints store them. Where the join's requirements hold (`JOINS`), a call
stacks their kernels and runs one
product: one wide GEMM fills the device where narrower ones over the same
rows do not, and reads the input once. Stacking copies the kernels once a
call and their gradients unstack the same way, small beside the activations
alone where the kernels are (a gated delta net's b and a gates).

A layer's query, key and value, and a gated MLP's gate and up, run side by
side (`beside_dense`): one launch over their columns, each kernel read where
it lies and each its own output, and their input gradient chained in one
accumulator (`gemm.gemm`'s `beside`), where a launch takes that product
(`side_by_side`, `BESIDES`): no kernel stacked, no gradient unstacked, no
input gradients summed apart.

A caller that reads a projection's own call (any Flax method interceptor: a
watch, node perturbation; Flax's captured intermediates) keeps it apart, as a
wrapper that intercepts it does.
"""

import contextlib
import dataclasses
import functools
import itertools
import math
from collections.abc import Callable, Sequence
from typing import TypeGuard

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.core import meta
from flax.linen.dtypes import promote_dtype
from flax.typing import PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.mesh import logical_spec
from dew.nn.dense import (
    Dense,
    _biased,
    _plain_dense,
    _promoted_read,
    _rounds_once,
    column_product,
    held_matrix,
    intercepting,
    observed,
)
from dew.nn.host_memory import fetched
from dew.nn.kernels.hooks import NO_HOOK
from dew.nn.precision import biased, float32_dot_general, rms_weighted, rounded_to, widened
from dew.nn.protocols import ProjectionGroup

from .kernels import gemm, generation
from .kernels.generation import INHERENT, Choice
from .kernels.projections import (
    _bias_added,
    bias_epilogue,
    device_rows,
    held_whole,
    joined_columns,
    kernel_path,
    mapped_shards,
    planned_squares,
    recipe_joins,
    recipe_takes,
    shard_placement,
)
from .kernels.selection import Kernel, KernelRefused, Op, Refusal, Requirement, forced, select, selected
from .kernels.split_rows import split_map
from .sharding import explicit_placement, launched_whole, placed_layout, spec_partitions, stored_path


@dataclasses.dataclass(frozen=True)
class Projections:
    """A layer's projections as a selector that stands in for their own calls reads them (the join's, the
    fused gated MLP's, `dew.nn.gated_mlp`): whether each is a plain Dense (`dense`) on the default product
    (`dot_general`), whether a wrapper intercepts their own calls (`intercepted`), whether each holds
    its kernel and bias as its own call declares them (`held`, `_held`), whether the run's low-precision
    recipe takes any one's product apart or their joined product (`recipe`), and whether one recipe product
    of them would quantize them otherwise than apart (`recipe_apart`; both `projections.recipe_joins`),
    and whether a caller reads any one's own call (`observed`, `dense.observed`); `leaves` the held leaves,
    the one read of them a join's operands are prepared from (`prepared`), None where any is not held."""

    dense: bool
    dot_general: bool
    intercepted: bool
    held: bool
    recipe: bool
    observed: bool
    recipe_apart: bool = False
    leaves: "Leaves | None" = dataclasses.field(default=None, compare=False)


@dataclasses.dataclass(frozen=True)
class Leaves:
    """Projections' leaves as their own calls declare them (`_leaves`), unboxed: each one's kernel `[depth,
    features]` and its bias as stored (None where it takes none), beside the plain Dense holding them
    (`layers`), whose call they stand in for."""

    kernels: tuple[jax.Array, ...]
    stored: tuple[jax.Array | None, ...]
    layers: tuple[Dense, ...]

    def promotions(self, x):
        """Shapes and dtypes a projection's own promotion gives its operands, without reading them."""
        def promote(rows, matrices, biases):
            return tuple(layer.promote_dtype(rows, matrix, bias, dtype=layer.dtype)
                         for layer, matrix, bias in zip(self.layers, matrices, biases, strict=True))

        return jax.eval_shape(promote, x, self.kernels, self.stored)

    def operands(self) -> tuple[tuple[jax.Array, ...], tuple[jax.Array | None, ...]]:
        """Fetch selected parameters before any cast or join. Resident kernels keep
        their identity so that a step's existing narrow copies still apply."""
        return fetched((self.kernels, self.stored))


def plain_denses(projections: Sequence[nn.Module]) -> TypeGuard[Sequence[Dense]]:
    """Whether every one of `projections` is a plain Dense (`dense._plain_dense`)."""
    return all(_plain_dense(projection) for projection in projections)


def projections_of(projections: Sequence[nn.Module], depth: int | None = None) -> Projections:
    """The `Projections` of `projections`: whether a wrapper owns their products each asks within its own
    scope (`Dense.product_owned`), a rule over its module path matching it there, or any Flax method
    interceptor is installed (`dense.intercepting`). Of projections not every
    one a plain Dense nothing more is read (a module that is no projection, a Dropout, has none of a
    Dense's fields): none stands in for them."""
    if not plain_denses(projections):
        return Projections(dense=False, dot_general=False, intercepted=False, held=False, recipe=False,
                           observed=False)
    leaves = _leaves(projections, depth)
    joins = None if leaves is None else recipe_joins([kernel.shape for kernel in leaves.kernels])
    return Projections(
        dense=True,
        dot_general=all(projection.dot_general in (None, float32_dot_general)
                        and projection.dot_general_cls is None for projection in projections),
        intercepted=any(intercepting(projection) or projection.product_owned() for projection in projections),
        held=leaves is not None, recipe=joins is not None, recipe_apart=joins is False,
        observed=any(observed(projection) for projection in projections),
        leaves=leaves)


def _leaves(projections: Sequence[Dense], depth: int | None) -> Leaves | None:
    """`projections`' leaves (`Leaves`) where each holds its kernel, and its bias where it takes one, of the
    shapes its own call declares them (`Dense._linear`'s params: `[depth, features]`, `depth` its input's
    width where given, and `[features]`), else None: its own call reports the tree's error, which a read of
    its leaves would pass by (a missing bias left out, a one-wide one broadcast), and its own call reads a
    kernel its storage holds packed (`held_matrix`: a frozen storage's window)."""
    kernels, stored = [], []
    for projection in projections:
        kernel = held_matrix(projection, 'kernel')
        bias = projection.get_variable('params', 'bias') if projection.use_bias else None
        if kernel is None or (projection.use_bias and bias is None):
            return None
        kernel, bias = meta.unbox(kernel), None if bias is None else meta.unbox(bias)
        width = projection.features
        if not (kernel.ndim == 2 and kernel.shape[1] == width and depth in (None, kernel.shape[0])
                and (bias is None or bias.shape == (width,))):
            return None
        kernels.append(kernel)
        stored.append(bias)
    return Leaves(tuple(kernels), tuple(stored), tuple(projections))


def projection_requirements[C](of: Callable[[C], Projections], stands_in: str, *,
                               quantizes: bool = False) -> tuple[Requirement[C], ...]:
    """What a kernel that `stands_in` for projections' own calls needs of them (`of(case)`'s
    `Projections`): each a handoff, so a call outside them runs its projections apart even where the kernel
    is chosen, as a wrapped model's projections keep their own calls (`selection.Requirement`). One that
    `quantizes` as their own calls do (a product through a Dense's own dispatch, the run's recipe's) needs
    one recipe product of them to quantize them as apart (`Projections.recipe_apart`), any other no recipe
    of them."""
    return (
        Requirement('dense', lambda case: of(case).dense,
                    f"a projection is not a plain Dense, whose call {stands_in} reproduces", row=INHERENT,
                    kind='handoff'),
        Requirement('dot_general', lambda case: of(case).dot_general,
                    f"a projection takes a dot_general other than {stands_in}'s (`float32_dot_general`)",
                    row=INHERENT, kind='handoff'),
        Requirement('intercepted', lambda case: not of(case).intercepted,
                    "the model computes under a wrapper (an adapter, a quantization) that intercepts each "
                    "projection's own call", row=INHERENT, kind='handoff'),
        Requirement('kernel', lambda case: of(case).held,
                    "a projection holds no kernel or bias of the width its own call declares, whose error "
                    "its own call reports, or its storage holds its kernel packed, which its own call reads",
                    row=INHERENT, kind='handoff'),
        Requirement('observed', lambda case: not of(case).observed,
                    f"a caller reads a projection's own output as Flax captures it "
                    f"(`capture_intermediates`), which {stands_in} does not make", row=INHERENT,
                    kind='handoff'),
        (Requirement('recipe', lambda case: not of(case).recipe_apart,
                     "the run's low-precision recipe takes some of the projections' products and not others, "
                     "or scales each one's rows by its own amax history (delayed-scaling NVFP4), which one "
                     "product of them does not quantize as apart (`projections.recipe_joins`)",
                     row=INHERENT, kind='handoff') if quantizes else
         Requirement('recipe', lambda case: not of(case).recipe,
                     f"the run's low-precision recipe takes the projections' products (`projections."
                     f"recipe_projection`), each quantized as its own, which {stands_in} does not",
                     row=INHERENT, kind='handoff')),
    )


@dataclasses.dataclass(frozen=True)
class JoinCase:
    """The projections of one input as the join's selector reads them (`joins`): their `Projections`,
    whether they agree in width, bias, dtype, precision, promotion and product (`uniform`: the join takes the
    first's product for all), whether their product is float32 or wider (`wide`, as the first's call
    promotes its input and kernel, `dense._promoted`), and whether their calls take the input as it is
    (`kept`: no cast narrows it, `BesideCase.kept`'s rule)."""

    projections: Projections
    uniform: bool
    wide: bool = False
    kept: bool = True


JOIN_SUPPORTS: tuple[Requirement[JoinCase], ...] = (
    *projection_requirements(lambda case: case.projections, "the join", quantizes=True),
    Requirement('uniform', lambda case: case.uniform,
                "the projections differ in width, bias, dtype, precision, promotion or product", row=INHERENT,
                kind='handoff'),
    Requirement('narrow', lambda case: not case.wide,
                "their product is float32 or wider, whose sums XLA's GEMM splits along the depth as the "
                "GEMM's width chooses: one GEMM of the joined widths sums each column otherwise than its "
                "projection's own call, which a 16-bit product's rounding covers and a float32 one's error "
                "shows (row 15868)", row=INHERENT, kind='handoff'),
    Requirement('kept', lambda case: case.kept,
                "the projections' calls cast their input, each one's cotangent widened back before they sum, "
                "where one product's are summed in the cast's dtype", row=INHERENT, kind='handoff'),
)
"""What one GEMM needs to stand in for the projections' own calls (`projection_requirements`), and their
agreement in what one GEMM's columns share."""


def join_case(projections: Sequence[nn.Module], x: jax.Array | jax.ShapeDtypeStruct, *,
              widths: bool = True) -> JoinCase:
    """The `JoinCase` of `projections` over their input `x`, their agreement in width asked where `widths`
    (`_agree`: a concatenation's projections are each their own width, `concatenates`)."""
    found = projections_of(projections, x.shape[-1])
    wide, kept = False, True
    # Projections not all plain Denses no join takes (the `dense` requirement): their product's width is moot.
    if found.leaves is not None:
        rows, promoted, _ = found.leaves.promotions(x)[0]
        wide = jnp.result_type(rows.dtype, promoted.dtype).itemsize >= 4
        # A cast of the input (fp32 rows into fp16 projections) widens each call's input cotangent back
        # before they sum, where one product sums them in fp16: two partials of 40,960 its infinity.
        kept = rows.dtype == x.dtype
    return JoinCase(projections=found, uniform=found.dense and _agree(projections, widths=widths),
                    wide=wide, kept=kept)


def _agree(projections: Sequence[nn.Module], *, widths: bool) -> bool:
    """Whether `projections` agree in bias, dtype, precision, promotion and product, in width where
    `widths`, and, of those that hold their parameters, in their stored dtypes (`_stored_dtypes`): what one
    GEMM's columns share, each column's rounding its own projection's (a 16-bit layer's fp32-stored bias
    rounds once with its product, a bfloat16-stored one after it, `dense._rounds_once`)."""
    stored = {_stored_dtypes(projection) for projection in projections
              if projection.has_variable('params', 'kernel')}
    return len(stored) <= 1 and len({(projection.features if widths else None, projection.use_bias,
                                      projection.dtype, projection.precision, projection.promote_dtype,
                                      projection.dot_general)
                                     for projection in projections}) == 1


def _stored_dtypes(projection: nn.Module) -> tuple:
    """The dtypes `projection` stores its kernel and bias in, None for a leaf it holds none of."""
    names = ('kernel', 'bias') if projection.use_bias else ('kernel',)
    leaves = (projection.get_variable('params', name) if projection.has_variable('params', name) else None
              for name in names)
    return tuple(None if leaf is None else getattr(meta.unbox(leaf), 'dtype', None) for leaf in leaves)


def _join(choice: Choice) -> Op[JoinCase]:
    """The join's selector for `choice` (`CHOICES`): the projections joined wherever the join's
    requirements hold, else apart. A gated delta net's b and a gates measured faster joined on every
    generation timed (over a packed step's tokens, on an A100 and an H100; 0.43 to 0.51 of apart on a B200,
    their kernels a few heads wide), so it is the default on any generation, one no receipt timed among
    them."""
    return Op(choice, (Kernel[JoinCase]('joined', JOIN_SUPPORTS, portable=True),
                       Kernel('apart', (), generic=True, portable=True)),
              lambda case: 'joined')


CHOICES = (Choice.DELTA_GATES,)
"""The joins layers ask for (`joins`): a gated MLP's gate and up run side by side (`BESIDES`), their kernels
as wide as the activations, whose stacking and unstacking a step paid once each (a B200's train step at
Qwen3.5-4B's widths, 0.51 ms unstacking the kernels' gradient beside 0.26 ms summing apart's input
gradients)."""

JOINS = {choice: _join(choice) for choice in CHOICES}
"""The join's selector of each choice a layer joins projections for."""


def joins(projections: Sequence[nn.Module], choice: Choice, x: jax.Array) -> TypeGuard[Sequence[Dense]]:
    """Whether `projections` run as one GEMM over their input `x` (`joined_dense`), as the join's selector
    for `choice` reports it (`JOINS`): where their calls take nothing the join does not reproduce, so each a
    bare `Dense` (the join's `dense` requirement), which the
    answer states of them for `joined_dense` (a guard narrows its first argument). Initialization creates
    each projection's parameters through its own call."""
    if projections[0].is_initializing():
        return False
    return select(JOINS[choice], join_case(projections, x)).kernel == 'joined'


def concatenates(projections: Sequence[nn.Module], x: jax.Array) -> TypeGuard[Sequence[Dense]]:
    """Whether `projections`, each its own width, run as one GEMM of their kernels side by side over `x`
    (`concatenated_dense`): where every requirement of a join holds of them (`JOIN_SUPPORTS`: no wrapper
    intercepting or caller capturing one's own call, no recipe taking them apart, a 16-bit product, each
    kernel held) but their widths' agreement, which a concatenation, each its own columns, does not ask.
    Initialization creates each projection's parameters through its own call."""
    return isinstance(_concatenation(projections, x), tuple)


def _concatenation(projections: Sequence[nn.Module], x: jax.Array):
    """Read the accepted kernels and their recipe once, including for a single projection: the refusal of the
    first requirement the projections fail (`JOIN_SUPPORTS`) where they fail one; None while initializing."""
    if projections[0].is_initializing():
        return None
    case = join_case(projections, x, widths=False)
    refused = next((found for rule in JOIN_SUPPORTS if (found := rule.check(case)) is not None), None)
    leaves = case.projections.leaves
    if refused is not None or leaves is None:
        return refused
    return leaves, case.projections.recipe


@dataclasses.dataclass(frozen=True)
class Prepared:
    """Projections' operands as each one's own call casts them (`dense._promoted_read`): each one's input,
    kernel and bias as promoted, each bias as stored (`dense._biased`'s `stored`: its rounding reads it), and
    each kernel's master the run's recipe reads in its place (None where it reads the promoted kernel)."""

    inputs: tuple[jax.Array, ...]
    kernels: tuple[jax.Array, ...]
    biases: tuple[jax.Array | None, ...]
    stored: tuple[jax.Array | None, ...]
    masters: tuple[jax.Array | None, ...]


def prepared(x: jax.Array, leaves: Leaves) -> Prepared:
    """The projection operands over `x` (`Prepared`) from their held `leaves` (`_leaves`), each kernel and
    bias cast as its own call casts it (`dense._promoted_read`)."""
    matrices, stored = leaves.operands()
    promoted = [_promoted_read(projection, x, kernel, bias)
                for projection, kernel, bias in zip(leaves.layers, matrices, stored, strict=True)]
    inputs, kernels, biases, masters = (tuple(each) for each in zip(*promoted, strict=True))
    return Prepared(inputs, kernels, biases, stored, masters)


def _projection(projection: nn.Module, x: jax.Array):
    """A plain projection's one promoted read and the shard map gathering its weight; the refusal of the first
    requirement it fails (`_concatenation`), or None while initializing or over no rows. No consumer may
    bypass a wrapper or an observed call."""
    if not x.size:
        return None
    if not isinstance(plan := _concatenation((projection,), x), tuple):
        return plan
    leaves, recipe = plan
    layer, = leaves.layers
    (inputs, matrix, bias), = leaves.promotions(x)
    stored, = leaves.stored
    once = bias is not None and _rounds_once(layer, inputs, matrix, bias, stored)
    path = kernel_path(layer)
    if bias is None or stored is None:
        shards = mapped_shards(x, (matrix,), (path,), inputs.dtype, layer.precision)
    else:
        bias_path = (*path[:-1], jax.tree_util.DictKey("bias"))
        placement = shard_placement(x, (*leaves.kernels, stored), (path, bias_path))
        shards = None if placement is None else placement[:2]
    return leaves, shards, recipe, layer.precision, matrix, bias, once


def _unstored(form: Refusal) -> None:
    """None, a projection storing no consumer for what of its own `form` the stored stage cannot take, which
    its selector is told (`fused_gemm.EPILOGUE`): a call naming the stage fused raises there, never
    falling back to the projection apart."""
    from .kernels import fused_gemm

    selected(fused_gemm.EPILOGUE, fused_gemm.StoredConsumer(form=form))


def squared_dense(projection: nn.Module, x: jax.Array, name, norm):
    """Project rows with their squared block sums when that regional price wins; None where the stored
    stage's selector (`fused_gemm.EPILOGUE`) gives the projection apart, told any refusal of its own form."""
    if not isinstance(plan := _projection(projection, x), tuple):
        # A projection no one GEMM stands in for.
        return None if plan is None else _unstored(plan)
    from .programs import on_each_device

    leaves, shards, recipe, precision, weight, bias_shape, once = plan
    if recipe:
        return _unstored(Refusal('recipe', "a quantized projection's recipe forms its own rows",
                                 row=INHERENT))
    if shards is None and not launched_whole(x, leaves.kernels, leaves.stored):
        return _unstored(Refusal('placement', "the projection's rows are no device's whole rows",
                                 row=INHERENT))
    rows = (device_rows(x, shards[0]) if shards is not None else
            jax.ShapeDtypeStruct((math.prod(x.shape[:-1]), x.shape[-1]), x.dtype))
    after = NO_HOOK
    if bias_shape is not None:
        after = jax.eval_shape(lambda b: bias_epilogue(b, weight.shape[-1], rows.dtype, rounded_once=once),
                               leaves.stored[0] if once else bias_shape)
        if after is None:
            return _unstored(Refusal('bias', "the projection's bias is no epilogue of its product",
                                     row=INHERENT))
    def planned():
        return planned_squares(rows, weight, name, norm, precision=precision, epilogue=after)

    store = planned() if shards is None else on_each_device(planned)
    if store is None:
        return None
    operands = prepared(x, leaves)
    inputs, matrix = operands.inputs[0], operands.kernels[0]
    side = operands.stored[0] if once else operands.biases[0]

    def local(tokens, matrix, bias=None):
        sides = () if bias is None else jax.tree.map(lambda v: bias.reshape(v.shape), after.sides)
        out = store(tokens.reshape(-1, tokens.shape[-1]), matrix, sides)
        return jax.tree.map(lambda a: a.reshape(*tokens.shape[:-1], a.shape[-1]), out)

    # Widen before entering the map so each shard's bias sum leaves it in fp32.
    args = (matrix,) if side is None else (matrix, widened(side))
    return _mapped(local, inputs, args, shards)


def projected_output(projection: nn.Module, x: jax.Array, name, squares):
    """Project `x` through `projection`, returning `Squared` rows when `squares` takes a fused sum-of-squares
    epilogue (`squared_dense`), else the projection's own output (checkpointed under `name` when given)."""
    if squares and (out := squared_dense(projection, x, name, squares)) is not None:
        return out
    out = apart(projection, x) if squares else projection(x)
    return out if name is None else checkpoint_name(out, name)


def apart[T](projection: Callable[[jax.Array], T], x: jax.Array) -> T:
    """`projection(x)`, the stored stage's portable arm where a norm reads its rows' squares
    (`fused_gemm.EPILOGUE`): the product apart from the norm, as XLA writes it where the run names XLA
    (`selection.portable`)."""
    from .kernels import fused_gemm, selection

    return selection.portable(fused_gemm.EPILOGUE, projection, x)


def mapped_with(projection: Dense, x: jax.Array, before: Callable[[jax.Array], jax.Array],
                after: Callable[..., jax.Array], *rows: jax.Array) -> jax.Array | None:
    """`after(projection(before(x)), *rows)` on each device's complete rows.
    The shape- and dtype-preserving producer stays inside the map so both
    the forward and its VJP see it beside the product and its consumer.
    None elsewhere (no such split, a projection with a bias, or one no join takes as its own plain product,
    `concatenates`): the caller's own call then."""
    if not isinstance(plan := _projection(projection, x), tuple):
        return None
    leaves, shards, _, _, _, bias, _ = plan
    if shards is None or bias is not None:
        return None
    operands = prepared(x, leaves)
    inputs, kernel = operands.inputs[0], operands.kernels[0]
    dimensions = (((inputs.ndim - 1,), (0,)), ((), ()))

    dtype = inputs.dtype

    def taken(product):
        def each(source, kernel, *rows):
            return after(product(before(source).astype(dtype), kernel), *rows)
        return _mapped(each, x, (kernel, *rows), shards)

    return _biased(projection, inputs, kernel, dimensions, None, lambda bias: bias, taken=taken)


def _gated_projections_pulled(
    x_flat: jax.Array | None, wd: jax.Array, wu: jax.Array, down: jax.Array, inj_raw: jax.Array | None,
    act: jax.Array | None, up: jax.Array | None, d_read: jax.Array | None, d_injected: jax.Array | None, *,
    rows: int, width: int, hc: int, compute: jnp.dtype, precision: PrecisionLike, injects: bool,
    want_x: bool, want_wd: bool, want_wu: bool,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None]:
    """Shared reverse pass of a `GatedResidual` projection body (`down_inject_proj` + `silu` + `up_proj` +
    `rime.gated_read`): folds `d_x_down + d_x_gated` into `down_inject_proj` backward's `rime.gemm` epilogue.
    When `act`/`up` are None, recomputes them from saved `down`."""
    from .activations import logistic, silu
    from .kernels import gated_read
    from .kernels.hooks import Hook, Side

    need_down = want_x or want_wd
    if d_read is not None:
        assert x_flat is not None
        if act is None or up is None:
            act = silu(down / hc)
            up = gemm.gemm(act, wu, None, out_dtype=compute, precision=precision)
        d_up, d_x_gated = gated_read._pulled(up, x_flat, d_read.reshape(rows, width), hc)
        d_wu = (gemm.gemm_t(act, d_up, None, out_dtype=wu.dtype, precision=precision, derived=True)[0]
                if want_wu else None)
        if need_down:
            d_act = gemm.gemm(d_up, wu, None, transpose_rhs=True, out_dtype=compute, precision=precision)
            _, pull_silu = jax.vjp(lambda d: silu(d / hc), down)
            (d_down,) = pull_silu(d_act)
        else:
            d_down = None
    else:
        d_x_gated = None
        d_wu = jnp.zeros_like(wu) if want_wu else None
        d_down = jnp.zeros_like(down) if need_down else None

    if need_down:
        assert d_down is not None
        if injects:
            assert inj_raw is not None
            if d_injected is not None:
                _, pull_inj = jax.vjp(lambda z: 2 * logistic(z / hc), inj_raw)
                (d_inj_raw,) = pull_inj(d_injected.reshape(rows, hc))
            else:
                d_inj_raw = jnp.zeros_like(inj_raw)
            d_down_inj = jnp.concatenate([d_down, d_inj_raw], axis=-1)
        else:
            d_down_inj = d_down
        if want_wd:
            assert x_flat is not None
            d_wd = gemm.gemm_t(x_flat, d_down_inj, None, out_dtype=wd.dtype,
                               precision=precision, derived=True)[0]
        else:
            d_wd = None
        if want_x:
            epilogue = (Hook(_bias_added, (Side(d_x_gated, ("rows", "columns")),))
                        if d_x_gated is not None else NO_HOOK)
            d_x = gemm.gemm(d_down_inj, wd, None, transpose_rhs=True, epilogue=epilogue,
                            out_dtype=compute, precision=precision)
        else:
            d_x = None
    else:
        d_x = d_wd = None
    return d_x, d_wd, d_wu


def _gated_site_pulled(
    saved, operands, cotangent, live, *,
    rows: int, width: int, hc: int, compute: jnp.dtype, precision: PrecisionLike, injects: bool,
) -> tuple:
    """Reverse pass of `gated_site_projections`."""
    from .kernels import norm_swiglu

    x_b, wd, wu = operands
    if injects:
        down, inj_raw, act, up = saved
        d_read_raw, d_inj_raw_in = cotangent
    else:
        down, act, up = saved
        inj_raw, d_inj_raw_in = None, None
        (d_read_raw,) = cotangent
    d_x, d_wd, d_wu = _gated_projections_pulled(
        x_b.reshape(rows, hc * width), wd, wu, down, inj_raw, act, up,
        norm_swiglu._cotangent(d_read_raw),
        None if d_inj_raw_in is None else norm_swiglu._cotangent(d_inj_raw_in),
        rows=rows, width=width, hc=hc, compute=compute, precision=precision, injects=injects,
        want_x=0 in live, want_wd=1 in live, want_wu=2 in live,
    )
    grads = (None if d_x is None else d_x.reshape(x_b.shape), d_wd, d_wu)
    return tuple(grads[i] for i in live)


def _gated_site_plan(down_projs: Sequence[Dense], up_proj: Dense, normed: jax.Array, rank: int):
    """Validate and prepare a `GatedResidual` projection body's shared `(compute, precision, shards,
    x_in, kernels)` plan, or return None when ineligible."""
    if not normed.size or any(proj.use_bias for proj in (*down_projs, up_proj)):
        return None
    if not isinstance(down_plan := _concatenation(down_projs, normed), tuple):
        return None
    down_leaves, down_recipe = down_plan
    if down_recipe:
        return None
    down_promos = down_leaves.promotions(normed)
    compute = down_promos[0][0].dtype
    if compute != normed.dtype or any(p[0].dtype != compute or p[1].dtype != compute for p in down_promos):
        return None
    act_shape = jnp.broadcast_to(normed[..., :1], (*normed.shape[:-1], rank))
    if not isinstance(up_plan := _concatenation((up_proj,), act_shape), tuple):
        return None
    up_leaves, up_recipe = up_plan
    if up_recipe:
        return None
    up_promo, = up_leaves.promotions(act_shape)
    if up_promo[0].dtype != compute or up_promo[1].dtype != compute:
        return None
    precision = down_projs[0].precision
    if up_proj.precision != precision or any(p.precision != precision for p in down_projs):
        return None
    all_kernels = (*tuple(p[1] for p in down_promos), up_promo[1])
    all_paths = (*(kernel_path(layer) for layer in down_leaves.layers), kernel_path(up_leaves.layers[0]))
    shards = mapped_shards(normed, all_kernels, all_paths, compute, precision)
    if shards is None and not launched_whole(normed, (*down_leaves.kernels, *up_leaves.kernels), ()):
        return None
    down_ops = prepared(normed, down_leaves)
    up_ops = prepared(jnp.zeros((), compute), up_leaves)
    return compute, precision, shards, down_ops.inputs[0], (*down_ops.kernels, up_ops.kernels[0])


def _projected_meaning(x_m: jax.Array, wd: jax.Array, wu: jax.Array, *, rank: int, hc: int,
                       compute: jnp.dtype, precision: PrecisionLike, injects: bool) -> tuple[jax.Array, ...]:
    """What a `GatedResidual` projection body computes of its normed rows `x_m` `[..., hc * width]`
    (`down_inject_proj` + `silu` + `up_proj` + the gated read, `hyper_connections._gated_read`): its read
    and, where it `injects`, each stream's injection weight. The one meaning both binds state
    (`gated_site_projections`, `gated_site_seam`), so every derivative past their first is JAX's of it."""
    from .activations import logistic, silu
    from .hyper_connections import _gated_read

    down_inj = float32_dot_general(
        x_m, wd, (((x_m.ndim - 1,), (0,)), ((), ())), precision=precision).astype(compute)
    down = down_inj[..., :rank]
    up = float32_dot_general(
        silu(down / hc), wu, (((down.ndim - 1,), (0,)), ((), ())), precision=precision).astype(compute)
    read = _gated_read(hc, up, x_m)
    return (read, 2 * logistic(down_inj[..., rank:] / hc)) if injects else (read,)


def _gated_projections_forward(
    x_flat: jax.Array, wd: jax.Array, wu: jax.Array, *,
    rank: int, hc: int, lead: tuple[int, ...], width: int,
    compute: jnp.dtype, precision: PrecisionLike, injects: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array | None, jax.Array, jax.Array]:
    """Shared forward body of `gated_site_projections` and `_gated_seam_local`."""
    from .activations import logistic, silu
    from .kernels import gated_read

    down_inj = gemm.gemm(x_flat, wd, None, out_dtype=compute, precision=precision)
    down = down_inj[:, :rank]
    inj_raw = down_inj[:, rank:] if injects else None
    act = silu(down / hc)
    up = gemm.gemm(act, wu, None, out_dtype=compute, precision=precision)
    read = gated_read._launched(up, x_flat, hc).reshape(*lead, width)
    injected = None if inj_raw is None else (2 * logistic(inj_raw / hc)).reshape(*lead, hc)
    return read, injected, down, inj_raw, act, up


def gated_site_projections(
    down_projs: Sequence[Dense], up_proj: Dense, normed: jax.Array, *,
    rank: int, hc: int, injects: bool,
) -> tuple[jax.Array, jax.Array | None] | None:
    """Fused Qwen4-Exp gated-residual body (`down_inject_proj` + `silu` + `up_proj` + `rime.gated_read`):
    folds `d_normed_down + d_normed_gated` directly into `down_inject_proj` backward's `rime.gemm` epilogue
    so no separate `[tokens, hc * width]` `add_any` buffer or kernel is emitted. Returns `(read, injected)`
    or `None` when initializing, quantized, biased, or outside a plain GEMM + Rime gated-read site."""
    from .derivatives import Realization, Statement, bind

    if (plan := _gated_site_plan(down_projs, up_proj, normed, rank)) is None:
        return None
    compute, precision, shards, x_in, kernels = plan
    width = x_in.shape[-1] // hc
    meaning = functools.partial(_projected_meaning, rank=rank, hc=hc, compute=compute, precision=precision,
                                injects=injects)

    def _run_local(x_local: jax.Array, *ks: jax.Array):
        down_ks, w_up = ks[:-1], ks[-1]
        w_down = down_ks[0] if len(down_ks) == 1 else jnp.concatenate(down_ks, axis=-1)
        lead = x_local.shape[:-1]
        rows = math.prod(lead)

        def forward(x_f: jax.Array, wd: jax.Array, wu: jax.Array):
            read, injected, down, inj_raw, act, up = _gated_projections_forward(
                x_f.reshape(rows, hc * width), wd, wu, rank=rank, hc=hc, lead=lead, width=width,
                compute=compute, precision=precision, injects=injects)
            if not injects:
                return (read,), (down, act, up)
            assert injected is not None and inj_raw is not None
            return (read, injected), (down, inj_raw, act, up)

        def value(x_v: jax.Array, wd: jax.Array, wu: jax.Array):
            return forward(x_v, wd, wu)[0]

        pulled = functools.partial(
            _gated_site_pulled, rows=rows, width=width, hc=hc, compute=compute, precision=precision,
            injects=injects)
        bound = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=meaning),
                     Realization(value, forward=forward, pulled=pulled, zero_cotangents=True))
        return bound(x_local, w_down, w_up)

    made = _mapped(_run_local, x_in, kernels, shards)
    return (made[0], made[1]) if injects else (made[0], None)


def _gated_seam_pulled(
    saved, operands, cotangent, live, *,
    rows: int, width: int, hc: int, compute: jnp.dtype, precision: PrecisionLike,
    injects: bool, has_branch: bool, norm_spec,
) -> tuple:
    """Reverse pass of `gated_site_seam`: recomputes `normed` elementwise from `(summed, msq, scale)` as the
    forward's launch forms it (the weight's offset added in its stored dtype, `norms.rms_gain`) and `up`
    from saved `down`, runs the projection pullback folding `d_x_down + d_x_gated`, then runs
    `rime.row_norm_bwd` folding `ds` directly (eliminating `attn_hc/add_any` and recomputed `down_proj`/
    `row_norm_fwd`/`gated_read`)."""
    from .derivatives import with_cotangent_arrived
    from .kernels import norm_swiglu
    from .norms import rms_gain
    from .sharding import summed_to

    if has_branch:
        _, b_out_b, b_inj_b, scale_b, wd, wu = operands
        summed, msq, down = saved[:3]
        inj_raw = saved[3] if injects else None
        scale_idx, wd_idx, wu_idx = 3, 4, 5
        want_norm = any(i in live for i in (0, 1, 2, 3))
    else:
        summed, scale_b, wd, wu = operands
        b_out_b = b_inj_b = None
        msq, down = saved[:2]
        inj_raw = saved[2] if injects else None
        scale_idx, wd_idx, wu_idx = 1, 2, 3
        want_norm = any(i in live for i in (0, 1))
    ds = norm_swiglu._cotangent(cotangent[0])
    d_read = norm_swiglu._cotangent(cotangent[1])
    d_injected = norm_swiglu._cotangent(cotangent[2]) if injects else None
    want_wd, want_wu = wd_idx in live, wu_idx in live

    if d_read is not None or d_injected is not None:
        # Gate recomputed normed/up on cotangent arrival so XLA does not CSE backward up with forward up.
        (d_read, d_injected), (summed, msq, scale_b, down, wu) = with_cotangent_arrived(
            (d_read, d_injected), (summed, msq, scale_b, down, wu))
        if d_read is not None or want_wd:
            inv = jax.lax.rsqrt(msq.astype(jnp.float32)).reshape(rows, hc, 1)
            gain = widened(rms_gain(scale_b.astype(norm_spec.stored), norm_spec.offset)).reshape(1, hc, width)
            x_flat = rms_weighted(widened(summed.reshape(rows, hc, width)), inv, weight=gain).astype(
                compute).reshape(rows, hc * width)
        else:
            x_flat = None
        d_x_flat, d_wd, d_wu = _gated_projections_pulled(
            x_flat, wd, wu, down, inj_raw, None, None, d_read, d_injected,
            rows=rows, width=width, hc=hc, compute=compute, precision=precision, injects=injects,
            want_x=want_norm, want_wd=want_wd, want_wu=want_wu,
        )
        d_normed = None if d_x_flat is None else d_x_flat.reshape(summed.shape)
    else:
        d_normed = None
        d_wd = jnp.zeros_like(wd) if want_wd else None
        d_wu = jnp.zeros_like(wu) if want_wu else None

    if want_norm:
        if d_normed is None and ds is None:
            d_stream = jnp.zeros_like(summed)
            d_scale = jnp.zeros_like(scale_b)
            d_b_inj = jnp.zeros_like(b_inj_b) if b_inj_b is not None else None
            d_b_out = jnp.zeros_like(b_out_b) if b_out_b is not None else None
        else:
            d_stream, _, d_scale, d_b_inj = norm_swiglu._rms_backward_call(
                summed, scale_b, None, msq, d_normed, ds, norm_spec, branch=b_out_b)
            if has_branch:
                assert b_inj_b is not None
                d_b_out = jnp.sum(
                    d_stream.astype(jnp.float32) * b_inj_b.astype(jnp.float32)[..., None], axis=-2)
            else:
                d_b_out = None
    else:
        d_stream = d_scale = d_b_out = d_b_inj = None

    raw_grads = ((d_stream, d_b_out, d_b_inj, d_scale, d_wd, d_wu) if has_branch
                 else (d_stream, d_scale, d_wd, d_wu))
    out = []
    for index in live:
        grad, operand = raw_grads[index], operands[index]
        assert grad is not None
        if index <= scale_idx:
            grad = summed_to(grad, operand).astype(jax.typeof(operand).dtype)
        out.append(grad)
    return tuple(out)


def _gated_seam_local(
    s_local: jax.Array, *rest: jax.Array,
    rank: int, hc: int, width: int, injects: bool, has_branch: bool,
    compute: jnp.dtype, precision: PrecisionLike, norm_spec, fp32_statistics: bool,
):
    """Per-shard single-`bind` `GatedResidual` body (`gated_site_seam`): its norm's weight read in its
    stored dtype (`norm_spec.stored`; a sharded call's widened before the map, `sharding.widened_whole`)."""
    from .derivatives import Realization, Statement, bind
    from .hyper_connections import gated_write
    from .kernels import norm_swiglu
    from .norms import _xla_rms_normalized

    if has_branch:
        b_out_l, b_inj_l, scale_l, *ks = rest
    else:
        b_out_l = b_inj_l = None
        scale_l, *ks = rest
    down_ks, w_up = ks[:-1], ks[-1]
    w_down = down_ks[0] if len(down_ks) == 1 else jnp.concatenate(down_ks, axis=-1)
    lead = s_local.shape[:-2]
    rows = math.prod(lead)
    projected = functools.partial(_projected_meaning, rank=rank, hc=hc, compute=compute, precision=precision,
                                  injects=injects)

    def meaning(*args: jax.Array):
        if has_branch:
            s_m, bo_m, bi_m, sc_m, wd_m, wu_m = args
            stream = gated_write(s_m, bi_m, bo_m)
        else:
            s_m, sc_m, wd_m, wu_m = args
            stream = s_m
        normed_g = _xla_rms_normalized(
            stream, sc_m.astype(norm_spec.stored), norm_spec.epsilon, compute, norm_spec.offset,
            scale_after_cast=False, fp32_statistics=fp32_statistics, activation=None, weight_first=False)
        return stream, *projected(normed_g.reshape(*lead, hc * width), wd_m, wu_m)

    def forward(*args: jax.Array):
        if has_branch:
            s_f, bo_f, bi_f, sc_f, wd_f, wu_f = args
        else:
            s_f, sc_f, wd_f, wu_f = args
            bo_f = bi_f = None
        (summed, normed_g), msq = norm_swiglu._rms_with_mean_square(
            s_f, bo_f, sc_f, None, norm_spec, inject=bi_f)
        read, injected, down, inj_raw, _, _ = _gated_projections_forward(
            normed_g.reshape(rows, hc * width), wd_f, wu_f, rank=rank, hc=hc, lead=lead, width=width,
            compute=compute, precision=precision, injects=injects)
        saved = ((summed, msq, down, inj_raw) if injects else (summed, msq, down)) if has_branch else (
            (msq, down, inj_raw) if injects else (msq, down))
        if not injects:
            return (summed, read), saved
        assert injected is not None
        return (summed, read, injected), saved

    def value(*args: jax.Array):
        return forward(*args)[0]

    pulled = functools.partial(
        _gated_seam_pulled, rows=rows, width=width, hc=hc, compute=compute, precision=precision,
        injects=injects, has_branch=has_branch, norm_spec=norm_spec)
    bound = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=meaning),
                 Realization(value, launch=True, forward=forward, pulled=pulled,
                             zero_cotangents=True, primal=value))
    if has_branch:
        assert b_out_l is not None and b_inj_l is not None
        return bound(s_local, b_out_l, b_inj_l, scale_l, w_down, w_up)
    return bound(s_local, scale_l, w_down, w_up)


def gated_site_seam(
    hc_norm, down_projs: Sequence[Dense], up_proj: Dense, streams: jax.Array, branch, *,
    rank: int, hc: int, injects: bool, axes=None,
) -> tuple[jax.Array, jax.Array, jax.Array | None] | None:
    """Single-`bind` fused `GatedResidual` (`RMSNorm.seam` + `down_inject_proj` + `silu` + `up_proj` +
    `rime.gated_read`): keeps `row_norm_fwd`, `down_proj`, and `gated_read` single-pass, saves only
    `(msq, down[, inj_raw])` (plus `summed` when `branch` is given), recomputes elementwise `normed` and
    `up` in backward, and folds `ds` straight into `rime.row_norm_bwd` (zero `nn.remat`, zero
    `attn_hc/add_any`). On shards its map places each operand as its role does (`on_shards`,
    `sharding.placed_for_map`), its weight whole on each and widened, so its gradient's partials sum over
    the shards before one rounding to its dtype (`sharding.widened_whole`). Returns `(summed, read,
    injected)` or `None` when ineligible."""
    from .kernels import norm_swiglu
    from .sharding import widened_whole

    if (observed(hc_norm) or intercepting(hc_norm) or hc_norm.scale_after_cast
            or hc_norm.activation is not None or not hc_norm.with_scale or not hc_norm.fp32_statistics):
        return None
    batch, length, _, width = streams.shape
    scale = hc_norm.weight(hc * width)
    if scale is None:
        return None
    scale_g = scale.reshape(hc, width)
    epsilon = hc_norm.epsilon
    if epsilon is None or norm_swiglu.is_dynamic_epsilon(epsilon):
        return None
    norm_dtype = (hc_norm.dtype if hc_norm.dtype is not None
                  else scale.dtype if hc_norm.weight_dtype_reads else streams.dtype)
    b_out = b_inj = None
    if branch is not None:
        b_out, b_inj = branch.output, branch.injection
        if jnp.result_type(streams, b_out) != streams.dtype:
            b_out = b_out.astype(streams.dtype)
        if jnp.result_type(streams, b_inj) != streams.dtype:
            b_inj = rounded_to(b_inj, streams.dtype).astype(streams.dtype)
    seam_axes = None if axes is None else (*axes, None)
    # Whether the norm's kernel takes the fused site: a kernel named for the norm that refuses it leaves the
    # site unfused, the norm to its own call, which the name then holds.
    try:
        fused = norm_swiglu.rms_kernel(
            hc_norm.implementation, streams, scale_g, norm_dtype, hc_norm.fp32_statistics,
            branch=b_out, inject=b_inj, axes=seam_axes, weight_offset=hc_norm.scale_offset,
            after_cast=False, weight_first=False, epsilon=epsilon, stream_out=branch is None)
    except KernelRefused:
        fused = None
    if fused != 'rime':
        return None
    flat_probe = streams.reshape(batch, length, hc * width)
    if jnp.dtype(norm_dtype) != flat_probe.dtype:
        return None
    if (plan := _gated_site_plan(down_projs, up_proj, flat_probe, rank)) is None:
        return None
    compute, precision, shards, _, kernels = plan
    has_branch = b_out is not None
    norm_spec = norm_swiglu._norm(epsilon, compute, hc_norm.scale_offset, after_cast=False, scale=scale_g)
    run_local = functools.partial(
        _gated_seam_local, rank=rank, hc=hc, width=width, injects=injects, has_branch=has_branch,
        compute=compute, precision=precision, norm_spec=norm_spec, fp32_statistics=hc_norm.fp32_statistics)
    if shards is None:
        if has_branch:
            assert b_out is not None and b_inj is not None
            made = run_local(streams, b_out, b_inj, scale_g, *kernels)
        else:
            made = run_local(streams, scale_g, *kernels)
    else:
        split, gathered = shards
        lead_parts = spec_partitions(split, 3)[:2]
        stream_spec = split.update(partitions=(*lead_parts, None, None))
        inj_spec = split.update(partitions=(*lead_parts, None))
        out_specs = (stream_spec, split, inj_spec) if injects else (stream_spec, split)
        whole = widened_whole(scale_g)
        if has_branch:
            assert b_out is not None and b_inj is not None
            operands = (streams, b_out, b_inj, whole, *kernels)
            scale_idx, k_shift = 3, 3
        else:
            operands = (streams, whole, *kernels)
            scale_idx, k_shift = 1, 1
        shifted_gathered = {idx + k_shift: g_spec for idx, g_spec in gathered.items()}
        made = split_map(run_local, split, operands, whole=(scale_idx,), out_specs=out_specs,
                         gathered=shifted_gathered)
    return (made[0], made[1], made[2]) if injects else (made[0], made[1], None)


def _mapped[R](product: Callable[..., R], inputs: jax.Array, kernels: tuple,
               shards: tuple[jax.sharding.PartitionSpec, dict] | None) -> R:
    """`product(inputs, *kernels)`, or, with `shards` (a split and the kernels' placements, `mapped_shards`'
    or `shard_placement`'s), each device's rows its own call, the kernels entering apart, each placed by the
    layout and gathered whole there (`on_shards`), so each one's gradient leaves the map at its own shape,
    every recipe product a call runs splitting its rows as the map does (`split_rows.split_map`): their
    NVFP4 scales the whole rows', as their projections' apart."""
    if shards is None:
        return product(inputs, *kernels)
    split, gathered = shards
    return split_map(product, split, (inputs, *kernels), gathered=gathered)


def joined_dense(x: jax.Array, projections: Sequence[Dense], *, axis: int) -> jax.Array:
    """`projections`' outputs of `x` from one GEMM, stacked on output axis `axis`: -2 gives
    `[..., n, features]`, -1 `[..., features, n]` (`_one_product`); `joins` says when the result is
    theirs. The GEMM's columns are the projections' interleaved where they stack on -1, so the product
    writes the stacked layout itself; under a recipe that takes them, each projection's columns side by side
    and the stacked axis moved after it, as a recipe's blocks along the width (blockwise FP8's weight blocks,
    MXFP8's cotangent blocks) would otherwise take some columns of each."""
    if axis not in (-2, -1):
        raise ValueError(f"the projections stack on output axis -2 or -1, not {axis}")
    # The join's projections are of one width, each taken alike with their join (`JOIN_SUPPORTS`).
    side_by_side = axis == -2 or recipe_takes(x.shape[-1], projections[0].features)

    def stacked(parts: tuple) -> jax.Array:
        # A kernel is [inputs, features]; the stacked axis sits beside its features, before them where side
        # by side, and the biases beside theirs, so each output column pairs with its own bias.
        at = (-2 if side_by_side else -1) + parts[0].ndim + 1
        return jnp.stack(parts, axis=at).reshape(*parts[0].shape[:-1], -1)

    y = _one_product(x, projections, stacked)
    if y is None:
        return jnp.stack([projection(x) for projection in projections], axis=axis)
    width, count = projections[0].features, len(projections)
    if side_by_side:
        y = y.reshape(*y.shape[:-1], count, width)
        return y if axis == -2 else jnp.swapaxes(y, -1, -2)
    return y.reshape(*y.shape[:-1], width, count)


def concatenated_dense(x: jax.Array, projections: Sequence[Dense]) -> tuple[jax.Array, ...]:
    """`projections`' outputs of `x`, each its own width: one launch over their kernels' columns, each its own
    output (`beside_dense`), where a launch takes them side by side (`BESIDE_SUPPORTS`: no matrix of them
    concatenated, padded and its output sliced again at every step, the custom-call boundaries' census);
    else one GEMM of their kernels concatenated (`_one_product`): a recipe's product of them quantizing `x`
    once (`side_by_side`'s, under a run's recipe that takes them alike), else each its own call."""
    beside = BesideCase(projections, x, None)
    # Side by side where a launch takes them.
    if not beside.found.recipe and all(requirement.holds(beside) for requirement in BESIDE_SUPPORTS):
        return beside.plan()
    y = _one_product(x, projections, lambda parts: jnp.concatenate(parts, axis=-1))
    if y is None:
        return tuple(projection(x) for projection in projections)
    edges = list(itertools.accumulate(projection.features for projection in projections))[:-1]
    return tuple(jnp.split(y, edges, axis=-1))


def _one_product(x: jax.Array, projections: Sequence[Dense],
                 arranged: Callable[[tuple], jax.Array]) -> jax.Array | None:
    """`projections`' product of `x` as one matrix product of their kernels `arranged` into one matrix (and
    their biases alike into one), each kernel and bias read and cast as its own call casts it (`prepared`),
    the product taken and biased by the first's Dense arithmetic (`dense._biased`: a 16-bit product with an
    fp32-stored bias rounded once with it, as each projection apart rounds its own; the run's recipe's
    product where it takes them as apart, `projections.recipe_joins`). None where their biases round
    otherwise (an fp32-stored one once with its product, a bfloat16-stored one after it): each its own call
    then. An empty product joins nothing:
    each projection's own call, its plain dot and bias (row 13328)."""
    if x.size == 0:
        return None
    leaves = _leaves(projections, x.shape[-1])
    if leaves is None:
        raise ValueError("the joined projections hold no kernel or bias of the shapes their calls declare: "
                         "`joins` takes none such")
    first = projections[0]
    widened = False
    if first.use_bias:
        rules = {_rounds_once(layer, rows, kernel, bias, stored)
                 for layer, (rows, kernel, bias), stored in zip(
                     projections, leaves.promotions(x), leaves.stored, strict=True)}
        if len(rules) != 1:
            return None
        widened, = rules
    operands = prepared(x, leaves)
    inputs, kernels = operands.inputs[0], operands.kernels
    # Each kernel's master where the run's recipe takes the join and reads one (`dense._promoted_read`),
    # arranged as the kernels are, a kernel whose copy the step holds read as promoted beside them.
    read = recipe_joins([kernel.shape for kernel in kernels]) and any(m is not None for m in operands.masters)
    masters = (tuple(kernel if master is None else master
                     for kernel, master in zip(kernels, operands.masters, strict=True)) if read else ())

    def flat(biases: tuple) -> jax.Array | None:
        return None if biases[0] is None else arranged(biases)

    dimensions = (((inputs.ndim - 1,), (0,)), ((), ()))
    # Where a launch takes a device's rows' product (`projections.mapped_shards`), each device's rows are
    # their own product (`_mapped`), joined there; the bias is added past it, its gradient summed as a
    # Dense's. A product its layer rounds once with an fp32 bias (`_rounds_once`) is XLA's widened one, as
    # a Dense's is, and stays with the partitioner.
    paths = tuple(map(kernel_path, projections))
    shards = None if widened else mapped_shards(inputs, kernels, paths, inputs.dtype, first.precision)
    if shards is None:
        # The partitioner's product, its kernels gathered whole before it where the step keeps them.
        kernels = held_whole(inputs, kernels, paths)
        masters = held_whole(inputs, masters, paths) if masters else ()
    elif masters:
        # The masters enter the map beside the kernels, each placed as its kernel.
        shards = (shards[0], {**shards[1], **{at + len(kernels): spec for at, spec in shards[1].items()}})

    def taken(product):
        # One matrix product of the kernels arranged, as a Dense takes its own (`dense._biased`), each one's
        # columns, as wide as the product holds them, a recipe's to quantize as its own
        # (`projections.joined_columns`).
        def joined(inputs, *held):
            promoted, read = held[:len(kernels)], held[len(kernels):]
            with joined_columns([kernel.shape[-1] for kernel in promoted]):
                return product(inputs, arranged(promoted), master=arranged(read) if read else None)
        return _mapped(joined, inputs, (*kernels, *masters), shards)

    return _biased(first, inputs, kernels[0], dimensions, flat(operands.biases), lambda bias: bias,
                   flat(operands.stored), taken=taken)


def members_apart(packed: nn.Module, group: ProjectionGroup,
                  inputs: Sequence[jax.Array]) -> tuple[jax.Array, ...]:
    """Each member of `group`'s output of its own input, `inputs` in member order, its layer `packed` (the
    group's packed projection, `group.packed`). One input every member reads is the packed layer's own call,
    split (`ProjectionGroup.split`); each other distinct input is projected once, by the columns of the
    members that read it alone (`dense.column_product`: the packed layer's own arithmetic over those
    columns, its kernel placed whole, a packed matrix's columns' codes and scales, a recipe's quantization
    of the whole kernel where its blocks hold the columns), so its product is those members' width, as their
    own projections' and as the counts take them. Where no product of the columns is the layer's own call (a
    quantizer's rule, an interceptor or a capture, a recipe whose blocks a span cuts: `column_product` gives
    none), that input runs the packed layer's own call, each member keeping its own columns: correct, and
    wider than the counts take (row 15047). The model's counts (`model_flops`) are analytic, each
    member's product once; that execution's products, which what a wrapper does with the call decides and
    no static count infers, are its compiled program's (`dew.telemetry.instrumentation.hlo_flops`'
    hardware count)."""
    edges = [0, *itertools.accumulate(group.widths)]
    outputs: list[jax.Array | None] = [None] * len(inputs)
    for index, each in enumerate(inputs):
        if outputs[index] is not None:
            continue
        readers = [at for at, other in enumerate(inputs) if other is each]
        spans = [(edges[at], edges[at + 1]) for at in readers]
        out = None if len(readers) == len(inputs) else column_product(packed, each, spans)
        if out is None:
            whole = group.split(packed(each))
            parts = [whole[at] for at in readers]
        else:
            cuts = list(itertools.accumulate(group.widths[at] for at in readers))[:-1]
            parts = jnp.split(out, cuts, axis=-1)
        for at, part in zip(readers, parts, strict=True):
            outputs[at] = part
    return tuple(output for output in outputs if output is not None)


@dataclasses.dataclass(frozen=True)
class BesidePlan:
    """Projections' outputs side by side as their selector admitted them (`side_by_side`): their operands
    (`prepared`), the placement a mesh splitting their rows alone gives each device's own (`shard_placement`:
    its split, the kernels' placements and a device's rows; None elsewhere), and their product's precision;
    called, each projection's output (`beside_dense`)."""

    x: jax.Array
    leaves: Leaves
    placement: tuple[jax.sharding.PartitionSpec, dict, jax.ShapeDtypeStruct] | None
    precision: PrecisionLike
    named: bool = False
    """Whether the call names the side-by-side product (its choice `joined`, `qkv`'s or `gate_up`'s): its
    launches Rime's where legal (`_launching`; base review 760be77fe F2)."""
    forward: generation.Route | None = None
    """The forward's route the selector admitted them by (`gemm_route.side_by_side`'s, `BesideCase.route`),
    which their product runs and reports (`gemm`'s `selected`; base review b68fc2382 F5)."""

    def __call__(self) -> tuple[jax.Array, ...]:
        return beside_dense(self)


def _launching(named: bool):
    """The scope a named side-by-side product's launches run in: Rime's GEMMs named where its caller names no
    grouped choice, its products' launches taken where legal and refused by name where not
    (`generation.chosen`); the caller's own where it names Rime's, another refused before any launch
    (`BESIDE_SUPPORTS`' `grouped`); else the selectors' own."""
    if named and forced(Choice.GROUPED_MATMUL) is None:
        return generation.chosen(grouped_matmul='rime')
    return contextlib.nullcontext()


class BesideCase:
    """The projections of one input `x` as the side-by-side selector reads them (`side_by_side`), each fact
    formed where a requirement first reads it, in the requirements' order (`BESIDE_SUPPORTS`), so a structural
    handoff refuses them before their operands are prepared, and every requirement before a launch is asked:
    their `Projections` (`found`); whether their calls agree in all their columns share but their widths and
    promote by dtype alone (`agreed`); whether they give one input and kernels of its one dtype (`uniform`);
    whether any one's 16-bit product rounds once with its fp32 bias (`widened`: XLA's widened product,
    `dense._rounds_once`, which no launch takes); and whether a launch takes their product side by side
    (`route`: `gemm_route.side_by_side`'s forward route, of a device's own rows where a mesh splits them
    alone, `plan`), its forward and its input gradient independent choices (`gemm_route.side_by_side`). Its
    `choice` the one a call may name them by, None where none does (`concatenated_dense`'s). The first `core`
    are the join the call asks of its own projections (all of them by default); those past them ride it
    (`side_by_side_group`'s extras), so a join of one projection beside them is theirs alone to take."""

    def __init__(self, projections: Sequence[Dense], x: jax.Array, choice: Choice | None,
                 core: int | None = None):
        self.projections, self.x, self.choice = projections, x, choice
        self.core = len(projections) if core is None else core
        self.refused: KernelRefused | None = None
        """Why a kernel the call names refuses their forward side by side (`route`), where one does."""

    @functools.cached_property
    def found(self) -> Projections:
        return projections_of(self.projections, self.x.shape[-1])

    @functools.cached_property
    def agreed(self) -> bool:
        return _agree(self.projections, widths=False) and self.projections[0].promote_dtype is promote_dtype

    @functools.cached_property
    def leaves(self) -> Leaves:
        held = self.found.leaves
        assert held is not None
        return held

    @functools.cached_property
    def promotions(self):
        return self.leaves.promotions(self.x)

    @property
    def named(self) -> bool:
        return self.choice is not None and forced(self.choice) == 'joined'

    @functools.cached_property
    def placement(self):
        # Promotion changes the element type but not the layout. Preserve the
        # original shardings, including variation over a surrounding manual map.
        return shard_placement(self.x, self.leaves.kernels, tuple(map(kernel_path, self.projections)))

    @property
    def plan(self) -> BesidePlan:
        return BesidePlan(self.x, self.leaves, self.placement, self.projections[0].precision,
                          self.named, self.route)

    @functools.cached_property
    def uniform(self) -> bool:
        return len({v.dtype for x, kernel, _ in self.promotions for v in (x, kernel)}) == 1

    @functools.cached_property
    def kept(self) -> bool:
        # A cast widens each input cotangent before the separate projections sum.
        return self.promotions[0][0].dtype == self.x.dtype

    @functools.cached_property
    def widened(self) -> bool:
        return any(bias is not None and _rounds_once(layer, x, kernel, bias, stored)
                   for layer, (x, kernel, bias), stored in zip(
                       self.projections, self.promotions, self.leaves.stored, strict=True))

    @functools.cached_property
    def same_placement(self) -> bool:
        return _same_operand_placement(self.leaves.layers, self.leaves.kernels, self.leaves.stored)

    @functools.cached_property
    def candidate(self):
        """Their product side by side as its launches read it (`gemm_route.Beside`, the one candidate their
        route and its price read): its rows (a device's own where a placement maps them), its matrices and
        whether a launch sees them whole (where a placement maps the rows, else where the rows and every
        kernel are, `launched_whole`, as `gemm`'s forward and input gradient read them: head review of
        b68fc2382, replicated rows by a varying kernel in a shard_map took no compound launch there)."""
        # The grouped launches' routes read here alone, an ordinary projection's import loading none of them.
        from .kernels import gemm_route

        inputs = self.promotions[0][0]
        rows = (self.placement[2] if self.placement is not None
                else jax.ShapeDtypeStruct((math.prod(inputs.shape[:-1]), inputs.shape[-1]), inputs.dtype))
        matrices = tuple(jax.ShapeDtypeStruct(k.shape, k.dtype) for _, k, _ in self.promotions)
        whole = self.placement is not None or launched_whole(self.x, self.leaves.kernels)
        return gemm_route.beside(rows, matrices, rows.dtype, self.projections[0].precision, whole=whole)

    @functools.cached_property
    def route(self) -> generation.Route | None:
        from .kernels import gemm_route

        with _launching(self.named):
            try:
                return gemm_route.side_by_side(self.candidate)
            except KernelRefused as refused:
                # A kernel the call names refusing their forward side by side: they run apart, the refusal
                # the selector's reason (`BESIDE_SUPPORTS`' `launched`).
                self.refused = refused
                return None


BESIDE_SUPPORTS: tuple[Requirement[BesideCase], ...] = (
    *projection_requirements(lambda case: case.found, "the side-by-side product", quantizes=True),
    Requirement('agreed', lambda case: case.agreed,
                "the projections differ in bias, dtype, precision, promotion or product, or promote other "
                "than by dtype", row=INHERENT, kind='handoff'),
    Requirement('uniform', lambda case: case.uniform,
                "the projections' calls give their input or kernels different dtypes", row=INHERENT,
                kind='handoff'),
    Requirement('kept', lambda case: case.kept,
                "the projections' calls cast their input, each one's cotangent widened back before they sum",
                row=INHERENT, kind='handoff'),
    # A recipe's product of them is one product through the first's Dense arithmetic (`concatenated_dense`),
    # which needs no launch and rounds a bias as each call apart does: the launch's requirements are its own.
    Requirement('widened', lambda case: case.found.recipe or not case.widened,
                "a 16-bit product rounds once with its fp32 bias, XLA's widened product", row=INHERENT,
                kind='handoff'),
    Requirement('placement', lambda case: not case.found.recipe or case.same_placement,
                "the projections' kernels or biases carry different mesh placements, which one concatenated "
                "recipe operand cannot hold", row=INHERENT, kind='handoff'),
    # One projection beside those riding it (an attention layer's gate, indexer, bias states and sinks beside
    # a packed query, key and value) joins only where a launch or the run's recipe takes them: a run naming
    # its projections joined names a join of several of its own, which one projection is already (rows
    # 21696, 21737).
    Requirement('ridden', lambda case: case.core > 1 or case.found.recipe or case.route is not None,
                "one projection's product beside those that ride it, which no launch takes side by side",
                row=INHERENT, kind='handoff'),
    Requirement('grouped',
                lambda case: (case.found.recipe or not case.named
                              or forced(Choice.GROUPED_MATMUL) in (None, 'rime')),
                lambda case: (f"grouped_matmul {forced(Choice.GROUPED_MATMUL)!r} is named beside "
                              f"{case.choice and case.choice.value} 'joined', whose product runs Rime's "
                              "GEMMs"),
                row=INHERENT),
    Requirement('launched', lambda case: case.found.recipe or case.route is not None,
                lambda case: ("no launch takes the projections' product side by side, its forward or its "
                              "input gradient (`gemm_route.side_by_side`)"
                              + ("" if case.refused is None else f": {case.refused}")), row=INHERENT),
)
"""What one side-by-side product needs to stand in for the projections' own calls
(`projection_requirements`), what its columns share, and, last, a launch that takes it (head review of
4d6c7a69c F4: the launch asked before the structural refusals), or the run's recipe that takes them alike."""

JOINED = Kernel[BesideCase]('joined', BESIDE_SUPPORTS, portable=True)
"""The projections side by side: one recipe product of them, or one launch of their product."""


def _preferred_beside(case: BesideCase) -> str:
    """The projections side by side (`JOINED`) where it takes them (the run's recipe, or a launch,
    `BesideCase.route`, asked last after what its columns share), else each its own call (`apart`): no
    launch takes a pair today."""
    return JOINED.name if JOINED.refused(case) is None else 'apart'


BESIDES = {choice: Op(choice, (JOINED, Kernel[BesideCase]('apart', (), generic=True, portable=True)),
                      preferred=_preferred_beside)
           for choice in (Choice.QKV, Choice.GATE_UP)}
"""The side-by-side product's selector of each choice a layer runs projections side by side for (an attention
layer's query, key and value; a gated MLP's gate and up): the projections side by side where every
requirement holds (a launch taking that product, or one recipe product of them), else each its own call."""


def _leaf_placement(layer: Dense, value: jax.Array, name: str, mesh: jax.sharding.AbstractMesh
                    ) -> tuple[jax.sharding.PartitionSpec | None, object]:
    """The leaf's `(explicit_spec, auto_column_axis)` so concatenated products never mix differently-sharded
    kernels or biases along axis -1. Reads Explicit placement from the operand and derives any Auto placement
    on an Auto-only sub-mesh so `Layout.leaf_spec` is never asked to validate an Explicit parameter axis."""
    explicit = explicit_placement(jax.typeof(value)) if mesh.explicit_axes else None
    spec = None if explicit is None else explicit.spec
    col = None
    if any(mesh.shape[axis] > 1 for axis in mesh.auto_axes):
        auto_mesh = (
            mesh if not mesh.explicit_axes else jax.sharding.AbstractMesh(
                tuple(mesh.shape[axis] for axis in mesh.auto_axes), mesh.auto_axes,
                axis_types=(jax.sharding.AxisType.Auto,) * len(mesh.auto_axes)))
        layout = placed_layout()
        path = kernel_path(layer)
        leaf_path = path if name == 'kernel' else (*path[:-1], jax.tree_util.DictKey(name))
        axes = (layer.kernel_axes if name == 'kernel'
                else None if layer.kernel_axes is None else layer.kernel_axes[-1:])
        raw = (layout.leaf_spec(auto_mesh, stored_path(leaf_path), value) if layout is not None
               else logical_spec(axes, value.shape, mesh=auto_mesh) if axes is not None
               else jax.sharding.PartitionSpec())
        col = spec_partitions(raw, value.ndim)[-1]
    return spec, col


def _same_operand_placement(layers: Sequence[Dense], kernels: Sequence[jax.Array],
                            biases: Sequence[jax.Array | None]) -> bool:
    """Whether `kernels` and any `biases` can be concatenated along axis -1 without sharding mismatches:
    Explicit axes must match identically across operands, and Auto axes must agree on axis -1."""
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty:
        return True
    kernel_keys = {_leaf_placement(layer, kernel, 'kernel', mesh)
                   for layer, kernel in zip(layers, kernels, strict=True)}
    if len(kernel_keys) > 1:
        return False
    bias_keys = {_leaf_placement(layer, bias, 'bias', mesh)
                 for layer, bias in zip(layers, biases, strict=True) if bias is not None}
    return len(bias_keys) <= 1


def joinable_beside(base: Sequence[nn.Module], extras: Sequence[nn.Module], x: jax.Array
                    ) -> tuple[nn.Module, ...]:
    """Extend `base` with each projection in `extras` that agrees with `base` in dtype, bias, precision,
    promotion, interception, recipe eligibility, and operand placement so adding an extra never disqualifies
    `base` or triggers a second selector call."""
    if not extras or not base or base[0].is_initializing() or not plain_denses(base):
        return tuple(base)
    base_found = projections_of(base, x.shape[-1])
    if (not base_found.held or base_found.leaves is None or base_found.intercepted
            or base_found.observed or base_found.recipe_apart):
        return tuple(base)
    kept: list[Dense] = list(base_found.leaves.layers)
    kernels: list[jax.Array] = list(base_found.leaves.kernels)
    biases: list[jax.Array | None] = list(base_found.leaves.stored)
    shapes = [kernel.shape for kernel in kernels]
    want_recipe = True if base_found.recipe else None
    for extra in extras:
        if not plain_denses((extra,)):
            continue
        found = projections_of((extra,), x.shape[-1])
        if (not found.dot_general or found.intercepted or found.observed
                or not found.held or found.leaves is None):
            continue
        layer = found.leaves.layers[0]
        kernel = found.leaves.kernels[0]
        bias = found.leaves.stored[0]
        if not (_agree((*kept, layer), widths=False) and layer.promote_dtype is promote_dtype):
            continue
        if recipe_joins((*shapes, kernel.shape)) is not want_recipe:
            continue
        if want_recipe is True and not _same_operand_placement(
                (*kept, layer), (*kernels, kernel), (*biases, bias)):
            continue
        kept.append(layer)
        kernels.append(kernel)
        biases.append(bias)
        shapes.append(kernel.shape)
    return tuple(kept)


def side_by_side_group(base: Sequence[nn.Module], extras: Sequence[nn.Module], x: jax.Array,
                       choice: Choice = Choice.QKV) -> dict[int, jax.Array] | None:
    """Run `joinable_beside(base, extras, x)` through `side_by_side` once, returning `{id(proj): out}` when
    joined, else None: `base` the join the call asks, the `extras` riding it (`BesideCase.core`)."""
    projs = joinable_beside(base, extras, x)
    if (plan := side_by_side(projs, x, choice, core=len(base))) is None:
        return None
    return {id(proj): out for proj, out in zip(projs, plan(), strict=True)}


def side_by_side(projections: Sequence[nn.Module], x: jax.Array, choice: Choice = Choice.QKV, *,
                 core: int | None = None) -> BesidePlan | Callable[[], tuple[jax.Array, ...]] | None:
    """Several projections of `x` side by side as `choice`'s selector admits them (`BESIDES`, `BesidePlan`:
    called, their outputs), else None, each its own call: one projection, or initialization, which creates
    each one's parameters through its own call, takes none. Where the run's low-precision recipe takes them
    alike, one recipe product of their kernels side by side (`concatenated_dense`), their input quantized once
    where each call apart quantized it again. The first `core` are the join the call asks, all by default
    (`BesideCase.core`)."""
    if len(projections) < 2 or projections[0].is_initializing() or not plain_denses(projections):
        return None
    case = BesideCase(projections, x, choice, core)
    if select(BESIDES[choice], case).kernel != 'joined':
        return None
    if case.found.recipe:
        return functools.partial(concatenated_dense, x, projections)
    return case.plan


def beside_dense(plan: BesidePlan) -> tuple[jax.Array, ...]:
    """The projections' outputs `plan` admitted, each its own, from one `gemm` of their columns side by side
    (`gemm.gemm`'s `beside`): its forward one launch where the grouped selector took it so as it admitted them
    (`plan.forward`, run as decided), else each product its own call; each bias added past its product as a
    Dense adds it (`precision.biased`). Where a mesh splits the rows alone, each device's rows are their own
    call (`_mapped`, `plan.placement`), as the selector asked of them. A named side-by-side product runs
    Rime's launches, its pullback too (`_launching`, `GROUPED.bound`)."""
    operands = prepared(plan.x, plan.leaves)

    def side_by_side(inputs, *kernels):
        rows = inputs.reshape(-1, inputs.shape[-1])
        with _launching(plan.named):
            outs = gemm.gemm(rows, kernels[0], beside=kernels[1:], out_dtype=inputs.dtype,
                             precision=plan.precision, selected=plan.forward)
        return tuple(out.reshape(*inputs.shape[:-1], out.shape[-1]) for out in outs)

    placement = None if plan.placement is None else plan.placement[:2]
    outs = _mapped(side_by_side, operands.inputs[0], operands.kernels, placement)
    return tuple(out if bias is None else biased(out, bias)
                 for out, bias in zip(outs, operands.biases, strict=True))
