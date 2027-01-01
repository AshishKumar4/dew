"""An expert layer under a quantization's rule: which of its grouped products one owns, and that product. Each
is JAX's `ragged_dot`, by which Qwix names it (`QuantizationRule.op_names`)."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax.typing import Dtype, PrecisionLike

from dew import quantization
from dew.mesh import STAGE_AXIS

from .copies import WideCopy
from .dense import PACKED_OWNER, WRAPPER_OWNER, refuse_rule, trained_rule, weight_rule
from .expert_exchange import ExchangeRows
from .expert_parameters import Layered
from .expert_routes import RowPlacement, global_positions, rows_over
from .kernels import formats, generation, selection
from .kernels._gemm import served
from .kernels.xla_products import ragged_placement
from .numerics import projection_role, refuse_recipe
from .precision import at_least_fp32, rounded_operand

if TYPE_CHECKING:
    from qwix._src.core.qarray import HowToQuantize


def ruled(kernels: Iterable) -> bool:
    """Whether a rule of the quantization training or serving the expert layer calling forms its grouped
    products (`dense.weight_rule`): Qwix then multiplies each of `kernels` on its own (`ruled_product`), a
    served one stored quantized as a Linear's kernel is (row 21493), and none by a launch or a fusion of the
    template's, whose kernel is no quantized one. Refused where the run's
    low-precision recipe takes the experts as well. A packed bank's product is its codes' own, a checkpoint's:
    a rule or a recipe over it would quantize a kernel, which they are not, so each is refused, as a Linear
    held as codes refuses them (`Dense._over_codes`). A grouped launch the run chooses by name
    (`generation.chosen`, `dew.kernels.use`) over experts a rule owns is refused, as a launch that does not
    take a call is (`selection.KernelRefused`), XLA's excepted, which the rule's product is. A bank stored
    quantized (`served_bank`) is the serving rule's wherever its products are read, a rule matching there or
    not: its product multiplies by the recipe it records (the serving provider's `_recorded`, as a served
    Linear's kernel does), never a float launch's (row 21804)."""
    matrices = [kernel.stack if isinstance(kernel, Layered) else kernel for kernel in kernels]
    packed = [matrix for matrix in matrices if isinstance(matrix, formats.PACKED_BANKS)]
    if packed:
        refuse_rule("an expert layer", "ragged_dot")
    owned = not packed and (weight_rule("ragged_dot") is not None
                            or any(isinstance(matrix, quantization.Annotated) for matrix in matrices))
    with projection_role("experts"):
        for matrix in packed or (matrices if owned else ()):
            refuse_recipe(PACKED_OWNER if packed else WRAPPER_OWNER, *matrix.shape[-2:])
    # The rule's product is XLA's ragged dot under Qwix: a grouped launch chosen by name takes none of it.
    choice = generation.Choice.GROUPED_MATMUL
    if owned and (named := generation.kernel_named(choice)) not in (None, "xla"):
        raise selection.KernelRefused(choice.value, named, selection.Refusal(
            "quantization_rule", "a quantization's rule over the experts forms their grouped products "
            "(Qwix's quantized ragged dot), which no template launch takes"))
    return owned


def rule_reads(dtype: Dtype, depths: Iterable[int]) -> tuple[bool, bool]:
    """What a rule's products of the expert layer calling read of their rows of `dtype` beside their values,
    over rows of each of `depths` columns (`qwix.grouped_reads`, from the config Qwix makes each product):
    whether any takes each group's tiles in the order of its rows' places, which a dispatch whose rows stand
    out of it then gives it (`placed_rows`), and whether any takes a statistic over each group's rows. Neither
    where no rule trains the layer."""
    if not trained_rule("ragged_dot"):
        return False, False
    from qwix import QtRule, grouped_reads

    from dew.nn.qwix_rules import qwix_rule

    rule = qwix_rule("ragged_dot")
    assert isinstance(rule, QtRule)  # what `trained_rule` holds
    each = [grouped_reads(rule, dtype, depth) for depth in sorted(set(depths))]
    return any(read.places for read in each), any(read.groups for read in each)


def held_places(held_rows: ExchangeRows | None, shape: tuple[int, ...], order: tuple[str, ...] | None,
                exchanged: tuple[str, ...] | None, dtype: Dtype, depths: Iterable[int],
                outer: RowPlacement) -> jax.Array | None:
    """The routed positions' places, each its row-major index among every position (`shape` those this device
    is handed, `expert_routes.global_positions`: of an enclosing map's, `outer`, where it splits them) laid
    out as the dispatch's rows (`held_rows`, None for rows standing as handed), where a rule's product takes
    its tiles in their order (`rule_reads`, over rows of `depths`) and the dispatch's rows stand out of it;
    None where they stand in it: no enclosing map splitting them (row 21633), each device's slice one run of
    it (`order`, `expert_routes.row_order`), a map lands each expert's rows in it, and an exchange over
    `exchanged` too where its axes run innermost in it, landing an expert's rows sender by sender."""
    split = any(axis != STAGE_AXIS for axis in outer.varying)
    if not split and order is not None and (exchanged is None
                                            or order[len(order) - len(exchanged):] == exchanged):
        return None
    if not rule_reads(dtype, depths)[0]:
        return None
    places = global_positions(shape, outer.varying)
    return places if held_rows is None else held_rows.lay(places)


def slot_places(places: jax.Array, top_k: int) -> jax.Array:
    """Each slot's place in the routed positions' order, `places` the positions' (`held_places`): its
    position's, then its own among the position's, as one device's slots stand before they are sorted."""
    return (places.reshape(-1, 1) * top_k + jnp.arange(top_k, dtype=places.dtype)).ravel()


def ruled_map[Out](mapped: Callable[..., Out], mesh: jax.sharding.AbstractMesh, manual: Iterable[str],
                   out_specs) -> Callable[..., Out]:
    """A dispatch's map (`mapped(*operands, mesh=...)`, holding the `manual` axes of `mesh`, its outputs
    `out_specs`) as a rule's products take it: a rule's product states no placement, which JAX infers for no
    ragged dot over Explicit axes (`ruled_product`), and JAX differentiates no automatic region inside a
    partly manual map that reads an integer placed on Explicit axes (the groups' sizes), so where a rule
    forms the layer's products, training or serving it (`dense.weight_rule`), the map runs with the Explicit
    axes it does not hold automatic, over the mesh it sees there, its outputs placed by those it holds."""
    free = tuple(axis for axis in mesh.explicit_axes if axis not in set(manual))
    if not free or weight_rule("ragged_dot") is None:
        return mapped
    return jax.sharding.auto_axes(axes=free, out_sharding=out_specs)(
        lambda *operands: mapped(*operands, mesh=jax.sharding.get_abstract_mesh()))


_PLACES: contextvars.ContextVar[jax.Array | None] = contextvars.ContextVar(
    "dew_expert_row_places", default=None)


@contextlib.contextmanager
def placed_rows(places: jax.Array | None) -> Iterator[None]:
    """Within the block, the places of the expert-sorted rows a dispatch projects in the routed positions'
    order (`moe._dispatched`), where its rows stand out of it, which a rule's product takes as its rows'
    (`ruled_product`): set and read within one trace of the dispatch's projection; None where they stand in
    it."""
    token = _PLACES.set(places)
    try:
        yield
    finally:
        _PLACES.reset(token)


def row_places() -> jax.Array | None:
    """The places of the rows the dispatch's projection is handed (`placed_rows`), None where they stand in
    the routed positions' order: what a map handing each device some of them hands it beside them
    (`own_experts.OwnExperts`)."""
    return _PLACES.get()


@contextlib.contextmanager
def parted_rows(parts: int) -> Iterator[None]:
    """Within the block, each of the dispatch's rows stands as `parts` rows in turn (`coded_experts`' values
    and the part rounded off them): each part at its row's place, after its row's earlier parts."""
    places = _PLACES.get()
    with placed_rows(None if places is None else (places[:, None] * parts
                                                  + jnp.arange(parts, dtype=places.dtype)).reshape(-1)):
        yield


def served_bank(bank, store: Callable[[jax.Array, HowToQuantize], quantization.Annotated]):
    """`bank`, an expert layer's float matrices `[experts, in, out]` as its declaring module reads them, as
    the serving rule over the expert layer calling stores them (Qwix's post-training quantization: a rule that
    quantizes weights, `dense.weight_rule`, of no training, `trained_rule`), read where its products read
    their rule, so the rule that stores a bank is the one that forms its products: `store(bank, how)`, the
    bank stored quantized by Qwix's recipe `how` in its parameter's place where its module declares it
    (`quantization.stored_quantized`, `moe.ExpertLinear.served`), each expert's matrix by its own columns,
    tiled along its depth where the rule tiles, as Qwix 0.1.8.post13's grouped product stores one it finds
    (`PtqProvider.ragged_dot`) and a Linear's product stores its kernel (row 21493: a served mixture's experts
    stayed in float). `bank` itself elsewhere: no such rule, or a bank held otherwise (stored quantized
    already, as a served layer reads it; packed; read in place, `Layered`)."""
    rule = weight_rule("ragged_dot")
    if not isinstance(bank, jax.Array) or rule is None or trained_rule("ragged_dot"):
        return bank
    from qwix._src.core import dot_general

    # A group's matrix contracts its rows' depth: its group and its columns are channels.
    return store(bank, dot_general.get_how_to_quantize(
        dimension_numbers=(((1,), (1,)), ((), ())), ndims=(2, bank.ndim), for_lhs=False,
        qtype=rule.weight_qtype, tile_size=rule.tile_size, calibration_method=rule.weight_calibration_method))


def _weights_alone() -> bool:
    """Whether the rule over the expert layer calling forms a served bank's products of its values and the
    rows as given: a serving rule quantizing weights alone, or none matching the bank, which multiplies by
    the recipe it records, its activations unquantized (the serving provider's `_recorded`)."""
    rule = weight_rule("ragged_dot")
    return rule is None or (not trained_rule("ragged_dot") and rule.act_qtype is None)


def stored_bank(kernel: jax.Array | formats.PackedBank | WideCopy | Layered
                ) -> quantization.Annotated | Layered | None:
    """`kernel` where it is a served bank (stored quantized, `served_bank`), which the rule's product reads as
    stored (`ruled_product`): the layer's own, or a decode's run's stack of them held whole beside the layer
    read (`Layered`, `expert_parameters.experts_apart`); None for any other."""
    stack = kernel.stack if isinstance(kernel, Layered) else kernel
    if not isinstance(stack, quantization.Annotated):
        return None
    return kernel if isinstance(kernel, Layered) else stack


def ruled_product(rows: jax.Array, matrices: jax.Array | quantization.Annotated | Layered,
                  group_sizes: jax.Array, compute: Dtype, precision: PrecisionLike, *,
                  bias: jax.Array | None = None, row_scales: jax.Array | None = None,
                  wide: bool = False) -> jax.Array:
    """`moe.expert_projection` of the expert-sorted `rows` `[rows, in]` through `matrices` `[experts, in,
    out]` as the rule over the layer quantizes it: each expert's rows and matrix as a Dense's under that rule,
    both quantized from `compute`, as a Dense's operands are, its sums, in at least fp32, times `row_scales`
    and plus `bias` before their one rounding. A row past the groups adds nothing, in the product or in a
    statistic of it. A served bank (stored quantized, `served_bank`) is read as stored, its scales in
    `compute`, as a served Linear's kernel's are (`quantization`'s serving provider's `promote_dtype`); a
    decode's run's stack of them (`Layered`, `stored_bank`) at its layer where the stack holds it, on Rime's
    GEMM where a rule weighing weights alone forms the product and the GEMM reads the bank
    (`served.served_product`: a column's scale each, no zero point), else its layer's matrices cut out."""
    work = at_least_fp32(compute)
    whole: tuple[quantization.Annotated, jax.Array] | None = None
    bank: jax.Array | quantization.Annotated
    if isinstance(matrices, Layered):
        stack, layer = matrices.stack, matrices.layer
        assert isinstance(stack, quantization.Annotated)  # what `stored_bank` hands on
        whole, bank = (stack, layer), jax.tree.map(lambda leaf: leaf[layer], stack)
    else:
        bank = matrices
    if isinstance(bank, jax.Array):
        weights, values = jnp.asarray(bank, compute), bank
    else:
        weights, values = quantization.quantized_in(bank, compute), bank.array.qvalue
    groups = jnp.searchsorted(jnp.cumsum(group_sizes), jnp.arange(rows.shape[0]), side='right')
    held = (groups < values.shape[0])[:, None]
    # The rows' places in the routed positions' order where they stand out of it (`placed_rows`), Qwix's
    # tiles of a group's rows taken in it.
    places = _PLACES.get()

    # Qwix's provider, intercepting JAX's ragged dot, takes the rows' places and the manual axes they are
    # split over beside JAX's options.
    intercepted: Callable[..., jax.Array] = jax.lax.ragged_dot
    # An expert's rows on every device an enclosing map or the dispatch split them over but its exchange's,
    # whose devices hold other experts: each statistic over them all, as a Dense's over its batch.
    over = rows_over()

    def product(rows: jax.Array, matrices: jax.Array | quantization.Annotated, group_sizes: jax.Array,
                *places: jax.Array) -> jax.Array:
        stated = {**({"row_ordinals": places[0]} if places else {}),
                  **({"rows_split_over": over} if over else {})}
        return intercepted(rows, matrices, group_sizes, precision=precision, preferred_element_type=work,
                           **stated)

    operands = (jnp.where(held, jnp.asarray(rows, compute), 0), weights, group_sizes,
                *(() if places is None else (places,)))
    placed = ragged_placement(((rows, 0), (values, -1)), group_sizes)
    # A decode's stack's layer read where the stack holds it, where the rule weighs weights alone, whose
    # product Qwix forms of the bank's values as the rows are given, and the bank holds no zero point.
    in_place = (None if whole is None or whole[0].array.zero_point is not None or not _weights_alone() else
                served.served_product(operands[0], whole[0].array.qvalue, whole[0].array.scale, whole[1],
                                      group_sizes, compute))
    if in_place is not None:
        sums = in_place
    elif placed is None:
        sums = product(*operands)
    else:
        # On a mesh with Explicit axes JAX infers no ragged dot's placement, and the rule's products (its
        # gradients' and its scales' among them) state none: they run with those axes automatic, each
        # statistic over all of its group's rows wherever they lie, the sums placed where the product lands.
        ambient = jax.sharding.get_abstract_mesh()
        mesh = ambient if not ambient.empty else (
            placed.mesh.abstract_mesh if isinstance(placed.mesh, jax.sharding.Mesh) else placed.mesh)
        with jax.sharding.use_abstract_mesh(mesh) if ambient.empty else contextlib.nullcontext():
            sums = jax.sharding.auto_axes(axes=mesh.explicit_axes,
                                          out_sharding=placed if ambient.empty else placed.spec)(product)(
                *operands)
    if row_scales is not None:
        sums = sums * row_scales[:, None]
    if bias is not None:
        added = jnp.asarray(rounded_operand(bias, compute)).astype(work)
        sums = sums + added[jnp.minimum(groups, values.shape[0] - 1)]
    return jnp.where(held, sums, 0).astype(work if wide else compute)
