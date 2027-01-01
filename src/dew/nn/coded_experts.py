"""An expert layer whose products read their input rows rounded to the narrow format its release declares
(`coded_rows`): the tokens once for the gate and up projections, whichever experts read them, and the hidden
activation for the down projection. The layer's other products are `dew.nn.moe`'s, which runs this one where
its `input_format` names a format."""

from __future__ import annotations

import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.mesh import LogicalAxes
from dew.nn.activations import GatedActivation, gated_hook, gated_product, relu2, swiglu_clamped
from dew.nn.coded_rows import (
    CodedRows,
    ExpertForms,
    RoundedRows,
    codes_take,
    expert_projections,
    formed_in,
    fp8_bank_product,
    fp8_share,
    projection_form,
)
from dew.nn.derivatives import Realization, Statement, bind, straight_through
from dew.nn.expert_parameters import EXPERT_AXES, Layered, at_layer, recipe_takes_experts
from dew.nn.expert_routes import Gathered, _scattered, gathered
from dew.nn.expert_rules import parted_rows, ruled
from dew.nn.expert_shares import (
    block_shares,
    gated_shares,
    on_shares,
    summed_landed,
    summed_shares,
    whole_blocks,
)
from dew.nn.gated_mlp import named_gated_product, separate_activation
from dew.nn.kernels import coded_launches, formats, generation, grouped_matmul
from dew.nn.kernels._gemm.declared import held_values
from dew.nn.kernels.combined import Combined
from dew.nn.kernels.grouped_rows import gather_rows
from dew.nn.kernels.product import MXFP8, SCALE_DEPTH, packed_declared
from dew.nn.moe import (
    Adapters,
    _computed,
    _ExpertKernel,
    _gated_on_shares,
    _named,
    _plain_rows,
    adapted_rows,
    expert_projection,
)
from dew.nn.numerics import projection_role, refuse_recipe
from dew.nn.precision import at_least_fp32, widened
from dew.nn.residuals import Residual


def _coded_projection(rounded: RoundedRows, table: Gathered | None, kernel: _ExpertKernel | Layered,
                      name: str, *, group_sizes: jax.Array, compute: Dtype, implementation: str,
                      precision: PrecisionLike, owned: bool, scatter: jax.Array | Combined | None = None,
                      partial: tuple[str, ...] = ()) -> jax.Array:
    """`expert_projection` `name`'s of the `rounded` rows, those `table` reads where given: each row's sums
    times its own scale, or the sums of its values' two parts added (`CodedRows.rest`), which its expert
    reads as two rows of its own, before their one rounding; or, of an FP8 release's own codes, the product
    of the codes (`fp8_bank_product`), each device's over its share where a mesh splits the bank, where the
    rows' blocks are its steps (`coded_rows.codes_take`), else the rows' values by the release's values,
    decoded whole (`_release_values`) for that product alone, inside it and again inside its derivative
    (`declared.held_values`), which holds the release's codes, never their values. Under a declared
    arithmetic the codes' products are not (`product.packed_declared`), the rows' values whole
    (`_realized`)."""
    stack = kernel.stack if isinstance(kernel, Layered) else kernel
    if isinstance(stack, formats.Fp8Bank):
        if codes_take(rounded.form, stack.shape[-2]):
            with _named(implementation):
                return fp8_experts_product(rounded, table, kernel, EXPERT_AXES[name], group_sizes, precision,
                                           scatter=scatter)
        options = {'group_sizes': group_sizes, 'compute': compute, 'implementation': implementation,
                   'precision': precision, 'owned': owned, 'scatter': scatter, 'partial': partial}

        def product(rows: jax.Array, values: jax.Array) -> jax.Array:
            return _coded_projection(RoundedRows(rows, rounded.form, rounded.compute), table, values, name,
                                     **options)

        release = stack.layer(kernel.layer) if isinstance(kernel, Layered) else stack
        return held_values(product, rounded.x, release,
                           functools.partial(_release_values, compute=compute, precision=precision))
    coded = rounded.values
    project = functools.partial(expert_projection, dtype=compute, precision=precision,
                                implementation=implementation, weight_axes=EXPERT_AXES[name], owned=owned)

    def scaled(x, coded, table, kernel, sizes, landed) -> jax.Array:
        del x
        by = coded.scales if coded.scales is None or table is None else coded.scales[gather_rows(table.rows)]
        return project(coded.values if table is None else dataclasses.replace(table, tokens=coded.values),
                       kernel, sizes,
                       scatter=landed, row_scales=by, partial=partial)

    def plain(x, coded, table, kernel, sizes, landed) -> jax.Array:
        del coded
        return project(x if table is None else dataclasses.replace(table, tokens=x), kernel, sizes,
                       scatter=landed,
                       partial=partial)

    if packed_declared(precision, compute) is not None:
        # A declared arithmetic its codes' products are not multiplies the rows' values whole (`_realized`),
        # kept wide into the product as a packed bank's are (`gemm.nvfp4_product`), its sums rounded once
        # after: a live bank's gradient reads the values the product multiplied, and the rows' passes their
        # rounding straight through whole, the coded values holding none.
        values = straight_through(rounded.x.astype(jnp.float32), _realized(coded))
        out = expert_projection(
            values if table is None else dataclasses.replace(table, tokens=values), kernel,
                                group_sizes, dtype=at_least_fp32(compute), precision=precision,
                                implementation=implementation, weight_axes=EXPERT_AXES[name], wide=True,
                                partial=partial, owned=owned)
        return _scattered(out.astype(compute), scatter)
    if coded.rest is None:
        if coded.scales is None or not isinstance(stack, formats.PACKED_BANKS):
            return scaled(rounded.x, coded, table, kernel, group_sizes, scatter)
        # A frozen bank's product of rounded rows moves as the rows' own does: a rounding passed straight
        # through, the scale it divides by and the sums take again are one, and neither rounds a cotangent.
        # The combine stays past it, as such a product's does (`_sums_after`): its weights move by the rows
        # it weighs.
        combined = isinstance(scatter, Combined)
        out = bind(Statement("test_an_expert_layer_rounds_its_inputs_as_vllm_does", meaning=plain),
                   Realization(scaled))(rounded.x, coded, table, kernel, group_sizes,
                                        None if combined else scatter)
        return _scattered(out, scatter) if combined else out
    both = jnp.stack([coded.values, coded.rest], axis=1).reshape(-1, coded.values.shape[-1])
    with parted_rows(2):
        if table is None:
            parts = project(both, kernel, 2 * group_sizes, wide=True)
        else:
            rows = gather_rows(table.rows)
            parts = project(Gathered(
                both, (2 * rows[:, None] + jnp.arange(2, dtype=rows.dtype)).reshape(-1), None),
                kernel, 2 * group_sizes, wide=True)
    return _scattered((parts[0::2] + parts[1::2]).astype(compute), scatter)


def _release_values(bank: formats.Fp8Bank, *, compute: Dtype, precision: PrecisionLike) -> jax.Array:
    """An FP8 release's bank (a stack's at its layer) as the rows it takes no steps of multiply it: its
    values whole, as it lies where its placement laid it for its shares (`Fp8Bank.unlaid`), before any share
    of them is taken, so an axis splits them at any input as a dense bank's (`expert_shares.bank_shares`):
    in bfloat16, as a product of rows no FP8 rounds reads them (`Fp8Bank.stage_values`), in fp32 under a
    declared arithmetic (`product.packed_declared`); a release's, which no gradient reaches."""
    declared = packed_declared(precision, compute) is not None
    return jax.lax.stop_gradient(bank.unlaid().decoded(jnp.float32 if declared else jnp.bfloat16))


def _realized(coded: CodedRows) -> jax.Array:
    """Coded rows' values whole, in fp32: each entry's codes' value and the rest beside it, times its row's
    scale (`CodedRows`)."""
    values = coded.values.astype(jnp.float32)
    values = values if coded.rest is None else values + coded.rest.astype(jnp.float32)
    return values if coded.scales is None else values * coded.scales[..., None]


def fp8_experts_product(rounded: RoundedRows, table: Gathered | None, kernel: _ExpertKernel | Layered,
                        axes: LogicalAxes, group_sizes: jax.Array, precision: PrecisionLike = None,
                        scatter: jax.Array | Combined | None = None) -> jax.Array:
    """The `rounded` rows' product with an FP8 release's bank `kernel`, a scanned run's from its layer's first
    matrix on. Where mesh axes split the bank, each device codes and multiplies its share of the rows
    (`coded_rows.fp8_share`), and the shares' fp32 sums are added before their one rounding, as their parts of
    the rows' gradient are; a bank split another way (its experts) leaves the product to its selector over the
    whole (`fp8_bank_product`), each product the one the layer's `precision` declares, a declaration whose
    sums no parts of a split depth add up to taking the depth whole on every device (row 21624), its layer
    admitted already (`coded_experts`); its rows landed as `scatter` says, the shares' sums combined into
    their tokens first where that moves fewer bytes (`expert_shares.summed_landed`)."""
    compute = rounded.compute

    def matrices(held, groups: int) -> tuple[formats.Fp8Bank, jax.Array | None]:
        bank, first = (held.stack, held.layer * groups) if isinstance(held, Layered) else (held, None)
        assert isinstance(bank, formats.Fp8Bank)
        return dataclasses.replace(bank, codes=bank.codes.reshape(-1, *bank.codes.shape[-2:]),
                                   scales=bank.scales.reshape(-1, *bank.scales.shape[-2:])), first

    shares = block_shares(kernel, axes, SCALE_DEPTH, precision=precision)
    if shares is None:
        bank, first = matrices(kernel, group_sizes.shape[0])
        return _scattered(fp8_bank_product(
            rounded.x, rounded.codes, bank, group_sizes, first=first, out_dtype=compute,
            table=None if table is None else gather_rows(table.rows), precision=precision), scatter)
    depth = shares.depth

    def shared(x, kernels, sizes, landed, bias) -> jax.Array:
        del bias
        tokens, rows = (x.tokens, gather_rows(x.rows)) if isinstance(x, Gathered) else (x, None)
        (held,) = kernels
        if (shares.cut and isinstance(held, Layered) and isinstance(held.stack, formats.Fp8Bank)
                and held.stack.laid is None):
            # A share laid anew (`fp8_share`): its own layer's matrices alone. A stack its placement laid
            # (`Fp8Bank.laid`) is read at its layer where it lies.
            held = held.stack.layer(held.layer)
        bank, first = matrices(held, sizes.shape[0])
        own, codes, bank = fp8_share(tokens, rounded.form, compute, bank, depth)
        out = fp8_bank_product(own, codes, bank, sizes, table=rows, first=first,
                               out_dtype=at_least_fp32(compute) if depth else compute, precision=precision)
        return summed_landed(out, depth, compute, landed)

    x = rounded.x if table is None else dataclasses.replace(table, tokens=rounded.x)
    return on_shares(shared, (shares,), x, (kernel,), group_sizes, scatter)


def coded_experts(x: jax.Array | Gathered | formats.MxFp8, kernels: tuple, group_sizes: jax.Array,
                  compute: Dtype, implementation: str, precision: PrecisionLike, activation: GatedActivation,
                  limit: float | None, forms: ExpertForms, scatter: jax.Array | Combined | None = None,
                  adapted: Adapters | None = None, *, partial: tuple[str, ...] = ()) -> jax.Array:
    """`_coded_experts`, the layer admitted once first, its packed banks whole by its dispatch
    (`expert_parameters.admitted_banks`): a quantization's rule over its grouped products or a recipe over
    its packed banks (`expert_rules.ruled`), or a recipe taking a projection whose rows the release rounds, is
    refused before any realization is chosen, the launches over the codes taking none of them, the layer's
    own `implementation` naming its products first (`moe._named`), as each product's own check reads it."""
    with _named(implementation):
        owned = ruled(kernels)
    with projection_role("experts"):
        for name, kernel in zip(expert_projections(activation), kernels, strict=True):
            stack = kernel.stack if isinstance(kernel, Layered) else kernel
            if projection_form(forms, name) is not None and recipe_takes_experts(stack):
                refuse_recipe(f"the mixture's expert_inputs ({forms})", *stack.shape[-2:])
    return _coded_experts(x, kernels, group_sizes, compute, implementation, precision, activation, limit,
                          forms, scatter, adapted, owned=owned, partial=partial)


def _coded_experts(x: jax.Array | Gathered | formats.MxFp8, kernels: tuple, group_sizes: jax.Array,
                   compute: Dtype, implementation: str, precision: PrecisionLike, activation: GatedActivation,
                   limit: float | None, forms: ExpertForms, scatter: jax.Array | Combined | None = None,
                   adapted: Adapters | None = None, *, owned: bool,
                   partial: tuple[str, ...] = ()) -> jax.Array:
    """An expert MLP's output of `x`'s expert-sorted rows where each product reads its rows rounded to its
    projection's format of `forms` (`coded_rows.projection_form`, `coded_rows.coded_rows`), as they are where
    its release leaves that projection: the tokens once a format for the gate and up projections, whichever
    experts read them, and the hidden activation for the down projection, formed as wide as its release forms
    it (`formed_in`) and rounded once to `compute`, each product's sums taking its rows' scales before their
    one rounding. The hidden rows `x` states routing weights of (`Gathered.weights`) take them before that
    rounding. An adapter's update reads the rows as they are. Its arguments else `gated_experts`', `kernels` a
    gated MLP's three or a `relu2` one's two. Where banks packed in the rows' one format (every projection's)
    and a GPU's launches take the codes themselves (`coded_launches`), they multiply those, their meaning the
    products of the rows' values (`_valued_experts`), whose every product runs apart: a run naming the grouped
    products apart is answered there, no launch planned, each product then its own selector's
    (`generation.consumed`), as the layer's own `implementation` names them first (`moe._named`). Where a mesh
    splits MXFP8 banks into shares of whole blocks of the hidden features, each device runs the layer over its
    own (`_block_shares`), `partial` there the axes the down product's sums are added over. Its layer
    admitted already (`coded_experts`), `owned` whether a quantization's rule forms its products."""
    plain = _plain_rows(x, compute)
    if adapted is None and forms == "mxfp8" and (shares := _block_shares(kernels, precision)) is not None:
        def own(x, gate, up, down, sizes, compute, implementation, precision, activation, limit, landed, *,
                adapted, partial, owned) -> jax.Array:
            return _coded_experts(x, (gate, up, down), sizes, compute, implementation, precision, activation,
                                  limit, forms, landed, adapted, owned=owned, partial=partial)

        gate, up, down = kernels
        return _gated_on_shares(shares, plain, gate, up, down, group_sizes, compute, implementation,
                                precision, activation, limit, scatter, adapted=None, partial=partial,
                                owned=owned, run=own)
    rows = plain if isinstance(plain, Gathered) and plain.scales is None else gathered(plain)
    table, source = (rows, rows.tokens) if isinstance(rows, Gathered) else (None, rows)
    source = source.astype(compute)
    by = x.weights if isinstance(x, Gathered) else None
    valued = functools.partial(_valued_experts, compute=compute, implementation=implementation,
                               precision=precision, activation=activation, limit=limit, forms=forms,
                               owned=owned, partial=partial)

    def meaning(tokens, routes, weights, sizes, first, banks) -> jax.Array:
        held = banks if first is None else tuple(Layered(bank, first // bank.shape[1]) for bank in banks)
        read = None if routes is None else Gathered(tokens, routes.rows, None, by_token=routes.by_token)
        return valued(tokens, read, weights, held, sizes)

    with _named(implementation):
        # A run naming the grouped products apart names the layer's composition, which its value route is
        # (its gate, up and down each a product of its own): answered here, no launch of the layer planned,
        # each product then its own selector's (`generation.consumed`).
        apart = generation.kernel_named(generation.Choice.GROUPED_MATMUL) == grouped_matmul.APART.name
    # The launches code the rows once in one format, every projection's alike.
    gated = len(kernels) == 3 and not separate_activation(activation)
    if adapted is None and isinstance(forms, str) and gated and not apart:
        # The launches read every bank at one layer of its stack, or each bank whole: a map's read may keep
        # one in place and slice another (`expert_parameters._read_parameter`, a bank held whole beside one
        # its experts split), each then read whole.
        layered = all(isinstance(kernel, Layered) for kernel in kernels)
        with projection_role("experts"), _named(implementation):
            served = coded_launches.launches(
                forms, gated_hook(activation, limit), source,
                None if table is None else coded_launches.Routes(gather_rows(table.rows), table.by_token),
                by, group_sizes, kernels[-1].layer if layered else None,
                tuple(kernel.stack if layered else at_layer(kernel) for kernel in kernels), meaning,
                precision=precision,
                summed=functools.partial(summed_shares, axes=partial, dtype=compute) if partial else None)
        if served is not None:
            return checkpoint_name(_scattered(_computed(served(), compute), scatter), Residual.DOWN_PROJ)
    with generation.consumed(generation.Choice.GROUPED_MATMUL) if apart else contextlib.nullcontext():
        return valued(source, table, by, kernels, group_sizes, scatter=scatter, adapted=adapted, given=x)


def _block_shares(kernels: tuple, precision: PrecisionLike) -> tuple | None:
    """How a mesh splits a gated layer's MXFP8 banks where each device's share of the hidden features is whole
    blocks of the format, each coded under a scale of its own whatever the others hold
    (`expert_shares.gated_shares`, its products declared at `precision`); None elsewhere. An NVFP4 row's codes
    follow the largest of its whole hidden row, which no share holds."""
    stacks = [kernel.stack if isinstance(kernel, Layered) else kernel for kernel in kernels]
    if len(kernels) != 3 or not all(isinstance(stack, formats.MxFp8Bank) for stack in stacks):
        return None
    shares = gated_shares(*kernels, precision=precision)
    if shares is None or not shares[-1].depth:
        return None
    return shares if whole_blocks(shares[-1], stacks[-1].shape[-2], MXFP8.depth) else None


def _valued_experts(source: jax.Array, table: Gathered | None, by: jax.Array | None, kernels: tuple,
                    group_sizes: jax.Array, *, compute: Dtype, implementation: str, precision: PrecisionLike,
                    activation: GatedActivation, limit: float | None, forms: ExpertForms, owned: bool,
                    scatter: jax.Array | Combined | None = None, adapted: Adapters | None = None,
                    given: jax.Array | Gathered | formats.MxFp8 | None = None,
                    partial: tuple[str, ...] = ()) -> jax.Array:
    """`coded_experts` over its rows' values, in every differentiation mode: the rows `source`, or those
    `table` reads of them, rounded once a format for their products and read as they are by a projection its
    release leaves (`coded_rows.projection_form`), the hidden rows times their routing weights `by` where
    given. An adapter's update (`adapted`) reads the rows as the layer was `given` them; `owned` whether a
    quantization's rule forms its products, as the layer was admitted."""
    *opening, down = kernels
    project = functools.partial(_coded_projection, group_sizes=group_sizes, compute=compute,
                                implementation=implementation, precision=precision, owned=owned)
    names = (Residual.UP_PROJ,) if len(opening) == 1 else (Residual.GATE_PROJ, Residual.UP_PROJ)
    axes = ('up_proj',) if len(opening) == 1 else ('gate_proj', 'up_proj')
    # The tokens rounded once to each format the gate and up projections read them in, read wide, so the
    # products' cotangents of them add before their one rounding to the tokens' dtype.
    opening_forms = {projection_form(forms, name) for name in axes}
    wide = widened(source)
    tokens = {form: RoundedRows(wide, form, compute) for form in opening_forms if form is not None}

    def opened(name: str, kernel) -> jax.Array:
        form = projection_form(forms, name)
        if form is None:
            read = source if table is None else dataclasses.replace(table, tokens=source)
            return expert_projection(read, kernel, group_sizes, compute, implementation, precision,
                                     weight_axes=EXPERT_AXES[name], owned=owned)
        return project(tokens[form], table, kernel, name)

    made = tuple(_computed(opened(name, kernel), compute) for name, kernel in zip(axes, opening, strict=True))
    if adapted is not None:
        assert given is not None, "an adapted layer states the rows it was given"
        made = (adapted.paired(given, (made[0], made[1])) if len(made) == 2
                else (adapted.added(0, given, made[0]),))
    made = tuple(checkpoint_name(each, name) for each, name in zip(made, names, strict=True))

    def activated(*made: jax.Array) -> jax.Array:
        return (relu2(*made) if len(made) == 1
                else gated_product(activation)(*swiglu_clamped(made[0], made[1], limit)))

    lowered = projection_form(forms, 'down_proj')
    hidden = activated(*(each.astype(formed_in(lowered, compute)) for each in made))
    hidden = (hidden if by is None else hidden * by[:, None].astype(hidden.dtype)).astype(compute)
    hidden = hidden if len(made) == 1 else named_gated_product(hidden)

    def down_rows(landed: jax.Array | Combined | None) -> jax.Array:
        if lowered is None:
            return expert_projection(hidden, down, group_sizes, compute, implementation, precision,
                                     scatter=landed, weight_axes=EXPERT_AXES['down_proj'], partial=partial,
                                     owned=owned)
        return project(RoundedRows(hidden, lowered, compute), None, down, 'down_proj', scatter=landed,
                       partial=partial)

    out = _computed(adapted_rows(adapted, len(opening), hidden, down_rows, scatter, partial=partial), compute,
                    scatter)
    return checkpoint_name(out, Residual.DOWN_PROJ)
