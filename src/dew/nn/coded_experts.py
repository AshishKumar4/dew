"""An expert layer whose products read their input rows rounded to the narrow format its release declares
(`coded_rows`): the tokens once for the gate and up projections, whichever experts read them, and the hidden
activation for the down projection. The layer's other products are `dew.nn.moe`'s, which runs this one where
its `input_format` names a format."""

from __future__ import annotations

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.mesh import LogicalAxes
from dew.nn.activations import GatedActivation, Situ, gated_hook, gated_product, relu2, swiglu_clamped
from dew.nn.coded_rows import RoundedRows, coded_from, fp8_bank_product
from dew.nn.expert_parameters import EXPERT_AXES, Layered
from dew.nn.expert_routes import Gathered, _scattered, gathered
from dew.nn.expert_shares import bank_shares, on_shares, summed_shares
from dew.nn.fake_quant import fp8_row_blocks
from dew.nn.gated_mlp import named_gated_product, separate_activation
from dew.nn.kernels import coded_launches, formats
from dew.nn.kernels.combined import Combined
from dew.nn.kernels.product import SCALE_DEPTH
from dew.nn.moe import (
    Adapters,
    _computed,
    _ExpertKernel,
    _named,
    _plain_rows,
    adapted_rows,
    expert_projection,
)
from dew.nn.numerics import projection_role
from dew.nn.residuals import Residual


def _coded_projection(rounded: RoundedRows, table: Gathered | None, kernel: _ExpertKernel | Layered,
                      name: str, *, group_sizes: jax.Array, compute: Dtype, implementation: str,
                      precision: PrecisionLike, scatter: jax.Array | Combined | None = None) -> jax.Array:
    """`expert_projection` `name`'s of the `rounded` rows, those `table` reads where given: each row's sums
    times its own scale, or the sums of its values' two parts added (`CodedRows.rest`), which its expert
    reads as two rows of its own, before their one rounding; or, of an FP8 release's own codes, the product
    of the codes (`fp8_bank_product`), each device's over its share where a mesh splits the bank."""
    if isinstance(kernel.stack if isinstance(kernel, Layered) else kernel, formats.Fp8Bank):
        with _named(implementation):
            out = _fp8_experts(rounded, table, kernel, EXPERT_AXES[name], group_sizes)
        return _scattered(out, scatter)
    coded = rounded.values
    project = functools.partial(expert_projection, kernel=kernel, dtype=compute, precision=precision,
                                implementation=implementation, weight_axes=EXPERT_AXES[name])
    if coded.rest is None:
        by = coded.scales if coded.scales is None or table is None else coded.scales[table.rows]
        return project(coded.values if table is None else table._replace(tokens=coded.values),
                       group_sizes=group_sizes, scatter=scatter, row_scales=by)
    both = jnp.stack([coded.values, coded.rest], axis=1).reshape(-1, coded.values.shape[-1])
    parts = project(both if table is None else Gathered(
        both, (2 * table.rows[:, None] + jnp.arange(2, dtype=table.rows.dtype)).reshape(-1), None),
        group_sizes=2 * group_sizes, wide=True)
    return _scattered((parts[0::2] + parts[1::2]).astype(compute), scatter)


def _fp8_experts(rounded: RoundedRows, table: Gathered | None, kernel: _ExpertKernel | Layered,
                 axes: LogicalAxes, group_sizes: jax.Array) -> jax.Array:
    """The `rounded` rows' product with an FP8 release's bank `kernel`, a scanned run's from its layer's first
    matrix on. Where mesh axes split the bank into shares of whole steps of 128 inputs and whole blocks of the
    rows' own format, each device codes and multiplies its share of the rows, a block's scale its own
    channels' alone, and the shares' fp32 sums are added before their one rounding; any other split leaves
    the product to XLA's (`fp8_bank_product`)."""
    compute = rounded.compute

    def product(rows: RoundedRows, held, table, sizes, wide: bool) -> jax.Array:
        bank, first = (held.stack, held.layer * sizes.shape[0]) if isinstance(held, Layered) else (held, None)
        assert isinstance(bank, formats.Fp8Bank)
        flat = dataclasses.replace(bank, codes=bank.codes.reshape(-1, *bank.codes.shape[-2:]),
                                   scales=bank.scales.reshape(-1, *bank.scales.shape[-2:]))
        return fp8_bank_product(rows.x, rows.codes, flat, sizes, table=table, first=first, wide=wide)

    shares = bank_shares(kernel, axes)
    if shares is not None:
        mesh = jax.sharding.get_abstract_mesh().shape
        channels = rounded.x.shape[-1]
        block, _ = fp8_row_blocks(rounded.form, channels)
        whole = math.prod(mesh[axis] for axis in shares.depth) * math.lcm(SCALE_DEPTH, block)
        shares = shares if not shares.depth or channels % whole == 0 else None
    if shares is None:
        return product(rounded, kernel, None if table is None else table.rows, group_sizes, wide=False)
    depth = shares.depth

    def shared(x, kernels, sizes, landed, bias) -> jax.Array:
        del landed, bias
        tokens, rows = (x.tokens, x.rows) if isinstance(x, Gathered) else (x, None)
        out = product(RoundedRows(tokens.astype(compute), rounded.form, compute), kernels[0], rows, sizes,
                      wide=bool(depth))
        return summed_shares(out, depth, compute)

    x = rounded.x if table is None else table._replace(tokens=rounded.x)
    return on_shares(shared, (shares,), x, (kernel,), group_sizes)


def coded_experts(x: jax.Array | Gathered | formats.MxFp8, kernels: tuple, group_sizes: jax.Array,
                  compute: Dtype, implementation: str, precision: PrecisionLike, activation: GatedActivation,
                  limit: float | None, form: str, scatter: jax.Array | Combined | None = None,
                  adapted: Adapters | None = None, *, launched: bool = True) -> jax.Array:
    """An expert MLP's output of `x`'s expert-sorted rows where each product reads its rows rounded to `form`
    (`coded_rows.coded_rows`): the tokens once for the gate and up projections, whichever experts read them,
    and the hidden activation for the down projection, coded as wide as its release forms it (`coded_from`),
    each product's sums taking its rows' scales before their one rounding. The hidden rows `x` states routing
    weights of (`Gathered.weights`) take them first. An adapter's update reads the rows as they are. Its
    arguments else `gated_experts`', `kernels` a gated MLP's three or a `relu2` one's two. Where banks packed
    in the rows' own format and a GPU's launches take the codes themselves (`coded_launches`), they multiply
    those, unless not `launched`: this reading of the rows' values is their meaning."""
    *opening, down = kernels
    plain = _plain_rows(x, compute)
    rows = plain if isinstance(plain, Gathered) and plain.scales is None else gathered(plain)
    table, source = (rows, rows.tokens) if isinstance(rows, Gathered) else (None, rows)
    source = source.astype(compute)

    by = x.weights if isinstance(x, Gathered) else None

    def valued(tokens, table, weights, sizes, first, banks) -> jax.Array:
        held = banks if first is None else tuple(Layered(bank, first // bank.shape[1]) for bank in banks)
        read = tokens if table is None else Gathered(tokens, table, None, weights=weights)
        return coded_experts(read, held, sizes, compute, implementation, precision, activation, limit, form,
                             launched=False)

    if launched and adapted is None and len(opening) == 2 and not (
            isinstance(activation, Situ) or separate_activation(activation)):
        layered = isinstance(down, Layered)
        with projection_role("experts"), _named(implementation):
            served = coded_launches.launches(
                form, gated_hook(activation, limit), source, None if table is None else table.rows, by,
                group_sizes, down.layer if layered else None,
                tuple(kernel.stack for kernel in kernels) if layered else kernels, valued)
        if served is not None:
            return checkpoint_name(_scattered(_computed(served(), compute), scatter), Residual.DOWN_PROJ)
    tokens = RoundedRows(source, form, compute)
    project = functools.partial(_coded_projection, group_sizes=group_sizes, compute=compute,
                                implementation=implementation, precision=precision)
    names = (Residual.UP_PROJ,) if len(opening) == 1 else (Residual.GATE_PROJ, Residual.UP_PROJ)
    axes = ('up_proj',) if len(opening) == 1 else ('gate_proj', 'up_proj')
    made = tuple(_computed(project(tokens, table, kernel, name), compute)
                 for name, kernel in zip(axes, opening, strict=True))
    if adapted is not None:
        made = adapted.paired(x, (made[0], made[1])) if len(made) == 2 else (adapted.added(0, x, made[0]),)
    made = tuple(checkpoint_name(each, name) for each, name in zip(made, names, strict=True))

    def activated(*made: jax.Array) -> jax.Array:
        return (relu2(*made) if len(made) == 1
                else gated_product(activation)(*swiglu_clamped(made[0], made[1], limit)))

    hidden = activated(*(each.astype(coded_from(form, compute)) for each in made))
    hidden = hidden if by is None else hidden * by[:, None].astype(hidden.dtype)
    hidden = hidden if len(made) == 1 else named_gated_product(hidden)

    def down_rows(landed: jax.Array | Combined | None) -> jax.Array:
        return project(RoundedRows(hidden, form, compute), None, down, 'down_proj', scatter=landed)

    out = _computed(adapted_rows(adapted, len(opening), hidden.astype(compute), down_rows, scatter), compute)
    return checkpoint_name(out, Residual.DOWN_PROJ)
