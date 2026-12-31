"""An expert layer whose products read their input rows rounded to the narrow format its release declares
(`coded_rows`): the tokens once for the gate and up projections, whichever experts read them, and the hidden
activation for the down projection. The layer's other products are `dew.nn.moe`'s, which runs this one where
its `input_format` names a format."""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.mesh import LogicalAxes
from dew.nn.activations import GatedActivation, gated_product, relu2, swiglu_clamped
from dew.nn.coded_rows import RoundedRows, formed_in, fp8_bank_product, fp8_share
from dew.nn.expert_parameters import EXPERT_AXES, Layered
from dew.nn.expert_routes import Gathered, _scattered, gathered
from dew.nn.expert_rules import parted_rows, ruled
from dew.nn.expert_shares import block_shares, on_shares, summed_shares
from dew.nn.gated_mlp import named_gated_product
from dew.nn.kernels import formats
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
from dew.nn.precision import at_least_fp32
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
            out = fp8_experts_product(rounded, table, kernel, EXPERT_AXES[name], group_sizes)
        return _scattered(out, scatter)
    coded = rounded.values
    project = functools.partial(expert_projection, kernel=kernel, dtype=compute, precision=precision,
                                implementation=implementation, weight_axes=EXPERT_AXES[name])
    if coded.rest is None:
        by = coded.scales if coded.scales is None or table is None else coded.scales[table.rows]
        return project(coded.values if table is None else table._replace(tokens=coded.values),
                       group_sizes=group_sizes, scatter=scatter, row_scales=by)
    both = jnp.stack([coded.values, coded.rest], axis=1).reshape(-1, coded.values.shape[-1])
    with parted_rows(2):
        parts = project(both if table is None else Gathered(
            both, (2 * table.rows[:, None] + jnp.arange(2, dtype=table.rows.dtype)).reshape(-1), None),
            group_sizes=2 * group_sizes, wide=True)
    return _scattered((parts[0::2] + parts[1::2]).astype(compute), scatter)


def fp8_experts_product(rounded: RoundedRows, table: Gathered | None, kernel: _ExpertKernel | Layered,
                        axes: LogicalAxes, group_sizes: jax.Array) -> jax.Array:
    """The `rounded` rows' product with an FP8 release's bank `kernel`, a scanned run's from its layer's first
    matrix on. Where mesh axes split the bank, each device codes and multiplies its share of the rows
    (`coded_rows.fp8_share`), and the shares' fp32 sums are added before their one rounding, as their parts of
    the rows' gradient are; a bank split another way (its experts) leaves the product to its selector over the
    whole (`fp8_bank_product`). A quantization's rule or a recipe over the layer is refused
    (`expert_rules.ruled`)."""
    ruled((kernel,))
    compute = rounded.compute

    def matrices(held, groups: int) -> tuple[formats.Fp8Bank, jax.Array | None]:
        bank, first = (held.stack, held.layer * groups) if isinstance(held, Layered) else (held, None)
        assert isinstance(bank, formats.Fp8Bank)
        return dataclasses.replace(bank, codes=bank.codes.reshape(-1, *bank.codes.shape[-2:]),
                                   scales=bank.scales.reshape(-1, *bank.scales.shape[-2:])), first

    shares = block_shares(kernel, axes, SCALE_DEPTH)
    if shares is None:
        bank, first = matrices(kernel, group_sizes.shape[0])
        return fp8_bank_product(rounded.x, rounded.codes, bank, group_sizes, first=first, out_dtype=compute,
                                table=None if table is None else table.rows)
    depth = shares.depth

    def shared(x, kernels, sizes, landed, bias) -> jax.Array:
        del landed, bias
        tokens, rows = (x.tokens, x.rows) if isinstance(x, Gathered) else (x, None)
        (held,) = kernels
        if shares.cut and isinstance(held, Layered) and isinstance(held.stack, formats.Fp8Bank):
            # A share laid anew (`fp8_share`): its own layer's matrices alone.
            held = held.stack.layer(held.layer)
        bank, first = matrices(held, sizes.shape[0])
        own, codes, bank = fp8_share(tokens, rounded.form, compute, bank, depth)
        out = fp8_bank_product(own, codes, bank, sizes, table=rows, first=first,
                               out_dtype=at_least_fp32(compute) if depth else compute)
        return summed_shares(out, depth, compute)

    x = rounded.x if table is None else table._replace(tokens=rounded.x)
    return on_shares(shared, (shares,), x, (kernel,), group_sizes)


def coded_experts(x: jax.Array | Gathered | formats.MxFp8, kernels: tuple, group_sizes: jax.Array,
                  compute: Dtype, implementation: str, precision: PrecisionLike, activation: GatedActivation,
                  limit: float | None, form: str, scatter: jax.Array | Combined | None = None,
                  adapted: Adapters | None = None) -> jax.Array:
    """An expert MLP's output of `x`'s expert-sorted rows where each product reads its rows rounded to `form`
    (`coded_rows.coded_rows`): the tokens once for the gate and up projections, whichever experts read them,
    and the hidden activation for the down projection, formed as wide as its release forms it (`formed_in`)
    and rounded once to `compute`, each product's sums taking its rows' scales before their one rounding. The
    hidden rows `x` states routing weights of (`Gathered.weights`) take them before that rounding. An
    adapter's update reads the rows as they are. Its arguments else `gated_experts`', `kernels` a gated MLP's
    three or a `relu2` one's two."""
    *opening, down = kernels
    plain = _plain_rows(x, compute)
    rows = plain if isinstance(plain, Gathered) and plain.scales is None else gathered(plain)
    table, source = (rows, rows.tokens) if isinstance(rows, Gathered) else (None, rows)
    tokens = RoundedRows(source.astype(compute), form, compute)
    project = functools.partial(_coded_projection, group_sizes=group_sizes, compute=compute,
                                implementation=implementation, precision=precision)
    names = (Residual.UP_PROJ,) if len(opening) == 1 else (Residual.GATE_PROJ, Residual.UP_PROJ)
    axes = ('up_proj',) if len(opening) == 1 else ('gate_proj', 'up_proj')
    made = tuple(_computed(project(tokens, table, kernel, name), compute)
                 for name, kernel in zip(axes, opening, strict=True))
    if adapted is not None:
        made = adapted.paired(x, (made[0], made[1])) if len(made) == 2 else (adapted.added(0, x, made[0]),)
    made = tuple(checkpoint_name(each, name) for each, name in zip(made, names, strict=True))
    by = x.weights if isinstance(x, Gathered) else None

    def activated(*made: jax.Array) -> jax.Array:
        return (relu2(*made) if len(made) == 1
                else gated_product(activation)(*swiglu_clamped(made[0], made[1], limit)))

    hidden = activated(*(each.astype(formed_in(form, compute)) for each in made))
    hidden = (hidden if by is None else hidden * by[:, None].astype(hidden.dtype)).astype(compute)
    hidden = hidden if len(made) == 1 else named_gated_product(hidden)

    def down_rows(landed: jax.Array | Combined | None) -> jax.Array:
        return project(RoundedRows(hidden, form, compute), None, down, 'down_proj', scatter=landed)

    out = _computed(adapted_rows(adapted, len(opening), hidden, down_rows, scatter), compute)
    return checkpoint_name(out, Residual.DOWN_PROJ)
