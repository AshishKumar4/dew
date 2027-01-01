"""An expert layer's products over banks a mesh splits along their matrices' own widths (tensor parallelism),
each device's launch over its share of every bank.

A grouped launch reads its operands whole on the device that runs it (`launched_whole`). A bank split over
a mesh axis left to XLA's partitioner has no such device, so its product was XLA's ragged one, whose experts
multiply one after another in a loop. Here the axis is held by a map (`manual_map`) in which each device
holds its share of every expert's matrix: a share of a matrix's columns gives that share of the output's,
and a share of its depth a partial sum of the whole output, added over the devices in at least fp32 before
its one rounding (`summed_shares`), as a product on one device rounds once.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax.typing import Dtype, PrecisionLike
from jax.sharding import PartitionSpec as P

from dew.mesh import LogicalAxes, mesh_axes, spec_partitions

from .coded_rows import share_laid
from .copies import WideCopy
from .expert_parameters import EXPERT_AXES, Layered, _parameter_specs, recipe_takes_experts
from .expert_routes import Gathered, _combined_with, _scattered, entered_rows, input_operands, with_row_axes
from .kernels import formats
from .kernels.combined import Combined, summed_first
from .precision import rounded_operand, rounded_to, sums_apart, widened
from .sharding import _newly_manual_axes, automatic_axes, manual_map

type Bank = jax.Array | formats.PackedBank | WideCopy | Layered


class Shares(NamedTuple):
    """The mesh axes splitting each matrix of an expert bank `[experts, depth, width]`, its experts whole on
    every device: along its depth and along its width."""

    depth: tuple[str, ...]
    width: tuple[str, ...]
    cut: bool = False
    """Whether a device's share of the depth ends within one of the bank's blocks, whose scales each device
    then reads whole along it (`block_shares`)."""
    blocks: bool = False
    """Whether the product reads the bank's blocks itself (`block_shares`: rows rounded in the bank's blocks,
    `coded_rows.fp8_share`), so a share's rows and planes are its to lay (`laid_depth`)."""

    def placed(self, bank: Bank) -> P | Layered | formats.PackedBank | WideCopy:
        """`bank` as the map takes it, a stack's at its layer where it is one: a packed bank's each leaf split
        as its matrix's depth and width lie in it (`leaf_axes`: its codes' and block scales' `[..., width,
        depth / n]`, a tensor scale a column's width)."""
        stack = bank.stack if isinstance(bank, Layered) else bank
        if isinstance(stack, WideCopy):
            # A copy beside its master (`copies.WideCopy`): both split alike, as the copy's matrix lies.
            spec = P(*(None,) * (stack.ndim - 2), self.depth or None, self.width or None)
            placed = jax.tree.map(lambda _: spec, stack)
        elif isinstance(stack, formats.PACKED_BANKS):
            # Each leaf's axes are its matrix's leading ones (None) and its depth and width, by those names:
            # a cut bank's scales whole, but where its placement laid them for its shares (`Fp8Bank.laid`).
            mesh = {None: None, "depth": self.depth or None, "width": self.width or None}
            laid = isinstance(stack, formats.Fp8Bank) and stack.laid is not None
            whole = {**mesh, "depth": None} if self.cut and not laid else mesh
            leaves = stack.leaf_axes((*(None,) * (len(stack.shape) - 2), "depth", "width"))
            specs = {name: P(*((whole if name == "scales" else mesh)[axis] for axis in axes))
                     for name, axes in leaves.items()}
            placed = dataclasses.replace(stack, **specs)
        else:
            placed = P(*(None,) * (stack.ndim - 2), self.depth or None, self.width or None)
        return bank.replace(stack=placed, layer=P()) if isinstance(bank, Layered) else placed


def bank_shares(bank: Bank, axes: LogicalAxes, *, blocks: bool = False,
                precision: PrecisionLike = None) -> Shares | None:
    """How the mesh axes left to the partitioner split `bank`, of logical `axes`, where a map over them can
    hand each device its share: as its type places it on an Explicit mesh, else as the rule table does
    (`_parameter_specs`); a packed bank's as each of its leaves lies (`leaf_axes`), its codes and block scales
    split alike, so each device's share is a packed bank of its own (a matrix padded past its own depth,
    `NvFp4.depth`, split along its codes' whole depth, `on_shares`). None where no axis is left, so a launch
    reads the bank whole already; where one splits its experts, which a launch reads together; where a packed
    bank's codes and scales split apart (but along the depth for a caller that reads its scales' `blocks`
    themselves, `block_shares`); and for a bank a run's recipe takes, whose products map themselves. A
    product declared at a `precision` whose sums no parts of a split depth add up to (`sums_apart`) takes the
    depth whole on every device, one accumulation over the whole contraction (row 21624)."""
    automatic = set(automatic_axes())
    stack = bank.stack if isinstance(bank, Layered) else bank
    # A copy read beside its master (`copies.WideCopy`) lies as its copy, both of one shape and placement.
    stack = stack.copy if isinstance(stack, WideCopy) else stack
    if (not automatic or not isinstance(stack, (jax.Array, *formats.PACKED_BANKS))
            or recipe_takes_experts(stack)):
        return None
    explicit = automatic <= set(jax.sharding.get_abstract_mesh().explicit_axes)
    if isinstance(stack, formats.PACKED_BANKS):
        above = (None,) if isinstance(bank, Layered) else ()
        leaves, sides = (stack.leaf_axes((*above, *each)) for each in (axes, ("experts", "depth", "width")))

        def split(name: str) -> dict:
            # By the matrix's own dimensions, which a format's scales may hold the other way round.
            return dict(zip(sides[name][-3:], _split(getattr(stack, name), leaves[name], automatic, explicit),
                            strict=True))

        codes, scales = map(split, list(leaves)[:2])
        if codes != ({**scales, "depth": codes["depth"]} if blocks else scales):
            return None
        experts, depth, width = (codes[each] for each in ("experts", "depth", "width"))
    else:
        experts, depth, width = _split(stack if not isinstance(bank, Layered) else bank, axes, automatic,
                                       explicit)
    return (None if experts is None or experts else
            Shares(depth if sums_apart(precision) else (), width, blocks=blocks))


def block_shares(bank: Bank, axes: LogicalAxes, block: int, *, precision: PrecisionLike = None
                 ) -> Shares | None:
    """`bank_shares` of a bank whose scales lie in `block`s of inputs, whether a split cuts one stated
    (`Shares.cut`): no axis divides the scales of such a split evenly, so they lie, and are read, whole."""
    shares = bank_shares(bank, axes, blocks=True, precision=precision)
    stack = bank.stack if isinstance(bank, Layered) else bank
    return None if shares is None else shares._replace(cut=not whole_blocks(shares, stack.shape[-2], block))


def whole_blocks(shares: Shares, depth: int, block: int) -> bool:
    """Whether each device's share of a matrix `depth` deep, split as `shares` states, is whole `block`s."""
    mesh = jax.sharding.get_abstract_mesh().shape
    return not shares.depth or depth % (block * math.prod(mesh[axis] for axis in shares.depth)) == 0


def _split(leaf, axes: LogicalAxes, automatic: set[str], explicit: bool) -> tuple:
    """The mesh axes `automatic` holds that split each of `leaf`'s last three dimensions, as it lies along
    logical `axes` (`_parameter_specs`: its type's placement on an Explicit mesh, else the rule table's);
    its first None where a sum over them is still to take (`reduced`, `unreduced`), which no map hands a
    device a share of."""
    (spec, *_), _ = _parameter_specs(leaf, (axes,), automatic, explicit=explicit)
    if spec.reduced or spec.unreduced:
        return None, (), ()
    return tuple(mesh_axes(part) for part in spec_partitions(spec, len(axes))[-3:])


def gated_shares(gate: Bank, up: Bank, down: Bank, *, precision: PrecisionLike = None
                 ) -> tuple[Shares, ...] | None:
    """`bank_shares` of a gated expert MLP's three banks where one map runs the whole of it: its rows whole,
    each device computing its own share of the hidden features, which the down projection contracts there.
    None where a bank has none, where an axis splits the rows' width, whose sums the activation reads whole,
    where the banks are stacks read at layers of their own, or where its products' declared `precision` sums
    no parts of the hidden features apart (`sums_apart`)."""
    banks = gate, up, down
    layers = {id(bank.layer) if isinstance(bank, Layered) else None for bank in banks}
    found = [bank_shares(bank, axes, precision=precision)
             for bank, axes in zip(banks, EXPERT_AXES.values(), strict=True)]
    shares = tuple(each for each in found if each is not None)
    if len(shares) < len(banks) or len(layers) > 1:
        return None
    gates, ups, downs = shares
    hidden = not gates.depth and not ups.depth and gates.width == ups.width == downs.depth
    # Each device's hidden features are its share of the gates' width, which a down bank split along a depth
    # its codes hold past its own (`laid_depth`), or laid for its devices (an FP8 release's, `Fp8Bank.laid`),
    # does not lay alike: each projection then maps on its own.
    stack = down.stack if isinstance(down, Layered) else down
    laid = _padded(down) is not None or (isinstance(stack, formats.Fp8Bank) and stack.laid is not None)
    return shares if hidden and not (downs.depth and laid) else None


def on_shares(product: Callable, shares: Sequence[Shares], x: jax.Array | Gathered, banks: tuple[Bank, ...],
              group_sizes: jax.Array, scatter: jax.Array | Combined | None = None,
              bias: jax.Array | None = None, extra: tuple[tuple, tuple] = ((), ())) -> jax.Array:
    """`product(x, banks, group_sizes, scatter, bias, *extra_values)` on each device over its `shares` of
    `banks`: the rows `x` split as the first bank's depth, the output's columns, with a `bias`'s and a
    combine's initial term, as the last's width, and the rest whole; optional `extra = (values, specs)`
    passes auxiliary tensors (such as down-only LoRA factors sharded along the hidden axis) alongside them.
    The rows enter in at least fp32 (`_widened`), so the devices' shares of their gradient add in fp32 and
    round once, as one device's product rounds it."""
    rows, columns = P(None, shares[0].depth or None), P(None, shares[-1].width or None)

    def whole(value):
        """`value` whole on every device: each of its arrays unsplit, its absent fields absent."""
        return jax.tree.map(lambda _: P(), value)

    # The rows' enclosing placement (`entered_rows`), and the map's own change to it: the rows split along the
    # first bank's depth, and whole along every other axis it makes manual.
    mesh = jax.sharding.get_abstract_mesh()
    entered, depth = entered_rows(input_operands(x), mesh), frozenset(shares[0].depth)
    newly = _newly_manual_axes(mesh) - depth

    x, banks, lays = laid_depth(x, banks, shares[0])

    def scoped_product(x, *args):
        if lays:
            # Each device's share of the rows laid where its share of the bank's planes lies (row 21822: laid
            # whole before the map, a cut of an Explicit axis's share the map then split again).
            tokens = share_laid(x.tokens if isinstance(x, Gathered) else x, shares[0].depth)
            x = dataclasses.replace(x, tokens=tokens) if isinstance(x, Gathered) else tokens
        with with_row_axes((*entered.varying, *depth), replicated=(*entered.replicated, *newly)):
            return product(x, *args)

    x_wide = _widened(x)
    tokens = dataclasses.replace(whole(x_wide), tokens=rows) if isinstance(x_wide, Gathered) else rows
    landed = (dataclasses.replace(whole(scatter), initial=None if scatter.initial is None else columns)
              if isinstance(scatter, Combined) else whole(scatter))
    extra_vals, extra_specs = extra
    placed = (tokens, tuple(each.placed(bank) for each, bank in zip(shares, banks, strict=True)), P(), landed,
              None if bias is None else columns, *extra_specs)
    return manual_map(scoped_product, placed, columns)(
        x_wide, banks, jnp.asarray(group_sizes), scatter, bias, *extra_vals)


def _padded(bank: Bank) -> tuple[formats.NvFp4, int] | None:
    """An NVFP4 bank's matrices (a stack's) and the depths its codes hold past their own (`NvFp4.depth`: zero
    codes under zero scales, gpt-oss's 2880 held as 3072); None for any other bank, or one holding none
    past."""
    stack = bank.stack if isinstance(bank, Layered) else bank
    if not isinstance(stack, formats.NvFp4) or stack.depth is None:
        return None
    return stack, 8 * stack.words.shape[-1] - stack.depth


def laid_depth(x: jax.Array | Gathered, banks: tuple[Bank, ...], first: Shares) -> tuple:
    """The rows and banks as a split of the first bank's depth lays them, and whether each device lays its
    share of the rows within the split (`share_laid`): a bank whose codes hold depths past its own
    (`_padded`) is split along their whole depth, the rows zero past their own, so each device's share of the
    rows meets its share of the codes, the zero codes past the depth adding zeros to its partial sum; an FP8
    release's bank its placement laid (`formats.Fp8Bank.laid`) as `_fp8_laid` reads it; as given where
    nothing splits the depth or the bank holds none past its own."""
    bank = banks[0]
    stack = bank.stack if isinstance(bank, Layered) else bank
    if first.depth and isinstance(stack, formats.Fp8Bank) and stack.laid is not None:
        return _fp8_laid(x, banks, first, stack, stack.laid[0])
    if not first.depth or (padded := _padded(bank)) is None:
        return x, banks, False
    stack, past = padded
    whole = dataclasses.replace(stack, depth=None)
    tokens = x.tokens if isinstance(x, Gathered) else x
    padded = jnp.pad(tokens, ((0, 0), (0, past)))
    laid = bank.replace(stack=whole) if isinstance(bank, Layered) else whole
    return ((dataclasses.replace(x, tokens=padded) if isinstance(x, Gathered) else padded),
            (laid, *banks[1:]), False)


def _fp8_laid(x: jax.Array | Gathered, banks: tuple[Bank, ...], first: Shares, stack: formats.Fp8Bank,
              shares: int) -> tuple:
    """The rows and banks as a split of the first bank's depth (`first`) reads an FP8 release's bank `stack`
    its placement laid for `shares` devices (`formats.Fp8Bank.laid`, a stack's at its layer where `banks[0]`
    is one), and whether each device lays its rows: a product reading its blocks itself (`Shares.blocks`,
    `coded_rows.fp8_share`) takes it as it lies where the split's are as many, and whole (`unlaid`) where they
    are another count, laid anew in each call (row 21772); any other product reads its planes as they lie
    (`as_planes`), a bank of their whole steps, laid for the split's devices first where they are another
    count (row 21845: a bank laid for four devices met rows two laid), each device's share of the rows laid
    alike within the split (`share_laid`) where the bank is laid, so each device's rows meet its planes,
    however many whole steps each holds (row 21776), and no cut of a share an Explicit axis holds is split
    again (row 21822)."""
    mesh = jax.sharding.get_abstract_mesh().shape
    split = math.prod(mesh[axis] for axis in first.depth)
    if first.blocks and shares == split:
        return x, banks, False
    if first.blocks:
        held, lays = stack.unlaid(), False
    else:
        laid = stack if shares == split else stack.unlaid().laid_over(split)
        held, lays = laid.as_planes(), laid.laid is not None
    bank = banks[0]
    return x, (bank.replace(stack=held) if isinstance(bank, Layered) else held, *banks[1:]), lays


def _widened(x: jax.Array | Gathered) -> jax.Array | Gathered:
    """`x`'s rows in at least fp32, a map's operand whose gradient each device holds a share of, summed over
    the devices before its one rounding (`widened_rows` of `Gathered` ones)."""
    return widened_rows(x) if isinstance(x, Gathered) else widened(x)


def widened_rows(x: Gathered) -> Gathered:
    """`_widened`'s `Gathered` rows: its tokens and table kept unmaterialized, the tokens' own dtype recorded
    (`token_dtype`) and its `scales` rounded straight-through, so the gathered product fuses its scaling."""
    wide_tokens = widened(x.tokens)
    token_dt = jnp.dtype(x.tokens.dtype) if x.token_dtype is None else x.token_dtype
    wide_scales = (None if x.scales is None else
                   rounded_operand(widened(x.scales), token_dt)
                   if not jnp.can_cast(widened(x.scales).dtype, token_dt)
                   else widened(x.scales))
    return dataclasses.replace(x, tokens=wide_tokens, scales=wide_scales,
                               token_dtype=None if wide_tokens.dtype == token_dt else token_dt)


def summed_shares(partial: jax.Array, axes: tuple[str, ...], dtype: Dtype) -> jax.Array:
    """The rows each device's share of the depth sums to in part, `partial` in at least fp32, added over
    `axes` and rounded once to `dtype`; `partial` as it is where nothing splits the depth."""
    if not axes:
        return partial
    return rounded_to(jax.lax.psum(partial, axes), dtype).astype(dtype)


def summed_landed(partial: jax.Array, axes: tuple[str, ...], dtype: Dtype,
                  landing: jax.Array | Combined | None) -> jax.Array:
    """`summed_shares` of `partial`, the rows' sums each device's share of the depth holds, landed as
    `landing` says (`expert_routes._scattered`): rows weighed and summed into their tokens (`Combined`) are
    summed into them on each device first where that moves fewer bytes (`combined.summed_first`), the
    combine being linear, so the devices add a token's accumulator where they would its routes' rows, its
    first term after, rounded once to `dtype` (kept so where the combine is wide); any other landing after
    the rows are added."""
    if (axes and isinstance(landing, Combined)
            and (first := summed_first(landing, partial.shape[0], partial.dtype)) is not None):
        out = jax.lax.psum(_combined_with(partial, first), axes)
        out = out if landing.initial is None else landing.initial.astype(out.dtype) + out
        return out if landing.wide else rounded_to(out, dtype).astype(dtype)
    return _scattered(summed_shares(partial, axes, dtype), landing)


def own_bias(bias: jax.Array | None, axes: tuple[str, ...]) -> jax.Array | None:
    """`bias` on the first of the devices whose partial sums `summed_shares` adds over `axes`, zero on the
    rest, so the sum holds it once."""
    if bias is None or not axes:
        return bias
    return jnp.where(jax.lax.axis_index(axes) == 0, bias, jnp.zeros_like(bias))
