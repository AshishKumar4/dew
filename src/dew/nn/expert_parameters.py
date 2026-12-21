"""How an expert dispatch reads its parameters (`dew.nn.moe.expert_dispatch`): a bank read in place at its
layer of its stack (`Layered`), each leaf's spec in the dispatch's map over its manual axes, a leaf as a
device of that map reads it (gathered whole, in its readers' dtype), and the matrices an exchange's rounds
read through one widened value each."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from flax import struct
from flax.typing import Dtype
from jax.sharding import PartitionSpec as P

from dew.mesh import EXPERT_AXIS, LogicalAxes, kept_axes, logical_spec, spec_axes
from dew.nn.copies import compute_read

from .kernels import formats
from .sharding import explicit_placement, gathered_whole, mapped_part


class Layered(struct.PyTreeNode):
    """An expert kernel read in place from a bank: the run's stack `[layers, experts, in, out]` (or a
    packed load's stacked NVFP4 banks, `formats.NvFp4.layer`) and the layer read, which the GEMM template
    reads where it lies (`gemm.gemm`'s `layer`) rather than as a slice copied out a layer at a time (1.2 GB
    a layer at Qwen3-30B-A3B's experts, half a decode step on an H100)."""

    stack: "jax.Array | formats.NvFp4"
    layer: jax.Array

    @property
    def dtype(self) -> jnp.dtype:
        return self.stack.dtype


def _layered(value) -> bool:
    return isinstance(value, Layered)


def _parameter_specs(parameters, parameter_axes: Sequence[LogicalAxes], manual: set[str], *,
                     explicit: bool) -> tuple[list[P], list[P]]:
    """An expert dispatch's parameters' specs in its map over the `manual` axes, each leaf's in the order
    of `jax.tree.leaves(parameters)` (a `Layered` kernel's stack's and its layer's), and each parameter's
    experts' (a `Layered` stack's past its layers' dimension, where it holds them). A leaf typed over the
    map's Explicit axes (`explicit`) enters it as its type places it: a looped block's gathered copy
    (`sharding.gathered_over`) whole, its sum over the axes its passes read it across still to take, so no
    pass gathers it again and its gradient leaves each pass a partial sum, reduce-scattered once after the
    loop. Any other as the rule table places it, the partitioner placing it so."""
    def spec(leaf: jax.Array, axes: LogicalAxes) -> P:
        placed = explicit_placement(jax.typeof(leaf)) if explicit and isinstance(leaf, jax.Array) else None
        return mapped_part(logical_spec(axes, leaf.shape) if placed is None else placed.spec, manual)

    stored, experts = [], []
    for parameter, axes in zip(jax.tree.leaves(parameters, is_leaf=_layered), parameter_axes, strict=True):
        if _layered(parameter):
            stack = spec(parameter.stack, (None, *axes))
            stored += [stack, P()]
            experts.append(stack.update(partitions=stack.partitions[1:]))
        elif not axes:
            # A projection's state beside its experts (a delayed tensor scale, `delayed_scales`): whole.
            stored.append(P())
        else:
            stored.append(spec(parameter, axes))
            experts.append(stored[-1])
    return stored, experts


def _read_parameter(parameter, spec, dtype: Dtype | None, *, own_experts: int | None):
    """A parameter leaf of an expert dispatch as its projections read it on a device of its map, its spec
    there `spec` (a `Layered` kernel's its stack's and its layer's): gathered whole along each axis the spec
    splits, a bank's in its readers' `dtype` (`sharding.narrowly`), whose transpose reduces and scatters the
    master gradient before any rounding. An exchange's (`own_experts`, the experts each device holds) at
    this device's experts, which the expert axis gathers none of: a copy held whole over that axis, its sum
    over it still to take, read at them."""
    if _layered(parameter):
        spec = spec.stack.update(partitions=spec.stack.partitions[1:])
    # A copy held whole over the expert axis read at this device's experts, as many as `own`.
    own = own_experts if own_experts is not None and EXPERT_AXIS in spec.reduced else None
    if own_experts is not None:
        spec = kept_axes(spec, lambda axis: axis != EXPERT_AXIS)
    if not spec_axes(spec) and own is None:
        return parameter
    if _layered(parameter):
        parameter = jax.lax.dynamic_index_in_dim(parameter.stack, parameter.layer, keepdims=False)
    if own is not None:
        parameter = jax.lax.dynamic_slice_in_dim(parameter, jax.lax.axis_index(EXPERT_AXIS) * own, own)
    return gathered_whole(parameter, spec, dtype)


def _read_wide[Parameters](parameters: Parameters) -> tuple[list, list, Callable[[list, list], Parameters]]:
    """`parameters` as each round of an exchange reads them (`_rounds`): their leaves, each 16-bit matrix's
    value widened once before the rounds (None for any other), and `read(leaves, wide)`, the parameters each
    such matrix read through its widened value (`copies.compute_read`), its bits its own and each round's
    cotangent widened to fp32 at that round's read, so the rounds' gradients sum in fp32 and round once to the
    matrix's dtype, where summed as the matrix every round past the second rounded the sum again. Its
    forward reads the matrix alone: the widened value's one reader is the reverse's. A bank read in place
    (`Layered`), a packed one and any other leaf are read as they are."""
    leaves, tree = jax.tree.flatten(parameters,
                                    is_leaf=lambda value: isinstance(value, Layered | formats.NvFp4))
    wide = [leaf.astype(jnp.float32) if isinstance(leaf, jax.Array) and leaf.dtype.itemsize == 2
            and jnp.issubdtype(leaf.dtype, jnp.floating) else None for leaf in leaves]

    def read(leaves: list, wide: list) -> Parameters:
        return jax.tree.unflatten(tree, [leaf if held is None else compute_read(held, leaf)
                                         for leaf, held in zip(leaves, wide, strict=True)])
    return leaves, wide, read
