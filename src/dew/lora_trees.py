"""Where an adapter's factors live: their leaves beside a model's kernels (`FACTORS`, stored as
`stored_name` names them), a target's factors of its kernel's shape (`factor_shapes`, `_factors`), and the
source layouts a model's projections bind to (`bound_layouts`, over the shapes `layer_shapes` reads)."""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, traverse_util

from dew.batch import Path, Variables, thaw, unboxed
from dew.interop.streaming import WeightLayout
from dew.nn.backbones.layer_names import stored_layers
from dew.nn.expert_adapters import FACTOR_DTYPE
from dew.nn.expert_parameters import expert_kernel
from dew.nn.expert_routes import Groups
from dew.nn.projections import unpacked
from dew.nn.sharding import LOW_RANK_FACTORS
from dew.quantization import FROZEN_FP8, QUANTIZATION, matrix_geometry

FACTORS = LOW_RANK_FACTORS


def stored_name(module: str, factor: str) -> str:
    """A factor's (`FACTORS`) stored tensor name under its module's: `<module>.<factor>.weight`, PEFT's
    and Diffusers' `lora_A.weight` and `lora_B.weight`."""
    return f"{module}.{factor}.weight"


def stored_factor(name: str) -> tuple[str, str] | None:
    """The module and the factor (`FACTORS`) a stored tensor name holds (`stored_name`), None where it
    holds no factor."""
    for factor in FACTORS:
        suffix = stored_name("", factor)
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[:-len(suffix)], factor
    return None


def _own_leaf(variables: Variables, path: Path):
    """The parameter at `path` (a module's kernel, a table) whose slices an adapter trains whole: refused
    where a load serves it packed (a checkpoint's NVFP4 codes, `packed_weights`,
    `quantization.MatrixGeometry`), codes no step trains."""
    held: Mapping = variables
    for name in path[:-1]:
        held = held.get(name, {})
    if path[-1] not in held:
        raise ValueError(f"{'/'.join(map(str, path))} is packed (a checkpoint's NVFP4 codes served as they "
                         "are, `packed_weights`), whose codes no step trains: adapt it with factors, or load "
                         "the source without packed_weights to train its slices whole")
    return held[path[-1]]


def _node(tree: Mapping, path: Path) -> Mapping:
    node = tree
    for name in path:
        node = node[name]
    return node


def _holds(tree: Mapping, path: Path) -> bool:
    """Whether `tree` holds a leaf at `path`."""
    node = tree
    for name in path:
        if not isinstance(node, Mapping) or name not in node:
            return False
        node = node[name]
    return not isinstance(node, Mapping)


def _insert(tree: dict, path: Path, value) -> None:
    for name in path[:-1]:
        tree = tree.setdefault(name, {})
    tree[path[-1]] = value



def _shaped(tree) -> bool:
    return any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(tree))


@dataclass(frozen=True)
class _Factors:
    """Holds the source-layout bindings of one target's factors.

    `a` stores `[r, in]` and `b` `[out, r]`, PEFT's `lora_A.weight` and
    `lora_B.weight`, as transposed views of the tree's `[in..., r]` and
    `[r, out...]` leaves, derived from how the kernel itself is stored.
    `contracted` is how many of the kernel's axes past its `experts` are the
    input. An expert bank's (`[experts, in, out]`, `experts` 1) factors each
    hold the experts first, `[experts, in, r]` and `[experts, r, out]`,
    stored `[experts, r, in]` and `[experts, out, r]`, or one expert's slice
    of each where its source writes each expert apart (`WeightLayout.expert_index`).
    """

    module: Path
    kernel_shape: tuple[int, ...]
    contracted: int
    a: WeightLayout
    b: WeightLayout
    experts: int = 0

    def declare(self, leaves: dict, rank: int) -> None:
        for name, shape in zip(FACTORS, self.shapes(rank), strict=True):
            _insert(leaves, (*self.module, name), jax.ShapeDtypeStruct(shape, FACTOR_DTYPE))

    def shapes(self, rank: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return the tree's `lora_A` and `lora_B` shapes at `rank` (`factor_shapes`)."""
        return factor_shapes(self.kernel_shape, self.contracted, rank, batch=self.experts)


def factor_shapes(kernel_shape: Sequence[int], contracted: int, rank: int, *,
                  batch: int = 0) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """A kernel's `lora_A` and `lora_B` shapes at `rank`: its leading `batch` axes (an expert bank's experts)
    on both, then its `contracted` (input) axes and the rank; the rank, then its output axes."""
    lead, rest = tuple(kernel_shape[:batch]), tuple(kernel_shape[batch:])
    return (*lead, *rest[:contracted], rank), (*lead, rank, *rest[contracted:])


def _insert_factors(leaves: dict, module: Path, a, b) -> None:
    """Write one target's two factor leaves into `leaves`, under `FACTORS`, stored as `FACTOR_DTYPE`."""
    for name, value in zip(FACTORS, (a, b), strict=True):
        _insert(leaves, (*module, name), jnp.asarray(value, FACTOR_DTYPE))


def _bound_experts(layouts: Mapping[str, WeightLayout], variables: Variables
                   ) -> dict[Path, Groups | None]:
    """The experts of each bank `layouts` bind an expert apart (`WeightLayout.expert_index`), by its module's
    path: those they name, in order, None where they name its every one (`Target.experts`)."""
    named: dict[Path, set[int]] = {}
    for layout in layouts.values():
        if layout.expert_index is not None:
            named.setdefault(layout.paths[0][:-1], set()).add(layout.expert_index)
    banks = {module: matrix_geometry(variables, module).shape[0] for module in named}
    return {module: None if len(held) == banks[module] else Groups(tuple(sorted(held)), banks[module])
            for module, held in named.items()}


def _factors(name: str, layout: WeightLayout, variables: Variables, rank: int,
             held: Groups | None = None, *, expert_groups: int | None = None) -> _Factors:
    """Return the factor layouts of the kernel `layout` binds in `variables`: a matrix's, or an expert bank's
    (`expert_kernel`), written whole with its experts leading or an expert's matrix apart, whose factors are
    those of the experts `held` where they are some alone (`Target.experts`), or grouped across
    `expert_groups` contiguous expert blocks (`Target.expert_groups`)."""
    if layout.paths[0][-1] != "kernel":
        raise ValueError(f"{name} is not a projection weight, so it takes no low-rank delta")
    if len(layout.paths) != 1 or layout.concatenate is not None:
        raise ValueError(
            f"{name} is assembled from several leaves of the model, and a low-rank "
            "delta on the assembled tensor does not split into one per leaf")
    kernel_shape = matrix_geometry(variables, layout.paths[0][:-1]).shape
    experts = int(len(kernel_shape) == 3 and expert_kernel(layout.paths[0]))
    whole = experts and layout.expert_index is None
    if layout.expert_index is not None and not experts:
        raise ValueError(f"{name} is expert {layout.expert_index} of {layout.paths[0]}, which is no expert "
                         "bank")
    if expert_groups is not None:
        if not experts:
            raise ValueError(f"{name} sets expert_groups={expert_groups}, which applies only to expert banks")
        if expert_groups > kernel_shape[0] or kernel_shape[0] % expert_groups:
            raise ValueError(f"{name}: expert_groups ({expert_groups}) must divide its "
                             f"{kernel_shape[0]} experts")
    transpose = layout.transpose or tuple(range(len(kernel_shape) - experts + whole))
    if whole and (len(layout.shape) != 3 or transpose[0] != 0 or layout.shape[0] != kernel_shape[0]):
        raise ValueError(f"{name} stores {layout.shape} of an expert bank of {kernel_shape} transposed "
                         f"{transpose}, not its experts first")
    # The matrix the layout stores: an expert's, past the bank's experts, where it holds a bank.
    shape, transpose = ((layout.shape[1:], tuple(axis - 1 for axis in transpose[1:])) if whole
                        else (layout.shape, transpose))
    if len(shape) != 2:
        raise ValueError(f"{name} stores {layout.shape}, not a [out, in] matrix")
    out, inner = shape
    stored = tuple(kernel_shape[experts + axis] for axis in transpose)

    def splits(k: int) -> bool:
        # The stored axes before `k` the output's, the rest the input's, which lead the kernel. Each side
        # holds an axis: an empty side's product is 1 too, so a one-feature kernel (an exit gate's
        # [emb, 1]) would otherwise read as all input (row 15728).
        return (math.prod(stored[:k]) == out and math.prod(stored[k:]) == inner
                and sorted(transpose[k:]) == list(range(len(stored) - k))
                and sorted(transpose[:k]) == list(range(len(stored) - k, len(stored))))
    split = next((k for k in range(1, len(stored)) if splits(k)), None)
    if split is None:
        raise ValueError(
            f"{name} stores [out, in] {layout.shape} from a kernel of {kernel_shape} "
            f"transposed {transpose}, whose input axes do not lead the kernel")
    contracted = len(stored) - split
    module = layout.paths[0][:-1]
    prefix = name.removesuffix(".weight")
    a, b = FACTORS
    lead = (0,) * whole
    row = layout.expert_index
    stored_lead = layout.shape[:whole]
    if held is not None:
        kernel_shape = (len(held.ids), *kernel_shape[1:])
        row = None if row is None else held.ids.index(row)
    elif expert_groups is not None:
        group_size = kernel_shape[0] // expert_groups
        kernel_shape = (expert_groups, *kernel_shape[1:])
        if whole:
            stored_lead = (expert_groups,)
        elif row is not None:
            row = row // group_size
    order_a = (contracted, *transpose[split:])
    order_b = (*(1 + axis - contracted for axis in transpose[:split]), 0)
    return _Factors(
        module, kernel_shape, contracted,
        WeightLayout(stored_name(prefix, a), ((*module, a),), (*stored_lead, rank, inner),
                     (*lead, *(whole + axis for axis in order_a)), expert_index=row),
        WeightLayout(stored_name(prefix, b), ((*module, b),), (*stored_lead, out, rank),
                     (*lead, *(whole + axis for axis in order_b)), expert_index=row),
        experts)


def _has_kernel(variables: Variables, path: Path) -> bool:
    """Whether `variables` holds a matrix kernel or packed quantization entry at `path`."""
    from dew.quantization import FROZEN_FP8

    site: object = variables.get(QUANTIZATION, {})
    for name in path[1:]:
        site = site.get(name, {}) if isinstance(site, Mapping) else {}
    if isinstance(site, Mapping) and (FROZEN_FP8[0] in site or "kernel" in site):
        return True
    held: object = variables
    for name in (*path, "kernel"):
        if not isinstance(held, Mapping) or name not in held:
            return False
        held = held[name]
    return True


def _source_layouts(layouts: Mapping[str, WeightLayout], *,
                    fused_experts: bool) -> Mapping[str, WeightLayout]:
    """Filter source layouts at the adapter boundary: ordinary PEFT keeps only portable `.weight`
    layouts, while grouped expert LoRA (`fused_experts=True`) retains non-`.weight` fused expert banks."""
    if fused_experts or not layouts:
        return layouts
    return {
        key: layout for key, layout in layouts.items()
        if layout.name.endswith(".weight")
        or not (layout.paths and all(expert_kernel(path) for path in layout.paths))
    }


def bound_layouts(model: nn.Module, variables: Variables,
                  layouts: Mapping[str, WeightLayout], *,
                  fused_experts: bool = False) -> Mapping[str, WeightLayout]:
    """Return the projections an adapter can bind on `model`, by the name a file uses.

    A loaded source publishes `Pretrained.layouts`, the bindings its export
    runs backwards, and those names are the ones PEFT and Diffusers write.
    A model built from the registry has no published file, so its own module
    path under `params` is the name and its kernel in `variables` is the
    shape; that is the mapping this derives when none is given.

    A derived layout covers a two-axis kernel, which stores `[in, out]` and
    exports as PEFT's `[out, in]`, and an expert bank (`expert_kernel`),
    `[experts, in, out]`, which exports each expert's so, `[experts, out, in]`.
    Any other kernel of more axes splits into contracted and feature axes that
    the module decides and the tree does not record, so it carries no derived
    name and a target that asks for it is refused as unbound.

    When `fused_experts` is True (grouped expert LoRA), fused non-`.weight` expert
    banks (e.g., `gate_up_proj`, native `[experts, in, out]` `down_proj`) are
    normalized and expanded into per-bank layouts for Dew's grouped format;
    ordinary ungrouped PEFT keeps only portable `.weight` target layouts.
    """
    if layouts:
        layouts = _source_layouts(layouts, fused_experts=fused_experts)
        if not fused_experts:
            return layouts
        expanded = dict(layouts)
        for key, layout in layouts.items():
            if not (layout.paths
                    and all(path[0] == "params" and expert_kernel(path) for path in layout.paths)):
                continue
            if len(layout.paths) > 1 and len({path[-2] for path in layout.paths}) == len(layout.paths):
                stem, dot, _ = key.rpartition(".")
                stored_stem, sdot, _ = layout.name.removesuffix(".weight").rpartition(".")
                suffix = ".weight" if layout.name.endswith(".weight") else ""
                for path in layout.paths:
                    member = path[-2]
                    member_key = f"{stem}{dot}{member}"
                    if member_key in expanded or not _has_kernel(variables, path[:-1]):
                        continue
                    shape = matrix_geometry(variables, path[:-1]).shape
                    if len(shape) == 3:
                        experts, inner, out = shape
                        expanded[member_key] = WeightLayout(
                            f"{stored_stem}{sdot}{member}{suffix}",
                            (path,), (experts, out, inner), (0, 2, 1),
                        )
            elif (len(layout.paths) == 1 and layout.expert_index is None
                  and layout.transpose in (None, (0, 1, 2))
                  and _has_kernel(variables, layout.paths[0][:-1])):
                # Native `[experts, in, out]` stacked banks (e.g., Llama 4 down_proj) keep their native
                # source layout for model export while binding canonical `[experts, out, in]` PEFT factors.
                path = layout.paths[0]
                shape = matrix_geometry(variables, path[:-1]).shape
                if len(shape) == 3:
                    experts, inner, out = shape
                    expanded[key] = WeightLayout(layout.name, (path,), (experts, out, inner), (0, 2, 1))
        return expanded
    derived = {".".join(module): _kernel_layout(module, shape)
               for module, shape in _kernels(unboxed(variables))
               if len(shape) == 2 or (len(shape) == 3 and expert_kernel(("params", *module, "kernel")))}
    if not derived:
        raise ValueError(
            f"this {type(model).__name__}'s variables hold no two-axis kernel to adapt; "
            f"pass the layouts of a loaded source, or train a model with Dense projections")
    return derived


def _bare(variables: Variables) -> Variables:
    """`variables` without an adapter's factors (`FACTORS`), each node that held nothing else gone with
    them: the store a model's own view of its runs reads (`layer_names.stored_layers`' `planned_from`),
    where a layer whose factors the store holds apart from its run would read as a run of its own."""
    def kept(node):
        if not isinstance(node, Mapping):
            return node
        held = {name: kept(child) for name, child in node.items() if name not in FACTORS}
        return {name: child for name, child in held.items() if not (isinstance(child, Mapping) and not child)}
    return kept(thaw(variables))


def layer_shapes(model: nn.Module, variables: Variables, *, banks: bool = False) -> Variables:
    """The shapes of `variables` as the model's own tree holds them (`model_tree`), each layer's weights
    under its own name and each packed group's members apart, read without building it: what an adapter
    binds its projections by and sizes its factors from over a store held otherwise (a loaded task's, each
    run stacked by stage and its groups packed), whose arrays it reads only as a call reads them (`_View`);
    with `banks`, a banked store's runs too (`stored_layers`: a host-owned state's frozen weights), each
    row read as its shape."""
    held = thaw(unboxed(variables))
    # Each run read lazily (`StoredRow`), its rows' shapes alone kept, planned without what an adapter holds
    # of a layer apart (`_bare`).
    layered = stored_layers(model, held, banks=banks, lazily=True, planned_from=_bare(held))
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype), layered)
    return jax.eval_shape(functools.partial(unpacked, model), shapes)


def _kernels(variables: Variables) -> Iterator[tuple[Path, tuple[int, ...]]]:
    """A plain, packed or frozen projection has the same module name.
    Its factors bind the logical kernel, independent of its storage.
    """
    for collection in ("params", QUANTIZATION):
        for path in traverse_util.flatten_dict(dict(variables.get(collection, {}))):
            if path[-1] == "kernel" or (collection == QUANTIZATION and path[-1] == FROZEN_FP8[0]):
                yield path[:-1], matrix_geometry(variables, ("params", *path[:-1])).shape


def _kernel_layout(module: Path, shape: tuple[int, ...]) -> WeightLayout:
    """The file's output axis precedes the input axis, inside any expert axis."""
    *experts, inner, out = shape
    lead = tuple(range(len(experts)))
    return WeightLayout(f"{'.'.join(module)}.weight", (("params", *module, "kernel"),),
                        (*experts, out, inner), (*lead, len(lead) + 1, len(lead)))


def _components(layouts: Mapping[str, WeightLayout]) -> frozenset[str]:
    """Return the named components these layouts bind.

    A pipeline source names each weight under the component that holds it,
    `unet/down_blocks...`; a decoder and a registry-built model name theirs
    under the model's own root, which is the one unnamed component the
    reference injects into and matches its patterns against.
    """
    return frozenset(layout.name.partition("/")[0]
                     for layout in layouts.values() if "/" in layout.name)


def _component(components: frozenset[str], module: str) -> tuple[str, str]:
    """Split one module name of a file into (component, name relative to it)."""
    component, _, relative = module.partition(".")
    return (component, relative) if component in components else ("", module)
