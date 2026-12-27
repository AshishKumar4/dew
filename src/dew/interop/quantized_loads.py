"""A quantized source's bindings at load time, beside its weights' decoding (`dew.interop.codecs`): the
stored input scales its projections compute under (`input_quantization`), and the weights a load serves
packed (`Pretrained.load`'s `packed_weights`: `packed_banks`, `with_banks`, `bank_axes`), an MXFP4, NVFP4 or
MXFP8 source's experts and a ModelOpt source's W4A16_NVFP4 Linears."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.typing import DTypeLike

from dew.interop import decoder_parts, hf_decoders, unread
from dew.interop.codecs import PackedWeight, SourceQuantization
from dew.interop.safetensors_io import LazyTensors
from dew.interop.streaming import WeightLayout
from dew.nn.kernels.formats import PackedBank
from dew.objectives.base import Variables

if TYPE_CHECKING:
    from dew.quantization import InputKind

_log = logging.getLogger(__name__)


def _input_bindings(layouts: tuple[WeightLayout, ...], codec: SourceQuantization, names: Collection[str]
                    ) -> dict[str, tuple[InputKind, list[tuple[str, ...]]]]:
    """The input scale of each source tensor and every projection that reads it, in either direction."""
    bindings: dict[str, tuple[InputKind, list[tuple[str, ...]]]] = {}
    for layout in layouts:
        part = layout.name.removesuffix('.weight') + codec.input_suffix
        if part not in names:
            continue
        # A kernel leaf is [inputs, outputs]. Only an output split shares one input.
        if (any(path[-1] != 'kernel' for path in layout.paths) or layout.expert_index is not None
                or layout.concatenate not in (None, -1)):
            raise ValueError(f"{layout.name} needs its input QDQ per expert or input part, "
                             "which one stored input scale does not quantize")
        kind = codec.input_kind(layout.name)
        if kind == "none":
            raise ValueError(f"{part} belongs to a weight-only projection")
        _, sites = bindings.setdefault(part, (kind, []))
        sites.extend(path[1:-1] for path in layout.paths)
    unbound = {name for name in names if name.endswith(codec.input_suffix)} - bindings.keys()
    if unbound:
        raise ValueError(f"input scales {sorted(unbound)} bind no Linear")
    return bindings


def input_quantization(model: nn.Module, variables: Variables, layouts: tuple[WeightLayout, ...],
                        codec: SourceQuantization | None, grid: Mapping[str, unread.Stored]
                        ) -> tuple[nn.Module, Variables]:
    """Write each stored input scale into the `QUANTIZATION` variables of every Linear its source
    weight binds, and return the model computing under them.

    A source weight split along its outputs (Phi-3's fused `qkv_proj`, `gate_up_proj`) binds one
    Linear a member, each reading the fused projection's one input, so each takes its scale. An
    expert stack's members read their own tokens, and a split along the inputs reads parts of the
    input, which one stored scale does not quantize; those are refused before returning a model
    with the wrong activation forward. Every stored scale must bind a Linear. `codec` is the source's
    quantization (`source_quantization`), None for a source of none.
    """
    from dew.quantization import INPUT_SCALES, QUANTIZATION, InputKind, InputQuantization, InputQuantizer

    if codec is None or codec.input_scale_dtype is None:
        return model, variables
    sites: dict[tuple[str, ...], tuple[InputKind, unread.Stored]] = {}
    for part, (kind, paths) in _input_bindings(layouts, codec, grid).items():
        scale = unread.held(grid[part])
        if scale.dtype != np.float32 or scale.size != 1:
            raise ValueError(f"{part} must be one float32 stored global scale, "
                             f"got {scale.dtype} {scale.shape}")
        if unread.valued(scale):
            value = float(scale.reshape(()))
            quantizer = (InputQuantizer.fp8(value) if kind == 'fp8' else
                         InputQuantizer.nvfp4(value, codec.input_scale_dtype == 'float8_e4m3fn',
                                              format=codec.input_format))
            stored = np.asarray(quantizer.scale)
        else:
            # A load without its weights holds the scale's shape and dtype; its value is checked on load.
            stored = scale.reshape(())
        for site in paths:
            # A fused tensor and an equal member stored beside it bind one Linear twice: they must
            # quantize its input alike, or one calibration would be silently dropped.
            held_kind, held_scale = sites.setdefault(site, (kind, stored))
            agrees = held_kind == kind and unread.equal(held_scale, stored)
            if not agrees:
                raise ValueError(f"{part} and another input quantizer stored for {'/'.join(site)} disagree")
    if not sites:
        # A source storing no input scale quantizes no input (Inkling 2's banks beside a ModelOpt codec,
        # `codecs.with_expert_banks`): its model as it is.
        return model, variables
    scheme = InputQuantization(codec.input_scale_dtype == 'float8_e4m3fn', codec.input_format,
                               tuple(sorted(('/'.join(path), kind) for path, (kind, _) in sites.items())))
    held = unflatten_dict({(*path, INPUT_SCALES[kind]): scale for path, (kind, scale) in sites.items()})
    return scheme.apply(model), {**variables, QUANTIZATION: held}


def exported_inputs(variables: Variables, layouts: tuple[WeightLayout, ...], codec: SourceQuantization,
                    specs: Mapping[str, jax.ShapeDtypeStruct]) -> Mapping[str, np.ndarray]:
    """Read calibrated scales with their weight. A fused projection can state only one value."""
    from dew.collective import read_home
    from dew.quantization import INPUT_SCALES, QUANTIZATION

    if codec.input_scale_dtype is None:
        return {}
    bindings = _input_bindings(layouts, codec, specs)
    scales = {part: [(*path, INPUT_SCALES[kind]) for path in paths]
              for part, (kind, paths) in bindings.items()}
    held = flatten_dict(dict(variables.get(QUANTIZATION, {})))
    active = {path for path in held if path[-1] in INPUT_SCALES.values()}
    changed = active ^ {site for sites in scales.values() for site in sites}
    if changed:
        raise decoder_parts.ExportRefused(f"input quantizers differ from the source at {sorted(changed)}")

    def build(part: str) -> np.ndarray:
        values = [read_home(held[site]).reshape(specs[part].shape) for site in scales[part]]
        if any(not np.array_equal(value, values[0]) for value in values[1:]):
            raise decoder_parts.ExportRefused(f"{part} cannot hold different scales for {scales[part]}")
        return values[0]

    return LazyTensors({part: specs[part] for part in scales}, build)


def refuse_unrounded(tensors: Callable[[], Mapping[str, unread.Stored] | None],
                     quantization: SourceQuantization, dtype: DTypeLike, *,
                     slots: Callable[[Mapping[str, unread.Stored]], hf_decoders.ExpertSlots | None]) -> None:
    """Refuse a load serving any of its `tensors()`' weights packed (`packed_banks`: those its format
    reads as packed banks, `SourceQuantization.as_packed`) that computes in another `dtype` than bfloat16:
    every packed product reads its rows in bfloat16 (`dew.nn.dense.Dense._packed`, its experts' products
    alike), which a load computing in float32 would not, an input its layer quantizes (W4A4's) rounding
    twice besides; a load packing none computes as it asks. A bfloat16 load reads no tensor.
    Read off the headers at a load's admission, before any of its weights is fetched (`Pretrained.load`,
    None where its source states none), or at its translation off the tensors a source stating
    no headers (PyTorch pickles alone) read."""
    if np.dtype(dtype) == np.dtype(jnp.bfloat16) or (held := tensors()) is None:
        return
    # Only a definite bank can refuse a full read before its values
    # arrive. One unresolved scale decides its entire routed projection.
    _packing(held, quantization, slots(held), dtype, headers=True)


def _packing(source: Mapping[str, unread.Stored], codec: SourceQuantization,
             slots: hf_decoders.ExpertSlots | None, dtype: DTypeLike | None, *,
             headers: bool = False) -> dict[str, PackedWeight | str]:
    """A routed projection packs all its members together. Include ordinary
    matrices and aliases beside the quantized names, since either can make
    a partial stack ineligible. A layer's other projections are independent.
    """
    names = codec.names(source)
    encoded = set(names)
    weights: dict[str, PackedWeight | str] = {}
    stacks: dict[tuple[str, ...], list[str]] = {}
    for name in codec.tensor_names(source, names=names):
        slot = None if slots is None else slots(name)
        if slot is not None:
            stacks.setdefault(slot[0], []).append(name)
        if name not in encoded:
            continue
        packed = codec.as_packed(source, name)
        if isinstance(packed, PackedWeight):
            if slot is None and packed.requires_stack:
                packed = "its layer multiplies a decoded matrix outside a routed expert bank"
            elif headers and packed.unread_scales:
                packed = "packing depends on the stored scales"
            elif headers and slot is None and dtype is not None:
                # One definite product settles admission without reading
                # any later bank's exponent plane.
                _check_products(dtype)
        weights[name] = packed
    for members in stacks.values():
        if any(name not in weights or isinstance(weights[name], str) for name in members):
            for name in members:
                if isinstance(weights.get(name), PackedWeight):
                    weights[name] = "another expert in its stack is dense"
    if dtype is not None and any(isinstance(x, PackedWeight) for x in weights.values()):
        _check_products(dtype)
    return weights


def _check_products(dtype: DTypeLike) -> None:
    if np.dtype(dtype) != np.dtype(jnp.bfloat16):
        raise ValueError(f"a packed load's products read their rows in bfloat16, and this load computes in "
                         f"{np.dtype(dtype)}: load it at dtype='bfloat16', or without packed_weights")


def resumed_banks(model: nn.Module, stored: Variables, layouts: tuple[WeightLayout, ...],
                  stacks: Mapping[str, decoder_parts.Stacked] | None, banks: Mapping[str, PackedBank],
                  dtype: DTypeLike) -> dict[str, PackedBank]:
    """Resolve a header-only read by the selected step's collections.
    Use the same translation paths for individual experts, fused stacks
    and wrappers, and read any scanned runs in their per-layer form.
    """
    from dew.nn.backbones.layer_names import stored_layers
    from dew.quantization import QUANTIZATION

    tree = stored_layers(model, stored, banks=True, lazily=True)
    held = tree.get(QUANTIZATION, {})
    bound = {layout.name: layout for layout in layouts}

    def packed(name: str) -> bool:
        stack = None if stacks is None else stacks.get(name)
        parts = (name,) if stack is None else stack.parts
        for part in parts:
            for path in bound[part].paths:
                node = held
                for key in path[1:]:
                    if key not in node:
                        return False
                    node = node[key]
        return True

    selected = {name: bank for name, bank in banks.items() if packed(name)}
    if selected:
        _check_products(dtype)
    return selected


def packed_banks(tensors: Mapping[str, unread.Stored], quantization: SourceQuantization, *,
                 slots: hf_decoders.ExpertSlots | None, dtype: DTypeLike | None = jnp.bfloat16
                 ) -> tuple[dict[str, unread.Stored], dict[str, PackedBank], dict[str, unread.Compared]]:
    """`tensors` with each weight a load serves packed (`Pretrained.load`'s `packed_weights`) taken out of the
    source's decoding, and those weights by their source names as packed banks built on the host, exactly the
    values the source's codes state, each as its format reads it (`SourceQuantization.as_packed`): a 4-bit
    one's words (`dew.nn.kernels.formats.NvFp4`: an MXFP4 or NVFP4 source's expert banks, ModelOpt's
    W4A16_NVFP4 Linears), of any depth (`NvFp4.of`), and an MXFP8 one's planes (`MxFp8Bank`), its stored
    tensors as they are. In each one's place an unread leaf of its decoded shape and dtype, which the
    decoder's translation binds as it binds a load without weights (`unread.Unread`), and `with_banks`
    replaces. A weight its format packs none of (its reason: a 2-D MXFP4 weight, its experts' powers past one
    tensor scale's reach, a ModelOpt FP8 product, an MXFP8 layer's own Linear) is decoded as the source states
    it, its values exactly, and named in the load's log with why, once a load. `quantization` is the source's
    (`source_quantization`), which `Pretrained.load` refuses a source of none for. Beside them, each packed
    weight as an alias check compares it before the unread leaf takes its place
    (`quantized_weights.source_aliases`): its stored tensors and decoded rows (`unread.Sliced`, never decoded
    whole), or of a load reading no values its unread leaf."""
    source, tensors, banks, compared = tensors, dict(tensors), {}, {}
    for name, packed in _packing(source, quantization, slots, dtype).items():
        if isinstance(packed, str):
            _log.warning("packed_weights: %s stays dense: %s", name, packed)
            continue
        parts = (name, *quantization.partners(name))
        stored = tuple(source[part] for part in parts if part in source)
        for part in parts:
            tensors.pop(part, None)
        tensors[name] = unread.Unread(packed.shape, np.dtype(np.float32))
        banks[name] = packed.bank()
        compared[name] = (unread.Sliced(packed.shape, stored, packed.rows)
                          if all(unread.valued(tensor) for tensor in stored) else tensors[name])
    return tensors, banks, compared


def _kernel_of(layout: WeightLayout, bank: PackedBank) -> bool:
    """Whether `layout` binds a Linear's kernel `[in, out]` from the source's `[out, in]` weight `bank`
    packs, transposed whole (a layer whose kernel holds more axes, a DenseGeneral's heads, reads no packed
    matrix)."""
    return (layout.transpose == (1, 0) and tuple(layout.shape) == tuple(reversed(bank.shape))
            and layout.paths[0][-1] == "kernel")


def _selected_columns(bank: PackedBank, columns: np.ndarray) -> PackedBank:
    """`bank`'s output columns `columns` (indices along its width), read off each plane its width lies on
    (`leaf_axes`), any other as it is; of a bank of shapes alone (`weights=False`), its shapes."""
    laid = bank.leaf_axes((*(None,) * (len(bank.shape) - 1), "width"))

    def selected(held: PackedBank) -> PackedBank:
        return dataclasses.replace(held, **{
            name: getattr(held, name)[(*(slice(None),) * axes.index("width"), columns)]
            for name, axes in laid.items() if "width" in axes})

    abstract = any(isinstance(plane, jax.ShapeDtypeStruct) for plane in jax.tree.leaves(bank))
    return jax.eval_shape(selected, bank) if abstract else selected(bank)


def _stacked_target(parts: Sequence[str], bound: Mapping[str, WeightLayout],
                    experts: int, depth: int, width: int) -> tuple[str, ...] | None:
    """Single `params` kernel path bound by `experts` unstacked expert layouts `(width, depth)` transposed
    `(1, 0)` with `expert_index == 0..experts-1`, else None."""
    if len(parts) != experts:
        return None
    target: tuple[str, ...] | None = None
    for expert, part in enumerate(parts):
        layout = bound.get(part)
        if (layout is None or len(layout.paths) != 1 or layout.paths[0][0] != "params"
                or layout.expert_index != expert or layout.transpose != (1, 0)
                or layout.concatenate is not None or layout.padded or layout.chunks
                or tuple(layout.shape) != (width, depth) or layout.paths[0][-1] != "kernel"):
            return None
        path = layout.paths[0][1:]
        if target is None:
            target = path
        elif target != path:
            return None
    return target


def _bind_stacked_bank(bank: PackedBank, stack: decoder_parts.Stacked,
                       bound: Mapping[str, WeightLayout], params: dict, held: dict) -> bool:
    """Bind a packed `[experts, in, out]` bank whose release tensor its family's `Restacked` unstacks
    (`stack`) into per-expert layouts: each kernel those layouts bind takes the bank's output columns the
    stack's own view gives its parts (`Stacked.split` of the rows' indices: an interleaved gate and up's even
    and odd rows, a plain stack's every row), so the dense load, this binding and the export read one
    mapping; no value dequantized."""
    experts, depth, width = bank.shape
    rows = stack.split(np.broadcast_to(np.arange(width)[None, :, None], (experts, width, 1)))
    targets: dict[tuple[str, ...], list[str]] = {}
    for part in stack.parts:
        layout = bound.get(part)
        if layout is None or not layout.paths:
            return False
        targets.setdefault(layout.paths[0][1:], []).append(part)
    columns: dict[tuple[str, ...], np.ndarray] = {}
    for path, parts in targets.items():
        read = {tuple(np.asarray(rows[part]).reshape(-1).tolist()) for part in parts}
        if len(read) != 1 or path not in params:
            return False
        columns[path] = np.asarray(next(iter(read)), np.int64)
        if _stacked_target(parts, bound, experts, depth, len(columns[path])) != path:
            return False
    for path, picked in columns.items():
        del params[path]
        whole = len(picked) == width and np.array_equal(picked, np.arange(width))
        held[path] = bank if whole else _selected_columns(bank, picked)
    return True


def with_banks(variables: Variables, layouts: tuple[WeightLayout, ...], banks: Mapping[str, PackedBank], *,
                stacks: Mapping[str, decoder_parts.Stacked] | None = None) -> Variables:
    """`variables` with each packed bank (`packed_banks`) in `QUANTIZATION` under the path its source name's
    layout binds, the unread leaf there taken out of `params`: one path, uncut, whole, and a bank its
    layout reads as it stands (gpt-oss's experts, `[experts, in, out]`, which the expert layers read so,
    `dew.nn.dense.packed_matrix`) or a Linear's kernel its layout transposes from the source's
    `[out, in]` (a ModelOpt weight's, packed `[in, out]` already, which the layer reads so,
    `dew.nn.dense.packed_matrix`); or, for a stack's members each its own matrix (a ModelOpt source's
    `experts.<k>.<projection>`, row 11674), the members stacked in their experts' order into the one bank
    `[experts, in, out]` their stacked leaf's layouts bind (`_stacked_members`), each member's tensor scale
    its own; any other binding is refused, naming the weight, which a load without `packed_weights`
    decodes."""
    if not banks:
        return variables
    from dew.quantization import QUANTIZATION

    params = dict(flatten_dict(dict(variables["params"])))
    held = dict(flatten_dict(dict(variables.get(QUANTIZATION, {}))))
    bound = {layout.name: layout for layout in layouts}
    members: dict[tuple[str, ...], dict[int, tuple[str, PackedBank]]] = {}
    spelled: dict[object, str] = {}
    for name, bank in banks.items():
        layout = bound.get(name)
        # Spellings of one weight a source stores together (a wrapper's `model.llm.` and `llm.`), checked
        # equal on its values before the banks took their places (`quantized_weights.source_aliases`), are
        # one bank, bound once; each is written back under its own name (`weight_records`).
        stack = None if stacks is None else stacks.get(name)
        target = (stack.name if stack is not None else name if layout is None
                  else (layout.paths, layout.expert_index))
        if spelled.setdefault(target, name) != name:
            continue
        if layout is not None and layout.expert_index is not None:
            if (len(layout.paths) != 1 or layout.paths[0][0] != "params" or layout.concatenate is not None
                    or layout.padded or layout.chunks or len(bank.shape) != 2
                    or not _kernel_of(layout, bank)):
                raise ValueError(f"{name} is expert {layout.expert_index} of {layout.paths}, which a packed "
                                 "bank does not take whole: a stack's member binds one [in, out] slice of "
                                 "its stacked kernel; load it without packed_weights")
            members.setdefault(layout.paths[0][1:], {})[layout.expert_index] = (name, bank)
            continue
        # A Linear's kernel by its rank (`[in, out]`) beside a bank's (`[experts, in, out]`): a tensor scale
        # one a column (`NvFp4.columned`, row 13743) holds a dense matrix's width as a bank's holds its
        # experts.
        if len(bank.shape) not in (2, 3):
            raise ValueError(f"{name} is a packed matrix of shape {bank.shape}: a Linear's kernel [in, out] "
                             "or a bank [experts, in, out]; load it without packed_weights")
        dense = len(bank.shape) == 2
        if (layout is None and not dense and stack is not None
                and _bind_stacked_bank(bank, stack, bound, params, held)):
            continue
        if layout is None or len(layout.paths) != 1 or layout.paths[0][0] != "params" or (
                layout.concatenate is not None or layout.expert_index is not None or layout.padded
                or layout.chunks) or (
                not _kernel_of(layout, bank) if dense else layout.transpose is not None):
            raise ValueError(f"{name} binds {None if layout is None else layout.paths}, which a packed bank "
                             "does not take: it holds a whole [experts, in, out] matrix, or a Linear's "
                             "kernel [in, out], at one path; load it without packed_weights")
        path = layout.paths[0][1:]
        del params[path]
        held[path] = bank
    for path, stack in members.items():
        held[path] = _stacked_members(path, params.pop(path), stack)
    return {**variables, "params": unflatten_dict(params), QUANTIZATION: unflatten_dict(held)}


def _stacked_members(path: tuple[str, ...], leaf, stack: Mapping[int, tuple[str, PackedBank]]) -> PackedBank:
    """The bank `[experts, in, out]` a stacked kernel at `path` (its unread `leaf`) holds of its members'
    packed matrices (`stack`, by expert: each its source name and `[in, out]` matrix), in their experts'
    order: every field stacked on a leading expert axis, each member's tensor scale its own (`NvFp4`'s
    `scale` `[experts]`). Every expert of the leaf a member, of one format, shape and form; any other stack
    is refused, naming the leaf, which a load without `packed_weights` decodes."""
    experts, *_ = leaf.shape
    if sorted(stack) != list(range(experts)):
        raise ValueError(f"{'/'.join(path)} stacks {experts} experts, of which {sorted(stack)} are packed: "
                         "a packed bank holds every expert's matrix; load it without packed_weights")
    ordered = [stack[expert][1] for expert in range(experts)]
    if len({(type(bank), bank.shape, bank.form) for bank in ordered}) != 1:
        raise ValueError(f"{'/'.join(path)}'s experts' packed matrices differ in format, shape or form, "
                         "which one bank does not hold; load it without packed_weights")

    def stacked(*fields):
        if all(isinstance(field, np.ndarray) for field in fields):
            return np.stack(fields)
        # A load without values holds the bank's shapes, as it holds a weight's (`packed_banks`).
        return jax.ShapeDtypeStruct((len(fields), *np.shape(fields[0])), fields[0].dtype)

    bank = jax.tree.map(stacked, *ordered)
    if tuple(bank.shape) != tuple(leaf.shape):
        raise ValueError(f"{'/'.join(path)} is {tuple(leaf.shape)} and its experts' packed matrices "
                         f"stack to {tuple(bank.shape)}; load it without packed_weights")
    return bank
