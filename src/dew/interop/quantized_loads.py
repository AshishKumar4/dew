"""A quantized source's bindings at load time, beside its weights' decoding (`dew.interop.codecs`): the
stored input scales its projections compute under (`input_quantization`), and the 4-bit weights a load
serves packed (`Pretrained.load`'s `packed_weights`: `packed_banks`, `with_banks`, `bank_axes`), an MXFP4
source's expert banks and a ModelOpt source's W4A16_NVFP4 Linears."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.typing import DTypeLike

from dew.interop import decoder_parts, unread
from dew.interop.codecs import SourceQuantization
from dew.interop.streaming import WeightLayout
from dew.nn.kernels.formats import NvFp4
from dew.objectives.base import Variables

_log = logging.getLogger(__name__)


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
    consumed: set[str] = set()
    for layout in layouts:
        part = layout.name.removesuffix('.weight') + codec.input_suffix
        if part not in grid:
            continue
        # A kernel leaf is [inputs, outputs]: a split on its last axis splits the outputs.
        if (any(path[-1] != 'kernel' for path in layout.paths) or layout.expert_index is not None
                or layout.concatenate not in (None, -1)):
            raise ValueError(f"{layout.name} needs its input QDQ per expert or input part, "
                             "which one stored input scale does not quantize")
        consumed.add(part)
        scale = unread.held(grid[part])
        if scale.dtype != np.float32 or scale.size != 1:
            raise ValueError(f"{part} must be one float32 stored global scale, "
                             f"got {scale.dtype} {scale.shape}")
        kind: InputKind = 'fp8' if codec.input_kind(layout.name) == 'fp8' else 'nvfp4'
        if unread.valued(scale):
            value = float(scale.reshape(()))
            quantizer = (InputQuantizer.fp8(value) if kind == 'fp8' else
                         InputQuantizer.nvfp4(value, codec.input_scale_dtype == 'float8_e4m3fn',
                                              format=codec.input_format))
            stored = np.asarray(quantizer.scale)
        else:
            # A load without its weights holds the scale's shape and dtype; its value is checked on load.
            stored = scale.reshape(())
        for path in layout.paths:
            site = path[1:-1]
            # A fused tensor and an equal member stored beside it bind one Linear twice: they must
            # quantize its input alike, or one calibration would be silently dropped.
            held_kind, held_scale = sites.setdefault(site, (kind, stored))
            agrees = held_kind == kind and unread.equal(held_scale, stored)
            if not agrees:
                raise ValueError(f"{layout.name}'s input quantizer and another stored for "
                                 f"{'/'.join(site)} disagree; one Linear takes one")
    unbound = {name for name in grid if name.endswith(codec.input_suffix)} - consumed
    if unbound:
        raise ValueError(f"input scales {sorted(unbound)} bind no Linear; an unbound scale would "
                         "drop its QDQ")
    if not sites:
        # A source storing no input scale quantizes no input (Inkling 2's banks beside a ModelOpt codec,
        # `codecs.with_expert_banks`): its model as it is.
        return model, variables
    scheme = InputQuantization(codec.input_scale_dtype == 'float8_e4m3fn', codec.input_format,
                               tuple(sorted(('/'.join(path), kind) for path, (kind, _) in sites.items())))
    held = unflatten_dict({(*path, INPUT_SCALES[kind]): scale for path, (kind, scale) in sites.items()})
    return scheme.apply(model), {**variables, QUANTIZATION: held}


def bank_axes(table: Mapping[tuple[str, ...], tuple[str | None, ...]], variables: Variables
               ) -> dict[tuple[str, ...], tuple[str | None, ...]]:
    """`table` (a model's drawn axes, `decoder_axes`) with each packed bank's leaves (`with_banks`) at its
    dense matrix's axes as the bank lays them out (`NvFp4.leaf_axes`, an expert bank's and a Linear's
    kernel's alike), by their fields' paths (`dew.nn.sharding.parameter_path`), as placement reads a
    leaf's."""
    from dew.quantization import QUANTIZATION

    banks = {path: bank for path, bank in flatten_dict(
        dict(variables.get(QUANTIZATION, {})), is_leaf=lambda _, leaf: isinstance(leaf, NvFp4)).items()
        if isinstance(bank, NvFp4)}
    held = dict(table)
    for path, bank in banks.items():
        dense = table.get(("params", *path))
        if dense is None:
            continue
        for name, axes in bank.leaf_axes(dense).items():
            held[(QUANTIZATION, *path, name)] = axes
    return held


def refuse_unrounded(banks: Mapping[str, NvFp4], dtype: DTypeLike) -> None:
    """Refuse a load serving `banks` packed (`packed_banks`) that computes in another `dtype` than bfloat16:
    every packed product reads its rows in bfloat16 (`dew.nn.dense.Dense._packed`, its experts' products
    alike), which a load computing in float32 would not; a load packing none computes as it asks."""
    if banks and np.dtype(dtype) != np.dtype(jnp.bfloat16):
        raise ValueError(f"a packed load's products read their rows in bfloat16, and this load computes in "
                         f"{np.dtype(dtype)}: load it at dtype='bfloat16', or without packed_weights")


def rounds_inputs(quantization: SourceQuantization, dtype: DTypeLike) -> bool:
    """Whether a packed load computing in `dtype` may round an input its source quantized twice
    (`refuse_rounded_inputs`), which its tensors tell."""
    return quantization.input_scale_dtype is not None and np.dtype(dtype) != np.dtype(jnp.bfloat16)


def refuse_rounded_inputs(tensors: Mapping[str, unread.Stored], quantization: SourceQuantization,
                          dtype: DTypeLike) -> None:
    """Refuse a packed load (`packed_banks`) computing in another `dtype` than bfloat16 of a weight whose
    layer the source stores an input scale for (W4A4's; a weight-only bank, an MXFP4 or W4A16 expert's,
    quantizes none), read off `tensors`' headers or the tensors themselves. A packed product rounds its rows
    to bfloat16 (`dew.nn.dense.Dense._packed`), so an input its layer quantized and dequantized in another
    dtype would round twice, which its source's product does not."""
    if not rounds_inputs(quantization, dtype):
        return
    for name in sorted(quantization.names(tensors)):
        if (quantization.input_kind(name) != 'none'
                and name.removesuffix('.weight') + quantization.input_suffix in tensors
                and not isinstance(quantization.as_nvfp4(tensors, name), str)):
            raise ValueError(f"{name} quantizes its input, which a packed product reads in bfloat16 alone; "
                             "load it at dtype='bfloat16' or without packed_weights")


def packed_banks(tensors: Mapping[str, unread.Stored], quantization: SourceQuantization
                  ) -> tuple[dict[str, unread.Stored], dict[str, NvFp4], dict[str, unread.Compared]]:
    """`tensors` with each 4-bit weight a load serves packed (`Pretrained.load`'s `packed_weights`) taken
    out of the source's decoding, and those weights by their source names as NVFP4 banks
    (`dew.nn.kernels.formats.NvFp4`, built on the host, exactly the values the source's codes state), each
    as its format reads it (`SourceQuantization.as_nvfp4`: an MXFP4 source's expert banks, ModelOpt's
    W4A16_NVFP4 Linears), of any depth (`NvFp4.of`). In each one's place an unread leaf
    of its decoded shape and dtype, which the decoder's translation binds as it binds a load without weights
    (`unread.Unread`), and `with_banks` replaces. A weight its format reads as no NVFP4 (its reason: a 2-D
    MXFP4 weight, its experts' powers past one tensor scale's reach, a ModelOpt FP8 product) is decoded as
    the source states it, its values exactly, and named in the load's log with why, once a load.
    `quantization` is the source's (`source_quantization`), which `Pretrained.load` refuses a source of none
    for. Beside them, each packed weight as an alias check compares it before the unread leaf takes its
    place (`quantized_weights.source_aliases`): its stored tensors and decoded rows (`unread.Sliced`, never
    decoded whole), or of a load reading no values its unread leaf."""
    source, tensors, banks, compared = tensors, dict(tensors), {}, {}
    for name in quantization.names(source):
        packed = quantization.as_nvfp4(source, name)
        if isinstance(packed, str):
            _log.warning("packed_weights: %s stays dense: %s", name, packed)
            continue
        parts, shape, rows = packed
        placeholder = unread.Unread(shape, np.dtype(np.float32))
        stored = tuple(source[part] for part in (name, *quantization.partners(name)) if part in source)
        if all(isinstance(part, np.ndarray) for part in parts):
            banks[name] = NvFp4.of(*parts)
            compared[name] = unread.Sliced(shape, stored, rows)
        else:
            # A load that reads no values holds the bank's shapes (`jax.eval_shape`), as it holds a weight's.
            banks[name] = jax.eval_shape(NvFp4.of, *parts)
            compared[name] = placeholder
        for part in (name, *quantization.partners(name)):
            tensors.pop(part, None)
        tensors[name] = placeholder
    return tensors, banks, compared


def _kernel_of(layout: WeightLayout, bank: NvFp4) -> bool:
    """Whether `layout` binds a Linear's kernel `[in, out]` from the source's `[out, in]` weight `bank`
    packs, transposed whole (a layer whose kernel holds more axes, a DenseGeneral's heads, reads no packed
    matrix)."""
    return (layout.transpose == (1, 0) and tuple(layout.shape) == tuple(reversed(bank.shape))
            and layout.paths[0][-1] == "kernel")


def _selected_columns(bank: NvFp4, columns: np.ndarray) -> NvFp4:
    """`bank`'s output columns `columns` (indices along its width, `-2` of `words`/`scales`), every other
    field as it is; of a bank of shapes alone (`weights=False`), its shapes (`jax.eval_shape`)."""
    def selected(words, scales, scale):
        picked = (np.take(words, columns, axis=-2), np.take(scales, columns, axis=-2),
                  np.take(scale, columns, axis=-1) if bank.columned else scale)
        return NvFp4(*picked, form=bank.form, depth=bank.depth)

    if isinstance(bank.words, jax.ShapeDtypeStruct):
        return jax.eval_shape(lambda w, s, c: selected(w, s, c), bank.words, bank.scales, bank.scale)
    return selected(bank.words, bank.scales, bank.scale)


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


def _bind_stacked_bank(name: str, bank: NvFp4, stack: decoder_parts.Stacked,
                       bound: Mapping[str, WeightLayout], params: dict, held: dict) -> bool:
    """Bind a packed `[experts, in, out]` `NvFp4` bank whose release tensor its family's `Restacked` unstacks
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


def with_banks(variables: Variables, layouts: tuple[WeightLayout, ...], banks: Mapping[str, NvFp4], *,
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
    members: dict[tuple[str, ...], dict[int, tuple[str, NvFp4]]] = {}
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
                and _bind_stacked_bank(name, bank, stack, bound, params, held)):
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


def _stacked_members(path: tuple[str, ...], leaf, stack: Mapping[int, tuple[str, NvFp4]]) -> NvFp4:
    """The bank `[experts, in, out]` a stacked kernel at `path` (its unread `leaf`) holds of its members'
    packed matrices (`stack`, by expert: each its source name and `[in, out]` matrix), in their experts'
    order: every field stacked on a leading expert axis, each member's tensor scale its own (`NvFp4`'s
    `scale` `[experts]`). Every expert of the leaf a member, of one shape and form; any other stack is
    refused, naming the leaf, which a load without `packed_weights` decodes."""
    experts, *_ = leaf.shape
    if sorted(stack) != list(range(experts)):
        raise ValueError(f"{'/'.join(path)} stacks {experts} experts, of which {sorted(stack)} are packed: "
                         "a packed bank holds every expert's matrix; load it without packed_weights")
    ordered = [stack[expert][1] for expert in range(experts)]
    if len({(bank.shape, bank.form) for bank in ordered}) != 1:
        raise ValueError(f"{'/'.join(path)}'s experts' packed matrices differ in shape or form, which one "
                         "bank does not hold; load it without packed_weights")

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
