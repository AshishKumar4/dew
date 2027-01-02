"""A quantized source's bindings at load time, beside its weights' decoding (`dew.interop.codecs`): the
input quantization its products compute under (`input_quantization`) and what a release states of it
(`release_rounding`), and the weights a load serves packed (`Pretrained.load`'s `packed_weights`:
`packed_banks`, `with_banks`, `bank_axes`), an MXFP4, NVFP4 or MXFP8 source's experts and a ModelOpt source's
W4A16_NVFP4 Linears."""

from __future__ import annotations

import dataclasses
import logging
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.typing import DTypeLike

from dew import _records
from dew.interop import decoder_parts, hf_decoders, unread
from dew.interop.codecs import QUANTIZATION_CONFIG, PackedWeight, SourceQuantization, inkling2_bank
from dew.interop.loop_release import decoder_of, unlooped, with_decoder
from dew.interop.safetensors_io import LazyTensors
from dew.interop.streaming import WeightLayout
from dew.nn.backbones.layer_names import LAYERS
from dew.nn.coded_rows import EXPERT_PROJECTIONS, ExpertForms, expert_forms
from dew.nn.kernels.formats import PackedBank
from dew.nn.protocols import RoundsExperts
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
                        codec: SourceQuantization | None, grid: Mapping[str, unread.Stored],
                        names: Collection[str]) -> tuple[nn.Module, Variables]:
    """The model computing under the input quantization its source declares: the rows it rounds at scales
    formed as it runs (`rounded_inputs`, by the source's stored `names`), and each stored input scale, written
    into the `QUANTIZATION` variables of every Linear its source weight binds.

    A source weight split along its outputs (Phi-3's fused `qkv_proj`, `gate_up_proj`) binds one
    Linear a member, each reading the fused projection's one input, so each takes its scale. An
    expert stack's members read their own tokens, and a split along the inputs reads parts of the
    input, which one stored scale does not quantize; those are refused before returning a model
    with the wrong activation forward. Every stored scale must bind a Linear. `codec` is the source's
    quantization (`source_quantization`), None for a source of none.
    """
    from dew.quantization import INPUT_SCALES, QUANTIZATION, InputQuantization, InputQuantizer

    model, variables = rounded_inputs(model, variables, layouts, codec, names)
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


_LAYER = re.compile(r"\.layers\.(\d+)\.")
"""The decoder layer a stored tensor's name numbers."""


class Rounded(NamedTuple):
    """The input rows a model rounds as it runs, at scales formed of them: the formats of each expert layer's,
    by its index (`dew.nn.coded_rows.expert_forms`: one for every projection, or each projection's own where
    its release rounds some alone), and the format (`dew.nn.coded_rows.row_format`) of each Linear's, by its
    scope in the stored variables, `/`-joined."""

    experts: Mapping[int, ExpertForms]
    linears: Mapping[str, str]


def declared_rounding(layouts: tuple[WeightLayout, ...], codec: SourceQuantization | None,
                      names: Collection[str]) -> Rounded:
    """The input rows a source's config declares rounded as its model runs (`SourceQuantization.input_rows`):
    those of each weight it stores quantized, by its stored `names`, a routed expert's projection in its
    format, one its layer's experts store as they are reading its rows as they are, and a layer whose every
    projection rounds to one format holding that one. A layer it leaves dense reads its input as it is,
    whatever the scheme. Inkling 2 stores a layer's experts as banks (`codecs.inkling2_bank`), whose layouts
    are each expert's, so its layer is the one its name numbers: NVFP4 where it holds a factor an expert,
    else MXFP8 (vLLM's `Inkling2Experts` at 627372b04)."""
    experts: dict[int, ExpertForms] = {}
    linears: dict[str, str] = {}
    if codec is None:
        return Rounded(experts, linears)
    declared, partners = codec.input_rows, codec.partners

    def form_of(name: str) -> str | None:
        form = declared(name)
        return form if form is not None and any(part in names for part in partners(name)) else None

    for name in filter(inkling2_bank, names):
        if form_of(name) is not None:
            numbered = _LAYER.search(name)
            assert numbered is not None, f"{name} is a decoder layer's bank"
            experts[int(numbered[1])] = "nvfp4" if name + "_amax" in names else "mxfp8"
    # Each expert layer's projections, every one its experts store, and the format each reads its rows in.
    projections: dict[int, dict[str, str | None]] = {}
    for layout in layouts:
        form = form_of(layout.name)
        for path in layout.paths:
            if layout.expert_index is not None:
                if (projection := _projection(layout.name, path, form)) is None:
                    continue
                for layer in (int(part.removeprefix(LAYERS)) for part in path if part.startswith(LAYERS)):
                    held = projections.setdefault(layer, {}).setdefault(projection, form)
                    if held != form:
                        raise ValueError(f"layer {layer}'s experts store their {projection} as {held} and as "
                                         f"{form} ({layout.name}): one projection's rows round to one format")
            elif form is None:
                continue
            elif path[-1] == "kernel":
                if layout.concatenate not in (None, -1):
                    raise ValueError(f"{layout.name} splits its inputs among several Linears, and the blocks "
                                     "its config rounds them in lie across the split")
                linears["/".join(path[1:-1])] = form
    for layer, forms in projections.items():
        # A layer whose every stored projection rounds to one format holds that one, else each its own.
        alike = set(forms.values())
        if (stated := alike.pop() if len(alike) == 1 else expert_forms(forms)) is not None:
            experts[layer] = stated
    return Rounded(experts, linears)


def _projection(name: str, path: tuple[str, ...], form: str | None) -> str | None:
    """The expert projection (`EXPERT_PROJECTIONS`) whose kernel the stored weight `name` fills at `path`,
    None for any other leaf of an expert's (a bias, a mixture's own projection); refused where its rows round
    to `form` and it fills no one projection's kernel, whose rows no expert layer rounds apart."""
    found = [part for part in path if part in EXPERT_PROJECTIONS]
    if path[-1] == "kernel" and len(found) == 1:
        return found[0]
    if form is not None:
        raise ValueError(f"{name} rounds its rows to {form} and fills {'/'.join(path)}, no one projection's "
                         "kernel of an expert's MLP")
    return None


def rounded_inputs(model: nn.Module, variables: Variables, layouts: tuple[WeightLayout, ...],
                   codec: SourceQuantization | None, names: Collection[str]) -> tuple[nn.Module, Variables]:
    """`model` and its variables rounding the input rows its source declares (`declared_rounding`): the
    experts' by their mixture (`Mixture.expert_inputs`), the Linears' by the marks of their sites
    (`InputQuantization`). One that declares none leaves both as they are."""
    from dew.quantization import INPUT_SCALES, QUANTIZATION, InputQuantization

    experts, linears = declared_rounding(layouts, codec, names)
    if experts:
        decoder = decoder_of(model)
        if not isinstance(decoder, RoundsExperts):
            raise ValueError(f"the source declares its experts' inputs rounded, which a "
                             f"{type(decoder).__name__} does not compute: load it with unrounded_inputs=True "
                             "for its weights alone")
        model = with_decoder(model, decoder.with_expert_inputs(experts))
    if not linears:
        return model, variables
    (form,) = set(linears.values())
    record = InputQuantization(sites=tuple((site, "fp8_rows") for site in sorted(linears)), rows=form)
    marks = unflatten_dict({(*site.split("/"), INPUT_SCALES["fp8_rows"]): np.ones((), np.float32)
                            for site in linears})
    return record.apply(model), {**variables, QUANTIZATION: marks}


def _keeps_rounding(model: nn.Module, layouts: tuple[WeightLayout, ...], codec: SourceQuantization | None,
                    names: Collection[str]) -> bool:
    """Whether `model` rounds the inputs its source declares, at scales formed as it runs and at stored ones
    alike, so its release states what the source's does; False where it rounds none of them. No release states
    another rounding: refused."""
    from dew.quantization import InputQuantization
    from dew.registry import wrapper_layers

    declared, decoder = declared_rounding(layouts, codec, names), decoder_of(model)
    records = [record for layer in wrapper_layers(type(model))[1]
               if isinstance(record := layer._dew_wrapper(), InputQuantization)]
    linears = {site: record.rows for record in records for site, kind in record.sites if kind == "fp8_rows"}
    scaled = {site: kind for record in records for site, kind in record.sites if kind != "fp8_rows"}
    # Each routed layer's projections' formats as the experts read them, whichever spelling states them.
    experts = stated = {}
    if isinstance(decoder, RoundsExperts):
        experts = decoder.projection_inputs()
        stated = decoder.with_expert_inputs(declared.experts).projection_inputs()
    if not experts and not linears and not scaled:
        return not stated and not declared.linears and not _input_scales(codec, names)
    held = {"/".join(site): kind for kind, sites in _input_bindings(layouts, codec, names).values()
            for site in sites} if codec is not None and _input_scales(codec, names) else {}
    if (experts, linears, scaled) == (stated, declared.linears, held):
        return True
    raise decoder_parts.ExportRefused(
        f"this model rounds its experts' inputs to {experts} and those of {len(linears) + len(scaled)} "
        f"Linears, and a load of the release it writes rounds them to {stated} and those of "
        f"{len(declared.linears) + len(held)}, by its quantization_config")


def _input_scales(codec: SourceQuantization | None, names: Collection[str]) -> frozenset[str]:
    """The input scales among a source's stored `names`; none of a codec that stores none."""
    if codec is None or codec.input_scale_dtype is None:
        return frozenset()
    return frozenset(name for name in names if name.endswith(codec.input_suffix))


class ReleaseRounding(NamedTuple):
    """What a release of a model states of the input rows it rounds, decided once (`release_rounding`):
    whether the model rounds those its source declares (`kept`; else none, its release stating the same
    weights over inputs left as they are, `config`), and the model the release's tensors are translated from,
    as its config alone reads it back, no expert's inputs rounded (`exported`)."""

    kept: bool
    exported: nn.Module

    def config(self, config: Mapping[str, object]) -> Mapping[str, object]:
        """The config the release publishes of its source's `config`: the source's where the model keeps its
        rounding, else the same weights over inputs left as they are, so a load computes what the model does:
        ModelOpt's `W4A16_NVFP4` (its FP8 states no such weights: refused), compressed-tensors groups of no
        `input_activations`, or an fp8 format of no `activation_scheme`."""
        return config if self.kept else _unrounded_config(config)


def release_rounding(model: nn.Module, config: Mapping[str, object], layouts: tuple[WeightLayout, ...],
                     codec: SourceQuantization | None, names: Collection[str]) -> ReleaseRounding:
    """The rounding a release of `model` of `config` states (`ReleaseRounding`), of the model its release
    translates (a residual-read loop's the decoder it repeats, `loop_release.unlooped`), refused where no
    config states what it rounds (`_keeps_rounding`): one decision its tensors, its weights' codec and its
    config read alike."""
    model, _ = unlooped(model, config)
    kept = _keeps_rounding(model, layouts, codec, names)
    decoder = decoder_of(model)
    exported = (with_decoder(model, decoder.with_expert_inputs({})) if isinstance(decoder, RoundsExperts)
                else model)
    return ReleaseRounding(kept, exported)


def _unrounded_config(config: Mapping[str, object]) -> Mapping[str, object]:
    """`config`'s quantization over inputs left as they are (`ReleaseRounding.config`)."""
    held = config if config.get(QUANTIZATION_CONFIG) is not None else _records.record(
        config["text_config"], "text_config")
    stated = dict(_records.record(held[QUANTIZATION_CONFIG], QUANTIZATION_CONFIG))
    if stated["quant_method"] == "fp8":
        del stated["activation_scheme"]
    elif stated["quant_method"] == "modelopt" and stated["quant_algo"] == "MIXED_PRECISION":
        layers = _records.record(stated["quantized_layers"], "quantized_layers")
        stated["quantized_layers"] = {name: _weights_alone(_records.record(layer, name))
                                      for name, layer in layers.items()}
    elif stated["quant_method"] == "modelopt":
        stated = dict(_weights_alone(stated))
    else:
        groups = _records.record(stated["config_groups"], "config_groups")
        stated["config_groups"] = {name: {**_records.record(group, name), "input_activations": None}
                                   for name, group in groups.items()}
    held = {**held, QUANTIZATION_CONFIG: stated}
    return held if config.get(QUANTIZATION_CONFIG) is not None else {**config, "text_config": held}


def _weights_alone(entry: Mapping[str, object]) -> Mapping[str, object]:
    """A ModelOpt algorithm's `entry` (a config's, or one of its layers') over inputs left as they are."""
    if entry["quant_algo"] not in ("NVFP4", "W4A16_NVFP4"):
        raise decoder_parts.ExportRefused(
            f"ModelOpt states no {entry['quant_algo']} weights over inputs left as they are, which this "
            "model, loaded with unrounded_inputs, computes: save a load that rounds them")
    return {**entry, "quant_algo": "W4A16_NVFP4"}


def requantized(codec: SourceQuantization | None, tensors: Mapping[str, np.ndarray], values: Variables,
                layouts: tuple[WeightLayout, ...], names: Collection[str],
                specs: Mapping[str, jax.ShapeDtypeStruct]) -> Mapping[str, np.ndarray]:
    """`tensors` with the weights the source stored quantized, by their `names` and its stored tensors'
    `specs`, encoded in `codec`, the format the release's own config states (`ReleaseRounding.config`),
    beside the input scales `values` hold: a tensor of the source's that format has none of (the scale of an
    input the release leaves as it is) is no part of it. Each weight is encoded as its stored tensors are
    read, a group at a time, from the values held."""
    assert codec is not None, "a quantized source's release states its format"
    written = {part for name in names for part in (name, *codec.partners(name))}
    stored = {part: spec for part, spec in specs.items() if part in written}
    return codec.requantize(tensors, names, stored, inputs=exported_inputs(values, layouts, codec, stored))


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
                     quantization: SourceQuantization, dtype: DTypeLike, *, rounded: bool = True,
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
    _packing(held, quantization, slots(held), dtype, headers=True, rounded=rounded)


def _packing(source: Mapping[str, unread.Stored], codec: SourceQuantization,
             slots: hf_decoders.ExpertSlots | None, dtype: DTypeLike | None, *,
             headers: bool = False, rounded: bool = True) -> dict[str, PackedWeight | str]:
    """A routed projection packs all its members together. Include ordinary
    matrices and aliases beside the quantized names, since either can make
    a partial stack ineligible. A layer's other projections are independent.
    A load that is not `rounded` leaves its products' inputs as they are.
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
            if packed.rounded_rows and not rounded:
                packed = "its product multiplies FP8 rows, and this load leaves its inputs as they are"
            elif slot is None and packed.requires_stack:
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
                 slots: hf_decoders.ExpertSlots | None, dtype: DTypeLike | None = jnp.bfloat16,
                 rounded: bool = True
                 ) -> tuple[dict[str, unread.Stored], dict[str, PackedBank], dict[str, unread.Compared]]:
    """`tensors` with each weight a load serves packed (`Pretrained.load`'s `packed_weights`) taken out of the
    source's decoding, and those weights by their source names as packed banks built on the host, exactly the
    values the source's codes state, each as its format reads it (`SourceQuantization.as_packed`): a 4-bit
    one's words (`dew.nn.kernels.formats.NvFp4`: an MXFP4 or NVFP4 source's expert banks, ModelOpt's
    W4A16_NVFP4 Linears), of any depth (`NvFp4.of`), an MXFP8 one's planes (`MxFp8Bank`), its stored
    tensors as they are, and an FP8 one's of 128-deep blocks (`Fp8Bank`), where the load is `rounded`: its
    products read their input rows rounded as its config declares. In each one's place an unread leaf of its
    decoded shape and dtype, which the decoder's translation binds as it binds a load without weights
    (`unread.Unread`), and `with_banks` replaces. A weight its format packs none of (its reason: a 2-D MXFP4
    weight, its experts' powers past one tensor scale's reach, a ModelOpt FP8 product, an MXFP8 layer's own
    Linear) is decoded as the source states it, its values exactly, and named in the load's log with why,
    once a load. `quantization` is the source's (`source_quantization`), which `Pretrained.load` refuses a
    source of none for. Beside them, each packed weight as an alias check compares it before the unread leaf
    takes its place (`quantized_weights.source_aliases`): its stored tensors and decoded rows
    (`unread.Sliced`, never decoded whole), or of a load reading no values its unread leaf."""
    source, tensors, banks, compared = tensors, dict(tensors), {}, {}
    for name, packed in _packing(source, quantization, slots, dtype, rounded=rounded).items():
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
    """`bank`'s output columns `columns` (indices along its width, `along_width`); of a bank of shapes alone
    (`weights=False`), its shapes."""
    def selected(held: PackedBank) -> PackedBank:
        return held.along_width(lambda leaf, axis: leaf[(..., columns, *(slice(None),) * (-axis - 1))])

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
        # Every expert's indices are one row's (`broadcast_to`), so the view of a part is the same memory for
        # each: what is compared and read is a part a path, no expert's own.
        views = {(held.__array_interface__["data"][0], held.strides, held.shape): held
                 for held in (np.asarray(rows[part]) for part in parts)}
        first, *others = views.values()
        if path not in params or any(not np.array_equal(first, other) for other in others):
            return False
        columns[path] = first.reshape(-1)
        if _stacked_target(parts, bound, experts, depth, len(columns[path])) != path:
            return False
    for path, picked in columns.items():
        del params[path]
        whole = len(picked) == width and np.array_equal(picked, np.arange(width))
        held[path] = bank if whole else _selected_columns(bank, picked)
    return True


def _bind_fused(bank: PackedBank, layout: WeightLayout, params: dict, held: dict) -> bool:
    """Bind the packed matrix `[in, out]` of a weight its source stores fused along its outputs (Qwen3-Next's
    `in_proj_qkvz`): each Linear's kernel its `layout` splits the weight into takes the bank's columns the
    layout restores of it, so the dense load, this binding and the export read one mapping, no value
    decoded and none of the weight's extent formed: every input's columns are one input's."""
    paths = [path[1:] for path in layout.paths]
    if (len(paths) < 2 or layout.expert_index is not None or layout.padded or len(layout.shape) != 2
            or layout.transpose != (1, 0) or layout.concatenate not in (-1, 1)
            or any((whole[0], whole[-1]) != ("params", "kernel") for whole in layout.paths)
            or any(len(params[path].shape) != 2 for path in paths)):
        return False
    outputs = layout.shape[0]
    places = dataclasses.replace(layout, shape=(outputs, 1)).restored(
        np.arange(outputs)[:, None], [(1, params[path].shape[1]) for path in paths])
    for path, place in zip(paths, places, strict=True):
        del params[path]
        held[path] = _selected_columns(bank, place[0])
    return True


def with_banks(variables: Variables, layouts: tuple[WeightLayout, ...], banks: Mapping[str, PackedBank], *,
                stacks: Mapping[str, decoder_parts.Stacked] | None = None) -> Variables:
    """`variables` with each packed bank (`packed_banks`) in `QUANTIZATION` under the path its source name's
    layout binds, the unread leaf there taken out of `params`: one path, uncut, whole, and a bank its
    layout reads as it stands (gpt-oss's experts, `[experts, in, out]`, which the expert layers read so,
    `dew.nn.dense.packed_matrix`) or a Linear's kernel its layout transposes from the source's
    `[out, in]` (a ModelOpt weight's, packed `[in, out]` already, which the layer reads so,
    `dew.nn.dense.packed_matrix`), or those of the Linears one weight holds fused, each its own columns
    (`_bind_fused`); or, for a stack's members each its own matrix (a ModelOpt source's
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
        if layout is not None and dense and _bind_fused(bank, layout, params, held):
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
