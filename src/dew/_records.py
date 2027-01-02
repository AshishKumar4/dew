"""One reader per JSON type, for every config a published file hands over.

A decoder config, a scheduler file, a generation config and a processor file
all arrive from `json.loads`, so every field is an unnarrowed value that has
to be tested before the model is built from it. These are the tests. Each one
names the key and shows the value it refused, so a file that disagrees with
the model it claims to describe says which field disagreed.

This module sits under `dew.nn`, `dew.interop` and `dew.diffusion`, which is
why it is here and not beside the `json_value` encoder in
`dew.telemetry.records`: reading a config is not a telemetry concern, and
that encoder runs the other direction, turning a finished run record into
JSON. The `JSON` alias both directions speak is declared here, once.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import datetime
import functools
import hashlib
import json
import math
import re
import types
import typing
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from numbers import Real

type JSON = None | bool | int | float | str | list['JSON'] | dict[str, 'JSON']


@typing.runtime_checkable
class RecordedSetting(typing.Protocol):
    """A setting that states itself as a record holds it (`dew.objectives.passes.PassWeights`, in its
    objective's training record)."""

    def setting_record(self) -> JSON: ...


@contextlib.contextmanager
def scoped[Value](variable: contextvars.ContextVar[Value], value: Value) -> Iterator[None]:
    """Within the block, `variable` holds `value`; past it, whatever it held before, however the block
    leaves (Python 3.14's tokens are context managers themselves; 3.12's are not)."""
    token = variable.set(value)
    try:
        yield
    finally:
        variable.reset(token)


def duration(value: str) -> datetime.timedelta:
    """A positive recorded duration, in seconds, minutes or hours."""
    match = re.fullmatch(r'(\d+(?:\.\d+)?)(s|m|h)', value)
    if match is None:
        raise ValueError("duration must be positive, such as 30m (s, m and h are supported)")
    whole, _, fraction = match[1].partition('.')
    denominator = 10 ** len(fraction)
    numerator = (
        (int(whole) * denominator + int(fraction or "0")) * {"s": 1, "m": 60, "h": 3600}[match[2]] * 1_000_000
    )
    micros, remainder = divmod(numerator, denominator)
    # timedelta's nearest-microsecond, ties-to-even rounding, without a
    # floating conversion or ambient decimal context.
    if remainder * 2 > denominator or (remainder * 2 == denominator and micros % 2):
        micros += 1
    if micros <= 0:
        raise ValueError("duration must be positive and representable in microseconds")
    return datetime.timedelta(microseconds=micros)


def is_share(value: int | str | datetime.timedelta | None) -> bool:
    """Whether `value`, a cadence or warmup as written, is a share of a run, such as `5%` (`share`)."""
    return isinstance(value, str) and value.endswith("%")


def share(value: str) -> float:
    """The fraction of a run a share such as `5%` or `0.5%` names: above none of it, at most all."""
    match = re.fullmatch(r'(\d+(?:\.\d+)?)%', value)
    fraction = None if match is None else float(match[1]) / 100
    if fraction is None or not 0 < fraction <= 1:
        raise ValueError(f"a share of a run is a percentage above 0 and at most 100, such as 5%, not "
                         f"{value!r}")
    return fraction


def recorded_duration(value: datetime.timedelta) -> str:
    """One canonical spelling, preserving timedelta's microsecond precision."""
    micros = (value.days * 86400 + value.seconds) * 1_000_000 + value.microseconds
    if micros <= 0:
        raise ValueError("duration must be positive")
    if micros % 3_600_000_000 == 0:
        return f'{micros // 3_600_000_000}h'
    if micros % 60_000_000 == 0:
        return f'{micros // 60_000_000}m'
    seconds, fraction = divmod(micros, 1_000_000)
    tail = f'.{fraction:06d}'.rstrip('0') if fraction else ''
    return f'{seconds}{tail}s'


def integer(value: object, key: str) -> int:
    """One integer field. `True` is an int to Python and a flag to a config."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key}={value!r}: this field is an integer")
    return value


def finite(value: object, what: str) -> float:
    """One finite real as a float, NumPy's scalars among them: a reward, a likelihood, a scale.
    A bool is a flag, not a number; it, every non-number, an infinity and a nan are refused with
    ValueError naming `what` and the value."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{what} is a finite number, got {value!r}")
    return float(value)


def real(value: object, key: str) -> float:
    """One real field as a float, an infinity among them (a bound a field may hold, as a module built in
    Python holds `math.inf`): a bool is a flag, and it, every non-number and a NaN are refused."""
    if isinstance(value, bool) or not isinstance(value, Real) or math.isnan(value):
        raise ValueError(f"{key}={value!r}: this field is a real number")
    return float(value)


def number(value: object, key: str) -> float:
    """One real field: an epsilon, a rate, a frequency. An integer is one.

    transformers writes an infinite bound as `{"__float__": "Infinity"}` or
    `{"__float__": "-Infinity"}` rather than as JSON's out-of-spec literal
    (`PreTrainedConfig._encode_special_floats`, 5.16.1), so those two
    records are the one spelling of an infinity a config carries, and the
    only ones read here. Its NaN record, any other mapping and a bare
    non-finite number are refused: no field here is NaN.
    """
    if isinstance(value, Mapping):
        if dict(value) not in ({"__float__": "Infinity"}, {"__float__": "-Infinity"}):
            raise ValueError(f"{key}={value!r}: this field is a finite number or transformers' "
                             "record of an infinity")
        return float(str(value["__float__"]))
    return finite(value, key)


_SPECIAL_FLOATS = {"Infinity": math.inf, "-Infinity": -math.inf, "NaN": math.nan}


def decoded_floats(config: Mapping[str, object]) -> Mapping[str, JSON]:
    """`config`, a config's JSON, with transformers' records of the floats JSON cannot spell
    (`{"__float__": "Infinity"}`, `"-Infinity"`, `"NaN"`, `number`) read back as those floats, at any
    depth, as its own config load reads them before its class sees them
    (`PreTrainedConfig._dict_from_json_file`, 5.17): what a config class built from a mapping takes."""
    return {key: _decoded(value, key) for key, value in config.items()}


def _decoded(value: object, key: str) -> JSON:
    """One config value as its file holds it, transformers' float records read back (`decoded_floats`):
    a mapping's integer keys (a label map's, as a config object's `to_dict` gives them) as the strings
    its file spells them with, which the config class reads back alike."""
    if isinstance(value, Mapping):
        if set(value) == {"__float__"} and value["__float__"] in _SPECIAL_FLOATS:
            return _SPECIAL_FLOATS[str(value["__float__"])]
        return {(str(name) if isinstance(name, int) else text(name, f"{key} record key")):
                _decoded(entry, key) for name, entry in value.items()}
    if isinstance(value, (list, tuple)):
        return [_decoded(entry, key) for entry in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError(f"{key}={value!r}: this field is not a value a JSON config carries")


def boolean(value: object, key: str) -> bool:
    """One flag field, as JSON's true and false."""
    if not isinstance(value, bool):
        raise ValueError(f"{key}={value!r}: this field is a boolean")
    return value


def text(value: object, key: str) -> str:
    """One named field: a dtype, an activation, an architecture."""
    if not isinstance(value, str):
        raise ValueError(f"{key}={value!r}: this field is a string")
    return value


def optional[Given, Value](read: Callable[[Given, str], Value]
                           ) -> Callable[[Given | None, str], Value | None]:
    """`read` for a field its file may state as null."""
    return lambda value, key: None if value is None else read(value, key)


def digest(value: JSON | Mapping | Sequence) -> str:
    """The sha256 of `value` as JSON, its mappings' keys in order: one value's alike in every process."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def record(value: object, key: str) -> Mapping[str, object]:
    """One nested section, whose own fields read through the readers above."""
    if not isinstance(value, Mapping) or any(type(name) is not str for name in value):
        raise ValueError(f"{key}={value!r}: this field is a record of named fields")
    return value


def listed[ItemT](value: object, key: str, *, read: Callable[[JSON, str], ItemT],
                  what: str) -> tuple[ItemT, ...]:
    """One list, each entry read by `read(entry, key)`; `what` names what the list holds, as a
    refusal of anything else says."""
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{key}={value!r}: this field is {what}")
    return tuple(read(entry, key) for entry in value)


integers = functools.partial(listed, read=integer, what="a list of integers")
"""One list of integers: layer indices, token ids, per-layer widths (`listed`)."""

numbers = functools.partial(listed, read=number, what="a list of numbers")
"""One list of finite numbers: per-frequency rotary factors (`listed`)."""

strings = functools.partial(listed, read=text, what="a list of strings")
"""One list of names: a layer pattern, an architecture list (`listed`)."""


def json_value(value: object, key: str) -> JSON:
    """One field narrowed to the JSON its file carries, section and all.

    A scalar, a list of them or a record of them is what `json.loads` can
    produce; anything else reached this field from somewhere other than the
    file, and the key names which field it was.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(entry, key) for entry in value]
    if isinstance(value, Mapping):
        return {text(name, f"{key} record key"): json_value(entry, key)
                for name, entry in value.items()}
    raise ValueError(f"{key}={value!r}: this field is not a value a JSON config carries")


UNREAD = "unread"
"""The field of an inference record naming the parts of the run's tree its model does not read
(`without`), which a loader leaves unrestored (`dew.inference.tasks.SavedRun.variables`): a distillation's
teacher and projections beside the student it saves (`dew.objectives.distillation`)."""

ADDED = "added"
"""The metadata key of a configuration field added after runs were saved with it: declared
`dataclasses.field(default=..., repr=False, metadata={ADDED: True})`, so a run that leaves it at its
default records the configuration it always did (a data step's identity, `dew.data.plan.StepIdentity`)
and resumes under this Dew, and one that sets it records it."""


SAVED_DEFAULT = "saved_default"
"""The metadata key of a configuration field whose default changed after runs were saved leaving it out:
declared `dataclasses.field(default=..., metadata={SAVED_DEFAULT: earlier})`, a saved record that omits it
reads it at `earlier`, the default those runs took (`saved_fields`), so a saved run computes and resumes as
it did; a live record omitting it takes today's default, and every record written since states it."""


RUNS = "runs"
"""The metadata key of a decoder field that says how the model runs or trains, not what it computes:
precision and kernels, dropout, the initialization a loaded model's weights replace. `layer_scalar` is
whether Gemma 4's scalars train, the forward multiplying by them either way; `scale_after_cast` orders a
norm's scale and its cast to the compute dtype, the same product in fp32. An export's config need not
carry such a field (`dew.interop.hf_decoders.refuse_rebuilt`). The decoder declares them
(`dew.nn.backbones.causal_transformer.CausalTransformer`)."""

NUMBERS = "numbers"
"""The metadata key of a field that says in what numbers a module computes, not what (`RUNS`): its
`dtype` and `precision`, which a decoder's and every part of a wrapper's (its towers, projections) spell
alike and no export's config reads back as fields (`dew.interop.hf_decoders.NUMERICS_FIELDS`)."""

TRAINS = "trains"
"""The metadata key of a field that says what a run trains toward though not what its forward computes
(`RUNS`, so an export need not carry it): a masked-diffusion decoder's corruption id. A resume and an average
of runs hold it as they hold what the model computes (`dew._computing.computing_differences`' `kept`): a run
resumed under another, or two runs trained under two, learned another objective."""

ROUNDS = "rounds"
"""The metadata key of a field that orders a model's rounding (`RUNS`): a norm's scale against its cast to the
compute dtype, a softmax's width, which no family's config states and which change what it computes below
float32 alone, so a release states them (`dew.interop.release.ROUNDING`)."""


ATTENTION_KERNEL_HOLDERS = (
    "dew.decision.head:DecisionHead",
    "dew.decision.head:JointSchemaHead",
    "dew.nn.attention_blocks:BasicTransformerBlock",
    "dew.nn.attention_blocks:NormalAttention",
    "dew.nn.attention_blocks:TransformerBlock",
    "dew.nn.backbones.dit:SimpleDiT",
    "dew.nn.backbones.edm2:Block",
    "dew.nn.backbones.edm2:EDM2UNet",
    "dew.nn.backbones.flux:FluxSingleBlock",
    "dew.nn.backbones.flux:FluxTransformer",
    "dew.nn.backbones.flux2:Flux2SingleBlock",
    "dew.nn.backbones.flux2:Flux2Transformer",
    "dew.nn.backbones.jepa:FactorizedTokenStack",
    "dew.nn.backbones.jepa:JepaEncoder",
    "dew.nn.backbones.jepa:JepaPredictor",
    "dew.nn.backbones.jepa:JepaVideoEncoder",
    "dew.nn.backbones.jepa:TokenStack",
    "dew.nn.backbones.joint:DoubleStreamBlock",
    "dew.nn.backbones.joint:JointAttention",
    "dew.nn.backbones.mmdit:HierarchicalMMDiT",
    "dew.nn.backbones.mmdit:SimpleMMDiT",
    "dew.nn.backbones.qwen_image:QwenImageTransformer",
    "dew.nn.backbones.sd3:SD3Transformer",
    "dew.nn.backbones.ssm_dit:HybridSSMAttentionDiT",
    "dew.nn.backbones.unet:Unet",
    "dew.nn.backbones.unet3d:UNet3D",
    "dew.nn.backbones.unet_condition:UNet2DCondition",
    "dew.nn.backbones.uvit:SimpleUDiT",
    "dew.nn.backbones.uvit:UViT",
    "dew.nn.backbones.video_dit:VideoDiT",
    "dew.nn.backbones.wan:WanBlock",
    "dew.nn.backbones.wan:WanTransformer",
    "dew.nn.backbones.z_image:ZImageBlock",
    "dew.nn.backbones.z_image:ZImageTransformer",
    "dew.nn.cross_attention:GatedCrossAttention",
    "dew.nn.dit:ModulatedBlock",
    "dew.nn.dsa_kpool:KPoolSparseAttention",
    "dew.nn.mla:MultiHeadLatentAttention",
    "dew.nn.mobilenet:MobileAttention",
    "dew.nn.mobilenet:MobileMultiQueryAttention",
    "dew.nn.mobilenet:MobileNetV5Encoder",
    "dew.nn.mobilenet:MobileStage",
)
"""The classes that held an attention kernel (`attention_impl`), the run's since row 11938
(`Diagnostics.kernels`, `generation.chosen(attention=...)`), never a model's."""

RETIRED_KERNELS: Mapping[str, frozenset[str] | None] = {
    "blockwise_fp8": frozenset({"mosaic"}), "delta_decode": frozenset({"step"}),
    "diagonal_scan": frozenset({"mosaic_gpu"}), "gated_delta_rule": frozenset({"mosaic_gpu"}),
    "gated_mlp": frozenset({"wide"}), "generated": None, "gated_read": frozenset({"pallas"}),
    "grouped_matmul": frozenset({"cutlass", "mosaic", "vector"}), "indexer_scores": frozenset({"triton"}),
    "linear_ce": frozenset({"mosaic"}),
    "memory_blend": frozenset({"pallas"}), "mx_quantize": frozenset({"pallas"}),
    "mxfp8": frozenset({"mosaic"}), "nvfp4_block": frozenset({"mosaic"}),
    "nvfp4_quantize": frozenset({"pallas"}), "routed_sum": frozenset({"pallas"}),
    "router": frozenset({"fused"}), "selective_scan": frozenset({"mosaic_gpu"}),
    "short_conv": frozenset({"mosaic_gpu"}), "sinkhorn": frozenset({"pallas"}),
    "ssd": frozenset({"mosaic_gpu", "pallas"}), "swiglu": frozenset({"pallas"}), "syrk": None,
    "wkv4": frozenset({"mosaic_gpu"}), "gemm_prologue": None,
    "attention": frozenset({"template", "inference", "triton"}), "attention_mainloop": None,
    "decode": frozenset({"template"}), "merge": None, "paged_decode": frozenset({"template", "triton"}),
    "prologue_pullback": frozenset({"pallas"}), "rms_norm": frozenset({"pallas"}),
    "selected_bits": frozenset({"triton"}), "sparse_attention": frozenset({"template"}),
    "top_k": frozenset({"mosaic"}), "layer_scan": frozenset({"plain"})}
"""The kernels Dew retired since records were saved pinning them, by choice: a choice retired whole (None):
`generated`, which ran the algebra's checked twins of a template's written math where a call's exact case was
declared (rows 3272, 6109: on measurement the twins run in no program), `syrk`, the Mosaic symmetric product's
(row 19961), `gemm_prologue`, the JAXpr fusion engine's producer stage, whose fusions Rime's fusion pass
takes since the engine went,
and a choice's kernels it no longer offers: the Mosaic router and the Pallas Sinkhorn and SwiGLU, whose calls
Rime's launches take since the rows switch where they plan them, the Pallas gated read, memory blend and
routed sum, Rime's since the second rows switch, the Mosaic short conv, diagonal, WKV4 and selective scans,
Rime's since the recurrence switch, the recurrence template's chunked rule, rated scan and decode step, whose
calls Rime's launches and the portable math take since the template went, the grouped and scaled products'
CUTLASS, Mosaic and routed-vector launches and the LM loss's Mosaic fused loss, whose calls Rime's GEMMs and
fused loss take since the GEMM switch (rows 19960, 19961), and the attention template's kernels, its mainloops
and its merges (`template`, `inference` and `triton`'s paged decode among them), whose calls Rime's attention
and decode take since the attention switch, the Mosaic top-k mask and the Pallas Triton packing of a
selection's keys, Rime's `top_k_mask`'s and `packed_bits`' since, the lightning indexer's Pallas Triton
scores, Rime's `indexer_scores`' since, the Pallas collapsed norm, Rime's
`mhc_collapsed_norm`'s since it reads a weight and an output of their own dtypes and an activation after it
(row 20144), and the Pallas prologue pullback and MXFP8 and NVFP4 quantizations, Rime's `row_map`'s and
`block_quantize`'s since (row 20142), and the Pallas port of mamba_ssm's SSD kernels, Rime's linear rule's
since it plans the rated scan in fp32 as in 16-bit (row 20998); and the unrolled layer loop a run named
(`layer_scan='plain'`), whose trainer stores its runs stacked and scans them (`decoder_stages.trained`), which
a live run's config refuses (`dew.config.Diagnostics`) and a caller's block names as a check's reference arm
alone. A saved record's pin of a retired kernel reads as no pin (`DECODED_REMOVED`, a release's and a saved
run's step's pins `retired_kernels`): its choice selects as an unpinned run's does, stating any refusal on its
route; a live choice naming one is refused."""


def retired[V](choice: str, kernel: V, retiring: Mapping[str, frozenset[str] | None] = RETIRED_KERNELS,
               accepted: Collection[str] = ()) -> bool:
    """Whether a saved record's `kernel` for `choice` names a kernel retired since (`retiring`): its choice
    retired whole where its reader does not accept the name (`accepted`), or a kernel its choice no longer
    offers."""
    if choice not in retiring:
        return False
    kernels = retiring[choice]
    return choice not in accepted if kernels is None else kernel in kernels


def retired_kernels[V](pins: Mapping[str, V]) -> Mapping[str, V]:
    """A saved record's kernel pins by choice (a release's `dew_release.json`, a saved run's step's) without
    the kernels retired since (`retired`); `pins` itself where it holds none."""
    held = {choice: kernel for choice, kernel in pins.items() if not retired(choice, kernel)}
    return pins if len(held) == len(pins) else held


_SAVED: contextvars.ContextVar[bool] = contextvars.ContextVar("reading_saved", default=False)


def reading_saved(*, saved: bool = True) -> contextlib.AbstractContextManager[None]:
    """Within the block, records are read as saved ones (`saved_fields`): a run's (`RunConfig._from_saved`,
    as `RunConfig.load` and a resume's `_saved_as` read one), whose classes may have lost fields since it was
    written; with `saved` False, as live ones (`RunConfig.read`, within a saved one's reading too), the
    enclosing reading's mode back past the block. Outside it, a record's every field is its class's or
    refused, as any live configuration's."""
    return scoped(_SAVED, saved)


def saved_fields(member: type, fields: Mapping[str, object], accepted: Collection[str]
                 ) -> Mapping[str, object]:
    """`fields`, a record of the class `member`, read as a saved record is (`reading_saved`), without the
    fields `member` or a base lost since, or holding a value retired since (`DECODED_REMOVED`, by each
    class's import path in `member`'s order of resolution; `retired`), but those of the names its reader
    accepts (`accepted`, the names the decoder takes for it: a subclass that records a retired name keeps
    it), with each field whose default changed since that it leaves out at the default it was saved under
    (`SAVED_DEFAULT`), and stating what its class has since made one value as that value (`RESHAPED`);
    `fields` itself outside a saved record's reading, or where it holds none."""
    if not _SAVED.get():
        return fields
    paths = (f"{kind.__module__}:{kind.__qualname__}" for kind in reversed(member.__mro__))
    retiring = {name: kernels for path in paths for name, kernels in DECODED_REMOVED.get(path, {}).items()}
    held = {name: value for name, value in fields.items() if not retired(name, value, retiring, accepted)}
    earlier = ({field.name: field.metadata[SAVED_DEFAULT] for field in dataclasses.fields(member)
                if SAVED_DEFAULT in field.metadata and field.name not in held}
               if dataclasses.is_dataclass(member) else {})
    reshaped = RESHAPED.get(f"{member.__module__}:{member.__qualname__}")
    if reshaped is not None:
        return reshaped({**held, **earlier})
    return fields if len(held) == len(fields) and not earlier else {**held, **earlier}


def _low_precision(fields: Mapping[str, object]) -> Mapping[str, object]:
    """A low-precision recipe's record (`dew.nn.numerics.LowPrecision`) written when it stated its tensor
    scaling apart, its `tensor_scaling` ("current" or "delayed") and `amax_history`: as the one value since
    (`LowPrecision.delayed`), a `DelayedScaling` of that history where delayed, None where current."""
    held = {name: value for name, value in fields.items() if name not in ("tensor_scaling", "amax_history")}
    if fields.get("tensor_scaling") == "delayed":
        held["delayed"] = {"history": fields["amax_history"]} if "amax_history" in fields else {}
    return held


def _adapter(fields: Mapping[str, object]) -> Mapping[str, object]:
    """A bound adapter's record (`dew.lora.AdapterRecord`) written when each tensor it trains whole stated
    its paths `/`-joined beside its geometry, by the name a file writes it under: as that tensor's layout
    (`dew.interop.streaming.WeightLayout`), its name the one it is keyed by, its paths split."""
    trained = fields.get("trained")
    if not isinstance(trained, Mapping):
        return fields
    laid = {}
    for name, entry in trained.items():
        if isinstance(entry, Mapping) and "name" not in entry:
            paths = entry.get("paths")
            entry = {"name": str(name), **entry,
                     "paths": [str(path).split("/") for path in paths] if isinstance(paths, list) else paths}
        laid[str(name)] = entry
    return {**fields, "trained": laid}


RESHAPED: Mapping[str, Callable[[Mapping[str, object]], Mapping[str, object]]] = {
    "dew.nn.numerics:LowPrecision": _low_precision, "dew.lora:AdapterRecord": _adapter}
"""How a saved record of a class, by its import path, reads where the class has since made fields of it one
value: a low-precision recipe's tensor scaling and history its `delayed` (`_low_precision`), an adapter's
whole-trained tensors each its layout (`_adapter`). A live record stating the fields apart is refused, as any
field its class does not declare."""


REMOVED_FIELDS: Mapping[str, frozenset[str]] = {
    "dew.decision.layout:OptionLines": frozenset({"stream"}),
    "dew.decision.layout:SegmentLayout": frozenset({"streamed"}),
    "dew.nn.backbones.causal_transformer:CausalTransformer": frozenset({"scan_layers", "attention_impl"}),
    "dew.interop.source_options:SourceOptions": frozenset({"scan_layers"}),
    **{holder: frozenset({"attention_impl"}) for holder in ATTENTION_KERNEL_HOLDERS},
}
"""The fields a configuration lost after runs were saved with them, by its class's import path: each always
another's (a question's option lines' stream, its instructions', rows 2008 to 2450), one no plan this Dew
reads set (a decision layout's rows in streams, before plan version 12), or how a model executes and never
what it computes (a decoder's layer scan, which its structure decides since row 4074; an attention
kernel, the run's since row 11938), so a saved
record of one means what today's, which has none, does. A saved run's records read without them
(`earlier_fields`)."""

DECODED_REMOVED: Mapping[str, Mapping[str, frozenset[str] | None]] = {
    "dew.kernels:Kernels": RETIRED_KERNELS,
    "dew.config.trainer:Diagnostics": {"tune_kernels": None},
    "dew.config.trainer:TrainerConfig": {"checkpoint_faults": None,
                                         "checkpoint_codec": frozenset({"planes"})},
    "dew.sampling.strategies:Beam": {"stop_ids": None}}
"""The fields a saved record's class lost since, or the values of them it no longer takes, that the decoder
reads out of a saved record wherever its field's type reads the class (`saved_fields`, `retired`): a run's
kernels retired since (`RETIRED_KERNELS`), which only a field typed as kernel choices holds, never data that
looks like them; a trainer's `checkpoint_faults`, which every run's record held, its default among them,
until a save its storage fails never ended a run (row 21655), so a run saved before reads as one saved now
(row 21719: a saved run's load and its named resume refused it); its `checkpoint_codec` "planes", an alias of
the default "plane" it no longer takes; a run's `tune_kernels`, which timed each launch's one config (row
21124); a beam search's `stop_ids`, which its request's EOS ids state (`decoding.Finished.ending_ids`). A
live record holding one is refused.
`REMOVED_FIELDS` stay `earlier_fields`' alone."""


MOVED_CLASSES: Mapping[tuple[str, str], tuple[str, ...]] = {
    ("dew.inputs.encoders", "dew.interop.encoders"): ("CLIPText", "T5Text", "HFAudio"),
    ("dew.inputs.diffusion", "dew.interop.conditioners"): (
        "DiffusionConditioner", "QwenImageConditioner", "HiddenStatesConditioner", "WanConditioner"),
    ("dew.config.trainer", "dew.interop.source_options"): (
        "SourceOptions", "SourcePlacement", "SourceBuild", "SourceOptionsKeywords"),
    ("dew.batch", "dew.layout"): ("Coordinates", "Forks", "SegmentBound"),
}
"""The classes an earlier Dew kept in another module, by that module and the one each is in now: the
encoders that bind a released checkpoint, dew.interop's since row 5996, which a run's record, its steps'
artifacts and its data plans named under dew.inputs; a run's source options, dew.interop's since row 5999,
which a run's record named under dew.config.trainer; a batch's token layout, dew.layout's since it left the
batch contract, which a stored artifact (`dew.data.sources.codec`) and a data plan's step configuration
named under dew.batch. Carried to 1.0 with the other `earlier_*` readers."""

STORED_EARLIER: frozenset[tuple[str, str]] = frozenset({("dew.batch", "dew.layout")})
"""The moves (`MOVED_CLASSES`' keys) whose classes a stored artifact still names by their earlier module
(`dew.data.sources.codec`): a token layout's, which packed exports stored under dew.batch before it moved, so
an artifact's content fingerprint stays the one its earlier write made. An artifact names every other moved
class where it is now, as it has since that class moved; any earlier name reads."""

MOVED_PATHS: Mapping[str, str] = {
    f"{earlier}{separator}{name}": f"{now}{separator}{name}"
    for (earlier, now), names in MOVED_CLASSES.items() for name in names for separator in ":."
}
"""Each moved class's path as an earlier Dew wrote it, by the path it has now: an import path a record names
(`module:Class`, `dew.registry.import_path`) and the class a data plan describes a step's part by
(`module.Class`, `dew.data.plan.structured`)."""

_NAMES_EITHER = re.compile("|".join(map(re.escape, (*MOVED_PATHS, *MOVED_PATHS.values()))))


EARLIER_LAYOUTS: Mapping[str, Mapping[str, JSON]] = {
    "dew.decision.layout:MarkerLayout": {"form": "marker"},
    "dew.decision.layout:StateFirstLayout": {"form": "state_first"},
    "dew.decision.layout:QuestionLayout": {"form": "state_first"},
    "dew.decision.layout:JointLayout": {"form": "joint", "max_len": 16384},
}
"""Each decision layout class an earlier Dew recorded (decision-inputs.md §1: three classes, and their base,
which wrote its rows state first), by its import path: the form it is now and the fields its class held by
default that `dew.decision.SegmentLayout` holds otherwise (a joint row's 16384 tokens; its segments and
framing it fills where a record states none, `SegmentLayout.joint_row`)."""


def class_record(value: Mapping[typing.Any, object]) -> tuple[str, Mapping[str, object]] | None:
    """The class a class record, `{"class": ..., "fields": {...}}`, names and its fields (a record with no
    fields may leave them out); None for a mapping that is not one: data that names a class is no record."""
    name = value.get("class")
    if not isinstance(name, str):
        return None
    fields = value.get("fields", {})
    if isinstance(fields, Mapping) and all(key in ("class", "fields") for key in value):
        return name, fields
    return None


def class_records(value: JSON, rewrite: Callable[[str, Mapping[str, JSON], bool], dict[str, JSON] | None]
                  ) -> JSON:
    """`value` (JSON a Dew saved) with each class record in it, at any depth, as `rewrite(name, fields,
    root)` makes it (`class_record`; `root` whether it is `value` itself), or as it is where `rewrite` returns
    None; records under a record rewritten first. A list or mapping is rebuilt only where something under
    it changed, so data no rewrite reads passes as it is. The one walk of a saved record's class records
    (row 11838): `earlier_layout`'s."""
    def walked(held: JSON, *, root: bool = False) -> JSON:
        if isinstance(held, list):
            # Copied only from its first element that changed (row 11838's review: no list a node).
            elements = None
            for index, element in enumerate(held):
                new = walked(element)
                if elements is None and new is not element:
                    elements = held[:index]
                if elements is not None:
                    elements.append(new)
            return held if elements is None else elements
        if not isinstance(held, Mapping):
            return held
        changed = {key: new for key, entry in held.items() if (new := walked(entry)) is not entry}
        entries = {**held, **changed} if changed else held
        named = class_record(entries)
        # A JSON record's fields are JSON: `entries`' own, read as the record names them.
        fields = entries.get("fields", {})
        if named is not None and isinstance(fields, dict) and (
                rewritten := rewrite(named[0], fields, root)) is not None:
            return rewritten
        return entries
    return walked(value, root=True)


def earlier_layout(value: JSON) -> JSON:
    """JSON an earlier Dew saved (a step's declaration, a run's record, a release's layout) with every
    decision layout's class record in it, at any depth (an objective's `layout`, a recorded stage's), read
    as the `SegmentLayout` it is now where it names an earlier class (`EARLIER_LAYOUTS`): its own fields
    over the form and defaults its class held; anything else as it is (`class_records`). The one reader of
    those records, which the pinned boundaries call (`dew.inference.tasks.earlier_shapes`,
    `dew.decision.release.released_decision`). Carried to 1.0 (ledger 1552)."""
    def current(named: str, fields: Mapping[str, JSON], root: bool) -> dict[str, JSON] | None:
        if named not in EARLIER_LAYOUTS:
            return None
        return {"class": "dew.decision.layout:SegmentLayout", "fields": {**EARLIER_LAYOUTS[named], **fields}}
    return class_records(value, current)


def moved_record(record: Mapping[str, object]) -> Mapping[str, object]:
    """A saved run's record, the JSON its file holds (`dew.registry.to_record`'s), with the classes its class
    records and its functions' records name read where they are now (`MOVED_PATHS`), any other string as
    written (`_registry_spelled`)."""
    return {name: _registry_spelled(json_value(value, name), MOVED_PATHS.get)
            for name, value in record.items()}


def _spelled_path(held: str, spelled: Callable[[str], str | None]) -> str:
    """`held`, a class's path or a member's of a class (`module:Class.member`), the class spelled as `spelled`
    spells it (None: as it is)."""
    named = held
    while named:
        if (spelling := spelled(named)) is not None:
            return spelling + held[len(named):]
        named = named.rpartition(".")[0]
    return held


def _registry_spelled(value: JSON, spelled: Callable[[str], str | None]) -> JSON:
    """`value`, JSON in `dew.registry.to_record`'s form, with each class record's class (`class_record`) and
    each function's record (`{"function": path}`) spelled as `spelled` spells it, any other string as
    written."""
    if isinstance(value, list):
        return [_registry_spelled(entry, spelled) for entry in value]
    if not isinstance(value, dict):
        return value
    entries = {key: _registry_spelled(entry, spelled) for key, entry in value.items()}
    named = class_record(entries)
    if named is not None:
        entries["class"] = _spelled_path(named[0], spelled)
    elif set(entries) == {"function"} and isinstance(path := entries["function"], str):
        entries["function"] = _spelled_path(path, spelled)
    return entries


def strings_of(value: JSON) -> Iterator[str]:
    """Every string `value` holds at any depth, values and lists walked as `mapped_strings` walks them (a
    mapping's keys left out)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for held in value.values():
            yield from strings_of(held)
    elif isinstance(value, (list, tuple)):
        for held in value:
            yield from strings_of(held)


def mapped_strings(value: JSON, rewrite: Callable[[str], str]) -> JSON:
    """`value` with each string it holds at any depth replaced by `rewrite` of it, its keys as they are."""
    if isinstance(value, str):
        return rewrite(value)
    if isinstance(value, dict):
        return {key: mapped_strings(held, rewrite) for key, held in value.items()}
    if isinstance(value, list):
        return [mapped_strings(held, rewrite) for held in value]
    return value


def earlier_fields(value: JSON) -> JSON:
    """`value`, a saved run's records of components (a decision layout's segments, in its run.json or its
    checkpoint's task record), with each component's fields its class lost since (`REMOVED_FIELDS`) left
    out: a component record names its class and holds its fields (`{"class": ..., "fields": ...}`),
    wherever it nests. Its callers hand it components alone, never a record of data a row holds, which may
    look like one. Walked as every class record is (`class_records`, row 11911)."""
    def without_removed(name: str, fields: Mapping[str, JSON], root: bool) -> dict[str, JSON] | None:
        removed = REMOVED_FIELDS.get(name, frozenset())
        if removed.isdisjoint(fields):
            return None
        kept = {field: held for field, held in fields.items() if field not in removed}
        return {"class": name, "fields": kept}

    return class_records(value, without_removed)


STORE_FACTS = frozenset({"source", "sources"})
"""The keys of a data plan's record (`dew.data.plan.Plan.record`'s manifest, a mix member's,
`dew.data.compile._member_manifests`, a cache's key) under which its stores' own facts stand
(`Source.fingerprint`): what each store states of itself, which no reader of a plan's descriptions walks,
whatever they hold (row 17385: a store's lineage holding a `steps` list was read as a plan's steps), but for
the facts Dew writes of a store a memory read made (`MATERIALIZED`)."""

MATERIALIZED = "materialized"
"""The key under which a memory read's source facts (`dew.data.materialize._Memory.fingerprint`) hold the
facts of the store it read, beside the order facts it derived (`derived`) and the steps it ran (`steps`, each
a plan's step identity): Dew's own record of a store it made, whose steps a plan's reader reads as a plan's
where the live plan's store is one a memory read made (`earlier_described_fields`' `made`), never by the
keys alone, which any store's facts may hold."""


def earlier_described_fields(value: JSON, *, scalar_class: tuple[str, Callable[[str], JSON]] | None = None,
                             spelled: Callable[[str], str | None] | None = None,
                             made: Mapping[int, int] = types.MappingProxyType({})) -> JSON:
    """`value`, a data plan an earlier Dew saved, with each step description's fields its class lost since
    (`REMOVED_FIELDS`) left out: a description names its class by its dotted path beside its fields
    (`dew.data.plan.structured`), wherever it nests, a plan's step's configuration (`StepIdentity.config`,
    an entry's of a plan's `steps`, its JSON in a string) read and written back as the plan writes one
    (`sort_keys`). A position saved before a field was retired resumes exactly (row 11938: a decision head's
    attention kernel). Only a plan's step's configuration is read as JSON, never a string a description
    holds, a caption's template or a step's own `config` field among them, which stays as written, where a
    string under any `config` read as a record and one that was no JSON raised (the API02 review).

    With `spelled`, each class those typed parts name spelled as it spells it (`MOVED_PATHS`' readers, row
    17341): a description's class, enum, function and bound method (`structured`), a step identity's name
    and a step of no fields' configuration, its dependencies' class records and a
    plan's tokenizers' (`dew.registry.to_record`'s, `_registry_spelled`), and the steps the memory reads
    that made a store ran into it, where the live plan's own store is one Dew's memory reads made (`made`:
    its place among the facts of the stores `value` names at its root, a manifest's or a member's, and the
    memory reads around the store's own facts, `dew.data.compile._made`); a declared identity, every other
    store's facts (`STORE_FACTS`), whatever keys they hold, and every other string as written."""
    removed = {path.replace(":", "."): fields for path, fields in REMOVED_FIELDS.items()}
    named = {field for fields in removed.values() for field in fields}

    def path(held: str) -> str:
        return held if spelled is None else _spelled_path(held, spelled)

    def classed(held: dict) -> dict:
        # A description's own class, enum, function or bound method, by the keys `structured` writes it with.
        for key, alone in (("class", None), ("enum", {"enum", "name"}), ("function", {"function"}),
                           ("method", {"method", "of"})):
            if isinstance(held.get(key), str) and (alone is None or set(held) == alone):
                return {**held, key: path(held[key])}
        return held

    def kept(held: Mapping) -> dict:
        named_class = held.get("class")
        dropped = removed.get(named_class, frozenset()) if isinstance(named_class, str) else frozenset()
        return {key: entry for key, entry in held.items() if key not in dropped}

    def described(held: JSON) -> JSON:
        # A description, its strings as written.
        if isinstance(held, list):
            return [described(entry) for entry in held]
        if isinstance(held, Mapping):
            if (scalar_class is not None and len(held) == 1 and isinstance(name := held.get("class"), str)
                    and (replacement := scalar_class[1](name)) is not None):
                return replacement
            if set(held) == {"step", "configured"} and isinstance(binding := held["configured"], Mapping):
                return {"step": described(held["step"]), "configured": {
                    k: identity(v) if k == "factory" else v for k, v in binding.items()}}
            return classed({key: described(entry) for key, entry in kept(held).items()})
        return held

    def memory_made(facts: JSON, reads: int) -> JSON:
        # The facts of a store `reads` memory reads made, as the live plan's store says: the steps each ran, a
        # plan's, around the facts of the store it read (`MATERIALIZED`); a saved store's facts of another
        # shape, another store's, as written, for the comparison to tell apart.
        if not (reads and isinstance(facts, Mapping) and MATERIALIZED in facts
                and isinstance(ran := facts.get("steps"), list)):
            return facts
        return {**facts, MATERIALIZED: memory_made(facts[MATERIALIZED], reads - 1),
                "steps": [identity(step) for step in ran]}

    def stores(facts: JSON, places: Mapping[int, int]) -> JSON:
        # A plan's stores' facts, each at its place (a manifest's `{"sources": [...]}`, a member's list),
        # read typed only where `places` holds the live plan's word that a memory read made it.
        if isinstance(facts, list):
            return [memory_made(entry, places.get(place, 0)) for place, entry in enumerate(facts)]
        if isinstance(facts, Mapping) and set(facts) == {"sources"}:
            return {"sources": stores(facts["sources"], places)}
        return memory_made(facts, places.get(0, 0))

    def planned(held: JSON, places: Mapping[int, int] = types.MappingProxyType({})) -> JSON:
        # The plan around its steps' identities (`StepIdentity`), each entry of a `steps` list one; its
        # stores' facts read where it holds them at its root (`places`, a manifest's), as written deeper.
        if isinstance(held, list):
            return [planned(entry) for entry in held]
        if isinstance(held, Mapping):
            return {key: (stores(entry, places) if key in STORE_FACTS
                          else planned(entry, made) if key == "manifest" and held is value
                          else _registry_spelled(entry, spelled)
                          if key == "tokenizer" and spelled is not None
                          else [identity(step) for step in entry]
                          if key in ("steps", "ran") and isinstance(entry, list)
                          else described(entry) if key == "stages" and isinstance(entry, list)
                          else planned(entry)) for key, entry in kept(held).items()}
        return held

    def identity(step: JSON) -> JSON:
        # A step's identity: its configuration a generated instance's description, the JSON text the plan
        # wrote (`structured`), walked where it names a retired field; a declared identity or a name, which
        # is no JSON, as written.
        if not isinstance(step, Mapping):
            return planned(step)
        config, name = step.get("config"), step.get("name")
        held = {key: _registry_spelled(entry, spelled) if key == "dependencies" and spelled is not None
                else planned(entry) for key, entry in kept(step).items()}
        if isinstance(name, str):
            held["name"] = path(name)
        # A declared identity (`StepIdentity.declared`, which a step's configuration then is too) is opaque,
        # whatever it spells (the API02 review: an identity naming a retired field read as JSON raised); a
        # step of no fields is configured by its name, a frozen one by its description, declared or not.
        if not isinstance(config, str) or config == step.get("declared"):
            return held
        if config == name:
            held["config"] = path(config)
            return held
        mentioned = any(f'"{field}"' in config for field in named) or (
            spelled is not None and _NAMES_EITHER.search(config) is not None)
        if config.startswith("{") and (mentioned or (scalar_class and scalar_class[0] in config)):
            held["config"] = json.dumps(described(json.loads(config)), sort_keys=True)
        return held

    return planned(value, made)


def annotations_of(owner: type, **options) -> Mapping[str, object]:
    """`owner`'s annotations resolved (`typing.get_type_hints`, `options` its own), its own type
    parameters among the names they are read against: a class with type parameters (PEP 695:
    `dew.objectives.base.TrainingScalar[Statistics, Additions]`) names them in its string annotations,
    which Python 3.12.0 to 3.12.3 resolve without them (CPython gh-114053), and Dew declares 3.12.0. Every
    reader that walks a config's classes reads their hints so (the option witness, the API report)."""
    # Every class states its type parameters from 3.12, none where it declares none.
    held = {parameter.__name__: parameter for parameter in owner.__type_params__}
    return typing.get_type_hints(owner, localns=held, **options)


SAMPLED_PASSES_KEY = "sampled_passes"
PHASE_PASSES_KEY = "phase_passes"
OWN_PASSES_KEY = "own_passes"
PASSES_KEY_FIELD = "passes_key"
NUMERICS_KEY = "numerics"
PRODUCTS_KEY = "products"
CHECKPOINT_TRAINING_KEYS: frozenset[str] = frozenset({
    SAMPLED_PASSES_KEY,
    PHASE_PASSES_KEY,
    OWN_PASSES_KEY,
    PASSES_KEY_FIELD,
    NUMERICS_KEY,
    PRODUCTS_KEY,
})
"""Trainer-owned checkpoint metadata keys written beside `Objective.training_record()` in a saved
checkpoint's `training` record (`dew.training.phase_passes`, `dew.training._written`)."""


def checkpoint_training_envelope(training: Mapping[str, JSON]) -> dict[str, JSON]:
    """Return the trainer-owned checkpoint metadata fields present in a saved `training` record."""
    return {key: value for key, value in training.items() if key in CHECKPOINT_TRAINING_KEYS}


_RESIDUAL_READS = "dew.nn.pass_rules:ResidualReads"
"""A residual-read rule's import path, as a loop's record names it (`Loop.rule`, a union's member)."""


def _memory_rule(held: dict[str, JSON]) -> dict[str, JSON] | None:
    """The fields of the residual-read rule `held` records (`dew.nn.pass_rules.ResidualReads`), by its class
    record or by its fields alone (every record of one holds its block size, its reads and the previous
    estimate's weight, which no messaged loop's `CrossPass` holds), where it reads memory lanes
    (`memory_lanes` past zero); None for any other mapping."""
    named, inner = class_record(held), held.get("fields")
    if named is not None:
        fields = inner if named[0] == _RESIDUAL_READS and isinstance(inner, dict) else None
    else:
        fields = held if {"block_size", "read_at", "previous_weight"} <= held.keys() else None
    if fields is None:
        return None
    lanes = fields.get("memory_lanes", 0)
    return None if isinstance(lanes, bool) or not isinstance(lanes, int) or lanes < 1 else fields


def _memory_rule_paths(value: JSON) -> Iterator[tuple[tuple[int | str, ...], dict[str, JSON], bool]]:
    """Yield `(path, fields, wrapped)` for every residual-read rule of memory lanes in `value`, in order,
    without allocating intermediate containers. Wrapped class records recurse into their field values rather
    than re-yielding `fields` as a second bare rule."""
    stack: list[tuple[tuple[int | str, ...], JSON]] = [((), value)]
    while stack:
        path, node = stack.pop()
        if isinstance(node, list):
            stack.extend(((*path, index), node[index]) for index in range(len(node) - 1, -1, -1))
        elif isinstance(node, dict):
            fields = _memory_rule(node)
            if fields is not None and fields is not node:
                yield path, fields, True
                for key, entry in reversed(list(node.items())):
                    if key == "fields":
                        for inner_key, inner_entry in reversed(list(fields.items())):
                            stack.append(((*path, "fields", inner_key), inner_entry))
                    else:
                        stack.append(((*path, key), entry))
            else:
                if fields is not None:
                    yield path, fields, False
                for key, entry in reversed(list(node.items())):
                    stack.append(((*path, key), entry))


def stated_memory_timing(value: JSON) -> str | None:
    """The timing the first residual-read rule of memory lanes in `value` (a saved record's JSON, a step's
    inference declaration) states, None where none states one (a record before row 17554's): what a step
    this Dew saved says of its memory's timing before its tables' names are read (`Checkpoints.memory_timing`,
    row 17554's review: a writer resumed and saved under its modern names read as a reader)."""
    timing = next((fields["memory_timing"] for _, fields, _ in _memory_rule_paths(value)
                   if "memory_timing" in fields), None)
    return timing if isinstance(timing, str) else None


def record_needs_memory_timing(value: JSON) -> bool:
    """Whether `value`, a saved record's JSON (a run's, a model's, a loop's, a rule's), holds a residual-read
    rule of memory lanes stating no `memory_timing` (`dew.nn.pass_rules.ResidualReads`, whose field a record
    before row 17554's predates): one its checkpoint says the timing of (its memory's tables' names,
    `dew.nn.pass_rules.legacy_named`), which `with_record_memory_timing` states; the first one found ends the
    walk."""
    return any("memory_timing" not in fields for _, fields, _ in _memory_rule_paths(value))


def with_record_memory_timing(value: JSON, timing: str) -> JSON:
    """`value`, a saved record's JSON, with each residual-read rule of memory lanes in it that states no
    `memory_timing` (`record_needs_memory_timing`) stating `timing` ('reader' or 'writer'), by its class
    record or by its fields alone; a rule stating one, and anything else, as it is, rebuilding only ancestors
    of changed rules."""
    if timing not in ("reader", "writer"):
        raise ValueError(f"a memory's timing is 'reader' or 'writer', got {timing!r}")
    targets = {path: wrapped for path, fields, wrapped in _memory_rule_paths(value)
               if "memory_timing" not in fields}
    if not targets:
        return value
    ancestors = {path[:depth] for path in targets for depth in range(len(path))}

    def rebuild(node: JSON, path: tuple[int | str, ...]) -> JSON:
        if path in ancestors:
            if isinstance(node, list):
                node = [rebuild(entry, child) if (child := (*path, index)) in ancestors or child in targets
                        else entry for index, entry in enumerate(node)]
            elif isinstance(node, dict):
                node = {key: rebuild(entry, child) if (child := (*path, key)) in ancestors or child in targets
                        else entry for key, entry in node.items()}
        if (wrapped := targets.get(path)) is None:
            return node
        assert isinstance(node, dict)
        if wrapped:
            inner = node["fields"]
            assert isinstance(inner, dict)
            return {**node, "fields": {**inner, "memory_timing": timing}}
        return {**node, "memory_timing": timing}

    return rebuild(value, ())
