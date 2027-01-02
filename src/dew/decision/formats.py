"""The decision release formats, each once: where its backbone goes, its head's own files and what its record
states beside them (EX02).

A head names its format (`Head.release_format`); a decision bundle's release is its backbone's
(`dew.interop.releases.bundle_plan`) placed as its format places it, its head's files beside it and its
record the backbone's with the decision facts the format's files cannot state
(`dew.decision.release.decision_envelope`). Every writer and every export of a decision release is
`decision_plan`'s: `Decide.save_pretrained`, `PretrainedDecision.save` and `export`, `dew export` of a
decision run.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from dew.decision.calibration import Calibration
from dew.decision.release import decision_envelope
from dew.interop.release import computed_in, released
from dew.interop.releases import Assets, HeadFiles, Placed, ReleasePlan, bundle_plan

if TYPE_CHECKING:
    from flax import linen as nn

    from dew.decision.layout import Layout
    from dew.decision.sources import PretrainedDecision
    from dew.decision.task import Decide
    from dew.interop.layouts import Unwritable


@dataclasses.dataclass(frozen=True)
class DecisionFormat:
    """One decision release format: its head's files (`head`), its record's decision facts (`stated`: the
    layout, max length and calibration its files cannot state), and where its backbone goes: its config's
    folder, its tensors' names (`prefix` for `strip`) and what its config `states` beside its family's own
    (`dew.interop.releases.Placed`), its tokenizer's folder and whether it holds the backbone's generation
    config; `model_type` the family it holds where it holds one alone (Laya's ModernBERT encoder)."""

    name: str
    head: Callable[[PretrainedDecision], HeadFiles]
    stated: Callable[[PretrainedDecision],
                     tuple[Layout | None, int | None, Calibration | None] | Unwritable]
    """The layout, max length and calibration its record states, or why its files hold no task of the
    bundle's, read off the bundle before any is written (the slot release's engine reads no row of a
    tokenizer that spells no bare letter as one token)."""
    folder: str = ""
    prefix: str = ""
    strip: str = ""
    states: Mapping[str, object] = dataclasses.field(default_factory=dict)
    tokenizer_folder: str = ""
    generation: bool = True
    model_type: str | None = None


def _formats() -> dict[str, DecisionFormat]:
    from dew.decision import joint_checkpoint, laya
    from dew.decision.slot_source import SlotSource

    return {
        "laya": DecisionFormat("laya", laya.head_files, laya.stated, folder="encoder", prefix="encoder.",
                               strip="model.", states={"architectures": ["ModernBertModel"]},
                               tokenizer_folder="tokenizer", generation=False, model_type="modernbert"),
        "joint": DecisionFormat("joint", joint_checkpoint.head_files, joint_checkpoint.stated),
        "slots": DecisionFormat("slots", SlotSource.head_files, SlotSource.stated),
    }


def decision_format(name: str | None) -> DecisionFormat:
    """The format a head names (`Head.release_format`), refused where it names none Dew writes."""
    from dew.interop.layouts import Unwritable

    chosen = _named(name)
    if isinstance(chosen, Unwritable):
        raise ValueError(chosen.reason)
    return chosen


def _named(name: str | None) -> DecisionFormat | Unwritable:
    from dew.interop.layouts import Unwritable

    formats = _formats()
    return formats[name] if name in formats else Unwritable(
        f"a head released in {name!r} has no release format; Dew writes {', '.join(sorted(formats))}")


def format_unstated(name: str | None, backbone: nn.Module) -> Unwritable | None:
    """Why no release of a head released in `name` (`Head.release_format`) states `backbone`: no format of
    that name, no family's layout that writes the backbone (`dew.interop.layouts.source_layout`), or a
    format that holds another family; None where one does. Read off the model alone, before its weights
    are."""
    from dew.interop.layouts import Unwritable, source_layout

    chosen = _named(name)
    if isinstance(chosen, Unwritable):
        return chosen
    layout = source_layout(backbone)
    return layout if isinstance(layout, Unwritable) else _holds(chosen, layout.config)


def _holds(chosen: DecisionFormat, config: Mapping[str, object]) -> Unwritable | None:
    from dew.interop.layouts import Unwritable

    held = config.get("model_type")
    if chosen.model_type is None or held == chosen.model_type:
        return None
    return Unwritable(f"the {chosen.name} format holds a {chosen.model_type} backbone, not a {held}")


def decision_plan(bundle: PretrainedDecision, *, task: Decide | None = None) -> ReleasePlan:
    """A decision bundle's release in its head's format (`_format_plan`), or where none states it the native
    one of its `task` (`Decide.native_plan`; None for the bundle's own), which records why."""
    from dew.decision.task import Decide
    from dew.interop.layouts import Unwritable

    plan = _format_plan(bundle)
    if not isinstance(plan, Unwritable):
        return plan
    return (Decide.released(bundle) if task is None else task).native_plan(plan.reason)


def _format_plan(bundle: PretrainedDecision) -> ReleasePlan | Unwritable:
    """A decision bundle's release in its head's format: its backbone's (`bundle_plan`) placed as the format
    places it, its head's files, its decision tokenizer in the format's folder and its record the
    backbone's with the facts the format's files cannot state; why none writes it where its head names no
    format, the format holds another family than its backbone's, or holds no task of the bundle's
    (`DecisionFormat.stated`)."""
    from dew.interop.layouts import Unwritable, unwritten_products
    from dew.nn.dense import QUANTIZATION

    chosen = _named(bundle.head.release_format)
    if isinstance(chosen, Unwritable):
        return chosen
    refused = _holds(chosen, bundle.config)
    if refused is not None:
        return refused
    # A head file writes params alone. Even a weight-only product in a
    # separate collection would lose its kernel there.
    if bundle.head_variables.get(QUANTIZATION):
        return Unwritable(f"the {chosen.name} head file holds no quantized projections")
    missing = unwritten_products(bundle.variables, bundle._quantization())
    if missing is not None:
        return missing
    stated = chosen.stated(bundle)
    if isinstance(stated, Unwritable):
        return stated
    backbone = bundle_plan(bundle.backbone())
    assert isinstance(backbone.model, Placed) and backbone.assets is not None
    placed = dataclasses.replace(backbone.model, folder=chosen.folder, prefix=chosen.prefix,
                                 strip=chosen.strip, stated=chosen.states)
    assets = Assets(tokenizer=bundle.decision_tokenizer, folder=chosen.tokenizer_folder,
                    generation_config=backbone.assets.generation_config if chosen.generation else None)
    layout, max_length, calibration = stated
    # A task's bundle states the dtype it computes in, and one read from a release whose record stated one
    # restates it, as the bundle computes, so a load of what it writes computes as it does; a source whose
    # record states none (an external release's) leaves its files' own.
    stated = (bundle.source is None or bundle.numerics is not None
              or released(bundle.source).compute is not None)
    compute = (computed_in(bundle.numerics, bundle.model, bundle.variables, written=bundle.export_dtype)
               if stated else None)
    envelope = decision_envelope(backbone.envelope, layout, calibration, max_length=max_length,
                                 numerics=bundle.numerics, compute=compute, kernels=bundle.kernels)
    return ReleasePlan(placed, chosen.head(bundle), assets, envelope)


def beyond_temperatures(calibration: Calibration) -> Calibration | None:
    """`calibration` where it holds more than a format's files hold of it alone (a binning, abstention
    thresholds, temperatures by ranges of option counts: `Temperatures.ranges`, which Laya's file states
    none of); else None."""
    held = calibration.binning is not None or calibration.abstention is not None
    return calibration if held or calibration.temperatures.ranges else None


def beyond_default(calibration: Calibration) -> Calibration | None:
    """`calibration` where it is another than the default, which a format holding none states in its
    record; else None."""
    return None if calibration == Calibration() else calibration


__all__ = ["DecisionFormat", "beyond_default", "beyond_temperatures", "decision_format", "decision_plan",
           "format_unstated"]
