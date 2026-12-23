"""The residual-read loop checkpoint extension: a decoder looping a block of its layers whose later passes
read the layers' residuals by time (`Loop(rule=ResidualReads(read_at=TimeReads()))`), released as its
family's checkpoint plus the loop it runs.

Its decoder's config section (the release's `text_config` where it holds one, else its root) states the loop
as `loopres_config` (`SECTION`, `section`), and the loop's own parameters sit beside the decoder's weights,
each in float32, under the decoder's prefix (`prefix`): every leaf of the scopes a residual-read loop
declares (`dew.nn.pass_rules.read_scope`: each layer's read site, the reads' keys, the anchor shift, the
cross-pass memory and the core read) by its own path, `.`-joined, and each routed layer's per-pass router
change beside its router (`layers.<i>.mlp.gate.pass_delta`, its rows `[rows, experts, width]`).
`Pretrained.export` and `save` write it, so a weight push (`dew.inference.nccl.NCCLPush`) sends the loop with
the decoder, and `Pretrained.load` reads it back into the looped decoder (`looped`, `read`).

A loop the section cannot state is refused at export, naming each field it would lose (`section`): cross-pass
messages, a step gate, sublayer or differential reads, reads by pass or a shortcut, more than one memory
lane, or any other field of the loop its later passes compute by.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Literal, cast

import jax
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict

from dew import _records
from dew.interop.unread import Stored, Unread
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import ResidualReads, TimeReads, read_scope

SECTION = "loopres_config"
"""The key of the loop's statement in its decoder's config section (`section`)."""

ROUTER_DELTA = "pass_delta"
"""A routed layer's per-pass router change, beside its router kernel (`dew.nn.moe.Router`)."""

_STATED_PASSES = frozenset({"steps", "sampler"})
"""The run's own fields of a loop (`Loop.PASSED`) its section states: how many passes it serves and how they
step; every other one a run sets is the run's alone, which no checkpoint states."""


def section(model) -> dict[str, object]:
    """The config section stating `model`'s loop (`SECTION`), refused unless reading it back (`looped`)
    restates the loop its later passes compute by, every field it would lose named."""
    loop = model.loop
    reads = loop.rule if isinstance(loop.rule, ResidualReads) else None
    if reads is None or not isinstance(reads.read_at, TimeReads):
        raise ValueError("the residual-read loop checkpoint extension states a loop reading its layers' "
                         "residuals by time (Loop(rule=ResidualReads(read_at=TimeReads()))), got rule="
                         f"{type(loop.rule).__name__}"
                         + ("" if reads is None else f" with read_at={type(reads.read_at).__name__}"))
    first, end = loop.span(model.num_layers)
    stated = {"loop_start": first, "loop_end": end, "block_size": reads.block_size, "num_passes": loop.steps,
              "knots": reads.read_at.knots, "sampler": loop.sampler, "previous_weight": reads.previous_weight,
              "adapter_rank": reads.adapter_rank, "memory_lanes": reads.memory_lanes,
              "memory_timing": reads.memory_timing, "identity_keys": reads.identity_keys,
              "core_read": reads.core_read, "anchor_shift": reads.read_at.anchor_shift,
              "router_deltas": loop.router_deltas, "scaled": reads.scaled, "norm_eps": model.norm_eps}
    lost = _differing(looped(stated, model.norm_eps), loop, "loop")
    if lost:
        raise ValueError(f"the residual-read loop checkpoint extension states no {', '.join(lost)} of this "
                         "loop; a run's checkpoint keeps it")
    return stated


def looped(stated: Mapping[str, object], norm_eps: float) -> Loop:
    """The loop a config section states (`section`), over a decoder whose norms' epsilon is `norm_eps`, which
    the section states too and must match."""
    held = _records.record(stated, SECTION)
    if _records.number(held["norm_eps"], "norm_eps") != norm_eps:
        raise ValueError(f"{SECTION} states norm_eps={held['norm_eps']}, and its decoder's norms take "
                         f"{norm_eps}")
    times = TimeReads(_records.integer(held["knots"], "knots"),
                      anchor_shift=_records.boolean(held["anchor_shift"], "anchor_shift"))
    reads = ResidualReads(
        _records.integer(held["block_size"], "block_size"), times,
        previous_weight=_records.number(held["previous_weight"], "previous_weight"),
        adapter_rank=_records.integer(held["adapter_rank"], "adapter_rank"),
        memory_lanes=_records.integer(held["memory_lanes"], "memory_lanes"),
        memory_timing=cast("Literal['reader', 'writer']",
                           _records.text(held["memory_timing"], "memory_timing")),
        identity_keys=_records.boolean(held["identity_keys"], "identity_keys"),
        core_read=_records.boolean(held["core_read"], "core_read"),
        scaled=_records.boolean(held["scaled"], "scaled"))
    return Loop(_records.integer(held["num_passes"], "num_passes"), step_norm=False,
                layers=(_records.integer(held["loop_start"], "loop_start"),
                        _records.integer(held["loop_end"], "loop_end")),
                rule=reads, sampler=cast("Literal['fixed', 'spread', 'exp', 'rising', 'euler', 'heun']",
                                         _records.text(held["sampler"], "sampler")),
                router_deltas=_records.boolean(held["router_deltas"], "router_deltas"))


def _differing(stated, held, path: str) -> list[str]:
    """The fields of `held` (a loop, its rule, its reads' times) `stated` restates otherwise, by path; a
    loop's run settings (`_records.RUNS`) and the run's own fields it states none of (`Loop.PASSED`) aside."""
    if type(stated) is not type(held) or not dataclasses.is_dataclass(held):
        return [] if stated == held else [path]
    lost = []
    for field in dataclasses.fields(held):
        if field.metadata.get(_records.RUNS) or (isinstance(held, Loop) and field.name in Loop.PASSED
                                                 and field.name not in _STATED_PASSES):
            continue
        lost += _differing(getattr(stated, field.name), getattr(held, field.name), f"{path}.{field.name}")
    return lost


def prefix(config: Mapping[str, object]) -> str:
    """The name every tensor of the decoder carries first in a release of `config`: a media wrapper's
    language model's (`model.language_model.`, its config holding a `text_config`), else the decoder's own
    (`model.`)."""
    return "model.language_model." if isinstance(config.get("text_config"), Mapping) else "model."


def decoder_section(config: Mapping[str, object]) -> Mapping[str, object]:
    """The config section a release states its decoder's fields in: its `text_config` where it holds one."""
    text = config.get("text_config")
    return text if isinstance(text, Mapping) else config


def with_section(config: Mapping[str, object], stated: Mapping[str, object]) -> dict[str, object]:
    """`config` with its decoder's section stating the loop `stated` (`section`)."""
    if isinstance(config.get("text_config"), Mapping):
        return {**config, "text_config": {**config["text_config"], SECTION: dict(stated)}}
    return {**config, SECTION: dict(stated)}


def without_section(config: Mapping[str, object]) -> dict[str, object]:
    """`config` stating no loop (`with_section`'s inverse): its decoder's family's own config."""
    if isinstance(config.get("text_config"), Mapping):
        return {**config, "text_config": {key: value for key, value in config["text_config"].items()
                                          if key != SECTION}}
    return {key: value for key, value in config.items() if key != SECTION}


def decoder_of(model):
    """The decoder `model` runs: a media wrapper's language model, else itself."""
    from dew.nn.protocols import MediaWrapper

    return model.language_model if isinstance(model, MediaWrapper) else model


def with_decoder(model, decoder):
    """`model` running `decoder` (`decoder_of`'s inverse)."""
    from dew.nn.protocols import MediaWrapper

    return model.clone(language_model=decoder) if isinstance(model, MediaWrapper) else decoder


def unlooped(model):
    """`model` running the decoder its loop repeats, unlooped: the one its family's release holds."""
    return with_decoder(model, decoder_of(model).clone(loop=None))


def stripped(model, variables: Mapping[str, object]) -> dict[str, object]:
    """`variables` without `model`'s loop's own parameters (`own`): its unlooped decoder's (`unlooped`)."""
    params = variables["params"]
    kept = {path: leaf for path, leaf in flatten_dict(dict(decoder_params(model, params))).items()
            if not own(path)}
    return {**variables, "params": with_decoder_params(model, params, unflatten_dict(kept))}


def held_loop(model) -> bool:
    """Whether `model`'s decoder runs a residual-read loop, which this extension states (`section`)."""
    loop = getattr(decoder_of(model), "loop", None)
    return loop is not None and isinstance(loop.rule, ResidualReads)


def decoder_params(model, params: Mapping[str, object]) -> Mapping[str, object]:
    """The parameters of `model`'s decoder within its `params`: a media wrapper's language model's."""
    from dew.nn.protocols import MediaWrapper

    return params[model.wraps] if isinstance(model, MediaWrapper) else params


def with_decoder_params(model, params: Mapping[str, object], decoder: Mapping[str, object]) -> dict:
    """`params` holding `decoder` as `model`'s decoder's (`decoder_params`' inverse)."""
    from dew.nn.protocols import MediaWrapper

    return {**params, model.wraps: decoder} if isinstance(model, MediaWrapper) else dict(decoder)


def _routed_delta(path: tuple[str, ...]) -> int | None:
    """The layer whose router change `path` is (`layers_<i>/mlp/gate/pass_delta`), else None."""
    if len(path) == 4 and path[0].startswith("layers_") and path[1:] == ("mlp", "gate", ROUTER_DELTA):
        return int(path[0].removeprefix("layers_"))
    return None


def own(path: tuple[str, ...]) -> bool:
    """Whether a decoder's parameter at `path` is its loop's own (`read_scope`, a router change)."""
    return read_scope(path[0]) or _routed_delta(path) is not None


def written(model, variables: Mapping[str, object], at: str) -> dict[str, np.ndarray]:
    """`model`'s loop's own parameters in its `variables` as the release writes them, float32, under its
    decoder's prefix `at` (module docstring), the loop refused where the release states it not (`section`)."""
    section(decoder_of(model))
    tensors = {}
    for path, leaf in flatten_dict(dict(decoder_params(model, variables["params"]))).items():
        if not own(path):
            continue
        value = np.asarray(leaf, np.float32)
        if (layer := _routed_delta(path)) is not None:
            tensors[f"{at}layers.{layer}.mlp.gate.{ROUTER_DELTA}"] = np.ascontiguousarray(
                np.swapaxes(value, 1, 2))
        else:
            tensors[at + ".".join(path)] = value
    return tensors


def read(tensors: Mapping[str, Stored], at: str, params: Mapping[str, object], dtype) -> dict[str, object]:
    """A decoder's `params` with its loop's own parameters read from the release's `tensors` (`loop_tensors`),
    each by the name `written` gives it, in `dtype`, the load's parameter dtype; of a load reading no values,
    their shapes (`jax.ShapeDtypeStruct`)."""
    def leaf(value: Stored, swapped: bool):
        value = value.swapaxes(1, 2) if swapped else value
        return (jax.ShapeDtypeStruct(value.shape, dtype) if isinstance(value, Unread)
                else np.asarray(value).astype(dtype))

    held = {}
    for name, value in tensors.items():
        parts = name.removeprefix(at).split(".")
        if parts[0] == "layers" and parts[2:] == ["mlp", "gate", ROUTER_DELTA]:
            held[(f"layers_{parts[1]}", "mlp", "gate", ROUTER_DELTA)] = leaf(value, True)
        else:
            held[tuple(parts)] = leaf(value, False)
    return unflatten_dict({**flatten_dict(dict(params)), **held})


def loop_tensors(names, at: str) -> frozenset[str]:
    """Those of a release's tensor `names` its loop's own (`written`), under its decoder's prefix `at`."""
    def loop_name(name: str) -> bool:
        if not name.startswith(at):
            return False
        local = name.removeprefix(at).split(".")
        return read_scope(local[0]) or (local[0] == "layers" and local[2:] == ["mlp", "gate", ROUTER_DELTA])
    return frozenset(name for name in names if loop_name(name))
