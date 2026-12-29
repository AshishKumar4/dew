"""The residual-read loop checkpoint extension: a decoder looping a block of its layers whose later passes
read the layers' residuals by time (`Loop(rule=ResidualReads(read_at=TimeReads()))`), released as its
family's checkpoint plus the loop it runs.

Its decoder's config section (the release's `text_config` where it holds one, else its root) states the loop
as `loopres_config` (`SECTION`, `section`), and the loop's own parameters sit beside the decoder's weights,
each in float32, under the decoder's prefix (`prefix`): every leaf of the scopes a residual-read loop
declares (`dew.nn.pass_rules.read_scope`: each layer's read site, the reads' keys, the anchor shift, the
cross-pass memory and the core read) by its own path, `.`-joined, and each routed layer's per-pass router
change beside its router (`layers.<i>.mlp.gate.pass_delta`, its rows `[rows, experts, width]`).
`Pretrained.export` and `save` write it (`unlooped`, `loop_split`, `released_config`), so a weight push
(`dew.inference.nccl.NCCLPush`) sends the loop with the decoder, and `Pretrained.load` reads it back into the
looped decoder (`loaded`).

A loop the section cannot state is refused at export, naming each field it would lose (`section`): cross-pass
messages, a step gate, sublayer or differential reads, reads by pass or a shortcut, more than one memory
lane, or any other field of the loop its later passes compute by.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

import jax
import numpy as np
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict

from dew import _records
from dew.batch import Variables, unboxed
from dew.collective import read_home
from dew.interop.safetensors_io import LazyTensors, tensor_specs
from dew.interop.unread import Stored, Unread
from dew.interop.weights import check_shapes, checkpoint_dtype
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import ResidualReads, TimeReads, read_scope
from dew.nn.protocols import Looped, MediaWrapper, WrapsDecoder

if TYPE_CHECKING:
    from dew.interop.pretrained import _Translated

SECTION = "loopres_config"
"""The key of the loop's statement in its decoder's config section (`section`)."""

ROUTER_DELTA = "pass_delta"
"""A routed layer's per-pass router change, beside its router kernel (`dew.nn.moe.Router`)."""

_STATED_PASSES = frozenset({"steps", "sampler"})
"""The run's own fields of a loop (`Loop.PASSED`) its section states: how many passes it serves and how they
step; every other one a run sets is the run's alone, which no checkpoint states."""

_TIMINGS: tuple[Literal["reader", "writer"], ...] = ("reader", "writer")
_SAMPLERS: tuple[Literal["fixed", "spread", "exp", "rising", "euler", "heun"], ...] = (
    "fixed", "spread", "exp", "rising", "euler", "heun")


def _one_of[Chosen: str](named: str, options: tuple[Chosen, ...], key: str) -> Chosen:
    """The one of `options` a section's `key` names (`named`), refused naming the key where it names none."""
    for option in options:
        if option == named:
            return option
    raise ValueError(f"{SECTION}'s {key} is one of {list(options)}, got {named!r}")


def unstated(model) -> tuple[str, ...]:
    """The fields of `model`'s loop its section cannot state (`section`), by path: its rule where it reads no
    residuals, its reads' times where they read by pass, more than the one memory lane its reader holds, a
    horizon other than the passes it serves, and every field reading the section back (`looped`) restates
    otherwise, its block as the stack resolves it (`Loop.span`: the whole stack where it states none)."""
    loop = model.loop
    if not isinstance(loop.rule, ResidualReads):
        return ("loop.rule",)
    if not isinstance(loop.rule.read_at, TimeReads):
        return ("loop.rule.read_at",)
    lanes = ("loop.rule.memory_lanes",) if loop.rule.memory_lanes > 1 else ()
    # Its reader spreads a sampler's read times over the passes it serves; a horizon of others moves them.
    horizon = ("loop.horizon",) if loop.horizon not in (None, loop.steps) else ()
    resolved = dataclasses.replace(loop, layers=loop.span(model.num_layers))
    return (*lanes, *horizon, *_differing(looped(_stated(model), model), resolved, "loop"))


def section(model) -> Mapping[str, object]:
    """The config section stating `model`'s loop (`SECTION`), refused naming every field it would lose
    (`unstated`)."""
    lost = unstated(model)
    if lost:
        raise ValueError(f"the residual-read loop checkpoint extension states no {', '.join(lost)} of this "
                         "loop; a run's checkpoint keeps it")
    return _stated(model)


@dataclasses.dataclass(frozen=True)
class _Field:
    """One field a section states (`SECTION`): its `name`, the model's value of it the writer states
    (`of`), its reading of a section's value (`read`, `_records`' reader of its type, the field named
    in its refusal), the names a field naming one takes (`options`, none where it names none), and the
    value a release written before the field holds it at (`legacy`), which a section leaves unstated and its
    reading takes where the section states none; None for a field every section states."""

    name: str
    of: Callable[[nn.Module], int | float | bool | str]
    read: Callable[[object, str], int | float | bool | str]
    options: tuple[str, ...] = ()
    legacy: int | float | bool | str | None = None

    def value(self, section: Mapping[str, object]) -> int | float | bool | str:
        """The `section`'s value of this field as its type, one of its `options` where it names one."""
        value = self.read(section[self.name], self.name)
        return _one_of(value, self.options, self.name) if isinstance(value, str) and self.options else value


_ALL_FIELDS = (
    _Field("loop_start", lambda model: model.loop.span(model.num_layers)[0], _records.integer),
    _Field("loop_end", lambda model: model.loop.span(model.num_layers)[1], _records.integer),
    _Field("block_size", lambda model: model.loop.rule.block_size, _records.integer),
    _Field("num_passes", lambda model: model.loop.steps, _records.integer),
    _Field("knots", lambda model: model.loop.rule.read_at.knots, _records.integer),
    _Field("sampler", lambda model: model.loop.sampler, _records.text, _SAMPLERS),
    _Field("previous_weight", lambda model: model.loop.rule.previous_weight, _records.number),
    _Field("adapter_rank", lambda model: model.loop.rule.adapter_rank, _records.integer),
    _Field("memory_lanes", lambda model: model.loop.rule.memory_lanes, _records.integer),
    _Field("memory_timing", lambda model: model.loop.rule.memory_timing, _records.text, _TIMINGS),
    _Field("identity_keys", lambda model: model.loop.rule.identity_keys, _records.boolean),
    _Field("core_read", lambda model: model.loop.rule.core_read, _records.boolean),
    _Field("anchor_shift", lambda model: model.loop.rule.read_at.anchor_shift, _records.boolean),
    _Field("router_deltas", lambda model: model.loop.router_deltas, _records.boolean),
    _Field("scaled", lambda model: model.loop.rule.scaled, _records.boolean),
    _Field("norm_eps", lambda model: model.norm_eps, _records.number),
    _Field("pass_transition", lambda model: model.loop.rule.pass_transition, _records.boolean, legacy=False),
    _Field("transition_rank", lambda model: model.loop.rule.transition_rank, _records.integer, legacy=0),
    _Field("write_control", lambda model: model.loop.rule.write_control, _records.boolean, legacy=False),
)
"""Every field a section states, the one statement its writer (`_stated`), its reader (`looped`) and its
refusal of a field past them read, each exactly once."""

FIELDS = tuple(field.name for field in _ALL_FIELDS if field.legacy is None)
"""Required fields a section states (`_stated`) and its reading reads (`looped`)."""

ALL_FIELDS = tuple(field.name for field in _ALL_FIELDS)


def _stated(model) -> Mapping[str, object]:
    """The section `model`'s residual-read loop by time states (`section`): a field added after releases were
    written stated only away from the value those hold it at (`_Field.legacy`), so they stay unchanged."""
    stated = {field.name: field.of(model) for field in _ALL_FIELDS}
    return {field.name: stated[field.name] for field in _ALL_FIELDS
            if field.legacy is None or stated[field.name] != field.legacy}


def looped(stated: Mapping[str, object], decoder) -> Loop:
    """The loop a config section states (`section`), over `decoder`, whose norms' epsilon the section states
    too and must match: each of its `FIELDS`, and a field past `ALL_FIELDS` refused by name."""
    norm_eps = decoder.norm_eps
    held = _records.record(stated, SECTION)
    unread, missing = sorted(set(held) - set(ALL_FIELDS)), [name for name in FIELDS if name not in held]
    if unread:
        raise ValueError(f"{SECTION} states {unread}, which the residual-read loop checkpoint extension "
                         "reads none of: a loop computing by them is no loop it restates")
    if missing:
        raise ValueError(f"{SECTION} lacks {missing}, which the residual-read loop checkpoint extension "
                         "reads")
    # Each value as its field's reader read it, its type that reader's.
    read: dict[str, Any] = {field.name: field.value(held) if field.name in held else field.legacy
                            for field in _ALL_FIELDS}
    if read["norm_eps"] != norm_eps:
        raise ValueError(f"{SECTION} states norm_eps={held['norm_eps']}, and its decoder's norms take "
                         f"{norm_eps}")
    reads = ResidualReads(
        read["block_size"], TimeReads(read["knots"], anchor_shift=read["anchor_shift"]),
        previous_weight=read["previous_weight"], adapter_rank=read["adapter_rank"],
        memory_lanes=read["memory_lanes"], memory_timing=read["memory_timing"],
        identity_keys=read["identity_keys"], core_read=read["core_read"], scaled=read["scaled"],
        pass_transition=read["pass_transition"], transition_rank=read["transition_rank"],
        write_control=read["write_control"])
    return Loop(read["num_passes"], step_norm=False, layers=(read["loop_start"], read["loop_end"]),
                rule=reads, sampler=read["sampler"], router_deltas=read["router_deltas"])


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


def stated(config: Mapping[str, object]) -> Mapping[str, object] | None:
    """The residual-read loop `config`'s decoder section states (`SECTION`), None where it states none."""
    held = decoder_section(config).get(SECTION)
    return None if held is None else _records.record(held, SECTION)


def decoder_section(config: Mapping[str, object]) -> Mapping[str, object]:
    """The config section a release states its decoder's fields in: its `text_config` where it holds one."""
    text = config.get("text_config")
    return text if isinstance(text, Mapping) else config


def without_section(config: Mapping[str, object]) -> Mapping[str, object]:
    """`config` stating no loop: its decoder's family's own config."""
    text = config.get("text_config")
    if isinstance(text, Mapping):
        return {**config, "text_config": {key: value for key, value in text.items() if key != SECTION}}
    return {key: value for key, value in config.items() if key != SECTION}


def stating(config: Mapping[str, object], stated: Mapping[str, object]) -> Mapping[str, object]:
    """`config` with its decoder's section stating the loop `stated` (`section`)."""
    text = config.get("text_config")
    if isinstance(text, Mapping):
        return {**config, "text_config": {**text, SECTION: dict(stated)}}
    return {**config, SECTION: dict(stated)}


def released_config(config: Mapping[str, object], model) -> Mapping[str, object]:
    """The config a release of `model` from a source of `config` publishes: its decoder's section stating
    the residual-read loop it runs (`section`), where it runs one."""
    return stating(config, section(decoder_of(model))) if held_loop(model) else config


def decoder_of(model: nn.Module) -> nn.Module:
    """The decoder `model` runs: a media wrapper's language model, else itself."""
    return model.language_model if isinstance(model, MediaWrapper) else model


def decoder_root(model: nn.Module) -> tuple[str, ...]:
    """Where `model`'s decoder's parameters lie in its variables: under `params`, at the field a wrapper holds
    it in (`WrapsDecoder.wraps`), or `params` itself."""
    return ("params", model.wraps) if isinstance(model, WrapsDecoder) else ("params",)


def _with_decoder(model: nn.Module, decoder: nn.Module) -> nn.Module:
    """`model` running `decoder` (`decoder_of`'s inverse)."""
    return model.clone(language_model=decoder) if isinstance(model, MediaWrapper) else decoder


def held_loop(model) -> bool:
    """Whether `model`'s decoder runs a residual-read loop, which this extension states (`section`)."""
    decoder = decoder_of(model)
    return isinstance(decoder, Looped) and decoder.loop is not None and isinstance(decoder.loop.rule,
                                                                                   ResidualReads)


def _decoder_params(model, variables: Variables) -> Mapping[str, object]:
    """The parameters of `model`'s decoder in its `variables`: a media wrapper's language model's."""
    params = _records.record(variables["params"], "params")
    if isinstance(model, WrapsDecoder):
        return _records.record(params[model.wraps], model.wraps)
    return params


def _with_decoder_params(model, variables: Variables, decoder: Mapping[str, object]) -> Variables:
    """`variables` holding `decoder` as `model`'s decoder's parameters (`_decoder_params`' inverse)."""
    params = _records.record(variables["params"], "params")
    held = {**params, model.wraps: decoder} if isinstance(model, WrapsDecoder) else decoder
    return {**variables, "params": held}


def _routed_delta(path: tuple[str, ...]) -> int | None:
    """The layer whose router change `path` is (`layers_<i>/mlp/gate/pass_delta`), else None."""
    if len(path) == 4 and path[0].startswith("layers_") and path[1:] == ("mlp", "gate", ROUTER_DELTA):
        return int(path[0].removeprefix("layers_"))
    return None


def own(path: tuple[str, ...]) -> bool:
    """Whether a decoder's parameter at `path` is its loop's own (`read_scope`, a router change)."""
    return read_scope(path[0]) or _routed_delta(path) is not None


def unlooped(model: nn.Module, config: Mapping[str, object]) -> tuple[nn.Module, Mapping[str, object]]:
    """The model and config a release of `model` from a source of `config` writes its family's tensors by:
    where it runs a residual-read loop, the decoder the loop repeats and its family's own config, the loop
    refused where its section states it otherwise (`section`); else themselves."""
    if not held_loop(model):
        return model, config
    decoder = decoder_of(model)
    section(decoder)
    return _with_decoder(model, decoder.clone(loop=None)), without_section(config)


def held_apart(model, variables: Variables) -> tuple[Variables, Mapping[tuple[str, ...], object]]:
    """`variables` (thawed, every parameter under `params`, and held by layer: an export's tree) without
    `model`'s loop's own parameters (`own`), and those by their paths in its decoder's parameters: none where
    it runs no residual-read loop."""
    if not held_loop(model):
        return variables, {}
    params = flatten_dict(dict(_decoder_params(model, variables)))
    kept = unflatten_dict({path: leaf for path, leaf in params.items() if not own(path)})
    held = {path: leaf for path, leaf in params.items() if own(path)}
    return _with_decoder_params(model, variables, kept), held


def loop_split(model: nn.Module, values: Variables, config: Mapping[str, object]
               ) -> tuple[Variables, Mapping[str, np.ndarray]]:
    """`model`'s export tree `values` (`Pretrained.export`'s, every weight as it writes them: merged,
    thawed, folded) without its loop's own parameters (`held_apart`), and those as the release writes them
    (module docstring), float32 under its decoder's prefix in a release of `config`, each read home as it is
    read (`dew.collective.read_home`): none where it runs no residual-read loop."""
    if not held_loop(model):
        return values, {}
    at = prefix(config)
    kept, params = held_apart(model, values)
    names: dict[str, tuple[tuple[str, ...], bool]] = {}
    for path in params:
        if (layer := _routed_delta(path)) is not None:
            names[f"{at}layers.{layer}.mlp.gate.{ROUTER_DELTA}"] = (path, True)
        else:
            names[at + ".".join(path)] = (path, False)

    shapes = jax.tree.map(np.shape, {path: params[path] for path, _ in names.values()})

    def spec(path: tuple[str, ...], swapped: bool) -> jax.ShapeDtypeStruct:
        shape = shapes[path]
        held = (shape[0], shape[2], shape[1], *shape[3:]) if swapped else shape
        return jax.ShapeDtypeStruct(held, np.float32)

    def build(name: str) -> np.ndarray:
        path, swapped = names[name]
        value = read_home(params[path]).astype(np.float32)
        return np.ascontiguousarray(np.swapaxes(value, 1, 2)) if swapped else value

    tensors = LazyTensors({name: spec(*held) for name, held in names.items()}, build)
    return kept, tensors


def loop_tensors(names, at: str) -> frozenset[str]:
    """Those of a release's tensor `names` its loop's own (`loop_split`), under its decoder's prefix `at`."""
    def loop_name(name: str) -> bool:
        if not name.startswith(at):
            return False
        local = name.removeprefix(at).split(".")
        return read_scope(local[0]) or (local[0] == "layers" and local[2:] == ["mlp", "gate", ROUTER_DELTA])
    return frozenset(name for name in names if loop_name(name))


def apart(tensors: Mapping[str, Stored], release: Mapping[str, object],
          read: Mapping[str, object] | None = None) -> tuple[Mapping[str, Stored], Mapping[str, Stored]]:
    """A release's `tensors` (its config `release`) but its loop's own (`loop_tensors`), which its decoder's
    family reads none of, each read as it is read (`LazyTensors`), and the loop's own, named under the
    decoder's prefix in a release of `read` (a wrapper's language model read alone: its text config's),
    `release`'s own where None."""
    at = prefix(release)
    own = loop_tensors(tensors, at)
    into = at if read is None else prefix(read)
    specs = {name: spec for name, spec in tensor_specs(tensors).items() if name not in own}
    renamed = {into + name.removeprefix(at): tensors[name] for name in own}
    return LazyTensors(specs, tensors.__getitem__), renamed


def looped_translation(translated: _Translated, stated: Mapping[str, object], tensors: Mapping[str, Stored],
                       release: Mapping[str, object], param_dtype: str) -> _Translated:
    """A load's `translated` source, the decoder a residual-read loop repeats, running the loop its release
    states (`loaded`): the loop's own leaves it holds exactly those the looped model draws, each at its
    shape, else refused naming every missing, unexpected and misshaped one (`check_shapes`), the base's
    own unchecked again (a packed one's banks among them); its axes the draw's."""
    from dew.interop import drawn
    from dew.nn.sharding import boxed_axes

    built = translated.built
    model, variables = loaded(built.model, built.variables, stated, tensors, release, param_dtype)
    boxed = drawn.boxed(model, tokens=2)

    def loop_shapes(tree) -> dict[tuple[str, ...], tuple[int, ...]]:
        leaves = jax.tree_util.tree_leaves_with_path(dict(_decoder_params(model, tree)))
        shapes = {tuple(key.key for key in path): np.shape(leaf) for path, leaf in leaves}
        return {path: shape for path, shape in shapes.items() if own(path)}

    check_shapes(loop_shapes(variables).items(), loop_shapes(unboxed(boxed)))
    return translated._replace(built=built._replace(model=model, variables=variables, axes=boxed_axes(boxed)))


def loaded(model: nn.Module, variables: Variables, stated: Mapping[str, object],
           tensors: Mapping[str, Stored], release: Mapping[str, object],
           param_dtype: str) -> tuple[nn.Module, Variables]:
    """`model` and its `variables`, the decoder a residual-read loop repeats, running the loop its release's
    `stated` section states, the loop's own parameters read from the release's `tensors` (each by the name
    `loop_split` gives it, `loop_tensors`) in `dtype`; of a load reading no values, their shapes."""
    decoder = decoder_of(model)
    at = prefix(release)

    root = decoder_root(model)
    held = {}
    for name in loop_tensors(tensors, at):
        parts = name.removeprefix(at).split(".")
        path = (f"layers_{parts[1]}", *parts[2:]) if parts[0] == "layers" else tuple(parts)
        value = tensors[name]
        if _routed_delta(path) is not None:
            value = value.swapaxes(1, 2)
        dtype = checkpoint_dtype(np.dtype(value.dtype), param_dtype, path=(*root, *path))
        held[path] = (jax.ShapeDtypeStruct(value.shape, dtype) if isinstance(value, Unread)
                      else np.asarray(value, dtype=dtype))
    params = unflatten_dict({**flatten_dict(dict(_decoder_params(model, variables))), **held})
    return (_with_decoder(model, decoder.clone(loop=looped(stated, decoder))),
            _with_decoder_params(model, variables, params))
