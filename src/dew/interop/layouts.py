"""The one layout a family or component reads and writes a checkpoint by.

A checkpoint names its tensors one way and Dew's variables place them another. A `Route` declares one
stored name pattern and the leaf pattern it fills, so one entry is both directions: a load reads a stored
name into its leaf (`Routes.read`), an export writes a leaf back under the name (`Routes.write`), and a
model holding a leaf no route writes is one its family cannot write. Tables compose: in order (`Table`),
respelled (`Spelled`: a family's own names onto the ones a shared table reads), under a prefix
(`Prefixed`: a wrapper's language model), and rebased (`Rebased`: a prediction depth's block, named as
the trunk's layer 0's). A tensor a release stores twice, a prediction depth's copy of the trunk's
embedding, is a `Copy`: read as a check of the leaf it copies, and written from it.

No direction is written beside another: a family declares its names here and both its reader and its
writer derive from them (`tests/test_layouts.py` holds every registered family to it).
"""

from __future__ import annotations

import functools
import re
import types
import typing
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field, replace
from os import PathLike
from pathlib import Path as FilePath
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

from dew import _records
from dew._members import declared_type
from dew.interop.config_records import NativeFields
from dew.registry import Annotation, Configured, configured, resolve_alias

if TYPE_CHECKING:
    import numpy as np
    from flax import linen as nn

    from dew.interop.codecs import SourceQuantization
    from dew.interop.decoder_parts import DecoderFamily, SourceCode
    from dew.interop.streaming import WeightLayout
    from dew.nn.backbones.causal_transformer import CausalTransformer

type Config = Mapping[str, object]
"""The native record a route reads its conditions from (`DecoderFields`): the translated config on a load,
the model's own on an export, so both directions read one record."""

type Path = tuple[str, ...]
"""A leaf's path in a model's variables, its collection first (`params`, `moe`, `constants`)."""

type Renames = tuple[tuple[str, str], ...]
"""A family's own names onto the ones a shared table reads, as (source, shared) pairs of dotted fragments:
a load respells left to right, an export right to left, so one table holds both directions (`renamed`)."""

type Condition = Callable[[Config, Mapping[str, str]], bool]
"""Whether a route holds for a record and its slots' leaf-side values (a layer's index, an expert's)."""


def renamed(name: str, renames: Renames, *, export: bool = False) -> str:
    """Respell `name` through `renames` in one pass over its dotted parts.

    At each part the first pair whose fragment starts there replaces it and the pass moves past it, so a
    respelled part is never read again and the reverse pass undoes the forward one.
    """
    pairs = [(old.split('.'), new) for old, new in
             ((shared, source) if export else (source, shared) for source, shared in renames)]
    parts, spelled, index = name.split('.'), [], 0
    while index < len(parts):
        for old, new in pairs:
            if parts[index:index + len(old)] == old:
                spelled.append(new)
                index += len(old)
                break
        else:
            spelled.append(parts[index])
            index += 1
    return '.'.join(spelled)


@dataclass(frozen=True)
class Slot:
    """What a route's placeholder holds: `stored`, a pattern of the stored name's text, and `leaf`, of the
    leaf path's (the stored one where None), the two the same text, or one an `offset` apart (a prediction
    depth stored past the trunk's layers, `after`), or a dotted run its path splits (`nested`)."""

    stored: str = r'\d+'
    leaf: str | None = None
    offset: Callable[[Config], int] | None = None
    """The number the stored value is past the leaf's, by the record (DeepSeek-V3's depth `d` stored as
    layer `num_layers + d`)."""
    stride: Callable[[Config], int] | None = None
    """The leaf's number's stride in the stored one, by the record (Nemotron-H's prediction step `d` of
    `b` blocks stored as blocks `d * b` to `d * b + b - 1`, each its own `offset`)."""
    nested: bool = False
    """Whether the value is a run of modules, dotted in the name and one path element each in the leaf."""
    names: Mapping[str, str] | None = None
    """Each stored spelling and the leaf's (`mapped`): a release's own name for a module."""

    @property
    def leaf_pattern(self) -> str:
        return self.stored if self.leaf is None else self.leaf

    def to_leaf(self, value: str, config: Config) -> str | None:
        """The leaf-side value of the stored `value`, None where it is no leaf's (a layer of the trunk where
        a depth is asked)."""
        if self.nested:
            return value.replace('.', '/')
        if self.names is not None:
            return self.names[value]
        if self.offset is None and self.stride is None:
            return value
        index = int(value) - (0 if self.offset is None else self.offset(config))
        stride = 1 if self.stride is None else self.stride(config)
        return str(index // stride) if index >= 0 and index % stride == 0 else None

    def to_stored(self, value: str, config: Config) -> str:
        """The stored-side value of the leaf-side `value`."""
        if self.nested:
            return value.replace('/', '.')
        if self.names is not None:
            return next(stored for stored, leaf in self.names.items() if leaf == value)
        if self.offset is None and self.stride is None:
            return value
        stride = 1 if self.stride is None else self.stride(config)
        return str(int(value) * stride + (0 if self.offset is None else self.offset(config)))


INDEX = Slot()
"""A number, the same in the name and the path: a layer's index, an expert's."""


def one_of(*values: str) -> Slot:
    """One of `values`, the same text in the name and the path: a projection of a set."""
    return Slot('|'.join(re.escape(value) for value in sorted(values, key=len, reverse=True)))


def _choice(values: list[str]) -> str:
    return '|'.join(re.escape(value) for value in sorted(values, key=len, reverse=True))


def mapped(names: Mapping[str, str]) -> Slot:
    """One of `names`' stored spellings in the name, its leaf's in the path: a release's own name for a
    module (DeepSeek V4's `wq_a` for the query's down projection, `q_a_proj`), each leaf's spelled once."""
    if len(set(names.values())) != len(names):
        raise ValueError(f"{dict(names)} spells a leaf twice")
    return Slot(_choice(list(names)), _choice(list(names.values())), names=MappingProxyType(dict(names)))


def after(count: Callable[[Config], int]) -> Slot:
    """A number stored `count` past its leaf's: a prediction depth stored as the layer after the trunk's."""
    return Slot(offset=count)


def nested(*modules: str) -> Slot:
    """A run of `modules`, each followed by its separator, possibly none: DeepSeek V4's compressor, its
    indexer and the indexer's scorer, each nesting the next's tensors under its name."""
    choice = '|'.join(re.escape(module) for module in modules)
    return Slot(rf'(?:(?:{choice})\.)*', rf'(?:(?:{choice})/)*', nested=True)


_PLACEHOLDER = re.compile(r'\{(\w+)\}')


def _compiled(template: str, slots: Mapping[str, Slot], *, leaf: bool) -> re.Pattern[str]:
    """`template`'s pattern, each `{slot}` its slot's pattern on that side (`INDEX` where undeclared)."""
    pieces, end = [], 0
    for match in _PLACEHOLDER.finditer(template):
        slot = slots.get(match[1], INDEX)
        pieces += [re.escape(template[end:match.start()]),
                   f'(?P<{match[1]}>{slot.leaf_pattern if leaf else slot.stored})']
        end = match.end()
    return re.compile(''.join(pieces) + re.escape(template[end:]))


@dataclass(frozen=True)
class Leaf:
    """Where a stored tensor goes: its leaf's `path`, None for a tensor that fills none of its own (a tied
    head, a copy checked against the leaf it copies)."""

    path: Path | None


class Routes(Protocol):
    """A layout's tensor names, both directions."""

    def read(self, name: str, config: Config) -> Leaf | None:
        """Where the stored tensor `name` goes; None where no route names it."""
        ...

    def write(self, path: Path, config: Config) -> str | None:
        """The name the leaf at `path` is stored under; None where no route writes it."""
        ...

    def copies(self, config: Config) -> Iterator[tuple[str, Path]]:
        """The tensors a release stores beside the leaves they copy, each with that leaf (`Copy`)."""
        ...


@dataclass(frozen=True, eq=False)
class Route:
    """One stored name pattern (`stored`, dotted) and the leaf pattern it fills (`leaf`, its collection
    first, `/`-separated), None where the tensor fills no leaf of its own (a tied head). `{name}` is a slot
    (`slots`, `INDEX` where undeclared), each held once by both sides; `when` says where the route holds,
    by the record and the slots' leaf-side values."""

    stored: str
    leaf: str | None
    slots: Mapping[str, Slot] = field(default_factory=lambda: MappingProxyType({}))
    when: Condition | None = None

    def __post_init__(self) -> None:
        names = _PLACEHOLDER.findall(self.stored)
        if len(set(names)) != len(names):
            raise ValueError(f"{self.stored} holds a slot twice")
        if self.leaf is not None and not set(_PLACEHOLDER.findall(self.leaf)) <= set(names):
            raise ValueError(f"{self.leaf} holds a slot {self.stored} does not")

    @functools.cached_property
    def _names_whole(self) -> bool:
        """Whether the leaf holds every slot the name does, so a leaf names its tensor: a route whose
        name holds more (a copy's index, `Copy`) reads, and writes only through what owns it."""
        return self.leaf is not None and set(_PLACEHOLDER.findall(self.leaf)) == set(
            _PLACEHOLDER.findall(self.stored))

    @functools.cached_property
    def _stored(self) -> re.Pattern[str]:
        return _compiled(self.stored, self.slots, leaf=False)

    @functools.cached_property
    def _leaf(self) -> re.Pattern[str] | None:
        return None if self.leaf is None else _compiled(self.leaf, self.slots, leaf=True)

    def _slot(self, name: str) -> Slot:
        return self.slots.get(name, INDEX)

    def read(self, name: str, config: Config) -> Leaf | None:
        match = self._stored.fullmatch(name)
        if match is None:
            return None
        values = {slot: self._slot(slot).to_leaf(text, config) for slot, text in match.groupdict().items()}
        if any(value is None for value in values.values()):
            return None
        held = {slot: value for slot, value in values.items() if value is not None}
        if self.when is not None and not self.when(config, held):
            return None
        return Leaf(None if self.leaf is None else tuple(self.leaf.format(**held).split('/')))

    def write(self, path: Path, config: Config) -> str | None:
        if self._leaf is None or not self._names_whole:
            return None
        match = self._leaf.fullmatch('/'.join(path))
        if match is None:
            return None
        values = match.groupdict()
        if self.when is not None and not self.when(config, values):
            return None
        return self.stored.format(**{slot: self._slot(slot).to_stored(value, config)
                                     for slot, value in values.items()})

    def copies(self, config: Config) -> Iterator[tuple[str, Path]]:
        return iter(())

    def moved(self, collection: str) -> Route:
        """This route with its leaf in `collection` (a router's state, which a training step moves)."""
        assert self.leaf is not None
        return Route(self.stored, collection + self.leaf[self.leaf.index('/'):], self.slots, self.when)


@dataclass(frozen=True, eq=False)
class Copy:
    """A tensor a release stores again where its leaf is stored already: `route`, read as a check of the
    leaf it copies (a prediction depth's copy of the trunk's embedding and head, a tied head a text
    model's reader takes from its own tensor), and written from that leaf, at each index of its `slot`
    where it holds one (`count` of them by the record)."""

    route: Route
    slot: str | None = None
    count: Callable[[Config], int] | None = None

    def read(self, name: str, config: Config) -> Leaf | None:
        return self.route.read(name, config)

    def write(self, path: Path, config: Config) -> str | None:
        return None

    def copies(self, config: Config) -> Iterator[tuple[str, Path]]:
        assert self.route.leaf is not None
        leaf = tuple(self.route.leaf.split('/'))
        if self.slot is None:
            if self.route.when is None or self.route.when(config, {}):
                yield self.route.stored, leaf
            return
        assert self.count is not None
        slot = self.route.slots.get(self.slot, INDEX)
        for index in range(self.count(config)):
            values = {self.slot: str(index)}
            if self.route.when is None or self.route.when(config, values):
                yield self.route.stored.format(**{self.slot: slot.to_stored(str(index), config)}), leaf


@dataclass(frozen=True, eq=False)
class Table:
    """`entries` in order: a name or a leaf goes by the first that routes it."""

    entries: tuple[Routes, ...]

    def __init__(self, *entries: Routes) -> None:
        object.__setattr__(self, 'entries', entries)

    def read(self, name: str, config: Config) -> Leaf | None:
        return _first(entry.read(name, config) for entry in self.entries)

    def write(self, path: Path, config: Config) -> str | None:
        return _first(entry.write(path, config) for entry in self.entries)

    def copies(self, config: Config) -> Iterator[tuple[str, Path]]:
        for entry in self.entries:
            yield from entry.copies(config)


WEIGHTS = mapped({'weight': 'kernel', 'bias': 'bias'})
"""The tensors of a linear map or a convolution, as its module holds them (`modules`)."""

WEIGHT = mapped({'weight': 'kernel'})
"""The one tensor of a map without a bias."""

NORMS = mapped({'weight': 'scale', 'bias': 'bias'})
"""The tensors of a norm."""

SCALE = mapped({'weight': 'scale'})
"""The one tensor of a norm without a bias."""

TABLE = mapped({'weight': 'embedding'})
"""The one tensor of an embedding table."""


def same(*names: str) -> dict[str, str]:
    """Modules a release names as Dew does, dotted, each onto its own path (`modules`)."""
    return {name: name.replace('.', '/') for name in names}


def modules(names: Mapping[str, str], stored: str = '', leaf: str = '', *, tensors: Slot = WEIGHTS,
            **slots: Slot) -> Route:
    """The tensors of a set of modules, both ways: each of `names`, a module's dotted name in the release
    and its path in Dew, under `stored` and `leaf` (whose slots are numbers, or as `slots` declares them),
    holding `tensors`."""
    return Route(f'{stored}{{module}}.{{tensor}}', f'params/{leaf}{{module}}/{{tensor}}',
                 MappingProxyType({**slots, 'module': mapped(names), 'tensor': tensors}))


def tensor_routes(tensors: Mapping[str, Path]) -> tuple[Route, ...]:
    """Each of `tensors`, a name and its leaf's path, as a route onto that leaf under `params`."""
    return tuple(Route(name, '/'.join(('params', *path))) for name, path in tensors.items())


def block_routes(maps: Mapping[str, str], norms: Mapping[str, str], *, prefix: str = 'blocks',
                 block: str = 'blocks', norm: Slot = NORMS) -> Table:
    """An indexed block's tensors, both ways: under `{prefix}.N` in the release and `{block}_N` in Dew, its
    linear maps (`maps`) and its norms (`norms`, holding the tensors `norm`), each as `modules` reads them."""
    stored, leaf = f'{prefix}.{{index}}.', f'{block}_{{index}}/'
    return Table(modules(norms, stored, leaf, tensors=norm), modules(maps, stored, leaf))


def unplaced(pattern: str) -> Route:
    """The names `pattern` (a regular expression) matches, which the component does not compute with: no
    leaf (a buffer, a head no reader runs, a merger its projector reads)."""
    return Route('{name}', None, MappingProxyType({'name': Slot(pattern)}))


def placed_at(routes: Routes, name: str) -> Path | None:
    """The leaf of tensor `name`, its collection first; None for one that fills none (`unplaced`), a name
    `routes` do not know refused."""
    found = routes.read(name, {})
    if found is None:
        raise ValueError(f'unknown tensor name {name!r}')
    return found.path


def parameter_at(routes: Routes, name: str) -> Path | None:
    """`placed_at` below `params`, for a component whose leaves are all parameters."""
    path = placed_at(routes, name)
    return None if path is None else path[1:]


def written(routes: Routes, variables: Mapping[str, Mapping[str, object]], kept: Collection[str] = (),
            shapes: Mapping[str, tuple[int, ...]] | None = None) -> tuple[WeightLayout, ...]:
    """The layouts that write a component's leaves (`variables`, its collections; abstract ones will do)
    under the names `routes` give them, oriented as a reader of those names orients them (a kernel's
    `[out, in, ...]` as `[..., in, out]`, `stored_shape`), but a `kept` name as its leaf is, and a name
    `shapes` folds stored in its shape; refused (`ExportRefused`) where a leaf has no name, which a model
    of that layout cannot write."""
    import jax
    import numpy as np
    from flax.traverse_util import flatten_dict

    from dew.interop.decoder_parts import refuse_export
    from dew.interop.streaming import HostArray, WeightLayout
    from dew.interop.weights import orders, stored_shape

    layouts, missing = [], []
    for collection, tree in variables.items():
        for path, leaf in flatten_dict(dict(tree)).items():
            rooted = (collection, *path)
            name = routes.write(rooted, {})
            if name is None:
                missing.append("/".join(rooted))
                continue
            if not isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct, np.ndarray, HostArray)):
                raise TypeError(f"{'/'.join(rooted)} is a {type(leaf).__name__}, not a leaf")
            rank = len(leaf.shape)
            order = None if name in kept else orders(rooted, rank)[1]
            shape = (shapes or {}).get(name) or (tuple(leaf.shape) if name in kept
                                                 else stored_shape(path, tuple(leaf.shape)))
            layouts.append(WeightLayout(name, (rooted,), tuple(shape), order))
    if missing:
        refuse_export(", ".join(missing), "no tensor of the release's layout holds it")
    return tuple(layouts)


def _first[Found](found: Iterator[Found | None]) -> Found | None:
    """The first of `found` that is not None, None where none is: the first entry of a table that routes."""
    return next((one for one in found if one is not None), None)


@dataclass(frozen=True, eq=False)
class Unwritten:
    """Names read by `path` alone (a name and the record into its leaf, None for one that fills none),
    which no route writes: a layout read but not yet declared both ways (a type verified from parts), so a
    model of it is `Unwritable` where it would be written. A registered family's routes hold none
    (`tests/test_layouts.py`)."""

    path: Callable[[str, Config], tuple[str, ...] | None]

    def read(self, name: str, config: Config) -> Leaf | None:
        return Leaf(self.path(name, config))

    def write(self, path: Path, config: Config) -> str | None:
        return None

    def copies(self, config: Config) -> Iterator[tuple[str, Path]]:
        return iter(())


@dataclass(frozen=True, eq=False)
class When:
    """`routes` where `holds` holds of the record: a family's names that differ with its config (LFM3's
    norms with sandwich norms or without)."""

    holds: Callable[[Config], bool]
    routes: Routes

    def read(self, name: str, config: Config) -> Leaf | None:
        return self.routes.read(name, config) if self.holds(config) else None

    def write(self, path: Path, config: Config) -> str | None:
        return self.routes.write(path, config) if self.holds(config) else None

    def copies(self, config: Config) -> Iterator[tuple[str, Path]]:
        return self.routes.copies(config) if self.holds(config) else iter(())


@dataclass(frozen=True, eq=False)
class Spelled:
    """`routes` under a family's own names (`renames` onto the names `routes` read, `renamed`)."""

    renames: Renames
    routes: Routes

    def read(self, name: str, config: Config) -> Leaf | None:
        return self.routes.read(renamed(name, self.renames), config)

    def write(self, path: Path, config: Config) -> str | None:
        name = self.routes.write(path, config)
        return None if name is None else renamed(name, self.renames, export=True)

    def copies(self, config: Config) -> Iterator[tuple[str, Path]]:
        for name, path in self.routes.copies(config):
            yield renamed(name, self.renames, export=True), path

    def leading(self, name: str) -> str:
        """`name` as `routes` read it where its first dotted parts are a pair's source (a bare GPT2Model's
        `h.0.attn` its causal LM's `transformer.h.0.attn`), as stored where they are none's: the family's
        `spelling` of a bare model's names, which leaves a name its LM spells as it is."""
        for source, shared in self.renames:
            if name == source or name.startswith(source + '.'):
                return shared + name[len(source):]
        return name


@dataclass(frozen=True, eq=False)
class Prefixed:
    """`routes` stored under `prefix` (a wrapper's `model.language_model.`, a bare model's absent one)."""

    prefix: str
    routes: Routes

    def read(self, name: str, config: Config) -> Leaf | None:
        if not name.startswith(self.prefix):
            return None
        return self.routes.read(name.removeprefix(self.prefix), config)

    def write(self, path: Path, config: Config) -> str | None:
        name = self.routes.write(path, config)
        return None if name is None else self.prefix + name

    def copies(self, config: Config) -> Iterator[tuple[str, Path]]:
        for name, path in self.routes.copies(config):
            yield self.prefix + name, path


@dataclass(frozen=True, eq=False)
class Rebased:
    """A block stored under `stored` (a prediction depth's `mtp.layers.{depth}.`), each of its tensors named
    past it as `routes` name the trunk's layer under `base` (`model.layers.0.`), its leaves under `leaf` in
    place of that layer's (`layers_0`): a depth's block reads and writes by the trunk's own names, in
    whichever collection the trunk's leaf sits."""

    stored: str
    leaf: str
    routes: Routes
    slots: Mapping[str, Slot] = field(default_factory=lambda: MappingProxyType({}))
    when: Condition | None = None
    base: str = 'model.layers.0.'
    layer: str = 'layers_0'

    @functools.cached_property
    def _stored(self) -> re.Pattern[str]:
        return _compiled(self.stored, self.slots, leaf=False)

    @functools.cached_property
    def _leaf(self) -> re.Pattern[str]:
        return _compiled(self.leaf, self.slots, leaf=True)

    def read(self, name: str, config: Config) -> Leaf | None:
        match = self._stored.match(name)
        if match is None:
            return None
        values = {slot: self.slots.get(slot, INDEX).to_leaf(text, config)
                  for slot, text in match.groupdict().items()}
        if any(value is None for value in values.values()):
            return None
        held = {slot: value for slot, value in values.items() if value is not None}
        if self.when is not None and not self.when(config, held):
            return None
        found = self.routes.read(self.base + name[match.end():], config)
        if found is None or found.path is None or found.path[1:2] != (self.layer,):
            return None
        return Leaf((found.path[0], *self.leaf.format(**held).split('/'), *found.path[2:]))

    def write(self, path: Path, config: Config) -> str | None:
        depth = self.leaf.count('/') + 1
        match = self._leaf.fullmatch('/'.join(path[1:1 + depth]))
        if match is None or (self.when is not None and not self.when(config, match.groupdict())):
            return None
        name = self.routes.write((path[0], self.layer, *path[1 + depth:]), config)
        if name is None or not name.startswith(self.base):
            return None
        return self.stored.format(**{slot: self.slots.get(slot, INDEX).to_stored(value, config)
                                     for slot, value in match.groupdict().items()}) + name[len(self.base):]

    def copies(self, config: Config) -> Iterator[tuple[str, Path]]:
        return iter(())


type ConfigRead[Model] = Callable[[Mapping[str, object], set[str], NativeFields[Model]], NativeFields[Model]]
"""A config part's read: the source config, the keys read so far (`used`, which it adds its own to), and the
model's record its earlier parts filled (`NativeFields`), which it returns filled further (a reader of a
whole record its own, as it builds it)."""

type ConfigWrite[Model] = Callable[[Model], Mapping[str, object]]
"""A config part's write: a model's keys in the family's config, refusing a model it cannot spell
(`decoder_parts.ExportRefused`)."""


class ConfigEntry[Model](Protocol):
    """One entry of a family's config layout (`ConfigLayout`), both ways: its keys read into the model's
    record (`read`), the record's fields written back as keys (`write`), and the keys it states by name
    (`keys`), which a layout that reads none of them marks read (`Nested.present`, a kind no layer holds)."""

    def read(self, hf_config: Mapping[str, object], used: set[str], record: NativeFields[Model], /
             ) -> NativeFields[Model]: ...

    def write(self, model: Model, /) -> Mapping[str, object]: ...

    def names(self) -> tuple[str, ...]: ...


@dataclass(frozen=True, eq=False)
class ConfigPart[Model]:
    """Config keys a family reads and writes together (`read`, `write`), declared side by side so neither
    changes alone: the shared decoder's geometry, a family's routed experts and their schedule, its rotary
    records, its layer kinds. A family composes its parts (`ConfigLayout`), and its reader and its writer
    are theirs (`DecoderFamily.translate_config`, `export_fields`)."""

    read: ConfigRead[Model]
    write: ConfigWrite[Model]
    keys: tuple[str, ...] = ()
    """The keys its read reads (`names`), which it marks read itself (`used`) where it reads them."""

    def names(self) -> tuple[str, ...]:
        return self.keys


@dataclass(frozen=True)
class Required:
    """The default of a key a config must state, whose class has none (`REQUIRED`)."""


REQUIRED = Required()
"""A key a config must state: its class has no default for it."""


@dataclass(frozen=True, eq=False)
class ConfigField[Model]:
    """One config key (`key`) and the record field it states (`field`), both ways: read as `parse` reads
    the value stated, or `default` where the config omits it (the config class's own), and written as
    `value` gives it of the model (the field itself where None), spelled by `spell` (as stated where
    None)."""

    key: str
    field: str
    default: Configured | Required = REQUIRED
    parse: Callable[[Configured, str], Configured] | None = None
    value: Callable[[Model], object] | None = None
    spell: Callable[[object], object] | None = None
    aliases: tuple[str, ...] = ()
    """Other keys a config may state it under, read where `key` is absent, in order; written as `key`."""

    def read(self, hf_config: Mapping[str, object], used: set[str],
             record: NativeFields[Model]) -> NativeFields[Model]:
        keys = (self.key, *self.aliases)
        used.update(keys)
        key = next((key for key in keys if key in hf_config), None)
        if key is None and self.default is REQUIRED:
            raise ValueError(f"{self.key} is required: the config states none, and its class has no default")
        stated = configured(self.default if key is None else hf_config[key])
        record[self.field] = stated if self.parse is None else self.parse(stated, key or self.key)
        return record

    def write(self, model: Model) -> Mapping[str, object]:
        held = getattr(model, self.field) if self.value is None else self.value(model)
        return {self.key: held if self.spell is None else self.spell(held)}

    def names(self) -> tuple[str, ...]:
        return (self.key, *self.aliases)


def constant[Model](field: str, *, value: Configured) -> ConfigPart[Model]:
    """A field a family's reference fixes, which its config states nowhere: read as `value`, written as
    nothing (the family matches only a model that holds it, `DecoderFamily.matches`)."""
    def read(hf_config: Mapping[str, object], used: set[str],
             record: NativeFields[Model]) -> NativeFields[Model]:
        record[field] = value
        return record
    return ConfigPart(read, lambda model: {})


def unread[Model](*keys: str) -> ConfigPart[Model]:
    """Keys a family's config states that its reference reads to no effect (a version stamp, an
    initializer's range), marked read and written as nothing."""
    def read(hf_config: Mapping[str, object], used: set[str],
             record: NativeFields[Model]) -> NativeFields[Model]:
        used.update(keys)
        return record
    return ConfigPart(read, lambda model: {}, keys=keys)


@dataclass(frozen=True, eq=False)
class Nested[Model, Part]:
    """A record a model holds under one field (`field`: its routed experts, its mixer), its own config
    keys `layout`'s: read into a record of `kind` beside the model's (`build` makes the field's value of
    it, a registry record where the field holds one of several classes), written from the value the
    model holds (`held`; nothing where it holds none)."""

    field: str
    kind: type[Part]
    layout: ConfigLayout[Part]
    held: Callable[[Model], Part | None]
    build: Callable[[NativeFields[Part]], Configured] | None = None
    present: Callable[[Mapping[str, object]], bool] | None = None
    """Whether the source config builds one (a Qwen MoE whose schedule routes no layer builds none), its
    keys then read as nothing; always where None."""

    def read(self, hf_config: Mapping[str, object], used: set[str], record: NativeFields[Model], *,
             initial: Config | None = MappingProxyType({})) -> NativeFields[Model]:
        """Start with fields derived from the enclosing record. None omits the part."""
        if (self.present is not None and not self.present(hf_config)) or initial is None:
            used.update(self.layout.names())
            record[self.field] = None
            return record
        part = self.layout.read(hf_config, used, NativeFields(self.kind, initial))
        record[self.field] = part if self.build is None else self.build(part)
        return record

    def write(self, model: Model) -> Mapping[str, object]:
        part = self.held(model)
        return {} if part is None else self.layout.write(part)

    def names(self) -> tuple[str, ...]:
        return self.layout.names()


@dataclass(frozen=True, eq=False)
class Restated[Model]:
    """`layout` under a family's own keys: each shared key read from and written to the family's
    (`own`, shared to own), and the keys a family's class fixes (`fixed`, shared to value) read at their
    value whatever a config states of them (a family's own part refuses a statement its reference would
    not compute) and written as nothing (DeepSeek's one key/value head of its latent attention)."""

    layout: ConfigLayout[Model]
    own: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    fixed: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))
    defaults: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))
    """Shared keys at the class's own default where the config states none."""
    undeclared: frozenset[str] = frozenset()
    """Shared keys the family's class declares none of: read where a config states them, written as
    nothing."""

    def read(self, hf_config: Mapping[str, object], used: set[str],
             record: NativeFields[Model]) -> NativeFields[Model]:
        view = {**self.defaults, **hf_config}
        for shared, own in self.own.items():
            if own in view:
                view[shared] = view[own]
        view.update(self.fixed)
        read: set[str] = set()
        record = self.layout.read(view, read, record)
        used.update(self.own.get(key, key) for key in read if key not in self.fixed)
        # The class computes a fixed key's value whatever a config states of it.
        used.update(key for key in self.fixed if key in hf_config)
        return record

    def write(self, model: Model) -> Mapping[str, object]:
        return {self.own.get(key, key): value for key, value in self.layout.write(model).items()
                if key not in self.fixed and key not in self.undeclared}

    def names(self) -> tuple[str, ...]:
        return tuple(self.own.get(key, key) for key in self.layout.names() if key not in self.fixed)


@dataclass(frozen=True, eq=False)
class Choice[Model]:
    """One of two layouts a family's config takes, both ways: `routed` where the source config states it
    (`reads`) and where the model holds it (`writes`), `plain` otherwise (LLaDA's dense release beside its
    MoE one under one model_type)."""

    reads: Callable[[Mapping[str, object]], bool]
    writes: Callable[[Model], bool]
    routed: ConfigLayout[Model]
    plain: ConfigLayout[Model]

    def read(self, hf_config: Mapping[str, object], used: set[str],
             record: NativeFields[Model]) -> NativeFields[Model]:
        return (self.routed if self.reads(hf_config) else self.plain).read(hf_config, used, record)

    def write(self, model: Model) -> Mapping[str, object]:
        return (self.routed if self.writes(model) else self.plain).write(model)

    def names(self) -> tuple[str, ...]:
        return (*self.routed.names(), *self.plain.names())


@dataclass(frozen=True, eq=False)
class ConfigLayout[Model]:
    """A family's config, its entries in order (`ConfigEntry`: a `ConfigPart`, a `ConfigField`, another
    layout): read, each filling the record (`read`), and written, each stating its keys (`write`, a later
    entry's keys over an earlier's)."""

    parts: tuple[ConfigEntry[Model], ...]

    def __init__(self, *parts: ConfigEntry[Model]) -> None:
        object.__setattr__(self, 'parts', parts)

    def read(self, hf_config: Mapping[str, object], used: set[str],
             record: NativeFields[Model]) -> NativeFields[Model]:
        for part in self.parts:
            record = part.read(hf_config, used, record)
        return record

    def names(self) -> tuple[str, ...]:
        """The config keys its entries state by name, each under every spelling it reads."""
        return tuple(key for part in self.parts for key in part.names())

    def write(self, model: Model) -> Mapping[str, object]:
        written: dict[str, object] = {}
        for part in self.parts:
            written.update(part.write(model))
        return written

    def fields(self, owner: type[Model], config: Mapping[str, object]) -> NativeFields[Model]:
        """`owner`'s fields as `config` states them (`read`), its other keys left unasked."""
        return self.read(config, set(), NativeFields(owner, {}))


def config_fields[Model](owner: type[Model], *required: str,
                         under: Mapping[str, str | tuple[str, ...]] = MappingProxyType({}),
                         **defaults: Configured) -> ConfigLayout[Model]:
    """Config keys that state `owner`'s fields, both ways, each read as the type `owner` declares
    (`_reader`): the `required` ones, and those a config may omit, at its config class's own default. A
    field's key is its name, or the one `under` gives it, with any other spelling it is read by after."""
    def entry(name: str, default: Configured | Required) -> ConfigField[Model]:
        keys = under.get(name, name)
        key, *aliases = (keys,) if isinstance(keys, str) else keys
        return ConfigField(key, name, default, parse=_reader(declared_type(owner, name)),
                           aliases=tuple(aliases))
    return ConfigLayout(*(entry(name, REQUIRED) for name in required),
                        *(entry(name, default) for name, default in defaults.items()))


def checked[Model](check: Callable[[Mapping[str, object], NativeFields[Model]], None]) -> ConfigPart[Model]:
    """A refusal of what the model does not compute: `check` raises it, given the source config and the
    record its earlier parts filled."""
    def read(hf_config: Mapping[str, object], used: set[str],
             record: NativeFields[Model]) -> NativeFields[Model]:
        check(hf_config, record)
        return record
    return ConfigPart(read, lambda model: {})


_SCALARS: Mapping[Annotation, Callable[[Configured, str], Configured]] = MappingProxyType({
    bool: _records.boolean, int: _records.integer, float: _records.number, str: _records.text})
"""The reader of each scalar type a native field declares (`_reader`)."""


def _reader(declared: Annotation) -> Callable[[Configured, str], Configured]:
    """The reader of a config value for a field of the `declared` type: a scalar, one of a `Literal`'s, a
    list of either, or any of them or null."""
    declared = resolve_alias(declared)
    members = typing.get_args(declared)
    if types.NoneType in members:
        [stated] = (member for member in members if member is not types.NoneType)
        read = _reader(stated)
        return lambda value, key: None if value is None else read(value, key)
    if typing.get_origin(declared) is typing.Literal:
        return functools.partial(_one_among, members)
    if members:
        entry = _reader(members[0])
        return lambda value, key: _records.listed(value, key, read=entry, what="a list")
    return _SCALARS[declared]


def _one_among(choices: Collection[Configured], value: Configured, key: str) -> Configured:
    if value not in choices:
        raise ValueError(f"{key}={value!r}: this field is one of {', '.join(map(repr, choices))}")
    return value


@dataclass(frozen=True)
class Unwritable:
    """What a model's layout cannot write (`reason`): falsy, so a caller asks once and writes natively
    where its source layout is this."""

    reason: str

    def __bool__(self) -> bool:
        return False


@dataclass(frozen=True)
class SourceLayout:
    """A model's release layout (`source_layout`): the config.json it is written with (`config`), each
    component folder a bundle keeps beside it, by the folder, with its config (`folders`; none for a
    decoder), its variables in the release's names (`tensors`), and the modules its family's own code
    is (`assets`), which a release transformers has no class for writes beside its weights."""

    config: Mapping[str, object]
    folders: Mapping[str, Mapping[str, object]]
    writer: Callable[[Mapping[str, object]], Mapping[str, np.ndarray]]
    code: SourceCode | None = None
    """The family's `SourceCode`, whose modules `assets` writes; None for a family transformers implements."""
    loop_model: nn.Module | None = None
    """The model whose loop surrounds the family `writer`, where it runs a residual-read loop."""

    def tensors(self, variables: Mapping[str, object]) -> Mapping[str, np.ndarray]:
        """`variables` (the model's, every collection) as the release's tensors, by their names, each built
        when it is read (`safetensors_io.LazyTensors`)."""
        if self.loop_model is None:
            return self.writer(variables)
        from dew.interop.pretrained import PretrainedDecoder
        from dew.lora import unadapted

        model = self.loop_model
        bundle = PretrainedDecoder.from_model(unadapted(model), variables, layout=self)
        return bundle.bound(model, variables).export()

    def assets(self, directory: str | PathLike) -> None:
        """Write the modules the family's own code is into `directory`, beside its weights."""
        if self.code is None:
            return
        from dew.interop import sources

        for name, module in sorted(sources.code_modules(self.code).items()):
            written = FilePath(directory) / name
            written.parent.mkdir(parents=True, exist_ok=True)
            written.write_bytes(module.read_bytes())


CROSSING_UNWRITTEN = ("the source's format holds no cross-attention layers; a run's checkpoint keeps this "
                      "model")
"""Why a decoder that reads a context through cross-attention is written in no family's layout."""


LOOPED_UNWRITTEN = ("no family's format holds a loop over several blocks or of damped Euler passes (fastino "
                    "GLiDE's recurrence, which its release states beside its config); a run's checkpoint "
                    "keeps it")
"""Why a decoder looping several blocks or by Euler passes is written in no family's layout."""


def _unheld(decoder: nn.Module) -> str | None:
    """Why no family's format holds `decoder`'s head or loop (`unwritten_extension`): it keeps no vocabulary
    head (`HEADLESS`), or loops several blocks or by Euler passes (`LOOPED_UNWRITTEN`)."""
    from dew.nn.backbones.decoder_head import HEADLESS
    from dew.nn.protocols import Headed, Looped

    if isinstance(decoder, Headed) and not decoder.vocab_head:
        return HEADLESS
    if isinstance(decoder, Looped) and decoder.loop is not None and (decoder.loop.blocks is not None
                                                                     or decoder.loop.euler):
        return LOOPED_UNWRITTEN
    return None


def unwritten_extension(model: nn.Module, family: DecoderFamily | None = None) -> str | None:
    """Why no family's format holds `model`, where it extends its source with what none does, read off the
    model alone: cross-attention (`CROSSING_UNWRITTEN`), a loop's cross-pass messages
    (`dew.nn.cross_pass.MESSAGES_UNWRITTEN`), attention residuals whose values it normalizes
    (`dew.nn.attention_residuals.NORMALIZED_UNWRITTEN`), or DeepCrossAttention's residual, which no family
    holds (`CROSSED_UNWRITTEN`); None where it extends it with none. `source_layout` answers it as
    `Unwritable`, and an export refuses it before it converts a weight. `family`, the source's own a save
    writes it back as, holds the messages and the normalized residuals where its format does
    (`DecoderFamily.holds_extensions`, Inkling 2's)."""
    from dew.nn.attention_residuals import CROSSED_UNWRITTEN, NORMALIZED_UNWRITTEN
    from dew.nn.cross_pass import MESSAGES_UNWRITTEN
    from dew.nn.protocols import CrossAttending, Looped, MediaWrapper, MixesDepth

    decoder = model.language_model if isinstance(model, MediaWrapper) else model
    if (reason := _unheld(decoder)) is not None:
        return reason
    if any(isinstance(each, CrossAttending) and each.cross_attention is not None
           for each in (model, decoder)):
        return CROSSING_UNWRITTEN
    residuals = decoder.attention_residuals if isinstance(decoder, MixesDepth) else None
    if residuals is not None and (residuals.rectified or residuals.window is not None or residuals.query_fed):
        return CROSSED_UNWRITTEN
    if family is not None and family.holds_extensions:
        return None
    if isinstance(decoder, Looped) and decoder.loop is not None and decoder.loop.messages is not None:
        return MESSAGES_UNWRITTEN
    if residuals is not None and (residuals.normalize_values or residuals.scaled or not residuals.gained):
        return NORMALIZED_UNWRITTEN
    return None


def unwritten_loop(model: nn.Module) -> Unwritable | None:
    """Why no family's layout holds `model` where it runs a loop (`Looped`) and its layout is `Unwritable`
    (`source_layout`): a bundle laid out as the decoder its loop repeats carries such a model
    (`PretrainedDecoder.carrying`), and its export refuses it. None where it runs no loop or one its layout
    holds."""
    from dew.nn.protocols import Looped

    if not isinstance(model, Looped) or model.loop is None:
        return None
    layout = source_layout(model)
    return layout if isinstance(layout, Unwritable) else None


def rebased_config(config: Mapping[str, object], before: nn.Module, after: nn.Module) -> Mapping[str, object]:
    """Keep the source's metadata while updating the fields its family writes differently.
    Read back the merged config since source-specific fields can override the new ones."""
    from dew.interop import hf_decoders
    from dew.lora import unadapted
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.registry import from_record

    def base(model):
        return from_record(CausalTransformer, unadapted(model)).with_dex(None)

    try:
        old = hf_decoders.export_config(base(before))
        decoder = base(after)
        new = hf_decoders.export_config(decoder)
    except ValueError:
        # Only plain, exportable decoders rebase here. Other sources have their own writers.
        return config
    if old == new:
        return config
    unset = object()
    merged = {**{key: value for key, value in config.items() if key in new or key not in old},
              **{key: value for key, value in new.items() if old.get(key, unset) != value}}
    hf_decoders.refuse_lossy_export(decoder, merged)
    return merged


def unwritten_products(variables: Mapping[str, object],
                       codec: SourceQuantization | None = None) -> Unwritable | None:
    """Whether a stored projection changes more than its matrix.
    BitNet's ternary product also quantizes each input token to int8.
    A dense family tensor cannot carry that operation.
    """
    from flax.traverse_util import flatten_dict

    from dew.nn.dense import QUANTIZATION
    from dew.nn.kernels.formats import TernaryWeights
    from dew.quantization import INPUT_SCALES

    # The scales a target of `codec` stores; one that states none may state its input rows rounded, which its
    # release's config then says (`quantized_loads.ReleaseRounding.config`).
    unstored = () if codec is not None and codec.input_scale_dtype is not None else tuple(
        leaf for kind, leaf in INPUT_SCALES.items() if codec is None or kind != "fp8_rows")
    packed = variables.get(QUANTIZATION)
    if isinstance(packed, Mapping):
        for path, value in flatten_dict(dict(packed)).items():
            if isinstance(value, TernaryWeights):
                return Unwritable(f"{'/'.join(path)} uses a ternary product with per-token int8 inputs")
            if path[-1] in unstored:
                return Unwritable(f"the target format has no input quantizer for {'/'.join(path[:-1])}")
    return None


def source_layout(model: nn.Module) -> SourceLayout | Unwritable:
    """The layout `model` is written in as its family's release, or what it cannot write (`Unwritable`):
    the one answer every writer asks (a run's export, a bundle's save, a decision's release). A decoder's
    family is the one its fields match (`hf_decoders.export_config`; a differential extension's or a low-rank
    adapter's, the decoder's they extend, folded or merged as it is written), its config the one it writes
    there, read back as the same model (`refuse_lossy_export`), and every parameter and router state a
    route of the family's writes (`decoder_parts.unrouted`)."""
    from dew.interop import hf_decoders, loop_release
    from dew.lora import unadapted
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.protocols import MediaWrapper
    from dew.registry import from_record

    # The family writes the block the loop repeats. This holds for a
    # wrapper's text_config and language_model just as for a plain decoder.
    if loop_release.held_loop(model):
        if (reason := unwritten_extension(model)) is not None:
            return Unwritable(reason)
        try:
            plain, _ = loop_release.unlooped(model, {})
        except ValueError as refusal:
            return Unwritable(str(refusal))
        layout = source_layout(plain)
        if isinstance(layout, Unwritable):
            return layout
        return replace(layout, config=loop_release.released_config(layout.config, model), loop_model=model)
    if isinstance(model, MediaWrapper):
        from dew.interop.wrappers import wrapper_layout

        reason = unwritten_extension(model)
        return Unwritable(reason) if reason is not None else wrapper_layout(
            from_record(MultimodalTransformer, model))
    try:
        decoder = from_record(CausalTransformer, unadapted(model))
    except ValueError as error:
        return _wrapper_layout(model, error)
    if (reason := unwritten_extension(decoder)) is not None:
        return Unwritable(reason)
    # A differential extension is folded into each layer's output projection and an adapter's factors
    # merged into their kernels as it is written (`Pretrained.export`): the layout is the decoder's they
    # extend.
    base = decoder.with_dex(None)
    held = _decoder_layout(base)
    if isinstance(held, Unwritable):
        return held

    def tensors(variables: Mapping[str, object]) -> Mapping[str, np.ndarray]:
        # The bundle's own export: its storage read as layers, the extension folded, the factors merged,
        # the family's writer.
        from dew.interop.pretrained import PretrainedDecoder

        return PretrainedDecoder.from_model(decoder, variables).bound(model, variables).export()

    return SourceLayout(held, {}, tensors, hf_decoders.release_code(base))


def _wrapper_layout(model: nn.Module, error: ValueError) -> SourceLayout | Unwritable:
    """The layout of a model no plain decoder's record reads (`source_layout`, `error` saying why): a block
    decoder's (`DiffusionGemma`), its published family's (`diffusion_gemma.release_layout`); none
    otherwise."""
    from dew.interop.diffusion_gemma import release_layout
    from dew.lora import unadapted
    from dew.nn.diffusion_gemma import DiffusionGemma
    from dew.registry import from_record

    try:
        block = from_record(DiffusionGemma, unadapted(model))
    except ValueError:
        return Unwritable(f"no family writes a {type(model).__name__}: {error}")
    return release_layout(block, model)


def _decoder_layout(decoder: CausalTransformer) -> Mapping[str, object] | Unwritable:
    """The config a plain decoder (`source_layout`'s) is written with, or what its family's layout cannot
    hold of it: its config refused, or a parameter or router state no route writes, its leaves' paths
    abstract (`jax.eval_shape`: no weight is drawn)."""
    from dew.interop import decoder_parts, hf_decoders

    try:
        written = hf_decoders.export_config(decoder)
    except decoder_parts.ExportRefused as refusal:
        return Unwritable(str(refusal))
    family = hf_decoders.families()[str(written['model_type'])]
    if (missing := decoder_parts.unrouted(family, decoder, _decoder_variables(decoder))) is not None:
        return Unwritable(missing)
    return written


def _decoder_variables(decoder: CausalTransformer) -> Mapping[str, object]:
    """The variables `decoder` initializes, abstract (`jax.eval_shape`: no weight is drawn), traced once a
    record (`_abstract_variables`); a decoder no run record carries (a field of a type the record writer
    refuses, `Unrecordable`: a NumPy scalar) has no record to key it by and is traced at each ask."""
    from dew.registry import Unrecordable

    try:
        recorded = _Recorded.of(decoder)
    except Unrecordable:
        return _traced(decoder)
    return _abstract_variables(recorded)


@dataclass(frozen=True)
class _Recorded:
    """A decoder keyed by its record (`registry.to_record`), the identity a run rebuilds it from: decoders
    of one record hold one parameter tree, where the module itself does not hash (its `kinds` and `norms`
    are mappings)."""

    key: str
    decoder: CausalTransformer = field(compare=False)

    @classmethod
    def of(cls, decoder: CausalTransformer) -> _Recorded:
        import json

        from dew.nn.backbones.causal_transformer import CausalTransformer
        from dew.registry import to_record

        return cls(json.dumps(to_record(decoder, CausalTransformer), sort_keys=True), decoder)


@functools.lru_cache(maxsize=64)
def _abstract_variables(recorded: _Recorded) -> Mapping[str, object]:
    """`recorded`'s decoder's abstract variables (`_traced`), traced once a record: every writer asks
    `source_layout` of the model it writes (a decision format, a bundle, its export), each draw of a parity
    rule again."""
    return _traced(recorded.decoder)


def _traced(decoder: CausalTransformer) -> Mapping[str, object]:
    """The variables `decoder` initializes, abstract (`drawn.declared`)."""
    from dew.interop.drawn import declared

    return declared(decoder)

__all__ = [
    "CROSSING_UNWRITTEN",
    "INDEX",
    "NORMS",
    "REQUIRED",
    "SCALE",
    "TABLE",
    "WEIGHT",
    "WEIGHTS",
    "Choice",
    "Condition",
    "Config",
    "ConfigEntry",
    "ConfigField",
    "ConfigLayout",
    "ConfigPart",
    "ConfigRead",
    "ConfigWrite",
    "Copy",
    "Leaf",
    "Nested",
    "Path",
    "Prefixed",
    "Rebased",
    "Renames",
    "Required",
    "Restated",
    "Route",
    "Routes",
    "Slot",
    "SourceLayout",
    "Spelled",
    "Table",
    "Unwritable",
    "Unwritten",
    "When",
    "after",
    "block_routes",
    "checked",
    "config_fields",
    "constant",
    "mapped",
    "modules",
    "nested",
    "one_of",
    "parameter_at",
    "placed_at",
    "renamed",
    "same",
    "source_layout",
    "tensor_routes",
    "unplaced",
    "unread",
    "written",
]
