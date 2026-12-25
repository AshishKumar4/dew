"""A draw outside any trace as one program: the variables an objective's init makes (`drawn_once`) and the
start a trainer builds (`dew.training.distributed.start_build`), each lowered as a fresh state's draws are
(`drawing`), the held arrays its init returns as they are kept as those arrays (`passed_through`)."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import enum
import functools
import json
import threading
import weakref
from collections.abc import Callable, Hashable, Iterator, Sequence

import jax
import optax
from jax._src import config as jax_config
from jax.core import eval_jaxpr
from jax.tree_util import Partial

from dew import _facts
from dew._cache import holding
from dew._facts import replay, still
from dew._records import JSON
from dew._stated import tree_shape
from dew.nn.backbones.layer_names import StoredRow
from dew.nn.host_memory import BankRow, bank_row, fetched_row
from dew.nn.kernels.options import OuterProgram, abstract_signature, held_context, owned_program
from dew.nn.kernels.templates import refusals


@contextlib.contextmanager
def drawing() -> Iterator[None]:
    """Where a fresh state's program is lowered, wherever it is (`placed_start`, `start_compiled`,
    `start_compiling`): on a GPU, JAX's threefry draws as rolled loops over their rounds
    (`jax_threefry_rolled_lowering`, Dew's JAX build's from post100), in place of each draw's twenty rounds
    unrolled. The draws are the same bits; the program is what an init is, a draw for nearly every leaf, and
    unrolled it is mostly hash arithmetic whose code generation is its compile, which rolled draws cut
    several times over, and the state's placement with it (row 6740).
    Rolled, a draw's rounds no longer fuse into the leaf it makes, which costs one round's state a leaf,
    partitioned as the leaf is (a measured draw over eight GPUs held one shard of temporaries a device and
    no collective, where JAX's threefry kernel, unpartitioned, held several times the draw). The setting is
    in JAX's trace context and jit key, so every site of the program enters it alike; a step, whose draws
    fuse into what reads them, keeps JAX's default.
    Within it the draw's forward is a fresh draw's (`fresh_draw`), as its trace and its init's are."""
    with jax_config.threefry_rolled_lowering(new_val=True), fresh_draw():
        yield


@contextlib.contextmanager
def fresh_draw() -> Iterator[None]:
    """Where a model's draw of its variables traces, is lowered or runs: its init (`Objective._drawn`), its
    trace (`traced_draw`) and its start's compile (`drawing`). Its forward makes no variable, so every
    selector takes its op's generic program (`generation.drawing`: no launch derived, traced or certified at
    the draw's shapes, row 11803), compiled as XLA writes it (`options.without_pass`: Rime's rewriter plans no
    kernel of a draw, which no run reads)."""
    from dew.nn.kernels import generation, options

    with generation.drawing(), options.compiled_with(options.without_pass(None, options.RIME_REWRITER_PASS)):
        yield


def _replaying(closed, structure) -> Callable:
    """A function of a draw's arguments computing its traced program `closed`, its outputs in `structure`:
    what it builds, with no model code run."""
    def run(*args):
        return jax.tree.unflatten(structure, eval_jaxpr(closed.jaxpr, closed.consts, *jax.tree.leaves(args)))
    return run


def passed_through[Tree, Built, Picked](function: Callable[[Tree, jax.Array], Built],
                                         picked: Callable[[Built], Picked]
                                         ) -> tuple[Callable[[Tree, jax.Array], Built], dict[int, int]]:
    """`function` as a trace records which leaves of `picked` of what it builds are leaves of its first
    argument as they are, by reference (`Objective.held_variables`): each such leaf's index among
    `picked`'s leaves, to the index of the argument's leaf it is, filled as it traces."""
    through: dict[int, int] = {}

    def traced(tree: Tree, key: jax.Array) -> Built:
        built = function(tree, key)
        inputs = {id(leaf): index for index, leaf in enumerate(jax.tree.leaves(tree))}
        through.update({index: inputs[id(leaf)] for index, leaf in enumerate(jax.tree.leaves(picked(built)))
                        if id(leaf) in inputs})
        return built

    return traced, through


@dataclasses.dataclass(frozen=True)
class Parts[Built, Rest, Picked]:
    """How what a draw builds splits into the rest and the part whose leaves may be held arrays passed
    through as they are (`split`), and joins again (`join`)."""

    split: Callable[[Built], tuple[Rest, Picked]]
    join: Callable[[Rest, Picked], Built]


def _whole[Built](built: Built) -> tuple[None, Built]:
    """`built` whole, its rest none."""
    return None, built


def _joined[Built](_: None, picked: Built) -> Built:
    """`picked`, a whole build."""
    return picked


WHOLE: Parts = Parts(_whole, _joined)
"""A draw whose whole tree may hold arrays passed through: an objective's init."""


type Made[Rest] = tuple[Rest, tuple[jax.Array, ...]]
"""What a draw's program returns (`drawn_rest`): its build's rest and the leaves it made."""


@dataclasses.dataclass(frozen=True)
class TracedDraw[Tree, Built, Rest]:
    """A draw's one trace (`traced_draw`): the shapes of what it builds (`abstract`), which leaves of its
    picked part are its held tree's arrays as they are (`through`, each one's index among the picked part's
    leaves to the held leaf's) and which it builds (`built`, the others), its build replayed from that trace
    (`replay`), which runs no model code, and that build less the arrays it passes through (`rest`,
    `drawn_rest`), the eager draw's one program (`program`), made the first time one runs it."""

    abstract: Built
    through: dict[int, int]
    built: tuple[int, ...]
    replay: Callable[[Tree, jax.Array], Built]
    rest: Callable[[Tree, jax.Array], Made[Rest]]

    @functools.cached_property
    def program(self) -> OuterProgram:
        """The program an eager draw runs (`drawn_once`): `rest`'s, one for the trace."""
        return owned_program(self.rest)


KEPT_DRAWS = 8
"""The traced draws a process keeps for a later call to read (`traced_draw`'s `kept`), the latest of them."""

_TRACED: collections.OrderedDict[Hashable, _facts.Held[TracedDraw]] = collections.OrderedDict()



@dataclasses.dataclass(eq=False)
class OwnedDraws:
    """The traced draws an owner keeps for itself (`traced_draw`'s `owner`: a trainer's own), its latest
    `KEPT_DRAWS`, those whose key holds a transformation given built (`owner_kept`): held by their owner
    alone, so they go with it and nothing they hold keeps it alive from another's keeping, and read by every
    owner of their keys while they live (`_OWNERS`, row 16003). Each is itself, its draws aside
    (`eq=False`)."""

    draws: collections.OrderedDict[Hashable, _facts.Held[TracedDraw]] = dataclasses.field(
        default_factory=collections.OrderedDict)


_OWNERS: weakref.WeakSet[OwnedDraws] = weakref.WeakSet()
"""Every owner's draws, weakly, which an owner missing a draw reads another's from (`traced_draw`)."""

_OWNING = threading.Lock()
"""Held while an owner's draws are registered (`_OWNERS`) and others' are read."""


PARTED = frozenset({optax.GradientTransformation, optax.GradientTransformationExtraArgs})
"""Optax's own transformation types, each a tuple of its `init` and `update` and nothing else, which a key
holds by those two functions (`Held`); a subclass's instance may state more."""


class Held:
    """An object a trace is kept by whose value states nothing and whose identity states everything it
    traces (an Optax transformation given built, `Trainer._step_key`): equal only to the same object while it
    lives, held weakly, so a key kept for a refit keeps no released trainer's objects alive. An Optax
    transformation of Optax's own two types (`PARTED`), a tuple no weak reference takes, is held by its `init`
    and `update` (`parted`), equal to one of its type over the same two functions, all it states (row 16049:
    held strongly, a given transformation's refits kept no trace and traced their ladders again); any other
    tuple strongly (`strong`), as a subclass's instance may state more than its fields (an `update` reading
    a setting of its own). Two transformations built alike key apart."""

    __slots__ = ("_hash", "_refs", "_strong", "_type")

    def __init__(self, value: Hashable | tuple[Hashable, ...]):
        self._type, self._strong, self._hash = type(value), None, id(value)
        self._refs: tuple[weakref.ref, ...] | None
        try:
            self._refs = (weakref.ref(value),)
        except TypeError:
            parts = value if isinstance(value, tuple) and self._type in PARTED else ()
            try:
                self._refs = tuple(map(weakref.ref, parts)) if parts else None
            except TypeError:
                self._refs = None
            if self._refs is None:
                self._strong = value
            else:
                self._hash = hash((self._type, *map(id, parts)))

    @property
    def strong(self) -> bool:
        """Whether the key holds its object alive: one that takes no weak reference, nor its parts."""
        return self._strong is not None

    @property
    def whole(self) -> bool:
        """Whether the key holds its object itself weakly, not alive nor by its functions (`PARTED`)."""
        return self._refs is not None and self._type not in PARTED

    def __eq__(self, other) -> bool:
        if not isinstance(other, Held) or other._type is not self._type:
            return False
        if self._refs is None or other._refs is None:
            return self._strong is not None and other._strong is self._strong
        mine, theirs = [ref() for ref in self._refs], [ref() for ref in other._refs]
        return (len(mine) == len(theirs) and all(part is not None for part in mine)
                and all(a is b for a, b in zip(mine, theirs, strict=True)))

    def __hash__(self) -> int:
        return self._hash


class Weakly[Owner]:
    """`function` bound to `owner`, held weakly, called as the bound method is: a function a JIT's argument
    tree carries (an objective's draw, `Objective.initializer`'s `Partial`, static in the tree's structure),
    which every cache keyed by that structure holds (JAX's own, process-wide; a kept start's programs,
    `dew.training.distributed.StartBuild.programs`), so it keeps no released owner alive, nor what the owner
    holds (an objective's programs and their executables). Equal, while its owner lives, to one of the same
    function over the same owner, as the bound method is; one whose owner is gone equal to none."""

    __slots__ = ("_function", "_identity", "_owner")

    def __init__(self, owner: Owner, function: Callable):
        self._owner, self._function, self._identity = weakref.ref(owner), function, id(owner)

    @property
    def owner(self) -> Owner | None:
        """The object it is bound to, None once that is gone."""
        return self._owner()

    def __call__(self, *args, **kwargs):
        return self._function(self._owner(), *args, **kwargs)

    def __eq__(self, other) -> bool:
        return (isinstance(other, Weakly) and self._function is other._function
                and (owner := self._owner()) is not None and owner is other._owner())

    def __hash__(self) -> int:
        return hash((self._identity, self._function))


class BoundDraw[Owner](Partial):
    """A function bound to its owner (`Weakly`) as one value a JIT takes, a `Partial` over its keywords (its
    children, the JIT's arguments): its structure, which every cache keyed by it holds past a fit (JAX's own;
    a kept start's programs), holds the owner weakly; the value holds it (`owner`), as the bound method did,
    and so does every value rebuilt from its structure and children (`jax.device_put`'s, `jax.tree.map`'s),
    so a caller holding any one of them alone (an initializer a factory returned and placed) calls it
    whatever else let the owner go (row 17117). A value its owner caches (in its own programs) is a cycle the
    collector frees: no table outside them holds either."""

    owner: Owner | None
    drawn: Weakly[Owner]
    """Its function, the weakly bound draw: its structure (`func`'s), typed."""

    def __new__(cls, func: Weakly[Owner], *args, **keywords):
        bound = super().__new__(cls, func, *args, **keywords)
        bound.owner, bound.drawn = func.owner, func
        return bound


def _rebuilt[Owner](func: Weakly[Owner], children: tuple) -> BoundDraw[Owner]:
    """A `BoundDraw` rebuilt from its structure (its weak `func`) and its children, its owner taken back."""
    args, keywords = children
    return BoundDraw(func, *args, **keywords)


jax.tree_util.register_pytree_node(BoundDraw, lambda bound: ((bound.args, bound.keywords), bound.drawn),
                                   _rebuilt)


def bound_draw[Owner](owner: Owner, function: Callable, **keywords) -> BoundDraw[Owner]:
    """`function` bound to `owner` as one value a JIT takes over `keywords` (`BoundDraw`)."""
    return BoundDraw(Weakly(owner, function), **keywords)


def held_traced[Tree](held: Tree) -> Tree:
    """A held tree as a trace takes it: each bank's row it holds (`StoredRow`, a placed run's of its
    objective's rows, `dew.training.execution.placed_host`) a row the trace reads where it lies (`BankRow`),
    the bank its argument whole and no row read before the trace reads it (row 19303): a check of a run's
    state reads their shapes alone (`Trainer.validate`), a draw its rows (`held_read`)."""
    return jax.tree.map(lambda leaf: BankRow(leaf.bank, leaf.index) if isinstance(leaf, StoredRow) else leaf,
                        held)


def held_untraced[Tree](traced: Tree) -> Tree:
    """`held_traced`'s tree as the held tree it took: each row a trace reads where it lies (`BankRow`) the
    bank's row it holds (`StoredRow`)."""
    return jax.tree.map(lambda leaf: StoredRow(leaf.bank, leaf.index) if bank_row(leaf) else leaf, traced,
                        is_leaf=bank_row)


def held_read[Tree](held: Tree) -> Tree:
    """`held_traced`'s tree with each row read in device memory (`fetched_row`) by the trace reading it."""
    return jax.tree.map(lambda leaf: fetched_row(leaf) if bank_row(leaf) else leaf, held, is_leaf=bank_row)


def _held_in(key: Hashable | None) -> Iterator[Held]:
    """Each object `key` is kept by (`Held`), within its tuples."""
    if isinstance(key, Held):
        yield key
    elif isinstance(key, tuple):
        for part in key:
            yield from _held_in(part)


def owning(key: Hashable | None) -> bool:
    """Whether `key` holds an object strongly (`Held.strong`: one no weak reference takes, nor its parts, a
    tuple not of Optax's own transformation types among them), which a step kept past its release
    (`dew.training._candidates`) under it would keep alive past its trainer: a step so keyed leaves no
    trace (row 16003)."""
    return any(held.strong for held in _held_in(key))


def owner_kept(key: Hashable | None) -> bool:
    """Whether a draw keyed by `key` is kept by its owner (`OwnedDraws`): its key holds a transformation
    given built (no `Held.whole`), whose `init` may close over a device array its trace captures as a
    constant, which a draw kept for every trainer of its key (`_TRACED`) would keep alive past them (row
    16003)."""
    return not all(held.whole for held in _held_in(key))


def held_signature[Tree](tree: Tree) -> Hashable:
    """What a kept trace over `tree` is keyed by: its structure node by node (`dew._stated.tree_shape`), an
    empty collection and a None among its nodes, each node's data as plain data (`_plainly`), and its leaves'
    abstract signatures (`abstract_signature`). Two trees of leaves alike under other keys (row 8989), or
    apart only by an empty collection (row 9548: `{**variables, "batch_stats": {}}` replayed without it),
    are two keys; a node's data that is no plain value (`Partial`'s bound function) by its kind alone, so
    a trace held past its trainer keeps none of what its nodes bind alive."""
    shape = tree_shape(jax.tree.structure(tree), "a kept draw's held tree", _plainly)
    return json.dumps(shape, sort_keys=True), abstract_signature(jax.tree.leaves(tree))


def _plainly(value: Hashable | list[Hashable], *, at: str) -> JSON:
    """A node's kind or data as a kept draw's key states it (`held_signature`): a class by its path, an enum
    member by its class's path and its name, a number, a string, a truth value or None as itself, a sequence
    (a mapping's keys) item by item; anything else by its kind's path alone."""
    del at
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, enum.Enum):
        return [_plainly(type(value), at=""), value.name]
    if isinstance(value, list | tuple):
        return [_plainly(part, at="") for part in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return _plainly(type(value), at="")


def traced_draw[Tree, Built, Rest, Picked](function: Callable[[Tree, jax.Array], Built], held: Tree,
                                           key: jax.Array, parts: Parts[Built, Rest, Picked],
                                           kept: Hashable | None = None, owner: OwnedDraws | None = None,
                                           ) -> TracedDraw[Tree, Built, Rest]:
    """`function(held, key)` traced once (`TracedDraw`): the one trace a fresh state's start reads
    (`dew.training.distributed.start_build`, `placed_start`) and an eager draw runs (`drawn_once`), as a
    large decoder's init traced twice cost tens of seconds before its first step. Where `kept` states
    what it traces from beside its arguments, the trace its equal made under the same context
    (`held_context`) over arguments of the same paths and shapes in this process is read
    (`dew._cache.holding`, `held_signature`): a trainer's refit traces its start once (PF03). A trace whose
    key holds a transformation given built (`owner_kept`) is kept in its `owner`'s draws, where one is
    given, and read from another owner's that keeps it while it lives, through the same bounded keeping, the
    facts its making read read again (row 16003): kept for every caller, what its trace captured would
    outlive them."""
    def made() -> TracedDraw[Tree, Built, Rest]:

        traced, through = passed_through(function, lambda built: parts.split(built)[1])
        # The launches its trace reaches certified aside and settled as it ends (`refusals.certifying_aside`):
        # certified in turn they took a start's tracing thread before its step's lowering (row 5324); a
        # launch the settling refused leaves the start's lowering to step past it.
        # A fresh draw's (`fresh_draw`): its forward's values reach none of the variables.
        with refusals.certifying_aside(), fresh_draw():
            trace = owned_program(traced).trace(held, key)
        abstract = trace.out_info
        leaves = jax.tree.structure(parts.split(abstract)[1]).num_leaves
        built = tuple(index for index in range(leaves) if index not in through)
        replay = _replaying(trace.jaxpr, jax.tree.structure(abstract))
        return TracedDraw(abstract, through, built, replay, drawn_rest(replay, parts, built))

    if kept is None:
        return made()
    signature = (kept, held_context(), held_signature((held, key)))
    if owner is None or not owner_kept(kept):
        return holding(_TRACED, signature, made, KEPT_DRAWS)
    with _OWNING:
        _OWNERS.add(owner)
        shared = None if signature in owner.draws else next(
            (found for other in _OWNERS if (found := other.draws.get(signature)) is not None), None)
    if shared is None or not still(shared[1]):
        return holding(owner.draws, signature, made, KEPT_DRAWS)

    def taken() -> TracedDraw[Tree, Built, Rest]:
        # Another owner's draw of its key (row 8985), the facts its making read read again for this one's.
        replay(shared[1])
        return shared[0]

    return holding(owner.draws, signature, taken, KEPT_DRAWS)


def drawn_rest[Tree, Built, Rest, Picked](function: Callable[[Tree, jax.Array], Built],
                                          parts: Parts[Built, Rest, Picked], built: Sequence[int]
                                          ) -> Callable[[Tree, jax.Array], Made[Rest]]:
    """`function`'s build less the held arrays it passes through: its rest and its picked part's leaves at
    `built`, by their index among that part's leaves, what a draw's program makes (`drawn_once`,
    `dew.training.distributed.start_build`)."""
    def rest(tree: Tree, draw: jax.Array) -> Made[Rest]:
        other, picked = parts.split(function(tree, draw))
        leaves = jax.tree.leaves(picked)
        return other, tuple(leaves[index] for index in built)

    return rest


def reassembled[Built, Rest, Picked](parts: Parts[Built, Rest, Picked], other: Rest,
                                     made: Sequence[jax.Array], built: Sequence[int],
                                     unflatten: Callable[[list[jax.Array]], Picked], leaves: int,
                                     held_at: Callable[[int], jax.Array]) -> Built:
    """What a draw builds, from its program's rest and the leaves it made (`made`, at `built`), the picked
    part's other leaves the held arrays it passes through (`held_at`, by their index among its `leaves`),
    the picked part made of them by `unflatten` (its tree structure's)."""
    drawn = dict(zip(built, made, strict=True))
    return parts.join(other, unflatten([drawn[index] if index in drawn else held_at(index)
                                        for index in range(leaves)]))


def drawn_once[Tree, Built, Rest, Picked](function: Callable[[Tree, jax.Array], Built], held: Tree,
                                          key: jax.Array, parts: Parts[Built, Rest, Picked], *,
                                          kept: Hashable | None = None, owner: OwnedDraws | None = None,
                                          ) -> Built:
    """`function(held, key)` for a caller outside any trace, by one program, its draws rolled (`drawing`),
    where run eagerly each operation of a model's draw compiled alone (tens to hundreds a model, row 8682):
    its trace (`traced_draw`, kept by `kept`, in `owner`'s draws where its key owns them) replayed, the held
    arrays it passes through those arrays themselves, no output of the program (`drawn_rest`, `reassembled`),
    its program kept with its trace so a second call compiles nothing (row 8731). A draw whose every leaf is a
    held array passed through, and whose rest holds none, runs no program: it builds nothing (row 9069). The
    eager draw of an objective's init (`Objective.init`, its whole tree `WHOLE`) and a trainer's fresh state
    (`Trainer.initial_state`)."""
    draw = traced_draw(function, held, key, parts, kept, owner)
    rest, picked = parts.split(draw.abstract)
    structure, nothing = jax.tree.structure(picked), not jax.tree.leaves(rest)
    if draw.built or not nothing:
        with drawing():
            other, made = draw.program(held, key)
    else:
        other, made = jax.tree.structure(rest).unflatten([]), ()
    given = jax.tree.leaves(held)
    return reassembled(parts, other, made, draw.built, structure.unflatten, structure.num_leaves,
                       lambda index: given[draw.through[index]])
