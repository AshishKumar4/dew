"""Cross-pass messages: a looped decoder's passes coupled through the block summaries the pass before left.

Under `Loop.messages` every pass enters the looped block at the prelude's output, and the block's layers
are cut into blocks of `block_size` (the last shorter where they do not divide). Each pass leaves each
block's residual summary (`CausalTransformer.residual_summary`) in a bank `[B, S, blocks, D]`, and every
sublayer input of a later pass merges that bank in before its norm or projection (`CrossPassMerge`), one
merge per input site: each of its mixer's (`dew.nn.protocols.InputSites`) and its feed-forward's. The
first pass reads no bank, so it is the decoder's own forward; its gates drawn at zero, every later pass
is the first again, and a pretrained decoder gains passes without changing what it computes. A merge
(Inkling 2 Mini's cross-pass controller, generalized past its standard residual):

    m      = rms_normed(depth_attention(bank))                    # the passes' message, unit RMS
    σ      = sqrt(mean(u²) + eps),  û = u / σ                     # the sublayer input u, at unit RMS
    h      = û W_u + m W_m                                        # a rank-r controller state
    forget = tanh(h W_f),  gain = tanh(h W_g),  add = tanh(h W_a)
    out    = (1 - forget) u + σ (gain m + add)

its products in the sublayer's compute dtype under the run's precision (`dew.nn.precision.computed_dot`),
its statistics, gates and mix in at least fp32, cast back to `u`'s dtype; `additive` drops `add`, and
without `scale_by_input_rms` the message joins at unit scale rather than at the input's.

A deep loop's passes may also read a memory of every pass before the last (`CrossPass.memory_lanes`: one
more slot of the bank), condition each controller on a continuous pass clock (`CrossPass.read_at`: `h`
gains its time's row), and read each pass's output once more as it leaves the block (`CrossPass.core_read`);
each drawn so a later pass is still the first (`message_pass`).

A server packs each layer's merges once for the weights it serves (`served_merge_tables`), as vLLM's stacked
controllers are: a layer then reads its bank once for every sublayer input it merges it into
(`served_messages`), and its mixer's sites run their controllers as one batched product down and one up.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from .. import _cache
from .._records import ADDED
from .attention_residuals import DepthAttention, depth_query, depth_read
from .dense import watched_or_owned
from .derivatives import Realization, Statement, bind
from .flops import projection_flops
from .norms import residual_rmsnorm
from .pass_rules import (
    CORE_READ,
    MEMORY,
    CrossPassMemory,
    MemoryBank,
    TimeReads,
    bank_point,
    halving_time,
    knot_weights,
)
from .precision import at_least_fp32, computed_dot, computed_einsum
from .sharding import declared

MERGE_PREFIX = "cross_pass_"
"""The name of a block's merges, each `MERGE_PREFIX` and its site (`DecoderBlock.cross_pass`)."""

MLP_MERGE = f"{MERGE_PREFIX}mlp"
"""The name of a block's feed-forward's merge, whose input is formed once its mixer has written."""

SERVED_MERGES = "served_merges"
"""The collection a served decoder's packed merges lie in (`served_merge_tables`): tables of the served
weights alone, derived once a snapshot, which no checkpoint holds."""

MESSAGES_UNWRITTEN = ("the source's format holds no cross-pass messages, which this decoder has trained; a "
                      "run's checkpoint or release keeps them")
"""Why a decoder holding merges is written in no family's layout (`Pretrained.export`)."""


@dataclasses.dataclass(frozen=True)
class CrossPass:
    """How a looped block's passes pass messages (`Loop.messages`, the module doc): the layers a bank
    summary closes (`block_size`), the controller's rank, whether the message adds a term of its own
    (`additive`), whether the depth mixture sums the summaries at unit RMS (`normalize_values`), whether
    the message joins at the input's RMS (`scale_by_input_rms`), whether the message the gain scales is
    the depth mixture at unit RMS or as it is (`normalize_message`: the controller reads it at unit RMS
    either way; Inkling 2's merge scales it as it is, modeling_inkling2_loop.py:79-96), and the merge's
    norm epsilon (None: the decoder's `norm_eps`)."""

    block_size: int = 4
    rank: int = 64
    additive: bool = True
    normalize_values: bool = True
    scale_by_input_rms: bool = True
    norm_eps: float | None = None
    normalize_message: bool = True
    """Whether the message the gain scales is the depth mixture at unit RMS (the class docstring); it,
    `scaled` and `gained` follow the fields before them, which a positional spelling fills (row 13136)."""
    scaled: bool = False
    """Each message score over the root of the width (Inkling 2's, `AttentionResiduals.scaled`)."""
    gained: bool = True
    """Whether each site's message query holds a gain (`AttentionResiduals.gained`; Inkling 2's none)."""
    memory_lanes: int = dataclasses.field(default=0, repr=False, metadata={ADDED: True})
    """Lanes of a memory of every pass before the last (`pass_rules.CrossPassMemory`, the loop's
    `loop_memory`): from zero, each later pass moves each lane toward the output summary of the pass before
    at its learned rate, at its own clock, and reads them into one more slot of the bank after the blocks'
    summaries; zero for none."""
    read_at: TimeReads | None = dataclasses.field(default=None, repr=False, metadata={ADDED: True})
    """The passes' clock (`clock`): a pass's time τ, 0 at its first two and `1 - 2^-(p - 1)` at pass p after
    them, toward 1 whatever the count (`pass_rules.halving_time`), weighed over `knots`
    (`knot_weights`), which each controller's state reads by a row of its own (`CrossPassMerge.clock`, drawn
    at zero) and the memory's rates and the core read by; None, one row every pass reads."""
    core_read: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether each pass's output departs, as it leaves the block, toward the block's input and its blocks'
    summaries by one read of the loop's (`loop_core_read`, an anchored `DepthAttention`), zero at its draw."""

    def __post_init__(self):
        if self.block_size < 1 or self.rank < 1:
            raise ValueError(f"cross-pass messages summarize blocks of at least one layer through a "
                             f"controller of rank at least 1, got block_size={self.block_size}, "
                             f"rank={self.rank}")
        if type(self.memory_lanes) is not int or self.memory_lanes < 0:
            raise ValueError(f"memory_lanes counts lanes, a nonnegative integer, got {self.memory_lanes!r}")
        if self.read_at is not None and (not isinstance(self.read_at, TimeReads) or self.read_at.anchor_shift
                                         or self.read_at.shortcut):
            raise ValueError("a message clock weighs its knots alone (TimeReads(knots)): an anchor shift and "
                             "a shortcut are residual reads' own")
        if not isinstance(self.core_read, bool):
            raise TypeError("core_read must be a boolean")

    @property
    def clock_rows(self) -> tuple[int, ...]:
        """The knots of its clock (`read_at`) some pass of a loop of any count weighs (`reached_knots`), in
        order: the rows every table the clock weighs holds, the merges', the core read's and the memory's
        (row 17181: they held a row a knot, some no count reaches); one where it holds no clock."""
        return (0,) if self.read_at is None else reached_knots(self.read_at.knots)

    @property
    def rows(self) -> int:
        """The rows a pass's clock weighs (`clock`, `clock_rows`)."""
        return len(self.clock_rows)

    def clock(self, step) -> jax.Array:
        """Pass `step`'s (0 the first, static or traced) weights over the clock's rows `[rows]`: its knots'
        weights (`knot_weights`) at those some count reaches (`clock_rows`), every other zero whatever the
        count."""
        if self.read_at is None:
            return jnp.ones((1,), jnp.float32)
        weights = knot_weights(halving_time(jnp.maximum(jnp.asarray(step), 1)), self.read_at.knots)
        held = self.clock_rows
        return weights if len(held) == self.read_at.knots else weights[..., np.asarray(held)]

    @property
    def memory_mixed(self) -> tuple[int, ...]:
        """The clock's rows (`clock_rows`' places) a later pass of a loop of any count updates its memory at
        with lanes a pass moved (`CrossPassMemory.mixed`): those a pass from the second later one on weighs,
        the first later pass's update reading the zero lanes the first pass leaves (row 17116), so a decoder
        drawn at one count holds every table another count trains."""
        if self.read_at is None:
            return (0,)
        held = self.clock_rows
        return tuple(held.index(knot) for knot in reached_knots(self.read_at.knots, first=2))

    def merge_flops(self, lengths, width: int, blocks: int, *, trained: bool = False) -> float:
        """One merge's work (`CrossPassMerge`) over `lengths` tokens of `width` and `blocks` summaries: its
        depth mixture's (its learned score's alone where `trained` counts learned matrices' work) and its
        controller's five projections (four with no added term) through rank `rank`."""
        depth = DepthAttention(width, parent=None)
        mixed = (depth.depth_parameter_flops if trained else depth.depth_flops)(lengths, blocks)
        projections = 4 + int(self.additive)
        return mixed + projections * projection_flops(lengths, width, self.rank)

    def blocks(self, first: int, end: int) -> tuple[tuple[int, int], ...]:
        """The blocks layers [first, end) cut into, each `[start, stop)`, the last shorter where
        `block_size` does not divide them."""
        return tuple((start, min(start + self.block_size, end))
                     for start in range(first, end, self.block_size))

    def slots(self, first: int, end: int) -> int:
        """The summaries a later pass's bank holds: a block's each (`blocks`), and the memory's read."""
        return len(self.blocks(first, end)) + bool(self.memory_lanes)


def reached_knots(knots: int, *, first: int = 0) -> tuple[int, ...]:
    """The knots of a message clock over `knots` (`CrossPass.clock`) some pass of a loop of any count weighs
    from pass `first` on (0 the first), in order: found on the host, each pass's time on the knots' grid by
    the clock's float32 product (`knot_weights`), the knots around it (one where it lands on one), until its
    time rounds to the last knot; no array program runs where a module sets up (an abstract or compile-only
    trace's alike). Every knot of three; of five, all but the second, which the halving walk's jump from 0 to
    1/2 passes over."""
    spacing, step, time = np.float32(knots - 1), first, np.float32(0)
    rows: set[int] = set()
    while time < 1:
        time = np.float32(halving_time(max(step, 1)))
        place = float(time * spacing)
        rows.update((math.floor(place), math.ceil(place)))
        step += 1
    return tuple(sorted(rows))


_ROWED = re.compile(r"(query|identity_query|update_rate|pre_bias|update_mix)_(\d+)(_\d+)?")
"""A table a row of the clock's names: a core read's queries (`DepthAttention`'s `anchored` rows) and a
memory's rates, reads and mixers (`CrossPassMemory`), each `<name>_<row>`, a mixer's lane after it."""


def legacy_clock_rows(names: Mapping[str, tuple[int, ...]], stored: Mapping[str, tuple[int, ...]]
                      ) -> tuple[dict[str, str], dict[str, tuple[int, ...]], frozenset[str]]:
    """How a step holding `stored` (each leaf's shape) wrote a module's clock tables among its leaves `names`
    (each its shape: a merge's clock, a core read's queries and biases, a memory's rates, reads and mixers,
    or an optimizer moment's mirror of them) with a row a knot, some no count of passes reaches
    (`reached_knots`; row 17181): each query a row names by the name the step holds it under (its knot's),
    each table stacked over the rows (a merge's `clock`, a core read's `bias`) by the step's rows it keeps,
    and the stored tables of a memory, which its knots name (`CrossPassMemory.knots`), of a knot it holds
    none of, left out; none where the step holds the module's own rows."""
    def rowed(held, *families: str) -> list[re.Match]:
        return [found for name in held if (found := _ROWED.fullmatch(name)) and found[1] in families]

    renames: dict[str, str] = {}
    kept: dict[str, tuple[int, ...]] = {}
    own = sum(found[3] is None for found in rowed(names, "query"))
    written = sum(found[3] is None for found in rowed(stored, "query"))
    if own and written > own and len(reached_knots(written)) == own:
        held = reached_knots(written)
        renames = {found[0]: f"{found[1]}_{held[int(found[2])]}{found[3] or ''}"
                   for found in rowed(names, "query", "identity_query") if int(found[2]) < own}
        kept = {name: held for name, shape in names.items() if name not in renames and shape
                and shape[0] == own and stored.get(name, (0,))[:1] == (written,)}
    clock, rows = names.get("clock"), stored.get("clock")
    if clock and rows and rows[0] > clock[0] and len(reached_knots(rows[0])) == clock[0]:
        kept["clock"] = reached_knots(rows[0])
    knots = {int(found[2]) for found in rowed(names, "update_rate")}
    extra = {int(found[2]) for found in rowed(stored, "update_rate")} - knots
    dropped = frozenset(found[0] for found in rowed(stored, "update_rate", "pre_bias", "update_mix")
                        if knots and extra and int(found[2]) not in knots)
    return {name: held for name, held in renames.items() if name != held}, kept, dropped


def holds_every_knot(names: Mapping[str, tuple[int, ...]]) -> bool:
    """Whether a module's leaves `names` (each its shape) hold a merge's clock of a row a knot, some no count
    reaches (`legacy_clock_rows`): the cheap check of a step's tree before a reader derives its rows."""
    clock = names.get("clock")
    return bool(clock) and len(reached_knots(clock[0])) < clock[0]


_CLOCK: contextvars.ContextVar[jax.Array | None] = _cache.traced_ambient(
    contextvars.ContextVar("dew_message_clock", default=None))
"""The open later pass's clock weights (`clocked`), None outside one: a traced value its merges read, which a
reverse applying a layer again binds again, and no kernel's price reads (`_cache.traced_ambient`)."""


@contextlib.contextmanager
def clocked(weights: jax.Array | None) -> Iterator[None]:
    """Within the block, a loop's later pass's clock `weights` (`CrossPass.clock`), which its merges'
    controllers read (`merged_sites`); None, a pass that reads none."""
    with _cache.ambient_at(_CLOCK, weights):
        yield


def message_modules(model, features: int, norm_eps: float) -> None:
    """Declare a loop's own message modules in the decoder's scope: its memory (`loop_memory`,
    `CrossPass.memory_lanes`) and its core read (`loop_core_read`, `CrossPass.core_read`), whose stream is
    the last block's summary, a weight of one on it and none on the block's input or the blocks before."""
    spec, loop = model.loop.messages, model.loop
    blocks = len(spec.blocks(*loop.span(model.num_layers)))
    if spec.core_read:
        model.loop_core_read = DepthAttention(
            emb_features=features, norm_eps=norm_eps, sources=blocks + 1, rows=spec.rows,
            anchored=(*(0.0,) * blocks, 1.0), scaled=True, name=CORE_READ)
    if spec.memory_lanes:
        model.loop_memory = CrossPassMemory(spec.rows, spec.rows, spec.memory_lanes, features, norm_eps,
                                            mixed=spec.memory_mixed, knots=spec.clock_rows,
                                            name=MEMORY)


def message_pass(module, x, bank, span: tuple[int, int], stack: Callable
                 ) -> tuple[jax.Array, jax.Array | MemoryBank]:
    """One pass of a loop passing messages over its block `span` from its input `x`, the block a message
    block at a time (`CrossPass.blocks`, `stack(x, block, read)`), every layer reading the bank the pass
    before left (None in a first pass; under `memory_lanes` its summaries and the memory's read, one slot
    more), each block's residual summary (`residual_summary`) banked on axis 2 `[B, S, blocks, D]`; the
    memory moved toward the summary the pass before left pending at this pass's clock (`clock`, a first
    pass's at its first row) before the pass reads it. Its output read once more as it leaves the block
    (`core_read`). Its output, and the bank it leaves: the summaries, a `MemoryBank` of them, the lanes
    and its output's summary pending under `memory_lanes` (a first pass's lanes at zero)."""
    spec = module.loop.messages
    at = _cache.read_ambient(_CLOCK)
    at = spec.clock(0) if at is None else at
    read, lanes = bank, None
    if isinstance(bank, MemoryBank):
        # The update the pass before wrote, at this pass's clock: none is computed that no pass reads.
        assert bank.pending is not None
        lanes = module.loop_memory.update(bank.lanes, bank.pending[0], at)
        held = module.loop_memory.read(lanes, at)
        point = bank_point(bank)
        read = jnp.concatenate([point, held.astype(point.dtype)[:, :, None]], axis=2)
    summaries, entered = [], x
    for block in spec.blocks(*span):
        x = stack(x, block, read)
        summaries.append(module.residual_summary(x))
    point = jnp.stack(summaries, axis=2)
    if spec.core_read:
        sources = (module.residual_summary(entered), *summaries)
        x = module.residual_moved(x, module.loop_core_read(sources, at))
    if not spec.memory_lanes:
        return x, point
    pending = summaries[-1][None]
    if lanes is None:
        lanes = jnp.broadcast_to(jnp.zeros_like(pending), (spec.memory_lanes, *pending.shape[1:]))
        if module.is_initializing():
            # Its memory's parameters drawn whatever count of passes a model is first drawn at.
            module.loop_memory.read(lanes, at)
    return x, MemoryBank(point, lanes, pending)


class CrossPassMerge(nn.Module):
    """One input site's merge of the bank the pass before left into its sublayer input (the module doc).
    Its parameters are declared in `setup`, so the tree holds them whether or not a pass reads a bank:
    a decoder initialized at one pass resumes at more."""

    spec: CrossPass
    emb_features: int
    norm_eps: float

    def setup(self):
        width, rank = self.emb_features, self.spec.rank
        self.depth = DepthAttention(width, norm_eps=self.norm_eps,
                                    normalize_values=self.spec.normalize_values, scaled=self.spec.scaled,
                                    gained=self.spec.gained, name='depth')
        down = declared(nn.initializers.normal(1 / math.sqrt(2 * width)), ('embed', None))
        up = declared(nn.initializers.zeros, (None, 'embed'))
        self.input_down = self.param('input_down', down, (width, rank), jnp.float32)
        self.message_down = self.param('message_down', down, (width, rank), jnp.float32)
        self.forget = self.param('forget', up, (rank, width), jnp.float32)
        self.gain = self.param('gain', up, (rank, width), jnp.float32)
        if self.spec.additive:
            self.added = self.param('added', up, (rank, width), jnp.float32)
        if self.spec.read_at is not None:
            # A row of the controller's state a knot of the passes' clock (`CrossPass.read_at`).
            self.clock = self.param('clock', declared(nn.initializers.zeros, (None, None)),
                                    (self.spec.rows, rank), jnp.float32)

    def timing(self) -> jax.Array | None:
        """The clock's rows the controller's state reads (`CrossPass.read_at`), None where it reads none."""
        return self.clock if self.spec.read_at is not None else None

    def declare(self) -> tuple[jax.Array, jax.Array]:
        """The merge's parameters declared where no pass reads a bank: its depth mixture's scale and its
        input's down projection, whose reading runs both `setup`s."""
        return self.depth.scale, self.input_down

    def controller(self) -> tuple[jax.Array, ...]:
        """The controller's projections: input and message down, gain, forget, and an additive's added."""
        return (self.input_down, self.message_down, self.gain, self.forget,
                *((self.added,) if self.spec.additive else ()))

    def __call__(self, read: jax.Array, bank: jax.Array, messages: ServedMessages | None = None) -> jax.Array:
        """`read` `[B, S, D]` with `bank` `[B, S, blocks, D]` merged in, in `read`'s dtype: as it is where a
        quantization may own it (a rule over its depth mixture's path among them) or a caller watches it or
        its depth mixture, each product in the merge's own scope, else as a block's sites read their bank
        together (`merged_sites`), from the block's `messages` where a server reads them."""
        if watched_or_owned(self) or watched_or_owned(self.depth):
            # The bank in the read's dtype, as the sites read it together.
            return _merged(read, self.depth(bank.astype(read.dtype)), self.controller(), self.spec,
                           self.norm_eps, _timed(_cache.read_ambient(_CLOCK), self.timing()))
        return merged_sites((self,), read, bank, messages)[0]


def served_merge_tables(params: Mapping) -> dict:
    """`{SERVED_MERGES: ...}` of `params`' merges, each layer's packed under the names of its own modules, the
    leading axes of a stacked layer kept: the sites that merge the bank into one sublayer's input
    (`_merge_groups`) hold, under the first's name, `down` `[sites, 2D, r]`, each site's input and message
    down projections, and `up` `[sites, r, n * D]`, its gain, forget and (additive) added ones, both as
    stored: a merge multiplies in its read's dtype, a wide residual's in fp32 whatever the decoder computes
    in, and casts them there as it casts its own (`_merged_served`, `_merged`); and under the layer's first
    name `queries` `[D, sites]`, every site's depth query, in at least fp32 as a merge forms its
    own (`merged_sites`). Empty where `params` holds no merge."""
    def joined(sites: Sequence[Mapping], names: Sequence[str], axis: int) -> jax.Array:
        return jnp.stack([jnp.concatenate([site[name] for name in names], axis=axis) for site in sites],
                         axis=-3)

    def packed(node: Mapping) -> dict:
        found = {name: child for name, value in node.items() if isinstance(value, Mapping)
                 and not name.startswith(MERGE_PREFIX) and (child := packed(value))}
        if not (groups := _merge_groups(name for name in node if name.startswith(MERGE_PREFIX))):
            return found
        for names in groups:
            sites = [node[name] for name in names]
            ups = [name for name in ("gain", "forget", "added") if name in sites[0]]
            found[names[0]] = {"down": joined(sites, ("input_down", "message_down"), -2),
                               "up": joined(sites, ups, -1)}
        depths = [node[name]["depth"] for names in groups for name in names]
        wide = at_least_fp32(depths[0]["kernel"].dtype)
        found[groups[0][0]]["queries"] = jnp.stack(
            [depth_query(depth["kernel"], depth.get("scale"), wide) for depth in depths], axis=-1)
        return found

    tables = packed(params)
    return {SERVED_MERGES: tables} if tables else {}


def _merge_groups(names: Iterable[str]) -> list[tuple[str, ...]]:
    """A layer's merges by the sublayer whose input each reads, its mixer's sites, then its feed-forward's,
    each group in name order: the order its tables hold them in (`served_merge_tables`)."""
    names = sorted(names)
    groups = (tuple(name for name in names if name != MLP_MERGE),
              tuple(name for name in names if name == MLP_MERGE))
    return [group for group in groups if group]


def _by_name(merges: Sequence[CrossPassMerge]) -> dict[str, CrossPassMerge]:
    """`merges` by the name its block gives each (`DecoderBlock.cross_pass`)."""
    return {merge.name: merge for merge in merges if merge.name is not None}


class ServedMessages(NamedTuple):
    """What a layer's merges read of the bank, one read for them all (`served_messages`): each merge's name,
    and its depth mixture `[B, S, sites, D]`."""

    names: tuple[str, ...]
    mixed: jax.Array


def served_messages(merges: Sequence[CrossPassMerge], bank: jax.Array, dtype) -> ServedMessages | None:
    """What all of a layer's `merges` read of `bank` `[B, S, blocks, D]` in `dtype`, where the call holds
    their packed tables (`served_merge_tables`); None where it holds none, or a quantization may own one or a
    caller watches it, whose calls run through its module (`merged_sites`)."""
    named = _by_name(merges)
    names = tuple(name for group in _merge_groups(named) for name in group)
    first = named[names[0]]
    if not first.has_variable(SERVED_MERGES, "queries") or any(
            watched_or_owned(merge) or watched_or_owned(merge.depth) for merge in merges):
        return None
    return ServedMessages(names, depth_read(
        bank.astype(dtype), first.get_variable(SERVED_MERGES, "queries"), norm_eps=first.norm_eps,
        normalize_values=first.spec.normalize_values, scaled=first.spec.scaled))


def _merged_served(merges: Sequence[CrossPassMerge], reads: tuple[jax.Array, ...], shared: bool,
                   messages: ServedMessages) -> tuple[jax.Array, ...]:
    """`merged_sites` of one sublayer's `merges` from their packed tables and the layer's `messages`: every
    site's input and message joined, one batched product down and one up over the sites, as vLLM's stacked
    controllers run them; an input all of them read (`shared`) normalized once."""
    named = _by_name(merges)
    names, read_by = _merge_groups(named)[0], dict(zip(named, reads, strict=True))
    first, spec, compute = named[names[0]], merges[0].spec, reads[0].dtype
    wide = at_least_fp32(compute)
    raw = jnp.stack([messages.mixed[:, :, messages.names.index(name)] for name in names]).astype(wide)
    u = (reads[0][None] if shared else jnp.stack([read_by[name] for name in names])).astype(wide)
    at = _cache.read_ambient(_CLOCK) if spec.read_at is not None else None
    clocks = _timed(at, None if at is None else jnp.stack([named[name].clock for name in names]))
    timed = None if clocks is None else clocks[:, None, None]
    merged = _controlled(u, raw, first.get_variable(SERVED_MERGES, "down"),
                         first.get_variable(SERVED_MERGES, "up"), timed, spec, first.norm_eps, compute)
    return tuple(merged[names.index(name)] for name in named)


def merged_sites(merges: Sequence[CrossPassMerge], read: jax.Array | tuple[jax.Array, ...], bank: jax.Array,
                 messages: ServedMessages | None = None) -> tuple[jax.Array, ...]:
    """Each of `merges`' merge of `bank` `[B, S, blocks, D]` into `read` `[B, S, D]` (a block's input sites
    of one sublayer input, `DecoderBlock`'s), or into each site's own of `read` given one a site (a layer
    reading its depth a site at a time, `DecoderBlock.depth_sites`), in the reads' dtype: the bank read and
    normalized once for them all and every site's depth query scored in one product (`depth_read`, row
    12923), each site's controller its own (`_merged`); or, where a server's call read the bank for the
    whole layer (`messages`, `served_messages`), the sites' controllers one batched product each way
    (`_merged_served`). Each merge's parameters are its own as `CrossPassMerge` declares them, so a saved
    decoder loads as it is."""
    spec, eps = merges[0].spec, merges[0].norm_eps
    if any(merge.spec != spec or merge.norm_eps != eps for merge in merges):
        raise ValueError("merges read one bank together only under one message spec and norm epsilon")
    reads = read if isinstance(read, tuple) else (read,) * len(merges)
    if len(reads) != len(merges):
        raise ValueError(f"{len(reads)} reads for {len(merges)} sites' merges")
    if messages is not None:
        return _merged_served(merges, reads, not isinstance(read, tuple), messages)
    if any(watched_or_owned(merge) or watched_or_owned(merge.depth) for merge in merges):
        # A merge a quantization may own or a caller watches runs through its module, each apart: its call
        # captured, intercepted and quantized as any module's (`CrossPassMerge.__call__`).
        return tuple(merge(each, bank) for each, merge in zip(reads, merges, strict=True))

    # The read's and the bank's cotangents leave only with the merges' parameters' gradients formed, their
    # states recomputed from their operands in the reverse mode (a launch of its meaning, `bind`): XLA
    # otherwise puts the controllers' low-rank products' and the depth queries' gradients off to the step's
    # end, holding those states live across layers and an exit-gated loop's unrolled passes (row 11713).
    # Each controller's state reads the pass's clock where the loop holds one (`CrossPass.read_at`), an
    # operand before the parameters: a launch's last operand is its parameters' tree, which its reverse reads
    # once their cotangent has arrived and forms the gradients of (`derivatives._launched`).
    def merged(reads, bank, at, parameters):
        wide = at_least_fp32(reads[0].dtype)
        queries = jnp.stack([depth_query(kernel, scale, wide) for scale, kernel, *_ in parameters], axis=1)
        mixed = depth_read(bank.astype(reads[0].dtype), queries, norm_eps=eps,
                           normalize_values=spec.normalize_values, scaled=spec.scaled)
        return tuple(_merged(each, mixed[:, :, site], controller, spec, eps, _timed(at, clock))
                     for site, (each, (_, _, clock, *controller))
                     in enumerate(zip(reads, parameters, strict=True)))
    parameters = tuple((merge.depth.scale, merge.depth.kernel, merge.timing(), *merge.controller())
                       for merge in merges)
    at = _cache.read_ambient(_CLOCK) if spec.read_at is not None else None
    return bind(Statement("test_a_bound_launch_holds_every_order", meaning=merged),
                Realization(merged, launch=True))(reads, bank, at, parameters)


def _timed(at: jax.Array | None, clock: jax.Array | None) -> jax.Array | None:
    """The controller state's row of the pass's clock weights `at` (`[rows]`) over `clock` `[rows, rank]` (a
    server's packed sites' `[sites, rows, rank]`, each its own), None where either is."""
    return None if at is None or clock is None else jnp.einsum('r,...rk->...k', at, clock)


def _gated(u: jax.Array, sigma: jax.Array, raw: jax.Array, message: jax.Array, gates: jax.Array,
           spec: CrossPass, compute) -> jax.Array:
    """The merge's mix of its input `u` and `message` by its joined `gates` (gain, forget, an additive's
    added), in `compute`."""
    gain, forget, *added = jnp.split(gates, 2 + spec.additive, axis=-1)
    sent = gain * (message if spec.normalize_message else raw) + (added[0] if added else 0)
    kept = (1 - forget) * u
    return (kept + (sigma * sent if spec.scale_by_input_rms else sent)).astype(compute)


def _merged(read: jax.Array, mixed: jax.Array, controller, spec: CrossPass, eps: float,
            timed: jax.Array | None = None) -> jax.Array:
    """`CrossPassMerge`'s merge of `read` `[B, S, D]` with the bank's depth mixture `mixed` `[B, S, D]` by
    its `controller` (input and message down projections, gain, forget, and an additive's added), its state
    beside the pass clock's row `timed` `[rank]` where the loop holds a clock (`_timed`), in `read`'s dtype
    (`_controlled`): its two down projections one product over the joined input and message, its up
    projections one product over their joined kernels (row 12922)."""
    input_down, message_down, *ups = controller
    wide = at_least_fp32(read.dtype)
    return _controlled(read.astype(wide), mixed.astype(wide),
                       jnp.concatenate([input_down, message_down], axis=0), jnp.concatenate(ups, axis=1),
                       timed, spec, eps, read.dtype)


def _controlled(u: jax.Array, raw: jax.Array, down: jax.Array, up: jax.Array, timed: jax.Array | None,
                spec: CrossPass, eps: float, compute) -> jax.Array:
    """The merges' controllers of their inputs `u` and their bank's depth mixtures `raw` (each in at least
    fp32), in `compute`: one site's (`_merged`: `[B, S, D]`, its joined kernels `down` `[2D, r]` and `up`
    `[r, n * D]`), or the sites' a server packed (`_merged_served`: `raw` `[sites, B, S, D]`, `down` `[sites,
    2D, r]`, `up` `[sites, r, n * D]`, `u` each site's own `[sites, B, S, D]` or one every site reads `[1, B,
    S, D]`, normalized once), the state beside the pass clock's rows `timed` where the loop holds a clock (as
    the state broadcasts them). The input's RMS and the message's norm, the state's down product and the
    gates' up product (one site's a dense layer's dot, `dew.nn.precision.computed_dot`, which a quantization
    rule reads as one; the sites' one batched product each way, as vLLM's stacked controllers run them), each
    in `compute` under the run's precision (a bf16 run's Tensor Cores, `ACCURATE`'s exact float32; row 12918),
    the norms' statistics, gates and mix in at least fp32 (`_gated`)."""
    message = residual_rmsnorm(raw, eps)
    sigma = jnp.sqrt(jnp.mean(jnp.square(u), axis=-1, keepdims=True) + jnp.asarray(eps, u.dtype))
    joined = jnp.concatenate([jnp.broadcast_to(u / sigma, message.shape), message], axis=-1)
    state = _projected(joined, down, compute)
    if timed is not None:
        state = state + timed.astype(state.dtype)
    gates = jnp.tanh(_projected(state, up, compute))
    return _gated(u, sigma, raw, message, gates, spec, compute)


def _projected(x: jax.Array, kernel: jax.Array, compute) -> jax.Array:
    """`x`'s last axis by `kernel`, in `compute` (`_controlled`): one site's kernel `[K, N]` a dense layer's
    dot, the packed sites' `[sites, K, N]` one product batched over their leading axis."""
    if kernel.ndim == 2:
        return computed_dot(x, kernel, dtype=compute)
    return computed_einsum('tbsk,tkn->tbsn', x, kernel, dtype=compute)
