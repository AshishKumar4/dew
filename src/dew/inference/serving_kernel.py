"""The device side of a `dew.inference.serving.Server`: its slot records and its programs.

`Slots` is the state a server keeps on its devices, `Admission` and `Draws`
what one step takes in and gives back, and `Dense` and `Paged` how a cache
lays out its rows, and whether its rows draw a token a step or a speculative
block (`plan`). `decode_programs` compiles the step (`_stepped`) and the
admitting step (`_mixed_forward`) once per resident format, so the host-side
scheduler in `serving` only feeds and reads them.
"""


from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import math
from collections.abc import Callable, Hashable, Mapping
from typing import ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct
from flax.traverse_util import flatten_dict, unflatten_dict
from jax._src import config as jax_config
from jax._src.interpreters import pxla
from jax.experimental import checkify
from jax.experimental.layout import Format, Layout
from jax.sharding import Mesh, NamedSharding, PartitionSpec, Sharding

from dew.batch import Variables
from dew.inference.pages import NULL_PAGE
from dew.inference.tasks import merge_sized
from dew.layout import coordinates, real_slots
from dew.lora import adapter_names
from dew.mesh import logical_spec
from dew.nn.attention_blocks import CROSS_KEY, CROSS_VALUE
from dew.nn.backbones.layer_names import DEPTHS, group_layers, layer_index
from dew.nn.block_draft import CheckedPasses
from dew.nn.cross_attention import CROSS_CACHE
from dew.nn.host_memory import on_host
from dew.nn.inputs import Admitted, ModelInputs, default_placement
from dew.nn.kernels.options import (
    UNGRAPHED_OPTIONS,
    Option,
    OuterProgram,
    Placements,
    abstract_signature,
    answering as outer_program,
    compiler_options,
    compiling_together,
)
from dew.nn.kernels.templates import bodies, compiling
from dew.nn.kernels.templates.recurrence.step import donated_state
from dew.nn.kv_cache import (
    LAYERS_ALIKE,
    POOLED,
    ROW_CURSORS,
    SCALES,
    SLOT_LEAVES,
    STAGED,
    TABLE,
    AdmittedRows,
    as_words,
    continued_rows,
    from_words,
    leaf_name,
    pages_read,
    pages_written,
    pooled_in,
    reaching,
    row_axis,
    staged,
    with_rounding_keys,
)
from dew.nn.moe import inference_exchanges
from dew.nn.paged_entries import GroupedRows, grouped
from dew.nn.progress import END, Progress, progressed
from dew.nn.protocols import Layered, Serving
from dew.nn.scatter import DROPPED
from dew.sampling import decoding
from dew.sampling.decoding import LogitsTransform, StepState
from dew.sampling.guided import Grammar
from dew.sampling.strategies import (
    HELD,
    DecodeOps,
    DecoderState,
    Speculative,
    Verify,
    block_step,
    drafting_state,
    row_step,
)
from dew.sampling.text import (
    Continued,
    chained_depths,
    counted,
    decode_ops,
    drafter_context,
    drafting_cache,
    drafting_depths,
    drafting_seeded,
    empty_cache,
    offloaded_like,
    passes_floor,
    prefill_state,
    rounding_keys,
    sown_embeddings,
)
from dew.sampling.trees import TreeBlock
from dew.telemetry.compiles import making

_log = logging.getLogger(__name__)


@struct.dataclass
class Slots:
    """The device state of every slot.

    `decoder` holds the model's cache, `[slots, capacity, ...]` per leaf, its
    layers first under a run's bank (`dew.nn.kv_cache.row_axis`), and logits
    per row. A drawing row's cache holds every token but its last
    draw, which the next step feeds before it draws (`_advanced`), and its
    logits are the ones that draw came from; a row seated this step holds
    its prompt, whose logits score its first draw. `tokens` and `valid` are the
    `StepState` buffer the transforms and criteria read, `[slots, 2 *
    capacity]`: a row's prompt sits right-aligned in the first half and its
    draws start at `capacity`, so `prompt_width` is the capacity for every
    row whatever its prompt length. A server drawing speculative blocks
    (`Dense.plan`) keeps every emitted token in a row's cache but its last,
    which its next block feeds first (`DecoderState.pending`), as
    `Speculative` does, and its drafting state beside them
    (`DecoderState.hidden`, `drafts`). `step` counts a row's draws, `budget`
    caps them, `active` marks the rows still drawing, and `keys` holds each
    row's PRNG key data. `automaton` is each row's grammar state under a
    guided policy, zero (the start) on admission, and unread otherwise.
    A row's adapter of an adapter set's model rides its decoder state
    (`DecoderState.adapters`), -1 in a free slot. `passes` is each row's
    count of a looped model's passes, its request's (`Admission.passes`),
    which a step reads where it runs each row at its own (`Dense.counted`).
    """

    decoder: DecoderState
    tokens: jax.Array
    valid: jax.Array
    step: jax.Array
    budget: jax.Array
    active: jax.Array
    keys: jax.Array
    automaton: jax.Array
    passes: jax.Array

@struct.dataclass
class Admission:
    """The prompt pieces one step prefills, `[rows, width]`, and per row:
    the slot it fills (`slots` for an unused row, which the scatter drops),
    its budget and key data, the page table (width zero over a dense cache)
    and how many of its prompt tokens the cache already holds. `final`
    marks the rows whose piece ends their prompt: those start drawing this
    step, and `history` with `history_valid` is their whole prompt
    right-aligned in `capacity` slots, for the transforms to read; None
    where several rows are pieces of one prompt (`StepSizes.lane`), whose
    tokens each write their own `places` on in their slot's history,
    emptied first where one `opens` it (`remembered`). A row a
    server preempted and runs again (`dew.inference.serving.Server`) prefills
    its prompt and every token it drew before, its last `steps` of
    `history`: it draws on from that step, as it would have, with its grammar
    at `automatons`, those draws in its history as draws (`_seated`); a
    fresh row's `steps` and `automatons` are zero. `adapters`
    is each row's adapter, its place in an adapter set's names, -1 for the
    base model alone (`DecoderState.adapters`), and `passes` its count of a
    looped model's passes, its request's or the loop's own (`Slots.passes`). `prefilled`, where the server
    prefills on a mesh of its own (`Server.from_task`'s `prefill_mesh`), is
    the rows' prefilled decoder state and their real slots that program
    left (`_prefilled_apart`), moved to the decoding mesh; None, the
    step prefills them itself."""

    prompts: ModelInputs
    slots: jax.Array
    budgets: jax.Array
    keys: jax.Array
    tables: jax.Array
    cursors: jax.Array
    final: jax.Array
    adapters: jax.Array
    passes: jax.Array
    steps: jax.Array
    automatons: jax.Array
    ran: jax.Array
    """How many of the tokens before each piece its row's slot holds the drafter's last states after: all of
    them (`cursors`) where the row's own piece ran them, or a state kept with its prefix was restored
    (`prefix_rows`); 0 where the piece starts its row, or follows shared pages alone, whose keys its
    drafter's go on from (`dew.inference.pages.Pages.lookahead`)."""
    pending: jax.Array
    """Each row's last draw its next speculative block feeds first (`DecoderState.pending`), -1 for none: a
    preempted row's, whose prefill holds every draw before it, the draw itself the last of `steps`."""
    prefilled: tuple[DecoderState, jax.Array] | None = None
    history: jax.Array | None = None
    history_valid: jax.Array | None = None
    places: jax.Array | None = None
    opens: jax.Array | None = None
    acceptance: jax.Array | None = None
    """Each row's `DecoderState.acceptance` as it is seated: a fresh row's (`opening_acceptance`), or what a
    preempted one's blocks left; None where the server's plan prices no draft."""


@struct.dataclass
class Draws:
    """What one step drew, per slot: its tokens, `[slots, emitted]`, one a
    step or a speculative block's slots, which of them the row kept, whether
    a criterion finished the row and whether one that ends a row did
    (`decoding.Finish`), and both likelihoods of each token, and where the server's policy asks for them,
    each token's distribution's likeliest tokens and their log-probabilities, `[slots, emitted, head]`
    (`Sampling.head`)."""

    token: jax.Array
    drawn: jax.Array
    stopped: jax.Array
    ended: jax.Array
    behavior: jax.Array
    raw: jax.Array
    head_ids: jax.Array | None = None
    head_log_probs: jax.Array | None = None
    pending: jax.Array | None = None
    """Whether each row's last draw waits for its next speculative block to feed it first
    (`DecoderState.pending`), `[slots]`; None where rows sample a token a step."""
    acceptance: jax.Array | None = None
    """What each row's next block drafts by, `[slots, 3]` (`DecoderState.acceptance`); None where a plan
    prices no draft."""


class Drawn(NamedTuple):
    """A call's `Draws` as the host holds them, each field `[steps, slots, ...]`."""

    token: np.ndarray
    drawn: np.ndarray
    stopped: np.ndarray
    ended: np.ndarray
    behavior: np.ndarray
    raw: np.ndarray
    head_ids: np.ndarray | None = None
    head_log_probs: np.ndarray | None = None
    pending: np.ndarray | None = None
    acceptance: np.ndarray | None = None


@struct.dataclass
class Told:
    """What the host reads of a call, in one array it copies once: `words` `[slots, count]`, each row's draws
    (`Draws`, each iteration's), and whether a check of the call's failed, whose error it then reads. A copy a
    field was eight transfers and eight waits a step, each a turn of Python's lock."""

    words: jax.Array
    fields: tuple[tuple[str, tuple[int, ...], str], ...] = struct.field(pytree_node=False)
    """Each field of the draws the words hold, in order, by its name, its shape a row and its dtype; none
    where the call drew nothing."""

    @staticmethod
    def of(draws: Draws | None, error: checkify.Error) -> Told:
        """`draws`, each field `[steps, slots, ...]`, and whether `error` holds a failure."""
        held = {} if draws is None else {field.name: value for field in dataclasses.fields(draws)
                                         if (value := getattr(draws, field.name)) is not None}
        rows = {name: jnp.moveaxis(value, 1, 0) for name, value in held.items()}
        failed = jnp.any(jnp.stack([jnp.any(leaf) for leaf in jax.tree.leaves(error) if leaf.dtype == bool]
                                   or [jnp.zeros((), bool)]))
        count = next((len(value) for value in rows.values()), 1)
        words = [_words(value).reshape(count, -1) for value in rows.values()]
        return Told(jnp.concatenate([jnp.broadcast_to(_words(failed), (count, 1)), *words], axis=1), tuple(
            (name, value.shape[1:], value.dtype.name) for name, value in rows.items()))

    @property
    def iterations(self) -> int:
        """The iterations whose draws it holds."""
        return max((shape[0] for _, shape, _ in self.fields), default=0)

    def read(self, words: np.ndarray) -> tuple[bool, Drawn | None]:
        """Whether a check failed, and the draws, of `words` as the host holds them."""
        held, start = {}, 1
        for name, shape, dtype in self.fields:
            stop = start + math.prod(shape) * max(1, np.dtype(dtype).itemsize // 4)
            part = np.ascontiguousarray(words[:, start:stop])
            part = part.astype(bool) if dtype == "bool" else part.view(dtype)
            held[name] = part.reshape(len(words), *shape).swapaxes(0, 1)
            start = stop
        return bool(words[:, 0].any()), Drawn(**held) if held else None


def _words(value: jax.Array) -> jax.Array:
    """`value` as 32-bit words, its bits kept, a truth a word."""
    return value.astype(jnp.uint32) if value.dtype == bool else jax.lax.bitcast_convert_type(
        value, jnp.uint32)


def _base_rows(model: nn.Module, rows: int) -> jax.Array | None:
    """`rows` rows of the base model alone, -1 each, for an adapter set's model (`DecoderState.adapters`);
    None for a model of no set, which reads no rows' adapters."""
    return jnp.full((rows,), -1, jnp.int32) if adapter_names(model) else None


def _rows_of(model: nn.Module, admission: Admission) -> jax.Array | None:
    """The admitted rows' adapters for an adapter set's model, None for a model of no set."""
    return admission.adapters if adapter_names(model) else None


_Signature = tuple[jax.tree_util.PyTreeDef, tuple[jax.ShapeDtypeStruct, ...]]


@dataclasses.dataclass(frozen=True)
class StateTypes:
    """A decoder state's types beside its cache, as an admission's prefill leaves its rows
    (`admitted_types`): its logits, its prediction states and the rest a row carries, rows first. A
    server's free slots hold them zeroed beside the cache its model opens (`opened`)."""

    signature: _Signature
    """The state's tree and each leaf's type: a static argument of the program that opens the slots."""

    @classmethod
    def of(cls, state: DecoderState) -> StateTypes:
        leaves, tree = jax.tree.flatten(dataclasses.replace(state, cache={}))
        return cls((tree, tuple(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype) for leaf in leaves)))

    def zeros(self, rows: int) -> DecoderState:
        """The state of `rows` rows, every leaf zeros, its cache empty."""
        tree, leaves = self.signature
        return jax.tree.unflatten(tree, [jnp.zeros((rows, *leaf.shape[1:]), leaf.dtype) for leaf in leaves])


def rows_prefilled(model: nn.Module, params: Variables, pad_id: int, admission: Admission,
                   plan: Speculative | None, prng: str, progress: Progress = END, counted: bool = False
                   ) -> tuple[DecoderState, jax.Array]:
    """The admitted prompts' own decoder state, their rows prefilled over a fresh cache at their bucket
    width, and their real slots: a dense admission's prefill (`Dense.prefilled`), each row's keys
    of `prng`'s implementation, its prediction depths' where `plan` drafts, each row at its own count of
    a looped model's passes where `counted` (`Dense.counted`)."""
    # Its rows merge into the resident cache `model` opens (`_placed`): their leaves as that cache holds them.
    narrow = merge_sized(model, admission.prompts.tokens.shape[1])
    ops = decode_ops(narrow, params, pad_id, drafting_depths(model, plan), progress)
    rounding = rounding_keys(jax.random.wrap_key_data(admission.keys, impl=prng))
    state, real = prefill_state(narrow, params, admission.prompts, ops, rounding=rounding, progress=progress,
                                adapters=_rows_of(model, admission),
                                passes=_checked(model, plan, admission.passes) if counted else None)
    return drafting_state(state, plan), real


def _checked(model: nn.Module, plan: Speculative | None, counts: jax.Array) -> CheckedPasses:
    """The rows' `counts` of a looped model's passes where a step runs each at its own (`Dense.counted`):
    each its request's, the server's checked no fewer than a decode under `plan` runs (`passes_floor`,
    `Server._own_passes`), or the loop's own."""
    return CheckedPasses(counts, passes_floor(model, plan)[0])


def admitted_types(model: nn.Module, params: Variables, pad_id: int, admission: Admission,
                   placement: Placement, progress: Progress = END) -> StateTypes:
    """The types `admission`'s prefill leaves its rows, as `placement`'s admitting step prefills them: a
    dense one's over a fresh cache at their bucket width (`rows_prefilled`), a paged one's over a fresh
    cache of its pool's layout, which its step reads the pool's pages through (`Paged.prefilled`); a mixed
    step leaves its rows the same logits' and states' types. Traced at the admission's own shape for those
    types alone: the forward owns its outputs' types, the states' from the dtype its stack settles in, so
    no spec states them. A server's first start takes this trace once, at an admission it runs (`Server`), and
    a later process none (`OuterProgram.shapes`); the admitting step prefills inside its own program, whose
    inputs are the very slots these types make, so JAX's trace cache, keyed on a function and its arguments'
    types, holds no trace of it to share."""
    return StateTypes.of(outer_program(_prefilled_alone, static_argnums=(0, 2, 4, 5)).shapes(
        model, params, pad_id, admission, placement, progress))


def _prefilled_alone(model: nn.Module, params: Variables, pad_id: int, admission: Admission,
                     placement: Placement, progress: Progress) -> DecoderState:
    """The state `placement`'s admitting step leaves `admission`'s rows, but its cache (`admitted_types`)."""
    def prefilled(params: Variables, admission: Admission) -> DecoderState:
        if isinstance(placement, Dense):
            return rows_prefilled(model, params, pad_id, admission, placement.plan, placement.prng,
                                  progress)[0]
        ops = decode_ops(model, params, pad_id, drafting_depths(model, placement.plan), progress)
        rounding = rounding_keys(jax.random.wrap_key_data(admission.keys, impl=placement.prng))
        return drafting_state(prefill_state(model, params, admission.prompts, ops, rounding=rounding,
                                            progress=progress, adapters=_rows_of(model, admission))[0],
                              placement.plan)

    _, state = checkify.checkify(prefilled, errors=checkify.user_checks)(params, admission)
    return dataclasses.replace(state, cache={})


def opened(model: nn.Module, params: Variables, pad_id: int, slots: int, capacity: int,
           plan: Speculative | None = None, impl: str = "threefry2x32",
           types: StateTypes | None = None) -> Slots:
    """Every slot free: the decode cache its model opens for `slots` rows (`empty_cache`, which traces no
    forward), its drafting state's among it where the rows draw speculative blocks, every other leaf of
    the decoder state zeros of the `types` an admission's prefill leaves (`admitted_types`), and its keys
    the data of `impl`'s (the server's PRNG implementation, a static argument, as no trace context holds
    the default one)."""
    assert types is not None, "a server's free slots hold the types its admissions' prefill leaves"
    depths = drafting_depths(model, plan)
    ops = decode_ops(model, params, pad_id, depths)
    # A free slot's adapter is the base model alone.
    adapters = _base_rows(model, slots)
    cache = empty_cache(model, params, slots, ops.depths, ops.record is not None, adapters)
    keys = jax.random.key_data(jax.random.key(0, impl=impl))
    free = types.zeros(slots)
    # A free slot holds no token unfed (`DecoderState.pending`), where its rows draw speculative blocks.
    pending = None if free.pending is None else jnp.full((slots,), -1, jnp.int32)
    # A row's tokens, which a rebuild of its cache reads (`rebuild_position`), reach as far as the cache does,
    # whatever prompt's width `types` were read at.
    tokens = None if free.tokens is None else jnp.zeros((slots, capacity), free.tokens.dtype)
    return Slots(dataclasses.replace(free, cache=cache, adapters=adapters, pending=pending, tokens=tokens),
                 jnp.zeros((slots, 2 * capacity), jnp.int32),
                 jnp.zeros((slots, 2 * capacity), bool),
                 jnp.zeros((slots,), jnp.int32), jnp.zeros((slots,), jnp.int32),
                 jnp.zeros((slots,), bool),
                 jnp.zeros((slots, *keys.shape), keys.dtype),
                 jnp.zeros((slots,), jnp.int32), jnp.zeros((slots,), jnp.int32))


def _placed(resident: jax.Array, incoming: jax.Array, rows: jax.Array, groups: int,
            axis: int = 0) -> jax.Array:
    """`incoming`'s rows written into `resident` at `rows`, group by group, the rows on `axis` of both (a
    cache leaf's `row_axis`: a run's bank holds its layers first).

    Slots and incoming rows fall into `groups` equal groups in order, and
    `rows` counts within each group; a row at the group's size is dropped.
    Mapped over the groups, the group is a batch dimension of the scatter,
    which GSPMD splits wherever the slots split, with no collective. A leaf
    from a prefill at the prompt's width, narrower on the cache-slot axis,
    lands in the first slots of its rows.
    """
    words, fresh = as_words(resident), as_words(incoming.astype(resident.dtype))
    window = tuple(slice(0, fresh.shape[other]) if fresh.shape[other] != words.shape[other]
                   else slice(None) for other in range(fresh.ndim) if other != axis)

    def place(resident: jax.Array, incoming: jax.Array, rows: jax.Array) -> jax.Array:
        rows = jnp.where(rows < resident.shape[axis], rows, DROPPED)
        return resident.at[(*window[:axis], rows, *window[axis:])].set(incoming, mode="drop")

    placed = jax.vmap(place, in_axes=(axis, axis, 0), out_axes=axis)(
        grouped(words, axis, groups), grouped(fresh, axis, groups), grouped(rows, 0, groups))
    return from_words(placed.reshape(words.shape), resident.dtype)


def _taken(resident: jax.Array, rows: jax.Array, groups: int, axis: int = 0) -> jax.Array:
    """`resident`'s rows at `rows`, group by group, as `_placed` writes them, the rows on `axis`; a row
    at the group's size reads zeros."""
    def take(resident: jax.Array, rows: jax.Array) -> jax.Array:
        return jnp.take(resident, rows, axis=axis, mode="fill", fill_value=0)

    taken = jax.vmap(take, in_axes=(axis, 0), out_axes=axis)(grouped(resident, axis, groups),
                                                             grouped(rows, 0, groups))
    return taken.reshape(*resident.shape[:axis], rows.shape[0], *resident.shape[axis + 1:])


def remembered(state: Slots, slots: jax.Array, places: jax.Array, opens: jax.Array, tokens: jax.Array,
               real: jax.Array, *, groups: int) -> Slots:
    """`state` with the `real` ones of each piece's `tokens`, `[pieces, width]` both, in the history of its
    row at `slots`, from its place on (`places`), which is emptied before any is written where a piece
    `opens` it. The pieces come group by group, as the rows do; one whose slot is the group's size writes
    nothing."""
    rows = GroupedRows(slots, groups)
    at = jnp.where(real, places[:, None] + jnp.cumsum(real, axis=1, dtype=jnp.int32) - 1, DROPPED)

    def within(part: jax.Array, rows: jax.Array, taken: jax.Array | None = None) -> jax.Array:
        held = rows < part.shape[0] if taken is None else taken & (rows < part.shape[0])
        return jnp.where(held, rows, DROPPED)

    def told(part: jax.Array, rows: jax.Array, at: jax.Array, tokens: jax.Array) -> jax.Array:
        return part.at[within(part, rows)[:, None], at].set(tokens, mode="drop")

    def known(part: jax.Array, rows: jax.Array, at: jax.Array, opens: jax.Array) -> jax.Array:
        emptied = part.at[within(part, rows, opens)].set(False, mode="drop")
        return emptied.at[within(part, rows)[:, None], at].set(True, mode="drop")

    return dataclasses.replace(state, tokens=rows.apart(told, state.tokens, at, tokens),
                               valid=rows.apart(known, state.valid, at, opens))


def _seated(state: Slots, decoder: DecoderState, real: jax.Array, admission: Admission, groups: int
            ) -> tuple[Slots, jax.Array]:
    """`state` with the prefilled cache, and the rows whose prompt ended seated to draw, each from its
    admission's `steps` (a preempted row's draws so far, the last `steps` of its `history`, moved to the
    draws' half of its buffer: its history rolled on by them); and which slots it seated, `[slots]`, whose
    logits their prompt left and which feed nothing this iteration."""
    capacity = state.tokens.shape[1] // 2
    finished = jnp.where(admission.final, admission.slots, state.step.shape[0] // groups)

    def place(resident: jax.Array, incoming: jax.Array) -> jax.Array:
        return _placed(resident, incoming, finished, groups)

    if admission.places is not None:
        assert admission.opens is not None, "a piece that writes its own history says whether it opens it"
        tokens = admission.prompts.tokens
        state = remembered(state, admission.slots, admission.places, admission.opens, tokens,
                           real_slots(admission.prompts.token_fields, tokens.shape), groups=groups)
    else:
        assert admission.history is not None and admission.history_valid is not None
        # A row's prompt right-aligned in the first half and its draws from `capacity` on (`Slots`): its last
        # `steps` tokens rolled into the second half, its prompt rolled to end at `capacity`.
        rolled = (jnp.arange(2 * capacity, dtype=jnp.int32)[None, :]
                  - admission.steps[:, None]) % (2 * capacity)
        told, known = (jnp.take_along_axis(jnp.pad(held, ((0, 0), (0, capacity))), rolled, axis=1)
                       for held in (admission.history, admission.history_valid))
        state = dataclasses.replace(state, tokens=place(state.tokens, told), valid=place(state.valid, known))

    drawing = real & admission.final
    if decoder.pending is not None:
        # A preempted speculative row's last draw waits unfed again, as its next block feeds it first.
        decoder = dataclasses.replace(decoder, pending=place(decoder.pending, admission.pending))
    if decoder.acceptance is not None:
        assert admission.acceptance is not None, "a priced plan's rows are seated with what they draft by"
        decoder = dataclasses.replace(decoder, acceptance=place(decoder.acceptance, admission.acceptance))
    return (Slots(decoder,
                  state.tokens, state.valid,
                  place(state.step, admission.steps), place(state.budget, admission.budgets),
                  place(state.active, drawing), place(state.keys, admission.keys),
                  place(state.automaton, admission.automatons), place(state.passes, admission.passes)),
            place(jnp.zeros_like(state.active), drawing))


@dataclasses.dataclass(frozen=True)
class Dense:
    """Admission over a dense cache: whole prompts, each into its own rows, in `groups` groups.

    `mixed` runs the admitting step as one forward over the decoding rows'
    tokens, or the speculative blocks they verify, and the prompts
    (`_mixed_forward`) where the model allows it (`mixed_refusal`); otherwise
    the prompts prefill in a forward of their own.
    With `continuing` a prompt can prefill in pieces, which the mixed step
    alone serves, each reading its row's earlier keys. `plan` draws each row's
    tokens a speculative block a step (`Speculative`), its prefill seeding the
    row's drafting state; None, a token a step. `prng` is the PRNG
    implementation of the rows' keys, the default as the rows were made: a
    step reads their key data as keys of it, and its program is keyed by it,
    as JAX's trace cache does not key on the default. `counted` runs each row
    at its own count of a looped model's passes (`Slots.passes`), every
    forward switching each later pass on the rows' counts: the program a
    server steps while a request of its rows gives one (`Server.submit`'s
    `loop_passes`), every pass run in one program without a switch else.
    `width` is the tokens a speculative step feeds a row (`block_step`),
    as few as its deepest row drafts by; None, the plan's block.
    `reach` is the slots of each row a step reads at most, its rows
    holding no more after it (`dew.nn.kv_cache.reaching`): the server's
    steps run at the bucket its rows' extents reach, so a short
    context reads and scores that much of the cache; None reads all of it.
    `alone` admits prompt pieces and runs no iteration (`_admitted_alone`).
    `rows` is the rows of each group a step runs, None for every row, as a
    dense cache's steps always do (`Paged.rows`).
    """

    groups: int = 1
    mixed: bool = False
    continuing: bool = False
    plan: Speculative | None = None
    prng: str = dataclasses.field(default_factory=lambda: str(jax.config.jax_default_prng_impl))
    counted: bool = False
    width: int | None = None
    reach: int | None = None
    alone: bool = False
    rows: int | None = None

    def prefilled(self, model: nn.Module, params: Variables, pad_id: int, state: Slots,
                  admission: Admission, progress: Progress = END) -> tuple[DecoderState, jax.Array]:
        """The resident carry with the admitted prompts prefilled into their rows, at the run's
        `progress` (`Server.progress`).

        The prompts run over a fresh cache at their own bucket width, so the
        prefill's attention reads only the prompt's keys, not the resident
        capacity's f32 scores. A row's slots past the prompt keep a former
        occupant's keys, past the cursor the prefill sets.
        """
        if admission.prefilled is None:
            fresh, real = rows_prefilled(model, params, pad_id, admission, self.plan, self.prng, progress,
                                         self.counted)
        else:
            left, real = admission.prefilled
            fresh = _rows_first(left, back=True)

        def place(path: tuple[jax.tree_util.KeyEntry, ...], resident: jax.Array,
                  incoming: jax.Array) -> jax.Array:
            return _placed(resident, incoming, admission.slots, self.groups, row_axis(path))

        return jax.tree_util.tree_map_with_path(place, state.decoder, fresh), real


def _rows_first(decoder: DecoderState, *, paged: bool = False, back: bool = False) -> DecoderState:
    """The admitted rows' decoder state as it moves between meshes (`Admission.prefilled`, `lent_rows`): every
    leaf's rows first, a run's bank's past its layers (`row_axis`) moved before them, and of a `paged` pool's
    leaf its pages (`_pages_axis`), so the admission's one row sharding places it as every admission leaf;
    `back`, each leaf again as its model holds it."""
    pooled = pooled_in(decoder)

    def moved(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array) -> jax.Array:
        axis = _pages_axis(path) if paged and pooled(path) else row_axis(path)
        return leaf if not axis else jnp.moveaxis(leaf, 0, axis) if back else jnp.moveaxis(leaf, axis, 0)

    return jax.tree_util.tree_map_with_path(moved, decoder)


class Piece(NamedTuple):
    """What a prompt piece's own size adds to a program: the `width` it is padded to, and where the server
    prefills on a mesh of its own (`_prefilled_apart`), the `slots` of its row it runs over there and whether
    it `continues` from what the decoding mesh lends of them; 0 and False elsewhere."""

    width: int
    slots: int = 0
    continues: bool = False


class Held(NamedTuple):
    """What sizes a step beside its prompts: the `slots` it reads of each row (`Dense.reach`), the `tokens` of
    a block it feeds one (`Dense.width`), and the `rows` of each group it runs (`Paged.rows`)."""

    slots: int
    tokens: int
    rows: int


class AdmittedSize(NamedTuple):
    """What sizes an admitting step's programs: the pieces a group it prefills, each at most a `piece`'s, the
    group fields they carry (`dew.nn.kv_cache.GROUPS`), whether its rows run at their own counts of a loop's
    passes (`Dense.counted`), and whether the pieces run alone (`Dense.alone`)."""

    rows: int
    piece: Piece
    fields: tuple[str, ...] = ()
    counted: bool = False
    alone: bool = False


@dataclasses.dataclass(frozen=True)
class Paged:
    """Admission over a paged cache: prompt pieces, each continuing its row, in `groups` groups.

    `mixed` runs the admitting step as one forward, as `Dense.mixed` does;
    `continuing` pieces (chunks, or a shared prefix's pages) read their
    row's earlier keys; `plan`, `prng`, `counted`, `width`, `reach` and `alone` are `Dense`'s,
    a reach reading each row's first pages of its table alone. `rows` is the
    rows of each group a step runs, its first: the server seats its requests
    there (`Server._compacted`), so a step costs what its busy rows do. The
    pool is every row's, and only the rows' own state is taken out and put
    back (`_running`); None runs every row over the state where it lies.
    """

    groups: int = 1
    mixed: bool = False
    continuing: bool = False
    plan: Speculative | None = None
    prng: str = dataclasses.field(default_factory=lambda: str(jax.config.jax_default_prng_impl))
    counted: bool = False
    width: int | None = None
    reach: int | None = None
    alone: bool = False
    rows: int | None = None

    def prefilled(self, model: nn.Module, params: Variables, pad_id: int, state: Slots,
                  admission: Admission, progress: Progress = END) -> tuple[DecoderState, jax.Array]:
        """The resident carry with each admitted row's next prompt piece in the pool, at the run's
        `progress`.

        The piece runs over the shared pool with the page table and cursor the
        host supplies per row, so it reads earlier pieces and shared prefix
        pages and writes its keys to the row's own pages. Any other per-row
        state (a recurrent mixer's memory, image groups) comes from the row's
        slot for a piece that continues the row, and fresh, as the model
        allocates it, for one that starts it. Per-row leaves and logits are
        scattered back to the rows' slots. Pieces a mesh of their own prefilled (`Admission.prefilled`,
        `_prefilled_apart`) land as they left it: the pages each wrote where its table names them.
        """
        assert isinstance(model, Layered)
        if admission.prefilled is None:
            fresh, real = _pieces_prefilled(model, params, pad_id, self, admission, progress, state.decoder,
                                            admission.tables)
        else:
            left, real = admission.prefilled
            fresh = _rows_first(left, paged=True, back=True)
        rows, pages, size = admission.cursors.shape[0], model.kv_cache.pages, model.kv_cache.page_size
        assert pages is not None and size is not None, "a paged row's model holds a pool"
        pooled = pooled_in(state.decoder)

        def merged(path: tuple[jax.tree_util.KeyEntry, ...], resident: jax.Array,
                   updated: jax.Array) -> jax.Array:
            if pooled(path):
                if admission.prefilled is None:
                    return updated
                axis = _pages_axis(path)
                columns = _columns_written(admission, updated.shape[axis] // rows, size,
                                           chained_depths(model, self.plan))
                places = jnp.take_along_axis(admission.tables, columns, axis=1, mode="fill",
                                             fill_value=pages // self.groups)
                return _pages_placed(resident, updated, places, self.groups, axis)
            if leaf_name(path) == TABLE:
                updated = jnp.broadcast_to(admission.tables, updated.shape)
            return _placed(resident, updated, admission.slots, self.groups, row_axis(path))

        return jax.tree_util.tree_map_with_path(merged, state.decoder, fresh), real


def _pieces_prefilled(model: nn.Module, params: Variables, pad_id: int, placement: Placement,
                      admission: Admission, progress: Progress, decoder: DecoderState | None,
                      tables: jax.Array | None) -> tuple[DecoderState, jax.Array]:
    """The admitted rows' own decoder state once their next prompt pieces ran, and their real slots: each row
    goes on from its slot of `decoder`, whose cache `model` holds, at its cursor, over the pages of that
    cache's pool its row of `tables` names where it pages, and its drafter from the states its last piece left
    (`Continued`); with no `decoder`, every row starts."""
    rows = admission.cursors.shape[0]
    adapters = _rows_of(model, admission)
    ops = decode_ops(model, params, pad_id, drafting_depths(model, placement.plan), progress)
    # The rows' fresh cache, as the model's holders state it (`empty_cache`), its drafters' beside it
    # where the rows draft (`plan`), under the rows' adapters.
    fresh = with_rounding_keys(empty_cache(model, params, rows, ops.depths, ops.record is not None, adapters),
                               rounding_keys(jax.random.wrap_key_data(admission.keys, impl=placement.prng)))
    cache, continued = (
        (continued_rows(fresh, fresh, admission.cursors, tables=tables), None) if decoder is None else
        _continuing(decoder, decoder.cache, fresh, admission, placement.groups, ops, tables=tables))
    counts = _checked(model, placement.plan, admission.passes) if placement.counted else None
    left, real = prefill_state(model, params, admission.prompts, ops, cache=cache, progress=progress,
                               adapters=adapters, passes=counts, continued=continued)
    return drafting_state(left, placement.plan), real


def _pages_placed(pool: jax.Array, pages: jax.Array, places: jax.Array, groups: int, axis: int) -> jax.Array:
    """`pool` with `pages` at `places` `[rows, columns]` of each row's group's part, both along `axis`; a
    place past the part is dropped (`_placed`; an offloaded pool's a page at a time, `pages_written`)."""
    if not on_host(pool):
        return _placed(pool, pages, places.reshape(-1), groups, axis)
    part = pool.shape[axis] // groups
    return pages_written(pool, _of_the_pool(places, part, groups), jnp.moveaxis(pages, axis, 0), axis)


def _pages_lent(pool: jax.Array, places: jax.Array, groups: int, axis: int) -> jax.Array:
    """`pool`'s pages at `places` `[rows, columns]` of each row's group's part, along `axis` as it holds them
    (`_taken`; an offloaded pool's a page at a time, `pages_read`)."""
    if not on_host(pool):
        return _taken(pool, places.reshape(-1), groups, axis)
    places = _of_the_pool(places, pool.shape[axis] // groups, groups)
    return jnp.moveaxis(pages_read(pool, places, axis), 0, axis)


def _of_the_pool(places: jax.Array, part: int, groups: int) -> jax.Array:
    """`places` `[rows, columns]` within each row's group's `part` of a pool, flat, as places of the whole
    pool; one past the part past the pool."""
    group = jnp.arange(places.shape[0])[:, None] // (places.shape[0] // groups)
    return jnp.where(places < part, places + group * part, part * groups).reshape(-1)


def _columns_written(admission: Admission, count: int, size: int, behind: int) -> jax.Array:
    """The columns of its row's table `[rows, count]` whose pages of `size` slots each piece writes: from its
    cursor's on, or that of the slot `behind` it, where a drafter's depths, each a token further behind its
    row (`chained_depths`), write first; past the table's width for a page it writes none of."""
    prompts = admission.prompts
    ends = admission.cursors + jnp.sum(real_slots(prompts.token_fields, prompts.tokens.shape), axis=1)
    columns = jnp.maximum(admission.cursors - behind, 0)[:, None] // size + jnp.arange(count)
    return jnp.where(columns * size < ends[:, None], columns, admission.tables.shape[1])


def narrow_shapes(model: nn.Module, params: Variables, placement: Dense, slots: int, rows: int
                  ) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Each leaf of `rows` dense rows' cache by its path, in the shape a cache of `slots` slots holds it
    (`merge_sized`): what `lent_rows` cuts a resident row's to."""
    ops = decode_ops(model, params, 0, drafting_depths(model, placement.plan))
    cache = jax.eval_shape(lambda params: empty_cache(
        merge_sized(model, slots), params, rows, ops.depths, ops.record is not None, _base_rows(model, rows)),
        params)
    return tuple((jax.tree_util.keystr(path), leaf.shape)
                 for path, leaf in jax.tree_util.tree_leaves_with_path(cache))


def lent_rows(groups: int, columns: int | None, narrow: tuple | None, resident: Slots, carried: Slots,
              rows: jax.Array, tables: jax.Array) -> DecoderState:
    """What a server's state holds of the rows at `rows` of its `groups` that their next pieces, prefilled on
    a mesh of their own, go on from (`_prefilled_apart`), rows first: each leaf of a row's own, a dense
    cache's cut to its `narrow` shape (`narrow_shapes`), and of a paged pool the pages the first `columns` of
    its row of `tables` name."""
    paged, decoder = columns is not None, joined(resident, carried).decoder
    pooled = pooled_in(decoder)

    def lent(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array) -> jax.Array:
        if paged and pooled(path):
            return _pages_lent(leaf, tables[:, :columns], groups, _pages_axis(path))
        return _taken(leaf, rows, groups, row_axis(path))

    held = jax.tree_util.tree_map_with_path(lent, decoder)
    if narrow is not None:
        cut = dict(narrow)
        held = dataclasses.replace(held, cache=jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf[tuple(slice(0, size) for size in cut[jax.tree_util.keystr(path)])],
            held.cache))
    return _rows_first(held, paged=paged)


@inference_exchanges()
def _prefilled_apart(model: nn.Module, params: Variables, pad_id: int, placement: Placement, slots: int,
                     admission: Admission, progress: Progress, lent: DecoderState | None,
                     settled: bool = False) -> tuple[DecoderState, jax.Array]:
    """The admitted rows' decoder state once their next prompt pieces ran on a mesh of their own, rows first,
    and their real slots, over caches of `slots` slots a row, in `placement`'s `groups` of that mesh: whole
    prompts over a fresh cache, as a dense admission's are (`rows_prefilled`), and pieces going on from what
    the decoding mesh `lent` of their rows (`lent_rows`, `placement.continuing`; none, each starts). Over
    pages, the rows' own make the pool the pieces read and write, and of it only those they wrote go back."""
    with bodies.settled(*(jax.tree.leaves(params) if settled else ())):
        if isinstance(placement, Dense):
            if lent is None:
                left, real = rows_prefilled(model, params, pad_id, admission, placement.plan, placement.prng,
                                            progress, placement.counted)
                return _rows_first(left), real
            rows = admission.slots.shape[0]
            own = dataclasses.replace(admission, slots=jnp.arange(rows) % (rows // placement.groups))
            left, real = _pieces_prefilled(merge_sized(model, slots), params, pad_id, placement, own,
                                           progress, _rows_first(lent, back=True), None)
            return _rows_first(left), real
        return _pages_prefilled_apart(model, params, pad_id, placement, slots, admission, progress, lent)


def _pages_prefilled_apart(model: nn.Module, params: Variables, pad_id: int, placement: Paged, slots: int,
                           admission: Admission, progress: Progress, lent: DecoderState | None
                           ) -> tuple[DecoderState, jax.Array]:
    """`_prefilled_apart` over pages: each group of rows' part of the pool the null page (`NULL_PAGE`) and
    then each row's own first `slots` slots' pages in turn, which its table names in order."""
    assert isinstance(model, Layered) and model.kv_cache.page_size is not None
    (rows, width), groups, size = admission.tables.shape, placement.groups, model.kv_cache.page_size
    each, columns = rows // groups, -(-slots // size)
    part = 1 + each * columns
    own = model.with_kv_cache(dataclasses.replace(model.kv_cache, pages=part * groups, groups=groups,
                                                  offloaded=False))
    within = jnp.arange(rows, dtype=jnp.int32) % each
    first = 1 + within[:, None] * columns
    tables = jnp.where(jnp.arange(width) < columns, first + jnp.arange(width), NULL_PAGE).astype(jnp.int32)

    going_on = None if lent is None else _rows_first(lent, paged=True, back=True)
    pooled = pooled_in(going_on)

    def pool(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array) -> jax.Array:
        if not pooled(path):
            return leaf
        axis = _pages_axis(path)
        pages = grouped(leaf, axis, groups)
        null = jnp.zeros_like(jax.lax.slice_in_dim(pages, 0, 1, axis=axis + 1))
        return jnp.concatenate([null, pages], axis=axis + 1).reshape(
            *leaf.shape[:axis], part * groups, *leaf.shape[axis + 1:])

    held = None if going_on is None else jax.tree_util.tree_map_with_path(pool, going_on)
    with reaching(columns * size):
        left, real = _pieces_prefilled(own, params, pad_id, placement,
                                       dataclasses.replace(admission, slots=within), progress, held, tables)
    # A piece of the admission's width, and what its drafter's depths write behind it, lie on a page more
    # than their slots fill, where they start in one.
    behind = chained_depths(model, placement.plan)
    chosen = _columns_written(admission, min(columns, -(-(admission.prompts.tokens.shape[1] + behind) // size)
                                             + 1), size, behind)
    places, written = jnp.where(chosen < columns, first + chosen, NULL_PAGE), pooled_in(left)

    def going(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array) -> jax.Array:
        return _pages_lent(leaf, places, groups, _pages_axis(path)) if written(path) else leaf

    return _rows_first(jax.tree_util.tree_map_with_path(going, left), paged=True), real


def lending_program(formats: Formats) -> OuterProgram:
    """The program that reads what a server's state, kept in `formats`, lends of its rows to a prefill on a
    mesh of its own (`lent_rows`)."""
    return outer_program(lent_rows, static_argnums=(0, 1, 2),
                         in_shardings=(*split_donated(formats), None, None))


def apart_program() -> OuterProgram:
    """The program a server that prefills on a mesh of its own runs there (`_prefilled_apart`)."""
    return outer_program(_prefilled_apart, static_argnums=(0, 2, 3, 4, 8))


def _continuing(decoder: DecoderState, held: Variables, fresh: Variables, admission: Admission, groups: int,
                ops: DecodeOps, *, tables: jax.Array | None = None) -> tuple[Variables, Continued | None]:
    """The cache an admission's pieces run over, each row going on from what its slot of `held` holds of it,
    or `fresh` where it starts (`continued_rows`); and what the prediction depths read of the tokens before
    each piece (`Continued`), from the slots' states in `decoder`, None where the rows draft with none."""
    def rows(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array) -> jax.Array:
        return _taken(leaf, admission.slots, groups, row_axis(path))

    drafting = bool(ops.depths)
    cache = continued_rows(held, fresh, admission.cursors, tables=tables, rows=rows,
                           ran=admission.ran if drafting else None)
    return cache, Continued.of(decoder, admission.cursors, admission.ran,
                               lambda leaf: _taken(leaf, admission.slots, groups)) if drafting else None


Placement = Dense | Paged
"""How the step program writes an admission into the resident cache."""


def _advanced(model: nn.Module, params: Variables, pad_id: int, placement: Placement, state: Slots,
              admission: Admission | None, transforms: tuple[LogitsTransform, ...],
              stopping: decoding.Finishing, grammar: Grammar | None,
              progress: Progress = END, head: int = 0) -> tuple[Slots, Draws]:
    """One iteration: admit, feed every drawing row its last draw, then every active row draws, every
    forward at the run's `progress` (`Server.progress`), each draw recording `head` of its distribution's
    likeliest tokens (`Sampling.head`).

    This is `strategies._sample_rows`'s step over rows that carry their own
    budget, so a row that stops or spends its budget goes inactive while the
    rest keep drawing; an inactive row's cache is not written. A grammar
    guides the draws as `strategies.Sample` does. The step runs the model
    before it draws: a token is fed in the step after the one that drew it,
    and a row that feeds nothing, one seated this step, keeps the logits its
    prompt left. A server drawing
    speculative blocks runs `_speculated` instead.
    """
    if placement.plan is not None:
        return _speculated(model, params, pad_id, placement, state, admission, transforms, stopping, progress,
                           head)
    mixed = admission is not None and placement.mixed
    # A row seated this iteration draws from its prompt's logits, feeding nothing, whatever its step (a
    # preempted row's runs on from its draws, which its prefill holds).
    seated = jnp.zeros_like(state.active)
    if mixed:
        assert admission is not None
        real = jnp.any(real_slots(admission.prompts.token_fields, admission.prompts.tokens.shape), axis=1)
        state, seated = _seated(state, state.decoder, real, admission, placement.groups)
    elif admission is not None:
        prefilled = placement.prefilled(model, params, pad_id, state, admission, progress)
        state, seated = _seated(state, *prefilled, admission, placement.groups)
    capacity = state.tokens.shape[1] // 2
    fed = state.active & (state.step > 0) & ~seated
    last = jnp.take_along_axis(state.tokens, (capacity + state.step - 1)[:, None], axis=1)[:, 0]
    if mixed:
        assert admission is not None
        decoder = _mixed_step(model, params, pad_id, placement, state.decoder, last, fed, admission, progress)
    else:
        ops = decode_ops(model, params, pad_id, None, progress)
        # The step owns the resident state and donates it (`_compiled`), and the token's next state replaces
        # it: each recurrent state steps in place (`donated_state`), where written apart the donated cache
        # copied it back, 4 MiB a gated delta layer a step at Qwen3.5's widths (row 14174).
        with donated_state():
            decoder = ops.advance(state.decoder, last, fed)
    if admission is not None and not mixed:
        # Only a row seated this step draws without feeding; with no admission
        # every drawing row fed, and the step's logits replace the held ones
        # whole, without a pass over every slot's vocabulary to merge them.
        decoder = dataclasses.replace(decoder, logits=jnp.where(fed[:, None], decoder.logits,
                                                                state.decoder.logits))
    view = StepState(state.tokens, state.valid, state.step, state.active,
                     jax.random.wrap_key_data(state.keys, impl=placement.prng), prompt_width=capacity,
                     budget=state.budget)
    drew = row_step(view, decoder.logits, decoding.chain(transforms, head), decoding.finish(stopping),
                    None if grammar is None else (grammar, state.automaton))
    drawn = state.active
    stopped = drawn & drew.finished.done
    committed = drew.committed
    # A row stops at its own budget here, where `Sample` scans one budget for every row.
    return (Slots(decoder, committed.tokens, committed.valid, committed.step, state.budget,
                  drawn & ~stopped & (committed.step < state.budget), state.keys,
                  state.automaton if drew.automaton is None else drew.automaton, state.passes),
            Draws(drew.token[:, None], drawn[:, None], stopped, drawn & drew.finished.ended,
                  drew.behavior[:, None], drew.raw[:, None],
                  *((None, None) if drew.head is None
                    else (drew.head.ids[:, None], drew.head.log_probs[:, None]))))


def _speculated(model: nn.Module, params: Variables, pad_id: int, placement: Placement, state: Slots,
                admission: Admission | None, transforms: tuple[LogitsTransform, ...],
                stopping: decoding.Finishing, progress: Progress = END, head: int = 0) -> tuple[Slots, Draws]:
    """One iteration of a server whose rows draw speculative blocks (`Dense.plan`): every active row drafts,
    verifies and emits a block (`block_step`) within its own budget, every forward at the run's `progress`. A
    row's cache holds every token it emitted but its last, which its block feeds before its candidates
    (`DecoderState.pending`); a seated row holds none and draws its first from the logits its prompt left.

    An admission's prompts prefill in the blocks' own verify where the placement mixes them (`_mixed_verify`),
    their rows seated once the blocks are drawn, so they draw from the next iteration on; else in a forward
    before the blocks, their rows drawing theirs beside the rest."""
    mixed = admission if placement.mixed else None
    if admission is not None and mixed is None:
        state, _ = _seated(state, *placement.prefilled(model, params, pad_id, state, admission, progress),
                           admission, placement.groups)
    plan = placement.plan
    assert plan is not None
    capacity = state.tokens.shape[1] // 2
    ops = decode_ops(model, params, pad_id, drafting_depths(model, plan), progress)
    drawn = state.active
    if mixed is not None:
        # A slot a prompt takes this step draws no block in it, whatever its last row left.
        drawn = _placed(drawn, jnp.zeros_like(mixed.final), mixed.slots, placement.groups)
        ops = dataclasses.replace(ops, verify=_mixed_verify(model, params, pad_id, placement, ops, mixed,
                                                            progress))
    view = StepState(state.tokens, state.valid, state.step, drawn,
                     jax.random.wrap_key_data(state.keys, impl=placement.prng), prompt_width=capacity,
                     budget=state.budget)
    block = block_step(state.decoder, view, jnp.zeros_like(view.active), plan, ops,
                       decoding.chain(transforms, head), decoding.finish(stopping), state.budget,
                       width=placement.width)
    kept, committed = block.kept, block.step
    draws = Draws(block.tokens, kept & drawn[:, None], drawn & block.stopped, drawn & block.terminated,
                  jnp.where(kept, block.behavior, 0.0), jnp.where(kept, block.raw, 0.0),
                  *((None, None) if block.head is None
                    else block.head.kept(kept & drawn[:, None])),
                  pending=None if block.state.pending is None else drawn & (block.state.pending >= 0),
                  acceptance=block.state.acceptance)
    following = Slots(block.state, committed.tokens, committed.valid, committed.step, state.budget,
                      committed.active, state.keys, state.automaton, state.passes)
    if mixed is not None:
        # The rows the verify made anew (`_mixed_verify`) are the slots' own once seated.
        decoder = dataclasses.replace(following.decoder, rebuilt=None)
        real = jnp.any(real_slots(mixed.prompts.token_fields, mixed.prompts.tokens.shape), axis=1)
        following, _ = _seated(following, decoder, real, mixed, placement.groups)
    return following, draws


class _Mixed(NamedTuple):
    """A mixed forward's answer (`_mixed_forward`): the scores after each token the rows fed `[rows, fed, V]`,
    the last of a row whose prompt ends in the call those after its prompt; the states of the rows' tokens
    `[rows, fed, D]` and of the pieces' `[A, W, D]`; the call's layout, and the collections it wrote."""

    logits: jax.Array
    states: tuple[jax.Array, jax.Array]
    layout: AdmittedRows
    updated: Mapping


def _scored(admission: Admission, layout: AdmittedRows) -> jax.Array:
    """The tokens of each group's flat row whose scores an admitting step reads, `[groups, group * fed]`:
    those its slots feed, but for the last of a slot whose prompt ends in one of the pieces, which feeds none
    and takes that piece's last. Scored apart from the rows', the prompts' ends were a second tile of rows
    through the output head, which reads its weights once for each: 65 rows took twice as long as 64."""
    drawn = layout.group * layout.fed

    def of_group(slots: jax.Array, final: jax.Array) -> jax.Array:
        ends = drawn + (jnp.arange(slots.shape[0]) + 1) * layout.width - 1
        own = jnp.arange(drawn).reshape(layout.group, layout.fed)
        return own.at[jnp.where(final, slots, layout.group), -1].set(ends, mode="drop").reshape(-1)

    return jax.vmap(of_group)(grouped(admission.slots, 0, layout.groups),
                              grouped(admission.final, 0, layout.groups))


def _mixed_forward(model: nn.Module, params: Variables, pad_id: int, placement: Placement,
                   decoder: DecoderState, tokens: jax.Array, live: jax.Array, admission: Admission,
                   progress: Progress = END, collections: tuple[str, ...] = ()) -> _Mixed:
    """One forward over every token an admitting step runs: the `tokens` `[rows, fed]` each slot feeds where
    `live`, then the admitted prompt pieces, left-padded, in one row a group of the slots
    (`dew.nn.inputs.Admitted`), which lies where its group's slots do, writing the cache and the
    `collections` named. The projections read their weights once for both, where a prefill of
    its own read them a second time. A piece continuing its row (a paged cache's shared prefix, a chunked
    prompt) reads the row's earlier keys."""
    prompts, fields = admission.prompts.tokens, admission.prompts.token_fields
    valid = real_slots(fields, prompts.shape)
    rows, fed = tokens.shape
    admitted = Admitted(slots=admission.slots, cursors=admission.cursors,
                        tables=admission.tables if isinstance(placement, Paged) else None,
                        continuing=placement.continuing, fed=fed, groups=placement.groups,
                        keys=rounding_keys(jax.random.wrap_key_data(admission.keys, impl=placement.prng)))
    layout = AdmittedRows(admitted, rows, prompts.shape[1])
    flat = layout.joined(jnp.where(live, tokens, pad_id), jnp.where(valid, prompts, pad_id))
    # Each row's count of a looped model's passes where the step runs them (`Dense.counted`), an admitted
    # row's its request's: each token at its row's (`loop_window.counted_passes`).
    counts = (None if decoder.passes is None else jax.tree.map(
        lambda held: layout.seated(held, admission.passes), decoder.passes))

    def grouped(name: str) -> jax.Array | None:
        """The pieces' tokens' `name` groups (`kv_cache.GROUPS`, image or block) where they carry them, -1 at
        the rows' tokens and at padding, as a prefill of their own reads them; None where they carry none,
        the model's own default."""
        if name not in fields:
            return None
        return layout.joined(jnp.full((rows, fed), -1, jnp.int32),
                             jnp.where(valid, jnp.asarray(fields[name], jnp.int32), -1))

    (states, logits), updated = model.apply(
        {**params, "cache": decoder.cache}, flat, _scored(admission, layout), decode=True,
        coordinates=coordinates(flat.shape, valid=layout.joined(live, valid)),
        image_groups=grouped("image_groups"), block_groups=grouped("block_groups"), admitted=admitted,
        mutable=["cache", *collections],
        method="states_and_logits_at", **progressed(model, progress), **counted(counts))
    return _Mixed(logits.reshape(rows, fed, -1), layout.apart(states), layout, updated)


def _mixed_step(model: nn.Module, params: Variables, pad_id: int, placement: Placement, decoder: DecoderState,
                last: jax.Array, fed: jax.Array, admission: Admission, progress: Progress = END
                ) -> DecoderState:
    """The admitting step's one forward (`_mixed_forward`) where each row draws a token a step: each slot's
    last draw where it feeds, beside the admitted prompt pieces. A fed row's logits are its token's, those of
    a row whose prompt ends its last piece's, and any other draws nothing before it feeds or ends."""
    ran = _mixed_forward(model, params, pad_id, placement, decoder, last[:, None], fed[:, None], admission,
                         progress)
    return dataclasses.replace(decoder, cache=ran.updated["cache"], logits=ran.logits[:, 0])


class _Lanes(NamedTuple):
    """How the pieces of an admission laid in lanes follow each other (`StepSizes.lane`), group by group."""

    follows: jax.Array
    """Whether each piece goes on from the one before it in the call, its prompt's next lane."""
    last: jax.Array
    """Each piece's slot where it is its slot's last in the call, the group's size elsewhere: a slot keeps
    what that one leaves."""
    groups: int

    @classmethod
    def of(cls, slots: jax.Array, group: int, groups: int) -> _Lanes:
        """Those of an admission of pieces at `slots`, over `groups` groups of `group` rows each."""
        each, none = grouped(slots, 0, groups), jnp.zeros((groups, 1), bool)
        follows = (each[:, 1:] == each[:, :-1]) & (each[:, 1:] < group)
        last = jnp.where(jnp.concatenate([follows, none], axis=1), group, each)
        return cls(jnp.concatenate([none, follows], axis=1).reshape(-1), last.reshape(-1), groups)

    def chained(self, left: jax.Array, held: jax.Array) -> jax.Array:
        """What stands before each piece: what the one before it `left` where it follows that, else what its
        slot `held`."""
        before = jnp.roll(grouped(left, 0, self.groups), 1, axis=1).reshape(left.shape)
        return jnp.where(self.follows.reshape(-1, *(1,) * (left.ndim - 1)), before, held)

    def cursors(self, cache: Variables, cursors: jax.Array) -> Variables:
        """A drafter's `cache` over the pieces, each that follows another at the cursors that one leaves: its
        prompt's tokens before it (`cursors`), but as many as a depth's keys lie behind its row, one for each
        depth to its own (`chained_depths`)."""
        def behind(path: tuple[jax.tree_util.KeyEntry, ...]) -> jax.Array:
            named = (group_layers(key.key, DEPTHS) for key in path
                     if isinstance(key, jax.tree_util.DictKey) and isinstance(key.key, str))
            depths = next(filter(None, named), None)
            if depths is None:
                return jnp.int32(0)
            return jnp.asarray(depths, jnp.int32).reshape(-1, *(1,) * row_axis(path)) + 1

        return jax.tree_util.tree_map_with_path(
            lambda path, leaf: jnp.where(self.follows, cursors - behind(path), leaf)
            if leaf_name(path) in ROW_CURSORS else leaf, cache)


def _mixed_verify(model: nn.Module, params: Variables, pad_id: int, placement: Placement, ops: DecodeOps,
                  admission: Admission, progress: Progress = END) -> Verify:
    """`ops`' verify of the rows' speculative blocks with `admission`'s prompts prefilled in the same forward
    (`_mixed_forward`). The state it leaves holds each admitted slot as its prompt's own prefill leaves it,
    its drafter's part among it (`_drafting_admitted`), and names the slot rebuilt (`DecoderState.rebuilt`):
    the block's commit, which puts back the rows that kept no token, keeps such a row whole."""
    def verify(state: DecoderState, tokens: jax.Array, valid: jax.Array, /, *, rebuilds: bool = True,
               tree: TreeBlock | None = None, staging: bool = False
               ) -> tuple[DecoderState, jax.Array, jax.Array | None]:
        assert staging and tree is None, "a mixed step verifies chains, each token's state kept"
        with staged():
            ran = _mixed_forward(model, params, pad_id, placement, state, tokens, valid, admission, progress,
                                 (STAGED, *(["embeddings"] if ops.depths else []),
                                  *(["prediction_inputs"] if ops.record is not None else [])))
        states = ran.states
        if ops.record is not None:
            states = ran.layout.apart(drafter_context(model, params, ran.updated))
        lanes = None if admission.places is None else _Lanes.of(
            admission.slots, tokens.shape[0] // placement.groups, placement.groups)
        cache, seated = _drafting_admitted(model, params, pad_id, placement, admission, state, ran, states[1],
                                           progress, lanes)

        def place(rows: jax.Array, prompted: jax.Array) -> jax.Array:
            return _placed(rows, prompted, admission.slots if lanes is None else lanes.last, placement.groups)

        assert seated.hidden is not None, "a model that returns its states holds its last one"
        left = dataclasses.replace(
            state, cache=cache, logits=ran.logits[:, -1],
            hidden=place(states[0][:, -1], seated.hidden),
            drafts=tuple(map(place, state.drafts, seated.drafts)), staged=ran.updated.get(STAGED, {}),
            rebuilt=ran.layout.seated(jnp.zeros(tokens.shape[0], bool), jnp.ones_like(admission.final)))
        return left, ran.logits, states[0]

    return verify


def _drafting_admitted(model: nn.Module, params: Variables, pad_id: int, placement: Placement,
                       admission: Admission, before: DecoderState, ran: _Mixed, states: jax.Array,
                       progress: Progress, lanes: _Lanes | None) -> tuple[Variables, DecoderState]:
    """The cache a mixed forward from `before` left (`ran`) with the admitted rows' drafting state in their
    slots, and the admitted rows' own decoder state: their drafter's caches seeded over the prompts from the
    pieces' `states` as a prefill of their own seeds them (`drafting_seeded`), over fresh rows at the prompts'
    width; or, where a piece may go on from others, over a paged cache's pages their tables name, or a dense
    row's own slots. In `lanes` a piece goes on from what the one before it leaves in this call, whose keys
    the pages they share hold as it reads them, and its slot keeps what its last piece leaves."""
    cache, paged = ran.updated["cache"], isinstance(placement, Paged)
    continuing = paged or placement.continuing
    pieces, width = admission.prompts.tokens.shape
    # A dense row's leaves merge into the resident cache's first slots, as its prefill's do (`_placed`).
    own = model if continuing else merge_sized(model, width)
    ops = decode_ops(own, params, pad_id, drafting_depths(model, placement.plan), progress)
    fresh = flatten_dict(drafting_cache(own, params, pieces, ops.depths, ops.record is not None))
    resident = flatten_dict(cache)
    held = unflatten_dict({path: resident[path] for path in fresh})
    keys = ran.layout.admitted.keys
    assert keys is not None, "a mixed step carries its requests' keys"
    opened = with_rounding_keys(offloaded_like(own, unflatten_dict(fresh)), keys)
    opened, continued = (opened, None) if not continuing else _continuing(
        before, held, opened, admission, placement.groups, ops, tables=admission.tables if paged else None)
    if lanes is not None:
        assert paged, "a piece reads the one before it from the pages both name"
        opened = lanes.cursors(opened, admission.cursors)
        continued = None if continued is None else continued._replace(chained=lanes.chained)
    embeddings = sown_embeddings(ran.updated)
    # A drafter reads its prompts' states alone: their ends are scored in their slots' rows (`_scored`).
    unscored = jnp.zeros((pieces, 0), before.logits.dtype)
    seated = drafting_seeded(
        ops, DecoderState(opened, unscored, hidden=states[:, -1]), states,
        None if embeddings is None else ran.layout.apart(embeddings)[1],
        real_slots(admission.prompts.token_fields, (pieces, width)), continued=continued)
    pooled = pooled_in(held)
    drafted = jax.tree_util.tree_map_with_path(
        lambda path, rows, prompted: prompted if paged and pooled(path) else _placed(
            rows, prompted, admission.slots if lanes is None else lanes.last, placement.groups,
            row_axis(path)), held, seated.cache)
    return unflatten_dict({**resident, **flatten_dict(drafted)}), seated


def _admitted_alone(model: nn.Module, params: Variables, pad_id: int, placement: Placement, state: Slots,
                    admission: Admission, progress: Progress) -> Slots:
    """`state` with `admission`'s prompt pieces in their rows and no iteration run (`Dense.alone`): what the
    pieces that end no prompt leave where no row draws, so none drafts, verifies or draws over rows that
    keep nothing. Pages take them in a forward of their own; a dense cache, whose pieces go on in the mixed
    forward alone, beside one padding token a row, every row but theirs left as it was."""
    if isinstance(placement, Paged) or admission.prefilled is not None:
        prefilled = placement.prefilled(model, params, pad_id, state, admission, progress)
        return _seated(state, *prefilled, admission, placement.groups)[0]
    decoder, held = state.decoder, jnp.zeros_like(state.active)
    blank = jnp.full(held.shape, pad_id, state.tokens.dtype)
    if placement.plan is None:
        decoder = _mixed_step(model, params, pad_id, placement, decoder, blank, held, admission, progress)
    else:
        ops = decode_ops(model, params, pad_id, drafting_depths(model, placement.plan), progress)
        verify = _mixed_verify(model, params, pad_id, placement, ops, admission, progress)
        after, _, _ = verify(decoder, blank[:, None], held[:, None], staging=True)
        assert ops.commit is not None and after.rebuilt is not None, "a mixed verify names the rows it admits"
        # A row that feeds nothing keeps its caches (`DecodeOps.commit`), its scores and its last state.
        ours = after.rebuilt[:, None]
        logits, hidden = jax.tree.map(lambda new, old: jnp.where(ours, new, old),
                                      (after.logits, after.hidden), (decoder.logits, decoder.hidden))
        decoder = dataclasses.replace(ops.commit(decoder, after, jnp.zeros(held.shape, jnp.int32)),
                                      rebuilt=None, logits=logits, hidden=hidden)
    real = jnp.any(real_slots(admission.prompts.token_fields, admission.prompts.tokens.shape), axis=1)
    return _seated(state, decoder, real, admission, placement.groups)[0]


def mixed_refusal(model: nn.Module, shapes: Slots, placement: Placement) -> str | None:
    """Why a server's admitting step keeps the prompts' prefill in a forward
    of its own, or None when one mixed forward (`_mixed_forward`) runs the model
    as the two would. The model answers for its layers (`Serving`), and one
    that does not keeps the two forwards; the placement answers for the rest."""
    if adapter_names(model):
        return ("its rows run their own adapters (an adapter set), and the mixed forward packs a group's in "
                "one row")
    if not isinstance(model, Serving):
        return f"{type(model).__name__} does not say its layers run a mixed step (Serving)"
    refusal = model.mixed_admission_refusal()
    if refusal is not None:
        return refusal
    if shapes.decoder.positions is not None:
        return "its rows carry their own rotary positions"
    return None


def _layer_alike(path: tuple[jax.tree_util.KeyEntry, ...]) -> tuple[tuple[str, ...], tuple[int, ...]] | None:
    """What the layers of a stack hold alike at `path` (`LAYERS_ALIKE`), its layer unnamed, and that layer:
    one name for the same leaf of each layer that lies on its own. None for a leaf of a layer's own, and for
    one of a run's bank, which holds its layers' beside each other. A loop's later passes lie as layers past
    the stack's own (`looping.pass_entries`), and one past a row's count holds what the row last ran of it."""
    if leaf_name(path) not in LAYERS_ALIKE:
        return None
    layers = [layer_index(key.key) if isinstance(key, jax.tree_util.DictKey) and isinstance(key.key, str)
              else None for key in path]
    numbered = tuple(layer for layer in layers if layer is not None)
    return (tuple("*" if layer is not None else str(key) for key, layer in zip(path, layers, strict=True)),
            numbered) if numbered else None


def split_donated(state: Slots) -> tuple[Slots, Slots]:
    """Split the state into the matrices a step donates and the vectors it rewrites.

    XLA copies a donated buffer whose old value is still read after the output
    is written, which is true of every cursor, step count and active flag. So
    only the matrices are donated; the vectors get fresh buffers. Each half
    holds None where the other holds the leaf, and `joined` recombines them.
    What its layers hold alike (`_layer_alike`: the rows' counts of tokens and
    their page tables) is kept once, so a call passes one whatever the layers,
    and works out its tokens' places from it once: the lowest layer's, which
    every row runs, where a loop's later pass may lie past a row's count.
    A `Formats` tree splits the same way, by the rank each layout describes.
    """
    def matrix(leaf: jax.Array | Format) -> bool:
        if isinstance(leaf, Format):
            return isinstance(leaf.layout, Layout) and len(leaf.layout.major_to_minor) >= 2
        return leaf.ndim >= 2

    lowest: dict[tuple[str, ...], tuple[int, ...]] = {}
    for path, _ in jax.tree_util.tree_leaves_with_path(state):
        if (alike := _layer_alike(path)) is not None:
            lowest[alike[0]] = min(lowest.get(*alike), alike[1])

    def once(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array | Format) -> jax.Array | Format | None:
        alike = _layer_alike(path)
        return leaf if alike is None or lowest[alike[0]] == alike[1] else None

    kept = jax.tree_util.tree_map_with_path(once, state)
    return (jax.tree.map(lambda leaf: leaf if matrix(leaf) else None, kept),
            jax.tree.map(lambda leaf: None if matrix(leaf) else leaf, kept))


def _with_counts(state: Slots, counts: CheckedPasses | None) -> Slots:
    """`state` with `counts` its decoder state's rows' counts of a looped model's passes
    (`DecoderState.passes`)."""
    return dataclasses.replace(state, decoder=dataclasses.replace(state.decoder, passes=counts))


def joined(resident: Slots, carried: Slots) -> Slots:
    """The state whose halves `split_donated` made, each layer holding what it kept once for all of them."""
    def absent(leaf) -> bool:
        return leaf is None

    state = jax.tree.map(lambda held, other: other if held is None else held, resident, carried,
                         is_leaf=absent)
    kept = {alike[0]: leaf for path, leaf in jax.tree_util.tree_leaves_with_path(state)
            if (alike := _layer_alike(path)) is not None}
    return jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf if (alike := _layer_alike(path)) is None else kept[alike[0]], state,
        is_leaf=absent)


def _row_leaves(state: Slots, run: Callable[..., jax.Array], *others: Slots) -> Slots:
    """`state` with `run(axis, leaf, *others')` of each leaf that lies by rows, `axis` the one its rows are on
    (`row_axis`), and a pool's leaves, every row's (`pooled_in`), the last given tree's."""
    pooled = pooled_in(state)

    def taken(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array, *rest: jax.Array) -> jax.Array:
        return (leaf, *rest)[-1] if pooled(path) else run(row_axis(path), leaf, *rest)

    return jax.tree_util.tree_map_with_path(taken, state, *others)


def _running(state: Slots, count: int | None, groups: int) -> Slots:
    """The state of the rows a step runs (`Paged.rows`), the first `count` of each group's, over the whole
    pool; every row's, as it lies, where None."""
    return state if count is None else _row_leaves(state, lambda axis, leaf: jax.lax.slice_in_dim(
        grouped(leaf, axis, groups), 0, count, axis=axis + 1).reshape(
            *leaf.shape[:axis], groups * count, *leaf.shape[axis + 1:]))


def _put_back(state: Slots, ran: Slots, count: int | None, groups: int) -> Slots:
    """`state` with the rows a step `ran` (`_running`) where they lay, every other row's as it was."""
    return ran if count is None else _row_leaves(state, lambda axis, leaf, rows: (
        jax.lax.dynamic_update_slice_in_dim(grouped(leaf, axis, groups), grouped(rows, axis, groups), 0,
                                            axis + 1).reshape(leaf.shape)), ran)


@inference_exchanges()
def _stepped(model: nn.Module, params: Variables, pad_id: int, placement: Placement, steps: int,
             resident: Slots, carried: Slots,
             admission: Admission | None, transforms: tuple[LogitsTransform, ...],
             stopping: decoding.Finishing, grammar: Grammar | None, progress: Progress, head: int = 0,
             settled: bool = False) -> tuple[checkify.Error, tuple[Slots, Slots, Told]]:
    """Run `steps` iterations of `_advanced` over a split state, carrying their device checks as a value,
    at the run's `progress`, an input like the weights, so a server serves each version it loads at its
    own without a compile of its own.

    A step that takes an admission runs one; a decoding step's are one loop on
    the device, its count the program's own (`StepSizes.iterations`), so no
    iteration waits for the host and the model is compiled once. The draws come
    back stacked `[steps, slots, emitted]` (a token, or a speculative block's
    slots, an iteration) in one array (`Told`), and the host throws the error
    when it reads them, one call later. The state comes back split as it went
    in.

    Each iteration checks its own draws; the iterations' errors come out of
    the loop as values and meet in one after it, the last iteration's first,
    as JAX raises the last of several (`checkify.check_error`), so the host
    reads the earliest failure.

    With `settled` the step states its weights settled (`bodies.settled`): no launch of it or of the
    step before it writes them, so a dependent launch reads its matrix ahead of its wait
    (`settled_executable`), a static argument by its place (a jit placing its inputs takes none by name).
    Every read of the cache takes each row's first `placement.reach` slots (`reaching`), the bucket of the
    slots its rows hold once it runs. A placement that admits `alone` runs no iteration and draws None. One
    that runs `placement.rows` of each group draws those rows' alone, `[steps, groups * rows, emitted]`.
    """
    with bodies.settled(*(jax.tree.leaves(params) if settled else ())), reaching(placement.reach):

        def advanced(state: Slots, admission: Admission | None) -> tuple[checkify.Error, tuple[Slots, Draws]]:
            def iterated(state: Slots, admission: Admission | None) -> tuple[Slots, Draws]:
                # Each row's count on its decoder state for the iteration's forwards where they run it
                # (`DecoderState.passes`), its slot's (`Slots.passes`) between iterations.
                counts = _checked(model, placement.plan, state.passes) if placement.counted else None
                state, draws = _advanced(model, params, pad_id, placement, _with_counts(state, counts),
                                         admission, transforms, stopping, grammar, progress, head)
                return _with_counts(state, None), draws
            return checkify.checkify(iterated, errors=checkify.user_checks)(state, admission)

        if placement.alone:
            assert admission is not None, "a step of no admission runs its iterations"

            def admitted(state: Slots) -> Slots:
                counts = _checked(model, placement.plan, state.passes) if placement.counted else None
                return _with_counts(_admitted_alone(model, params, pad_id, placement, _with_counts(
                    state, counts), admission, progress), None)

            error, state = checkify.checkify(admitted, errors=checkify.user_checks)(joined(resident, carried))
            return error, (*split_donated(state), Told.of(None, error))
        whole = joined(resident, carried)
        if admission is not None and placement.rows is not None:
            # An unused row of the admission names a slot past the rows its group runs, as past them all.
            admission = dataclasses.replace(admission, slots=jnp.minimum(admission.slots, placement.rows))
        state = _running(whole, placement.rows, placement.groups)
        if steps == 1:
            error, (state, draws) = advanced(state, admission)
            draws = jax.tree.map(lambda leaf: leaf[None], draws)
        else:
            assert admission is None, "a step that admits prompts runs one iteration"

            def following(halves: tuple[Slots, Slots], _: None
                          ) -> tuple[tuple[Slots, Slots], tuple[checkify.Error, Draws]]:
                error, (state, draws) = advanced(joined(*halves), None)
                return split_donated(state), (error, draws)

            halves, (errors, draws) = jax.lax.scan(following, split_donated(state), length=steps)
            state = joined(*halves)
            error, _ = checkify.checkify(checkify.check_error, errors=checkify.user_checks)(
                jax.tree.map(lambda leaf: leaf[::-1], errors))
        state = _put_back(whole, state, placement.rows, placement.groups)
        return error, (*split_donated(state), Told.of(draws, error))


Formats = Slots
"""A `Slots` whose leaves are `Format`s: the resident layout of each leaf."""


def _bound_weights(compiled: jax.stages.Compiled, params: Variables) -> jax.stages.Compiled:
    """Bind a server's immutable parameter prefix in JAX's compiled-call ABI.

    JAX places constant arguments against the physical layouts once, then
    validates the full call on the first invocation. Subsequent C++ dispatch
    needs layout checks only on dynamic inputs. The original executable and
    its cache entry remain available to other servers and snapshots.
    """
    call = compiled._params
    prefix = [*call.const_args, *jax.tree.leaves(params)]
    executable = call.executable
    descriptor = executable._unloaded_executable if isinstance(executable, pxla.MeshExecutable) else None
    if descriptor is None:
        raise TypeError(f"a server binds its weights into a mesh executable's dispatch, not "
                        f"{type(executable).__name__}'s")
    dynamic = descriptor.dispatch_in_layouts[len(prefix):]
    dispatch = dataclasses.replace(descriptor, dispatch_in_layouts=(None,) * len(prefix) + tuple(dynamic))
    args, kwargs = compiled.args_info
    return jax.stages.Compiled(dispatch.load(), prefix, (args[1:], kwargs), compiled.out_tree,
                               call.no_kwargs, in_types=call.in_types, out_types=call.out_types)


type Bindings = dict[jax.stages.Compiled, jax.stages.Compiled]


def _invoke(program: OuterProgram, compiled: jax.stages.Compiled, bindings: Bindings | None,
            arguments: tuple, settled: bool):
    """Share one bound call per executable across steps using this snapshot: the weights the first of
    `arguments` that are not static (`OuterProgram.numbers`)."""
    params, *dynamic = (given for at, given in enumerate(arguments) if at not in program.numbers)
    given = (*arguments, settled)
    if bindings is None:
        return program.invoked(compiled, given, {}, params, *dynamic)
    if (bound := bindings.get(compiled)) is None:
        bound = bindings[compiled] = _bound_weights(compiled, params)
    return program.invoke_with(compiled, given, {}, lambda: bound(*dynamic))


def state_shardings(mesh: Mesh | None, state: Slots, *, offloaded: bool = False) -> Slots:
    """Where each leaf of the resident state lives: `state` with a sharding at every leaf, an offloaded
    pool's (`KVCache.offloaded`) in pinned host memory.

    Every leaf holds one row per slot on axis zero (`activation_batch`),
    except a paged cache's pool, `[kv_heads, pages, page_size, ...]`, whose
    `pages` split over the same axes, one part per group of rows, and a cache
    leaf under a run's bank, whose layers come first, whole (`row_axis`). Keys,
    values and their scales keep their heads where the key and value
    projections leave them (`activation_kv`), and the logits their
    vocabulary (`activation_vocab`), as a row's cross-attention keys and
    values keep theirs. `state` is abstract: only its shapes are read.
    """
    pooled = pooled_in(state.decoder.cache)

    def kept(path: tuple[jax.tree_util.KeyEntry, ...], sharding: Sharding) -> Sharding:
        home = offloaded and leaf_name(path) in POOLED
        return sharding.with_memory_kind("pinned_host") if home else sharding

    if mesh is None:
        device = default_placement()
        # An offloaded pool's on a mesh of the one device, whose sharding's memory kind a trace reads
        # (`resident_formats`), as a single device's is not.
        alone = NamedSharding(Mesh(np.asarray(list(device.device_set)), ("rows",)), PartitionSpec())
        rows = jax.tree.map(lambda _: device, state)
        return rows.replace(decoder=rows.decoder.replace(cache=jax.tree_util.tree_map_with_path(
            lambda path, sharding: kept(path, alone) if offloaded and leaf_name(path) in POOLED else sharding,
            rows.decoder.cache)))

    def placed(leaf: jax.ShapeDtypeStruct | jax.Array, *names: str | None) -> NamedSharding:
        axes = (*names, *(None,) * (leaf.ndim - len(names)))
        return NamedSharding(mesh, logical_spec(axes, leaf.shape, mesh=mesh))

    def cached(
        path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.ShapeDtypeStruct | jax.Array
    ) -> NamedSharding:
        # A run's bank holds its layers first, each layer's axes after them, whole (`row_axis`).
        layers = (None,) * row_axis(path)
        if leaf_name(path) in (CROSS_KEY, CROSS_VALUE):
            # A row's context keys and values, its heads where the key and value projections leave them.
            return placed(leaf, *layers, "activation_batch", None, "activation_kv")
        if leaf_name(path) not in POOLED:
            return placed(leaf, *layers, "activation_batch")
        if pooled(path):
            return placed(leaf, *layers, "activation_kv", "pages")
        if leaf_name(path) in SLOT_LEAVES:
            # A dense row's slot leaf, `[rows, entries, *shape]` (`SlotLeaf`): its entries hold no heads.
            return placed(leaf, *layers, "activation_batch")
        if leaf_name(path) in SCALES:
            # A dense cache's scales head-major, `[rows, heads, capacity]`
            # (`dew.nn.kv_cache.scale_shape`).
            return placed(leaf, *layers, "activation_batch", "activation_kv")
        return placed(leaf, *layers, "activation_batch", None, "activation_kv")

    rows = jax.tree.map(lambda leaf: placed(leaf, "activation_batch"), state)
    return rows.replace(decoder=rows.decoder.replace(
        cache=jax.tree_util.tree_map_with_path(
            lambda path, leaf: kept(path, cached(path, leaf)), state.decoder.cache),
        logits=placed(state.decoder.logits, "activation_batch", "activation_vocab")))


def _compiled(resident: Formats, carried: Formats, rows: NamedSharding | None,
              options: Mapping[str, Option] | None = None) -> OuterProgram:
    """The step program over a state split into resident and carried halves, an outer program
    (`dew.nn.kernels.options.program`, one for every layout, placement and options).

    The matrix half is donated so XLA updates the cache in place instead of
    copying it. `rows` places every leaf of an admission, whose rows come
    group by group, the way the slots are placed (a prefilled admission's state
    rows first, `_rows_first`); None leaves them where they are. `options` are
    the program's own XLA options beside the run's
    (`decode_programs`: the opened `dew.nn.kernels.options.compiler_options`,
    and the admitting step's); pass XLA_FLAGS to change the backend's
    defaults. See docs/performance.md for the measurements.
    """
    # JAX places constants as a contiguous prefix. Keep unused weights in
    # the ABI even when one branch reads only some of a model's matrices.
    return outer_program(_stepped, step=options, static_argnums=(0, 2, 3, 4, 12, 13), donate_argnums=(5,),
                         keep_unused=True,
                         in_shardings=(None, resident, carried, rows, None, None, None, None),
                         out_shardings=(None, (resident, carried, None)))


def resident_formats(model: nn.Module, params: Variables, pad_id: int, placement: Placement, steps: int,
                      state: Slots, shardings: Slots, rows: NamedSharding | None,
                      transforms: tuple[LogitsTransform, ...], stopping: decoding.Finishing,
                      grammar: Grammar | None, progress: Progress, head: int = 0, *,
                      pooled: bool = False, bindings: Bindings | None = None,
                      settling: Settling | None = None) -> tuple[Formats, Step | None, float]:
    """Choose the memory layout the resident state keeps, by asking XLA for it, the decode-only
    step that chose it where it takes the state in that layout, and the seconds making it took: here, or in
    the process that kept it for this one, which only reads it (`telemetry.compiles.making`).

    The attention dot reads the cached keys and values with the slot axis
    minor. Across a jit boundary an array is row-major unless a layout is
    given, which would transpose the whole cache twice per layer. So the
    decode-only step is compiled once with layouts left to XLA, and the
    output formats it chose become the format every step takes and returns.
    Where that compile also reads its state in those formats, it is the
    decode step itself (`_reusable`), so a server compiles its largest program
    once, not again at the formats (`decode_programs`); else None.
    `state` is abstract: choosing the layout allocates nothing. `shardings`
    places each leaf (`state_shardings`).
    """
    resident, carried = split_donated(state)

    def automatic(half: Slots) -> Formats:
        return jax.tree.map(lambda leaf, sharding: None if leaf is None else Format(Layout.AUTO, sharding),
                            half, shardings, is_leaf=lambda leaf: leaf is None)

    def abstract(half: Slots) -> Slots:
        # Each leaf where it lies, an offloaded pool's in host memory, which the trace reads it as.
        return jax.tree.map(lambda leaf, sharding: None if leaf is None else jax.ShapeDtypeStruct(
            leaf.shape, leaf.dtype, sharding=sharding), half, shardings, is_leaf=lambda leaf: leaf is None)

    program = _compiled(automatic(resident), automatic(carried), rows, compiler_options() or None)
    arguments = (model, params, pad_id, placement, steps, abstract(resident), abstract(carried), None,
                 transforms, stopping, grammar, progress, head)
    from dew.nn.kernels import tuning_run

    # Compile the settled tuned lowering directly at the agreed boundary (`collective=pooled` so single-
    # process servers under jax.distributed never enter a pool-wide collective; row 18968).
    with making() as program_made:
        compiled, settled = settled_executable(
            functools.partial(tuning_run.tuned_compiled, program, collective=pooled), arguments,
            settling=settling)
    formats = joined(*compiled.output_formats[1][:2])
    return formats, _reusable(program, compiled, settled, formats, bindings), program_made.seconds


type Step = Callable[..., tuple[checkify.Error, tuple[Slots, Slots, Told]]]
"""A step program as a server calls it: `_stepped`'s arguments, the static ones among them."""


def _reusable(program: OuterProgram, compiled: jax.stages.Compiled, settled: bool, formats: Formats,
              bindings: Bindings | None = None) -> Step | None:
    """`compiled`, `program`'s layout-choosing decode step, as a `Step`, where it reads every leaf of the
    state in `formats` (an input left at the default layout reads a row-major leaf as one), so it takes the
    state its own outputs leave; else None. An executable takes its jit's dynamic arguments alone, so
    the static ones, the same every call of one server, are dropped; each call runs inside the `running`
    blocks it runs in, as `Dispatched`'s (`OuterProgram.ran`), `settled` whether it states its weights
    settled (`settled_executable`)."""
    resident, carried = compiled.input_formats[0][1:3]

    def read_as_left(taken: Format | None, left: Format | None) -> bool:
        if taken is None or left is None:
            return taken is left
        layout = taken.layout
        if layout is None:
            # An input at the default layout: row-major, which a left layout matches if it is.
            return isinstance(left.layout, Layout) and left.layout.major_to_minor == tuple(
                range(len(left.layout.major_to_minor))) and not left.layout.tiling
        return layout == left.layout

    taken = jax.tree.leaves(joined(resident, carried), is_leaf=lambda leaf: leaf is None)
    left = jax.tree.leaves(formats, is_leaf=lambda leaf: leaf is None)
    if len(taken) != len(left) or not all(map(read_as_left, taken, left)):
        return None

    def step(model, params, pad_id, placement, steps, resident, carried, admission, transforms, stopping,
             grammar, progress, head=0):
        arguments = (model, params, pad_id, placement, steps, resident, carried, admission, transforms,
                     stopping, grammar, progress, head)
        return _invoke(program, compiled, bindings, arguments, settled)
    return step


@dataclasses.dataclass
class Settling:
    """Whether the next of a server's steps of a kind, decoding or admitting, compiles stating its weights
    settled (`settled_executable`): each does until XLA writes a weight before some launch of one reads it.
    The kind's steps launch the same products over the same weights, so what XLA lays or moves in one it does
    in the next, and those after compile once, stating none: each compiled twice, its first program thrown
    away. A server over several processes learns nothing (`learns`), as its compiles behind the steps end
    sooner on one process than on another, which would then compile another program than its peers."""

    learns: bool = True
    stated: bool = True

    def refused(self) -> None:
        """A step's compile wrote a weight before a launch read it."""
        self.stated = self.stated and not self.learns


def settled_executable(compiled_by: Callable[..., jax.stages.Compiled], arguments: tuple, *,
                       settling: Settling | None = None) -> tuple[jax.stages.Compiled, bool]:
    """The executable `compiled_by` compiles of a server's step (`OuterProgram.executable`, `compiled`) at
    `arguments` (`_stepped`'s), stating its weights settled
    (`bodies.settled`: each kernel reading one as its matrix copies its first stages before its launch's
    wait, the step's projections' weight streams beside the launch before them, row 17550) where its compile
    writes none of them first (`compiling.settled_reads`: no layout's copy, resharding or output over a
    weight); else, the refusal logged, its executable stating none, as does each of its kind the server
    compiles from then on (`settling`). The executable and whether it states them, its experts' tokens
    exchanged as inference does."""
    settling = Settling() if settling is None else settling
    # `_stepped`'s last static argument, whether its weights are stated settled.
    stated, unstated = (*arguments, True), (*arguments, False)
    with inference_exchanges():
        if not settling.stated:
            return compiled_by(*unstated), False
        compiled = compiled_by(*stated)
        try:
            compiling.settled_reads(compiled)
        except compiling.SettledWritten as written:
            # Its text: a log that keeps its records would keep the exception's frames, and their arrays.
            _log.warning("a serving step reads its weights after each launch's wait: %s", str(written))
            settling.refused()
            return compiled_by(*unstated), False
        return compiled, True


def row_states(cache) -> Callable[[tuple[jax.tree_util.KeyEntry, ...]], bool]:
    """Whether the leaf of a decoder `cache` at a path is a row's own state, which its prompt leaves in the
    row's slot (a recurrent mixer's memory and conv tail, latent attention's index keys, a block drafter's
    window ring): any leaf but the paged pool's, its table, a row's cursors and a cross-attention layer's
    context."""
    pooled = pooled_in(cache)
    return lambda path: not pooled(path) and leaf_name(path) not in {TABLE} | ROW_CURSORS | CROSS_CACHE


def prefix_rows(decoder: DecoderState) -> Variables:
    """What a prefix's pages leave out of the rows that read it, by the decoder state's field, None in the
    place of every other leaf: each row state leaf of the cache (`row_states`), and where the rows draft
    speculative blocks, the drafter's last states (`DecoderState.hidden`, `drafts`) and every cursor, a
    prediction depth's holding fewer tokens than its row (`dew.sampling.text.Continued`)."""
    drafting = decoder.pending is not None
    fields = {"cache": decoder.cache, **({"hidden": decoder.hidden, "drafts": decoder.drafts}
                                         if drafting else {})}
    own = row_states(fields)

    def kept(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array) -> jax.Array | None:
        return leaf if own(path) or (drafting and leaf_name(path) in ROW_CURSORS) else None

    return jax.tree_util.tree_map_with_path(kept, fields)


def state_store(decoder: DecoderState, entries: int) -> Variables:
    """The shapes of the store that keeps `entries` prefixes' states beside `decoder`, arrays or placed
    shapes: what each row leaves out of its pages (`prefix_rows`), lying as the rows do, each leaf's slot
    axis the entries. A server opens it (`Server._keep_states`), and sizes its pool by the room beside it
    (`Programs.fitted`)."""
    def stored(path: tuple[jax.tree_util.KeyEntry, ...],
               leaf: jax.Array | jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
        # Each entry where a slot's row is: a run's bank holds its layers first (`row_axis`).
        axis = row_axis(path)
        return jax.ShapeDtypeStruct((*leaf.shape[:axis], entries, *leaf.shape[axis + 1:]), leaf.dtype,
                                    sharding=leaf.sharding)

    return jax.tree_util.tree_map_with_path(stored, prefix_rows(decoder))


def _rows_set(held: Variables, places: jax.Array, rows: Variables, taken: jax.Array) -> Variables:
    """`held` with its `places` set to the rows `taken` of `rows`, a tree alike, each `[groups, count]` of
    each group's part (`_placed`, `_taken`), a place past the part dropped: a run's bank holds its layers
    first in both (`row_axis`)."""
    def moved(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array, given: jax.Array) -> jax.Array:
        axis, groups = row_axis(path), len(places)
        return _placed(leaf, _taken(given, taken.reshape(-1), groups, axis), places.reshape(-1), groups, axis)

    return jax.tree_util.tree_map_with_path(moved, held, rows)


def _restored(resident: Slots, carried: Slots, states: Variables, slots: jax.Array,
              entries: jax.Array) -> tuple[Slots, Slots]:
    """The state with each of its `prefix_rows`' `slots` rows set to `states`' `entries`, both `[groups,
    count]` of each group's own, the rest as it is; a slot past the group's is dropped."""
    state = joined(resident, carried)
    rows = _rows_set(prefix_rows(state.decoder), slots, states, entries)
    # A leaf the store keeps none of stays the slots'.
    cache = jax.tree.map(lambda leaf, row: leaf if row is None else row, state.decoder.cache, rows["cache"])
    return split_donated(dataclasses.replace(
        state, decoder=dataclasses.replace(state.decoder, **{**rows, "cache": cache})))


def _captured(states: Variables, resident: Slots, carried: Slots, slots: jax.Array,
              entries: jax.Array) -> Variables:
    """`states` with `entries` set to the `slots` rows a prefix keeps (`prefix_rows`), both `[groups, count]`
    of each group's own; an entry past the group's is dropped."""
    return _rows_set(states, entries, prefix_rows(joined(resident, carried).decoder), slots)


def _moved(resident: Slots, carried: Slots, sources: jax.Array, targets: jax.Array) -> tuple[Slots, Slots]:
    """The state with each row at `sources` at `targets`, both `[groups, count]` of each group's own, and its
    old slot drawing nothing more: its table and its own state move, its pages stay where its table names
    them. A target past the group's is dropped, and its source stays."""
    groups, held = len(sources), joined(resident, carried)
    leaving, landing = sources.reshape(-1), targets.reshape(-1)
    state = _row_leaves(held, lambda axis, leaf: _placed(leaf, _taken(leaf, leaving, groups, axis), landing,
                                                         groups, axis))
    left = jnp.where(landing < held.active.shape[0] // groups, leaving, DROPPED)
    decoder = state.decoder
    if decoder.pending is not None:
        decoder = dataclasses.replace(decoder, pending=_placed(decoder.pending, jnp.full_like(left, -1), left,
                                                               groups))
    return split_donated(dataclasses.replace(
        state, decoder=decoder, active=_placed(state.active, jnp.zeros(left.shape, bool), left, groups)))


def move_program(formats: Formats) -> OuterProgram:
    """The program that moves a server's rows between their groups' slots (`_moved`) over its state in
    `formats`, the matrices updated in place."""
    halves = split_donated(formats)
    return outer_program(_moved, donate_argnums=(0,), in_shardings=(*halves, None, None),
                         out_shardings=halves)


def _halted(carried: Slots, stopped: jax.Array) -> Slots:
    """The state's vectors with each slot `stopped` `[slots]` names drawing nothing more (`Slots.active`),
    none of its row's tokens unfed (`DecoderState.pending`, a free slot's)."""
    decoder = carried.decoder
    if decoder.pending is not None:
        decoder = dataclasses.replace(decoder, pending=jnp.where(stopped, -1, decoder.pending))
    return dataclasses.replace(carried, decoder=decoder, active=carried.active & ~stopped)


def halt_program(formats: Formats) -> OuterProgram:
    """The program that stops rows (`_halted`) over the vectors of a server's state in `formats`."""
    _, carried = split_donated(formats)
    return outer_program(_halted, in_shardings=(carried, None), out_shardings=carried)


def _filled(resident: Slots, carried: Slots, *, slots: int, groups: int, pages: int, tokens: int
            ) -> tuple[Slots, Slots]:
    """The state with every row drawing on from `slots` cached tokens (whole pages of them), so a step reads
    what it does once its rows are that long (`Programs.seconds`), over whatever keys lie there. A paged row's
    table names its group's `pages` (0 for a dense cache) in turn up to there and the null page past it
    (`NULL_PAGE`), so its draws write no page a kept prefix lies in. Speculative rows that draft by price
    draft `tokens` tokens, all a step so wide feeds, in each of its blocks, whatever the price they are timed
    to find (`HELD`; row 19706: the second block of a step drafted what the plan's own price paid for)."""
    state = joined(resident, carried)
    capacity, decoder = state.tokens.shape[1] // 2, state.decoder
    columns = [leaf.shape[-1] for path, leaf in jax.tree_util.tree_leaves_with_path(decoder.cache)
               if leaf_name(path) == TABLE]
    page = capacity // columns[0] if columns else 1
    slots -= slots % page

    def filled(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array) -> jax.Array:
        if leaf_name(path) in ROW_CURSORS:
            return jnp.full_like(leaf, slots)
        if leaf_name(path) != TABLE:
            return leaf
        rows, width = leaf.shape[-2] // groups, leaf.shape[-1]
        named = 1 + jnp.arange(rows * width, dtype=leaf.dtype).reshape(rows, width) % pages
        return jnp.broadcast_to(jnp.tile(jnp.where(jnp.arange(width) < slots // page, named, NULL_PAGE),
                                         (groups, 1)), leaf.shape)

    decoder = dataclasses.replace(
        decoder, cache=jax.tree_util.tree_map_with_path(filled, decoder.cache),
        positions=None if decoder.positions is None else jnp.full_like(decoder.positions, slots),
        pending=None if decoder.pending is None else jnp.zeros_like(decoder.pending),
        acceptance=None if decoder.acceptance is None else jnp.broadcast_to(
            jnp.asarray([0, HELD, tokens], decoder.acceptance.dtype),
            decoder.acceptance.shape))
    return split_donated(dataclasses.replace(
        state, decoder=decoder, step=jnp.ones_like(state.step), budget=jnp.full_like(state.budget, capacity),
        active=jnp.ones_like(state.active)))


def filling_program(formats: Formats, slots: int, groups: int, pages: int, tokens: int) -> OuterProgram:
    """The program that sets every row of a server's state in `formats` drawing on from `slots` cached tokens,
    drafting `tokens` (`_filled`), the matrices updated in place."""
    halves = split_donated(formats)
    return outer_program(functools.partial(_filled, slots=slots, groups=groups, pages=pages, tokens=tokens),
                         donate_argnums=(0,), in_shardings=halves, out_shardings=halves)


def _pages_axis(path: tuple[jax.tree_util.KeyEntry, ...]) -> int:
    """The axis a paged pool's leaf at `path` (`POOLED`) holds its pages on: `[heads, pages, page_size,
    ...]`, its run's layers first under a bank (`row_axis`)."""
    return row_axis(path) + 1


def _gathered(tree: Variables, places: jax.Array, axis_of: Callable[[tuple], int | None]) -> Variables:
    """Each leaf of `tree` at `places` `[groups, count]` of each group's part along its axis `axis_of` names,
    `[groups, count, ...]`, the leaf's every other axis after them, so the host keeps each place alike
    (`_pages_lent`: each group's on its own devices, an offloaded pool's a page at a time); None for a leaf it
    names none of."""
    def read(path, leaf):
        axis = None if leaf is None else axis_of(path)
        if axis is None:
            return None
        held = jnp.moveaxis(_pages_lent(leaf, places, len(places), axis), axis, 0)
        return held.reshape(*places.shape, *held.shape[1:])

    return jax.tree_util.tree_map_with_path(read, tree, is_leaf=lambda x: x is None)


def _scattered(tree: Variables, places: jax.Array, held: Variables,
               axis_of: Callable[[tuple], int | None]) -> Variables:
    """`tree` with its `places`, `[groups, count]` of each group's part, set to `held`'s, each leaf
    `[groups, count, ...]` as `_gathered` reads it along the axis `axis_of` names (`_pages_placed`); a place
    past the part is dropped."""
    def written(path, leaf, values):
        if values is None:
            return leaf
        axis = axis_of(path)
        assert axis is not None
        flat = jnp.moveaxis(values.reshape(-1, *values.shape[2:]), 0, axis)
        return _pages_placed(leaf, flat, places, len(places), axis)

    return jax.tree_util.tree_map_with_path(written, tree, held, is_leaf=lambda x: x is None)


def _one_groups(read: Callable, *held: Slots | Variables, count: int) -> Variables:
    """The shapes `count` places of one group's take as `read` reads them out of `held`."""
    shapes = jax.eval_shape(read, *held, jax.ShapeDtypeStruct((1, count), jnp.int32))
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape[1:], leaf.dtype), shapes)


def _pooled_axis(cache: Variables) -> Callable[[tuple[jax.tree_util.KeyEntry, ...]], int | None]:
    """The pages axis of the leaf of `cache` at a path that lies in its paged pool (`_pages_axis`), None off
    the pool."""
    pooled = pooled_in(cache)
    return lambda path: _pages_axis(path) if pooled(path) else None


def _read_pages(resident: Slots, carried: Slots, pages: jax.Array) -> Variables:
    """The pool's `pages`, `[groups, count]` of each group's part, each leaf's `[groups, count, ...]`, a
    page's every other axis after it, its heads and under a bank its run's layers (`_pages_axis`); None off
    the pool (`_gathered`)."""
    cache = joined(resident, carried).decoder.cache
    return _gathered(cache, pages, _pooled_axis(cache))


def page_shapes(resident: Slots, carried: Slots, count: int) -> Variables:
    """The shapes `count` of the pool's pages take as `_read_pages` reads them."""
    return _one_groups(_read_pages, resident, carried, count=count)


def _written_pages(resident: Slots, carried: Slots, pages: jax.Array, held: Variables) -> tuple[Slots, Slots]:
    """The state with the pool's `pages`, `[groups, count]`, each group's own, set to `held`'s as
    `_read_pages` reads them (`_scattered`); a page past the pool is dropped."""
    state = joined(resident, carried)
    cache = _scattered(state.decoder.cache, pages, held, _pooled_axis(state.decoder.cache))
    return split_donated(dataclasses.replace(state, decoder=dataclasses.replace(state.decoder, cache=cache)))


def page_programs(formats: Formats, rows: NamedSharding | None) -> tuple[OuterProgram, OuterProgram]:
    """The programs that move a paged pool's pages between the resident state, kept in `formats`, and the
    host (`dew.inference.pages.Transfers`): reading pages out, and writing pages in, each a row of pages per
    group placed as the server's admitted rows are (`rows`), the resident matrices donated. JAX writes no
    slice into an array in host memory, so the host keeps the pages it reads."""
    resident, carried = split_donated(formats)
    return _host_moves(_read_pages, _written_pages, (resident, carried), (resident, carried), rows)


def _written_tables(resident: Slots, carried: Slots, slots: jax.Array, columns: jax.Array,
                    pages: jax.Array, *, groups: int) -> tuple[Slots, Slots]:
    """The state with every layer's page table (`TABLE`) holding page `pages` at column `columns` of each
    row at `slots`, `[groups * count]` each, each group's own as an admission's rows are (`_placed`): a
    decoding row's pages grown since its admission wrote its table, the matrices updated in place. A slot at
    the group's size is dropped."""
    state = joined(resident, carried)

    def written(path: tuple[jax.tree_util.KeyEntry, ...], leaf: jax.Array) -> jax.Array:
        if leaf_name(path) != TABLE:
            return leaf
        axis = row_axis(path)

        def put(table: jax.Array, slots: jax.Array, columns: jax.Array, pages: jax.Array) -> jax.Array:
            at = jnp.where(slots < table.shape[axis], slots, DROPPED)
            return table.at[(*(slice(None),) * axis, at, columns)].set(pages, mode="drop")

        updates = (grouped(update, 0, groups) for update in (slots, columns, pages))
        return jax.vmap(put, in_axes=(axis, 0, 0, 0), out_axes=axis)(
            grouped(leaf, axis, groups), *updates).reshape(leaf.shape)

    cache = jax.tree_util.tree_map_with_path(written, state.decoder.cache)
    return split_donated(dataclasses.replace(state, decoder=dataclasses.replace(state.decoder, cache=cache)))


def table_program(formats: Formats, rows: NamedSharding | None, groups: int) -> OuterProgram:
    """The program that writes decoding rows' grown pages into the resident page tables (`_written_tables`)
    of a server of `groups` row groups, the pages handed placed as its admitted rows are (`rows`), the
    resident matrices donated."""
    resident, carried = split_donated(formats)
    return outer_program(functools.partial(_written_tables, groups=groups), donate_argnums=(0,),
                         in_shardings=(resident, carried, rows, rows, rows),
                         out_shardings=(resident, carried))


def history_program(formats: Formats, rows: NamedSharding | None, groups: int) -> OuterProgram:
    """The program that writes the tokens of prompts' shared prefixes, which no piece of theirs holds, into
    their rows' histories (`remembered`) of a server of `groups` row groups, what it is handed placed as the
    admitted rows are (`rows`), the resident matrices donated."""
    resident, carried = split_donated(formats)

    def recalled(resident: Slots, carried: Slots, *pieces: jax.Array) -> tuple[Slots, Slots]:
        return split_donated(remembered(joined(resident, carried), *pieces, groups=groups))

    return outer_program(recalled, donate_argnums=(0,), in_shardings=(resident, carried, *(rows,) * 5),
                         out_shardings=(resident, carried))


def _regrown(model: nn.Module, params: Variables, pad_id: int, slots: int, capacity: int,
             plan: Speculative | None, impl: str, types: StateTypes, groups: int, resident: Slots,
             carried: Slots) -> tuple[Slots, Slots]:
    """A server's state over a pool of fewer pages, over the pool `model`'s layout states: each group's part
    of every pooled leaf (`pooled_in`) its own pages first, as the tables name them (a table names a page
    within its group's part), the rest of its part as a fresh pool holds it (`opened`); every other leaf as
    it is."""
    held = joined(resident, carried)
    fresh = opened(model, params, pad_id, slots, capacity, plan, impl, types)
    pooled = pooled_in(held.decoder.cache)

    def kept(path: tuple[jax.tree_util.KeyEntry, ...], new: jax.Array, old: jax.Array) -> jax.Array:
        if not pooled(path):
            return old
        axis = _pages_axis(path)
        part = (*(slice(None),) * (axis + 1), slice(0, old.shape[axis] // groups))
        return grouped(new, axis, groups).at[part].set(grouped(old, axis, groups)).reshape(new.shape)

    cache = jax.tree_util.tree_map_with_path(kept, fresh.decoder.cache, held.decoder.cache)
    return split_donated(dataclasses.replace(held, decoder=dataclasses.replace(held.decoder, cache=cache)))


def grown_program(formats: Formats) -> OuterProgram:
    """The program that moves a server's state onto a larger pool (`_regrown`), allocated in `formats`, the
    old state donated."""
    return outer_program(_regrown, static_argnums=(0, 2, 3, 4, 5, 6, 7, 8), donate_argnums=(9, 10),
                         out_shardings=split_donated(formats))


def _host_moves(read: Callable, write: Callable, placed: tuple[Placements, ...], out: Placements,
                rows: NamedSharding | None) -> tuple[OuterProgram, OuterProgram]:
    """The pair of programs that move a device store's places, placed as `placed` (its arguments before the
    places), to the host and back (`read`, `write`): each `[groups, count, ...]` with a row per group placed
    as `rows`, so a process reads and writes its own groups' on its own devices, the write's store donated and
    returned placed as `out`."""
    return (outer_program(read, in_shardings=(*placed, None), out_shardings=rows),
            outer_program(write, donate_argnums=(0,), in_shardings=(*placed, None, rows), out_shardings=out))


def state_programs(formats: Formats, states: Variables) -> tuple[OuterProgram, OuterProgram]:
    """The programs that move row states between the resident state, kept in `formats`, and a store of
    them placed as `states` is: restoring a store's entries into slots, the resident matrices donated, and
    capturing slots into a store's entries, the store donated (`dew.inference.pages.States`). Each is an
    outer program (`dew.nn.kernels.options.program`), one for every layout and placement."""
    resident, carried = split_donated(formats)
    placed = jax.tree.map(lambda leaf: leaf.sharding, states)
    restore, capture = (resident, carried, placed, None, None), (placed, resident, carried, None, None)
    return (outer_program(_restored, donate_argnums=(0,), in_shardings=restore,
                          out_shardings=(resident, carried)),
            outer_program(_captured, donate_argnums=(0,), in_shardings=capture, out_shardings=placed))


def _read_entries(states: Variables, entries: jax.Array) -> Variables:
    """A row state store's `entries` (`state_programs`' store), `[groups, count]` of each group's part, each
    leaf's `[groups, count, ...]`, its run's layers after (`row_axis`, `_gathered`); None off the store."""
    return _gathered(states, entries, row_axis)


def entry_shapes(states: Variables, count: int) -> Variables:
    """The shapes `count` of a row state store's entries take as `_read_entries` reads them."""
    return _one_groups(_read_entries, states, count=count)


def _written_entries(states: Variables, entries: jax.Array, held: Variables) -> Variables:
    """`states` with its `entries`, `[groups, count]`, each group's own, set to `held`'s as `_read_entries`
    reads them (`_scattered`); an entry past the store is dropped."""
    return _scattered(states, entries, held, row_axis)


def entry_programs(states: Variables, rows: NamedSharding | None) -> tuple[OuterProgram, OuterProgram]:
    """The programs that move a row state store's entries, placed as `states` is, between the device and
    the host (`dew.inference.pages.States`' spills and uploads): reading entries out, and writing entries
    in, each a row of entries per group placed as the server's admitted rows are (`rows`), the store donated
    (`_host_moves`)."""
    placed = jax.tree.map(lambda leaf: leaf.sharding, states)
    return _host_moves(_read_entries, _written_entries, (placed,), placed, rows)


def opened_in(formats: Formats) -> OuterProgram:
    """`opened`, allocating its state in `formats`: an outer program (`dew.nn.kernels.options.program`),
    one for every layout."""
    return outer_program(opened, static_argnums=(0, 2, 3, 4, 5, 6, 7), out_shardings=formats)


class Dispatched:
    """`program`, one a server runs over its weights (its step, `decode_programs`; its prefill on a mesh of
    its own, `apart_programs`), run through its executables (`settled_executable`): one for each value the
    arguments at `varying` take, a static one by itself and another as a lowering reads it
    (`options.abstract_signature`: its tree, and each leaf's shape, dtype and placement), and each trace
    context it runs in. The rest, a server's weights, cache and policies, keep their shapes and placements
    from call to call, so no step's Python walks them to build jit's dispatch key. When `read_picks` is set,
    local servers (`pooled=False`) lower under `tuning.reading()` with zero pool collective, while pooled
    servers (`pooled=True`) settle every admission/count bucket's picks across the pool in lockstep. An
    executable compiles at its first call, or before it (`prepared`)."""

    STEP: ClassVar[tuple[int, ...]] = (3, 7, 12)
    """What varies of a step (`_stepped`): its placement (a decoding step's reach, `Dense.reach`; a count of
    passes a row runs), its admission, and its head (`Sampling.head`)."""
    APART: ClassVar[tuple[int, ...]] = (3, 4, 5)
    """What varies of a prefill on a mesh of its own (`_prefilled_apart`): its placement, which says whether
    its rows are lent any state, the slots it runs over, and its admission."""

    def __init__(self, program: OuterProgram, *, varying: tuple[int, ...] = STEP, read_picks: bool = False,
                 pooled: bool = False, bindings: Bindings | None = None, settling: Settling | None = None):
        self.program, self.varying, self.read_picks, self.pooled = program, varying, read_picks, pooled
        self.bindings = bindings
        self.settling = Settling(learns=not pooled) if settling is None else settling
        self._executables: dict[Hashable, tuple[jax.stages.Compiled, bool]] = {}

    def _key(self, arguments: tuple) -> Hashable:
        return (*(arguments[at] if at in self.program.numbers else abstract_signature(arguments[at])
                  for at in self.varying), jax_config.trace_context())

    def prepared(self, *arguments) -> tuple[jax.stages.Compiled, bool]:
        """The executable a call with `arguments`, arrays or their shapes, runs, compiled where it is not yet,
        and whether it states its weights settled."""
        key = self._key(arguments)
        if (held := self._executables.get(key)) is None:
            held = self._executables[key] = self._compiled(arguments)
        return held

    def left(self, *arguments):
        """The shapes of what a call with `arguments` returns, as its executable states them; where none is
        compiled yet, as its lowering does within a block that compiles its calls at once
        (`options.compiled_together`), beside the block's others, else traced for them alone."""
        if (held := self._executables.get(self._key(arguments))) is not None:
            return held[0].out_info
        settled = (*arguments, self.settling.stated)
        with self._reading(), inference_exchanges():
            return self.program(*settled) if compiling_together() else self.program.shapes(*settled)

    def lowered(self, *arguments) -> None:
        """Within a block that compiles its calls at once (`options.compiled_together`), lower the step a call
        with `arguments` runs, to compile beside the block's others, so `prepared` finds it compiled after.
        Nothing where it is compiled already. A pool's processes compile in turn (`Programs.compile`)."""
        if self._key(arguments) in self._executables:
            return
        # Its weights stated settled or not, as `settled_executable` compiles it first.
        settled = (*arguments, self.settling.stated)
        with self._reading(), inference_exchanges():
            self.program(*settled)

    def _reading(self) -> contextlib.AbstractContextManager[None]:
        """The scope a server of one process lowers its steps in: under the picks stored for their launches,
        where it reads them."""
        from dew.nn.kernels import tuning

        return tuning.reading() if self.read_picks else contextlib.nullcontext()

    def is_kept(self, *arguments) -> bool:
        """Whether an earlier process kept the step a call with `arguments` runs, so its compile is a read
        (`OuterProgram.is_kept`): asked in what `_compiled` lowers it in."""
        from dew.nn.kernels import tuning_run

        with (tuning_run.lowering(collective=True) if self.read_picks and self.pooled else self._reading(),
              inference_exchanges()):
            return self.program.is_kept(*arguments, self.settling.stated)

    def dropped(self, *arguments) -> None:
        """Keep no executable for a call with `arguments`, which its next compiles again: one a peer process
        failed to compile, so that every process holds the same (`Programs.drained`)."""
        if (held := self._executables.pop(self._key(arguments), None)) is not None:
            self.program.forgotten(held[0])

    def _compiled(self, arguments: tuple) -> tuple[jax.stages.Compiled, bool]:
        from dew.nn.kernels import tuning_run

        if self.read_picks and self.pooled:
            return settled_executable(
                functools.partial(tuning_run.tuned_compiled, self.program, collective=True), arguments,
                settling=self.settling)
        with self._reading():
            return settled_executable(self.program.executable, arguments, settling=self.settling)

    def __call__(self, *arguments):
        executable, settled = self.prepared(*arguments)
        return _invoke(self.program, executable, self.bindings, arguments, settled)


def compiled_for(program: OuterProgram, *arguments) -> Callable:
    """`program` as a server calls it with arguments like these, arrays or their shapes, its executable
    compiled here, before any call (`Fetched` compiles its at the first): each call hands the arguments that
    are not static, alone."""
    executable = program.executable(*arguments)
    return lambda *dynamic: program.invoked(executable, arguments, {}, *dynamic)


def state_shapes(shapes: Slots, formats: Formats) -> tuple[Slots, Slots]:
    """A state of `shapes` lying in `formats`, as shapes alone, split as a step takes it (`split_donated`):
    what a step's or a mover's executable over it compiles from, no state allocated."""
    return split_donated(jax.tree.map(lambda leaf, form: jax.ShapeDtypeStruct(
        leaf.shape, leaf.dtype, sharding=form), shapes, formats))


def decode_programs(formats: Formats, rows: NamedSharding | None, options: dict[str, Option]
                    ) -> tuple[OuterProgram, OuterProgram]:
    """`_compiled` over `formats` and the run's `options`
    (`dew.nn.kernels.options.compiler_options`), for the decoding step and
    the admitting one, compiled without CUDA command buffers on a GPU
    (`dew.nn.kernels.options.UNGRAPHED_OPTIONS`): its inputs are fresh
    buffers every call, so a command buffer was updated before it could
    replay, and the device waited out the update (on an RTX 4080 serving
    Qwen3-0.6B at 64 slots, about 5 ms before 9 of a run's 16 admitting
    steps, docs/performance.md). One compile per (model,
    admission shape) serves every server that keeps its state in the same
    layout (`dew.nn.kernels.options.program` keeps one program for every
    layout and options), and a server whose layout-choosing compile reads the
    state as it leaves it runs that compile as its decoding step instead
    (`resident_formats`)."""
    halves = split_donated(formats)
    admission = UNGRAPHED_OPTIONS if jax.default_backend() == "gpu" else {}
    return (_compiled(*halves, rows, options or None),
            _compiled(*halves, rows, {**admission, **options} or None))


class Shortage(NamedTuple):
    """What the devices had to give where a compile refused an admitting step for their memory."""

    apart: bool
    """Whether those were the mesh its prompts prefill on (`Server.from_task`), or the server's own."""
    room: int | None = None
    """The bytes this process's of them had as that compile began, the most of any it refused there; None
    where a peer's alone refused it, which waits for no room here, however little these have."""

    def lasts(self, spare: int) -> bool:
        """Whether this process's devices, with `spare` bytes to give now, still have no more than they
        refused it in."""
        return self.room is not None and spare <= self.room


class PoolPrograms(NamedTuple):
    """What a server runs over its cache at one size of its pool (`Programs.made`)."""

    model: nn.Module
    """The model over the pool."""
    weights: Variables
    """The served weights' shapes, which each of its programs compiles for: the weights themselves are the
    server's to free (`Server.release`) while a larger pool's compile behind its steps."""
    formats: Formats
    state: tuple[Slots, Slots]
    """The state's shapes in `formats`, as a step takes it (`state_shapes`)."""
    chosen: Step | None
    """The decoding step whose compile chose `formats`, where it takes the state as it leaves it
    (`resident_formats`): the step of no reach and no count of passes."""
    compile_s: float
    """The seconds making it took, here or in the process that kept it."""
    decoding: Step
    admitting: Step
    """The steps that compile one executable a placement and an admission's size (`Dispatched`)."""
    movers: dict[str, Callable]
    """The programs that move the state's pages, tables and row states (`Programs._mover_programs`), where
    they are compiled ahead of the pool."""
    grown: dict[int, Callable]
    """The program that moves a smaller pool's state onto this one, by a group's pages of it."""
    decodes: set[Held]
    """The decoding steps compiled beside `chosen`, by what each reads and runs."""
    admits: dict[AdmittedSize, set[Held]]
    """The admitting steps compiled of each size, by the same."""
    placed: dict[AdmittedSize, tuple[tuple[int, int, int] | None, ...]]
    """The bytes each admitting step places on each mesh it runs on (`Programs.terms`), as its compiles state
    them (`dew.telemetry.room.admission`); None where one states none. What room the devices have for them is
    read as it is admitted (`Programs._fits`)."""
    refused: dict[AdmittedSize, Shortage]
    """The admitting steps a compile refused for the devices' memory, which place more than any had to give: a
    TPU's compiler says so of a program too large for one, a GPU's of a kernel no config of runs in what is
    left. Each with the room there was, which says when it is asked for again (`Programs.refuses`)."""
    asked: dict[str, Shortage]
    """The admitting steps asked for again here (`Programs.asked_again`), none compiled since, by the names
    every process agreed: the room each was refused in, which its compile finds more than, or waits for. Each
    pool's own: one that compiles behind the steps takes no turn of the pool they run over."""
    lent: OuterProgram | None
    """The program that lends its rows to a prefill on a mesh of its own (`lending_program`), where the
    server prefills on one."""
    halted: Callable[[Slots, jax.Array], Slots]
    """The program that stops rows (`halt_program`), compiled as the pool's are made: a row cancelled or
    preempted stops at the next step, whatever compiles behind it."""

    def taken(self, placement: Placement, admission: Admission | None) -> Step:
        """The step a call of `placement` and `admission` runs."""
        if admission is not None:
            return self.admitting
        plain = not placement.counted and {placement.reach, placement.width, placement.rows} == {None}
        return self.chosen if plain and self.chosen is not None else self.decoding


class Call(NamedTuple):
    """One of a server's steps, to compile or to run: its placement, the admission it takes or the
    admission's shapes, None for a decoding step, and that admission's size, which names its whole tree and
    every leaf's shape."""

    placement: Placement
    admission: Admission | None
    size: AdmittedSize | None = None
