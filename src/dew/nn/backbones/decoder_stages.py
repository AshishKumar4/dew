"""How a `CausalTransformer` runs its layer stack: the plain loop, scanned runs on one stage, or a
pipeline over the stage axis (`stack`), the runs one stage scans (`resident_view`) and the view a
pipeline stacks them under (`stage_view`). The decoder's `stack` reads them here, within its scope."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, NamedTuple

import jax
from flax import linen as nn

from dew import _cache, _facts, _records
from dew.mesh import LayoutRefused
from dew.nn.protocols import StagedStacks
from dew.nn.stored_rules import drawn_alike

from ..attention_residuals import ReadBank, SpanReads
from ..dense import QUANTIZATION, captures_any_method
from ..hyper_connections import Carried
from ..kernels import generation
from ..kernels.generation import Choice
from ..kernels.selection import forced
from ..kv_cache import STAGED
from ..pass_rules import WriteSpec, residual_reads
from ..precision import widened
from ..sharding import pipeline_stages, stage_sites
from .decoder_stack import (
    PipelineStage,
    StackView,
    StageSplit,
    microbatch_count,
    off_stages,
    on_stored_layers,
    run_pipeline,
    run_stack,
    stored_by_stage,
    weights_on_host,
)
from .layer_names import banked_layers, group_layers, holds_banks, stacks_run, stage_count
from .layer_plan import scan_plan
from .stack_view import RunRows

if TYPE_CHECKING:
    from dew.batch import Variables

    from ..pass_rules import ResidualReads
    from .causal_transformer import CausalTransformer
    from .decoder_stack import Loop


LOOPED: contextvars.ContextVar[bool] = _cache.read_as_fact(_cache.outside_pricing(
    contextvars.ContextVar("looped", default=False)))
"""Whether the stack runs a part of a looped decoder's walk (`looping._part`): its prelude, a pass of its
block or its coda, whose like layers it scans where the run names no layer scan (`scanned`), outside a
trainer's programs too. The outer trace's state, no kernel's price; read only as a fact (`looped`), so a
trace held with the facts it read (a marked span's) that never asks keys alike inside and outside a loop."""


@_facts.traced_fact
def looped() -> bool:
    """Whether the stack runs a part of a looped decoder's walk (`LOOPED`), its one reader."""
    return LOOPED.get()


@contextlib.contextmanager
def walking_a_loop() -> Iterator[None]:
    """Within the block the stack runs a part of a looped decoder's walk (`LOOPED`), its own answers of
    `looped` kept from the recordings around it (`_facts.answering`): a trace held around the block (a
    server's scoring step) reads the walk's state the block sets itself, never its caller's, so it is taken
    again under its caller's own, where recorded it was traced again at every call."""
    with _facts.answering(looped), _records.scoped(LOOPED, value=True):
        yield

TRAINED: contextvars.ContextVar[bool] = _cache.untraced(contextvars.ContextVar("trained", default=False))
"""Whether a trainer's one-stage state stores its runs stacked by default (`trained`), which a run naming its
layers' scan (`layer_scan`) decides instead (`stored_scanned`). Untraced, as `STORED_STACKED`."""

STORED_STACKED: contextvars.ContextVar[bool | None] = _cache.untraced(
    contextvars.ContextVar("stored_stacked", default=None))
"""Whether a decode's copy of a store here holds its runs stacked as their scan reads them, as its layout
states it (`decoding`), None where no decode lays one out. The storage view alone, never how a call runs its
stack: every stack follows the store it is bound to (`scanned`), and a call's own choice (`layer_scan`) is
the run's, so no trace reads it to make its program, whose arguments' tree states the store; untraced, a step
its trainer compiled and its caller calls outside the trainer's scope keys its traces alike (the scope's own
first review: a host step's startup pass traced its read again where it was held to its loaded programs)."""

DECODED: contextvars.ContextVar[bool] = _cache.outside_pricing(
    contextvars.ContextVar("decoded", default=False))
"""Whether a store is being laid out as a decode reads it (`decoding`), which stacks its like prediction
depths too (`decoder_predictions.depth_sites`): a training step runs each depth once, over the whole
sequence."""


@contextlib.contextmanager
def trained() -> Iterator[None]:
    """Within the block, a trainer's programs (`dew.training.distributed.trainer_scope`): a one-stage state
    stores its decoders' runs of like layers stacked as their scan reads them (`stored_scanned`), and its
    stacks scan them where they lie so (`scanned`), one body traced, lowered and compiled for each run, where
    an unrolled stack traced, lowered and compiled every layer apart (minutes of a deep model's first step). A
    state its run keeps on its layers (a DiLoCo run's, one keeping every layer whole, `Layout.stage_local`)
    runs them apart, stacking none in its steps. A run's config names no other form
    (`dew.config.Diagnostics`); the unrolled loop a caller names (`generation.chosen(layer_scan="plain")`)
    is a check's reference arm alone."""
    with _records.scoped(TRAINED, value=True):
        yield


def stored_scanned() -> bool:
    """Whether a one-stage state holds `decoder`'s runs stacked as their scan reads them
    (`CausalTransformer.stage_sites`): as a decode's layout states it (`decoding`), whatever the run names
    of how a call runs its stack (row 21944: two decoders compared over a load stacked by default under a
    named plain scan stated no runs either, and the load's run read as the other's); else where the run
    names the scan (`layer_scan="scanned"`), and under a trainer's default scan (`trained`), which would
    otherwise run them apart (a 4-layer 2048-wide step's temporaries 575 MB stacked inside the step against
    284 MB stored stacked, on an H100 and a B300 alike), subject to the trainer's mesh and optimizer
    (`dew.training.stages.StageLocal`)."""
    from dew.nn.kernels.generation import Choice, kernel_named

    stated = STORED_STACKED.get()
    if stated is not None:
        return stated
    named = kernel_named(Choice.LAYER_SCAN)
    if named is not None:
        return named == "scanned"
    return TRAINED.get()


def scanned(decoder: CausalTransformer | None = None) -> bool:
    """Whether a stack scans its like layers, as the run names (`layer_scan`) or, where it names neither form,
    as follows. A looped decoder's parts scan them: each part, and each pass of its block again, would trace,
    lower and compile every layer (rows 16223, 16551). So does `decoder`, bound to a store that holds its
    parameters' runs stacked on one stage (a trainer's, `trained`, or a decode's, `decoding`) or banked by
    run (a host layout's, `banks_scanned`): each layer reads its rows where the run lies, which separate calls
    would cut out of it again, and the program holds each run's body once whatever its depth. Elsewhere layers
    a store holds apart run as separate calls, a trainer's (a DiLoCo run's, `Layout.stage_local`'s) and a
    decode's within its fit (a rollout's, row 19991) alike: the scan follows the store, so no step stacks a
    store's layers. On an Explicit mesh (such as a gathered loop's region,
    `loop_gathering._placed_passes`), stackability is derived from actual per-layer leaf placements
    (`_explicit_stackable`, row 17118)."""
    from dew.nn.kernels.generation import Choice, kernel_named

    named = kernel_named(Choice.LAYER_SCAN)
    if named is not None:
        return named == "scanned"
    if looped():
        return True
    if decoder is None:
        return False
    held = decoder.variables.get('params', {})
    return (stacks_run(held) and stage_count(held) == 1) or banked_store(decoder.variables)


def banked_store(variables: Mapping) -> bool:
    """Whether a stack's `variables` hold its runs banked, its scan's to fetch a row an iteration: a host
    layout's banks by their runs' names (`holds_banks`, a frozen collection's among them) or a disk stream's
    handles (`streaming`, `dew.inference.banks.SafetensorsBanks.stream`)."""
    return 'streaming' in variables or any(holds_banks(tree) for name, tree in variables.items()
                                           if name != 'cache')


def banks_scanned() -> bool:
    """Whether a stack a store holds banked by run (`banked_store`: a host layout's, a disk stream's) is
    scanned, each scan fetching one of its rows an iteration, as a stack bound to its banks follows them
    (`scanned`): but
    under a caller naming the plain loop (a check's reference arm), whose layer fetches the compiler hoists
    together, which a host layout refuses (`dew.training.execution.unscanned`)."""
    from dew.nn.kernels.generation import Choice, kernel_named

    return kernel_named(Choice.LAYER_SCAN) != "plain"


class Stacking(NamedTuple):
    """The layout a decode's store is laid out in (`decoding`), by which a task holds a copy of its weights
    (`tasks._Held`): whether its runs of like `layers` lie stacked, and its like prediction `depths`."""

    layers: bool = False
    depths: bool = False


def stacking(model: nn.Module, *, lent: bool = False) -> Stacking:
    """The layout a decode of `model` reads its store in (`decoding`): its runs of like layers and of like
    prediction depths stacked, unless the run names its layers `plain`; a store `lent` on the devices, whose
    banks lie beside the rows its caller keeps, stacks its layers only where the run names the scan."""
    from dew.nn.kernels import generation
    from dew.nn.protocols import prediction_depths

    named = generation.kernel_named(generation.Choice.LAYER_SCAN)
    if lent:
        return Stacking(layers=named == "scanned")
    return Stacking(layers=named != "plain", depths=named != "plain" and prediction_depths(model) > 1)


type Run = tuple[tuple[str, ...], tuple[str, ...], StackView]
"""Where a stack of a store lies, its root and namespace in it, and how its layers are cut (`runs`)."""


def runs(model: nn.Module, store: Variables) -> tuple[Run, ...]:
    """The runs a decode of `model` over `store`, held a layer at a time, cuts its layers and depths into
    where it stacks them: where each stack lies, and its view. Another model reads the same stacked copy of
    them where its runs are the same (`tasks._Held.over`): its loop's blocks, its layers' kinds and its
    depths decide them, not how many passes its loop takes."""
    if not isinstance(model, StagedStacks):
        return ()
    with decoding(model, Stacking(layers=True, depths=True)):
        return tuple((site.root, site.namespace, site.view) for site in model.stage_sites(store, 1))


@contextlib.contextmanager
def decoding(model: nn.Module, layout: Stacking | None = None) -> Iterator[None]:
    """Within the block a store is laid out as a decode of `model` reads it (`layer_names.scanned_store`): its
    runs of like layers stacked for the scan it makes of them (`scanned`), which a looped decoder's passes
    else stacked in every step, and its like prediction depths (`DECODED`), of which a step held a copy for
    every token drafted; its layers apart where the run names them `plain`. A scan compiles a run's body
    once, however many layers it holds, and each kernel reads its layer's weights where the stack holds them
    (row 19991). In `layout`, where its caller settled one (`stacking`)."""
    layout = stacking(model) if layout is None else layout
    # A decode lays out its store by its own layout alone, within a trainer's programs too (an in-fit
    # preview's): a trainer's stacking is how its state is stored, which no decode's copy of it follows (the
    # default's train review: a preview over a state on its layers stacked a copy). The layout is the
    # store's view alone (`STORED_STACKED`), never the run's choice of how a call runs its stack
    # (`layer_scan`), which a short resident decode's unrolled scan reads (`decoder_stack._scanned_run`).
    with _records.scoped(STORED_STACKED, value=layout.layers), _records.scoped(DECODED, layout.depths):
        yield


def _explicit_stackable(decoder: CausalTransformer, view: StackView) -> bool:
    """Whether every multi-layer run in `view` has uniform Explicit-mesh leaf shardings across stacked
    iterations, so `StackView.stack` can stack them without cross-mesh mismatch (row 17118)."""
    mesh = jax.sharding.get_abstract_mesh()
    if not mesh.explicit_axes:
        return True
    periods = view.periods or (None,) * len(view.groups)
    skip = {*view.banked, *view.staged, 'cache'}
    for (first, count), width in zip(view.groups, periods, strict=True):
        period = width or 1
        if count <= period:
            continue
        for collection, tree in decoder.variables.items():
            if collection in skip or not isinstance(tree, Mapping):
                continue
            for offset in range(period):
                expected = None
                for layer in range(first + offset, first + count, period):
                    entry = tree.get(f'layers_{layer}')
                    if entry is None:
                        continue
                    leaves = [leaf for leaf in jax.tree.leaves(entry) if isinstance(leaf, jax.Array)]
                    shardings = tuple(jax.typeof(leaf).sharding for leaf in leaves)
                    if any(sharding.mesh != mesh for sharding in shardings):
                        return False
                    if expected is None:
                        expected = shardings
                    elif shardings != expected:
                        return False
    return True


def span_stackable(decoder: CausalTransformer, span: tuple[int, int], period: int) -> bool:
    """Whether `span` with sub-block `period` can stack cleanly under the active Explicit mesh."""
    first, end = span
    return _explicit_stackable(decoder, StackView(((first, end - first),), periods=(period,)))


def row_owners(variables: Mapping[str, Mapping]) -> dict[tuple[str, ...], RunRows]:
    """Each scanned run a one-stage state holds stacked in `params`, by its path there (`(*stack, 'stages',
    run)`), in the scan's order, and who holds it (`StackView.run_rows`, over `variables`: `params` beside
    `FROZEN`, before `thaw`): the one discovery of them, each named by a stage site in context
    (`stage_sites`) that scans its stack on one stage, none of an unrolled site's or a nested model's."""
    found = {}
    for site in stage_sites():
        if not site.scanned or site.root or site.view.stages != 1:
            continue
        trees = {}
        for collection, tree in variables.items():
            for key in site.namespace:
                tree = tree.get(key, {}) if isinstance(tree, Mapping) else {}
            trees[collection] = tree
        found |= {(*site.namespace, 'stages', name): rows for name, rows in site.view.run_rows(trees).items()
                  if 'bank' in rows.held.get('params', ())}
    return found


def _frozen_staged(decoder: CausalTransformer, view: StackView) -> tuple[str, ...]:
    """A frozen run can read its packed rows in place. Mutable calibration scales must follow
    the scan's normal writeback path."""
    sites = [site for site in stage_sites() if site.frozen]
    if not sites:
        return ()
    path = decoder.path
    if not any(site.view == view and len(site.namespace) >= len(path)
               and (not path or site.namespace[-len(path):] == path)
               for site in sites):
        return ()
    held = decoder.variables.get('params')
    return (*(('params',) if held is not None and view.holds(held) else ()), *_packed_rows(decoder, view))


def _packed_rows(decoder: CausalTransformer, view: StackView) -> tuple[str, ...]:
    """Immutable packed rows that can accompany stage-local parameters."""
    held = decoder.variables.get(QUANTIZATION)
    return ((QUANTIZATION,) if held is not None and not decoder.is_mutable_collection(QUANTIZATION)
            and view.holds(held) else ())


def _skips_unbanked_stack(decoder: CausalTransformer, view: StackView, *, decode: bool) -> bool:
    """Skip packing separately-stored short runs into `jnp.stack` + `while` on CUDA training when total
    stacked layers stay within `_UNROLL_WORK_LIMIT` and no run intersects a stored layer bank
    (`banked_layers`): packing and unpacking 2-3 unbanked layers adds stack and `dynamic_update_slice`
    gradient copies without compile-time gain."""
    from .decoder_block import _UNROLL_WORK_LIMIT

    if decode or not view.repeats or any(view.periods) or forced(Choice.LAYER_SCAN) == 'scanned':
        return False
    if generation.capability(generation.device_generation()) is None:
        return False
    stored = banked_layers(decoder.variables)
    if stored and any(layer in stored for start, count in view.groups if count > 1
                      for layer in range(start, start + count)):
        return False
    return sum(count for _, count in view.groups if count > 1) <= _UNROLL_WORK_LIMIT


def _one_stage(decoder: CausalTransformer, staged: tuple[str, ...], banked: tuple[str, ...], first: int,
               end: int, span: tuple[int, int] | None, decode: bool, *,
               reading: bool = False, period: int | None = None) -> tuple[StackView, StageSplit] | None:
    """Select a resident, banked or periodic run, or leave the span unrolled. A residual-read pass's span of
    alike sub-blocks (`SpanReads`) is one run of their `period`, a sub-block an iteration: its pass made its
    bank for one only where it stacks (`span_stackable`, `spanned.sub_block_runs`), and reads it where a
    stage-local store holds it so (`_held_runs`)."""
    whole = StageSplit(0, decoder.num_layers, 0)
    if period is not None:
        view = StackView(((first, end - first),), periods=(period,))
        held = staged and ((first, end - first), period) in _held_runs(decoder)
        return (_staged_view(decoder, view, staged, decode) if held else view), whole
    if reading:
        view = StackView.planned(decoder.scan_keys, ((first, end),), periodic=True, limit=decoder.bank_layers)
        if not view.repeats or not _explicit_stackable(decoder, view):
            return None
        if not staged and not banked and 'streaming' not in decoder.variables and _skips_unbanked_stack(
                decoder, view, decode=decode):
            return None
        return view, whole
    if staged:
        view = resident_view(decoder, decode=decode)
        if span is not None:
            part = resident_view(decoder, span, decode=decode)
            if not set(part.groups) <= set(view.groups):
                raise LayoutRefused(f"a loop over layers {span} splits the runs {list(view.groups)} "
                                    f"held by {list(staged)}")
            view = part
        return _staged_view(decoder, view, staged, decode), whole
    view = resident_view(decoder, span, banked=bool(banked))
    if span is not None and banked and not set(view.groups).issubset(decoder.groups):
        raise LayoutRefused(f"a loop over layers {span} cuts through a bank held by {list(banked)}")
    if banked:
        view = dataclasses.replace(view, banked=banked)
    formed = _formed(decoder, view, decode)
    # Arbitrary captures can return non-arrays. A formed bank still has to be read as stored.
    if not view.repeats or not _explicit_stackable(decoder, view) or (
            not formed and 'streaming' not in decoder.variables and (
                captures_any_method(decoder) or _skips_unbanked_stack(decoder, view, decode=decode))):
        return None
    if formed != banked:
        view = dataclasses.replace(view, banked=formed)
    frozen = () if formed or span is not None else _frozen_staged(decoder, view)
    return (dataclasses.replace(view, staged=frozen) if frozen else view), whole


def _staged_view(decoder: CausalTransformer, view: StackView, staged: tuple[str, ...],
                 decode: bool) -> StackView:
    """`view` reading the runs a stage-local store holds (`staged`) in place, its immutable packed rows
    with the parameters (`_packed_rows`) and the collections already in its layout (`_formed`)."""
    packed = () if QUANTIZATION in staged or 'params' not in staged else _packed_rows(decoder, view)
    view = dataclasses.replace(view, staged=(*staged, *packed))
    return dataclasses.replace(view, banked=_formed(decoder, view, decode))


def _held_runs(decoder: CausalTransformer) -> set[tuple[tuple[int, int], int | None]]:
    """Each run of more than one layer a one-stage stage-local store holds stacked (`_held_view`), with its
    period (None for a run of one body)."""
    view = _held_view(decoder, 1)
    return {(group, period) for group, period in zip(view.groups, view.periods or (None,) * len(view.groups),
                                                     strict=True) if group[1] > 1}


def _unread(decoder: CausalTransformer, span: tuple[int, int] | None, *, decode: bool, reading: bool,
            period: int | None) -> bool:
    """Whether a call over `span` would leave a run its stage-local store holds (`_held_runs`) unread in
    place: a residual-read pass reads one run of its `period` (`SpanReads`), a read bank's or a scanned
    span's layers run as their call plans them (none of the store's), and any other call the runs of its
    own view (a decode's, whose residual reads run a layer at a time; a span's that cuts a run)."""
    first, end = (0, decoder.num_layers) if span is None else span
    held = {run for run in _held_runs(decoder) if run[0][0] < end and first < sum(run[0])}
    if not held:
        return False
    if period is not None:
        return held != {((first, end - first), period)}
    if reading:
        return True
    view = resident_view(decoder, span, decode=decode)
    return not held <= set(zip(view.groups, view.periods or (None,) * len(view.groups), strict=True))


def _held_apart(decoder: CausalTransformer, span: tuple[int, int] | None, *, decode: bool, reading: bool,
                period: int | None):
    """A plain call over stacked weights or cache reads the corresponding layers, as does a call that would
    leave a run a stage-local store holds unread in place (`_unread`). Skip the mapping when no collection
    needs it."""
    if decoder.is_initializing() or pipeline_stages() > 1:
        return None
    staged = stored_by_stage(decoder.variables)
    if ((scanned(decoder) and not (captures_any_method(decoder) and not _fetched(decoder, span)))
            and not (staged and _unread(decoder, span, decode=decode, reading=reading, period=period))):
        return None
    # Ordinary per-layer weights and caches need no scan view. A residual walk can call this
    # boundary for every layer, so avoid rebuilding the full decoder's grouping for them.
    if not staged and not any((group := group_layers(name)) and len(group) > 1
                              for tree in decoder.variables.values() if isinstance(tree, Mapping)
                              for name in tree):
        return None
    view = _held_view(decoder, 1)
    formed = tuple(name for name in _formed(decoder, dataclasses.replace(view, staged=staged), decode=False)
                   if name not in staged)
    if not staged and not formed:
        return None
    return on_stored_layers(type(decoder).stack, view, staged, formed)


def _fetched(decoder: CausalTransformer, span: tuple[int, int] | None) -> bool:
    """Whether `decoder`'s call reads its weights a layer at a time from banks or a stream, which it scans
    whatever its caller captures (`_one_stage`)."""
    return 'streaming' in decoder.variables or 'params' in decoder.banked_collections(span)


def _formed(decoder: CausalTransformer, view: StackView, decode: bool) -> tuple[str, ...]:
    """Find collections already in scan layout. When opening a new cache in place, match the
    scan the decoder will run, even if another span of the loop already opened entries."""
    formed = [name for name, tree in decoder.variables.items()
              if name not in view.banked and name not in view.staged and isinstance(tree, Mapping)
              and view.formed(tree)]
    # The cache holds nothing of the view's runs yet, under their names or on their layers: another part's
    # entries (a loop's prelude opened before its block) are that part's.
    held = decoder.variables.get('cache', {})
    opening = (decode and 'cache' not in (*view.banked, *view.staged, *formed)
               and decoder.is_mutable_collection('cache') and not _fetched(decoder, None)
               and not weights_on_host(decoder.variables) and not captures_any_method(decoder)
               and not view.holds(held) and not view.formed(held))
    formed = (*view.banked, *formed, *(('cache',) if opening else ()))
    # What a staged call keeps of each token (`STAGED`) lies as the cache beside it, by whose paths a commit
    # reads it (`staged_steps.committed`): cut back onto its layers, a run's would be found at none of them.
    return formed if 'cache' not in formed or STAGED in formed else (*formed, STAGED)


class ScannedSpan:
    """A `prior_bank` asking `stack` to run its span's like layers as one scan whatever runs the decoder
    stores them in, as a read bank's span runs (`ReadBank`), its layers reading no bank: a residual-read
    loop's first pass over each sub-block, whose layers the decoder stores one a run (`loop_spans`)."""


SCANNED_SPAN = ScannedSpan()
"""The one `ScannedSpan`."""


def stack(decoder: CausalTransformer, x, *, train: bool, decode: bool, per_layer_input,
          attention_metadata=None, span: tuple[int, int] | None = None, prior_bank=None, kv_store=None):
    """Run the decoder layers in `span`, using the same checkpoint tree for plain, scanned and
    pipelined execution. Carry key and value publications in `kv_store` and write updates
    back after a mapped call. A loop's `prior_bank` supplies its cross-pass summaries or the
    current sub-block's anchored reads, or asks the span's like layers scanned as a read bank's are
    (`SCANNED_SPAN`). Decode and stage initialization draw layers apart."""
    spanned = isinstance(prior_bank, ScannedSpan)
    prior_bank = None if spanned else prior_bank
    reading = (isinstance(prior_bank, ReadBank | SpanReads) or spanned
               or (isinstance(prior_bank, WriteSpec) and prior_bank.scanned_span))
    period = prior_bank.period if isinstance(prior_bank, SpanReads) else None
    stored = (off_stages(decoder, type(decoder).stack, functools.partial(stage_view, decoder))
              or _held_apart(decoder, span, decode=decode, reading=reading, period=period))
    if stored is not None:
        return stored(decoder, x, train=train, decode=decode, per_layer_input=per_layer_input,
                      attention_metadata=attention_metadata, span=span, prior_bank=prior_bank,
                      kv_store=kv_store)
    if decoder.residual_in_fp32 and isinstance(x, Carried):
        x = x._replace(streams=widened(x.streams))
    elif decoder.residual_in_fp32:
        x = widened(x)
    stages = pipeline_stages()
    first, end = (0, decoder.num_layers) if span is None else span
    store = kv_store if kv_store is not None else ({} if decoder.opens_store else None)

    defer_head = (
        span is None and prior_bank is None and not decoder.is_initializing()
        and decoder.hyper_connections is not None and decoder.hyper_connections.gated
        and decoder.streams_end_stack and decoder.hyper_connections.head == 'gated'
        and decoder.altup is None and decoder.attention_residuals is None
    )

    def unrolled(x, start, stop, *, defer_exit: bool = False):
        if start == stop:
            return x
        return run_stack(decoder.layers, decoder.block, decoder.specs,
                         StackView.plain(start, stop).groups, x, train=train, decode=decode, kv_store=store,
                         per_layer_input=per_layer_input, attention_metadata=attention_metadata,
                         prior_bank=prior_bank, defer_exit=defer_exit)

    # A seeded initialization, including PTQ annotation, must read rather than redraw its tree.
    if decoder.is_initializing():
        if stages == 1 and not decode and not decoder.has_variable("params", f"layers_{first}"):
            keys = tuple(decoder.drawn_like(i) for i in range(first, end))
            view = StackView.planned(keys, ((0, len(keys)),), limit=decoder.bank_layers, base=first)
            if view.repeats:
                # A fresh draw's runs read their first layer's quantization rules (`drawn_alike`).
                with drawn_alike():
                    return _mapped(decoder, view, x, train, decode, per_layer_input, attention_metadata,
                                   prior_bank, store, initialize=True)
        return unrolled(x, first, end)
    if stages == 1 and not reading and not scanned(decoder):
        return unrolled(x, first, end, defer_exit=defer_head)
    staged = stored_by_stage(decoder.variables)
    banked = () if staged else decoder.banked_collections(span)
    if 'params' not in banked:
        # A cache over weights no bank holds holds its runs as the scan reads them (`_formed`), whose names
        # a run of like layers may share.
        banked = tuple(name for name in banked if name != 'cache')
    held = decoder.variables.get('cache', {})
    if decode and 'params' in banked and not any(group_layers(name) for name in held):
        # Allocate the cache as the store holds its banks. Existing per-layer entries stay separate.
        banked = (*banked, 'cache')
    if stages == 1:
        if (chosen := _one_stage(decoder, staged, banked, first, end, span, decode, reading=reading,
                                 period=period)) is None:
            return unrolled(x, first, end, defer_exit=defer_head)
        view, split = chosen
    else:
        if prior_bank is not None:
            raise LayoutRefused("a looped pass reads the bank its pass before left in every layer, which "
                                "a pipeline over the stage axis does not carry: run the loop on one stage")
        view, split = pipelined(decoder, x, stages, decode=decode, banked=banked, span=span)
    # A read bank's carry left its span's first layer already (`looping._evaluated`); a scanned span's
    # enters as its caller hands it, promoted as its first layer promotes it.
    reads = isinstance(prior_bank, ReadBank) or (isinstance(prior_bank, SpanReads)
                                                  and prior_bank.parameters is not None)
    dtype = (x.dtype if reads and not isinstance(x, Carried)
             else decoder.residual_dtype(x, train=train, decode=decode, per_layer_input=per_layer_input,
                                         attention_metadata=attention_metadata, first=first, kv_store=store))
    # A carried collapse stays fp32, as the reference keeps it.
    x = x._replace(streams=x.streams.astype(dtype)) if isinstance(x, Carried) else x.astype(dtype)
    if isinstance(prior_bank, SpanReads):
        # Its first sub-block opens at the stream its layers read, which the scan carries alike.
        prior_bank = dataclasses.replace(prior_bank, state=dataclasses.replace(prior_bank.state, opened=x))
    x = unrolled(x, 0, split.prefix,
                 defer_exit=stages == 1 and (bool(view.groups) or split.suffix > 0 or defer_head))
    x = _mapped(decoder, view, x, train, decode, per_layer_input, attention_metadata, prior_bank, store,
                defer_exit=stages == 1 and (split.suffix > 0 or defer_head))
    return unrolled(x, decoder.num_layers - split.suffix, decoder.num_layers, defer_exit=defer_head)


def _mapped(decoder, view, x, train, decode, per_layer_input, metadata, prior_bank, store, *,
            initialize=False, defer_exit: bool = False):
    """Map one stack through Linen, restoring mutable collections and any KV publications."""
    run = nn.map_variables(stacked, mapped_collections=True, trans_in_fn=view.stack,
                           trans_out_fn=view.unstack, init=initialize, mutable=True)
    x, left = run(decoder, view, x, train, decode, per_layer_input, metadata, prior_bank, store,
                  defer_exit=defer_exit)
    if store is not None and left is not None:
        store.update(left)
    return x


@nn.compact
def stacked(decoder: CausalTransformer, view: StackView, x, train: bool, decode: bool, per_layer_input,
            attention_metadata=None, prior_bank=None, kv_store=None, *, defer_exit: bool = False):
    """Run the mapped stack. Return the publications the transform made in its rebuilt store."""
    if view.stages == 1:
        store = kv_store if kv_store is not None else ({} if decoder.opens_store else None)
        return run_stack(
            decoder.layers, decoder.block, decoder.specs, view.groups, x,
            train=train, decode=decode, kv_store=store,
            per_layer_input=per_layer_input, attention_metadata=attention_metadata,
            banked='params' in view.banked, periods=view.periods, prior_bank=prior_bank,
            defer_exit=defer_exit), store
    return run_pipeline(
        decoder,
        view,
        x,
        lambda module: PipelineStage(block=module.block,
                                     specs=module.specs[view.offset:view.offset + view.per_stage],
                                     groups=view.groups, train=train, offset=view.offset, name='stages'),
        layered=per_layer_input,
        rows=attention_metadata,
    ), None


def pipelined(decoder: CausalTransformer, x, stages: int, *, decode: bool, banked: tuple[str, ...],
              span: tuple[int, int] | None) -> tuple[StackView, StageSplit]:
    """The view a pipeline over `stages` runs the stack's repeated run through, and how the stack
    splits around it (`split_stages`); `LayoutRefused` where the call or the store cannot pipeline."""
    if span is not None:
        raise LayoutRefused(f"a loop over layers {span} runs part of the stack, which a pipeline "
                            "over the stage axis cuts into stages of its own; run it on one stage")
    if decode:
        raise LayoutRefused(
            "decoding appends one token at a time to the cache, which no "
            "pipeline over the stage axis runs; decode outside jax.set_mesh")
    if banked:
        raise LayoutRefused(
            f"a pipeline over the stage axis stacks every stage's copy of a "
            f"layer, which a store already banked by run cannot be reshaped "
            f"into; {list(banked)} arrived banked. Place the weights per layer "
            f"for a pipeline, or run the stack whole")
    split = decoder.stage_split(stages)
    hc = decoder.hyper_connections
    if hc is not None and hc.single_pass and any(
            spec.streams is not None
            for spec in decoder.specs[split.prefix:decoder.num_layers - split.suffix]):
        # The streams of the layers the stages repeat; a range the layers around them hold stays out.
        raise ValueError(
            "Single-Pass mHC carries each sublayer's collapse beside the streams, "
            "which the pipeline's microbatch buffers do not hold; run the stack whole")
    batch_axis = 1 if decoder.altup is not None else 0
    view = dataclasses.replace(
        _pipeline_view(decoder, stages, split), microbatches=microbatch_count(x.shape[batch_axis]),
        # What enters the loop is read on every iteration; what the
        # loop creates (the routers' sowing) comes out per iteration.
        broadcast=tuple(name for name, tree in decoder.variables.items() if tree),
        staged=stored_by_stage(decoder.variables), batch_axis=batch_axis)
    return view, split


def resident_view(decoder: CausalTransformer, span: tuple[int, int] | None = None, *,
                  banked: bool = False, decode: bool = False, staging: bool = False) -> StackView:
    """Read a whole scan plan or the runs belonging to this span. Only resident layers can
    share a periodic body. A layer provider ends its run to publish to the next layer. Over a store that
    holds its runs stacked by stage, each layer no bank holds is by itself, as the store was laid out: layers
    that read alike may lie apart (`layer_names.placements`), which neither a trace nor the store's shapes
    tell (row 20398). A training step's forward alone, over the state its trainer declares
    (`sharding.stage_sites`), scans the layers it froze whole, a row an iteration where they lie; a `decode`
    within one does not. A residual-read loop's block, in a store stacked by stage or one a one-stage state
    stacks (`staging`, `stage_view`), holds each run of alike sub-blocks its training passes read stacked at
    their period (`_read_runs`)."""
    periodic = (scanned(decoder) and not banked and not decoder.provides
                and 'streaming' not in decoder.variables and not weights_on_host(decoder.variables))
    keys, held = decoder.scan_keys, decoder.variables.get('params', {})
    if stacks_run(held) and stage_count(held) == 1 and (decode or not stage_sites()):
        banked_by_run = banked_layers(decoder.variables)
        keys = tuple(key if index in banked_by_run else (key, index) for index, key in enumerate(keys))
    loop = decoder.loop
    reads = None if loop is None or loop.messages is not None else residual_reads(loop)
    if (loop is not None and reads is not None and periodic and not decode
            and (staging or stored_by_stage(decoder.variables))):
        return _read_runs(decoder, loop, keys, reads, span)
    parts = decoder.loop_spans()
    if span is not None:
        parts = tuple((max(start, span[0]), min(stop, span[1])) for start, stop in parts
                      if start < span[1] and stop > span[0])
    return StackView.planned(keys, parts, periodic=periodic, limit=decoder.bank_layers)


def _read_runs(decoder: CausalTransformer, loop: Loop, keys: tuple, reads: ResidualReads,
               span: tuple[int, int] | None) -> StackView:
    """The runs a stage-local store holds a residual-read loop's layers in (`resident_view`): each run of
    alike sub-blocks of its block one run of their period, as a training pass reads them
    (`spanned.sub_block_runs`, `SpanReads`), so the pass reads it in place rather than stacking its layers
    each step, where its passes group them (`spanned.groups_sub_blocks`); a sub-block alone its layers each
    by itself, as `loop_spans` leaves them; the layers around the block planned as a scan plans them; a run
    `span` cuts, its layers in the span each by itself."""
    from .spanned import groups_sub_blocks, sub_block_runs

    runs, previous, grouped = [], 0, groups_sub_blocks(decoder)
    for start, end in loop.schedule(decoder.num_layers):
        for low, high in loop.parted((previous, start)):
            runs += scan_plan(keys, low, high, limit=decoder.bank_layers, periodic=True)
        for first, stop in sub_block_runs(decoder, reads, (start, end), grouped=grouped, keys=keys):
            runs += ([((first, stop - first), reads.block_size)] if stop - first > reads.block_size
                     else [((layer, 1), 1) for layer in range(first, stop)])
        previous = end
    runs += scan_plan(keys, previous, decoder.num_layers, limit=decoder.bank_layers, periodic=True)
    if span is not None:
        low, high = span
        clipped = []
        for (first, count), period in runs:
            if low <= first and first + count <= high:
                clipped.append(((first, count), period))
            else:
                clipped += [((layer, 1), 1) for layer in range(max(first, low), min(first + count, high))]
        runs = clipped
    return StackView(tuple(group for group, _ in runs),
                     periods=tuple(period if period > 1 else None for _, period in runs))


def _held_view(decoder: CausalTransformer, stages: int) -> StackView:
    """The view a stage-local store held over `stages` stages was stacked under (`off_stages`): a pipeline's
    as the call in context stacks it, one stage's its scan's whatever the call runs, as a one-stage state
    is only ever stacked (`CausalTransformer.stage_sites`)."""
    from dew.nn.kernels import generation

    if stages > 1:
        return stage_view(decoder, stages)
    with generation.chosen(layer_scan="scanned"):
        return stage_view(decoder, 1)


def stage_view(decoder: CausalTransformer, stages: int) -> StackView:
    """Follow the stored split where available, including a checkpoint made with a different
    scan setting. Otherwise choose the runs from each stage's pattern."""
    if stages == 1:
        return resident_view(decoder, staging=True)
    return _pipeline_view(decoder, stages, decoder.stage_split(stages))


def _pipeline_view(decoder: CausalTransformer, stages: int, split: StageSplit) -> StackView:
    start, count = split.prefix, split.per_stage
    held = (stored_by_stage(decoder.variables)
            if decoder.scope is not None and stage_count(decoder.variables) == stages else ())
    runs = dict({(run.start, len(run)) for name in held for key in decoder.variables[name]['stages']
                 if (run := group_layers(key)) is not None})
    if runs:
        groups, index = [], 0
        while index < count:
            groups.append((index, runs.get(index, 1)))
            index += groups[-1][1]
        return StackView(tuple(groups), stages=stages, offset=start)
    if scanned():
        keys = decoder.scan_keys[start:start + count]
        view = StackView.planned(keys, ((0, count),), limit=decoder.bank_layers)
    else:
        view = StackView.plain(0, count)
    return StackView(view.groups, stages=stages, offset=start)
