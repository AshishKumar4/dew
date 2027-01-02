"""How a decoder's layer stack runs, and how its variables are laid out while it does.

`run_stack` runs the layers one run at a time, each run of like layers under a
scan, and fetches the runs a store keeps banked or in host memory one layer at
a time. `run_pipeline` runs them as a GPipe pipeline over the mesh's stage
axis, one `PipelineStage` per stage; it runs any stack of like blocks so, a
DiT's, a ViT's or a UNet level's transformers (`pipelined_blocks`, one
`BlockStage` per stage). `StackView` converts the variables between
the per-layer tree a checkpoint stores and the stacked tree those loops read,
and `DecoderBank` declares where a decoder keeps its stack. Which of these a
call takes is the model's choice (`CausalTransformer.stack`).
"""

import contextlib
import dataclasses
import functools
import itertools
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Concatenate, Literal, NamedTuple

import jax
import jax.extend
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import PartitionSpec as P
from typing_extensions import TypeIs

from dew._cache import INTERCEPTED, QUANTIZED_TRACE, ambient, ambient_as
from dew._records import ADDED, RUNS
from dew.batch import FROZEN, Variables, merge, part, sows_appended
from dew.mesh import STAGE_AXIS, LayoutRefused, row_axes
from dew.nn.dense import NVFP4_AMAX
from dew.nn.inspection import INDEXER_COLLECTION, QK
from dew.nn.protocols import StagedStacks, fixed_remat
from dew.quantization import held_scales, holds_quantized

from .. import in_backward
from ..attention_residuals import PassRead, PeriodReads, ReadBank, SpanCarry, SpanReads, bank_shifted
from ..cross_pass import CrossPass
from ..derivatives import formed_together
from ..expert_parameters import BANKED_EXPERTS, at_iteration, experts_apart, holds_experts
from ..host_memory import Index, fetched_at, fetched_layer, fetched_row, fetched_with_layers, on_host
from ..hyper_connections import Carried, DeferredWrite, deferred_write, materialize_streams
from ..inspection import counted, current_component, current_positions, watched_positions
from ..kernels import generation
from ..kv_cache import STAGED, cache_at_layer, cache_from_layer, pooled_as, regrouped_rows
from ..kv_rings import with_first, without_first
from ..moe import ROUTER_COLLECTION
from ..pass_rules import (
    SAMPLERS,
    WALKS,
    WRITE_CONTROL_KEY,
    PassRule,
    ResidualReads,
    TimeReads,
    Walk,
    WriteCarry,
    WriteSlot,
    WriteSpec,
    answers_refined,
    flatten_periodic_writes,
    residual_reads,
)
from ..programs import hoisted, rebound
from ..residuals import RESIDUALS, with_gathered
from ..scoped import applied_in_scope, staged_scan
from ..sharding import (
    layered_parts,
    microbatched,
    microbatches,
    pipeline_stage,
    pipeline_stages,
    residual_carry,
    scanned_run,
    tied_at_layer,
    weights_apart,
    with_stacked_axes,
    within_scanned_run,
)
from .decoder_block import DecoderBlock, RematPolicy, scan_unroll, scanned_remat
from .layer_names import (
    LAYER_ROWS,
    LAYERS,
    array_rows,
    group_layers,
    group_name,
    mapped_leaves,
    on_layers,
    stacked_rows,
    stacks_run,
    stage_count,
)
from .layer_plan import LayerSpec
from .pass_published import PassPublished, rows_held, run_layers
from .spanned import in_recomputed_pass, spanned_run
from .stack_view import StackView, _off_stage_axis, _on_stage_axis, _whole

if TYPE_CHECKING:
    from .looping import LoopPiece

Block = Callable[[int, str], DecoderBlock]
"""Layer `index`'s block under a module name: what the stack and its stages
build their layers from, so one factory describes every view of them."""

StageLayer = Callable[[int], nn.Module | tuple[nn.Module, ...]]
"""A stack of blocks' layer `j` of a stage (`BlockStage`): its block, or the
modules it repeats per layer (a factorized stack's spatial and temporal pair)."""

StageRun = Callable[[list, jax.Array, jax.Array | None], jax.Array]
"""How a stack of blocks runs a stage's layers over a microbatch, with its rows
of the inputs held by row, None where it holds none (`BlockStage`)."""


def _apart(held: dict) -> tuple[dict, dict]:
    """A run's read-only variables as its layers read them from their banks: those in host memory, which
    a layer is fetched as a layer at a time, and those in device memory, which each layer reads where they
    lie (`_with`): the expert kernels whole (`BANKED_EXPERTS`, each the run's stack,
    `expert_parameters.experts_apart`) and the rest sliced in the iteration that reads them, where the reading
    fusion takes the slice. Fetched, a layer is a copy the iteration before stages: 1.2 GB a layer at
    Qwen3-30B-A3B's experts, half a decode step on an H100, and 0.29 ms a step of its attention's
    projections, norms and router over 8 layers (OM-1342-cache-experts-2f9c0a176)."""
    host, device = {}, {}
    for path, leaf in flatten_dict(held).items():
        (host if on_host(leaf) else device)[path] = leaf
    hosted, in_place = unflatten_dict(host), unflatten_dict(device)
    from dew.nn.dense import QUANTIZATION

    params = in_place.get('params')
    quant = in_place.get(QUANTIZATION)
    if (params is not None or quant is not None) and holds_experts(params or {}, quant):
        source = {'params': params or {}}
        if quant is not None:
            source[QUANTIZATION] = quant
        in_place = {**in_place, **experts_apart(source)}
    return hosted, in_place


def _with(read, in_place: dict, index):
    """A layer's read-only variables: those fetched for it, and those it reads in place at its `index` in
    the run (`_apart`): its slice of each, and the expert kernels whole beside the index
    (`expert_parameters.at_iteration`)."""
    if not in_place:
        return read
    sliced = merge(read, _layer_slice({name: tree for name, tree in in_place.items()
                                       if name != BANKED_EXPERTS}, index))
    return sliced if BANKED_EXPERTS not in in_place else {**sliced, **at_iteration(in_place, index)}


def _layer_slice(tree, index):
    return jax.tree.map(
        lambda leaf: jax.lax.dynamic_index_in_dim(leaf, index, 0, keepdims=False), tree)


WRITTEN = ('cache', STAGED, ROUTER_COLLECTION, QK, INDEXER_COLLECTION)
"""The collections a decoder block writes: its decode cache and a staged call's
states beside it (`kv_cache.STAGED`), and what its router, its attention and
its sparse indexer sow, which a looped pass keeps apart per pass (`PassView`),
but for what they observe of the block's weights (`BY_CALL`)."""

BY_CALL = (ROUTER_COLLECTION, QK)
"""What a block's routers and attention sow of its weights' use: the experts each token chose and the
attention logits' maxima, which a router's balancing bias and QK-Clip read at the weights' own path. A
loop's every pass and exit coda calls the same weights, so each sows at its layers' own names, after the
calls before it (`dew.batch.sown_calls`): the bias balances the load of every pass, and the clip bounds
the logits of every pass."""


def weights_on_host(variables: Mapping) -> bool:
    """Whether a module's layers' weights lie in host memory: in a host bank (`params`, or a frozen base's,
    `FROZEN`; but a table a layer looks rows up in, which stays there: `fetched_with_layers`) or as rows
    read where they lie (`LAYER_ROWS`, a run held wholly as rows keeping no bank). A stack fetches such
    weights a layer at a time, and no resident scan's body reads them."""
    return (any(fetched_with_layers(variables.get(collection, {})) for collection in ('params', FROZEN))
            or on_host(variables.get(LAYER_ROWS, {})))


def row_containers(tree, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], list]]:
    """Every run's rows `tree` holds (`rowed`), by its path, each run's rows in order."""
    if not isinstance(tree, Mapping):
        return []
    if set(tree) == {LAYER_ROWS}:
        rows = tree[LAYER_ROWS]
        return [(path, [rows[str(offset)] for offset in range(len(rows))])]
    return [found for name, value in tree.items() for found in row_containers(value, (*path, name))]


def _rows_read(tree, index: Index):
    """`tree` with every run's rows read at the iteration's `index`: one switch, each branch returning its
    row of every run in device memory (`fetched_row`), so no copy of the run is stacked and the step reads
    one layer's; at an index the program knows, that row alone. A row may lie in host memory beside one on
    the device, or be another bank's row read where it lies (`BankRow`, a teacher's row its student's bank
    holds): fetched in its branch, every branch returns its row alike, and the bank enters the switch whole,
    as an operand."""
    found = row_containers(tree)
    branches = [functools.partial(lambda held, offset: [fetched_row(rows[offset]) for rows in held],
                                  offset=offset)
                for offset in range(len(found[0][1]))]
    # Named so the scan's body recomputes them in the backward from the index (`_rows_recomputed`): kept,
    # each iteration's rows would stack the run a second time among the scan's residuals.
    operand = [rows for _, rows in found]
    read = jax.tree.map(lambda leaf: checkpoint_name(leaf, LAYER_ROWS), branches[index](operand)
                        if isinstance(index, int) else jax.lax.switch(index, branches, operand))
    flat = flatten_dict(tree)
    for (path, _), row in zip(found, read, strict=True):
        flat = {key: value for key, value in flat.items() if key[:len(path) + 1] != (*path, LAYER_ROWS)}
        flat.update({(*path, *key): value for key, value in flatten_dict(row).items()})
    return unflatten_dict(flat)


def _rows_recomputed(remat: RematPolicy | None) -> Callable[..., bool]:
    """What a scanned run's body that reads rows keeps for the backward: where it names no rung (`remat`
    None) or recomputes named residuals itself (`RematPolicy.recompute`, `DecoderBlock.__call__`), every
    product's result (`dots_saveable`), what its layers would hold unscanned, and the residuals the
    lightest saving rung names (`minimal_with_scan_and_conv`'s, its recurrences' scans and convolutions
    beside the projections), each other value (a row's cast to the compute dtype, an elementwise step)
    recomputed in the backward as XLA's fusions recompute it in an unscanned program, where saving every
    value stacked each of them beside the products (row 4751: a frozen base read where it lies in bf16,
    318,296 bytes of temporaries against its unscanned program's 169,616; 129,456 so). So each rung keeps
    no less than the one above it on the ladder (`DECODER_REMAT`), as unscanned: the rung that recomputes
    named residuals kept every value here, more than no rung, which inverted the ladder's order.
    `RematPolicy.checkpoint_policy` otherwise, nothing where that is None, the full rung; and never the rows
    it read (`_rows_read`, named `LAYER_ROWS`), which the backward reads again from the iteration's index.
    JAX 0.12's `save_anything_except_these_names` saves every value, the names it is given among them, which
    kept each iteration's rows among the scan's residuals."""
    layer = (jax.checkpoint_policies.save_from_both_policies(
                 jax.checkpoint_policies.dots_saveable,
                 jax.checkpoint_policies.save_only_these_names(*_kept_without_a_rung(remat)))
             if remat is None or remat.recompute
             else remat.checkpoint_policy() or jax.checkpoint_policies.nothing_saveable)

    def policy(primitive: jax.extend.core.Primitive, *avals, **params) -> bool:
        named = primitive is jax.extend.core.primitives.name_p and params.get('name') == LAYER_ROWS
        return not named and layer(primitive, *avals, **params)
    return policy


def _rows_joined(variables: Mapping[str, Mapping], index: Index) -> dict:
    """A run's variables at an iteration: its rows (`LAYER_ROWS`) read at `index` (`_rows_read`) and joined
    into the collections they belong to, beside those collections' own slices."""
    read = _rows_read(variables[LAYER_ROWS], index)
    return {name: merge(dict(variables[name]), read[name]) if name in variables and name in read
            else read[name] if name in read else variables[name]
            for name in dict.fromkeys((*variables, *read)) if name != LAYER_ROWS}


THETA_RANGE = float(np.finfo(np.float32).max)
"""The largest start a θ holds (`Loop.theta_init`): float32's, its storage's."""


class Visit(NamedTuple):
    """A span `[first, end)` of a loop's prelude run `laps` times over (`Loop.prelude`): each lap a damped
    step of the span, `x + (F(x) - x) / laps` in at least fp32 (`looping.damped`), each lap after the first
    keeping its own cache and routing entries (`looping.prelude_offset`). One lap is the span run once."""

    span: tuple[int, int]
    laps: int


@dataclasses.dataclass(frozen=True)
class Loop:
    """A block of a layer stack that runs `steps` times over its own output,
    the passes sharing its parameters: a looped (universal) transformer, as
    Ouro (arXiv 2510.25741) runs its whole stack four times.

    `layers` is the block, layers [first, end): the layers before it (the
    prelude) and after it (the coda) run once, as Huginn's do, and a
    pretrained decoder gains a loop by repeating a block of its own. An
    empty block's passes run no layer, so the loop is its norms alone. None
    loops the whole stack. Every pass reads the same positions and masks.
    With `step_norm`, the decoder's final norm is applied between passes, as
    Ouro applies its shared `model.norm` after each one; the last pass's
    output takes the norm as any decoder's does. `backprop_steps` k trains
    through the last k passes alone: the passes before them run under
    `stop_gradient` (truncated backpropagation, as Huginn trains), so neither
    they nor the layers before them get a gradient; under a count of passes
    given per call, they run as constants (`loop_window`), what they sow
    (their routers' loads, their attention's maxima) held, so a router's
    balance loss trains through the last k passes alone, while their exits
    still train the coda, the norm and the gate. None trains through every
    pass. `exit_gate` adds Ouro's hazard head, a biased map of each
    pass's exit state, normed, to one logit (the decoder's `early_exit_gate`,
    drawn at zero where a loaded decoder gains it): a pass's exit state is
    its output where the block ends the stack, and else the coda run on it,
    each pass's coda its own (its cache entries too), so any pass reaches the
    head. The decoder sows each pass's gate logit (`logits`) and its normed
    exit state (`states`) into its `exits` collection, and its output is the
    last pass's; with `exit_threshold` it is, token by token, the first
    pass's whose cumulative exit probability reaches it (Ouro's
    `early_exit_threshold`, OuroForCausalLM.forward), the last pass's where
    none does. The probability a pass exits is its hazard `sigmoid(logit)`
    times the chance no pass before it did; the last pass takes the rest.
    `exits` gives every pass its exit state without the gate: each pass's
    coda and final norm as the last pass's, sown as its `states` where the
    caller opens `exits`, as a loss that weighs every pass reads them
    (`dew.objectives.passes.PassWeights`); a gate implies it (`exiting`).
    A tuple of earlier passes (from 0, in order) gives those alone theirs,
    the passes a loss scores (`exits_at`): an earlier pass it weighs at zero
    runs no coda, its layers' work and memory none.
    `exit_at` places the gate: on each pass's exit state after the coda
    (`'coda'`, Ouro's), or on the block's own output, normed as the stack's
    output is (`CausalTransformer.exit_states`: under attention residuals
    the depth state collapsed through the output site; a loop passing
    messages over attention residuals exits at its last pass alone,
    `decoder_fields._messaged_blocks`), so a threshold's
    pass runs the coda once, on the states it selects (`'block'`), each
    token's coda reading its prefix's own selected states: by token, a
    prefix of mixed passes, which a coda trained on one pass's states at a
    time (a loss weighing each pass's exit through its coda) has not seen
    unless trained so; a loss that weighs every pass still runs each pass's
    coda for its head. `exit_by`
    pools it: each token's own hazard, causal (`'token'`), or one a document, the
    gate of the document's exit states' mean over its real tokens
    (`AttentionMetadata.valid`), every token of it exiting at its pass
    (`'row'`: a row's, each of a packed row's documents' its own): whole-
    document scoring's (a decision's), whose later tokens decide its earlier
    ones' passes, refused where a token is scored causally (an LM's loss),
    in a row whose documents continue one another or end in a tail of
    targets, and in decode (its row is the tokens so far).
    Under `exit_threshold` scoring (no cache, no training) stops its passes
    once every real token has exited (`looping._Passes.stopping`), its output
    unchanged, each later pass run over the documents still looping alone, each
    at its own slots, repacked into the fewest rows of its device's
    (`loop_stopping.compacted`).
    A cached call of one token a row skips passes only under `shared_cache`
    and `exit_at='block'`, each row's cache its token's exiting pass's writes
    and the coda's cache its one run's; a call of several tokens, and a loop
    over per-pass caches, runs every pass, as a later token reading an
    earlier one's pass would find nothing it skipped.

    `remat` checkpoints each pass of the block, the first included, with one
    Flax lifted checkpoint. Backpropagation keeps each pass's input and
    recomputes the pass instead of retaining every layer's residuals for
    every pass. The prelude and coda keep their own policy, and decoding
    never checkpoints. A layer's own remat policy still applies inside the
    pass: with both enabled, the pass recomputes twice, once to recover the
    layers' inputs and again inside the layers' backward passes. `remat="auto"`
    leaves it to the run's fit search (`FitPolicy(remat="auto")`), which keeps
    each pass whole first, then recomputes each pass with its sub-blocks spanned
    (`RematPolicy.spanned_local`: each replayed once, outside its layers'
    checkpoint) where its layers recompute their own, then recomputes each pass
    whole, before its rungs climb (`decoder_recompute.more`, `planned_remat`;
    row 17771); unsearched, an `auto` loop keeps its passes whole. A count
    `remat=k` recomputes the first `k` passes alone (`recomputed`), the later
    ones keeping their residuals, each pass's draws the same wherever its
    passes' scans part (keyed by its place, `looping._Passes.opened`); under a
    cut window of a count of passes given per call (`loop_passes`), which
    places the window's passes by a traced count, a count above one recomputes
    every later pass.

    With `reinject`, every pass reads the block's input added to the last
    pass's state under the step norm, the first pass's state that input
    itself, and the state a pass leaves is its output under the step norm,
    which the layers after the block read: Dory's looped nGPT
    (vllm-project/vllm#60149, dory.py:254-280). It needs `step_norm`. Under
    `backprop_steps` the cut stops the state alone, so the layers before the
    block still train through the input every pass after the cut reads, as
    Huginn's prelude does (arXiv 2502.05171, section 3.3).

    With `implicit`, a later pass runs the block at `x = a + θ⊙(h - a)`, `a`
    the block's input and `h` the state the pass before left, and leaves
    `block(x) + (a - x)`: the block's own step taken from `a` (the θ-method of
    an implicit fixed point, a relaxation that reads the last pass's state as
    far as θ says). θ is the decoder's per-channel `loop_theta`, drawn at
    `theta_init` (zero by default) where a model draws it fresh,
    one every later pass reads, or with `theta_passes` T a row for each later
    pass of up to T, `loop_theta` `[T - 1, d]`, pass t reading row t - 1, its
    shape T's at every count the loop runs (a count past T has no θ and is
    refused); so at θ = 0 every later pass leaves the block's output over its input, and
    a decoder computes what it computes without the loop, whatever its count:
    a pretrained decoder gains passes without changing what it computes, where
    a plain repeat moves it. It reads the state as it is (no `step_norm`) and
    adds its own input back, which `reinject` would add twice.

    A decode cache holds one entry per pass and layer. The first pass keeps
    its layers' own names; pass t > 0's layer i is `layers_{L + (t - 1) n + i - first}`,
    L the decoder's layers and n the block's (`PassView`). Over the whole
    stack that is `layers_{t L + i}`, as Ouro's cache indexes them. Where
    every pass exits (`exiting`), pass t < T - 1's coda layer j is
    `layers_{L + (T - 1) n + t c + j - end}` beside them, c the coda's
    layers, T the steps. With
    `shared_cache` every pass reads and writes its layers' one entry, each
    pass overwriting the step's keys and values the pass before wrote, so
    a step's earlier tokens read the last pass's (Dory's last-loop cache):
    each pass starts from the cache as the step entered it (`SharedPassView`).

    With `messages` (`dew.nn.cross_pass`) every pass enters the block at the prelude's output, the block's
    own input, and the passes couple through the bank of block summaries the pass before left alone: each
    later pass's sublayer inputs merge it in (`CrossPass`, `CrossPassMerge`), its gates drawn at zero, so a
    decoder gains passes without changing what it computes. Each pass reads the block's input itself, so
    the loop takes no step norm, reinjection or implicit step; under `backprop_steps` the cut stops the
    bank, so the prelude still trains through every pass after it. Its blocks may run over
    hyper-connections' streams, each summarized by their mean, and its passes may read a memory of every pass
    before (`CrossPass.memory_lanes`), a pass clock (`CrossPass.read_at`) and their outputs once more
    (`CrossPass.core_read`), each drawn so a later pass is still the first. It composes with a count of passes
    given per call, a cut's window, routers changing by pass and a gathered block alike; a refined query
    (`RefinementLoss`) reads residual reads by time alone. Its merges are parameters, so a resume compares it
    (not `PASSED`).

    `gathered` says how a training step's passes read the block: True gathered, "sharded" where it lies,
    stated so; False, the default a record of a run holds, leaves it to the step's plan, which reads it
    gathered where that fits (`dew.training.planning`'s `gathered_copy`, `Rung.loop_gathered`). Gathered, a
    block whose parameters fully sharded data parallelism splits (the run's FSDP axis, `dew.mesh.FSDP_AXIS`)
    reads them gathered whole over that axis, and every other its tokens are split over (a hybrid run's data
    axis, a sequence axis), once, before its first pass, and every pass reads that one copy
    (`looping.run_loop`): no all-gather inside the passes' loop, forward or recomputed, where each pass
    gathered its own (`steps` times the block's gathers). Nor a matrix's gradient reduction: the passes run
    with every axis of the mesh Explicit and each matrix's copy reduced over those axes
    (`sharding.gathered_over`), so each pass's gradient of it stays its devices' partial sum, the passes'
    partial sums are added where they lie, and their total is reduced once, after the loop (one reduce-scatter
    where each pass reduced its own); a vector's (a norm's scale, a bias), held replicated, is reduced each
    pass, as without it, and so is a residual read's (`ResidualReads`), whose products of its parameters and a
    pass's weights read no operand the axes split (`loop_gathering.summed_reads`). A refined query the forward
    asks (`looping.run_loop`'s `refining`) runs after the passes under the same copy. A caller that keeps a
    copy of the block's matrices across its steps (an update's window of microbatches) hands it to each in
    place of the gather (`protocols.GATHERED_COPY`, `loop_gathering.handed_copy`), each step's gradient of it
    then every device's partial sum, which the caller reduces once. The copy held whole over those axes
    throughout the loop, which the block's memory must allow (an opt-in for a block that fits). A loop passing
    messages holds its merges and its own message modules replicated, as a residual read's
    (`loop_gathering.summed_reads`). The gradient is the same sum, summed in another order. It gathers the
    parameters as the step reads them: a run's narrow copies (`dew.training.narrow`), the compute dtype's,
    where it holds them; a matrix every read of which computes it in a narrower dtype (an expert bank, an
    attention or feed-forward kernel of a bf16 decoder) in that dtype, its gradient still summed and
    reduce-scattered in its stored dtype (`loop_gathering.read_dtypes`, `sharding.narrowly`); else the stored
    dtype (a router's fp32 kernel, which its gate reads in fp32), a quantized stored kernel's as it is stored.
    A table a layer looks rows up in stays where it lies (`sharding.looked_up`). The decoder's own parameters
    the passes read (its step and reinjection norms) are gathered with the block's, and under `exiting`, where
    every pass runs the coda, the final norm and the head, theirs too, but for a first pass's exit scored
    alone, which runs once after the passes (`loop_gathering.first_exit_apart`); the prelude, and the coda,
    final norm and head the last pass alone runs, keep their placement. A decode (a server's step) and a store
    banked by run read the block where it lies, as without it. Every operation of the passes is typed on the
    mesh, so one with no rule for it fails as it traces. The block's like layers run as the run's layer scan
    has them (a scan carries the copies' reduced placements), and its projections as the partitioner places
    them, no launch mapped per shard.
    """
    steps: int
    step_norm: bool = True
    backprop_steps: int | None = None
    exit_gate: bool = False
    layers: tuple[int, int] | None = None
    remat: bool | int | Literal["auto"] = dataclasses.field(default=False, metadata={RUNS: True})
    planned_remat: Literal["spanned", "whole"] | None = dataclasses.field(
        default=None, repr=False, kw_only=True, metadata={RUNS: True})
    """An `auto` `remat`'s resolution, its run's fit search's (`decoder_recompute.more`): each pass
    recomputed with its sub-blocks spanned ('spanned') or whole ('whole'), kept whole where None (no search
    moved it). Unset beside any other `remat`."""
    reinject: bool = False
    shared_cache: bool = False
    implicit: bool = False
    exit_threshold: float | None = None
    exits: bool | tuple[int, ...] = False
    theta_passes: int | None = None
    messages: CrossPass | None = None
    gathered: bool | Literal["sharded"] = dataclasses.field(default=False, metadata={RUNS: True})
    exit_at: Literal["coda", "block"] = "coda"
    exit_by: Literal["token", "row"] = "token"
    blocks: tuple[tuple[int, int], ...] | None = None
    """Several blocks in place of `layers`, each [first, end) and in order, each run `steps` times
    before the layers after it run once, the next block's first pass reading the last pass's state of the
    one before (`schedule`): fastino GLiDE's `midloop` blocks. One block is `layers`'s; the two together
    are refused. Its passes keep no decode cache (`looping.pass_entries` keeps one block's) and exit at the
    last pass alone, and its blocks take no message bank, implicit step, cut or gathered copy, each of
    which is one block's."""
    prelude: tuple[Visit, ...] = ()
    """Spans of the layers before its first block each run as a `Visit` says (LoopRes+'s repeated prelude
    laps): in order and apart, each of a layer at least; every other layer before the block runs once."""
    euler: bool = False
    """Damped Euler passes: every pass, the first among them, moves the block's state toward its output by
    a pass's share, `x + (block(x) - x) / steps` in at least fp32 and cast back to the state's dtype
    (`looping.damped`, fastino GLiDE's recurrence, glide/recurrent.py `_lerp`); a loop of one pass is
    the plain traversal. Each pass reads the state as it is: no step norm, reinjection, implicit step or
    messages, and it exits at its last pass alone (which state an earlier pass would exit with, its
    block's output or its moved state, is none's)."""
    theta_init: float = dataclasses.field(default=0.0, metadata={RUNS: True})
    """The value an implicit loop's θ (`implicit`, `loop_theta`) is drawn at, every channel and row, where a
    model draws it fresh: a decoder gaining the loop over a source holding no θ (`Pretrained.with_model`),
    or one drawn whole. A source or checkpoint holding θ keeps its own, so a resume compares none
    (`dew._records.RUNS`). At zero, the default, the loop computes what the decoder did before training
    moves θ; another value moves it at the start, where a θ trained from zero may stay small."""
    rule: PassRule | ResidualReads | None = None
    """An implicit loop's later-pass input in place of `a + θ⊙(h - a)` (`dew.nn.pass_rules`): a rule of the
    block's input, the state the pass before left, the pass's θ and parameters of its own the decoder draws
    beside θ (`loop_rule_<name>`), a row for each later pass where θ holds one (`theta_passes`), each pass
    handed its own as it is its θ. Drawn, a rule's input is the θ-method's, so the decoder computes what it
    did before training moves them. None, the θ-method.

    Or `ResidualReads`: every layer of a later evaluation reads the sub-blocks' own writes (offsets, held in
    at least float32) through a read of its own (`DepthAttention`'s anchored departure, the decoder's
    `loop_read_<layer>`), by pass or by time, and the first pass runs as the decoder runs it, its own output
    handed on, so the decoder at one pass computes what it computed before and after its reads train, and
    its reads drawn at zero leave every later evaluation the stream `a + previous_weight · Σ z` would give.
    Its evaluations' caches are each their own (`PassView`), so a cached decode reads what its prefill
    wrote; it takes no step norm, reinjection, implicit step, messages, Euler pass, several blocks, shared
    cache or exit threshold, each of which moves the state some other way or skips an evaluation."""
    sampler: Literal["fixed", "spread", "exp", "rising", "euler", "heun"] = "fixed"
    """How a residual-read loop (`ResidualReads`) walks its later evaluations (`pass_rules.evaluation_plan`):
    `fixed`, each later evaluation from the last estimate (by time, its second pass at τ = 0 and every later
    one at τ = 1), the walk that trains; reading by time alone, `spread`, each from the last estimate at its
    own time spaced from 0 to 1 over `horizon` (`pass_rules.latest_time`), walking, training, gating and
    driving in pieces as `fixed` does; `exp`, so too, each at its own time `1 - 2^-(step - 1)` toward 1,
    whatever the count of passes, so a count's walk is a prefix of every longer one's; `rising`, each
    estimate read on the chord from the first pass's offsets toward it at a later time; `euler`, steps of
    the flow `z' = G(z, τ) - X` from the first pass's offsets, the coda reading the block's input plus its
    endpoint; `heun`, that flow's
    second-order steps, two evaluations each (an odd count of evaluations). `steps` counts every evaluation,
    the first pass among them, and the times follow from it. Under `euler` and `heun` an evaluation is a step
    of an integration, no estimate, so only the last exits."""

    horizon: int | None = None
    """The evaluations a `spread` walk spaces its times over, its `steps` where None, held when a run sets
    another count (`dataclasses.replace`, `with_passes`), so a shorter walk is a prefix of the longest; None
    for a walk of one evaluation, which spaces none, until a run sets two or more."""
    router_deltas: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether each looped MoE router adds a pass's own change of its kernel on later passes
    (`moe.Router.pass_delta`, drawn at zero, so a pretrained router routes as before): a row a later pass
    (`router_rows`), weighed by the pass's rows as a rule weighs them (`ResidualReads.row_weights`, a token's
    own where its times differ by token), a one-hot of the pass else; the first pass reads the router as
    stored."""
    router_passes: int | None = dataclasses.field(default=None, repr=False, metadata={ADDED: True})
    """A plain loop's later passes its routers keep a row of change for (`router_deltas`, `router_rows`): one
    less than its count of passes where it is made (`horizon` where set), held when a run sets another count
    (`dataclasses.replace`, `with_passes`), as its parameters are; None where its routers keep none or its
    residual reads' rows weigh them."""
    share_selection: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether the block's sparse attention layers choose the keys their queries read once a call, on the
    first pass (`MixerBase.shares_pass_selection`, QSA's indexer), each later pass reading the first's
    choice at its layer (`MixerContext.pass_selection`) over keys and values of its own, which its cache
    keeps as without it; its indexer is not run and writes none of its cache's entries. An approximation of
    the loop that chooses each pass: a later pass's queries read what the first pass's state asked for, so it
    computes what the loop without it computes only where every query sees no more than its budget. Its
    layers run apart, as every layer does that leaves what another reads (`LayerSpec.provider`), so a loop
    answering refined queries takes none, and a stop's passes run over every row."""
    pass_kv_window: int | None = dataclasses.field(default=None, repr=False, metadata={ADDED: True})
    """How far back each later pass's attention reads its own pass's keys beside the first pass's whole causal
    prefix (the Loop-Pass Transformer's shared causal keys, arXiv 2610.02383): the first pass attends as
    without it and publishes the keys and values its kernel read (`PassKV`); a later pass's query at place i
    reads the first pass's keys at places j <= i and its own pass's at [i - pass_kv_window, i], one softmax
    over both (`MixerContext.pass_kv`). Each layer's are its row of one publication (`PASS_KV`,
    `PassPublished`), so like layers stay one scanned run, and the first pass's keys cross a backprop cut
    as its state does. Over a decode cache the first pass keeps its whole store and publishes none, and each
    later pass reads it where it lies (`kv_rings.FIRST_PASS`) beside a ring of its own last pass_kv_window +
    1 places (`kv_rings.ring_spec`), a speculative verify's ring kept a token at a time. None: every pass
    attends its own keys alone. Not beside `shared_cache`, whose passes write one cache entry. A decoder's
    alone: a DiT's or a U-Net's loop is refused it."""

    @property
    def router_rows(self) -> int:
        """The rows of a looped router's pass deltas (`router_deltas`): its rule's (`ResidualReads`' read
        rows), else one a later pass of the count it is made at (`router_passes`, which a run's count of
        passes holds); a later pass past them reads the last."""
        if (reads := residual_reads(self)) is not None:
            return reads.read_at.rows
        return self.router_passes or 1

    def router_weights(self, step) -> jax.Array | None:
        """Later pass `step`'s (from 1, static or traced) weights over a plain loop's router rows
        (`router_rows`): the one-hot of its row, the last for a pass past them; None where its routers keep no
        change (`router_deltas`), or its residual reads' rows weigh them (`looping._read_pass`)."""
        if not self.router_deltas or residual_reads(self) is not None:
            return None
        return jax.nn.one_hot(self.router_row(step), self.router_rows, dtype=jnp.float32)

    def router_row(self, step) -> jax.Array:
        """Later pass `step`'s (from 1, static or traced) row of a plain loop's router rows
        (`router_weights`): its own, the last for a pass past them."""
        return jnp.minimum(jnp.asarray(step) - 1, self.router_rows - 1)

    PASSED: ClassVar[tuple[str, ...]] = ("steps", "backprop_steps", "remat", "planned_remat", "implicit",
                                         "exit_threshold", "exits", "gathered", "sampler", "horizon")
    """The fields a run sets as it runs the loop's passes over the same parameters, a phase of its data its
    own (`dew.nn.protocols.Looping.with_passes`, `dew.training.phase_passes`): how many passes run, train,
    recompute, are taken implicitly, exit and read their parameters gathered, none of which makes the
    parameters mean another thing, so a resume compares none of them
    (`dew.training.startup.computation_differs`)."""

    @property
    def planned_read(self) -> bool:
        """Whether a training step's plan chooses its block's read (`gathered` unstated, False)."""
        return self.gathered is False

    @property
    def recomputed(self) -> int:
        """How many of its passes, from the first, a training step recomputes whole
        (`spanned.recomputed_pass`): every one where its `remat` says so or an `auto` one's resolution
        (`planned_remat`) does, the first `remat` where it counts them, none else."""
        if self.remat is True or (self.remat == "auto" and self.planned_remat is not None):
            return self.steps
        return min(self.remat, self.steps) if type(self.remat) is int else 0

    @property
    def checkpoints(self) -> bool:
        """Whether a training step recomputes each pass whole (`recomputed`)."""
        return self.recomputed == self.steps

    @property
    def counted_per_call(self) -> bool:
        """Whether a count of passes given per call runs it (`looping.run_loop`'s `passes`): not where it
        chooses its passes itself (a shared cache, an exit threshold), moves its state by a share of its
        steps (`euler`) or repeats several blocks (`blocks`)."""
        return not (self.shared_cache or self.exit_threshold is not None or self.euler
                    or self.blocks is not None or not self.walk.latest)

    @property
    def walk(self) -> Walk:
        """How its later evaluations walk (`sampler`'s `pass_rules.Walk`): which drivers run it."""
        return WALKS[self.sampler]

    def schedule(self, num_layers: int) -> tuple[tuple[int, int], ...]:
        """The blocks the loop repeats over a stack of `num_layers` layers, in order: its `blocks`, or its
        one block (`layers`, the whole stack where None)."""
        return self.blocks if self.blocks is not None else (self.layers or (0, num_layers),)

    def parted(self, span: tuple[int, int]) -> tuple[tuple[int, int], ...]:
        """The layers `span` of a stack's outside its blocks, parted where its prelude's visits begin and end
        (`prelude`): no scan crosses a visit, whose laps run its span alone."""
        first, end = span
        edges = sorted({first, end, *(edge for visit in self.prelude for edge in visit.span
                                      if first < edge < end)})
        return tuple((low, high) for low, high in itertools.pairwise(edges) if low < high)

    def laid(self, span: tuple[int, int]) -> tuple[int, ...]:
        """The layers a forward runs over `span`, outside its blocks, in order: each of a visit's once a lap
        (`prelude`), every other once."""
        laps = {layer: visit.laps for visit in self.prelude for layer in range(*visit.span)}
        return tuple(layer for first, end in self.parted(span)
                     for layer in tuple(range(first, end)) * laps.get(first, 1))

    def prelude_slots(self) -> int:
        """The entries its prelude's laps keep beyond the stack's own: each lap after a visit's first, its
        span's layers' (`looping.prelude_offset`)."""
        return sum((visit.laps - 1) * (visit.span[1] - visit.span[0]) for visit in self.prelude)

    def repeats(self, index: int, num_layers: int) -> bool:
        """Whether layer `index` of a stack of `num_layers` layers lies in a block the loop repeats
        (`schedule`'s), its one block's or each of its `blocks`'."""
        return any(first <= index < end for first, end in self.schedule(num_layers))

    def span(self, num_layers: int) -> tuple[int, int]:
        """The loop's one block over a stack of `num_layers` layers (`layers`, the whole stack where None),
        refused where it repeats several (`blocks`): what reads a loop as one block reads none of them."""
        if self.blocks is not None:
            raise ValueError(f"this reads a loop's one block, and the loop repeats {len(self.blocks)} "
                             f"({self.blocks})")
        return self.layers or (0, num_layers)

    @property
    def exiting(self) -> bool:
        """Whether a pass before the last leaves through the coda and the final norm as the last does:
        under an exit gate, which weighs each, or `exits`."""
        return self.exit_gate or bool(self.exits)

    @property
    def exiting_passes(self) -> int:
        """How many passes before the last leave as the last does (`exits_at`)."""
        return sum(self.exits_at(step) for step in range(self.steps - 1))

    def exits_at(self, step: int) -> bool:
        """Whether earlier pass `step` (from 0) leaves as the last does (`exiting`): every one under an exit
        gate or `exits=True`, else those `exits` names."""
        return self.exit_gate or self.exits is True or (isinstance(self.exits, tuple) and step in self.exits)

    def drive(self, model: nn.Module, x: jax.Array, stack: Mapping[str, object], *, first: Callable,
              later: Callable, state: Callable | None = None, piece: "LoopPiece | None" = None):
        """`model`'s layer stack over `x` by this loop, its passes moved by a rule of the caller's own (a
        loop whose later passes move its state otherwise than `looping.run_loop`'s: damped, relaxed, reading
        every layer's departure), as a looped decoder's `looped` override calls it: the layers before the
        block once, the block's first pass `first(model, a, stack)` from its input `a`, a carry (any tree of
        arrays), each later pass `later(model, step, a, carry, stack)` (`step` 1 the second) from the carry
        the pass before left, and the layers after the block once, over the last pass's state
        `state(carry)` (the carry itself where None). `model` is the decoder, its `loop` this one; `stack`
        the keywords each `model.stack` call of the call takes (`train`, `decode`, `per_layer_input`,
        `attention_metadata`). Where the decoder's layers publish what later ones read (`provides`: shared
        keys and values), the `stack` each pass is handed also holds its publications (`kv_store`), the
        prelude's beside those it writes, and the coda reads the publications of the pass it runs on, as
        `run_loop`'s passes read theirs. Each earlier pass exits through the coda into `exits` where the call
        opens it and every pass exits (`exiting`), as `run_loop`'s passes do, whose driver runs it
        (`looping.Driven`): each later pass over its own collections (`PassView`), so a cached call keeps
        each pass's cache its own and decodes what it prefilled. It runs no exit gate.

        A `piece` (`looping.LoopPiece`, the override handed it) runs one piece of an inference call's loop,
        a program of its own whose passes a caller drives (a scorer stopping rows between them): its first
        pass, a later one at a traced `step`, or the layers after the block, `later` reading the pass's
        step as it is handed."""
        from .looping import _driven

        return _driven(self, model, x, stack, first=first, later=later, state=state, piece=piece)

    def _check_blocks(self) -> None:
        """Normalize `blocks` (a single block is `layers`'s) and refuse what several cannot hold."""
        if self.layers is not None:
            raise ValueError("a loop's block is `layers` or its blocks are `blocks`, not both")
        blocks = tuple((int(first), int(end)) for first, end in self.blocks or ())
        if not blocks:
            raise ValueError("a loop's blocks hold at least one; a loop of none is no loop")
        following = 0
        for first, end in blocks:
            if not following <= first < end:
                raise ValueError(f"a loop's blocks each hold a layer and follow one another in order, got "
                                 f"{blocks}")
            following = end
        if len(blocks) == 1:
            object.__setattr__(self, "blocks", None)
            object.__setattr__(self, "layers", blocks[0])
            return
        object.__setattr__(self, "blocks", blocks)
        # A cut of no pass (`backprop_steps` of every one) is none.
        held = {"exits": self.exiting, "messages": self.messages is not None, "implicit": self.implicit,
                "backprop_steps": self.backprop_steps not in (None, self.steps),
                "shared_cache": self.shared_cache, "gathered": self.gathered is True}
        if any(held.values()):
            raise ValueError(f"a loop over several blocks exits at its last pass, keeps no shared cache, "
                             f"passes no messages and takes no implicit step, cut or gathered copy, each of "
                             f"them one block's: got {sorted(name for name, on in held.items() if on)}")

    def _check_prelude(self) -> None:
        """Normalize `prelude` to `Visit`s and refuse one that is not a prelude's: visits in order and
        apart, each a layer and a lap at least, all before the loop's first block (`layers` or `blocks`)."""
        visits = tuple(Visit((int(first), int(end)), int(laps)) for (first, end), laps in self.prelude)
        opening = (self.blocks or (self.layers,))[0]
        opening = None if opening is None else opening[0]
        following = 0
        for (first, end), laps in visits:
            if not following <= first < end or laps < 1:
                raise ValueError(f"a loop's prelude visits spans in order, apart, each a layer and a lap at "
                                 f"least, got {visits}")
            following = end
        if opening is None or following > opening:
            raise ValueError(f"a loop's prelude visits layers before its first block, which starts at "
                             f"{opening if opening is not None else 'the stack (layers=None)'}; got {visits}")
        object.__setattr__(self, "prelude", visits)

    def _refuse_unknown_remat(self) -> None:
        """Refuse a pass recomputation other than a bool or 'auto', and a resolution (`planned_remat`) other
        than an `auto` one's 'spanned' or 'whole'."""
        if not (self.remat == "auto" or type(self.remat) is bool
                or (type(self.remat) is int and self.remat >= 0)):
            raise ValueError(f"a loop's remat is a bool, 'auto' or a count of its first passes to recompute, "
                             f"got {self.remat!r}")
        if self.planned_remat not in (None, "spanned", "whole"):
            raise ValueError(f"a loop's planned_remat is 'spanned', 'whole' or None, got "
                             f"{self.planned_remat!r}")
        if self.planned_remat is not None and self.remat != "auto":
            raise ValueError(f"planned_remat resolves an 'auto' remat, got it beside remat={self.remat!r}")

    def _hold_router_passes(self) -> None:
        """Fix a plain loop's routers' rows at the count it is made at (`router_passes`), whatever count a run
        later sets, refusing fewer than one."""
        if self.router_deltas and residual_reads(self) is None and self.router_passes is None:
            object.__setattr__(self, "router_passes", max(1, (self.horizon or self.steps) - 1))
        if self.router_passes is not None and self.router_passes < 1:
            raise ValueError("a loop's routers keep a row for at least one later pass, got "
                             f"router_passes={self.router_passes}")

    def __post_init__(self):
        if self.steps < 1:
            raise ValueError(f"a loop runs its stack at least once, got steps={self.steps}")
        self._refuse_unknown_remat()
        if self.sampler not in SAMPLERS:
            raise ValueError(f"a sampler is one of {SAMPLERS}, got {self.sampler!r}")
        if self.horizon is not None and (not self.walk.spaced or self.horizon < 2):
            raise ValueError(f"a horizon spaces a spread walk's times over at least two evaluations, got "
                             f"horizon={self.horizon} under the {self.sampler!r} sampler")
        if self.walk.spaced and self.horizon is None and self.steps >= 2:
            # The walk's times fixed at the count it is made at, whatever count a run later sets; a walk of
            # one evaluation spaces none, and the first count of two or more a run sets fixes them.
            object.__setattr__(self, "horizon", self.steps)
        self._hold_router_passes()
        if isinstance(self.exits, (tuple, list)):
            self._check_exits(self.exits)
        if self.reinject and (not self.step_norm or self.exiting):
            raise ValueError("a reinjecting loop norms each pass's state (step_norm) and exits at "
                             "the last pass")
        if self.implicit and (self.step_norm or self.reinject):
            raise ValueError("an implicit loop reads the last pass's state as it is and adds the block's "
                             "input back itself: it takes no step_norm and no reinject")
        if self.pass_kv_window is not None and (self.pass_kv_window < 0 or self.shared_cache):
            raise ValueError(f"a loop's later passes read their own keys back pass_kv_window places, at "
                             f"least 0, beside the first pass's, which a shared cache's one entry a layer "
                             f"does not keep: got pass_kv_window={self.pass_kv_window}, "
                             f"shared_cache={self.shared_cache}")
        if self.backprop_steps is not None and not 1 <= self.backprop_steps <= self.steps:
            raise ValueError(f"backprop_steps counts passes trained through, 1 to steps={self.steps}, "
                             f"got {self.backprop_steps}")
        if self.layers is not None:
            first, end = (int(index) for index in self.layers)
            object.__setattr__(self, "layers", (first, end))
            if not 0 <= first <= end:
                raise ValueError(f"a loop's block is layers [first, end), first <= end, not {self.layers}")
        if self.theta_passes is not None and (not self.implicit or self.theta_passes < 2):
            raise ValueError("a θ per pass is an implicit loop's (implicit) over at least 2 passes, got "
                             f"theta_passes={self.theta_passes} with implicit={self.implicit}")
        # θ is stored in float32 (`CausalTransformer.loop_theta`): a start past its range is drawn infinite,
        # which the empty block's zero difference turns to NaN.
        if self.theta_init != 0.0 and not (self.implicit and abs(self.theta_init) <= THETA_RANGE):
            raise ValueError(f"a θ's starting value is an implicit loop's (implicit), within float32's "
                             f"range, θ's storage, got theta_init={self.theta_init} with "
                             f"implicit={self.implicit}")
        if (reads := residual_reads(self)) is not None:
            self._check_residual_reads(reads)
        elif self.rule is not None and not self.implicit:
            raise ValueError(f"a later pass's rule ({type(self.rule).__name__}) replaces an implicit loop's "
                             "θ-method: it takes implicit")
        if self.sampler != "fixed" and not answers_refined(self):
            raise ValueError(f"the {self.sampler!r} sampler reads its evaluations at times between the "
                             "knots: a loop of residual reads by time (ResidualReads(read_at=TimeReads()))")
        if self.theta_passes is not None and self.steps > self.theta_passes:
            raise ValueError(f"a loop of {self.steps} passes reads a θ row for each later pass, and its θ "
                             f"holds rows for {self.theta_passes} passes: run at most {self.theta_passes}")
        if self.messages is not None and (self.step_norm or self.reinject or self.implicit):
            raise ValueError("a loop passing messages enters every pass at the block's input and couples its "
                             "passes through their bank alone: it takes no step_norm, reinject or implicit")
        if self.messages is not None and self.layers is not None and self.layers[0] == self.layers[1]:
            raise ValueError(f"a loop passing messages banks its block's summaries, and the block "
                             f"{self.layers} holds no layer")
        if self.blocks is not None:
            self._check_blocks()
        if self.prelude:
            self._check_prelude()
        if self.euler and (self.step_norm or self.reinject or self.implicit or self.messages is not None
                           or self.exiting):
            raise ValueError("an Euler loop moves the state each pass reads as it is, and exits at its last "
                             "pass alone: it takes no step_norm, reinject, implicit, messages or exits")
        if self.exit_threshold is not None and (not self.exit_gate or not 0 < self.exit_threshold <= 1):
            raise ValueError("an exit threshold is a cumulative probability in (0, 1] over the passes the "
                             f"exit gate weighs, got {self.exit_threshold} with exit_gate={self.exit_gate}")
        if (self.exit_at, self.exit_by) != ("coda", "token") and not self.exit_gate:
            raise ValueError(f"exit_at={self.exit_at!r} and exit_by={self.exit_by!r} place and pool the exit "
                             "gate, which the loop does not draw (exit_gate)")

    def _check_exits(self, exits: Sequence[int]) -> None:
        """Hold the passes `exits` names to earlier passes, each once, in order (none is False), and refuse
        them beside an exit gate, which weighs every pass's exit."""
        named = tuple(int(step) for step in exits)
        if list(named) != sorted(set(named)) or not all(0 <= step < self.steps - 1 for step in named):
            raise ValueError(f"exits names earlier passes, each once, in order, from 0 to {self.steps - 2}: "
                             f"got {exits} for a loop of {self.steps} passes")
        if named and self.exit_gate:
            raise ValueError(f"an exit gate weighs every pass's exit (exits=True), not some of them: got "
                             f"exits={named}")
        object.__setattr__(self, "exits", named or False)

    def _check_residual_reads(self, rule: ResidualReads) -> None:
        """Refuse what a residual-read loop (`ResidualReads`) does not run with: another way of moving the
        state, several blocks, a shared cache or an exit threshold (which skip an evaluation's cache),
        more passes than its reads by pass hold, a sampler its reads by pass have no times for, and exits
        where its evaluations are steps of an integration."""
        if (self.step_norm or self.reinject or self.implicit or self.euler or self.messages is not None
                or self.blocks is not None or self.theta_passes is not None):
            raise ValueError("a residual-read loop starts every later evaluation from the block's input and "
                             "the sub-blocks' offsets: it takes no step_norm, reinject, implicit, euler, "
                             "messages, blocks or theta_passes")
        if self.shared_cache or self.exit_threshold is not None:
            raise ValueError("a residual-read loop keeps every evaluation's cache its own, so a cached "
                             "decode reads what its prefill wrote: it takes no shared_cache and no "
                             "exit_threshold, which skip or overwrite an evaluation")
        if not isinstance(rule.read_at, TimeReads) and self.steps > rule.read_at.passes:
            raise ValueError(f"a loop of {self.steps} passes reads by pass, and its reads hold rows for "
                             f"{rule.read_at.passes} passes: run at most {rule.read_at.passes}")
        if self.walk.paired and self.steps % 2 == 0:
            raise ValueError(f"Heun's steps take two evaluations each after the first pass, an odd count, "
                             f"got steps={self.steps}")
        if not self.walk.latest and self.backprop_steps not in (None, self.steps):
            raise ValueError(f"the {self.sampler!r} sampler's evaluations are steps of one walk, each "
                             "reading the walk so far: it cuts no gradient between them (backprop_steps)")
        if self.walk.integrates and self.exiting:
            raise ValueError(f"under the {self.sampler!r} sampler an evaluation is a step of an integration, "
                             "no estimate: only the last exits, so it takes no exits and no exit_gate")
        if self.walk.integrates and (reads := residual_reads(self)) is not None and reads.core_read:
            raise ValueError(f"under the {self.sampler!r} sampler the coda reads the block's input plus the "
                             "integration's endpoint, no pass's output: it takes no core read (core_read)")


PASS_KV = "loop_pass_kv"
"""The name each attention layer of a looped block publishes its first pass's keys and values under
(`PassKV`), its later passes reading their own layer's there beside their own (`Loop.pass_kv_window`):
one name for every layer, a stack's store holding each layer's row of it (`PassPublished`)."""


@dataclasses.dataclass
class SharedPassView:
    """The passes of a `Loop` with `shared_cache` over its block's own cache entries, which every
    pass reads and writes. Each later pass starts from the cache as the first pass found it
    (`first`), every entry but each KV store's positional leaves (`kv_cache.pooled_as`, dense and paged
    alike), which it takes as the pass before left them: its cursors where the first pass's
    started, so it writes the step's keys and values over the last pass's, and each recurrent mixer's
    state, convolution tail and memory as the step entered them, so it takes the step's tokens once
    rather than again after the pass before took them; a step over no cache enters none, so each pass
    opens its own fresh, and writes nothing to it (`dew.nn.kv_cache.Opening`), which the scanned passes
    read as the first pass opened it.
    The step leaves the cache as its last pass did. The entries of layers outside the block `layers`,
    [first, end), stay as each pass finds them: the prelude's, and those an exit's coda writes between
    the passes (`looping.run_loop`)."""
    layers: tuple[int, int]
    entering: Mapping | None = None
    observed: dict = dataclasses.field(default_factory=dict)
    """What the step sowed of the block's weights' use before the pass (`BY_CALL`), which the pass's own
    sows follow (`outside`)."""

    def first(self, variables: Mapping[str, Mapping]) -> dict:
        self.entering = variables.get('cache')
        return self._observing(variables)

    def _observing(self, variables: Mapping[str, Mapping]) -> dict:
        """`variables` with what the pass observes (`BY_CALL`) held back: it sows it afresh, entering
        none, as a pipeline's scan writes only the collections that enter it empty."""
        self.observed = {collection: dict(tree) for collection, tree in variables.items()
                         if collection in BY_CALL}
        return {collection: {} if collection in BY_CALL else tree for collection, tree in variables.items()}

    def _apart(self, name: str) -> bool:
        """Whether `name` is the entry of layers outside the block."""
        run = group_layers(name)
        return run is not None and (run.stop <= self.layers[0] or run.start >= self.layers[1])

    def inside(self, variables: Mapping[str, Mapping]) -> dict:
        rest = {collection: tree for collection, tree in self._observing(variables).items()
                if collection != 'cache'}
        held = variables.get('cache', {})
        # Positional KV leaves as the pass before left them (`pooled_as`), row state and cursors as entered.
        cache = {**{name: value for name, value in held.items() if self._apart(name)},
                 **{name: pooled_as(value, held.get(name)) if isinstance(value, Mapping) else value
                    for name, value in (self.entering or {}).items() if not self._apart(name)}}
        return {**rest, 'cache': cache} if cache else rest

    def outside(self, variables: Mapping[str, Mapping]) -> dict:
        return {**variables, **{collection: sows_appended(held, variables.get(collection, {}))
                                for collection, held in self.observed.items()}}


@dataclasses.dataclass
class PassView:
    """The collections a stack writes (`WRITTEN`), as one pass of a `Loop`
    sees them: its `count` layers' entries stored from `layers_{offset}`
    shown under its layers' own names, from `layers_{first}`.

    `inside` shows the pass those entries (a run's name moves with its first
    layer) and hides every other layer's, and keeps the tree it was given;
    `outside` puts the pass's entries back beside the others'. A name that
    is not a layer's is every pass's, and what the pass observes of its
    weights (`BY_CALL`) it sows at their own names, after every earlier
    call's. Flax calls `inside` before `outside` within one trace
    (`nn.map_variables`), which is what holding the tree relies on.
    """
    offset: int
    first: int
    count: int
    firsts: bool = False
    """Whether the pass reads its first pass's stores of its layers beside its own cache entries, each layer's
    stored under its own name (`kv_rings.with_first`): a later pass of a loop whose attention reads its first
    pass's keys (`Loop.pass_kv_window`), however much of its own the cache holds yet."""
    held: dict = dataclasses.field(default_factory=dict)
    shown: dict = dataclasses.field(default_factory=dict)
    """Where in each of its entries the pass was shown its first pass's stores (`kv_rings.with_first`), which
    `unshown` takes back out alone."""

    @staticmethod
    def _moved(name: str, by: int) -> str:
        run = group_layers(name)
        if run is None:
            return name
        return f'layers_{run.start + by}' if len(run) == 1 else group_name(run.start + by, len(run))

    def stored(self, name: str) -> str:
        """The name the pass's entry `name`, under its layers' own names, is stored by."""
        return self._moved(name, self.offset - self.first)

    def unshown(self, name: str, value):
        """The pass's entry `name` as it is stored: without the first pass's stores it was shown."""
        return without_first(value, self.shown.get(name, ()))

    def _ours(self, name: str) -> bool:
        """Whether `name` is a layer entry this pass stores, or a name of no layer."""
        run = group_layers(name)
        return run is None or self.offset <= run.start < self.offset + self.count

    def layers(self, tree: Mapping, *, cache: bool = False) -> dict:
        """A pass's layer entries alone, without holding a second copy of the whole collection; of the
        `cache`, beside its first pass's stores where the pass reads them (`firsts`)."""
        stop = self.offset + self.count
        own = {self._moved(name, self.first - self.offset): value for name, value in tree.items()
               if (run := group_layers(name)) is not None and self.offset <= run.start < stop}
        return self._beside_first(tree, own) if cache else own

    def _beside_first(self, tree: Mapping, own: Mapping) -> dict:
        """The pass's cache entries `own`, under its layers' own names, each of its layers' beside its first
        pass's stores where the pass reads them (`firsts`), from the first pass's entry stored by the same
        name in `tree`: an entry of its own made of them where it holds none yet, so a call opening the cache
        opens the pass's as its role is (`kv_rings.later_cache_of`)."""
        if not self.firsts:
            return dict(own)
        shown = dict(own)
        for name, first in tree.items():
            if (run := group_layers(name)) is not None and self.first <= run.start < self.first + self.count:
                entry, paths = with_first(own.get(name, {}), first)
                if paths:
                    shown[name], self.shown[name] = entry, paths
        return shown

    def inside(self, variables: Mapping[str, Mapping]) -> dict:
        self.held = {collection: dict(tree) for collection, tree in variables.items()}
        back = self.first - self.offset
        # What the pass observes it sows afresh, entering none, as a pipeline's scan writes only the
        # collections that enter it empty; `outside` appends it after the calls before.
        shown = {collection: {} if collection in BY_CALL else
                 {self._moved(name, back): value for name, value in tree.items() if self._ours(name)}
                 for collection, tree in self.held.items()}
        if 'cache' in shown:
            shown['cache'] = self._beside_first(self.held['cache'], shown['cache'])
        return shown

    def outside(self, variables: Mapping[str, Mapping]) -> dict:
        out = {collection: tree if collection in BY_CALL else
               {name: value for name, value in tree.items() if not self._ours(name)}
               for collection, tree in self.held.items()}
        for collection, tree in variables.items():
            if collection in BY_CALL:
                out[collection] = sows_appended(out.get(collection, {}), tree)
                continue
            out.setdefault(collection, {}).update(
                {self.stored(name): self.unshown(name, value) if collection == 'cache' else value
                 for name, value in tree.items()})
        return out


@dataclasses.dataclass
class ExitingPass:
    """A later pass of a loop whose pass before it exits (`Loop.exits_at`), as one step of the scan over the
    passes sees what the stack writes: the exit of the pass before it, the coda run under that exit's own
    entries (`exit_offset`, `coda`), and its block under its own (`block`), each shown under its layers'
    own names (`PassView`)."""

    block: PassView
    coda: PassView

    def layers(self, tree: Mapping, *, cache: bool = False) -> dict:
        return {**self.coda.layers(tree), **self.block.layers(tree, cache=cache)}

    def _own(self, name: str) -> PassView:
        """The view of the step's entry `name`: its block's or its coda's, by its layer."""
        run = group_layers(name)
        return self.coda if run is not None and run.start >= self.coda.first else self.block

    def stored(self, name: str) -> str:
        """The name the step's entry `name` is stored by (`PassView.stored`)."""
        return self._own(name).stored(name)

    def unshown(self, name: str, value):
        """The step's entry `name` as it is stored (`PassView.unshown`)."""
        return self._own(name).unshown(name, value)


@dataclasses.dataclass
class PassStack:
    """What later passes write, stacked on a leading pass axis as a scan over `views`' passes reads it,
    and each pass's back where the unrolled passes put it. A collection a stack writes (`WRITTEN`) holds
    a pass's layer entries under the names its view (`PassView`) stores them by, but for what a pass
    observes of the block's weights (`BY_CALL`); under `shared`, and for those, every pass's entries are
    the block's own, its sows extending them in pass order, and under `shared` the cache is the
    scan's carry, which comes back dropped. What a pass sows elsewhere (`appended`: captured
    intermediates, a name of no layer) extends the tuples it sows into at each leaf, pass by pass, as
    the unrolled passes' sows did. Unstacked (`stacked=False`), its one view's pass is mapped alone, as one
    call of a pass's program (`_Passes.once`) reads it: its entries unstacked, each sow made afresh and
    appended after it, so every pass's call sees the same tree. Flax calls `inside` before `outside`
    within one trace, which holding the tree relies on."""

    views: Sequence[PassView | ExitingPass]
    shared: bool = False
    appended: frozenset[str] = frozenset()
    stacked: bool = True
    held: dict = dataclasses.field(default_factory=dict)
    ran: jax.Array | None = None
    """Whether each pass ran under a count given per call (`sows_appended`'s `ran`); None, every pass did."""

    def _per_pass(self, collection: str) -> bool:
        """Whether `collection` keeps each pass's layer entries apart, under the pass's own names: none of
        what a pass observes of the block's weights (`BY_CALL`), which every pass sows at their names."""
        return collection in WRITTEN and collection not in BY_CALL and not self.shared

    def inside(self, variables: Mapping[str, Mapping]) -> dict:
        self.held = {collection: dict(tree) for collection, tree in variables.items()}
        out = {}
        for collection, tree in self.held.items():
            if self.shared and collection == 'cache':
                # The scan's carry, which each pass replaces with the step's entering cache.
                out[collection] = tree
            elif self._per_pass(collection):
                named = [view.layers(tree, cache=collection == 'cache') for view in self.views]
                out[collection] = (jax.tree.map(lambda *rows: jnp.stack(rows), *named)
                                   if self.stacked else named[0])
            else:
                # Each pass sows afresh; `outside` appends its sows to the step's.
                out[collection] = {}
        return out

    def outside(self, variables: Mapping[str, Mapping]) -> dict:
        out = {collection: dict(tree) for collection, tree in self.held.items()}
        for collection, tree in variables.items():
            if self.shared and collection == 'cache':
                continue
            kept = out.setdefault(collection, {})
            separate = [name for name in tree if group_layers(name)] if self._per_pass(collection) else []
            for index, view in enumerate(self.views):
                entries = (jax.tree.map(lambda leaf, index=index: leaf[index], dict(tree))
                           if self.stacked else dict(tree))
                for name in separate:
                    entry = entries.pop(name)
                    kept[view.stored(name)] = view.unshown(name, entry) if collection == 'cache' else entry
                if entries:
                    kept = sows_appended(kept, entries, None if self.ran is None else self.ran[index])
            out[collection] = kept
        return out



def run_period(run: nn.Module) -> int:
    """The layers each iteration of a scanned run runs (`sharding.scanned_run`'s period): a periodic run's
    body's (`PipelineStage`, `_run_module`), one for a run of like layers."""
    return len(run.specs) if isinstance(run, PipelineStage) else 1


def _run_module(block: Block, specs: Sequence[LayerSpec], first: int, count: int,
                period: int | None) -> "DecoderBlock | PipelineStage":
    """The module a scanned run of `count` layers from `first` repeats: one layer for like layers,
    for a periodic run its `period` layers as a pipeline's stage holds its own (`PipelineStage`), each
    run alone, named for the run's range. No layer of a period leaves what a later one reads (a
    provider), so it threads no store."""
    if period is None:
        return block(first, group_name(first, count))
    return PipelineStage(block=block, specs=tuple(specs[first:first + period]),
                         groups=tuple((index, 1) for index in range(period)), offset=first,
                         name=group_name(first, count))


def layer_boundary[Hidden](x: Hidden, following: nn.Module) -> tuple[Hidden, Mapping[str, object]]:
    """`x`, the input of a layer `following` runs next to, and `following`'s parameters, through one tie
    (`formed_together`: identity forward, so the forward's weight gathers schedule as before, its reverse
    holding their cotangents together): `x`'s cotangent leaves
    the layer only with `following`'s parameter gradients formed, so each of their reduce-scatters overlaps
    this layer's backward and is bound one layer behind it, at most two layers' unreduced gradients live at
    any depth (row 15471), where each projection's own tie held the layer below until its own reduce-scatter
    ended (`sharding.on_shards`, row 12898). `following` reads the parameters returned, its projections
    leaving out their own ties (`sharding.tied_at_layer`); a run no boundary precedes keeps its own (the
    call's first, `_scanned_runs`). Only a run of one layer is tied: a
    scanned run's parameters are stacked and read a layer at a time inside its scan's body, so its layers
    keep their projections' own ties, and no boundary spans one (a run of one layer before or after it keeps
    its own). The one boundary a stack ties one layer's values to its neighbour's at."""
    tied, params = formed_together(x, following.variables["params"])
    return tied, params


def tied_runs(groups: Sequence[tuple[int, int]]) -> frozenset[int]:
    """The runs of `groups` (each its first layer and its count of layers) a training step's stack ties at the
    boundary before them (`layer_boundary`): a run of one layer after another run of one layer. None before
    the first (no boundary precedes it: its projections keep their own ties, a lone layer's as every one's
    outside a stack), and none across a scanned run (a tie before one would hold the next layer's unreduced
    gradients across the whole run's backward)."""
    return frozenset(position for position in range(1, len(groups))
                     if groups[position - 1][1] == 1 and groups[position][1] == 1)


def _stepped_tied(step: Callable, held: Mapping[str, object] | None, run: nn.Module,
                  x: jax.Array | DeferredWrite, per_layer_input, store, given) -> tuple:
    """`step` of a run of one, its parameters the boundary before it `held` where it tied them
    (`layer_boundary`), traced as a tied layer (`sharding.tied_at_layer`); as it is where none did."""
    if held is None:
        return step(run, x, per_layer_input, store, given)
    tied = nn.map_variables(step, "params", trans_in_fn=lambda variables: {**variables, "params": held},
                            init=False, mutable=False)
    with tied_at_layer():
        return tied(run, x, per_layer_input, store, given)


def _defer_gated_run(run: "DecoderBlock | PipelineStage", following: "DecoderBlock | PipelineStage | None",
                     x: jax.Array | DeferredWrite, *, count: int, periodic: bool, layer_bank, run_writes,
                     fetching: bool, train: bool, decode: bool, store, inputs,
                     body_specs: Sequence[LayerSpec], defer_exit: bool) -> bool:
    """Whether `run` should leave its FFN gated write deferred (`DeferredWrite`) for the next site."""
    if layer_bank is not None or fetching:
        return False
    if count == 1:
        return run.defers_gated_write() and ((following is not None and following.accepts_deferred_write())
                                             or (following is None and defer_exit))
    if periodic or not run.defers_scanned_carry(x):
        return False
    return not (run_writes is None and _updates_in_backward(
        run, body_specs, train=train, decode=decode, fetching=fetching, store=store, inputs=inputs))


def _carry_deferred(x: jax.Array | DeferredWrite) -> jax.Array | DeferredWrite:
    """Apply `residual_carry` to streams (and matching placement to a `DeferredWrite`'s output/injection)."""
    if not isinstance(x, DeferredWrite):
        return residual_carry(x)
    from ..sharding import RESIDUAL, logical_spec, placed_back

    return deferred_write(
        residual_carry(x.streams),
        residual_carry(x.output),
        placed_back(logical_spec((*RESIDUAL[:-1], None), x.injection.shape), x.injection),
        match_streams=True,
    )


def _make_run_step(*, bank, run_writes, passes, defer_layer: bool, train: bool, decode: bool,
                   attention_metadata) -> Callable:
    """Build the per-iteration `step` callable for `_scanned_runs`, preserving its `step` scope name."""
    def step(layer, carry, per_layer_input, store, given, *, row=None, write_row=None):
        written = None if store is None else {**passes.stripped(store), **given}
        writes = None if run_writes is None or write_row is None else run_writes.at(*write_row)
        stage = isinstance(layer, PipelineStage)
        step_bank, carry, applied, span = _iteration_bank(bank, carry, row, writes, stage=stage)
        slot = None if writes is None or stage or span is not None else writes.slot(0)
        if slot is not None:
            written = {**(written or {}), WRITE_CONTROL_KEY: slot}
        read = {} if step_bank is None else {"prior_bank": step_bank}
        defer_kw = {"defer_write": True} if defer_layer and not stage else {}
        out = layer(carry, train=train, decode=decode, kv_store=written, per_layer_input=per_layer_input,
                    attention_metadata=attention_metadata, **read, **defer_kw)
        layer_writes = None
        if isinstance(out, WriteCarry):
            out, layer_writes = out.stream, out.writes
        elif slot is not None and written is not None:
            layer_writes = written.pop(WRITE_CONTROL_KEY).written
        if applied is not None:
            out = applied.unshifted(out)
        out = out if span is None else span.carried(out)
        return out, passes.changes(written, store), layer_writes, passes.of(written, given)

    return step


def _scanned_runs(runs: "Sequence[DecoderBlock | PipelineStage]", groups: Sequence[tuple[int, int]],
                  specs: Sequence[LayerSpec], x: jax.Array | DeferredWrite, *,
                  fetching: bool, train: bool, decode: bool, kv_store, per_layer_input, attention_metadata,
                  remats: Sequence[RematPolicy | None],
                  prior_bank: (jax.Array | ReadBank | PeriodReads | SpanReads | PassRead | WriteSpec
                               | None) = None,
                  publishes: bool = True,
                  defer_exit: bool = False) -> jax.Array | DeferredWrite | SpanCarry | WriteCarry:
    """`run_stack` without the inference prefetch: each run of one layer called as the plain loop calls it,
    and each longer run under flax's scan, a periodic run's (a `PipelineStage` of its period) over its
    repeats. Training, or a forward that keeps intermediates, through host-resident banks scans with
    the fetch mapped onto each row under remat (`run_stack`). A training step's run of one ties the input of
    the run before it to its parameters (`layer_boundary`) and reads them as tied. A residual-read pass's
    sub-blocks as one scan of their period (`SpanReads`) carry their state beside the stream, each
    iteration's layers reading its sub-block's reads (`PeriodReads`), and return both (`SpanCarry`)."""
    # A training step's runs whose weights the layout places apart (`weights_apart`), whose gradients a
    # reduce-scatter forms: replicated (one device, or an Auto data-parallel mesh's), none moves, and the
    # projections run as they did (row 15908). Nor inside a scanned run's body (a period's layers each a run
    # of one): there a tie makes the scan's backward save the tied parameters a layer per iteration, its
    # temporaries the larger (row 15471's probe).
    write_spec, pass_slot, layer_bank = _writes_apart(prior_bank)
    ties = train and not decode and not fetching and prior_bank is None and not within_scanned_run()
    # The parameters the boundary before this run tied, which it reads in place of its own (`layer_boundary`,
    # `tied_runs`).
    tying, tied = tied_runs(groups), None
    base_layer = groups[0][0] if groups else 0
    collected_writes: list[jax.Array] = []
    for position, (run, (first, count), remat) in enumerate(zip(runs, groups, remats, strict=True)):
        if layer_bank is not None:
            x = materialize_streams(x)
        if (layer_bank is not None and not decode
                and not isinstance(layer_bank, ReadBank | PeriodReads | SpanReads | PassRead)):
            # `x`'s cotangent leaves each run only with the bank's formed (`formed_together`): the bank's
            # cotangent summed over the layers above in one accumulator before the layers below run, rather
            # than every merge site's `[B, S, blocks, D]` one held live to the pass's end (row 11713); every
            # run a pass's bank reaches is one of these, its message blocks' among them (row 11821).
            x, layer_bank = formed_together(x, layer_bank)
        periodic = isinstance(run, PipelineStage)
        inputs, store, read_rows = _run_inputs_and_rows(
            run, specs[first], first, count, periodic=periodic, kv_store=kv_store,
            per_layer_input=per_layer_input, prior_bank=layer_bank, publishes=publishes)
        body_specs = run.specs if periodic else (specs[first],)
        run_writes, write_rows = _run_writes(write_spec, pass_slot, layer_bank, first - base_layer, count,
                                             len(body_specs))
        passes = _run_passes(store, body_specs, first, count)
        following = runs[position + 1] if position + 1 < len(runs) else None
        defer_layer = _defer_gated_run(
            run, following, x, count=count, periodic=periodic, layer_bank=layer_bank, run_writes=run_writes,
            fetching=fetching, train=train, decode=decode, store=store, inputs=inputs,
            body_specs=body_specs, defer_exit=defer_exit)
        step = _make_run_step(bank=layer_bank, run_writes=run_writes, passes=passes, defer_layer=defer_layer,
                              train=train, decode=decode, attention_metadata=attention_metadata)
        stepped = (functools.partial(step, row=_first_read_row(layer_bank, read_rows), write_row=write_rows)
                   if count == 1 and (read_rows is not None or write_rows is not None) else step)
        if fetching:
            # Scan variables are xs, not closed-over bank slices. Native
            # transposition stacks host cotangent rows instead of adding
            # a whole-bank device accumulator. Remat retains the original
            # host operand and refetches only this layer in backward
            # (MaxText layers/decoders.py:544-565).
            # Its policy no rung's: the whole layer recomputed in the backward (`fixed_remat`). A table the
            # layer reads by its rows stays in host memory, its rows alone crossing (`fetched_layer`, row
            # 19419).
            stepped = nn.remat(fixed_remat(nn.map_variables(
                stepped, mapped_collections=True, trans_in_fn=fetched_layer, init=False, mutable=True)))
        held, tied = tied, None
        if ties and position + 1 in tying and following is not None and weights_apart(following):
            x, tied = layer_boundary(x, following)
        if count == 1:
            layer_input = None if inputs is None else inputs.layer(0)
            x, written, layer_writes, published = _stepped_tied(stepped, held, run, x, layer_input, store,
                                                                passes.row(store))
            collected_writes.extend(layer_writes or ())
            passes.update(store, written, passes.iterated(published, periodic=False), scanned=False)
        elif layer_bank is None and run_writes is None and _updates_in_backward(
                run, body_specs, train=train, decode=decode, fetching=fetching, store=store, inputs=inputs):
            # A run reading a pass's bank scans as below: the in-backward run applies a layer on its weights
            # and the call's metadata alone (`_updated_in_backward`), its carry placed as below's.
            x = _updated_in_backward(run, residual_carry(materialize_streams(x)), attention_metadata,
                                     remat, first)
        elif len(runs) == 1 and _spans_alone(layer_bank, run, materialize_streams(x), periodic=periodic,
                                             train=train, decode=decode, fetching=fetching, inputs=inputs):
            x = materialize_streams(x)
            kept = _kept_without_a_rung(remat) if remat is None or remat.recompute else None
            spanned, published = spanned_run(
                run, x if layer_bank is None else SpanCarry(x, layer_bank.state), layer_bank, read_rows,
                attention_metadata=attention_metadata, first=first, kept=kept,
                chunk=remat.spanned_chunk if isinstance(remat, RematPolicy) else None,
                store=store, write_spec=run_writes, passes=passes, body_specs=body_specs)
            passes.update(store, {}, published, scanned=True)
            return spanned
        else:
            # The run's scope is the decoder's own, its iterations' parameters stored at its layers
            # (`scanned_run`).
            if defer_layer:
                if isinstance(x, jax.Array):
                    x = DeferredWrite(x, jnp.zeros_like(x[:, :, 0, :]), jnp.zeros_like(x[..., 0]))
                x = _carry_deferred(x)
            else:
                x = residual_carry(materialize_streams(x))
            with scanned_run(run.path, first, run_period(run)):
                carry = (SpanCarry(materialize_streams(x), layer_bank.state)
                         if isinstance(layer_bank, SpanReads) else x)
                x, layer_writes, published = _scanned_run(
                    run, carry, stepped, store, inputs, count=count, periodic=periodic, fetching=fetching,
                    train=train, decode=decode, remat=remat, read_rows=read_rows, write_rows=write_rows,
                    passes=passes, body_specs=body_specs)
            collected_writes.extend(layer_writes or ())
            passes.update(store, {}, published, scanned=True)
            if (following is not None and not following.accepts_deferred_write()) or (
                    following is None and not defer_exit):
                x = materialize_streams(x)
    if collected_writes:
        return WriteCarry(materialize_streams(x), tuple(collected_writes))
    return x if defer_exit else materialize_streams(x)


type _LayerBank = jax.Array | ReadBank | PeriodReads | SpanReads | PassRead | None
"""What a run's layers read beside their input (`_scanned_runs`)."""


def _writes_apart(prior_bank: _LayerBank | WriteSpec
                  ) -> tuple[WriteSpec | None, WriteSlot | None, _LayerBank]:
    """A call's write control apart from the bank its layers read (`_scanned_runs`): the call's spec
    (`WriteSpec`), its own or its bank's, a pass's one layer's slot apart from its read, and the bank."""
    spec = (prior_bank if isinstance(prior_bank, WriteSpec) else
            prior_bank.writes if isinstance(prior_bank, ReadBank | PeriodReads | SpanReads) else None)
    if isinstance(prior_bank, PassRead):
        slot = prior_bank.write_slot
        return spec, slot, prior_bank if slot is None else dataclasses.replace(prior_bank, write_slot=None)
    return spec, None, None if isinstance(prior_bank, WriteSpec) else prior_bank


def _iteration_bank(bank, carry, row, writes: WriteSpec | None, *, stage: bool) -> tuple:
    """What an iteration of a run reads beside its input (`_scanned_runs`'s step), with its write control
    (`writes`, its layers' of the run's): a sub-block a period its state's reads, the stream and the state
    carried; a period's stage its rows of a read bank, or its control alone; a layer of a read bank its
    read applied to its input (`bank_shifted`), and what it reads of it beside (`PassRead`): its
    feed-forward's read where its sublayers read apart, the stream before it where its mixer differences
    against it. Returns the bank, the carry, the applied read and the span."""
    if isinstance(bank, SpanReads):
        carry, span = carry
        return bank.at(span, row, writes=writes), carry, None, span
    if isinstance(bank, ReadBank) and stage:
        return dataclasses.replace(bank, parameters=row, first=0, writes=writes), carry, None, None
    if bank is None and stage:
        return writes, carry, None, None
    if isinstance(bank, ReadBank | PeriodReads):
        assert row is not None  # a read bank's run reads its rows (`read_rows`)
        applied = bank_shifted(bank, carry, row.read)
        read = (PassRead(applied, None if row.mid is None else bank, row.mid, bank.differential)
                if row.mid is not None or bank.differential else None)
        return read, applied.shifted, applied, None
    return bank, carry, None, None


def _run_writes(spec: WriteSpec | None, slot: WriteSlot | None, bank, offset: int, count: int,
                period: int) -> tuple[WriteSpec | None, tuple | None]:
    """A run's write control and the rows its iterations read of it, its controlled layers' priors and
    tables: a sub-block scan's (`SpanReads`) the span's own; of the call's `spec`, the run's `count` layers
    from `offset`, relative to its `period` (`WriteSpec.run`, a run of one its layer's `window`); a pass's
    one layer's `slot`. None for both where the run controls no layer."""
    if isinstance(bank, SpanReads):
        writes = spec
    elif spec is not None:
        writes = spec.window(offset, 1) if count == 1 else spec.run(offset, period, count // period)
    elif slot is not None and count == 1:
        writes = WriteSpec((0,), None if slot.prior is None else (slot.prior,),
                           None if slot.tables is None else (slot.tables,), slot.weights, slot.eps,
                           names=(slot.names,))
    else:
        writes = None
    return writes, None if writes is None else (writes.prior, writes.tables)


def _run_store(kv_store, specs: Sequence[LayerSpec], count: int, *, publishes: bool):
    """The publications (`kv_store`) a run of `count` layers of `specs` (a period's every layer) is handed:
    a run of one where its stack publishes, a provider being always one (`LayerSpec.provider`: its spec holds
    its index, which no other layer's equals), and any run holding a layer that reads its keys and values from
    an earlier one (`LayerSpec.kv_shared`), which only reads them. A periodic run's layers repeat, so none
    provides, and they read what the layers before the run left; a period's own layers publish nothing
    (`publishes`, `PipelineStage`). None for the rest: a layer handed a store leaves its keys and values in
    it, and defers no prologue (`Attention._defers`)."""
    if kv_store is None or not ((publishes and count == 1)
                                or any(spec.kv_shared or spec.pass_names for spec in specs)):
        return None
    return kv_store


@dataclasses.dataclass(frozen=True)
class RunPasses:
    """A run's rows of what a loop's passes publish (`PassPublished`, `LayerSpec.pass_names`): each name's
    positions in the run's period (a run of one's layer, a scan's like layers, a period's layers), the
    run's layers from `first` its `repeats` of `period`, and the names whose rows of them the store holds,
    which a later pass's layers read where a first pass's publish them. Each position's rows stack across
    the repeats alone, a period's positions being layers of their own shapes."""

    positions: Mapping[str, tuple[int, ...]]
    first: int
    repeats: int
    period: int
    read: frozenset[str]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.positions)

    def layers(self, position: int) -> tuple[int, ...]:
        return run_layers(self.first, self.repeats, self.period, (position,))

    def row(self, store) -> dict:
        """A run of one's own rows of what it reads."""
        return {name: store[name].row(self.first) for name in self.read}

    def rows(self, store) -> dict:
        """A scan's rows of what its layers read, each position's `[repeats, ...]`."""
        return {name: {position: store[name].taken(self.layers(position))
                       for position in self.positions[name]} for name in self.read}

    def at(self, rows: Mapping, index) -> dict:
        """Iteration `index`'s rows of a run of like layers (`rows`' slices) as its store holds them."""
        return self.given(jax.tree.map(lambda leaf: leaf[index], rows), periodic=False)

    def given(self, rows: Mapping, *, periodic: bool) -> dict:
        """An iteration's rows (`rows`' slices) as its store holds them: a period's stage's as rows of its own
        layers, a layer's its row."""
        return {name: PassPublished(tuple(((position,), jax.tree.map(lambda leaf: leaf[None], row))
                                      for position, row in held.items())) if periodic else held[0]
                for name, held in rows.items()}

    def iterated(self, published: Mapping, *, periodic: bool) -> dict:
        """An iteration's publications, each position's row: a period's stage's of its own layers, a
        layer's its own."""
        return {name: {position: value.row(position) for position in self.positions[name]
                       if value.holds((position,))} if periodic
                else {0: value} for name, value in published.items()}

    def stripped(self, store: Mapping) -> dict:
        """`store` but for what the passes publish, which a run's layers read their own rows of alone."""
        return {name: value for name, value in store.items() if name not in self.positions}

    def changes(self, written, store) -> dict:
        """What an iteration changed in its store `written`, but for what the passes publish (`of`)."""
        return {} if written is None or store is None else {
            name: value for name, value in written.items() if name not in self.positions
            and value is not store.get(name)}

    def of(self, written, given: Mapping) -> dict:
        """What an iteration's layers published into their store `written`: what they were not given."""
        return {} if written is None else {name: written[name] for name in self.names
                                           if name not in given and name in written}

    def update(self, store, written: Mapping, published: Mapping, *, scanned: bool) -> None:
        """Leave in `store` a run's changes (`written`) and its rows of what it published: a scan's
        iterations' `[repeats, ...]` each position's, a run of one's row."""
        if store is None:
            return
        store.update(written)
        rows = published if scanned else jax.tree.map(lambda leaf: leaf[None], published)
        for name, held in rows.items():
            for position, stacked in held.items():
                store[name] = (store.get(name) or PassPublished()).with_rows(self.layers(position), stacked)


def _run_passes(store, specs: Sequence[LayerSpec], first: int, count: int) -> RunPasses:
    """The run's rows of what the passes publish (`RunPasses`) of its period's `specs` from layer `first`,
    `count` layers; none where it is handed no store."""
    period = len(specs)
    positions: dict[str, tuple[int, ...]] = {}
    if store is not None:
        for position, spec in enumerate(specs):
            for name in spec.pass_names:
                positions[name] = (*positions.get(name, ()), position)
    repeats = count // period
    read = frozenset(name for name, held in positions.items()
                     if rows_held(store.get(name), run_layers(first, repeats, period, held)))
    return RunPasses(positions, first, repeats, period, read)


def layer_store(store: Mapping, spec: LayerSpec, index: int) -> dict:
    """A copy of `store` as layer `index` of `spec` reads it: of what the passes publish (`PassPublished`),
    its own row where the store holds one, none where its first pass is yet to publish it."""
    return {**{name: value for name, value in store.items() if name not in spec.pass_names},
            **{name: rows.row(index) for name in spec.pass_names
               if rows_held(rows := store.get(name), (index,))}}


def _run_inputs_and_rows(run, first_spec: LayerSpec, first: int, count: int, *, periodic: bool,
                         kv_store, per_layer_input, prior_bank, publishes: bool = True):
    """Prepare per-layer inputs, KV store (`_run_store`), and residual-read rows for one scanned or singleton
    run."""
    inputs = None if per_layer_input is None else per_layer_input.span(first, count)
    store = _run_store(kv_store, run.specs if periodic else (first_spec,), count,
                       publishes=publishes and not periodic)
    if periodic and inputs is not None:
        period = len(run.specs)
        inputs = jax.tree.map(lambda leaf, period=period: leaf.reshape(
            *leaf.shape[:2], leaf.shape[2] // period, period, *leaf.shape[3:]), inputs)
    read_rows = (prior_bank.rows(first, count) if isinstance(prior_bank, ReadBank | PeriodReads) or (
        isinstance(prior_bank, SpanReads) and prior_bank.parameters is not None) else None)
    if periodic and read_rows is not None:
        period = len(run.specs)
        read_rows = jax.tree.map(lambda leaf, width=period: leaf.reshape(
            -1, width, *leaf.shape[1:]), read_rows)
    return inputs, store, read_rows


def _first_read_row(prior_bank, read_rows):
    """Row for a singleton run (`count == 1`): already squeezed when `PeriodReads` pre-split its groups."""
    if isinstance(prior_bank, PeriodReads) and prior_bank.split_groups:
        return read_rows
    return jax.tree.map(lambda leaf: leaf[0], read_rows)


def _scanned_step(layer, carry, operands, *, store, step, rows, inputs, policy, quantized, experts,
                  carried, parents, entering, periodic, passes, train_unroll):
    """One iteration of `_scanned_run`'s `nn.scan`, slicing `inputs`, mapping cached/expert/quantized/row
    collections, and applying the row remat policy."""
    index, row, write_row, pass_rows = operands
    carry, at = carry if carried else (carry, index)
    per_layer_input = jax.tree.map(
        lambda leaf: jax.lax.dynamic_index_in_dim(leaf, index, axis=2, keepdims=False), inputs)

    def layered(layer, carry):
        out, _, writes, published = step(layer, carry, per_layer_input, store,
                                         passes.given(pass_rows, periodic=periodic), row=row,
                                         write_row=write_row)
        return out, (writes, passes.iterated(published, periodic=periodic))

    if carried:
        bank = {'cache': layer.variables['cache']}
        layered = nn.map_variables(
            layered, 'cache', init=False, mutable=True,
            trans_in_fn=functools.partial(cache_at_layer, layer=at, rows=parents, hosted=index,
                                          entering=entering),
            trans_out_fn=functools.partial(cache_from_layer, bank, layer=at, alike=True))
    if experts:
        layered = nn.map_variables(layered, (BANKED_EXPERTS,), init=False, mutable=False,
                                   trans_in_fn=functools.partial(at_iteration, layer=at))
    if quantized:
        layered = nn.map_variables(layered, 'params', init=False, mutable=False, trans_in_fn=held_scales)

    def left(stepped_out) -> tuple:
        out, writes = stepped_out
        return ((out, at + 1) if carried else out), writes

    if not rows:
        return left(layered(layer, carry))

    def read(layer, carry, index):
        with contextlib.nullcontext() if train_unroll else scanned_remat():
            return nn.map_variables(layered, (LAYER_ROWS, *rows), init=False, mutable=False,
                                    trans_in_fn=functools.partial(_rows_joined, index=index))(
                layer, carry)

    rematted = nn.remat(read, policy=policy, prevent_cse=train_unroll)
    return left(rematted(layer, carry, index))


def _scanned_run(run: nn.Module, x, step: Callable, store, inputs, *, count: int, periodic: bool,
                 fetching: bool, train: bool, decode: bool, remat: RematPolicy | None, read_rows=None,
                 write_rows=None, passes: RunPasses,
                 body_specs: Sequence[LayerSpec] = ()) -> tuple:
    """A run of `count` like layers (a periodic run's repeats of its period) under flax's scan, each
    iteration calling `step` on its layer (`_scanned_runs`): its output, its write control's writes in layer
    order (None where `write_rows` controls none, or a sub-block scan's state carries them), and what its
    layers published for later passes (`passes`, each name's `[repeats, positions, ...]`, read rows in)."""
    # A longer run's layers share keys or own them, so they only read the store, but for their rows of what
    # the passes publish: a provider is always a run of one (`run_stack`). The layers the run holds a row each
    # (`LAYER_ROWS`) are closed over whole, each iteration reading its row in place, by the iteration's index,
    # into the collections they join (`_rows_joined`), recomputed in the backward (`_rows_recomputed`); every
    # other collection scans its stacked layers.
    rows = tuple(run.variables.get(LAYER_ROWS, {}))
    repeats = count // len(run.specs) if periodic else count
    # A served quantized run's scales read as the unrolled stack reads them (`held_scales`).
    quantized = (not run.is_mutable_collection('params')
                 and holds_quantized(run.variables.get('params', {})))
    # A decoding run whose params it reads alone hands its experts' kernels to each iteration whole beside
    # its index, which the grouped matmul reads in place (`expert_parameters.Layered`), as a bank's run does
    # (`_apart`): sliced by the scan, each layer's experts were copied out every step, 45% of a
    # Qwen3-30B-A3B decode step on an H100 (row 1346). A training or non-decode run scans them on their layer
    # axis: broadcast whole as a scan constant, reverse mode accumulates full-stack cotangents per layer and
    # narrow copies never follow a scan's constants. A fetched run's kernels lie in host memory, of which each
    # iteration fetches its layer's alone (`fetched`): handed whole, each would copy every layer's over. A
    # served quantized run's banks too, read at the layer where their stack holds them
    # (`expert_rules.ruled_product`): sliced, each layer's codes were cut out and widened every step.
    from dew.nn.dense import QUANTIZATION

    experts = (decode and not train and not fetching
               and not run.is_mutable_collection('params')
               and holds_experts(run.variables.get('params', {}), run.variables.get(QUANTIZATION)))
    whole = tuple(name for name, held in ((LAYER_ROWS, rows), (BANKED_EXPERTS, experts)) if held)
    # A decode carries the run's cache whole, each layer reading and writing its keys and values where the
    # bank holds them (a step's tokens at their slots alone) and its other leaves as its slice written back,
    # as the prefetched run carries it (`_prefetched_run`), but the cursor and table its layers hold alike
    # (`kv_cache.cache_at_layer`). As the scan's input and output, each step wrote a second bank (row 14219).
    carried = decode and run.is_mutable_collection('cache') and bool(run.variables.get('cache'))
    # A regrouped call's rows (a beam's parents), each layer gathering its own slice as it steps.
    parents = regrouped_rows(run.path) if carried else None
    entering = {'cache': run.variables['cache']} if carried else {}

    policy = _rows_recomputed(remat)
    train_unroll_n = (
        scan_unroll(body_specs, repeats)
        if train and not decode and not fetching and not carried and not run.is_initializing() else 1
    )
    train_unroll = train_unroll_n > 1
    # Unroll short device-resident CUDA decode scans (`S <= 8`, `repeats <= 8`) straight-line so
    # XLA captures the full decode pass into one monolithic CUDA graph (`CommandBufferThunk`),
    # keeping stacked weights/caches in place while respecting explicit `layer_scan="scanned"`.
    stream_leaves = jax.tree.leaves(x.stream if isinstance(x, SpanCarry) else x)
    stream_leaf = stream_leaves[0] if stream_leaves else None
    decode_unroll = (
        decode and carried and not train and not fetching and not run.is_initializing()
        and generation.capability(generation.device_generation()) is not None
        and generation.kernel_named(generation.Choice.LAYER_SCAN) != "scanned"
        and repeats <= 8
        and isinstance(stream_leaf, jax.Array) and stream_leaf.ndim >= 2
        and stream_leaf.shape[1] <= 8
        and not on_host(run.variables.get('cache', {}))
    )
    unroll = repeats if decode_unroll else train_unroll_n
    unrolled_scan = unroll == repeats

    def scanned(layer, carry, operands):
        return _scanned_step(
            layer, carry, operands, store=store, step=step, rows=rows, inputs=inputs, policy=policy,
            quantized=quantized, experts=experts, carried=carried, parents=parents, entering=entering,
            periodic=periodic, passes=passes, train_unroll=train_unroll)
    # A parameter its module boxed (`nn.with_logical_partitioning`) stacks with an unnamed layer
    # axis, which the run's view cuts off again per layer (`_rows`). A decode step's rows it
    # broadcasts exist before the scan and it outputs nothing broadcast, so flax's trace of its body
    # for what it broadcasts is not taken (`check_constancy_invariants`): that check refuses a body
    # holding an effect that reads the carry, an interpreted launch's (row 12077: a quantized paged
    # step). Every other call keeps it, whose trace its random streams advance through, so an init
    # draws as it did.
    apart = (*whole, *(('cache',) if carried else ()))
    scanning = nn.scan(scanned, variable_axes={nn.DenyList(apart) if apart else True: 0},
                       variable_broadcast=whole or False, variable_carry='cache' if carried else False,
                       split_rngs={True: True}, length=repeats, unroll=unroll,
                       metadata_params={nn.PARTITION_NAME: None},
                       check_constancy_invariants=not decode and run.is_initializing())
    if experts:
        # The expert kernels moved out of scanned params / QUANTIZATION into the broadcast collection.
        moved_cols = (('params', QUANTIZATION, BANKED_EXPERTS)
                      if QUANTIZATION in run.variables else ('params', BANKED_EXPERTS))
        scanning = nn.map_variables(scanning, moved_cols, init=False, mutable=False,
                                    trans_in_fn=experts_apart)
    # What a decode's layers compute alike, their tokens' places and angles, is computed once.
    if decode and not run.is_initializing() and not unrolled_scan:
        scanning = staged_scan(scanning, hoisted)
    # It counts its layers in the carry, which XLA takes for the loop's own counter, so a kernel reads its
    # layer's keys and values where the bank holds them (`DynamicSliceFusionRewriterV2`), not a copy (row
    # 19928). Host memory is sliced by the scan's index: XLA evaluates no counter past its barrier (`_entry`).
    operands = (jnp.arange(repeats), read_rows, write_rows, passes.rows(store))
    ended, (scanned_writes, published) = scanning(run, (x, jnp.int32(0)) if carried else x, operands)
    out = ended[0] if carried else ended
    # Each iteration's writes in layer order (`flatten_periodic_writes`): a sub-block scan's its state
    # carries on, any other run's the call's.
    writes = None if scanned_writes is None else flatten_periodic_writes(scanned_writes, repeats)
    if writes is not None and isinstance(out, SpanCarry):
        return out._replace(state=dataclasses.replace(out.state, writes=writes)), None, published
    return out, writes, published


def _spans_alone(bank: jax.Array | ReadBank | PeriodReads | SpanReads | PassRead | None, run: nn.Module, x,
                 *, periodic: bool, train: bool, decode: bool, fetching: bool,
                 inputs) -> TypeIs[SpanReads | None]:
    """Whether a run takes the write-once reverse (`spanned.spanned_run`): a residual-read pass's over its
    period's repeats (`SpanReads`: a later evaluation's reading its finished offsets, a first pass's reading
    none), or one reading no bank in a pass the loop recomputes (`spanned.in_recomputed_pass`), a layer or a
    period a sub-block, whose checkpoint then keeps its endpoints, not its layers' scan replayed whole; a
    training forward over a stream `x` that is one array (no single-pass hyper-connected carry), its
    layers' parameters stacked as its scan reads them (made: no initialization's), reading no per-layer
    input, host bank or row a layer reads where it lies (`LAYER_ROWS`), and under no capture of its
    modules' outputs (an `intermediates` collection open: a caller's `capture_layers`), whose scope a layer
    applied on its own would leave. An interceptor's or a quantizer's run spans too: its
    sub-blocks' program is staged where the forward runs them, under its hooks (`spanned._staged`), drawing
    each stream they draw a row each (`scoped.fanned_streams`, row 17115's review)."""
    return (((isinstance(bank, SpanReads) and periodic) or (bank is None and in_recomputed_pass()))
            and isinstance(x, jax.Array) and train and not decode and not run.is_initializing()
            and not fetching and inputs is None and LAYER_ROWS not in run.variables
            and not run.is_mutable_collection('intermediates'))


def _updates_in_backward(run: nn.Module, specs: Sequence[LayerSpec], *, train: bool, decode: bool,
                         fetching: bool, store, inputs) -> bool:
    """Whether a scanned run updates in its backward (`dew.nn.in_backward`): inside a step's plan, a
    training forward of a run of like layers, or of a period's layers repeated, that holds its parameters
    as the plan's state does, writes nothing but its output (no cache, routing statistics, probes or
    delayed-scaling NVFP4 amaxes: `WRITTEN`, `NVFP4_AMAX`, which a layer applied on its own would sow into
    nothing, row 12721), reads no store, per-layer input or host bank, routes no layer (`specs`), and runs
    under no interceptor (an adapter's, a quantizer's), whose scope a layer applied on its own would leave.
    Rows it reads where they lie (`LAYER_ROWS`) are read-only: the plan hands its norms to no run whose
    trained weights it holds as rows (`dew.training.transaction._in_backward_runs`)."""
    current = in_backward.plan()
    if current is None or not train or decode or fetching or store is not None:
        return False
    if inputs is not None or any(spec.routed or spec.hash_routed for spec in specs) or INTERCEPTED.value:
        return False
    if QUANTIZED_TRACE.value is not None:
        return False
    held = run.variables
    if any(name not in held for name in (*current.moments, in_backward.NORMS)):
        return False
    return not any(run.is_mutable_collection(name) for name in (*WRITTEN, "intermediates", NVFP4_AMAX))


def _kept_without_a_rung(remat: RematPolicy | None) -> tuple[str, ...]:
    """Every named residual (`RESIDUALS`) a scanned run keeps where its block names no saving rung,
    dropping any `remat.recompute` asks the layers to recompute themselves, while recomputing the
    elementwise values between them as XLA's fusions of a layer at a time do (row 4098), and the gathered
    weights where the step's plan keeps them (`with_gathered`)."""
    recomputed = () if remat is None else remat.recompute
    return with_gathered(name for name in RESIDUALS if name not in recomputed)


def _updated_in_backward(run: nn.Module, x, attention_metadata, remat: RematPolicy | None,
                         first: int) -> jax.Array:
    """A scanned run as `dew.nn.in_backward.scanned_run` computes it: each layer the run's own module
    applied on its row of the run's weights, its dropout drawn from a key of its own split from the run's,
    under the layer's rung, or where it names none or recomputes named residuals itself every named residual
    it does not recompute (`_kept_without_a_rung`): no more than the ladder's next rung, as unscanned, where
    the recomputing rung kept every value, more than no rung.
    Its masks are this program's own, as a stack's a layer at a time and its scan's each are: Linen's scan
    splits the run's key below the scope's own fold, which no public form reads."""
    held = run.variables
    current = in_backward.plan()
    assert current is not None
    weights = held["params"]
    count = jax.tree.leaves(weights)[0].shape[0]
    # What each layer reads of its own beside its weights: its read-only collections (a frozen layer
    # scalar's, a differential extension's head selection), stacked on the run's layer axis as its weights
    # are, which the layer's call takes as the ordinary scan's does. Its rows (`LAYER_ROWS`, a frozen base's
    # read where they lie) every layer reads whole, its own at its index, joined into the collections they
    # belong to (`_rows_joined`) and read again from the index in the backward (`_rows_recomputed`), as the
    # ordinary scan reads them; none differentiated.
    updated = {"params", in_backward.MASTERS, in_backward.NORMS, LAYER_ROWS, *current.moments}
    constants = {name: tree for name, tree in held.items() if name not in updated}
    rows = held.get(LAYER_ROWS)
    # A period's norms lie under its first position, as its layers do (`PipelineStage.position`).
    norms = held[in_backward.NORMS]
    norms = norms[run.position(0)] if isinstance(run, PipelineStage) else norms

    def updating(apply, rngs):
        def applied(weights_i, carry, own, metadata, held, rows):
            rng_i, constants_i, index = own
            variables = {"params": weights_i, **constants_i}
            variables = variables if rows is None else _rows_joined({**variables, LAYER_ROWS: rows}, index)
            # Applied over its own row in the run's own scope (`scoped.applied_in_scope`), at its layers
            # (`scanned_run`, the layers from `first` of its `period`), under what the model's own context
            # held for its layers (`_cache.ambient`), an operand every layer reads: the backward applies each
            # layer again after that context closed.
            with scanned_remat(), scanned_run(run.path, first, run_period(run)), ambient_as(held):
                return apply(variables, rng_i, carry, train=True, decode=False, kv_store=None,
                             per_layer_input=None, attention_metadata=metadata)[0]

        policy = (_rows_recomputed(remat) if rows is not None
                  else None if remat is not None and not remat.recompute
                  else jax.checkpoint_policies.save_only_these_names(*_kept_without_a_rung(remat)))
        layer = applied if policy is None else jax.checkpoint(fixed_remat(applied), policy=policy,
                                                              prevent_cse=False)
        return in_backward.scanned_run(
            (*current_component(), *run.path), layer, weights, held.get(in_backward.MASTERS),
            {name: held[name] for name in current.moments}, norms, x,
            (rngs, constants, None if rows is None else jnp.arange(count)),
            (attention_metadata, ambient(), rows), constant=(False, False, True))

    return applied_in_scope(run, updating, writes=False, rows=count)


def run_stack(layers: Sequence[DecoderBlock], block: Block, specs: Sequence[LayerSpec],
              groups: Sequence[tuple[int, int]], x, *, train: bool, decode: bool,
              kv_store, per_layer_input, attention_metadata=None, banked: bool = False,
              periods: Sequence[int | None] = (), prior_bank=None, publishes: bool = True,
              defer_exit: bool = False):
    """Run resident layers through the same boundary regardless of period. Providers publish
    into `kv_store` from singleton runs, and a run reading it is handed it (`_run_store`); a period's
    layers (`publishes` False) read it alone. Training, and a pass reading its bank a row a layer
    (`ReadBank`, `PeriodReads`, `SpanReads`), refetches offloaded banks under remat. In inference prefetch
    at most the next row, crossing a run boundary only on the last row, every layer handed a looped pass's
    bank as a layer's call takes it (`prior_bank`: the one the pass before left, which each layer reads
    whole; row 19389)."""
    runs = [layers[first] if count == 1 else _run_module(block, specs, first, count, period)
            for (first, count), period in zip(groups, periods or (None,) * len(groups), strict=True)]
    # Periodic bodies are selected only for resident layers. Avoid opening a second
    # view of every bound variable to decide whether they can stay there.
    periodic = any(periods)
    streaming = not periodic and any('streaming' in run.variables for run in runs)
    if streaming and train:
        raise ValueError("disk streaming is inference-only")
    fetching = not periodic and (streaming or banked or any(weights_on_host(run.variables) for run in runs))
    if (not fetching or train or isinstance(prior_bank, ReadBank | PeriodReads | SpanReads | WriteSpec)
            or (isinstance(prior_bank, PassRead) and prior_bank.write_slot is not None)):
        return _scanned_runs(runs, groups, specs, x, fetching=fetching, train=train, decode=decode,
                             kv_store=kv_store, per_layer_input=per_layer_input,
                             attention_metadata=attention_metadata,
                             remats=[layers[first].remat for first, _ in groups], prior_bank=prior_bank,
                             publishes=publishes, defer_exit=defer_exit)

    # Split each collection once, before the first prefetch. Reads of the first row and
    # the remaining rows then agree on which leaves stay on device.
    def parts(run, count):
        values = run.variables
        read, mutable = {}, {}
        for name, tree in values.items():
            if name == "streaming":
                continue
            if name in ("params", LAYER_ROWS) or not run.is_mutable_collection(name):
                read[name] = tree
            elif name != "cache":
                mutable[name] = tree
        reading, in_place = _layer_reader(read, count, values.get("streaming", {}).get("bank"))
        cache = values.get("cache") if run.is_mutable_collection("cache") else None
        return run, reading, in_place, mutable, cache or None

    stored = [parts(run, count) for run, (_, count) in zip(runs, groups, strict=True)]

    def first_of(index: int, dependency):
        return None if index == len(stored) else stored[index][1](0, dependency)

    probed: list[tuple[LayerSpec, list[str]]] = []
    staged = first_of(0, x)
    for index, (first, count) in enumerate(groups):
        run, reading, in_place, state, cached = stored[index]
        inputs = None if per_layer_input is None else per_layer_input.span(first, count)
        store = _run_store(kv_store, (specs[first],), count, publishes=publishes)
        passes = _run_passes(store, (specs[first],), first, count)

        def through(apply, *, index=index, first=first, count=count, run=run, reading=reading,
                    in_place=in_place, state=state, cached=cached, inputs=inputs, store=store, staged=staged,
                    x=x, passes=passes):
            # Every layer call of the run, its probe's among them, at the run's own scope
            # (`applied_in_scope`), where each interceptor and stored path meets its layers as the run's.
            call = functools.partial(_applied, apply, train=train, decode=decode, passes=passes,
                                     attention_metadata=attention_metadata, prior_bank=prior_bank)
            first_slice = None if inputs is None else inputs.layer(0)
            layer = functools.partial(call, store, opened=_opened(
                run, call, specs[first], probed, _with(staged, in_place, 0),
                state if count == 1 else _layer_slice(state, 0),
                cached if count == 1 or cached is None else _layer_slice(cached, 0), x, first_slice,
                store=store))
            if count == 1:
                following = first_of(index + 1, x)
                return (*layer(staged, state, cached, x, first_slice, passes.row(store)), following)
            return _prefetched_run(reading, staged, state, cached, x, inputs, layer, count, once=decode,
                                   following=functools.partial(first_of, index + 1), in_place=in_place,
                                   parents=None if cached is None else regrouped_rows(run.path),
                                   given=functools.partial(passes.at, passes.rows(store)))

        # A run of several layers reads each layer's parameters where that layer is stored (`scanned_run`), as
        # `_scanned_runs`' scan's layers do: an adapter's targets at its layers among them.
        with scanned_run(run.path, first, run_period(run)) if count > 1 else contextlib.nullcontext():
            x, changed, published, staged = applied_in_scope(run, through, method=_publishing)
        passes.update(store, {}, published, scanned=count > 1)
        for collection, tree in changed.items():
            for name, value in tree.items():
                run.put_variable(collection, name, value)
    return x


def _applied[Hidden: (jax.Array, Carried)](apply: Callable, store, read, state, cache, hidden: Hidden,
                     per_layer_slice, given=None, *, passes: RunPasses, opened: bool | list[str], train: bool,
                     decode: bool, attention_metadata, prior_bank=None) -> tuple[Hidden, dict, dict]:
    """One layer of a run applied at the run's own scope by `apply` (`scoped.applied_in_scope`'s): `read`
    its read-only variables, `state` the caller's held collections and `cache` its cache slice, returning
    the `opened` collections it wrote (`run_stack`) and its row of what it published for a loop's later
    passes (`passes.iterated`), reading a looped pass's `prior_bank` where it is handed one and its own rows
    of what the passes publish (`given`), as `_scanned_runs`'s layers do. The hidden state comes out as it
    went in, a residual stream or `Carried` streams."""
    variables = {**read, **state} if cache is None else {**read, **state, 'cache': cache}
    handed = None if store is None else {**passes.stripped(store), **(given or {})}
    (hidden, left), written = apply(variables, {}, hidden, train=train, decode=decode, kv_store=handed,
                                    per_layer_input=per_layer_slice, attention_metadata=attention_metadata,
                                    **({} if prior_bank is None else {'prior_bank': prior_bank}))
    if store is not None:
        # A provider's keys and values, which its call left in the store it was handed (`_publishing`).
        store.update(passes.changes(left, store))
    published = passes.iterated(passes.of(left, given or {}), periodic=False)
    opened_written = {name: tree for name, tree in written.items() if opened is True or name in opened}
    return hidden, opened_written, published


def _publishing(module: nn.Module, *args, kv_store=None, **kwargs):
    """A run's layer call, `applied_in_scope`'s target: its output and the store it was handed (`kv_store`)
    as the call left it. A lifted call is handed its arguments' containers anew (flax's `set_module_scopes`),
    so a provider's keys and values reach its caller's store as an output alone: written into the store
    the layer was handed, they were left in a copy no later layer read."""
    return module(*args, kv_store=kv_store, **kwargs), kv_store


def _opened(run: nn.Module, call: Callable, spec: LayerSpec, probed: list[tuple[LayerSpec, list[str]]], read,
            state, cache, hidden, per_layer_slice, *, store) -> list[str]:
    """The collections a run applied in a scope of its own opens: those its caller
    opened that a layer of it writes into, DSpark's `prediction_inputs` among them,
    which a layer reads to choose what it records, and the ones the caller holds
    (`state`), which it reads as it writes them; the loop carries them back out.

    What a layer writes with every collection open is read off an abstract run of
    the run's first layer. Layers of equal specs run the same program, so each
    spec runs once, recorded in `probed`.
    """
    written = next((names for seen, names in probed if seen == spec), None)
    if written is None:
        variables = {**read, **state} if cache is None else {**read, **state, 'cache': cache}
        # A provider writes its keys and values into the store it is given: the
        # abstract run writes into a copy, so nothing it traces leaves it.
        with generation.probing(), generation.drawing():
            _, changed, _ = jax.eval_shape(lambda variables: call(
                None if store is None else dict(store), variables, {}, None, hidden, per_layer_slice,
                opened=True), variables)
        written = list(changed)
        probed.append((spec, written))
    # Capture filters may select one module name but not another with the same layer spec. Keep
    # that collection open wherever the caller does, independently of the spec's write probe.
    # The parameters, a stream's reader and the expert kernels read in place (`_apart`) are only read.
    return sorted(name for name in {*written, *state, 'intermediates'}
                  if name not in ('params', 'streaming', BANKED_EXPERTS) and run.is_mutable_collection(name))


def _layer_reader(read: dict, count: int, stream) -> tuple[Callable[[Index, jax.Array], dict], dict]:
    """How a prefetched run of `count` layers brings one of them to the device: a function of its row, the
    copy issued after its second argument where a disk's `stream` orders its reads by it, wherever the run's
    read-only variables `read` lie: in its stream, its host banks, and beside them in rows each kept where it
    lies (`LAYER_ROWS`: a teacher's rows its student's bank holds). And the variables its layers read in
    place, no copy staged (`_apart`)."""
    rows = read.get(LAYER_ROWS)
    banked = {name: tree for name, tree in read.items() if name != LAYER_ROWS}
    banks, in_place = (banked, {}) if count == 1 else _apart(banked)
    if stream is not None:
        return stream.fetch, in_place

    def reading(index: Index, dependency: jax.Array) -> dict:
        del dependency
        held = fetched_layer(banks) if count == 1 else fetched_at(banks, index)
        return held if rows is None else _rows_joined({**held, LAYER_ROWS: rows}, index)

    return reading, in_place


def _prefetched_run(reading, primed, state, cache, x, inputs, layer, count: int, *, following, once: bool,
                    given: Callable[[jax.Array | int], dict], in_place=None, parents=None):
    """Run `count` layers under `jax.lax.scan`, read one layer at a time (`reading`, `_layer_reader`'s).

    `primed` is layer 0's read-only variables, already on the device. Iteration `i` issues layer `i + 1`'s
    copy, then computes layer `i`; the last layer is computed after the loop and `following` stages the next
    run's first layer in place of its copy. Each layer reads its slice of `state`, the caller's opened
    collections, and their values come out stacked per iteration, as flax's scan hands them out. The carry is
    the hidden state, the staged variables and the cache, so a decode step holds one banked cache: each layer
    reads and writes its keys and values where the bank holds them, a step's tokens at their slots alone, and
    every other leaf as its slice, written back, but the cursor and table every layer is handed as the call
    entered with them (`dew.nn.kv_cache.cache_at_layer`); a cache the layers create comes out stacked like
    `state`. The carry counts the layers (`at`), and `once`, a decode's loop works out once what they compute
    alike, as `_scanned_run`'s do. `in_place` holds the variables each layer reads where they lie in device
    memory (`_apart`), handed to every iteration whole with its count rather than staged. `parents`, a
    regrouped call's rows, each layer's cache gathers its own (`cache_at_layer`). `given(i)`, layer `i`'s
    rows of what a loop's passes publish (`RunPasses.at`), and what each publishes comes out stacked, as
    `state` does (`RunPasses.update`)."""
    in_place = in_place or {}
    # The last layer too, which runs past the loop, where every layer's cursor is advanced already.
    held_at = functools.partial(cache_at_layer, rows=parents, entering=cache)

    def body(carry, index):
        hidden, current, held, at = carry
        staged = reading(index + 1, hidden)
        per_layer_slice = None if inputs is None else inputs.layer(index)
        hidden, changed, published = layer(
            _with(current, in_place, at), _layer_slice(state, index),
            None if held is None else held_at(held, at, hosted=index), hidden, per_layer_slice, given(index))
        if held is not None:
            held = cache_from_layer(held, changed.pop('cache'), at, alike=True)
        return (hidden, staged, held, at + 1), (changed, published)

    scan = functools.partial(jax.lax.scan, body)
    (x, current, carried, _), sown = (rebound(scan, hoisted) if once else scan)(
        (x, primed, cache, jnp.int32(0)), jnp.arange(count - 1))
    last = count - 1
    staged = following(x)
    x, changed, published = layer(_with(current, in_place, last), _layer_slice(state, last),
                                  None if cache is None else held_at(carried, last), x,
                                  None if inputs is None else inputs.layer(last), given(last))
    own = {} if cache is None else {
        'cache': cache_from_layer(carried, changed.pop('cache'), last, alike=True)}
    changed, published = jax.tree.map(lambda rows, final: jnp.concatenate([rows, final[None]]), sown,
                                      (changed, published))
    return x, {**changed, **own}, published, staged


class StageSplit(NamedTuple):
    """How a stack of layers runs over a stage axis: the `prefix` layers before the run its stages
    repeat and the `suffix` layers after it run on every stage, as the plain loop runs them, and
    each stage runs `per_stage` layers of the run between. A stack on one stage has neither."""
    prefix: int
    per_stage: int
    suffix: int


def split_stages(specs: Sequence[LayerSpec], stages: int,
                 selected: Sequence[tuple[tuple[str, ...], ...]]) -> StageSplit:
    """The split of the layers `specs` describe over `stages` that leaves the fewest layers on every
    stage (`StageSplit`), a shorter suffix first. The run the stages repeat holds `stages` equal
    stretches of `count` layers, layer `j` of each matching layer `j` of the first in every field of
    its spec and in what a quantization's rules select of it (`selected`, `stored_rules.selected_at`; row
    21859: layers selected otherwise ran one stage's program, which refused their rules), and none of its
    layers shares keys and values with another, which a stage's program cannot carry: what a provider
    leaves is its own (`LayerSpec.provider`), and a sharing layer reads a store no stage holds. A dense
    prefix before routed layers, a sharing tail and a pattern whose period divides no stage's length each
    run beside the pipeline. A stack with no such run of `stages` layers or more raises `LayoutRefused`."""
    layers = len(specs)
    pipelined = [spec.provider is None and not spec.kv_shared and not spec.pass_names for spec in specs]
    runs_as = list(zip(specs, selected, strict=True))
    for outside in range(layers - stages + 1):
        if (layers - outside) % stages:
            continue
        count = (layers - outside) // stages
        for suffix in range(outside + 1):
            prefix = outside - suffix
            end = layers - suffix
            if (all(pipelined[prefix:end])
                    and runs_as[prefix:end - count] == runs_as[prefix + count:end]):
                return StageSplit(prefix, count, suffix)
    raise LayoutRefused(
        f"no run of {stages} or more of the {layers} layers splits into {stages} stages that repeat "
        f"one program; a pipeline of {stages} stages needs a run of layers whose pattern repeats "
        f"every run / {stages} layers and holds no layer that shares keys and values")


class PipelineStage(nn.Module):
    """Runs the layers of one pipeline stage over one microbatch, or of one period of a periodic run.

    The pipeline vmaps this module over the stage axis, so each stage runs it
    on its own slice of the stacked layer weights. Its variables therefore have
    a leading stage axis, which the `StackView` outside stacks and unstacks.
    Layer `j` of a stage is `layers_j` here and `layers_{offset + stage * count + j}`
    in the stored tree, where `offset` is the first layer the stages run and
    `count` is the number of layers per stage. `specs` and `groups` describe
    stage 0, and every stage repeats them. A periodic run's scan repeats it as
    the body of the period's layers (`_run_module`), its repeats in place of
    the stages, the stride the period's.
    """
    block: Block
    specs: tuple[LayerSpec, ...]
    groups: tuple[tuple[int, int], ...]
    train: bool = False
    offset: int = 0

    @nn.nowrap
    def _block(self, index: int, name: str):
        """The stack's block for this stage's layer `index`, the stored layer `offset + index`."""
        return self.block(self.offset + index, name)

    @nn.nowrap
    def position(self, index: int) -> str:
        """The name of this stage's layer `index`, a periodic run's position: the key each of the run's
        collections holds that position's layers under (`StackView`)."""
        return f'{LAYERS}{index}'

    @nn.nowrap
    def defers_gated_write(self) -> bool:
        """Pipeline stages materialize gated writes at stage exit."""
        return False

    @nn.nowrap
    def accepts_deferred_write(self) -> bool:
        """Pipeline stages accept plain stream arrays at stage entry."""
        return False

    @nn.nowrap
    def defers_scanned_carry(self, x) -> bool:
        """Periodic pipeline stages do not carry `DeferredWrite` across periods."""
        del x
        return False

    def setup(self):
        self.layers = [self._block(index, self.position(index)) for index in range(len(self.specs))]

    @nn.compact
    def __call__(self, x, per_layer_input=None, attention_metadata=None, *, train: bool | None = None,
                 decode: bool = False, kv_store=None, prior_bank=None,
                 running: tuple[tuple[int, int], ...] | None = None):
        """`running`, the run of its groups it runs alone, a spanned replay's chunk (`spanned._chunk_slices`,
        whole groups in order); all of them where None."""
        # A period's scan hands it the publications its layers read (`_run_store`): its layers repeat, so
        # none of them provides one, and they leave none; a pipeline's stage is handed none.
        # Singleton layers and scanned runs alike are built from this stage's own indices.
        return run_stack(self.layers, self._block, self.specs, self.groups if running is None else running, x,
                         train=self.train if train is None else train, decode=decode, kv_store=kv_store,
                         per_layer_input=per_layer_input, attention_metadata=attention_metadata,
                         prior_bank=prior_bank, publishes=False)


class BlockStage(nn.Module):
    """One pipeline stage of a stack of like blocks (`pipelined_blocks`), over one microbatch.

    `layer(j)` builds the stage's block `j` under the names its `StackView` stacks
    the stored blocks into, and `run(blocks, x, rows)` runs the stage's `count`
    blocks over the microbatch `x`, with its rows of the inputs held by row.
    A stack of blocks reads no per-layer inputs: the pipeline hands it None.
    """
    layer: StageLayer
    count: int
    run: StageRun

    @nn.compact
    def __call__(self, x, layered, rows):
        del layered
        return self.run([self.layer(index) for index in range(self.count)], x, rows)


def stack_layers(*trees):
    """Layers' trees stacked on a new leading layer axis, a bank (`with_stacked_axes`)."""
    return with_stacked_axes(jax.tree.map(lambda *leaves: jnp.stack(leaves), *trees), 1)


@dataclasses.dataclass(frozen=True)
class DecoderBank:
    """Where one stack of layers is stored, below every variables collection: a decoder's, or a stack
    of like blocks' (`block_sites`).

    `namespace` is the module path to the stack. A container module adds its
    own name in front of the namespace and leaves `view` unchanged, so the layer
    groups, module names and RNG streams stay the stack's. A shared scope is
    one site, even when several methods read the same parameters.
    """
    namespace: tuple[str, ...]
    view: StackView
    scanned: bool = True
    """Whether the stack runs its banks under `scan`. The scan is what makes a
    host-resident bank's fetches happen one row at a time. A plain loop declares
    the same banks, but nothing orders their fetches, so the compiler moves
    every layer's copy to the front and the whole stack is on the device at
    once. A host layout therefore refuses a plain loop
    (`dew.training.execution.resident`)."""
    root: tuple[str, ...] = ()
    """The collections from the run's variables to the tree the stack lies in, empty for the run's own.
    A nested model that trains nothing holds its variables under a collection of the run's, a
    distillation's frozen teacher under `teacher`, and a host layout banks its stacks there
    (`dew.training.execution.frozen_trees`), as a pipeline's state stacks them by stage there (`lies`)."""
    frozen: bool = False
    """Whether `params` holds none of this site's stacked runs on one stage (`CausalTransformer.stage_sites`):
    every layer of the stack lies outside `params` (in `FROZEN` or `QUANTIZATION`), so `StageLocal` writes
    no `stages` entry into `params` and the one-stage scan reads the stored layers in place (`LAYER_ROWS`)."""
    gathered: bool = False
    """Whether a training step's looped passes read this site's block gathered by its stored layers' paths
    (`Loop.gathered`, `loop_gathering._gathered_params`), which a stage-local state therefore keeps on its
    layers (`StageLocal.of`); a decode, which gathers none, holds its runs stacked as one stage's scan reads
    them (`layer_names.scanned_store`)."""

    def lies(self, path: tuple[str, ...]) -> bool:
        """Whether the stack's layers lie at `path`, the keys to a mapping from a run's variables, or from a
        mirror of its parameters (an optimizer's moment): at `namespace` in a collection below `root`, or, of
        the run's own, below a mirror's root."""
        depth = len(self.root)
        return ((path[:depth] == self.root and len(path) > depth and path[depth + 1:] == self.namespace)
                or (not self.root and path == self.namespace))


def microbatch_count(rows: int) -> int:
    """The microbatches a pipeline over the stage axis in context cuts `rows` rows
    into (`microbatches`), refused (`LayoutRefused`) where the count does not
    divide the rows or is no multiple of the stages, or where it does not divide
    the rows a device holds.

    Microbatch m takes rows m, m + count, ... (`microbatched`), a share of every
    device's rows only where the count divides a block; otherwise devices
    holding none of a microbatch recompute another's (1.43 times one device's
    FLOPs for 8 rows in 4 microbatches over 4 row shards, against the bubble's
    1.25).
    """
    stages, count = pipeline_stages(), microbatches()
    if count % stages or rows % count:
        raise LayoutRefused(
            f"a batch of {rows} rows over {stages} stages needs a microbatch "
            f"count that divides the rows and is a multiple of the stages, "
            f"got {count}")
    splitting = row_axes(rows)
    shards = math.prod(jax.sharding.get_abstract_mesh().shape[axis] for axis in splitting)
    if (rows // shards) % count:
        raise LayoutRefused(
            f"a batch of {rows} rows splits {shards} ways over {' x '.join(splitting)}, "
            f"{rows // shards} rows a device, which {count} microbatches "
            f"do not divide, so the devices that hold none of a microbatch's rows would "
            f"compute another's again; use a microbatch count that divides "
            f"{rows // shards}, or a batch that is a multiple of "
            f"{count * shards} rows")
    return count


def run_pipeline(model: nn.Module, view: StackView, x, stage: Callable[[nn.Module], nn.Module], *,
                 layered=None, rows=None):
    """GPipe over the stage axis, as MaxText's `layers/pipeline.py` runs it.

    Iteration t runs stage s on microbatch t - s, the layers stacked over the
    stages under `jax.vmap` so GSPMD keeps each stage on its devices, and
    outputs shift a stage down by `ppermute`. The microbatches sit in
    `state_io`, `[stages, microbatches / stages, ...]`, stage-sharded: stage 0
    reads slot t % (microbatches / stages) and the slots rotate up a stage per
    iteration, so every microbatch reaches stage 0 and finishes in the last
    stage's slot without a gather. The first and last stages - 1 iterations are
    the bubble. Only the run of layers the stages repeat pipelines (`StageSplit`,
    from `view.offset`); embeddings, the layers outside that run, norm, head and
    loss run on the whole batch, so the loss is the plain loop's mean.

    `model` is the module whose variables `view` stacks, and `stage(model)`
    builds the module one stage runs, named `stages`: a decoder's
    `PipelineStage`, a stack of blocks' `BlockStage`. It is called on a microbatch, its slice of
    `layered`, the inputs held by row and by layer (a decoder's per-layer inputs, the layer at axis 2:
    `layered_parts`), and its rows of `rows`, the inputs held by row alone (an attention's metadata, a
    diffusion model's conditioning).
    """
    stages, count, batch_axis = view.stages, view.microbatches, view.batch_axis
    per_stage = view.per_stage
    micro = functools.partial(microbatched, count=count)
    x = micro(x, batch_axis)
    inputs = None if layered is None else jax.tree.map(lambda value: layered_parts(value, count), layered)
    # A watched summary's real positions are held by row, each stage reading its microbatch's
    # (`watched_positions`).
    held = jax.tree.map(lambda value: micro(value, 0), (rows, current_positions()))
    slots = count // stages
    state_io = _on_stage_axis(x.reshape((stages, slots, *x.shape[1:])))
    shift = _on_stage_axis(jnp.zeros((stages, *x.shape[1:]), x.dtype))
    mesh = jax.sharding.get_abstract_mesh()
    stage_ids = _on_stage_axis(jnp.arange(stages))
    # Each stage's pick out of values every stage holds, by an index off the axis, then placed on it.
    picking = _off_stage_axis(stage_ids)

    @functools.partial(jax.shard_map, mesh=mesh, in_specs=P(STAGE_AXIS),
                       out_specs=P(STAGE_AXIS), axis_names={STAGE_AXIS})
    def shift_down(out):
        """Each stage's output as the next stage's input; the first gets nothing."""
        out = jax.lax.ppermute(out, STAGE_AXIS, [(s, (s + 1) % stages) for s in range(stages)])
        return jnp.where(jax.lax.axis_index(STAGE_AXIS) == 0, jnp.zeros_like(out), out)

    @functools.partial(jax.shard_map, mesh=mesh, in_specs=(P(STAGE_AXIS), P(STAGE_AXIS)),
                       out_specs=P(STAGE_AXIS), axis_names={STAGE_AXIS})
    def rotate_up(slot, out):
        """The slot one stage up, the last stage's taking the finished microbatch."""
        slot = jax.lax.ppermute(slot, STAGE_AXIS, [(s, (s - 1) % stages) for s in range(stages)])
        return jnp.where(jax.lax.axis_index(STAGE_AXIS) == stages - 1, out, slot)

    def gather(values, ids):
        """Each stage's microbatch out of `[microbatches, ...]` values."""
        if values is None:
            return values
        return _on_stage_axis(jax.vmap(
            lambda index: jax.lax.dynamic_index_in_dim(values, index, 0, keepdims=False))(ids))

    def call_stage(stage, x, layered, held, live):
        rows, positions = held
        # A bubble iteration's stage runs a microbatch no output keeps (`counted`).
        with pipeline_stage(model.path, view), watched_positions(positions), counted(live):
            return stage(x, layered, rows)

    def iteration(module, carry, step):
        state_io, shift = carry
        slot = step % slots
        stream = jax.lax.dynamic_index_in_dim(state_io, slot, 1, keepdims=False)
        stages_in = _on_stage_axis(jnp.where(
            _on_stage_axis(jax.lax.broadcasted_iota(jnp.int32, shift.shape, 0)) == 0, stream, shift))
        ids = jnp.clip(step - picking, 0, count - 1)
        stage_inputs = (None if inputs is None else jax.tree.map(_on_stage_axis, jax.vmap(
            lambda index, stage: jax.tree.map(lambda value: jax.lax.dynamic_slice_in_dim(
                jax.lax.dynamic_index_in_dim(value, index, 0, keepdims=False),
                view.offset + stage * per_stage, per_stage, axis=2), inputs))(ids, picking)))
        # A box its module drew a parameter in carries the stage axis unnamed (`stack_layers`).
        run = nn.vmap(call_stage, variable_axes={True: 0}, split_rngs={True: True},
                      in_axes=0, out_axes=0, spmd_axis_name=STAGE_AXIS,
                      metadata_params={nn.PARTITION_NAME: None})
        live = (step - stage_ids >= 0) & (step - stage_ids < count)
        out = _on_stage_axis(run(stage(module), stages_in, stage_inputs,
                                 jax.tree.map(lambda value: gather(value, ids), held), live))
        state_io = jax.lax.dynamic_update_index_in_dim(
            state_io, rotate_up(stream, out), slot, 1)
        return (state_io, shift_down(out)), None

    loop = nn.scan(iteration, variable_broadcast=view.broadcast,
                   variable_axes={True: 0}, split_rngs={True: True},
                   metadata_params={nn.PARTITION_NAME: None})
    (state_io, _), _ = loop(model, (state_io, shift), jnp.arange(count + stages - 1))
    # Microbatch 0 finished stages - 1 iterations in, so it sits that
    # many slots along; the rest follow it in order.
    order = (np.arange(slots) + (stages - 1) % slots) % slots
    # The stages' slots hold the whole batch's microbatches, read as one off the stage axis.
    finished = _off_stage_axis(state_io[:, order]).reshape((count, *x.shape[1:]))
    return _whole(finished, batch_axis)


def pipelines(module: nn.Module, kinds: Sequence) -> bool:
    """Whether `module`'s stack of like blocks, block `N` of kind `kinds[N]`, runs as a pipeline
    over the stage axis of the mesh in context (`pipelined_blocks`): one the stages split into equal
    stretches that repeat one pattern of kinds, as each stage runs one program, past initialization,
    which draws the stored blocks in the plain loop. A stack they do not split so runs whole on
    every stage, as the layers outside a decoder's pipelined run do, and a model none of whose
    stacks pipelines is refused the axis (`Trainer`)."""
    return not module.is_initializing() and _splits(kinds, pipeline_stages())


def _splits(kinds: Sequence, stages: int) -> bool:
    """Whether `stages` stages split a stack of blocks of `kinds` into equal stretches that repeat one
    pattern of kinds (`pipelines`)."""
    count = len(kinds)
    return (stages > 1 and count % stages == 0
            and all(kind == kinds[index % (count // stages)] for index, kind in enumerate(kinds)))


def _block_view(prefixes: tuple[str, ...], count: int, stages: int) -> StackView:
    """How a pipeline over `stages` stages stacks a stack of `count` like blocks stored under
    `prefixes`: one block a run, stage s's from block s * count / stages on."""
    return StackView(tuple((index, 1) for index in range(count // stages)), stages=stages, prefixes=prefixes)


def blocks_off_stages[M: nn.Module, **P, R](module: M, method: Callable[Concatenate[M, P], R],
                                            prefixes: tuple[str, ...], count: int
                                            ) -> Callable[Concatenate[M, P], R] | None:
    """`off_stages` for a stack of `count` like blocks stored under `prefixes` (`pipelined_blocks`)."""
    return off_stages(module, method, functools.partial(_block_view, prefixes, count))


def block_sites(namespace: tuple[str, ...], prefixes: tuple[str, ...], kinds: Sequence,
                stages: int) -> tuple[DecoderBank, ...]:
    """Where a stack of like blocks of `kinds` stored under `prefixes` at `namespace` keeps the run a
    pipeline over `stages` stages stacks (`pipelined_blocks`): the whole stack where they split it
    (`pipelines`), nothing where it runs whole on every stage."""
    if not _splits(kinds, stages):
        return ()
    return (DecoderBank(namespace, _block_view(prefixes, len(kinds), stages)),)


def nested_sites(name: str, sites: Sequence[DecoderBank]) -> tuple[DecoderBank, ...]:
    """`sites` a module declares over its own tree, seen from the module holding it as `name`."""
    return tuple(dataclasses.replace(site, namespace=(name, *site.namespace)) for site in sites)


def part_stage_sites(name: str, module, store: Variables, stages: int) -> tuple[DecoderBank, ...]:
    """The runs a pipeline over `stages` stacks that `module`, held as `name` in every collection of
    `store`, declares (`StagedStacks.stage_sites`), seen from its holder: a headed model's backbone, a
    value head's, an actor's policy. A module that declares none has none."""
    return (nested_sites(name, module.stage_sites(part(store, name), stages))
            if isinstance(module, StagedStacks) else ())


def stored_by_stage(variables: Mapping[str, Mapping]) -> tuple[str, ...]:
    """The collections of a stack's `variables` that hold its run stacked by stage (`StackView.staged`)."""
    return tuple(name for name, tree in variables.items() if stacks_run(tree))


def off_stages[M: nn.Module, **P, R](module: M, method: Callable[Concatenate[M, P], R],
                                     view_of: Callable[[int], StackView]
                                     ) -> Callable[Concatenate[M, P], R] | None:
    """`method`, one of `module`'s, reading a stage-local store (`stored_by_stage`), its runs stacked by
    stage as a pipeline over its stage axis trains them, as the stored layers they stack: where no mesh
    in context runs them over as many stages (a model off its training mesh, a generation from the
    state `fit` returns), each run's rows are cut back onto its layers on the way in (`StackView.
    layer_form`, by the `view_of(held)` it was stacked under) and stacked again on the way out, so the
    model reads the one state its run holds, with no copy of it kept. None where `module` holds no such
    store, or the mesh in context pipelines it as stored."""
    staged = stored_by_stage(module.variables)
    held = stage_count(module.variables)
    if not staged or held == pipeline_stages():
        return None
    return on_stored_layers(method, view_of(held), staged)


def on_stored_layers[M: nn.Module, **P, R](method: Callable[Concatenate[M, P], R], view: StackView,
                                           staged: Collection[str], formed: Collection[str] = ()
                                           ) -> Callable[Concatenate[M, P], R]:
    """`method` reading a stack's store on the stored layers `view` stacks: the collections `staged` hold
    each run stacked by stage (`StackView.stage_form`), and `formed` as the view's scan reads it
    (`StackView.formed`, a decode cache opened so), each run's rows cut back onto its layers on the way in,
    joined by what each layer holds apart from its run (`layer_names.on_layers`, `StackView.unstack`: a frozen
    base beside a one-stage state's adapter factors), and stacked again as they were held on the way out
    (`stage_form`, `StackView.stack`), so the call reads the one store, held once, and keeps no copy of it:
    a model off the mesh its stage-local store was stacked for (`off_stages`), and a call that runs the
    stack unrolled over a one-stage store (`decoder_stages`), alike."""
    def layered(variables):
        cut = {name: on_layers(view, tree, array_rows) if name in staged else tree
               for name, tree in variables.items() if name not in formed}
        return {**cut, **view.unstack({name: tree for name, tree in variables.items() if name in formed})}

    def stacked(variables):
        joined = {name: view.stage_form(name, tree, stacked_rows) if name in staged else tree
                  for name, tree in variables.items() if name not in formed}
        return {**joined, **view.stack({name: tree for name, tree in variables.items() if name in formed})}

    return nn.map_variables(method, mapped_collections=True, trans_in_fn=layered, trans_out_fn=stacked,
                            init=False, mutable=True)


def pipelined_blocks(module: nn.Module, prefixes: tuple[str, ...], count: int, x: jax.Array,
                     layer: StageLayer, run: StageRun, *, rows: jax.Array | None = None) -> jax.Array:
    """`module`'s stack of `count` like blocks over the rows of `x`, as a pipeline over the
    stage axis of the mesh in context (`run_pipeline`), where `pipelines` says it runs so.

    Block `N` is stored as `{prefix}N` under `module` for those of `prefixes` its
    kind takes (a DiT's `dit_block_N`, a hybrid's SSM blocks' `ssm_block_N`),
    and stage s runs blocks s * count / stages onwards:
    `layer(j)` builds its block `j` under the same names, and `run(blocks, x,
    rows)` runs them over a microbatch, with its rows of `rows`, the inputs
    held by row. The stages hand the stream on in the dtype it settles in, which
    a stage's first block gives it (`_settled`), as the plain loop's does. A
    batch `microbatch_count` refuses raises `LayoutRefused`.
    """
    stages = pipeline_stages()
    view = dataclasses.replace(
        _block_view(prefixes, count, stages), microbatches=microbatch_count(x.shape[0]),
        # What enters the loop is read on every iteration; what
        # the loop creates (what a block sows) comes out per iteration.
        broadcast=tuple(name for name, tree in module.variables.items() if tree),
        staged=stored_by_stage(module.variables))
    x = x.astype(_settled(module, prefixes, x, layer, run, rows))
    piped = nn.map_variables(_pipelined, mapped_collections=True, trans_in_fn=view.stack,
                             trans_out_fn=view.unstack, init=False, mutable=True)
    return piped(module, view, x, functools.partial(BlockStage, layer, count // stages, run, name='stages'),
                 rows)


def _settled(module: nn.Module, prefixes: tuple[str, ...], x: jax.Array, layer: StageLayer, run: StageRun,
             rows: jax.Array | None) -> jnp.dtype:
    """The dtype `x` settles in through `module`'s first stored block: its own, promoted with the
    block's output's, evaluated abstractly (nothing sown or drawn, a placeholder `params` key flax
    draws any other stream from), as `CausalTransformer.residual_dtype` reads a decoder's. A
    stage-local store's first block is its stacked run's first row, which the evaluation reads the shape
    of alone: a slice of it is refused where an Explicit stage axis places the run."""
    names = [f'{prefix}0' for prefix in prefixes]
    first = {}
    for collection, tree in module.variables.items():
        staged = tree.get('stages', {})
        held = {name: tree[name] if name in tree else jax.tree.map(
                    lambda leaf: jax.ShapeDtypeStruct(leaf.shape[1:], leaf.dtype), staged[name])
                for name in names if name in tree or name in staged}
        if held:
            first[collection] = held
    with generation.probing():
        output = jax.eval_shape(lambda held: BlockStage(layer, 1, run, parent=None).apply(
            held, x, None, rows, mutable=True, rngs={'params': jax.random.key(0)})[0], first)
    return jnp.result_type(x.dtype, output.dtype)


@nn.compact
def _pipelined(module, view, x, stage, rows):
    """`run_pipeline` over `module`'s variables as `view` stacks them: compact, so the
    stages it builds are `module`'s own (`pipelined_blocks`)."""
    return run_pipeline(module, view, x, lambda _: stage(), rows=rows)


def banked_collections(groups: Sequence[tuple[int, int]],
                       variables: Mapping[str, Mapping]) -> tuple[str, ...]:
    """The collections of `variables` whose layer subtrees the store holds as banks, over the stack's
    scanned `groups` (`(first, count)` runs; `CausalTransformer.banked_collections`): those that hold a
    run's bank and no layer's own subtree. A run such a collection holds neither of holds nothing of it,
    as an input quantization's scales leave the layers they do not quantize
    (`dew.quantization.InputQuantization.declared`)."""
    runs = {group_name(first, count): [f'layers_{index}' for index in range(first, first + count)]
            for first, count in groups if count > 1}
    banked = []
    for collection, tree in variables.items():
        if not set(tree) & set(runs):
            continue
        mixed = False
        for bank, layers in runs.items():
            rows = [layer for layer in layers if layer in tree]
            if not rows:
                continue
            mixed = True
            if bank not in tree:
                continue
            shared = {keys for keys, _ in mapped_leaves(tree[bank])}
            for layer in rows:
                overlap = shared & {keys for keys, _ in mapped_leaves(tree[layer])}
                if overlap:
                    raise ValueError(
                        f"collection {collection!r} holds {'/'.join(overlap.pop())} both in "
                        f"the bank {bank} and in its layer {layer}; a leaf is read from one")
        if not mixed:
            banked.append(collection)
    return tuple(banked)
