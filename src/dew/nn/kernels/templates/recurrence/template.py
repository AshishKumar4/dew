"""The recurrence template's Mosaic GPU mainloop as a template implementation (`templates.base.Template`), the
delta rule's selector's 'mosaic_gpu' kernel (`recurrence_chunk.GATED_DELTA`).

Its config is the forward's tiles (`mainloop.Tiles`), derived from the call's shape and the device's and
its bundle's facts (`Mosaic.derived`): the widest value block whose carried memory and step tiles a thread's
registers hold (`resources.live_registers`) and whose states launch fills the device's multiprocessors,
with as many chunks in flight as every launch's shared memory
allows a block of the device (`staged_bytes`: each launch's streams and staging tiles as its bundle declares
them, `planned`, the fast backward's with the forward's where a call takes it). Nothing is
measured, tabled, swept or ranked: a GPU no row names derives its tiles from its own facts, and a measured
gap is fixed in the derivation or the kernel.
"""

import collections
import contextlib
import dataclasses
import functools
import math
import threading
from collections.abc import Hashable, Iterable, Iterator, Sequence, Set
from typing import ClassVar, Literal

import jax
import jax.numpy as jnp
import numpy as np
import tokamax
from jax.ad_checkpoint import checkpoint_name

from dew import _cache
from dew.nn import derivative_kinds, derivatives, norms
from dew.nn.kernels import chunked_launch, generation, targets
from dew.nn.kernels.launches import priced_trace
from dew.nn.kernels.templates import base, bundles, cost, mosaic, report, resources, sass
from dew.nn.kernels.templates.recurrence import chunk_forward, mainloop, mainloop_backward
from dew.nn.residuals import Residual


def _widths(ba: tokamax.BoundArguments, family: mosaic.Family, *, training: bool = True
            ) -> tuple[int, int, jnp.dtype]:
    """The call's keys' and values' widths padded as its launches pad them (`mainloop.padded_widths`), a
    training call's values as its fast backward reads them, and the dtype its tiles hold (the operands',
    fp32 in an fp32 call)."""
    arguments = ba.arguments
    dtype = jnp.result_type(*(arguments[name].dtype for name in ("query", "key", "value")))
    widths = mainloop.padded_widths(family, arguments["key"].shape[-1], arguments["value"].shape[-1],
                                    kept=training, per_key=arguments["g"].ndim == 4)
    return (*widths, jnp.dtype(dtype))


def _rate_schedule(ba, training) -> tuple[Literal['both', 'keys'], bool]:
    """A bf16 SSD training call's boundary schedule (`Tiles.rate_boundary`, `Tiles.grouped_read`): its
    write's gated keys alone in two limbs ('keys'), its memories and their gradients in one, as mamba_ssm
    rounds its `prev_states`, and its dB/dC read group-major over the state planes in place
    (`mainloop_backward._grouped_read_gradients`, where its kernels take the call's widths, `_grouped_takes`);
    every other call every limb, no grouped read. A property of the call's form, not of a device or a shape:
    every leaf on par with mamba_ssm's, `dA` within its distance from float64 (the default pays no speed for
    accuracy past its reference's: the memories' second limbs held it far closer at a sixth more time), its
    live bytes under mamba_ssm's own training peak (kernel-templates.md's bar)."""
    args = ba.arguments
    if (not training or _dtype(ba) != jnp.bfloat16 or args.get('delta', True)
            or not args.get('rounded') or args.get('apart') or args.get('values_gated')
            or not args.get('decayed', True) or args['g'].ndim != 3
            or any(args.get(n) is not None for n in ('starts', 'forked', 'state', 'firsts', 'reads',
                                                     'normed', 'gate'))):
        return 'both', False
    return 'keys', True


def _local_score_head(ba, training) -> bool:
    """Whether a training call's tiles fuse its scores' gradient into its local backward
    (`Tiles.local_scores`, `mainloop.Call.fuse_scores`): a lightning head's, its decay a constant of the
    layer (no gradient reaches it), each head one slope (`dew.nn.mixers.lightning`'s full rows), bf16 under
    the fast forms, a full readout without the delta rule; a call whose fused launches do not hold takes the
    unfused ones (`Mosaic._staged`)."""
    a = ba.arguments
    q, v = a['query'], a['value']
    return (training and _dtype(ba) == jnp.bfloat16 and q.shape == v.shape and a['g'].ndim == 1
            and a.get('unit_write') and not a.get('decayed', True) and not a.get('delta', True)
            and a.get('rounded') and not a.get('apart') and a.get('starts') is None
            and a.get('forked') is None)


def chunk_of(ba: tokamax.BoundArguments, family: mosaic.Family, target: targets.GpuTarget, *,
             training: bool = True) -> int:
    """The tokens a chunk (`Mosaic.derived`'s first rule): of the role's rows `R` (`Family.role_rows`) times
    a power of two, the least priced by the work-span model, a token's tensor work at the device's tensor rate
    and its share of the memory's traffic between launches at its memory rate (`cost.rates`); the role's rows
    where the device states neither rate. A token's triangular work grows with its chunk `C`: with the delta
    rule `C (2 (3 Dk + 2 Dv) + 4 R (log2 R - 1))` tensor FLOPs a head (its pairs against the keys, its system,
    the inverse applied to its keys and values, its output, and its share of the doubling inverse); a call
    whose launches walk its pairs a block of `R` rows at a time (`mainloop.paired`, the SSD's) `(C + R) / 2`
    pairs of `2 (Dk + Dv)` (its scores and its output, the blocks past the diagonal none of their work), each
    launch reading its chunk's operands once. Its memory's traffic shrinks with it, `2 Dk Dv` held words a
    chunk (the states launch's store, the output launch's read), in `LIMBS` limbs where its boundaries pass
    its memories so (`mainloop.Call.memories_limbed`). Without blocks and limbs the least price is the closed
    form's optimum, `sqrt((traffic / memory rate) / (work / tensor rate))`, rounded in log2. A forward alone
    (not `training`) prices its boundaries at one limb. The model's chunk is the most a derivation tries
    (`Mosaic.derived`): it prices each legal chunk at or below it by its launches (`Mosaic.priced_seconds`),
    whose residency and latency hiding the closed form does not see (a looped launch at a long chunk, one
    program a multiprocessor at a thread's whole registers)."""
    rows = family.role_rows
    key_width, value_width, dtype = _widths(ba, family)
    tensor, memory = cost.rates(target, device=True).tensor, target.memory_rate
    if not tensor or not memory:
        return rows
    arguments = ba.arguments
    delta, rounded = arguments.get("delta", True), arguments.get("rounded", False)
    # Its values passed between launches as its operands are where the call runs the delta rule or rounds
    # them, else in fp32's parts (`chunk_forward`'s `held`).
    held_parts = mainloop._parts(dtype, family, rounded) if delta or rounded else 3
    gated = mainloop.keys_gated(delta, held_parts, arguments.get("values_gated", False))
    blocked = mainloop.paired(gated, arguments["g"].ndim == 4, arguments.get("apart", 0))
    work = 2 * (3 * key_width + 2 * value_width) + 4 * rows * (math.log2(rows) - 1)
    words = 2 * key_width * value_width * dtype.itemsize

    # The memories' limbs (`mainloop.Call.memories_limbed`): two under a schedule that keeps them.
    limbs = (mainloop.LIMBS if mainloop.limbed(gated, dtype, alone=not training)
             and _rate_schedule(ba, training)[0] == 'both' else 1)

    def price(chunk: int) -> float:
        flops = (key_width + value_width) * (chunk + rows) if blocked else chunk * work
        return flops / tensor + words * limbs / (chunk * memory)

    return min((rows * 2 ** k for k in range(CHUNK_DOUBLINGS + 1)), key=price)


CHUNK_DOUBLINGS = 7
"""The doublings of the role's rows `chunk_of` prices: 64 to 8192 tokens at a role's 64 rows, past any
device's optimum."""


def _dtype(ba: tokamax.BoundArguments) -> jnp.dtype:
    """The call's operands' common dtype."""
    return jnp.dtype(jnp.result_type(*(ba.arguments[name].dtype for name in ("query", "key", "value"))))


def bundle(target: targets.GpuTarget, dtype=jnp.bfloat16) -> mosaic.Family | None:
    """The mainloop's bundle for `target`'s instruction family and a call of `dtype` (`bundles.of`), a TPU
    core's where the mainloop offers one (`mainloop.tpu_offered`, as `mainloop.issued` runs it), None where
    none claims it."""
    return bundles.of(target.generation, mainloop.bundle_dtype(dtype), scoped=True,
                      tpu=mainloop.tpu_offered())


def planned(q, k, v, g, beta, h0=None, *, tiles: mainloop.Tiles, family: mosaic.Family, starts=None,
            max_segments: int | None = None, delta: bool = True, backward: bool = False,
            training_forward: bool = False,
            target: targets.GpuTarget | None = None,
            rounded: bool = False, apart: int = 0, values_gated: bool = False, unit_pairs: bool = False,
            decay_bound: float | None = None, wide: bool = False, ranged: bool = False,
            skip=None, forked: chunk_forward.ForkedTable | None = None,
            reads=None, normed: norms.OutputNorm | None = None, gate=None,
            weight=None, decayed: bool = True, unit_write: bool = False) -> tuple[mainloop.Launch, ...]:
    """The launches a call over operands of these shapes (`jax.ShapeDtypeStruct`s, `chunk_forward.forward`'s)
    runs at `tiles` by `family`'s bundle on `target` (the device's, or the assumed one's, where None), in
    order, as planned (`mainloop.Launch`): its arrays abstract (`jax.eval_shape`), its kernels declared and
    not built (`mainloop.launch_kernel`): a forward without a gradient's (`chunk_forward.forward`'s); with
    `backward`, the forward a fast backward takes (`chunk_forward.kept_forward`'s) and that backward's
    (`mainloop_backward.gradients`); `training_forward`, that forward alone, a training call's. A `wide`
    call's output lands in fp32 (`chunk_forward.forward`'s), which a plan in the operands' dtype would
    undercount.
    A `skip` (`[HV]`, its shape) fused into the output and reverse walk is planned with them: its reverse walk
    holds a tile more. A forked call's table (`forked`, `chunk_forward.ForkedTable`) is planned with its
    walks: its landing tiles theirs. Reads the keys erase along (`reads`, `chunk_forward.forward`'s) are
    planned with the solve and the weights' backward that stream them. An epilogue's gated norm (`normed`, its
    `gate` and `weight` shapes, `chunk_forward.forward`'s) is planned in the output launch, a forward without
    a gradient's alone (a training call's norm follows its launches, `trained_form`)."""
    found: list[mainloop.Launch] = []

    def run(q, k, v, g, beta, h0, starts, skip, forked, reads, gate, weight):
        token = mainloop.PLANNED.set(found)
        try:
            out, final, (inverse, kept) = chunk_forward.kept_forward(
                q, k, v, g, beta, h0, tiles=tiles, starts=starts, max_segments=max_segments, delta=delta,
                family=family, rounded=rounded, apart=apart, values_gated=values_gated, unit_pairs=unit_pairs,
                decay_bound=decay_bound, unit_write=unit_write, wide=wide, ranged=ranged, skip=skip,
                keeps=backward or training_forward, forked=forked, reads=reads, normed=normed, gate=gate,
                weight=weight)
            if backward:
                mainloop_backward.gradients(q, k, v, g, beta, h0, out, final, tiles=tiles, starts=starts,
                                            max_segments=max_segments, family=family, inverse=inverse,
                                            kept=kept, delta=delta, rounded=rounded, apart=apart,
                                            values_gated=values_gated, unit_pairs=unit_pairs,
                                            decay_bound=decay_bound, ranged=ranged, skip=skip, forked=forked,
                                            reads=reads, decayed=decayed, unit_write=unit_write)
        finally:
            mainloop.PLANNED.reset(token)

    with contextlib.nullcontext() if target is None else generation.assumed(target):
        jax.eval_shape(run, q, k, v, g, beta, h0, starts, skip, forked, reads, gate, weight)
    return tuple(found)


def _launches_held(launches: tuple[mainloop.Launch, ...], family: mosaic.Family) -> bool:
    """Whether each of `launches`' consumer threads hold their registers (`Launch.registers` within
    `Family.registers` at its consumer roles beside a producer at setmaxnreg's least, of the bundle it issues
    by, `Launch.family`, `family` where it names none) and a multiprocessor holds a program of it
    (`Launch.resident`). The model proposes at the least; a producer raised past it is the assembler's
    (`Mosaic._raised`): a compile that spills the raised launch, consumers or producer, refuses it."""
    return all(launch.resident > 0
               and mainloop.registers_fit(launch.family or family, launch.registers, launch.consumers)
               for launch in launches)


def holds(launches: tuple[mainloop.Launch, ...], family: mosaic.Family, shared: int) -> bool:
    """Whether each of `launches` fits a block of `shared` bytes, its consumer threads hold their registers
    (`Launch.registers` within `Family.registers` at its consumer roles, of the bundle it issues by,
    `Launch.family`, `family` where it names none) and a multiprocessor holds a program of it
    (`Launch.resident`): a generated launch spills nothing."""
    return all(launch.shared <= shared for launch in launches) and _launches_held(launches, family)


def backward_holds(q, k, v, g, beta, h0=None, *, tiles: mainloop.Tiles, family: mosaic.Family,
                   target: targets.GpuTarget, starts=None, max_segments: int | None = None,
                   delta: bool = True, rounded: bool = False, apart: int = 0, values_gated: bool = False,
                   unit_pairs: bool = False, decay_bound: float | None = None, wide: bool = False,
                   ranged: bool = False, skip=None,
                   forked: chunk_forward.ForkedTable | None = None, reads=None,
                   decayed: bool = True, unit_write: bool = False) -> bool:
    """Whether the launches a fast backward runs (`mainloop_backward.gradients`'s and the forward it takes,
    `chunk_forward.kept_forward`'s, its output fp32 where `wide`) hold on `family`'s bundle at `tiles` on
    `target`, planned there and within
    its block's shared memory (`holds`); where they do not, the rule's gradient is the portable math's.
    Planned on the device's own target off a GPU, an interpreted call's states launch held no program at the
    interpreted target's shared budget (`Launch.resident`). Each plan is the call's cached one (`_planned`):
    planned afresh at each trace of a step's GDN layers, a compile_ahead made the same plans again at
    every layer (row 4260)."""
    *shapes, skip, reads = (None if x is None else jax.ShapeDtypeStruct(x.shape, x.dtype)
                            for x in (q, k, v, g, beta, h0, starts, skip, reads))
    both = _planned(tuple(shapes), tiles, family, target, max_segments, delta, backward=True,
                    rounded=rounded, apart=apart, values_gated=values_gated, unit_pairs=unit_pairs,
                    decay_bound=decay_bound, wide=wide, ranged=ranged, skip=skip, forked=_shaped(forked),
                    reads=reads, decayed=decayed, unit_write=unit_write)
    return holds(both, family, targets.shared_budget(target))

PLANS_KEPT = 1024
"""The plans `_planned` keeps, the least recently read given way first: a Qwen3.5-4B-width step's
compile_ahead planned 425 (row 4260's profile), and every plan kept for the process's life held each
geometry a derivation ever tried (row 4390)."""

_PLANS: collections.OrderedDict = collections.OrderedDict()
"""`_planned`'s plans by their call, tiles, bundle and target's facts, the most recently read last: each the
call's launches by the depth they were planned at, its trace's at one stage."""
_PLANNING = threading.Lock()

_SPILLED: collections.OrderedDict = collections.OrderedDict()
"""`Mosaic._spilled`'s launches by what a derivation reads (`report.derivation_inputs`), the most recently
made last."""


def _planned(shapes: tuple, tiles: mainloop.Tiles, family: mosaic.Family, target: targets.GpuTarget,
             max_segments: int | None, delta: bool, backward: bool,
             rounded: bool = False, wide: bool = False,
             ranged: bool = False, skip: jax.ShapeDtypeStruct | None = None,
             forked: chunk_forward.ForkedTable | None = None, training_forward: bool = False,
             apart: int = 0, values_gated: bool = False, unit_pairs: bool = False,
             decay_bound: float | None = None, reads: jax.ShapeDtypeStruct | None = None,
             normed: norms.OutputNorm | None = None, gate: jax.ShapeDtypeStruct | None = None,
             weight: jax.ShapeDtypeStruct | None = None, decayed: bool = True, unit_write: bool = False
             ) -> tuple[mainloop.Launch, ...]:
    """`planned` of a call over `shapes` (`jax.ShapeDtypeStruct`s or None) by `family`'s
    bundle on `target`, cached by the facts a plan reads of it (two targets of one family share no plan: an
    sm87's and an sm80's multiprocessors and shared memory differ), `PLANS_KEPT` of them. A ring's depth
    (`Tiles.stages`) moves only the launches whose ring is the tiles' (`mainloop.Launch.ring`): the call is
    traced once at one stage and those launches planned at the tiles' depth (`Launch.deepened`), not a trace a
    depth; each depth's launches are kept beside the trace's, as a derivation asks one tiles' plan again for
    every rule it reads (row 6551)."""
    facts = (target.generation, target.device_kind, target.shared_limit, target.multiprocessors)
    # A backward's plan holds the training call's forward: one key for it.
    training_forward = training_forward and not backward
    traced = dataclasses.replace(tiles, stages=1)
    key = (shapes, traced, family, facts, max_segments, delta, backward, training_forward, rounded, apart,
           values_gated, unit_pairs, decay_bound, wide, ranged, skip, forked, reads, normed, gate, weight,
           decayed, unit_write)
    with _PLANNING:
        depths = _PLANS.get(key)
        if depths is not None:
            _PLANS.move_to_end(key)
            if (found := depths.get(tiles.stages)) is not None:
                return found
    if depths is None:
        *operands, starts = shapes
        depths = {1: planned(*operands, tiles=traced, family=family, starts=starts, max_segments=max_segments,
                             delta=delta, backward=backward, training_forward=training_forward, target=target,
                             rounded=rounded, apart=apart, values_gated=values_gated, unit_pairs=unit_pairs,
                             decay_bound=decay_bound, wide=wide, ranged=ranged, skip=skip, forked=forked,
                             reads=reads, normed=normed, gate=gate, weight=weight, decayed=decayed,
                             unit_write=unit_write)}
    found = tuple(launch.deepened(tiles.stages, target) for launch in depths[1])
    with _PLANNING:
        _PLANS[key] = {**_PLANS.get(key, depths), tiles.stages: found}
        while len(_PLANS) > PLANS_KEPT:
            _PLANS.popitem(last=False)
    return found


def _shaped(forked: chunk_forward.ForkedTable | None) -> chunk_forward.ForkedTable | None:
    """A forked call's table (`chunk_forward.ForkedTable`) as its arrays' shapes, a plan's key."""
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), forked)

def ranged(dtype, delta: bool, bound: float | None) -> bool:
    """Whether a call's solve holds its chunk inverse at fp32's range (`mainloop.Call.ranged`): an fp16
    delta rule whose form proves no bound on the inverse's entries (bf16 already merges at fp32's range,
    `mainloop.merge_parts`, row 9522)."""
    return delta and jnp.dtype(dtype) == jnp.float16 and bound is None


_ARRAYS = (jax.Array, jax.ShapeDtypeStruct, np.ndarray)
"""The bound call's leaves a price traces as its inputs (`Mosaic.priced_seconds`), every other leaf a
constant of its trace."""

_TRAINED = ("query", "key", "value", "g", "beta")
"""The operands a training call's price takes its gradient of (`Mosaic.priced_seconds`): those whose gradients
the fast backward forms (`mosaic_rule`'s), each a launch's."""

_KEYED = ("starts", "firsts", "skip", "forked", "reads", "gate", "weight")
"""`mosaic_rule`'s operands past its first six, as `chunk_forward.kept_forward` takes them by name."""


def trained_form(delta: bool, rounded: bool, dtype, *, per_key: bool, wide: bool,
                 normed: norms.OutputNorm | None) -> bool:
    """Whether the template trains a call's form: the fast backward's (`mainloop_backward.fast_backward_form`)
    with no gated norm in its output launch (`normed`). A training call's norm follows its launches
    (`recurrence_chunk._normed`): fused, its forward kept the normed output for the out projection
    and the output the norm read for the norm's gradient, two arrays a layer under a remat rung keeping the
    recurrence's output, where the norm's gradient takes no other (the gate scales the normalized output
    after the norm: at a gate of zero the output is zero and the gate's gradient is not); apart, the rung
    keeps the norm's input and forms the norm again in XLA: the fused form held more a GPU (row 14433) for
    one norm pass a layer spared."""
    return normed is None and mainloop_backward.fast_backward_form(delta, rounded, dtype, per_key=per_key,
                                                                   wide=wide)


def _trains_form(ba: tokamax.BoundArguments) -> bool:
    """Whether the template trains the bound call's form (`trained_form`), as `mosaic_rule` reads it."""
    arguments = ba.arguments
    return trained_form(arguments.get("delta", True), arguments.get("rounded", False), _dtype(ba),
                        per_key=arguments["g"].ndim == 4, wide=arguments.get("wide", False),
                        normed=arguments.get("normed"))


def _refused_backward(dtype, delta: bool, g) -> NotImplementedError:
    """The refusal of a call's gradient the fast backward does not take (`mosaic_rule`'s)."""
    form = (f"{dtype.name}, {'the delta rule' if delta else 'no delta rule'}, a decay a "
            f"{'key dimension' if g.ndim == 4 else 'head'}")
    return NotImplementedError(
        f"the recurrence template's fast backward takes no gradient of this call ({form}, or its launches "
        "past the device's at these tiles): the delta rule's selector gives a training call it refuses the "
        "port or the portable math (`MOSAIC_SUPPORTS`' 'backward')")


def mosaic_rule(query, key, value, g, beta, state=None, *, tiles, starts=None,
                max_segments: int | None = None, scale: float | None = None, delta: bool = True,
                wide: bool = False, family=None, bound: float | None = None,
                firsts=None, rounded: bool = False, apart: int = 0, values_gated: bool = False,
                unit_pairs: bool = False, decay_bound: float | None = None, skip=None,
                recomputed: bool = False, decayed: bool = True, unit_write: bool = False,
                forked: chunked_launch.Forked | None = None, reads=None, normed=None, gate=None, weight=None):
    """The chunked rule, a decay a head (`g` `[B, S, Hv]`) or a key dimension (`[B, S, Hv, Dk]`), with or
    without the `delta` rule, on the recurrence template's Mosaic GPU mainloop (`chunk_forward.forward`): the
    port's operands and results (`recurrence_chunk.fla_rule`'s), the operands in their common dtype and beta
    with them, the decay and the memory fp32, on one device, by the bundle of its instruction family
    (`mainloop.family_of`, `bundles.of`), interpreted off a GPU (Mosaic GPU's interpreter, the interpreted
    target's bundle, `mainloop.issued`). Its gradient: the fast backward's on the mainloop
    (`mainloop_backward.gradients`, fla's DAG) where it takes the call's form
    (`mainloop_backward.fast_backward_form`) and its launches hold on the device (`backward_holds`); it takes
    no other call's, which raises NotImplementedError as the gradient is traced:
    the delta rule's selector gives a training call it refuses another kernel (`Mosaic.trains`), and a call
    that names the mainloop insists on it (ledger 1926: no kernel falls back inside itself). Its states and
    output launches take `tiles` (`mainloop.Tiles`, the template's config); a `family` given is the bundle it
    issues by, interpreted off a GPU of that family (a CPU's). A 16-bit delta rule takes the chunk inverse's
    `bound` its form proves, its solve at fp32's range where it proves none
    (`ranged`); a `rounded` call takes the run's fast forms' numbers (`recurrence_chunk.fast_rounding`,
    `chunk_forward.forward`). Without `decayed` no gradient reaches its decay (a constant of the layer,
    Lightning's slopes): its fast backward forms none (`mainloop.Call.decayed`), the rule's residuals alike
    either way, as a replay that perturbs every operand (`templates.replay`) traces its forward again. Where
    `recomputed`, its fast backward forms the forward's memories again rather
    than keeping them (a remat rung recomputing 'delta_memory', `residuals.RECOMPUTED`, resolved at its
    route). A `forked` call's documents (`recurrence_chunk.Chunk.loads`), `state` its table's given memories
    `[B, S', HV, Dk, Dv]`, are laid as a packed call's are (`forked_table`), each row's walk taking each
    document's memory up from the table at its first chunk (`chunk_forward.ForkedTable`): a forked row costs
    its packed row at its documents' bound; the entry write is differentiated by JAX, the table's memories by
    the walks. The delta rule's keys erase along `reads` `[B, T, H, Dk]` where given
    (`recurrence.Hooks.erase` 'read', `chunk_forward.forward`'s), which take their gradient. A `normed`
    call's output leaves through its gated norm in the output launch, a forward without a gradient's alone
    (`trained_form`)."""

    dtype = jnp.result_type(query, key, value)
    device, interpret = mainloop.issued(dtype)
    issuing = family or device
    query, key, value = (x.astype(dtype) for x in (query, key, value))
    reads = None if reads is None else reads.astype(dtype)
    # The delta rule's write gate in the operands' dtype, as fla's layer holds it; without the delta rule the
    # call's own, as the portable math takes it (Mamba-2's fp32 `dt`).
    beta = beta.astype(dtype) if delta else beta
    g = g.astype(jnp.float32)
    # Interpreted off a GPU (an assumed one's calls lower for it); a GPU no bundle claims runs no launch.
    if family is None and device is None and not interpret:
        raise NotImplementedError(f"the recurrence template has no bundle for the "
                                  f"{targets.family(generation.device_generation())!r} family")
    run = {"family": issuing, "interpret": interpret, "tiles": tiles,
           "ranged": ranged(dtype, delta, bound)}
    table = None
    if forked is not None:
        batch, length = query.shape[:2]
        table, starts, firsts, max_segments = forked_table(state, forked, batch, length, tiles.chunk)
        state = None
    # The call's forms every launch it plans or runs reads, beside its geometry (a forked call's documents'
    # bound its table's).
    forms = {"max_segments": max_segments, "delta": delta, "wide": wide, "rounded": rounded, "apart": apart,
             "values_gated": values_gated, "unit_pairs": unit_pairs, "decay_bound": decay_bound,
             "unit_write": unit_write}
    # The fast backward where its launches hold on the device (a derived launch spills nothing), else none.
    fast = (trained_form(delta, rounded, dtype, per_key=g.ndim == 4, wide=wide, normed=normed)
            and backward_holds(query, key, value, g, beta, state, tiles=tiles, family=issuing,
                               target=Mosaic.launched(), starts=starts, ranged=run["ranged"], skip=skip,
                               forked=table, reads=reads, decayed=decayed, **forms))

    # The launch tracing the forward (`report.launch_digest`), whose name the fast backward's kernels carry
    # too (`report.relaunched`): JAX traces the backward after that launch's scope ended.
    launch = report.launch_digest()

    # The documents' starts and firsts operands, not closed over (a custom VJP's function closes over no
    # tracer).
    def primal(query, key, value, g, beta, state, starts, firsts, skip, table, reads, gate, weight):
        # A forward without a gradient at its own tiles, no fast backward narrowing them (`Tiles.forward`).
        alone = {**run, "tiles": tiles.forward or tiles}
        with report.relaunched(launch):
            return chunk_forward.forward(query, key, value, g, beta, state, starts=starts, firsts=firsts,
                                         scale=scale, skip=skip, forked=table, reads=reads, normed=normed,
                                         gate=gate, weight=weight, **forms, **alone)

    def forward(*operands):
        if not fast:
            return primal(*operands), (operands, (None, None))
        # The chunks' inverses kept for the fast backward, as fla's keeps its `A`, and the launches' memories,
        # weighted keys and corrected values, as the port keeps its memory, but where the block's remat rung
        # recomputes them (`recomputed`). Each is named as the port names its own, so a rung that saves names
        # keeps them rather than replaying the forward's launches for them (`residuals.DELTA_RESIDUALS`).
        with report.relaunched(launch):
            out, final, (inverse, kept) = chunk_forward.kept_forward(
                *operands[:6], scale=scale, **dict(zip(_KEYED, operands[6:], strict=True)), **forms, **run)
        kept = None if recomputed else checkpoint_name(kept, Residual.DELTA_MEMORY)
        return (out, final), (operands, (checkpoint_name(inverse, Residual.DELTA_INVERSE), kept))

    def backward(saved, grads):
        operands, (inverse, kept) = saved
        out_grad, final_grad = grads
        query, key, value, g, beta, state, starts, firsts, skip, table, reads = operands[:11]
        if not fast:
            raise _refused_backward(dtype, delta, g)
        with report.relaunched(launch):
            *grads, dh0, dskip, dentries, dreads = mainloop_backward.gradients(
                query, key, value, g, beta, state, out_grad, final_grad, starts=starts, firsts=firsts,
                scale=scale, inverse=inverse, kept=kept, skip=skip, forked=table, reads=reads,
                decayed=decayed,
                **{name: value for name, value in forms.items() if name != "wide"}, **run)
        # A forked call's given memories' gradient its table's first, its slots' none.
        tabled_grads = None if table is None else dataclasses.replace(table, given=dh0, loads=None, rows=None,
                                                                       stores=None, entries=dentries)
        # The skip's gradient formed in its dtype before the inputs' cotangents leave (row 6027).
        (grads, dh0, tabled_grads), dskip = derivatives.with_gradients_formed(
            (grads, dh0, tabled_grads), None if dskip is None else dskip.astype(skip.dtype))
        return (*grads, None if state is None else dh0, None, None, dskip, tabled_grads, dreads, None, None)

    rule = derivatives.bind(
        derivatives.Statement("test_the_template_rule_holds_its_orders",
                              law=derivatives.Reverse(forward, backward)),
        derivatives.Realization(primal, kind=derivative_kinds.KernelGlue()))
    return rule(query, key, value, g, beta, state, starts, firsts, skip, table, reads, gate, weight)


def forked_table(given, forked: chunked_launch.Forked, batch: int, length: int, chunk: int) -> tuple:
    """A forked call (`mosaic_rule`'s) as a packed call of its documents: its table as the walks take it,
    `(given, loads, stores, entries, turning)` on its documents' chunks with its memories fp32
    (`chunk_forward.ForkedTable`, `chunked_launch.ForkedChunks`), its documents' first tokens, their firsts
    and its documents' bound, the packed call's `starts`, `firsts` and `max_segments`."""
    chunks = chunked_launch.ForkedChunks.of(forked, batch, length, chunk)
    entries = chunks.entries(forked)
    table = chunk_forward.ForkedTable(given.astype(jnp.float32), chunks.loads, chunks.stores,
                                      None if entries is None else entries.astype(jnp.float32), chunks.rows,
                                      forked.held, adds=chunks.added(forked),
                                      turning=chunks.turning(forked))
    return table, forked.tokens(length)[0] >= 0, forked.firsts, forked.loads.shape[1]


def walk_roles(family: mosaic.Family) -> int:
    """The consumer roles a walk program of `family` takes (`Tiles.walkers`): its consumers beside a producer
    (`Family.warpgroups`), each its own value blocks, else one, where a family without one runs its
    consumers over one pipeline together, whose scoped allocations the walks do not make collective
    (two mma.sync consumers lower no walk); at most two, a third (wgmma's attention forward's) unmeasured on a
    walk."""
    return min(family.consumers, 2) if family.warpgroups(1) > 1 else 1


def _spread(held: int, programs: int, target: targets.GpuTarget) -> int:
    """The programs of a launch holding `held` a multiprocessor of `target` runs at once: no more than its
    `programs` spread over the device's multiprocessors where it knows them, as a launch's blocks go to its
    multiprocessors in turn (`_running`'s states launch, `_output_hides`' output)."""
    return cost.sharing(programs, held, target)


def _states_ring_limit(ba: tokamax.BoundArguments, chunk: int) -> int:
    """Useful slots in an automatically staged states ring. An ordinary sequence consumes its own
    row's chunks, including one partial last chunk, then drains. Its initial memory has a separate
    one-slot ring. Do not infer a packed or forked walk's depth from a mean sequence length.
    """
    length = ba.arguments["query"].shape[1]
    if ba.arguments.get("starts") is None and ba.arguments.get("forked") is None and isinstance(length, int):
        return min(resources.MOST_STAGES, max(1, -(-length // chunk)))
    return resources.MOST_STAGES


def _states_launch(launches: tuple[mainloop.Launch, ...]) -> mainloop.Launch:
    """The forward's states launch of one product's `launches`: the one whose ring its tiles' stages are
    (`mainloop.Launch.ring`)."""
    return next(launch for launch in launches if launch.ring is not None)


def _running(states: mainloop.Launch, target: targets.GpuTarget) -> int:
    """The programs of a states launch `states` a multiprocessor of `target` runs at once: those it holds
    (`Launch.resident`), but no more than its programs spread over the device's multiprocessors
    (`_spread`): a residency past them hides nothing, where a deeper ring still does."""
    return _spread(states.resident, states.programs, target)


def _waves(states: mainloop.Launch, target: targets.GpuTarget) -> int:
    """The waves a states launch `states` runs in on `target`, a part wave counted whole: its programs over
    those the device's multiprocessors hold of it at once (`Launch.resident`); one where no fact states its
    multiprocessors. A walk's wave runs its chains' time whatever its fill, so a launch whose programs reach
    a part wave past two (2.04 of them) runs three waves' time where one a multiprocessor more holds it in
    two."""
    if target.multiprocessors is None:
        return 1
    return -(-states.programs // (target.multiprocessors * max(states.resident, 1)))


def _output_hides(launches: tuple[mainloop.Launch, ...], target: targets.GpuTarget, steps: int) -> bool:
    """Whether the output launch of one product's forward `launches` (`Mosaic._product_launches`) hides any
    latency on `target`, its program walking `steps` value blocks: more than one program a multiprocessor
    running at once (`_spread`), or a ring more than one deep that a later step fills while an earlier one
    runs. One program one deep leaves the widest legal block latency-bound, where a narrower block at two
    programs, or one program two deep over two steps, hides it; a ring over one step holds that step alone,
    and an SSD's whole-width output so derived ran slower than its narrower blocks."""
    [output] = [launch for launch in launches if launch.name.split("__")[0].endswith("output")]
    return _spread(output.resident, output.programs, target) > 1 or (output.stages > 1 and steps > 1)


@dataclasses.dataclass(frozen=True)
class Mosaic(base.Template[mainloop.Tiles]):
    """The chunked rule on the recurrence template's mainloop (`mosaic_rule`), its config
    the forward's tiles. Its operands are the rule's: queries and keys `[B, T, H, Dk]`, values
    `[B, T, HV, Dv]`, the log decay a head's `[B, T, HV]` or a key dimension's `[B, T, HV, Dk]`, the write
    gate `[B, T, HV]`, each row's initial memory and packed documents' first tokens, and their rows'
    documents' first slots as the batch built them (`firsts`, `dew.batch.Coordinates.firsts`); a forked
    call's documents (`forked`, `chunked_launch.Forked`), its initial memories its table's given ones."""

    name: ClassVar[str] = "mosaic_gpu"
    config_cls: ClassVar[type[mainloop.Tiles]] = mainloop.Tiles
    CARRIES_DERIVATIVE: ClassVar[bool] = True

    def _fwd(self, query: jax.Array, key: jax.Array, value: jax.Array, g: jax.Array, beta: jax.Array,
             state: jax.Array | None = None, starts: jax.Array | None = None, *,
             firsts: jax.Array | None = None, max_segments: int | None = None, scale: float | None = None,
             delta: bool = True, wide: bool = False, bound: float | None = None,
             rounded: bool = False, apart: int = 0, values_gated: bool = False, unit_pairs: bool = False,
             decay_bound: float | None = None, skip: jax.Array | None = None,
             recomputed: bool = False, decayed: bool = True, unit_write: bool = False,
             forked: chunked_launch.Forked | None = None, reads: jax.Array | None = None,
             normed: norms.OutputNorm | None = None, gate: jax.Array | None = None,
             weight: jax.Array | None = None, config: mainloop.Tiles, return_residuals: bool = False):
        del return_residuals
        return mosaic_rule(query, key, value, g, beta, state, tiles=config, starts=starts, firsts=firsts,
                           max_segments=max_segments, scale=scale, delta=delta, wide=wide, bound=bound,
                           rounded=rounded, apart=apart, values_gated=values_gated, unit_pairs=unit_pairs,
                           decay_bound=decay_bound, skip=skip, recomputed=recomputed, decayed=decayed,
                           unit_write=unit_write,
                           forked=forked, reads=reads, normed=normed, gate=gate, weight=weight), None

    def _priced(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget, *,
                training: bool, quoted: dict[tuple[mainloop.Tiles, bool], float]) -> float:
        """`priced_seconds`, infinite where its emission counts some launch's work in none: last of those
        priced. Once a derivation for each tiles and product (`quoted`): a forward alone's longer chunk is a
        candidate at each training chunk below it, and a forward alone's quote is of the tiles it runs
        (`Tiles.forward`, the training call's where None), whatever joined tiles carry them."""
        if not training:
            tiles = dataclasses.replace(tiles.forward or tiles, forward=None)
        if (tiles, training) not in quoted:
            seconds = self.priced_seconds(ba, tiles, target, training=training)
            quoted[tiles, training] = math.inf if seconds is None else seconds
        return quoted[tiles, training]

    def priced_seconds(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget, *,
                       training: bool) -> float | None:
        """The call at `tiles` priced on `target`: its forward alone's launches (at `Tiles.forward` where it
        takes its own), or with `training` the forward its fast backward keeps and that backward's, each by
        the work its emission counts from its traced body (`emission.launched_kernels`, its loops' trips as
        its walks state them) at the programs a multiprocessor runs of it at once (`cost.launch_seconds`:
        its residency as its launch was built with it, `emission.resident_of`, as its compile holds it,
        `emission.resident_at`, and the latency its warps hide by it, Little's law at a warp's issue
        interval, `cost.latency_bound`), as `selective.Selective` prices its forms. A launch of one program a
        multiprocessor at a thread's whole registers (a looped launch at a long chunk) hides no latency
        another program beside it would; its price says so where a rate of the tensor cores does not. Every
        array of the bound call (its reads, documents, skip, fork and norm operands among them) is an input
        of the trace, as the call takes it; the training call's gradient is its queries', keys', values',
        decays' and write gates'. None where its emission counts a launch's work in none."""
        from dew.nn.kernels.templates import emission

        joined = tiles if training else dataclasses.replace(tiles.forward or tiles, forward=None)
        found, tree = jax.tree_util.tree_flatten_with_path(dict(ba.arguments))
        leaves = [leaf for _, leaf in found]
        arrays = [index for index, leaf in enumerate(leaves) if isinstance(leaf, _ARRAYS)]
        trained_at = [arrays.index(index) for index, (path, _) in enumerate(found)
                      if path in {(jax.tree_util.DictKey(name),) for name in _TRAINED}]

        def forward(*operands):
            given = list(leaves)
            for index, operand in zip(arrays, operands, strict=True):
                given[index] = operand
            return self._fwd(**jax.tree.unflatten(tree, given), config=joined)[0]

        def trained(*operands):
            def taken(*differentiated):
                given = list(operands)
                for at, operand in zip(trained_at, differentiated, strict=True):
                    given[at] = operand
                return forward(*given)

            out, pull = jax.vjp(taken, *(operands[at] for at in trained_at))
            return pull(out)

        shapes = [jax.ShapeDtypeStruct(leaves[index].shape, leaves[index].dtype) for index in arrays]
        with generation.assumed(target), report.launching(self, ba, joined):
            traced = priced_trace(trained if training else forward, *shapes)
        if not (counted := emission.launched_kernels(traced.jaxpr)):
            return None

        def resident(kernel) -> int:
            return emission.resident_at(kernel, emission.resident_of(kernel), target)

        return sum(cost.launch_seconds(launched.work, emission.launch_programs(kernel), target,
                                       resident=resident(kernel), warps=launched.warps)
                   for kernel, launched in counted)

    @staticmethod
    def launched() -> targets.GpuTarget:
        """The target a call's launches run for: this device's where a bundle claims its family, else the
        interpreted target's (`generation.interpreted_target`): an assumed device's as it states it, so an
        interpreted check of its route derives its tiles; with none assumed, its multiprocessors unstated:
        an interpreter runs a launch's programs one after another, no wave of them to fill, so the
        derivation takes the widest tiles that hold (`derived`; row 1850)."""
        target = generation.gpu_target()
        if bundle(target) is not None:
            return target
        return dataclasses.replace(generation.interpreted_target(), multiprocessors=None)

    def launches(self, ba: tokamax.BoundArguments, config: mainloop.Tiles, target: targets.GpuTarget, *,
                  backward: bool, training_forward: bool = False) -> tuple[mainloop.Launch, ...]:
        """The launches the call `ba` runs at `config` by `target`'s bundle (`planned`): a forward without a
        gradient's; with `backward`, its fast backward's and the forward it takes where it takes the call's
        form (`mainloop_backward.fast_backward_form`); with `training_forward`, that forward alone, a training
        call's (the forward without a gradient's where the fast backward takes no such form)."""
        arguments = ba.arguments
        names = ("query", "key", "value", "g", "beta", "state", "starts")
        given = [arguments.get(name) for name in names]
        shapes = tuple(None if x is None else jax.ShapeDtypeStruct(x.shape, x.dtype) for x in given)
        dtype = jnp.result_type(*(arguments[name].dtype for name in names[:3]))
        family = bundle(target, dtype)
        assert family is not None, f"no bundle of the mainloop claims {target.generation}"
        delta = arguments.get("delta", True)
        # An epilogue's norm in the output launch, a forward without a gradient's (`trained_form`).
        normed = arguments.get("normed")
        fast = (backward or training_forward) and trained_form(
            delta, arguments.get("rounded", False), dtype, per_key=arguments["g"].ndim == 4,
            wide=arguments.get("wide", False), normed=normed)
        # The skip fused into the output and reverse walk where given (its tiles their registers'), and the
        # reads the keys erase along, streamed by the solve and the weights' backward.
        skip, reads = arguments.get("skip"), arguments.get("reads")
        sides = {name: None if normed is None else jax.ShapeDtypeStruct(arguments[name].shape,
                                                                        arguments[name].dtype)
                 for name in ("gate", "weight")}
        forked, table, max_segments = arguments.get("forked"), None, arguments.get("max_segments")
        if forked is not None:
            # A forked call's walks over its documents laid as a packed call's at the config's chunk, and
            # its table.
            batch, length = arguments["query"].shape[:2]
            table, starts, _, _ = jax.eval_shape(
                functools.partial(forked_table, batch=batch, length=length, chunk=config.chunk), given[5],
                forked)
            shapes, max_segments = (*shapes[:5], None, starts), forked.loads.shape[1]
        return _planned(shapes, config, family, target, max_segments, delta, bool(fast) and backward,
                        arguments.get("rounded", False), arguments.get("wide", False),
                        ranged(dtype, delta, arguments.get("bound")),
                        None if skip is None else jax.ShapeDtypeStruct(skip.shape, skip.dtype), forked=table,
                        training_forward=bool(fast), apart=arguments.get("apart", 0),
                        values_gated=arguments.get("values_gated", False),
                        unit_pairs=arguments.get("unit_pairs", False),
                        decay_bound=arguments.get("decay_bound"),
                        reads=None if reads is None else jax.ShapeDtypeStruct(reads.shape, reads.dtype),
                        normed=normed, decayed=arguments.get("decayed", True),
                        unit_write=arguments.get('unit_write', False), **sides)


    def registers(self, ba: tokamax.BoundArguments, config: mainloop.Tiles) -> int | None:
        """The most registers a consumer thread of any of the forwards' launches holds (`Launch.registers`,
        each launch's stated tiles, `resources.live_registers`; `_forwards`): a legal config's launches spill
        nothing. The fast backward's launches are held to the same budget where its rule takes them
        (`backward_holds`), and a call they do not hold takes no gradient of it (`trains`)."""
        target = self.launch_target()
        if bundle(target) is None:
            return None
        return max(launch.registers for launch in self._forwards(ba, config, target))

    def _forwards(self, ba: tokamax.BoundArguments, config: mainloop.Tiles, target: targets.GpuTarget
                  ) -> tuple[mainloop.Launch, ...]:
        """The forwards' launches a call runs at `config`: a forward without a gradient's at its own tiles
        (`Tiles.forward`, `config` where None) and a training call's at `config` (`launches`'
        `training_forward`), each
        product's launches held to the tiles it runs at, not the other's (`_product_holds`)."""
        return (*self.launches(ba, config.forward or config, target, backward=False),
                *self.launches(ba, config, target, backward=False, training_forward=True))

    def register_budget(self, config: mainloop.Tiles) -> int:
        family = bundle(self.launch_target())
        return resources.facts().thread_registers if family is None else family.registers(1)

    def _product_holds(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget,
                       *, training: bool, launches: tuple[mainloop.Launch, ...] | None = None) -> bool:
        """Whether one product's forward holds at `tiles` (`legal`'s rules on its launches alone: a training
        call's where `training`, `launches`' `training_forward`, else a forward without a gradient's): the
        tiles a rule stages for one product are held to the launches that product runs: a forward alone keeps
        nothing for a backward (`chunk_forward.kept_forward`'s `keeps`), a training call's forward keeps its
        memories and corrected values, each its own tiles (`Tiles.forward`, row 5668); `launches` that
        product's at `tiles` where the caller planned them (`_product_launches`)."""
        family = bundle(target, _dtype(ba))
        if family is None:
            return self.takes(ba, tiles, target)
        return (self._product_fits(ba, tiles, target, training=training, launches=launches)
                and not self._refused(ba, tiles, target, training=training))

    def _product_launches(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles,
                          target: targets.GpuTarget, *, training: bool) -> tuple[mainloop.Launch, ...]:
        """One product's forward's launches at `tiles`: a training call's where `training`, else a forward
        without a gradient's (`launches`' `training_forward`)."""
        return self.launches(ba, tiles, target, backward=False, training_forward=training)

    def _product_fits(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget,
                      *, training: bool, launches: tuple[mainloop.Launch, ...] | None = None) -> bool:
        """Whether one product's forward's launches fit `target` at `tiles` (`_product_holds` but a compile's
        refusal): each program's shared memory within a block, its threads' registers within their roles'
        budgets and a multiprocessor holding a program."""
        family = bundle(target, _dtype(ba))
        assert family is not None
        if launches is None:
            launches = self._product_launches(ba, tiles, target, training=training)
        return (max(launch.shared for launch in launches) <= self.program_shared(tiles, target)
                and _launches_held(launches, family))

    def _refused(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget,
                 *, training: bool) -> bool:
        """Whether a compile refused `tiles` past what its derivation's raise answers (`_exhausted`), or a
        launch it spilled so at other tiles plans at `tiles` as it did there but its grid (`_spilled`): the
        same kernel at the same registers, shared memory, ring, roles and residency, which a compile spills
        again along the same ladder. Read at its ladder's last rung, a launch that moves registers was never
        read as spilled, its base's raise answering it. Asked a tiles at a time, a launch takes every rung of
        its ladder again at each ring depth it does not read, and certifies alike-stated walks again and again
        (row 6816). Asked for one product (`training`: a training call's, else a
        forward alone's), its own kernels' refusals alone (`mainloop.ran_alone`), so a spill of one leaves
        the other's tiles as they are (row 10559)."""
        if self._exhausted(ba, tiles, target, training=training):
            return True
        # Planned only against a spilled launch's plans: where no compile spilled one, every first derivation
        # and every identity unit, its plans' traces read nothing (row 9697).
        spilled = {(name, plan) for name, plan in self._spilled(ba, target) if _of(name, training)}
        return bool(spilled) and not spilled.isdisjoint(self._plans(ba, tiles, target).items())

    def _spilled(self, ba: tokamax.BoundArguments, target: targets.GpuTarget
                 ) -> frozenset[tuple[str, frozenset[tuple[bool, mainloop.Launch]]]]:
        """Each launch a compile spilled at every rung of its ladder from its base (`_spent`), by name with
        its plans at the ladder's base tiles but their grids in each product that runs it (`_plans`): kept by
        what its derivation reads (`report.derivation_inputs`: the call's identity, the target and its
        refusals), so a derivation's checks of its tiles read it once a refusal, not planned at each."""
        key = report.derivation_inputs(self, ba, target)
        _, _, refusals, _ = key

        def made() -> frozenset[tuple[str, frozenset[tuple[bool, mainloop.Launch]]]]:
            # A spent launch's plans are its base tiles' (`_base`), as the derivation asks tiles before any
            # rung or start: tiles planning it alike start the same ladder.
            return frozenset(
                (name, plan) for config, kernels in refusals
                if isinstance(config, mainloop.Tiles)
                and (spent := self._spent(ba, config, report.names(kernels), target))
                for planned in [self._plans(ba, _base(config), target)]
                for owned in [_owners(spent, (launch for plan in planned.values() for _, launch in plan))]
                for name, plan in planned.items() if name in owned)

        return _cache.holding(_SPILLED, key, made, PLANS_KEPT)

    def _spent(self, ba: tokamax.BoundArguments, config: mainloop.Tiles, kernels: frozenset[str],
               target: targets.GpuTarget) -> frozenset[str]:
        """The kernels of `kernels`, spilled at `config`, whose ladders a compile spent there: each stepping
        no further from `config` alone (`_stepped`: its producer at its foot and one program a
        multiprocessor), `config` on the walk `_settled` takes to it (`_ladder` from its base, `_base`, its
        walks' producers started, `_started`), and each refused at every rung of it up to `config`. Another
        launch at its foot stops the walk short of this one's; a config pinned or inherited part way down a
        ladder (`neighbours`) leaves its base and upper rungs unasked; a rung that held this kernel and
        refused another is no evidence against it."""
        terminal = [kernel for kernel in kernels
                    if self._stepped(ba, config, frozenset({kernel}), target) is None]
        if not terminal:
            return frozenset()
        base = self._started(ba, _base(config), target)
        walk = [base, *self._ladder(ba, base, target)]
        if config not in walk:
            return frozenset()
        refused = [report.refused_at(self, ba, rung, target) for rung in walk[:walk.index(config) + 1]]
        return frozenset(kernel for kernel in terminal if all(kernel in at for at in refused))

    def _exhausted(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget,
                   *, training: bool) -> bool:
        """Whether a compile refused `tiles` past what its derivation's rungs answer: a kernel spilled
        (`report.refused_at`), of the product `training` names (`_refused`), that no next rung answers
        (`_stepped`: a producer raised, a program fewer, a key block narrowed). Read apart from the ladder,
        a launch that moves no registers, with no producer to raise, was exhausted at its first refusal
        before its program fewer was asked, and its derivation took the next ring depth, planning the launch
        alike, down to no tiles (row 14169)."""
        spilled = frozenset(kernel for kernel in report.refused_at(self, ba, tiles, target)
                            if _of(kernel, training))
        return bool(spilled) and self._stepped(ba, tiles, spilled, target) is None

    def _plans(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget
               ) -> dict[str, frozenset[tuple[bool, mainloop.Launch]]]:
        """Each launch the call runs at `tiles` by name, as planned but its grid (`_ungridded`) in each
        product that runs it: a training call's, and a forward alone's at its own tiles (`Tiles.forward`). A
        refusal names a kernel, not the product whose compile spilled it, so a launch is alike where every
        product's plan of it is."""
        plans: dict[str, set[tuple[bool, mainloop.Launch]]] = collections.defaultdict(set)
        for backward in (True, False):
            for launch in self.launches(ba, tiles if backward else tiles.forward or tiles, target,
                                        backward=backward):
                plans[launch.name].add((backward, _ungridded(launch)))
        return {name: frozenset(plan) for name, plan in plans.items()}

    def derived(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> mainloop.Tiles | None:
        """The call's tiles on `target`, from its shape and the device's and its bundle's facts
        (docs/design/kernel-templates.md §7; no candidate space, no ranking: each rule gives way from the
        widest value block to the next narrower where it does not hold), each rule naming the fact it reads:
        - chunk, of each from the work-span model's optimum (`chunk_of`) down to a role's rows at which the
          rules below find tiles and the fast backward holds, the one whose training call's launches price
          least (`priced_seconds`), the model's where the device's multiprocessors are unknown
          (`Tiles.chunk`);
        - value block, in steps of the narrowest a staged operand block takes (`Family.narrowest_columns`)
          dividing the padded values: the widest legal (`legal`: every launch's shared memory within a block
          of the device and its registers within a thread's, `registers`), then the widest at which the
          call's fast backward holds where it holds at any narrower (`_backward_holds`: its launches take the
          states launch's block, an H100's reverse launch past a thread's registers 64 wide), then the
          narrowest whose states launch, a program a value block, sequence and value head walking its
          sequence's chunks in turn, still runs in one wave of the programs the device's multiprocessors
          hold at once (`states_held`), else that widest one with walk roles (`_walked`): a wave's time is
          its walk's,
          whose steps wait on their loads, about as long a program narrow as wide, so one wave of the most
          programs (as fla's chunk_fwd_h fills a device), and past one wave the fewest programs; the widest
          where the device's multiprocessors are unknown. Narrower in one wave only while the states ring
          holds one stage: a narrower program reloads the chunk's keys and weights whole, which a ring two
          deep hides at the wider block, so of one wave the widest two deep;
        - output block: the widest legal beside it (`_staged`), the output launch's registers apart from the
          states launch's;
        - stages: the ring of the states launch's steps whose plan hides the most latency, its programs a
          multiprocessor running at once (`_running`) and its depth one choice (`_staged`,
          `resources.hidden`).
        - a forward without a gradient: the same rules without the fast backward's (`Tiles.forward`), where
          they run the states launch in one wave and the training call's do not; past one wave either way
          the training call's; at a longer chunk of its own where its launches there price less (`_chunked`).
        None where no block is legal: the launch refuses the call.

        A compile that refused the joined tiles (`report.refused_at`: kernels of the launch spilled) refuses
        the tiles each spilling kernel's product ran at, the training call's or the forward alone's
        (`Tiles.forward`), and that product's rules take the next they give: its ring a stage shallower, else
        the next narrower value block, as a refusal of a product's own tiles steps it (`legal`)."""
        family = bundle(target, _dtype(ba))
        if family is None:
            return None
        chunk = chunk_of(ba, family, target)
        # A forward alone's own chunk where the model's differs from the training call's (`chunk_of`), but
        # a forked call's, whose table lays its documents at the training call's.
        alone = chunk_of(ba, family, target, training=False) if ba.arguments.get("forked") is None else chunk
        # Each legal chunk from the model's down to a role's rows (its tiles hold and its fast backward holds
        # at them), the least priced by its launches (`priced_seconds`) where the device states its
        # multiprocessors, else the model's: the closed form prices work at its units' rates, not what a
        # launch holding one program a multiprocessor leaves unhidden. Priced as the call runs: its training
        # call where the fast backward takes its form, else its forward alone, whose gradient another kernel
        # trains (`trains`: an fp16 SSD's, the port's) or which runs none (a gated norm in its output launch).
        held, quoted = [], {}
        while True:
            tiles = self._chunked(ba, target, chunk, max(alone, chunk), quoted)
            if tiles is not None and self._backward_holds(ba, tiles, target):
                held.append(tiles)
                if target.multiprocessors is None:
                    break
            if chunk == family.role_rows:
                break
            chunk //= 2
        if len(held) < 2:
            return held[0] if held else tiles
        training = _trains_form(ba)
        return min(held, key=lambda tiles: self._priced(ba, tiles, target, training=training, quoted=quoted))

    def _chunked(self, ba: tokamax.BoundArguments, target: targets.GpuTarget, chunk: int, alone_chunk: int,
                 quoted: dict[tuple[mainloop.Tiles, bool], float]) -> mainloop.Tiles | None:
        """`derived`'s tiles at `chunk`, a forward alone's the least priced (`priced_seconds`) of those it
        runs at `chunk` and its own at each halving of `alone_chunk` past `chunk` where tiles there hold (the
        longest where the device's multiprocessors are unknown), past each product's tiles a compile refused,
        its launches' producers raised where a compile found them spilling (`_raised`)."""
        refused: dict[bool, set[mainloop.Tiles]] = {True: set(), False: set()}
        family = bundle(target, _dtype(ba))
        # A forward alone may pad its values narrower than a training call does (`_widths`): its own tiles.
        narrower = family is not None and _widths(ba, family, training=False)[1] < _widths(ba, family)[1]
        while True:
            trained = self._derive(ba, target, chunk, training=True, refused=refused[True])
            if trained is None:
                return None
            # The training call's tiles serve a forward alone only where no compile refused them for it.
            serves = (trained not in refused[False]
                      and self._product_holds(ba, trained, target, training=False))
            # The forward alone runs at `chunk` on its own tiles, else on the training call's where they serve
            # it: where none of its own hold, or where its own run the states launch past one wave and the
            # training call's run theirs in one (or both past it).
            here = self._derive(ba, target, chunk, training=False, refused=refused[False])
            if here is None or (target.multiprocessors is not None and not narrower and serves and (
                    not self._one_wave(ba, here, target)
                    or self._one_wave(ba, trained, target, training=True))):
                here = trained if serves else None
            halvings = (alone_chunk >> step for step in range(alone_chunk.bit_length())
                        if alone_chunk >> step > chunk)
            longer = [found for size in halvings
                      if (found := self._derive(ba, target, size, training=False, refused=refused[False]))
                      is not None]
            # Each priced as it runs, the forward at `chunk` on the tiles the call runs it on there, so the
            # price's choice is what runs and its count what the call's trace reads.
            forward = here
            if longer and target.multiprocessors is None:
                forward = longer[0]
            elif longer:
                priced = longer if here is None else [*longer, here]
                forward = priced[0] if len(priced) == 1 else min(
                    priced, key=lambda tiles: self._priced(ba, tiles, target, training=False, quoted=quoted))
            if forward is None:
                # No tiles hold a forward alone, the training call's neither: none serve the call.
                return None
            joined = self._settled(ba, trained if forward == trained
                                   else dataclasses.replace(trained, forward=forward), target)
            if not _refused_kernels(self, ba, joined, target):
                return joined
            # Each product's tiles refused where a kernel it runs spilled past the last raise: the training
            # call's launches at its tiles, a forward alone's at its own (`Tiles.forward`, the training call's
            # where None). A refusal of the joined tiles is no refusal of either's (`legal`'s): a spilling
            # scan refuses its ring's depth, not its whole value block.
            # A forward alone's launches are named apart from a training call's (`mainloop.Call.alone`), so a
            # refused kernel's name says which product ran it: each product steps its own tiles.
            spilled = report.refused_at(self, ba, joined, target)
            products = ((refused[True], trained, self.launches(ba, joined, target, backward=True), spilled),
                        (refused[False], forward,
                         self.launches(ba, joined.forward or joined, target, backward=False),
                         _refused_kernels(self, ba, joined, target)))
            ran = [(tiles_refused, tiles) for tiles_refused, tiles, launches, kernels in products
                   if _owners(kernels, launches)]
            refused_here = sorted(_refused_kernels(self, ba, joined, target))
            assert ran, f"the spilled kernels {refused_here} are none of the call's launches"
            for tiles_refused, tiles in ran:
                tiles_refused.add(tiles)

    def _settled(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget
                 ) -> mainloop.Tiles:
        """`tiles` with their spilling launches' producers stepped along their ladders for as long as a
        compile refused them (`report.refused_at`: a training call's at its tiles, a forward alone's at its
        own, `Tiles.forward`) and a rung answers it (`_raised`): first each one's consumers at their
        statement's share (`resources.stated_producer`), then its producer's top, the program's entry share,
        which every role holds with no register moved, then a setmaxnreg step lower at a time, each rung
        giving its consumers a step more: where the statement falls short, the assembler finds a producer's
        registers. A spill at the top is the consumers', the producer holding there all it may; a rung below
        holds wherever the producer's need and the consumers' meet. Tiles still spilling at the ladder's foot
        their derivation refuses (`_chunked`). The statement's share first, not the top down, takes the fewest
        certifications (row 6743). Past its ladder's foot, a launch takes a program fewer a
        multiprocessor, its producer at the least and its ladder run again there (`_stepped`). The walk
        `rungs` takes a compile at a time (`_ladder`), here whole. A walk of its own roles on a family whose
        products accumulate apart from its registers starts its ladder at its statement's share
        (`_started`)."""
        tiles = self._started(ba, tiles, target)
        return [tiles, *self._ladder(ba, tiles, target)][-1]

    def _started(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget
                 ) -> mainloop.Tiles:
        """`tiles` with the producers of their launches that walk their own roles (`Launch.walks_roles`: the
        states and reverse walks) and move registers at their consumers' statement's share
        (`resources.stated_producer`), where the family's products accumulate apart from the walk's registers
        (`Issuer.product_control`: tcgen05's in tensor memory) and `tiles` state none for them. A walk's
        producer holds more than setmaxnreg's least there, so its first compile is its last, as a GEMM's
        gathering producer starts (`gemm.producers.started`): Mamba-2's two-walker states on tcgen05 spilled
        with its producer at the least and held at its statement's share (row 16015), as a B200's reverse walk
        did (`resources.stated_producer`). Every other launch starts at the least: a statement short of what
        the assembler holds spills its consumers at its share where the least holds."""
        family = bundle(target, _dtype(ba))
        if family is None or not family.product_control:
            return tiles
        launches = (*self.launches(ba, tiles, target, backward=True),
                    *self.launches(ba, tiles.forward or tiles, target, backward=False))
        # A launch no multiprocessor holds (`Launch.resident` zero) its tiles' legality refuses.
        walking = [launch for launch in launches if launch.walks_roles and launch.resident
                   and tiles.producers.of(launch.name) is None
                   and resources.moves_registers(launch.registers, (launch.family or family).warpgroups(
                       launch.consumers), launch.consumers, launch.resident)]
        caps = _stated_caps(walking, family)
        if not caps:
            return tiles
        return _limited(tiles, producers=tiles.producers.held(caps), residents=tiles.residents,
                        keys=tiles.keys)

    def _ladder(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget
                ) -> Iterator[mainloop.Tiles]:
        """Each rung from `tiles` while a compile refused the one before it (`_refused_kernels`), the kernels
        it refused stepped (`_stepped`), read as each rung is asked for: the one refusal walk `_settled`
        takes whole and `rungs` a compile at a time, a rung's refusals recorded before the next is asked
        (`tuning.KernelOp._climbed`), not by its base's spilled kernels at every rung, which steps launches no
        rung refused."""
        while (spilled := _refused_kernels(self, ba, tiles, target)) and (
                stepped := self._stepped(ba, tiles, spilled, target)) is not None:
            tiles = stepped
            yield tiles

    def emitted(self, config: Hashable, kernel: str) -> Hashable:
        """What `kernel` reads of `config` as it is emitted: all of it but the other launches' producers and
        residents (`Tiles.producers`, each launch's own setmaxnreg cap, and `Tiles.residents`, the call's
        tiles' and its forward's apart, each a level a launch reads), so a producer's raise leaves every other
        kernel of the launch the module it was, which a rung's certification then reads from the lowering
        cache and Mosaic's compile (`rungs`): a rung re-lowered and recompiled every kernel of the 4B's
        training launch, most of its time."""
        if not self._typed(config):
            return config
        # The tiles its launch is given (`Tiles.at`), its cap and residents by its name, which the launch
        # passes to `report.named` and reads of `Call.producers` and `Call.residents` alike.
        return config.at((kernel,))

    def rungs(self, ba: tokamax.BoundArguments, config: Hashable) -> Iterator[mainloop.Tiles]:
        """The tiles a refused `config`'s spilling launches step through (`_stepped`): each one's consumers'
        statement's share first, then its producer's top, then a setmaxnreg step lower a rung past the stated
        share, and past its foot a program fewer a multiprocessor
        with its producer's ladder run again, each planned as it is asked for: `_settled`'s walk
        (`_ladder`) a compile at a time, which certification asks in turn, the first that holds taken
        (`tuning.KernelOp._climbed`). Each rung steps the kernels its own compile refused, so the walk a
        later process takes from stored refusals is the one the first process took."""
        if self._typed(config):
            yield from self._ladder(ba, config, generation.gpu_target())

    def _stepped(self, ba: tokamax.BoundArguments, joined: mainloop.Tiles, spilled: frozenset[str],
                 target: targets.GpuTarget) -> mainloop.Tiles | None:
        """`joined`'s next rung for its `spilled` launches: their producers a rung down their ladders
        (`_raised`), or, past a ladder's foot, where every rung left gives their consumers less
        (`_consumers_spilled`) or on a launch that moves no registers, those launches a program fewer a
        multiprocessor, a producer's at the least again (`_fewer`), whose ladders then run at that residency;
        past one program, one that walks a key block of its own at half of it (`_narrowed`); None past
        those."""
        if not self._consumers_spilled(ba, joined, spilled, target) and (
                raised := self._raised(ba, joined, spilled, target)) is not None:
            return _limited(joined, producers=raised, residents=joined.residents, keys=joined.keys)
        return self._fewer(ba, joined, spilled, target) or self._narrowed(ba, joined, spilled, target)

    def _consumers_spilled(self, ba: tokamax.BoundArguments, joined: mainloop.Tiles, spilled: frozenset[str],
                           target: targets.GpuTarget) -> bool:
        """Whether `joined`'s `spilled` kernels each spilled in its consumers' code alone
        (`report.spilled_in`, the training call's and its forward alone's) with its launch's producer at its
        consumers' statement's share, or at its least where it states none (`_stated_caps`): every rung its
        ladder has left raises the producer, giving the consumers less, which a program fewer gives more (row
        6744)."""
        roles = report.spilled_in(self, ba, joined, target) | (
            report.spilled_in(self, ba, joined.forward, target) if joined.forward else {})
        if any(roles.get(kernel) != (sass.CONSUMERS,) for kernel in spilled):
            return False
        family = bundle(target, _dtype(ba))
        assert family is not None
        moving = self._moving(ba, joined, spilled, target)
        stated = _stated_caps(moving, family)
        return all(joined.producers.of(launch.name) == stated.get(launch.name) for launch in moving)

    def _fewer(self, ba: tokamax.BoundArguments, joined: mainloop.Tiles, spilled: frozenset[str],
               target: targets.GpuTarget) -> mainloop.Tiles | None:
        """`joined` with each of its `spilled` launches (each kernel's own, `_owners`) that plans more than
        one program a multiprocessor a program fewer (`resources.Residents.fewer`), the fewest its instances
        plan (the training call's and the forward alone's, each at its own tiles), the producers of those that
        move registers (`_moving`) at the least; None where every one plans one program already. Every role of
        a launch takes a larger share there, where the assembler may hold what no rung of its producer's
        ladder gave its consumers (row 6718). A launch that moves no registers has no producer's ladder: held
        to fewer programs, its compile takes the larger share its residency gives every thread
        (`mainloop.launch_kernel`'s `min_blocks_per_sm`; row 14169). Each launch
        steps on its own: one already at one program leaves the others' rungs to them."""
        launches = (*self.launches(ba, joined, target, backward=True),
                    *self.launches(ba, joined.forward or joined, target, backward=False))
        owned = _owners(spilled, launches)
        planned: dict[str, int] = {}
        for launch in launches:
            if launch.name in owned:
                planned[launch.name] = min(planned.get(launch.name, launch.resident), launch.resident)
        stepping = {name: programs for name, programs in planned.items() if programs > 1}
        if not stepping:
            return None
        residents = joined.residents.fewer(stepping)
        assert residents is not None, "every launch stepping plans more than one program"
        moving = {launch.name for launch in self._moving(ba, joined, spilled, target)} & stepping.keys()
        return _limited(joined, producers=joined.producers.without(moving), residents=residents,
                        keys=joined.keys)

    def _narrowed(self, ba: tokamax.BoundArguments, joined: mainloop.Tiles, spilled: frozenset[str],
                  target: targets.GpuTarget) -> mainloop.Tiles | None:
        """`joined` with each of its `spilled` launches that walks a narrowable block (`Launch.block`, each
        kernel's own launch, `_owners`) past the narrowest a staged operand block takes
        (`Family.narrowest_columns`) at half the block it walks now (`mainloop.Keys.halved`), their producers
        and residents as they are; None where none can narrow further: a family whose products read operands
        from registers moves none, so no producer or residency rung answers a spill there (rows 13064, 14261,
        14264)."""
        family = bundle(target, _dtype(ba))
        assert family is not None
        launches = self.launches(ba, joined, target, backward=True)
        owned = _owners(spilled, launches)
        narrowest = family.narrowest_columns(jnp.bfloat16)
        blocks = {launch.name: launch.block for launch in launches
                  if launch.name in owned and launch.block is not None}
        keys = joined.keys.halved(blocks, narrowest)
        if keys is None:
            return None
        # Its narrowed blocks alone: every other cap, its forward's tiles too, as `joined` has them.
        return dataclasses.replace(joined, keys=keys)

    def _raised(self, ba: tokamax.BoundArguments, joined: mainloop.Tiles, spilled: frozenset[str],
                target: targets.GpuTarget) -> resources.Producers | None:
        """`joined`'s producers with those of its `spilled` launches (each kernel's own, `_owners`) at the
        next rung of their ladders (`resources.Producers.stepped`): the top, the program's entry share at its
        planned residency, which bounds a producer (past it the roles' moves invert and the assembler rejects
        the kernel), then a setmaxnreg step lower; each a launch whose program moves registers from its
        producer (`resources.moves_registers`, as its schedule does). None where none does or one is at its
        ladder's foot, where `_stepped` asks a program fewer or a narrower key block next, the tiles refused
        where neither answers (`_exhausted`). A rung moves registers within a program's
        pool, which its launch plans at the least (`mainloop.launch_kernel`): whether its roles hold is the
        assembler's, a compile that spills them refusing it."""
        family = bundle(target, _dtype(ba))
        assert family is not None
        moving = self._moving(ba, joined, spilled, target)
        tops = {launch.name: resources.entry_registers(
            (launch.family or family).warpgroups(launch.consumers), launch.resident) for launch in moving}
        return joined.producers.stepped(tops, _stated_caps(moving, family)) if moving else None

    def _moving(self, ba: tokamax.BoundArguments, joined: mainloop.Tiles, spilled: frozenset[str],
                target: targets.GpuTarget) -> list[mainloop.Launch]:
        """Every instance of `joined`'s `spilled` launches (each kernel's own, `_owners`: a name the training
        call's backward and the forward alone can each plan at their own tiles) whose program moves registers
        from its producer (`resources.moves_registers`), each judged at its own schedule and residency."""
        family = bundle(target, _dtype(ba))
        assert family is not None
        launches = (*self.launches(ba, joined, target, backward=True),
                    *self.launches(ba, joined.forward or joined, target, backward=False))
        owned = _owners(spilled, launches)
        return [launch for launch in launches if launch.name in owned
                and resources.moves_registers(launch.registers, (launch.family or family).warpgroups(
                    launch.consumers), launch.consumers, launch.resident)]

    def _derive(self, ba: tokamax.BoundArguments, target: targets.GpuTarget, chunk: int, *,
                training: bool, refused: Set[mainloop.Tiles] = frozenset()) -> mainloop.Tiles | None:
        """`derived`'s rules at `chunk`, the fast backward's with them where `training`, past the tiles a
        compile `refused` (`_staged`)."""
        family = bundle(target, _dtype(ba))
        if family is None:
            return None
        blocks = self._blocks(ba, family, training=training)
        # Each rule gives way from the widest block to the next narrower where it does not hold, a block's
        # tiles staged as a rule first reads them: the widest legal, then the widest at which the fast
        # backward holds where it holds at any narrower, then the narrowest still running the states
        # launch in one wave.
        staged = functools.cache(lambda index: self._staged(ba, blocks[index], target, chunk,
                                                            training=training, refused=refused))
        start = next((index for index in range(len(blocks)) if staged(index) is not None), None)
        if start is None:
            return None
        def trains(index: int) -> bool:
            tiles = staged(index)
            return training and tiles is not None and self._backward_holds(ba, tiles, target)

        trained = next((index for index in range(start, len(blocks)) if trains(index)), start)
        chosen = staged(trained)
        assert chosen is not None
        if target.multiprocessors is None:
            return chosen
        def one_wave(tiles: mainloop.Tiles) -> bool:
            return self._one_wave(ba, tiles, target, training=training)

        if not one_wave(chosen):
            held = self.states_held(ba, chosen, target, training=training)
            # The waves its programs take, a part wave counted whole: past one wave ungrouped, each program
            # reads its head's keys apart.
            programs = self._programs(ba, chosen, target, training=training)
            waves = -(-programs // (target.multiprocessors * held))
            walked = self._walked(ba, chosen, target, waves, training=training, refused=refused)
            return self._split(ba, walked, target, training=training, refused=refused)
        # Narrower only while the fast backward holds where it held at the block given way from, and only
        # while the block's states ring holds one stage: of one wave, the widest whose ring holds two.
        held = trains(trained)
        for index in range(trained + 1, len(blocks)):
            if chosen.stages > 1:
                break
            tiles = staged(index)
            if tiles is None or not one_wave(tiles) or (held and not trains(index)):
                break
            chosen = tiles
        return self._split(ba, chosen, target, training=training, refused=refused)

    def _split(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget, *,
               training: bool, refused: Set[mainloop.Tiles] = frozenset()) -> mainloop.Tiles:
        """`tiles`, from either of `_derive`'s branches, with a keys-gated write's key head split across
        programs (`Tiles.split_keys`, `states._split_keys`) at the same value block and walkers, where the
        split's programs are more than the whole head's (a call the split takes) and either still run in one
        wave or run on a family whose consumers hide their latency by resident warps (mma.sync, no producer:
        `resources.hidden`), and no compile `refused` the split (each `_chunked` round's, which then takes
        the unsplit tiles its derivation allowed rather than offering the split again, row 15746); `tiles`
        else. Past one wave on a family with a producer, the unsplit walk holds its loads in flight across its
        whole head (row 15695). A forward alone on a family of resident warps takes no split: an A100's
        Nemotron-H SSD forwards ran their states launch slower split, at 128 tokens 30B's 176 us against
        150 unsplit, 4B's 318 against 307 (M-JS-353)."""
        split = dataclasses.replace(tiles, split_keys=True)
        more = (self._programs(ba, split, target, training=training)
                > self._programs(ba, tiles, target, training=training))
        family = bundle(target, _dtype(ba))
        resident = family is not None and family.warpgroups(1) == 1
        if not more or split in refused or (resident and not training):
            return tiles
        return split if resident or self._one_wave(ba, split, target, training=training) else tiles

    def _programs(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles,
                  target: targets.GpuTarget, *, training: bool = True) -> int:
        """The walk's value blocks at `tiles`, its launch's grid as planned (`_states`): a block of each laid
        sequence and head, `tiles.walkers` of them a program, a forward's values padded as it pads them;
        a forked call's sequences its rows, each walking its documents in turn (`forked_table`)."""
        return self._states(ba, tiles, target, training=training).programs * tiles.walkers

    def _one_wave(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles,
                  target: targets.GpuTarget, *, training: bool = False) -> bool:
        """Whether the walk's programs at `tiles` run in one wave of `target`'s multiprocessors, as many a
        multiprocessor as it holds (`states_held`)."""
        assert target.multiprocessors is not None, "a wave counts the device's multiprocessors"
        held = target.multiprocessors * self.states_held(ba, tiles, target, training=training)
        return self._programs(ba, tiles, target, training=training) <= held

    def _walked(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget,
                waves: int, *, training: bool = True, refused: Set[mainloop.Tiles] = frozenset()
                ) -> mainloop.Tiles:
        """`tiles` with the value blocks of one sequence and head a walk program takes (`Tiles.walkers`),
        one a consumer role beside one producer, where its states launch's programs fill `waves` waves of
        the device's: the most roles the family's program takes (`Family.consumers`) that divide the head's
        value blocks, no more than its waves (a grouped grid runs in their time, its roles reading their
        head's keys once), whose launches hold their registers at that many roles' budget
        (`Family.registers`) and their shared memory, at its stage rule (`_staged`); one role else. A walk's
        chain waits a chunk on its products, so a states launch whose programs fill few waves runs at its
        chains' latency: roles splitting a head's value blocks fill more of the device at once, within the
        registers both the states and the reverse launch need, and read the head's keys once for all."""
        family = bundle(target, _dtype(ba))
        assert family is not None
        _, columns, _ = _widths(ba, family, training=training)
        blocks = columns // tiles.block_v
        for walkers in range(min(walk_roles(family), waves), 1, -1):
            if blocks % walkers:
                continue
            grouped = self._staged(ba, tiles.block_v, target, tiles.chunk, walkers=walkers,
                                   wide=tiles.block_o or tiles.block_v, training=training, refused=refused)
            if grouped is not None and (not training or self._backward_holds(ba, grouped, target)
                                        == self._backward_holds(ba, tiles, target)):
                return grouped
        return tiles

    def trains(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        """Whether the call's gradient runs on `target`: its fast backward takes its form (`trained_form`:
        the delta rule with a decay a head or a key dimension, a bf16 call without it and a decay a head or
        none, its output's gradient bf16 where it is not rounded, either in fp32 under the fast forms, no
        gated norm in its output launch) and its launches hold at the call's derived tiles
        (`_backward_holds`), the rule's gradient (`mosaic_rule`) refusing every other call."""
        if generation.backend() == "cpu" and bundle(target) is None:
            target = self.launch_target()
        if not _trains_form(ba):
            return False
        fits = self.fits(ba, target)
        return bool(fits) and self._backward_holds(ba, fits[0], target)

    def _backward_holds(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles,
                        target: targets.GpuTarget) -> bool:
        """Whether the launches the call's fast backward runs, its own and the forward it takes, hold at
        `tiles` (`holds`; a call taking none, `launches`', holds its forward's)."""
        both = self.launches(ba, tiles, target, backward=True)
        family = bundle(target, _dtype(ba))
        assert family is not None
        return holds(both, family, targets.shared_budget(target))

    def states_held(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget,
                    *, training: bool = False) -> int:
        """The programs of the walk at `tiles` a multiprocessor of `target` holds at once (`resources.plan`,
        as its persistent launches'), a training call's where `training` (`_states`)."""
        return self._states(ba, tiles, target, training=training).resident

    def _states(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget, *,
                training: bool = False) -> mainloop.Launch:
        """The forward's walk over each sequence's chunks, its states launch: a forward without a gradient's,
        or where `training` the forward its fast backward takes (`chunk_forward.kept_forward`)."""
        return _states_launch(self.launches(ba, tiles, target, backward=False, training_forward=training))

    def _blocks(self, ba: tokamax.BoundArguments, family: mosaic.Family, *, training: bool = True
                ) -> list[int]:
        """The value blocks a call takes on `family`'s bundle, widest first (`derived`'s first rule before
        legality): those dividing its padded values (a forward's as it pads them, `_widths`) in steps of the
        narrowest a staged operand block takes (`Family.narrowest_columns`, at the 16-bit operands its
        products take)."""
        _, columns, _ = _widths(ba, family, training=training)
        unit = family.narrowest_columns(jnp.bfloat16)
        return [block for block in range(columns - columns % unit, 0, -unit) if columns % block == 0]

    def _staged(self, ba: tokamax.BoundArguments, block: int, target: targets.GpuTarget, chunk: int, *,
                walkers: int = 1, wide: int | None = None, training: bool = False,
                refused: Set[mainloop.Tiles] = frozenset()) -> mainloop.Tiles | None:
        """`block`'s tiles at `chunk` and `walkers` walk roles (`Tiles.walkers`) with the output block legal
        beside it whose output launch hides any latency, the widest where none does (`Tiles.block_o`,
        `_output_hides`; `wide` where given), at the ring of the states launch's steps,
        within the GPU's block (`targets.shared_budget`) over a step's bytes, whose plan hides the most
        latency, its programs a multiprocessor running at once (`_running`) and its depth one choice
        (`resources.hidden`), of those running in the fewest waves where every ring runs past one (`_waves`),
        past the tiles a compile `refused` (`_chunked`'s); None where no output block is legal beside it."""
        family = bundle(target, _dtype(ba))
        assert family is not None
        widths = self._blocks(ba, family, training=training) if wide is None else [wide]
        _, columns, _ = _widths(ba, family, training=training)

        # Widest first: the first legal width whose output launch hides latency, else the first legal, each
        # width's launches planned once, for its fit, its output's latency and its rings alike.
        widest = shallowest = None
        boundary, grouped = _rate_schedule(ba, training)
        # An accurate call's three-part products by order, an accumulator an order (`Tiles.grouped_terms`):
        # six fresh sums a product hold an fp32 output's registers past its cap (row 15347).
        terms = not ba.arguments.get('rounded', False)
        # A fused scores' gradient where its launches hold at some width, else the unfused launches.
        for local_scores in (True, False) if _local_score_head(ba, training) else (False,):
            for width in widths:
                tiles = mainloop.Tiles(block, 1, None if width == block else width, walkers, chunk=chunk,
                                       rate_boundary=boundary, grouped_read=grouped,
                                       local_scores=local_scores, grouped_terms=terms)
                if tiles in refused:
                    continue
                launches = self._product_launches(ba, tiles, target, training=training)
                if not self._product_holds(ba, tiles, target, training=training, launches=launches):
                    continue
                widest = widest or (tiles, launches)
                if _output_hides(launches, target, columns // width):
                    shallowest = (tiles, launches)
                    break
            if widest is not None:
                break
        shallowest = shallowest or widest
        if shallowest is None:
            return None
        tiles, launches = shallowest
        states = _states_launch(launches)
        order = resources.hidden(family, states.consumers)
        # Each deeper ring's launches the shallowest's deepened (`Launch.deepened`, as `_planned` deepens its
        # one trace): planned again, each depth traced the call's layout again, a forked call's table
        # (`forked_table`) among it (row 12086).
        rings = [(tiles, launches)]
        for stages in range(2, min(_states_ring_limit(ba, chunk),
                                   targets.shared_budget(target) // max(states.step_bytes, 1)) + 1):
            deep = dataclasses.replace(tiles, stages=stages)
            deepened = tuple(launch.deepened(stages, target) for launch in launches)
            if deep not in refused and self._product_holds(ba, deep, target, training=training,
                                                           launches=deepened):
                rings.append((deep, deepened))
        def hidden(ring) -> tuple:
            deep, deepened = ring
            return order(_running(_states_launch(deepened), target), deep.stages)

        # Where every ring runs past one wave, the fewest waves first (`_waves`), then the most latency
        # hidden: there a part wave runs a whole wave's time, so a ring whose depth costs a program a
        # multiprocessor can cost a wave more. Where a ring runs in one wave, the most latency hidden alone,
        # as an H100's and a B200's one-wave states launches measured fastest (`resources.hidden`).
        waves = {ring[0]: _waves(_states_launch(ring[1]), target) for ring in rings}
        past = min(waves.values()) > 1
        return max(rings, key=lambda ring: ((-waves[ring[0]] if past else 0), *hidden(ring)))[0]

    def neighbours(self, ba: tokamax.BoundArguments, config: mainloop.Tiles) -> list[mainloop.Tiles]:
        """The tiles the opt-in tuner times beside the derived `config` (`variants`; the gate holds at each):
        the next value block either side of it at its stage rule (`_staged`), and its block one stage
        shallower (or two deep where it takes one), their launches' producers raised as the derived config's
        are (`_settled`)."""
        target = self.launch_target()
        family = bundle(target, _dtype(ba))
        assert family is not None
        blocks = self._blocks(ba, family)
        at = blocks.index(config.block_v)
        beside = [self._staged(ba, blocks[index], target, config.chunk) for index in (at - 1, at + 1)
                  if 0 <= index < len(blocks)]
        stages = config.stages - 1 if config.stages > 1 else 2
        if stages <= _states_ring_limit(ba, config.chunk):
            beside.append(dataclasses.replace(config, stages=stages))
        # Each at the derived config's producers and residents, stepped past its own compiles' spills
        # (`_settled`).
        return [self._settled(ba, _limited(tiles, producers=config.producers, residents=config.residents,
                                           keys=config.keys), target)
                for tiles in beside if tiles is not None]

    def staged_bytes(self, ba: tokamax.BoundArguments, config: mainloop.Tiles,
                     target: targets.GpuTarget) -> int:
        # The forwards' launches at their own tiles (`_forwards`): the fast backward's are held where its rule
        # takes them.
        return max(launch.shared for launch in self._forwards(ba, config, target))

    def eligible(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        """Whether the mainloop runs the call on `target`: 16-bit or fp32 operands, a decay a key dimension's
        in a 16-bit call or one under the run's fast forms (`mainloop.per_key_refusal`), a
        16-bit delta rule's solve at fp32's range where its form proves no bound (`ranged`), a bundle for the
        target's family, the tensor rate its cost model reads, and a config whose launches the device holds
        at the call's widths (`fits`: their shared memory and registers; for a training call's launch where a
        device certifies, `holds`, the config its certification takes, none where every config its
        derivation offers spilled, which would raise from inside the call, row 6816). Off a GPU (a CPU's),
        where the rule
        runs its bundle interpreted, the target is the interpreted bundle's generation (`launched`)."""
        if generation.backend() == "cpu" and bundle(target) is None:
            target = self.launch_target()
        arguments = ba.arguments
        dtype = jnp.result_type(*(arguments[name].dtype for name in ("query", "key", "value")))
        if dtype not in (jnp.bfloat16, jnp.float16, jnp.float32):
            return False
        # A decay a head's, a token's or a head's constant (rank 3 or 1), every form; a key dimension's
        # (rank 4) where its refusal passes.
        taken = (arguments["g"].ndim != 4
                 or mainloop.per_key_refusal(dtype, rounded=arguments.get("rounded", False)) is None)
        family = bundle(target, dtype)
        if not (taken and family is not None and target.tensor_rate("16bit") is not None):
            return False
        # A readout apart from a group of tokens' writes (`mainloop.Call.apart`) the template forms where
        # every chunk it derives holds whole groups: its chunks are its role's rows times a power of two
        # (`chunk_of`), so where the group divides the role's rows (a rank of three refused).
        if family.role_rows % max(arguments.get("apart", 0), 1):
            return False
        # A training call's launch, selected as reverse mode runs it (`recurrence_chunk._per_product`), holds
        # where its certification takes a config (`holds`), as the call's own certification then reads it
        # back. A forward alone is certified as its call runs it, not beside a training call's, which a step
        # runs instead. A gradient the fast
        # backward does not take (`trains`) is the route's backward requirement's to refuse
        # (`recurrence_chunk.TEMPLATE_SUPPORTS`): a certification of its pullback raises in the rule's
        # gradient (`mosaic_rule`).
        if report.pulling() and self.trains(ba, target):
            return self.holds(ba)
        return bool(self.fits(ba, target))

    def launch_target(self) -> targets.GpuTarget:
        # Its configs derived for the target it launches for (`launched`), the interpreted one's off a GPU.
        return self.launched()



def _refused_kernels(op, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget
                     ) -> frozenset[str]:
    """The kernels a compile refused at `tiles` on `target` (`report.refused_at`): its training call's and its
    forward alone's, at its own tiles where it has them (`Tiles.forward`)."""
    return report.refused_at(op, ba, tiles, target) | (report.refused_at(op, ba, tiles.forward, target)
                                                       if tiles.forward else frozenset())


def _of(kernel: str, training: bool) -> bool:
    """Whether `kernel` is the product's `training` names (a training call's, else a forward alone's,
    `mainloop.ran_alone`)."""
    return mainloop.ran_alone(kernel) != training


def _owner(kernel: str, names: Iterable[str]) -> str | None:
    """The launch of `names` that ran `kernel`: the longest it starts with, a name another launch's extends
    (`recurrence_intra` beside `recurrence_intra_own`) owning only its own."""
    return next((name for name in sorted(names, key=len, reverse=True) if kernel.startswith(name)), None)


def _base(config: mainloop.Tiles) -> mainloop.Tiles:
    """`config` before any rung of its launches' ladders (`rungs`): no producer raised, no program held
    fewer, no key block narrowed, its forward's neither."""
    return _limited(config, producers=resources.Producers(), residents=resources.Residents(),
                    keys=mainloop.Keys())


def _ungridded(launch: mainloop.Launch) -> mainloop.Launch:
    """`launch` as planned but its grid (`Launch.programs`), which no thread's registers or shared memory
    read: what a compile of its kernel spills at."""
    return dataclasses.replace(launch, programs=0)


def _owners(kernels: Iterable[str], launches: Iterable[mainloop.Launch]) -> frozenset[str]:
    """The launches that ran `kernels`, by name (`_owner`)."""
    names = {launch.name for launch in launches}
    return frozenset(owner for kernel in kernels if (owner := _owner(kernel, names)))


def _stated_caps(launches: Sequence[mainloop.Launch], family: mosaic.Family) -> dict[str, int]:
    """Each of `launches`' names whose every instance's consumers' statement leaves its producer more than the
    least (`resources.stated_producer`), at the fewest its instances leave it, so each holds its consumers'
    statement."""
    caps: dict[str, int | None] = {}
    for launch in launches:
        cap = resources.stated_producer(launch.registers, (launch.family or family).warpgroups(
            launch.consumers), launch.consumers, launch.resident)
        held = caps.get(launch.name, cap)
        caps[launch.name] = None if cap is None or held is None else min(cap, held)
    return {name: cap for name, cap in caps.items() if cap is not None}


def _limited(tiles: mainloop.Tiles, *, producers: resources.Producers, residents: resources.Residents,
             keys: mainloop.Keys) -> mainloop.Tiles:
    """`tiles`, its forward's too, its launches' producers lowered to `producers` and held to `residents`'
    programs a multiprocessor; the training call's walking `keys`' key blocks, a backward's alone (its
    forward's, `Tiles.forward`, as they were: a refusal of a forward alone is read at its own tiles,
    `_refused_kernels`)."""
    def held(each: mainloop.Tiles) -> mainloop.Tiles:
        return dataclasses.replace(each, producers=producers, residents=residents)

    return dataclasses.replace(held(tiles), keys=keys,
                               forward=None if tiles.forward is None else held(tiles.forward))


MOSAIC = Mosaic()
"""The implementation a call runs (`recurrence_chunk.chunk`'s 'mosaic' mainloop, `GATED_DELTA`'s kernel)."""
