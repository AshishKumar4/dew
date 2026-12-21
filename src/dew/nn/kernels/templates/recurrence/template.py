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
from collections.abc import Hashable, Iterable, Iterator, Sequence, Set
from typing import ClassVar, Literal

import jax
import jax.numpy as jnp
import numpy as np
import tokamax
from jax.ad_checkpoint import checkpoint_name

from dew import _cache
from dew._rime import facts as cost
from dew.nn import derivative_kinds, derivatives, norms, programs
from dew.nn.kernels import chunked_launch, generation, targets
from dew.nn.kernels.launches import priced_trace
from dew.nn.kernels.templates import base, bundles, mosaic, refusals, resources, sass
from dew.nn.kernels.templates.recurrence import chunk_forward, mainloop, mainloop_backward
from dew.nn.nested import nested
from dew.nn.residuals import Residual


def _widths(ba: tokamax.BoundArguments, family: mosaic.Family, *, training: bool = True
            ) -> tuple[int, int, jnp.dtype]:
    """The call's keys' and values' widths padded as its launches pad them (`mainloop.padded_widths`), a
    training call's values as its fast backward reads them, and the dtype its tiles hold (the operands',
    fp32 in an fp32 call)."""
    arguments = ba.arguments
    widths = mainloop.padded_widths(family, arguments["key"].shape[-1], arguments["value"].shape[-1],
                                    kept=training, per_key=arguments["g"].ndim == 4)
    return (*widths, _dtype(ba))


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


def longest_chunk(ba: tokamax.BoundArguments, family: mosaic.Family) -> int:
    """The longest chunk a derivation tries (`Mosaic.derived`): the role's rows `R` (`Family.role_rows`)
    doubled while the chunk is shorter than the call's tokens, at most `CHUNK_DOUBLINGS` times (a chunk past
    the call's tokens walks only its padding). Below it each chunk `R` times a power of two whose tiles and
    fast backward hold is priced by its launches (`Mosaic.priced_seconds`), the call's geometry, not a
    model of its work, bounding which enter."""
    rows, tokens = family.role_rows, ba.arguments["query"].shape[1]
    chunk = rows
    while chunk < tokens and chunk < rows * 2 ** CHUNK_DOUBLINGS:
        chunk *= 2
    return chunk


CHUNK_DOUBLINGS = 7
"""The doublings of the role's rows a derivation tries at most (`longest_chunk`): 64 to 8192 tokens at a
role's 64 rows, past any device's shared memory."""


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
            weight=None, decayed: bool = True, unit_write: bool = False,
            descending: bool | None = None) -> tuple[mainloop.Launch, ...]:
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
    a gradient's alone (a training call's norm follows its launches, `trained_form`). Its backward sums its
    keys' scores' gradient as `mosaic_rule`'s does (`descending`, resolved as it is)."""
    descending = mainloop_backward.descending_sums() if descending is None else descending
    # The backward consumes exactly the shapes returned by the training forward. Trace each
    # half once, even when a candidate asks for its forward before testing the backward.
    operands = (q, k, v, g, beta, h0, starts, skip, forked, reads, gate, weight)
    shapes = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), operands)
    training = backward or training_forward
    traced = tiles if target is None else dataclasses.replace(tiles, stages=1, forward=None)
    common: dict = {"tiles": traced, "family": family, "max_segments": max_segments, "delta": delta,
                    "rounded": rounded, "apart": apart, "values_gated": values_gated,
                    "unit_pairs": unit_pairs, "decay_bound": decay_bound, "ranged": ranged,
                    "unit_write": unit_write}

    def forward(q, k, v, g, beta, h0, starts, skip, forked, reads, gate, weight):
        return chunk_forward.kept_forward(q, k, v, g, beta, h0, starts=starts, skip=skip, forked=forked,
                                          reads=reads, gate=gate, weight=weight, normed=normed, wide=wide,
                                          keeps=training, **common)

    def reverse(q, k, v, g, beta, h0, starts, skip, forked, reads, gate, weight, saved):
        out, final, (inverse, kept) = saved
        mainloop_backward.gradients(q, k, v, g, beta, h0, out, final, starts=starts, skip=skip,
                                    forked=forked, reads=reads, inverse=inverse, kept=kept,
                                    decayed=decayed, descending=descending, **common)

    def phase(fn, *args):
        launches: list[mainloop.Launch] = []
        token = mainloop.PLANNED.set(launches)
        try:
            with contextlib.nullcontext() if target is None else generation.assumed(target):
                outputs = jax.eval_shape(fn, *shapes, *args)
        finally:
            mainloop.PLANNED.reset(token)

        @functools.cache
        def at_depth(stages):
            return tuple(launches) if target is None else tuple(
                launch.deepened(stages, target) for launch in launches)

        return outputs, at_depth

    if target is None:
        saved, first = phase(forward)
        issued = first(tiles.stages)
        return issued + phase(reverse, saved)[1](tiles.stages) if backward else issued

    facts = (target.generation, target.device_kind, target.shared_limit, target.multiprocessors)
    key = (shapes, tuple(common.items()), facts, training, wide, normed)
    saved, first = _cache.holding(_PLANS, key, lambda: phase(forward), PLANS_KEPT)
    issued = first(tiles.stages)
    if not backward:
        return issued
    # The forward key determines every saved shape. Decay gradients and sum orders affect the reverse walk
    # alone.
    _, last = _cache.holding(_PLANS, (key, decayed, descending), lambda: phase(reverse, saved), PLANS_KEPT)
    return issued + last(tiles.stages)


def _role_moves(launch: mainloop.Launch, family: mosaic.Family) -> bool:
    """Whether `launch`'s program moves registers from its producer (setmaxnreg) at its own schedule and
    residency, by the bundle it issues by (`Launch.family`, `family` where it names none): the one rule the
    register model and the GEMM's producers read (`resources.role_moves`)."""
    issuing = launch.family or family
    return resources.role_moves(issuing, issuing.warpgroups(launch.consumers), launch.consumers,
                                launch.registers, launch.resident)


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


def backward_holds(q, k, v, g, beta, h0=None, *, family: mosaic.Family, target: targets.GpuTarget,
                   **options) -> bool:
    """Check the fast backward and the training forward together at their shared tile geometry."""
    both = planned(q, k, v, g, beta, h0, family=family, target=target, backward=True, **options)
    return holds(both, family, targets.shared_budget(target))

PLANS_KEPT = 1024
"""The plans `planned` keeps, the least recently read given way first: a Qwen3.5-4B-width step's
compile_ahead planned 425 (row 4260's profile), and every plan kept for the process's life held each
geometry a derivation ever tried (row 4390)."""

_PLANS: collections.OrderedDict = collections.OrderedDict()
"""`planned`'s plans by their call, tiles, bundle and target's facts, the most recently read last: each the
call's launches by the depth they were planned at, its trace's at one stage."""

_SPILLED: collections.OrderedDict = collections.OrderedDict()
"""`Mosaic._spilled`'s launches by what a derivation reads (`refusals.derivation_inputs`), the most recently
made last."""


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
    delta, rounded = arguments.get("delta", True), arguments.get("rounded", False)
    # A decay a key dimension without the delta rule trains as the read erase's (`chunk_forward.erased`).
    erasing = chunk_forward.erased(delta, arguments["key"], arguments["g"], rounded=rounded,
                                   skipped=arguments.get("skip") is not None, apart=arguments.get("apart", 0),
                                   values_gated=arguments.get("values_gated", False),
                                   unit_write=arguments.get("unit_write", False))
    return trained_form(delta or erasing, rounded, _dtype(ba),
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
                forked: chunked_launch.Forked | None = None, reads=None, normed=None, gate=None, weight=None,
                descending: bool | None = None):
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
    route). Its fast backward sums its keys' scores' gradient from the chunk's last where `descending`
    (`mainloop_backward.descending_sums`, its route's; the run's forms as the primal traces where None), never
    the forms its pullback traces under. A `forked` call's documents (`recurrence_chunk.Chunk.loads`), `state`
    its table's given memories `[B, S', HV, Dk, Dv]`, are laid as a packed call's are (`forked_table`), each
    row's walk taking each document's memory up from the table at its first chunk
    (`chunk_forward.ForkedTable`): a forked row costs its packed row at its documents' bound; the entry write
    is differentiated by JAX, the table's memories by the walks. The delta rule's keys erase along `reads`
    `[B, T, H, Dk]` where given (`recurrence.Hooks.erase` 'read', `chunk_forward.forward`'s), which take their
    gradient. A `normed` call's output leaves through its gated norm in the output launch, a forward without a
    gradient's alone (`trained_form`)."""
    from dew.nn.kernels.templates import launch_names

    dtype = jnp.result_type(query, key, value)
    device, interpret = mainloop.issued(dtype)
    issuing = family or device
    descending = mainloop_backward.descending_sums() if descending is None else descending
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
    table = None
    if forked is not None:
        table, starts, firsts, max_segments = forked_table(state, forked, query.shape[1], tiles.chunk)
        state = None
    forms = {"max_segments": max_segments, "delta": delta, "rounded": rounded, "apart": apart,
             "values_gated": values_gated, "unit_pairs": unit_pairs, "decay_bound": decay_bound,
             "unit_write": unit_write, "family": issuing, "ranged": ranged(dtype, delta, bound)}
    run = {"interpret": interpret, "scale": scale, **forms}
    target = Mosaic.launched()
    erasing = chunk_forward.erased(delta, key, g, rounded=rounded, skipped=skip is not None, apart=apart,
                                   values_gated=values_gated, unit_write=unit_write)
    trainable = trained_form(delta or erasing, rounded, dtype, per_key=g.ndim == 4, wide=wide, normed=normed)

    # The launch tracing the forward (`launch_names.launch_digest`), whose name the fast backward's kernels
    # carry too (`launch_names.relaunched`): JAX traces the backward after that launch's scope ended.
    launch = launch_names.launch_digest()

    def execute(operands, *, keeps):
        # A standalone forward may have wider tiles. Training and replay share the same layout.
        sides = dict(zip(_KEYED, operands[6:], strict=True))
        config = tiles if keeps else tiles.forward or tiles
        with launch_names.relaunched(launch):
            return chunk_forward.kept_forward(*operands[:6], **sides, normed=normed, wide=wide,
                                              keeps=keeps, tiles=config, **run)

    def primal(*operands):
        return execute(operands, keeps=False)[:2]

    def forward(*operands):
        # Resource planning belongs to the product which actually runs the reverse walk.
        starts, _, skip, table, reads = operands[6:11]
        if not trainable or not backward_holds(
                *operands[:6], tiles=tiles, target=target, starts=starts, skip=skip, forked=table,
                reads=reads, wide=wide, decayed=decayed, descending=descending, **forms):
            return primal(*operands), (operands, None)
        out, final, (inverse, kept) = execute(operands, keeps=True)
        kept = None if recomputed else checkpoint_name(kept, Residual.DELTA_MEMORY)
        return (out, final), (operands, (checkpoint_name(inverse, Residual.DELTA_INVERSE), kept))

    def backward(saved, grads):
        operands, residuals = saved
        query, key, value, g, beta, state, starts, firsts, skip, table, reads = operands[:11]
        if residuals is None:
            raise _refused_backward(dtype, delta, g)
        inverse, kept = residuals
        with launch_names.relaunched(launch):
            *grads, dh0, dskip, dentries, dreads = mainloop_backward.gradients(
                query, key, value, g, beta, state, *grads, starts=starts, firsts=firsts,
                inverse=inverse, kept=kept, skip=skip, forked=table, reads=reads, decayed=decayed,
                descending=descending, tiles=tiles, **run)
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


def forked_table(given, forked: chunked_launch.Forked, length: int, chunk: int) -> tuple:
    """A forked call (`mosaic_rule`'s) as a packed call of its documents: its table as the walks take it,
    `(given, loads, stores, entries, turning)` on its documents' chunks with its memories fp32
    (`chunk_forward.ForkedTable`, `chunked_launch.ForkedChunks`), its documents' first tokens, their firsts
    and its documents' bound, the packed call's `starts`, `firsts` and `max_segments`."""
    starts = forked.tokens(length)[0] >= 0
    chunks = chunked_launch.ForkedChunks.of(forked, starts, chunk)
    entries = chunks.entries(forked)
    table = chunk_forward.ForkedTable(given.astype(jnp.float32), chunks.loads, chunks.stores,
                                      None if entries is None else entries.astype(jnp.float32), chunks.rows,
                                      forked.held, adds=chunks.added(forked),
                                      turning=chunks.turning(forked))
    return table, starts, forked.firsts, forked.loads.shape[1]


# The table layout depends on chunk length, not the candidate's block size or ring depth.
_layout = nested(forked_table, static_argnums=(2, 3))


def table_shapes(state, forked, length: int, chunk: int):
    return jax.eval_shape(functools.partial(_layout, length=length, chunk=chunk), state, forked)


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
    return -(-states.walked(target.multiprocessors) // (target.multiprocessors * max(states.resident, 1)))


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
    documents' first slots as the batch built them (`firsts`, `dew.layout.Coordinates.firsts`); a forked
    call's documents (`forked`, `chunked_launch.Forked`), its initial memories its table's given ones."""

    name: ClassVar[str] = "mosaic_gpu"
    calibration_family: ClassVar[str | None] = "recurrence"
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
             weight: jax.Array | None = None, descending: bool | None = None, config: mainloop.Tiles,
             return_residuals: bool = False):
        del return_residuals
        return mosaic_rule(query, key, value, g, beta, state, tiles=config, starts=starts, firsts=firsts,
                           max_segments=max_segments, scale=scale, delta=delta, wide=wide, bound=bound,
                           rounded=rounded, apart=apart, values_gated=values_gated, unit_pairs=unit_pairs,
                           decay_bound=decay_bound, skip=skip, recomputed=recomputed, decayed=decayed,
                           unit_write=unit_write, forked=forked, reads=reads, normed=normed, gate=gate,
                           weight=weight, descending=descending), None

    def _priced(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget, *,
                training: bool, quoted: dict[tuple[mainloop.Tiles, bool], float]) -> float:
        """`priced_seconds`, infinite where its emission counts some launch's work in none: last of those
        priced. Once a derivation for each tiles and product (`quoted`): a forward alone's longer chunk is a
        candidate at each training chunk below it, and a forward alone's quote is of the tiles it runs
        (`Tiles.forward`, the training call's where None), whatever joined tiles carry them."""
        tiles = tiles.product(training)
        if (tiles, training) not in quoted:
            seconds = self.priced_seconds(ba, tiles, target, training=training)
            quoted[tiles, training] = math.inf if seconds is None else seconds
        return quoted[tiles, training]

    def priced_seconds(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget, *,
                       training: bool) -> float | None:
        """The call at `tiles` priced on `target`: its forward alone's launches (at `Tiles.forward` where it
        takes its own), or with `training` the forward its fast backward keeps and that backward's, priced
        through `emission.quote_launches` and calibrated via `NativeQuote.calibrated` when Layer 2 GBDT is
        active for the target SKU and recurrence family. None where emission counts a launch's work in
        none."""
        quote = self._quoted(ba, tiles, target, training=training)
        if quote is None:
            return None
        return quote.calibrated(target, self.resolved_calibration_family)

    def _quoted(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget, *,
                training: bool):
        """Canonical `emission.NativeQuote` for `tiles` on `target`; None where emission counts any launch's
        work in none."""
        from dew.nn.kernels.templates import emission, launch_names

        joined = tiles.product(training)
        arrays, fill = programs.holes(dict(ba.arguments), lambda leaf: isinstance(leaf, _ARRAYS))

        def product(*operands):
            given = fill(operands)
            moving = {name: given.pop(name) for name in _TRAINED}

            def forward(inputs):
                return self._fwd(**inputs, **given, config=joined)[0]

            if not training:
                return forward(moving)
            out, pull = jax.vjp(forward, moving)
            return pull(out)

        shapes = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in arrays]
        with generation.assumed(target), launch_names.launching(self, ba, joined):
            traced = priced_trace(product, *shapes)
        if not (counted := emission.launched_kernels(traced.jaxpr)):
            return None
        return emission.quote_launches(counted, target)

    def launch_prices(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget, *,
                      training: bool) -> dict[str, float] | None:
        """`priced_seconds`' each launch's analytical price, by its kernel's name (`kernel_names.kernel_of`:
        a forward alone's apart, `mainloop.named`), a name's launches summed; None where its emission counts
        a launch's work in none."""
        quote = self._quoted(ba, tiles, target, training=training)
        return None if quote is None else quote.by_kernel()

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
        return generation.interpreted_target().replace(multiprocessors=None)

    def launches(self, ba: tokamax.BoundArguments, config: mainloop.Tiles,
                 target: targets.GpuTarget | None, *, backward: bool,
                 training_forward: bool = False) -> tuple[mainloop.Launch, ...]:
        """The launches the call `ba` runs at `config` by `target`'s bundle (`planned`): a forward without a
        gradient's; with `backward`, its fast backward's and the forward it takes where it takes the call's
        form (`mainloop_backward.fast_backward_form`); with `training_forward`, that forward alone, a training
        call's (the forward without a gradient's where the fast backward takes no such form). `target` None:
        the device assumed (`generation.gpu_target`), each launch traced at `config`'s own ring depth rather
        than replayed from one stage (`planned`'s)."""
        arguments = ba.arguments
        dtype = _dtype(ba)
        device = target or generation.gpu_target()
        family = bundle(device, dtype)
        assert family is not None, f"no bundle of the mainloop claims {device.generation}"
        fast = (backward or training_forward) and _trains_form(ba)
        state, starts = arguments.get("state"), arguments.get("starts")
        forked, table, max_segments = arguments.get("forked"), None, arguments.get("max_segments")
        if forked is not None:
            table, starts, _, _ = table_shapes(state, forked, arguments["query"].shape[1], config.chunk)
            state, max_segments = None, forked.loads.shape[1]
        return planned(*(arguments[name] for name in _TRAINED), h0=state, starts=starts, tiles=config,
                       family=family, target=target, max_segments=max_segments, forked=table,
                       training_forward=fast, backward=fast and backward,
                       ranged=ranged(dtype, arguments.get("delta", True), arguments.get("bound")),
                       **{name: arguments[name] for name in (
                           "delta", "rounded", "wide", "skip", "apart", "values_gated", "unit_pairs",
                           "decay_bound", "reads", "normed", "gate", "weight", "decayed", "unit_write",
                           "descending")
                          if name in arguments})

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
        return holds(launches, family, self.program_shared(tiles, target))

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
        what its derivation reads (`refusals.derivation_inputs`: the call's identity, the target and its
        refusals), so a derivation's checks of its tiles read it once a refusal, not planned at each."""
        key = refusals.derivation_inputs(self, ba, target)
        _, _, refused, _ = key

        def made() -> frozenset[tuple[str, frozenset[tuple[bool, mainloop.Launch]]]]:
            # A spent launch's plans are its base tiles' (`_base`), as the derivation asks tiles before any
            # rung or start: tiles planning it alike start the same ladder.
            return frozenset(
                (name, plan) for config, kernels in refused
                if isinstance(config, mainloop.Tiles)
                and (spent := self._spent(ba, config, refusals.names(kernels), target))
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
        refused = [refusals.names(_refusals(self, ba, rung, target))
                   for rung in walk[:walk.index(config) + 1]]
        return frozenset(kernel for kernel in terminal if all(kernel in at for at in refused))

    def _exhausted(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget,
                   *, training: bool) -> bool:
        """Whether a compile refused `tiles` past what its derivation's rungs answer: a kernel spilled
        (`_refusals`), of the product `training` names (`_refused`), that no next rung answers
        (`_stepped`: a producer raised, a program fewer, a key block narrowed). Read apart from the ladder,
        a launch that moves no registers, with no producer to raise, was exhausted at its first refusal
        before its program fewer was asked, and its derivation took the next ring depth, planning the launch
        alike, down to no tiles (row 14169)."""
        spilled = frozenset(kernel for kernel in refusals.names(_refusals(self, ba, tiles, target))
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
        - chunk, of each from a role's rows up to the longest the call's tokens take (`longest_chunk`) at
          which the rules below find tiles and the fast backward holds, the one whose launches price least
          (`priced_seconds`: the training call's, else the forward alone's), the role's rows where the
          device's multiprocessors are unknown (`Tiles.chunk`);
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
          the training call's at its own states ring (`_ringed`); at a longer chunk of its own where its
          launches there price less (`_chunked`);
        - issuers: the walks' (`Issuers.walks`) a candidate's each, every rule above taking its launches on
          it from the first tiles it plans (`_fitting`), the call's bundle's and each of the device's other
          issuers' whose operands' parts match (`_issuers`); each product on the candidate whose launches for
          it price least (`priced_seconds`, as chunks are chosen): the training call's of those whose fast
          backward holds, the forward alone's (`Tiles.forward`) of every candidate's at the training call's
          chunk or past it (a forked call's at it, `_derived_on`); then each other launch on the other issuer
          where it prices less there (`_issued`). A walk's ring and roles are its issuer's: staged on
          tcgen05's plan (256
          threads, 119,948 bytes two deep, one program a multiprocessor) and run on mma.sync (128 threads,
          114,816 bytes, two), a B200's packed 32k-token Qwen3-Next layer trained 2.2-2.9% slower over 1, 8
          and 64 documents than on mma.sync's own derivation, one role two deep, Kimi delta attention 1.2-1.8%
          over 1 and 8 (REC-walkers-ab2-b200).
        None where no block is legal: the launch refuses the call.

        A compile that refused the joined tiles (`_refusals`: kernels of the launch spilled) refuses
        the tiles each spilling kernel's product ran at, the training call's or the forward alone's
        (`Tiles.forward`), and that product's rules take the next they give: its ring a stage shallower, else
        the next narrower value block, as a refusal of a product's own tiles steps it (`legal`)."""
        family = bundle(target, _dtype(ba))
        if family is None:
            return None
        quoted: dict[tuple[mainloop.Tiles, bool], float] = {}
        candidates = [found for walks in (None, *self._issuers(ba, target))
                      if (found := self._derived_on(ba, target, mainloop.Issuers(walks=walks), quoted))]
        if len(candidates) < 2:
            return self._issued(ba, candidates[0], target) if candidates else None

        def priced(tiles: mainloop.Tiles, *, training: bool) -> float:
            return self._priced(ba, tiles, target, training=training, quoted=quoted)

        # Each product on its own candidate: the training call on the least priced whose fast backward holds,
        # as each candidate's chunks are held (`_derived_on`), and the forward alone on the least priced of
        # every candidate's (`Tiles.product`), its chunk the training call's or past it, a forked call's the
        # training call's, whose table lays its documents at it. Training on one candidate's walks priced a
        # B200's packed 32k-token Nemotron-H 4B layer 7.68 ms on mma.sync against 8.22 on tcgen05, its
        # forward alone 2.51 against 1.54.
        held = [tiles for tiles in candidates if _trains_form(ba) and self._backward_holds(ba, tiles, target)]
        if not held:
            return self._issued(ba, min(candidates, key=lambda tiles: priced(tiles, training=False)), target)
        trained = min(held, key=lambda tiles: priced(tiles, training=True))
        forked = ba.arguments.get("forked") is not None
        alone = [tiles.product(training=False) for tiles in candidates]
        forward = min((tiles for tiles in alone if tiles.chunk == trained.chunk
                       or (tiles.chunk > trained.chunk and not forked)),
                      key=lambda tiles: priced(tiles, training=False))
        if forward == trained.product(training=False):
            return self._issued(ba, trained, target)
        joined = self._settled(ba, dataclasses.replace(trained, forward=forward), target)
        # A compile that refused a kernel of the joined tiles keeps the training call's own forward alone.
        return self._issued(ba, trained if _refused_kernels(self, ba, joined, target) else joined, target)

    def _derived_on(self, ba: tokamax.BoundArguments, target: targets.GpuTarget, issuers: mainloop.Issuers,
                    quoted: dict[tuple[mainloop.Tiles, bool], float]) -> mainloop.Tiles | None:
        """`derived`'s rules with the walks on `issuers` (`Issuers.walks`, the call's bundle where None): its
        tiles at the chunk whose launches price least, before the other launches' issuers (`_issued`)."""
        family = bundle(target, _dtype(ba))
        assert family is not None
        # The role's rows where the device states no multiprocessors to price launches at (an interpreter's
        # with no device assumed, its programs run one after another).
        longest = longest_chunk(ba, family) if target.multiprocessors is not None else family.role_rows
        # A forward alone's own chunks past the training call's, but a forked call's, whose table lays its
        # documents at the training call's.
        alone = longest if ba.arguments.get("forked") is None else family.role_rows
        # Each legal chunk from a role's rows up (its tiles hold and its fast backward holds at them), the
        # least priced by its launches (`priced_seconds`); none past the first whose resources hold neither,
        # a longer chunk staging more. Priced as the call runs: its training call where the fast backward
        # takes its form, else its forward alone, whose gradient another kernel trains (`trains`: an fp16
        # SSD's, the port's) or which runs none (a gated norm in its output launch).
        held, chunk, shortest = [], family.role_rows, None
        # A longer forward can serve several training chunks. Each product asks the same resource
        # question at each length until a compiler refusal changes its set of available tiles.
        derive = functools.cache(functools.partial(self._derive, ba, target, issuers=issuers))
        refused = refusals.refusals_at(self, ba, target)

        @functools.cache
        def exhausted(size, *, training):
            # A spent ladder can exclude every schedule at this length without excluding the next.
            # Only a failure to fit even the shallowest ring bounds what a longer chunk can stage.
            if not refused:
                return derive(size, training=training, refused=frozenset()) is None
            return not any(next(self._fitting(ba, block, target, size, training=training, issuers=issuers),
                                None)
                           for block in self._blocks(ba, family, training=training))

        while chunk <= longest:
            tiles = self._chunked(ba, target, chunk, max(alone, chunk), quoted, derive, exhausted)
            shortest = tiles if chunk == family.role_rows else shortest
            if tiles is not None and self._backward_holds(ba, tiles, target):
                held.append(tiles)
            elif (tiles is not None and not refused) or exhausted(chunk, training=True):
                break
            chunk *= 2
        if len(held) < 2:
            return held[0] if held else shortest
        training = _trains_form(ba)
        return min(held, key=lambda tiles: self._priced(ba, tiles, target, training=training, quoted=quoted))

    def _chunked(self, ba: tokamax.BoundArguments, target: targets.GpuTarget, chunk: int, alone_chunk: int,
                 quoted: dict[tuple[mainloop.Tiles, bool], float], derive, exhausted
                 ) -> mainloop.Tiles | None:
        """`derived`'s tiles at `chunk`, a forward alone's the least priced (`priced_seconds`) of those it
        runs at `chunk` and its own at each doubling of `chunk` up to `alone_chunk` where tiles there hold
        (the longest where the device's multiprocessors are unknown), past each product's tiles a compile
        refused, its launches' producers raised where a compile found them spilling (`_raised`)."""
        refused: dict[bool, set[mainloop.Tiles]] = {True: set(), False: set()}
        family = bundle(target, _dtype(ba))
        # A forward alone may pad its values narrower than a training call does (`_widths`): its own tiles.
        narrower = family is not None and _widths(ba, family, training=False)[1] < _widths(ba, family)[1]
        while True:
            trained = derive(chunk, training=True, refused=frozenset(refused[True]))
            if trained is None:
                return None
            # The forward alone must not be displaced when only the training product stepped due to a
            # training-only refusal (`refused[True]` or process/scoped `refusals_at`): derive its
            # baseline against unrefused `base_trained` unless that baseline itself was refused for
            # forward alone.
            has_refusal = bool(refused[True]) or bool(refusals.refusals_at(self, ba, target))
            base_trained = (
                derive(chunk, training=True, refused=frozenset(), honour_refusals=False)
                if has_refusal else trained
            )
            forward_ref = (
                base_trained
                if (
                    base_trained is not None
                    and base_trained not in refused[False]
                    and not self._refused(ba, base_trained, target, training=False)
                )
                else trained
            )
            # The training call's tiles serve a forward alone only where no compile refused them for it.
            serves = (forward_ref not in refused[False]
                      and self._product_holds(ba, forward_ref, target, training=False))
            # The forward alone runs at `chunk` on its own tiles, else on the training call's block where they
            # serve it: where none of its own hold, or where its own run the states launch past one wave and
            # the training call's run theirs in one (or both past it), at its own states ring (`_ringed`).
            unavailable = frozenset(refused[False])
            here = derive(chunk, training=False, refused=unavailable)
            if here is None or (target.multiprocessors is not None and not narrower and serves and (
                    not self._one_wave(ba, here, target)
                    or self._one_wave(ba, forward_ref, target, training=True))):
                here = self._ringed(ba, forward_ref, target, unavailable) if serves else None
            # Its own longer chunks up to the first whose resources hold none (a longer one stages more).
            longer, size = [], 2 * chunk
            while size <= alone_chunk:
                found = derive(size, training=False, refused=unavailable)
                if found is not None:
                    longer.append(found)
                elif exhausted(size, training=False):
                    break
                size *= 2
            # Each priced as it runs, the forward at `chunk` on the tiles the call runs it on there, so the
            # price's choice is what runs and its count what the call's trace reads.
            forward = here
            if longer and target.multiprocessors is None:
                forward = longer[-1]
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
            spilled = refusals.names(_refusals(self, ba, joined, target))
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

    def _issuers(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> tuple[str, ...]:
        """The device's issuers past the call's bundle's (`bundles.groups`) a launch of the call may take
        instead (`_issued`, `derived`'s walks): each group's first bundle copying operands as the call's does
        and in the same parts under either forms; none where the device states no multiprocessors to price
        launches at."""
        family, dtype = bundle(target, _dtype(ba)), _dtype(ba)
        if family is None or target.multiprocessors is None:
            return ()
        groups = bundles.groups(target.generation, mainloop.bundle_dtype(dtype), scoped=True)[1:]
        return tuple(group[0].name for group in groups
                     if group[0].copies_in_pieces == family.copies_in_pieces
                     and all(mainloop._parts(dtype, group[0], fast) == mainloop._parts(dtype, family, fast)
                             for fast in (False, True)))

    def _issued(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget
                ) -> mainloop.Tiles:
        """`tiles` with each launch but the walks (theirs their candidate's, `derived`) taking its bundle from
        its tiles (`mainloop.issuing`) on the device's other issuers' first bundle (`_issuers`) where its
        launch prices less there (`launch_prices`), each product's at its own tiles
        (`Tiles.product`): where the operands' parts are the same on both (an fp32 call's TF32 on mma.sync one
        part, two or three on a warpgroup MMA), the product holds the call's resources at its own tiles and
        at the trial (a training call's backward among them), the product's whole price falls (a launch's
        issuer can move another's: the query and key gradients' split decides whether the score gradient
        launches apart) and no compile refused the result. A persistent warpgroup-MMA launch waiting on its
        products' latency a chunk at a time runs where mma.sync's launch of its own programs computes through
        it: on an H100 the Qwen3-Next GDN's query and key gradients ran 801 us on warpgroup MMA, 651 on
        mma.sync, and its solve 241 against 158 (REC-states-ab3-h100-e81d55e9); on a B200 its reverse walk
        751 on tcgen05, 469 on mma.sync, and its states walk 396 against 270
        (REC-states-ab3-b200-162e05ab)."""
        others = self._issuers(ba, target)
        if not others:
            return tiles

        def held(at: mainloop.Tiles, training: bool) -> bool:
            # The product's own tiles (a forward alone's `Tiles.forward`), a training call's backward with
            # them: an issuer can lift a gradient launch past a thread's registers the forward never meets.
            return (self._product_holds(ba, at.product(training), target, training=training)
                    and (not training or self._backward_holds(ba, at.product(training), target)))

        def quoted(at: mainloop.Tiles, training: bool):
            return self._quoted(ba, at, target, training=training) if held(at, training) else None

        family = self.resolved_calibration_family
        joined = tiles
        for training in (True, False) if _trains_form(ba) else (False,):
            if (own_quote := quoted(tiles, training)) is None:
                continue
            own = own_quote.by_kernel()
            cheaper: dict[str, tuple[float, str]] = {}
            for other in others:
                # Its walks on the issuer their candidate staged them on (`Issuers.walks`, `derived`).
                trial = _issuing(tiles, mainloop.Issuers(every=other), training=training)
                if (trial_quote := quoted(trial, training)) is None:
                    continue
                for name, seconds in trial_quote.by_kernel().items():
                    if seconds < min(own.get(name, 0.0), cheaper.get(name, (math.inf,))[0]):
                        cheaper[name] = seconds, other
            if not cheaper:
                continue
            chosen = _issuing(joined, mainloop.Issuers(tuple(sorted(
                (name, issuer) for name, (_, issuer) in cheaper.items()))), training=training)
            if (chosen_quote := quoted(chosen, training)) is not None and (
                chosen_quote.calibrated(target, family) < own_quote.calibrated(target, family)
            ):
                joined = chosen
        return tiles if joined is tiles or _refused_kernels(self, ba, joined, target) else joined

    def _ringed(self, ba: tokamax.BoundArguments, trained: mainloop.Tiles, target: targets.GpuTarget,
                refused: Set[mainloop.Tiles]) -> mainloop.Tiles:
        """The training call's tiles `trained` as a forward alone runs them: at its own states launch's ring
        where its stage rule (`_staged`, a forward alone's) takes another depth at their block, chunk and
        walk roles and that ring holds it, else as they are. A forward alone's states launch is a launch of
        its own, its programs and a step's bytes its own, so the depth the training call's rule took for its
        states launch can cost the forward's a wave: the 4B SSD's forward ran its 960 programs at the
        training call's four stages three a multiprocessor, three waves, on an H100, 157 us, where two stages
        held four, two waves, 138 us (REC-states-ab3-h100-e81d55e9); on a B200 its 576 one a multiprocessor,
        four waves, where three stages hold two, two waves."""
        staged = self._staged(ba, trained.block_v, target, trained.chunk, walkers=trained.walkers,
                              wide=trained.block_o or trained.block_v, refused=refused,
                              issuers=trained.issuers)
        if staged is None or staged.stages == trained.stages:
            return trained
        ringed = dataclasses.replace(trained, stages=staged.stages)
        held = ringed not in refused and self._product_holds(ba, ringed, target, training=False)
        return ringed if held else trained

    def _settled(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget
                 ) -> mainloop.Tiles:
        """`tiles` with their spilling launches' producers stepped along their ladders for as long as a
        compile refused them (`_refusals`: a training call's at its tiles, a forward alone's at its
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
                   and tiles.producers.of(launch.name) is None and _role_moves(launch, family)]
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
        """Whether `joined`'s `spilled` kernels each spilled in its consumers' code alone (the roles of
        `_product_refusals`, the training call's and its forward alone's) with its launch's producer at its
        consumers' statement's share, or at its least where it states none (`_stated_caps`): every rung its
        ladder has left raises the producer, giving the consumers less, which a program fewer gives more (row
        6744)."""
        roles = {kernel: roles for kernel, roles in _product_refusals(self, ba, joined, target)
                 if roles is not None}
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
        producer (`_role_moves`, as its schedule does). None where none does or one is at its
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
        from its producer (`_role_moves`)."""
        family = bundle(target, _dtype(ba))
        assert family is not None
        launches = (*self.launches(ba, joined, target, backward=True),
                    *self.launches(ba, joined.forward or joined, target, backward=False))
        owned = _owners(spilled, launches)
        return [launch for launch in launches if launch.name in owned and _role_moves(launch, family)]

    def _derive(self, ba: tokamax.BoundArguments, target: targets.GpuTarget, chunk: int, *,
                training: bool, refused: Set[mainloop.Tiles] = frozenset(),
                issuers: mainloop.Issuers | None = None,
                honour_refusals: bool = True) -> mainloop.Tiles | None:
        """`derived`'s rules at `chunk`, the fast backward's with them where `training`, past the tiles a
        compile `refused` (`_staged`), the walks on `issuers`' (`_derived_on`)."""
        family = bundle(target, _dtype(ba))
        if family is None:
            return None
        blocks = self._blocks(ba, family, training=training)
        # Each rule gives way from the widest block to the next narrower where it does not hold, a block's
        # tiles staged as a rule first reads them: the widest legal, then the widest at which the fast
        # backward holds where it holds at any narrower, then the narrowest still running the states
        # launch in one wave.
        staged = functools.cache(lambda index: self._staged(ba, blocks[index], target, chunk,
                                                            training=training, refused=refused,
                                                            issuers=issuers,
                                                            honour_refusals=honour_refusals))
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
            walked = self._walked(ba, chosen, target, waves, training=training, refused=refused,
                                  honour_refusals=honour_refusals)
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
        the unsplit tiles its derivation allowed). Past one wave on a family with a producer, the
        unsplit walk holds its loads in flight across its whole head. A forward alone's walk splits whatever
        its tiles say (`states._split_keys`): its tiles keep the flag unset, so one plan keys its launches."""
        if not training:
            return tiles
        family = self._states(ba, tiles, target, training=training).family
        resident = family is not None and family.warpgroups(1) == 1
        split = dataclasses.replace(tiles, split_keys=True)
        if split in refused or (self._programs(ba, split, target, training=training)
                                <= self._programs(ba, tiles, target, training=training)):
            return tiles
        return split if resident or self._one_wave(ba, split, target, training=training) else tiles

    def _programs(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles,
                  target: targets.GpuTarget, *, training: bool = True) -> int:
        """The walk's value blocks at `tiles`, its launch's grid as planned (`_states`): a block of each laid
        sequence and head, `tiles.walkers` of them a program, a forward's values padded as it pads them;
        a forked call's sequences its rows, each walking its documents in turn (`forked_table`)."""
        states = self._states(ba, tiles, target, training=training)
        return states.walked(target.multiprocessors) * tiles.walkers

    def _one_wave(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles,
                  target: targets.GpuTarget, *, training: bool = False) -> bool:
        """Whether the walk's programs at `tiles` run in one wave of `target`'s multiprocessors, as many a
        multiprocessor as it holds (`states_held`)."""
        assert target.multiprocessors is not None, "a wave counts the device's multiprocessors"
        held = target.multiprocessors * self.states_held(ba, tiles, target, training=training)
        return self._programs(ba, tiles, target, training=training) <= held

    def _walked(self, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget,
                waves: int, *, training: bool = True, refused: Set[mainloop.Tiles] = frozenset(),
                honour_refusals: bool = True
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
        walking = self._states(ba, tiles, target, training=training).family
        assert family is not None and walking is not None
        _, columns, _ = _widths(ba, family, training=training)
        blocks = columns // tiles.block_v
        for walkers in range(min(walk_roles(walking), waves), 1, -1):
            if blocks % walkers:
                continue
            grouped = self._staged(ba, tiles.block_v, target, tiles.chunk, walkers=walkers,
                                   wide=tiles.block_o or tiles.block_v, training=training, refused=refused,
                                   issuers=tiles.issuers, honour_refusals=honour_refusals)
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

    def _fitting(self, ba: tokamax.BoundArguments, block: int, target: targets.GpuTarget, chunk: int,
                 *, training: bool, walkers: int = 1, wide: int | None = None,
                 issuers: mainloop.Issuers | None = None
                 ) -> Iterator[tuple[mainloop.Tiles, tuple[mainloop.Launch, ...]]]:
        """Shallow rings fitting the device, before any compilation, their launches on `issuers`. Prefer a
        fused score gradient, then wider output blocks within each schedule. Only these resource limits grow
        with the chunk."""
        family = bundle(target, _dtype(ba))
        assert family is not None
        widths = self._blocks(ba, family, training=training) if wide is None else [wide]
        boundary, grouped = _rate_schedule(ba, training)
        # An accurate call's products share an accumulator per order. Six independent sums exceed
        # the register budget of an fp32 output.
        terms = not ba.arguments.get('rounded', False)
        for local_scores in (True, False) if _local_score_head(ba, training) else (False,):
            for width in widths:
                tiles = mainloop.Tiles(block, 1, None if width == block else width, walkers, chunk=chunk,
                                       rate_boundary=boundary, grouped_read=grouped,
                                       local_scores=local_scores, grouped_terms=terms,
                                       issuers=mainloop.Issuers() if issuers is None else issuers)
                launches = self._product_launches(ba, tiles, target, training=training)
                if self._product_fits(ba, tiles, target, training=training, launches=launches):
                    yield tiles, launches

    def _staged(self, ba: tokamax.BoundArguments, block: int, target: targets.GpuTarget, chunk: int, *,
                walkers: int = 1, wide: int | None = None, training: bool = False,
                refused: Set[mainloop.Tiles] = frozenset(), issuers: mainloop.Issuers | None = None,
                honour_refusals: bool = True
                ) -> mainloop.Tiles | None:
        """`block`'s tiles at `chunk` and `walkers` walk roles (`Tiles.walkers`), their launches on `issuers`
        (`derived`'s candidate's walks; the bundle's where None), with the output block legal
        beside it whose output launch hides any latency, the widest where none does (`Tiles.block_o`,
        `_output_hides`; `wide` where given), at the ring of the states launch's steps,
        within the GPU's block (`targets.shared_budget`) over a step's bytes, whose plan hides the most
        latency, its programs a multiprocessor running at once (`_running`) and its depth one choice
        (`resources.hidden`), of those running in the fewest waves where every ring runs past one (`_waves`),
        past the tiles a compile `refused` (`_chunked`'s); None where no output block is legal beside it."""
        family = bundle(target, _dtype(ba))
        assert family is not None
        _, columns, _ = _widths(ba, family, training=training)

        # Widest first: the first legal width whose output launch hides latency, else the first legal, each
        # width's launches planned once, for its fit, its output's latency and its rings alike.
        shallowest = None
        for tiles, launches in self._fitting(ba, block, target, chunk, training=training, walkers=walkers,
                                            wide=wide, issuers=issuers):
            if shallowest is not None and tiles.local_scores != shallowest[0].local_scores:
                break
            if tiles in refused or (honour_refusals and self._refused(ba, tiles, target, training=training)):
                continue
            shallowest = shallowest or (tiles, launches)
            if _output_hides(launches, target, columns // tiles.output_block):
                shallowest = tiles, launches
                break
        if shallowest is None:
            return None
        tiles, launches = shallowest
        states = _states_launch(launches)
        # Ranked as the family the walk issues by hides latency (`Issuers.walks`), the bundle's where none.
        order = resources.hidden(states.family or family, states.consumers)
        # Use the same plan at every depth here and in the wave count and price.
        rings = [(tiles, launches)]
        for stages in range(2, min(_states_ring_limit(ba, chunk),
                                   targets.shared_budget(target) // max(states.step_bytes, 1)) + 1):
            deep = dataclasses.replace(tiles, stages=stages)
            if deep in refused:
                continue
            deepened = self._product_launches(ba, deep, target, training=training)
            holds = (
                self._product_holds(ba, deep, target, training=training, launches=deepened)
                if honour_refusals
                else self._product_fits(ba, deep, target, training=training, launches=deepened)
            )
            if holds:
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
        beside = [self._staged(ba, blocks[index], target, config.chunk, issuers=config.issuers)
                  for index in (at - 1, at + 1) if 0 <= index < len(blocks)]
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
        family = bundle(target, dtype)
        if family is None or not mainloop.multiplies(family, dtype) or target.tensor_rate("16bit") is None:
            return False
        # A decay a head's, a token's or a head's constant (rank 3 or 1), every form; a key dimension's
        # (rank 4) where its refusal passes.
        if arguments["g"].ndim == 4 and mainloop.per_key_refusal(
                dtype, rounded=arguments.get("rounded", False)) is not None:
            return False
        # A readout apart from a group of tokens' writes (`mainloop.Call.apart`) the template forms where
        # every chunk it derives holds whole groups: its chunks are its role's rows times a power of two
        # (`longest_chunk`), so where the group divides the role's rows (a rank of three refused).
        if family.role_rows % max(arguments.get("apart", 0), 1):
            return False
        # A training call's launch, selected as reverse mode runs it (`recurrence_chunk._per_product`), holds
        # where its certification takes a config (`holds`), as the call's own certification then reads it
        # back. A forward alone is certified as its call runs it, not beside a training call's, which a step
        # runs instead. A gradient the fast
        # backward does not take (`trains`) is the route's backward requirement's to refuse
        # (`recurrence_chunk.TEMPLATE_SUPPORTS`): a certification of its pullback raises in the rule's
        # gradient (`mosaic_rule`).
        if refusals.pulling() and self.trains(ba, target):
            # template_bind gives eligibility the local operands before template_rule enters
            # manual_map. Certify on the same manual axes, including a one-device mesh.
            mesh = jax.sharding.get_abstract_mesh()
            manual = mesh.update(axis_types=(jax.sharding.AxisType.Manual,) * len(mesh.axis_names))
            with jax.sharding.use_abstract_mesh(manual):
                return self.holds(ba)
        return bool(self.fits(ba, target))

    def launch_target(self) -> targets.GpuTarget:
        # Its configs derived for the target it launches for (`launched`), the interpreted one's off a GPU.
        return self.launched()



def _refusals(op, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget
              ) -> frozenset[refusals.Refused]:
    """The kernels a compile refused at `tiles` on `target`, with their roles (`refusals.refusals_at`):
    there, or at the same tiles as their derivation issued them (`Mosaic._issued`) where the kernel's own
    launch took the same issuer (`Tiles.at`), the one reading of a refusal in the derivation. A derivation
    steps tiles before it issues them and a compile refuses the tiles issued: read at the issued tiles alone,
    the 27B gated delta net's forward alone's output launch refused on an H100 stepped nothing, and the
    derivation dropped every launch's issuer instead, its training call's among them."""
    plain = _unissued(tiles)
    return frozenset(
        (kernel, roles) for config, kernels in refusals.refusals_at(op, ba, target)
        if isinstance(config, mainloop.Tiles) and _unissued(config) == plain
        for kernel, roles in kernels if config.at((kernel,)).issuers == tiles.at((kernel,)).issuers)


def _unissued(tiles: mainloop.Tiles) -> mainloop.Tiles:
    """`tiles` as their derivation stepped them, before it issued them (`Mosaic._issued`): no launch's issuer
    chosen, its forward's neither."""
    def plain(each: mainloop.Tiles) -> mainloop.Tiles:
        return dataclasses.replace(each, issuers=mainloop.Issuers())

    return dataclasses.replace(plain(tiles), forward=None if tiles.forward is None else plain(tiles.forward))


def _product_refusals(op, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget
                      ) -> frozenset[refusals.Refused]:
    """`_refusals` of `tiles`' training call and of its forward alone, at its own tiles where it has them
    (`Tiles.forward`)."""
    alone = (
        frozenset(
            (kernel, roles)
            for kernel, roles in _refusals(op, ba, tiles.forward, target)
            if _of(kernel, training=False)
        )
        if tiles.forward else frozenset()
    )
    return _refusals(op, ba, tiles, target) | alone


def _refused_kernels(op, ba: tokamax.BoundArguments, tiles: mainloop.Tiles, target: targets.GpuTarget
                     ) -> frozenset[str]:
    """The kernels a compile refused at `tiles` on `target` (`_product_refusals`), by name."""
    return refusals.names(_product_refusals(op, ba, tiles, target))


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
    """`launch` as planned but its grid (`Launch.programs`, a walk's `walk`), which no thread's registers or
    shared memory read: what a compile of its kernel spills at."""
    return dataclasses.replace(launch, programs=0, walk=None)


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


def _issuing(tiles: mainloop.Tiles, issuers: mainloop.Issuers, *, training: bool) -> mainloop.Tiles:
    """`tiles` with `issuers` on the product `training` runs at (`Tiles.product`: a forward alone's own tiles
    where it has them), beside the choices those tiles hold, their walks' issuer theirs where `issuers` names
    none (`Issuers.walks`)."""
    def chosen(each: mainloop.Tiles) -> mainloop.Tiles:
        held = {**dict(each.issuers.chosen), **dict(issuers.chosen)}
        return dataclasses.replace(each, issuers=mainloop.Issuers(
            tuple(sorted(held.items())), issuers.every, issuers.walks or each.issuers.walks))

    if training or tiles.forward is None:
        return chosen(tiles)
    return dataclasses.replace(tiles, forward=chosen(tiles.forward))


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
