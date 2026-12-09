"""The templates' Pallas Mosaic GPU toolkit (design §6), every instruction family's: the launch, warpgroup
roles, barriers, shared-memory staging, operand streams and stores every Mosaic mainloop builds on. The math
is each template's algebra, written once; what an instruction family adds is its issue and its layout facts
alone (`Family`: mosaic_sm90's wgmma; mma.sync's and tcgen05's to come). Each template keeps its own mainloop,
product dependencies and launch DAG; only these primitives are shared.

A launch takes each warpgroup's role (`roles`: a producer issuing the loads beside consumers computing where
the family's roles split the register file, `Family.consumers`), persistent over the multiprocessors, a pair
of them a cluster where they share one operand's blocks (multicast: `ring`'s, `Family.streams`'). The
consumers meet (`meet`) where one consumer's writes to shared memory are the other's operand, and a tile's
rows reach global memory through `store_rows`, whose stores have static extents however many rows a tile holds
(`stores`). What a program asks of a multiprocessor, and the derivation's shared steps, are `resources`'. A
mainloop that drives its own loads (the GEMM's kernel gradient, its stages streaming across tiles) streams
each operand through a `Ring` whose counter runs across tiles."""

import abc
import contextlib
import contextvars
import dataclasses
import functools
import math
import operator
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple, Self

import jax
from jax import lax, numpy as jnp
from jax._src import core as jax_core
from jax._src.pallas import core as pallas_core
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax._src.state import types as state_types
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import fragmented_array as mgpu_fragments, utils as mgpu_utils
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.experimental.xla_metadata import set_xla_metadata
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import arith

from dew import _cache
from dew.algebra import bits
from dew.nn import derivative_kinds, derivatives
from dew.nn.kernels import generation, launches
from dew.nn.kernels.templates import (
    across,
    after_walk,
    bodies,
    emission,
    handoffs,
    inline_forms,
    outputs,
    persistent,
    product,
    report,
    resources,
    swizzling,
)
from dew.nn.kernels.templates.bodies import role_waited
from dew.nn.kernels.templates.cost import Stated
from dew.nn.kernels.templates.product import Support
from dew.nn.kernels.templates.rings import CLUSTER, Ref, besides, drain, loaded_once, produced, released_once
from dew.nn.kernels.templates.stores import Output, column_spans, written
from dew.telemetry.instrumentation import MODEL_FLOPS

Operand = Ref | jax.Array
"""A product's operand: a tile in shared memory (a ref) or in registers (an array)."""


def compiler_params(*, approx_math: bool = False, reduction_scratch: int = 0,
                    resident: int = 1) -> plgpu.CompilerParams:
    """A mainloop's compiler parameters: Mosaic GPU's warpgroup lowering, whose arrays are a warpgroup's, and
    with `approx_math` the hardware's approximate exponential and reciprocal (ex2.approx). A block's
    warpgroups reduce at once, so each takes its own scratch: a consumer's planned reductions its share of the
    kernel's allocations (`Family.column_sums`), the implicit ones its arithmetic forms (a unit row a hook
    slices) an equal share of `reduction_scratch` bytes, which Mosaic GPU splits between the block's
    warpgroups; with none, such a reduction fails to lower rather than share one. `resident`, the programs a
    multiprocessor holds at once, caps each thread's registers so that many fit its register file
    (`min_blocks_per_sm`, nvvm.minctasm); at one, ptxas takes up to 255. The launch tracing it travels as the
    call's metadata (`report.launch_metadata`), beside the kernel's name."""
    return plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=approx_math,
                                reduction_scratch_bytes=reduction_scratch, min_blocks_per_sm=resident,
                                metadata=report.launch_metadata())


def cluster_index(cluster: int) -> jax.Array | int:
    """This program's index among its cluster's `cluster` programs (`CLUSTER`): 0 alone."""
    return lax.axis_index(CLUSTER) if cluster > 1 else 0


def _nothing() -> None:
    """An await with nothing in flight (`Family.loading`'s, where its copies completed at their issue)."""


def fresh_index(name: str, grid_names: tuple[str, ...], cluster: tuple[int, ...] = ()) -> jax.Array:
    """`lax.axis_index(name)` on a Mosaic GPU grid of `grid_names` (three at most, each its own block
    coordinate) clustered by `cluster`, read where it is used (`BlockRead`); the interpreter's
    `lax.axis_index` where the launch is interpreted (`launches.interpreting`). Mosaic GPU pads a grid and
    its cluster to three axes at their front and reverses both (Pallas iterates row-major, CUDA column-major:
    `lower_jaxpr_to_module`), so a grid's last axis is its block's `x`."""
    if launches.interpreting():
        return lax.axis_index(name)
    if len(grid_names) > 3:
        raise ValueError(f"a grid of {len(grid_names)} axes squashes its first into one block coordinate")
    dimension = len(grid_names) - 1 - grid_names.index(name)
    extents = ((1,) * (3 - len(cluster)) + tuple(cluster))[::-1]
    scalar = plgpu.Layout.WG_SPLAT(())
    read = plgpu.inline_mgpu(return_type=plgpu.ShapeDtypeStruct((), jnp.dtype(jnp.int32), layout=scalar))
    return read(BlockRead(dimension, extents[dimension]))()


@dataclasses.dataclass(frozen=True)
class BlockRead:
    """`fresh_index`'s body (`plgpu.inline_mgpu`'s): the program's block coordinate along `dimension`
    (`%ctaid`), moved into a register by an instruction of side effects where it is used, so no read is
    merged with another or moved, divided by the cluster's `extent` along it as Mosaic GPU scales a
    clustered grid; no synchronization (the checker reads its type, tests/ring_protocol.py)."""

    dimension: int
    extent: int

    def __call__(self, ctx):
        del ctx
        i32 = ir.IntegerType.get_signless(32)
        read = mgpu_utils.inline_ptx(f"mov.u32 $0, %ctaid.{'xyz'[self.dimension]};", result_types=i32,
                                     has_side_effects=True)
        if self.extent > 1:
            read = arith.divui(read, arith.constant(i32, self.extent))
        return mgpu_fragments.FragmentedArray.splat(read, (), is_signed=True)


def kernel(entry, *, out_type, grid: tuple, grid_names: tuple, warpgroups: int,
           interpret, family: str, compiled: plgpu.CompilerParams, name: str | None = None,
           scratch: tuple = (), cluster: int = 1, cost: pl.CostEstimate | Stated | None = None,
           model_flops: int | None = None, prefetched: Callable | None = None,
           model: resources.RegisterModel | None = None, roles: bool = False) -> Callable:
    """Build a per-shard launch with the same reporting and interpreter semantics for every family, each call
    checked against the mesh it runs in (`launches.kernel`), compiled with `compiled` (its family's,
    `Transport.compiled_with`, its residency `min_blocks_per_sm`), named as the launch tracing it reports
    `name` with its register `model` where given (`report.named`), a launch lowered once for every call of
    its facts (`tuning.lowered_once`), its `cost` the hardware's work and `model_flops` the model's share of
    it, its L2 `prefetched` views issued before its wait (`dependent`), each role waiting for itself where
    `roles` (`dependent`'s: a producer reading settled operands before its wait). An interpreted launch's
    cost is counted by none (`emission.costed`): the interpreter runs its body on the host, which reads no
    estimate, and every price a derivation reads counts its native launch."""
    clustered = {'cluster': (cluster,), 'cluster_names': (CLUSTER,)} if cluster > 1 else {}
    launched = bodies.dependent(entry, interpret, prefetched=prefetched, roles=roles)
    built = launches.kernel(launched, name=name or family, out_type=outputs.structs(out_type), grid=grid,
                            grid_names=grid_names, num_threads=warpgroups, thread_name="wg",
                            scratch_types=scratch, interpret=bodies.interpreted(interpret),
                            compiler_params=compiled,
                            kernel_name=report.named(name, model=model, carried=bool(compiled.metadata)),
                            cost_estimate=emission.built_with(cost), **clustered)
    return checked(built if interpret else emission.costed(built, cost), name or family,
                   compiled.min_blocks_per_sm, model_flops, moves=model is None or model.moves,
                   out_type=out_type)


def model_declared(model_flops: int | None) -> dict[str, str]:
    """The frontend attribute a launch's call declares `model_flops` in, the model's share of the work its
    cost states (`instrumentation.MODEL_FLOPS`, which Dew's FLOP count reads); none where it states none."""
    return {} if model_flops is None else {MODEL_FLOPS: str(model_flops)}


def checked(built: Callable, kernel: str, resident: int = 1, model_flops: int | None = None, *,
            moves: bool = True, out_type=None) -> Callable:
    """The launch `built` (`launches.kernel`, which holds each call per shard), each call traced at its
    residency (`bodies.RESIDENT`) and moving its roles' registers where it `moves` them (`bodies.MOVES`,
    `resources.RegisterModel.moves`) under the name `kernel`, so a launch built once for every call of its
    facts checks each call's own; refused at its trace where two of the refs it adds into in place share a
    shape and a dtype, which `stacked.zeros` makes one ref (row 3180). Its call declares `model_flops`, the
    model's share of the work its cost states, where given, as its custom call's frontend attribute
    (`instrumentation.MODEL_FLOPS`, which Dew's FLOP count reads), and, where its `out_type` states its
    outputs as its operands' axes (`outputs.Output`), the dimensions each descends from
    (`outputs.OUTPUT_DIMS`), which a compile's live buffers read."""
    declared = model_declared(model_flops)

    def launch(*operands):
        stated = {**declared, **outputs.declared(out_type, operands)}
        with set_xla_metadata(**stated) if stated else contextlib.nullcontext():
            return checked_launch(*operands)

    def checked_launch(*operands):
        # The refs it adds into in place (`jax.new_ref`'s).
        refs = [aval for aval in map(jax.typeof, operands) if isinstance(aval, state_types.AbstractRef)]
        kinds = [(ref.shape, ref.dtype) for ref in refs]
        if len(set(kinds)) < len(kinds):
            raise ValueError(f"{kernel} adds into two refs of one shape and dtype ({kinds}): XLA may take "
                             "their zeros for one value and pass one buffer for both (row 3180); stack them "
                             "into one ref (`stacked.zeros`)")
        token, moving = bodies.RESIDENT.set(resident), bodies.MOVES.set(moves)
        try:
            return built(*operands)
        finally:
            bodies.MOVES.reset(moving)
            bodies.RESIDENT.reset(token)

    return launch


@dataclasses.dataclass(frozen=True)
class Exchange:
    """A shared-memory block each of a program's consumers stages its share of and every consumer then
    reads whole, a step at a time (FlashAttention 3's P and dS between its two MMA warpgroups at width 256),
    at its named barriers (`Family.exchange`'s), each a rendezvous of every consumer in one instruction
    (`barrier.sync`). A step `claim`s the block before it stages its share, past its own products: the
    consumers meet at `read`, each arriving past its last step's reads, so every consumer's reads of the
    last step's block are done. It then `publish`es its share, the consumers meeting at `staged`, and reads
    the whole."""

    staged: Any
    read: Any

    def claim(self) -> None:
        plgpu.barrier_arrive_and_wait(self.read)

    def publish(self) -> None:
        plgpu.barrier_arrive_and_wait(self.staged)


_STAGING: contextvars.ContextVar[bool] = contextvars.ContextVar("staging", default=False)
"""Whether a consumer's staged tiles are stored unpublished (`Family.staged_together`)."""


def issuing() -> None:
    """A product about to read shared memory asynchronously (warpgroup MMA, tcgen05): refused within
    `Family.staged_together`, whose stores its read would take unfenced."""
    if _STAGING.get():
        raise ValueError("a product is issued within `staged_together`, before its staged tiles are "
                         "published")


ROLE: contextvars.ContextVar[int] = contextvars.ContextVar("role", default=0)
"""The consumer role a program's code is built for (`per_role`'s static index, the first where one role
runs): the role's own share of what the program holds a role each (`Issuer.product_scratch`)."""


def per_role(index: int | jax.Array, roles: int, run: Callable[[int, int | jax.Array], None]) -> None:
    """`run(role, index)` for the role `index` names among `roles` (a static one alone), each built at its
    static index (`ROLE`): Mosaic GPU slices swizzled tiles at static columns (a traced one spilled)."""
    def built(role):
        token = ROLE.set(role)
        try:
            run(role, index)
        finally:
            ROLE.reset(token)

    if isinstance(index, int):
        built(index)
        return
    for role in range(roles):
        pl.when(index == role)(functools.partial(built, role))


ACCUMULATOR_COLUMNS = 8
"""The columns an MMA accumulator's register fragment holds together (mma.sync's n8, a warpgroup MMA's
8-column tiles): a slice of the accumulator takes whole fragments (`Issuer.sliced_columns`), so an fp32
staged chunk of 4 columns, whole TMA stores, is still none (`gemm.tiling.Tiles.staging_refusal`)."""

HOOK_COLUMNS = 64
"""The columns of a register accumulator an epilogue's hook takes at a time (`Issuer.hook_columns`): whole
tiles of every family's accumulator layout (WGMMA's 8 columns, mma.sync's 8 a warp along them) and a wide
gated product's gate and up runs a pair (`templates.gemm.wide.UNIT`)."""


_COMMITTED = _cache.untraced(contextvars.ContextVar("committed", default=0))
"""The product groups an asynchronous issuer has committed as a program traces (`committed`): a count traces
add to, whose differences across a walk's step are its groups (`commits`), its own value no trace's program
reads (`dew._cache.untraced`)."""

_PREDICATED = _cache.untraced(contextvars.ContextVar("predicated", default=0))
"""How many predicates a run decides products are issued under (`Issuer.issued_when`), one within another."""

_UNSURE = _cache.untraced(contextvars.ContextVar("unsure", default=0))
"""The product groups `_COMMITTED` counts that were committed under a predicate a run decides
(`_PREDICATED`), which a run may commit none of (`sure_commits`)."""

_ONCE_PREDICATED = _cache.untraced(contextvars.ContextVar("once_predicated", default=0))
"""The product groups committed under one predicate alone, none within it (`issued_one_of`'s cases' own)."""

_HERE = _cache.untraced(contextvars.ContextVar[tuple[list, ...]]("here", default=()))
"""The blocks counting the product groups committed in their own trace (`committed_here`), each its trace
and its count so far."""


def refuse_staging(family, chunks: tuple[int, int] | None, outputs: tuple = ()) -> tuple[tuple, ...]:
    """Refuses `chunks` (`Family.output_staging`'s) where `family` stages each output tile whole, and any of
    `outputs` stored packed or written by its own write (`stores.Output`'s divisor, transposed form or write,
    which chunked staging alone takes), or narrowed where the family places none (`stores_narrowed`);
    `outputs` as `(shape, dtype)` pairs, a narrowed one's its stored shape (a `divisor`-th of its columns)."""
    if chunks is not None:
        raise ValueError(f"{family.name} stages each output tile whole, in no chunks: {chunks}")
    plain = tuple(map(Output.of, outputs))
    if any(output.narrowed and not family.stores_narrowed for output in plain):
        raise ValueError(f"{family.name} stores no output narrower than its tile")
    if any((output.divisor > 1 and not output.narrowed) or output.transposed or output.write is not None
           for output in plain):
        raise ValueError(f"{family.name} stages each output tile whole as its issuer writes it, none packed")
    return tuple(((output.shape[0], output.shape[1] // output.divisor), output.dtype) for output in plain)


def then_read(read: Callable, after: Callable | None) -> Callable:
    """`read`, then `after` of its value where given (`Issuer.summed_together`'s `then`)."""
    return read if after is None else lambda: after(read())


def committed() -> None:
    """One product group committed by an asynchronous issuer (a warpgroup MMA, which `Issuer.settled` waits
    on by groups): counted as the program traces, so a walk knows a step's groups (`commits`); a product
    reading shared memory asynchronously, so refused within `Family.staged_together` (`issuing`)."""
    issuing()
    _COMMITTED.set(_COMMITTED.get() + 1)
    if _PREDICATED.get():
        _UNSURE.set(_UNSURE.get() + 1)
    if _PREDICATED.get() == 1:
        _ONCE_PREDICATED.set(_ONCE_PREDICATED.get() + 1)
    here = jax_core.find_top_trace(())
    for block in _HERE.get():
        if block[0] is here and not _PREDICATED.get():
            block[1] += 1


def commits() -> int:
    """The product groups committed so far in this trace (`committed`): a walk's completion tokens, the
    difference across a step its groups."""
    return _COMMITTED.get()


def sure_commits() -> int:
    """The product groups `commits` counts that every run commits, none under a predicate a run decides
    (`predicated`): a wait leaving as many of them in flight as were committed after a group waits on that
    group, whichever predicated ones a run commits too, as groups complete in their order (a wait counting a
    predicated group a run skipped read the group before it unfinished)."""
    return _COMMITTED.get() - _UNSURE.get()


@contextlib.contextmanager
def committed_here() -> Iterator[Callable[[], int]]:
    """Within the block, the product groups committed in its own trace (`committed`), a count read by the
    callable it yields: none in a trace inside it (a branch's or a loop's, which a run may take none or many
    of; a scope's too, which runs once but traces apart) nor under a predicate a run decides
    (`predicated`), so every run of the block commits each it counts. A read of a product leaving that many
    groups in flight waits on the product's own (`Issuer.product_with`), where a declared count a branch
    committed fewer than read the product unfinished (row 10851)."""
    block = [jax_core.find_top_trace(()), 0]
    token = _HERE.set((*_HERE.get(), block))
    try:
        yield lambda: block[1]
    finally:
        _HERE.reset(token)


def predicated(issue: Callable):
    """`issue()`, its groups committed under a predicate a run decides, within any it is issued under
    (`sure_commits`)."""
    token = _PREDICATED.set(_PREDICATED.get() + 1)
    try:
        return issue()
    finally:
        _PREDICATED.reset(token)


def laid(condition, like: jax.Array) -> jax.Array:
    """The scalar `condition` laid over `like`, a vector predicate of its shape: Mosaic GPU's warpgroup
    semantics select under no scalar predicate (`jnp.where` passes a scalar condition as it is; the fused
    step's compile, "Implicit broadcast not implemented with warpgroup semantics"), where a scalar added to a
    vector is laid over it."""
    return (jnp.zeros_like(like, jnp.float32) + jnp.asarray(condition, jnp.float32)) != 0.0


@dataclasses.dataclass(frozen=True)
class WarpgroupBarrier:
    """A warpgroup's barrier (`synced`), inlined, collective: every thread of the warpgroup reaches it from
    one program point, so the fork drops a repeat of it (`core._drop_repeated_barriers`); synchronization
    alone, no work a count prices. A type of its own, which a checker reads it by (tests/ring_protocol.py)."""

    def __call__(self, ctx) -> None:
        del ctx
        mgpu_utils.warpgroup_barrier(collective=True)


READ = plgpu.RefType(write=False)
"""An inline body's (`plgpu.inline_mgpu`'s) argument type for a ref it reads alone: the one every launch's
lane-level code takes a launch's input by (its tokens, a gather's or a scatter's table, a merge's partials),
which JAX 0.12.1's kernel effects refuse a body may write unless the launch aliases it, where a `RefType`
states a write by default (`pallas.mpmd`'s check of a written input)."""


def synced(interpret: bool) -> None:
    """The warpgroup's threads past their shared-memory reads and writes before any goes on: a tile one thread
    wrote that another reads, or one written again that another still reads (a walk's scratch tile). Mosaic
    GPU's loads and stores order no other thread's, and `plgpu.commit_smem`'s async-proxy fence exists from
    sm90 on (an A100's LLVM selects no `fence.proxy.async`); interpreted, a load and a store take the whole
    tile at once."""
    if interpret:
        return
    plgpu.inline_mgpu()(WarpgroupBarrier())()


MAGIC_INT, MAGIC_FLOAT = 0x4B400000, 12582912.0
"""An integer below 2**22 in magnitude added to the first in integer arithmetic is the fp32 whose value less
the second it is (2**23 + 2**22's exponent and mantissa: Family.converted's integer codes)."""


def _decoded_codes(loaded: jax.Array, dtype) -> jax.Array:
    """Decode quantized `loaded` codes of `dtype` to fp32: int8 via magic-number bias (avoids sm_90
    sub.bf16x2), FP8 via hardware cvt on sm_89+ or `bits.decoded` on sm_80/sm_86 (rows 8549, 10143)."""
    if jnp.issubdtype(dtype, jnp.integer):
        biased = loaded.astype(jnp.int32) + jnp.int32(MAGIC_INT)
        return lax.bitcast_convert_type(biased, jnp.float32) - jnp.float32(MAGIC_FLOAT)
    if generation.fp8_tensor_cores(generation.gpu_target().generation):
        return loaded.astype(jnp.float32)
    fmt = bits.E4M3 if jnp.dtype(dtype) == jnp.dtype(jnp.float8_e4m3fn) else bits.E5M2
    return bits.decoded(lax.bitcast_convert_type(loaded, jnp.uint8).astype(jnp.uint32), fmt)


def converts(dtype) -> bool:
    """Whether the current device converts quantized `dtype` codes in registers (`Family.converted`): int8
    and FP8 on any GPU, hardware cvt on sm_89+ and `bits.decoded` on sm_80/sm_86 (row 8549)."""
    return (jnp.issubdtype(dtype, jnp.integer)
            or jnp.dtype(dtype) in (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e5m2)))


step_index = derivatives.marked(derivative_kinds.WalkStep(), lambda index: index)
"""A walk step's index through its mark (`derivative_kinds.WalkStep`), the identity inlined as it lowers: the
one marker every kernel's walk takes its steps by (`stepped`; the decode merge's chunks, `merged._chunks`)."""

share_issues = derivatives.marked(derivative_kinds.Issued(), jnp.logical_not)
"""Whether a consumer's share issues its products, of whether it is `idle` (`Issuer.issued_unless`), through
its mark (`derivative_kinds.Issued`), its negation inlined as it lowers: the predicate a count of its
launch's work takes at the steps its launch states issue (`cost.Stated.issued`, row 14227)."""


def stepped(segments) -> tuple:
    """A walk's `segments`, each `(step, lo, hi)`, each step taking its index through a marked call of a walk
    step (`step_index`): the one place a family's walk states its steps, which a count of its work by
    emission reads (`emission`), whatever loop or rotation holds a step."""
    return tuple((functools.partial(_marked_step, step, step_index), lo, hi) for step, lo, hi in segments)


def _marked_step(step: Callable, marked: Callable, index, *rest, **keywords):
    return step(marked(index), *rest, **keywords)


@dataclasses.dataclass(frozen=True)
class Product:
    """A walk step's product declared as data (row 5368), which its family places (`Issuer.scored`,
    `Issuer.accumulating`, `Issuer.issuing`): `left @ right` into the program's accumulator `into`
    (`Family.scoped`'s `products`), its right operand a slot of stream `right` (read transposed where
    `transposed`, the keys of `Q Kᵀ`), its left the program's tile named `left` (the query's stage) or, where
    None, the one the consumer gives it each step (its weights); onto its accumulator across the walk
    (`accumulate`: the weighted values' sums) or fresh each step (the logits); and, `ahead`, issued a step
    before the step that reads it, its operands the program's own (the logits, whose right stream the walk
    then reads a step early, `Slots.following`). A register family issues each where the step reaches it; a
    family whose products a warp issues (`Issuer.places_on_role`, tcgen05's rows) issues them on that warp's
    role, a step ahead of the consumer that reads them (FlashAttention 4's structure)."""
    right: str
    into: str
    left: str | None = None
    transposed: bool = False
    accumulate: bool = False
    ahead: bool = False


def ahead_streams(products: Sequence[Product]) -> tuple[str, ...]:
    """The streams a walk's steps read a step early: each product's right stream it issues ahead."""
    return tuple(dict.fromkeys(product.right for product in products if product.ahead))


def declared_into(products: Sequence[Product], into: str) -> Product | None:
    """The product of `products` into the accumulator `into`, or None."""
    return next((product for product in products if product.into == into), None)


def ahead_stages(products: Sequence[Product]) -> int:
    """The least slots a walk's rings take where it issues `products` (`Family.walk`): the next step's slot
    held beside the step's own, two where it issues any ahead, one otherwise."""
    return 2 if ahead_streams(products) else 1


@dataclasses.dataclass(frozen=True)
class Kept:
    """A walk's sums kept in its issuer's own memory past the walk (`Issuer.accumulated`: tcgen05's rows,
    whose sums stay in tensor memory, their 256 fp32 columns a row past a thread's registers): the
    accumulator `acc` (its issuer's) and, `scaled`, each block of columns as stored, `scale(block)`, a
    function of the block whose rows are the accumulator's, which the family applies where it stores them
    a block of columns at a time (`Family.stored`)."""
    acc: Any
    scale: Callable[[jax.Array], jax.Array] | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.acc.shape)

    def scaled(self, scale: Callable[[jax.Array], jax.Array]) -> "Kept":
        """The sums each block of columns taken by `scale` (a function of the block), as stored."""
        return dataclasses.replace(self, scale=scale)


@dataclasses.dataclass(frozen=True)
class Walk:
    """A program's walk of its tile, its steps storing what it computes (no accumulator past them, and its
    `carry`, from its value here, only between them: a per-key memory's gradients across key blocks): the
    family's loads of its streams' `views` (`viewed`) and its consumer's walk of `step` over its `steps` steps
    (one by default), or of its `segments` `(step, lo, hi)` where given. Where a `prologue` is given, the
    consumer runs it before its walk waits on the streams' first tiles, and each step takes what it returns
    (`loaded`), its own loads in flight beside the streams'. A launch runs it on its roles (`Transport.run`),
    a persistent launch's tile the same plan through `persist`'s walk (`persisted`; row 14188)."""

    views: dict
    step: Callable
    steps: int = 1
    prologue: Callable | None = None
    segments: tuple = ()
    carry: object = ()
    sums: tuple = ()
    """The fp32 accumulators `(rows, columns)` its steps issue their products into (`Issuer.summed`'s `into`),
    held across the steps by the family (`Family.walk`'s `shapes`: tcgen05's tensor memory, wgmma's scoped
    accumulators, mma.sync's carried registers), zero as the walk starts, each step's `accumulators`."""
    read: Callable | None = None
    """Where given, run by the consumer after the last step with the walk's carry and its `sums` as the family
    hands them back (`Issuer.read` takes each one's value): a walk's sums read and stored once."""
    once: dict = dataclasses.field(default_factory=dict)
    """Views of blocks every step reads alike (a tile's operands its key blocks all take), by stream name:
    loaded once, one deep and outside the rings' rotation, awaited before the first step, each step reading
    it among its slots (`rings.Beside`), given back after the last (`Transport.run`'s `once`)."""

    def stepped(self, once: Callable[[], dict] | None = None) -> tuple:
        """Its segments, each step given its prologue's value, the prologue run here (in the consumer), and
        its slots beside the once streams' slots `once()` acquires where given (`rings.Beside`), after the
        prologue's loads start: they wait on none of the streams'."""
        loaded = None if self.prologue is None else self.prologue()
        held = None if once is None else once()
        return tuple((_besides(step if loaded is None else functools.partial(step, loaded=loaded), held),
                      lo, hi) for step, lo, hi in (self.segments or ((self.step, 0, self.steps),)))

    def persisted(self, walk: persistent.PersistentWalk) -> tuple:
        """Walked on a persistent tile (`Transport.persist`'s `walk`, a `persistent.PersistentWalk`), as `run`
        walks it on a launch's roles: its steps or segments, its prologue first, its once streams' slots the
        tile's (`PersistentWalk.once`, acquired after the prologue's loads start), its sums held across the
        steps and read (`read`) once after its last. Its carry and sums. A tile whose roles walk it apart
        (`PersistentWalk.whole`: tcgen05's products and their read) walks no prologue or read, which each role
        would run."""
        if not walk.whole and (self.prologue is not None or self.read is not None):
            raise NotImplementedError("a tile walked apart by two roles takes no prologue or read: each role "
                                      "would run it, one on a carry the other computed")
        carry, sums = walk(self.stepped(walk.once if self.once else None), self.carry, self.sums)
        if self.read is not None:
            self.read(carry, sums)
        return carry, sums


def _besides(step: Callable, once: dict | None) -> Callable:
    """`step` reading its slots beside the `once` streams' (`besides`), as it is where none."""
    if not once:
        return step
    return lambda index, slots, *rest, **given: step(index, besides(slots, once), *rest, **given)


class Issuer[Accumulator](abc.ABC):
    """An instruction family's issuer and accumulator home (design §6): its products (`product` into a fresh
    accumulator, `products`, `register_products` and `issued` in place, `settled`), the accumulator's home and
    its layouts (`layout`, `row`, `column`, which `zeros`, `full`, `iota`, `rows_of`, `columns_of`,
    `column_sums` and `as_row` read), how an operand reaches a product (`held`, `staged`), and the facts its
    instructions decide (row units, fragments, register costs). A `Family` composes it with a `Transport`.
    Generic in the accumulator its products issue into in place (`Accumulator`: a warpgroup accumulator ref,
    or a register array)."""

    name: str
    """The family's name (`bundles.named`), which its refusals state."""

    rows: int

    role_rows: int
    """The rows a consumer role's products cover at least: one warpgroup's (wgmma's one MMA of 64 rows,
    mma.sync's four warps of 16 each)."""

    @property
    def atom_columns(self) -> int:
        """The columns its accumulator layout tiles a value in, which a tile's columns fill whole: mma.sync's
        warps along its columns (`specialized`), none finer elsewhere."""
        return 1

    @property
    def sliced_columns(self) -> int:
        """The columns a slice of its accumulator comes in whole: its register fragments'
        (`ACCUMULATOR_COLUMNS`) and its layout's atoms' (`atom_columns`): a staged chunk's
        (`gemm.tiling.Tiles.staging_refusal`) and a merged partial's span (`across.merge_spans`), which a
        layout casts to no tile otherwise (an 80-column span of mma.sync's 32-column atoms, row 14073)."""
        return math.lcm(ACCUMULATOR_COLUMNS, self.atom_columns)

    @property
    def walked_rows(self) -> int:
        """The rows a walked tile (a forward's keys) comes in whole multiples of: the products' rows, which a
        consumer's weights' product takes as its depth (wgmma's and the chunks' 64, mma.sync's 16); a family
        whose products a role issues takes its weights from tensor memory, a swizzle tile's 64 rows of a
        16-bit stream (`placed.Tcgen05Placed`)."""
        return self.rows

    @property
    def transposed_rows(self) -> int:
        """The rows a step of an operand its products read from registers transposed (a kernel gradient's
        `[rows, depth]` stage) takes at least: a role's (`role_rows`)."""
        return self.role_rows

    def specialized(self, rows: int, columns: int) -> Self:
        """The issuer for a consumer role's `rows` x `columns` share of a tile: itself, unless its layout
        arranges its warps by the share (mma.sync's)."""
        del rows, columns
        return self

    def takes_right(self, rows: int, columns: int) -> bool:
        """Whether its products take a right operand of `rows` (their depth) x `columns` from shared memory:
        any, unless they pad a narrow one in a tile of their own (`Tcgen05ChunksIssuer`)."""
        del rows, columns
        return True

    def relay_shape(self, rows: int, depth: int) -> tuple[int, ...]:
        """The shared-memory tile, `(rows, depth)` of the operand's dtype, staged at `relay_swizzle`, a
        consumer's register left operand of `rows` x `depth` (an accumulator's value a product reads) crosses
        on its way to the product's layout (`relaying`); `()` where it stays put."""
        del rows, depth
        return ()

    relay_swizzle = swizzling.UNSWIZZLED
    """The staging its relay tile is allocated at (`swizzling.staged`'s `swizzle`): plain unless its issuer
    states its own."""

    @property
    def rows_whole(self) -> bool:
        """Whether each warp of a consumer holds whole rows of its tiles, a row's reduction its own."""
        return True

    def row_shifted(self, tile, shift, *, period: int, interpret: bool) -> jax.Array:
        """`tile` (a register tile in the accumulator's layout, `tile_of`'s) with each row `i` holding row `i
        - shift`'s values within its `period`-row group, any value where that row leaves the group (a caller's
        mask), `shift` traced: read at a row offset in registers by the layout's own lane permutation (Mosaic
        GPU's `FragmentedArray.row_shifted`, a warp's shuffles), not through shared memory, whose shifted
        plain reads conflict on every bank (row 5305); interpreted, the tile's own rows gathered. A layout
        whose warps hold no whole groups of `period` rows takes none."""
        if interpret:
            rows = lax.broadcasted_iota(jnp.int32, tile.shape, 0)
            group = rows - rows % period
            taken = group + jnp.clip(rows % period - shift, 0, period - 1)
            return jnp.take_along_axis(tile, taken, axis=0)

        def shifted(ctx, array, by):
            del ctx
            [value] = by.registers.flat
            return array.row_shifted(value, period)

        returned = plgpu.ShapeDtypeStruct(tile.shape, tile.dtype, layout=self.layout)
        return plgpu.inline_mgpu(arg_types=(self.layout, plgpu.Layout.WG_SPLAT(())), return_type=returned)(
            shifted)(tile, jnp.asarray(shift, jnp.int32))

    def entry_floor(self, tiles) -> int:
        """The least registers a thread a program issuing products into a consumer's fp32 `tiles` (each
        `(rows, columns, dtype)`, its accumulators among them) launches with (`resources.Launch.entry`). It
        binds at the kernel's entry register target, whatever its consumers' setmaxnreg raises them to after:
        the assembler compiles the products within the entry's share. None of the family's own (tcgen05's
        accumulators live in tensor memory)."""
        del tiles
        return 0

    def relaying(self, tile) -> Self:
        """The issuer whose register left operands relay through `tile`, a consumer's own plain
        shared-memory tile (`plain`) of `relay_shape`, read through its first `[rows, depth]`: itself where
        none do."""
        del tile
        return self

    scalars_whole: bool = False
    """Whether `scalar_registers` is a measured whole of a consumer thread's scalars, its addresses, indices
    and a select's predicates among them, which a launch's own scalar terms do not add to (mma.sync's)."""

    def scalar_registers(self, addressed=()) -> int:
        """The registers a consumer thread holds beside its tiles that its launch states: its addresses into
        the shared tiles it reads and writes through registers (`addressed`, each `(shape, dtype)`,
        `resources.addresses`). Its other scalars (indices, the walk's carry, a select's predicates) no
        constant states where its products read shared memory (warpgroup MMA's, tcgen05's): the derivations
        hold without one, and the model they sit in misses ptxas by up to a hundred registers either way (row
        7095)."""
        return resources.addresses(addressed)

    operands_in_registers: bool
    """Whether a product reads its operands from registers a consumer loads them into (mma.sync's), where
    warpgroup MMA reads both from shared memory."""

    in_flight: int = 0
    """The steps whose products a walk keeps running past their step (`walk`'s `in_flight`), each holding its
    stage: none where products are synchronous; one where they run asynchronously (CUTLASS's sm90
    `K_PIPE_MMAS`), a step's issue overlapping the previous step's products; none for register-A products a
    family retires (`retires_register_products`)."""

    retires_register_products: bool = False
    """Whether `register_products` retires each part's product as it issues it, so no register-A product runs
    past its issue where products run asynchronously and read operand A from registers until their group
    retires (warpgroup MMA's), registers the walk's next step then writes (row 5416). A register model prices
    its register-A products one at a time, none overlapping what the walk forms after them."""

    products_overlap: bool
    """Whether a warpgroup's products run asynchronously, an issued product's accumulator held while the
    program goes on (warpgroup MMA's), where each mma.sync product completes before the next: a launch's
    products issued in turn hold their accumulators at once on the one, one at a time on the other."""

    def shared_reads(self, rows: int) -> tuple[int, int]:
        """The times a consumer's products of `rows` rows read a step's left block (its rows' share) and its
        right block from shared memory: an issuer reading its operands into registers loads each fragment
        once a warp holding it (`lhs_copies`, `rhs_copies`, reused across the products that read it); one
        reading them by descriptor (warpgroup MMA's, tcgen05's) reads the left block once and the right once
        an instruction of its `rows` (a 128-row consumer's two m64 warpgroup MMAs read it twice)."""
        if self.operands_in_registers:
            return self.lhs_copies, self.rhs_copies
        return 1, -(-rows // self.rows)

    @property
    def lhs_copies(self) -> int:
        """The warps of a role each holding the left operand's fragment for the same rows (mma.sync's warps
        along a tile's columns, JAX's `MMALayouts`' `lhs` replicated over them): one, unless replicated."""
        return 1

    @property
    def rhs_copies(self) -> int:
        """The warps of a role each holding the right operand's fragment for the same columns (mma.sync's
        warps along a tile's rows, JAX's `MMALayouts`' `rhs` replicated over them): one, unless replicated."""
        return 1

    def for_dtype(self, dtype) -> Self:
        """The issuer its products use for operands of `dtype`, whose instruction depths their model reads."""
        del dtype
        return self

    operand_steps_ahead: int = 0
    """The instruction slices loaded before the slice being consumed finishes."""

    def operand_live_depth(self, depth: int, loaded: int, *, retained: bool = False,
                           transposed: bool = False) -> int:
        """An operand's live depth (`loaded` its granule at its storage orientation, `transposed` where its
        rows are its depth, `rhs_fragment_depth`): a retained value keeps its loaded granule and instruction
        lookahead; a granule of several instructions that another granule of the product follows (`loaded`
        short of its `depth`) its whole granule, loaded ahead of the later one's first product while the last
        slice of the one before is in flight; otherwise only its consumed slices within that granule, as a
        product's one granule at its whole depth holds."""
        del transposed
        consumed = (1 + self.operand_steps_ahead) * self.fragment_depth(depth)
        if retained:
            return min(depth, max(loaded, consumed))
        return loaded if depth > loaded > self.fragment_depth(depth) else min(loaded, consumed)

    def fragment_depth(self, depth: int) -> int:
        """The depth consumed by one instruction: the step's where its issuer does not split products."""
        return depth

    def fed_columns(self, rows: int, columns: int) -> int:
        """The columns of a right operand's fragments live at once in a product of `rows` rows where each load
        takes one instruction's depth of `columns` and no later product reads it
        (`resources.operand_fragments`): every one, unless each fragment feeds one instruction, whose loads
        then feed them a few at a time."""
        del rows
        return columns

    def rhs_fragment_depth(self, depth: int, *, transposed: bool = False, swizzle: int | None = None) -> int:
        """The right operand's loaded depth at its storage orientation and swizzle (bytes). The model's
        `operand_live_depth` reads which slices of that granule stay live."""
        del transposed, swizzle
        return self.fragment_depth(depth)

    def lhs_fragment_depth(self, depth: int, *, swizzle: int | None = None) -> int:
        """The left operand's load granule at its stage's swizzle (bytes; the family's default where None)."""
        del swizzle
        return depth

    widest_product: int | None = None
    """The most columns one product spans (warpgroup MMA's 256, wgmma's widest N), which a tile's columns
    are at most; None where a tile's columns are many products' (mma.sync's 8 each), held by its
    registers alone (`resources.tile_registers`)."""

    takes_tf32: bool = False
    """Whether its products take fp32 operands, as TF32 (warpgroup MMA's kind::tf32: Mosaic's wgmma issues
    fp32 shared-memory operands so; mma.sync's m16n8k8.tf32, the fork's from 0.12.0.1.post42); where not, a
    template splits fp32 operands into bf16 parts instead."""

    fp8_formats: tuple = ()
    """The 8-bit float formats its products take (`product_modes.eight`), both operands read K-major as
    Hopper's warpgroup MMA reads them: PTX's e4m3 and e5m2 on warpgroup MMA and tcgen05; none on mma.sync,
    whose FP8 forms (Ada's, consumer Blackwell's) no bundle of Dew's runs yet (row 3620)."""

    block_formats: tuple = ()
    """The operand formats its block-scaled products take, each block of their depth scaled in the
    instruction (an MX or NVFP4 product's, `scaled_products`): tcgen05's (kind::mxf8f6f4's e4m3 and e5m2,
    kind::mxf4nvf4's e2m1); none on any other family (row 4519)."""

    def scaled_products(self, acc, lhs, rhs, scales: tuple):
        """`products` of block-scaled operands (`block_formats`), `scales` the step's two scale slots."""
        raise NotImplementedError(f"{self.name}'s products take no block scales")

    def first_fragments(self, lhs, rhs):
        """The fragments `products(acc, lhs, rhs)` reads first from its operands' slots, read now: what a walk
        prefetches of a step's slots under the step before's last products (`products_across`,
        `Transport.prefetches_fragments`)."""
        raise NotImplementedError(f"{self.name} prefetches no fragments")

    def products_across(self, acc, lhs, rhs, prefetched, boundary: Callable):
        """`products(acc, lhs, rhs)` from its `prefetched` first fragments (`first_fragments`), `boundary()`
        called once before its last product issues, which waits for the next step's slots and returns their
        first fragments: `(acc, next_prefetched)`, the next step's first loads under this step's last product
        (`emit_pipeline`'s `prefetch`, CUTLASS's multistage order across a step)."""
        raise NotImplementedError(f"{self.name} prefetches no fragments")

    transposes_tf32: bool = False
    """Whether its TF32 products take an operand read transposed (`takes_tf32`): mma.sync's, whose threads
    load each fragment's elements themselves; not warpgroup MMA's ('Only f16 WGMMA supports transposes'), so
    a product of transposed fp32 operands there takes bf16 parts."""

    rounds_tf32: bool = False
    """Whether its TF32 products round each fp32 operand to TF32 first (`takes_tf32`; `cvt.rna.tf32.f32`, to
    nearest, a tie away from zero): mma.sync's, the fork's lane-level `mma` rounding it (`_rounded_to_tf32`);
    else the instruction reads the fp32 operand as TF32 itself (warpgroup MMA's)."""

    takes_prologue_tiles: bool = True
    """Whether its kernels lower a prologue over a side operand's tile (a SwiGLU gate's): mma.sync's do not
    (a kernel gradient's 'layout casts are unsatisfiable', and a forward's 64 x 192 x 32 spilled at its
    launch's cap where it held none at a lower one), such a call not its launch's."""

    accumulator_rows: int | None = None
    """The rows of a consumer's accumulator its products issue into, where the family fixes them (tcgen05's
    M on one CTA); None where a tile takes any whole roles of rows."""

    operand_dtypes: tuple | None = None
    """The 16-bit dtypes its products multiply where not every one (a v5e's MXU, bf16 alone)."""

    def side_tile(self, ref, held_axes: tuple):
        """A side operand's staged tile or vector (`ref`, along `held_axes`) read for an epilogue beside its
        accumulator: as its loads lay it out (a warpgroup's inferred from the accumulator's use)."""
        del held_axes
        return ref[...]

    def held_area(self, consumers: int) -> int | None:
        """The fp32 accumulator elements `consumers` consumers hold where scratch memory rather than registers
        bounds them (`resources.held_area`: a TPU core's VMEM, tcgen05's tensor memory); None where registers
        do."""
        return None

    def value_scratch(self, blocks: dict, outputs: tuple, *, summed: tuple = (), held: tuple = ()) -> tuple:
        """The `(shape, dtype)` stand-ins of the values it keeps in scratch memory beside a program's
        allocations (`gemm.allocations.Allocations.scope`): its operand `blocks` held once more, its
        `outputs`' accumulators carried as values, `summed` the outputs a launch sums its products into in
        place, `held` the accumulators a persistent launch holds in scratch memory itself (`Family.persist`'s
        `accumulators`): none where they live in registers."""
        del blocks, outputs, summed, held
        return ()
    issues_in_consumers: bool = True
    """Whether a walk's step runs in the consumer that issues its products, so it can prepare their operands
    first (a prologue's rewrite, a kernel gradient's zeroed neighbouring rows, an exactly summed step's own
    product); where not (tcgen05's: one warp issues them), a call needing that is no template's launch there.
    """

    product_control: int = 0
    """The registers a consumer thread keeps beside its walk's control (`resources.CONTROL_REGISTERS`) for the
    products' state the issuer holds itself: none where a product's accumulator is the walk's own registers;
    tcgen05's chunks' tensor-memory address a width, its staged left tile's and its commit barrier's phase
    (`Tcgen05ChunksIssuer.product_control`)."""

    takes_register_left: bool = True
    """Whether its product takes its left operand from a consumer's registers (`register_products`: wgmma's
    RS form, mma.sync's fragments); a family without it takes a register value staged into a shared tile
    first (`staged`, tcgen05's issuers)."""

    takes_pairs: bool = True
    """Whether a launch on it takes a paired product whole, its model pricing the second accumulator beside
    the first (`column_registers`: in a consumer's registers, or tcgen05's, whose accumulators stay in tensor
    memory side by side, read out a chunk of each at once); where not, its two products run apart."""

    rewrites_in_persist: bool = False
    """Whether its persistent walk rewrites a step's slots in a role of its own before the products read them
    (`persist`'s `prepared`: a kernel gradient's neighbouring groups' rows zeroed, in `rewriting`'s
    layouts), its consumers issuing no product a rewrite could precede."""

    rewrite_producer: int | None = None
    """The registers its producer warpgroup holds where it rewrites each step's slots behind its loads for
    consumers that issue the products (`persist`'s `prepared`, `rings.loads_rewritten`): a launch so rewriting
    lowers its producer no further (`roles`' floor); None where its producer rewrites none."""

    @property
    def rewriting(self) -> "Issuer":
        """The issuer whose layouts a rewrite of a step's slots reads their tiles in: its own."""
        return self

    sums_in_persist: bool = False
    """Whether its persistent walk sums an exactly summed launch's steps a window at a time itself
    (`persist`'s `summed`), each window's products in an accumulator of their own promoted into the running
    sum by an IEEE add: a step then needs no consumer issuing its products (`summed_apart`)."""

    serial_sums: bool = False
    """Whether an exactly summed walk outside its persist (no `sums_in_persist`) waits on each step's products
    before adding their partial into its running sum in fp32 (`mosaic_gpu._walked_products`), its step priced
    as its products waited on, then the add (`pricing.step_seconds`'s `summed`). Stated only where a
    measurement shows it: elsewhere an exactly summed step is priced as its tensor-core sums' step."""

    def tensor_columns(self, columns: int, accumulators: int, summed: bool = False) -> int:
        """The tensor memory columns a program's `accumulators` fp32 accumulators of `columns` columns each
        take (`targets.GpuTarget.tmem_columns` bounds them), exactly summed (`summed`, its windows'
        partials beside the running sums) or not: none where its consumers hold them in registers."""
        del columns, accumulators, summed
        return 0

    def stream_tensor_columns(self, blocks: dict, stages: int) -> int:
        """The tensor memory columns its streams of `blocks` (`streams`') take at `stages` beside its
        accumulators (tcgen05's block-scale rings, each slot's scales copied there): none where no stream
        keeps tensor memory."""
        del blocks, stages
        return 0

    def column_registers(self, columns: int, dtype) -> int:
        """The registers a consumer thread holds for a vector of `columns` entries of `dtype` in the
        accumulator's column layout (`column`), broadcast over its rows: its share as JAX lays the vector
        out (`resources.vector_registers`), which a register model prices (a hook's, a template's per-row
        statistics; ptxas held an fp32 column vector's epilogue in more registers than a row vector's)."""
        return resources.vector_registers(self.column, columns, dtype)

    def row_registers(self, rows: int, dtype) -> int:
        """The registers a consumer thread holds for a vector of `rows` entries of `dtype` in the
        accumulator's row layout (`row`), broadcast over its columns: its share as JAX lays the vector out
        (`resources.vector_registers`; the fast attention backward's dQ consumer's fp32 row vectors)."""
        return resources.vector_registers(self.row, rows, dtype)

    def narrowest_columns(self, dtype) -> int:
        """The fewest columns a staged operand block of `dtype` takes: a row of the narrowest swizzle
        (`NARROWEST_SWIZZLE_BYTES`), 16 bf16 columns, which both families' products read (wgmma's N in
        eights, mma.sync's n of 8 twice through ldmatrix). A template splitting its columns finer than its
        stores' `column_unit` to fill the multiprocessors (the recurrence's value blocks) steps by it."""
        return self.narrowest_depth(dtype)

    def narrowest_depth(self, dtype) -> int:
        """The fewest columns of `dtype` a staged block takes where a product contracts over them (its
        depth): a row of the narrowest swizzle (`NARROWEST_SWIZZLE_BYTES`), 16 bf16 columns, every family's
        products' depth (wgmma's and tcgen05's K of 16, mma.sync's k of 16). A family whose products split
        their N columns between lane groups (tcgen05's `narrowest_columns`) splits no depth."""
        return swizzling.swizzle_columns(dtype, swizzling.NARROWEST_SWIZZLE_BYTES)

    @property
    @abc.abstractmethod
    def layout(self) -> plgpu_core.SomeLayout:
        """The accumulator's register layout, which its layout members (`zeros` to `as_row`) read."""

    @property
    @abc.abstractmethod
    def row(self) -> plgpu_core.SomeLayout:
        """A row vector's layout: the accumulator's reduced over its columns."""

    @property
    @abc.abstractmethod
    def column(self) -> plgpu_core.SomeLayout:
        """A column vector's layout: the accumulator's reduced over its rows."""

    def right_swizzle(self, dtype, columns: int) -> int:
        """The widest swizzle, in bytes, a product's right operand of `columns` columns of `dtype` may be
        staged at: the one its rows fill (`resources.widest_swizzle`)."""
        from dew.nn.kernels.templates import resources

        return resources.widest_swizzle(dtype, columns)

    def product_scratch(self, consumers: int, widths: tuple[int, ...], lefts: tuple = (),
                        ahead: tuple[int, ...] = (), sums: tuple[int, ...] = (),
                        together: tuple[int, ...] = (), tmem_limit: int | None = None) -> tuple | dict:
        """The memory a program's products take where the issuer keeps each product's accumulator itself
        (tcgen05's chunks: tensor memory of each product width in `widths` and a tensor-core barrier, a
        consumer role each), and stages a register left operand of each `(depth, dtype)` in `lefts` where it
        takes none in registers (`takes_register_left`: a shared tile a role), allocated at the program's
        scope, as a role's own scope may not allocate (Mosaic GPU's thread-collective allocations wait for
        every warpgroup); none where its products need none. A product of each width in `ahead` a role issues
        a step before it reads it (`issued_ahead`) takes two accumulators and a barrier each; a walk's sums of
        each width in `sums` an accumulator of the issuer's across the walk (`accumulated`), a role each,
        where it keeps them so; groups of `together`'s widths a role sums together (`summed_together`) an
        accumulator each where the issuer awaits them as one."""
        del consumers, widths, lefts, ahead, sums, together, tmem_limit
        return ()

    def keeps_sums(self, width: int) -> bool:
        """Whether a walk's sums `width` columns wide stay in the issuer's own memory across the walk
        (`product_scratch`'s `sums`, `accumulated`), carried in no register: none of a register home's."""
        del width
        return False

    issues_ahead: bool = False
    """Whether a role issues a product into an accumulator of its own a step before it reads it
    (`issued_ahead`, `taken`), the walk's next logits running while its softmax does: tcgen05's chunks (row
    5368); wgmma's, two register accumulators across the walk (`ahead_scoped`)."""

    def ahead_scoped[T](self, shape: tuple[int, int], walk: Callable[[], T]) -> T:
        """`walk()`, the role's two accumulators of `shape` for its products `issued_ahead` scoped across it:
        none here where the program's product scratch holds them (tcgen05's, `product_scratch`'s `ahead`)."""
        del shape
        return walk()

    def issued_ahead(self, lhs, rhs, shape: tuple[int, int], buffer) -> None:
        """`lhs @ rhs` of `shape` issued into the building role's accumulator `buffer` (0 or 1, traced) of
        the products it reads a step later (`product_scratch`'s `ahead`), unawaited (`taken`)."""
        raise NotImplementedError(f"{self.name} issues no product ahead of its read")

    def taken(self, shape: tuple[int, int], buffer, *, pending: int, first) -> jax.Array:
        """The product of `shape` `issued_ahead` into accumulator `buffer`, awaited, its value: an issuer
        awaiting its products by their count in flight (wgmma's groups, retired in order) leaves `pending`
        of the groups committed after it in flight, none where `first` (its walk's first step issued it, no
        group after it)."""
        raise NotImplementedError(f"{self.name} issues no product ahead of its read")

    addresses_threads: bool = True
    """Whether a body may address its threads (`plgpu.inline_mgpu`, warp shuffles); where not (a TPU core's
    vector units), a template takes the whole-tile form it takes for the Mosaic GPU interpreter too."""

    places_on_role: bool = False
    """Whether its products are issued by a role of their own (`issuing`, `Family.scheduled`'s `issuer`), a
    step ahead of the consumers that read their results and give them their left operands (`scored`,
    `accumulating`), rather than by the consumers inline: tcgen05's rows, FlashAttention 4's product warp."""

    rescales_kept: bool = False
    """Whether a walk's sums its issuer keeps in its own memory (`keeps_sums`) take a step's factor there, an
    inference walk's among them (tcgen05's rows, a row a lane, a block of its columns at a time); else only a
    walk whose sums take no factor keeps them (the training walk's split sums, tcgen05's chunks)."""

    rewalks: bool = True
    """Whether its program takes the fold's masked natural rewalk in place (`algebra.walked_launches`'
    `in_place`, its outputs' rows written where a flag keeps them); else the rewalk runs on the device's
    register family (`Tiles.relaunch_family`)."""

    def scored(self, declared: Product, lhs, index, slots, shape: tuple[int, int], *, pending: int
               ) -> jax.Array:
        """Step `index`'s value of the fresh product `declared` (`left @ right`, issued `ahead`: the logits)
        of `shape`, its left `lhs`: issued into one of the consumer's two accumulators by the step before it,
        or by itself where it is its range's first (`Slots.opened`), awaited and read, `pending` of the
        products the step before committed after it left in flight (`taken`); then the next step's issued
        into the other (`Slots.following`), which runs under this one's softmax (`issued_ahead`, tcgen05's
        chunks, wgmma's). A family placing its products on a role reads the result its issuer signals
        (`places_on_role`)."""
        buffer = lax.rem(index, 2)

        def issue(right, at) -> None:
            self.issued_ahead(lhs, right.transpose((1, 0)) if declared.transposed else right, shape, at)

        pl.when(slots.first)(lambda: issue(slots.opened(declared.right), buffer))
        value = self.taken(shape, buffer, pending=pending, first=slots.first)
        pl.when(slots.more)(lambda: issue(slots.following(declared.right), 1 - buffer))
        return value

    def accumulating(self, declared: Product | None, slots, inline: Callable) -> Callable:
        """The step's `algebra.Keys.accumulate` for the product `declared` whose left the consumer gives (its
        weights onto the values' sums): `inline`, the consumer's own issue, on a register family; a family
        placing its products on a role (`places_on_role`) takes the weights and the step's factor and gives
        them to its issuer (`slots` the step's place)."""
        del declared, slots
        return inline

    def issuing(self, streams, products: Sequence[Product], lo, hi, *, first, lefts: Sequence[Mapping],
                ready: Sequence, reaches: Sequence[tuple] | None = None) -> None:
        """The issuing role's walk of steps `lo` to `hi` (the streams' steps counted from `first`): each of
        `products` issued as its consumer's walk reads it (`places_on_role`), its left operands the program's
        tiles `lefts` names (one a consumer) once `ready` are done, each consumer's at its `reaches`."""
        del streams, products, lo, hi, first, lefts, ready, reaches
        raise NotImplementedError(f"{self.name}'s consumers issue their own products")

    def product_columns(self, products: tuple | None) -> int:
        """The tensor-memory columns `Family.scoped`'s `products` take (`product_scratch`'s): none where the
        issuer keeps no accumulator there."""
        del products
        return 0

    def product_shared(self, scratch) -> tuple:
        """Of a program's product scratch (`product_scratch`'s), what a multiprocessor's shared memory holds:
        all of it, but what the issuer keeps in tensor memory."""
        return tuple(jax.tree.leaves(scratch))

    @contextlib.contextmanager
    def products_in(self, refs):
        """Within the block, the program's product scratch (`product_scratch`'s, scoped) its products take."""
        del refs
        yield

    def product_held(self, products: tuple | None) -> tuple:
        """What `Family.scoped`'s `products` (`(consumers, widths, lefts)`) hold in shared memory
        (`product_shared` of `product_scratch`): a launch's account of them, the tuple its scope takes."""
        return () if products is None else self.product_shared(self.product_scratch(*products))

    def product_addresses(self, products: tuple | None) -> int:
        """The unaligned shared-memory words `Family.scoped`'s `products` keep beside what they hold
        (`resources.Scope.addresses`): none, but where the issuer keeps its products in tensor memory, whose
        allocation keeps its address in one (`resources.TMEM_ADDRESS_BYTES`)."""
        del products
        return 0

    def summed(self, shape: tuple[int, int], issue) -> jax.Array:
        """`issue(acc) -> acc` issuing products in place (`products`) into a fresh fp32 accumulator of
        `shape` (zero), its value once they are done: a register accumulator's, which a family whose
        accumulator is a ref scopes (wgmma's)."""
        return issue(self.zeros(shape))

    def summed_together(self, shapes: tuple[tuple[int, int], ...], issues: tuple, *, apart: bool = False,
                        then: tuple[Callable | None, ...] | None = None) -> tuple[Callable, ...]:
        """Groups of products none of which reads another's sum, each `issues[i](acc) -> acc` into a fresh
        fp32 accumulator of `shapes[i]`: a reader of each group's value, `then[i]` of it where given (any
        tree), which its caller calls where it uses it, so no more sums are held in registers at once than
        it reads together. Where the issuer awaits its products (tensor memory's), every group is issued
        before any is awaited, one wait for them all, and a reader reads its group's accumulator
        (`Tcgen05ChunksIssuer`'s); where it reads them as each completes (a warpgroup MMA's), every group is
        issued, each read in turn as its own completes, `then[i]` run on it while the later groups run on
        (`WgmmaIssuer`'s: a backward's weights made while its value products run, row 10734); `apart`, each
        group's products awaited before the next group issues, as groups that stage their operands into
        shared tiles need (a group's staging would overwrite a tile another group's product in flight
        reads). Elsewhere a reader sums its group where it is read (`summed`), then `then[i]` of it, in the
        caller's order, each group done before the next."""
        del apart
        after = (None,) * len(shapes) if then is None else then
        return tuple(then_read(functools.partial(self.summed, shape, issue), each)
                     for shape, issue, each in zip(shapes, issues, after, strict=True))

    @abc.abstractmethod
    def added_into(self, acc: Accumulator, value: jax.Array, interpret: bool) -> Accumulator:
        """The accumulator `acc` a walk carries with `value` (fp32, its shape, a scaled product restored,
        `operands.Issuer.summed`) added in."""

    def written(self, smem, value: jax.Array, *, optimized: bool = True) -> None:
        """`value`, a tile in the issuer's register layout, written to the shared buffer `smem` in its dtype
        (an output's staging): by an optimized transfer where the layout takes one and `optimized`, else as
        it lies (a scratch tile's rows, a split row's halves)."""
        store = written if optimized else functools.partial(plgpu.store, optimized=False)
        store(smem, value)

    def chunk_columns(self, columns: int) -> int:
        """The columns of a tile's accumulator a consumer holds in registers at once (`chunks`): all of them,
        where the issuer accumulates in registers or in a ref its walk reads out whole."""
        return columns

    def hook_columns(self, columns: int) -> int:
        """The columns of a tile's accumulator an epilogue's hook takes at once (`chunks`' `columns`, the
        hook's temporaries one chunk's, as `pricing.epilogue_registers` counts them): its read-out chunk
        (`chunk_columns`) where the issuer reads out no fewer."""
        return self.chunk_columns(columns)

    def shared_chunk(self, columns: int, held: int) -> int:
        """The columns of a `columns`-wide tile's accumulators a consumer reads out at once where a hook
        holds `held` fp32 tiles of each chunk beside each other (its accumulators and its side tiles of the
        tile's shape, `gemm.pricing.hook_staging`): its read-out chunk (`chunk_columns`), whatever it holds,
        where its accumulators are in registers whole or read out so."""
        del held
        return self.chunk_columns(columns)

    def chunks(self, accumulators: tuple, columns: int | None = None) -> Iterator[tuple[int, tuple]]:
        """A tile's accumulators (its walk's) as its consumer reads them out: `(first_column, values)` a chunk
        of `chunk_columns` columns each, `values` each accumulator's, each chunk's load issued as it is taken,
        after the consumer is done with the chunk before (the live set one chunk's, as the register model
        counts it): the accumulators themselves, one chunk, where the walk returns their values; `columns` of
        them a chunk where given (`hook_columns`), each a selection of the registers holding them in their own
        layout (Mosaic GPU's tiled slices), the accumulators live whole."""
        width = accumulators[0].shape[1]
        if columns is None or columns >= width:
            yield 0, accumulators
            return
        for first in range(0, width, columns):
            yield first, tuple(acc[:, first:first + columns] for acc in accumulators)

    def started(self, shapes: tuple, initial: tuple | None = None) -> tuple[jax.Array, ...]:
        """Register accumulators of `shapes` as a walk starts: their `initial` values, zero where None."""
        initial = (None,) * len(shapes) if initial is None else initial
        return tuple(self.zeros(shape) if value is None else value
                     for shape, value in zip(shapes, initial, strict=True))

    def accumulated[C](self, segments, start: C, shapes: tuple, interpret: bool, initial: tuple | None = None
                       ) -> tuple[C, tuple[jax.Array, ...]]:
        """A walk of `segments` (`Loop`s) in turn, with the family's accumulators of `shapes` held across it
        from their `initial` values (`walk`): in registers, the walk's loop carrying them (mma.sync's), unless
        the issuer's home is a ref it scopes (wgmma's)."""
        del interpret
        both = (start, self.started(shapes, initial))
        for loop in segments:
            both = lax.fori_loop(loop.lo, loop.hi, lambda index, both, step=loop.step: step(index, *both),
                                 both)
            if loop.finish is not None:
                both = loop.finish(*both)
            if loop.then is not None:
                loop.then()
        return both

    def held(self, ref: Ref) -> Operand:
        """An operand every step reads (`ref`, in shared memory) where the family keeps it: in shared memory,
        which its products read, not beside every loop carry."""
        return ref

    def stored_row(self, vector: jax.Array, smem) -> jax.Array:
        """`vector` `[rows]` in the layout the epilogue's `stored` callback reads: unchanged where the family
        scales in place, or relayed through `smem` where its sums live in tensor memory (`placed.py`)."""
        del smem
        return vector

    @abc.abstractmethod
    def product_with[T](self, lhs, rhs, shape: tuple[int, int], between: Callable[[], T]
                        ) -> tuple[T, jax.Array]:
        """`lhs @ rhs` into a fresh fp32 accumulator of `shape`, running `between()` while the product runs
        and returning `(between(), product)` out of the accumulator's scope (`WgmmaIssuer`): the product read
        once at most the groups `between()` committed in its own trace are in flight (`committed_here`), so
        those run on past it; a synchronous issuer's done as it is issued."""

    def product(self, lhs, rhs, shape: tuple[int, int]) -> jax.Array:
        """`lhs @ rhs` into a fresh fp32 accumulator of `shape` (`product_with` with no overlapped work)."""
        return self.product_with(lhs, rhs, shape, lambda: None)[1]

    @abc.abstractmethod
    def registers_product(self, lhs: jax.Array, rhs) -> jax.Array:
        """`lhs @ rhs` into a fresh fp32 accumulator, `lhs` in registers (16-bit), its value."""

    sums_in_windows: bool = False
    """Whether an exactly summed walk's partial may span several steps before its add into the running sum
    (`summed_window`): an accumulator carried as a value across a window's steps (mma.sync's), or a turn of
    tensor memory its epilogue promotes a window at a time (tcgen05's); where not (warpgroup MMA's), each
    step's partial is added apart."""

    def summed_window(self, block_k: int) -> int:
        """The steps of `block_k` depths an exactly summed kernel gradient's partial covers before it is
        added into the running sum (`gemm.mosaic_tgmm._walked_gradient`): `product.SUMMED_DEPTH` of them,
        its truncating in-order adds no deeper than a promoted FP8 product's step, where its family sums in
        windows (`sums_in_windows`); one, each step's partial apart, otherwise."""
        return max(1, product.SUMMED_DEPTH // block_k) if self.sums_in_windows else 1

    def summed_apart(self, running: jax.Array, lhs, rhs, scale: Callable | None = None
                     ) -> jax.Array:
        """`running` plus `lhs @ rhs` summed apart (exact sums, `templates.product.promoted`): the step's own
        fp32 sum of its products, scaled by `scale(start, columns, partial)` where given (its columns' scaling
        of the partial from `start`, which takes the partial so it can order its scales to keep the
        intermediate normal: a blockwise-scaled FP8 product's, `mosaic_gpu.gmm`'s `step_scales`, row 13257),
        added into `running` by an IEEE add."""
        rows, columns = running.shape
        fresh = self.product(lhs, rhs, (rows, columns))
        return running + (fresh if scale is None else scale(0, columns, fresh))

    @abc.abstractmethod
    def products(self, acc: Accumulator, lhs, rhs, *, accumulate: bool = True,
                 support: Support | None = None) -> Accumulator:
        """`acc` with `lhs @ rhs` issued into it in place, both operands in shared memory (a GEMM's step);
        unless `accumulate`, the accumulator started from zero (a walk's own fresh product, `read` once
        done); of `support`'s terms alone where given, which only an issuer whose instructions each take a
        tile of their own (`term_tile`) issues, its others refusing it (`whole_products`)."""

    @property
    def term_tile(self) -> tuple[int, int] | None:
        """The tile of a product's outputs each of its instructions takes, rows by columns, every thread's
        share of it issued together, so an instruction skipped is skipped for every thread alike (`products`'
        `support`); None where its instructions take the whole product at once (a warpgroup's, a CTA's)."""
        return None

    def issued_unless(self, idle: jax.Array, acc, issue: Callable):
        """`issue()`'s accumulator, its products issued only where `idle` (traced, one value across the
        issuing warpgroup) is false: `acc` as it was where true. A consumer whose share of a tile's rows lies
        outside its group multiplies nothing (row 5623), whatever form its products take: a stage's
        (`products`), a prologue's registers' (`register_products`) or an exact sum's (`summed_apart`, row
        7139). A value accumulator's (mma.sync's, a running sum's, an interpreted walk's) by a branch on
        `idle`; an issuer whose accumulator is a place its instructions write states its own (`WgmmaIssuer`).
        The walk's ring waits and releases are its own, outside it. The predicate is marked (`share_issues`),
        so a count of the launch's work takes what it guards at the steps whose share issues, which the launch
        states (`cost.Stated.issued`)."""
        return self.issued_when(share_issues(idle), acc, issue)

    bound_registers: int = 0
    """The registers a consumer thread holds beside its tile where its products take a row bound (`bounded`):
    none where its instructions take none."""

    def side_bytes(self, dtype) -> int:
        """The bytes a register holds a value of an epilogue's `[rows, columns]` side tile of `dtype` in, as
        `side_tile` loads it: its own width in Mosaic GPU's fragmented arrays (a bf16 tile two values a
        register: an H100's gated blockwise chain's bf16 gate, row 12689)."""
        return jnp.dtype(dtype).itemsize

    def bounded(self, rows: jax.Array) -> Self:
        """This issuer, its products issued for a tile's rows before `rows` alone (an int32, one value across
        the issuing warpgroup: a ragged group's rows in its last tile), the accumulator's rows kept past it,
        where its instructions take a bound (mma.sync's, `MmaIssuer`); one whose instructions take none is
        itself, issuing every row, those past `rows` its tile's store writes none of (row 7091). A consumer's
        whole share past it is `issued_unless`'s. The bound is the issuer's own, as an operand of every
        product it makes, however a trace nests them (row 12108)."""
        del rows
        return self

    def issued_when(self, issuing: jax.Array, acc, issue: Callable):
        """`issue()`'s accumulator, its products issued only where `issuing` (traced, one value across the
        issuing threads, the same at every step of a walk) is true, `acc` as it was elsewhere:
        `issued_unless`'s branch the other way, stated positively, as a warp's own code lowers a predicate (no
        boolean `not` there); a value accumulator's by a branch, one its instructions write in place by its
        issuer's own (`WgmmaIssuer`, `Tcgen05Issuer`). Its groups count as committed either way (`commits`),
        which a walk's waits meet where no step issues them, though not as committed by every run
        (`sure_commits`); a choice among products that varies by step is `issued_one_of`'s."""
        return lax.cond(issuing, functools.partial(predicated, issue), lambda: acc)

    def issued_one_of(self, which: jax.Array, accumulators: Sequence, issue: Callable) -> tuple:
        """Each of `accumulators` as `issue(case, acc)`'s products into it leave it where `which` (traced, one
        value across the issuing threads, at every step one of their indices) names it, as it was elsewhere:
        one case's products a step (a chained walk's, `gemm.chained`). Its groups count as one case's
        (`commits`), each case committing as many: counted as every case traced, a walk's wait for a step's
        groups left a step of its ring in flight past its slot's release."""
        before, unsure, once = commits(), _UNSURE.get(), _ONCE_PREDICATED.get()
        issued, groups, sure = [], set(), []
        for case, acc in enumerate(accumulators):
            began, began_once = commits(), _ONCE_PREDICATED.get()
            issued.append(self.issued_when(which == case, acc, functools.partial(issue, case, acc)))
            groups.add(commits() - began)
            # The case's groups no predicate within it guards, which a run choosing it commits.
            sure.append(_ONCE_PREDICATED.get() - began_once)
        if len(groups) > 1:
            raise ValueError(f"a choice among products commits one count of groups whichever it issues, not "
                             f"{sorted(groups)}")
        # One case's groups, as sure as the choice's own issue is: those every case commits whatever a
        # predicate within it decides (an inner predicate's groups are never read as sure).
        count = max(groups, default=0)
        _COMMITTED.set(before + count)
        _UNSURE.set(unsure + (count if _PREDICATED.get() else count - min(sure, default=0)))
        _ONCE_PREDICATED.set(once)
        return tuple(issued)

    def added_onto(self, acc, adds: jax.Array):
        """`acc` as a step's products into it write it, where `adds` (traced) tells whether they add onto it
        or begin its sum: an accumulator a walk zeroes before its first step (a warpgroup MMA's, a value's)
        takes its products onto those zeros, as it is; one whose first product overwrites it states its own
        (`Tcgen05Issuer`). Products of several sums in one walk, each its own accumulator from its own first
        step on (`gemm.chained.guarded_walk`), tell each where its sum begins."""
        del adds
        return acc

    def looped_products(self, acc: Accumulator, lhs, rhs, *, accumulate: bool = True) -> Accumulator:
        """`products`, its instruction steps issued in a loop of their own where the issuer reads its
        operands' fragments in registers, each step's loaded within it, so a product beside others holds no
        fragment of theirs (`MmaIssuer.looped_products`); a shared-memory issuer's `products`."""
        return self.products(acc, lhs, rhs, accumulate=accumulate)

    def looped_product(self, lhs, rhs, shape: tuple[int, int]) -> jax.Array:
        """`looped_products` into a fresh accumulator, returned as a value (`product`'s)."""
        return self.product(lhs, rhs, shape)
    def read(self, acc: Accumulator, *, first: int = 0, columns: int | None = None, pending: int = 0
             ) -> jax.Array:
        """The accumulator's columns `first` to `first + columns` (all of them where None), once at most
        `pending` of the program's product groups are still in flight: a register home's value sliced, its
        products done as they are issued."""
        del pending
        value = jnp.asarray(acc)
        if first == 0 and columns is None:
            return value
        return value[:, first:first + (value.shape[1] - first if columns is None else columns)]

    def issued(self, acc: Accumulator, left: tuple, right: tuple, interpret: bool, *,
               support: Support | None = None) -> Accumulator:
        """`acc` with the products of `left`'s and `right`'s parts (`product.formed`, each a part's
        shared-memory tile) issued into it in place, the pairs `product.terms` gives, smallest first
        (`products`), of `support`'s terms alone where given (a part of a zero is zero)."""
        for i, j in product.terms(len(left), len(right)):
            acc = self.products(acc, left[i], right[j]) if support is None else self.products(
                acc, left[i], right[j], support=support)
        return acc

    def apart(self, shape: tuple[int, int], left: tuple, right: tuple, interpret: bool, *,
              grouped: bool = False) -> jax.Array:
        """The products of `left`'s and `right`'s parts (`issued`'s), each into its own fresh fp32 accumulator
        of `shape` (`summed`), added left to right in `product.terms`' order, so the smallest meet first: a
        tensor core's accumulation truncates (mma.sync's), so a part accumulated onto a larger one loses its
        last bit where a sum rounds it. `grouped`, the products of one order (`product.orders`: terms of one
        magnitude) share an accumulator, three for three parts' six: a term accumulated onto its own order's
        loses its last bit at that order, far below the result's own fp32 rounding, where six fresh sums held
        an fp32 output's registers past its cap (row 15347)."""
        def issue(terms: tuple, acc: Accumulator) -> Accumulator:
            for i, j in terms:
                acc = self.products(acc, left[i], right[j])
            return acc

        groups = (product.orders(len(left), len(right)) if grouped
                  else tuple((term,) for term in product.terms(len(left), len(right))))
        return functools.reduce(jnp.add, (self.summed(shape, functools.partial(issue, terms))
                                          for terms in groups))

    @abc.abstractmethod
    def register_products(self, acc: Accumulator, parts, rhs) -> Accumulator:
        """`acc` with `parts`' products with `rhs` issued into it in place, each part's left operand in
        registers, `parts` an iterable that may form each as it is taken
        (`attention_algebra.formed_parts`)."""

    def deferred_products(self, acc: Accumulator, lhs: jax.Array, rhs) -> Accumulator:
        """`register_products` of `lhs` with `rhs`, retired by a later `settled` (a deferred walk's)."""
        return self.register_products(acc, (lhs,), rhs)

    @abc.abstractmethod
    def rescaled_products(self, acc: Accumulator, scale, parts, rhs, interpret: bool) -> Accumulator:
        """`acc` taken by `scale(value)` in place, then `register_products` of `parts` with `rhs` into it."""

    @abc.abstractmethod
    def settled(self, pending: int = 0) -> None:
        """Every product issued so far done, but the last `pending` issued."""

    def zeros(self, shape: tuple[int, ...]) -> jax.Array:
        """fp32 zeros in the accumulator's layout (two-dimensional) or a row's (one-dimensional)."""
        return self.full(shape, 0.0)

    def full(self, shape: tuple[int, ...], value: float, dtype=jnp.float32) -> jax.Array:
        """`value` in `dtype` (fp32 unless given), a splat whose layout inference takes from its uses (the
        accumulator's or a row's)."""
        return jnp.full(shape, value, dtype)

    def iota(self, shape: tuple[int, ...], dimension: int) -> jax.Array:
        """Indices along `dimension` of a tile or a row, laid out by inference from the values they meet. An
        iota nothing reads fails inference (Mosaic's iota is not pure, so it survives the cast it would
        have), so a template forms only the indices it reads."""
        return plgpu.broadcasted_iota(jnp.int32, shape, dimension)

    @staticmethod
    def folds_indices(columns: int) -> bool:
        """Whether a tile `columns` wide forms its indices (`iota`, `column_offsets`) as a register's constant
        beside the part its thread decides: Mosaic GPU's layouts (`TiledLayout.thread_idxs`) divide each
        register's linear index by the row's length and take its remainder, which splits the constant off only
        where the length is a power of two. Elsewhere each entry's index is formed apart, an int32 tile each
        index a step reads, whose instructions and live registers grow with it."""
        return columns & (columns - 1) == 0

    @property
    @abc.abstractmethod
    def lane_columns(self) -> int:
        """The bits of a column's index in a tile in the accumulator's layout that a thread's lane and warp
        decide; the others are the element's place among the thread's registers (`column_offsets`)."""

    def column_offsets(self, shape: tuple[int, int]) -> tuple[jax.Array, jax.Array]:
        """Each column index of a `shape` tile (`iota(shape, 1)`) as `(base, offsets)`, their sum the index:
        `base` the bits the thread's lane and warp decide (`lane_columns`), equal across a thread's elements,
        so a row's bound takes it once (`offsets <= bound - base`); `offsets` the bits its register decides, a
        constant the compiler folds into each comparison (FA3's causal mask, against a column index formed
        whole per element). Any layout inference gives the iota keeps the sum exact."""
        columns = self.iota(shape, 1)
        return columns & self.lane_columns, columns & ~self.lane_columns

    def rows_of(self, ref) -> jax.Array:
        """A row vector read from `ref` (`[rows]`) in a row's layout."""
        return plgpu.load(ref, layout=self.row, optimized=False)

    def columns_of(self, ref) -> jax.Array:
        """A column vector read from `ref` (`[columns]`) in a column's layout (a tile's keys')."""
        return plgpu.load(ref, layout=self.column, optimized=False)

    def tile_of(self, ref, layout=None) -> jax.Array:
        """A tile read from `ref` (`[rows, columns]`) in the accumulator's layout, or `layout` where given."""
        return plgpu.load(ref, layout=self.layout if layout is None else layout, optimized=False)

    def strided(self, shape: tuple[int, ...], vec_size: int) -> plgpu_core.SomeLayout | None:
        """A row-major layout over `shape` (a scratch tile's rows, a vector's lanes): on a GPU each thread's
        runs of `vec_size` elements (`plgpu.Layout.WG_STRIDED`), on a TPU core none."""
        return plgpu.Layout.WG_STRIDED(shape, vec_size=vec_size)

    def cast(self, value: jax.Array, layout) -> jax.Array:
        """`value` in `layout`, whatever its own."""
        return plgpu.layout_cast(value, layout)

    def left_of(self, ref) -> jax.Array:
        """A product's left operand read straight from shared memory `ref` in the issuer's own operand
        layout (e.g. a backward step's prescaled queries); defaults to `tile_of` (accumulator's layout)."""
        return self.tile_of(ref)

    def scalar_of(self, ref) -> jax.Array:
        """The scalar at `ref[0]` (a block's index a launch reads from global memory): a GPU thread's load, a
        TPU core's copy into its scalar memory."""
        return ref[0]

    def vector_of(self, ref) -> jax.Array:
        """`ref`'s whole value from global memory: a GPU thread's load, a TPU core's copy into its VMEM."""
        return ref[...]

    def vector_written(self, ref, value: jax.Array) -> None:
        """`value` written whole to `ref` in global memory: a GPU thread's store, a TPU core's copy out."""
        ref[...] = value

    def entry_of(self, row, index) -> jax.Array:
        """One entry of a 1-D integer table. A GPU loads the scalar; a TPU stages its containing word."""
        return row[index]

    def keys_read(self, tile) -> tuple[jax.Array, int]:
        """A values tile `tile` `[keys, columns]` in shared memory read for its keys' largest magnitudes, and
        the axis its columns lie along, which the one rule reduces (`attention_algebra.magnitudes`): read
        transposed, its keys an accumulator tile's columns, so the reduction over its columns is in a
        column's layout (`column`, a logits tile's keys'), as `attention_algebra.weighed_reach` reads it; no
        pass over the values outside the launch. In the values' own dtype (a magnitude's maximum is exact in
        any), so the tile holds half an fp32 tile's registers. A value narrower than the accumulator layout's
        rows is read in four warps of a quarter of its rows each, whose column vector is the accumulator's
        (`swizzling.rows_read`): a 32-wide value is no 64-row tile of an H100's mma.sync, wgmma or tcgen05
        layout."""
        layout = swizzling.rows_read(self.layout, tile.shape[1])
        return plgpu.load(tile.transpose((1, 0)), layout=layout, optimized=False), 0

    column_scratch: int
    """The fp32 entries of shared memory a consumer's `column_sums` takes: a reduction across the warps
    holding a tile's rows takes one register's partial sums at a time."""

    reduction_scratch: int = 0
    """The bytes of shared memory the family's kernels reserve for Mosaic GPU's implicit reductions across
    warps (its compiler parameters' `reduction_scratch_bytes`) where they reduce (`resources.Scope.reduces`):
    none where a reduction takes the consumer's own (`column_sums`)."""

    warpgroup_reduction_scratch: int = 0
    """The bytes of Mosaic GPU's reduction scratch a warpgroup of a kernel whose arithmetic reduces across
    warps implicitly takes as its share (`kernel`'s `reducing_warpgroups`, `resources.Scope`'s): a family
    whose kernels reserve no scratch by default (`reduction_scratch`)."""

    def column_sums(self, value: jax.Array, scratch, interpret: bool) -> jax.Array:
        """The sums of `value`'s columns `[columns]` in a column's layout, `value` `[rows, columns]` in the
        accumulator's layout: across the warps holding its rows, through the consumer's own `scratch`
        (`column_scratch` fp32 entries), as the block's other warpgroups reduce at once."""
        if interpret:
            return value.sum(axis=0)
        # Mosaic GPU's own reduction across the warps, through the given scratch; inline_mgpu passes the
        # launch context first and takes the tile and its scratch.
        summed: Callable[..., jax.Array] = plgpu.inline_mgpu(
            arg_types=(self.layout, plgpu.RefType()),
            return_type=plgpu.ShapeDtypeStruct((value.shape[1],), jnp.dtype(jnp.float32),
                                               layout=self.column))(_column_sums)
        return summed(value, scratch)

    def as_row(self, vector: jax.Array) -> jax.Array:
        """`vector` `[rows]` in a row's layout, whatever its own."""
        return self.cast(vector, self.row)

    def as_tile(self, value: jax.Array) -> jax.Array:
        """`value` `[rows, columns]` in the accumulator's layout, whatever its own (a walk's carry, a TF32
        product's accumulator on mma.sync)."""
        return self.cast(value, self.layout)


def _column_sums(ctx, tile, scratch):
    """A tile's column sums across the warps holding its rows (`Issuer.column_sums`), inlined: a reduction,
    one addition an element, its warps' partials exchanged through `scratch`."""
    del ctx
    return tile.reduce("add", axis=0, scratch=scratch)


def selected(predicate, taken, other):
    """`taken` where `predicate` holds, else `other`, leaf by leaf: a splat predicate's select, which keeps
    each leaf in its own layout (an implicit broadcast lowers in no warpgroup semantics)."""
    return jax.tree.map(lambda one, two: jnp.where(jnp.full(one.shape, predicate), one, two), taken, other)


class Transport[Allocated, Opened](abc.ABC):
    """An execution policy (design §6): who loads a program's operands and how (`streams`, `opened`,
    `lifetimes`, `stream` the producer's, `fed` the consumers' own, `walk` and `passed` the consumer's), the
    roles and their launch (`roles`, `warpgroups`, `kernel`, `scoped`), the persistent walk over tiles and its
    stores (`persist`, `stored`, `added`, `output_staging`), and the semaphores a tile fixed up across
    programs is signalled on (`partials_ready`). A `Family` composes it with an `Issuer`, its walks reading
    the issuer's home (`accumulated`, `settled`). Generic in its streams' allocations (`Allocated`,
    `streams`') and its opened streams (`Opened`, `opened`'s)."""

    name: str
    """The family's name (`bundles.named`), which its refusals state."""

    bounded_loads: bool
    """Whether a load past an operand's extent reads zeros (TMA's) rather than past it (cp.async's), so an
    operand need not be padded to whole tiles."""

    loads_ahead: int = 1
    """The steps a walk keeps loading ahead of the one its products consume to hide its loads' latency: one
    where a producer's asynchronous copies run beside the consumers (TMA), more where the consumers issue
    them between their own products (`Mma`'s cp.async)."""

    walks_once: bool = False
    """Whether its walks load a walk's once streams (`Walk.once`, `run`'s `once`) apart from its steps':
    held one deep beside its rings, or folded into its walked streams where its own loads take them
    (`walked_once`). Where not, `run` refuses them, and a launch streams them each step."""

    takes_pingpong: bool = False
    """Whether its two consumers may take alternate tiles whole, their products in turn (`persist`'s
    `pingpong`): where a producer of its own loads every tile's steps (`ring_family.RingFamily`'s), so neither
    consumer loads a tile its partner walks."""

    reads_settled: bool = False
    """Whether its `persist` reads settled streams ahead of its launch's wait (`bodies.settled`,
    `ring_family.RingFamily.persist`'s `settled`): a producer of its own issuing every ring's loads."""

    fixes_up: bool = False
    """Whether a tile's steps may be walked by several programs in turn (`tail.Tail`), each leaving its fp32
    partial in global memory and the last to arrive at the tile's GPU-scope counter merging them
    (`fixed_up`, `partials_ready`)."""
    fixes_up_in_tensor_memory: bool = False
    """Whether a tile's programs fix it up (`fixed_up`) where its accumulator stays in tensor memory
    (`tensor_columns`), each program's partial left and the last arriver's merge a chunk of columns at a
    time (`moved_partials`): tcgen05's."""

    stores_through_registers: bool
    """Whether a program copies its stored output tiles out through its registers (no TMA store before
    Hopper: `mosaic_sm80.Mma.persist`), so its epilogue holds its share of the stored tile beside the
    accumulator (`resources.tile_registers`)."""

    stores_chunks: bool = False
    """Whether its stores take a tile's output a chunk of its columns at a time, each at its own column
    (`stores.staged_chunks`: a ring family's), so an epilogue may compute it so (`pricing.hook_chunk`); a
    family staging each output tile whole as one value takes it whole."""

    stores_narrowed: bool = False
    """Whether its stores take an output its epilogue computes narrower than the tile (`stores.Output`'s
    `narrowed`: a `divisor`-th of its columns, placed at its caller's column): a chunk-staging family's
    (`ring_family.RingFamily`'s) and a whole-tile one that places it (`mosaic_sm80.CpAsync`'s);
    `refuse_staging` refuses one elsewhere."""

    copy_extent: int | None = None
    """The most elements one asynchronous copy moves along a dimension of its box after the copy's tiling
    (TMA's, 256, past which Mosaic GPU refuses a tiled slice): a dimension of the tiled box, not a block's row
    (a 16-bit block swizzled at 128 bytes tiles as (rows / 8, columns / 64, 8, 64), so a row 576 wide is 9
    tiles of 64, `attention.head_width`), and a one-dimensional side operand's untiled block at most it
    (`grouped_matmul._Mosaic.fitting`); None where cp.async moves a block (mma.sync's)."""

    copies_in_pieces: bool = True
    """Whether a step's block may arrive in several copies (`streams`' `copies`, `Pieces`), TMA's each into
    its own rows of the slot, awaited at the slot's one barrier: an fp32 operand's parts, or an interpreted
    gathered stream's rows where its copies gather none (no `gathers_interpreted`); cp.async loads a step's
    block whole or gathers its rows, and a TPU's DMA a block in one copy."""

    gathers_rows: bool = False
    """Whether the warpgroup loading its rings gathers a step's rows from a table (a gathered stream's `Rows`
    of one row: `gathered.Ring`, its threads' cp.async copies; a ring family's producer, or a consumer that
    feeds its rings; mma.sync's one warpgroup beside its pipeline, `mosaic_sm80._Gathered`)."""

    selects_sources: bool = False
    """Whether a step's view may choose its source at run time among several arrays' views (`rings.Among`, a
    traced index), each step's load copying the chosen one's alone (`Ring.copied`): a ring family's; not a
    pipeline's walk, which takes each stream's one array (cp.async's `emit_pipeline`)."""

    gathers_alone: bool = True
    """Whether a walk gathering some streams' rows loads the others whole beside them (a GEMM's gathered
    rows beside its matrix); where not (mma.sync's walk, which gathers every stream's rows or none), only a
    call gathering every stream takes its gathers."""

    gathers_interpreted: bool = False
    """Whether its gathered streams copy their rows interpreted too (mma.sync's walk, row by row); where not
    (a ring's lane-level copies), an interpreted launch reads a gathered stream's tile a row a piece
    (`Ring.parts`)."""

    copies_vectors: bool = True
    """Whether its copies move a one-dimensional block untiled (TMA's), where cp.async spreads a copy over a
    warpgroup's threads, 128 elements at least ('CP_ASYNC requires the number of elements to be a multiple
    of 128'): a step reads a side vector it does not copy from global memory instead."""

    adds_through_shared: bool = True
    """Whether `added` reads its value through its `smem` (TMA's reduction from a staged tile), which is then
    live wherever a walk adds; an atomic add from registers (cp.async's `red.global`) reads none, so a tile
    staged for the program's stores alone may be scoped after its walks (`scoped`'s `after_walks`)."""

    stages_vectors: bool = True
    """Whether 1D per-row vectors (attention statistics, status, anchor keys, key sums) stage through shared
    memory on store (`vector_stage`)."""

    def vector_stage(self, shape: tuple[int, ...], dtype) -> list:
        """A 1D vector staging allocation of `shape` and `dtype` where `stages_vectors`, else empty."""
        return [self.staged_memory(shape, dtype)] if self.stages_vectors else []

    cluster: int = 1
    """The programs a cluster of the family's launch takes where they share a block or a product (`kernel`'s
    `cluster`): each loading its share of a block multicast into every one's shared memory (`streams`'
    `multicast`), or, where its products span the pair (`pairs_product`), its half of every step's blocks; 1
    where a load reaches its own program's shared memory alone (cp.async's)."""

    pairs_product: bool = False
    """Whether a cluster's two programs share each product over both's rows and columns (tcgen05's two-CTA
    form, `mosaic_sm100.PAIR`): a pair's tile is twice a program's rows and columns, each program holds its
    rows' accumulators, every stream's step is the pair's block (`Paired`), and one program issues the
    products; where not, its programs share a stream's loads (`cluster`'s multicast), each its own products.
    """

    walks_scoped: bool = False
    """Whether its walks scope their streams apart, each in its own scope (`emit_pipeline`'s slots): a tile
    scoped after a walk then takes the larger of the two (`resources.shared_bytes`)."""

    walks_streamed: bool = False
    """Whether consumers holding their own blocks walk every streamed step together (`walk_own`'s), each
    masking the steps outside its own, so a sum across them after the walk (`across.summed_across`) meets
    paired; where not, a consumer passes the steps outside its own range (`passed`) and walks its own alone.
    """

    prefetches_fragments: bool = False
    """Whether its walk takes a step's `prefetch` (`walk`'s): the first fragments of a step's products read
    under the step before's last product, a step then given them and the boundary that reads the next's
    (`Issuer.products_across`)."""

    stages_over_rings: bool = False
    """Whether a program's tiles past its walks may take its rings' slots (`after_walk.over_rings_scoped`)."""

    ring_slots: int | None = None
    """The slots each stream's ring holds whatever stages a launch asks (`streams`), where it fixes them (a
    TPU core's two); None where the ring is the launch's stages."""

    copies_tiled_rows: bool = False
    """Whether its copies' rows start at whole tiles of its layout (a TPU core's DMAs: 8 sublanes of 32-bit
    words), so a GEMM tiles from such rows and stores whole tiles of them (`gemm.row_tiles.row_unit`)."""

    def tiled_rows(self, dtype) -> int:
        """The rows of `dtype` a tile of its layout holds, where its copies start at whole tiles of it
        (`copies_tiled_rows`: 8 sublanes of 32-bit words, 16 rows of bf16): the one statement its stores
        (`mosaic_tpu.VmemRings.persist`) and a GEMM's row tiles (`gemm.row_tiles.row_unit`) read."""
        return 8 * 4 // jnp.dtype(dtype).itemsize

    feeds_itself: bool = False
    """Whether its consumers issue their own rings' loads, no producer beside them (`ConsumerFed`): every
    consumer walks every step, so a template may split a step's work between them (attention's dK and dV:
    a key block shared, each slot's queries split) where with a producer each takes steps of its own."""

    budgets_registers: bool = True
    """Whether a kernel budgets its threads' registers (`registers`): a GPU's families; a TPU core's does
    not (`mosaic_tpu.VmemRings`: its compiler spills values to VMEM), so a launch on it states no registers
    (`base.TemplateOp.registers` None) and a core runs one program of it (`resources.register_programs`)."""

    atomic_adds: bool = True
    """Whether `added` updates device memory atomically across parallel programs: a GPU's families; a TPU
    core has no hardware HBM atomic add (`mosaic_tpu.VmemRings`), so `added` runs blocking read-modify-write
    copies over a serialized grid."""

    pads_loaded: bool = False
    """Whether `loaded` accepts a 2-D view shorter than its swizzled shared-memory ref along the leading
    axis and zero-fills trailing rows via `cp.async` `cp_size = 0` (`gathered.load_padded`), issued by the
    whole calling warpgroup."""

    @abc.abstractmethod
    def registers(self, consumers: int, programs: int = 1, producer: int | None = None,
                  joined: handoffs.Joined = ()) -> int:
        """The registers a thread of each of `consumers` consumer roles may hold, `programs` programs a
        multiprocessor at once, beside a producer role lowered to `producer` where the family has one
        (`roles`; setmaxnreg's least where None) and the `joined` roles (`role_schedule`); asked of a family
        that budgets them alone (`budgets_registers`)."""

    def role_schedule(self, consumers: int, producer: int | None = None, joined: handoffs.Joined = ()
                      ) -> handoffs.Schedule:
        """The family's roles (`roles`) with `joined`'s, each `(role, count)` (`handoffs.Schedule.joined`: a
        correction warpgroup beside the consumers, a launch's reducing warps)."""
        return functools.reduce(lambda schedule, each: schedule.joined(*each), joined,
                                self.roles(consumers, producer))

    @staticmethod
    def joined_shares(joined: handoffs.Joined) -> "resources.JoinedShares":
        """`joined`'s raised warpgroup roles as the register model reads them, each its weight and count
        (`resources.JoinedShares`); its warp roles share the last warpgroup's least."""
        return tuple((role.weight, count) for role, count in joined if not role.warp)

    def warpgroups(self, consumers: int, joined: handoffs.Joined = ()) -> int:
        """The warpgroups a program of `consumers` compute roles runs: theirs, a producer's where the
        family streams from a role of its own (`roles`), and its `joined` roles' (`role_schedule`)."""
        return self.role_schedule(consumers, joined=joined).warpgroups()

    def program_index(self, name: str, *, fresh: bool = False) -> jax.Array:
        """The program's coordinate on its launch grid's axis `name` (`kernel`'s `grid_names`): Mosaic GPU
        names a grid's axes as a mesh's, read by `lax.axis_index`; read afresh where it is used where `fresh`
        (`fresh_index`, a read the compiler neither merges with another nor moves), so a late use holds no
        earlier read live: a B200's forward at width 256 held its query tile's index from before the walk
        to its rows' stores and spilled it across its producer's register drop (row 5466)."""
        return fresh_index(name, *launches.grid()) if fresh else lax.axis_index(name)


    @abc.abstractmethod
    def kernel(self, entry, *, out_type, grid: tuple, grid_names: tuple, consumers: int,
               interpret: bool, approx_math: bool = True, name: str | None = None,
               cluster: int = 1, cost: pl.CostEstimate | Stated | None = None,
               model_flops: int | None = None,
               reducing_warpgroups: int = 0, resident: int = 1, scalars: int = 0,
               prefetched: Callable | None = None, registers: int | None = None, reduces: bool = True,
               producer: int | None = None, shared: int | None = None, tmem: int = 0,
               moves: bool | None = None, joined: handoffs.Joined = ()) -> Callable:
        """`entry` launched over `grid`, `consumers` compute roles a program beside the family's own and its
        `joined` roles (`role_schedule`: their warpgroups among its threads, their registers in its model),
        `resident` programs a multiprocessor at once (its plan's, `resources.LaunchPlan.programs`: its compile
        fits its registers to them, `compiler_params`, and its roles raise to their share), with `approx_math`
        the hardware's approximate exponential and reciprocal, named `name` where given (Mosaic names its
        kernel and its compile reports by it); each of `grid`'s programs a cluster of `cluster` along
        `CLUSTER` (at most the family's `cluster`); its `cost`, the hardware's work it states to XLA and to
        Dew's FLOP count, and `model_flops`, the model's share of it (`checked`); its `reducing_warpgroups`
        (the block's, where its arithmetic may reduce across warps implicitly) each reserving its share of
        reduction scratch (`warpgroup_reduction_scratch`); its first `scalars` operands tables of integers its
        programs read an element at a time (a grouped schedule's), from global memory on a GPU and scalar
        memory on a TPU; its `prefetched` views prefetched into L2 before the program's wait for the launch
        before it (`dependent`); its consumer thread's `registers`, where the launch states them, its register
        decision recorded on the launch tracing it (`resources.register_model`, its producer lowered to
        `producer` where the family has one, `roles`, and its residency bounded by the `shared` bytes it
        stages where stated; `report.Launch.kernels`), which the compile point checks its kernel against;
        whether its program moves registers between its roles (`moves`; else its model decides,
        `resources.moves_registers`); its scratch where it `reduces`."""

    def compiled_with(self, *, approx_math: bool) -> pl.CompilerParams:
        """The compiler parameters its kernels compile with at `approx_math` (`kernel`'s: Mosaic GPU's
        warpgroup lowering, `compiler_params`), whose special functions' forms a launch's price reads
        (`emission.forms_of`)."""
        return compiler_params(approx_math=approx_math)

    def scoped(self, body, *allocations, streams, after_walks: tuple = (), over_rings: bool = False):
        """`body(*refs, streams=...)` with `allocations` scoped across the program's roles and its streams'
        (`streams`), and what it returns; with `after_walks`, allocations no walk reads, `body` takes `after`
        too (`after_walk.scoped`: over its rings' slots where the launch asks it, `over_rings`)."""
        if not after_walks:
            return self.program_scoped(body, *allocations, streams=streams)
        return after_walk.scoped(self, body, allocations, streams, after_walks, over_rings=over_rings)

    @abc.abstractmethod
    def program_scoped(self, body, *allocations, streams):
        """`body(*refs, streams=...)` with `allocations` scoped across the program's roles and its streams'
        (`streams`), and what it returns: the program's one scope (`scoped`'s)."""

    @abc.abstractmethod
    def roles(self, consumers: int, producer: int | None = None) -> handoffs.Schedule:
        """A program's roles: its `consumers` compute warpgroups ('consumer') and the producer's ('producer')
        where the family streams from a role of its own, lowered to `producer` registers a thread
        (setmaxnreg's least where None: a launch states more where its producer's issue loop holds more)."""

    def scheduled(self, consumers: int, consumer, producer, *, floor: int | None = None,
                  exclusive: bool = False, static_consumers: bool = False, issuer: Callable | None = None,
                  joined: handoffs.Joined = (), bodies: Mapping[str, Callable] | None = None,
                  producer_waits: bool = False):
        """The family's roles run (`role_schedule`, its producer at `floor`): `consumer(index)`, `producer()`,
        `issuer()` where it issues on a role (`Issuer.places_on_role`), each `joined` role's body by its name
        at its index (`bodies`: a correction warpgroup's, a launch's reducing warps'), `joined` the value its
        launch was sized by (`kernel`), a switch's branches where `exclusive`, a consumer's at a static index
        where `static_consumers`; the consumers' value. A joined role with no body, or a body of no joined
        role, is refused as it traces (row 9785). Where the launch's roles wait for themselves
        (`bodies.dependent`'s `roles`), each waits first (`bodies.role_waited`), a producer that
        `producer_waits` after the settled copies it issues ahead (`rings.loads`)."""
        bodies = {} if bodies is None else bodies
        named = {role.name for role, _ in joined}
        if named != set(bodies):
            raise ValueError(f"{self.name}'s joined roles {sorted(named)} and their bodies {sorted(bodies)} "
                             "differ: each role its launch was sized by runs its own body")
        schedule = self.role_schedule(consumers, floor, joined)
        # The producer and the issuer one unit each, of no index (`handoffs.Schedule.run`'s).
        units = {"producer": produced(producer), "issuer": issuer}
        bodies = {"consumer": consumer, **bodies,
                  **{name: lambda index, body=body: body() for name, body in units.items()}}
        return schedule.run(exclusive=exclusive, static="consumer" if static_consumers else None,
                            **{role.name: bodies[role.name] if role.name == "producer" and producer_waits
                               else role_waited(bodies[role.name]) for role in schedule.roles})

    def lifetimes(self, streams: Allocated, steps: int | None = None) -> tuple[tuple, tuple]:
        """A program's `streams` (`streams`') by lifetime (`resources.Scope`): those the program holds whole,
        and each walk's own where its walks scope their streams apart (`walks_scoped`), in no more slots than
        a walk's `steps` where they are known. The one statement of where a family's streams live, which
        the planner reads and its emission (`scoped`) allocates."""
        del steps
        return (streams,), ()

    @abc.abstractmethod
    def streams(self, blocks: dict, stages: int, consumers: int,
                multicast: tuple[str, ...] = (), swizzles: dict[str, int] | None = None,
                copies: dict[str, int] | None = None, gathered: tuple[str, ...] = (),
                joined: tuple[str, ...] = (), depths: dict[str, int] | None = None) -> Allocated:
        """The scoped allocations of a stream of each `blocks[name]` `(shape, dtype)` in `stages` slots read
        by `consumers` (`opened` once scoped): each stream `multicast` names one the programs of a cluster
        share, loaded once between them (`kernel`'s `cluster`); each `swizzles` names staged at its swizzle
        (`swizzle_for`; inference's own otherwise); each `copies` names a step's tile loaded in that many
        copies (`Pieces`; one otherwise); each `gathered` names a step's tile whose rows a table gathers (a
        family that gathers rows alone, `gathers_rows`); the streams `joined` names one barrier pair between
        them where a family's producer loads them by TMA a step at a time (`rings.joined`: sm90's), a family
        loading otherwise a pair a stream; a stream `depths` names in that many slots instead (sm90's, else
        `rings.one_depth`)."""

    @abc.abstractmethod
    def opened(self, allocated: Allocated, views: dict | None = None) -> Opened:
        """The streams of `streams`' allocations, scoped, by name; their `views` where the family's walk
        loads them (`viewed`: each a ref and the block indices of a step's tile in it)."""

    def fed(self, streams, views: dict, lo, hi, wg, *, refills: bool = True):
        """What a consumer's walk of steps `lo` to `hi` reads (`walk`'s `streams`), the walk's `first` its
        `lo`: on a layout with a producer, the streams, which its producer loads from `views` (`stream`);
        on one whose consumers feed them (`ConsumerFed.fed`), a `Feed`. Its rings fresh, one walk's a scope:
        a second walk on them counts its steps from its own first against barriers already past them."""
        del views, lo, hi, wg, refills
        return streams

    def walk_own[R](self, streams, views: dict, own: tuple, streamed: tuple, wg,
                    walk: Callable[..., R], *, between=None, counted=0, common: bool = False) -> R:
        """Consumer `wg`'s walk of its own steps `own` (`lo`, `hi`) among its program's `streamed` ones,
        `walk(streams, lo, hi, first)` its walk of steps `lo` to `hi` counted from `first`: on a layout with a
        producer, the steps before and after its own passed (`passed`, `between()` after each), which its
        partners read; on one whose consumers feed their rings (`ConsumerFed.walk_own`), every streamed step
        over its own feed (`fed`), a step none of its own masked by its step, `counted` turns past the rings'
        first (`after_walk.Decided`'s second pass); on one whose consumers run one pipeline together
        (`CpAsync.walk_own`), `common` states that every consumer's segments are the same steps, which keeps a
        pipeline a segment. Returns `walk`'s value."""
        del views, wg, common
        lo, hi = own
        first = streamed[0] - counted
        self.passed(streams, streamed[0], lo, first=first, between=between)
        walked = walk(streams, lo, hi, first)
        self.passed(streams, hi, streamed[1], first=first, between=between)
        return walked

    def run(self, allocated: Allocated, walk: Walk, interpret: bool, *, floor: int | None = None,
            once: Allocated | None = None) -> None:
        """`walk` on a program's roles: the producer's loads of its views into `allocated`'s streams (opened
        here) where the family has one, lowered to `floor` (`roles`), and its consumer's walk of them, fed by
        the producer or by its own loads (`fed`), its sums held across the walk and then read (`Walk.sums`,
        `Walk.read`). Its once streams (`Walk.once`) are `once`'s, one deep (`walked_once`): held apart from
        its rings where the family can (loaded once, acquired before the first step, given back after the
        last), each step reading them among its slots."""
        streams, views, held = self.walked_once(allocated, walk.views, once, walk.once)

        def consumer(wg):
            # Its streams' first loads, then its prologue's, in flight before it waits on its once streams.
            fed = self.fed(streams, views, 0, walk.steps, wg)
            stepped = walk.stepped(functools.partial(self.taken_once, held, walk.once, wg))
            carry, sums = self.walk(fed, stepped, walk.carry, walk.sums, interpret)
            released_once(held, 0)
            if walk.read is not None:
                walk.read(carry, sums)

        def producer():
            loaded_once(held, walk.once)
            self.stream(streams, views, 0, walk.steps)
            drain(held.values(), 1)

        self.scheduled(1, consumer, producer, floor=floor)

    def walked_once(self, allocated: Allocated, views: dict, once: Allocated | None, once_views: Mapping
                    ) -> tuple[Opened, dict, dict]:
        """A walk's streams opened with their `views` beside its once streams' (`once` with `once_views`): the
        opened streams, the views its walk loads, and the once streams it holds apart (their rings, by name).
        A family whose walk loads its own blocks (a pipeline's, a TPU core's) folds them into its walked
        streams (`folded`), each step's block the one block, which its walk loads as it loads the others."""
        if not once_views:
            return self.opened(allocated, views), views, {}
        if not self.walks_once:
            raise NotImplementedError(f"{self.name} walks no once streams (`walks_once`)")
        if once is None:
            raise ValueError("a walk's once streams take their allocations (`Transport.run`'s `once`)")
        return self.held_once(allocated, views, once, once_views)

    def held_once(self, allocated: Allocated, views: dict, once: Allocated, once_views: Mapping
                  ) -> tuple[Opened, dict, dict]:
        """`walked_once`'s streams where the walk has once streams: by default folded into its walked ones
        (`folded`), each step's block the one block, its view's at step zero (`loaded_once`'s)."""
        firsts = {name: (ref, lambda step, index=index: index(0))
                  for name, (ref, index) in once_views.items()}
        merged = {**views, **firsts}
        return self.opened(self.folded(allocated, once), merged), merged, {}

    def folded(self, allocated: Allocated, once: Allocated) -> Allocated:
        """`allocated` beside a walk's `once` streams, walked as they are (`walked_once`)."""
        raise NotImplementedError(f"{self.name} walks no once streams")

    def taken_once(self, held: dict, views: Mapping, wg, epoch=0) -> dict:
        """Consumer `wg`'s slots of the once streams its walk holds apart (`walked_once`'s) at turn `epoch`
        (a plain walk's one, 0; a persistent tile's, the active tiles before it: `RingFamily._tile_once`),
        acquired before its first step: loaded by the producer (`run`'s, `rings.loads`)."""
        del views, wg
        return {name: ring.acquire(ring.turn(epoch)) for name, ring in held.items()}

    @abc.abstractmethod
    def stream(self, streams, views: dict, lo, hi, *, again: "after_walk.Decided | None" = None) -> None:
        """The producer's loads of steps `lo` to `hi` from `views` (`opened`'s), where the family has one
        (`streamed`); with `again`, once more where its consumers take their walk again, turns running on."""

    def uniform(self, value: jax.Array) -> jax.Array:
        """`value`, a scalar every lane holds alike, read warp-uniform (`across.uniform`, row 7898)."""
        return value if launches.interpreting() else across.uniform(value)

    def decided_scratch(self, consumers: int) -> dict:
        """A decided walk's verdicts' allocations (`after_walk.Decided`), none where one consumer feeds."""
        return {} if consumers == 1 and self.feeds_itself else after_walk.verdicts(consumers)

    @abc.abstractmethod
    def persist(self, streams, tiles: tuple[int, ...], schedule: Callable, issue: Callable, finish: Callable,
                *, consumers: int, axis: str, outputs: tuple, interpret: bool, in_flight: int = 0,
                unrolled: bool = False, accumulators: tuple = (), producer: int | None = None,
                pingpong: bool = False, chunks: tuple[int, int] | None = None,
                once: Allocated | None = None, whole: bool = False, exchanged: bool = False,
                settled: frozenset = frozenset()) -> None:
        """A persistent kernel's tiles, the grid `tiles` spread over the launch's programs along `axis`, its
        streams (as `scoped` hands them) running on across them: `schedule(index)` gives a tile's
        `persistent.Scheduled`, whether it streams anything, its step count, each stream's view (`viewed`: a
        ref and the block indices of the tile's step `j`, from 0), what its consumers are given and its once
        streams' views (`Walk.once`'s, held one deep in `once`'s allocations, each tile's loaded once at its
        turn; a family whose walk loads its own blocks folds them as `run` does, `walked_once`). Each tile of
        each consumer role is issued, then finished, once for each value of `active`: `issue(index, tile,
        walk, active=...)` walks it by `walk(step, start, shapes, *, initial=None)` (a
        `persistent.PersistentWalk`, as `walk` does: `step` its one step function or its segments `(step, lo,
        hi)` from the tile's first step, a step's index the tile's own; where not active it takes none, its
        accumulators as they start) and returns the accumulators the walk returns (a `Walk`'s whole plan:
        `Walk.persisted`); `finish(index, tile, accs, store, active=...)` stores them by `store(output, value,
        ref, place)`, a consumer's `value` of output `output` (`outputs`' `(shape, dtype)`) to `ref` at
        `place`, `store_rows`' `(row_start, first, stored, column, most)` and, where the stored rows come in
        whole multiples, `least`. A family whose products a role of their own issues runs `issue` there and
        `finish` in its consumers; a register family runs both in each consumer. The family owns the loads,
        the step counter across tiles, the streams' drain, the outputs' staging and the stores' completion. A
        cluster's programs run the same tiles, `schedule` giving each the same `active`, `steps` and view of a
        multicast stream. `walk`'s `in_flight` and `unrolled` are its consumers'. `accumulators` are the
        shapes of the fp32 accumulators a tile's walk issues into, which a family holding them outside its
        consumers' registers allocates (tcgen05's tensor memory, read out by `Issuer.chunks`); a register
        family's walk carries its own. Its producer lowers to `producer` registers a thread (`roles`' floor,
        `resources.producer_floor` where None), the floor its launch plans with; a family without a producer
        role takes none. With `pingpong`, on a family that takes it (`takes_pingpong`), its two consumers take
        alternate tiles whole, their products in turn (`persistent.consumed`'s `turns`), each consumer's tile
        its own share (`gemm.tiling.Tiles.pingpong`). `whole` states, as the launch's tiling decides it, that
        every store `finish` makes is a whole tile from its window's first row (`first` 0, `stored` its rows):
        none shifts its window back from the output's end, so a family that would read such a window back
        before a store stages each output once (`output_staging`'s `whole`). `settled` names the streams it
        reads ahead of the launch's wait (`bodies.settled`), on a family that reads any (`settling`)."""

    @abc.abstractmethod
    def walk[C](self, streams, segments, start: C, shapes: tuple, interpret: bool, *,
                first: jax.Array | int = 0, in_flight: int = 0, initial: tuple | None = None,
                unrolled: bool = False, products: Sequence[Product] = (), deferred: Sequence[str] = (),
                drain: Callable | None = None) -> tuple[C, tuple[jax.Array, ...]]:
        """A consumer's walk of `segments`, each `(step, lo, hi)`, `step(index, slots, carry, accumulators)
        -> (carry, accumulators)` given each stream's slots (`Slots`, the streams' steps counted from
        `first`), from `start`, with fp32 accumulators of `shapes` its products issue into in place, zero
        or their `initial` values (in the accumulator's layout; None, zero). `in_flight` steps' products stay
        running past their step (0 or 1): their slots go back once they are done, a step later, so the next
        step's operands are waited for while they run. A ring's `unrolled` walk takes a rotation of its
        slots a trip, each step at a slot it knows (`rings.stepping`): for a step small beside its waits (a
        GEMM's), where a ring's slots are few. Its steps' declared `products` (`Product`) the family places:
        the right stream of each it issues `ahead` a step read early (`Slots.following`, `ahead_streams`), a
        product issued for the next step while this one's runs (tcgen05's logits in flight, row 5368), the
        mirror of `in_flight`'s late release, which it excludes; a family whose streams are no producer's
        rings issues none ahead. Its `deferred` streams' products a step late, the last step's its `drain`'s
        (`RingFamily._walked`). Returns the carry and the accumulators' values."""

    @abc.abstractmethod
    def passed(self, streams, lo, hi, *, first: jax.Array | int = 0, between=None) -> None:
        """A consumer's steps `lo` to `hi` it reads none of, each load awaited and released as a reading
        consumer's (counted from `first`); `between()` after each step."""

    @abc.abstractmethod
    def loaded(self, copies, *, issued: jax.Array | bool = True, axes: tuple | None = None) -> None:
        """Each `(view, ref, barrier)` copied whole into its shared-memory `ref` (its barrier one of
        `load_barriers`'); where `pads_loaded`, a 2-D `view` shorter than its swizzled `ref` along the
        leading axis copies its rows and zero-fills trailing rows (`gathered.load_padded`), issued by the
        whole calling warpgroup (so `issued` must be warpgroup-uniform, never an elected-thread predicate).
        Where `issued` is a role's own (a traced predicate), that role loads `ref` for every role that shares
        it and each caller awaits it; by default each caller loads its own. `axes`, each copy's launch axes
        as its tile holds them (`templates.axes.held`), say which of the accumulator's axes a vector follows,
        where a family stages its loads through registers in the accumulator's layouts (`mosaic_sm80.Mma`); a
        vector whose axes go unstated follows its columns."""

    def loading(self, copies, *, issued: jax.Array | bool = True, axes: tuple | None = None
                ) -> Callable[[], None]:
        """`loaded`'s copies issued here and awaited where the caller calls what this returns: a tile's side
        operands issued before its walk and awaited in its epilogue, their latency under its products (a
        gated down dX spent most of its time awaiting side loads issued after its walk). A family whose
        copies hold no completion apart from their issue (loads through registers) loads them here, its
        await nothing."""
        self.loaded(copies, issued=issued, axes=axes)
        return _nothing

    def load_barriers(self, count: int) -> pallas_core.ScratchShape:
        """The scoped allocation of `count` whole loads' completions (`loaded`'s barriers), which a program's
        allocations hold beside its streams (`scoped`, `resources.Scope`): a backend's own kind of scoped
        allocation (a GPU's barriers, a TPU's DMA semaphores)."""
        return plgpu.Barrier(num_barriers=count)

    def staging(self, name: str, shaped) -> dict:
        """The scoped allocations of each consumer's staging of each operand a tile reads whole (`shaped`:
        its tile's shape and its operand), one for each of up to two consumers, in the memory a program
        stages in (`staged_memory`), and the completion of its load (`loaded`'s barriers), as
        `{name}_smems` and `{name}_barriers`."""
        shaped = list(shaped)
        return {f'{name}_smems': [self.staged_memory((2, *shape), gmem.dtype) for shape, gmem in shaped],
                f'{name}_barriers': [self.load_barriers(2) for _ in shaped]}

    def staged_memory(self, shape: tuple[int, ...], dtype, swizzle: int | None = None):
        """A scoped allocation of `shape` in the memory a program stages tiles in: a GPU's shared memory, its
        rows at `swizzle` bytes (`staged`: the widest that fits where None, plain where `UNSWIZZLED`); a
        TPU's VMEM, which its compiler tiles."""
        return swizzling.staged(shape, dtype, swizzle)

    def meeting(self, consumers: int) -> plgpu.Barrier:
        """The scoped allocation two consumers `meet` at: two barriers of `consumers` arrivals each."""
        return plgpu.Barrier(num_arrivals=consumers, num_barriers=2)

    def turn_barriers(self, consumers: int, *, named: bool) -> pallas_core.ScratchShape:
        """The scoped allocation two consumers take their turns on the tensor cores at (`Turns`): two named
        hardware barriers of the pair where `named` (`plgpu.CtaBarrier`, numbered by the launch's lowering
        past every other named barrier it allocates, so no two of a kernel's users share one, within the
        block's 16), whose turn arrives and waits in one instruction; else `meeting`'s shared ones (an
        interpreted launch's)."""
        return plgpu.CtaBarrier(num_arrivals=consumers, num_barriers=2) if named else self.meeting(consumers)

    def meet(self, halves) -> None:
        """The two consumers wait for each other at `halves` (`meeting`'s), two barriers in turn: neither
        arrives at a barrier's next phase before the other has seen its last, however the meets fall (the
        interpreter's invariant, and the hardware's parity waits)."""
        for barrier in (halves.at[0], halves.at[1]):
            plgpu.barrier_arrive(barrier)
            plgpu.barrier_wait(barrier)

    def schedule(self, consumers: int) -> pallas_core.ScratchShape:
        """The scoped allocation of `consumers`' turns on the tensor cores (`turn`): one barrier each of
        them arrives at (a TPU core's, one role a core, a semaphore it never signals)."""
        return plgpu.Barrier(num_arrivals=consumers)

    def turn(self, schedule, consumers: int, *, arrive: bool = True, wait: bool = True) -> None:
        """A consumer's turn on the tensor cores through `schedule` (`schedule`'s allocation), where a
        program has more than one: its arrival unless not `arrive`, then its wait for its partner's unless
        not `wait` (FlashAttention-3's ping-pong of products and softmax)."""
        if consumers > 1 and arrive:
            plgpu.barrier_arrive(schedule)
        if consumers > 1 and wait:
            plgpu.barrier_wait(schedule)

    def exchange(self, consumers: int) -> list:
        """An exchange's allocations (`Exchange`), which its launch scopes and its price counts alike: its
        staged tiles' and its reads' named hardware barriers of `consumers` arrivals each (`plgpu.CtaBarrier`,
        no byte of shared memory, which the lowering numbers past every other named barrier of the kernel
        and the interpreter meets as it does a shared barrier's arrival and wait)."""
        return [plgpu.CtaBarrier(num_arrivals=consumers), plgpu.CtaBarrier(num_arrivals=consumers)]

    def output_staging(self, outputs: tuple, consumers: int, chunks: tuple[int, int] | None = None, *,
                       whole: bool = False) -> list:
        """The shared memory `persist` stages each of `outputs` (`(shape, dtype)`, a tile's) in, which a
        template's allocations count as its own (`resources.Scope`): the whole tile, where a family stages
        it whole, which takes no `chunks` (chunk columns and buffers, `stores.output_staging`'s `staging`).
        `whole`, `persist`'s: every store of the launch a whole tile from its window's first row, which its
        tiling decides; a family staging no window it reads back stages the same either way."""
        del consumers, whole
        return [plgpu.SMEM(shape, dtype) for shape, dtype in refuse_staging(self, chunks, outputs)]

    def persist_scratch(self, consumers: int, rewrites: tuple[int, ...] = (), *,
                        pingpong: bool = False, exchanged: bool = False) -> tuple[tuple, int]:
        """What `persist` scopes in shared memory besides its outputs' staging, which a template's allocations
        count (`resources.Scope`): its barriers (with `rewrites`, each rewritten ring's slots' publish
        barriers, by its slot count: `persist`'s `prepared`; with `pingpong`, its consumers' turns,
        `turn_barriers`') and its address words (`resources.Scope.addresses`); none else where its
        accumulators live in registers, nor where its partials move as its threads' loads and stores
        (`exchanged`: `RingFamily`'s bulk exchange scopes its barriers)."""
        del rewrites, exchanged
        self.pingponged(pingpong)
        return ((self.turn_barriers(consumers, named=True),) if pingpong else ()), 0

    def settling(self, settled: frozenset) -> None:
        """Refuse `settled` streams on a family that reads none ahead of its launch's wait (`reads_settled`):
        its loads are its consumers' own, or its load warps' its own `persist` walks."""
        if settled and not self.reads_settled:
            raise NotImplementedError(f"{self.name} reads no stream ahead of its launch's wait")

    def pingponged(self, pingpong: bool) -> None:
        """Refuse `pingpong` on a family that takes none (`takes_pingpong`): a consumer-fed ring's partner
        would wait on loads no one issues past the primed stages, and tcgen05's accumulators turn by tile."""
        if pingpong and not self.takes_pingpong:
            raise ValueError(f"{self.name} takes no ping-pong: its consumers share each tile")

    def published(self) -> None:
        """A consumer's writes to shared memory made visible to the readers that read it asynchronously
        (warpgroup MMA, TMA), before any of them reads it: a family whose products read shared memory
        through its consumers' own loads (mma.sync's) has nothing to publish."""
        plgpu.commit_smem()

    def stage_output(self, value: jax.Array, smem) -> None:
        """Write an epilogue tile `value` into `smem` in its dtype (unoptimized on cp.async where
        layout inference rejects narrow decode tiles, row 5272)."""
        smem[...] = value.astype(smem.dtype)

    @abc.abstractmethod
    def stored(self, parts, views, *, smem, wait: bool = True) -> None:
        """Each of `parts` (a register array or `StagedWriter`) written whole to its view of `views`, through
        `smem` where the family stores so. Unless `wait`, the last copy out of `smem` stays in flight as the
        next work overlaps it, and the caller owns `smem`'s reuse: it waits (`store_wait`) before writing
        `smem` again, an earlier deferred store's or an add's (`added`) reads of it included, so stores into
        other tiles stay in flight past the call (`store_wait(stores - 1)` keeps one a tile). A call of
        several parts still waits for each part's reads, every earlier store group with it, before writing the
        next."""

    def store_wait(self, pending: int) -> None:
        """Waits until at most `pending` of this thread's deferred stores (`stored(wait=False)`) still read
        their shared tiles: a family that stores through registers has none."""
        del pending

    def kept(self, parts, views, interpret: bool, *, smem) -> None:
        """Each of `parts` written to its view of `views` in global memory for the program's own loads to read
        back later (`tile_of`, a walk's table of memories): stored whole (`stored`, waited), its writes
        visible to the warpgroup's loads past it (`visible`), its threads past them (`synced`); a thread
        reads back what another wrote."""
        self.stored(parts, views, smem=smem)
        self.visible(interpret)
        synced(interpret)

    def visible(self, interpret: bool) -> None:
        """The program's completed stores to global memory visible to its own loads: a family that stores
        through its threads' writes needs nothing."""
        del interpret

    @abc.abstractmethod
    def added(self, value: jax.Array, view, interpret: bool, *, smem, pending: int = 0) -> None:
        """`value` added into its view (fp32, in global memory) through `smem` (a chunk of its columns at a
        time where `smem` is narrower, `chunked`), atomically against every other role's adds into it;
        interpreted, a read and a write of the view, atomic against other programs' alone (the interpreter
        runs a program's roles at once and a grid's programs in turn). `smem` (`added_staging`'s) is written
        once at most `pending` of the program's earlier adds may still be reading theirs (each through a
        buffer of its own), 0 its own add's last."""

    def added_staging(self, shape: tuple[int, ...]):
        """A scoped fp32 staging of `shape` for `added`'s adds into global memory: the family's own."""
        return self.staged_memory(shape, jnp.float32)

    def partials_ready(self, shape: tuple[int, ...], interpret: bool):
        """The semaphores of `shape` a tile's partials are signalled on across programs (`fixed_up`); none
        interpreted, where the programs' order stands in for them (`tail.ordered`)."""
        return None if interpret else pl.get_global(plgpu.SemaphoreType.REGULAR(shape))


def whole_products(issuer: Issuer, support: Support | None) -> None:
    """Refuses a product of a `support` (`Issuer.products`') on `issuer`, whose instructions take
    its products whole (`Issuer.term_tile` None)."""
    if support is not None:
        raise NotImplementedError(f"{type(issuer).__name__} issues its products whole, none of a support")


class Turns(NamedTuple):
    """Two consumers' turns on the tensor cores (FlashAttention 3's warp-scheduler barriers, CUTLASS's
    ping-pong), at `barriers` (`Family.turn_barriers`'): consumer `consumer` takes its turn at its own
    barrier, which its arrival and its partner's open (`take`), before it issues its products, and opens its
    partner's after (`give`), so the two issue in turn and each one's softmax or epilogue runs under the
    other's products; a turn it passes takes and gives alike (`passed`). Consumer 1 opens consumer 0's first
    turn (`start`), and the consumer whose turn is next takes it once more past the last (`end`: consumer 0
    where the turns came in pairs), so no barrier ends with an arrival pending. `named`: the barriers named
    hardware ones (a turn one BAR.SYNC, a hand-off one BAR.ARRIVE), where shared ones take a phase load, a
    fence, an atomic arrival and a polling loop each; else shared ones (`meeting`'s, an interpreted launch's).
    """

    family: "Family"
    barriers: Any
    consumer: jax.Array | int
    named: bool

    def _met(self, at, *, wait: bool = True) -> None:
        if self.named:
            (plgpu.barrier_arrive_and_wait if wait else plgpu.barrier_arrive)(self.barriers.at[at])
        else:
            self.family.turn(self.barriers.at[at], 2, wait=wait)

    def take(self) -> None:
        self._met(self.consumer)

    def give(self) -> None:
        self._met(1 - self.consumer, wait=False)

    def passed(self) -> None:
        self.take()
        self.give()

    def start(self) -> None:
        pl.when(self.consumer == 1)(lambda: self._met(0, wait=False))

    def end(self, next_consumer: jax.Array | int = 0) -> None:
        pl.when(self.consumer == next_consumer)(self.take)


class Family[Allocated, Opened, Accumulator](Issuer[Accumulator], Transport[Allocated, Opened]):
    """An instruction family's bundle (design §6, one mainloop per overlap structure): an issuer and its
    accumulator home (`Issuer`) composed with an execution policy (`Transport`), so a mainloop holds no
    instruction, layout or barrier of its own. A policy is a family whose issuer half the issuer composed with
    it gives, its walks reading that issuer's home (`ring_family.RingFamily`, `ConsumerFed`,
    `mosaic_sm80.CpAsync`); a bundle composes the two (`mosaic_sm90.Wgmma`: `WgmmaIssuer` on a
    `ring_family.RingFamily`). It holds what both halves read: its name, compute roles (`consumers`), register
    step, shared memory, tiles' column unit and depths, a register value's way to a product (`staged`) and the
    programs a multiprocessor holds (`programs`). Generic in its streams' allocations (`Allocated`,
    `streams`'), its opened streams (`Opened`, `opened`'s) and the accumulator its products issue into in
    place (`Accumulator`: a warpgroup accumulator ref, or a register array)."""

    name: str

    def vector_unit(self, dtype) -> int:
        """The elements a side vector's block along its axis is whole numbers of: any its transport copies
        (`copies_vectors`), else its issuer's role rows, in whose row tiles a vector read from global memory
        loads (ns-regs: a 32-element depth vector on sm86 failed to cast to the 64-row layout)."""
        return 1 if self.copies_vectors else self.role_rows

    consumers: int
    """The compute roles a program may take (sm90 two warpgroups, sm80 one)."""

    @property
    def shared_consumers(self) -> int:
        """The most compute roles a launch may name (`consumers` where its derivation picks its own): a
        cp.async family's two over one collective pipeline (`mosaic_sm80.CpAsync`), more than it derives."""
        return self.consumers

    def shares(self, blocks: Callable[[], dict], consumers: int) -> bool:
        """Whether `consumers` split each copy of a walk over `blocks()` a share each: any, none copying."""
        return True

    def for_generation(self, generation_name: str) -> "Family":
        """The bundle as a device of `generation_name` runs it (`bundles.groups`, its composition for that
        device): itself, where nothing of it is measured per device."""
        del generation_name
        return self

    holds_keys = False
    """Whether its programs hold a block of keys, a key a row, and walk the queries a tile a step (a
    keys-first placement's, `placed.KEYS`); every other family's hold queries and walk the keys
    (`held_walked`)."""

    turns = 1
    """The accumulator turns its tiles take: one, its consumers store a tile once its products are done;
    two, a tile's epilogue reads one turn while the next tile's products fill the other (`Tcgen05Rings`)."""

    @property
    def register_step(self) -> int:
        """The allocator's registers per thread in one step (`multiprocessor.Multiprocessor.register_step`,
        setmaxnreg's eight-register granularity). A compile gate tests admits at their actual cap, refusals
        one such step below it."""
        return resources.facts().register_step

    @abc.abstractmethod
    def column_unit(self, dtype) -> int:
        """The columns a tile's width steps by for operands of `dtype`: the swizzle a block's rows are
        staged in, or the row its stores lay over a role's threads."""

    def staged_column_unit(self, dtype) -> int:
        """The columns a tile's width may step by for operands of `dtype` where its derivation offers it a
        narrower width than its step (`column_unit`): the narrowest block its streams stage whole; its step
        unless the family stages narrower."""
        return self.column_unit(dtype)

    @abc.abstractmethod
    def depths(self, dtype) -> tuple[int, ...]:
        """The depths a step may take for operands of `dtype`, widest first: the swizzles its products
        read a block's rows at."""

    def _store_staged(self, value: jax.Array, buffer) -> None:
        # Mosaic GPU brackets an optimized store with the warpgroup's barriers itself.
        buffer[...] = value.astype(buffer.dtype)

    def formed(self, value: jax.Array, count: int, interpret: bool) -> tuple[jax.Array, ...]:
        """fp32 `value`'s `count` bf16 parts (`product.formed`), natively each saturating one in the family's
        register layout a pair an instruction (`inline_forms.satfinite_bf16`), the same bits; a family of no
        register layout (a TPU core's, `mosaic_tpu.MxuIssuer`) forms them portably."""
        if interpret:
            return product.formed(value, count)
        narrowed = functools.partial(inline_forms.satfinite_bf16, layout=self.layout)
        return product.formed(value, count, narrowed)

    def staged(self, value: jax.Array, buffer) -> Ref:
        """`value` in the shared-memory tile `buffer`, in its dtype, for a product to read: a register
        operand's way to an MMA. Mosaic GPU brackets a store with the warpgroup's barriers (its automatic
        barriers), so every warp's reads of `buffer` are done before it and its writes seen after; the
        family publishes them to its asynchronous readers (`published`), at once or, within
        `staged_together`, with the block's others as it ends."""
        self._store_staged(value, buffer)
        if not _STAGING.get():
            self.published()
        return buffer

    @contextlib.contextmanager
    def staged_together(self) -> Iterator[None]:
        """Within the block, each tile `staged` is stored unpublished, and all of them published once as it
        ends (`published`): one fence for a step's every staged buffer where each took its own (a B200's
        Kimi Linear intra walk staged 18 a step, their fences 5.7k of a warp's 85.1k cycles). No product
        issues within it (`issuing`). Each store keeps its own barriers, the fork dropping one that repeats
        the one before it (`core._drop_repeated_barriers`): stores in a row meet once between each two."""
        token = _STAGING.set(True)
        try:
            yield
        finally:
            _STAGING.reset(token)
        self.published()

    def converted(self, codes, into, interpret: bool, *, row_scale: jax.Array | None = None) -> Ref:
        """A stage of quantized codes (`codes`, int8 or an FP8 in shared memory, `[rows, depth]`, a consumer's
        rows) as the tile a product reads (`into`, a shared tile of its 16-bit dtype): each code cast
        exactly, each row scaled by `row_scale` (fp32 `[rows]` in registers, a per-token scale) in fp32
        before its one rounding, written and published as `staged` writes a register operand."""
        if not converts(codes.dtype):
            raise ValueError(f"this device converts no {jnp.dtype(codes.dtype).name} codes in registers "
                             "(`converts`)")
        if interpret:
            value = _decoded_codes(codes[...], codes.dtype)
            into[...] = (value if row_scale is None else value * row_scale[:, None]).astype(into.dtype)
            return into
        # Accumulator layout (`as_row`, no 8-bit ldmatrix). Chunk by the 8-bit swizzle width via
        # `column_spans` so staged widths past 256 (e.g. 320, 448) never overrun `pl.ds` (rows 5449, 10140).
        chunk = swizzling.swizzle_columns(codes.dtype, swizzling.SWIZZLE_BYTES)
        scale = None if row_scale is None else self.as_row(row_scale)[:, None]
        for first, count in column_spans(codes.shape[1], chunk):
            span = pl.ds(first, count)
            loaded = plgpu.load(codes.at[:, span], layout=self.layout, optimized=False)
            value = _decoded_codes(loaded, codes.dtype)
            value = value if scale is None else value * scale
            plgpu.store(into.at[:, span], value.astype(into.dtype), optimized=False)
        self.published()
        return into

    def programs(self, consumers: int, registers: int | None = None, producer: int | None = None,
                 joined: handoffs.Joined = ()) -> int:
        """The most programs of one launch a multiprocessor's registers hold at once, each `consumers`
        consumer roles holding `registers` (None: the family's budget, `registers`) beside a producer
        lowered to `producer`: at warpgroup MMA's budget, one, its consumers raised to the register file's
        share beside its producer (`resources.consumer_registers`). Each stages its share of the
        multiprocessor's shared memory (`resources.program_shared`), which may hold no tile at that many."""
        return resources.register_programs(self, consumers, registers, producer, joined)

    def fixed_up(self, summed, partials, ready, program, first, gathered, store,
                 combine=operator.add, firsts=None, slot=None, exchange=None) -> None:
        """A consumer's share of a tile that programs `first` to `gathered` (exclusive) each walk a part of (a
        balanced tail's, `tail.Tail`; a split walk's), `summed` from this program's steps: left in `partials`
        (each program's, this consumer's; the tile's first program's in `firsts` where given, a balanced
        tail's program first in one tile having left its partial of the tile before in its own slot), and the
        program that arrives last at the tile's counter (`arrived`, on `ready`'s semaphore of its last
        program, `partials_ready`) combines every partial in the programs' order, the same sum whichever
        arrives last, and stores it (`store`), reading as many partials as `across.MERGED_REGISTERS` holds
        before combining them, so their reads wait together, and a partial past it a slice of its widest
        leaf's columns at a time (`across.merge_spans`). No program waits on another, which the GPU may never
        have scheduled (row 4732). `combine(running, partial)` is the algebra's merge of two partials of one
        tile (a sum's addition by default; a split walk's softmax merge, a scan's composition), separable over
        the widest leaf's columns, which the work's declaration supplies. `summed` may be a pytree (a merge's
        partial of several leaves), `partials` then a ref a leaf, in its structure. Interpreted (`ready`
        None), the tile's first program combines, which the interpreter walks after every other
        (`tail.ordered`). `partials` and `firsts` are a workspace, a slot written only where programs share a
        tile, in a launch's declared output whose other slots its segments zero (`gemm.mosaic_gpu._workspace`,
        `tail.clear`). `slot`, where given, is the tile's own slot of `firsts` (a balanced tail's,
        `tail.Tail.segment`: a slot a tail tile, not a program), which its first program writes and its
        combiner reads; the first program's index elsewhere. `exchange`, a consumer's buffers its family moves
        a partial through in bulk (`moved_partials`), the same handoff."""
        opening = partials if firsts is None else firsts
        opened = first if slot is None else slot
        moved = self.moved_partials(summed, partials, opening, opened, first, gathered, store, combine,
                                    interpret=ready is None, exchange=exchange)
        if moved is not None:
            # Its partials moved by its family (`moved_partials`: in bulk, or a chunk of tensor memory at a
            # time), the same handoff below.
            self._handed_over(summed, partials, opening, opened, first, gathered, program, ready, store,
                              *moved)
            return

        def left_whole(refs, at) -> None:
            # Unoptimized: a partial's leaf may move less than a cache line (a 16-row decode's statistics,
            # 64 bytes), which an optimized global transfer refuses.
            jax.tree.map(lambda leaf, ref: plgpu.store(ref.at[at], leaf, optimized=False), summed, refs)

        def read(refs, other, column=0, width=None):
            # The partials' structure read off the running value's: a ref may itself be a tree; the widest
            # leaf's slice of `width` columns from `column` alone where the merge is sliced. A tile's partial
            # is read in its accumulator's layout (`layout`), as the running value holds it: a load of no
            # layout left an A100's two-by-two warps' accumulator (mma.sync's m_warps 2, a 128 x 128 tile
            # of a balanced tail) no layout its combine satisfies.
            tree = jax.tree.structure(summed)
            loaded = [plgpu.load(ref.at[other] if place != widest or width is None
                                 else ref.at[other, :, pl.ds(column, width)], optimized=False,
                                 **({"layout": self.layout} if place == widest and len(ref.shape) == 3
                                    else {}))
                      for place, ref in enumerate(tree.flatten_up_to(refs))]
            return jax.tree.unflatten(tree, loaded)

        # A partial's registers a thread: a tile's words over the role's threads, a row vector's in the
        # accumulator's row layout (`row_registers`), as the statistics of a split decode's merge.
        held = sum(self.row_registers(leaf.shape[0], leaf.dtype) if leaf.ndim == 1
                   else -(-leaf.size * leaf.dtype.itemsize // (4 * resources.THREADS))
                   for leaf in jax.tree.leaves(summed))
        ahead = max(1, across.MERGED_REGISTERS // held)
        # A partial past what a merge reads ahead (a GEMM tile's) is merged a slice of its widest leaf's
        # columns at a time, its other leaves (a softmax merge's row statistics) read whole each slice, so the
        # running value and one slice are live, not two whole tiles (`across.merge_spans`).
        widest, spans = across.merge_spans(summed, held, self.sliced_columns)

        def combined(running) -> None:
            def merged(chunk, running):
                # A chunk's partials read before any is combined, a read past the last partial reading the
                # last again, left out of the sum: the order stays the programs'. Each slice of the widest
                # leaf merged apart; a merge is separable over its columns, so every slice's other leaves are
                # the same and the last's are kept.
                start = first + 1 + chunk * ahead
                others = [jnp.minimum(start + i, gathered - 1) for i in range(ahead)]
                parts = []
                for column, width in spans:
                    value = running if width is None else across.sliced(running, widest, column, width)
                    reads = [read(partials, other, column, width) for other in others]
                    value = combine(value, reads[0])
                    for i, partial in enumerate(reads[1:], 1):
                        value = selected(start + i < gathered, combine(value, partial), value)
                    parts.append(value)
                return parts[0] if len(parts) == 1 else across.joined(parts, widest)

            store(lax.fori_loop(0, (gathered - first - 1 + ahead - 1) // ahead, merged, running))

        self._handed_over(summed, partials, opening, opened, first, gathered, program, ready, store,
                          left_whole, lambda: combined(read(opening, opened)))

    @staticmethod
    def _handed_over(summed, partials, opening, opened, first, gathered, program, ready, store, left,
                     merged) -> None:
        """`fixed_up`'s handoff, its partials written by `left(refs, at)` and merged by `merged()`: a tile one
        program walks stores alone; a shared tile's programs each leave a partial, every write of it before
        the program's one arrival at the tile's counter (`across.arrived`'s release), and the last to arrive
        merges them after it (its acquire before any read of another's)."""
        pl.when(gathered - first == 1)(lambda: store(summed))

        @pl.when(gathered - first > 1)
        def _():
            pl.when(program != first)(lambda: left(partials, program))
            pl.when(program == first)(lambda: left(opening, opened))
            # Interpreted, a shared tile's first program walked last (`tail.ordered`) and merges every partial
            # after its own; else the last to arrive merges, the first program's partial read back from its
            # slot by any last arriver: selected against its own value, both stayed live through the merge
            # (past the register limit at a 128 x 256 dW tile).
            last = (program == first) if ready is None else across.arrived(ready.at[gathered - 1],
                                                                         gathered - first) == 1
            pl.when(last)(merged)

    def moved_partials(self, summed, partials, opening, opened, first, gathered, store, combine, *,
                       interpret: bool, exchange) -> tuple[Callable, Callable] | None:
        """How `fixed_up` moves a tile's partials in bulk through `exchange` (`stores.PartialBuffers`): its
        writer of a program's partial into a slot (`left(refs, at)`) and its last arriver's merge and store
        (`merged()`); None where its threads' loads and stores move them (no exchange, or a family moving none
        so, `RingFamily.bulk_exchange`'s)."""
        del summed, partials, opening, opened, first, gathered, store, combine, interpret, exchange
        return None

    def scoped(self, body, *allocations, streams, products: tuple | None = None, **after):
        """`Transport.scoped` (`after`), and with `products`, `(consumers, widths, lefts)`, the issuer's
        product scratch beside `allocations`, `body` within it (`products_in`; `product_held` its account)."""
        scratch = () if products is None else self.product_scratch(*products)
        if not scratch:
            return super().scoped(body, *allocations, streams=streams, **after)

        def within(*refs, **named):
            with self.products_in(refs[-1]):
                return body(*refs[:-1], **named)

        return super().scoped(within, *allocations, scratch, streams=streams, **after)


def unscaled(parts) -> None:
    """A product's parts issued in place take no power of two back (bf16's, `cotangent_parts`): none a
    `product.Scaled`."""
    if any(isinstance(part, product.Scaled) for part in parts):
        raise NotImplementedError("a scaled part's product is no in-place accumulation (fp16's)")


def unscaled_part(part) -> jax.Array:
    """`unscaled` of one part taken as it is formed: its operand."""
    unscaled((part,))
    return part
