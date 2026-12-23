"""Shared Mosaic kernel launch, roles, memory and synchronization.
A Family combines the instruction issuer with its loader and accumulator storage.
The template owns its arithmetic, producer dependencies and program grid.
"""

import abc
import contextlib
import contextvars
import dataclasses
import functools
import operator
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, ClassVar, NamedTuple

import jax
from jax import lax, numpy as jnp
from jax._src.pallas import core as pallas_core
from jax._src.state import types as state_types
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import utils as mgpu_utils
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.experimental.xla_metadata import set_xla_metadata

from dew import _cache, _records
from dew._rime.facts import Stated
from dew.algebra import bits
from dew.nn import derivative_kinds, derivatives
from dew.nn.kernels import generation, launches
from dew.nn.kernels.templates import (
    across,
    after_walk,
    block_reads,
    bodies,
    compiling,
    emission,
    exponentials,
    handoffs,
    inline_forms,
    outputs,
    product,
    refusals,
    resources,
    sass,
    swizzling,
)
from dew.nn.kernels.templates.bodies import role_waited
from dew.nn.kernels.templates.issuer import STAGING, Issuer, Product
from dew.nn.kernels.templates.product import Support
from dew.nn.kernels.templates.rings import CLUSTER, Ref, drain, loaded_once, produced, released_once
from dew.nn.kernels.templates.stores import Output, column_spans, written
from dew.nn.kernels.templates.walks import Walk
from dew.telemetry.instrumentation import MODEL_FLOPS


def compiler_params(*, approx_math: bool = False, reduction_scratch: int = 0,
                    resident: int = 1) -> plgpu.CompilerParams:
    """A mainloop's compiler parameters: Mosaic GPU's warpgroup lowering, whose arrays are a warpgroup's, and
    with `approx_math` the hardware's approximate exponential and reciprocal (ex2.approx). A block's
    warpgroups reduce at once, so each takes its own scratch: a consumer's planned reductions its share of the
    kernel's allocations (`Family.column_sums`), the implicit ones its arithmetic forms (a unit row a hook
    slices) an equal share of `reduction_scratch` bytes, which Mosaic GPU splits between the block's
    warpgroups; with none, such a reduction fails to lower rather than share one. `resident`, the programs a
    multiprocessor holds at once, caps each thread's registers so that many fit its register file
    (`min_blocks_per_sm`, nvvm.minctasm); at one, ptxas takes up to 255."""
    return plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Warpgroup, approx_math=approx_math,
                                reduction_scratch_bytes=reduction_scratch, min_blocks_per_sm=resident)


def cluster_index(cluster: int) -> jax.Array | int:
    """This program's index among its cluster's `cluster` programs (`CLUSTER`): 0 alone."""
    return lax.axis_index(CLUSTER) if cluster > 1 else 0


def _nothing() -> None:
    """An await with nothing in flight (`Family.loading`'s, where its copies completed at their issue)."""


def kernel(entry, *, out_type, grid: tuple, grid_names: tuple, warpgroups: int | None,
           interpret, family: str, compiled: plgpu.CompilerParams, name: str | None = None,
           scratch: tuple = (), cluster: int = 1, cost: pl.CostEstimate | Stated | None = None,
           model_flops: int | None = None, prefetched: Callable | None = None, roles: bool = False,
           model: resources.RegisterModel | None = None, emulated: exponentials.Emulation | None = None,
           settled: tuple[int, ...] = (), aliases: tuple[tuple[int, int], ...] = ()) -> Callable:
    """Build and check a per-shard Mosaic GPU launch. Warpgroup programs name their thread
    axis even at size one. A single consumer using the lane-level pipeline has no such axis
    (`warpgroups=None`). Only native launches need the compiler's cost and register model. `emulated` splits
    its body's exponentials over the special-function units and lanes (`exponentials.Emulation`).
    `settled`, the places among its call's operands of those it reads ahead of its wait
    (`compiling.settled_declared`). Each `aliases` pair names an operand and output
    sharing storage as in `launches.kernel`."""
    from dew.nn.kernels.templates import launch_names

    axes: dict = {} if warpgroups is None else {"num_threads": warpgroups, "thread_name": "wg"}
    if cluster > 1:
        axes.update(cluster=(cluster,), cluster_names=(CLUSTER,))
    if not interpret:
        _cache.keep_lowerings()
    launched = bodies.dependent(entry, interpret, prefetched=prefetched, roles=roles)
    took = launch_names.named(name, model=model, carried=refusals.launch_tracing())
    built = launches.kernel(launched, name=name or family, out_type=outputs.structs(out_type), grid=grid,
                            grid_names=grid_names, scratch_types=scratch, compiler_params=compiled,
                            interpret=bodies.interpreted(interpret), kernel_name=took,
                            cost_estimate=emission.built_with(cost), input_output_aliases=dict(aliases),
                            **axes)
    built = built if emulated is None else exponentials.split_launch(built, *emulated)
    counting = None if model is None else model.counting(took)
    return checked(built if interpret else emission.costed(built, cost, counting), name or family,
                   compiled.min_blocks_per_sm, model_flops, moves=model is None or model.moves,
                   out_type=out_type, took=took, settled=settled)


def model_declared(model_flops: int | None) -> dict[str, str]:
    """The frontend attribute a launch's call declares `model_flops` in, the model's share of the work its
    cost states (`instrumentation.MODEL_FLOPS`, which Dew's FLOP count reads); none where it states none."""
    return {} if model_flops is None else {MODEL_FLOPS: str(model_flops)}


def checked(built: Callable, kernel: str, resident: int = 1, model_flops: int | None = None, *,
            moves: bool = True, out_type=None, took: str | None = None,
            settled: tuple[int, ...] = ()) -> Callable:
    """Keep the call's metadata and role budget with its launch. In-place updates of two
    equal zero refs need a single stacked buffer so XLA cannot alias the outputs (row 3180). The roles its
    schedule moves registers for (`bodies.MOVED`) are its kernel's, by its traced name `took`
    (`sass.moved_roles`). The operands it reads ahead of its wait are declared on its call
    (`compiling.settled_declared`)."""
    from dew.nn.kernels.templates import launch_names

    declared = {**model_declared(model_flops), **compiling.settled_declared(settled)}

    def launch(*operands):
        kinds = [(a.shape, a.dtype) for a in map(jax.typeof, operands)
                 if isinstance(a, state_types.AbstractRef)]
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"{kernel} adds into two refs of one shape and dtype ({kinds}): XLA may take "
                             "their zeros for one value and pass one buffer for both (row 3180); stack them "
                             "into one ref (`stacked.zeros`)")
        stated = {**declared, **launch_names.launch_declared(), **outputs.declared(out_type, operands)}
        metadata = set_xla_metadata(**stated) if stated else contextlib.nullcontext()
        moved: dict[int, set[str]] = {}
        with (metadata, _records.scoped(bodies.RESIDENT, resident), _records.scoped(bodies.MOVES, moves),
              _records.scoped(bodies.MOVED, moved)):
            made = built(*operands)
        if moved and took is not None:
            sass.moved_roles(took, moved)
        return made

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


ROLE: contextvars.ContextVar[int] = _cache.outside_pricing(contextvars.ContextVar("role", default=0))
"""The consumer role a program's code is built for (`per_role`'s static index, the first where one role
runs): the role's own share of what the program holds a role each (`Issuer.product_scratch`)."""


def per_role(index: int | jax.Array, roles: int, run: Callable[[int, int | jax.Array], None]) -> None:
    """`run(role, index)` for the role `index` names among `roles` (a static one alone), each built at its
    static index (`ROLE`): Mosaic GPU slices swizzled tiles at static columns (a traced one spilled)."""
    def built(role):
        with _records.scoped(ROLE, role):
            run(role, index)

    if isinstance(index, int):
        built(index)
        return
    for role in range(roles):
        pl.when(index == role)(functools.partial(built, role))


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


def stepped(segments) -> tuple:
    """A walk's `segments`, each `(step, lo, hi)`, each step taking its index through a marked call of a walk
    step (`step_index`): the one place a family's walk states its steps, which a count of its work by
    emission reads (`emission`), whatever loop or rotation holds a step."""
    return tuple((functools.partial(_marked_step, step, step_index), lo, hi) for step, lo, hi in segments)


def _marked_step(step: Callable, marked: Callable, index, *rest, **keywords):
    return step(marked(index), *rest, **keywords)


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

    name: ClassVar[str]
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

    claims_tiles: bool = False  # whether its `persist` may claim tiles as it runs (`persistent.claiming`)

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

    gathering_consumers: int | None = None
    """The most consumers a gathered walk's copies take a step's rows by (`gathers_for`): mma.sync's one, its
    warpgroup's cp.async copies a consumer's rows (`mosaic_sm80._Gathered`); None where any count's do."""

    def gathers_for(self, consumers: int) -> bool:
        """Whether a walk of `consumers` gathers a step's rows from a table (`gathers_rows`, within
        `gathering_consumers`): the one statement `streams`' `gathered` and a derivation's pages read."""
        most = self.gathering_consumers
        return self.gathers_rows and (most is None or consumers <= most)

    bounds_entries: bool = False
    """Whether its gathered rings read a step's table entries within the table (`rings.Rows.window`, an entry
    past it read at its last, each entry's run its quotient by its slots, `rings.Rows.slots`): tcgen05's load
    warps' (`gathered.Committed`), so a gather's table reaches its launch as given
    (`mosaic_gpu._row_table`). Not cp.async's producers (`gathered.Ring`, mma.sync's walk), whose threads
    index plain loads at their rows' entries, a clamp and a quotient each beside its copies: an H100's
    gathered input gradient's producer spilled past setmaxnreg's least with one; their tables extended to
    every tile's rows."""

    gathers_four_rows: bool = False
    """Whether its gathered rings fill a step's rows by TMA's four-row gathers (`cp.async.bulk.tensor...
    tile::gather4`: tcgen05's load warps', `gathered.Committed`), each instruction four rows of a row's
    swizzled 128-byte piece: a step's instructions (`pricing.step_gathers`) priced at the die's measured
    gather fact (`targets.GpuTarget.gather_latency`), an overlapped unit of the step beside its products and
    shared reads; none where the die states none, or the family gathers otherwise (cp.async's rows)."""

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

    load_completions: bool = True
    """Whether a staged side load needs a completion per copy. Register loads finish at issue."""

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
        (`block_reads.fresh_index`, a read the compiler neither merges with another nor moves), so a late
        use holds no earlier read live: a B200's forward at width 256 held its query tile's index from before
        the walk to its rows' stores and spilled it across its producer's register drop (row 5466)."""
        return block_reads.fresh_index(name, *launches.grid()) if fresh else lax.axis_index(name)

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

    places_on_role: bool
    """`Issuer.places_on_role`, which a family's roles read (`roles`)."""

    loads_on_role: bool = False
    """Whether a role of its own loads its streams (`roles`' 'producer'): a ring family's producer warpgroup,
    or a warp of its issuing warpgroup where a role issues its products too (`places_on_role`)."""

    names_lone_consumer: bool = True
    """Whether a program of one consumer names its warpgroup axis all the same (`handoffs.Schedule.axis`): a
    warpgroup program's; an sm80 or a TPU program of one has none."""

    def roles(self, consumers: int, producer: int | None = None) -> handoffs.Schedule:
        """A program's roles, derived from where its loads and products run: its `consumers` compute
        warpgroups ('consumer'); where a role of its own loads (`loads_on_role`), the producer, a warp of
        the last warpgroup beside the issuing warp where a role issues its products (`places_on_role`),
        else a warpgroup at setmaxnreg's least; lowered to `producer` registers a thread (setmaxnreg's least
        where None: a launch states more where its producer's issue loop holds more)."""
        self.takes_consumers(consumers)
        consumer = handoffs.Role("consumer", consumers)
        warp = self.places_on_role
        loads = (handoffs.Role("producer", warp=warp, weight=0),) if self.loads_on_role else ()
        issues = (handoffs.Role("issuer", warp=True, weight=0),) if self.loads_on_role and warp else ()
        roles = (consumer, *loads, *issues)
        axis = "wg" if consumers > 1 or self.names_lone_consumer else None
        return handoffs.Schedule(roles, axis=axis, floor=producer if self.loads_on_role else None)

    def takes_consumers(self, consumers: int) -> None:
        """Refuses a program of `consumers` compute warpgroups the family runs none of: none refused here."""
        del consumers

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

    def fed(self, streams, views: dict, lo, hi, wg, *, refills: bool = True, counted=0):
        """What a consumer's walk of steps `lo` to `hi` reads (`walk`'s `streams`), the walk's `first` its
        `lo`: on a layout with a producer, the streams, which its producer loads from `views` (`stream`);
        on one whose consumers feed them (`ConsumerFed.fed`), a `Feed`. Its rings fresh, one walk's a scope:
        a second walk on them counts its steps from its own first against barriers already past them, or
        `counted` turns past their first (its walk's `first` then `lo - counted`)."""
        del views, lo, hi, wg, refills, counted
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
    def stream(self, streams, views: dict, lo, hi, *, again: "after_walk.Decided | None" = None,
               counted=0) -> None:
        """The producer's loads of steps `lo` to `hi` from `views` (`opened`'s), where the family has one
        (`streamed`), `counted` turns past its rings' first (a walk after others on them, its turns running
        on); with `again`, once more where its consumers take their walk again, turns running on."""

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
        (`RingFamily.walk`). Returns the carry and the accumulators' values."""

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

    def completion(self, barriers, index):
        """The signal for one copy into a staging slot, absent for a synchronous load."""
        return barriers.at[index] if self.load_completions else None

    def staging(self, name: str, shaped, consumers: int, slots: int | Sequence[int] = 1, *,
                pieces: Sequence[int] | None = None) -> dict:
        """The scoped allocations of each consumer's staging of each operand a tile reads whole (`shaped`:
        its tile's shape and its operand), one for each of a launch's `consumers`, in the memory a program
        stages in (`staged_memory`), and the completion of its load (`loaded`'s barriers), as
        `{name}_smems` and `{name}_barriers`; at several `slots` (every operand's, or each one's in turn),
        each consumer's that many of an operand (its staging's second axis), one filling while another is
        read, and a barrier for each copy into each slot (`pieces` copies for each operand)."""
        shaped = list(shaped)
        counts = [slots] * len(shaped) if isinstance(slots, int) else list(slots)
        copies = (1,) * len(shaped) if pieces is None else pieces
        held = [(consumers,) if count == 1 else (consumers, count) for count in counts]
        return {f'{name}_smems': [self.staged_memory((*each, *shape), gmem.dtype)
                                  for each, (shape, gmem) in zip(held, shaped, strict=True)],
                f'{name}_barriers': [self.load_barriers(consumers * count * number)
                                    if self.load_completions else None
                                    for count, number in zip(counts, copies, strict=True)]}

    def staged_memory(self, shape: tuple[int, ...], dtype, swizzle: int | None = None):
        """A scoped allocation of `shape` in the memory a program stages tiles in: a GPU's shared memory, its
        rows at `swizzle` bytes (`staged`: the widest that fits where None, plain where `UNSWIZZLED`); a
        TPU's VMEM, which its compiler tiles."""
        return swizzling.staged(shape, dtype, swizzle)

    def landing_memory(self, shape: tuple[int, ...], dtype):
        """A store's landing tile (`stored`'s `smem`) of `shape`, staged as any tile (`staged_memory`): where
        the family awaits a store's copy left in flight by its tile (a TPU core's, `mosaic_tpu.VmemRings`),
        one its program scope tracks."""
        return self.staged_memory(shape, dtype)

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

    def persist_scratch(self, consumers: int, rewrites: tuple[int, ...] = (), *, pingpong: bool = False,
                        exchanged: bool = False, claimed: tuple = ()) -> tuple[tuple, int]:
        """What `persist` scopes in shared memory besides its outputs' staging, which a template's allocations
        count (`resources.Scope`): its barriers (with `rewrites`, each rewritten ring's slots' publish
        barriers, by its slot count: `persist`'s `prepared`; with `pingpong`, its consumers' turns,
        `turn_barriers`') and its address words (`resources.Scope.addresses`); none else where its
        accumulators live in registers, nor its partials moved by its threads (`exchanged`: `RingFamily`'s
        bulk exchange scopes its barriers), nor claims (`claimed`) but a claiming family's."""
        del rewrites, exchanged, claimed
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

    def stage_output(self, value: jax.Array, smem, *, ordered: bool = False, optimized: bool = True) -> None:
        """Write an epilogue tile `value` into `smem` in its dtype (unoptimized on cp.async where
        layout inference rejects narrow decode tiles, row 5272), unoptimized where not `optimized`, as it
        lies in a plain tile (`stores.written`'s). `ordered`: a write `stored` orders (a
        `stores.StagedWriter.ordered` writer's), which a family storing by TMA takes with no barrier of its
        own (`ring_family`); every other family keeps its own. A family whose stores take no layout transfer
        (a TPU core's) writes it as it lies whatever `optimized`."""
        del ordered, optimized
        smem[...] = value.astype(smem.dtype)

    @abc.abstractmethod
    def stored(self, parts, views, *, smem, wait: bool = True, pending: int | None = None) -> None:
        """Each of `parts` (a register array or `StagedWriter`) written whole to its view of `views`, through
        `smem` where the family stores so. Unless `wait`, the last copy out of `smem` stays in flight as the
        next work overlaps it, and the caller owns `smem`'s reuse: it waits (`store_wait`, or the call's own
        `pending`: at most that many of its deferred stores still reading their tiles before it writes)
        before writing `smem` again, an earlier deferred store's or an add's (`added`) reads of it included,
        so stores into other tiles stay in flight past the call (`pending=stores - 1` keeps one a tile). A
        wait the call makes itself orders its writes, where one its caller made before it would take a
        barrier of the call's own after it (`stores.stored`'s `entered`). A call of
        several parts through one tile still waits for each part's reads, every earlier store group with it,
        before writing the next; `smem` a tuple of distinct tiles, one a part, each part whole in its own,
        writes them all before their copies, one store group (`stores.stored`)."""

    def stored_apart(self, parts, views, tiles: tuple, *, wait: bool, pending: int | None = None) -> None:
        """`stored` of `parts` through a tile of each one's own (`tiles`), a part at a time through its own:
        a family whose copies a store group takes writes them all first (`stores.stored`)."""
        for index, (part, view, tile) in enumerate(zip(parts, views, tiles, strict=True)):
            self.stored((part,), (view,), smem=tile, wait=wait, pending=None if index else pending)

    def store_wait(self, pending: int, *, landed: bool = False) -> None:
        """Waits until at most `pending` of this thread's deferred stores (`stored(wait=False)`) still read
        their shared tiles, with `landed` until their writes to global memory have landed too (a store waits
        for its reads alone, `stores.stored`), as a reduction into what they stored (`added`) and a read of
        it (`visible`) need first: a family that stores through registers has none."""
        del pending, landed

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
    def added(self, value: jax.Array, view, interpret: bool, *, smem, pending: int = 0,
              drained: bool = False) -> None:
        """`value` added into its view (fp32, in global memory) through `smem` (a chunk of its columns at a
        time where `smem` is narrower, `chunked`), atomically against every other role's adds into it;
        interpreted, a read and a write of the view, atomic against other programs' alone (the interpreter
        runs a program's roles at once and a grid's programs in turn). `smem` (`added_staging`'s, or a tuple
        of buffers its chunks take in turn) is written once at most `pending` of the program's earlier adds
        may still be reading theirs (each through a buffer of its own), 0 its own add's last; `drained`: none
        still reads any (its caller waited for them all), so a chunk's first write of its buffer waits on
        nothing."""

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


class ScaleSpans(NamedTuple):
    """The steps a slot of each of a block-scaled tile's scale rings holds, by its ring's name: its rows'
    (`a_scales`) and its matrix's (`b_scales`). One statement its family carries (`Family.spanned`) from its
    tile to its rings' allocation and opening (`Family.streams`, `opened`), its scales' split and their
    views (`mosaic_sm100.spanned_scales`, `block_scale_views`). `ragged`: each walk's slots from its own
    first step, its last one's span cut at its last step, their turns carried across the walks
    (`persistent.tiled`'s `spans`, `turns`): a kernel gradient's, whose groups' rows set where its walks
    start and how far as they run; else every walk is whole spans from its counter's (a product's)."""
    a_scales: int = 1
    b_scales: int = 1
    ragged: bool = False

    def at(self, name: str) -> int:
        """The steps stream `name`'s slot holds: a step's where no scale ring is named so."""
        return {'a_scales': self.a_scales, 'b_scales': self.b_scales}.get(name, 1)

    def turns(self, steps):
        """The slot turns a walk of `steps` steps takes of its widest ring (`ragged`'s): its whole spans and
        a cut one past them."""
        span = max(self.a_scales, self.b_scales)
        return (steps + span - 1) // span


STEPPED = ScaleSpans()
"""A step a slot of each scale ring: a family's own spans (`Family.scale_spans`)."""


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


@dataclasses.dataclass(frozen=True)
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
    place (`Accumulator`: a warpgroup accumulator ref, or a register array). A record of its fields, which
    only a family made from another holds (`mosaic_sm100.Tcgen05Rings`' turns): stated by its class and
    them (`dew._stated`), so a span closing over one is keyed, where each was traced again at every call."""

    name: ClassVar[str]

    def kernel(self, entry, *, out_type, grid: tuple, grid_names: tuple, consumers: int,
               interpret: bool, approx_math: bool = True, name: str | None = None,
               cluster: int = 1, cost: pl.CostEstimate | Stated | None = None,
               model_flops: int | None = None,
               reducing_warpgroups: int = 0, resident: int = 1, scalars: int = 0,
               prefetched: Callable | None = None, registers: resources.StatedRegisters = None,
               reduces: bool = True, producer: int | None = None, shared: int | None = None, tmem: int = 0,
               moves: bool | None = None, joined: handoffs.Joined = (), roles: bool = False,
               emulated: exponentials.Emulation | None = None, settled: tuple[int, ...] = ()) -> Callable:
        """Launch a program over `grid` with the family's roles and any joined roles.
        Resident programs share the register file, scratch and accumulator storage. The
        entry issues prefetched views before its launch wait. The first `scalars` inputs
        are tables, staged in scalar memory on TPU. Report emitted work separately from
        `model_flops`, the work attributable to the model. `emulated`, the split of the body's
        exponentials, and `settled`, the operands it reads ahead of its wait (`kernel`'s)."""
        del scalars  # GPU programs read tables directly from global memory.
        groups, budget = self._launch_roles(consumers, cluster, joined, producer=producer, moves=moves,
                                            programs=resident, tmem=tmem)
        model = None
        if registers is not None or not self.issues_in_consumers:
            model = resources.register_model(self, consumers, registers, shared=shared, joined=joined,
                                             target=generation.gpu_target(), **budget)
        compiled = self.compiled_with(approx_math=approx_math)
        assert isinstance(compiled, plgpu.CompilerParams), "GPU launches use Mosaic GPU compiler parameters"
        scratch = ((self.reduction_scratch if reduces else 0)
                   + self.warpgroup_reduction_scratch * reducing_warpgroups)
        compiled = dataclasses.replace(compiled, min_blocks_per_sm=resident, reduction_scratch_bytes=scratch)
        return kernel(entry, out_type=out_type, grid=grid, grid_names=grid_names, family=self.name,
                      warpgroups=groups, interpret=interpret, compiled=compiled, name=name, cluster=cluster,
                      cost=cost, model_flops=model_flops, prefetched=prefetched, model=model, roles=roles,
                      emulated=emulated, settled=settled)

    def _launch_roles(self, consumers: int, cluster: int, joined: handoffs.Joined, **budget
                      ) -> tuple[int | None, dict]:
        """The launch's warpgroup axis and the budget its transport supports."""
        if cluster > self.cluster:
            raise ValueError(f"{self.name} launches a cluster of at most {self.cluster}, not {cluster}")
        return self.warpgroups(consumers, joined), budget

    def vector_unit(self, dtype) -> int:
        """The elements a side vector's block along its axis is whole numbers of: any its transport copies
        (`copies_vectors`), else its issuer's role rows, in whose row tiles a vector read from global memory
        loads (ns-regs: a 32-element depth vector on sm86 failed to cast to the 64-row layout)."""
        return 1 if self.copies_vectors else self.role_rows

    consumers: ClassVar[int]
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

    def turned(self, turns: int) -> "Family | None":
        """It taking `turns` accumulator turns (a tile's `turns`): itself at its own, else None."""
        return self if turns == self.turns else None

    scale_spans = STEPPED
    """The steps a slot of each of its block-scale rings holds (`spanned`): a step each."""

    def spanned(self, span: int, extents: tuple[int, int]) -> "Family | None":
        """It holding `span` steps' block-scale tiles a slot of its scale rings (a tile's `scale_span`, its
        `extents` a CTA's rows and its products' columns), each stream's span its `scale_spans`: itself at
        one, a step's, else None."""
        del extents
        return self if span == 1 else None

    def ragged_spans(self) -> "Family":
        """It holding its scale spans from each walk's own first step (`ScaleSpans.ragged`): itself where
        none spans several steps."""
        return self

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

    def walked_depth(self, dtype) -> int:
        """The rows a product steps its depth by for operands of `dtype` where its shared operand holds the
        depth in rows, its columns contiguous (an attention's values, its key tile the depth): its depths'
        narrowest, unless its instructions read such an operand at their own depth."""
        return self.depths(dtype)[-1]

    def _store_staged(self, value: jax.Array, buffer, *, rewritten: bool = False) -> None:
        # Within its staging block (`staged_together`): ordered by the block's entry barrier and its publish
        # where its issuer's products read the tile asynchronously (`Issuer.staged_ordered`), a tile the
        # block read in place first (`rewritten`) past a barrier of its own after those reads; else
        # bracketed by the warpgroup's barriers Mosaic GPU puts around an optimized store itself.
        if not self.staged_ordered:
            buffer[...] = value.astype(buffer.dtype)
            return
        if rewritten:
            synced(bool(launches.interpreting()))
        written(buffer, value, ordered=True)

    def formed(self, value: jax.Array, count: int, interpret: bool) -> tuple[jax.Array, ...]:
        """fp32 `value`'s `count` bf16 parts (`product.formed`), natively each saturating one in the family's
        register layout a pair an instruction (`inline_forms.satfinite_bf16`), the same bits; a family of no
        register layout (a TPU core's, `mosaic_tpu.MxuIssuer`) forms them portably."""
        if interpret:
            return product.formed(value, count)
        narrowed = functools.partial(inline_forms.satfinite_bf16, layout=self.layout)
        return product.formed(value, count, narrowed)

    def staged(self, value: jax.Array, buffer, *, rewritten: bool = False) -> Ref:
        """`value` in the shared-memory tile `buffer`, in its dtype, for a product to read: a register
        operand's way to an MMA, every warp's reads of `buffer` done before its store and its writes seen
        after; the family publishes them to its asynchronous readers (`published`), at once or, within
        `staged_together`, with the block's others as it ends. `rewritten`: `value` read from `buffer` itself
        within the enclosing block (a prologue applied in place), whose reads the block's entry barrier
        precedes, so its store meets a barrier of its own after them (another thread's read of an element
        its store overwrites)."""
        with self.staged_together():
            self._store_staged(value, buffer, rewritten=rewritten)
        return buffer

    @contextlib.contextmanager
    def staged_together(self) -> Iterator[None]:
        """Within the block, each tile `staged` is stored unpublished, and all of them published once as it
        ends (`published`): one fence for a step's every staged buffer where each took its own (a B200's
        Kimi Linear intra walk staged 18 a step, their fences 5.7k of a warp's 85.1k cycles). No product
        issues within it (`issuing`), and a block within another publishes with it. Where its issuer's
        products read the tiles asynchronously (`Issuer.staged_ordered`), its stores take no barrier of their
        own: one as it enters, past every earlier read of its tiles, and its publish's fence and barrier as it
        ends order them, two a block (each store's own two and its publish's met a GDN reverse walk's
        two-part operand three times, row 16802). Else each store keeps its own barriers, the fork dropping
        one that repeats the one before it (`core._drop_repeated_barriers`)."""
        if STAGING.get():
            yield
            return
        if self.staged_ordered:
            synced(bool(launches.interpreting()))
        with _records.scoped(STAGING, value=True):
            yield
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
                 joined: handoffs.Joined = (), moves: bool | None = None) -> int:
        """The most programs of one launch a multiprocessor's registers hold at once, each `consumers`
        consumer roles holding `registers` (None: the family's budget, `registers`) beside a producer
        lowered to `producer`: at warpgroup MMA's budget, one, its consumers raised to the register file's
        share beside its producer (`resources.raised_registers`). Each stages its share of the
        multiprocessor's shared memory (`resources.program_shared`), which may hold no tile at that many;
        `moves` the launch's register moves where it forces them (`resources.register_model`)."""
        return resources.register_programs(self, consumers, registers, producer, joined, moves)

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
