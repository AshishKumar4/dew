"""The one launch point of Dew's Pallas kernels: `pallas_call` and Mosaic GPU's `kernel`, each call held to
the per-shard boundary (`dew.nn.sharding.per_shard`), so no kernel launches over operands an automatic mesh
axis splits, where every device would run the whole batch (rows 1897, 1923, 4077)."""

import contextlib
import contextvars
import functools
import itertools
import math
import operator
import threading
from collections.abc import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
from jax._src import config as jax_config, core as jax_core
from jax._src.state import types as state_types
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.experimental.xla_metadata import set_xla_metadata

from dew import _cache
from dew.nn import programs
from dew.nn.kernels import generation
from dew.nn.kernels.templates import kernel_names, outputs
from dew.nn.sharding import checked, computed_from, per_shard

_REGISTERING = threading.Lock()


def triton_rules() -> dict:
    """Triton's rules, including Dew's, before either hook admission or the first launch."""
    from jax._src.pallas.triton import lowering

    from dew._rime.op_work import reduced_precision
    from dew.algebra import scaled
    from dew.nn import derivatives, division

    with _REGISTERING:
        derivatives.triton_lowerings()
        division.triton_lowerings()
        scaled.triton_lowerings()
        if jax.lax.reduce_precision_p not in lowering.triton_lowering_rules:
            lowering.register_lowering(jax.lax.reduce_precision_p)(
                lowering.lower_fun(reduced_precision, multiple_results=False))
        return lowering.triton_lowering_rules


def _register_mosaic_gpu(prim: jax_core.Primitive, value: Callable) -> None:
    """Register one Dew primitive's Pallas Mosaic GPU warpgroup lowering by tracing `value`: the one
    lowering-by-jaxpr adapter of every Dew primitive a Mosaic GPU kernel runs (rows 12267, 12330)."""
    from jax._src.pallas.mosaic_gpu import core, lowering as mosaic_lowering
    from jax.experimental.mosaic import gpu as mgpu

    if prim in mosaic_lowering.mosaic_lowering_rules[core.WGxWG_SEMANTICS]:
        return

    def _lower(ctx, *args, **params):
        ir_args = tuple(mosaic_lowering._ensure_ir_value(v, a.dtype)
                        for v, a in zip(args, ctx.avals_in, strict=True))
        closed = jax.make_jaxpr(functools.partial(value, **params))(*ctx.avals_in)
        out = mosaic_lowering.lower_jaxpr_to_mosaic_gpu(
            ctx.module_ctx, ctx.launch_ctx, closed.jaxpr, ir_args, closed.consts)
        return out if prim.multiple_results else out[0]

    mosaic_lowering.register_lowering_rule(prim, mgpu.LoweringSemantics.Warpgroup)(_lower)


def mosaic_gpu_rules() -> dict:
    """One complete registry for hook admission and launch, even on concurrent traces (row 13752)."""
    from jax._src.pallas.mosaic_gpu import core, lowering

    from dew._rime.op_work import reduced_precision
    from dew.algebra import scaled
    from dew.nn import division

    with _REGISTERING:
        _register_mosaic_gpu(jax.lax.reduce_precision_p, reduced_precision)
        _register_mosaic_gpu(division.correctly_rounded_divide_p, division.software_divide)
        for made, (value, _) in scaled.made().items():
            _register_mosaic_gpu(made, value)
        return lowering.mosaic_lowering_rules[core.WGxWG_SEMANTICS]


def pallas_call(kernel: Callable, *, name: str, **params) -> Callable:
    """`jax.experimental.pallas.pallas_call(kernel, name=name, **params)` held per shard (`_held`), named by
    its `name` and the launch tracing it (`launch_names.named`), with its digest beside: the name its profile
    carries and `tuning._reached` reads its launch back by; its body traced as a launch's (`_traced`), its
    outputs typed as its operands make them (`_typed`); an `out_shape` gives its shapes as its operands'
    axes (`outputs.Output`), its call declaring their dimensions (`outputs.declared`)."""
    from dew.nn.kernels.templates import launch_names

    name = launch_names.named(name)
    triton_rules()
    out_shape = params.get("out_shape")
    traced = _traced(kernel, params.get("interpret"))
    held = _typed(lambda typed: pl.pallas_call(traced, name=name, **{**params, "out_shape": typed}),
                  outputs.structs(out_shape), name)

    def declaring(*operands):
        stated = outputs.declared(out_shape, operands)
        with set_xla_metadata(**stated) if stated else contextlib.nullcontext():
            return held(*operands)

    return declaring


def kernel(entry: Callable, *, name: str, out_type, **params) -> Callable:
    """`jax.experimental.pallas.mosaic_gpu.kernel(entry, out_type=out_type, **params)` held per shard
    (`_held`), named by `name`, its grid in an order CUDA launches (`launch_order`), its body traced as a
    launch's (`_traced`), its scratch refs noted with their staging as it traces (`_scratch_noted`), its
    outputs typed as its operands make them (`_typed`). A ref
    among its operands' leaves (`jax.new_ref`: a buffer it adds or stores into in place, an accumulator's
    zeros) goes in as its value aliased to an output (`InPlace`): the one its caller states it aliased to
    (`input_output_aliases`), else one of its own beside them."""
    mosaic_gpu_rules()
    if "grid" in params:
        grid, names = launch_order(tuple(params["grid"]), tuple(params.get("grid_names", ())),
                                   tuple(params.get("cluster", ())))
        params = {**params, "grid": grid, "grid_names": names}
    noted = _scratch_noted(entry, params.get("scratch_types", ()))
    laid = tuple(params.get("grid_names", ())), tuple(params.get("cluster", ()))

    @functools.wraps(noted)
    def gridded(*refs, **kw_refs):
        token = _GRID.set(laid)
        try:
            return noted(*refs, **kw_refs)
        finally:
            _GRID.reset(token)

    traced = _traced(gridded, params.get("interpret"))
    plain = _typed(lambda typed: plgpu.kernel(traced, out_type=typed, **params), out_type, name)
    # The aliases its caller states (over its operands' and outputs' leaves), each ref's taken among them.
    stated = params.get("input_output_aliases", {})
    rest = {key: value for key, value in params.items() if key != "input_output_aliases"}
    tops = tuple(out_type) if isinstance(out_type, (tuple, list)) else (out_type,)

    def launch(program: Callable, made: tuple, aliases: dict[int, int], count: int) -> Callable:
        del count  # Mosaic GPU's launch reads its operands' leaves as they come.
        return _typed(lambda typed: plgpu.kernel(program, out_type=typed, input_output_aliases=aliases,
                                                 **rest), made, name)

    def rebuilt(made: Sequence):
        return jax.tree.unflatten(jax.tree.structure(out_type), jax.tree.leaves(made))

    return InPlace(traced, tops, rebuilt, launch, stated=stated, plain=plain)


CUDA_GRID = (2 ** 31 - 1, 65_535, 65_535)
"""The blocks a CUDA launch's grid takes along its x, y and z, every compute capability alike (the CUDA C++
Programming Guide's §5.1, Table 33: a grid's maximum x-dimension 2^31 - 1, its y- and z-dimensions 65,535); a
launch past one is refused (`CUDA_ERROR_INVALID_VALUE`)."""


def launch_order(grid: tuple[int, ...], names: tuple[str, ...], cluster: tuple[int, ...] = ()
                 ) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """`grid` and its axes' `names` in an order Mosaic GPU launches within CUDA's grid (`CUDA_GRID`):
    their own where it fits, which its caller laid for its cache; else the order of them that fits moving
    fewest axes, then the earliest such. Mosaic GPU pads a grid to three axes at its front, folds those
    before its last two into one, and reverses it, its cluster alike (Pallas iterates row-major, CUDA
    column-major: `lower_jaxpr_to_module`), so a grid's last axis is its blocks' x, the one CUDA takes past
    65,535 blocks, and the product of all but its last two its z: a routed combine's 65,536 tokens, its first
    axis, launched along y, and a packed recurrence walk's 16,392 sequences times its 8 heads (131,136)
    folded into z, which CUDA refuses. A body reads its coordinates by name (`lax.axis_index`,
    `block_reads.fresh_index` through `grid`), so the order moves which blocks issue first, never what a
    block does, and a block issues after each before it along every axis still. Refused, naming the grid,
    where no order fits."""
    if _launches_within(grid, cluster):
        return grid, names
    axes = range(len(grid))
    # Fewest axes moved first, then the earliest order: the caller's layout kept as nearly as fits.
    orders = sorted(itertools.permutations(axes),
                    key=lambda order: (sum(map(operator.ne, order, axes)), order))
    order = next((order for order in orders
                  if _launches_within(tuple(grid[axis] for axis in order), cluster)), None)
    if order is None or len(names) != len(grid):
        named = dict(zip(names, grid, strict=True)) if len(names) == len(grid) else grid
        raise ValueError(f"no order of a Mosaic GPU grid {named} (cluster {cluster}) launches within CUDA's "
                         f"grid of {CUDA_GRID} blocks along x, y and z")
    return tuple(grid[axis] for axis in order), tuple(names[axis] for axis in order)


def _launches_within(grid: tuple[int, ...], cluster: tuple[int, ...]) -> bool:
    """Whether Mosaic GPU launches `grid` clustered by `cluster` within CUDA's grid (`launch_order`): its
    blocks along x, y and z each its grid's axis there times its cluster's."""
    laid = (1,) * (3 - len(grid)) + grid if len(grid) <= 3 else (math.prod(grid[:-2]), *grid[-2:])
    clustered = (1,) * (3 - len(cluster)) + cluster
    return all(extent * cluster_extent <= most for extent, cluster_extent, most
               in zip(laid[::-1], clustered[::-1], CUDA_GRID, strict=True))


class InPlace[Outputs]:
    """A launch of `body` whose operands may hold refs among their leaves (`jax.new_ref`, a buffer the launch
    adds into in place): each taken in as its value aliased to an output, the one its caller's `stated`
    aliases name for it, else one of its own past the launch's `outputs` (its top-level ones, `rebuilt`
    into the caller's); the body handed that output's ref in the ref's place, and the ref written back
    from that output after the call. A backend's own launch makes it (`launch(program, outputs, aliases,
    count)`: its program, its outputs' structs, its `input_output_aliases` over its operands' and outputs'
    leaves, the caller's `stated` among them, and its operands' leaves' count), once a layout of refs; a
    launch of no ref the backend's `plain` one, its stated aliases its own. Mosaic GPU's launch refuses a ref
    varying over a manual axis (a check_vma shard_map's operand: an A100 GEMM's replay storing into the
    rows it was handed, row 16841), and a TPU's program reads its in-place buffers through aliases alike."""

    def __init__(self, body: Callable, outputs: tuple, rebuilt: Callable[[Sequence], Outputs],
                 launch: Callable[[Callable, tuple, dict[int, int], int], Callable], *,
                 stated: Mapping[int, int] | None = None, plain: Callable | None = None):
        self.body, self.outputs, self.rebuilt, self.launch = body, outputs, rebuilt, launch
        self.stated = dict(stated or {})
        # A launch of operands holding no ref, where the backend has one of its own (Mosaic GPU's, its
        # caller's `out_type` as it is).
        self.plain = plain
        self.launches: dict[tuple, Callable] = {}

    def __call__(self, *operands) -> Outputs:
        leaves, tree = jax.tree.flatten(operands)
        places = tuple(at for at, leaf in enumerate(leaves)
                       if isinstance(jax.typeof(leaf), state_types.AbstractRef))
        if not places and self.plain is not None:
            return self.plain(*operands)
        values = [leaf[...] if at in places else leaf for at, leaf in enumerate(leaves)]
        # The refs of no stated alias, each with an output of its own (`_made`).
        own = tuple(at for at in places if at not in self.stated)
        held = tuple(jax.ShapeDtypeStruct(values[at].shape, values[at].dtype) for at in own)
        key = tree, places, held
        if key not in self.launches:
            self.launches[key] = self._made(tree, places, held, len(leaves))
        made = self.launches[key](*jax.tree.unflatten(tree, values))
        written = jax.tree.leaves(made[:len(self.outputs)])
        for at, value in zip(own, made[len(self.outputs):], strict=True):
            leaves[at][...] = value
        for at in places:
            if at in self.stated:
                leaves[at][...] = written[self.stated[at]]
        return self.rebuilt(made[:len(self.outputs)])

    def _made(self, tree, places: tuple[int, ...], held: tuple, count: int) -> Callable:
        """The launch over operands laid as `tree` lays them whose leaves at `places` are refs, each aliased
        to the output its caller states for it, else to one of its own (`held`, each such one's value's
        shape and dtype), the body handed its outputs and then whatever else the backend hands it (Mosaic
        GPU's scratch)."""
        tops = len(tree.children())
        outputs = len(jax.tree.leaves(self.outputs))
        own = tuple(at for at in places if at not in self.stated)
        aliases = {**self.stated, **{at: outputs + k for k, at in enumerate(own)}}
        body, ends, laid = self.body, len(self.outputs), jax.tree.structure(self.outputs)

        @functools.wraps(body)
        def program(*refs, **scratch):
            given = tree.flatten_up_to(tuple(refs[:tops]))
            made = refs[tops:]
            # Each ref the output it is aliased to, its value there as the launch begins.
            written = laid.flatten_up_to(tuple(made[:ends]))
            for at in places:
                given[at] = written[self.stated[at]] if at in self.stated else made[ends + own.index(at)]
            return body(*tree.unflatten(given), *made[:ends], *made[ends + len(own):], **scratch)

        return self.launch(program, (*self.outputs, *held), aliases, count)


_GRID: contextvars.ContextVar[tuple[tuple[str, ...], tuple[int, ...]]] = _cache.outside_pricing(
    contextvars.ContextVar("grid", default=((), ())))
"""The grid's axes by name and its cluster's extents while a Mosaic GPU launch's body traces (`kernel`)."""


def grid() -> tuple[tuple[str, ...], tuple[int, ...]]:
    """The grid's axes by name and its cluster's extents, its first axes', of the Mosaic GPU launch whose
    body is tracing (`kernel`): what a coordinate read afresh reads (`templates.block_reads.fresh_index`)."""
    return _GRID.get()


def _scratch_noted(entry: Callable, scratch) -> Callable:
    """`entry` with the scratch refs `scratch` allocates for it (its trailing arguments, or its keyword
    arguments for a mapping, as Mosaic GPU's `kernel` hands them) noted with their staging while it traces
    (`swizzling.noting`), as `swizzling.run_scoped` notes its own: one seam for every allocation a body
    reads its staging of (`swizzling.staging_of`)."""
    from dew.nn.kernels.templates import swizzling

    if not scratch:
        return entry

    @functools.wraps(entry)
    def noted(*refs, **kw_refs):
        if isinstance(scratch, Mapping):
            pairs = [pair for name, kind in scratch.items()
                     for pair in swizzling.allocated(kw_refs[name], kind)]
        else:
            pairs = swizzling.allocated(refs[len(refs) - len(scratch):], tuple(scratch))
        with swizzling.noting(pairs):
            return entry(*refs, **kw_refs)

    return noted


def _typed(made: Callable, out, name: str) -> Callable:
    """`made(typed)`'s launch held per shard (`_held`), `typed` its outputs `out` (`jax.ShapeDtypeStruct`s)
    as its operands make them where values are typed by the manual axes they vary over
    (`dew.nn.sharding.checked`): each result varies over every axis an operand varies over unless it states
    its own (`computed_from`), since each device computes its results from its own operands; stated as a
    typed aval, which Pallas takes as it is where Mosaic GPU's wrapper reads a struct with the check off and
    drops its type. `out` as it is elsewhere."""
    launches = {}

    def launched(*operands):
        typed = jax.tree.map(lambda leaf: _aval(computed_from(leaf, *operands))
                             if checked() and isinstance(leaf, jax.ShapeDtypeStruct) else leaf, out)
        leaves, structure = jax.tree.flatten(typed)
        key = structure, tuple(leaves)
        if key not in launches:
            launches[key] = _held(made(typed), name)
        return launches[key](*operands)

    return launched


def _aval(struct: jax.ShapeDtypeStruct) -> jax_core.ShapedArray:
    """`struct` as the aval Pallas makes of it where it checks the manual axes values vary over
    (`pallas.core`'s conversion of an output's shape): placed on the context's mesh, varying as it states."""
    return jax_core.ShapedArray(struct.shape, struct.dtype, sharding=jax_core.get_cur_mesh_sharding(),
                                manual_axis_type=struct.manual_axis_type)


_INTERPRETING: contextvars.ContextVar[bool | None] = _cache.outside_pricing(
    contextvars.ContextVar("interpreting", default=None))
"""Whether the launch whose body is tracing runs in Pallas's interpreter (`_traced`, every launch's body);
None outside any launch's body."""


def interpreting() -> bool | None:
    """Whether the launch whose body is tracing runs in Pallas's interpreter (`pallas_call`, `kernel`): None
    outside any launch's body. A family's products read it, whatever a caller states, so they issue no
    instruction the interpreter lacks (mma.sync's sums, `mosaic_sm80.Mma.products`)."""
    return _INTERPRETING.get()


@contextlib.contextmanager
def tracing_body(interpret):
    """Within the block, a launch's body traces (`interpreting`), run in Pallas's interpreter where
    `interpret` is given: a launch's own (`_traced`), or a probe of what one traces on its tiles (a hook's
    primitives, `templates.gemm.hooks`). A body a GPU or TPU kernel lowers from traces its integers in 32
    bits whatever `jax_enable_x64` holds, as Mosaic's lowering reads them; the interpreter runs either.
    A body is staged whatever compile-time evaluation encloses its launch (`jax.ensure_compile_time_eval`,
    `programs.on_host`): its primitives of no inputs (a grid's `program_id`) have no eager rule."""
    token = _INTERPRETING.set(bool(interpret))
    try:
        with (contextlib.nullcontext() if interpret else jax.enable_x64(new_val=False),
              jax_config.eager_constant_folding(new_val=False)):
            yield
    finally:
        _INTERPRETING.reset(token)


def _traced(body: Callable, interpret) -> Callable:
    """`body`, tracing within its launch, run in Pallas's interpreter where `interpret` is given
    (`tracing_body`)."""

    @functools.wraps(body)
    def traced(*refs, **options):
        with tracing_body(interpret):
            return body(*refs, **options)

    return traced


def priced_trace(function: Callable, *operands, **keywords) -> jax_core.Jaxpr:
    """`function` traced at `operands`, one device's own, to price the launches it takes (a derivation's
    candidates, `emission.launched_kernels`), with no mesh in context (`programs.meshless`): each launch
    traces as inside the `manual_map` that runs it, never at the caller's mesh, whose automatic axes it
    refuses (`per_shard`: a derivation pricing a gated delta net's chunks under an eight-device FSDP mesh
    raised there). It is priced for the caller's GPU, which only that mesh may name (a compile-only GPU's, on
    a host of none), not for this process's default device. Its kernels' names state their identities as a
    pricing trace's (`kernel_names.pricing`), which a run's naming them on its own mesh replaces."""
    target = generation.gpu_target()
    with programs.meshless(), generation.as_target(target), kernel_names.pricing():
        return jax.make_jaxpr(function)(*operands, **keywords)


def _held(launch: Callable, name: str) -> Callable:
    """`launch`, each call raising unless run per shard (`per_shard`), the refusal naming it `name`, and
    staged under any enclosing compile-time evaluation, as its body is (`tracing_body`): run eagerly there,
    its lowering re-traces the body (Pallas's interpreter does), which eager folding binds as `tracing_body`
    would not (row 15220)."""

    @functools.wraps(launch)
    def launched(*operands, **options):
        per_shard(name)
        with jax_config.eager_constant_folding(new_val=False):
            return launch(*operands, **options)

    return launched


def tied[Tree](tree: Tree, anchor: jax.Array, *anchors: jax.Array) -> Tree:
    """`tree`'s arrays as the one call of `anchor` and `anchors`, its own operands, reads them: passed through
    an optimization barrier with those, so what the call makes of them is made once they are, and XLA's
    common-subexpression elimination cannot merge it with another call's. HloCSE merges every equal
    instruction of equal operands, and the one value it leaves lives from the first of those calls to the
    last. A barrier after what the call makes forwards its buffer, so the call makes it of these."""
    held, _ = jax.lax.optimization_barrier((tree, (anchor, *anchors)))
    return held


def filled(shape: Sequence[int], dtype, anchor: jax.Array, *anchors: jax.Array, fill: float = 0.0,
           rows: int | None = None) -> jax.Array:
    """A buffer of `shape` filled with `fill` that one launch alone takes in place (a ref its programs add
    into atomically: an accumulator's zeros, a state's start), its fill tied to that launch's own operands
    (`tied`: `anchor` and `anchors`, one at least) and broadcast after it: unbound, one buffer serves every
    layer's launch and lives from the first backward to the last.
    The launch cannot zero its own target in its kernel: other programs add into it with no grid-wide
    barrier before their first add, so each launch's fill is made before it, on every family (Mosaic's,
    Pallas-Triton's and the recurrence's alike). With `rows`, the axis of `shape` that is `anchor`'s rows
    (its first axis), the launch taking it declares that axis its anchor's, the others opaque
    (`outputs.fill_stated`): a buffer that scales with a step's rows, which its constant's broadcast states
    none of."""
    buffer = jnp.broadcast_to(tied(jnp.asarray(fill, dtype), anchor, *anchors), tuple(shape))
    if rows is not None:
        outputs.fill_stated(buffer, _filled_rows(shape, dtype, anchor, rows))
    return buffer


def filled_ref(shape: Sequence[int], dtype, anchor: jax.Array, *anchors: jax.Array, fill: float = 0.0,
               rows: int | None = None):
    """`filled`'s buffer as the ref a launch adds into (`jax.new_ref`), its `rows` stated as `filled` states
    them, for the launch taking the ref to declare."""
    ref = jax.new_ref(filled(shape, dtype, anchor, *anchors, fill=fill))
    if rows is not None:
        outputs.fill_stated(ref, _filled_rows(shape, dtype, anchor, rows))
    return ref


def _filled_rows(shape: Sequence[int], dtype, anchor: jax.Array, rows: int) -> outputs.Output:
    """A fill of `shape` whose axis `rows` is `anchor`'s first, its others opaque (`outputs.opaque`)."""
    if shape[rows] != anchor.shape[0]:
        raise ValueError(f"a fill's axis {rows} of {tuple(shape)} is no row of its anchor of shape "
                         f"{anchor.shape}")
    return outputs.output(dtype, *(outputs.axis(anchor, 0) if at == rows else outputs.opaque(size)
                                   for at, size in enumerate(shape)))
