"""Row RMSNorm, its residual seam and its gated form, and elementwise SwiGLU, with hand-written reverses.

The kernels follow linkedin/Liger-Kernel's ops/rms_norm.py, ops/fused_add_rms_norm.py and ops/swiglu.py: save
only a row's mean square, accumulate weight gradients per program, and recompute sigmoid from the two narrow
SwiGLU inputs in reverse. The gated norm is Qwen3-Next's output norm (fla's FusedRMSNormGated computes the
same function).

The norm alone lost to XLA's fusions in a Qwen3.5-0.8B full fine-tune (bf16, 4 x 3072 rows, an A100): its
reverse pass ran far below HBM bandwidth, the residual stream's gradient joined it in a separate pass that XLA
had fused into its own reverse fusion, and a latency-bound third kernel summed the weight gradient. So the
norm owns a pre-norm block's seam (`stream_rms_norm`): its forward reads the stream and the branch once and
writes their sum beside the norm, and its reverse adds the stream's own cotangent to the norm's in the one
pass. Each program keeps its weight-gradient sums in a register tile, elementwise, and XLA sums the programs'
sums.

At Qwen3.5-0.8B's shapes (4 x 3072 rows of 1024, bf16; the gated norm over 16 heads of 128) the fused seam,
gated norm and SwiGLU ran ahead of XLA's fusions of the same math on an A100 and an H100, level with torch's
Inductor and Liger, the gated norm's reverse alone behind its bar (fla 0.5.2's FusedRMSNormGated).

A packed projection's `[..., 2, H]` output takes SwiGLU's own launch (`packed_swiglu`), which reads both
halves and writes their gradient where the projection put them, so a joined gate and up GEMM costs no copy.

Dew's portable rounded_to also rounds cotangents. These fused VJPs instead use Liger's numerical contract:
fp32 intermediate gradients and one cast at each gradient output, the stream's cotangent included. Forwards
retain the model's cast sites, including cast-before-scale RMSNorm and SiLU rounded before the up product, and
the seam's sum rounds as the block's own add does. RMSNorm's weight gradient reads that forward's rounded
activation; SwiGLU's backward recomputes SiLU in fp32, as Liger does. At c53's [257,127] bf16 shape, Liger's
norm dx was 1.26e-3 RMS from float64 against the rounded VJP's 1.78e-3; SwiGLU's gate gradient was 1.00e-3
against 1.45e-3 (A100).

The fp32 activation/input-gradient tests hold relative differences below 1e-5. Every output and gradient keeps
the project's 2x-XLA float64 budget. Weight-gradient accumulation is separately judged by the exact float64
sum of the identical rounded factors, within XLA's sum error plus one final rounding, at 24,576 rows too: each
program's plain fp32 sums elementwise over its rows, the programs' sums met once. The bf16 tests compare
outputs and every gradient against float64, not bitwise against XLA's differently rounded autodiff.
"""
import dataclasses
import functools
import itertools
import math
from collections.abc import Callable, Hashable
from typing import ClassVar, NamedTuple, Protocol, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.custom_derivatives import SymbolicZero
from jax.experimental import pallas as pl
from jax.extend import core

from dew.mesh import explicit_placement, mesh_axes
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import LogicalShape, Realization, Statement, bind, with_gradients_formed
from dew.nn.kernels import launches

from .. import programs
from ..precision import (
    EXACT_FLOAT32,
    activation_and_slope,
    at_least_fp32,
    float32_dot_general,
    logistic_value,
    rms_weighted,
    rounded_to,
    twice_scaled,
)
from ..sharding import (
    automatic_axes,
    excess_axes,
    explicit_spec,
    manual_map,
    on_shards,
    placed_on_mesh,
    reduced_by,
    spec_partitions,
    summed_to,
    sums_first,
    typed_mesh,
    whole_along,
)
from . import formed_rows, generation, selection, tuning
from .generation import INHERENT, Choice
from .selection import Kernel, Op, Requirement, select
from .templates import layout
from .templates.hooks import Hook, Side

IMPLEMENTATIONS = ('auto', 'xla', 'pallas')
DTYPES = (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
ROW_ELEMENTS = 2048
"""The heuristic forward's and reverse's register tile, in elements a program holds of a step's rows."""
ROW_BLOCKS = 12
"""The heuristic reverse's row blocks a program walks at least, so the two fp32
partial rows it writes stay a small share of what it reads."""
ROW_BLOCK = 2048
"""A SwiGLU launch's heuristic elements a program (apart or packed), a row's whole up to that many columns
(`row_block`): on a GH200 (bf16, four warps) faster than 4096 at every row width timed from 1024 to 17,408
but those whose second 2048-column tile is at most half full (2560, 3072)."""


def row_block(width: int) -> int:
    """A `_Rows` launch's heuristic elements a program over rows `width` wide: `ROW_BLOCK`, or twice it
    where a row's last tile of `ROW_BLOCK` is at most half full and its last tile of
    twice it fuller: a program that walks mostly masked columns costs its whole tile's time."""
    def fill(block: int) -> float:
        columns = min(block, pl.next_power_of_2(width))
        return (width % columns or columns) / columns

    narrow, wider = fill(ROW_BLOCK), fill(2 * ROW_BLOCK)
    return 2 * ROW_BLOCK if narrow <= 0.5 and wider > narrow else ROW_BLOCK


def _neighbours[C: (RowsConfig, ReverseConfig, BlockConfig)](config: C,
                                                               **steps: tuple[int, int]) -> tuple[C, ...]:
    """`config` first, then each field of `steps` halved and doubled alone, within its `(least, most)`:
    a launch's variants (`tuning.KernelOp.variants`), the configs an opt-in tuning run times beside it."""
    found = [config]
    for name, (least, most) in steps.items():
        value = getattr(config, name)
        if value is None:
            continue  # a field its launch derives (a reverse's one wave): no count to step from
        found += [dataclasses.replace(config, **{name: other}) for other in (value // 2, value * 2)
                  if least <= other <= most]
    return tuple(dict.fromkeys(found))


WARPS = (1, tuning.MOST_WARPS)
"""The warps a program's variants range over: at least one, at most eight."""

ROW_SHARE = 40
"""The most of a row's elements each thread of an ungated norm's one-row program holds on its masked launch
(`_row_warps`): on an H100, 2560-wide bf16 rows ran fastest forward and reverse at two warps, forty elements a
thread, and 4096-wide ones at eight, where two, sixty-four a thread, ran a third slower in reverse; the row
engine's warpgroup walk at four ran slower than both at 2560 and 4096, a plain norm's and a stream's seam's
alike (the seam's training step 0.287 to 0.231 ms at 2560 wide, against QuACK's prenorm 0.307)."""


def _row_warps(width: int, target=None) -> int:
    """An ungated norm's one-row program's warps when `rows.whole_programs` admits a warpgroup walk: on
    Blackwell (`tcgen05`), take the 4-warp Mosaic GPU direct walk (deriving tile/staging/wave from hardware
    resources in `rows.reduce_rows` at any eligible width, row 17769); on earlier GPUs (H100 `sm90`), keep
    the masked Triton schedule (2 warps up to 2560, 8 warps above)."""
    if target is not None and "tcgen05" in target.architecture.issuers:
        return 4
    least = 2
    return least if width <= ROW_SHARE * least * 32 else WARPS[1]


def _resident(programs: int, warps: int, period: int, target) -> int:
    """A one-row reverse's programs a residue of its `period`-row weight (`ReverseConfig.programs`, which
    `rows.reduce_rows` launches `period` times over) on the masked launch: at most `programs`, and at most
    the residue's share of the programs the target's multiprocessors hold, two each and eight warps between
    them at least (QuACK's persistent grid takes two a multiprocessor up to 4096 wide). Each program clears,
    writes and sums a whole fp32 partial row of the weight's gradient: at 1024 programs over 12288 bf16
    rows, a sixth of the bytes the rows move. On an H100, two programs of eight warps a multiprocessor and
    four of two ran the reverse and its partials' sum fastest at every width from 2048 to 8192, bf16 and f32
    outputs and a stream's seam alike, 4-10% below 1024 programs; one a multiprocessor ran a third slower.
    `programs` where the target counts no multiprocessors."""
    if not target.multiprocessors:
        return programs
    return min(programs, max(1, target.multiprocessors * max(2, 8 // warps) // period))


def _row_block(width: int) -> int:
    """The heuristic's rows a program holds: at most sixteen, the tile at most
    `ROW_ELEMENTS` elements except when a single row is wider. A 4096-wide
    norm takes one row rather than spilling copies of every backward
    intermediate."""
    return min(16, max(1, ROW_ELEMENTS // pl.next_power_of_2(width)))


@dataclasses.dataclass(frozen=True)
class RowsConfig:
    """The forward's rows a program normalizes at once, and its warps."""
    rows: int
    warps: int


@dataclasses.dataclass(frozen=True)
class ReverseConfig:
    """The reverse's rows a step, its programs and their warps: rows and
    programs first, which order the weight gradient's sums. `programs` None is the row engine's one wave
    (`rows._wave`: the programs its device holds at once), a stated count launched as stated."""
    rows: int
    programs: int | None
    warps: int


@dataclasses.dataclass(frozen=True)
class BlockConfig:
    """SwiGLU's elements a program and its warps."""
    block: int
    warps: int


def _round(x, dtype, interpret: bool):
    """Triton's explicit narrowing casts survive widening, unlike XLA's
    excess-precision casts. Interpretation uses Dew's explicit rounding."""
    return rounded_to(x, dtype) if interpret else x.astype(dtype).astype(x.dtype)


def _selected[C](op: Op[C], case: C, implementation: str) -> str:
    """The kernel `op` runs for `case`, reported as the target's route (`selection.select`): the one a
    per-call `implementation` names, as the call's preference, a refused one handing the call to XLA
    with its refusal; for 'auto', the one `chosen` names, else the target's preference."""
    if implementation not in IMPLEMENTATIONS:
        raise ValueError(f"implementation must be one of {IMPLEMENTATIONS}, got {implementation!r}")
    preference = {'auto': (), 'xla': ('xla',)}.get(implementation, (implementation, 'xla'))
    return select(op, case, preference=preference).kernel


def _within_fp32(dtype) -> bool:
    """Whether a dtype's accuracy is no finer than fp32's, which the kernels compute in; a dtype that
    is no float falls to the `dtype` requirement."""
    return not jnp.issubdtype(dtype, jnp.floating) or jnp.finfo(dtype).bits <= 32


class _Typed(Protocol):
    """A case that names every dtype its call reads and writes."""

    @property
    def dtypes(self) -> tuple[np.dtype, ...]: ...


def _dtype_requirements[C: _Typed](name: str, case_type: type[C]) -> tuple[Requirement[C], ...]:
    """What the norm and SwiGLU kernels need of every dtype a call of `case_type` reads and writes (its
    `dtypes`): none wider than fp32, whose accuracy the kernels compute at, and none but fp32, bf16 and
    fp16, the floats they compute (widening each load to fp32 and rounding each store)."""
    return (
        Requirement[C]('precision', lambda case: all(_within_fp32(dtype) for dtype in case.dtypes),
                    lambda case: f"{name} reads or writes {', '.join(map(str, case.dtypes))}; the kernel "
                                 "computes in fp32, which a wider dtype's accuracy needs more than",
                    row=INHERENT),
        Requirement[C]('dtype', lambda case: all(dtype in DTYPES for dtype in case.dtypes),
                    lambda case: f"{name} reads or writes {', '.join(map(str, case.dtypes))}; the kernel "
                                 "computes float32, bfloat16 and float16 alone", row=INHERENT),
    )


def elementwise(function, shape: tuple[int, ...]) -> bool:
    """Whether `function`, applied to an fp32 array of the call's logical `shape`, maps each element alone, as
    the kernels' rows apply it to a tile of a row's columns padded past its width (`_forward_rows`'s
    epilogue, row 821), read off its graph traced at that shape (`_Logical`): every equation, nested ones
    too, reads and writes only that shape or scalars, each one entrywise (`templates.layout.entrywise`: what
    JAX states of its operation, or a scalar's broadcast) or a call or a conditional over programs so
    (`programs.called`, `programs.branches`), none a custom reverse derivative, each one Pallas's Triton
    lowering takes (an exact gelu's erfc it takes none of), and every array it closes over a scalar. A
    value it derives from the shape (`y / y.shape[-1]`) is a literal of the logical shape in that graph,
    which the tile then reads. A callable that does not trace on an array (TypeError,
    ValueError) is none."""
    try:
        closed = _traced(function, tuple(shape))
    except (TypeError, ValueError):
        return False
    lowered = launches.triton_rules()

    def mapped(jaxpr: core.Jaxpr) -> bool:
        # An array it closes over, at any depth, is read by position: a scalar alone is every element's (a
        # Jaxpr carries its own constants on JAX 0.12).
        if any(np.ndim(const) != 0 for const in jaxpr.consts):
            return False
        for equation in jaxpr.eqns:
            avals = [variable.aval for variable in (*equation.invars, *equation.outvars)]
            # A custom reverse derivative has no forward one to state the tile's (`Realization.tile`).
            if (equation.primitive is core.primitives.custom_vjp_call_p
                    or any(not isinstance(aval, ShapedArray) or aval.shape not in (tuple(shape), ())
                           for aval in avals)):
                return False
            # A call's program mapped too (a declared tangent's primal and its marked span among them, Dew's
            # one logistic's): Pallas lowers a call as its body, a marked span by Dew's JAX build's
            # call-primitive lowering (`eval_jaxpr`'s rule for every call primitive, Triton's among them),
            # which its rules table does not list. A conditional the lowering takes, each branch mapped;
            # any other operation entrywise and one the lowering takes.
            called = programs.called(equation)
            if called is not None:
                if not mapped(called):
                    return False
            elif equation.primitive not in lowered:
                return False
            elif equation.primitive is jax.lax.cond_p:
                if not all(mapped(each) for each in programs.branches(equation)):
                    return False
            elif not layout.entrywise(equation):
                return False
        return True

    outs = closed.out_avals
    return (len(outs) == 1 and isinstance(outs[0], ShapedArray) and outs[0].shape == tuple(shape)
            and mapped(closed))


@functools.lru_cache(maxsize=256)
def _traced(function, shape: tuple[int, ...]) -> core.Jaxpr:
    """`function`'s graph at an fp32 input of the call's logical `shape`, once a function and shape."""
    return jax.make_jaxpr(function)(jax.ShapeDtypeStruct(shape, jnp.float32))


@dataclasses.dataclass(frozen=True)
class _Logical:
    """An `elementwise` activation as the kernels apply it: traced once at the call's logical `shape` and
    evaluated on a tile of any shape (`Realization.tile`). Each shape a parameter states that is the logical
    one (a scalar broadcast to it) is the tile's, and every value the activation derived from the shape a
    literal of the logical one, so `y / y.shape[-1]` divides a padded tile's row by the row's width; its
    derivatives its own at every order, derived at the logical shape and evaluated on the tile alike. Keyed
    by the activation and the shape, as a launch's static arguments are."""
    function: Callable[[jax.Array], jax.Array]
    shape: tuple[int, ...]

    def __call__(self, y: jax.Array) -> jax.Array:
        return bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=self.function),
                    Realization(self.function, kind=KernelGlue(), tile=LogicalShape(self.shape)))(y)



@functools.lru_cache(maxsize=256)
def _warpgroup_lowers(epilogue, reverse: bool, interpret: bool) -> bool:
    """Whether a norm launch's `epilogue` (the launch's prepared hook of a `_Logical` activation), or with
    `reverse` its derivative taken forward as the reverse launch takes it (`_reverse_terms`), lowers on the
    target's Mosaic GPU warpgroups (`templates.hooks.lowers` at the activation's logical shape: the
    interpreted target's where `interpret`, else the GPU's). Where not, the launch's whole tiles take
    Triton's masked launch too (`rows.reduce_rows`' `mosaic`), whose rules `elementwise` admitted it by (an
    ELU's `expm1`, which Triton lowers and Mosaic GPU does not)."""
    from dew.nn.kernels.templates import hooks

    if epilogue is None:
        return True
    logical = epilogue.source
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    function = ((lambda y: jax.jvp(logical.function, (y,), (jnp.ones_like(y),))[1]) if reverse
                else logical.function)
    return hooks.lowers(function, (jax.ShapeDtypeStruct(logical.shape, jnp.float32),), target, None)


def _placed(operands, spec: jax.sharding.PartitionSpec | None) -> bool:
    """Whether the kernel can run on its `operands`' shards: on a split mesh `spec` places them (`shard_spec`
    or `_packed_specs`), each map's shard its whole rows however the mesh splits them (`whole_rows`). In a
    `shard_map` checking varying axes, each shard its own, the launch states its outputs' varying type
    (`sharding.varied_alike`) where a GPU compiles it; Pallas's interpreter evaluates the kernel's body on the
    shards' varying values, whose gathers by unvarying indices JAX refuses, so an interpreted call runs XLA's
    arithmetic there. Its mesh the context's, else the one its first operand's type places it on
    (`sharding.typed_mesh`), as its launch maps it (row 17924)."""
    if not generation.triton_runs() and any(
            jax.typeof(operand).mat.varying for operand in operands if operand is not None):
        return False
    with typed_mesh(operands[0]):
        return not automatic_axes() or spec is not None


def shard_spec(axes, first) -> jax.sharding.PartitionSpec | None:
    """How a split mesh places the `first` operand: as its own type states where every axis splitting it is
    explicit (`jax.typeof(first).sharding`), else as the logical `axes` the caller names, else, no axes
    named beside an automatic axis, as its type places it by its Explicit axes, each automatic one whole in
    a map (row 17873: an Explicit data split beside an Auto tensor axis); None where no mesh splits it or
    neither places it (an automatic mesh's, no axes named). Its mesh the context's, else the one `first`'s
    type places it on (`sharding.typed_mesh`, row 17924)."""
    with typed_mesh(first):
        split = automatic_axes()
        if not split:
            return None
        mesh = jax.sharding.get_abstract_mesh()
        if all(mesh.axis_types[mesh.axis_names.index(name)] == jax.sharding.AxisType.Explicit
               for name in split):
            return jax.typeof(first).sharding.spec
        if axes is not None:
            return placed_on_mesh(first, axes)
        typed = explicit_placement(jax.typeof(first))
        return None if typed is None else typed.spec


def _packed_specs(axes, gate_up) -> tuple[jax.sharding.PartitionSpec, jax.sharding.PartitionSpec] | None:
    """`(in_spec, out_spec)` for `packed_swiglu` (`[..., 2, H]` -> `[..., H]`) on a split mesh from
    `gate_up`'s explicit sharding or logical `axes` (`shard_spec`), each dimension's Explicit axes and the
    Auto ones `axes` name together as an unpacked SwiGLU's are (`whole_rows` of no whole dimension: a
    logical spec naming its features' Auto axis alone gathered the batch its type splits, row 17935), each
    its `reduced` axes (`sharding.reduced_by`, row 17929), or None if unplaced, rank < 2, or an Explicit
    axis splits the pair axis `-2` (row 822): a caller of the kernel's own whose pair a mesh axis splits,
    as the gated product makes it whole before either product reads it (`dew.nn.sharding.whole_along`, row
    12224). Logical axes never split the pair: `packed_axes` names none there."""
    if gate_up.ndim < 2:
        return None
    placed = explicit_spec(gate_up)
    if placed is not None and spec_partitions(placed.spec, gate_up.ndim)[-2] is not None:
        return None
    spec = shard_spec(_parted_axes(axes), gate_up)
    if spec is None:
        return None
    entries = spec_partitions(spec, gate_up.ndim)
    place = functools.partial(jax.sharding.PartitionSpec, reduced=reduced_by(gate_up))
    return place(*entries), place(*entries[:-2], entries[-1])


def whole_rows(first, axes, whole: int) -> tuple:
    """`(first, entries, placed)`: `first` with its last `whole` dimensions whole on every device (a row's
    features its mean square reads, a token's streams, a matrix of Sinkhorn's), the spec entries of its
    leading ones (its rows) each shard of a map holds, and its own Explicit placement (None where no Explicit
    axis splits it). An Explicit split of a whole dimension moves, the last first, onto the last leading
    dimension it divides beside the Explicit axes already splitting it, else gathers (`whole_along`).
    Auto axes then take the remaining space in logical order, one axis at a time
    (`sharding.placed_on_mesh`, rows 17036 and 17940). With no `axes` beside an Auto
    axis, its rows as its type places them, each Auto axis whole in a map (`shard_spec`, row 17873); refused
    (ValueError) where neither places it (an Auto mesh's, no axes named)."""
    lead, placed = first.ndim - whole, explicit_spec(first)
    if placed is not None:
        for axis in reversed(range(lead, first.ndim)):
            now = spec_partitions(jax.typeof(first).sharding.spec, first.ndim)
            moving = mesh_axes(now[axis])
            if moving:
                # Prefer a destination preserving every split in the current
                # layout before making room for the Explicit axes alone.
                layout = shard_spec(axes, first)
                held = spec_partitions(layout, first.ndim) if layout is not None else now
                onto = next((dim for spec in (held, now) for dim in reversed(range(lead))
                             if first.shape[dim] % math.prod(placed.mesh.shape[name]
                                 for name in (*mesh_axes(spec[dim]), *moving)) == 0), None)
                first = whole_along(first, axis, onto=onto)
    spec = shard_spec(axes, first)
    if spec is None:
        raise ValueError(f"a mesh splits a row kernel's operand {first.shape} that no named logical axes or "
                         f"explicit placement states")
    return first, spec_partitions(spec, first.ndim)[:lead], placed


@overload
def _per_shard[T](local: Callable[..., T], axes, operands, replicated, whole: int = 0, kept: int | None = None
                  ) -> T: ...


@overload
def _per_shard(local, axes, operands, replicated, whole: int, kept: tuple[int, ...]) -> tuple: ...


def _per_shard(local, axes, operands, replicated, whole: int = 0, kept: int | tuple[int, ...] | None = None):
    """`local(*operands)` as it runs: whole where no mesh axis splits, else on each shard (`on_shards`) of
    whole rows, the first operand's last `whole` dimensions whole on every device (`whole_rows`), the others
    placed as its rows and those marked `replicated` (a norm's weight) whole on every shard, widened
    (`_widened`), so the weight's gradient sums over the shards before it is rounded to its own dtype. Every
    output takes the first operand's place, an Explicit one's as it was given; with `kept`, each keeps only
    the last `kept` of the first's whole dimensions (a collapsed read's features of its streams'), or each
    output its own of a tuple (written streams beside a value a row: `formed_statistics`). Its map on the
    context's mesh, else on the one its first operand's type places it on (`sharding.typed_mesh`, row
    17924); its rows and outputs `reduced` as its rows' types all are, on the map and placed back alike
    (`sharding.reduced_by`, rows 17929 and 17979), its public dispatch taking partial sums
    (`sharding.sums_first`)."""
    with typed_mesh(operands[0]):
        if not automatic_axes():
            return local(*operands)
        first, entries, placed = whole_rows(operands[0], axes, whole)
        kept = whole if kept is None else kept
        weights = {index for index, replicated in enumerate(replicated) if replicated}
        reduced = reduced_by(*(operand for index, operand in enumerate(operands) if index not in weights))

        def kept_spec(dims: int) -> jax.sharding.PartitionSpec:
            return jax.sharding.PartitionSpec(*entries, *(None,) * dims, reduced=reduced)

        specs = tuple(map(kept_spec, kept)) if isinstance(kept, tuple) else kept_spec(kept)
        outputs = on_shards(local, kept_spec(whole),
                            tuple(_widened(operand) if index in weights else operand
                                  for index, operand in enumerate((first, *operands[1:]))), weights,
                            out_specs=specs)
        if placed is None:
            return outputs
        given = spec_partitions(placed.spec, first.ndim)

        def back(dims: int) -> jax.sharding.NamedSharding:
            return jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(
                *given[:first.ndim - whole], *given[first.ndim - dims:], reduced=reduced))

        if isinstance(kept, tuple):
            return tuple(jax.sharding.reshard(each, back(dims))
                         for each, dims in zip(outputs, kept, strict=True))
        return jax.tree.map(lambda each: jax.sharding.reshard(each, back(kept)), outputs)


def _norm_whole(x, scale, inject) -> int:
    """The last dimensions of a norm's rows `x` each shard holds whole (`_per_shard`'s `whole`): its
    features; a periodic weight's rows too, each period of rows whole on a shard, its residues the weight's
    rows; an injected branch's groups, each shard's branch a row of its whole groups."""
    return 2 if inject is not None else 1 if scale is None else max(1, scale.ndim)


@dataclasses.dataclass(frozen=True)
class NormCase:
    """A norm call as the norm selector reads it (`NORM`): the `dtypes` it reads and writes (its input,
    its output, its weight's and its gate's where it has them) and whether it is `empty` (no rows or no
    feature axis); whether its weight is a vector over the features (`scale_fits`), a
    residual branch is the input's shape and adds in its dtype (`branch_fits`) and a gate its shape
    (`gate_fits`), and its operands' mesh placement fits (`placed`); whether an activation the kernel does
    not apply follows it (`activated`: none `elementwise`), its statistics are fp32's and a gated norm's
    `activation` (None for a plain one); every gated form (`GATED_FORMS`) the kernels take alike."""
    dtypes: tuple[np.dtype, ...]
    empty: bool
    scale_fits: bool
    branch_fits: bool
    gate_fits: bool
    placed: bool
    activated: bool
    fp32_statistics: bool
    activation: str | None
    written_fits: bool = True

    @property
    def received(self) -> bool:
        """Whether the fused norm is the default over rows like these (`NORM`): bf16 or fp16 rows, which a
        receipt measured faster or on par, a residual branch joining them or not (the pre-norm seam, an
        injected one: an H100's stream rows trained in 0.74x QuACK's time, row 16760, and its composed step
        ran every hyper-connection seam in XLA's for want of the route, row 16793), at every width: a row
        wider than a program's register tile walks its columns in steps (row 820), where a cap on the width
        left a 12288-wide model's H100 seams to XLA's (row 17527)."""
        return jnp.dtype(self.dtypes[0]) in RECEIVED


GATED_FORMS = ('gate after', 'gate after, rounded', 'gate first', 'gate first, rounded')
"""A gated norm's forms (`dew.nn.norms.OutputNorm`): its gate after the weighted norm
(Qwen3-Next's) or before the norm (Mamba-2's), its weight wide or after the normalized rows round to the
output's dtype. The kernel computes the first alone."""


def norm_case(x, scale, dtype, axes, *, branch=None, gate=None, epilogue=None, fp32_statistics=True,
              activation=None, inject=None) -> NormCase:
    """The `NormCase` of a norm over `x` and its weight `scale`, a residual `branch`, a `gate` and an
    activation after it (`epilogue`, None for none). A branch adds in `x`'s dtype, as the stream's own add
    does, times `inject` where given: `x` a grouped stream `[..., groups, features]`, the branch a row of its
    groups (`[..., features]`) and the injection a value a group (`[..., groups]`); a gate is read in fp32
    whatever its float dtype, as the XLA arithmetic widens it."""
    return NormCase(
        dtypes=tuple(jnp.dtype(dtype_of) for dtype_of in (x.dtype, dtype, *(
            operand.dtype for operand in (scale, gate) if operand is not None))),
        empty=not x.shape or x.size == 0,
        scale_fits=scale is None or scale.shape == x.shape[-1:] or (scale.ndim == 2 and x.ndim >= 2
                                                                    and scale.shape == x.shape[-2:]),
        # A branch no wider than the stream: its sum the stream's dtype, as an fp32 residual stream and a
        # bf16 block output's (`residual_in_fp32`) is.
        branch_fits=branch is None or (_branch_fits(x, branch, inject) and jnp.result_type(
            x, branch, *(() if inject is None else (inject,))) == x.dtype),
        gate_fits=gate is None or gate.shape == x.shape,
        # Any placement a map runs on whole rows (`_per_shard`, `_norm_whole`).
        placed=_placed((x, scale, branch, gate, inject), shard_spec(axes, x)),
        activated=epilogue is not None and not elementwise(epilogue, x.shape),
        fp32_statistics=fp32_statistics, activation=activation)


def _branch_fits(x, branch, inject) -> bool:
    """Whether `branch` joins `x`'s rows as the kernel reads it: of `x`'s shape, or, injected, a row of each
    of its groups of rows (`[..., groups, features]` beside a `[..., features]` branch and `[..., groups]`
    injection)."""
    if inject is None:
        return branch.shape == x.shape
    return x.ndim >= 2 and branch.shape == (*x.shape[:-2], x.shape[-1]) and inject.shape == x.shape[:-1]


NORM_SUPPORTS: tuple[Requirement[NormCase], ...] = (
    Requirement('capability', lambda case: generation.cuda_at_least(8, 0),
                "the norm's kernels need a CUDA GPU of sm80 or later", row=INHERENT),
    Requirement('activation', lambda case: not case.activated,
                "the norm is followed by an activation that is not elementwise or that Pallas's Triton "
                "lowering does not take (`elementwise`), which the kernel cannot apply", row=INHERENT),
    Requirement('statistics', lambda case: case.fp32_statistics,
                "input-dtype statistics round each reduction step; the kernel reduces in fp32",
                row=INHERENT),
    Requirement('gate_activation', lambda case: case.activation in (None, 'silu', 'sigmoid'),
                lambda case: f"the gated kernel gates by silu or sigmoid, not {case.activation!r}",
                row=INHERENT),
    *_dtype_requirements('RMSNorm', NormCase),
    Requirement('empty', lambda case: not case.empty, "RMSNorm needs nonempty rows with a feature axis",
                row=INHERENT),
    Requirement('scale', lambda case: case.scale_fits,
                "the kernel takes a vector scale over the features, or one a row of each period of rows "
                "(`[groups, features]` over rows laid `[..., groups, features]`), not another broadcast",
                row=INHERENT),
    Requirement('branch', lambda case: case.branch_fits,
                "a residual branch must match the normalized input's shape, or an injected one a row of its "
                "groups, and add in its dtype",
                row=INHERENT),
    Requirement('gate', lambda case: case.gate_fits, "a gate must match the normalized input's shape",
                row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits RMSNorm's operands by automatic axes the caller does not name (no placement "
                "states its rows), or an interpreted call's in a shard map checking varying axes",
                row=INHERENT),
)
"""The fused norms' requirements: a plain, stream and gated RMSNorm over fp32 or bf16 rows, with fp32
statistics, a vector weight, and operands placed as the kernel reads them; a row wider than a program's
register tile walks its columns in steps."""

RECEIVED = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
"""The dtypes whose rows the fused norm and SiLU product measured faster than XLA's fusions of the same math,
or on par, on every generation timed (a small model's rows in bf16 and fp16 on an A100 and an H100, forward
and reverse; a 4B step's in bf16 on a B200). A generation no receipt timed takes the same rule (a default
route lands on the receipts held; only a speed claim waits on its own)."""

FUSED_NORM = Kernel[NormCase]('pallas', NORM_SUPPORTS)
"""The fused norm's kernel."""



def _refused(reason: str) -> Callable[[str], selection.KernelRefused]:
    """The fused norm's refusal of a call for `reason`, given its why (a side `formed_rows` lays none of)."""
    return lambda why: selection.KernelRefused(Choice.RMS_NORM.value, FUSED_NORM.name,
                                               selection.Refusal(reason, why), iter(()))

NORM: Op[NormCase] = Op(Choice.RMS_NORM, (FUSED_NORM, Kernel('xla', (), generic=True)),
                        lambda case: 'pallas' if case.received else 'xla')
"""The norm selector: the fused kernel over rows a receipt measured (`NormCase.received`) where its
requirements hold, else XLA's arithmetic."""

WRITTEN_SUPPORTS: tuple[Requirement[NormCase], ...] = (
    *NORM_SUPPORTS,
    Requirement('register_budget', lambda case: case.written_fits,
                "a single output part of the formed write exceeds the hardware register budget",
                row=INHERENT),
)
FUSED_WRITTEN = Kernel[NormCase]('pallas', WRITTEN_SUPPORTS)

WRITTEN: Op[NormCase] = Op(Choice.RMS_NORM, (FUSED_WRITTEN, Kernel('xla', (), generic=True)),
                           lambda case: 'pallas')
"""A hyper-connection's written streams' selector (`formed_statistics`): its launch wherever the fused norm's
requirements hold, a run's norms' choice (`rms_norm`) naming it alike: it writes the streams once, where XLA
writes them and reads them back for their squares and the next site's map, whatever a norm's receipt."""


def rms_kernel(implementation: str, x, scale, dtype, fp32_statistics: bool, *,
               branch=None, axes=None, epilogue=None, inject=None) -> str:
    """Resolve RMSNorm without changing its arithmetic, a mesh's split of its features or groups moved onto
    its rows (`_per_shard`). Float64 and input-dtype statistics belong to XLA, and so do a residual `branch`
    the stream's own add would broadcast or cast and an activation after the norm that is not `elementwise`.
    `axes`, `x`'s logical axes, places the kernel on a mesh (`_placed`)."""
    case = norm_case(x, scale, dtype, axes, branch=branch, epilogue=epilogue,
                     fp32_statistics=fp32_statistics, inject=inject)
    return _selected(NORM, case, implementation)


def collapsed_rms_kernel(implementation: str, streams, pre, scale, dtype, fp32_statistics: bool, *, axes=None,
                         epilogue=None) -> str:
    """Resolve a hyper-connection's read and its norm (`collapsed_rms_norm`) through the norm's selector
    (`NORM`): its case an injected grouped stream's (`norm_case`'s `inject`, the streams `[..., parts,
    features]` and `pre` a value a part: `rms_kernel`'s), placed wherever its map runs whole rows
    (`_per_shard`: a split of the streams or their features moved onto the tokens), `axes` the read's
    logical axes, the streams' (`_parted_axes`)."""
    return rms_kernel(implementation, streams, scale, dtype, fp32_statistics, axes=_parted_axes(axes),
                      epilogue=epilogue, inject=pre)


def gated_rms_kernel(implementation: str, x, gate, scale, dtype, activation: str, *, axes=None) -> str:
    """Resolve the gated RMSNorm (`gated_rms_norm`), of any form (`GATED_FORMS`), through the norm's selector
    (`NORM`); other gates keep their XLA arithmetic."""
    return _selected(NORM, norm_case(x, scale, dtype, axes, gate=gate, activation=activation), implementation)


@dataclasses.dataclass(frozen=True)
class SwigluCase:
    """A SiLU product as the SwiGLU selector reads it (`SWIGLU`): its operands' `dtypes` and the dtype
    their product `promotes` to (weak types honoured, as the operands' own promotion is), whether they
    share a shape the kernel reads (`shape_fits`) and whether their mesh placement fits (`placed`)."""
    dtypes: tuple[np.dtype, ...]
    promotes: np.dtype
    shape_fits: bool
    placed: bool

SWIGLU_SUPPORTS: tuple[Requirement[SwigluCase], ...] = (
    Requirement('capability', lambda case: generation.triton_runs(),
                "the SiLU product needs a Pallas Triton lowering", row=INHERENT),
    *_dtype_requirements('SwiGLU', SwigluCase),
    Requirement('shape', lambda case: case.shape_fits,
                "SwiGLU needs nonempty equal shapes, not broadcasting, or a packed [..., 2, H] gate and up",
                row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits SwiGLU's operands by automatic axes the caller does not name, or an "
                "interpreted call's in a shard map checking varying axes", row=INHERENT),
)
"""The fused SiLU products' requirements: fp32, bf16 or fp16 operands of one shape (mixed ones apart, their
product promoted), apart or packed, placed as the kernel reads them."""


FUSED_SWIGLU = Kernel[SwigluCase]('pallas', SWIGLU_SUPPORTS)
"""The fused SiLU product's kernel."""

SWIGLU: Op[SwigluCase] = Op(Choice.SWIGLU, (FUSED_SWIGLU, Kernel('xla', (), generic=True)),
                            lambda case: 'pallas' if case.promotes == jnp.dtype(jnp.bfloat16) else 'xla')
"""The SwiGLU selector: the fused product of bf16 operands (`RECEIVED`) where its requirements hold, else
XLA's arithmetic. A product of the operands' common dtype, so a bf16 gate over an fp32 up (Gemma-4's per-
layer input) is an fp32 product, which no receipt covers: XLA fuses its converts and neighbours into one
pass the kernel's launch splits (8 layers of Dory's 1 x 2048 nGPT block on an A100 ran a step slower through
the kernel). A kernel named per call or by `chosen` runs as named."""


def swiglu_kernel(implementation: str, gate, up, *, axes=None) -> str:
    """Resolve the SiLU product only. GeGLU and SiTU keep their own XLA arithmetic; broadcasting or mixed
    operand dtypes also stay there. `axes`, the operands' logical axes, places the kernel on a mesh
    (`_placed`)."""
    case = SwigluCase(dtypes=(jnp.dtype(gate.dtype), jnp.dtype(up.dtype)),
                      promotes=jnp.dtype(jnp.result_type(gate, up)),
                      shape_fits=gate.shape == up.shape and bool(gate.shape) and gate.size > 0,
                      placed=_placed((gate, up), shard_spec(axes, gate)))
    return _selected(SWIGLU, case, implementation)


def packed_swiglu_kernel(implementation: str, gate_up, *, axes=None) -> str:
    """Resolve the SiLU product of one packed projection's `[..., 2, H]` output (`packed_swiglu`),
    through the SwiGLU selector (`SWIGLU`), whose kernel reads the halves where the projection wrote them.
    `axes` are the product's logical axes, `[..., H]`'s."""
    return _packed_choice(implementation, gate_up, _packed_specs(axes, gate_up))


def _packed_choice(implementation, gate_up, specs) -> str:
    case = SwigluCase(dtypes=(jnp.dtype(gate_up.dtype),), promotes=jnp.dtype(gate_up.dtype),
                      shape_fits=gate_up.ndim >= 2 and gate_up.shape[-2] == 2 and gate_up.size > 0,
                      placed=_placed((gate_up,), None if specs is None else specs[0]))
    return _selected(SWIGLU, case, implementation)


def _laid_streams(x, formed_sides: tuple, formed, collapse) -> tuple[tuple, tuple, jnp.dtype, tuple | None]:
    """The operands a norm launch lays its rows by, their roles among a row's parts (`rows.PARTED`, read
    where its rows are collapsed streams), its streams' dtype and the row engine's `formed`: `x` a row's
    streams side by side, or with `formed` (`formed_rows.Formed`, as its launch takes it: `tuning.Prepared`)
    the side it forms them by and the rest of their sides (`formed_sides`), never the streams."""
    if formed is None:
        return (x,), ("rows",), x.dtype, None
    if collapse is None:
        raise ValueError("a norm launch forms streams only where it reads them collapsed")
    made = formed_rows.taken(formed)
    return (x, *formed_sides), made.roles, jnp.dtype(made.dtype), (formed, 1 + len(formed_sides))


def _col(value, target):
    """A scalar a row, already spread across its lanes on a grouped warp."""
    return value if value.ndim == target.ndim else value[:, None]


@tuning.lowered_once(('row_block', 'warps', 'epsilon', 'dtype', 'offset', 'stored', 'after_cast',
                      'inverse_rounded', 'activation', 'weight_first', 'epilogue', 'interpret', 'gate_first',
                      'rounded', 'formed'))
def _forward_rows(x, branch, scale, gate, inject=None, collapse=None, formed_sides: tuple = (), *,
                  row_block: int, warps: int, epsilon: float, dtype, offset: bool, stored, after_cast: bool,
                  inverse_rounded: bool, activation: str, weight_first: bool, epilogue, interpret: bool,
                  gate_first: bool = False, rounded: bool = False,
                  formed: formed_rows.Formed | None = None) -> tuple:
    """The norm's forward over `[rows, width]` as one row reduction (`rows.reduce_rows`): each row's sum of
    squares of the rows it normalizes, then the normed rows, the stream `x + branch` where a branch joins, and
    each row's mean square with epsilon, whose inverse root the norm multiplies by. A branch of fewer rows
    joins each of its rows to the next rows in turn, times `inject`, one value a row (`[rows]`) rounded to the
    stream's dtype before it adds: a hyper-connection's write into its streams (`stream_rms_norm`'s `inject`).
    With `collapse` (`[rows, parts]`), `x` a row's `parts` streams side by side (`[rows, parts * width]`) the
    norm reads as one, their sum at `collapse`'s weights in fp32 rounded to the streams' dtype (`_collapsed`),
    the stream its output; with `formed` (`formed_rows.Formed`), the streams formed in the launch from their
    sides, never read (`x` the side it lays its rows by, `formed_sides` the rest: `formed_rows.formed_sides`),
    as the reverse forms them (`_reverse_rows`). Lowered once a configuration (`tuning.lowered_once`), so a
    model's same-shape layers call one launch."""
    from dew.nn.kernels.templates import rows

    parts = 1 if collapse is None else collapse.shape[1]
    width, out = x.shape[1] // parts, jnp.dtype(dtype)

    def terms(x, branch, gate, inject, collapse, *, weight, statistic, mask):
        del statistic, mask
        if collapse is not None:
            x = _collapsed(x, collapse, stream_dtype, interpret)
        if inject is not None:
            # The injected branch rounds to the stream's dtype first, as the write's own product does.
            branch = _round(inject * branch, stream_dtype, interpret)
        if branch is not None:
            # The residual sum rounds to the stream's dtype, as the block's own add does.
            x = _round(x + branch, stream_dtype, interpret)
        stream = x
        if gate_first:
            # The gate first (`OutputNorm.gate_first`, Mamba-2's): the norm's rows the gated ones.
            x = x * activation_and_slope(gate, activation)[0]
        return jnp.square(x), (stream, x, gate, weight)

    def finish(carry, total):
        stream, x, gate, weight = carry
        mean = total * (1.0 / width)
        inverse = jax.lax.rsqrt(mean + epsilon)
        if weight is not None:
            weight = _offset(weight, offset, stored, interpret)
            weight = _round(weight, out, interpret) if rounded else weight
        gate = None if gate_first else gate
        multiplier = _col(_rounded_inverse(inverse, inverse_rounded, out, interpret), x)
        rounding = (functools.partial(_round, dtype=out, interpret=interpret)
                    if (after_cast or rounded) and weight is not None else None)
        y = rms_weighted(x, multiplier, weight=weight, rounded=rounding, weight_first=weight_first,
                         gate=None if gate is None or rounded else activation_and_slope(gate, activation)[0])
        if gate is not None and rounded:
            y = _round(y, out, interpret) * activation_and_slope(gate, activation)[0]
        if epilogue is not None:
            # The activation after the norm, on its fp32 result before the one cast (`RMSNorm.activation`).
            y = epilogue(y)
        return (y, stream), mean + epsilon

    sources, first, stream_dtype, engine = _laid_streams(x, formed_sides, formed, collapse)
    y, stream, mean_square = rows.reduce_rows(
        (*sources, branch, gate, inject, collapse), terms, finish, name="rms_norm_forward",
        dtypes=(out, None if branch is None and collapse is None else stream_dtype), interpret=interpret,
        weight=scale, grouped=True, row_block=row_block, warps=warps,
        mosaic=_warpgroup_lowers(epilogue, reverse=False, interpret=interpret), parts=parts,
        parted=() if collapse is None else (*first, None, None, None, "values"), formed=engine)
    return y, stream, mean_square


def _collapsed(streams: tuple, weights: tuple, dtype, interpret: bool):
    """A row's streams (`streams`, a tile a stream) summed at their `weights` (a value a row a stream) in
    fp32, from the first, rounded once to `dtype`: `hyper_connections.collapse_by`'s read, in its order."""
    total = weights[0] * streams[0]
    for stream, weight in zip(streams[1:], weights[1:], strict=True):
        total = total + weight * stream
    return _round(total, dtype, interpret)


def _offset(weight, offset: bool, stored, interpret: bool):
    """A weight row read in fp32 as the norm multiplies by it: the offset added in the stored weight's dtype
    (a bf16 weight's too) where the model offsets it."""
    return _round(weight + 1.0, stored, interpret) if offset else weight


def _rounded_inverse(inverse, rounded: bool, dtype, interpret: bool):
    """The fp32 inverse RMS a row multiplies by: rounded to `dtype` first where the model rounds it
    (`dew.nn.norms.unweighted_rmsnorm`), whose product with the input then rounds once."""
    return _round(inverse, dtype, interpret) if rounded else inverse


def _rsqrt_slope(inverse, mean_square):
    """The derivative of each row's inverse RMS by its mean square (with epsilon), as XLA's rsqrt
    transposes it: `-0.5 * (inverse / mean_square)`, both the forward's own values. Where the direct
    and reduced cotangents cancel, this keeps the inverse's one rounding in both; the cube of the
    inverse took it three times (a row of 0.5 under cotangents of 1.5 * 2**119 came out farther than
    XLA's from float64)."""
    return -0.5 * (inverse / mean_square)


def _reverse_terms(x, dy, gate, mean_square, weight, mask, *, narrow, after_cast: bool, inverse_rounded: bool,
                   activation: str, weight_first: bool, epilogue, weighted: bool, interpret: bool,
                   rounded: bool = False):
    """A tile of rows' reverse terms before any row reduction: the multiplier the forward took (its
    inverse root, rounded where `inverse_rounded`), the normalized rows (rounded to `narrow` where
    `after_cast`), the cotangent past the epilogue and the gate, and the gate's own cotangent (None
    without one). The narrow kernel takes them of a whole row, the wide one of each step of its columns."""
    inverse = jax.lax.rsqrt(mean_square)
    # The rounded inverse multiplies the input; the rounding passes its cotangent on unchanged.
    multiplier = _rounded_inverse(inverse, inverse_rounded, narrow, interpret)
    mul = _col(multiplier, x)
    normalized = x * mul
    if after_cast:
        normalized = _round(normalized, narrow, interpret)
    if epilogue is not None:
        product = rms_weighted(x, mul, weight=weight if weighted else None,
                               rounded=functools.partial(_round, dtype=narrow, interpret=interpret)
                               if after_cast and weighted else None, weight_first=weight_first)
        # Its derivative forward (an `elementwise` activation's slope at each entry, times the cotangent):
        # a reverse launch traces inside its step's own backward pass, where a nested pullback does not.
        dy = dy * jax.jvp(epilogue, (product,), (jnp.ones_like(product),))[1]
        # A lane past the row's width read zeros, at which an activation's derivative may be no number
        # (zero times an infinite slope): its cotangent is zero, so no reduction reads it.
        dy = jnp.where(mask, dy, 0.0)
    dgate = None
    if gate is not None:
        # The gate's cotangent reads the weighted norm (a rounded form's rounded, as its forward gates it);
        # the norm's, the gated one.
        activated, slope = activation_and_slope(gate, activation)
        weighted = normalized * weight
        dgate = dy * (_round(weighted, narrow, interpret) if rounded else weighted) * slope
        dy = dy * activated
    return inverse, multiplier, normalized, dy, dgate


def _input_cotangent(m, x, multiplier, inverse, mean_square, reduced, narrow, width: int,
                     inverse_rounded: bool, interpret: bool):
    """The input's cotangent of a tile of rows from their whole rows' `reduced` (`_reverse_rows`' sum):
    the direct product and the reduction's share. Where `inverse_rounded` (XLA's and torch's rounding of
    `x * inverse.astype(narrow)`), each rounds to `narrow` and the reduction's share rounds apart before the
    two join (the store rounds the join), so a rounding the inverse took recurs in both and cancels where
    they do; rsqrt's half in its coefficient and the square's two apart, as XLA's transposes keep them, so
    no product overflows. Else as XLA's square VJP keeps them apart, the reduction of the normalized rows
    over the mean square's own slope (ledger 2692: near fp32's largest the slope underflows)."""
    mul = _col(multiplier, x)
    if inverse_rounded:
        direct = _round(m * mul, narrow, interpret)
        correction = _round(reduced, narrow, interpret) * _rsqrt_slope(inverse, mean_square) * (1.0 / width)
        return direct + _round((2.0 * x) * _col(correction, x), narrow, interpret)
    correction = reduced * (-0.5 / mean_square) * (1.0 / width)
    return m * mul + (2.0 * x) * _col(correction, x)


@tuning.lowered_once(('row_block', 'programs', 'warps', 'offset', 'stored', 'after_cast', 'inverse_rounded',
                      'activation', 'weight_first', 'epilogue', 'interpret', 'gate_first', 'rounded',
                      'cotangent', 'stored_as', 'side_parts', 'formed'))
def _reverse_rows(x, scale, gate, mean_square, dy, ds, branch=None, collapse=None, sides: tuple = (),
                  formed_sides: tuple = (), *, row_block: int, programs: int, warps: int, offset: bool,
                  stored, after_cast: bool, inverse_rounded: bool, activation: str, weight_first: bool,
                  epilogue, interpret: bool, gate_first: bool = False, rounded: bool = False, cotangent=None,
                  stored_as: tuple[formed_rows.Tile, ...] = (), side_parts: tuple[str | None, ...] = (),
                  formed: formed_rows.Formed | None = None) -> tuple:
    """The norm's reverse over `[rows, width]` as one row reduction (`rows.reduce_rows`, at the forward's mean
    squares): each row's reduction for its input's cotangent, then the input's cotangent with the stream's own
    `ds` added in fp32, the gate's, and each program's partial sums of the weight's (a periodic weight's
    program its residue's rows), plain fp32 sums. With `branch`, an injected branch a row of each group of
    rows (`[rows // n, width]`), each row's injection's cotangent too: its input's cotangent times the branch
    summed along it in fp32, as the map forms it (`reduce_rows`' `along`), None without. With `collapse`
    (`[rows, parts]`), `x` a row's streams side by side the forward read collapsed (`_forward_rows`): their
    cotangents (`[rows, parts * width]`) each its weight times the read's, and each weight's (`[rows, parts]`,
    fp32) its stream times the read's summed along the row. With `cotangent` (`formed_rows.Cotangent`), the
    input's cotangent's consumers fused: `cotangent(dx, *side tiles)` on each tile of it once its own `ds` is
    added, rounded to its stored dtype, each of `sides` (`[rows // n, width]` or `[rows // n]`, laid as the
    row engine spreads an operand) read beside it at its tile in its own dtype, its outputs stored beside the
    input's cotangent in `stored_as`'s dtypes, returned after the rest; on collapsed rows, each stream's
    cotangent its own tile of the consumers, each side read as `side_parts` states its role among the streams
    (`rows.PARTED`: 'rows' a stream's row, `[rows // n, parts * width]`; 'values' a value a stream, `[rows //
    n, parts]`; None the streams' one), their outputs stored a stream a part and the streams' own cotangent
    not stored (the hooked pullback's first result is its consumers'), or, a hook taking every stream's tile
    at once, summed over the parts or along the row as `stored_as` states (`formed_rows.Row`,
    `formed_rows.RowSums`). With `formed`, the streams formed in the launch from their sides, never read
    (`_laid_streams`), their cotangent the formed streams'. Lowered once a configuration, as the forward."""
    from dew.nn.kernels.templates import rows

    if collapse is not None and branch is not None:
        raise ValueError("a norm's reverse reads its rows collapsed from streams or injected with a branch, "
                         "not both")
    collapsed = collapse is not None
    side_dtypes, dx_dtype, parted = formed_rows.hook_dtypes(cotangent, sides, stored_as, side_parts,
                                                            collapsed=collapsed)
    parts = 1 if collapse is None else collapse.shape[1]
    sources, first, x_dtype, engine = _laid_streams(x, formed_sides, formed, collapse)
    width, narrow = x.shape[1] // parts, dy.dtype
    reverse = functools.partial(_reverse_terms, narrow=narrow, after_cast=after_cast or rounded,
                                inverse_rounded=inverse_rounded, activation=activation,
                                weight_first=weight_first, epilogue=epilogue, weighted=scale is not None,
                                interpret=interpret, rounded=rounded)

    def terms(x, gate, dy, ds, branch, collapse, *read, weight, statistic, mask):
        streams = x
        # Each side tile in its own dtype, as the consumers it fuses read it (the row engine reads it fp32).
        held = () if cotangent is None else tuple(
            tuple(each.astype(dtype) for each in side) if isinstance(side, tuple) else side.astype(dtype)
            for side, dtype in zip(read, side_dtypes, strict=True))
        if collapse is not None:
            # The read the forward normalized, formed again from its streams (`_collapsed`).
            x = _collapsed(streams, collapse, x_dtype, interpret)
        if weight is None:
            weight = jnp.ones(x.shape[-1:], jnp.float32)
        else:
            # A rounded form's weight in the output's dtype, as its forward multiplies by it.
            weight = _offset(weight, offset, stored, interpret)
            weight = _round(weight, narrow, interpret) if rounded else weight
        first = None
        if gate_first:
            # The norm's rows the gated ones, as the forward took them; the gate's terms after the norm's.
            activated, slope = activation_and_slope(gate, activation)
            first, x, gate = (x, activated, slope), x * activated, None
        inverse, multiplier, normalized, dy, dgate = reverse(x, dy, gate, statistic, weight, mask)
        m = dy * weight
        # The input cotangent's row reduction, a product a lane (`_input_cotangent`): `m * x` rounded where
        # `inverse_rounded`, else `m * x * inverse` (normalized, so no product overflows: ledger 2692).
        summands = (_round(m * x, narrow, interpret) if inverse_rounded else m * (x * _col(inverse, x)))
        return summands, (x, ds, statistic, inverse, multiplier, normalized, m, dy, dgate, first, branch,
                          (streams, collapse) if collapse is not None else None, held)

    def finish(carry, total):
        x, ds, mean_square, inverse, multiplier, normalized, m, dy, dgate, first, branch, collapsed, held = (
            carry)
        dx = _input_cotangent(m, x, multiplier, inverse, mean_square, total, narrow, width, inverse_rounded,
                              interpret)
        if first is not None:
            # A gate-first norm's gated rows' cotangent, the input's times the activation and the gate's times
            # the input and the activation's slope.
            ungated, activated, slope = first
            dx, dgate = dx * activated, dx * ungated * slope
        if ds is not None:
            # The stream's own cotangent joins in fp32, one rounding for the sum.
            dx = dx + ds
        if collapsed is not None:
            # The read's rounding passes its cotangent on unchanged: each stream's is its weight times the
            # read's, a tile a stream; each weight's, its stream times the read's summed along the row.
            streams, weights = collapsed
            dstreams = tuple(weight * dx for weight in weights)
            if cotangent is None:
                return (dstreams, dgate), dy * normalized, tuple(stream * dx for stream in streams)
            # The streams' cotangents' consumers, each output a tile a stream, summed over the streams or, as
            # the rows' sums are, along the row (`stored_as`), the streams' own cotangent not stored.
            stored, summed = formed_rows.laid_outputs(
                formed_rows.streams_consumed(cotangent, parted, dstreams, held, dx_dtype), stored_as)
            return (None, *stored, dgate), dy * normalized, (*(stream * dx for stream in streams), *summed)
        fused = () if cotangent is None else tuple(cotangent(dx.astype(dx_dtype), *(
            jnp.broadcast_to(side, dx.shape) for side in held)))
        if branch is None:
            return (dx, *fused, dgate), dy * normalized
        # The injection's cotangent's summands: the input's, unrounded, times the branch it was written with.
        return (dx, *fused, dgate), dy * normalized, (dx * branch,)

    # Its consumers' outputs as it writes them, its rows' sums along the row (`along`); its streams' own
    # cotangent not stored where its consumers are fused (`finish`).
    stored_dtypes, sums = formed_rows.stored_dtypes(stored_as, parted=collapsed, parts=parts)
    own = None if collapsed and cotangent is not None else rows.Parted(x_dtype) if collapsed else x_dtype
    dx, *made = rows.reduce_rows(
        (*sources, gate, dy, ds, branch, collapse, *sides), terms, finish, name="rms_norm_backward",
        dtypes=(own, *stored_dtypes, None if gate is None else gate.dtype),
        interpret=interpret, weight=scale, statistics=mean_square, row_block=row_block, warps=warps,
        programs=programs, grouped=cotangent is None,
        mosaic=_warpgroup_lowers(epilogue, reverse=True, interpret=interpret),
        along=((rows.Along(jnp.float32, parts), *sums) if collapsed
               else (rows.Along(),) if branch is not None else ()), parts=parts,
        parted=(*first, None, None, None, None, "values", *side_parts) if collapsed else (), formed=engine)
    written, (dgate, *summed, partial) = made[:len(stored_dtypes)], made[len(stored_dtypes):]
    injected = summed[0] if summed else None
    fused = formed_rows.stored_outputs(written, summed[1:], stored_as)
    return (dx, dgate, injected, partial, *((fused,) if cotangent is not None else ()))


def _typed(backward, parameters: int = 0, *, choice: Choice = Choice.RMS_NORM):
    """`backward(saved, operands, cotangents)` with each operand's cotangent of the operand's varying type and
    dtype: summed over each manual axis it varies over and its operand does not (a weight replicated in a
    checked `shard_map`, whose shards' partial gradients its varying cast's transpose sums:
    `sharding.varied_alike`), then rounded to the operand's dtype (summed widened over the shards); the
    inputs' cotangents returned only with the last `parameters` operands' gradients formed (a norm's weight,
    `derivatives.with_gradients_formed`), each as its device forms it: a gradient no shards sum rounded to its
    stored dtype, a per-shard partial before its sum, so an input's cotangent waits on no cross-device sum, as
    a projection's per-shard reverse mode ties its own. Given a hook on the first operand's cotangent
    (`hooked`'s `hook` and `stored_as`, `_realized`), `backward` returns its fused outputs beside the
    cotangents, passed on as they are; a `formed` first operand (`_realized`'s) it is handed alike."""
    def typed(saved, operands, cotangents, **hooked):
        made = backward(saved, operands, cotangents, **hooked)
        hooked = {name: value for name, value in hooked.items() if name != "formed"}
        gradients, fused = (made[0], made[1]) if hooked else (made, None)
        # The first cotangent as its consumers read it: its own, or theirs where the launch stores only
        # theirs (a collapsed norm's).
        first = gradients[0]
        if first is None and fused:
            first = fused[0]
        if hooked and excess_axes(first, operands[0]):
            # The first cotangent a sum over manual axes still to take, which consumers of each device's
            # partial would read unsummed: they run as written, after the sum.
            raise selection.KernelRefused(choice.value, FUSED_NORM.name, selection.Refusal(
                "cotangent_side", f"the cotangent its consumers read is summed over the manual axes "
                f"{excess_axes(first, operands[0])} after the launch"), iter(()))
        local = tuple(gradient if gradient is None or operand is None or excess_axes(gradient, operand)
                      else gradient.astype(jax.typeof(operand).dtype)
                      for gradient, operand in zip(gradients, operands, strict=True))
        if parameters:
            inputs, formed = with_gradients_formed(local[:-parameters], local[-parameters:])
            local = (*inputs, *formed)
        typed_gradients = tuple(gradient if gradient is None or operand is None
                                else summed_to(gradient, operand).astype(jax.typeof(operand).dtype)
                                for gradient, operand in zip(local, operands, strict=True))
        return (typed_gradients, fused) if hooked else typed_gradients
    return typed


def _realized(forward, backward, *, hooking: bool = False, forming: bool = False) -> Realization:
    """A fused kernel's launch as the binder takes it (`derivatives.Realization`): its value and what its
    reverse reads saved (`forward(*operands)`), its first-order reverse mode the kernel's own
    (`backward(saved, operands, cotangents)`, `_typed`'s: one cotangent an operand, None for a None operand)
    at the operands' leaves a reverse pass differentiates (`live`), every higher order XLA's of the call's
    meaning. Its value is its primal too, where no derivative is taken: the span declared with its statement
    (`derivatives.bound_span`) a reader takes for the meaning (`norm_stage`: a product's prologue). With
    `hooking`, its pullback hooked too (`Realization.hooked`): `backward` takes a hook on its first operand's
    cotangent, whose consumers the algebra pass fuses into the reverse launch. With `forming`, its pullback
    with its first operand formed in the launch (`Realization.formed`): `backward` takes `formed`, a `Hook`
    making that operand's tiles from its sides, which the algebra pass fills with the program making it, the
    operand itself handed as a zero never read."""
    def pulled(saved, operands, cotangents, live, **formed):
        leaves = [gradient for gradient, operand in zip(backward(saved, operands, cotangents, **formed),
                                                        operands, strict=True) if operand is not None]
        return tuple(leaves[index] for index in live)

    def hooked(saved, operands, cotangents, live, *, hook, stored_as, operand=0, **formed):
        # The pullback with its first operand's cotangent's consumers fused (`_rms_backward_call`'s hook):
        # their outputs, then `pulled`'s other results, its first dropped (`Realization.hooked`, its one
        # hooked operand the first).
        if operand:
            raise ValueError(f"the reverse hooks its first operand's cotangent alone, not {operand}'s")
        gradients, fused = backward(saved, operands, cotangents, hook=hook, stored_as=stored_as, **formed)
        leaves = [gradient for gradient, operand in zip(gradients, operands, strict=True)
                  if operand is not None]
        return fused, tuple(leaves[index] for index in live if index)

    def value(*operands):
        return forward(*operands)[0]

    return Realization(value, launch=True, forward=forward, pulled=pulled, primal=value,
                       hooked=hooked if hooking else None, formed=pulled if forming else None)


class _Norm(NamedTuple):
    """One fused norm's static arithmetic: `_weight` widens its load in registers and adds any offset
    in the original `stored` dtype, including when the map supplied it widened for its transpose. The
    activation gates only a norm called with a gate."""
    epsilon: float
    dtype: str
    offset: bool
    stored: str
    after_cast: bool
    activation: str
    interpret: bool
    inverse_rounded: bool = False
    weight_first: bool = False
    """The weight folded into the inverse before the rows (`precision.rms_weighted`'s, Flax's association):
    the forward's one multiply's order, which the reverse repeats where an epilogue reads the product."""
    epilogue: Callable[[jax.Array], jax.Array] | None = None
    """An `elementwise` activation after the norm, on its fp32 result before the one cast
    (`RMSNorm.activation`, row 821); None for none."""
    gate_first: bool = False
    """A gated norm's gate before the norm (`norms.OutputNorm.gate_first`, Mamba-2's): the rows normalized
    the gated ones."""
    rounded: bool = False
    """A gated norm's normalized rows rounded to its output's dtype before its weight, rounded there too,
    multiplies them (`norms.OutputNorm.rounded`), the weighted norm rounded before a gate after it."""


@dataclasses.dataclass(frozen=True)
class _Relieved(tuning.Relieved[RowsConfig | ReverseConfig]):
    """A norm launch stepping past its refusals (`tuning.Relieved`): twice the warps up to `WARPS`' most,
    then half the rows down to one."""

    calibration_family: ClassVar[str | None] = "rows"

    def relief(self, ba, config: RowsConfig | ReverseConfig) -> tuple[RowsConfig | ReverseConfig, ...]:
        del ba
        return tuning.relieved(config, ("warps", tuning.twice, WARPS[1]), ("rows", tuning.halved, 1))


def _rows_variants(config: RowsConfig, width: int) -> tuple[RowsConfig, ...]:
    """A forward row launch's variants of `config` over rows `width` wide: a program's rows within twice the
    heuristic's register tile, at each of `WARPS`."""
    rows = max(1, 2 * ROW_ELEMENTS // pl.next_power_of_2(width))
    return _neighbours(config, rows=(1, rows), warps=WARPS)


def _row_width(ba) -> int:
    """A norm launch's row width: its input's, or with `collapse` one of the streams side by side it reads
    (`[rows, parts * width]`)."""
    collapse = ba.arguments.get('collapse')
    return ba.arguments['x'].shape[1] // (1 if collapse is None else collapse.shape[1])


def _norm_walk(ba, *, reverse: bool):
    """Choose the same row layout in both directions. Packed rows share a vector of weights and
    reduce within warps. Parts, repeated operands and side reductions need the full row engine."""
    from dew.nn.kernels.templates import rows

    args = ba.arguments
    x, scale, interpret = args['x'], args['scale'], args['interpret']
    width, size = _row_width(ba), x.shape[0]
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    period = scale.shape[0] if scale is not None and scale.ndim == 2 else 1
    lowers = rows.warpgroups(target, mosaic=True) and _warpgroup_lowers(
        args.get('epilogue'), reverse, interpret)
    branch = args.get('branch')
    if (lowers and args.get('collapse') is None and args.get('inject') is None
            and args.get('cotangent') is None
            and (branch is None or (not reverse and branch.shape == x.shape))):
        height = rows.grouped_height(target, size, width, period, x.dtype, mosaic=True, interpret=interpret)
        if height is not None:
            return height, True, period, target
    block = _row_block(width)
    whole = rows.whole_programs(target, size, width, period, 1, mosaic=lowers)
    if whole is not None and (block == 1 or "tcgen05" in target.architecture.issuers):
        return 1, True, period, target
    return block, False, period, target


@dataclasses.dataclass(frozen=True)
class RmsForward(_Relieved):
    """The norm's forward launch over `[rows, width]` (`_forward_rows`): the
    normed rows, the stream `x + branch` where a branch joins, and each
    row's mean square with epsilon, whose inverse root the norm multiplies by."""

    config_cls: ClassVar[type[RowsConfig]] = RowsConfig

    ROWS: ClassVar[tuple[str, ...]] = ('x', 'branch', 'gate', 'inject', 'collapse', 'formed_sides')

    HOOKS: ClassVar[tuple[str, ...]] = ('epilogue', 'formed')

    def traced(self, name: str, value) -> str | None:
        return formed_rows.traced(value) if name == 'formed' else _traced_epilogue(value)

    def _fwd(self, x: jax.Array, branch: jax.Array | None, scale: jax.Array | None, gate: jax.Array | None,
             inject: jax.Array | None = None, collapse: jax.Array | None = None, formed_sides: tuple = (), *,
             epsilon: float, dtype: str, offset: bool, stored: str, after_cast: bool, activation: str,
             interpret: bool, inverse_rounded: bool, weight_first: bool, config: RowsConfig, epilogue=None,
             gate_first: bool = False, rounded: bool = False, formed=None, return_residuals: bool = False):
        return _forward_rows(
            x, branch, scale, gate, inject, collapse, tuple(formed_sides), row_block=config.rows,
            warps=config.warps, epsilon=epsilon, dtype=dtype, offset=offset, stored=jnp.dtype(stored),
            after_cast=after_cast, inverse_rounded=inverse_rounded, activation=activation,
            weight_first=weight_first, epilogue=epilogue, interpret=interpret, gate_first=gate_first,
            rounded=rounded, formed=formed), None

    def _get_heuristics_config(self, ba) -> RowsConfig:
        block, direct, _, target = _norm_walk(ba, reverse=False)
        single = direct and block == 1 and ba.arguments["gate"] is None
        warps = _row_warps(_row_width(ba), target) if single else 4
        return RowsConfig(block, warps)

    def variants(self, ba) -> tuple[RowsConfig, ...]:
        return _rows_variants(ba.heuristics_config, _row_width(ba))


@dataclasses.dataclass(frozen=True)
class RmsBackward(_Relieved):
    """The norm's reverse launch (`_reverse_rows`): the input's gradient with
    the stream's own cotangent `ds` added, the gate's, and each program's
    partial sums of the weight's."""

    config_cls: ClassVar[type[ReverseConfig]] = ReverseConfig

    ROWS: ClassVar[tuple[str, ...]] = ('x', 'gate', 'mean_square', 'dy', 'ds', 'branch', 'collapse', 'sides',
                                       'formed_sides')

    HOOKS: ClassVar[tuple[str, ...]] = ('epilogue', 'cotangent', 'formed')

    def bind(self, *args, **kwargs):
        # Its outputs' layouts stated once, before its launch is keyed (`formed_rows.layouts`): a dtype and
        # its `Tile` one launch, which every reader past the binding takes as stated (rows 17678, 17728).
        bound = super().bind(*args, **kwargs)
        stored = formed_rows.layouts(bound.arguments.get('stored_as') or ())
        return type(bound)(bound.op, {**bound.arguments, 'stored_as': stored}) if stored else bound

    def traced(self, name: str, value) -> str | None:
        return (formed_rows.traced_cotangent(value) if name == 'cotangent'
                else formed_rows.traced(value) if name == 'formed' else _traced_epilogue(value))

    def _fwd(self, x: jax.Array, scale: jax.Array | None, gate: jax.Array | None, mean_square: jax.Array,
             dy: jax.Array, ds: jax.Array | None, branch: jax.Array | None = None,
             collapse: jax.Array | None = None, sides: tuple = (), formed_sides: tuple = (), *, offset: bool,
             stored: str, after_cast: bool, inverse_rounded: bool, activation: str, interpret: bool,
             config: ReverseConfig, weight_first: bool = False, epilogue=None, gate_first: bool = False,
             rounded: bool = False, cotangent=None, stored_as: tuple[formed_rows.Tile, ...] = (),
             side_parts: tuple[str | None, ...] = (), formed=None, return_residuals: bool = False):
        return _reverse_rows(
            x, scale, gate, mean_square, dy, ds, branch, collapse, tuple(sides), tuple(formed_sides),
            row_block=config.rows, programs=config.programs, warps=config.warps, offset=offset,
            stored=jnp.dtype(stored), after_cast=after_cast, inverse_rounded=inverse_rounded,
            activation=activation, weight_first=weight_first, epilogue=epilogue, interpret=interpret,
            gate_first=gate_first, rounded=rounded, cotangent=cotangent, stored_as=tuple(stored_as),
            side_parts=tuple(side_parts), formed=formed), None

    def _get_heuristics_config(self, ba) -> ReverseConfig:
        rows, width = ba.arguments['x'].shape[0], _row_width(ba)
        block, direct, period, target = _norm_walk(ba, reverse=True)
        programs = max(1, pl.cdiv(rows, period * block * ROW_BLOCKS))
        ungated = ba.arguments['gate'] is None
        if direct:
            if block == 1 and ungated and (warps := _row_warps(width, target)) != 4:
                return ReverseConfig(1, _resident(programs, warps, period, target), warps)
            return ReverseConfig(block, None, 4)
        # Else Triton's masked launch: four warps a `ROW_ELEMENTS` of the elements its tile holds (a row
        # padded to a power of two, every element of which a thread holds whatever the mask: a 2560-wide
        # row's tile a 4096-wide one's, a gated 80-wide one's a 128-wide one's), the nearest power of two,
        # from four up to `WARPS`' most: four spilled a 4096-wide row's reverse on an H100 at 255 registers,
        # eight held it in 165 (row 16057); four a narrow one's, whose share is a fraction of four (no shift
        # by a negative count). A gated one's twice as many: its gate's input and cotangent held beside the
        # norm's, four warps' threads held a linear attention's 128-wide gated rows' reverse, sixteen a
        # program, past 128 registers on an H100 and a B300 (two CTAs of four warps a multiprocessor, an
        # eighth of its warps), eight's within them (two of eight). An ungated one-row launch's programs those
        # its multiprocessors hold (`_resident`), whatever width the walk refuses.
        share = (4 if ungated else 8) * block * pl.next_power_of_2(width) / ROW_ELEMENTS
        warps = min(WARPS[1], 1 << round(math.log2(max(4, share))))
        return ReverseConfig(block, _resident(programs, warps, period, target), warps)

    def variants(self, ba) -> tuple[ReverseConfig, ...]:
        rows = max(1, 2 * ROW_ELEMENTS // pl.next_power_of_2(_row_width(ba)))
        return _neighbours(ba.heuristics_config, rows=(1, rows), programs=(1, ba.arguments['x'].shape[0]),
                           warps=WARPS)


def _laid_sides(hook: Hook, shape: tuple[int, ...], *, parts: bool = False) -> tuple[tuple, tuple]:
    """Each of `hook`'s sides (`Side(array, axes)`, `axes` the dimensions of the cotangent's logical `shape`
    it spans, as `broadcast_in_dim` states them) laid on the norm reverse's rows as the row engine spreads an
    operand (`rows._spread`), and its role among a collapsed row's parts (`rows.PARTED`, None for none): the
    rows are every dimension of `shape` but its last, or with `parts` (collapsed streams `[..., parts,
    width]`) but its last two. A side spanning the leading dimensions and the features is `[rows // n,
    width]`, the leading alone `[rows // n]`, each of its rows the next `n` rows' (the dimensions it does not
    span after those it does); with `parts`, one spanning the parts and the features `[rows // n, parts *
    width]` ('rows'), the parts alone `[rows // n, parts]` ('values'). Refused (`KernelRefused`) where a side
    spans leading dimensions not first, or is not of its dimensions' extents."""
    lead = len(shape) - (2 if parts else 1)
    row = tuple(range(lead, len(shape)))
    within_row = ((), row[-1:], row[:1], row) if parts else ((), row[-1:])
    laid, roles = [], []
    for side in hook.sides:
        dims = tuple(side.axes)
        spanned = tuple(dim for dim in dims if dim < lead)
        within = dims[len(spanned):]
        if (spanned != tuple(range(len(spanned))) or within not in within_row
                or tuple(side.value.shape) != tuple(shape[dim] for dim in dims)):
            raise selection.KernelRefused(Choice.RMS_NORM.value, FUSED_NORM.name, selection.Refusal(
                "cotangent_side", f"a side of dimensions {dims} and shape {side.value.shape} lies on none of "
                f"the reverse's rows of a cotangent {shape}"), iter(()))
        held = math.prod(shape[:len(spanned)])
        laid.append(side.value.reshape((held, math.prod(shape[dim] for dim in within)) if within
                                       else (held,)))
        roles.append("rows" if parts and within == row else "values" if parts and within == row[:1] else None)
    return tuple(laid), tuple(roles)


def _traced_epilogue(value) -> str | None:
    """A norm launch's epilogue as its picks key it (`tuning.KernelOp.traced`): what it computes
    (`tuning.program`) at the `[2, 3]` fp32 tile `elementwise` checks it at; a key already as it is."""
    if value is None or isinstance(value, str):
        return value
    return "epilogue:" + tuning.program(value, jax.ShapeDtypeStruct((2, 3), jnp.float32))


_RMS_FORWARD = RmsForward()
_RMS_BACKWARD = RmsBackward()


def _by_rows(value):
    """`value` as a launch's `[rows, width]` operand: its last axis a row's, a vector one row, None none."""
    if value is None or not value.ndim:
        return None if value is None else value.reshape(1, 1)
    return value.reshape(math.prod(value.shape[:-1]), value.shape[-1])


def _logical(norm: _Norm, shape: tuple[int, ...]) -> _Norm:
    """`norm` with its activation as the kernels apply it at the call's logical `shape` (`_Logical`)."""
    return norm if norm.epilogue is None else norm._replace(epilogue=_Logical(norm.epilogue, tuple(shape)))


def _rms_with_mean_square(x, branch, scale, gate, norm: _Norm, inject=None):
    """`(stream, y)` and each row's mean square with epsilon, the stream `x + branch` (`x + inject * branch`:
    a branch a row of `x`'s groups of rows, one injection a row of `x`'s), or `x` itself."""
    y, stream, mean_square = _RMS_FORWARD(_by_rows(x), _by_rows(branch), scale, _by_rows(gate),
                                          None if inject is None else inject.reshape(-1),
                                          **_logical(norm, x.shape)._asdict())
    return (x if branch is None else stream.reshape(x.shape), y.reshape(x.shape)), mean_square


def _rms_backward_call(stream, scale, gate, mean_square, dy, ds, norm: _Norm, branch=None, *,
                       hook: Hook | None = None, stored_as: tuple[str, ...] = ()):
    """The stream's cotangent (the norm's plus `ds`, None for none), the gate's and the weight's, and with an
    injected `branch` (`[..., features]`, a row of each token's groups) each group's injection's (`[...,
    groups]`, fp32), its stream's cotangent times the branch summed along it in the launch; None without.
    Last, with `hook` (a `Hook` on the stream's cotangent, its sides at the cotangent's logical dimensions),
    its outputs in `stored_as`'s dtypes, each the stream's shape, formed in the launch (`_laid_sides`);
    none without."""
    if hook is not None and dy is None:
        raise selection.KernelRefused(Choice.RMS_NORM.value, FUSED_NORM.name, selection.Refusal(
            "cotangent_side", "a reverse of no norm cotangent launches no kernel to fuse into"), iter(()))
    if dy is None:
        zeros = [None if value is None else jnp.zeros_like(value) for value in (gate, scale)]
        dx = jnp.zeros_like(stream) if ds is None else ds
        injected = None if branch is None else jnp.sum(
            dx.astype(jnp.float32) * branch.astype(jnp.float32)[..., None, :], axis=-1)
        return dx, *zeros, injected
    if hook is not None and hook.fn is None:
        raise ValueError("a hook of no function fuses nothing into a norm's reverse")
    sides = () if hook is None else _laid_sides(hook, stream.shape)[0]
    cotangent = None if hook is None or hook.fn is None else formed_rows.Cotangent(
        hook.fn, jnp.dtype(stream.dtype).name, tuple(jnp.dtype(side.value.dtype).name for side in hook.sides))
    dx, dgate, injected, partial, *fused = _RMS_BACKWARD(
        _by_rows(stream), scale, _by_rows(gate), mean_square, _by_rows(dy), _by_rows(ds), _by_rows(branch),
        None, sides, offset=norm.offset, stored=norm.stored, after_cast=norm.after_cast,
        inverse_rounded=norm.inverse_rounded, activation=norm.activation, interpret=norm.interpret,
        weight_first=norm.weight_first, epilogue=_logical(norm, stream.shape).epilogue,
        gate_first=norm.gate_first, rounded=norm.rounded, cotangent=cotangent, stored_as=tuple(stored_as))
    # The programs' sums summed over programs, a periodic weight's each of its rows'.
    dscale = None if scale is None else jnp.sum(partial.reshape(-1, *scale.shape), axis=0)
    return (dx.reshape(stream.shape), None if gate is None else dgate.reshape(gate.shape), dscale,
            None if injected is None else injected.reshape(stream.shape[:-1]),
            tuple(out.reshape(stream.shape) for out in fused[0]) if fused else ())


def _collapsed_rows(streams, pre, formed: Hook | None) -> tuple:
    """A collapsed norm's rows as its launches read them: `(x, formed_sides, made, shape)`, the streams
    `[rows, parts * width]`, or with `formed` (`formed_rows.formed_sides`) the side its launches form them
    by, the rest of their sides and their `formed_rows.Formed`; and the streams' shape `[..., parts,
    width]`."""
    if (streams is None) == (formed is None):
        raise ValueError("a collapsed norm reads its streams or forms them, one of the two")
    *lead, parts = pre.shape
    if formed is None:
        return streams.reshape(math.prod(lead), parts * streams.shape[-1]), (), None, streams.shape
    made, (x, *rest) = formed_rows.formed_sides(formed, tuple(lead), parts, _refused("formed_side"))
    return x, tuple(rest), made, (*lead, parts, x.shape[1] // parts)


def _collapsed_with_mean_square(streams, pre, scale, norm: _Norm, *, formed: Hook | None = None):
    """`(read, y)` and each row's mean square with epsilon: the streams `[..., parts, features]` collapsed at
    `pre` `[..., parts]` (`_collapsed`) and the read's norm, one launch reading each stream once; with
    `formed` (a `Hook` forming the streams from its sides, `formed_rows.formed_sides`), `streams` None, each
    tile of them formed as the launch reads it, none written (a schedule whose `pre` is known before the
    streams are: a hyper-connection's single pass)."""
    x, formed_sides, made, (*lead, parts, width) = _collapsed_rows(streams, pre, formed)
    shape = (*lead, width)
    y, read, mean_square = _RMS_FORWARD(x, None, scale, None, None, pre.reshape(-1, parts), formed_sides,
                                        formed=made, **_logical(norm, shape)._asdict())
    return (read.reshape(shape), y.reshape(shape)), mean_square


def _collapsed_backward_call(streams, pre, scale, mean_square, dy, dread, norm: _Norm, *,
                             hook: Hook | None = None, stored_as: tuple[formed_rows.Stored, ...] = (),
                             formed: Hook | None = None):
    """The streams' cotangent, `pre`'s (fp32) and the weight's: the read's (the norm's plus `dread`, None for
    none) times each stream's weight, and each stream times it summed along its features, one launch. Last,
    with `hook` (a `Hook` on the streams' cotangent, its sides at the cotangent's logical dimensions:
    `_laid_sides`' with parts), its outputs in `stored_as`'s dtypes, each the streams' shape, formed in the
    launch a stream's tile each (or a hook of named sides' summed over the streams, `[..., width]`, or along
    each stream's row, `[..., parts]`: `formed_rows.Row`, `RowSums`), the streams' own cotangent then None
    (its consumers' outputs replace it); none without. A hook whose sides all follow named axes
    (`formed_rows.laid`) takes every stream's tile at once, each side read across the parts
    (`formed_rows.Cotangent`'s `kinds`): a mix of the streams' cotangents formed in the launch from its
    weights and the cotangents it mixes, never written (row 15739). Refused (`KernelRefused`) where some of
    its sides follow named axes and some dimensions. With `formed` (a `Hook` forming the streams from its
    sides, `formed_rows.formed_sides`), `streams` None: the launch forms each tile of them as it reads it,
    none written or read whole, and the cotangent is the formed streams' (the caller's pullback of `formed`
    takes it to its sides)."""
    x, formed_sides, made, shape = _collapsed_rows(streams, pre, formed)
    *lead, parts, width = shape
    rows = math.prod(lead)
    refused = _refused("cotangent_side")
    if hook is not None and (dy is None or hook.fn is None):
        raise refused("a reverse of no norm cotangent, or a hook of no function, fuses nothing into a "
                      "collapsed norm's reverse")
    dtype = jnp.dtype(streams.dtype if made is None else made.dtype)
    if dy is None:
        whole = streams if formed is None else formed_rows.whole(formed, refused)
        read = jnp.zeros((*lead, width), jnp.float32) if dread is None else dread.astype(jnp.float32)
        dstreams = (pre.astype(jnp.float32)[..., None] * read[..., None, :]).astype(dtype)
        dpre = jnp.sum(whole.astype(jnp.float32) * read[..., None, :], axis=-1)
        return dstreams, dpre, None if scale is None else jnp.zeros_like(scale), ()
    named = {isinstance(axis, str) for side in (() if hook is None else hook.sides) for axis in side.axes}
    if named == {True, False}:
        raise refused("a hook's sides follow named axes or the cotangent's dimensions, not both")
    if hook is None:
        kinds, sides, roles = (), (), ()
    elif True in named:
        kinds = formed_rows.kinds_of(hook, refused)
        sides = tuple(itertools.chain.from_iterable(formed_rows.laid(hook, kinds, tuple(lead), parts, width,
                                                                     refused)))
        roles = formed_rows.roles(kinds, parts)
    else:
        kinds, (sides, roles) = (), _laid_sides(hook, shape, parts=True)
    cotangent = None if hook is None or hook.fn is None else formed_rows.Cotangent(
        hook.fn, dtype.name, tuple(jnp.dtype(side.dtype).name for side in sides), kinds,
        parts if kinds else 1)
    # Bound once (`RmsBackward.bind` states its outputs' layouts), its launch and its outputs' logical shapes
    # reading the one tuple it states (row 17736).
    op = _RMS_BACKWARD.moded()
    bound = op.bind(
        x, scale, None, mean_square, dy.reshape(rows, width),
        None if dread is None else dread.reshape(rows, width), None, pre.reshape(rows, parts), sides,
        formed_sides, offset=norm.offset, stored=norm.stored, after_cast=norm.after_cast,
        inverse_rounded=norm.inverse_rounded, activation=norm.activation, interpret=norm.interpret,
        weight_first=norm.weight_first, epilogue=_logical(norm, (*lead, width)).epilogue,
        gate_first=norm.gate_first, rounded=norm.rounded, cotangent=cotangent, stored_as=tuple(stored_as),
        side_parts=roles, formed=made)
    stored = bound.arguments.get('stored_as') or ()
    dstreams, _, dpre, partial, *fused = op.run_bound(bound)
    dscale = None if scale is None else jnp.sum(partial.reshape(-1, *scale.shape), axis=0)
    return (None if dstreams is None else dstreams.reshape(shape), dpre.reshape(pre.shape), dscale,
            tuple(out.reshape(each.logical(tuple(lead), parts, width))
                  for out, each in zip(fused[0], stored, strict=True)) if fused else ())


def _cotangent(value):
    return None if isinstance(value, SymbolicZero) else value


def _norm(epsilon: float, dtype, offset: bool, after_cast: bool, scale, activation: str = 'silu') -> _Norm:
    stored = jnp.dtype(jnp.float32 if scale is None else scale.dtype).name
    return _Norm(float(epsilon), jnp.dtype(dtype).name, offset, stored, after_cast, activation,
                 not generation.cuda_at_least(8, 0))


def _widened(scale):
    """Widen a replicated weight before mapping, so its gradient sums over row shards before the
    stored dtype's rounding. A local kernel widens its own load in `_weight`."""
    return None if scale is None else scale.astype(at_least_fp32(scale.dtype))


@dataclasses.dataclass(frozen=True)
class _Stored:
    """A fused norm's meaning (its launch's `Statement.meaning`): `portable` given the weight, its `at`th
    operand, in its stored dtype (a sharded call may have widened it before the map so the transpose can sum
    its weight partials before rounding); `gated` where a gate is its second operand, `collapsed` where its
    rows are streams it reads collapsed (`collapsed_rms_norm`). Read as the norm it states by a product's
    prologue (`norm_stage`), a plain or seam's norm alone."""
    portable: Callable
    norm: _Norm
    at: int
    gated: bool = False
    collapsed: bool = False

    def __call__(self, *operands):
        weight = operands[self.at]
        stored = None if weight is None else weight.astype(self.norm.stored)
        return self.portable(*operands[:self.at], stored, *operands[self.at + 1:])


class NormStage(NamedTuple):
    """A fused RMS norm's launch as a product's prologue stage (`norm_stage`): its meaning, XLA's arithmetic
    of the norm, as a closed program over the launch's operands (`program`), the normed rows its `rows`th
    output (a seam's second, after its stream)."""
    program: core.Jaxpr
    rows: int


def norm_stage(equation, shape: tuple[int, ...]) -> NormStage | None:
    """The prologue stage a fused RMS norm's launch is to a product whose rows are `shape` (`[rows, depth]`):
    `equation` its value's span, declared with its statement (`derivative_kinds.KernelGlue.declared`, a
    bound launch's), of a plain norm or a seam's (`rms_norm`, `stream_rms_norm`; no gate) whose rows are
    `shape`'s; its meaning a program a product's prologue splits as a written norm's (`fused_gemm._split`: the
    rows' statistic in XLA, their scaling on each loaded tile), its derivative the launch's own. None for any
    other equation."""
    from dew.nn.derivative_kinds import marked_call_p

    kind = equation.params.get("kind") if equation.primitive is marked_call_p else None
    if not isinstance(kind, KernelGlue) or kind.declared is None or kind.layout is None:
        return None
    layout, meaning = kind.layout, kind.declared.meaning
    if not isinstance(meaning, _Stored) or meaning.gated or meaning.collapsed or len(shape) != 2:
        return None
    rows, given = meaning.at - 1, programs.shape_of(equation.invars[0])
    # Its rows those of the product's, every axis but the features' read as one (a `[batch, tokens, features]`
    # stream's normed into a projection's rows).
    if (len(given) < 2 or (math.prod(given[:-1]), given[-1]) != tuple(shape) or rows >= len(equation.outvars)
            or programs.shape_of(equation.outvars[rows]) != given):
        return None
    operands = [jax.ShapeDtypeStruct(var.aval.shape, var.aval.dtype) for var in equation.invars]
    return NormStage(jax.make_jaxpr(lambda *arrays: layout(meaning, *arrays))(*operands), rows)


def stream_rms_norm(x, branch, scale, epsilon: float, dtype, offset: bool, after_cast: bool, portable, *,
                    inject=None, axes=None, weight_first: bool = False, epilogue=None):
    """The pre-norm seam fused: `(stream, y)`, the stream `x + branch` and its RMSNorm, `portable(x, branch,
    scale)` its arithmetic in XLA. The forward reads both addends once and writes the sum beside the norm;
    the reverse takes the stream's own cotangent into the norm's pass, so the sum of the two gradients is
    never a separate pass over the stream; an output nothing reads still gives the reverse a cotangent
    of zeros, which the linear map's transpose instantiates (`generation.linear_map`), and a pre-norm
    seam reads both. A None branch is `rms_norm`'s, the stream `x` itself. It
    interprets where no Triton GPU runs it (`generation.triton_runs`), as the CPU suite calls it, and
    lowers for the assumed GPU within `generation.assumed`, as the GDN kernels decide. Every order of
    derivative goes through `portable` and each level's value through the kernels
    (`derivatives.bind`, `_realized`). `weight_first` folds the weight into the inverse before the rows
    (`_Norm.weight_first`); `epilogue`, an `elementwise` activation after the norm (`_Norm.epilogue`).

    With `inject`, a grouped seam a hyper-connection's write joins: the streams `x` `[..., groups,
    features]`, the stream `x + inject[..., None] * branch[..., None, :]` (the branch `[..., features]` a row
    of each token's groups, the injection `[..., groups]` a value a group, their product rounded to the
    stream's dtype before it adds, as the write's own product rounds) and each group's RMSNorm under `scale`,
    a weight's row a group (`[groups, features]`) or one row for all; `portable(x, branch, inject, scale)`.
    The forward writes the streams beside their norm (`rows.reduce_rows`' spread operands), the injected
    branch never formed whole; the reverse sums the branch's and the injection's cotangents from the
    streams' in fp32 (over the groups, over the features)."""
    if branch is None:
        return x, rms_norm(x, scale, epsilon, dtype, offset, after_cast,
                           lambda x, scale: portable(x, None, scale)[1], axes=axes, weight_first=weight_first,
                           epilogue=epilogue)
    norm = _norm(epsilon, dtype, offset, after_cast, scale)._replace(weight_first=weight_first,
                                                                     epilogue=epilogue)
    operands = (x, branch, scale) if inject is None else (x, branch, inject, scale)

    def forward(x, branch, *rest):
        *injected, scale = rest
        outputs, mean_square = _rms_with_mean_square(x, branch, scale, None, norm,
                                                     inject=injected[0] if injected else None)
        return outputs, (outputs[0], mean_square)

    def backward(saved, operands, cotangents, **hooked):
        stream, mean_square = saved
        _, branch, *injected, scale = operands
        ds, dy = map(_cotangent, cotangents)
        dstream, _, dscale, dinject, fused = _rms_backward_call(
            stream, scale, None, mean_square, dy, ds, norm, branch=branch if injected else None, **hooked)
        if not injected:
            # The sum's two addends share its cotangent: one buffer, read by both, a narrower branch's in
            # its own dtype.
            gradients = (dstream, dstream.astype(branch.dtype), dscale)
            return (gradients, fused) if hooked else gradients
        # The write's rounding passes its cotangent on unchanged: the injection's is the streams' times the
        # branch summed over the features, in the norm's reverse launch as it forms the streams' (`branch`),
        # never read back; the branch's the streams' times each group's injection summed over the groups, in
        # fp32 from the streams' cotangent. Each rounded to its operand's dtype once any shards' partials are
        # summed (`_typed`).
        dbranch = jnp.sum(dstream.astype(jnp.float32) * injected[0].astype(jnp.float32)[..., None], axis=-2)
        gradients = (dstream, dbranch, dinject, dscale)
        return (gradients, fused) if hooked else gradients

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order",
                           meaning=_Stored(portable, norm, len(operands) - 1)),
                 _realized(forward, _typed(backward, parameters=1), hooking=True))
    return _per_shard(local, axes, operands, (False,) * (len(operands) - 1) + (True,),
                      _norm_whole(x, scale, inject))


def collapsed_rms_norm(streams, pre, scale, epsilon: float, dtype, offset: bool, after_cast: bool,
                       portable, *, axes=None, weight_first: bool = False, epilogue=None):
    """A hyper-connection's read and its norm fused: `(read, y)`, the streams `[..., parts, features]` summed
    at `pre` `[..., parts]` in fp32 and rounded once to the streams' dtype (`hyper_connections.collapse_by`'s
    read, each stream's term in order) and the read's RMSNorm under `scale`, `portable(streams, pre, scale)`
    its arithmetic in XLA. The forward reads each stream once and writes the read beside its norm, no pass of
    the read's own; the reverse takes the read's own cotangent into the norm's pass and forms the streams'
    (each its weight times the read's) and `pre`'s (each stream times the read's, summed over the features)
    in that launch. `axes` the read's logical axes; a mesh splitting the streams or their features runs each
    shard on whole rows (`_per_shard`). Differentiated as `stream_rms_norm` is."""
    norm = _norm(epsilon, dtype, offset, after_cast, scale)._replace(weight_first=weight_first,
                                                                     epilogue=epilogue)

    def forward(streams, pre, scale):
        outputs, mean_square = _collapsed_with_mean_square(streams, pre, scale, norm)
        return outputs, (mean_square,)

    def backward(saved, operands, cotangents, formed=None, **hooked):
        # Its streams formed in the launch (`_realized`'s `forming`): the zero handed for them never read.
        (mean_square,) = saved
        streams, pre, scale = operands
        dread, dy = map(_cotangent, cotangents)
        *gradients, fused = _collapsed_backward_call(None if formed is not None else streams, pre, scale,
                                                     mean_square, dy, dread, norm, formed=formed, **hooked)
        return (tuple(gradients), fused) if hooked else tuple(gradients)

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order",
                           meaning=_Stored(portable, norm, 2, collapsed=True)),
                 _realized(forward, _typed(backward, parameters=1), hooking=True, forming=True))
    return _per_shard(local, _parted_axes(axes), (streams, pre, scale), (False, False, True), 2, kept=1)


def _parted_axes(axes):
    """The logical axes of an operand whose parts lie before its features (a packed projection's pair, a
    hyper-connection's streams) from those of its features' result (`axes`, None for none): its parts' axis
    named by none."""
    return None if not axes else (*axes[:-1], None, axes[-1])


@tuning.lowered_once(('dtype', 'interpret', 'formed', 'plan'))
def _statistics_walk(sides: tuple, table, *, dtype, interpret: bool, formed, plan=None) -> tuple:
    """Streams formed from their laid `sides` (`formed`, a `formed_rows.Formed`) written in `dtype` beside
    each row's fp32 sums of them as written (`stream_map.statistics_walk`)."""
    from dew.nn.kernels import stream_map

    return stream_map.statistics_walk(sides, table, dtype=dtype, interpret=interpret, formed=formed,
                                      round_tile=_round, refused=_refused("register_budget"), plan=plan)


@dataclasses.dataclass(frozen=True)
class FormedStatistics(_Relieved):
    """A hyper-connection's written streams and each row's sums of them (`_statistics_walk`): one column
    walk, its tile and programs its own (`rows.column_walk`), its one config the heuristic, read by none."""

    config_cls: ClassVar[type[RowsConfig]] = RowsConfig

    ROWS: ClassVar[tuple[str, ...]] = ('sides',)

    HOOKS: ClassVar[tuple[str, ...]] = ('formed',)

    def traced(self, name: str, value) -> str | None:
        del name
        return formed_rows.traced(value)

    def _fwd(self, sides: tuple, table, *, dtype: str, interpret: bool, config: RowsConfig, formed,
             plan=None, return_residuals: bool = False):
        del config
        return _statistics_walk(sides, table, dtype=dtype, interpret=interpret, formed=formed,
                                plan=plan), None

    def _get_heuristics_config(self, ba) -> RowsConfig:
        width = ba.arguments['sides'][0].shape[1] // formed_rows.taken(ba.arguments['formed']).parts
        return RowsConfig(_row_block(width), 4)

    def variants(self, ba) -> tuple[RowsConfig, ...]:
        return (ba.heuristics_config,)


_FORMED_STATISTICS = FormedStatistics()


def _written_statistics(formed: Hook, at: int, table, out, *, kernel: str, interpret: bool,
                        plan=None) -> tuple:
    """`formed_statistics` of the streams its side `at` holds (`formed_rows.anchor`), on the tokens it is
    given (a shard's, or every token where XLA's program runs over the mesh as it is): its launch
    (`_FORMED_STATISTICS`, interpreted where `interpret`), or XLA's program of the same, `kernel` 'xla'."""
    out = jnp.dtype(out)
    if kernel == 'xla':
        # The sides read on their own axes (`formed_rows.whole`: no split features merged with their parts nor
        # split tokens flattened, row 17621); the squares summed where each token's parts are whole (17727).
        streams = formed_rows.whole(formed, _refused("formed_side")).astype(out)
        wide = streams.astype(jnp.float32)
        squares = jnp.sum(jnp.square(wide), axis=(-2, -1))
        placed = formed_rows.parts_placed(streams, formed.sides[at])
        if table is None:
            return placed, squares
        # The map's product as the next site's mapping takes it (`hyper_connections.stream_mixes`).
        mixes, parts, width = table.shape[0], *streams.shape[-2:]
        sums = float32_dot_general(wide, table.astype(jnp.float32).reshape(mixes, parts, width),
                                   (((wide.ndim - 2, wide.ndim - 1), (1, 2)), ((), ())))
        return placed, squares, sums
    *rows, parts, width = formed.sides[at].value.shape
    lead = tuple(rows)
    made, laid = formed_rows.formed_sides(formed, lead, parts, _refused("formed_side"))
    streams, squares, sums = _FORMED_STATISTICS(laid, table, dtype=out.name, formed=made,
                                                interpret=interpret, plan=plan)
    written = (streams.reshape(*lead, parts, width), squares.reshape(lead))
    if sums is None:
        return written
    return (*written, sums.reshape(*lead, table.shape[0]))


def formed_statistics(formed: Hook, *, dtype, axes=None, table=None, implementation: str = 'auto'):
    """A hyper-connection's written streams and each token's fp32 sum of their squares: `(streams, squares)`,
    the streams `[..., parts, width]` formed by `formed` (a `Hook`, `fn(*reads)` the streams' `parts` tiles,
    as the program forming them rounds each, from its sides' reads, each side's kind by its axes,
    `formed_rows.KINDS`) rounded to `dtype` and written once, `squares` `[...]` their sum of squares, each
    value rounded first (`hyper_connections.stream_mixes`'); with `table` (`[mixes, parts * width]`, the next
    site's map) `(streams, squares, sums)`, `sums` `[..., mixes]` each token's fp32 written streams flattened
    parts-major against each of its rows, unscaled. One launch where its selector takes the streams' rows
    (`WRITTEN`; `implementation` as a norm's), else XLA's program of the same. `axes`, the streams'
    features' logical axes: a mesh's split of the tokens runs a shard each (`_per_shard`), the table whole on
    each, XLA's program over the mesh as it is. Forward alone: the algebra pass's form of a step's write."""
    from dew.nn.kernels import stream_map

    at, out = formed_rows.anchor(formed, ValueError), jnp.dtype(dtype)
    parts, width = formed.sides[at].value.shape[-2:]
    plan = stream_map.plan_formed_write(formed, parts=parts, first=at, dtype=out, width=width)
    # The norm's case of the streams' rows as the launch lays them, including the derived write budget.
    case = dataclasses.replace(norm_case(formed.sides[at].value, None, out, _parted_axes(axes)),
                               written_fits=plan is not None)
    kernel = _selected(WRITTEN, case, implementation)
    if kernel == 'xla':
        # XLA's program partitions itself, whatever places the tokens: no map of whole rows (`_per_shard`),
        # which a mesh's split of no stated axes leaves none of.
        return _written_statistics(formed, at, table, out, kernel=kernel, interpret=False)
    order = formed_rows.ordered(at, len(formed.sides))
    count = len(order)

    def local(*values):
        given = dict(zip(order, values[:count], strict=True))
        hook = Hook(formed.fn, tuple(Side(given[each], side.axes) for each, side in enumerate(formed.sides)))
        return _written_statistics(hook, at, values[count] if table is not None else None, out, kernel=kernel,
                                   interpret=not generation.cuda_at_least(8, 0), plan=plan)

    values = (*(formed.sides[each].value for each in order), *(() if table is None else (table,)))
    return _per_shard(local, _parted_axes(axes), values, (False,) * count + (True,) * (table is not None), 2,
                      kept=(2, 0) if table is None else (2, 0, 1))


def rms_norm(x, scale, epsilon: float, dtype, offset: bool, after_cast: bool, portable, *, axes=None,
             inverse_rounded: bool = False, weight_first: bool = False, epilogue=None, total=None):
    """The fused RMSNorm alone, `portable(x, scale)` its arithmetic in XLA, differentiated as
    `stream_rms_norm` is. With `inverse_rounded` the inverse RMS rounds to `dtype` before it
    multiplies, as `unweighted_rmsnorm` rounds it; `weight_first` and `epilogue` as `stream_rms_norm`'s."""
    norm = _norm(epsilon, dtype, offset, after_cast, scale)._replace(inverse_rounded=inverse_rounded,
                                                                     weight_first=weight_first,
                                                                     epilogue=epilogue)
    return _normed(norm, portable, axes, x, None, scale, total=total)


def gated_rms_norm(x, gate, scale, epsilon: float, dtype, activation: str, portable, *, axes=None,
                   form: str = 'gate after'):
    """The gated RMSNorm fused, Qwen3-Next's: `x` normalized in fp32, times `scale`, times
    `activation(gate)` ('silu' or 'sigmoid'), cast once to `dtype`; `portable(x, gate, scale)` its
    arithmetic in XLA. Of another `form` (`GATED_FORMS`): the gate first, before the norm (Mamba-2's), and
    rounded, the normalized rows and the weight in `dtype` (`_Norm.rounded`). The reverse pass reads `x`,
    `gate` and the cotangent once and writes both input gradients beside the weight's partial sums; it is
    differentiated as `stream_rms_norm` is."""
    if form not in GATED_FORMS:
        raise ValueError(f"a gated norm's form is one of {GATED_FORMS}, not {form!r}")
    norm = _norm(epsilon, dtype, offset=False, after_cast=False, scale=scale, activation=activation)._replace(
        gate_first=form.startswith('gate first'), rounded=form.endswith('rounded'))
    return _normed(norm, portable, axes, x, gate, scale)


def _normed(norm: _Norm, portable, axes, x, gate, scale, *, total=None):
    """`norm`'s launch over `x` (gated by `gate`, None for none) and the weight `scale`, bound by its
    meaning, `portable` over the same operands (`x, scale` or `x, gate, scale`), each map's shard its own
    rows (`_per_shard`): its forward the norm and each row's mean square, its reverse every operand's
    cotangent in one pass."""
    projected = total is not None
    operands = (x, total, scale) if projected else (x, scale) if gate is None else (x, gate, scale)

    # The rules read whether the norm is gated from their own operands' count, closing over no array (a
    # closure's arrays key its bound spans, `derivatives.bind`).
    def forward(*operands):
        x, *side, scale = operands
        if projected:
            from dew.nn.precision import rms_of_total

            mean, inverse = rms_of_total(side[0], x.shape[-1], norm.epsilon)
            stored = None if scale is None else scale.astype(norm.stored)
            return portable(x, stored, inverse=inverse), (mean + norm.epsilon).reshape(-1)
        (_, y), mean_square = _rms_with_mean_square(x, None, scale, side[0] if side else None, norm)
        return y, mean_square

    def backward(mean_square, operands, dy):
        x, *side, scale = operands
        gate = side[0] if side and not projected else None
        dx, dgate, dscale, _, _ = _rms_backward_call(x, scale, gate, mean_square, dy, None, norm)
        return (dx, dgate, dscale) if side else (dx, dscale)

    def projected_meaning(rows, total, weight):
        return portable(rows, None if weight is None else weight.astype(norm.stored))

    meaning = projected_meaning if projected else _Stored(portable, norm, len(operands) - 1,
                                                         gated=gate is not None)
    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=meaning),
                 _realized(forward, _typed(backward, parameters=1)))
    return _per_shard(local, axes, operands, (False,) * (len(operands) - 1) + (True,),
                      _norm_whole(x, scale, None))


def _product(gate, up, dtype, interpret: bool):
    """SwiGLU of fp32 halves: SiLU rounded to the operands' `dtype`, as the model rounds it, times up."""
    return _round(gate * logistic_value(gate), dtype, interpret) * up


def _gradients(gate, up, dy, coefficient=None):
    """SwiGLU's fp32 gradients of its gate and up, SiLU recomputed from the gate (`activation_and_slope`).
    The gate's in the reference's order by default, the cotangent through SiLU(gate) * up first (`dy * slope`
    may already overflow where JAX's derivative is finite); under the accurate numerics in whichever order
    keeps the intermediate finite (`twice_scaled`), finite wherever the product is (row 15166: `dy * up`
    overflows at dy = 2^127, up = 2, where the gradient, 2^127 at a zero gate, is finite). The up's times
    `coefficient(SiLU(gate))` where given: the forward's own coefficient, a narrower gate's rounded SiLU."""
    activated, slope = activation_and_slope(gate, 'silu')
    multiplier = activated if coefficient is None else coefficient(activated)
    if generation.numerics().forms == "accurate":
        return twice_scaled(dy, up, slope), dy * multiplier
    return (dy * up) * slope, dy * multiplier


def _swiglu_arithmetic(gate_dtype, up_dtype, interpret: bool) -> tuple[Callable, Callable]:
    """SwiGLU's forward and reverse arithmetic on one tile of each operand (`rows.pointwise`'s transform):
    the product of fp32 halves (`_product`), SiLU rounded to the gate's dtype, and both gradients
    (`_gradients`). A gate whose dtype is not the product's (a promoted product's: bf16 by fp32, or bf16 by
    fp16, which promote to fp32) gives the up's gradient the forward's coefficient, SiLU rounded to the
    gate's dtype, as the reference multiplies by it; a gate of the product's dtype keeps the fp32 SiLU,
    Liger's contract."""
    promoted = jnp.result_type(gate_dtype, up_dtype) != jnp.dtype(gate_dtype)
    coefficient = functools.partial(_round, dtype=gate_dtype, interpret=interpret) if promoted else None

    def forward(gate, up):
        return (_product(gate.astype(jnp.float32), up.astype(jnp.float32), gate_dtype, interpret),)

    def backward(gate, up, dy):
        widened = (gate.astype(jnp.float32), up.astype(jnp.float32), dy.astype(jnp.float32))
        return _gradients(*widened, coefficient)

    return forward, backward


@tuning.lowered_once(('name', 'parts', 'output_parts', 'dtypes', 'gate_dtype', 'up_dtype', 'reverse',
                      'config', 'interpret'))
def _pointwise(*operands, name: str, parts: tuple, output_parts: tuple, dtypes: tuple, gate_dtype, up_dtype,
               reverse: bool, config: BlockConfig, interpret: bool):
    """A SwiGLU launch (`rows.pointwise`) at `config`'s elements a program and warps: each operand's
    `parts` column ranges read, the forward's or with `reverse` the gradients' arithmetic of a `gate_dtype`
    gate and an `up_dtype` up applied (`_swiglu_arithmetic`), its outputs' `output_parts` ranges written
    where each operand lies (a packed projection's halves in place). Lowered once a configuration
    (`tuning.lowered_once`), so a model's same-shape layers call one launch."""
    from dew.nn.kernels.templates import rows

    forward, backward = _swiglu_arithmetic(gate_dtype, up_dtype, interpret)
    return rows.pointwise(operands, backward if reverse else forward, name=name, parts=parts,
                          output_parts=output_parts, dtypes=dtypes, interpret=interpret, block=config.block,
                          warps=config.warps)


@dataclasses.dataclass(frozen=True)
class _Rows(tuning.KernelOp):
    """An elementwise launch over `[rows, width]` operands (`_pointwise`): a program a tile of `row_block`'s
    elements, the whole row up to that many columns and as many rows as the rest holds, four warps. Its
    picks' revision 2: a config's block a tile of elements, which a packed launch's revision 1 timed as a
    row's columns alone (row 12971)."""

    config_cls: ClassVar[type[BlockConfig]] = BlockConfig
    calibration_family: ClassVar[str | None] = "rows"
    revision: int = 2

    def _get_heuristics_config(self, ba) -> BlockConfig:
        from .templates import rows

        width = self._width(ba)
        block = row_block(width)
        # One contiguous warpgroup tile per row avoids a mask on every packed range. Keep multiple
        # rows per program when a row would occupy fewer threads than a warpgroup.
        return BlockConfig(rows.pointwise_columns(width, block) or block, 4)

    def _width(self, ba) -> int:
        """The columns of a row the launch's programs tile: its last operand's."""
        return ba.arguments[self.ROWS[-1]].shape[-1]

    def keeps(self, ba, config: Hashable) -> bool:
        # Its block derived from its operands' shapes alone, read after their trace as during it.
        return self.offered_again(ba, config)

    def variants(self, ba) -> tuple[BlockConfig, ...]:
        # The tiles either side of each of `row_block`'s two, so a row taking `ROW_BLOCK` still offers four
        # times it, as when its heuristic took twice it.
        config = ba.heuristics_config
        doubled = dataclasses.replace(config, block=2 * ROW_BLOCK)
        steps = {'block': (128, 8 * ROW_BLOCK), 'warps': WARPS}
        return tuple(dict.fromkeys((*_neighbours(config, **steps), *_neighbours(doubled, **steps))))


def _apart_or_packed(gate: jax.Array, up: jax.Array | None) -> tuple[tuple, tuple[int, ...]]:
    """A SwiGLU launch's inputs and the column ranges each holds: `gate` and `up` apart, one each, or with no
    `up` one packed projection's `[rows, 2 * width]` output (`gate`, gate then up), its two halves read in
    place."""
    return ((gate,), (2,)) if up is None else ((gate, up), (1, 1))


@dataclasses.dataclass(frozen=True)
class SwigluForward(_Rows):
    """SwiGLU's forward launch (`_swiglu_arithmetic`) over `[rows, width]` `gate` and `up`, or a packed
    projection's output (`_apart_or_packed`)."""

    ROWS: ClassVar[tuple[str, ...]] = ('gate', 'up')

    def _width(self, ba) -> int:
        # Its programs tile a row's up, a packed row's half.
        return ba.arguments['gate'].shape[-1] // (2 if ba.arguments['up'] is None else 1)

    def _fwd(self, gate: jax.Array, up: jax.Array | None = None, *, interpret: bool, config: BlockConfig,
             return_residuals: bool = False):
        # Mixed operands' product in their promoted dtype, as XLA's product promotes them; SiLU rounded to
        # the gate's (`_product`).
        inputs, parts = _apart_or_packed(gate, up)
        (y,) = _pointwise(*inputs, name="swiglu_forward", parts=parts, output_parts=(1,),
                          dtypes=(jnp.result_type(*inputs),), gate_dtype=gate.dtype,
                          up_dtype=inputs[-1].dtype, reverse=False, config=config, interpret=interpret)
        return y, None


@dataclasses.dataclass(frozen=True)
class SwigluBackward(_Rows):
    """SwiGLU's reverse launch (`_swiglu_arithmetic`): both inputs' gradients, each written where its input
    lies (`_apart_or_packed`: a packed projection's gradient in its layout)."""

    ROWS: ClassVar[tuple[str, ...]] = ('gate', 'up', 'dy')

    def _width(self, ba) -> int:
        return ba.arguments['dy'].shape[-1]

    def _fwd(self, gate: jax.Array, up: jax.Array | None, dy: jax.Array, *, interpret: bool,
             config: BlockConfig, return_residuals: bool = False):
        inputs, parts = _apart_or_packed(gate, up)
        gradients = _pointwise(*inputs, dy, name="swiglu_backward", parts=(*parts, 1), output_parts=parts,
                               dtypes=tuple(each.dtype for each in inputs), gate_dtype=gate.dtype,
                               up_dtype=inputs[-1].dtype, reverse=True, config=config, interpret=interpret)
        return (gradients[0] if up is None else gradients), None


_SWIGLU_FORWARD = SwigluForward()
_SWIGLU_BACKWARD = SwigluBackward()


def swiglu(gate, up, portable, *, axes=None, implementation=None):
    """The fused SiLU product, `portable(gate, up)` its arithmetic in XLA, interpreted or lowered,
    placed on a mesh and differentiated as `stream_rms_norm` is."""
    if implementation is not None and swiglu_kernel(implementation, gate, up, axes=axes) != 'pallas':
        return portable(gate, up)
    interpret = not generation.triton_runs()

    def forward(gate, up):
        return _SWIGLU_FORWARD(_by_rows(gate), _by_rows(up), interpret=interpret).reshape(gate.shape), ()

    def backward(saved, operands, dy):
        gate, up = operands
        dg, du = _SWIGLU_BACKWARD(*map(_by_rows, (gate, up, dy)), interpret=interpret)
        return dg.reshape(gate.shape), du.reshape(up.shape)

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=portable),
                 _realized(forward, _typed(backward)))
    return _per_shard(local, axes, (gate, up), (False, False))


def packed_swiglu(gate_up, portable, *, axes=None, implementation=None):
    """`swiglu` of one packed projection's `[..., 2, H]` output, gate then up, read in place, its
    gradient written in the same layout. `axes` are the product's own logical axes, `[..., H]`'s;
    the pair axis is never split; `portable(gate_up)` is its arithmetic in XLA, which differentiates it
    as `stream_rms_norm`'s does."""
    specs = _packed_specs(axes, gate_up)
    if implementation is not None and _packed_choice(implementation, gate_up, specs) != 'pallas':
        return portable(gate_up)
    interpret = not generation.triton_runs()

    def rows(gate_up):  # each shard's `[..., 2, H]` as the launches' `[rows, 2 * H]`
        return gate_up.reshape(math.prod(gate_up.shape[:-2]), 2 * gate_up.shape[-1])

    def forward(gate_up):
        y = _SWIGLU_FORWARD(rows(gate_up), interpret=interpret)
        return y.reshape(gate_up.shape[:-2] + gate_up.shape[-1:]), ()

    def backward(saved, operands, dy):
        (gate_up,) = operands
        gradient = _SWIGLU_BACKWARD(rows(gate_up), None, _by_rows(dy), interpret=interpret)
        return gradient.reshape(gate_up.shape),

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=portable),
                 _realized(forward, _typed(backward)))
    with typed_mesh(gate_up):
        if not automatic_axes():
            return local(gate_up)
        if specs is None:
            raise ValueError("a mesh splits the packed SwiGLU's operands without named logical axes or an "
                             "explicit placement leaving the pair axis whole")
        in_spec, out_spec = specs
        return manual_map(local, (in_spec,), out_spec)(gate_up)


@dataclasses.dataclass(frozen=True)
class SinkhornCase:
    """A softmax normalized by Sinkhorn's alternating sums as its selector reads it (`SINKHORN`): its logits'
    `dtypes`, whether they hold nonempty square matrices whose launches hold each in one thread's registers
    (`size_fits`, `sinkhorn_checkpoints`) and whether their mesh placement fits (`placed`)."""
    dtypes: tuple[np.dtype, ...]
    size_fits: bool
    placed: bool


SINKHORN_SUPPORTS: tuple[Requirement[SinkhornCase], ...] = (
    Requirement('capability', lambda case: generation.triton_runs(),
                "the Sinkhorn kernel needs a Pallas Triton lowering", row=INHERENT),
    *_dtype_requirements('Sinkhorn', SinkhornCase),
    Requirement('size', lambda case: case.size_fits,
                "the Sinkhorn kernel holds nonempty square [..., H, H] matrices whose reverse fits a "
                "thread's registers at one kept state (`sinkhorn_checkpoints`)", row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits the Sinkhorn logits by automatic axes the caller does not name, or an "
                "interpreted call's in a shard map checking varying axes", row=INHERENT),
)
"""The Sinkhorn kernel's requirements: fp32, bf16 or fp16 square matrices whose launches hold one a thread,
placed as it reads them, each matrix whole on a shard."""

SINKHORN: Op[SinkhornCase] = Op(Choice.SINKHORN, (Kernel[SinkhornCase]('pallas', SINKHORN_SUPPORTS),
                                                  Kernel('xla', (), generic=True)))
"""The Sinkhorn selector: the fused launches wherever they take the call (one a pass, each matrix's every
step in a thread's registers, where XLA runs a loop of small fusions over the whole tensor a step); a kernel
named per call or by `chosen` runs as named."""


def sinkhorn_kernel(implementation: str, logits, iters: int, *, axes=None) -> str:
    """Resolve a softmax normalized by Sinkhorn's sums `iters` times over `logits` `[..., H, H]`
    (`softmax_sinkhorn`). `axes`, the logits' logical axes, places the kernel on a mesh, each matrix whole
    (`_placed`)."""
    size = logits.shape[-1] if logits.ndim >= 2 else 0
    case = SinkhornCase(dtypes=(jnp.dtype(logits.dtype),),
                        size_fits=logits.shape[-2:] == (size, size) and size > 0 and logits.size > 0
                        and sinkhorn_checkpoints(size, iters, WARP_MATRICES) is not None,
                        placed=_placed((logits,), shard_spec(axes, logits)))
    return _selected(SINKHORN, case, implementation)


WARP_MATRICES = 4
"""The warps of a Sinkhorn launch's heuristic program, a matrix a thread."""


WORKING = 5
"""The matrices a Sinkhorn reverse holds beside its kept states (`sinkhorn_checkpoints`): its softmax, the
state it recomputes, that state normalized, its result's cotangent and the cotangent it forms."""


def sinkhorn_checkpoints(size: int, iters: int, warps: int) -> int | None:
    """The fewest rounds between the states a Sinkhorn reverse keeps (`_sinkhorn_pulled`: each round a row
    and a column normalization, past the first's columns) of an `[size, size]` matrix normalized `iters`
    times, a matrix a thread of `warps` warps, so its live fp32 values fit the thread's registers
    (`rows.thread_registers`): its `WORKING` matrices, two lines' sums and its kept states, each three
    matrices (the state and the round recomputed from it, which ptxas forms ahead of the cotangent where it
    unrolls a segment's short loops); one where it replays no round (a single normalization, its working
    matrices alone); None where those, or even one kept state, do not fit. A compile-only H100's and B200's
    reverse at 20 iterations: [3, 3] keeping ten states (two rounds apart) spilled a kilobyte, [4, 4]
    keeping four held 148 registers; [5, 5] at 5 iterations keeping two spilled 80 bytes; [6, 6] at one
    held 158."""
    from dew.nn.kernels.templates import rows

    rounds = iters - 1
    spare = (rows.thread_registers(warps) - 2 * size) // (size * size) - WORKING
    if rounds < 1:
        return 1 if spare >= 0 else None
    kept = spare // 3
    if kept < 1:
        return None
    return -(-rounds // min(kept, rounds))


def _softmaxed(cells: list, size: int) -> list:
    """Each row of a tile of matrices (`cells`: their `size * size` entries, row-major, each a tile of the
    matrices' one entry) through a softmax over its columns, as `jax.nn.softmax` takes one: its entries'
    exponentials past the row's largest over their sum."""
    found = []
    for row in range(size):
        held = cells[row * size:(row + 1) * size]
        top = functools.reduce(jnp.maximum, held)
        exponentials = [jnp.exp(each - top) for each in held]
        total = functools.reduce(jnp.add, exponentials)
        found += [each / total for each in exponentials]
    return found


def _lines(size: int, columns: bool) -> list[list[int]]:
    """The places of each column of a matrix's `size * size` row-major entries (`columns`), else of each
    row."""
    return [[at * size + line if columns else line * size + at for at in range(size)] for line in range(size)]


def _sinkhorn_order(iters: int) -> list[bool]:
    """Each normalization of a Sinkhorn pass `iters` long, whether it normalizes the columns: its columns
    first, then `iters - 1` times its rows and its columns (`hyper_connections.sinkhorn`)."""
    return [True] + [False, True] * max(iters - 1, 0)


def _normalized(cells: list, size: int, eps: float, *, columns: bool) -> tuple[list, list]:
    """A tile of matrices (`cells`, `size * size` entries) with each entry over its line's sum plus `eps`
    (its column's where `columns`, else its row's), and those sums, a line each (`_lines`)."""
    lines = _lines(size, columns)
    sums = [functools.reduce(jnp.add, [cells[at] for at in line]) + eps for line in lines]
    found = list(cells)
    for line, total in zip(lines, sums, strict=True):
        for at in line:
            found[at] = cells[at] / total
    return found, sums


def _sinkhorn_steps(cells: list, size: int, iters: int, eps: float) -> list:
    """A tile of matrices (`cells`, `_softmaxed`'s plus `eps`) normalized as `hyper_connections.sinkhorn`
    normalizes one (`_sinkhorn_order`), each entry over its line's sum plus `eps`."""
    for columns in _sinkhorn_order(iters):
        cells, _ = _normalized(cells, size, eps, columns=columns)
    return cells


def _pulled_line(cotangent: list, found: list, sums: list, size: int, *, columns: bool) -> list:
    """`cotangent` back through one normalization (an entry over its line's sum `s`, `y = x / s`: `(dy -
    sum(dy * y)) / s` along the line), `found` its result and `sums` its lines' sums."""
    pulled = list(cotangent)
    for line, total in zip(_lines(size, columns), sums, strict=True):
        along = functools.reduce(jnp.add, [cotangent[place] * found[place] for place in line])
        for place in line:
            pulled[place] = (cotangent[place] - along) / total
    return pulled


def _sinkhorn_pulled(cotangent: list, softmax: list, size: int, iters: int, eps: float, every: int) -> list:
    """The logits' cotangent of a tile of matrices from their result's (`cotangent`): back through each
    normalization of `_sinkhorn_steps` (`_pulled_line`), then the softmax's rows (`softmax`, `_softmaxed`'s:
    `p * (dp - sum(dp * p))` along each row). Past the first column normalization the pass is rounds of a
    row's and a column's; the reverse keeps the state before every `every`th round
    (`sinkhorn_checkpoints`) and recomputes each round's input from the kept state before it in a loop of
    its own, so no compiler merges a recomputation with another and holds every state again (ptxas folded
    straight-line recomputations behind fences into one: a [4, 4] reverse at 20 iterations compiled the same
    at every distance, 3 KB spilled). Its arithmetic and result are the same at every `every`."""
    def normalized_round(_, state):
        state, _ = _normalized(state, size, eps, columns=False)
        return _normalized(state, size, eps, columns=True)[0]

    first = [each + eps for each in softmax]
    rounds = iters - 1
    kept = [_normalized(first, size, eps, columns=True)[0]]
    for start in range(every, rounds, every):
        kept.append(jax.lax.fori_loop(start - every, start, normalized_round, kept[-1]))
    for at in reversed(range(len(kept))):
        start, stop = at * every, min(at * every + every, rounds)

        def pulled_round(back, cotangent, start=start, stop=stop, at=at):
            state = jax.lax.fori_loop(start, stop - 1 - back, normalized_round, kept[at])
            rowed, row_sums = _normalized(state, size, eps, columns=False)
            columned, column_sums = _normalized(rowed, size, eps, columns=True)
            cotangent = _pulled_line(cotangent, columned, column_sums, size, columns=True)
            return _pulled_line(cotangent, rowed, row_sums, size, columns=False)

        cotangent = jax.lax.fori_loop(0, stop - start, pulled_round, cotangent)
    found, sums = _normalized(first, size, eps, columns=True)
    cotangent = _pulled_line(cotangent, found, sums, size, columns=True)
    pulled = list(cotangent)
    for line in _lines(size, columns=False):
        along = functools.reduce(jnp.add, [cotangent[at] * softmax[at] for at in line])
        for at in line:
            pulled[at] = softmax[at] * (cotangent[at] - along)
    return pulled


@tuning.lowered_once(('name', 'size', 'iters', 'eps', 'reverse', 'every', 'config', 'interpret'))
def _sinkhorn_rows(*operands, name: str, size: int, iters: int, eps: float, reverse: bool, every: int,
                   config: BlockConfig, interpret: bool):
    """A Sinkhorn launch (`rows.pointwise`) over `[matrices, size * size]` operands, a matrix a row, each of
    its entries a column range of its own, every program `config`'s matrices, one a thread: the forward the
    logits' softmax plus `eps` normalized `iters` times (`_sinkhorn_steps`), or with `reverse` the logits'
    cotangent from the result's, its forward recomputed in registers from the states kept `every`
    normalizations apart (`_sinkhorn_pulled`). Lowered once a configuration."""
    from dew.nn.kernels.templates import rows

    entries = size * size

    def forward(*cells):
        softmax = _softmaxed([each.astype(jnp.float32) for each in cells], size)
        return tuple(_sinkhorn_steps([each + eps for each in softmax], size, iters, eps))

    def backward(*cells):
        softmax = _softmaxed([each.astype(jnp.float32) for each in cells[:entries]], size)
        return tuple(_sinkhorn_pulled([each.astype(jnp.float32) for each in cells[entries:]], softmax, size,
                                      iters, eps, every))

    (found,) = rows.pointwise(operands, backward if reverse else forward, name=name,
                              parts=(entries,) * len(operands), output_parts=(entries,),
                              dtypes=(operands[0].dtype,), interpret=interpret, block=config.block,
                              warps=config.warps)
    return found


@dataclasses.dataclass(frozen=True)
class _Matrices(_Rows):
    """A Sinkhorn launch over `[matrices, H * H]` operands (`_sinkhorn_rows`): a matrix a thread, its warps'
    threads' matrices a program (`WARP_MATRICES` warps' at its heuristic)."""

    def _get_heuristics_config(self, ba) -> BlockConfig:
        return _matrices_a_program(WARP_MATRICES)

    def variants(self, ba) -> tuple[BlockConfig, ...]:
        warps = (WARP_MATRICES // 2, WARP_MATRICES, WARP_MATRICES * 2)
        return tuple(dict.fromkeys(_matrices_a_program(each) for each in warps))


def _matrices_a_program(warps: int) -> BlockConfig:
    """A Sinkhorn program of `warps` warps, a matrix each of their threads."""
    from dew.nn.kernels.templates import rows

    return BlockConfig(warps * rows.warp_threads(), warps)


def _checkpoints(size: int, iters: int, config: BlockConfig) -> int:
    """`sinkhorn_checkpoints` at `config`'s warps, a launch's own (its selector asked first)."""
    every = sinkhorn_checkpoints(size, iters, config.warps)
    if every is None:
        raise ValueError(f"a Sinkhorn reverse of {size} x {size} matrices fits no thread's registers")
    return every


@dataclasses.dataclass(frozen=True)
class SinkhornForward(_Matrices):
    """The Sinkhorn forward launch: each matrix's softmax normalized (`_sinkhorn_rows`)."""

    ROWS: ClassVar[tuple[str, ...]] = ('logits',)

    def _fwd(self, logits: jax.Array, *, size: int, iters: int, eps: float, interpret: bool,
             config: BlockConfig, return_residuals: bool = False):
        return _sinkhorn_rows(logits, name="sinkhorn_forward", size=size, iters=iters, eps=eps, reverse=False,
                              every=1, config=config, interpret=interpret), None


@dataclasses.dataclass(frozen=True)
class SinkhornBackward(_Matrices):
    """The Sinkhorn reverse launch: the logits' cotangent, each matrix's forward recomputed in registers from
    the states it keeps (`sinkhorn_checkpoints`)."""

    ROWS: ClassVar[tuple[str, ...]] = ('logits', 'cotangent')

    def _fwd(self, logits: jax.Array, cotangent: jax.Array, *, size: int, iters: int, eps: float,
             interpret: bool, config: BlockConfig, return_residuals: bool = False):
        return _sinkhorn_rows(logits, cotangent, name="sinkhorn_backward", size=size, iters=iters, eps=eps,
                              reverse=True, every=_checkpoints(size, iters, config), config=config,
                              interpret=interpret), None


_SINKHORN_FORWARD = SinkhornForward()
_SINKHORN_BACKWARD = SinkhornBackward()


def softmax_sinkhorn(logits, iters: int, eps: float, portable, *, axes=None):
    """`logits` `[..., H, H]`' softmax over each row plus `eps`, normalized by Sinkhorn's alternating sums
    `iters` times, its columns first (`hyper_connections.sinkhorn`), fused: one launch a pass, each matrix's
    every step in registers, where XLA runs a loop of fusions over the whole tensor; its caller asks its
    selector first (`sinkhorn_kernel`). `portable(logits)` is its arithmetic in XLA, which differentiates
    every order past the first as `stream_rms_norm`'s does; the reverse recomputes each matrix's steps from
    its logits. `axes`, the logits' logical axes, run it on each shard, every matrix whole on one."""
    size, interpret = logits.shape[-1], not generation.triton_runs()

    def matrices(value):  # each shard's `[..., H, H]` as the launches' `[matrices, H * H]`
        return value.reshape(math.prod(value.shape[:-2]), size * size)

    def forward(logits):
        found = _SINKHORN_FORWARD(matrices(logits), size=size, iters=iters, eps=eps, interpret=interpret)
        return found.reshape(logits.shape), ()

    def backward(saved, operands, cotangent):
        (logits,) = operands
        if (cotangent := _cotangent(cotangent)) is None:
            return jnp.zeros_like(logits),
        pulled = _SINKHORN_BACKWARD(matrices(logits), matrices(cotangent), size=size, iters=iters, eps=eps,
                                    interpret=interpret)
        return pulled.reshape(logits.shape),

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=portable),
                 _realized(forward, _typed(backward)))
    return _per_shard(local, axes, (logits,), (False,), 2)


@dataclasses.dataclass(frozen=True)
class BlendCase:
    """A cross-pass memory's blend as its selector reads it (`MEMORY_BLEND`): the `dtypes` it reads, whether
    its operands are laid as the kernel reads them (`shape_fits`), whether its launches' live values fit a
    thread's registers (`lanes_fit`, `blend_fits`) and whether their mesh placement fits."""
    dtypes: tuple[np.dtype, ...]
    shape_fits: bool
    lanes_fit: bool
    placed: bool


BLEND_SUPPORTS: tuple[Requirement[BlendCase], ...] = (
    Requirement('capability', lambda case: generation.triton_runs(),
                "the memory blend needs a Pallas Triton lowering", row=INHERENT),
    *_dtype_requirements('the memory blend', BlendCase),
    Requirement('shape', lambda case: case.shape_fits,
                "the memory blend takes nonempty lanes [H, ..., D], a mixing [..., H, H], rates [..., H] and "
                "a total [..., D] over the same rows", row=INHERENT),
    Requirement('lanes', lambda case: case.lanes_fit,
                "the memory blend's launches hold each row's mixing, its rates and their elements' lanes in "
                "a thread's registers (`blend_fits`), more lanes than fit", row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits the memory blend's operands by automatic axes the caller does not name, or "
                "an interpreted call's in a shard map checking varying axes", row=INHERENT),
)
"""The memory blend's requirements: fp32, bf16 or fp16 operands laid as its launch reads them, its live
values a thread's registers, placed so."""

MEMORY_BLEND: Op[BlendCase] = Op(Choice.MEMORY_BLEND, (Kernel[BlendCase]('pallas', BLEND_SUPPORTS),
                                                       Kernel('xla', (), generic=True)))
"""The memory blend's selector: the fused launch wherever it takes the call (one launch over the tokens' rows,
where XLA forms the mixed lanes apart); a kernel named per call or by `chosen` runs as named."""


def blend_kernel(implementation: str, lanes, mixing, rate, total, *, axes=None) -> str:
    """Resolve a cross-pass memory's blend (`memory_blend`) of `lanes` `[H, ..., D]`. `axes`, the total's
    logical axes (`[..., D]`), place the kernel on a mesh, each token's lanes and features whole."""
    size, rows = (lanes.shape[0], lanes.shape[1:-1]) if lanes.ndim >= 2 else (0, ())
    case = BlendCase(dtypes=tuple(jnp.dtype(each.dtype) for each in (lanes, mixing, rate, total)),
                     shape_fits=(size > 0 and lanes.size > 0 and mixing.shape == (*rows, size, size)
                                 and rate.shape == (*rows, size) and total.shape == lanes.shape[1:]),
                     lanes_fit=size > 0 and blend_fits(size, _blend_config(size)),
                     placed=_placed((total, mixing, rate), shard_spec(axes, total)))
    return _selected(MEMORY_BLEND, case, implementation)


def blend_fits(size: int, config: BlockConfig) -> bool:
    """Whether a memory blend's launch of `size` lanes at `config` holds its live fp32 values in a thread's
    registers (`rows.thread_registers`): a row's mixing and rates, and a thread's share of the program's
    elements (`config.block` over its threads) of each lane read and each lane formed, and of the total."""
    from dew.nn.kernels.templates import rows

    share = max(1, config.block // (config.warps * rows.warp_threads()))
    return size * size + size + (2 * size + 1) * share <= rows.thread_registers(config.warps)


def _blend_arithmetic(size: int) -> tuple[Callable, Callable]:
    """A memory blend's arithmetic on one tile of its rows (`rows.pointwise`'s transform), in fp32: the
    forward of the lanes' tiles, the matrix's and the rates' values and the total's tile, each lane
    `(1 - rate_i) * sum_j mixing_ij * lane_j + rate_i * total`; the reverse of the matrix's and the rates'
    values and the output's cotangent, the lanes' cotangents `sum_i mixing_ij * (1 - rate_i) * d_i` and the
    total's `sum_i rate_i * d_i`."""
    entries = size * size

    def widened(tiles):
        return [each.astype(jnp.float32) for each in tiles]

    def forward(*tiles):
        lanes, mixing = widened(tiles[:size]), widened(tiles[size:size + entries])
        rate, (total,) = widened(tiles[size + entries:-1]), widened(tiles[-1:])
        return tuple((1 - rate[i]) * functools.reduce(jnp.add, [mixing[i * size + j] * lanes[j]
                                                                for j in range(size)]) + rate[i] * total
                     for i in range(size))

    def backward(*tiles):
        mixing, rate = widened(tiles[:entries]), widened(tiles[entries:entries + size])
        cotangent = widened(tiles[entries + size:])
        kept = [(1 - rate[i]) * cotangent[i] for i in range(size)]
        lanes = [functools.reduce(jnp.add, [mixing[i * size + j] * kept[i] for i in range(size)])
                 for j in range(size)]
        return (*lanes, functools.reduce(jnp.add, [rate[i] * cotangent[i] for i in range(size)]))

    return forward, backward


@tuning.lowered_once(('name', 'size', 'dtype', 'reverse', 'config', 'interpret'))
def _blended(*operands, name: str, size: int, dtype, reverse: bool, config: BlockConfig, interpret: bool):
    """A memory blend's launch (`rows.pointwise`) over its tokens' rows, `config`'s elements a program: the
    forward of lanes `[H, rows, D]` (planes), each row's mixing `[rows, H * H]` and rates `[rows, H]` (values
    a row) and the total `[rows, D]`; or with `reverse` the lanes' cotangent and the total's (of `dtype`) of
    the mixing, the rates and the output's cotangent `[H, rows, D]` (`_blend_arithmetic`). Lowered once a
    configuration."""
    from dew.nn.kernels.templates import rows

    forward, backward = _blend_arithmetic(size)
    lanes, entries = rows.Planes(size), rows.Scalars(size * size)
    if reverse:
        return rows.pointwise(operands, backward, name=name, parts=(entries, rows.Scalars(size), lanes),
                              output_parts=(lanes, 1), dtypes=(operands[-1].dtype, dtype),
                              interpret=interpret, block=config.block, warps=config.warps)
    (found,) = rows.pointwise(operands, forward, name=name, parts=(lanes, entries, rows.Scalars(size), 1),
                              output_parts=(lanes,), dtypes=(dtype,), interpret=interpret,
                              block=config.block, warps=config.warps)
    return found


@dataclasses.dataclass(frozen=True)
class _Blends(_Rows):
    """A memory blend's launch (`_blended`): a program a tile of `ROW_BLOCK` over its lanes (their count
    rounded up to a power of two, as Triton's ranges are) of its rows' elements, four warps."""

    def _get_heuristics_config(self, ba) -> BlockConfig:
        return _blend_config(ba.arguments['size'])


def _blend_config(size: int) -> BlockConfig:
    """A memory blend's heuristic program of `size` lanes: `ROW_BLOCK` over its lanes (their count rounded up
    to a power of two, as Triton's ranges are) of its rows' elements, at least a warpgroup's, four warps."""
    from dew.nn.kernels.templates import scan

    return BlockConfig(max(scan.THREADS, ROW_BLOCK // pl.next_power_of_2(size)), 4)


@dataclasses.dataclass(frozen=True)
class GatedReadCase:
    """The stream read's operands and the grid of an independent pointwise walk."""
    dtypes: tuple[np.dtype, ...]
    placed: bool
    grid: int


def _read_preferred(case: GatedReadCase) -> str:
    # An underfilled grid is cheaper beside the projection in the narrowed
    # epilogue. The separate walk avoids interleaving the wide residual.
    target = generation.gpu_target()
    return ("pallas" if target.tmem_columns and case.grid >= (target.multiprocessors or 1)
            and selection.forced(Choice.GEMM_EPILOGUE) is None else "xla")


def _read_backend(_: GatedReadCase) -> bool:
    from .templates import rows

    return rows.has_gpu_backend()


GATED_READ = Op(Choice.GATED_READ, (
    Kernel[GatedReadCase]("pallas", (
        Requirement("capability", _read_backend,
                    "the stream read needs the GPU row backend", row=INHERENT),
        *_dtype_requirements("gated read", GatedReadCase),
        Requirement("placement", lambda case: case.placed,
                    "the read needs complete rows on each device", row=INHERENT),
        Requirement("rows", lambda case: case.grid > 0, "the read has no rows", row=INHERENT))),
    Kernel("xla", (), generic=True)), _read_preferred)


def gated_read_kernel(streams, ways: int, dtype, *, axes=None) -> str:
    """Choose between a row walk and the gate expression the GEMM epilogue can consume."""
    block = _blend_config(ways).block
    grid = pl.cdiv(streams.size // ways, block)
    dtypes = jnp.dtype(streams.dtype), jnp.dtype(streams.dtype if dtype is None else dtype)
    case = GatedReadCase(dtypes, _placed((streams,), shard_spec(axes, streams)), grid)
    return select(GATED_READ, case).kernel


@dataclasses.dataclass(frozen=True)
class GatedReadRows(_Blends):
    """Both directions of a row read share the same stream layout."""
    ROWS: ClassVar[tuple[str, ...]] = ("up", "streams", "gradient", "sides")
    HOOKS: ClassVar[tuple[str, ...]] = ("hook",)

    def traced(self, name, value):
        return formed_rows.traced_cotangent(value) if name == "hook" else super().traced(name, value)

    def _fwd(self, up, streams, gradient=None, sides=(), *, size: int, forms: str, interpret: bool,
             config: BlockConfig, hook=None, stored_as=(), return_residuals: bool = False):
        from . import gated_read as reads

        return reads.contiguous(up, streams, gradient, sides, ways=size, hook=hook, stored_as=stored_as,
                                forms=forms, interpret=interpret, config=config), None


_GATED_ROWS = GatedReadRows()


@sums_first
def gated_read(up, streams, ways: int, portable, *, axes=None):
    """Read contiguous streams and differentiate their gates at the forward precision."""
    options = dict(size=ways, forms=generation.numerics().forms, interpret=generation.backend() != "gpu")

    def forward(streams, up):
        result, = _GATED_ROWS(_by_rows(up), _by_rows(streams), **options)
        return result.reshape(*up.shape[:-1], up.shape[-1] // ways), ()

    def backward(saved, operands, gradient, *, hook=None, stored_as=()):
        streams, up = operands
        if (gradient := _cotangent(gradient)) is None:
            gradient = jnp.zeros((*up.shape[:-1], up.shape[-1] // ways), jnp.result_type(streams, up))
        sides, form = (), None
        if hook is not None:
            if any(side.value.shape != streams.shape or tuple(side.axes) != tuple(range(streams.ndim))
                   for side in hook.sides):
                raise selection.KernelRefused(Choice.GATED_READ.value, "pallas", selection.Refusal(
                    "cotangent_side", "the consumers must read the same stream ranges"), iter(()))
            sides = tuple(_by_rows(side.value) for side in hook.sides)
            form = formed_rows.Cotangent(hook.fn, streams.dtype.name, tuple(s.dtype.name for s in sides))
        dup, *made = _GATED_ROWS(_by_rows(up), _by_rows(streams), _by_rows(gradient), sides,
                                  hook=form, stored_as=tuple(stored_as), **options)
        restored = tuple(value.reshape(streams.shape) for value in made)
        dup = dup.reshape(up.shape)
        return (restored[0], dup) if hook is None else ((None, dup), restored)

    def meaning(streams, up):
        return portable(up, streams)

    reverse = _typed(backward, choice=Choice.GATED_READ)
    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=meaning),
                 _realized(forward, reverse, hooking=True))
    return _per_shard(local, axes, (streams, up), (False, False), whole=1)


@dataclasses.dataclass(frozen=True)
class BlendForward(_Blends):
    """The memory blend's forward launch: each lane mixed and blended toward the total (`_blended`)."""

    ROWS: ClassVar[tuple[str, ...]] = ('mixing', 'rate', 'total')

    def _fwd(self, lanes: jax.Array, mixing: jax.Array, rate: jax.Array, total: jax.Array, *, size: int,
             interpret: bool, config: BlockConfig, return_residuals: bool = False):
        return _blended(lanes, mixing, rate, total, name="memory_blend_forward", size=size, dtype=lanes.dtype,
                        reverse=False, config=config, interpret=interpret), None


@dataclasses.dataclass(frozen=True)
class BlendBackward(_Blends):
    """The memory blend's reverse launch: the lanes' and the total's cotangents (`_blended`)."""

    ROWS: ClassVar[tuple[str, ...]] = ('mixing', 'rate')

    def _width(self, ba) -> int:
        return ba.arguments['cotangent'].shape[-1]

    def _fwd(self, mixing: jax.Array, rate: jax.Array, cotangent: jax.Array, *, size: int, dtype: str,
             interpret: bool, config: BlockConfig, return_residuals: bool = False):
        return _blended(mixing, rate, cotangent, name="memory_blend_backward", size=size,
                        dtype=jnp.dtype(dtype), reverse=True, config=config, interpret=interpret), None


_BLEND_FORWARD = BlendForward()
_BLEND_BACKWARD = BlendBackward()


def memory_blend(lanes, mixing, rate, total, portable, *, axes=None):
    """A cross-pass memory's lanes `[H, ..., D]` mixed by each token's matrix `mixing` `[..., H, H]` and
    blended toward the pass's `total` `[..., D]` at the lanes' rates `rate` `[..., H]`: lane `i` is
    `(1 - rate_i) * sum_j mixing_ij * lane_j + rate_i * total`, in fp32 rounded once to the lanes' dtype, one
    launch over the tokens' rows (`rows.pointwise`: the lanes and the output planes, the matrix and the rates
    a token's values) where XLA forms the mixed lanes apart; its caller asks its selector first
    (`blend_kernel`). `portable(lanes, mixing, rate, total)` is its arithmetic in XLA, which differentiates
    every order past the first. The reverse's lanes' and total's cotangents are one launch, the matrix's and
    the rates' XLA's sums over the features. `axes`, the total's logical axes, run it on each shard, each
    token's lanes and features whole."""
    size, interpret = lanes.shape[0], not generation.triton_runs()

    def laid(lanes, mixing, rate, total):  # each shard's operands over the launches' rows
        width = total.shape[-1]
        return (lanes.reshape(size, -1, width), mixing.reshape(-1, size * size), rate.reshape(-1, size),
                total.reshape(-1, width))

    def forward(lanes, mixing, rate, total):
        found = _BLEND_FORWARD(*laid(lanes, mixing, rate, total), size=size, interpret=interpret)
        return found.reshape(lanes.shape), ()

    def backward(saved, operands, cotangent):
        lanes, mixing, rate, total = operands
        if (cotangent := _cotangent(cotangent)) is None:
            return tuple(jnp.zeros_like(each) for each in operands)
        flat_lanes, flat_mixing, flat_rate, flat_total = laid(lanes, mixing, rate, total)
        flat = cotangent.reshape(flat_lanes.shape)
        dlanes, dtotal = _BLEND_BACKWARD(flat_mixing, flat_rate, flat, size=size,
                                         dtype=jnp.dtype(total.dtype).name, interpret=interpret)
        # The matrix's and the rates' cotangents, sums over the features in fp32: each lane's cotangent
        # against every lane, and against the total less its mixed lanes, subtracted before the sum (a
        # difference of the two sums cancels).
        wide = functools.partial(jnp.einsum, precision=EXACT_FLOAT32,
                                 preferred_element_type=jnp.float32)
        matrices = flat_mixing.reshape(-1, size, size).astype(jnp.float32)
        dmixing = (1 - flat_rate.astype(jnp.float32))[..., None] * wide('itd,jtd->tij', flat, flat_lanes)
        mixed = wide('tij,jtd->itd', matrices, flat_lanes)
        drate = wide('itd,itd->ti', flat, flat_total.astype(jnp.float32)[None] - mixed)
        return (dlanes.reshape(lanes.shape), dmixing.reshape(mixing.shape), drate.reshape(rate.shape),
                dtotal.reshape(total.shape))

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=portable),
                 _realized(forward, _typed(backward)))
    with typed_mesh(total):
        if not automatic_axes():
            return local(lanes, mixing, rate, total)
        # Each operand placed by the total's rows (`whole_rows`: a split of its features moved onto them),
        # the lanes' own axis and the features whole; the blend placed back as its lanes were given.
        # Every operand a token's own, the map and the blend placed back `reduced` as they all are.
        P = functools.partial(jax.sharding.PartitionSpec, reduced=reduced_by(lanes, mixing, rate, total))
        total, leading, _ = whole_rows(total, axes, 1)
        specs = (P(None, *leading, None), P(*leading, None, None), P(*leading, None), P(*leading, None))
        blended = manual_map(local, specs, specs[0])(lanes, mixing, rate, total)
    placed = explicit_spec(lanes)
    return blended if placed is None else jax.sharding.reshard(blended, jax.sharding.NamedSharding(
        placed.mesh, placed.spec.update(reduced=specs[0].reduced)))
