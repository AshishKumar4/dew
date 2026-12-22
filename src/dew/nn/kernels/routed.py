"""A mixture's routed sums (`ROUTED`): a token's routes' rows read at their slots and summed, each output row
written once by the program owning it, no atomics (`templates.rows.gather_sum`), or XLA's gather and reduction
of the same terms. The dispatch's combine and its routes' reverse (`dew.nn.moe`), and a gathered product's
rows' cotangent summed back into the tokens it read (`gemm.gemm`'s `gathered`), read it alike.
"""

import dataclasses
import math

import jax
import jax.numpy as jnp

from dew._rime import composites as _rime_composites
from dew.nn.precision import at_least_fp32

from . import generation
from .generation import INHERENT
from .selection import Kernel, Op, Requirement, select
from .templates.gemm import launched_whole


@dataclasses.dataclass(frozen=True)
class RoutedCase:
    """A routed sum as its selector reads it (`ROUTED`): whether the target's generation is a CUDA GPU of
    sm80 or later, which the rows' launches lower for (`placed`, an interpreted check's assumed one among
    them), whether every device reads the routes whole (`whole`: no mesh axis splits them, as a token's
    table reads its rows across one), and the floating types it reads and writes."""

    placed: bool
    whole: bool
    dtypes: frozenset[jnp.dtype]
    pull: tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct, jnp.dtype] | None = None
    rime_fits: bool = False


ROUTED_DTYPES = frozenset(jnp.dtype(dtype) for dtype in (jnp.bfloat16, jnp.float16, jnp.float32))
"""The rows the routed sums' launches read (`rows.gather_sum`, `rows.gather_dot`)."""

ROUTED_SUPPORTS: tuple[Requirement[RoutedCase], ...] = (
    Requirement('capability', lambda case: case.placed,
                "the rows' launches need a CUDA GPU of sm80 or later", row=INHERENT),
    Requirement('placement', lambda case: case.whole,
                "a mesh axis splits the routes, across which a token's table reads its rows", row=INHERENT,
                kind='handoff'),
    Requirement('dtype', lambda case: case.dtypes <= ROUTED_DTYPES,
                lambda case: f"the launches require bf16, fp16 or fp32 rows, got {case.dtypes}", row=INHERENT,
                kind='handoff'),
)
"""What the routed sums' launches need of a call: routes a mesh splits, and rows of another dtype (a float64
truth's), handed to XLA's sums even where the launches are named."""


def _preferred(case: RoutedCase) -> str:
    """The B200's unweighted pull matched the fused XLA reduction. Compare the
    scheduled waves including repeated table reads against a single pass. The
    weighted combine's reverse has a separate dot and conversion and stays on XLA."""
    from .templates import rows

    if case.pull is None or not case.placed or not case.whole:
        return 'xla'
    target = generation.gpu_target()
    if 'tcgen05' not in target.architecture.issuers or not target.multiprocessors:
        return 'xla'
    values, table, out = case.pull
    tokens, count = table.shape
    width = values.shape[1]
    direct, tile, live, grid = rows.gather_plan(target, width, tokens, count)
    if not direct or not tokens:
        return 'xla'
    slots = target.multiprocessors * rows.residency(target, grid, tile, live)
    column_bytes = count * values.dtype.itemsize + out.itemsize
    indices = count * table.dtype.itemsize
    programs = math.prod(grid)
    scheduled = -(-programs // slots) * slots * (tile * column_bytes + indices)
    streamed = tokens * (width * column_bytes + indices)
    if scheduled <= generation.PARITY * streamed:
        return 'rime' if case.rime_fits and _rime_composites.rime_composites_supported() else 'pallas'
    return 'xla'


RIME_ROUTED_SUPPORTS: tuple[Requirement[RoutedCase], ...] = (
    *ROUTED_SUPPORTS,
    Requirement('rime_runtime', lambda _: _rime_composites.rime_composites_supported(),
                "the active JAX build does not support Rime composites across vmap/checkify",
                row=INHERENT),
    Requirement('rime_dtypes', lambda case: case.rime_fits,
                "rime.gather_row requires matching rows, initial/against, and output dtypes",
                row=INHERENT, kind='handoff'),
)

ROUTED: Op[RoutedCase] = Op(
    generation.Choice.ROUTED_SUM,
    (Kernel('rime', RIME_ROUTED_SUPPORTS), Kernel('pallas', ROUTED_SUPPORTS),
     Kernel('xla', (), generic=True)),
    _preferred)


def routed_kernel(rows: jax.Array, table: jax.Array, weights: jax.Array | None = None, *,
                  initial: jax.Array | None = None, against: jax.Array | None = None,
                  output=None) -> str:
    """Resolve `ROUTED` (`'rime'`, `'pallas'`, or `'xla'`) for a routed sum or weight-gradient dot."""
    cuda = generation.capability(generation.device_generation())
    extras = tuple(op for op in (weights, initial, against) if op is not None)
    pull = None
    if output is not None and weights is None and initial is None and against is None:
        pull = (jax.ShapeDtypeStruct(rows.shape, rows.dtype), jax.ShapeDtypeStruct(table.shape, table.dtype),
                jnp.dtype(output))
    rows_dt = jnp.dtype(rows.dtype)
    dtypes = {rows_dt, *(jnp.dtype(op.dtype) for op in extras if jnp.issubdtype(op.dtype, jnp.floating))}
    if output is not None:
        dtypes.add(jnp.dtype(output))
    out_dt = rows_dt if output is None else jnp.dtype(output)
    if against is not None:
        rime_fits = (rows_dt in ROUTED_DTYPES and jnp.dtype(against.dtype) == rows_dt
                     and out_dt == jnp.dtype(jnp.float32))
    else:
        rime_fits = (rows_dt in ROUTED_DTYPES and out_dt == rows_dt
                     and (initial is None or jnp.dtype(initial.dtype) == rows_dt))
    case = RoutedCase(cuda is not None and cuda >= (8, 0), launched_whole(rows, table, *extras),
                      frozenset(dtypes), pull, rime_fits)
    return select(ROUTED, case).kernel


def routed_launch(rows: jax.Array, *operands: jax.Array, output=None) -> bool:
    """Whether a routed sum over `rows` (and its table and weights, `operands`) runs on a fused launch."""
    table, *rest = operands
    weights = rest[0] if len(rest) >= 1 else None
    initial = rest[1] if len(rest) >= 2 else None
    return routed_kernel(rows, table, weights, initial=initial, output=output) in ('rime', 'pallas')


def interpreted() -> bool:
    """Whether the rows' launches interpret: where the platform their code is chosen for is no GPU's
    (`generation.backend`: an interpreted assumption's placed CPU), not where a step traces for an assumed
    GPU on a CPU, which lowers them for that GPU as every other launch."""
    return generation.backend() != 'gpu'


def gather_sum(rows: jax.Array, table: jax.Array, weights: jax.Array | None = None, *,
               name: str, initial: jax.Array | None = None, dtype=None,
               kernel: str = 'pallas') -> jax.Array:
    """Gather and sum `rows` at `table` (`kernel='rime'` or `'pallas'`), starting from `initial`."""
    if kernel == 'rime':
        w = None if weights is None else weights.astype(jnp.float32)
        return _rime_composites.gather_row(
            rows, table.astype(jnp.int32), kind="gather_sum", weights=w, initial=initial)
    from .templates.rows import gather_sum as launched

    return launched(rows, table, weights, initial=initial, dtype=dtype, name=name, interpret=interpreted())


def gather_dot(rows: jax.Array, table: jax.Array, against: jax.Array, *,
               dtype, name: str, kernel: str = 'pallas') -> jax.Array:
    """Dot each routed row of `rows` at `table` with `against` (`kernel='rime'` or `'pallas'`)."""
    if kernel == 'rime':
        dots = _rime_composites.gather_row(
            rows, table.astype(jnp.int32), kind="gather_dot", against=against)
        return dots if dots.dtype == jnp.dtype(dtype) else dots.astype(dtype)
    from .templates.rows import gather_dot as launched

    return launched(rows, table, against, dtype=dtype, name=name, interpret=interpreted())


def routes_summed(cotangent: jax.Array, table: jax.Array, dtype) -> jax.Array:
    """Each token's routes' cotangent rows (`table`'s, `[tokens, top_k]` rows of `cotangent`) read at their
    slots and summed wide, rounded once to `dtype`: the routed sum's launch where its selector takes it
    (`routed_kernel`), else XLA's gather and sum of the same terms; never a scatter, whose atomic adds JAX's
    transpose of a gather would make (row 16705). The routes' reverse (`moe._routes_pulled`) and a gathered
    product's (`gemm.gemm`'s `gathered`)."""
    chosen = routed_kernel(cotangent, table, output=dtype)
    if chosen in ('rime', 'pallas'):
        return gather_sum(cotangent, table, name="routes_pulled", dtype=dtype, kernel=chosen)
    # At least fp32 and the cotangent's own width (an fp64 output's rows under x64), rounded after the sum.
    wide = at_least_fp32(dtype, cotangent.dtype)
    slots = cotangent[table.ravel()].astype(wide)
    return jnp.sum(slots.reshape(*table.shape, cotangent.shape[-1]), axis=1).astype(dtype)


def tokens_summed(rows: jax.Array, tokens: jax.Array, gather: jax.Array,
                  table: jax.Array | None) -> jax.Array:
    """A gathered product's rows' cotangent (`gemm.gemm`'s `gather`) summed into each token, wide, then
    rounded once to the tokens' dtype, as the packed kernel's pullback sums them (row 12396: routes' 256 and
    -255.5, each rounded first, summed 0, not 0.5): read at each token's rows where the caller states them
    (`table`, `routes_summed`), else added in."""
    if table is None:
        return jnp.zeros(tokens.shape, rows.dtype).at[gather].add(rows).astype(tokens.dtype)
    return routes_summed(rows, table, tokens.dtype)
