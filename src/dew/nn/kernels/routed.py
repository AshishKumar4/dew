"""A mixture's routed sums (`ROUTED`): a token's routes' rows read at their slots and summed, each output row
written once by the program owning it, no atomics (`templates.rows.gather_sum`), or XLA's gather and reduction
of the same terms. The dispatch's combine and its routes' reverse (`dew.nn.moe`), and a gathered product's
rows' cotangent summed back into the tokens it read (`gemm.gemm`'s `gathered`), read it alike.
"""

import dataclasses
import math

import jax
import jax.numpy as jnp

from dew._rime import composites as _rime_composites, rows_dispatch as _rime_rows
from dew.nn.precision import at_least_fp32
from dew.nn.sharding import launched_whole

from . import generation
from .generation import INHERENT
from .selection import Kernel, Op, Requirement, select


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
    routes: int = 0
    rows_dtype: jnp.dtype | None = None
    has_weights: bool = False
    has_initial: bool = False
    is_dot: bool = False
    matching_dtypes: bool = False
    out_dtype: jnp.dtype | None = None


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


def _rime_routed_plan(case: RoutedCase, sm: str) -> bool:
    if not case.matching_dtypes or case.rows_dtype is None or case.routes < 1:
        return False
    tag = _rime_rows.io_dtype_tag(case.rows_dtype)
    out = _rime_rows.io_dtype_tag(case.rows_dtype if case.out_dtype is None else case.out_dtype)
    if tag is None or out is None:
        return False
    kind = "gather_dot" if case.is_dot else "gather_sum"
    return _rime_rows.gather_row_planned(
        sm, tag, kind, case.routes,
        False if case.is_dot else case.has_weights,
        False if case.is_dot else case.has_initial, out)


def _preferred(case: RoutedCase) -> str:
    """The B200's unweighted pull matched the fused XLA reduction. Compare the
    scheduled waves including repeated table reads against a single pass. The
    weighted combine's reverse has a separate dot and conversion and stays on XLA."""
    from .templates import rows

    if case.pull is None or not case.placed or not case.whole:
        return 'xla'
    target = generation.gpu_target()
    if not target.multiprocessors:
        return 'xla'
    values, table, out = case.pull
    tokens, count = table.shape
    width = values.shape[1]
    if not tokens:
        return 'xla'
    column_bytes = count * values.dtype.itemsize + out.itemsize
    indices = count * table.dtype.itemsize
    streamed = tokens * (width * column_bytes + indices)
    if _rime_rows.rime_planned(case, _rime_routed_plan):
        # Native `rime.gather_row` launches one CTA per token on sm80+ across any width,
        # independent of Mosaic's `tcgen05` and 128-column tile restrictions.
        scheduled = -(-tokens // target.multiprocessors) * target.multiprocessors * (
            width * column_bytes + indices
        )
        if scheduled <= generation.PARITY * streamed:
            return 'rime'
    if 'tcgen05' not in target.architecture.issuers:
        return 'xla'
    direct, tile, live, grid = rows.gather_plan(target, width, tokens, count)
    if not direct:
        return 'xla'
    slots = target.multiprocessors * rows.residency(target, grid, tile, live)
    programs = math.prod(grid)
    scheduled = -(-programs // slots) * slots * (tile * column_bytes + indices)
    if scheduled <= generation.PARITY * streamed:
        return 'pallas'
    return 'xla'


RIME_ROUTED = _rime_rows.rime_kernel(
    ROUTED_SUPPORTS, _rime_routed_plan,
    "rime.gather_row reads a dot's operands in one dtype and a sum's initial in its output's, the rows' and "
    "output's dtypes admitted by the native planner",
    kind='handoff')

ROUTED: Op[RoutedCase] = Op(
    generation.Choice.ROUTED_SUM,
    (RIME_ROUTED, Kernel('pallas', ROUTED_SUPPORTS),
     Kernel('xla', (), generic=True, portable=True)),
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
    is_dot = against is not None
    # Rime's launches read a dot's `against` as its rows and a sum's initial as its output; the planner
    # admits the rows' and the output's dtypes (`_rime_routed_plan`).
    if is_dot:
        matching = jnp.dtype(against.dtype) == rows_dt
    else:
        matching = initial is None or jnp.dtype(initial.dtype) == out_dt
    routes = int(table.shape[-1]) if table.ndim >= 1 else 0
    case = RoutedCase(cuda is not None and cuda >= (8, 0), launched_whole(rows, table, *extras),
                      frozenset(dtypes), pull, routes=routes, rows_dtype=rows_dt,
                      has_weights=weights is not None, has_initial=initial is not None,
                      is_dot=is_dot, matching_dtypes=matching, out_dtype=out_dt)
    return select(ROUTED, case).kernel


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
            rows, table.astype(jnp.int32), kind="gather_sum", weights=w, initial=initial, dtype=dtype)
    from .templates.rows import gather_sum as launched

    return launched(rows, table, weights, initial=initial, dtype=dtype, name=name, interpret=interpreted())


def gather_dot(rows: jax.Array, table: jax.Array, against: jax.Array, *,
               dtype, name: str, kernel: str = 'pallas') -> jax.Array:
    """Dot each routed row of `rows` at `table` with `against` (`kernel='rime'` or `'pallas'`)."""
    if kernel == 'rime':
        return _rime_composites.gather_row(
            rows, table.astype(jnp.int32), kind="gather_dot", against=against, dtype=dtype)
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
