"""A mixture's routed sums (`ROUTED`): a token's routes' rows read at their slots and summed, each output
row written once by the program owning it, no atomics (Rime's launch, `rime.gather_row`), or XLA's gather
and reduction of the same terms. The dispatch's combine and its routes' reverse (`dew.nn.moe`), and a gathered
product's rows' cotangent summed back into the tokens it read (`gemm.gemm`'s `gathered`), read it alike.
"""

import dataclasses

import jax
import jax.numpy as jnp

from dew._rime import rows_dispatch as _rime_rows
from dew._rime.composites import common as rime_common
from dew.mesh import explicit_placement
from dew.nn.kernels.grouped_rows import rows_taken_oob
from dew.nn.precision import at_least_fp32
from dew.nn.sharding import launched_whole

from . import generation
from .generation import INHERENT
from .selection import Kernel, Op, Requirement, portable, select


@dataclasses.dataclass(frozen=True)
class RoutedCase:
    """A routed sum as its selector reads it (`ROUTED`): whether the target's generation is a CUDA GPU of
    sm80 or later, which the rows' launches lower for (`placed`, an interpreted check's assumed one among
    them), whether every device reads the routes whole (`whole`: no mesh axis splits them, as a token's
    table reads its rows across one), the floating types it reads and writes, whether a dot's operands share
    a dtype and a sum's initial is its output's (`matching_dtypes`, as Rime's launch reads them), and its
    launch as Rime's planner is asked of it (`launch`: `gather_sum`'s or `gather_dot`'s)."""

    placed: bool
    whole: bool
    dtypes: frozenset[jnp.dtype]
    unweighted_tokens: int | None = None
    matching_dtypes: bool = False
    launch: rime_common.Launch | None = dataclasses.field(default=None, compare=False, repr=False)


ROUTED_DTYPES = frozenset(jnp.dtype(dtype) for dtype in (jnp.bfloat16, jnp.float16, jnp.float32))
"""The rows the routed sums' launches read (`rime.gather_row`'s sums and dots)."""

ROUTED_SUPPORTS: tuple[Requirement[RoutedCase], ...] = (
    Requirement('capability', lambda case: case.placed,
                "the rows' launches need a CUDA GPU of sm80 or later", row=INHERENT),
    Requirement('placement', lambda case: case.whole,
                "a mesh axis splits the routes, across which a token's table reads its rows", row=INHERENT,
                kind='handoff'),
    Requirement('dtype', lambda case: case.dtypes <= ROUTED_DTYPES,
                lambda case: f"the launches require bf16, fp16 or fp32 rows, got {case.dtypes}", row=INHERENT,
                kind='handoff'),
    Requirement('operands', lambda case: case.matching_dtypes,
                "Rime's launch reads a dot's two operands in one dtype and a sum's initial in its output's",
                row=INHERENT, kind='handoff'),
)
"""What the routed sums' launches need of a call: routes a mesh splits, and rows of another dtype (a float64
truth's), handed to XLA's sums even where the launches are named."""


def _preferred(case: RoutedCase) -> str:
    """Compare scheduled SM-wave tokens against actual tokens for an unweighted sum: Rime's `gather_sum` takes
    one CTA a token on sm80+ at any width, and its pull matched XLA's fused reduction (B200). A weighted sum
    or one from an `initial` (a mixture's combine onto its residual) stays on XLA under XLA's lowering, which
    fuses the weights, the sum and the residual into the rows' producer: Rime's launch reads the rows written
    apart first (B300: 529 us native against 407 us fused a layer, about 10 ms a step). Weight-gradient dots
    (`against` set) stay on XLA too, while Rime's own compiler selects `rime.gather_row` for every shape. What
    Rime's launches take of a call (its placement, dtypes and planner) is `ROUTED_SUPPORTS`', which the
    selector asks of the kernel preferred, its refusal reported on the route."""
    if not case.placed:
        return 'xla'
    if not generation.xla_lowers():
        return 'rime'
    target = generation.gpu_target()
    tokens = case.unweighted_tokens
    if not tokens or not target.multiprocessors:
        return 'xla'
    scheduled = -(-tokens // target.multiprocessors) * target.multiprocessors
    return 'rime' if scheduled <= generation.PARITY * tokens else 'xla'


RIME_ROUTED = _rime_rows.rime_kernel(ROUTED_SUPPORTS, _rime_rows.launch_declined, "routed sum",
                                     kind='handoff')

ROUTED: Op[RoutedCase] = Op(
    generation.Choice.ROUTED_SUM, (RIME_ROUTED, Kernel('xla', (), generic=True, portable=True)), _preferred)


def routed_kernel(rows: jax.Array, table: jax.Array, weights: jax.Array | None = None, *,
                  initial: jax.Array | None = None, against: jax.Array | None = None,
                  output=None) -> str:
    """Resolve `ROUTED` (`'rime'` or `'xla'`) for a routed sum or weight-gradient dot."""
    cuda = generation.capability(generation.device_generation())
    extras = tuple(op for op in (weights, initial, against) if op is not None)
    rows_dt = jnp.dtype(rows.dtype)
    dtypes = {rows_dt, *(jnp.dtype(op.dtype) for op in extras if jnp.issubdtype(op.dtype, jnp.floating))}
    if output is not None:
        dtypes.add(jnp.dtype(output))
    out_dt = rows_dt if output is None else jnp.dtype(output)
    unweighted_tokens = table.shape[0] if weights is None and initial is None and against is None else None
    # Rime's launches read a dot's `against` as its rows and a sum's initial as its output.
    if against is not None:
        matching = jnp.dtype(against.dtype) == rows_dt
        launch = rime_common.launch(gather_dot, rows, table, against, dtype=output)
    else:
        matching = initial is None or jnp.dtype(initial.dtype) == out_dt
        launch = rime_common.launch(gather_sum, rows, table, weights, initial=initial, dtype=output)
    case = RoutedCase(cuda is not None and cuda >= (8, 0), launched_whole(rows, table, *extras),
                      frozenset(dtypes), unweighted_tokens, matching_dtypes=matching, launch=launch)
    return select(ROUTED, case).kernel


def gather_sum(rows: jax.Array, table: jax.Array, weights: jax.Array | None = None, *,
               initial: jax.Array | None = None, dtype=None) -> jax.Array:
    """Gather and sum `rows` at `table`, starting from `initial`: Rime's launch (`rime.gather_row`)."""
    from dew._rime.composites import rows as composite_rows

    w = None if weights is None else weights.astype(jnp.float32)
    return composite_rows.gather_row(
        rows, table.astype(jnp.int32), kind="gather_sum", weights=w, initial=initial, dtype=dtype)


def gather_dot(rows: jax.Array, table: jax.Array, against: jax.Array, *, dtype) -> jax.Array:
    """Dot each routed row of `rows` at `table` with `against`: Rime's launch (`rime.gather_row`)."""
    from dew._rime.composites import rows as composite_rows

    return composite_rows.gather_row(
        rows, table.astype(jnp.int32), kind="gather_dot", against=against, dtype=dtype)


def routes_summed(cotangent: jax.Array, table: jax.Array, dtype) -> jax.Array:
    """Each token's routes' cotangent rows (`table`'s, `[tokens, top_k]` rows of `cotangent`) read at their
    slots and summed wide, rounded once to `dtype`: the routed sum's launch where its selector takes it
    (`routed_kernel`), else XLA's gather and sum of the same terms; never a scatter, whose atomic adds JAX's
    transpose of a gather would make (row 16705). The routes' reverse (`moe._routes_pulled`) and a gathered
    product's (`gemm.gemm`'s `gathered`)."""
    if routed_kernel(cotangent, table, output=dtype) == 'rime':
        return gather_sum(cotangent, table, dtype=dtype)

    def summed(cotangent, table):
        # At least fp32 and the cotangent's own width (an fp64 output's rows under x64), rounded after the
        # sum.
        wide = at_least_fp32(dtype, cotangent.dtype)
        slots = rows_taken_oob(cotangent, table.ravel()).astype(wide)
        return jnp.sum(slots.reshape(*table.shape, cotangent.shape[-1]), axis=1).astype(dtype)

    return portable(ROUTED, summed, cotangent, table)


def tokens_summed(rows: jax.Array, tokens: jax.Array, gather: jax.Array,
                  table: jax.Array | None) -> jax.Array:
    """A gathered product's rows' cotangent (`gemm.gemm`'s `gather`) summed into each token, wide, then
    rounded once to the tokens' dtype, as the packed kernel's pullback sums them (row 12396: routes' 256 and
    -255.5, each rounded first, summed 0, not 0.5): read at each token's rows where the caller states them
    (`table`, `routes_summed`), else added in."""
    if table is None:
        summed = jnp.zeros_like(tokens, dtype=rows.dtype).at[gather].add(
            rows, out_sharding=explicit_placement(jax.typeof(tokens)))
        return summed.astype(tokens.dtype)
    return routes_summed(rows, table, tokens.dtype)
