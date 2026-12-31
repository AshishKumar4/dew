"""A mixture's routed sums (`ROUTED`): a token's routes' rows read at their slots and summed, each output
row written once by the program owning it, no atomics (Rime's launch, `rime.gather_row`), or XLA's gather
and reduction of the same terms. The dispatch's combine and its routes' reverse (`dew.nn.moe`), and a gathered
product's rows' cotangent summed back into the tokens it read (`gemm.gemm`'s `gathered`), read it alike.
"""

import dataclasses

import jax
import jax.numpy as jnp

from dew._rime import composites as _rime_composites, rows_dispatch as _rime_rows
from dew.mesh import explicit_placement
from dew.nn.precision import at_least_fp32
from dew.nn.sharding import launched_whole, rows_taken

from . import generation
from .generation import INHERENT
from .selection import Kernel, Op, Requirement, select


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
    pull: tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct, jnp.dtype] | None = None
    matching_dtypes: bool = False
    launch: _rime_composites.Launch | None = dataclasses.field(default=None, compare=False, repr=False)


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
    """The B200's unweighted pull matched the fused XLA reduction. Compare the
    scheduled waves including repeated table reads against a single pass: Rime's
    launch takes one CTA a token on sm80+ at any width. On XLA, the weighted
    combine's reverse has a separate dot and conversion and stays on XLA; on
    Rime's own compiler (`not xla_lowers()`), prefer `rime.gather_row` so
    routed gathers never materialize `[tokens, top_k, width]` intermediates."""
    if not case.placed or not case.whole:
        return 'xla'
    if not generation.xla_lowers():
        return ('rime' if case.matching_dtypes
                and _rime_rows.rime_planned(case, _rime_rows.launch_declined) else 'xla')
    if case.pull is None:
        return 'xla'
    target = generation.gpu_target()
    values, table, out = case.pull
    tokens, count = table.shape
    if (not target.multiprocessors or not tokens
            or not _rime_rows.rime_planned(case, _rime_rows.launch_declined)):
        return 'xla'
    column_bytes = count * values.dtype.itemsize + out.itemsize
    token_bytes = values.shape[1] * column_bytes + count * table.dtype.itemsize
    scheduled = -(-tokens // target.multiprocessors) * target.multiprocessors * token_bytes
    return 'rime' if scheduled <= generation.PARITY * tokens * token_bytes else 'xla'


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
    pull = None
    if output is not None and weights is None and initial is None and against is None:
        pull = (jax.ShapeDtypeStruct(rows.shape, rows.dtype), jax.ShapeDtypeStruct(table.shape, table.dtype),
                jnp.dtype(output))
    rows_dt = jnp.dtype(rows.dtype)
    dtypes = {rows_dt, *(jnp.dtype(op.dtype) for op in extras if jnp.issubdtype(op.dtype, jnp.floating))}
    if output is not None:
        dtypes.add(jnp.dtype(output))
    out_dt = rows_dt if output is None else jnp.dtype(output)
    # Rime's launches read a dot's `against` as its rows and a sum's initial as its output.
    if against is not None:
        matching = jnp.dtype(against.dtype) == rows_dt
        launch = _rime_composites.launch(gather_dot, rows, table, against, dtype=output)
    else:
        matching = initial is None or jnp.dtype(initial.dtype) == out_dt
        launch = _rime_composites.launch(gather_sum, rows, table, weights, initial=initial, dtype=output)
    case = RoutedCase(cuda is not None and cuda >= (8, 0), launched_whole(rows, table, *extras),
                      frozenset(dtypes), pull, matching_dtypes=matching, launch=launch)
    return select(ROUTED, case).kernel


def gather_sum(rows: jax.Array, table: jax.Array, weights: jax.Array | None = None, *,
               initial: jax.Array | None = None, dtype=None) -> jax.Array:
    """Gather and sum `rows` at `table`, starting from `initial`: Rime's launch (`rime.gather_row`)."""
    w = None if weights is None else weights.astype(jnp.float32)
    return _rime_composites.gather_row(
        rows, table.astype(jnp.int32), kind="gather_sum", weights=w, initial=initial, dtype=dtype)


def gather_dot(rows: jax.Array, table: jax.Array, against: jax.Array, *, dtype) -> jax.Array:
    """Dot each routed row of `rows` at `table` with `against`: Rime's launch (`rime.gather_row`)."""
    return _rime_composites.gather_row(
        rows, table.astype(jnp.int32), kind="gather_dot", against=against, dtype=dtype)


def routes_summed(cotangent: jax.Array, table: jax.Array, dtype) -> jax.Array:
    """Each token's routes' cotangent rows (`table`'s, `[tokens, top_k]` rows of `cotangent`) read at their
    slots and summed wide, rounded once to `dtype`: the routed sum's launch where its selector takes it
    (`routed_kernel`), else XLA's gather and sum of the same terms; never a scatter, whose atomic adds JAX's
    transpose of a gather would make (row 16705). The routes' reverse (`moe._routes_pulled`) and a gathered
    product's (`gemm.gemm`'s `gathered`)."""
    if routed_kernel(cotangent, table, output=dtype) == 'rime':
        return gather_sum(cotangent, table, dtype=dtype)
    # At least fp32 and the cotangent's own width (an fp64 output's rows under x64), rounded after the sum.
    wide = at_least_fp32(dtype, cotangent.dtype)
    slots = rows_taken(cotangent, table.ravel()).astype(wide)
    return jnp.sum(slots.reshape(*table.shape, cotangent.shape[-1]), axis=1).astype(dtype)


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
