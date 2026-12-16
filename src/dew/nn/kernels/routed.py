"""A mixture's routed sums (`ROUTED`): a token's routes' rows read at their slots and summed, each output row
written once by the program owning it, no atomics (`templates.rows.gather_sum`), or XLA's gather and reduction
of the same terms. The dispatch's combine and its routes' reverse (`dew.nn.moe`), and a gathered product's
rows' cotangent summed back into the tokens it read (`gemm.gemm`'s `gathered`), read it alike.
"""

import dataclasses

import jax
import jax.numpy as jnp

from . import generation
from .generation import INHERENT
from .selection import Kernel, Op, Requirement, select
from .templates.gemm import launched_whole


@dataclasses.dataclass(frozen=True)
class RoutedCase:
    """A routed sum as its selector reads it (`ROUTED`): whether the target's generation is a CUDA GPU of
    sm80 or later, which the rows' launches lower for (`placed`, an interpreted check's assumed one among
    them), whether every device reads the routes whole (`whole`: no mesh axis splits them, as a token's
    table reads its rows across one), and the dtype its floating operands promote to."""

    placed: bool
    whole: bool
    dtype: jnp.dtype


ROUTED_DTYPES = frozenset(jnp.dtype(dtype) for dtype in (jnp.bfloat16, jnp.float16, jnp.float32))
"""The rows the routed sums' launches read (`rows.gather_sum`, `rows.gather_dot`)."""

ROUTED_SUPPORTS: tuple[Requirement[RoutedCase], ...] = (
    Requirement('capability', lambda case: case.placed,
                "the rows' launches need a CUDA GPU of sm80 or later", row=INHERENT),
    Requirement('placement', lambda case: case.whole,
                "a mesh axis splits the routes, across which a token's table reads its rows", row=INHERENT,
                kind='handoff'),
    Requirement('dtype', lambda case: case.dtype in ROUTED_DTYPES,
                lambda case: f"the launches read bf16, fp16 or fp32 rows, not {case.dtype}", row=INHERENT,
                kind='handoff'),
)
"""What the routed sums' launches need of a call: routes a mesh splits, and rows of another dtype (a float64
truth's), handed to XLA's sums even where the launches are named."""

ROUTED: Op[RoutedCase] = Op(
    generation.Choice.ROUTED_SUM, (Kernel('pallas', ROUTED_SUPPORTS), Kernel('xla', (), generic=True)),
    lambda case: 'xla')
"""The routed sums' selector: XLA's gather and reduction, a token's routes' rows read at their slots and
summed wide, no scatter; the rows' launches (`rows.gather_sum`, each output row written once by the program
owning it, no atomics) where a call names them. A B200 timed the launches level with XLA's fusions in the
combine's forward and the routes' reverse, and behind in the combine's reverse (433 against 355 µs): its
weights' launch read a cotangent XLA formed apart, where XLA reduced both in its fusions. The routes'
reverse (`routes_summed`), the combine (`moe._combined_value`) and its weights' cotangent
(`moe._combined_pulled`)."""


def routed_launch(rows: jax.Array, *operands: jax.Array) -> bool:
    """Whether a routed sum over `rows` (and its table and weights, `operands`) runs on the rows' launch, as
    its selector decides (`ROUTED`), its route reported."""
    cuda = generation.capability(generation.device_generation())
    case = RoutedCase(cuda is not None and cuda >= (8, 0), launched_whole(rows, *operands),
                      jnp.result_type(rows, *(operand for operand in operands
                                              if jnp.issubdtype(operand.dtype, jnp.floating))))
    return select(ROUTED, case).kernel == 'pallas'


def interpreted() -> bool:
    """Whether the rows' launches interpret: where the platform their code is chosen for is no GPU's
    (`generation.backend`: an interpreted assumption's placed CPU), not where a step traces for an assumed
    GPU on a CPU, which lowers them for that GPU as every other launch."""
    return generation.backend() != 'gpu'


def gather_sum(rows: jax.Array, table: jax.Array, weights: jax.Array | None = None, *,
               name: str, initial: jax.Array | None = None) -> jax.Array:
    """`rows.gather_sum` of `rows` at `table`, weighed by `weights` where given, each token's sum starting
    from its `initial` row where given (`ROUTED`'s launch)."""
    from .templates.rows import gather_sum as launched

    return launched(rows, table, weights, initial=initial, name=name, interpret=interpreted())


def routes_summed(cotangent: jax.Array, table: jax.Array, dtype) -> jax.Array:
    """Each token's routes' cotangent rows (`table`'s, `[tokens, top_k]` rows of `cotangent`) read at their
    slots and summed wide, rounded once to `dtype`: the routed sum's launch where its selector takes it
    (`routed_launch`), else XLA's gather and sum of the same terms; never a scatter, whose atomic adds JAX's
    transpose of a gather would make (row 16705). The routes' reverse (`moe._routes_pulled`) and a gathered
    product's (`gemm.gemm`'s `gathered`)."""
    if routed_launch(cotangent, table):
        return gather_sum(cotangent, table, name="routes_pulled").astype(dtype)
    # At least fp32 and the cotangent's own width (an fp64 output's rows under x64), rounded after the sum.
    wide = jnp.promote_types(jnp.promote_types(jnp.dtype(dtype), jnp.float32), cotangent.dtype)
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
