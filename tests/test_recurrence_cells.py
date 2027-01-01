"""The recurrence's routes: inside a `shard_map` that checks varying axes (`recurrence_chunk._varying`) each
route takes the call on its own kernel natively, its launches typing their results as its operands vary and
its operands varying alike before it (`recurrence_chunk._per_product`), the replicated parameters' gradients
summed over the map by their varying casts' transposes; interpreted, a named kernel refuses it."""



import jax
import jax.numpy as jnp
import pytest
from jax.sharding import PartitionSpec as P
from kernel_compile import _device, compiling_for

from dew.nn.kernels import generation, recurrence_chunk, recurrence_selective
from dew.nn.kernels.diagonal import diagonal_scan
from dew.nn.kernels.generation import Choice
from dew.nn.mixers import mamba


S, BF, F32 = jax.ShapeDtypeStruct, jnp.bfloat16, jnp.float32
ROWS = P("data")


def _gated_delta(query, key, value, g, beta):
    return recurrence_chunk.chunk_gated_delta_rule(query, key, value, g, beta)[0]


def _selective(x, dt, rate, b, c, skip, starts=None):
    return recurrence_selective.selective_scan(x, dt, rate, b, c, skip, None, starts,
                                               portable=mamba.selective_scan)[0]


def _diagonal(x, g, starts=None):
    return diagonal_scan(x, g, starts=starts)[0]


GATED = ((S((1, 256, 2, 128), BF), S((1, 256, 2, 128), BF), S((1, 256, 4, 128), BF), S((1, 256, 4), F32),
          S((1, 256, 4), BF)), (ROWS,) * 5)
CHANNELS = ((S((1, 256, 256), BF), S((1, 256, 256), BF), S((256, 16), F32), S((1, 256, 16), BF),
             S((1, 256, 16), BF), S((256,), F32)), (ROWS, ROWS, P(), ROWS, ROWS, P()))
STARTS = S((1, 256), jnp.bool_)
ROUTES = {
    "gated delta net, rime": (_gated_delta, GATED, Choice.GATED_DELTA_RULE, "rime"),
    "gated delta net, port": (_gated_delta, GATED, Choice.GATED_DELTA_RULE, "fla"),
    "selective scan": (_selective, CHANNELS, Choice.SELECTIVE_SCAN, "rime"),
    "diagonal scan": (_diagonal, ((S((1, 256, 256), BF), S((1, 256, 256), F32)), (ROWS, ROWS)),
                      Choice.DIAGONAL_SCAN, "rime"),
    "selective scan, rows' documents alone": (_selective, ((*CHANNELS[0], STARTS), (P(),) * 6 + (ROWS,)),
                                               Choice.SELECTIVE_SCAN, "rime"),
    "diagonal scan, rows' documents alone": (_diagonal, ((S((1, 256, 256), BF), S((1, 256, 256), F32),
                                                         STARTS), (P(), P(), ROWS)),
                                              Choice.DIAGONAL_SCAN, "rime"),
}
"""Each route through a `varying` requirement: its call, its operands and their placement over the map's rows
(a rate's and a skip's replicated), and the kernel it names. A channel walk's documents alone
may vary over the rows, its signals replicated: the walk varies with them. The rated scan trains on Rime's
linear rule nowhere until its launches give each step's decay gradient its own (ledger 21335): its forward
alone (`test_a_checked_maps_rated_scan_runs_its_forward_on_rime_and_is_refused_its_training`)."""


def _training(call, shapes, specs, mesh, choice: Choice, kernel: str):
    """A training step's value and every float operand's gradient of `call`'s summed output inside a
    `shard_map` over `mesh`'s rows that checks varying axes, `call` on `choice`'s `kernel`."""
    def loss(*operands):
        with generation.chosen(**{choice.value: kernel}):
            return jax.lax.psum(call(*operands).astype(F32).sum(), "data")

    mapped = jax.shard_map(loss, mesh=mesh, in_specs=specs, out_specs=P(), check_vma=True)
    floats = tuple(index for index, shape in enumerate(shapes) if jnp.issubdtype(shape.dtype, jnp.floating))
    return jax.value_and_grad(mapped, argnums=floats)


def _routes(found) -> set:
    return {(each.choice, each.kernel) for each in found}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_checked_maps_call_trains_on_its_kernel_natively(route):
    """A call of each route inside a checked `shard_map`, its forward and every operand's gradient, lowered
    for a compile-only H100: on the kernel it names, natively, where every route once took the portable math
    there; a replicated parameter's gradient (the rated and selective scans' rate and skip) its varying
    cast's transpose sums, where each kernel's pullback formed each shard's own and JAX
    refused it as the parameter's type, and a zero state or a buffer a launch writes enters varying as
    the call's operands do, which JAX refused as a pullback's type, the portable selective scan's carry
    too, which JAX refused as its scan's. A channel walk whose documents alone vary over the rows varies its
    replicated signals with them, their gradients summed over the map, where its starts were left out of
    the operands varied alike and JAX refused the signals' rows' own gradients as their type."""
    call, (shapes, specs), choice, kernel = ROUTES[route]
    mesh = _device("sm90")
    with compiling_for("sm90", mesh), generation.routes() as found:
        jax.jit(_training(call, shapes, specs, mesh, choice, kernel)).trace(*shapes).lower()
    assert _routes(found) == {(choice, kernel)}, found
