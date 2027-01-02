"""The derivative contract's own validation (tests/contract_support.py's `assert_contract`). Every custom
derivative of Dew's declares the contract that holds it at its seam (`dew.nn.derivatives.contracted`, which
tools/lint_slop.py's SLOP028 checks), each one of tests/test_contracts_*.py."""

import jax
import jax.numpy as jnp
import pytest
from contract_support import SCALES, assert_contract, assert_drawn_contract, normal_draw


def test_the_contract_holds_the_orders_a_case_takes_alone():
    """A case naming the orders it holds (`taking`, row 9077) holds those alone, off training's mesh and on
    it: a custom VJP, whose forward-mode orders do not run, holds its primal and its reverse derivative; a
    name of no order, taken or left out, is refused, and so is a case left no order to take."""
    @jax.custom_vjp
    def doubled(x):
        return 2 * x

    doubled.defvjp(lambda x: (2 * x, None), lambda _, g: (2 * g,))
    x = (jnp.asarray([1.0, -3.0], jnp.float32),)
    direction = (jnp.ones((2,), jnp.float32),)
    cotangent = jnp.ones((2,), jnp.float32)
    assert_contract(doubled, x, direction, cotangent, "a custom VJP's reverse derivative",
                    taking=("primal", "vjp"))
    for named in ({"taking": ("jvp of grads",)}, {"without": ("vjp twice",)}):
        with pytest.raises(ValueError):
            assert_contract(doubled, x, direction, cotangent, "a misnamed order", **named)
    # A case left no order, every one it takes left out, holds nothing: refused, never passed (row 11778: the
    # remat order sets under an interpreted kernel's `without` passed 10 cells taking no order).
    with pytest.raises(ValueError):
        assert_contract(doubled, x, direction, cotangent, "a case of no order", taking=("vjp",),
                        without=("vjp",))


def split_dot(seed, scale):
    """A split sum's draw (`_summed_over_the_mesh`): two vectors of 1024 at `scale`, their directions, and a
    cotangent, each stream salted apart (row 8464: seeds seed, seed + 1 and seed + 2 made one seed's
    direction the next seed's primals, and a shared scalar factor left its jvp of grad unresolved)."""
    primals = normal_draw((0, seed), (1024,), (1024,), scale=scale)
    return primals, normal_draw((1, seed), (1024,), (1024,), scale=scale), normal_draw((2, seed), (1,))[0]


def _split_over_the_mesh(specs: int):
    """A product of two operands split over the context mesh's data axis by a shard map given `specs` of their
    specs, as a template's launch reads the mesh it runs under (row 7973's: one whose specs left two of its
    operands out); off a mesh, the product itself."""
    from jax.sharding import PartitionSpec as P

    def product(x, y):
        if jax.sharding.get_abstract_mesh().empty:
            return x * y
        return jax.shard_map(lambda a, b: a * b, in_specs=(P("data"),) * specs, out_specs=P("data"))(x, y)

    return product


def _summed_over_the_mesh(psums: int):
    """A dot product split over the context mesh's data axis by a shard map, both operands' halves on each
    device, each device's part summed across the devices `psums` times (a launch counting its sum twice at
    two); off a mesh, the dot itself."""
    from jax.sharding import PartitionSpec as P

    def total(x, w):
        if jax.sharding.get_abstract_mesh().empty:
            return jnp.sum(x * w, keepdims=True)

        def local(a, b):
            summed = jax.lax.psum(jnp.sum(a * b, keepdims=True), "data")
            for _ in range(psums - 1):
                summed = jax.lax.psum(jax.lax.pvary(summed, ("data",)), "data")
            return summed

        return jax.shard_map(local, in_specs=(P("data"), P("data")), out_specs=P())(x, w)

    return total


@pytest.mark.mesh(devices=2)
def test_the_contract_runs_every_order_on_trainings_mesh():
    """Every order is a check-1 site on training's mesh of two devices (`contract_support._on_a_mesh`), as a
    training step runs it, its reference the order off a mesh: a launch given its operands' specs holds,
    and one a spec short, the same product off a mesh, raises there (row 7973: Mamba-3's forked launch, two
    specs short, raised under any mesh, and the contract cells, run off one, passed it); a sum split over the
    devices holds, and one counted twice fails check 1 by its own size."""
    x = tuple(jnp.asarray(value, jnp.float32) for value in ([1.5, -2.0, 3.0, 0.25], [2.0, 0.5, -1.0, 4.0]))
    cotangent = jnp.ones((4,), jnp.float32)
    assert_contract(_split_over_the_mesh(2), x, x, cotangent, "a product split over the mesh")
    with pytest.raises(AssertionError):
        assert_contract(_split_over_the_mesh(1), x, x, cotangent, "a product a spec short")

    # A dot of 1024, its rounding errors check 1's to resolve (four of them resolve no ratio).
    assert_drawn_contract(_summed_over_the_mesh(1), split_dot, SCALES["normal"], "a split sum")
    with pytest.raises(AssertionError):
        assert_drawn_contract(_summed_over_the_mesh(2), split_dot, SCALES["normal"],
                              "a split sum counted twice")
