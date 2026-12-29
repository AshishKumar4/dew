"""A run's rows, held by the stages of one pipeline plan, laid on the stages another plan reads them on."""

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

from dew.mesh import STAGE_AXIS
from dew.nn.backbones.layer_names import StoredRow
from dew.nn.stage_rows import laid_by_stage
from dew.training import MeshSpec


def _equations(jaxpr, *, branches: bool = True):
    """The equations of `jaxpr` and of the programs it holds, but where not `branches` a conditional's."""
    for eqn in jaxpr.eqns:
        yield eqn
        if branches or eqn.primitive.name != "cond":
            for inner in jax.extend.core.jaxprs_in_params(eqn.params):
                yield from _equations(inner, branches=branches)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("memory", ["device", "pinned_host"])
@pytest.mark.parametrize("explicit", [(), ("stage",)], ids=["auto", "explicit"])
def test_a_runs_rows_are_each_sent_from_the_stage_that_holds_it_to_the_one_that_reads_it(explicit, memory):
    """Twelve rows read three a stage over four stages, of a bank of two a stage, a bank of one in another
    dtype, a bank as long as the stages that every one holds whole, and an array they do: each stage's rows
    lie on that stage alone, as held, in the dtype they stack in, and what a stage reads and another holds
    alone goes from that one to it and to no other (row 21052: each row went to every stage). From host memory
    a stage fetches the rows it hands on alone."""
    mesh = MeshSpec(stage=4, explicit=explicit).build(jax.devices()[:4])
    wide, single, spread, whole = (
        np.random.default_rng(seed).normal(size=size).astype(dtype) for seed, (size, dtype) in enumerate((
            ((4, 2, 3, 5), np.float32), ((4, 1, 3, 5), np.float16), ((4, 1, 3, 5), np.float32),
            ((3, 5), np.float32))))
    held = [jax.device_put(array, NamedSharding(mesh, P(STAGE_AXIS) if split else P(), memory_kind=memory))
            for array, split in ((wide, True), (single, True), (spread, False), (whole, False))]
    # The bank and the index of each row in the order it is read; None the array every stage holds.
    order = [*((0, index) for index in np.ndindex(4, 2)), (1, (0, 0)), None, (1, (3, 0)), (2, (1, 0))]

    def laid(*banks):
        return laid_by_stage([banks[3] if row is None else StoredRow(banks[row[0]], row[1],
                                                                     by_stage=row[0] < 2)
                              for row in order], (4, 3))

    with jax.set_mesh(mesh):
        made, program = jax.jit(laid)(*held), jax.make_jaxpr(laid)(*held).jaxpr
    assert made.sharding.spec[0] == STAGE_AXIS and made.sharding.memory_kind == "device"
    want = np.stack([whole if row is None else (wide, single, spread)[row[0]][row[1]] for row in order])
    np.testing.assert_array_equal(np.asarray(made), want.reshape(4, 3, 3, 5))
    sent = [pair for eqn in _equations(program) if eqn.primitive.name == "ppermute"
            for pair in eqn.params["perm"]]
    crossing = {(row[1][0], at // 3) for at, row in enumerate(order)
                if row is not None and row[0] < 2 and row[1][0] != at // 3}
    assert len(sent) == len(set(sent)) and set(sent) == crossing
    assert not {"psum", "all_gather"} & {eqn.primitive.name for eqn in _equations(program)}
    # No place of what the stages hand on is filled by every one, so each fetch is a conditional's.
    assert "device_put" not in {eqn.primitive.name for eqn in _equations(program, branches=False)}


def test_a_runs_rows_off_a_pipelines_mesh_are_left_to_their_caller():
    """Rows of a bank stacked by stage and read outside any mesh, as a check of a stored tree reads them, or
    of banks no stage splits, have no stages to lie on."""
    bank = jnp.arange(24.0).reshape(2, 2, 6)
    for by_stage in (True, False):
        rows = [StoredRow(bank, index, by_stage=by_stage) for index in np.ndindex(2, 2)]
        assert laid_by_stage(rows, (2, 2)) is None
