"""Expert exchange against global dispatch and MaxText's capacity mask against a slot loop."""

import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from moe_support import assert_exchange_across_processes, objective
from reference_error import as_given, assert_as_exact, assert_computes_the_oracle, equations

from dew.nn.moe import ExpertMLP
from dew.training import MeshSpec

MAXTEXT = Path(__file__).resolve().parent / "fixtures" / "maxtext" / "capacity.npz"

pytestmark = pytest.mark.mesh


@pytest.fixture(scope="module")
def maxtext():
    with np.load(MAXTEXT) as loaded:
        arrays = dict(loaded)
    return arrays, json.loads(arrays.pop("meta").tobytes())["cases"]


def expert_loop(x, weights, indices, kept, parameters):
    """A slot's SwiGLU expert at its weight, summed per token."""
    kernels = parameters["params"]
    gate, up, down = (kernels[name]["kernel"][indices] for name in ("gate_proj", "up_proj", "down_proj"))
    hidden = jax.nn.silu(jnp.einsum("bsm,bskmh->bskh", x, gate)) * jnp.einsum("bsm,bskmh->bskh", x, up)
    slots = jnp.einsum("bskh,bskhm->bskm", hidden, down)
    return jnp.einsum("bskm,bsk->bsm", slots, weights * kept)


CAPACITY_SEEDS = 16


# Every pair of a case, a dispatch and a mesh once (each dispatch over each mesh, each case under each
# dispatch and over each mesh): the three choose apart in the code, and their pairs meet in it.
CAPACITY_CELLS = [("whole-sequences", "global", "expert2-fsdp2"), ("whole-sequences", "exchange", "expert4"),
                  ("short", "global", "expert4"), ("short", "exchange", "expert2-fsdp2"),
                  ("tight", "global", "expert2-fsdp2"), ("tight", "exchange", "expert4")]
CAPACITY_MESHES = {"expert2-fsdp2": MeshSpec(expert=2, fsdp=2), "expert4": MeshSpec(expert=4)}


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize(("case", "dispatch", "mesh"), CAPACITY_CELLS,
                         ids=["-".join(cell) for cell in CAPACITY_CELLS])
def test_capacity_drops_compute_maxtexts_experts(maxtext, case, dispatch, mesh):
    """Dropped slots have zero weight gradient. Kept slots agree with a masked dropless layer."""
    arrays, cases = maxtext
    shape = cases[case]
    indices, weights = arrays[f"{case}/indices"], arrays[f"{case}/weights"]
    kept = np.take_along_axis(arrays[f"{case}/dispatch"].any(-1), indices, axis=-1)
    dropless = ExpertMLP(shape["experts"], 12, 8)
    gradient = functools.partial(jax.value_and_grad, argnums=(0, 1, 2), has_aux=True)
    names = ["output", "down", "gate", "up", "tokens", "weights"]

    def run(module, values, given):
        loss = functools.partial(objective, module, jnp.asarray(indices))
        (_, output), grads = jax.jit(gradient(loss))(*values, given)
        return [np.asarray(leaf) for leaf in jax.tree.leaves((output, grads))]

    def held(leaves):
        """The leaves check 1 reads, the weights' gradient at the slots kept."""
        return {name: leaf[kept] if name == "weights" else leaf
                for name, leaf in zip(names, leaves, strict=True)}

    def draw(seed):
        rng = np.random.default_rng([29, seed])
        x = rng.normal(size=(shape["batch"], shape["length"], 8)).astype(np.float32)
        return nn.unbox(dropless.init(jax.random.key(seed), x, weights, indices)), x

    def reference(parameters, x):
        return held(run(dropless, (parameters, x), np.where(kept, weights, 0).astype(np.float32)))

    def widened(parameters, x):
        return jax.tree.map(lambda leaf: jnp.asarray(np.asarray(leaf), jnp.float64), (parameters, x))

    def twin(parameters, x):
        with jax.enable_x64(new_val=True):
            return held(run(dropless.clone(dtype=jnp.float64), widened(parameters, x),
                            np.where(kept, weights, 0).astype(np.float64)))

    def truth(parameters, x):
        with jax.enable_x64(new_val=True):
            def loop(params, tokens, given):
                out = expert_loop(tokens, given, indices, kept, params)
                return jnp.sum(jnp.sin(out)), out

            (_, output), grads = gradient(loop)(*widened(parameters, x), jnp.asarray(weights, jnp.float64))
            return held([np.asarray(leaf) for leaf in jax.tree.leaves((output, grads))])

    layer = dropless.clone(dispatch=dispatch, capacity_factor=shape["factor"])
    spec = CAPACITY_MESHES[mesh]
    mesh = spec.build(jax.devices()[:4])
    if spec.fsdp > 1 and (shape["batch"] % mesh.size == 0 or dispatch == "exchange"):
        # The forward sends bf16 operands, the exchange's rows padded to the mesh before they split. The
        # gather's tangent carries fp32 master directions.
        params, values = draw(0)
        with jax.set_mesh(mesh):
            graph = jax.make_jaxpr(layer.clone(dtype=jnp.bfloat16).apply)(params, values, weights, indices)
        moves = {eq.invars[0].aval.dtype for eq in equations(graph)
                 if eq.primitive is jax.lax.all_gather_p and eq.invars[0].aval.ndim == 3}
        assert moves == {jnp.dtype(jnp.bfloat16)}

    def dropping(parameters, x):
        with jax.set_mesh(mesh):
            leaves = run(layer, (parameters, x), weights)
        np.testing.assert_array_equal(np.where(kept, 0, leaves[-1]), 0)
        return held(leaves)

    first, wanted = twin(*draw(0)), truth(*draw(0))
    for name in names:
        assert_computes_the_oracle(first[name], wanted[name], f"{case} {name}",
                                   roundings=8 + 12 + shape["top_k"] + shape["batch"] * shape["length"])
    assert_as_exact(as_given(dropping), as_given(reference), draw,
                    f"{case} {dispatch} capacity drops over {spec}",
                    seeds=CAPACITY_SEEDS, truth_fn=as_given(truth))


def test_exchange_collectives_work_across_two_real_processes(tmp_path):
    assert_exchange_across_processes(Path(__file__).with_name('moe_exchange_worker.py'), tmp_path, 1.0)


