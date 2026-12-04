"""Dropless exchange and capacity dropping against the global sort/gather path on CPU.

Capacity dropping is also held to MaxText's own `generate_masks`
(tests/fixtures/maxtext/capacity.npz, tools/maxtext_capacity_reference.py)
and the layer to a float64 expert loop over the slots it keeps.
"""

import functools
import json
from pathlib import Path

import jax
import jax.extend
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from moe_support import assert_exchange_across_processes, objective
from reference_error import as_given, assert_as_exact, assert_computes_the_oracle

from dew.nn.moe import ExpertMLP
from dew.training import MeshSpec

MAXTEXT = Path(__file__).resolve().parent / "fixtures" / "maxtext" / "capacity.npz"

pytestmark = pytest.mark.mesh


@pytest.fixture(scope="module")
def maxtext():
    with np.load(MAXTEXT) as loaded:
        arrays = dict(loaded)
    return arrays, json.loads(arrays.pop("meta").tobytes())["cases"]


def maxtext_kept(arrays, case: str) -> np.ndarray:
    """The slots MaxText's dispatch mask keeps, `[batch, length, top_k]`."""
    kept = arrays[f"{case}/dispatch"].any(-1)  # [batch, length, experts]
    return np.take_along_axis(kept, arrays[f"{case}/indices"], axis=-1)


def expert_loop(x, weights, indices, kept, parameters):
    """The routed experts slot by slot: each kept slot's swiglu expert at its
    weight, summed per token (MaxText's combine), apart from Dew's dispatch."""
    kernels = parameters["params"]
    gate, up, down = (kernels[name]["kernel"][indices] for name in ("gate_proj", "up_proj", "down_proj"))
    hidden = jax.nn.silu(jnp.einsum("bsm,bskmh->bskh", x, gate)) * jnp.einsum("bsm,bskmh->bskh", x, up)
    slots = jnp.einsum("bskh,bskhm->bskm", hidden, down)
    return jnp.einsum("bskm,bsk->bsm", slots, weights * kept)


CAPACITY_SEEDS = 16
"""The dropping layer's declared check-1 seeds against the dropless one, sized by `seeds_for` paired on
armada: 8 for every case and mesh but the tight case's global dispatch on one of them, 16."""


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("spec", [MeshSpec(expert=2, fsdp=2), MeshSpec(expert=4)],
                         ids=["expert2-fsdp2", "expert4"])
@pytest.mark.parametrize("dispatch", ["global", "exchange"])
@pytest.mark.parametrize("case", ["whole-sequences", "short", "tight"])
def test_capacity_drops_compute_maxtexts_experts(maxtext, case, dispatch, spec):
    """The dropping layer, output and gradients (parameters, tokens and the kept slots' weights), over
    drawn tokens and parameters at MaxText's routing, on par with the dropless layer with the dropped
    weights zeroed from the float64 expert loop over the slots MaxText keeps (check 1), the dropless
    layer's own float64 run first held to the loop. A dropped slot's weight has no gradient."""
    arrays, cases = maxtext
    shape = cases[case]
    indices, weights = arrays[f"{case}/indices"], arrays[f"{case}/weights"]
    kept = maxtext_kept(arrays, case)
    dropless = ExpertMLP(shape["experts"], 12, 8)
    gradient = functools.partial(jax.value_and_grad, argnums=(0, 1, 2), has_aux=True)
    names = ["output", "down", "gate", "up", "tokens", "weights"]

    def run(module, values, given):
        out = jax.jit(gradient(functools.partial(objective, module, jnp.asarray(indices))))(*values, given)
        (_, output), grads = out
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
            def loop(values, given):
                out = expert_loop(values[1], given, indices, kept, values[0])
                return jnp.sum(jnp.sin(out)), out

            (_, output), grads = jax.value_and_grad(lambda p, xs, w: loop((p, xs), w), argnums=(0, 1, 2),
                                                    has_aux=True)(*widened(parameters, x),
                                                                  jnp.asarray(weights, jnp.float64))
            return held([np.asarray(leaf) for leaf in jax.tree.leaves((output, grads))])

    def dropping(parameters, x):
        with jax.set_mesh(spec.build(jax.devices()[:4])):
            leaves = run(dropless.clone(dispatch=dispatch, capacity_factor=shape["factor"]), (parameters, x),
                         weights)
        np.testing.assert_array_equal(np.where(kept, 0, leaves[-1]), 0)
        return held(leaves)

    # The float64 twin computes the loop's oracle: the two projections' widths, the experts a token sums
    # and the tokens a weight sums.
    first, wanted = twin(*draw(0)), truth(*draw(0))
    for name in names:
        assert_computes_the_oracle(first[name], wanted[name], f"{case} {name}",
                                   roundings=8 + 12 + shape["top_k"] + shape["batch"] * shape["length"])
    assert_as_exact(as_given(dropping), as_given(reference), draw,
                    f"{case} {dispatch} capacity drops over {spec}",
                    seeds=CAPACITY_SEEDS, truth_fn=as_given(truth))


def test_exchange_collectives_work_across_two_real_processes(tmp_path):
    assert_exchange_across_processes(Path(__file__).with_name('moe_exchange_worker.py'), tmp_path, 1.0)


