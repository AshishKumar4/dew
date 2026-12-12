"""M3 matrix iteration over a sharded layout (Behrouz et al., arXiv 2512.24695)."""

from __future__ import annotations

import jax
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P
from optim_support import decoder_params
from sharded import collectives

from dew.nn.kernels.generation import run_precision
from dew.nn.numerics import Numerics
from dew.optim import scale_by_m3
from dew.training import MeshSpec

M3_FACTORS = {"beta1": 0.9, "beta2": 0.99, "beta3": 0.5, "alpha": 0.3, "eps": 1e-2, "frequency": 3}


@pytest.mark.mesh(devices=8)
def test_m3_iterates_each_matrix_whole_over_a_mesh():
    """One and five iterations launch the same collectives. A cross-device matrix product
    would require a reduction at each iteration."""
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:8])
    # The decoder's matrices, each M3's one matrix.
    params = {f"matrix{index}": leaf for index, leaf in enumerate(jax.tree.leaves(decoder_params()))
              if leaf.ndim == 2}

    def place(leaf):
        spec = [None] * leaf.ndim
        for axis in np.argsort(leaf.shape)[::-1]:
            if leaf.shape[axis] % 2 == 0:
                spec[axis] = "fsdp"
                break
        return jax.device_put(leaf, NamedSharding(mesh, P(*spec)))

    grads = jax.tree_util.tree_map_with_path(lambda path, leaf: jax.random.normal(
        jax.random.key(abs(hash(jax.tree_util.keystr(path))) % 2**31), leaf.shape), params)
    params, grads = jax.tree.map(place, (params, grads))
    moved = {}
    for steps in (1, 5):
        solver = scale_by_m3(**M3_FACTORS, ns_steps=steps)
        with jax.set_mesh(mesh), run_precision(Numerics(forms="accurate")):
            text = jax.jit(solver.update).lower(grads, solver.init(params), params).compile().as_text()
        moved[steps] = sorted((kind, sorted(map(tuple, shapes))) for kind, shapes in collectives(text))
    assert moved[1] == moved[5]


