"""Nested Learning's optimizers (Behrouz et al., arXiv 2512.24695) as Optax transforms: M3, its
Algorithm 1, and delta gradient descent, its eqs. 56-57, each against its paper's equation."""

from __future__ import annotations

import jax
import optax
import pytest

from dew.optim import scale_by_m3

M3_FACTORS = {"beta1": 0.9, "beta2": 0.99, "beta3": 0.5, "alpha": 0.3, "eps": 1e-2, "frequency": 3}
"""M3's factors in the proofs below: three updates a chunk, so seven updates close two chunks. An `eps`
of 1e-2 keeps an entry whose early gradients are near zero from dividing its direction by a near-zero
root, which would let one entry's rounding stand for a draw's whole error."""


def m3(**factors) -> optax.GradientTransformation:
    """`scale_by_m3` whose update traces under the accurate numerics (`test_optim.in_forms`): its
    Newton-Schulz in float32, which the paper's float32 reference iterates in; the fast forms' bfloat16,
    Muon's default, Muon's own tests hold."""
    from test_optim import in_forms

    return in_forms(scale_by_m3(**{**M3_FACTORS, **factors}), "accurate")


@pytest.mark.mesh(devices=8)
def test_m3_iterates_each_matrix_whole_over_a_mesh():
    """Over four data shards by two fsdp shards, a decoder's matrices split as fully sharded data parallelism
    splits them (`test_optim.Placed`), M3 orthogonalizes each momentum whole on one device, as Muon does
    (`orthogonalized`): its compiled update's collectives the same at one Newton-Schulz iteration as at
    five, where a matrix iterated split would sum its products' partial sums at each (row 2686)."""
    from optim_support import decoder_params
    from sharded import collectives
    from test_optim import Placed, fixed_gradients

    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=2).build(jax.devices()[:8])
    # The decoder's matrices, each M3's one matrix.
    params = {f"matrix{index}": leaf for index, leaf in enumerate(jax.tree.leaves(decoder_params()))
              if leaf.ndim == 2}
    moved = {}
    for steps in (1, 5):
        placed = Placed(m3(ns_steps=steps), mesh)
        text = placed.compiled(fixed_gradients(params), placed.init(params), params)
        moved[steps] = sorted((kind, sorted(map(tuple, shapes))) for kind, shapes in collectives(text))
    assert moved[1] == moved[5]


