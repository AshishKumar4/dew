"""Nested Learning's optimizers (Behrouz et al., arXiv 2512.24695) as Optax transforms: M3, its
Algorithm 1, and delta gradient descent, its eqs. 56-57, each against its paper's equation."""

from __future__ import annotations

import jax
import numpy as np
import optax
import pytest

from dew.newton_schulz import NEWTON_SCHULZ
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


def newton_schulz_reference(matrix: np.ndarray, steps: int = 5) -> np.ndarray:
    """Muon's quintic Newton-Schulz in NumPy, in the matrix's own dtype: the matrix over its Frobenius
    norm (plus 1e-8), the wide way round, then `a X + (b A + c A A) X` with `A = X X^T` `steps` times, at
    Jordan's coefficients (modded-nanogpt)."""
    a, b, c = (np.asarray(value, matrix.dtype) for value in (3.4445, -4.7750, 2.0315))
    tall = matrix.shape[0] > matrix.shape[1]
    wide = matrix.T if tall else matrix
    wide = wide / (np.linalg.norm(wide) + np.asarray(1e-8, matrix.dtype))
    for _ in range(steps):
        gram = wide @ wide.T
        wide = a * wide + (b * gram + c * gram @ gram) @ wide
    return wide.T if tall else wide


@jax.jit
def muon_orthogonalized(matrix):
    """One matrix orthogonalized by optax's Muon iteration, the reference arm's: its Muon transform with no
    momentum, which hands back the matrix orthogonalized. It batches even one matrix, so its products round
    as M3's do on every backend."""
    muon = optax.contrib.scale_by_muon(NEWTON_SCHULZ, beta=0.0, nesterov=False,
                                       weight_dimension_numbers=optax.contrib.MuonDimensionNumbers())
    return muon.update(matrix, muon.init(matrix))[0]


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


