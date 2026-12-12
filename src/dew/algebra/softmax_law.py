"""The softmax Jacobian acting on a tile of a row (docs/design/algebra.md §1.3)."""

import jax


def cotangent(weights: jax.Array, given: jax.Array, *, inner: jax.Array,
              over: jax.Array | None = None) -> jax.Array:
    """Transpose the softmax tangent at its held weights.

    For probabilities p the tangent is (I - p 1ᵀ) diag(p) t. The adjoint of the projection subtracts
    the row's inner product pᵀ g, which a tiled walk supplies from its residuals. Centre before applying
    the diagonal so neighbouring scores cancel before either product rounds. A split weight e / T keeps
    its reciprocal total separate until the transpose, even where the normalized weight underflows.
    """
    def diagonal(direction):
        scaled = weights * direction
        return scaled if over is None else scaled * over

    return jax.linear_transpose(diagonal, weights)(given - inner)[0]
