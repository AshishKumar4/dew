"""A grouped hook runs the public whole-array program, including across an unaligned group boundary."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


@pytest.mark.parametrize('view', ['reversed', 'rotated', 'padded', 'zero column'])
def test_a_feature_view_before_a_shared_scale_norm_keeps_only_routed_gradients(view):
    """A prologue moving each row's features (a reversal, a rotation by slices and a concatenation, a
    slice padded back) before normalizing the row by its sum and scaling it by a shared side: three
    routed rows and an unrouted zero row, whose 0 / 0 slope must reach neither its own cotangent nor the
    shared scale's (rows 15064, 15066), each gradient exactly the routed rows' own."""
    # Each routed row's feature sums, whole or less its last, are powers of two: every gradient exact.
    x = np.array([[1., 1., 2., 4.], [2., 2., 4., 8.], [1., 3., 4., 8.], [0., 0., 0., 0.]], np.float32)
    s = jnp.asarray([1., 2., 4., 1.], jnp.float32)
    dy = jnp.broadcast_to(jnp.array([1., -2., 3., -4.], jnp.float32), x.shape)
    moves = {'reversed': lambda a: jax.lax.rev(a, (1,)),
             'rotated': lambda a: jnp.concatenate((a[:, 1:], a[:, :1]), axis=1),
             'padded': lambda a: jnp.pad(a[:, :3], ((0, 0), (0, 1))) + jnp.pad(a[:, 3:], ((0, 0), (3, 0))),
             'zero column': lambda a: jnp.concatenate((a[:, :-1], jnp.zeros((a.shape[0], 1), a.dtype)),
                                                      axis=1)}

    def scaled(a, scale):
        moved = moves[view](a)
        return (moved / moved.sum(axis=1, keepdims=True)) * scale

    dx, ds = _routed_gradients(scaled, x, s, dy, 3)
    want_dx, want_ds = jax.vjp(scaled, jnp.asarray(x[:3]), s)[1](dy[:3])
    np.testing.assert_array_equal(dx, jnp.concatenate((want_dx, jnp.zeros_like(want_dx[:1]))))
    np.testing.assert_array_equal(ds, want_ds)


@pytest.mark.parametrize('divisor', ['positions', 'captured positions', 'filled', 'features'])
def test_a_prologue_dividing_by_a_value_of_no_rows_keeps_routed_gradients(divisor):
    """A prologue dividing a shared scale by each row plus a value no row's input makes: its rows'
    positions (an iota over a 2 x 2 grid read as four rows, which no extent test finds; a nested program's
    captured column, a literal once inlined), whose substitution for unrouted rows would keep their own
    positions (rows 2 and 3: the routed row's -1 plus 1, a 0 / 0 in the shared scale's cotangent), so its
    pullback is the whole program's; or a value the same along the rows (a constant fill, a features'
    iota: 3 less each feature's index, whose unrouted rows' own entries would divide by zero), whose
    substituted pullback is exact. Only row 0 is routed: each gradient its own, every routed divisor a
    power of two (rows 13734, 15064)."""
    features = np.arange(4, dtype=np.float32)
    unrouted = features - 3. if divisor == 'features' else np.ones(4, np.float32)
    x = jnp.asarray(np.stack([features - 4. if divisor == 'features' else -np.ones(4, np.float32),
                              unrouted, unrouted, unrouted]))
    s = jnp.asarray([1., 2., 4., 8.], jnp.float32)
    dy = jnp.broadcast_to(jnp.array([1., -2., 3., -4.], jnp.float32), x.shape)

    def scaled(a, scale):
        if divisor == 'positions':
            offset = jax.lax.broadcasted_iota(a.dtype, (2, 2), 0).reshape(4, 1)
        elif divisor == 'captured positions':
            return jax.jit(lambda b: scale / (b + jnp.asarray([[0.], [0.], [1.], [1.]], b.dtype)))(a)
        elif divisor == 'features':
            offset = 3. - jax.lax.broadcasted_iota(a.dtype, a.shape, 1)
        else:
            offset = jnp.full_like(a, 3.)
        return scale / (a + offset)

    dx, ds = _routed_gradients(scaled, x, s, dy, 1)
    # The routed row's own gradients: the whole program's where unrouted rows' divisors are finite, else
    # (a value the same along the rows) the program over the routed row substituted for each unrouted one.
    reference = x if 'positions' in divisor else x.at[1:].set(x[0])
    want_dx, want_ds = jax.vjp(scaled, reference, s)[1](dy.at[1:].set(0))
    np.testing.assert_array_equal(dx, want_dx)
    np.testing.assert_array_equal(ds, want_ds)


def test_a_prologue_selecting_by_a_shared_sides_mask_keeps_its_whole_pullback():
    """A prologue choosing each row's divisor by a mask its depth-indexed side holds (false on row 0 alone
    of a four-row, four-deep call): a side no row tracks but whose entries vary along the rows, so a routed
    row substituted for the others would take their mask (row 0's -1 plus 1, a 0 / 0 in the shared
    scale's cotangent); its pullback is the whole program's, each gradient routed row 0's own (row 13734).
    """
    x = jnp.asarray([[-1.] * 4] + [[1.] * 4] * 3, jnp.float32)
    s = jnp.asarray([1., 2., 4., 8.], jnp.float32)
    mask = jnp.asarray([[False], [True], [True], [True]])
    w = jnp.eye(4, dtype=jnp.float32)[None]
    dy = jnp.broadcast_to(jnp.array([1., -2., 3., -4.], jnp.float32), x.shape)

    def scaled(a, scale, chosen):
        return scale / jnp.broadcast_to(jax.lax.select(chosen, a[:, :1] + 1, a[:, :1]), a.shape)

    def step(a, scale):
        sides = (Side(scale, ('depth',)), Side(mask, ('depth', None)))
        return gemm.gemm(a, w, jnp.array([1]), prologue=Hook(scaled, sides), out_dtype=a.dtype)

    with generation.chosen(grouped_matmul='xla'):
        dx, ds = jax.vjp(step, x, s)[1](dy)
    want_dx, want_ds = jax.vjp(lambda a, scale: scaled(a, scale, mask), x, s)[1](dy.at[1:].set(0))
    np.testing.assert_array_equal(dx, want_dx)
    np.testing.assert_array_equal(ds, want_ds)


def _routed_gradients(scaled, x, s, dy, routed: int):
    """The gradients of a one-group GEMM of `routed` rows of `x` by the identity, its prologue `scaled`
    with a shared depth-indexed side `s`, at cotangent `dy`, by XLA's program: `(dx, ds)`."""
    w = jnp.eye(x.shape[1], dtype=x.dtype)[None]

    def step(a, scale):
        return gemm.gemm(a, w, jnp.array([routed]), prologue=Hook(scaled, (Side(scale, ('depth',)),)),
                         out_dtype=a.dtype)

    with generation.chosen(grouped_matmul='xla'):
        return jax.vjp(step, jnp.asarray(x), s)[1](dy)


def _adds_its_rows_sum(a, b):
    """Column- and row-local: each row plus the sum of its `[1, width]` side's one row."""
    return a + b.sum(0)


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_a_declared_local_hook_reads_its_broadcast_side_at_its_own_shape(route):
    """An epilogue declared row- and column-local (`ColumnLocal(rows_local=True)`, honoured: each row reads
    its own row and the side's one row) summing its `[1, width]` side over its rows: the tiled launch's value
    is XLA's exactly (row 15229: bound as it was, the side reached it spread across a tile's rows, each copy
    summed)."""
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    x = (jnp.arange(72 * 64).reshape(72, 64) % 3).astype(jnp.bfloat16)
    w = jnp.eye(64, dtype=jnp.bfloat16)
    bias = (jnp.arange(64) % 5).astype(jnp.float32)[None, :]

    def product(x, w, bias):
        epilogue = Hook(ColumnLocal(_adds_its_rows_sum, rows_local=True), (Side(bias, (None, "columns")),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        expected = jax.jit(product)(x, w, bias)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul=route):
        actual = jax.jit(product)(x, w, bias)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


