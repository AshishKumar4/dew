"""The short conv's check-1 matrix (tests/kernel_matrix.py): a delta net's conv at its training shapes on par
with XLA's conv.

Its cells run generation.CHOICES' `short_conv`: `linear.causal_conv1d` as a gated delta net's layer calls it,
bf16 projections into the bf16 pieces fla's rule takes and fp32 into fp32, whole rows or packed ones, its
kernel named (`generation.chosen`, 'rime'). Its pieces and the gradients of the projection and the taps are
held to the same call on XLA's conv ('xla', check 1), the float64 conv a row at a time the truth
(`_row_truth`). What it serves is its selector's (`short_conv.CONV`, as the call asks it).
"""

import functools

import jax
import jax.numpy as jnp
from fla_gdn_support import CONV_SHAPES
from kernel_matrix import AXES, matrix_cell, ran_alone
from reference_error import assert_as_exact
from test_short_conv import documents, run, training_draw, truth

from dew.nn.kernels import generation, short_conv
from dew.nn.kernels.selection import KernelRefused
from dew.nn.linear import causal_conv1d

CHOICES = frozenset({short_conv.CONV.choice})
"""The generation.CHOICES entries the family's cells run (row 184): the conv's selector's."""

KERNELS = {short_conv.CONV.choice: frozenset(kernel.name for kernel in short_conv.CONV.kernels
                                             if not kernel.generic)}
"""The kernels each choice's cells run under test (row 4513), its selector's every kernel but the generic
one each is held to: Rime's conv."""

KERNEL = "rime"
"""The conv's kernel each cell holds to XLA's (`short_conv.conv`)."""

TRAINING_SEEDS = {(model, dtype, packed): 8 for model in CONV_SHAPES for dtype in ("bfloat16", "float32")
                  for packed in (False, True)}
"""The training shapes' declared draws against XLA's conv (check 1), by model, dtype and packing: sized by
`seeds_for` paired with the kernels on a GPU."""


def _routed(kernel: str):
    """`test_short_conv.run`'s conv through `causal_conv1d` on `kernel` (`generation.chosen`)."""
    def conv(x, weights, activation, shift, *, valid, segments, parts, dtype):
        with generation.chosen(short_conv=kernel):
            return causal_conv1d(x, weights, activation, shift, valid=valid, segments=segments, parts=parts,
                                 dtype=dtype)
    return conv


def _step(case: dict[str, str], kernel: str):
    """`case`'s conv on `kernel`: its pieces and the gradients of the projection and the taps."""
    _, parts = CONV_SHAPES[case["model"]]

    def step(x, weights, grads, segments=None):
        out, found = run(_routed(kernel), x, weights, None, None, parts, jnp.dtype(case["dtype"]), grads,
                         segments=segments)
        return out, found[:2]

    return step


def _drawn(case: dict[str, str]):
    """A draw of `case`'s two rows, taps and cotangents by seed (`test_short_conv.training_draw`), with its
    packed documents drawn on the host where packed (`documents`, so compile-only prepare never allocates on
    a compile-only GPU, row 14226)."""
    (_, length), parts = CONV_SHAPES[case["model"]]
    packed = case["documents"] == "packed"

    def draw(seed: int):
        x, weights, grads = training_draw(length, parts, jnp.dtype(case["dtype"]), seed)
        if not packed:
            return x, weights, grads
        with jax.default_device(jax.devices("cpu")[0]):
            return x, weights, grads, jax.device_get(documents(2, length))

    return draw


@functools.cache
def _taken(case: tuple[tuple[str, str], ...]) -> bool:
    """Whether the conv's selector gives `case` the kernel under its generation, traced (`jax.eval_shape`)."""
    named = dict(case)
    with generation.assumed(named["generation"]), generation.routes() as found:
        try:
            jax.eval_shape(_step(named, KERNEL), *_drawn(named)(0))
        except KernelRefused:
            return False
    return any(route.choice == short_conv.CONV.choice and route.kernel == KERNEL for route in found)


def supported(case: dict[str, str]) -> bool:
    """Whether the conv's selector serves `case` on its GPU (tests/kernel_matrix.py, `_taken`)."""
    return _taken(tuple(case.items()))


CASES = (
    ('sm80', '0.8b', 'bfloat16', 'packed'),
    ('sm90', '0.8b', 'bfloat16', 'one'),
    ('sm90', '0.8b', 'float32', 'one'),
    ('sm90', '9b', 'bfloat16', 'one'),
    ('sm80', '9b', 'float32', 'one'),
    ('sm90', '9b', 'float32', 'packed'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the selector serves
(`kernel_matrix.covering("short_conv")`, regenerated where the axes or the selector's support change)."""


def _row_truth(parts, x, weights, grads, segments=None):
    """Run one row's forward and pullback at a time in the gate's compiled fp64 program.
    Only tap gradients cross rows. No row's intermediate activations survive its iteration.
    """
    def one(row):
        tokens, bars, starts = jax.tree.map(lambda leaf: leaf[None], row)
        pieces, (dx, taps, _) = truth(tokens, weights, None, None, parts, bars, segments=starts)
        return tuple(piece[0] for piece in pieces), dx[0], taps

    pieces, dx, taps = jax.lax.map(one, (x, grads, segments))
    return pieces, (dx, jnp.sum(taps, axis=0))


@matrix_cell("short_conv", CASES)
def a_short_convs_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """`case`'s conv on its GPU on the kernels, on par with XLA's conv (check 1, the float64 conv a row at
    a time the truth): its pieces and the gradients of the projection and the taps. Its routes are its
    family's (`CHOICES`)."""
    named = dict(zip(AXES["short_conv"], case, strict=True))
    _, parts = CONV_SHAPES[named["model"]]

    with generation.routes() as found:
        assert_as_exact(_step(named, KERNEL), _step(named, "xla"), _drawn(named), "-".join(case),
                        seeds=TRAINING_SEEDS[named["model"], named["dtype"], named["documents"] == "packed"],
                        truth_fn=functools.partial(_row_truth, parts))
    ran_alone(found, (short_conv.CONV.choice, KERNEL), CHOICES, kept=())


def per_shard(choice: str, kernel: str) -> dict:
    """`kernel`'s per-shard cells (`sharded.Shard`, tests/test_per_shard.py): `causal_conv1d` (a delta rule's
    conv, its l2-normalised queries and keys, over padded rows of packed documents, with a bias) on `kernel`
    over rows a two-device mesh splits as data or fsdp parallelism splits them, the taps and bias whole: its
    pieces and the gradients of the input, the taps and the bias on par with one device's from the float64
    conv a row at a time (`test_short_conv.truth`), interpreted on the CPU's devices."""
    from jax.sharding import PartitionSpec
    from sharded import Shard
    from test_short_conv import DELTA, SHARDED_SEEDS, cotangents, operands

    del choice

    def draw(seed):
        # Each role's stream its own: a draw's cotangents never replay another draw's input.
        x, weights, shift, valid = operands(4, 48, DELTA, dtype=jnp.float32, bias=True, valid=True,
                                            seed=3 * seed)
        return (x, weights, shift, valid, documents(4, 48, seed=3 * seed + 2),
                *cotangents(x, DELTA, jnp.float32, seed=3 * seed + 1))

    def gradients(x, weights, shift, valid, segments, *grads):
        return run(_routed(kernel), x, weights, shift, valid, DELTA, jnp.float32, grads, segments=segments)

    def exact(x, weights, shift, valid, segments, *grads):
        return truth(x, weights, shift, valid, DELTA, grads, segments=segments)

    def cell(axis: str) -> Shard:
        rows, whole = PartitionSpec(axis), PartitionSpec()
        return Shard(gradients, draw, lambda mesh: [rows, whole, whole, rows, rows, rows, rows, rows], exact,
                     SHARDED_SEEDS, axis)

    return {axis: cell(axis) for axis in ("data", "fsdp")}
