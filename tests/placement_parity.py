"""A run under one layout held to the same run under another by check 1 (`layouts_agree`): two layouts
compile two programs, which XLA holds to no common bits (docs/design/testing.md)."""

import weakref

import jax
import jax.numpy as jnp
import numpy as np

from dew._facts import x64 as x64
from dew._keys import held_bits

LAYOUT_SEEDS = 8
"""Check 1's declared seeds for a run under one layout against the same run under another."""


_STARTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
"""Each trainer's placed start (`widened_start`), by the trainer."""


def widened_start(trainer) -> object:
    """`trainer`'s start placed, and in float64 (`x64`) the float32 run's own start, drawn by `trainer`
    narrow, every floating leaf widened as a float64 truth holds it (`arm_arithmetic.float64_held`): a
    float64 truth steps the arms' start, where the objective's float literals would be drawn anew in
    float64. Placed once a trainer and handed anew at each call, a fresh copy laid and held where it was
    (its host-memory leaves in host memory): a step donates the state it steps, and every check-1 draw's
    arms start from the same one, whose placing anew was a third of a host table's draws (row 20196)."""
    from arm_arithmetic import float64_held

    if trainer not in _STARTS:
        with jax.enable_x64(new_val=False):
            _STARTS[trainer] = trainer.place()[0]
    wide = x64()

    def fresh(leaf):
        # Its keys and counters as they are: a floating leaf alone widens.
        if wide and jnp.issubdtype(leaf.dtype, jnp.floating):
            return float64_held(leaf)
        return jax.device_put(leaf, leaf.sharding, may_alias=False)

    return jax.tree.map(fresh, _STARTS[trainer])


def floats(state) -> dict[str, np.ndarray]:
    """A state's floating leaves by path, as check 1 holds them."""
    return {jax.tree_util.keystr(path): np.asarray(leaf)
            for path, leaf in jax.tree_util.tree_leaves_with_path(state)
            if jnp.issubdtype(leaf.dtype, jnp.floating)}


def assert_same_leaf(mine, theirs, err_msg: str = "") -> None:
    """Two leaves alike to the bit: their dtypes first, a typed PRNG key's its implementation (two may print
    one tag, `rbg` and `unsafe_rbg`), then their words, a key's its key data
    (`dew._keys.held_bits`), word for word, so neither stands for the other: a zero's sign and a
    NaN's payload apart too."""
    _same_bits(held_bits(mine), held_bits(theirs), err_msg)


def _same_bits(mine, theirs, err_msg: str) -> None:
    (mine_dtype, mine_bits), (their_dtype, their_bits) = mine, theirs
    assert mine_dtype == their_dtype, (err_msg, mine_dtype, their_dtype)
    if mine_bits.shape != their_bits.shape or mine_bits.tobytes() != their_bits.tobytes():
        # The values that differ, where they do; where none does, the words still do (row 13061).
        np.testing.assert_array_equal(mine_bits, their_bits, err_msg=err_msg)
        raise AssertionError(f"{err_msg}: equal values held in other words (a zero's sign, a NaN's payload)")


def layouts_agree(run, draw, label: str, layout, reference, seeds: int = LAYOUT_SEEDS):
    """The state `run(layout, *inputs)` steps to, on par from float64 with `run(reference, *inputs)`'s over
    `seeds` draws (check 1, the site's declared count where `LAYOUT_SEEDS` does not resolve it), the truth
    the reference layout's run in float64 on the draw widened; their other leaves (counts, steps, keys)
    exact at the first draw."""
    from reference_error import as_given, assert_as_exact, widened

    def arm(placed):
        first = []

        @as_given
        def measure(*inputs):
            state = run(placed, *inputs)
            # Capture the first measured step itself. A replay may have a warmed cache or
            # a different key, and a floating-only replay would dispatch work no one reads.
            if not first:
                leaves, tree = jax.tree_util.tree_flatten_with_path(state)
                exact = {}
                for path, x in leaves:
                    if not jnp.issubdtype(x.dtype, jnp.floating):
                        dtype, bits = held_bits(x)
                        exact[path] = dtype, bits.copy()
                first.append((tree, exact))
            return floats(state)

        return measure, first

    mine, ran = arm(layout)
    theirs, held = arm(reference)
    assert_as_exact(mine, theirs, draw, label, seeds=seeds,
                    truth_fn=as_given(lambda *inputs: floats(run(reference, *widened(inputs)))))
    for (tree, exact), (other, expected) in zip(ran, held, strict=True):
        assert tree == other and exact.keys() == expected.keys()
        for path, bits in exact.items():
            _same_bits(bits, expected[path], jax.tree_util.keystr(path))
