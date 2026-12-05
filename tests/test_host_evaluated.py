"""A program's constants as the host computes them (`dew.nn.programs.host_evaluated`): integer and boolean
scalars folded in the host's own integers, no program compiled to fold one."""

import numpy as np
import pytest
from jax import lax

from dew.nn import programs


class _Dispatchless(np.ndarray):
    """A NumPy array subclass refusing NumPy's function dispatch, which JAX canonicalizes all the same."""

    def __array_function__(self, *args):
        return NotImplemented


def test_a_scalar_of_a_numpy_subclass_folds_as_jax_canonicalizes_it():
    """A zero-dimensional NumPy subclass refusing NumPy's dispatch folds from JAX's canonical aval (its rank
    and dtype), as the bind takes it, where a rank read by NumPy refused it (base review 68aa03836 F1)."""
    x = np.array(3, dtype=np.int32).view(_Dispatchless)
    (made,) = programs.host_evaluated(lax.add_p, (x, x), {})
    assert np.asarray(made).dtype == np.int32 and int(np.asarray(made)) == 6


def test_a_trees_holes_take_a_mask_as_they_take_a_predicate():
    """`programs.holes` keeps the leaves a mask marks (one bool per leaf in JAX's flatten order, a dict's by
    its sorted keys) as it keeps those a predicate selects, equal leaves apart by their places, its `fill`
    putting values back in those places and every other leaf as it was; a mask shorter or longer than the
    leaves refused (row 8839)."""
    tree = ({"b": 7, "a": 7}, [7, 4.0])
    # Flatten order: a's 7, b's 7, the list's 7, 4.0.
    kept, fill = programs.holes(tree, [False, True, False, True])
    assert kept == [7, 4.0]
    assert fill([20, 30]) == ({"b": 20, "a": 7}, [7, 30])
    by_predicate, _ = programs.holes(tree, lambda leaf: leaf == 4.0)
    assert by_predicate == [4.0]
    for mask in ([True, False], [True, False, False, False, True]):
        with pytest.raises(ValueError):
            programs.holes(tree, mask)


def test_an_attention_masks_constants_fold_on_the_host_with_no_program_compiled():
    """A mask's constants over a plane of rows and keys (two iotas, an offset, comparisons, a conjunction and
    a selection by it, the chain `dew.algebra.normal_form` folds tracing an attention) fold on the host entry
    for entry as their binds compute them, no program compiled: each compiled as XLA's on its CPU, or its GPU
    where a process runs no CPU, which a run compiled ahead may not (row 15369)."""
    import jax.numpy as jnp

    from dew.telemetry.compiles import Compiles

    rows = (11, 13)
    keys = {"dtype": np.dtype(np.int32), "shape": rows, "sharding": None}

    def chain(bound):
        row, key = (bound(lax.iota_p, [], {**keys, "dimension": axis}) for axis in (0, 1))
        causal = bound(lax.ge_p, [bound(lax.add_p, [row, np.int32(4)], {}), key], {})
        both = bound(lax.and_p, [causal, bound(lax.ge_p, [key, np.full(rows, 2, np.int32)], {})], {})
        return bound(lax.select_n_p, [both, np.zeros(rows, np.int32), np.arange(143, dtype=np.int32)
                                      .reshape(rows)], {})

    with Compiles(None) as compiles:
        folded = chain(lambda primitive, operands, params: programs.host_evaluated(primitive, operands,
                                                                                   params)[0])
    assert [program.name for program in compiles.programs if program.kind == "compiled"] == []
    bound = chain(lambda primitive, operands, params: primitive.bind(*map(jnp.asarray, operands), **params))
    assert np.asarray(folded).dtype == np.int32
    np.testing.assert_array_equal(np.asarray(folded), np.asarray(bound))


def test_an_arrays_entries_fold_at_once_as_the_scalars_exact_rules_fold_each():
    """Each elementwise primitive an array folds at once (`programs._WHOLE`), over arrays of every integer
    width and booleans holding each width's least, greatest, zero and minus one beside random entries,
    folds every entry as the scalars' exact rule (`scalar_folded`) folds it alone: a width's wrap included,
    a boolean's sum its or. An array was folded scalar by scalar, 93 of test_algebra_recognize's 588 s."""
    import jax.numpy as jnp

    rng = np.random.default_rng(2611)
    for dtype in map(np.dtype, (np.bool_, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32,
                                np.int64, np.uint64)):
        if dtype == np.bool_:
            edges = np.array([False, True])
            drawn = rng.integers(0, 2, 64).astype(np.bool_)
        else:
            limits = jnp.iinfo(dtype)
            edges = np.array([limits.min, limits.max, 0, 1, limits.max - 1, limits.min + 1], dtype)
            drawn = rng.integers(limits.min, limits.max, 64, dtype=dtype, endpoint=True)
        values = np.concatenate([edges, drawn])
        # Every edge against every edge, and the drawn entries against themselves turned.
        a = np.concatenate([np.repeat(edges, len(edges)), drawn])
        b = np.concatenate([np.tile(edges, len(edges)), drawn[::-1]])
        compared = (lax.lt_p, lax.le_p, lax.gt_p, lax.ge_p, lax.eq_p, lax.ne_p)
        for primitive in programs._WHOLE:
            # A clamp between the two's lesser and greater, about a third drawn apart from both.
            unary = primitive in (lax.neg_p, lax.not_p)
            operands = ([np.minimum(a, b), values[np.arange(len(a)) % len(values)], np.maximum(a, b)]
                        if primitive is lax.clamp_p else [a] if unary else [a, b])
            out = np.dtype(np.bool_) if primitive in compared else dtype
            whole = programs._whole(primitive, operands, {}, out)
            if whole is None:
                assert dtype == np.bool_ and primitive in (lax.sub_p, lax.neg_p)
                continue
            each = [programs.scalar_folded(primitive, scalars, {}, out)
                    for scalars in zip(*operands, strict=True)]
            np.testing.assert_array_equal(whole, np.asarray(each, out), err_msg=f"{primitive} {dtype}")
