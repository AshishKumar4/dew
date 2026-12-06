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


ELEMENTWISE = (lax.add_p, lax.sub_p, lax.mul_p, lax.neg_p, lax.max_p, lax.min_p, lax.clamp_p, lax.lt_p,
               lax.le_p, lax.gt_p, lax.ge_p, lax.eq_p, lax.ne_p, lax.and_p, lax.or_p, lax.xor_p, lax.not_p)
"""The elementwise primitives an integer or boolean array's constants hold (an attention mask's, a
position's), each evaluated on the host over an array at once."""


def test_an_arrays_constants_evaluate_on_the_host_as_jax_computes_them_compiling_nothing():
    """Each elementwise primitive over arrays of every integer width and booleans, holding each width's
    least, greatest, zero and one beside random entries, and each conversion between them: the host's
    evaluation (`host_evaluated`) is JAX's own, value for value and dtype for dtype, a width's wrap
    included, and compiles no program; JAX refusing an operation (a boolean's difference or negation), the
    host refuses it alike. An array was folded scalar by scalar, 93 of test_algebra_recognize's 588 s."""
    import jax.numpy as jnp

    from dew.telemetry.compiles import Compiles

    rng = np.random.default_rng(2611)
    widths = map(np.dtype, (np.bool_, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32))
    for dtype in widths:
        if dtype == np.bool_:
            edges = np.array([False, True])
            drawn = rng.integers(0, 2, 64).astype(np.bool_)
        else:
            limits = jnp.iinfo(dtype)
            edges = np.array([limits.min, limits.max, 0, 1, limits.max - 1, limits.min + 1], dtype)
            drawn = rng.integers(limits.min, limits.max, 64, dtype=dtype, endpoint=True)
        # Every edge against every edge, and the drawn entries against themselves turned.
        a = jnp.asarray(np.concatenate([np.repeat(edges, len(edges)), drawn]))
        b = jnp.asarray(np.concatenate([np.tile(edges, len(edges)), drawn[::-1]]))
        cases = [(primitive, [a] if primitive in (lax.neg_p, lax.not_p)
                  else [jnp.minimum(a, b), a, jnp.maximum(a, b)] if primitive is lax.clamp_p else [a, b], {})
                 for primitive in ELEMENTWISE]
        cases += [(lax.convert_element_type_p, [a], {"new_dtype": np.dtype(target), "weak_type": False,
                                                    "sharding": None})
                  for target in (np.bool_, np.int8, np.uint16, np.int32)]
        for primitive, operands, params in cases:
            try:
                expected = primitive.bind(*operands, **params)
            except TypeError:
                with pytest.raises(TypeError):
                    programs.host_evaluated(primitive, operands, params)
                continue
            with Compiles(None) as compiles:
                (made,) = programs.host_evaluated(primitive, operands, params)
            assert not [program for program in compiles.programs if program.kind == "compiled"], primitive
            assert np.asarray(made).dtype == np.asarray(expected).dtype, (primitive, dtype)
            np.testing.assert_array_equal(made, expected, err_msg=f"{primitive} {dtype}")


REFUSED_UNREAD = """
import jax, jax.numpy as jnp
from jax import lax
from dew.nn import programs
# A float operand, and an integer one past the fold's entries, on the only device: each the fold refuses.
for operand in (jnp.ones(8, jnp.float32), jnp.ones(programs.FOLDED_ELEMENTS + 1, jnp.int32)):
    with jax.transfer_guard_device_to_host("disallow"):
        (made,) = programs.host_evaluated(lax.add_p, (operand, operand), {})
    assert made.devices() == operand.devices(), made.devices()
"""


def an_operand_the_fold_refuses_is_never_read_to_the_host():
    """On a host whose one device is a GPU (`JAX_PLATFORMS=cuda`, `on_host`'s device the GPU), an
    operand the array fold refuses (a float, an integer array past FOLDED_ELEMENTS) is bound on the GPU as
    it lies, never read back to the host (the fold decides from its types first; the 06:00 audit's #14:
    each was copied and synchronized, then refused): no device-to-host transfer, which JAX's guard refuses."""
    import os
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", REFUSED_UNREAD], env={**os.environ, "JAX_PLATFORMS": "cuda"},
                   check=True, timeout=600)
