"""Error-aware extraction (`dew.algebra.error.choose`, docs/design/algebra.md §1.5): the candidate forms the
e-graph proposes, each admitted by the accuracy gate (check 1, `assert_as_exact`, the one owner of the
policy), and the cheapest admitted chosen: the log-sum-exp fold, `log1p` and `expm1` where the form as
written loses digits."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kernel_compile import TPU_TOPOLOGIES
from reference_error import assert_as_exact

from dew import algebra
from dew.algebra.error import at_least, choose, product_precision
from dew.nn import programs
from dew.parity import GateFailure

SHAPE = (8, 16)


def softmax_with_lse(s, m, t):
    """A softmax's probabilities through its saved log-sum-exp, the logits large: `m + log t` rounds into a
    value of the logits' size (a derived attention backward's `exp(s - lse)`)."""
    return jnp.exp(s - (m + jnp.log(t)))


def logits(seed):
    """Logits near a thousand with their rows' maximum and a total of a hundred terms or fewer."""
    rng = np.random.default_rng(seed)
    m = np.full(SHAPE, 1000.0, np.float32)
    s = (m - rng.uniform(0.0, 8.0, SHAPE)).astype(np.float32)
    t = rng.uniform(1.0, 100.0, SHAPE).astype(np.float32)
    return jnp.asarray(s), jnp.asarray(m), jnp.asarray(t)


def small(seed):
    """Values a millionth in size, whose digits `1 + x` rounds away."""
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.uniform(1e-7, 1e-5, SHAPE).astype(np.float32)),)


OPERANDS = (jax.ShapeDtypeStruct(SHAPE, jnp.float32),)


def gate(function, draw, seeds: int = 8):
    """The gate a candidate is admitted by (`choose`'s `admits`): whether it is as exact as a reference from
    `function`'s float64 truth over `draw`'s seeds (check 1)."""
    def admits(candidate, reference) -> bool:
        try:
            assert_as_exact(jax.jit(candidate), jax.jit(reference), draw, "a candidate form", seeds=seeds,
                            truth_fn=function)
        except GateFailure:
            return False
        return True

    return admits


def test_the_accurate_policy_takes_the_log_sum_exp_fold_whose_error_its_written_form_misses():
    """Under `--precision accurate` the softmax through its saved log-sum-exp takes `exp(s - m) / t`, which
    never rounds the logarithm of the total into a logit-sized value: no logarithm left, as exact as the form
    as written and the form as written not as exact as it; under default numerics the cheapest candidate the
    gate admits against the form as written is taken."""
    admits = gate(softmax_with_lse, logits)
    accurate = choose(softmax_with_lse, OPERANDS * 3, accurate=True, saturation=algebra.SATURATION,
                      admits=admits)
    assert not admits(softmax_with_lse, accurate.chosen.function)
    default = choose(softmax_with_lse, OPERANDS * 3, accurate=False, saturation=algebra.SATURATION,
                     admits=admits)
    admitted = [candidate for candidate in default.candidates
                if candidate.name == "as written" or admits(candidate.function, softmax_with_lse)]
    assert default.chosen.seconds == min(candidate.seconds for candidate in admitted)


@pytest.mark.parametrize("accurate", [False, True], ids=["default", "accurate"])
def test_the_candidates_are_proposed_cheapest_first_and_the_first_admitted_chosen(accurate):
    """The softmax through its log-sum-exp: its candidates, each root's forms enumerated beside the
    cheapest and the most stable extractions, come in order of price, the compensated forms after every
    uncompensated one, each at its form's price, and the chosen is the first the gate admits in that order
    (docs/design/algebra.md §6.5): against the form as written, or under the accurate policy against it and
    every candidate as exact as it, where three fixed proposals came as written first."""
    admits = gate(softmax_with_lse, logits)
    choice = choose(softmax_with_lse, OPERANDS * 3, accurate=accurate, saturation=algebra.SATURATION,
                    admits=admits)
    prices = [(candidate.compensated, candidate.seconds) for candidate in choice.candidates]
    assert prices == sorted(prices)
    assert any(candidate.compensated for candidate in choice.candidates)
    written = next(candidate for candidate in choice.candidates if candidate.name == "as written")
    references = [written]
    if accurate:
        references += [candidate for candidate in choice.candidates
                       if candidate is not written and admits(candidate.function, written.function)]
    first = next(candidate for candidate in choice.candidates
                 if (not accurate or any(candidate is reference for reference in references))
                 and all(candidate is reference or admits(candidate.function, reference.function)
                         for reference in references))
    assert choice.chosen is first


@pytest.mark.parametrize("target", [None, "v5e"], ids=["here", "a TPU"])
@pytest.mark.parametrize("function", [lambda x: jnp.log(1.0 + x), lambda x: jnp.exp(x) - 1.0],
                         ids=["log of one plus", "exp minus one"])
def test_a_small_values_digits_are_kept_by_its_stable_form(function, target):
    """`log(1 + x)` and `exp(x) - 1` of a millionth lose most of its digits; the accurate policy takes a form
    the one as written is not as exact as (the gate's, check 1), priced here or for a TPU, whose vector
    units' rate no fact states: the stable proposal's risk is seconds of its own."""
    admits = gate(function, small)
    with algebra.passes(target=target):
        choice = choose(function, OPERANDS, accurate=True, saturation=algebra.SATURATION, admits=admits)
    assert not admits(function, choice.chosen.function)


@pytest.mark.parametrize("function", [lambda x: (jnp.log(1.0 + x), jnp.log(1.0 + x)),
                                      lambda x: jnp.log(1.0 + x)], ids=["repeated outputs", "one output"])
def test_a_chosen_form_returns_the_functions_outputs(function):
    """A function returning one value twice, and one returning a single array: the chosen form returns the
    function's outputs in their structure, on par with it (check 1)."""
    choice = choose(function, OPERANDS, accurate=True, saturation=algebra.SATURATION,
                    admits=gate(function, small))
    assert_as_exact(jax.jit(choice.chosen.function), jax.jit(function), small, "a chosen form's outputs",
                    seeds=8)


def test_a_form_an_equation_outside_the_language_reads_is_the_one_its_candidate_computes():
    """`log(1 + x)` read by a strided slice (an equation outside the language, `terms.Region.opaque`): the
    accurate policy prices the slice's input in a stable form and its candidate computes it, keeping a
    millionth's digits (the form as written is not as exact as it, check 1)."""
    def sliced(x):
        return jnp.log(1.0 + x)[:, ::2]

    admits = gate(sliced, small)
    choice = choose(sliced, OPERANDS, accurate=True, saturation=algebra.SATURATION, admits=admits)
    assert not admits(sliced, choice.chosen.function)



def _factors(shape: tuple[int, int, int], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A seed's fp32 factors of a `[rows, depth] @ [depth, columns]` product, standard normal."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape[:2]).astype(np.float32),
            rng.standard_normal(shape[1:]).astype(np.float32))


def _product(preset: jax.lax.DotAlgorithmPreset):
    """A product of two factors in the dot algorithm `preset`, compiled."""
    return jax.jit(lambda x, y: jnp.dot(x, y, precision=preset))


def test_a_products_precision_is_a_stated_algorithm_its_sites_gate_admits():
    """A product's dot algorithm chosen for an accuracy asked (`product_precision`, row 5473), by a site
    whose gate is check 1 itself: an algorithm is admitted where this backend runs the product in it and
    the product is as exact as the IEEE fp32 one from the float64 truth. The choice is an algorithm that
    gate admits, and the product computed in it holds the accuracy asked; a gate that admits none is
    refused, never answered with a cheaper algorithm; FP8 operands, whose algorithms name no operand
    types of their own, are given one JAX lowers for them; and an algorithm converting its operands is
    never given, whatever a backend states it runs and its gate admits: an fp16 product of fp32 operands
    past fp16's range, its digits TF32's, is infinite."""
    shape = (64, 32, 16)
    draw = functools.partial(_factors, shape)

    def admits(preset):
        try:
            _product(preset)(*draw(0))
        except (ValueError, jax.errors.JaxRuntimeError):  # JAX's check refuses it, or a GPU's compile
            return False
        try:
            assert_as_exact(_product(preset), _product(jax.lax.DotAlgorithmPreset.F32_F32_F32), draw,
                            f"a product in {preset.name}", seeds=8)
        except GateFailure:
            return False
        return True

    chosen = product_precision(*shape, jnp.float32, admits=admits)
    assert_as_exact(_product(chosen), _product(jax.lax.DotAlgorithmPreset.F32_F32_F32), draw,
                    "the product in the algorithm chosen", seeds=8)
    with pytest.raises(ValueError):
        product_precision(*shape, jnp.float32, admits=lambda preset: False)
    stated = (jax.lax.DotAlgorithmPreset.F16_F16_F16, jax.lax.DotAlgorithmPreset.F32_F32_F32)
    wide = product_precision(*shape, jnp.float32, admits=lambda preset: True, stated=stated)
    assert_as_exact(_product(wide), _product(jax.lax.DotAlgorithmPreset.F32_F32_F32),
                    lambda seed: tuple(1e6 * factor for factor in draw(seed)), "a product past fp16's range",
                    seeds=8)
    eight = product_precision(*shape, jnp.float8_e4m3fn, admits=lambda preset: True)
    assert programs.dot_arithmetic(eight, jnp.float8_e4m3fn, jnp.float8_e4m3fn).operand_bits == (8, 8)


def test_an_algorithm_at_least_another_is_as_exact_as_it():
    """A site's gate stated as an algorithm (`at_least`, row 5473) admits, of the algorithms this backend
    runs fp32 operands in, only ones whose product is as exact as the algorithm asked's from the float64
    truth (check 1 between them, over every pair), by what each states of its arithmetic alone: its
    operands' significand digits, its parts and its accumulation. Every algorithm is at least itself, so a
    site asking its upstream's algorithm can always take it."""
    draw = functools.partial(_factors, (64, 128, 32))
    runs = []
    for preset in jax.lax.DotAlgorithmPreset:
        try:
            _product(preset)(*draw(0))
        except (ValueError, jax.errors.JaxRuntimeError):  # JAX's check refuses it, or a GPU's compile
            continue
        if programs.dot_arithmetic(preset, jnp.float32, jnp.float32) is not None:
            runs.append(preset)
    for asked in runs:
        admits = at_least(asked, jnp.float32)
        assert admits(asked)
        for chosen in filter(admits, runs):
            assert_as_exact(_product(chosen), _product(asked), draw, f"{chosen.name}, at least {asked.name}",
                            seeds=8, truth_fn=_product(jax.lax.DotAlgorithmPreset.F64_F64_F64))


def test_an_algorithm_at_least_ieee_fp32_holds_fp32s_range():
    """A gate at least IEEE fp32's products (fla's `ieee` dots) refuses the bf16 splits whose digits match
    them, BF16x6 and x9 (row 11878): a split's high part is an operand rounded to bfloat16, whose largest is
    beneath float32's, so an fp32 operand near float32's largest splits to an infinity where IEEE fp32's
    product is finite; IEEE fp32 itself is admitted, and a gate at least BF16x3 admits the wider splits, its
    own parts of bfloat16's range. TF32x3 is refused on both counts: its digits, two parts of 11, and its
    range, TF32's largest `(2 - 2^-10) 2^127` beneath float32's for all their exponents' width."""
    presets = jax.lax.DotAlgorithmPreset
    ieee = at_least(presets.F32_F32_F32, jnp.float32)
    assert ieee(presets.F32_F32_F32)
    assert not ieee(presets.TF32_TF32_F32_X3)
    assert not ieee(presets.BF16_BF16_F32_X6)
    assert not ieee(presets.BF16_BF16_F32_X9)
    split = at_least(presets.BF16_BF16_F32_X3, jnp.float32)
    assert split(presets.BF16_BF16_F32_X6) and split(presets.BF16_BF16_F32_X9)


def test_a_program_naming_a_dot_algorithm_compiles_for_a_gpu():
    """A program whose product names a dot algorithm compiles through Dew's compile point for a GPU on this
    CPU, as a prepare compiles it (`generation.assumed`, a compile-only device): the compile's own checks
    read the algorithm's arithmetic (`report.triton_wrong`, `programs.algorithm_arithmetic`) outside any MLIR
    context of theirs, its precision types' digits read in the attribute's own (row 5473)."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.options import owned_program

    gpu = generation.compile_only_gpus("sm90", 1)[0]
    operand = jax.ShapeDtypeStruct((256, 256), jnp.float32,
                                   sharding=jax.sharding.make_single_device_sharding(gpu))
    split = functools.partial(jnp.dot, precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6)
    with generation.assumed("sm90"):
        owned_program(split).compiled(operand, operand)


def _compiles_on_a_tpu(generation_name: str, preset: jax.lax.DotAlgorithmPreset) -> bool:
    """Whether libtpu compiles a `[256, 256] @ [256, 256]` float32 product in `preset` for a compile-only TPU
    of `generation_name`, as XLA:TPU lowers it: an algorithm it does not run is refused at its compile
    ("UNIMPLEMENTED: Dot algorithm ... is not supported")."""
    from jax.sharding import make_single_device_sharding

    from dew.training.ahead import compile_only_tpus

    (device, *_) = compile_only_tpus(TPU_TOPOLOGIES[generation_name])
    shape = jax.ShapeDtypeStruct((256, 256), jnp.float32, sharding=make_single_device_sharding(device))
    try:
        jax.jit(lambda a, b: jnp.matmul(a, b, precision=preset)).lower(shape, shape).compile()
    except jax.errors.JaxRuntimeError:
        return False
    return True


@pytest.mark.parametrize("target_name", TPU_TOPOLOGIES)
def test_a_tpus_product_precision_is_an_algorithm_xla_tpu_compiles(target_name):
    """On a TPU, a product's dot algorithm chosen for fp32's accuracy (`product_precision`, row 5473) is one
    XLA:TPU compiles, compiled here for that TPU (row 11748: only its name was compared): of three TF32
    passes and six bfloat16 ones, both as exact, BF16_BF16_F32_X6, which XLA:TPU runs as HIGHEST; and asked
    for TF32_TF32_F32_X3 alone, which it refuses, none is taken (row 11738: ranked last, the refused one was
    returned; row 10845: priced at a rate a TPU states none of, at no seconds, it was chosen)."""
    from dew.algebra import program

    tf32, bf16 = jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3, jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6
    with program.passes(target=target_name):
        chosen = product_precision(256, 256, 256, jnp.float32, admits=lambda preset: preset in {tf32, bf16})
        with pytest.raises(ValueError):
            product_precision(256, 256, 256, jnp.float32, admits=lambda preset: preset is tf32)
    assert chosen is bf16 and _compiles_on_a_tpu(target_name, chosen)


@pytest.mark.parametrize("target_name", TPU_TOPOLOGIES)
def test_the_algorithms_xla_tpu_runs_are_those_libtpu_compiles(target_name):
    """The dot algorithms priced as XLA:TPU runs them (`product.TPU_ALGORITHMS`) and those Dew takes none of
    (`product.TPU_UNTAKEN`), apart, are exactly those of a float32 product JAX states
    (`programs.dot_algorithms`) that libtpu compiles for the TPU: the table `product_precision` takes its TPU
    algorithms from is held to the compiler, not to a measurement's copy, and an algorithm a later libtpu
    compiles is named in one or the other."""
    from dew.nn.kernels.templates.product import TPU_ALGORITHMS, TPU_UNTAKEN

    found = programs.dot_algorithms(jnp.dtype(jnp.float32))
    compiled = {preset for preset in found if _compiles_on_a_tpu(target_name, preset)}
    assert TPU_UNTAKEN.isdisjoint(TPU_ALGORITHMS)
    assert compiled == set(TPU_ALGORITHMS) | TPU_UNTAKEN

def cancelled(seed):
    """Terms near a hundred million, a term of unit size, and the first's negation: a sum whose large terms
    cancel exactly, leaving the small one, which float32 rounds away beside the large."""
    rng = np.random.default_rng(seed)
    large = (rng.uniform(1e7, 1e8, SHAPE) * rng.choice([-1.0, 1.0], SHAPE)).astype(np.float32)
    small = rng.standard_normal(SHAPE).astype(np.float32)
    return jnp.asarray(large), jnp.asarray(small), jnp.asarray(-large)


def three_terms(a, b, c):
    """`(a + b) + c`, its first sum rounded before the last term is added."""
    return (a + b) + c


def test_the_accurate_policy_takes_a_compensated_sum_where_every_form_rounds_its_terms_away():
    """`(a + b) + c` of `c = -a` large: every form the e-graph holds (each order of each sum) rounds `b`
    away beside `a`, and the e-graph holds no compensated form (its equality is the reals', in which an
    addition's rounding error is zero); the chooser's error-free derivation does (`error.compensated`), and
    under the accurate policy it is taken, the form as written not as exact as it (check 1)."""
    admits = gate(three_terms, cancelled)
    choice = choose(three_terms, OPERANDS * 3, accurate=True, saturation=algebra.SATURATION, admits=admits)
    assert choice.chosen.compensated
    assert not admits(three_terms, choice.chosen.function)


def test_the_compensated_derivation_retains_both_products_rounding_residuals():
    from dew.algebra.error import Candidate, compensated

    def difference(a, b, c, d):
        first = a * b
        return first - c * d, first

    p, q = np.float32(2 ** -13), np.float32(2 ** -14)
    values = tuple(np.asarray(v, np.float32) for v in (1 + p, 1 - p, 1 + q, 1 - q))
    parms = (jax.ShapeDtypeStruct((), jnp.float32),) * 4
    tree = jax.tree.structure(jax.eval_shape(difference, *parms))
    derived = compensated(Candidate("written", 0.0, difference), parms, tree)
    assert derived is not None
    evaluate = jax.jit(derived.function)
    residual, first = evaluate(*values)
    np.testing.assert_equal(np.asarray(residual), np.float32(q * q - p * p))
    np.testing.assert_equal(np.asarray(first), np.float32(1))
    gradient = jax.jit(jax.grad(lambda *x: evaluate(*x)[0], argnums=(0, 1, 2, 3)))(*values)
    a, b, c, d = values
    np.testing.assert_array_equal(gradient, (b, a, -d, -c))


@pytest.mark.parametrize("boundary", ["plain", "product", "reduction"])
def test_a_compensated_product_reduction_keeps_its_rounding_residual_and_both_gradients(boundary):
    from dew.algebra.error import Candidate, compensated

    multiply = jax.jit(jnp.multiply) if boundary == "product" else jnp.multiply
    reduce_sum = jax.jit(jnp.sum) if boundary == "reduction" else jnp.sum

    def dot_as_sum(x, y):
        return reduce_sum(multiply(x, y))

    def draw(seed):
        bit = 2.0 ** -(13 + seed % 4)
        return np.asarray([1 + bit, -1], np.float32), np.asarray([1 - bit, 1], np.float32)

    operands = (jax.ShapeDtypeStruct((2,), jnp.float32),) * 2
    scalar = jax.ShapeDtypeStruct((), jnp.float32)
    derived = compensated(Candidate("written", 0.0, dot_as_sum), operands, jax.tree.structure(scalar))
    assert derived is not None
    x, y = draw(0)
    exact = np.sum(x.astype(np.float64) * y.astype(np.float64))
    value, gradient = jax.jit(jax.value_and_grad(derived.function, argnums=(0, 1)))(x, y)
    np.testing.assert_equal(np.asarray(value), exact)
    np.testing.assert_array_equal(gradient, (y, x))
    admits = gate(dot_as_sum, draw)
    assert admits(derived.function, dot_as_sum)
    assert not admits(dot_as_sum, derived.function)


def test_the_compensated_sum_and_its_direct_reader_share_one_add_cotangent():
    from dew.algebra.error import Candidate, compensated

    def added(a, b):
        z = a + b
        return jnp.sum(z), z

    a, b = np.float32(1), np.asarray([1, 3], np.float32)
    operands = (jax.ShapeDtypeStruct((), a.dtype), jax.ShapeDtypeStruct(b.shape, b.dtype))
    tree = jax.tree.structure(jax.eval_shape(added, *operands))
    derived = compensated(Candidate("written", 0.0, added), operands, tree)
    assert derived is not None

    def adjoint(a, b):
        _, pull = jax.vjp(derived.function, a, b)
        scale = 2 ** 24
        return pull((jnp.float32(scale), jnp.asarray([-scale, 1 - scale], jnp.float32)))

    da, db = jax.jit(adjoint)(a, b)
    np.testing.assert_equal(np.asarray(da), np.float32(1))
    np.testing.assert_array_equal(db, [0, 1])


def test_a_compensated_float64_product_does_not_transpose_the_split_rescale():
    from dew.algebra.error import Candidate, compensated

    def dot_as_sum(x, y):
        return jnp.sum(x * y)

    with jax.enable_x64():
        scalar = jax.ShapeDtypeStruct((), jnp.float64)
        operands = (jax.ShapeDtypeStruct((1,), jnp.float64),) * 2
        derived = compensated(Candidate("written", 0.0, dot_as_sum), operands, jax.tree.structure(scalar))
        assert derived is not None

        def adjoint(x, y):
            value, pull = jax.vjp(derived.function, x, y)
            return value, pull(jnp.float64(2.0 ** 1023))[0]

        x, y = np.asarray([2.0 ** 1023]), np.asarray([0.25])
        value, dx = jax.jit(adjoint)(x, y)
        np.testing.assert_equal(np.asarray(value), 2.0 ** 1021)
        np.testing.assert_array_equal(dx, [2.0 ** 1021])


def test_a_compensated_float64_product_preserves_the_low_bits_of_a_literal():
    from dew.algebra.error import Candidate, compensated

    def difference(x):
        return jnp.float64(1 + 2 ** -40) * x - x

    with jax.enable_x64():
        operand = jax.ShapeDtypeStruct((), jnp.float64)
        derived = compensated(Candidate("written", 0.0, difference), (operand,), jax.tree.structure(operand))
        assert derived is not None
        np.testing.assert_equal(float(jax.jit(derived.function)(np.float64(1))), 2 ** -40)


def ranged(seed):
    """Operands whose product rounds in range and is brought back by its divisor, `a = c` of `1e-20`, `b`
    of `1e20`: the form as written, `(a b) / c`, is finite, where the regrouped `a (b / c)` passes float32's
    largest."""
    rng = np.random.default_rng(seed)
    small = (rng.uniform(1.0, 2.0, SHAPE) * 1e-20).astype(np.float32)
    large = (rng.uniform(1.0, 2.0, SHAPE) * 1e20).astype(np.float32)
    return jnp.asarray(small), jnp.asarray(large), jnp.asarray(small)


def product_over(a, b, c):
    """`(a b) / c`, the stable set's regrouping's left side."""
    return (a * b) / c


def test_the_accurate_policy_chooses_past_a_proposal_that_leaves_the_floats_range():
    """`(a b) / c` where `a (b / c)` overflows: the regrouped proposal is not as exact as the form as
    written, so it raises no bar under the accurate policy, which chooses a form as exact as the written
    (it raised, every finite form failing against the infinite one)."""
    admits = gate(product_over, ranged)
    choice = choose(product_over, OPERANDS * 3, accurate=True, saturation=algebra.SATURATION, admits=admits)
    assert admits(choice.chosen.function, product_over)
