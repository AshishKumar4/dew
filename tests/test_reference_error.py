"""The float64 accuracy rule (tests/reference_error.py) on comparisons whose answer is known: what it
must refuse, and the rounding it must admit."""

import functools
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from check1_wire import CENSUS
from gate_cases import a_product_draw, cancelling, cancelling_draw, product_draws
from one_draw import assert_as_exact_as_the_reference
from reference_error import (
    FACTOR,
    PARITY,
    GateFailure,
    NarrowTruth,
    SizedTruth,
    _conditioning,
    as_given,
    assert_as_exact,
    assert_within_roundings,
    distance,
    indexed_recording,
    null_rate_bound,
    null_runs,
    seeds_for,
)

from dew.nn.precision import accumulated
from dew.parity import MOST_SEEDS

pytestmark = pytest.mark.usefixtures("unqualified")
"""The gate's own tests: their sites are its subjects, declared at the counts they test it at."""


@pytest.fixture
def switched(monkeypatch):
    """The gate's YNNPACK switch on, whatever the run (a census pass sets `CENSUS`): the switch's own tests
    hold the switch."""
    monkeypatch.delenv(CENSUS, raising=False)



def one_key_draw(seed):
    """bf16 queries [2, 5, 4, 32] over a single key and value of two heads."""
    rng = np.random.default_rng([1698, 1, seed])
    return tuple(jnp.asarray(rng.standard_normal(shape), jnp.bfloat16)
                 for shape in ((2, 5, 4, 32), (2, 1, 2, 32), (2, 1, 2, 32)))


def pulled_by_itself(attention):
    """`attention`'s output and the gradients of its inputs under that output as the cotangent."""
    def run(query, key, value):
        out, pull = jax.vjp(attention, query, key, value)
        return out, *pull(out)
    return run


def xla_attention(query, key, value):
    """jax.nn's attention, its XLA implementation."""
    return jax.nn.dot_product_attention(query, key, value, implementation="xla")


def written_attention(query, key, value):
    """The same attention written out: grouped heads, logits in at least fp32, a softmax there rounded to the
    operands' dtype."""
    group = query.shape[2] // key.shape[2]
    keys, values = jnp.repeat(key, group, axis=2), jnp.repeat(value, group, axis=2)
    wide = jnp.promote_types(query.dtype, jnp.float32)
    logits = jnp.einsum("btnh,bsnh->bnts", query, keys, preferred_element_type=wide)
    weights = jax.nn.softmax(logits / np.sqrt(query.shape[-1]), axis=-1).astype(query.dtype)
    return jnp.einsum("bnts,bsnh->btnh", weights, values)



@pytest.mark.skipif(jax.default_backend() != "cpu", reason="WITHOUT_YNN is XLA:CPU's")
@pytest.mark.usefixtures("switched")
def test_a_check_whose_program_xla_cpu_compiles_only_with_ynnpacks_fusions_runs_both_arms_with_them(
        tmp_path, monkeypatch):
    """XLA:CPU refuses jax.nn's XLA attention's backward over a single key without YNNPACK's fusions, at
    every matmul precision; check 1 decides, once before its draws, that both arms of that site take the
    fusions (`_ynn_decided`), the two still of one kind, names that decision in its stage's line
    (STAGES_LOG) and in the report CI reads (`SWITCHED`), and judges them."""

    from check1_judge import STAGES_LOG, SWITCHED
    from reference_error import without_ynn

    with pytest.raises(jax.errors.JaxRuntimeError):
        without_ynn(pulled_by_itself(xla_attention))(*one_key_draw(0))
    log = tmp_path / "stages.jsonl"
    monkeypatch.setenv(STAGES_LOG, str(log))
    assert_as_exact(pulled_by_itself(xla_attention), pulled_by_itself(written_attention), one_key_draw,
                    "attention over one key", seeds=16)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert lines and all(entry["ynn"] is not None for entry in lines)
    assert [entry["label"] for entry in SWITCHED] == ["attention over one key"]
    SWITCHED.clear()
    # An arm declared to vary run to run takes the site's decision as any arm does, through its declaration.
    from reference_error import run_to_run

    assert_as_exact(run_to_run(pulled_by_itself(xla_attention), "atomic adds"),
                    pulled_by_itself(written_attention), one_key_draw, "attention over one key, declared",
                    seeds=16)
    SWITCHED.clear()
    # A window loop's paired arms run each window's program, decided at their own calls.
    from reference_error import over_windows, windows

    assert_as_exact(over_windows(pulled_by_itself(written_attention)),
                    over_windows(pulled_by_itself(written_attention)), windows(one_key_draw, 3),
                    "attention over one key, windowed", seeds=8)
    SWITCHED.clear()


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="WITHOUT_YNN is XLA:CPU's")
@pytest.mark.usefixtures("switched")
def test_a_process_whose_xla_refuses_the_ynn_options_moves_no_site_onto_the_fusions(monkeypatch):
    """Where XLA:CPU refuses WITHOUT_YNN's options themselves, a site of two Dew paths raises before
    deciding (`_ynn_option_held`), so it moves onto the fusions and passes nowhere."""
    import arm_forms
    import reference_error

    arm_forms._ynn_option_held.cache_clear()
    monkeypatch.setattr(arm_forms, "WITHOUT_YNN", {"xla_cpu_no_such_option": "none"})
    try:
        with pytest.raises(RuntimeError):
            assert_as_exact(pulled_by_itself(xla_attention), pulled_by_itself(written_attention),
                            one_key_draw, "attention over one key, its options refused", seeds=16)
        assert not reference_error.SWITCHED
    finally:
        arm_forms._ynn_option_held.cache_clear()



def noised_draw(seed):
    """A draw of standard normal values beside three noises of 1e-7 of them, which arms add at chosen scales
    (the further references' and the library arm's sites)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(4096), *(1e-7 * rng.standard_normal(4096) for _ in range(3))


def test_check_1_sizes_a_cancelling_row_by_its_terms_and_admits_nothing_else():
    """Term sizing (`assert_as_exact`'s `terms`): a row whose truth cancels exactly, Dew's an
    ulp or so off its zero where the reference's sum cancels to it, is judged at its terms' size by the
    row rule and admitted, by default too, its truth holding a row of float64 zero (`_cancelling_terms`,
    ledger 2851), where without terms (False) it fails as a row of float64 zero against the reference's
    exact zero; and nothing else is: a dropped term in that row is refused, a residue on rows whose terms
    are zero too (no size) is refused as a row of float64 zero, and a truth with no terms (run as given)
    is refused at the site."""
    reference = cancelling(split=False)
    assert_as_exact(cancelling(split=True), reference, cancelling_draw, "a cancelling dot", seeds=16,
                    terms=True)
    assert_as_exact(cancelling(split=True), reference, cancelling_draw, "by default", seeds=16)
    with pytest.raises(GateFailure):
        assert_as_exact(cancelling(split=True), reference, cancelling_draw, "untermed", seeds=16,
                        terms=False)
    with pytest.raises(GateFailure):
        assert_as_exact(cancelling(split=True, leak=True), reference, cancelling_draw, "a leaked term",
                        seeds=16, terms=True)
    with pytest.raises(GateFailure):
        assert_as_exact(cancelling(split=True, residue=1e-20), reference, cancelling_draw,
                        "a residue on rows of no terms", seeds=16, terms=True)
    with pytest.raises(ValueError):
        assert_as_exact(cancelling(split=True), reference, cancelling_draw, "untraceable", seeds=16,
                        terms=True, truth_fn=as_given(lambda x, w: {"rows": np.zeros((64, 4))}))



MIX = np.random.default_rng(2442).standard_normal((4, 4)).astype(np.float32)
"""A fixed [4, 4] product past `cancelling`'s rows (`mixed`)."""


def mixed(arm):
    """`arm`'s rows through MIX: a row that cancels before that product sums zero terms into it, in
    float64, however far each arm is off its zero."""
    def run(x, w):
        return {"rows": arm(x, w)["rows"] @ jnp.asarray(MIX)}
    return run


def mixed_terms(x, w):
    """`mixed`'s terms carried through its cancellation (`float64_terms`' sizes): each dot's entry the
    root sum of squares of its products, the cancelling rows' two sums both, then MIX's products of
    those sizes."""
    sizes = np.sqrt(np.square(np.asarray(x)) @ np.square(np.asarray(w)))
    sizes[:8] *= np.sqrt(2.0)
    return {"rows": np.sqrt(np.square(sizes) @ np.square(MIX.astype(np.float64)))}



def test_a_row_both_arms_hold_exactly_is_not_carried_and_the_site_judges_as_before():
    """A row of float64 zero both arms hold exactly is no evidence (`_paired`): it is not carried in a
    seed's zero rows, which a window's gradient fills with every row it never touches (ledger 2469), and
    a site of such rows passes as it did."""
    from reference_error import _drawn

    def zeroed_draw(seed):
        x, w = a_product_draw(seed)
        return x.at[:4].set(0.0), w

    [draws] = _drawn(jnp.matmul, jnp.matmul, zeroed_draw, range(2), repeats=True)
    for rows, mine, theirs in (seed[0] for seed in draws.zero_rows):
        assert not np.any((mine == 0) & (theirs == 0)) and not np.isin(np.arange(4), rows).any()
    assert_as_exact(jnp.matmul, jnp.matmul, zeroed_draw, "rows held exactly", seeds=8)


def test_check_1_reads_a_discrete_leaf_in_its_own_representation():
    """A discrete leaf's errors are taken before the gate's float64 (row 13543): an int64 count of 2^53 the
    truth and the reference hold, which Dew's arm holds as 2^53 + 1 (float64 rounds both to 2^53), fails
    Dew's arm, where its own exact value passes; and the exact difference reaches the evidence, two leaves
    one apart holding a squared error of one."""
    from dew.parity_rows import _error_rows

    big = np.int64(2**53)
    [(log_mse, *_)] = _error_rows([np.asarray([big + 1])], [np.asarray([big])], xp=np)
    assert log_mse == 0.0
    # The extremes apart by the whole range, never wrapped to a one-count error; signed against unsigned
    # refused.
    least, most = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    [(log_mse, *_)] = _error_rows([np.asarray([most])], [np.asarray([least])], xp=np)
    assert np.isclose(log_mse, 2 * np.log(2.0**64))
    with pytest.raises(ValueError):
        _error_rows([np.asarray([1], np.uint64)], [np.asarray([1], np.int64)], xp=np)
    # A boolean leaf against signed or unsigned 0/1 counts compares exactly.
    for counts in (np.asarray([0, 1], np.int64), np.asarray([0, 1], np.uint8)):
        [(log_mse, *_)] = _error_rows([np.asarray([False, True])], [counts], xp=np)
        assert log_mse == -np.inf, counts.dtype
    # Each example's evidence reads the same residual as the pooled (train 1349's review F6): one count apart
    # past 2^53 is one, not the float64 zero.
    from dew.parity import LOG_ZERO, example_mse, example_worst

    held, true = np.asarray([[big + 1, big]]), np.asarray([[big, big]])
    np.testing.assert_array_equal(example_mse(held, true), [0.5])
    assert example_worst(held, true)[0] > LOG_ZERO

    def counted(value):
        return as_given(lambda seed: {"count": np.asarray([value], np.int64)})

    def draw(seed):
        return (np.float32(seed),)

    assert_as_exact(counted(big), counted(big), draw, "an exact count", seeds=8, truth_fn=counted(big))
    with pytest.raises(GateFailure):
        assert_as_exact(counted(big + 1), counted(big), draw, "a count one off", seeds=8,
                        truth_fn=counted(big))


def test_check_1_refuses_a_draw_its_seed_does_not_fix_and_an_arm_of_more_than_its_inputs():
    """Planted controls (ledger 2641): a draw from a generator its seed does not fix, and an arm drawing a
    noise of its own, each compare draws no seed pairs, and check 1 refuses both before judging them
    (`UnpairedDraw`); a planted non-finite entry in Dew's arm fails it."""
    from reference_error import UnpairedDraw

    unseeded = np.random.default_rng()

    def unfixed_draw(seed):
        x, w = a_product_draw(seed)
        return x + jnp.asarray(unseeded.standard_normal(x.shape) * 1e-3, jnp.float32), w

    with pytest.raises(UnpairedDraw):
        assert_as_exact(jnp.matmul, jnp.matmul, unfixed_draw, "a draw its seed does not fix", seeds=16)
    noise = iter(range(10**6))

    def noisy(x, w):
        return x @ w + 1e-6 * jax.random.normal(jax.random.key(next(noise)), (16, 8))

    with pytest.raises(UnpairedDraw):
        assert_as_exact(as_given(noisy), jnp.matmul, a_product_draw, "an arm of its own noise", seeds=16)

    def planted(x, w):
        return (x @ w).at[3, 5].set(jnp.nan)

    with pytest.raises(GateFailure):
        assert_as_exact(planted, jnp.matmul, a_product_draw, "a planted non-finite entry", seeds=16)

    from reference_error import assert_rows_near

    x, w = a_product_draw(0)
    finite, corrupted = x @ w, planted(x, w)
    for candidate, recorded in ((corrupted, finite), (finite, corrupted)):
        with pytest.raises(AssertionError):
            assert_rows_near(candidate, recorded, "a nonfinite later row", scaled=0.0)
    with pytest.raises(AssertionError):
        assert_rows_near(finite[:0], finite[:0], "no response rows", scaled=0.0)



def test_check_1_refuses_a_draw_and_an_arm_that_turn_stateful_after_their_first_block():
    """Planted controls of a later block (ledger 2641): a draw fixed by its seed in a site's first block that
    reads a state its calls leave from then on, and an arm of no noise on its first block that adds one
    after, are refused at the next block's first draw (`UnpairedDraw`), as every block checks its first
    draw and its arms on it; the first block alone passes."""
    from reference_error import UnpairedDraw

    asked = []

    def later_stateful(seed):
        x, w = a_product_draw(seed)
        asked.append(seed)
        return (x if seed == asked[0] else x + 1e-3 * len(asked)), w

    with pytest.raises(UnpairedDraw):
        null_runs(jnp.matmul, later_stateful, "a draw stateful after its first block", seeds=8, runs=2)
    calls = []

    def noisy_later(x, w):
        calls.append(len(calls))
        return x @ w + (0 if len(calls) <= 2 else 1e-6 * len(calls))

    # Its truth a pure product of its own, so the arm's first two calls are its first block's evaluation and
    # that check's replay: the first block passes, and the second's replay refuses it.
    [(verdict, _, _)] = null_runs(as_given(noisy_later), a_product_draw, "an arm pure on its first block",
                                  seeds=8, runs=1, truth_fn=jnp.matmul)
    assert verdict == "pass" and len(calls) > 2
    calls.clear()
    with pytest.raises(UnpairedDraw):
        null_runs(as_given(noisy_later), a_product_draw, "an arm of noise after its first block", seeds=8,
                  runs=2, truth_fn=jnp.matmul)


def test_check_1_sizes_rows_by_their_terms_beside_an_output_held_as_none():
    """Term sizing reads a truth's terms by the truth's own structure (`_term_leaves`): an output held as
    None (a gradient of an input given as None, as `with_gradients` returns one) takes no leaf of the
    terms, so the leaves after it are sized by their own, not their neighbour's."""
    def holding_none(arm):
        def run(x, w):
            return {"before": arm(x, w)["rows"], "none": None, "after": arm(x, w)["rows"][:, :2]}
        return run

    assert_as_exact(holding_none(cancelling(split=True)), holding_none(cancelling(split=False)),
                    cancelling_draw, "terms beside a None", seeds=16, terms=True)


def test_check_1_sizes_a_row_that_cancels_behind_its_final_sum_by_the_sites_own_terms():
    """A site's own terms program (`assert_as_exact`'s `terms`): the traced terms are a leaf's final
    sums' alone, so rows that cancel before a further product (`mixed`, as an attention query that keeps
    one key cancels its logit gradient before dQ sums it) have none and fail as rows of float64 zero; the
    site's own terms, carried through the cancellation, size them, given as a program of their own or by the
    truth, which reads what they take beside itself (`SizedTruth`), and nothing else is admitted: a dropped
    term there is refused, a residue on rows whose terms are zero too is refused, and terms of another tree,
    or of another shape of as many entries, are refused at the site."""
    reference = mixed(cancelling(split=False))
    with pytest.raises(GateFailure):
        assert_as_exact(mixed(cancelling(split=True)), reference, cancelling_draw, "traced terms", seeds=16,
                        terms=True)

    def by_themselves(terms):
        return {"terms": terms}

    def beside_the_truth(terms):
        return {"truth_fn": SizedTruth(lambda x, w: (reference(x, w), x),
                                       lambda walked, beside, x, w: terms(beside, w))}

    for given in (by_themselves, beside_the_truth):
        site = functools.partial(assert_as_exact, reference_fn=reference, draw=cancelling_draw, seeds=16)
        site(mixed(cancelling(split=True)), label="the site's terms", **given(mixed_terms))
        for fault in ({"leak": True}, {"residue": 1e-20}):
            with pytest.raises(GateFailure):
                site(mixed(cancelling(split=True, **fault)), label=f"{fault}", **given(mixed_terms))
        for other in (lambda x, w: mixed_terms(x, w)["rows"],
                      lambda x, w: {"rows": mixed_terms(x, w)["rows"].T}):
            with pytest.raises(ValueError):
                site(mixed(cancelling(split=True)), label="another tree or shape", **given(other))


def test_a_truth_that_sizes_its_own_rows_is_held_to_float64_by_the_program_they_come_of():
    """A `SizedTruth` whose program computes in float32 behind a float64 answer is refused at the site's first
    draw, as any truth is (`_of_float64`): the program held is the one its values and terms are walked of."""
    reference = mixed(cancelling(split=False))

    def narrowed(x, w):
        rows = reference(x.astype(jnp.float32), w.astype(jnp.float32))["rows"]
        return {"rows": rows.astype(jnp.float64)}, x

    with pytest.raises(NarrowTruth):
        assert_as_exact(mixed(cancelling(split=True)), reference, cancelling_draw, "a narrowed truth",
                        seeds=16,
                        truth_fn=SizedTruth(narrowed, lambda walked, beside, x, w: mixed_terms(beside, w)))


long_dot_draw = product_draws(1698, 4096)
"""A [16, 4096] by [4096, 8] fp32 dot's operands: sums long enough that fp32's own rounding of them is
several times the half ulp of a float64 sum rounded once."""


def dews_product(x, w):
    """Dew's product (`accumulated`): in the suite's wide CPU arithmetic, float64 sums rounded once."""
    return accumulated(jnp.matmul, x, w)


def summed_wide(x, w):
    """Dew's product stating a precision of its own inside its arm, so it keeps the float64 sums."""
    with jax.default_matmul_precision("highest"):
        return dews_product(x, w)


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="the suite's wide arithmetic is a CPU's")
def test_check_1_runs_each_arm_as_its_users_sum_their_products():
    """On the CPU lane check 1 runs each arm with fp32 products summed in fp32 (`summed_as_run`), the
    truth outside that: Dew's product, which sums in float64 only under the suite's wide arithmetic and
    as XLA's own float32 dot as its users run it (`accumulated`, row 5448), is judged as they run it, so it is
    on par with XLA's plain fp32 dot but not with the same product kept to its float64 sums; and against
    that product the plain dot fails too, so the truth is still float64's."""
    assert_as_exact(dews_product, jnp.matmul, long_dot_draw, "as its users sum", seeds=16)
    for arm, label in ((dews_product, "as run against summed wide"), (jnp.matmul, "summed wide")):
        with pytest.raises(GateFailure):
            assert_as_exact(arm, summed_wide, long_dot_draw, label, seeds=16)


def test_further_references_judge_one_dew_arm_each_by_its_own_check_once_a_draw():
    """`also`: one Dew arm against several references on the same draws, each judged by its own check 1
    under its own label, on the same draws for them all. A Dew arm on par with one
    reference and three times another's error fails against that one alone; a site with every
    reference on par passes; beside a plain Dew arm, a further reference of another kind than the
    reference's is refused."""
    from test_gate_arms import noised as arm, noiseless as truth

    draw = noised_draw
    assert_as_exact(arm(1.0, "mine"), arm(1.0, "theirs"), draw, "two references", seeds=16, truth_fn=truth,
                    also={"another": arm(1.0, "other")})
    with pytest.raises(GateFailure) as failed:
        assert_as_exact(arm(3.0, "mine"), arm(3.0, "theirs"), draw, "one far", seeds=16, truth_fn=truth,
                        also={"another": arm(1.0, "other")})
    assert {finding.leaf for finding in failed.value.findings} == {"one far, against another['value']"}
    def plain(x, *_):
        return {"value": x}

    with pytest.raises(ValueError):
        assert_as_exact(plain, plain, draw, "two kinds", seeds=16, truth_fn=truth,
                        also={"given": arm(1.0, "other")})



@pytest.mark.usefixtures("switched")
def test_an_arm_of_dew_programs_compiles_them_as_the_gate_compiles_its_other_arm(monkeypatch):
    """Beside another Dew arm, an arm of Dew's own programs (`dew_programs`) runs with Dew's compile
    seam holding the gate's switch open (`switched_off`, `compiled_with`), so a program it compiles
    through the seam (`dew.nn.kernels.options.program`) carries its options, and beside an arm `as_given`
    it runs as it is; the seam adds nothing once the arm returns, and a run's own XLA flag for an option
    wins."""
    from arm_forms import _arms, switched_off
    from reference_error import as_given, dew_programs

    from dew.nn.kernels import options

    seen = []

    @dew_programs
    def programs(x):
        seen.append(options.compiler_options())
        return options.program(lambda x: x * 2)(x)

    def written(x):
        return x + x

    mine, _ = _arms(programs, written)
    np.testing.assert_array_equal(mine(np.ones(3, np.float32)), 2 * np.ones(3, np.float32))
    # The switch's options, as the gate's other arm takes them (`switched_off`): `import dew`'s policy
    # setting of YNNPACK's routes in XLA_FLAGS is no flag of the run's own (`dew._devices.run_flag`), so
    # the seam keeps the switch's YNNPACK off whole, as the other arm's compile does.
    from dew._devices import run_flag

    expected = switched_off() if jax.default_backend() == "cpu" else {}
    assert seen == [expected] and options.compiler_options() == {}
    if expected and run_flag("xla_cpu_experimental_ynn_fusion_type") is None:
        assert expected["xla_cpu_experimental_ynn_fusion_type"] == "", expected
    mine, _ = _arms(programs, as_given(lambda x: np.asarray(x) * 2))
    mine(np.ones(3, np.float32))
    assert seen[-1] == {}
    # A run naming no flag for the option takes the seam's, as one holding the setting `import dew` appended
    # does (`APPLIED`, beside the flags it wrote, `POLICY_FLAGS`); one naming its own keeps it, Dew's own
    # value among them.
    from dew._devices import APPLIED, POLICY_FLAGS

    monkeypatch.setenv("XLA_FLAGS", "")
    monkeypatch.delenv(APPLIED, raising=False)
    monkeypatch.delenv(POLICY_FLAGS, raising=False)
    with options.compiled_with({"xla_cpu_experimental_ynn_fusion_type": ""}):
        assert options.compiler_options() == {"xla_cpu_experimental_ynn_fusion_type": ""}
        monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_experimental_ynn_fusion_type=-individual_dot")
        assert options.compiler_options() == {}
        monkeypatch.setenv(APPLIED, "xla_allow_excess_precision xla_cpu_experimental_ynn_fusion_type")
        monkeypatch.setenv(POLICY_FLAGS, "--xla_cpu_experimental_ynn_fusion_type=-individual_dot")
        assert options.compiler_options() == {"xla_cpu_experimental_ynn_fusion_type": ""}
        monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_experimental_ynn_fusion_type=dot")
        assert options.compiler_options() == {}
    assert options.compiler_options() == {}



"""Draws of 4,096 recorded-site normals each, their deciles' counts pooled."""



def test_a_small_row_beside_large_ones_is_held_to_its_own_size():
    """Dew doubles a row of 5s beside rows of 1e8 that the reference rounds by 8. Every
    tensor-wide distance passes it: its RMS error, 3.5, sits under twice the reference's, 5.7.
    Held to its own size, the row is 100% wrong against the reference's 8e-8."""
    truth = np.array([[1e8, 1e8], [5.0, 5.0]])
    reference = np.array([[1e8 + 8, 1e8 + 8], [5.0, 5.0]])
    dew = np.array([[1e8, 1e8], [10.0, 10.0]])
    assert distance(dew, truth) <= FACTOR * distance(reference, truth)
    with pytest.raises(AssertionError):
        assert_as_exact_as_the_reference(dew, reference, truth, "small row")


"""Draws of a three-value vector: one draw in them erring eight units of float32 on every value moves the
pooled RMS ratio by sqrt(575 / 512) alone, where its row is eight times the reference's worst."""



def _draw(seed):
    """A product's operands, fresh for each seed and the same on every run."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(64, 256)).astype(np.float32), rng.normal(size=(256, 32)).astype(np.float32)


@jax.jit
def _product(x, w):
    return {"y": jnp.dot(x, w, precision="highest")}


@jax.jit
def _reordered(x, w):
    """The same sum in another order: its terms reversed, so it rounds at other partial sums."""
    return {"y": jnp.dot(x[:, ::-1], w[::-1], precision="highest")}


@jax.jit
def _lost_term(x, w):
    return {"y": jnp.dot(x[:, :-1], w[:-1], precision="highest")}



def test_check_one_holds_a_row_of_float64_zero_to_the_references_own():
    """A row the float64 truth holds at exactly zero, the reference too, is no further from zero in Dew
    than ROW_FACTOR times the reference on that row: a corruption too small to move the pooled error
    still fails there."""
    def zero_row(offset):
        return jax.jit(lambda x, w: {"y": jnp.concatenate(
            [jnp.dot(x, w, precision="highest"), jnp.full((1, w.shape[1]), offset, jnp.float32)])})

    with pytest.raises(AssertionError) as raised:
        assert_as_exact(zero_row(1e-12), zero_row(0.0), _draw, "zero row", seeds=8)
    assert raised.type is GateFailure


def _tiny_row(dew_ulps):
    """A product's rows and one row of inputs scaled by 2^-60, about 1e-18 of the product: exact in float32
    and float64 alike, so the reference holds it exactly and float64 to its own precision. Dew moves it
    by `dew_ulps` float32 units relative."""
    unit = float(np.finfo(np.float32).eps)

    def run(ulps):
        def product(x, w):
            y = jnp.dot(x, w, precision="highest")
            tiny = x[:1, :w.shape[1]] * 2.0 ** -60
            if ulps:
                # One rounding of the exact product, in either arm's dtype (1 + ulps units is exact in both).
                tiny = tiny * jnp.asarray(1 + ulps * unit, tiny.dtype)
            return {"y": jnp.concatenate([y, tiny])}
        return product

    return jax.jit(run(dew_ulps)), jax.jit(run(0))


def test_a_small_row_the_reference_measures_is_judged_at_its_own_size():
    """A row 1e-18 of its leaf, which float64 holds to its own precision, lies below RESOLUTION of the
    leaf; the reference carries it exactly, so it is no row of float64 zero: Dew four float32 units off
    there is ordinary rounding judged at the row's own size, as at every row, and passes; four thousand
    units off fails the worst-row rule. The row is held against the reference's worst row over the leaf,
    not its own error on the row, which is exact: the zero rows' rule failed Dew at four units, the
    worst-row rule admits Dew's row up to ROW_FACTOR times the leaf's worst."""
    dew, reference = _tiny_row(4)
    assert_as_exact(dew, reference, _draw, "tiny row", seeds=8)
    further, reference = _tiny_row(4000)
    with pytest.raises(AssertionError) as raised:
        assert_as_exact(further, reference, _draw, "tiny row", seeds=8)
    assert raised.type is GateFailure



def test_null_runs_judge_the_reference_against_itself_on_draws_no_other_run_takes():
    """Each null run is check 1 on the reference against itself, its two sides on disjoint draws and
    every run on draws of its own; an equally exact pair passes, and the red rate's bound is the
    one-sided Clopper-Pearson one, not one over the runs."""
    taken = []

    def draw(seed):
        taken.append(seed)
        return _draw(seed)

    verdicts = null_runs(_product, draw, "null", seeds=8, runs=3)
    assert [verdict for verdict, _, _ in verdicts] == ["pass"] * 3

    # Draws of one truth (an orbit's) pair their rows of float64 zero: Dew's residue on a row the
    # reference holds at zero is no pass for drawing the reference elsewhere.
    def one_truth(seed):
        return np.ones(4, np.float32), np.float32(seed % 2)

    def exact(x, s):
        return {"y": jnp.stack([x * (1 + 1e-7), 0 * x])}

    def residue(x, s):
        return {"y": jnp.stack([x * (1 + 1e-7), 1e-12 * s * x])}

    def truth(x, s):
        return {"y": jnp.stack([x, 0 * x])}

    with pytest.raises(AssertionError):
        assert_as_exact(residue, exact, one_truth, "orbit", seeds=8, truth_fn=truth)
    [(verdict, _, _)] = null_runs(exact, one_truth, "orbit", seeds=8, runs=1, truth_fn=truth, dew_fn=residue)
    assert verdict == "over"
    # Each run draws its first seed again, the check that its seed fixes it (`_of_its_seed`); its draws are
    # otherwise its own.
    drawn = [seed for at, seed in enumerate(taken) if not at or taken[at - 1] != seed]
    assert len(drawn) == len(set(drawn)) and len(taken) - len(drawn) == 3
    assert null_rate_bound(0, 1400) == pytest.approx(1 - 0.001 ** (1 / 1400), rel=1e-9)
    assert null_rate_bound(0, 200) > 0.03
    assert null_rate_bound(3, 3) == 1.0



def test_a_row_of_float64_zero_is_judged_over_the_runs_seeds():
    """A row of float64 zero is held to the reference's residue on it pooled over the run's seeds
    (`pooled_zero_rows`): one seed's residue far past the reference's own, where the other seeds' are
    alike, passes; Dew ten times the reference's residue on every seed fails, and so does a residue
    where the reference holds the row at exactly zero on every seed."""
    from reference_error import ROW_FACTOR

    from dew.parity import pooled_zero_rows

    rows = np.asarray([3, 7])

    def seed(mine, theirs):
        return rows, np.asarray(mine, np.float64), np.asarray(theirs, np.float64)

    alike = [seed([1.0, 2.0], [1.0, 2.0]) for _ in range(7)]
    assert pooled_zero_rows([*alike, seed([1.0, 2.0 * ROW_FACTOR * 1.5], [1.0, 2.0])]) == []
    tenfold = [seed([10.0, 2.0], [1.0, 2.0]) for _ in range(8)]
    assert [row for row, _, _ in pooled_zero_rows(tenfold)] == [3]
    exact = [seed([0.0, 1e-30], [0.0, 0.0]) for _ in range(8)]
    assert [row for row, _, _ in pooled_zero_rows(exact)] == [7]
    # A row zero on some seeds alone pools over those.
    assert pooled_zero_rows([seed([1.0, 1.0], [1.0, 1.0]), (np.asarray([3]), np.asarray([5.0]),
                                                             np.asarray([1.0]))]) == []



def rounding_apart(seed):
    """A draw whose two arms round apart, as two programs under fp32 sums do (ledger 2469): a value, its
    scale (lognormal, sigma 3, as a draw's conditioning sets it) and each arm's own rounding's size on it
    (lognormal, sigma 0.2, each arm's own, so the draws' log RMS ratios spread about 0.28)."""
    rng = np.random.default_rng([2469, seed])
    return (rng.standard_normal(64).astype(np.float32), np.float32(np.exp(rng.normal(0, 3.0))),
            np.exp(rng.normal(0, 0.2, 2)).astype(np.float32))


def rounded_apart(arm: int, factor: float = 1.0, *, every: int = 1):
    """`rounding_apart`'s arm `arm`: its value plus its own rounding, the draw's scale times its size times a
    fixed pattern of its own; Dew's `factor` times further on every `every`th draw's value (by its first
    element's bits)."""
    @as_given
    def run(x, scale, sizes):
        pattern = np.random.default_rng([arm, int(np.asarray(x).view(np.uint32)[0])]).standard_normal(x.shape)
        hit = int(np.asarray(x).view(np.uint32)[0]) % every == 0
        return np.asarray(x, np.float64) + scale * sizes[arm] * 1e-7 * pattern * (factor if hit else 1.0)
    return run


@as_given
def exact_value(x, scale, sizes):
    return np.asarray(x, np.float64)


def test_arms_rounding_apart_are_judged_by_the_typical_draw_and_a_fault_on_it_or_on_a_minority_is_refused():
    """Where two arms round apart (each draw's error the draw's scale, heavy-tailed, times each arm's own
    rounding), the pooled ratio does not resolve within MOST_SEEDS, and a final verdict it leaves
    inconclusive asks the draws' paired ratios (`_typical_status`, ledger 2469): an equally exact pair,
    its log ratios spread within QUALIFYING_SPREAD, passes at the count it sizes; a Dew twice off on every
    draw is refused by its typical draw; one ten times off on a tenth of its draws, which the typical
    draw's ratio leaves under PARITY, is refused by the spread its fault adds."""
    from dew.parity import _interval, _resolves, _status, _typical_status, _Undecided, log_errors

    reference = rounded_apart(1)
    seeds = seeds_for(reference, rounding_apart, "rounding apart", truth_fn=exact_value,
                      dew_fn=rounded_apart(0))
    # The pooled ratio does not resolve even at MOST_SEEDS: its sums are ruled by their largest draws.
    def squared(arm, seed):
        x, scale, sizes = rounding_apart(seed)
        return float(np.mean((arm(x, scale, sizes) - exact_value(x, scale, sizes)) ** 2))

    most = [[squared(arm, seed) for seed in range(MOST_SEEDS)] for arm in (rounded_apart(0), reference)]
    low, high = _interval(*(log_errors(errors) for errors in most))
    assert high > PARITY * low and seeds <= MOST_SEEDS
    assert_as_exact(rounded_apart(0), reference, rounding_apart, "rounding apart", seeds=seeds,
                    truth_fn=exact_value)
    with pytest.raises(GateFailure):
        assert_as_exact(rounded_apart(0, 2.0), reference, rounding_apart, "twice off", seeds=seeds,
                        truth_fn=exact_value)
    with pytest.raises(GateFailure):
        assert_as_exact(rounded_apart(0, 10.0, every=10), reference, rounding_apart, "a tenth ten times off",
                        seeds=seeds, truth_fn=exact_value)
    # Dew a hundred times the reference's squared error on 13 of 256 draws, equal on the rest: the pooled
    # ratio 2.46, unresolved, the typical draw's ratio under PARITY; the spread of its log ratios refuses it.
    mine, theirs = np.log(np.where(np.arange(256) < 13, 100.0, 1.0)), np.zeros(256)
    assert not _resolves(*_interval(mine, theirs))
    status, *typical, _, undecided = _typical_status(mine, theirs)
    assert status == "inconclusive" and _status(*typical) == "pass" and undecided is _Undecided.SPREAD



def stacked_examples(seed):
    """A draw of 16 examples whose two arms round apart, each example its own heavy-tailed scale (lognormal,
    sigma 3, shared by the arms) and each arm's own rounding's size on it (lognormal, sigma 0.4 on its log
    RMS error): the draw's RMS error is ruled by its worst example (ledger 2469)."""
    rng = np.random.default_rng([2469, 16, seed])
    return (rng.standard_normal((16, 32)).astype(np.float32),
            np.exp(rng.normal(0, 3.0, 16)).astype(np.float32),
            np.exp(rng.normal(0, 0.4, (2, 16))).astype(np.float32))


def stacked_arm(arm: int, factor: float = 1.0, every: int = 0):
    """`stacked_examples`' arm `arm`: each example's value plus its own rounding, the example's scale times
    its size times a fixed pattern of its own; Dew's `factor` times further on every `every`th example."""
    @as_given
    def run(x, scale, sizes):
        rng = np.random.default_rng([arm, int(np.asarray(x).view(np.uint32)[0, 0])])
        noise = rng.standard_normal(x.shape) * (scale * sizes[arm] * 1e-7)[:, None]
        if every:
            noise[::every] *= factor
        return {"rows": np.asarray(x, np.float64) + noise}
    return run


@as_given
def exact_rows(x, scale, sizes):
    return {"rows": np.asarray(x, np.float64)}


def test_a_site_that_stacks_examples_is_judged_by_its_examples_paired_ratios_and_refuses_a_fault_on_some():
    """At a site whose leaves stack independent examples (`assert_as_exact`'s `examples`), a leaf the pooled
    ratio cannot size, its draws ruled by their worst example, is judged by its examples' paired ratios
    (ledger 2469): an equally exact pair passes at the count it sizes; Dew three times off on a fifth of
    each draw's examples, which their draws' medians barely see, is refused by their tail about those
    medians."""
    from reference_error import _interval

    from dew.parity import log_errors

    reference = stacked_arm(1)
    seeds = seeds_for(reference, stacked_examples, "stacked", truth_fn=exact_rows, dew_fn=stacked_arm(0),
                      examples=True)
    # The pooled ratio does not resolve at that count: its draws are ruled by their worst examples.
    def squared(arm, seed):
        x, scale, sizes = stacked_examples(seed)
        return float(np.mean((arm(x, scale, sizes)["rows"] - np.asarray(x, np.float64)) ** 2))

    pooled = [[squared(arm, seed) for seed in range(seeds)] for arm in (stacked_arm(0), reference)]
    low, high = _interval(*(log_errors(errors) for errors in pooled))
    assert high > PARITY * low and seeds <= MOST_SEEDS
    assert_as_exact(stacked_arm(0), reference, stacked_examples, "stacked", seeds=seeds, truth_fn=exact_rows,
                    examples=True)
    with pytest.raises(GateFailure):
        assert_as_exact(stacked_arm(0, 3.0, every=5), reference, stacked_examples, "a fifth three times off",
                        seeds=seeds, truth_fn=exact_rows, examples=True)


def test_a_recorded_site_that_stacks_examples_is_judged_by_its_recorded_examples():
    """A site whose leaves stack examples, recorded as the reference's evidence alone (`record_case`'s
    summary), keeps each example's evidence, so check 1 over the recording judges Dew by its examples as
    it does live: an equally exact pair passes, and Dew three times off on a fifth of each draw's examples
    is refused."""
    from tool_support import load

    recorder = load("recorded_references")

    def draw(seed):
        return dict(zip(("x", "scale", "sizes"), stacked_examples(seed), strict=True))

    def evaluate(inputs):
        return stacked_arm(1)(**inputs), exact_rows(**inputs)

    recorded = recorder.record_case("stacked", draw, evaluate, summary=True, examples=True,
                                    dew=lambda inputs: stacked_arm(0)(**inputs))
    seeds = int(recorded["stacked.seeds"])
    drawn, reference, truth = indexed_recording(
        dict(recorded), "stacked", seeds, inputs_of=draw,
        truth_fn=lambda inputs: {"rows": jnp.asarray(inputs["x"], jnp.float64)})

    def dew(factor):
        return as_given(lambda index, inputs: stacked_arm(0, factor, every=5)(**inputs))

    assert_as_exact(dew(1.0), reference, drawn, "recorded stacked", seeds=seeds, truth_fn=truth,
                    examples=True)
    with pytest.raises(GateFailure):
        assert_as_exact(dew(3.0), reference, drawn, "recorded, a fifth three times off", seeds=seeds,
                        truth_fn=truth, examples=True)


def lopsided_examples(seed):
    """A draw of 8 examples of 32 values: the first a thousandth the size of its rounding (a row that
    cancels), the last float64 zero, which holds no sized row; seed 3's every example float64 zero (a draw
    whose leaf takes no gradient)."""
    x = np.random.default_rng([19642, seed]).standard_normal((8, 32))
    x[0] *= 1e-3
    x[-1] = 0.0
    if seed == 3:
        x[:] = 0.0
    return (x.astype(np.float32),)


def lopsided_arm(arm: int):
    """`lopsided_examples`' arm `arm`: each value plus a rounding of one scale, Dew's five times larger on the
    cancelling example, the reference's on the next, both exact on a zero one; and two empty leaves, a
    one-tap conv's cache `[B, 0, C]` and a filter that keeps no example `[0, C]`, which hold no row."""
    @as_given
    def run(x):
        rng = np.random.default_rng([arm, int(np.asarray(x).view(np.uint32)[1, 0])])
        noise = rng.standard_normal(x.shape) * 1e-7
        noise[0] *= (5.0, 1.0)[arm]
        noise[1] *= (1.0, 5.0)[arm]
        noise[~np.asarray(x).any(axis=1)] = 0.0
        return {"rows": np.asarray(x, np.float64) + noise, "cache": np.zeros((len(x), 0, 4)),
                "kept": np.zeros((0, 4))}
    return run


@as_given
def lopsided_truth(x):
    return {"rows": np.asarray(x, np.float64), "cache": np.zeros((len(x), 0, 4)), "kept": np.zeros((0, 4))}


@pytest.mark.parametrize("recorded", [False, True], ids=["live", "recorded"])
def test_an_example_of_no_sized_row_leaves_its_leafs_other_examples_to_their_paired_rows(recorded):
    """At a site that stacks examples, an example of float64 zero holds no worst row, nor a draw's every
    example of float64 zero, nor an empty leaf's (row 19655), live or recorded (`record_case`'s summary), and
    its leaf's other examples are judged pair by pair as ever (row 19642): Dew five times off on a
    cancelling example and the reference five times off on another pass, where the maximum of every
    example's worst row against the reference's, which the zero example once took the whole leaf to,
    refused them, five against four."""
    dew, reference, drawn, truth = lopsided_arm(0), lopsided_arm(1), lopsided_examples, lopsided_truth
    seeds = 8
    if recorded:
        from tool_support import load

        def draw(seed):
            return {"x": lopsided_examples(seed)[0]}

        recording = load("recorded_references").record_case(
            "lopsided", draw, lambda inputs: (lopsided_arm(1)(**inputs), lopsided_truth(**inputs)),
            summary=True, examples=True, dew=lambda inputs: lopsided_arm(0)(**inputs))
        seeds = int(recording["lopsided.seeds"])
        drawn, reference, truth = indexed_recording(
            dict(recording), "lopsided", seeds, inputs_of=draw,
            truth_fn=lambda inputs: {"rows": jnp.asarray(inputs["x"], jnp.float64),
                                     "cache": jnp.zeros((len(inputs["x"]), 0, 4), jnp.float64),
                                     "kept": jnp.zeros((0, 4), jnp.float64)})
        dew = as_given(lambda index, inputs: lopsided_arm(0)(**inputs))
    assert_as_exact(dew, reference, drawn, "lopsided", seeds=seeds, truth_fn=truth, examples=True)


def bits_apart():
    """A product whose last bits alternate from call to call, as a GPU reduction that adds with atomics in
    arrival order does: odd calls exact, even calls an ulp up (its calls counted in a list it closes over)."""
    calls = []

    def product(x, w):
        calls.append(len(calls))
        out = np.asarray(x, np.float32) @ np.asarray(w, np.float32)
        return out if len(calls) % 2 else np.nextafter(out, np.float32(np.inf))
    return as_given(product)


@pytest.mark.parametrize(("backend", "deterministic", "declared", "refused"), [
    ("gpu", False, False, False), ("gpu", True, False, True), ("cpu", False, False, True),
    ("gpu", True, True, False), ("cpu", False, True, True)])
@pytest.mark.parametrize("windowed", [False, True], ids=["one draw", "windowed"])
def test_check_1_holds_an_arm_to_a_bitwise_repeat_only_where_one_is_promised(
        monkeypatch, request, backend, deterministic, declared, refused, windowed):
    """Check 1 replays a site's arms on their first draw and requires their outputs again bit for bit only
    where the run promises a repeat (`_repeat_promised`, ledger 2842): on a GPU by default, whose reductions
    add with atomics in arrival order, an arm whose last bits move is not refused; on a GPU in deterministic
    mode (`with_deterministic_ops`), and on a CPU, it is (`UnpairedDraw`). An arm declared to vary run to run
    (`run_to_run`, row 4448) is judged by each draw's one run on a GPU in deterministic mode too, and held
    to its repeat on a CPU, whose interpreted programs are functions of their inputs; through a window loop
    (`over_windows`) and a null run's unrewritten reference alike."""
    from reference_error import UnpairedDraw, over_windows, run_to_run, windows

    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    request.getfixturevalue("with_deterministic_ops" if deterministic else "without_deterministic_ops")
    label = f"bits apart on a {backend}" + (", deterministic" if deterministic else "")
    arm = run_to_run(bits_apart(), "atomic adds") if declared else bits_apart()
    truth, draw = jnp.matmul, a_product_draw
    if windowed:
        # Three windows a draw, so a rerun's calls alternate out of phase with the first run's.
        arm, truth, draw = over_windows(arm), over_windows(jnp.matmul), windows(a_product_draw, 3)
    if refused:
        with pytest.raises(UnpairedDraw):
            null_runs(arm, draw, label, seeds=8, runs=1, truth_fn=truth)
    else:
        null_runs(arm, draw, label, seeds=8, runs=1, truth_fn=truth)



def labelled_ours(scale: float, label: str):
    """A label's Dew arm, built again for it as a site's loop over a form or a family builds one: a closure of
    `scale` and of nothing `label` names."""
    def ours(x):
        return scale * jnp.tanh(x)
    return jax.jit(ours)


def labelled_reference(scale: float, label: str):
    """A label's reference, built again for it as `labelled_ours` builds its arm, of code of its own: two
    arms of one identity are one program (`arm_arithmetic.shared`)."""
    def reference(x):
        return jnp.tanh(x) * scale
    return jax.jit(reference)


def test_an_arm_a_site_builds_again_for_each_label_compiles_once():
    """A site that loops a form or a family over one computation builds its arms again for each label,
    closures equal in identity to the last (`dew._stated.stated`: their code and what they read); the gate
    traces, lowers and compiles each arm, the reference's truth and twin once for all of them, Dew's arm and
    the reference's alike (`arm_arithmetic.shared`), where each label traced and lowered them and read them
    back from the cache again (the attention hook site's map task: 30 of its 40 reference compiles, 39% of
    the HLO it lowered). An arm that reads what sets two labels apart (its scale here, a hook or a direction
    at a site) compiles for each."""
    from dew.telemetry.compiles import Compiles

    def draw(seed):
        return (np.random.default_rng([0x5EED, seed]).standard_normal(32).astype(np.float32),)

    counts = []
    for label, scale in (("default", 2.0), ("accurate", 2.0), ("thrice", 3.0)):
        # Each trace JAX runs where its caches hold none of the arm's.
        with Compiles(None) as compiles:
            assert_as_exact(labelled_ours(scale, label), labelled_reference(scale, label), draw,
                            f"a labelled site, {label}", seeds=8)
        counts.append(sorted({program.name for program in compiles.programs
                              if program.kind == "traced" and program.name in ("ours", "reference")}))
    assert counts == [["ours", "reference"], [], ["ours", "reference"]], counts


def test_a_truth_leaf_zero_by_an_invariance_is_sized_by_what_it_sums():
    """A site whose truth holds a leaf that is wholly its terms' residue, the gradient of a softmax
    attention by its keys' bias (zero by the softmax's shift invariance, float64's rounding of it in its
    place), beside a leaf of real size, is sized by its terms (`_cancelling_terms`): that leaf's row is held
    at the size of what it sums, as a leaf's row of float64 zero is. Its own residue sized it, moving seed
    to seed, so its worst rows' ratio followed that residue's tail: a model's data-parallel cell passed
    4 times the reference's worst over 640 draws, which 128 had not reached (row 15435)."""
    from reference_error import _cancelling_terms

    def draw(seed):
        rng = np.random.default_rng(seed)
        return tuple(jnp.asarray(rng.standard_normal(shape), jnp.float32)
                     for shape in ((8, 16), (8, 16), (8, 16), (16,)))

    def truth(q, k, v, bias):
        def attended(v, bias):
            return jnp.sum(jax.nn.softmax(q @ (k + bias).T, axis=-1) @ v)
        return jax.grad(attended, argnums=(0, 1))(v, bias)

    assert _cancelling_terms(draw, truth) is truth


def test_a_chain_within_its_roundings_holds_and_one_past_them_or_past_the_normals_does_not():
    """A float32 product of three factors, two correctly rounded multiplications, is within two roundings of
    its float64 truth (`assert_within_roundings`); three ulps off it is not; and a truth below float32's
    normals, whose rounding is absolute, holds no relative bound and is refused."""
    rng = np.random.default_rng(15442)
    a, b, c = (rng.uniform(0.5, 2.0, 64).astype(np.float32) for _ in range(3))
    truth = a.astype(np.float64) * b * c
    ours = a * b * c
    assert_within_roundings(ours, truth, roundings=2, dtype=np.float32)
    off = ours
    for _ in range(3):
        off = np.nextafter(off, np.float32(np.inf))
    with pytest.raises(AssertionError):
        assert_within_roundings(off, truth, roundings=2, dtype=np.float32)
    with pytest.raises(AssertionError):
        assert_within_roundings(np.float32(1e-40), np.float64(1e-40), roundings=1, dtype=np.float32)


def test_a_scale_classed_at_a_seed_judged_again_is_held_for_its_judgement_and_no_longer(monkeypatch):
    """A weighed site's scale at a seed its weighing reads twice (`again`), to class its draw and to judge it,
    is walked once, held from the first read to the second alone, and at a seed it only classes is never
    held: a site's own scale, and a program's walked in batches, which are the batch's own values and build
    no walk of one draw."""
    import rounding_bound

    walked = []

    def own(inputs, seed):
        walked.append(seed)
        return np.full(4, seed + 1.0)

    def draw(seed):
        return (np.linspace(0.1, 1 + seed, 4, dtype=np.float32),)

    conditioning = _conditioning(jnp.tanh, None, draw, range(3), scale=own, again={1})
    assert walked == [0, 1, 2]
    np.testing.assert_array_equal(conditioning.scale_of(draw(1), 1), np.full(4, 2.0))
    assert walked == [0, 1, 2]
    for seed in (1, 2):
        conditioning.scale_of(draw(seed), seed)
    assert walked == [0, 1, 2, 1, 2]

    batched = rounding_bound.rounding_scales(jnp.tanh, map(draw, range(3)), range(3))
    alone = rounding_bound.rounding_scale
    conditioning = _conditioning(jnp.tanh, None, draw, range(3), again={0, 2})
    monkeypatch.setattr(rounding_bound, "rounding_scale",
                        lambda fn, *args, seed: walked.append(seed) or alone(fn, *args, seed=seed))
    walked.clear()
    for seed in (0, 2):
        np.testing.assert_array_equal(conditioning.scale_of(draw(seed), seed), batched[seed])
    assert walked == []
    conditioning.scale_of(draw(1), 1)
    assert walked == [1]
    rounding_bound.released_scales()
