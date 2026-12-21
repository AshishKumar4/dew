"""Dew's algebraic rewrite of a program (`dew.algebra`, docs/design/algebra.md): a jaxpr held as an e-graph,
its rules applied, and the cheapest form under the cost model extracted, which computes the program's values.
The rewritten programs are held to the accuracy gate against the unrewritten ones (check 1), every rule to its
own left side, and the rewrite to one output for one input in any process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import assert_as_exact

from dew import algebra
from dew.algebra import records
from dew.nn.kernels.templates import refusals

SOURCE = Path(__file__).resolve().parents[1] / "src"


def rows(seed: int, *shapes) -> tuple[jax.Array, ...]:
    """Rows of `shapes` drawn from `seed`, in float32."""
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.standard_normal(shape), jnp.float32) for shape in shapes)


def traces_cheaper(traced, *operands) -> bool:
    """Whether tracing `traced` splices a form priced cheaper than as traced, read from the rewrite report."""
    with refusals.scope():
        jax.make_jaxpr(traced)(*operands)
        return any(made.spliced and made.after < made.before for made in records.rewrites())


def cheaper_spliced(program, *operands) -> bool:
    """Whether tracing `program` rewritten splices a cheaper form (`traces_cheaper`)."""
    return traces_cheaper(algebra.rewritten(program), *operands)


def count_above(x, a):
    return jnp.sum((x > a).astype(x.dtype), axis=-1)


def two_sums(x, y, a):
    """Two exact floating counts of different masks, a legal single-pass reduction."""
    return count_above(x, a) + count_above(y, a)


def test_each_rule_holds_its_right_side_to_its_left_side():
    """Every registered rule's right side is on par with its left side against the float64 truth (check 1),
    as its set states its instances (`algebra.rules.instances`): over its drawn operands, and over its
    adversarial families where its set is `exact` or `bounded`; a `reorders` right side is finite and zero
    there wherever its left side is."""
    for name, (left, right, draw) in algebra.rules.instances().items():
        rounding = algebra.rules.qualified()[name.split(": ", 1)[0]].rounding
        written, made = jax.jit(left), jax.jit(right)
        for family, drawn in {"drawn": draw, **draw.adversarial()}.items():
            if family == "drawn" or rounding != "reorders":
                assert_as_exact(made, written, drawn, f"{name}, {family}", seeds=16)
                continue
            for seed in range(4):
                operands = drawn(seed)
                reference, value = np.asarray(written(*operands)), np.asarray(made(*operands))
                assert np.isfinite(value[np.isfinite(reference)]).all(), (name, family, seed)
                assert not value[reference == 0].any(), (name, family, seed)


def test_each_rewrites_right_side_holds_check_2():
    """Each registered rewrite's right side holds check 2 on its first draws, one operation at a time."""
    from certified import assert_certified

    for name, (_, right, draw) in algebra.rules.instances().items():
        def rows(seed, draw=draw):
            return tuple(operand[:8] if operand.ndim else operand for operand in draw(seed))
        assert_certified(right, rows, name, seeds=2)


EXTRACTED_IN_A_PROCESS = """import dataclasses, json, sys
import jax, jax.numpy as jnp
import rime as _rime
from dew._cache import ALGEBRA
from dew._rime.algebra import TypedJobBuilder
from dew.algebra import cost, engine, extract, records, setting, terms

closed = jax.make_jaxpr(lambda a, b, c, d: (a + b) + (c + d))(
    *(jax.ShapeDtypeStruct((16,), jnp.float32) for _ in range(4)))
region = terms.region(closed)
target = setting.target("sm90")
builder = TypedJobBuilder()
_, roots = engine.emit_bundle(builder, region, root_name="main")
leaves, params = cost.region_payload(region, target)
literals, expected = cost.region_contract(region, roots=roots)
nodes, seeds, root_refs = builder.build()
limited = (("time_limit", float(sys.argv[1])),) if len(sys.argv) > 1 else ()
with ALGEBRA(dataclasses.replace(ALGEBRA.value, oracle=(*ALGEBRA.value.oracle, *limited))):
    writable_dir, fallback_dirs = extract.verdict_cache_dirs()
    with records.scope():
        raw = _rime.native_algebra_saturate_and_extract(
            nodes, seeds, root_refs, region.equations, region.depth, ["identities"], target, "fused",
            leaves, params, root_name="main", exact=True, exact_step_budget=0,
            literals=literals, expected_roots=expected,
            oracle_options=list(ALGEBRA.value.oracle),
            verdict_writable_dir=writable_dir,
            verdict_fallback_dirs=fallback_dirs,
        )
        form, levels, *_ = extract.resolve_native_outcome(raw)
        verdicts = records.verdicts()
print(json.dumps([repr(form), float(levels[0]["valued"]), verdicts]))
"""


def _ran_in_a_process(store, *arguments, seed: str = "1", derivations: Path | None = None) -> list:
    """`EXTRACTED_IN_A_PROCESS` in a process of its own keeping the store at `store`: form, price, and
    in-process HiGHS verdict telemetry."""
    env = {**os.environ, "PYTHONHASHSEED": seed, "JAX_PLATFORMS": "cpu", "DEW_DERIVED_DIR": str(store)}
    if derivations is not None:
        env["DEW_DERIVATIONS"] = str(derivations)
    done = subprocess.run([sys.executable, "-c", EXTRACTED_IN_A_PROCESS, *arguments], capture_output=True,
                          text=True, check=False, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_an_exact_extractions_verdict_is_read_only_where_its_solve_would_be_the_same(tmp_path):
    """The exact in-process HiGHS extractor, a process each run: deterministic across hash seeds;
    its binary `RIMEMLP1` verdict kept in the store and replayed by a process sharing it; another
    option or another store solves again; a read-only shipped store matching `DEW_DERIVED_DIR` is
    never written; a torn verdict file is refused and re-solved."""
    store = tmp_path / "shared"
    form, price, cold = _ran_in_a_process(store)
    assert set(cold) == {"solved"} and cold["solved"] >= 1, cold
    kept = sorted((store / "verdicts").glob("*.bin"))
    assert len(kept) == cold["solved"]

    for seed in ("2", "3"):
        f_seed, p_seed, v_seed = _ran_in_a_process(store, seed=seed)
        assert (f_seed, p_seed) == (form, price)
        assert v_seed == {"held": cold["solved"]}

    f_opt, p_opt, v_opt = _ran_in_a_process(store, "1e6")
    assert (f_opt, p_opt) == (form, price)
    assert v_opt == {"solved": cold["solved"]}

    elsewhere = tmp_path / "elsewhere"
    f_else, p_else, v_else = _ran_in_a_process(elsewhere)
    assert (f_else, p_else) == (form, price)
    assert v_else == {"solved": cold["solved"]}

    # When DEW_DERIVED_DIR resolves to read-only DEW_DERIVATIONS, verdict solves never write into it.
    ro_store = tmp_path / "readonly_shipped"
    ro_store.mkdir()
    f_ro, p_ro, v_ro = _ran_in_a_process(ro_store, derivations=ro_store)
    assert (f_ro, p_ro) == (form, price)
    assert v_ro == {"solved": cold["solved"]}
    assert not (ro_store / "verdicts").exists()

    # Corrupting a stored `.bin` verdict causes Rust replay to refuse it, re-solve, and repair.
    for each in kept:
        each.write_bytes(b"not a verdict's own bytes")
    f_fix, p_fix, v_fix = _ran_in_a_process(store)
    assert (f_fix, p_fix) == (form, price)
    assert v_fix == {"refused": cold["solved"]}
    assert _ran_in_a_process(store)[2] == {"held": cold["solved"]}


def test_a_reciprocal_chain_past_the_views_degree_is_never_written_dividing_past_it():
    """A reciprocal squared 16 times is read as an atom past the factored view's degree (row 15818)."""
    from dew.algebra import factored, terms

    def chain(x):
        made = 1.0 / x
        for _ in range(16):
            made = made * made
        return made

    def divisions(found):
        seen, count, frontier = set(), 0, list(found)
        while frontier:
            term = frontier.pop()
            if (key := terms.key(term)) in seen:
                continue
            seen.add(key)
            args = terms.args_of(term, terms.Term.binary)
            count += args is not None and terms.text(args[1]) == "div"
            frontier.extend(terms.arguments(term))
        return count

    region = terms.region(jax.make_jaxpr(chain)(jax.ShapeDtypeStruct((4,), jnp.float32)))
    roots = [root for root in region.outputs if root is not None]
    found = factored.normalized(region, roots) or roots
    assert divisions(found) <= factored.DEGREE, divisions(found)


def test_a_programs_portable_description_resolves_each_shared_body_once():
    """A program calling one jitted program twice at each of six levels, its innermost a host callback (an
    identity-only parameter, which `terms.opaque` asks its resolver to name, as a hooked kernel's key does):
    its portable description asks for the callback once, every level sharing the body that holds it, where
    stating a body at each call of it asked 2^6 times; another callback gives another description."""
    from dew.algebra import terms

    def described(callback):
        level = jax.jit(lambda x: jax.pure_callback(callback, jax.ShapeDtypeStruct((), jnp.float32), x))
        for _ in range(6):
            level = jax.jit(lambda x, inner=level: inner(inner(x)))
        asked = []
        description = terms.opaque(terms.parameter_key(jax.make_jaxpr(level)(jnp.float32(1.0))),
                                   resolve=lambda value: asked.append(value) or str(value))
        return description, sum(value is callback for value in asked)

    (sine, asked), (cosine, _) = described(np.sin), described(np.cos)
    assert asked == 1, asked
    assert sine != cosine
