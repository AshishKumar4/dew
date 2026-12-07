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
from dew.nn.kernels.templates import report

SOURCE = Path(__file__).resolve().parents[1] / "src"


def rows(seed: int, *shapes) -> tuple[jax.Array, ...]:
    """Rows of `shapes` drawn from `seed`, in float32."""
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.standard_normal(shape), jnp.float32) for shape in shapes)


def traces_cheaper(traced, *operands) -> bool:
    """Whether tracing `traced` splices a form the model prices cheaper than the region as traced (the
    rewrite report's `spliced` and `before`/`after`): what a rewrite is, read from the pass's own record, not
    from the operations the rewritten program happens to hold."""
    with report.refusals():
        jax.make_jaxpr(traced)(*operands)
        return any(made.spliced and made.after < made.before for made in report.rewrites())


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
    over drawn and adversarial operands, as its set states its instances (`algebra.rules.instances`)."""
    for name, (left, right, draw) in algebra.rules.instances().items():
        assert_as_exact(jax.jit(right), jax.jit(left), draw, name, seeds=16)


def test_each_rule_holds_its_rounding_class_on_its_adversarial_families():
    """Each registered rule on its adversarial families (`rules.Drawn.adversarial`: rows of zero, one
    element a row, cancelling and near-equal operands), by its set's rounding class (docs/design/algebra.md
    §3): an `exact` or `bounded` rule's right side is on par with its left against the float64 truth
    (check 1) on every one; a `reorders` rule's is finite wherever its left side is and exactly zero wherever
    its left side is."""
    for name, (left, right, draw) in algebra.rules.instances().items():
        rounding = algebra.rules.qualified()[name.split(": ", 1)[0]].rounding
        written, made = jax.jit(left), jax.jit(right)
        for family, drawn in draw.adversarial().items():
            if rounding != "reorders":
                assert_as_exact(made, written, drawn, f"{name}, {family}", seeds=16)
                continue
            for seed in range(4):
                operands = drawn(seed)
                reference, value = np.asarray(written(*operands)), np.asarray(made(*operands))
                assert np.isfinite(value[np.isfinite(reference)]).all(), (name, family, seed)
                assert not value[reference == 0].any(), (name, family, seed)


def test_each_rewrites_right_side_holds_check_2():
    """Each registered rewrite's right side (`rules.instances`), run one operation at a time, holds every
    element within its operation's certified contract (check 2, tests/certified.py; docs/design/algebra.md
    §3: at each rule's site), on the first rows of its own draws."""
    from certified import assert_certified

    for name, (_, right, draw) in algebra.rules.instances().items():
        def rows(seed, draw=draw):
            return tuple(operand[:8] if operand.ndim else operand for operand in draw(seed))
        assert_certified(right, rows, name, seeds=2)


LARGEST = float(np.finfo(np.float32).max)


def filled(*given):
    """Float32 operands, each a shape and its fill or its rows."""
    return tuple(jnp.full(shape, value, jnp.float32) if np.ndim(value) == 0
                 else jnp.broadcast_to(jnp.asarray(value, jnp.float32), shape) for shape, value in given)


EXTRACTED_IN_A_PROCESS = """import dataclasses, hashlib, json, os, sys
import scipy.optimize
from egglog import DagCostModel, EGraph, Expr, StringLike, union
from dew._cache import ALGEBRA
from dew.algebra import extract

# A function of the extraction's, its code changed (`CHANGED_CODE`'s, `CHANGED_AS` where named): the class or
# module it is of given it.
if (changed := os.environ.get("CHANGED_FUNCTION")):
    import changed_code
    owner, _, function = changed.rpartition(".")
    setattr(getattr(extract, owner) if owner else extract, function,
            getattr(changed_code, os.environ.get("CHANGED_AS", function)))

@dataclasses.dataclass(frozen=True, order=True)
class Price:
    value: float
    def __add__(self, other):
        return Price(self.value + other.value)
    def levels(self):
        return (extract.Level(added=self.value),)

class Value(Expr):
    def __init__(self, name: StringLike) -> None: ...
    def joined(self, a: "Value", b: "Value", c: "Value") -> "Value": ...

programs = []
solve = scipy.optimize.milp

def milp(cost, *, constraints, integrality, bounds, options):
    matrix, lower, upper = constraints
    digest = hashlib.sha256()
    for array in (cost, matrix.data, matrix.indices, matrix.indptr, lower, upper, integrality, *bounds):
        digest.update(memoryview(array.astype(float, copy=False).tobytes()))
    programs.append(digest.hexdigest())
    return solve(cost, constraints=constraints, integrality=integrality, bounds=bounds, options=options)

scipy.optimize.milp = milp
graph = EGraph()
leaves = [Value(name) for name in "abcd"]
for name, leaf in zip("abcd", leaves):
    graph.register(union(leaf).with_(Value(name + "'")))
root = leaves[0].joined(leaves[1], leaves[2], leaves[3])
graph.register(root, union(root).with_(leaves[3].joined(leaves[2], leaves[1], leaves[0])))
model = DagCostModel(marginal_cost=lambda _, node: Price(1.0), identity=Price(0.0))
# A time limit as its argument names one: another option of its solves (`extract.oracle`).
limited = (("time_limit", float(sys.argv[1])),) if len(sys.argv) > 1 else ()
with ALGEBRA(dataclasses.replace(ALGEBRA.value, oracle=(*ALGEBRA.value.oracle, *limited))):
    form, price = extract.extracted(graph, root, model)
print(json.dumps([programs, str(form), price.value]))
"""


def _extracted_in_a_process(store, *arguments, seed: str = "1", changed: tuple[str, Path] | None = None,
                            changed_as: str | None = None) -> list:
    """`EXTRACTED_IN_A_PROCESS` run in a process of its own keeping the derived store at `store`: the digests
    of the programs it solved, the form it took and its price. With `changed` (a function's name and the
    directory `CHANGED_CODE` is written to), that function's code is `CHANGED_CODE`'s (its function
    `changed_as` where named)."""
    env = {**os.environ, "PYTHONHASHSEED": seed, "JAX_PLATFORMS": "cpu", "DEW_DERIVED_DIR": str(store)}
    if changed is not None:
        function, directory = changed
        (directory / "changed_code.py").write_text(CHANGED_CODE)
        env.update(CHANGED_FUNCTION=function,
                   PYTHONPATH=os.pathsep.join(filter(None, (str(directory), env.get("PYTHONPATH")))))
        if changed_as is not None:
            env["CHANGED_AS"] = changed_as
    done = subprocess.run([sys.executable, "-c", EXTRACTED_IN_A_PROCESS, *arguments], capture_output=True,
                          text=True, check=False, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


CHANGED_CODE = '''from dew.algebra import extract

_solved_before, _least_before = extract._solved, extract._Program._least


def _solved(*arguments):
    """The verdict's writer (`extract._solved`), its code changed and its behaviour not."""
    return _solved_before(*arguments)


def _least(self, objective):
    """The program's statement (`extract._Program._least`), its code changed and its behaviour not."""
    return _least_before(self, objective)


# The verdict's writer as a sourceless import holds it: its code runs, its source is nowhere to read.
_unsourced = {}
exec(compile("def _solved(*arguments):\\n    return _solved_before(*arguments)\\n", "<unsourced>", "exec"),
     {"_solved_before": _solved_before}, _unsourced)
_solved_unsourced = _unsourced["_solved"]
'''
"""Functions of the extraction's with their code changed (`_extracted_in_a_process`'s `changed`): a lane's
tree beside main's, each computing what the function it stands for computes, and the verdict's writer with
no source to read (`_solved_unsourced`)."""


def test_an_exact_extraction_is_one_program_and_one_choice_in_every_process(tmp_path):
    """The exact extractor (`extract.extracted`, the oracle's solver) states one integer program for one
    e-graph in every process, and so takes one of its equal-priced forms in every one: its rows read each
    node's child classes in the order the node reads them, where a set's order, its members' hashes', moved
    with the process's (`PYTHONHASHSEED`) and HiGHS's choice among a tie with it. Each process keeps a store
    of its own, so each solves."""
    found = [_extracted_in_a_process(tmp_path / seed, seed=seed) for seed in ("1", "2", "3")]
    assert found[0][0], "the extraction solved no program"
    assert found[1] == found[0] and found[2] == found[0], found


def test_an_exact_extractions_verdict_is_read_by_another_process_never_across_its_solves_options(tmp_path):
    """The oracle's verdict on an integer program (`extract._Program._least`) is kept in the derived store
    and read by another process keeping the store in the same place, which solves no program and takes the
    first's form at its price; a process whose solves set another option (a time limit) solves the programs
    again (`extract.oracle`), and one keeping its store elsewhere solves them again too. Row 15743: models'
    tests under the oracle solved the same programs again in every test, 47.6 s of a 77.8 s session."""
    programs, form, price = _extracted_in_a_process(tmp_path / "shared")
    assert programs, "the extraction solved no program"
    assert _extracted_in_a_process(tmp_path / "shared") == [[], form, price]
    assert _extracted_in_a_process(tmp_path / "shared", "1e6")[0] == programs
    assert _extracted_in_a_process(tmp_path / "elsewhere")[0] == programs


def test_an_exact_extractions_verdict_is_read_only_by_the_code_that_writes_it(tmp_path):
    """The oracle's verdict is named by the code that solves and keeps it (`extract._solved`, the store's
    verdict codec: `stored.verdict_code`) beside its program: a process whose verdict writer's code differs
    (a lane's tree sharing the store with main's) solves every program again rather than read the verdicts
    another writer kept, while one whose code only states the program differently (`_Program._least`), the
    same arrays, reads them and solves none (row 15797)."""
    programs, form, price = _extracted_in_a_process(tmp_path / "shared")
    assert programs, "the extraction solved no program"
    assert _extracted_in_a_process(tmp_path / "shared", changed=("_solved", tmp_path))[0] == programs
    assert _extracted_in_a_process(tmp_path / "shared", changed=("_Program._least", tmp_path)) == [
        [], form, price]


def test_an_exact_extraction_whose_verdict_code_has_no_source_solves_and_keeps_none(tmp_path):
    """A process whose verdict writer's source cannot be read (a sourceless import, a checkout whose file is
    gone: `stored.verdict_code` None) names no verdict: it reads none of the verdicts kept beside it, solving
    every program, and keeps none, taking the same form at the same price (row 15797's review)."""
    programs, form, price = _extracted_in_a_process(tmp_path / "shared")
    kept = sorted((tmp_path / "shared" / "verdicts").iterdir())
    assert programs and kept, "the extraction solved and kept no program"
    found = _extracted_in_a_process(tmp_path / "shared", changed=("_solved", tmp_path),
                                    changed_as="_solved_unsourced")
    assert found == [programs, form, price]
    assert sorted((tmp_path / "shared" / "verdicts").iterdir()) == kept
