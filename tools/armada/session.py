"""A CI task's plan as ci.py makes it: how long a task runs (`DEADLINE`, `GRACE`, `WALL_CAP`), what a test
costs (`cost`, `entries`), how a split file's tests are cut (`cut`, `groups`, `planned`, `kept`), those of one
shared setup together (`SHARED_SETUP`), and the sites' marks the plan reads from a file's source
(`declared_marks`). None of it is a test process's input: what a process is started with and runs under is
invocation.py's, which every row's key covers (ci.py's `SHARED`), and a split file's group is keyed by the
tests its cut holds (run_keys.py's `members`), so a change here reruns no row whose tests stand. The standard
library alone: the plan imports it where pytest is not installed."""

import ast
import functools
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Container, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Literal


def _beside(name: str):
    """The module `name.py` beside this one, loaded by its path, as ci.py loads its neighbours (run_keys.py's
    `loaded`): the plan puts nothing on sys.path."""
    spec = importlib.util.spec_from_file_location(f"armada_{name}", Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


invocation = _beside("invocation")
"""What a task's test process is started with and runs under (invocation.py), whose record and site marks the
plan reads here (`DURATIONS`, `SHARDS`)."""
DURATIONS, SHARDS = invocation.DURATIONS, invocation.SHARDS


type Entry = float | list[float | str | None]
"""A durations record's entry (`DURATIONS`)."""


def entry(warm: float, cold: float | None, peak: int | None = None, *,
          peak_scope: str | None = None) -> Entry:
    """A durations record's entry of a test timed `warm` warm and `cold` cold (None: never timed cold), its
    newest task's resident peak `peak` bytes (None: none measured) with optional `peak_scope='task'`."""
    if peak is not None:
        if peak_scope == "task":
            return [round(warm, 3), None if cold is None else round(cold, 3), int(peak), "task"]
        return [round(warm, 3), None if cold is None else round(cold, 3), int(peak)]
    return round(warm, 3) if cold is None else [round(warm, 3), round(cold, 3)]


def warm_cold(held: Entry) -> tuple[float, float | None]:
    """An entry's warm seconds and cold ones, None where no cold run has timed it."""
    if not isinstance(held, list):
        return float(held), None
    warm, cold = held[0], held[1]
    if not isinstance(warm, int | float):
        raise ValueError(f"a durations entry with no warm time: {held}")
    return float(warm), float(cold) if isinstance(cold, int | float) else None


def peak(held: Entry) -> int | None:
    """An entry's resident peak in bytes, the newest task's that ran its test; None where none was
    measured."""
    if isinstance(held, list) and len(held) > 2 and isinstance(held[2], int | float):
        return int(held[2])
    return None


def peak_scoped(held: Entry) -> bool:
    """Whether `held` carries a confirmed task-scoped cgroup peak (`peak_scope='task'`)."""
    return isinstance(held, list) and len(held) > 3 and held[3] == "task"


def cost(held: Entry) -> float:
    """What a test costs a task that runs it, by its entry: the greater of its warm and cold times where a
    cold one is recorded, else its warm one. Cuts and weights read this whatever the cache holds, so a cut is
    one function of the record, the same in the plan and in the task that recomputes its group (split.py), and
    a group runs within its share cold as warm (row 7939: 14 cells recorded at 0.2-18.8 s
    warm, packed in one group, took 25-100 s each cold and set a run's 1,107 s wall; a cut by the cache's
    state would change its groups' bundles each run)."""
    warm, cold = warm_cold(held)
    return warm if cold is None else max(warm, cold)


def costs(path: Path) -> dict[str, float]:
    """The durations record at `path` (`DURATIONS`, or a GPU tier's own), each test's cost (`cost`)."""
    return {node: cost(held) for node, held in entries(path).items()}


def costs_and_warm(path: Path) -> tuple[dict[str, float], dict[str, float], frozenset[str]]:
    """The durations record at `path` (`DURATIONS`, or a GPU tier's own): each test's cost (`cost`), its
    recorded warm seconds (`warm_cold`), and the node ids whose entry carries a recorded cold time."""
    raw = entries(path)
    warm = {node: warm_cold(held)[0] for node, held in raw.items()}
    return (
        {node: cost(held) for node, held in raw.items()},
        warm,
        frozenset(node for node, held in raw.items() if warm_cold(held)[1] is not None),
    )
DEADLINE = 1680.0
"""Seconds a task's tests run before they are interrupted and the files they hold are red: below armada's own
task timeout (.armada.json's), so the verdict is written."""
GRACE = 60.0
"""Seconds an interrupted task's tests have to end before their process group is killed."""
WALL_CAP = 900.0
"""The longest a task may run (no test runs past 15 minutes of wall), which the
plan holds every task's estimate within (`WALL_FILL`)."""
WALL_FILL = 0.75
"""The share of `WALL_CAP` a task's estimate may take (planning.py's `wall_budget`): the cold suite at 829caf4ff ran
site map tasks at up to 1.21 times what the plan weighed them (test_linear_attention's draws 80-120, weighed
828 s, ran 1,003 s), and three packed tasks, each weighed under 600 s, ran 961 to 1,743 s where files the
timings held no cold run of ran long cold."""


PARAM_ID = re.compile(r"[\w-]+", re.ASCII)
"""A marked parameter's id (`pytest.param(..., id=...)`), as a site's name carries it (`SITE`): letters,
digits, `_` and `-`, so its node id, where pytest escapes any but ASCII's, its rows' names and its tasks'
split hold it whole."""


class Unplannable(SystemExit):
    """The planner's refusal of its commit's own source as it reads it: a mark it cannot read, a literal table
    of sites, a shared setup read in a test. The commit's red, never its machine's: it exits as SystemExit
    does, with its text, and a plan exits ci.py's PLAN_REFUSED with it, as no other exit of a planner does (a
    collector killed, a read that failed). `line` is where in its file, for the slop lint (SLOP037)."""

    def __init__(self, text: str, line: int = 1):
        super().__init__(text)
        self.line = line


SHARED_SETUP = "shared_setup"
"""The mark of tests that share one expensive setup (pyproject.toml's markers), a module- or
class-scoped fixture's making: `@pytest.mark.shared_setup("name")` on each test's own decorator, of a
literal name, as the plan reads it from the source (`shared_setups`). A split file's tests of one name
run in one group (`cut`), so the setup is paid once; a fixture that only cleans up, or one every test
takes (autouse), is no reason to mark (the joint release's fit and an admitted plan,
45-95 s each, paid twice where a cut parted their tests). With `by`, a literal regular expression, the
setup is one a parameter's: the tests of one name whose parameter ids its first match keys alike share
it, across test functions (`setup_key`), as a model's compiled programs a process caches are (7
model files cut in node-id order paid each model's load, trace and compile in every
group its 8-20 tests fell in, ~16,000 s a run). A setup's tests run in one group however heavy, as one
test heavier than a group does (`holds`): a `by` keys setups each a group's worth at most."""


def test_name(node: str) -> str:
    """Test node `node`'s test's name in its file: its function's, or a class's method's
    `Class.test_name`, its parameters' ids aside."""
    return node.partition("::")[2].split("[")[0].replace("::", ".")


def arm_ids(parametrized: ast.Call, arms: Sequence[ast.expr]) -> list[str | None] | None:
    """The id pytest gives each of `arms`, the values of decorator `parametrized`, where the source states it:
    its own, else its place's in the decorator's `ids`, else that of its constants; None for one of values the
    plan does not evaluate, and for all where `ids` is no literal list."""
    ids = next((keyword.value for keyword in parametrized.keywords if keyword.arg == "ids"),
               parametrized.args[3] if len(parametrized.args) > 3 else ast.Constant(None))
    if isinstance(ids, ast.Constant) and ids.value is None:
        ids = ast.List([])
    if not isinstance(ids, (ast.List, ast.Tuple)) or not all(
            isinstance(each, ast.Constant) for each in ids.elts):
        return None
    found = []
    for at, arm in enumerate(arms):
        values, names = arm.elts if isinstance(arm, (ast.List, ast.Tuple)) else [arm], ids.elts[at:at + 1]
        if isinstance(arm, ast.Call) and ast.unparse(arm.func) == "pytest.param":
            values, names = arm.args, [*(each.value for each in arm.keywords if each.arg == "id"), *names]
        named = next((each for each in names
                      if not isinstance(each, ast.Constant) or each.value is not None), None)
        stated = [str(each.value) if isinstance(each, ast.Constant) else None
                  for each in (values if named is None else [named])]
        found.append(None if None in stated else "-".join(map(str, stated)))
    return found


def declared_marks(name: str, text: str) -> dict[str, tuple[str, dict[str, int], int]]:
    """The sites test file `name`, whose source is `text`, declares (ci.py's `sites`), each by its name with
    its mark's kind of `SHARDS`, its literal counts and the line that holds it: a test's own decorator, or a
    parameter's of the test's one literal parametrize list, `pytest.param(..., id="<id>", marks=...)`, its
    site `test[id]` (test_recurrence's ~60 hook combinations, each a check-1 site of its own seeds), under an
    id no other of the list has, marked or not (`arm_ids`), as pytest numbers the alike; or an entry of the
    file's module-level literal `CHECK1_SHARDS` (`declared`), whose generated cells its code marks from it
    (row 6444). A mark written otherwise would set its site aside from its file's tasks and plan none of its
    own, so nothing would run it: its file is refused, by the lines that hold it. None for a source that does
    not parse, whose collection fails its row, saying why."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    found: dict[str, tuple[str, dict[str, int], int]] = {}
    read: set[int] = set()

    def marked(site: str, mark: ast.Call) -> None:
        kind = ast.unparse(mark.func).removeprefix("pytest.mark.")
        if kind not in SHARDS:
            return
        counts = {keyword.arg: keyword.value.value for keyword in mark.keywords
                  if keyword.arg is not None and isinstance(keyword.value, ast.Constant)
                  and type(keyword.value.value) is int}
        allowed = [{SHARDS[kind], "per_task"}]
        if kind == "check1_shards":
            allowed.append({SHARDS[kind], "per_task", "conditioning", "conditioning_per_task"})
        if (not mark.args and len(counts) == len(mark.keywords) and set(counts) in allowed
                and site not in found and all(type(count) is int and count > 0 for count in counts.values())):
            found[site] = (kind, counts, mark.lineno)
            read.add(id(mark.func))

    decorated = list(decorated_tests(tree.body))
    for test, mark in decorated:
        marked(test, mark)
    declared(tree, found, read)
    lists = {test: [mark for each, mark in decorated if each == test
                    and ast.unparse(mark.func) == "pytest.mark.parametrize"] for test, _ in decorated}
    for test, parametrized in lists.items():
        if len(parametrized) != 1:
            continue
        given = parametrized[0].args[1] if len(parametrized[0].args) > 1 else next(
            (keyword.value for keyword in parametrized[0].keywords if keyword.arg == "argvalues"), None)
        arms = given.elts if isinstance(given, (ast.List, ast.Tuple)) else ()
        ids = arm_ids(parametrized[0], arms)
        for value in arms if ids is not None else ():
            if not (isinstance(value, ast.Call) and ast.unparse(value.func) == "pytest.param"):
                continue
            keywords = {keyword.arg: keyword.value for keyword in value.keywords}
            named, marks = keywords.get("id"), keywords.get("marks")
            if not (isinstance(named, ast.Constant) and isinstance(named.value, str)
                    and PARAM_ID.fullmatch(named.value) and ids and ids.count(named.value) == 1):
                continue
            for mark in marks.elts if isinstance(marks, (ast.List, ast.Tuple)) else [marks]:
                if isinstance(mark, ast.Call) and test not in found:
                    marked(f"{test}[{named.value}]", mark)
    unread = sorted(node.lineno for node in ast.walk(tree)
                    if isinstance(node, ast.Attribute) and node.attr in SHARDS
                    and ast.unparse(node.value).rpartition(".")[2] == "mark" and id(node) not in read)
    if unread:
        raise Unplannable(f"{name}, line {', '.join(map(str, unread))}: check1_shards and shards mark a test "
                          f"once, on its own decorator, as @pytest.mark.check1_shards(seeds=S, per_task=P), "
                          f"with conditioning=C, conditioning_per_task=Q where it declares a weighed check, "
                          f"or @pytest.mark.shards(units=N, per_task=P), of literal counts above zero, or a "
                          f"parameter of its one literal parametrize list once, as pytest.param(..., "
                          f"id=\"<id>\", marks=pytest.mark.check1_shards(...)) of a literal id of ASCII "
                          f"letters, digits, _ and -, its list's only one, which the plan reads from the "
                          f"source (tools/armada/ci.py `sites`)", unread[0])
    return found


CHECK1_SHARDS = "CHECK1_SHARDS"
"""A test file's module-level literal of its generated check-1 sites (`declared_marks`)."""


def declared(tree: ast.Module, found: dict[str, tuple[str, dict[str, int], int]], read: set[int]) -> None:
    """The sites of a test file's module-level `CHECK1_SHARDS` literal, {"test[id]": {"seeds": S,
    "per_task": P}} (its parsed `tree`), into `found`: each of a literal id, its counts above zero, the
    dict's line its line; and the marks its code builds from it, `pytest.mark.check1_shards(**...)` whose
    counts come from the dict (`drawn_from`), counted `read`, as the dict states their counts. An entry
    otherwise refuses the file, naming it, as does a mark built from counts of its own: CI's selection sets
    every marked test aside, and no site would plan it (row 6595: `**{"seeds": 128, ...}` beside an empty
    dict left a test unrun)."""
    literal = next((node for node in tree.body if isinstance(node, ast.Assign) and [
        target.id for target in node.targets if isinstance(target, ast.Name)] == [CHECK1_SHARDS]), None)
    if literal is None:
        return
    # A literal the evaluator refuses (a call: ValueError; an unhashable key: TypeError) is the source's own.
    try:
        entries = ast.literal_eval(literal.value)
    except (ValueError, TypeError):
        entries = None
    if not isinstance(entries, dict):
        raise Unplannable(f"{CHECK1_SHARDS}, line {literal.lineno}: a literal dict the plan reads from the "
                          "source, {\"test[id]\": {\"seeds\": S, \"per_task\": P}}", literal.lineno)
    for site, counts in entries.items():
        test, _, rest = str(site).partition("[")
        if not (isinstance(site, str) and isinstance(counts, dict) and set(counts) == {"seeds", "per_task"}
                and test.startswith("test") and rest.endswith("]") and PARAM_ID.fullmatch(rest[:-1])
                and site not in found and all(type(count) is int and count > 0 for count in counts.values())):
            raise Unplannable(f"{CHECK1_SHARDS}, line {literal.lineno}: {site!r} is no `test[id]` of an id "
                              "of letters, digits, _ and - with seeds and per_task alone, each above zero",
                              literal.lineno)
        found[site] = ("check1_shards", counts, literal.lineno)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and ast.unparse(node.func).endswith("mark.check1_shards")
                and not node.args and [keyword.arg for keyword in node.keywords] == [None]
                and drawn_from(node.keywords[0].value, tree)):
            read.add(id(node.func))


def drawn_from(counts: ast.expr, tree: ast.Module) -> bool:
    """Whether expression `counts` (a built mark's `**` argument) is drawn from the file's `CHECK1_SHARDS`:
    it names the dict, or a name some assignment in the file binds to an expression drawn from it, followed
    through names (`held = shards.get(...)`, `shards = CHECK1_SHARDS if ... else shards`)."""
    bound: dict[str, list[ast.expr]] = {}
    for node in ast.walk(tree):
        # Each binding's names to what it binds them from: an assignment's value, a loop's or a
        # comprehension's iterable (`for form, counts in held.items()`).
        pairs = ([(target, node.value) for target in node.targets] if isinstance(node, ast.Assign) else
                 [(node.target, node.iter)] if isinstance(node, ast.For | ast.comprehension) else
                 [(node.target, node.value)] if isinstance(node, ast.NamedExpr) else [])
        for target, value in pairs:
            for name in (each.id for each in ast.walk(target) if isinstance(each, ast.Name)):
                bound.setdefault(name, []).append(value)
    seen: set[str] = set()
    pending = [counts]
    while pending:
        for name in (each.id for each in ast.walk(pending.pop()) if isinstance(each, ast.Name)):
            if name == CHECK1_SHARDS:
                return True
            if name not in seen:
                seen.add(name)
                pending.extend(bound.get(name, []))
    return False


def site_name(node: str, sites: Container[str]) -> str:
    """Test node `node`'s name among a file's `sites` (ci.py's `sites`): its parameter's site's, `test[id]`,
    where that parameter is marked one, else its test's (`test_name`)."""
    named = test_name(node)
    held = f"{named}[{node.partition('[')[2][:-1]}]" if "[" in node else named
    return held if held in sites else named


def shared_setups(name: str) -> dict[str, tuple[str, str | None]]:
    """Test file `name`'s tests marked `SHARED_SETUP`, each by its name in the file (`test_name`) with
    the setup it names and its `by` (None where it has none). Read from the source, as the plan runs under
    a Python with no pytest and imports no test: a mark written elsewhere than a test's own decorator (on
    a class or a module, in a parameter's marks), of a name not a literal string, or of a `by` not a
    literal regular expression, would be cut apart by the plan and kept together by nothing it can read,
    so the file is refused, by the line that holds it."""
    path = Path(name)
    text = path.read_text() if path.is_file() else ""
    return marked_setups(name, text) if SHARED_SETUP in text else {}


def decorated_tests(body: list[ast.stmt], prefix: str = "") -> Iterator[tuple[str, ast.Call]]:
    """Each test function of a test file's `body` (`ast.parse`'s), by its name in the file (`test_name`'s
    form), with each call its own decorators make (`@pytest.mark.<mark>(...)`): what the plan reads a test's
    marks from, as it imports no test (`shared_setups`, ci.py's `sites`)."""
    for node in body:
        if isinstance(node, ast.ClassDef):
            yield from decorated_tests(node.body, f"{prefix}{node.name}.")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name[:4] == "test":
            for mark in node.decorator_list:
                if isinstance(mark, ast.Call):
                    yield prefix + node.name, mark


@functools.cache
def marked_setups(name: str, text: str) -> dict[str, tuple[str, str | None]]:
    """`shared_setups` of test file `name`, whose source is `text`, read once a text."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        # Its collection fails its row, saying why.
        return {}
    found: dict[str, tuple[str, str | None]] = {}
    read: set[int] = set()
    for test, mark in decorated_tests(tree.body):
        by = by_of(mark)
        if (ast.unparse(mark.func) == f"pytest.mark.{SHARED_SETUP}" and len(mark.args) == 1
                and by is not False and isinstance(mark.args[0], ast.Constant)
                and isinstance(mark.args[0].value, str) and test not in found):
            found[test] = (mark.args[0].value, by)
            read.add(id(mark.func))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == SHARED_SETUP and id(node) not in read:
            raise Unplannable(f"{name}, line {node.lineno}: {SHARED_SETUP} is read on a test's own "
                              f"decorator alone, once, as @pytest.mark.{SHARED_SETUP}(\"name\") of a literal "
                              "name, with at most by=\"<ASCII regular expression>\", a literal spelling no "
                              "\\N and no inline flag, which the plan reads from the source "
                              "(tools/armada/session.py `shared_setups`)", node.lineno)
    return found


def by_of(mark: ast.Call) -> str | None | Literal[False]:
    """A `SHARED_SETUP` mark's `by`, a literal regular expression of ASCII whose spelling holds no `\\N` and no
    `(?` followed by a flag letter, wherever they stand (a character class's too): None where it names none,
    False where it has another keyword or a `by` that is no such literal (the file then refused,
    `marked_setups`)."""
    if not mark.keywords:
        return None
    if len(mark.keywords) > 1 or mark.keywords[0].arg != "by":
        return False
    value = mark.keywords[0].value
    # ASCII, naming no character and setting no flag of its own, matched under re.ASCII: every Python the plan
    # and its tasks run compiles it alike (3.12 refuses a scoped (?u:...) that 3.14 takes) and reads it, or
    # an id, through no Unicode table.
    if (not isinstance(value, ast.Constant) or not isinstance(value.value, str) or not value.value.isascii()
            or "\\N" in value.value or re.search(r"\(\?[aiLmsux-]+[:)]", value.value)):
        return False
    try:
        re.compile(value.value, re.ASCII)
    except re.error:
        return False
    return value.value


def setup_key(node: str, setup: tuple[str, str | None]) -> tuple[str, ...] | None:
    """The setup test node `node` shares, marked `setup` (`shared_setups`): its name, and with `by` the
    first match of `by` in its parameter id, whole; None where its id has no match, an empty one, or is not
    ASCII, none of which keys alike on each Python the plan and its tasks run (a test that shares nothing,
    as an unmarked one)."""
    name, by = setup
    if by is None:
        return (name,)
    # An ASCII id alone, under ASCII classes (`by_of`): matched alike whatever a Python's Unicode tables, as
    # no flag the pattern sets reads ASCII text otherwise.
    ident = node.partition("[")[2][:-1] if "[" in node else ""
    found = re.search(by, ident, re.ASCII) if ident.isascii() else None
    return None if found is None or not found.group(0) else (name, found.group(0))


def units(nodes: list[str]) -> list[list[int]]:
    """The indexes of `nodes` (test node ids, in node-id order) a cut keeps together: each test alone, but
    those of one file sharing one `SHARED_SETUP` (`setup_key`), together, at the place of the first of
    them. Each file's marks are read once."""
    marks: dict[str, dict[str, tuple[str, str | None]]] = {}
    held: dict[tuple[str, ...] | int, list[int]] = {}
    for index, node in enumerate(nodes):
        # The node's file as grading.owning reads it, spelled here: conftest loads this module bare (stdlib
        # imports alone), where grading is no sibling it can import.
        name = node.partition("::")[0]
        if name not in marks:
            marks[name] = shared_setups(name)
        setup = marks[name].get(test_name(node))
        key = None if setup is None else setup_key(node, setup)
        held.setdefault(index if key is None else (name, *key), []).append(index)
    return list(held.values())



def unit_seconds(nodes: list[str], seconds: list[float]) -> list[float]:
    """Each of `units`' weights: its tests' `seconds` (each node's, in `nodes`' order) summed."""
    return [sum(seconds[index] for index in unit) for unit in units(nodes)]


def cut(nodes: list[str], seconds: list[float], count: int) -> list[list[str]]:
    """`nodes` (node-id order, each weighing its `seconds`) as `count` groups (`groups`) of `units`, a shared
    setup's tests in one group: how the plan cuts a split file's recorded tests (ci.py's `members`), which
    every task of it keeps whatever else it collects (`kept`)."""
    held = units(nodes)
    runs = groups([sum(seconds[index] for index in unit) for unit in held], count)
    return [[nodes[index] for unit in held[run.start:run.stop] for index in unit] for run in runs]


KEPT = 1.5
"""How far past the plan's target a group's tests may weigh before its file is cut afresh: a cut the file ran
as is kept while its heaviest group, setup included, does (cuts.py's `split`)."""


def planned(name: str, nodes: list[str], seconds: list[float], count: int) -> list[list[str]]:
    """Test file `name`'s recorded `nodes` as the plan's `count` groups, cut by their `seconds` (`cut`), as
    cuts.py's `weighed_groups` weighs it."""
    return cut(nodes, seconds, count)


@functools.cache
def bound(text: str) -> frozenset[str]:
    """The names a test file's source `text` binds at its top level (a function's, a class's, an assignment's,
    an import's), which a test's node id begins with."""
    names: set[str] = set()
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        else:
            names.update(target.id for target in ast.walk(node) if isinstance(target, ast.Name)
                         and isinstance(target.ctx, ast.Store))
    return frozenset(names)


def standing(name: str, recorded: Mapping[str, float]) -> dict[str, float]:
    """Of test file `name`'s `recorded` tests (node id to seconds), those whose function or class the file
    still binds at its top level (`bound`): a test a lane renamed or cut leaves its record behind until main's
    CI folds the file again, and cut by it the file ran as groups that held nothing (2026-11-12:
    tests/test_recurrence.py, 37 tests, was planned as 133 groups by a record of 262, 244 of them a renamed
    function's; 113 tasks ran nothing, 2,720 task-seconds). A class's tests stay while its class does, whoever
    defines them; a file that is gone or does not parse keeps its record as it is. What the plan cuts a file
    by (ci.py's `own_tests`) and every task of it cuts alike (split.py)."""
    path = Path(name)
    if not path.is_file():
        return dict(recorded)
    try:
        names = bound(path.read_text())
    except SyntaxError:
        # Its collection fails its row, saying why (ci.py's `collect`); its record stands meanwhile.
        return dict(recorded)
    return {node: seconds for node, seconds in recorded.items()
            if node.partition("::")[2].split("[")[0].split("::")[0] in names}


def rewritten(name: str, recorded: Mapping[str, float]) -> bool:
    """Whether test file `name` holds tests its `recorded` ones do not name, and most of their seconds are of
    tests it holds no more (`standing`): what is left of its record then says nothing of what the file takes
    (2026-12-23: tests/test_distillation.py, 19 of its 21 tests new, read as 49 s of tests and 170 s of setup
    a group, ran whole for 1,707 s)."""
    kept = standing(name, recorded)
    if 2 * sum(kept.values()) >= sum(recorded.values()):
        return False
    named = {node.partition("::")[2].split("[")[0].split("::")[0] for node in kept}
    return any(test.lower().startswith("test") for test in bound(Path(name).read_text()) - named)


def own(recorded: Mapping[str, float], sites: Container[str]) -> dict[str, float]:
    """Of a test file's `recorded` tests (node id to seconds, in node-id order), those but its `sites'`
    (`declared_marks`, `site_name`), which run apart: what the plan cuts the file by (ci.py's `own_tests`)
    and every task of it cuts alike (split.py)."""
    return {node: seconds for node, seconds in recorded.items() if site_name(node, sites) not in sites}


def cut_record() -> Path:
    """The record a task's groups are cut by (split.py) and keyed by (ci.py's `members`): the durations record
    (`DURATIONS`), or where the task is a GPU tier's, the seconds its GPUs took (DEW_SPLIT_DURATIONS, a record
    of the same shape the GPU tier writes: the CPU suite skips a file's GPU tests, so its record times
    none of them)."""
    weights = os.environ.get("DEW_SPLIT_DURATIONS")
    return Path(weights) if weights else DURATIONS


def kept(nodes: list[str], planned: list[list[str]]) -> list[list[str]]:
    """`nodes`, a task's collected tests of one split file in node-id order, as the plan's groups `planned`
    (the file's recorded tests cut, `cut`): each test the record names in its planned group, so no group runs
    a recorded test its plan did not weigh (2026-11-11: two new parameters moved test_recurrence's 963 s test
    into a group planned at 77 s); a test the record lacks that shares a setup with a recorded one (`units`)
    in that one's group; and the rest each in the group its node id hashes to (`placed`), so a new
    parametrization spreads across the groups from its first run, never into one group past its deadline
    (2026-11-03: test_attention_mosaic's ~190 new ids, weighed nothing, packed into one), and each group's
    members are a function of the file and the record alone, never of timing or of the other new tests: a
    group holding a test the record lacks keeps its key, which its file's code covers (2026-12-09: with main
    moving by direct lands, every group holding a test added since the record's last fold ran on every train)."""
    group_of = {node: index for index, members in enumerate(planned) for node in members}
    held: list[list[str]] = [[] for _ in planned]
    for unit in units(nodes):
        members = [nodes[index] for index in unit]
        found = next((group_of[node] for node in members if node in group_of), None)
        held[placed(members[0], len(planned)) if found is None else found].extend(members)
    return [sorted(members) for members in held]


def placed(node: str, count: int) -> int:
    """The group of `count` a test the record lacks joins: its node id's stable hash."""
    return int.from_bytes(hashlib.sha256(node.encode()).digest()[:8], "big") % count


def starts(weights: list[int], capacity: int) -> list[int]:
    """Where each run of consecutive `weights` begins, each run filled up to `capacity`, a heavier
    weight alone."""
    begins, held = [0], 0
    for index, weight in enumerate(weights):
        if held and held + weight > capacity:
            begins.append(index)
            held = 0
        held += weight
    return begins


def milliseconds(seconds: list[float]) -> list[int]:
    return [round(max(value, 0.0) * 1000) for value in seconds]


def groups(seconds: list[float], count: int) -> list[range]:
    """`count` runs of consecutive `seconds`, each filled up to the least capacity that needs no more
    runs, a heavier test alone: how every task of a file split `count` ways cuts the file's tests
    (split.py), in whole milliseconds, so each container cuts them alike. The runs beside a test
    heavier than the rest are no heavier than they must be. A run past the last test is empty."""
    weights = milliseconds(seconds)
    low, high = 0, sum(weights)
    while low < high:
        middle = (low + high) // 2
        low, high = (low, middle) if len(starts(weights, middle)) <= count else (middle + 1, high)
    bounds = [*starts(weights, low), len(weights)]
    bounds += [len(weights)] * (count + 1 - len(bounds))
    return [range(bounds[index], bounds[index + 1]) for index in range(count)]


KEPT_AT = "@"
"""What joins a kept row's file to where its green run is kept in a plan entry's tests (ci.py's
`reusable`): `tests/test_a.py@<class>:<key>`, or a group's, `tests/test_a.py#2/3@<class>:<key>`, which
the task reads (ci.py's `kept_of`)."""

GROUP_AT = "#"
"""What joins a kept row's file to its group in its token (`KEPT_AT`), as a row's name does (ci.py's
`row`)."""


def entries(path: Path = DURATIONS) -> dict[str, Entry]:
    """The durations record's entries as kept, each test's warm and cold seconds and its peak (`entry`)."""
    return json.loads(path.read_text()) if path.is_file() else {}


LARGE_FROM = 5 * 2**30
"""A file's peak (`heavy_files`) past which its tasks run on a large container: half the memory a medium's
tasks run under (armada's `tasksMemoryOf`, its 12 GiB less the 2 GiB the container keeps), so no two such
tasks share a medium, which armada packs light tasks into by each task's own measures alone, and a regrouped
file's new task has none (row 6003: a group's four ranks peaked at 7.17 GiB, and two packed on a medium had a
rank killed). Through armada's own per-entry `size`; a large task armada still packs only by its measures."""


PEAK_MOVES = 0.25
"""How far a test's newest task peak must move from its recorded one, as a part of it, for the record to take
it (`moved_peak`): a task's exact bytes differ every run, and a peak taken each run rewrites nearly every
entry each fold (train 1039's review F5)."""


def moved_peak(held: int | None, measured: int) -> int:
    """The peak to record for a test whose recorded one is `held` (None: none) and whose newest task peaked at
    `measured`: the newest where it moved by more than `PEAK_MOVES` or across `LARGE_FROM`, which sizes the
    test's tasks (`heavy_files`); else the recorded one, unchanged."""
    if held is None or (held > LARGE_FROM) != (measured > LARGE_FROM):
        return measured
    return held if held * (1 - PEAK_MOVES) <= measured <= held * (1 + PEAK_MOVES) else measured


def heavy_files() -> set[str]:
    """The test files any of whose tests' recorded peaks (`peak`) passes `LARGE_FROM`: their tasks'
    size large, whatever group a cut gives each test."""
    return {node.partition("::")[0] for node, held in entries().items()
            if (measured := peak(held)) is not None and measured > LARGE_FROM}


def sized(entry: dict, heavy: set[str]) -> dict:
    """`entry`, on a large container where it runs a file of `heavy` (`heavy_files`): a file's group, its
    whole row, or a check-1 site's map task or judge, any task that runs its tests rather than looking a
    kept row up (`KEPT_AT`)."""
    runs = {token for token in entry["tests"].split() if KEPT_AT not in token}
    return {**entry, "size": "large"} if runs & heavy else entry


class FixtureFetchInfra(RuntimeError):
    """Transient fixture-download infrastructure failure (HTTP 429/5xx, DNS, reset, or timeout)."""


def fetch_fixtures(python: str, timeout: float | None, *, only_absent: bool = False) -> float:
    """Fetch pinned fixtures (all or `--absent`) under one subprocess contract shared by ordinary tasks,
    emulated/CUDA `gpu_lane`, and `gpu_prepared` (rows 19183, 19221): transient exit 75 or timeout raises
    `FixtureFetchInfra`; pin/checksum/404 failures raise `CalledProcessError`."""
    began = time.monotonic()
    cmd = [f".venv-{python}/bin/python", "tools/fetched_fixtures.py", "fetch",
           *(("--absent",) if only_absent else ())]
    try:
        done = subprocess.run(cmd, timeout=timeout, capture_output=True, text=True, check=False)
    except subprocess.TimeoutExpired as error:
        bound = f" after {timeout:.0f}s" if timeout is not None else ""
        raise FixtureFetchInfra(f"fixture fetch timed out{bound}") from error
    if done.stdout:
        print(done.stdout, end="", flush=True)
    if done.stderr:
        print(done.stderr, end="", file=sys.stderr, flush=True)
    if done.returncode == 75:
        detail = (done.stderr or done.stdout).strip() or "transient fixture download failure"
        raise FixtureFetchInfra(detail)
    if done.returncode != 0:
        raise subprocess.CalledProcessError(done.returncode, done.args, done.stdout, done.stderr)
    return time.monotonic() - began


def fetched_absent(python: str, deadline: float, lacking: Mapping[str, object]) -> float:
    """The fixtures this commit pins and its environment's store lacks (`lacking`, fetched_fixtures' `absent`)
    fetched, within `deadline` seconds, and the seconds that took, which the task's own deadline loses
    (ci.py's `main`): where it lacks none, nothing is started."""
    return fetch_fixtures(python, deadline, only_absent=True) if lacking else 0.0
