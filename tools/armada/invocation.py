"""What a CI task's test process is started with and runs under, as the supervisor (running.py) and the
plugins a task loads into it (split.py, executed.py, lifetime.py) read it: its command (`pytest_run`, `selected`,
`selection`, `pytest_command`), its environment (`pytest_environment`), which tests it runs (`SELECTION`, the
sites' marks it sets aside, `SHARDS`, `SITE`), which take another path on a GPU (`MARKS`), and the record its
recorder never takes for an input (`DURATIONS`). What it decides changes a task's outcome, so every row's key
covers it whole (ci.py's `SHARED`); the plan's own code (session.py's weights, deadlines and cuts) does not, a
group's tests being its key's own (run_keys.py's `members`), and a change to it reruns nothing. The standard
library alone: the plan imports it where pytest is not installed."""

import os
import re
from collections.abc import Mapping
from pathlib import Path

WHOLE_HARNESS = ("tools/armada/invocation.py", "tools/armada/child_groups.py", "tools/armada/executed.py",
                 "tools/armada/followed.py", "tools/armada/lifetime.py", "tools/armada/watched.py",
                 "tools/armada/progress.py")
"""The harness every test process runs from its start, which every row's key holds whole (ci.py's `SHARED`):
how it is started, its process group, its recorder and plugins."""
MIRRORED = ("tools/armada/prepares.py", *(f"tools/armada/session.py::{unit}" for unit in (
    "<module>", "_beside", "entry", "warm_cold", "peak", "peak_scoped", "cost", "costs", "declared_marks",
    "declared", "drawn_from", "site_name", "unit_seconds", "cut", "planned", "bound", "standing", "own",
    "cut_record", "starts", "milliseconds", "groups", "entries", "moved_peak", "heavy_files", "sized")))
"""The harness code a test process runs whose decision a row's key already holds, so a change to it keys no
row (followed.py's `recorded`): the plan's weights and cut of a split file, which the group's key holds as
its members (run_keys.py's `members`, cut by this same code at the plan), and a dry prepare's cut, which its
key holds as its collected variant. Every other harness code a test process runs keys its rows: the
execution contract, how a test is collected, isolated, run and judged, the placement of a test its record
lacks among them (session.py's `kept`, `placed` and `units`, which no member holds)."""
DURATIONS = Path("tests/test_durations.json")
"""Each test's seconds, by its node id, as main's CI fold estimates them (fold.py's `entries`): a number, its
warm time, where only runs whose programs the shared compilation cache held have timed it; [warm, cold] once
a run that compiled its programs has, its newest green cold time beside the warm one; and [warm, cold or
null, peak] once a task that ran it has
measured its memory, the resident peak in bytes of the newest task that ran it (`entry`), a bound of its
own above (row 6003). Every cut and weight reads an entry's cost (`cost`), every size its peak (`peak`)."""


SELECTION = ("-m", "not network")
"""Which tests CI runs: every one but those marked network, which reach the Hub (`CLOSED_HUB`)."""

CLOSED_HUB = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
              "HF_ENDPOINT": "http://127.0.0.1:9"}
"""What a task's tests see of the Hugging Face Hub, which none of them may reach (`SELECTION`): the
libraries offline, and the Hub's address a closed port for any that would ask it regardless. A test
that needs the Hub is marked network; one that reads a model or dataset otherwise brings it."""


BOOT = "import lifetime; lifetime.boot()"
"""How a task's Python starts (`pytest_run`): with no site (-S), the test cache's recorder first
(lifetime.py), which then makes the site and runs pytest, so it records the process's whole life."""


def pytest_run(python: str, report: Path, *measured: str) -> list[str]:
    """CI's pytest under `python`, as every task runs it: the recorder booted before the interpreter's site
    (`BOOT`), CI's `SELECTION`, failures and errors summarized with short tracebacks, a file that does not
    collect beside those that do, unbuffered (-u) so the output holds every test that finished when a run is
    cut short, and pytest's JUnit report written to `report`; `measured`, a module and its arguments that run
    pytest in turn (coverage's `run`). No cache of pytest's own (its cacheprovider), which CI never reads: its
    write makes a directory of a random name in the checkout, which the recorder saw a run probe and keyed its
    row by, so no later run's inputs matched it (2026-10-30: 192 records a docs-only change could not reuse).
    No timed dump of every thread's stack runs beside the tests, as walking threads that run killed the
    process mid-dump (exit 245, a SIGSEGV, in 3 of 5 runs of a multithreaded interpreted kernel's test,
    2026-10-25): a caller's deadline ends a hang (ci.py's `tested`: SIGINT, whose report pytest prints where
    it can handle it, then the group killed past the grace), its stacks read from outside it once as it passes
    (ci.py's `dumped`), and a fatal signal still prints the stacks (pytest's faulthandler)."""
    runner = [*measured, "-m", "pytest"] if measured else ["pytest"]
    return [f".venv-{python}/bin/python", "-S", "-u", "-c", BOOT, *runner, "-q", *SELECTION, "-rfE",
            "--tb=short", "--continue-on-collection-errors", "-p", "no:cacheprovider", f"--junitxml={report}"]


def pytest_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """What CI's pytest runs under: this process's environment but what pytest reads as its own arguments
    (`UNKEYED`), `environ` over it, the Hub closed, and tools/armada on the path, where the plugins a task
    loads (split.py, executed.py) import from: what a run selects and loads is its command's alone, which
    every row's key holds (row 2558: an inherited PYTEST_ADDOPTS could reuse a green row its run would not
    give), and how it cuts its file its row's alone (`SPLIT_EVENLY`)."""
    path = os.pathsep.join(filter(None, [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH")]))
    inherited = {name: value for name, value in os.environ.items() if name not in (*UNKEYED, SPLIT_EVENLY)}
    return {**inherited, **environ, **CLOSED_HUB, "PYTHONPATH": path}


UNKEYED = ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")
"""The variables pytest reads as arguments and plugins to load, which a supervisor's environment may carry
and no row's key holds: a task's pytest runs without them (`pytest_environment`)."""


SPLIT_EVENLY = "DEW_SPLIT_EVENLY"
"""Set to 1 in a dry prepare's task (ci.py's `tested`, from its row's variant): its groups are its file's
tests cut by their count (tools/armada/prepares.py's `prepared_cut`, split.py), as its plan keys them
(ci.py's `members`); never inherited (`pytest_environment`), so no other task cuts so."""


SHARDS = {"check1_shards": "seeds", "shards": "units"}
"""The marks of a site too long for one task (pyproject.toml's markers), each by the count it declares:
`check1_shards(seeds=S, per_task=P)` on a test whose `assert_as_exact` sites (tests/reference_error.py)
declare S seeds, which check 1's looks draw to (1 + REDRAW) times over at most; and `shards(units=N,
per_task=P)` on a test whose work is N units of its own, split the same way (a witness's items). CI runs
either as armada's map and judge (ci.py's `site_entries`): map tasks of P units each over the units its
stages or its work take, and one judge."""

CELL_ID = re.compile(r"[\w+.-]+")
"""A test's parameter id as a site's group spells it (`SITE`), and a cell a map task can draw alone
(planning.py's `site_entries`): word characters, `+`, `.` and `-`."""

SITE = re.compile(rf"(?P<test>(?:\w+\.)*test\w*(?:\[{CELL_ID.pattern}\])?)"
                  r"(?:\.draws-(?P<start>\d+)-(?P<stop>\d+)|(?P<inline>\.inline))?")
"""A check-1 site's group in its rows' names (ci.py's `row`), which its tasks' split carries: its test's name
in its file (ci.py's `sites`), with its parameter's id where the mark is a `pytest.param`'s (`test[id]`, an id
of word characters, `+`, `.` and `-`, a case name as `causal_transformer+gpt_oss-1-step-fsdp`), its
judge's, whose row is the site's verdict; or that and the seeds one of its map tasks draws,
`<test>.draws-<start>-<stop>`; or that and `.inline`, a task that runs the site whole, drawing and judging
in one process with neither map tasks nor a judge (ci.py's `site_entries`), whose row is the site's verdict
as its judge's is (running.py's `split_site`)."""


INLINE = ".inline"
"""What a site's task's split ends with where the task runs the site inline (`SITE`'s `inline`)."""


def selected(command: list[str], network: bool, site: bool = False) -> list[str]:
    """CI's pytest `command` (`pytest_run`), or with `network` the same selecting the network-marked tests
    alone, every one the rest of CI sets aside. A site marked one of `SHARDS` runs in its own tasks alone
    (`site`: its map tasks and its judge, ci.py's `site_entries`), and every other run sets it aside. This
    module is every row's key's (ci.py's `SHARED`), so a change to what a run selects re-keys every row (row
    2558)."""
    at = command.index(SELECTION[1])
    if network:
        chosen = "network"
    else:
        chosen = SELECTION[1] + ("" if site else "".join(f" and not {kind}" for kind in SHARDS))
    return [*command[:at], chosen, *command[at + 1:]]


def selection(tests: list[str], split: str) -> list[str]:
    """pytest's arguments that select `tests` as a CI task does: one group of a split file (`split`,
    split.py), or a check-1 site's test alone (`split` its group, `SITE`)."""
    site = SITE.fullmatch(split)
    grouping = ["-p", "split", f"--ci-group={split}"] if split and not site else []
    named = [f"{name}::{site['test'].replace('.', '::')}" for name in tests] if site else tests
    return [*named, *grouping]


def pytest_command(run: list[str], tests: list[str], split: str) -> list[str]:
    """CI's pytest `run` over `tests`, with the plugin that records what ran (executed.py), as `selection`
    selects them."""
    return [*run, "-p", "executed", *selection(tests, split)]


MARKS = ("gpu",)
"""The marks of tests a GPU runs: its behavioural flows' (tests/test_gpu_*.py, under the rule of no unit
tests on a GPU, ledger 2452), and the few gpu-marked tests not yet a flow's cells. A kernel's tests run on the
CPU alone, interpreted; each kernel's native run is a flow's cell."""
