"""CI's GPU lane (tools/armada/ci.py `gpu-lane`): each test file in a process of its own, admitted on the
GPU memory its runs measured, and tools/armada/gpu_holds.py, what a lane needs to run a file."""

import itertools
import json
import os
import shutil
from pathlib import Path

import pytest
import tier_wire
from armada_support import LANE_TEST, cached, fetcher, gpu_lane_at, interpreter, loaded


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


VAE_FILE = (
    "import os, pytest\nfrom pathlib import Path\n"
    "pytestmark = pytest.mark.gpu(reason='its kernels')\n"
    "def said(name):\n"
    "    with open('prepared.log', 'a') as log:\n"
    "        log.write(' '.join([name, os.environ['JAX_PLATFORMS'],\n"
    f"            os.environ['{tier_wire.PREPARE}'], Path(os.environ['{tier_wire.TOPOLOGY}']).read_text(),\n"
    f"            os.environ['{tier_wire.UNIT}'],\n"
    "            os.environ.get('DEW_TEST_USERS_ARITHMETIC', '-')]) + chr(10))\n"
    "@pytest.mark.crashes\ndef test_encodes():\n    said('test_encodes')\n"
    "def test_decodes():\n    said('test_decodes')\n"
    "@pytest.mark.users_process\ndef test_as_a_user():\n    said('test_as_a_user')\n")
"""A GPU tier file: a test whose prepare fails before its first check-1 site, one that prepares, and one of
a user's process, each saying the word, platform, GPU, unit and arithmetic it prepared under."""

UNPREPARING = (
    "import json, os, pytest\nfrom pathlib import Path\n"
    "def pytest_configure(config):\n"
    "    for mark in ('gpu', 'crashes', 'users_process'):\n"
    "        config.addinivalue_line('markers', mark)\n"
    "def pytest_runtest_setup(item):\n"
    "    users = os.environ.get('DEW_TEST_USERS_ARITHMETIC') == '1'\n"
    "    if users != (item.get_closest_marker('users_process') is not None):\n"
    "        pytest.skip('runs in the other process')\n"
    "def pytest_runtest_call(item):\n"
    f"    if os.environ.get('{tier_wire.PREPARE}') == '1' and item.get_closest_marker('crashes'):\n"
    f"        store = Path(os.environ['{tier_wire.TRUTHS}']) / 'sites' / item.name\n"
    "        store.mkdir(parents=True)\n"
    f"        (store / '{tier_wire.UNPREPARED}').write_text(json.dumps({{'test': item.nodeid, "
    "'where': 'tests/test_gpu_vae.py:9', 'error': 'lowered for the CPU', 'reasons': []}))\n"
    "        pytest.skip('computes before its first check-1 site')\n")
"""The suite's conftest's side, as tests/conftest.py has it: a GPU test runs in its own process's variant
alone, and a test that fails in its prepare before its first site is recorded unprepared and skipped."""


def dry_checkout(root: Path) -> None:
    """A checkout at `root` holding a dry prepare's recipe (prepares.py's `RECIPE`), its topology's writer
    (which writes the generation's name), the suite's side (`UNPREPARING`) and a GPU tier file
    (`VAE_FILE`)."""
    for name in ("tools/armada/prepares.py", "tests/tier_wire.py", "tools/armada/recycle.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("")
    (root / "tests/generation_support.py").write_text(
        "def node_topology(path, gpu):\n    path.write_text(gpu)\n    return path\n")
    (root / "tests/conftest.py").write_text(UNPREPARING)
    (root / "tests/test_gpu_vae.py").write_text(VAE_FILE)


def test_required_prepare_seals_its_baseline_and_pointer_locally_before_a_result_can_publish(
        ci, tmp_path, monkeypatch, cache_worker):
    from armada_support import commit

    url, stored, requests = cache_worker
    name, held = "3.12:tests/test_gpu_attention.py#11/14@prepare-sm90", "GenuineIntel-6-106"
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({name: 313.4}))
    sha = commit(tmp_path, "required prepare source")
    ci.run_keys.head_commit.cache_clear()
    ran = {"exitCode": 0, "unprepared": ["a"], "unprepared_cells": [["test", "where", "why"]]}
    monkeypatch.setenv("DEW_XLA_CACHE_URL", url)
    monkeypatch.delenv("DEW_REQUIRED_OUTBOX_STORE", raising=False)
    assert not ci.run_keys.baselined("3.12", name, held, ran)
    monkeypatch.setenv("DEW_REQUIRED_OUTBOX_STORE", url)
    assert ci.run_keys.baselined("3.12", name, held, ran, green="a" * 64)
    assert ran["prepare_publication"] == {"key": ci.baseline_key(sha, "3.12", name, held), "green": "a" * 64}
    assert ran["unprepared_cells"] == [["test", "where", "why"]]
    assert not stored and not requests


def test_a_dry_prepares_row_is_red_for_each_cell_it_left_unprepared_that_mains_run_did_not(ci):
    """A dry prepare's row (prepares.py's `graded`) is red where it left a cell unprepared that main's run of
    the row did not (its test and where in it: one deferred cell of a test is no mask for a sibling), its
    new cells its `new_unprepared`, whether this run prepared it (the store's records) or it was reused
    (its record's kept list, read again against the baseline that stands now), red as its group as it ran;
    main with no run of it (`BOOTSTRAP`) reds none; main's not read whole (`UNREAD`) says a row that left
    any unprepared stale, never green, and one that left none green; a row red already stays red, and a
    stale one stays stale."""
    name = "3.12:tests/test_gpu_vae.py#@prepare-sm90"
    held = [{"test": "tests/test_gpu_vae.py::test_flow", "where": where, "error": "lowered"}
            for where in ("cell one", "cell two")]
    cells = [ci.prepares.identity(record) for record in held]

    def graded(before, code=0, reused=False, records=held, kind=None):
        found = {"name": name, "exitCode": code, "output": "", **({"kind": kind} if kind else {}),
                 **({"unprepared": [ci.prepares.identity(record) for record in records]} if reused else {})}
        [row] = ci.prepares.graded([found], {} if reused else {"tests/test_gpu_vae.py": records}, before,
                                   "sm90", lambda named: ci.grading.owning(ci.parsed_row(named)[1]),
                                   ci.grading.STALE, ci.tier_wire().CAPPED)
        return row
    for reused in (False, True):
        red = graded({cells[0]}, reused=reused)
        assert (red["exitCode"], red["kind"], red["failed"]) == (1, "group", [])
        assert (red["unprepared"], red["new_unprepared"]) == (sorted(cells), [cells[1]])
        greens = [graded(before, reused=reused)["exitCode"] for before in (set(cells), ci.prepares.BOOTSTRAP)]
        assert greens == [0, 0]
        unread = graded(ci.prepares.UNREAD, reused=reused)
        assert (unread["exitCode"], unread["kind"], unread["baseline_unread"]) == (1, ci.grading.STALE, True)
        assert graded(ci.prepares.UNREAD, reused=reused, records=[])["exitCode"] == 0
    assert graded(set(cells), code=1)["exitCode"] == 1
    assert graded(set(cells), code=1, kind=ci.grading.STALE)["kind"] == ci.grading.STALE


FLOWS_FILE = (
    "import pytest\n"
    "def said(name):\n"
    "    with open('prepared.log', 'a') as log:\n"
    "        log.write(name + chr(10))\n"
    "def test_cpu():\n    said('test_cpu')\n"
    "@pytest.mark.gpu\n@pytest.mark.parametrize('index', range({flows}))\n"
    "def test_flow(index):\n    said(f'test_flow[{{index}}]')\n")
"""A GPU tier file of `flows` parametrized GPU flows and one CPU test, each saying it ran."""


def test_a_new_commit_executes_its_dry_prepare_once_before_reusing_it(
        ci, tmp_path, monkeypatch, cache_worker):
    """A commit's dry prepare runs, though its inputs are main's, and is reused once the commit has a baseline
    of its own; or, where the controller publishes that from main's, its plan keeps it while main's holds the
    same cells, and its row names the epoch it read its green in."""
    from armada_support import commit

    url, objects, _ = cache_worker
    cached(monkeypatch, url)
    monkeypatch.setenv("DEW_REQUIRED_OUTBOX_STORE", url)
    monkeypatch.setenv(ci.READ_TOKEN, "token")
    interpreter(tmp_path, "3.12")
    dry_checkout(tmp_path)
    file = "tests/test_gpu_flows_x.py"
    (tmp_path / file).write_text(FLOWS_FILE.format(flows=1))
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({file + "::test_flow[0]": [0.1, None, 0]}))
    (tmp_path / "notes.txt").write_text("one\n")
    old = commit(tmp_path, "first checkout")
    monkeypatch.setenv("DEW_MAINLINE", old)
    cpu, group = ci.run_keys.device_class(), "@prepare-sm90"
    monkeypatch.setattr(ci, "pinned_classes", lambda: [cpu])
    name = ci.row("3.12", file, group)
    log, out = tmp_path / "prepared.log", tmp_path / "verdict.json"

    def run():
        log.unlink(missing_ok=True)
        assert ci.dry_prepared("3.12", ["prepare:" + file], group, out, 600, "on") == 0
        [row] = json.loads(out.read_bytes())["rows"]
        return row

    def plan():
        return ci.reusable("3.12", [(file, group)], ci.prepare_shared("3.12"), {})

    first = run()
    assert log.exists() and "cached" not in first
    baseline = {k: first[k] for k in ("unprepared", "unprepared_cells") if k in first}
    objects["/" + ci.baseline_key(old, "3.12", name, cpu)] = json.dumps(baseline).encode()
    assert plan() and run().get("cached") and not log.exists()
    (tmp_path / "notes.txt").write_text("two\n")
    new = commit(tmp_path, "changed checkout")
    ci.run_keys.head_commit.cache_clear()
    assert not plan()
    with monkeypatch.context() as controller:
        controller.setenv(ci.run_keys.HELD_TO_MAIN, "1")
        mains = "/" + ci.baseline_key(old, "3.12", name, cpu)
        objects[mains] = json.dumps({**baseline, "unprepared": ["another cell"]}).encode()
        assert not plan()
        objects[mains] = json.dumps(baseline).encode()
        kept = "prepare:" + ci.kept_token(file, group, plan()[file, group])
    log.unlink()
    assert ci.dry_prepared("3.12", [kept], "", out, 600, "on") == 0
    [taken] = json.loads(out.read_bytes())["rows"]
    [epoch] = [json.loads(body) for key, body in objects.items()
               if "-epochs/" in key and "prepare-sm90" in key]
    assert taken["cached"] and taken["prepare_epoch"] == epoch["epoch"] and not log.exists()
    assert "prepare_publication" not in taken
    second = run()
    assert log.exists() and "cached" not in second
    assert second["prepare_publication"]["key"] == ci.baseline_key(new, "3.12", name, cpu)
    objects["/" + second["prepare_publication"]["key"]] = json.dumps(baseline).encode()
    hit = run()
    assert plan() and hit.get("cached") and "prepare_publication" not in hit and not log.exists()
    claim = plan()[file, group]
    token = "prepare:" + ci.kept_token(file, group, claim)
    # A summary is not the exact keyed object the task will read. Do not pack a row based only on the summary.
    green = "/" + ci.green_key("3.12", name, cpu, hit["cached"])
    valid = objects[green]
    changed = json.loads(valid)
    for field, value in (("epoch", "not-the-current-epoch"), ("exitCode", 1)):
        stale_record = json.loads(valid)
        (stale_record["row"] if field == "exitCode" else stale_record)[field] = value
        objects[green] = json.dumps(stale_record).encode()
        assert not plan()
    changed["row"]["unprepared"] = ["different from the summary"]
    objects[green] = json.dumps(changed).encode()
    assert not plan()
    objects[green] = valid
    # The real kept token loses its commit baseline after planning. It cannot execute cold inside this
    # packed task. Its cold replay requests this commit's baseline with ordinary records off.
    key = "/" + second["prepare_publication"]["key"]
    objects[key] = b"malformed baseline"
    assert not plan() and "cached" not in run() and log.exists()
    del objects[key], objects[mains]
    log.unlink(missing_ok=True)
    assert ci.dry_prepared("3.12", [token], "", out, 600, "on") != 0
    [stale] = json.loads(out.read_bytes())["rows"]
    assert (stale["name"], stale["kind"]) == (name, ci.STALE) and not log.exists()
    monkeypatch.setenv("DEW_RECORDS", "off")
    monkeypatch.setenv("DEW_BASELINES", new)
    assert ci.dry_prepared("3.12", ["prepare:" + file], group, out, 600, "off") == 0
    [replayed] = json.loads(out.read_bytes())["rows"]
    assert log.exists() and "cached" not in replayed and replayed["prepare_publication"]["key"] == key[1:]



def test_a_dry_prepares_groups_are_its_tests_by_count_in_its_task_and_its_key(
        ci, tmp_path, monkeypatch, cache_worker):
    """A dry prepare's groups (`1/3@prepare-sm90`) are its file's tests cut by their count (prepares.py's
    `prepared_cut`): in its task, whose split takes its cut from its row's variant alone
    (`invocation.SPLIT_EVENLY`), and in its key (`members`), so its row is reused for the tests it holds. Not
    by the durations record, which times its GPU tests at nothing on the CPU (train 1247: 18 flows cut 5, 13
    and 16 empty groups), nor by a stored cut of the file, which here packs four flows into one group. A file
    whose collection is not its record's tests (a parameter added, or removed) runs its groups as collected,
    each recorded with no key; a group its cut leaves no test is green at no seconds (`nothing_timed`)."""
    url, stored, _ = cache_worker
    cached(monkeypatch, url)
    monkeypatch.setattr(ci, "mainline", lambda: "f" * 40)
    interpreter(tmp_path, "3.12")
    dry_checkout(tmp_path)
    name = "tests/test_gpu_flows_x.py"

    def flows(count: int) -> None:
        (tmp_path / name).write_text(FLOWS_FILE.format(flows=count))
        # Its bytecode cached by the last run goes: a file rewritten at its size within its second passes
        # pytest's check of it, and its run would collect the flows it held before.
        shutil.rmtree(tmp_path / "tests" / "__pycache__", ignore_errors=True)

    flows(6)
    nodes = [f"{name}::test_cpu", *(f"{name}::test_flow[{index}]" for index in range(6))]
    (tmp_path / "tests/test_durations.json").write_text(json.dumps(
        {node: [0.002 if node.endswith("[1]") else 0.0, None, 0] for node in nodes}))
    out, log = tmp_path / "verdict.json", tmp_path / "prepared.log"

    def ran(group: str) -> tuple[list[str], dict]:
        log.unlink(missing_ok=True)
        assert ci.dry_prepared("3.12", [f"prepare:{name}"], f"{group}@prepare-sm90", out, 600.0, "on") == 0
        [row] = json.loads(out.read_text())["rows"]
        assert (row["name"], row["exitCode"]) == (f"3.12:{name}#{group}@prepare-sm90", 0)
        return sorted(log.read_text().split()) if log.exists() else [], row

    def record(group: str) -> dict:
        return json.loads(stored["/" + ci.record_key("3.12", f"3.12:{name}#{group}@prepare-sm90",
                                                     ci.run_keys.device_class())])

    assert [ran(f"{index}/3")[0] for index in range(1, 4)] == [
        ["test_cpu", "test_flow[0]"], ["test_flow[1]", "test_flow[2]"],
        ["test_flow[3]", "test_flow[4]", "test_flow[5]"]]
    assert [ci.run_keys.members(name, f"{index}/3", evenly=True) for index in range(1, 4)] == [
        nodes[:2], nodes[2:4], nodes[4:]]
    assert record("1/3")["key"] is not None
    # Its row's tests unchanged, it is reused.
    assert ran("1/3")[0] == []
    # A flow collected since, which no record names: its group runs it, its record keeps no key.
    flows(7)
    assert ran("3/3")[0] == ["test_flow[4]", "test_flow[5]", "test_flow[6]"]
    assert record("3/3")["key"] is None
    # A flow gone since, which the record still names: its groups run as collected, keyed by none.
    flows(5)
    assert ran("1/3")[0] == ["test_cpu", "test_flow[0]"]
    assert record("1/3")["key"] is None
    # Cut finer than it has tests, a group holds none: green at no seconds.
    found, row = ran("7/7")
    assert (found, row["seconds"], set(row["timings"].values())) == ([], 0.0, {0.0})


def test_collected_prepare_groups_run_each_real_variant_node_exactly_once(ci, tmp_path, monkeypatch):
    import os
    import subprocess

    interpreter(tmp_path, "3.12")
    file = "tests/test_cpu_prepare_selection.py"
    Path(file).write_text("import pytest\n"
                          "@pytest.mark.gpu\n@pytest.mark.parametrize('i', range(3))\n"
                          "def test_lane(i):\n    open('ran', 'a').write(f'normal{i}\\n')\n"
                          "@pytest.mark.gpu\n@pytest.mark.users_process\ndef test_users():\n"
                          "    open('ran', 'a').write('users\\n')\n"
                          "def test_cpu():\n    raise AssertionError('not a GPU prepare')\n")
    broken = "tests/test_broken_gpu.py"
    Path(broken).write_text("import pytest\npytestmark = pytest.mark.gpu\n"
                            "import a_module_that_does_not_exist\n")
    mixed = ci.prepares.entries(ci, "3.12", {}, 750, "off", {})
    failed, = [e for e in mixed if e["tests"] == broken]
    out = tmp_path / "collection-red.json"
    ci.collect("3.12", [broken], out, 120)
    bad, = json.loads(out.read_bytes())["rows"]
    assert failed["rows"] == [bad["name"]] and bad["exitCode"] == 1
    assert "a_module_that_does_not_exist" in bad["output"]
    selected = ci.collection.selected("3.12", ci.prepares.PREPARE_MARKS, [broken, file], tolerant=True).nodes
    assert len(selected[file]["lane"]) == 3 and selected[file]["users"] == [file + "::test_users"]
    env = {**os.environ, "DEW_SPLIT_EVENLY": "1", "PYTHONPATH": str(Path(ci.prepares.__file__).parent)}
    for _, group, _ in ci.prepares.planned(selected, {}, "3.12", "@", 750):
        cut, process = group.split("@")
        command = [".venv-3.12/bin/python", "-m", "pytest", "-q", "-p", "split", "--ci-group=" + cut, file]
        users = "1" if process.endswith("-users") else ""
        subprocess.run(command, env={**env, "DEW_TEST_USERS_ARITHMETIC": users}, check=True)
    assert sorted(Path("ran").read_text().splitlines()) == ["normal0", "normal1", "normal2", "users"]


def test_legacy_merging_cut_boundaries_cannot_borrow_the_last_group_of_another_layout(
        ci, tmp_path, monkeypatch):
    import time

    name = 'tests/test_layout.py'
    main = 'a' * 40
    monkeypatch.setenv('DEW_MAINLINE', main)
    monkeypatch.setenv('DEW_XLA_CACHE_TOKEN', 'token')
    monkeypatch.setenv('DEW_XLA_CACHE_URL', tmp_path.as_uri())
    store = ci.r2.FileStore(tmp_path)
    held = ci.run_keys.device_class()
    def keep(stamp, spans):
        for index, (lo, hi, cell) in enumerate(spans, 1):
            cut = f'{stamp}.{lo}.{hi}.{index}/3@prepare-sm90'
            key = ci.baseline_key(main, '3.12', ci.row('3.12', name, cut), held)
            store.put(key, json.dumps({'unprepared': [cell]}).encode())
    all_three = [(0, 2, 'old first'), (2, 4, 'old middle'), (4, 6, 'old final')]
    stamp = 'p' + 'b' * 64
    keep(stamp, all_three)
    keep(stamp, [(0, 3, 'new first'), (3, 4, 'new middle')])
    def before():
        return ci.prepares.before(ci, '3.12', name, '@prepare-sm90', time.monotonic() + 10)
    assert before() == ci.prepares.UNREAD
    keep(stamp + '-' + ci.prepares.layout_digest([2, 4, 6]), all_three)
    assert before() == {cell for _, _, cell in all_three}


def test_partial_equal_count_recut_keeps_the_complete_baseline(ci, tmp_path, monkeypatch):
    import time

    file = "tests/test_layout.py"
    nodes = [file + "::test_" + s for s in "abcd"]
    p = ci.prepares
    old = p.partition(nodes, dict.fromkeys(nodes, 1), 2)
    new = p.partition(nodes, dict(zip(nodes, (2, 1, .5, .5), strict=True)), 2)
    rev = "a" * 40
    monkeypatch.setenv("DEW_MAINLINE", rev)
    monkeypatch.setenv("DEW_XLA_CACHE_TOKEN", "token")
    held = ci.run_keys.device_class()
    for legacy in (False, True):
        root = tmp_path / str(legacy)
        monkeypatch.setenv("DEW_XLA_CACHE_URL", root.as_uri())
        store = ci.r2.FileStore(root)
        for cut, cell in ((old[0][0], "first"), (old[1][0], "second"), (new[0][0], "partial")):
            if legacy:
                stamp, rest = cut.split(".", 1)
                cut = stamp.partition("-")[0] + "." + rest
            name = ci.row("3.12", file, cut + "@prepare-sm90")
            store.put(ci.baseline_key(rev, "3.12", name, held), json.dumps({"unprepared": [cell]}).encode())
        assert p.before(ci, "3.12", file, "@prepare-sm90", time.monotonic() + 10) == {"first", "second"}


def test_prepare_packs_actual_nodes_per_variant_and_never_splits_an_overbound_node(ci):
    file = "tests/test_gpu_flows_x.py"
    lane = [f"{file}::test_v[{v}]" for v in (1, 2, 3, 4)]
    user = [file + "::test_user"]
    costs = {f"3.12:{file}#@prepare-sm90": dict(zip(lane[:3], (30, 900, 20), strict=True))}
    found = ci.prepares.planned({file: {"lane": lane, "users": user}}, costs, "3.12", "@", 750)
    selected = [(variant, ci.prepares.members_of(cut, user if variant.endswith("-users") else lane), weight)
                for _, group, weight in found for cut, variant in [group.split("@")]]
    assert selected == [("prepare-sm90", lane[:1], 30), ("prepare-sm90", lane[1:2], 900),
                        ("prepare-sm90", lane[2:], 50), ("prepare-sm90-users", user, 600)]
    with pytest.raises(ValueError):
        ci.prepares.members_of(found[0][1].partition("@")[0], [*lane, file + "::test_new"])


def test_a_file_that_does_not_collect_is_its_own_red_row_and_the_lanes_other_files_run(
        ci, tmp_path, monkeypatch, cache_worker):
    """A lane reads which of its files hold tests for another process by collecting them: a file that does
    not import is red in its own row, as every lane's is, and the lane's other files run and are reported
    (review: the lane's reading of its files raised on the first that did not collect, and no file ran, no
    row written). A lane given no file collects nothing, where pytest with no path collects the checkout."""
    url, _, _ = cache_worker
    gpu_lane_at(tmp_path, monkeypatch, url, 0)
    interpreter(tmp_path, "3.12")
    fetcher(tmp_path)
    (tmp_path / "tests/test_broken.py").write_text("import a_module_no_environment_holds\n")
    (tmp_path / "tests/test_whole.py").write_text(LANE_TEST)
    out = tmp_path / "verdict.json"
    assert ci.gpu_lane("3.12", ["tests/test_broken.py", "tests/test_whole.py"], out, cache="on", processes=2,
                       deadline=600.0) == 0
    rows = {row["name"]: row["exitCode"] for row in json.loads(out.read_text())["rows"]}
    assert rows == {"3.12:tests/test_broken.py": 1, "3.12:tests/test_whole.py": 0}
    assert ci.collected("3.12", "users_process", []) == {}
    # A reading that was interrupted is no reading: the lane stops, where one that went on would run its files
    # with no second process and leave green rows of tests that ran nowhere (review).
    (tmp_path / "tests/conftest.py").write_text(
        "import pytest\n"
        "def pytest_collection_modifyitems(config, items):\n"
        "    if config.option.markexpr == 'users_process':\n"
        "        pytest.exit('interrupted', returncode=2)\n")
    with pytest.raises(SystemExit):
        ci.gpu_lane("3.12", ["tests/test_whole.py"], out, cache="on", processes=1, deadline=600.0)


def lane_runs(root: Path, stem: str) -> list[list[str]]:
    """Each run of `stem`'s `LANE_TEST`, oldest first: its share, start, end and growth."""
    return [path.read_text().split() for path in sorted(root.glob(f"ran-{stem}-*"),
                                                        key=lambda path: path.stat().st_mtime)]


def overlapping(runs: list[list[str]]) -> int:
    """The most of `runs` (`lane_runs`) that ran at one moment."""
    spans = [(float(began), float(ended)) for _, began, ended, _ in runs]
    return max(sum(began <= moment < ended for began, ended in spans) for moment, _ in spans)


def test_plan_prices_actual_work_across_recuts_and_uses_a_measured_whole_file(ci, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    file = "tests/test_a.py"
    a, b, c = (file + "::" + suffix for suffix in ("a", "b", "c"))
    reading = SimpleNamespace(named=lambda _: [a, b, c])
    groups = {"1/2": [a, b], "2/3": [b, a], "1/3": [a]}
    monkeypatch.setattr(ci.run_keys, "members", lambda name, group, held: groups[group])
    prefix = "3.12:0:"
    exact = prefix + "=" + hashlib.sha256("\0".join((a,b)).encode()).hexdigest()
    work = {"pytest_work": {exact: 463.85, prefix + a: 200, prefix + b: 190}, "files": {"3.12:" + file: 940}}
    for cut in ("1/2", "2/3"):
        assert ci.planning.execution_seconds("3.12", "0", [(file, cut)], work, reading) == 463.85
    assert ci.planning.execution_seconds("3.12", "0", [(file, "1/3")], work, reading) == 200
    assert ci.planning.execution_seconds("3.12", "0", [(file, "")], work, reading) == 940
    assert ci.planning.execution_seconds("3.12", "0", [(file, "")], {}, reading) is None
    # A split group lacking node-level pytest_work leaves work_seconds unset rather than dividing whole / N.
    whole_only = {"files": {"3.12:" + file: 940}}
    assert ci.planning.execution_seconds("3.12", "0", [(file, "1/3")], whole_only, reading) is None


def test_gpu_sizing_enumerates_classes_but_reads_only_the_selected_file(ci, cache_worker, monkeypatch):
    import time
    import urllib.parse

    from tools.armada import gpu_holds

    url, objects, seen = cache_worker
    cached(monkeypatch, url)
    py = ci.PYTHONS[0]
    file, missing = "tests/test_a.py", "tests/test_missing.py"
    name = file + "::test_one"
    for device, n in (("A", 1), ("B", 3), ("C", 2)):
        row = ci.row(py, file, "1/2")
        objects["/" + ci.record_key(py, row, device)] = json.dumps({"depends": [], "peak": n}).encode()
        objects["/" + ci.record_key(py, ci.row(py, "tests/test_other.py", ""), device)] = b"unrelated"
    expected = 100 * 2**30
    objects["/" + ci.records.need_key(py, ci.row(py, name, ""), "B")] = json.dumps({
        "at": time.time(), "need": expected}).encode()
    assert gpu_holds.holds([name, missing]) == {name: expected}
    lists = [urllib.parse.parse_qs(urllib.parse.urlsplit(s).query) for s in seen if "?list=" in s]
    roots = {f"{ci.CACHE_PREFIX}/{py}/", f"{ci.CACHE_PREFIX}-need/{py}/"}
    assert {q["list"][0] for q in lists if q.get("delimiter") == ["/"]} == roots
    assert all(
        q.get("delimiter") == ["/"] or q["list"][0].endswith((file + "/", missing + "/")) for q in lists
    )
    assert not any("test_other.py" in s for s in seen)


def test_controller_measured_pool_reaches_the_worker_and_child_hold_serializes_files(
        ci, tmp_path, monkeypatch, cache_worker):
    url, stored, _ = cache_worker
    names = gpu_lane_at(tmp_path, monkeypatch, url, 2)
    interpreter(tmp_path, "3.12")
    fetcher(tmp_path)
    gib = 2 ** 30
    for name in names:
        key = ci.record_key("3.12", ci.row("3.12", name, ""), ci.run_keys.device_class())
        record = {"key": None, "depends": [name], "peak": gib, "shares": 0, "pools": 0}
        stored["/" + key] = json.dumps(record).encode()
    key = ci.record_key("3.12", ci.row("3.12", names[0], ""), ci.run_keys.device_class())
    stored["/" + key] = json.dumps({**json.loads(stored["/" + key]), "arena": 10 * gib}).encode()
    monkeypatch.setenv("DEW_GPU_UNIT_NEEDS", json.dumps({name: [8 * gib, 25 * gib] for name in names}))
    out = tmp_path / "verdict.json"
    assert ci.gpu_lane("3.12", names, out, cache="off", processes=2, deadline=600.0) == 0
    runs = [lane_runs(tmp_path, Path(name).stem)[0] for name in names]
    # The first worker's proved 10-GiB arena exceeds both its 1-GiB live peak and the 8-GiB floor.
    assert [float(share) for share, *_ in runs] == [0.125, 0.1]
    assert overlapping(runs) == 1  # the two 25-GiB reservations do not fit the 40-GiB lane together
    monkeypatch.setenv("DEW_GPU_UNIT_NEEDS", json.dumps({names[0]: [8 * gib, 50 * gib]}))
    assert ci.gpu_lane("3.12", names[:1], out, cache="off", processes=2, deadline=600.0) == 0
    row, = json.loads(out.read_text())["rows"]
    assert row["exitCode"] != 0 and "measured unit" in row["output"]
    assert len(lane_runs(tmp_path, Path(names[0]).stem)) == 1


def test_a_lane_that_sees_two_gpus_gives_its_files_shares_of_the_one_with_less_memory(
        ci, tmp_path, monkeypatch, cache_worker):
    """A lane seeing two GPUs (two emulated H100s, a node's pair) is answered a line for each by nvidia-smi,
    and XLA takes a process's fraction of each: the file's share is of the GPU holding less, 40 GiB here, its
    10-GiB arena a quarter of it."""
    url, stored, _ = cache_worker
    [name] = gpu_lane_at(tmp_path, monkeypatch, url, 1)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    (tmp_path / "bin/nvidia-smi").write_text(
        "#!/bin/sh\ncase \"$*\" in *memory.total,memory.reserved*) printf '82488, 568\\n41528, 568\\n';; "
        "*memory.total*) printf '82488\\n41528\\n';; *) printf '81920\\n81920\\n';; esac\n")
    interpreter(tmp_path, "3.12")
    fetcher(tmp_path)
    gib = 2 ** 30
    key = ci.record_key("3.12", ci.row("3.12", name, ""), ci.run_keys.device_class())
    stored["/" + key] = json.dumps({"key": None, "depends": [name], "peak": gib, "shares": 0, "pools": 0,
                                    "arena": 10 * gib}).encode()
    monkeypatch.setenv("DEW_GPU_UNIT_NEEDS", json.dumps({name: [8 * gib, 15 * gib]}))
    out = tmp_path / "verdict.json"
    assert ci.gpu_lane("3.12", [name], out, cache="off", processes=2, deadline=600.0) == 0
    [(share, *_)] = lane_runs(tmp_path, Path(name).stem)
    assert float(share) == 0.25


def test_a_gpu_lane_runs_each_file_in_a_process_of_its_own_within_its_memory_share(
        ci, tmp_path, monkeypatch, cache_worker):
    """The GPU lane runs each file once, in a process of its own. A file no
    run has measured runs alone with the lane's whole share, and so does one
    that started a process it did not follow, its pool growing as it uses it
    so that child has the rest of the share; files with a measured peak run
    side by side, each with its peak and headroom, and one whose child took
    its share's fraction holds a share more beside them (`gpu_needs`). A red
    row stays red: nothing is run again. The rows join one verdict, each
    recorded as a task's are, and a later lane reuses the green ones."""
    url, stored, _ = cache_worker
    names, source = gpu_lane_at(tmp_path, monkeypatch, url, 5), LANE_TEST
    # One that fails on any share, and one that starts a process.
    (tmp_path / "tests/test_red.py").write_text(source + "    assert share == 'all of it'\n")
    (tmp_path / "tests/test_spawner.py").write_text(
        source + "    subprocess.run([sys.executable, '-c', 'pass'], check=True)\n")
    every = [*names, "tests/test_red.py", "tests/test_spawner.py"]
    interpreter(tmp_path, "3.12")
    fetcher(tmp_path)

    def ran(stem: str) -> list[list[str]]:
        return lane_runs(tmp_path, stem)

    out = tmp_path / "verdict.json"
    assert ci.gpu_lane("3.12", every, out, cache="on", processes=4, deadline=600.0) == 0
    rows = json.loads(out.read_text())["rows"]
    assert [(row["name"], row["exitCode"]) for row in rows] == [
        (f"3.12:{name}", int(name == "tests/test_red.py")) for name in every]
    first = [run for name in every for run in ran(Path(name).stem)]
    assert [share for share, *_ in first] == ["0.5"] * len(every), "unmeasured: each alone, the whole share"
    # Each file's torch and OpenMP take its share of this process's CPUs, as four files may run at once.
    threads = str(max(1, len(os.sched_getaffinity(0)) // 4))
    assert {(tmp_path / f"threads-{Path(name).stem}").read_text() for name in every} == {threads}
    # Alone with the whole share, a file grows its pool as it uses it: a child it did not follow, another
    # environment's Python, has what the file leaves of the share.
    assert [grown for *_, grown in first] == ["false"] * len(every)
    assert overlapping(first) == 1
    assert len(ran("test_red")) == 1, "a red row stays red: its file is not run again"
    # Measured peaks of 4 GiB: each file then holds 6 GiB of the 40, and four run at once, each given its
    # 6 GiB as a fraction of the memory the GPU gives a process, which is what its pool is taken of, not of
    # the GPU's whole memory, some of which its driver keeps. Records without
    # a key, as a run on these inputs leaves to be run again, under the last run's and these inputs'.
    # The spawner's child took its fraction, so it holds two shares: 12 GiB beside the others' 24.
    common = ci.lane_inputs("3.12")
    for name, inputs in itertools.product([*names, "tests/test_spawner.py"], (None, common)):
        at = "/" + ci.record_key("3.12", ci.row("3.12", name, ""), ci.run_keys.device_class(), inputs)
        stored[at] = json.dumps({"key": None, "depends": [name], "row": {}, "reads": [], "peak": 4 * 2 ** 30,
                                 "shares": int(name == "tests/test_spawner.py"), "pools": 0}).encode()
    # Their first green runs gone, as the bucket's expiry takes them, so the lane runs them again by these
    # measures rather than reusing those runs of exactly these inputs (a row keeps each green run's set).
    for at in [at for at in stored if "-sets/" in at or "-green/" in at]:
        del stored[at]
    assert ci.gpu_lane("3.12", every, out, cache="on", processes=4, deadline=600.0) == 0
    rows = json.loads(out.read_text())["rows"]
    assert [row["exitCode"] for row in rows] == [int(name == "tests/test_red.py") for name in every]
    measured = [ran(Path(name).stem)[-1] for name in names]
    assert [share for share, *_ in measured] == [str(6 * 2 ** 30 / (81920 * 2 ** 20))] * len(names)
    assert [grown for *_, grown in measured] == ["true"] * len(names), "a measured share is taken whole"
    assert 2 <= overlapping(measured) <= 4
    assert [share for share, *_ in ran("test_spawner")] == ["0.5", measured[0][0]]
    assert overlapping([*measured, ran("test_spawner")[-1]]) >= 2, "a followed spawner packs with the rest"
    gib, budget = 2 ** 30, 40 * 2 ** 30
    assert ci.gpu_needs({"depends": None, "peak": 4 * gib}, budget) == (budget, budget)
    held = {"depends": [], "peak": 4 * gib, "shares": 2, "pools": gib}
    assert ci.gpu_needs(held, budget) == (6 * gib, 19 * gib), "6 GiB, twice more for its children, and 1 GiB"
    assert ci.gpu_lane("3.12", [], out, cache="on", processes=4, deadline=600.0) == 0
    assert json.loads(out.read_text()) == {"rows": []}, "an empty lane runs nothing"
    assert len(ran("test_red")) == 2, "a red row is never reused"
    assert ci.gpu_lane("3.12", names, out, cache="on", processes=4, deadline=600.0) == 0
    assert all(len(ran(Path(name).stem)) == 2 for name in names), "the third lane reused the green rows"
    # Their records, of these inputs as the lane keys them, read no backend: none is in the GPU tier.
    assert not set(names) & set(ci.gpu_tier("3.12"))
